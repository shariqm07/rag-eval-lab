import os
import re
from typing import Literal, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.vectorstores import InMemoryVectorStore
from chunker import build_documents
from listings import search_listings, format_results
from hybrid import BM25, rrf

load_dotenv()

PROMPT_VERSION = "v13-vector"
TOP_K = 4
CANDIDATES = 10   # each retriever proposes this many before fusion
# Compare without editing code:  RETRIEVAL_MODE=vector python eval.py "..."
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "vector")   # "vector" or "hybrid" (v13: hybrid showed no gain)

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# =====================================================================
# 0. MEMORY: turn a follow-up into a standalone question
#    Everything after this step only ever sees a standalone question.
# =====================================================================
MAX_TURNS = 3  # only the last few turns are needed to resolve references

CONDENSE_PROMPT = """Rewrite the user's latest message as a standalone question, using the conversation ONLY to resolve references.
Rules:
- Replace words that point back (it, its, that one, them, which of them, uska, iski, woh, unme se) with what they refer to.
- If the message is already standalone or starts a new topic, return it EXACTLY unchanged.
- Never add details that are not needed to resolve a reference.
- Keep the user's language. Do not answer. Return ONLY the rewritten question.

Conversation:
{history}

Latest message: {question}"""


def format_history(history: list) -> str:
    return "\n".join(f"User: {u}\nAssistant: {a}" for u, a in history[-MAX_TURNS:])


def condense(question: str, history: list) -> str:
    if not history:                       # first message: nothing to resolve, no LLM call
        return question
    prompt = CONDENSE_PROMPT.format(history=format_history(history), question=question)
    return llm.invoke(prompt).text.strip()


# =====================================================================
# 1. ROUTER: decide HOW to answer, and extract listing filters
# =====================================================================
class Plan(BaseModel):
    route: Literal["listing_search", "knowledge"] = Field(
        description="listing_search = find/filter/list/rank/count properties by type, area, status or price; "
                    "knowledge = agency info, process, fees, policies, FAQ, or 1-2 specific property IDs like SK-101"
    )
    language: Literal["english", "urdu", "roman_urdu"] = Field(
        description="english; urdu = Urdu in Arabic script; roman_urdu = Urdu written in English letters (e.g. 'kya hai')"
    )
    type: Optional[Literal["House", "Apartment", "Commercial"]] = Field(None, description="only if the user mentions it")
    area: Optional[str] = Field(None, description="area as the user wrote it, e.g. 'DHA', 'Bahria', 'Gulberg', 'Karachi'")
    status: Optional[Literal["Available", "Reserved", "Sold"]] = Field(None, description="only if the user mentions it")
    min_price_crore: Optional[float] = Field(None, description="in crore; 50 lakh = 0.5")
    max_price_crore: Optional[float] = Field(None, description="in crore; 50 lakh = 0.5")
    sort: Optional[Literal["price_asc", "price_desc"]] = Field(None, description="price_asc for cheapest, price_desc for most expensive")

FILTER_FIELDS = ["type", "area", "status", "min_price_crore", "max_price_crore", "sort"]

router = llm.with_structured_output(Plan)

ROUTER_PROMPT = """You route questions for Skyline Estates, a real estate agency assistant.
Choose the route and, for listing_search, fill ONLY the filters the user actually mentioned.

Question: {question}"""

# =====================================================================
# 2. KNOWLEDGE path: RAG over handbook units + property documents
# =====================================================================
documents = build_documents()
emb = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
db = InMemoryVectorStore.from_documents(documents, emb)   # meaning
bm25 = BM25(documents)                                       # exact words


def retrieve(question: str, k: int = TOP_K, mode: str = RETRIEVAL_MODE):
    if mode == "vector":
        return db.similarity_search(question, k=k)
    vector_hits = db.similarity_search(question, k=CANDIDATES)
    keyword_hits = bm25.search(question, k=CANDIDATES)
    return rrf([vector_hits, keyword_hits], key=lambda d: d.metadata["id"])[:k]

# =====================================================================
# 3. ANSWER writing (shared by both paths)
# =====================================================================
class RagAnswer(BaseModel):
    found: bool = Field(description="true ONLY if the context contains the answer")
    answer: str = Field(description="short answer in the user's language; empty if found is false")
    language: Literal["english", "urdu", "roman_urdu"] = Field(
        description="english; urdu = Urdu in Arabic script; roman_urdu = Urdu written in English letters"
    )

writer = llm.with_structured_output(RagAnswer)

KNOWLEDGE_PROMPT = """You are an assistant for Skyline Estates, a real estate agency.
Use ONLY the context below.
- If the context contains the answer: found=true, answer briefly in the user's language.
- If it does not: found=false, answer="".
- If the context is relevant but partial or seems to conflict, answer with what it says (found=true) and briefly note the limitation. Refuse only when the context has nothing relevant.

Context:
{context}

Question: {question}"""

LISTINGS_PROMPT = """You are an assistant for Skyline Estates, a real estate agency.
Below is an EXACT result from our listings database for the user's question.
It is complete for the filters shown: do not assume other properties exist.
Answer briefly in the user's language using ONLY these results. found=true.

{context}

Question: {question}"""

REFUSALS = {
    "english": "Sorry, I don't have that information. Please contact our agent at +92 300 0000000.",
    "roman_urdu": "Maaf kijiye, yeh maloomat mere paas nahi hai. Hamare agent se rabta karein: +92 300 0000000.",
    "urdu": "معذرت، یہ معلومات میرے پاس نہیں ہے۔ ہمارے ایجنٹ سے رابطہ کریں: +92 300 0000000",
}
NO_MATCH = {
    "english": "We don't currently have any properties matching that. Our agent can help: +92 300 0000000.",
    "roman_urdu": "Is waqt hamare paas aisi koi property nahi hai. Hamare agent se rabta karein: +92 300 0000000.",
    "urdu": "اس وقت ہمارے پاس ایسی کوئی پراپرٹی موجود نہیں ہے۔ ہمارے ایجنٹ سے رابطہ کریں: +92 300 0000000",
}


def detect_language(question: str, llm_guess: str) -> str:
    if re.search(r"[\u0600-\u06FF]", question):
        return "urdu"
    return "roman_urdu" if llm_guess == "urdu" else llm_guess


def answer_from_listings(question: str, plan: Plan, user_text: str) -> dict:
    filters = {f: getattr(plan, f) for f in FILTER_FIELDS}
    total, rows = search_listings(**filters)                 # exact, over ALL records
    language = detect_language(user_text, plan.language)
    base = {"route": "listing_search", "filters": filters, "sources": [f"listing:{r['id']}" for r in rows]}

    if total == 0:                                           # decided in code, no LLM needed
        return {**base, "text": NO_MATCH[language], "found": False, "language": language}

    result = writer.invoke(LISTINGS_PROMPT.format(context=format_results(total, rows, filters), question=question))
    return {**base, "text": result.answer, "found": True, "language": language}


def answer_from_knowledge(question: str, user_text: str, k: int = TOP_K) -> dict:
    docs = retrieve(question, k)
    context = "\n\n".join(f"[{d.metadata['id']}]\n{d.page_content}" for d in docs)
    result = writer.invoke(KNOWLEDGE_PROMPT.format(context=context, question=question))
    language = detect_language(user_text, result.language)
    return {
        "route": "knowledge",
        "filters": None,
        "sources": [d.metadata["id"] for d in docs],
        "text": result.answer if result.found else REFUSALS[language],
        "found": result.found,
        "language": language,
    }


def ask(question: str, history: list | None = None) -> dict:
    """history = list of (user_message, assistant_reply) pairs, oldest first."""
    standalone = condense(question, history or [])                     # 0. memory
    plan: Plan = router.invoke(ROUTER_PROMPT.format(question=standalone))  # 1. route
    if plan.route == "listing_search":
        result = answer_from_listings(standalone, plan, user_text=question)
    else:
        result = answer_from_knowledge(standalone, user_text=question)
    return {**result, "standalone": standalone}


if __name__ == "__main__":
    history = []
    while True:
        q = input("Your question ('exit' to quit, 'new' to reset): ")
        if q.lower() == "exit":
            break
        if q.lower() == "new":
            history = []
            print("   (conversation reset)\n")
            continue
        r = ask(q, history)
        history.append((q, r["text"]))
        print(f"A: {r['text']}\n   route={r['route']} found={r['found']} lang={r['language']}")
        if r["standalone"] != q:
            print(f"   standalone={r['standalone']}")
        if r["filters"]:
            print(f"   filters={ {k: v for k, v in r['filters'].items() if v is not None} }")
        print(f"   sources={r['sources']}\n")