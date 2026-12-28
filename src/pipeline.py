"""The pipeline: memory (condense) -> router -> one of two answer paths.

Nothing happens on import. Build it explicitly:
    pipeline = create_pipeline()                 # settings from the environment
    pipeline = create_pipeline(load_settings(retrieval_mode="hybrid"))
    result = pipeline.ask("Is it negotiable?", history=[("What is the price of SK-101?", "8.5 Crore PKR.")])
"""
import re

from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import Settings, load_settings
from src.listings import format_results, load_rows, search_listings
from src.prompts import (CONDENSE_PROMPT, FILTER_FIELDS, KNOWLEDGE_PROMPT, LISTINGS_PROMPT, NO_MATCH,
                         REFUSALS, ROUTER_PROMPT, Plan, RagAnswer)
from src.retrieval import Retriever, create_retriever


def detect_language(question: str, llm_guess: str) -> str:
    """Arabic script means Urdu, decided in code; the model's 'urdu' guess for Latin text means Roman Urdu."""
    if re.search(r"[\u0600-\u06FF]", question):
        return "urdu"
    return "roman_urdu" if llm_guess == "urdu" else llm_guess


def format_history(history: list, max_turns: int) -> str:
    return "\n".join(f"User: {u}\nAssistant: {a}" for u, a in history[-max_turns:])


class Pipeline:
    def __init__(self, settings: Settings, llm, retriever: Retriever, listing_rows: list[dict]):
        self.settings = settings
        self.llm = llm
        self.router = llm.with_structured_output(Plan)
        self.writer = llm.with_structured_output(RagAnswer)
        self.retriever = retriever
        self.listing_rows = listing_rows

    # 0. Memory: everything after this step only ever sees a standalone question
    def condense(self, question: str, history: list) -> str:
        if not history:                       # first message: nothing to resolve, no LLM call
            return question
        prompt = CONDENSE_PROMPT.format(history=format_history(history, self.settings.max_turns), question=question)
        return self.llm.invoke(prompt).text.strip()

    # 1a. Listings path: exact filter in code over ALL records
    def answer_from_listings(self, question: str, plan: Plan, user_text: str) -> dict:
        filters = {f: getattr(plan, f) for f in FILTER_FIELDS}
        total, rows = search_listings(self.listing_rows, **filters)
        language = detect_language(user_text, plan.language)
        base = {"route": "listing_search", "filters": filters, "sources": [f"listing:{r['id']}" for r in rows]}

        if total == 0:                                           # decided in code, no LLM needed
            return {**base, "text": NO_MATCH[language], "found": False, "language": language}

        result = self.writer.invoke(LISTINGS_PROMPT.format(context=format_results(total, rows, filters), question=question))
        return {**base, "text": result.answer, "found": True, "language": language}

    # 1b. Knowledge path: RAG over handbook units + property documents
    def answer_from_knowledge(self, question: str, user_text: str) -> dict:
        docs = self.retriever.retrieve(question)
        context = "\n\n".join(f"[{d.metadata['id']}]\n{d.page_content}" for d in docs)
        result = self.writer.invoke(KNOWLEDGE_PROMPT.format(context=context, question=question))
        language = detect_language(user_text, result.language)
        return {
            "route": "knowledge",
            "filters": None,
            "sources": [d.metadata["id"] for d in docs],
            "text": result.answer if result.found else REFUSALS[language],
            "found": result.found,
            "language": language,
        }

    def ask(self, question: str, history: list | None = None) -> dict:
        """history = list of (user_message, assistant_reply) pairs, oldest first."""
        standalone = self.condense(question, history or [])
        plan: Plan = self.router.invoke(ROUTER_PROMPT.format(question=standalone))
        if plan.route == "listing_search":
            result = self.answer_from_listings(standalone, plan, user_text=question)
        else:
            result = self.answer_from_knowledge(standalone, user_text=question)
        return {**result, "standalone": standalone}


def create_pipeline(settings: Settings | None = None) -> Pipeline:
    """The one place that builds clients and the index (embeds every document)."""
    settings = settings or load_settings()
    return Pipeline(
        settings=settings,
        llm=ChatGoogleGenerativeAI(model=settings.chat_model),
        retriever=create_retriever(settings),
        listing_rows=load_rows(settings.listings_file),
    )
