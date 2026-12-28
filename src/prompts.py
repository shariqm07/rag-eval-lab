"""Everything the models read: prompt templates, structured-output schemas and fixed replies.

The schemas live here because their field descriptions are sent to the model too: they are prompt text.
Bump PROMPT_VERSION whenever anything in this file changes, so eval runs stay comparable.
"""
from typing import Literal, Optional

from pydantic import BaseModel, Field

PROMPT_VERSION = "v14-structure"

Language = Literal["english", "urdu", "roman_urdu"]

# ---------------------------------------------------------------------
# 0. Memory: turn a follow-up into a standalone question
# ---------------------------------------------------------------------
CONDENSE_PROMPT = """Rewrite the user's latest message as a standalone question, using the conversation ONLY to resolve references.
Rules:
- Replace words that point back (it, its, that one, them, which of them, uska, iski, woh, unme se) with what they refer to.
- If the message is already standalone or starts a new topic, return it EXACTLY unchanged.
- Never add details that are not needed to resolve a reference.
- Keep the user's language. Do not answer. Return ONLY the rewritten question.

Conversation:
{history}

Latest message: {question}"""


# ---------------------------------------------------------------------
# 1. Router: decide HOW to answer, and extract listing filters
# ---------------------------------------------------------------------
class Plan(BaseModel):
    route: Literal["listing_search", "knowledge"] = Field(
        description="listing_search = find/filter/list/rank/count properties by type, area, status or price; "
                    "knowledge = agency info, process, fees, policies, FAQ, or 1-2 specific property IDs like SK-101"
    )
    language: Language = Field(
        description="english; urdu = Urdu in Arabic script; roman_urdu = Urdu written in English letters (e.g. 'kya hai')"
    )
    type: Optional[Literal["House", "Apartment", "Commercial"]] = Field(None, description="only if the user mentions it")
    area: Optional[str] = Field(None, description="area as the user wrote it, e.g. 'DHA', 'Bahria', 'Gulberg', 'Karachi'")
    status: Optional[Literal["Available", "Reserved", "Sold"]] = Field(None, description="only if the user mentions it")
    min_price_crore: Optional[float] = Field(None, description="in crore; 50 lakh = 0.5")
    max_price_crore: Optional[float] = Field(None, description="in crore; 50 lakh = 0.5")
    sort: Optional[Literal["price_asc", "price_desc"]] = Field(None, description="price_asc for cheapest, price_desc for most expensive")


FILTER_FIELDS = ["type", "area", "status", "min_price_crore", "max_price_crore", "sort"]

ROUTER_PROMPT = """You route questions for Skyline Estates, a real estate agency assistant.
Choose the route and, for listing_search, fill ONLY the filters the user actually mentioned.

Question: {question}"""


# ---------------------------------------------------------------------
# 2. Answer writing (shared by both paths)
# ---------------------------------------------------------------------
class RagAnswer(BaseModel):
    found: bool = Field(description="true ONLY if the context contains the answer")
    answer: str = Field(description="short answer in the user's language; empty if found is false")
    language: Language = Field(
        description="english; urdu = Urdu in Arabic script; roman_urdu = Urdu written in English letters"
    )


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


# ---------------------------------------------------------------------
# 3. Fixed replies, chosen in code (never drift)
# ---------------------------------------------------------------------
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
