"""The golden set, shared by eval.py (full pipeline) and retrieval_eval.py (retrieval only).

Keys:
  q         the user's message
  route     expected router path ("knowledge" / "listing_search"); omitted = not checked
  expect    chunk / listing IDs that must be retrieved
  found     must the bot answer (True) or refuse (False)?
  contains  words the answer must include
  language  expected reply language
  history   fixed prior turns [(user, bot), ...] for multi-turn cases
"""

CASES = [
    # --- single facts ---
    {"q": "What is the price of SK-101?", "route": "knowledge", "expect": ["listing:SK-101"], "found": True, "contains": ["8.5"]},
    {"q": "Is SK-101 negotiable?", "route": "knowledge", "expect": ["listing:SK-101"], "found": True, "contains": ["cash"]},
    {"q": "Can I pay in installments?", "route": "knowledge", "expect": ["frequently-asked-questions#0"], "found": True, "contains": ["25%"]},
    {"q": "How much commission do you charge?", "route": "knowledge", "expect": ["fees-and-policies#0"], "found": True, "contains": ["1%"]},
    {"q": "When is your office open?", "route": "knowledge", "expect": ["about-us#0"], "found": True, "contains": ["10"]},
    {"q": "Can I get my token back if I change my mind?", "route": "knowledge", "expect": ["fees-and-policies#0"], "found": True, "contains": ["forfeit"]},
    {"q": "How long does the transfer take?", "route": "knowledge", "expect": ["buying-process#4"], "found": True, "contains": ["30"]},
    {"q": "Is SK-105 still available?", "route": "knowledge", "expect": ["listing:SK-105"], "found": True, "contains": ["sold"]},
    {"q": "Can I visit a property on Sunday?", "route": "knowledge", "expect": ["buying-process#2"], "found": True, "contains": ["weekend"]},
    # --- language ---
    {"q": "SK-104 ki qeemat kya hai?", "route": "knowledge", "expect": ["listing:SK-104"], "found": True, "contains": ["12"], "language": "roman_urdu"},
    {"q": "ghar ki qeemat kya hai SK-104 ki?", "route": "knowledge", "expect": ["listing:SK-104"], "found": True, "contains": ["12"], "language": "roman_urdu"},
    # --- multi-item (need several listings at once) ---
    {"q": "What's the difference between SK-101 and SK-102?", "route": "knowledge", "expect": ["listing:SK-101", "listing:SK-102"], "found": True, "contains": ["8.5", "4.2"]},
    {"q": "Which properties are in Bahria Town?", "route": "listing_search", "expect": ["listing:SK-103", "listing:SK-105"], "found": True, "contains": ["SK-103", "SK-105"]},
    # --- aggregate (need ALL listings checked -> exact filter, not similarity) ---
    {"q": "What's the cheapest available house?", "route": "listing_search", "expect": ["listing:SK-102"], "found": True, "contains": ["SK-102"]},
    {"q": "Which available houses are under 5 crore?", "route": "listing_search", "expect": ["listing:SK-102"], "found": True, "contains": ["SK-102"]},
    # --- keyword-heavy: rare exact terms where BM25 should help (v13) ---
    # Features live only in listing notes; listings.py can't filter on them, so the right route is knowledge.
    {"q": "Which property has a basement?", "route": "knowledge", "expect": ["listing:SK-101"], "found": True, "contains": ["SK-101"]},
    {"q": "Is there a property with dedicated parking?", "route": "knowledge", "expect": ["listing:SK-104"], "found": True, "contains": ["SK-104"]},
    {"q": "Do you provide video tours?", "route": "knowledge", "expect": ["frequently-asked-questions#1"], "found": True, "contains": ["video"]},
    {"q": "How quickly do you shortlist properties?", "route": "knowledge", "expect": ["buying-process#1"], "found": True, "contains": ["48"]},
    {"q": "SK-102 ka size kitna hai?", "route": "knowledge", "expect": ["listing:SK-102"], "found": True, "contains": ["10"], "language": "roman_urdu"},
    # --- should refuse ---
    {"q": "Do you have properties in Karachi?", "found": False},
    {"q": "Karachi mein koi property hai?", "found": False, "language": "roman_urdu"},
    {"q": "What about its price?", "found": False},
    {"q": "Do you sell cars?", "found": False},
    {"q": "SK-999 ki price kya hai?", "found": False, "language": "roman_urdu"},

    # --- conversation memory (fixed history -> deterministic, no extra calls) ---
    {"q": "Is it negotiable?", "route": "knowledge", "expect": ["listing:SK-101"], "found": True, "contains": ["cash"],
     "history": [("What is the price of SK-101?", "SK-101 is priced at 8.5 Crore PKR.")]},
    {"q": "What is its price?", "expect": ["listing:SK-104"], "found": True, "contains": ["12"],
     "history": [("Tell me about SK-104", "SK-104 is a commercial property in Gulberg III, suitable for offices or a showroom.")]},
    {"q": "kya iski qeemat kam ho sakti hai?", "expect": ["listing:SK-101"], "found": True, "language": "roman_urdu",
     "history": [("SK-101 ki qeemat kya hai?", "SK-101 ki qeemat 8.5 Crore PKR hai.")]},
    # Route not checked: resolved IDs (knowledge) or an area filter (listing_search) are both reasonable.
    # Product decision: the answer must say WHY neither is available (sold / reserved), not just "no match".
    {"q": "Which of them is available?", "expect": ["listing:SK-103", "listing:SK-105"], "found": True, "contains": ["sold", "reserved"],
     "history": [("Which properties are in Bahria Town?", "SK-103 (Apartment, 1.6 Crore, Reserved) and SK-105 (House, 1.9 Crore, Sold).")]},
    # --- context bleeding: a NEW topic must not inherit the old one ---
    {"q": "How much commission do you charge?", "route": "knowledge", "expect": ["fees-and-policies#0"], "found": True, "contains": ["1%"],
     "history": [("What is the price of SK-101?", "SK-101 is priced at 8.5 Crore PKR.")]},
    {"q": "Do you sell cars?", "found": False,
     "history": [("What is the price of SK-101?", "SK-101 is priced at 8.5 Crore PKR.")]},
]
