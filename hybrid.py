"""Hybrid retrieval: keyword search (BM25) + vector search, merged with Reciprocal Rank Fusion.

Why both?
  - Vector search matches MEANING ("token refund" ~ "token is forfeited") but is weak on exact strings.
  - BM25 matches exact WORDS ("SK-101", "Bahria") but misses synonyms ("Sunday" vs "weekends").
RRF merges the two ranked lists using only RANK positions, so their different score scales don't matter.

BM25 is written by hand here (about 30 lines) so you can see exactly how it works.
"""
import math
import re
from collections import Counter

# keeps IDs like "sk-101" as one token
TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

# Words that appear everywhere carry no signal for keyword matching (English + common Roman Urdu)
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "be", "of", "to", "in", "on", "at", "for", "and", "or",
    "do", "does", "you", "your", "we", "our", "i", "me", "my", "it", "its", "this", "that", "with",
    "what", "which", "how", "can", "much", "any", "have", "has", "there", "still", "about", "from",
    "ki", "ka", "ke", "kya", "hai", "hain", "mein", "se", "ko", "aur", "koi", "ye", "yeh", "woh",
}


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, docs, k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.tfs = [Counter(tokenize(d.page_content)) for d in docs]   # term counts per doc
        self.lengths = [sum(tf.values()) for tf in self.tfs]
        self.avg_len = sum(self.lengths) / len(self.lengths)
        n = len(docs)
        df = Counter(term for tf in self.tfs for term in tf)            # how many docs contain each term
        # rare terms (like "sk-101") get a high weight, common ones ("the", "property") a low one
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def score(self, query: str) -> list[float]:
        terms = tokenize(query)
        scores = []
        for tf, length in zip(self.tfs, self.lengths):
            s = 0.0
            for t in terms:
                f = tf.get(t, 0)
                if f:
                    # term frequency, saturated (k1) and normalised for document length (b)
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / self.avg_len))
            scores.append(s)
        return scores

    def search(self, query: str, k: int):
        scores = self.score(query)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.docs[i] for i in ranked[:k] if scores[i] > 0]   # no keyword match -> not returned


def rrf(result_lists, key, c: int = 60):
    """Reciprocal Rank Fusion: score = sum of 1 / (c + rank) across lists.
    A doc ranked high in BOTH lists wins; a doc high in just one still gets in."""
    scores, items = {}, {}
    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            item_id = key(item)
            items[item_id] = item
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (c + rank)
    return [items[i] for i in sorted(scores, key=scores.get, reverse=True)]