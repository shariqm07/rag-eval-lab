"""Knowledge-path retrieval: vector search, optionally fused with BM25.

Building a Retriever embeds every document (API calls), so it only happens when
create_retriever() is called, never on import.
"""
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from src.chunker import build_documents
from src.config import Settings
from src.hybrid import BM25, rrf


class Retriever:
    def __init__(self, documents: list[Document], embeddings, settings: Settings):
        self.settings = settings
        self.vectors = InMemoryVectorStore.from_documents(documents, embeddings)   # meaning
        self.bm25 = BM25(documents)                                                  # exact words

    def retrieve(self, question: str, k: int | None = None, mode: str | None = None) -> list[Document]:
        """mode overrides settings.retrieval_mode, so one run can compare both (see evals/retrieval_eval.py)."""
        k = k or self.settings.top_k
        mode = mode or self.settings.retrieval_mode
        if mode == "vector":
            return self.vectors.similarity_search(question, k=k)
        n = self.settings.candidates
        vector_hits = self.vectors.similarity_search(question, k=n)
        keyword_hits = self.bm25.search(question, k=n)
        return rrf([vector_hits, keyword_hits], key=lambda d: d.metadata["id"])[:k]


def create_retriever(settings: Settings) -> Retriever:
    documents = build_documents(settings.handbook_file, settings.listings_file)
    embeddings = GoogleGenerativeAIEmbeddings(model=settings.embedding_model)
    return Retriever(documents, embeddings, settings)
