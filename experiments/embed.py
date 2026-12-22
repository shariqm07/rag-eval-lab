from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from chunker import chunk_pdf

load_dotenv()  # reads GOOGLE_API_KEY from .env

# 1. Embedding model
emb = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# See what an embedding looks like
v = emb.embed_query("price of a house in DHA")
print(f"Embedding: {len(v)} numbers -> {v[:5]}")

# 2. Embed all chunks and store them
chunks = chunk_pdf("data/sample.pdf")
db = InMemoryVectorStore.from_documents(chunks, emb)
print(f"Stored {len(chunks)} chunks\n")

# 3. Test retrieval
questions = [
    "What is the price of SK-101?",
    "When is your office open?",
    "Can I pay in installments?",
    "How much commission do you charge?",
    "Do you have properties in Karachi?",   # not in the data
]
for q in questions:
    print(f"Q: {q}")
    for doc, score in db.similarity_search_with_score(q, k=2):
        print(f"   {score:.3f} | {doc.metadata['section']} (part {doc.metadata['part']})")
    print()