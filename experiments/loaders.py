#laoder in langchain
from langchain_community.document_loaders import (
    PyPDFLoader, TextLoader, WebBaseLoader, DirectoryLoader
)

def show(name, docs):
    print(f"\n=== {name}: {len(docs)} documents ===")
    d = docs[0]
    print("CONTENT:", d.page_content[:300])
    print("METADATA:", d.metadata)

show("PDF", PyPDFLoader("data/sample.pdf").load())
show("TXT", TextLoader("data/notes.txt", encoding="utf-8").load())
show("WEB", WebBaseLoader("https://www.anthropic.com/news/contextual-retrieval").load())
show("DIR", DirectoryLoader("data/", glob="**/*.txt", loader_cls=TextLoader).load())

#chunking in langchain
from langchain_text_splitters import RecursiveCharacterTextSplitter

pages = PyPDFLoader("data/sample.pdf").load()
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=50)
chunks = splitter.split_documents(pages)

# print(f"\n{len(pages)} pages -> {len(chunks)} chunks")
# for i, c in enumerate(chunks):
#     print(f"\n--- chunk {i} (page {c.metadata['page_label']}, {len(c.page_content)} chars) ---")
#     print(c.page_content)
import re
full_text = "\n".join(p.page_content for p in pages)
sections = re.split(r"\n(?=\d\. )", full_text)
for i, s in enumerate(sections):
    print(f"\n--- section {i} ({len(s)} chars) ---\n{s}")