"""Structure-aware document building.

Two kinds of data, two different treatments:
  1. Handbook (prose: policies, process, FAQ) -> one chunk per SEMANTIC UNIT
     (a section, a single step, or a single Q&A), always prefixed with its heading.
  2. Listings (structured data) -> one Document per property, built from listings.csv,
     which is the single source of truth. The PDF's listings table is NOT indexed,
     so the same facts never exist in two places.
Every chunk gets a stable `id` so the eval can check retrieval precisely.
"""
import csv
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

SECTION_SPLIT = re.compile(r"\n(?=\d+\. )")      # a new line starting "2. Buying Process"
HEADING = re.compile(r"^\d+\. ")
ITEM_START = re.compile(r"^(Step \d+:|Q:)")       # list-like units inside a section
SKIP_SECTIONS = {"current-listings"}              # lives in listings.csv instead


def slugify(heading: str) -> str:
    name = HEADING.sub("", heading).lower()
    return re.sub(r"[^a-z0-9]+", "-", name).strip("-")


def split_items(lines: list[str]) -> list[str]:
    """Group lines into units. A new unit starts at 'Step N:' or 'Q:'.
    Wrapped continuation lines stay with their unit. No markers -> one unit."""
    items, current = [], []
    for line in lines:
        if ITEM_START.match(line) and current:
            items.append(current)
            current = []
        current.append(line)
    if current:
        items.append(current)
    return ["\n".join(i) for i in items]


def handbook_chunks_from_text(text: str, source: str, max_size: int = 800) -> list[Document]:
    # Safety net: only splits a unit if it is unusually long
    splitter = RecursiveCharacterTextSplitter(chunk_size=max_size, chunk_overlap=0)
    docs = []
    for section in SECTION_SPLIT.split(text):
        lines = [l.strip() for l in section.strip().splitlines() if l.strip()]
        if not lines or not HEADING.match(lines[0]):
            continue                                   # title / junk before section 1
        heading, body = lines[0], lines[1:]
        slug = slugify(heading)
        if slug in SKIP_SECTIONS:
            continue
        for i, item in enumerate(split_items(body)):
            for j, piece in enumerate(splitter.split_text(item)):
                chunk_id = f"{slug}#{i}" + (f".{j}" if j else "")
                docs.append(Document(
                    page_content=f"{heading}\n{piece}",   # heading keeps context
                    metadata={"id": chunk_id, "doc_type": "handbook",
                              "section": heading, "source": source},
                ))
    return docs


def load_handbook(path: Path) -> list[Document]:
    from langchain_community.document_loaders import PyPDFLoader
    pages = PyPDFLoader(str(path)).load()
    return handbook_chunks_from_text("\n".join(p.page_content for p in pages), path.name)


def load_listings(path: Path) -> list[Document]:
    docs = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            text = (f"Property {row['id']}: {row['type']} in {row['area']}, size {row['size']}, "
                    f"price {row['price_crore']} Crore PKR, status {row['status']}. {row['notes']}").strip()
            docs.append(Document(
                page_content=text,
                metadata={"id": f"listing:{row['id']}", "doc_type": "listing",
                          "property_id": row["id"], "area": row["area"], "type": row["type"],
                          "price_crore": float(row["price_crore"]), "status": row["status"],
                          "source": path.name},
            ))
    return docs


def build_documents(handbook_file: Path, listings_file: Path) -> list[Document]:
    return load_handbook(handbook_file) + load_listings(listings_file)


if __name__ == "__main__":
    # python -m src.chunker   -> print every indexed unit with its ID (no API calls)
    from src.config import load_settings
    settings = load_settings()
    for d in build_documents(settings.handbook_file, settings.listings_file):
        print(f"\n[{d.metadata['id']}]\n{d.page_content}")