"""Listings = structured data. Questions like "cheapest", "under 5 crore", "in Bahria"
must check EVERY record exactly, so they are answered by CODE, not by similarity search.
"""
import csv
import os

LISTINGS_FILE = os.getenv("LISTINGS_FILE", "data/listings.csv")
AREA_STOPWORDS = {"lahore", "phase", "town", "society", "block"}

_rows = None


def load_rows() -> list[dict]:
    global _rows
    if _rows is None:
        with open(LISTINGS_FILE, newline="", encoding="utf-8") as f:
            _rows = [{**r, "price_crore": float(r["price_crore"])} for r in csv.DictReader(f)]
    return _rows


def area_matches(wanted: str, actual: str) -> bool:
    """'DHA' matches 'DHA Phase 6'; 'Bahria' matches 'Bahria Town'; 'Karachi' matches nothing."""
    tokens = [t for t in wanted.lower().split() if t not in AREA_STOPWORDS]
    return all(t in actual.lower() for t in tokens) if tokens else True


def search_listings(type=None, area=None, status=None, min_price_crore=None,
                    max_price_crore=None, sort=None, limit=10):
    """Exact filter + sort over ALL listings. Returns (total_matches, top rows)."""
    def ok(r):
        if type and r["type"].lower() != type.lower():
            return False
        if area and not area_matches(area, r["area"]):
            return False
        if status and r["status"].lower() != status.lower():
            return False
        if min_price_crore is not None and r["price_crore"] < min_price_crore:
            return False
        if max_price_crore is not None and r["price_crore"] > max_price_crore:
            return False
        return True

    matched = [r for r in load_rows() if ok(r)]
    if sort in ("price_asc", "price_desc"):
        matched.sort(key=lambda r: r["price_crore"], reverse=(sort == "price_desc"))
    return len(matched), matched[:limit]


def format_results(total: int, rows: list[dict], filters: dict) -> str:
    used = {k: v for k, v in filters.items() if v is not None}
    lines = [f"Search filters: {used}",
             f"Exact database result: {total} matching properties (showing {len(rows)}"
             + (f", sorted {filters['sort']})" if filters.get("sort") else ")")]
    for r in rows:
        lines.append(f"- {r['id']}: {r['type']} in {r['area']}, {r['size']}, "
                     f"{r['price_crore']:g} Crore PKR, {r['status']}. {r['notes']}".rstrip())
    return "\n".join(lines)