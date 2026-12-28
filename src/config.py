"""Every setting in one place, read from the environment once and checked at startup.

Nothing else in src/ reads os.environ. Change a setting without editing code:
    LISTINGS_FILE=data/listings_large.csv RETRIEVAL_MODE=hybrid python -m evals.eval "note"
"""
import os
from dataclasses import dataclass, replace
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]    # the project folder, so scripts work from any directory
RETRIEVAL_MODES = ("vector", "hybrid")


@dataclass(frozen=True)
class Settings:
    handbook_file: Path
    listings_file: Path
    retrieval_mode: str = "vector"      # v13: hybrid showed no gain on this data
    top_k: int = 4                      # chunks given to the answer model
    candidates: int = 10                # each retriever proposes this many before fusion (hybrid only)
    max_turns: int = 3                  # chat turns the condense step sees
    chat_model: str = "gemini-2.5-flash"
    embedding_model: str = "models/gemini-embedding-001"

    def label(self, path: Path) -> str:
        """Short path for logs, e.g. 'data/listings.csv'."""
        try:
            return path.relative_to(ROOT).as_posix()
        except ValueError:
            return str(path)


def _path(name: str, default: str) -> Path:
    path = Path(os.getenv(name, default))
    return path if path.is_absolute() else ROOT / path


def load_settings(**overrides) -> Settings:
    """Read .env and the environment, apply overrides (handy in tests), and fail early on bad values."""
    load_dotenv(ROOT / ".env")
    settings = Settings(
        handbook_file=_path("HANDBOOK_FILE", "data/sample.pdf"),
        listings_file=_path("LISTINGS_FILE", "data/listings.csv"),
        retrieval_mode=os.getenv("RETRIEVAL_MODE", Settings.retrieval_mode),
        top_k=int(os.getenv("TOP_K", Settings.top_k)),
        chat_model=os.getenv("CHAT_MODEL", Settings.chat_model),
        embedding_model=os.getenv("EMBEDDING_MODEL", Settings.embedding_model),
    )
    settings = replace(settings, **overrides)

    if settings.retrieval_mode not in RETRIEVAL_MODES:
        raise ValueError(f"RETRIEVAL_MODE must be one of {RETRIEVAL_MODES}, got {settings.retrieval_mode!r}")
    if settings.top_k < 1:
        raise ValueError(f"TOP_K must be at least 1, got {settings.top_k}")
    for path in (settings.handbook_file, settings.listings_file):
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")
    return settings
