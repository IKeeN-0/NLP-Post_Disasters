"""Centralized configuration, paths, environment loading, and logging setup."""

import logging
import os
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
MODEL_PATH: Path = PROJECT_ROOT / "best_svm_model.joblib"
VECTORIZER_PATH: Path = PROJECT_ROOT / "best_vectorizer.joblib"
FAISS_INDEX_DIR: Path = PROJECT_ROOT / "faiss_disaster_index"
DATASET_DIR: Path = PROJECT_ROOT / "Dataset" / "crisis_datasets_benchmarks_v1.0" / "data"
MANUALS_DIR: Path = PROJECT_ROOT / "manuals"
WEB_DIR: Path = PROJECT_ROOT / "web"

DEFAULT_GEMINI_MODEL: str = "gemini-3.5-flash-lite"
FALLBACK_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-2.5-flash",
)
DEFAULT_EMBEDDING_MODEL: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_TOP_K: int = 3
MAX_TEXT_LENGTH: int = 5000

DEFAULT_HOST: str = "127.0.0.1"
DEFAULT_PORT: int = 8000


def get_default_gemini_model() -> str:
    """Return GEMINI_MODEL from environment dynamically, falling back to DEFAULT_GEMINI_MODEL."""
    return os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL


def load_env(env_path: str | Path | None = None) -> bool:
    """Load environment variables from .env (UTF-8-sig safe) without overwriting existing vars."""
    target = Path(env_path) if env_path is not None else PROJECT_ROOT / ".env"
    if not target.is_file():
        return False

    try:
        from dotenv import load_dotenv
        return bool(load_dotenv(dotenv_path=target, override=False, encoding="utf-8-sig"))
    except ImportError:
        pass

    loaded = False
    for raw_line in target.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
            loaded = True
    return loaded


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure root logging with a clean timestamped format."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger("nlp_disaster")
