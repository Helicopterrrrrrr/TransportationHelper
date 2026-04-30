from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=False)


def _path_from_env(name: str, default: Path) -> Path:
    value = os.getenv(name)
    if not value:
        return default.resolve()
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = BASE_DIR / path
    return path.resolve()


def _int_from_env(name: str, default: int) -> int:
    value = os.getenv(name)
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _float_from_env(name: str, default: float) -> float:
    value = os.getenv(name)
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _bool_from_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    app_name: str = os.getenv("APP_NAME", "Travel RAG Assistant")
    deepseek_api_key: str = os.getenv("DEEPSEEK_API_KEY", "")
    deepseek_base_url: str = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    deepseek_model: str = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-pro")
    deepseek_temperature: float = _float_from_env("DEEPSEEK_TEMPERATURE", 0.1)
    request_timeout: float = _float_from_env("REQUEST_TIMEOUT_SECONDS", 90.0)

    chroma_persist_dir: Path = _path_from_env("CHROMA_PERSIST_DIR", BASE_DIR / "data" / "chroma_db")
    chroma_collection_name: str = os.getenv("CHROMA_COLLECTION_NAME", "rag_knowledge_base")

    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "local")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
    embedding_model_dir: Path = _path_from_env(
        "EMBEDDING_MODEL_DIR",
        BASE_DIR / "data" / "model_cache" / "bge-small-zh-v1.5",
    )
    embedding_batch_size: int = _int_from_env("EMBEDDING_BATCH_SIZE", 32)
    embedding_max_seq_length: int = _int_from_env("EMBEDDING_MAX_SEQ_LENGTH", 512)
    embedding_query_instruction: str = os.getenv(
        "EMBEDDING_QUERY_INSTRUCTION",
        "为这个句子生成表示以用于检索相关文章：",
    )
    normalize_embeddings: bool = _bool_from_env("NORMALIZE_EMBEDDINGS", True)
    retriever_k: int = _int_from_env("RETRIEVER_K", 5)
    retriever_max_k: int = _int_from_env("RETRIEVER_MAX_K", 20)
    retrieval_min_relevance_score: float = _float_from_env("RETRIEVAL_MIN_RELEVANCE_SCORE", 0.50)
    retrieval_min_accepted_docs: int = _int_from_env("RETRIEVAL_MIN_ACCEPTED_DOCS", 2)
    rag_enabled: bool = _bool_from_env("RAG_ENABLED", True)
    deepseek_fallback_enabled: bool = _bool_from_env("DEEPSEEK_FALLBACK_ENABLED", True)
    hyde_enabled: bool = _bool_from_env("HYDE_ENABLED", True)
    max_history_turns: int = _int_from_env("MAX_HISTORY_TURNS", 6)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
