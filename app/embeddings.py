from __future__ import annotations

import logging
import sys
from importlib.util import find_spec
from pathlib import Path

from langchain_core.embeddings import Embeddings

from app.config import Settings


LOGGER = logging.getLogger(__name__)


def local_embedding_dependencies_available() -> bool:
    return find_spec("torch") is not None and find_spec("sentence_transformers") is not None


def create_embedding_function(settings: Settings) -> Embeddings:
    provider = settings.embedding_provider.strip().lower()
    if provider != "local":
        raise RuntimeError("Only local embedding mode is configured for this project.")

    return LocalSentenceTransformerEmbeddingFunction(
        model_path=settings.embedding_model_dir,
        batch_size=settings.embedding_batch_size,
        max_seq_length=settings.embedding_max_seq_length,
        query_instruction=settings.embedding_query_instruction,
        normalize_embeddings=settings.normalize_embeddings,
    )


class LocalSentenceTransformerEmbeddingFunction(Embeddings):
    """LangChain embedding adapter for local sentence-transformers models."""

    def __init__(
        self,
        model_path: str | Path,
        batch_size: int = 32,
        max_seq_length: int = 512,
        query_instruction: str = "",
        normalize_embeddings: bool = True,
    ) -> None:
        self.model_path = str(model_path)
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        self.query_instruction = query_instruction
        self.normalize_embeddings = normalize_embeddings

        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Local embedding mode requires torch and sentence-transformers. "
                f"Current Python: {sys.executable}. "
                "Install runtime dependencies with: python -m pip install -r requirements.txt"
            ) from exc

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(
            model_name_or_path=self.model_path,
            device=device,
            trust_remote_code=False,
        )
        self.model.max_seq_length = self.max_seq_length
        LOGGER.info("Loaded embedding model from %s on %s", self.model_path, device)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prepared_texts = [self._prepare_text(text) for text in texts]
        embeddings = self.model.encode(
            prepared_texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        prepared_text = self._prepare_text(text)
        if self.query_instruction and not prepared_text.startswith(self.query_instruction):
            prepared_text = f"{self.query_instruction}{prepared_text}"
        return self.embed_documents([prepared_text])[0]

    @staticmethod
    def _prepare_text(text: str) -> str:
        return text.strip().replace("\u0000", "")
