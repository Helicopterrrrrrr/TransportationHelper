from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


LOGGER = logging.getLogger("build_vector_db")
BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class BuildConfig:
    docs_dir: Path
    persist_dir: Path
    cache_dir: Path
    collection_name: str
    model_id: str
    local_model_dir: Path
    embedding_batch_size: int
    chunk_size: int
    chunk_overlap: int
    normalize_embeddings: bool
    rebuild: bool


class SentenceTransformerEmbeddingFunction:
    """LangChain-compatible embedding wrapper around SentenceTransformer."""

    DEFAULT_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

    def __init__(
        self,
        model_path: str,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        query_instruction: str | None = None,
    ) -> None:
        self.model_path = model_path
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.query_instruction = query_instruction

        import torch
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer_kwargs = {"padding_side": "right"}
        model_kwargs: dict[str, object] = {}

        if device == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            model_kwargs["dtype"] = dtype

        self.model = SentenceTransformer(
            model_name_or_path=model_path,
            model_kwargs=model_kwargs,
            tokenizer_kwargs=tokenizer_kwargs,
            trust_remote_code=True,
        )
        self.model.max_seq_length = 512
        if device == "cuda":
            self.model = self.model.to(device)

        LOGGER.info("Loaded embedding model from %s on %s", model_path, device)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        texts = [self._prepare_text(text) for text in texts]
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        text = self._prepare_text(text)
        if self.query_instruction:
            text = f"{self.query_instruction}{text}"
        embeddings = self.model.encode(
            [text],
            batch_size=1,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embeddings[0].tolist()

    @staticmethod
    def _prepare_text(text: str) -> str:
        return text.strip().replace("\u0000", "")


def parse_args() -> BuildConfig:
    parser = argparse.ArgumentParser(description="Build persistent Chroma vector DB for Markdown docs.")
    parser.add_argument("--docs-dir", default=str(BASE_DIR / "docs"))
    parser.add_argument("--persist-dir", default=str(BASE_DIR / "data" / "chroma_db"))
    parser.add_argument("--cache-dir", default=str(BASE_DIR / "data" / "model_cache"))
    parser.add_argument("--collection-name", default="rag_knowledge_base")
    parser.add_argument("--model-id", default="AI-ModelScope/bge-small-zh-v1.5")
    parser.add_argument("--local-model-dir", default=str(BASE_DIR / "data" / "model_cache" / "bge-small-zh-v1.5"))
    parser.add_argument("--embedding-batch-size", type=int, default=24)
    parser.add_argument("--chunk-size", type=int, default=600)
    parser.add_argument("--chunk-overlap", type=int, default=100)
    parser.add_argument("--disable-normalize", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    return BuildConfig(
        docs_dir=Path(args.docs_dir),
        persist_dir=Path(args.persist_dir),
        cache_dir=Path(args.cache_dir),
        collection_name=args.collection_name,
        model_id=args.model_id,
        local_model_dir=Path(args.local_model_dir),
        embedding_batch_size=args.embedding_batch_size,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        normalize_embeddings=not args.disable_normalize,
        rebuild=args.rebuild,
    )


def ensure_model_downloaded(model_id: str, local_model_dir: Path, cache_dir: Path) -> Path:
    if local_model_dir.exists() and any(local_model_dir.iterdir()):
        LOGGER.info("Using existing local model at %s", local_model_dir)
        return local_model_dir

    cache_dir.mkdir(parents=True, exist_ok=True)

    from modelscope import snapshot_download

    LOGGER.info("Downloading %s from ModelScope...", model_id)
    downloaded_dir = Path(
        snapshot_download(
            model_id=model_id,
            cache_dir=str(cache_dir),
            revision="master",
        )
    )
    LOGGER.info("Model available at %s", downloaded_dir)
    return downloaded_dir


def load_markdown_documents(docs_dir: Path) -> list[Document]:
    from langchain_community.document_loaders import TextLoader

    doc_paths = sorted(docs_dir.rglob("*.md"))
    if not doc_paths:
        raise FileNotFoundError(f"No markdown documents found under {docs_dir}")

    documents: list[Document] = []
    for path in doc_paths:
        loader = TextLoader(str(path), encoding="utf-8")
        loaded = loader.load()
        relative_path = path.relative_to(docs_dir)
        for doc in loaded:
            doc.metadata.update(
                {
                    "source": str(path),
                    "relative_source": str(relative_path),
                    "category": relative_path.parts[0] if relative_path.parts else "unknown",
                    "filename": path.name,
                    "document_name": path.name,
                    "source_name": path.name,
                }
            )
            documents.append(doc)

    LOGGER.info("Loaded %s markdown files", len(documents))
    return documents


def split_markdown_documents(
    documents: Sequence[Document],
    chunk_size: int,
    chunk_overlap: int,
) -> list[Document]:
    from langchain_core.documents import Document
    from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

    headers_to_split_on = [
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
        ("####", "h4"),
    ]
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False,
    )
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n#### ", "\n1. ", "\n2. ", "\n3. ", "\n\n", "\n", "。", "；", "，", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )

    all_chunks: list[Document] = []
    for doc in documents:
        header_docs = markdown_splitter.split_text(doc.page_content)
        if not header_docs:
            header_docs = [Document(page_content=doc.page_content, metadata={})]

        for index, header_doc in enumerate(header_docs):
            merged_metadata = dict(doc.metadata)
            merged_metadata.update(header_doc.metadata)
            sub_doc = Document(page_content=header_doc.page_content, metadata=merged_metadata)
            split_docs = recursive_splitter.split_documents([sub_doc])
            for chunk_idx, chunk in enumerate(split_docs):
                chunk.metadata["header_chunk_index"] = index
                chunk.metadata["chunk_index"] = chunk_idx
                chunk.metadata["doc_id"] = stable_document_id(
                    chunk.metadata["relative_source"],
                    index,
                    chunk_idx,
                    chunk.page_content,
                )
                all_chunks.append(chunk)

    LOGGER.info("Created %s chunks from %s source documents", len(all_chunks), len(documents))
    return all_chunks


def stable_document_id(relative_source: str, header_chunk_index: int, chunk_index: int, content: str) -> str:
    digest = hashlib.sha1(content.encode("utf-8")).hexdigest()[:16]
    return f"{relative_source}::{header_chunk_index}::{chunk_index}::{digest}"


def build_vector_store(config: BuildConfig, model_id: str) -> tuple[dict[str, int | str | float], SentenceTransformerEmbeddingFunction]:
    from langchain_community.vectorstores import Chroma

    if config.rebuild and config.persist_dir.exists():
        LOGGER.info("Removing existing vector database at %s", config.persist_dir)
        shutil.rmtree(config.persist_dir)

    model_dir = ensure_model_downloaded(model_id, config.local_model_dir, config.cache_dir)

    source_documents = load_markdown_documents(config.docs_dir)
    chunks = split_markdown_documents(
        source_documents,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )

    embeddings = SentenceTransformerEmbeddingFunction(
        model_path=str(model_dir),
        batch_size=config.embedding_batch_size,
        normalize_embeddings=config.normalize_embeddings,
        query_instruction=SentenceTransformerEmbeddingFunction.DEFAULT_QUERY_INSTRUCTION,
    )

    config.persist_dir.mkdir(parents=True, exist_ok=True)
    vector_store = Chroma(
        collection_name=config.collection_name,
        embedding_function=embeddings,
        persist_directory=str(config.persist_dir),
    )

    batch_size = 256
    total_batches = math.ceil(len(chunks) / batch_size)
    from tqdm import tqdm

    for batch_index in tqdm(range(total_batches), desc="Writing Chroma batches"):
        start = batch_index * batch_size
        end = min((batch_index + 1) * batch_size, len(chunks))
        batch_docs = chunks[start:end]
        vector_store.add_documents(
            documents=batch_docs,
            ids=[doc.metadata["doc_id"] for doc in batch_docs],
        )

    vector_store.persist()

    summary = {
        "documents": len(source_documents),
        "chunks": len(chunks),
        "collection_name": config.collection_name,
        "persist_directory": str(config.persist_dir),
        "model_directory": str(model_dir),
    }
    write_build_manifest(config, summary)
    LOGGER.info("Vector database build complete: %s", json.dumps(summary, ensure_ascii=False, indent=2))
    return summary, embeddings


def write_build_manifest(config: BuildConfig, summary: dict[str, int | str | float]) -> None:
    manifest = {
        **summary,
        "docs_dir": str(config.docs_dir),
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "embedding_batch_size": config.embedding_batch_size,
        "normalize_embeddings": config.normalize_embeddings,
        "source_field": "source_name",
        "query_instruction": SentenceTransformerEmbeddingFunction.DEFAULT_QUERY_INSTRUCTION,
    }
    manifest_path = config.persist_dir / "build_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def verify_vector_store(config: BuildConfig, embeddings: SentenceTransformerEmbeddingFunction) -> None:
    from langchain_community.vectorstores import Chroma

    vector_store = Chroma(
        collection_name=config.collection_name,
        embedding_function=embeddings,
        persist_directory=str(config.persist_dir),
    )
    query = "旅客自愿退票和变更规则是什么？"
    results = vector_store.similarity_search(query, k=3)
    if not results:
        raise RuntimeError("Vector store verification failed: no retrieval results returned.")

    LOGGER.info("Verification query returned %s results", len(results))
    for idx, doc in enumerate(results, start=1):
        LOGGER.info(
            "Top %s source_name=%s preview=%s",
            idx,
            doc.metadata.get("source_name"),
            doc.page_content[:120].replace("\n", " "),
        )


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def main() -> None:
    configure_logging()
    config = parse_args()
    summary, embeddings = build_vector_store(config, model_id=config.model_id)
    verify_vector_store(config, embeddings=embeddings)


if __name__ == "__main__":
    main()
