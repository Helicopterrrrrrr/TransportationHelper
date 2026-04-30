from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from app.config import Settings
from app.embeddings import create_embedding_function, local_embedding_dependencies_available


LOGGER = logging.getLogger(__name__)

SYSTEM_PROMPT = """你是一个面向交通出行政策的中文 RAG 问答助手。
你只能依据检索上下文回答，优先给出准确、可执行的结论。
如果上下文不足以回答，直接说明目前知识库没有足够依据。
回答中不要编造文件名、条款号、金额、日期或限制条件。
涉及不同航司、铁路或不同适用场景时，先区分主体再回答。
"""

HUMAN_PROMPT = """历史对话：
{history}

检索上下文：
{context}

用户问题：{question}
"""

FALLBACK_SYSTEM_PROMPT = """你是一个中文交通出行问答助手。
当前本地知识库检索结果不足，不要引用或假装引用本地知识库。
请基于 DeepSeek 模型自身能力回答用户问题。
如果问题涉及政策、价格、日期、时效或限制条件且你不确定，请明确提示需要以承运方、铁路或官方渠道的最新规则为准。
回答要直接、可执行，并说明这是未命中知识库后的通用回答。
"""

FALLBACK_HUMAN_PROMPT = """历史对话：
{history}

用户问题：{question}
"""

HYDE_SYSTEM_PROMPT = """你是一个用于提升向量检索效果的 HyDE 查询生成器。
请根据用户问题生成一段可能出现在交通出行政策文档中的中文假想答案。
只写事实密集、便于检索的内容，不要写免责声明，不要编造具体条款号、金额、日期。
控制在 120 字以内。
"""

HYDE_HUMAN_PROMPT = """历史对话：
{history}

用户问题：{question}
"""


@dataclass(frozen=True)
class Source:
    title: str
    source: str
    category: str
    preview: str


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    sources: list[Source]
    retrieval_mode: str
    hyde_used: bool


@dataclass(frozen=True)
class RetrievalResult:
    docs: list[Document]
    sources: list[Source]
    mode: str
    hyde_used: bool


class RAGService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._vector_store: Chroma | None = None
        self._llm: ChatOpenAI | None = None
        self._prompt = ChatPromptTemplate.from_messages(
            [("system", SYSTEM_PROMPT), ("human", HUMAN_PROMPT)]
        )
        self._fallback_prompt = ChatPromptTemplate.from_messages(
            [("system", FALLBACK_SYSTEM_PROMPT), ("human", FALLBACK_HUMAN_PROMPT)]
        )
        self._hyde_prompt = ChatPromptTemplate.from_messages(
            [("system", HYDE_SYSTEM_PROMPT), ("human", HYDE_HUMAN_PROMPT)]
        )

    def answer(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        top_k: int | None = None,
        use_hyde: bool | None = None,
    ) -> AnswerResult:
        normalized_question = question.strip()
        if not normalized_question:
            raise ValueError("Question cannot be empty.")

        normalized_history = history or []
        if not self.settings.rag_enabled:
            response = self._invoke_fallback(normalized_question, normalized_history)
            return AnswerResult(
                answer=response,
                sources=[],
                retrieval_mode="deepseek_only",
                hyde_used=False,
            )

        retrieval = self._prepare_retrieval(
            normalized_question,
            normalized_history,
            top_k=top_k,
            use_hyde=use_hyde,
        )
        if retrieval.mode == "deepseek_fallback":
            response = self._invoke_fallback(normalized_question, history or [])
            return AnswerResult(
                answer=response,
                sources=[],
                retrieval_mode="deepseek_fallback",
                hyde_used=retrieval.hyde_used,
            )

        response = self._invoke_rag(normalized_question, retrieval.docs, normalized_history)
        return AnswerResult(
            answer=response,
            sources=retrieval.sources,
            retrieval_mode=retrieval.mode,
            hyde_used=retrieval.hyde_used,
        )

    def stream_answer(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        top_k: int | None = None,
        use_hyde: bool | None = None,
    ) -> Iterator[dict[str, Any]]:
        normalized_question = question.strip()
        if not normalized_question:
            raise ValueError("Question cannot be empty.")

        normalized_history = history or []
        retrieval = (
            RetrievalResult(
                docs=[],
                sources=[],
                mode="deepseek_only",
                hyde_used=False,
            )
            if not self.settings.rag_enabled
            else self._prepare_retrieval(
                normalized_question,
                normalized_history,
                top_k=top_k,
                use_hyde=use_hyde,
            )
        )
        yield {
            "type": "start",
            "retrieval_mode": retrieval.mode,
            "hyde_used": retrieval.hyde_used,
        }

        answer_parts: list[str] = []
        if self._uses_direct_deepseek(retrieval.mode):
            messages = self._fallback_prompt.format_messages(
                question=normalized_question,
                history=self._format_history(normalized_history),
            )
        else:
            messages = self._prompt.format_messages(
                question=normalized_question,
                context=self._format_documents(retrieval.docs),
                history=self._format_history(normalized_history),
            )

        for chunk in self._get_llm().stream(messages):
            content = self._chunk_content(chunk)
            if not content:
                continue
            answer_parts.append(content)
            yield {"type": "token", "content": content}

        yield {
            "type": "done",
            "answer": "".join(answer_parts).strip(),
            "sources": [source.__dict__ for source in retrieval.sources],
            "retrieval_mode": retrieval.mode,
            "hyde_used": retrieval.hyde_used,
        }

    def health(self) -> dict[str, Any]:
        manifest = self._read_manifest()
        return {
            "api_key_configured": self._api_key_configured(),
            "model": self.settings.deepseek_model,
            "chroma_persist_dir": str(self.settings.chroma_persist_dir),
            "chroma_dir_exists": self.settings.chroma_persist_dir.exists(),
            "collection_name": self.settings.chroma_collection_name,
            "embedding_provider": self.settings.embedding_provider,
            "embedding_model": self.settings.embedding_model,
            "embedding_model_dir": str(self.settings.embedding_model_dir),
            "embedding_model_dir_exists": self.settings.embedding_model_dir.exists(),
            "embedding_dependencies_available": local_embedding_dependencies_available(),
            "embedding_query_instruction": self.settings.embedding_query_instruction,
            "retriever_k": self.settings.retriever_k,
            "retriever_max_k": self.settings.retriever_max_k,
            "retrieval_min_relevance_score": self.settings.retrieval_min_relevance_score,
            "retrieval_min_accepted_docs": self.settings.retrieval_min_accepted_docs,
            "rag_enabled": self.settings.rag_enabled,
            "deepseek_fallback_enabled": self.settings.deepseek_fallback_enabled,
            "hyde_enabled": self.settings.hyde_enabled,
            "manifest": manifest,
            "warnings": self._health_warnings(manifest),
        }

    def _prepare_retrieval(
        self,
        question: str,
        history: list[dict[str, str]],
        top_k: int | None,
        use_hyde: bool | None,
    ) -> RetrievalResult:
        if not self.settings.rag_enabled:
            return RetrievalResult(
                docs=[],
                sources=[],
                mode="deepseek_only",
                hyde_used=False,
            )

        unavailable_reason = self._retrieval_unavailable_reason()
        if unavailable_reason:
            if self.settings.deepseek_fallback_enabled and self._api_key_configured():
                LOGGER.warning("Knowledge-base retrieval is unavailable; falling back to DeepSeek: %s", unavailable_reason)
                return RetrievalResult(
                    docs=[],
                    sources=[],
                    mode="deepseek_fallback",
                    hyde_used=False,
                )
            raise RuntimeError(unavailable_reason)

        hyde_used = False
        try:
            retrieval_queries, hyde_used = self._build_retrieval_queries(question, history, use_hyde)
            scored_docs = self._retrieve_mixed_relevant_documents(retrieval_queries, top_k=top_k)
        except (FileNotFoundError, RuntimeError) as exc:
            if self.settings.deepseek_fallback_enabled and self._api_key_configured():
                LOGGER.warning("Knowledge-base retrieval failed; falling back to DeepSeek: %s", exc)
                return RetrievalResult(
                    docs=[],
                    sources=[],
                    mode="deepseek_fallback",
                    hyde_used=hyde_used,
                )
            raise
        if self._should_use_fallback(scored_docs):
            return RetrievalResult(
                docs=[],
                sources=[],
                mode="deepseek_fallback",
                hyde_used=hyde_used,
            )

        docs = [doc for doc, _score in scored_docs]
        return RetrievalResult(
            docs=docs,
            sources=self._format_sources(docs),
            mode="knowledge_base",
            hyde_used=hyde_used,
        )

    def _build_retrieval_queries(
        self,
        question: str,
        history: list[dict[str, str]],
        use_hyde: bool | None,
    ) -> tuple[list[tuple[str, str]], bool]:
        queries = [("original", question)]
        hyde_enabled = self.settings.hyde_enabled if use_hyde is None else use_hyde
        if not hyde_enabled:
            return queries, False

        hypothetical_answer = self._generate_hyde_query(question, history)
        if not hypothetical_answer:
            return queries, False
        queries.append(("hyde", hypothetical_answer))
        return queries, True

    def _generate_hyde_query(self, question: str, history: list[dict[str, str]]) -> str:
        try:
            chain = self._hyde_prompt | self._get_llm() | StrOutputParser()
            return chain.invoke(
                {
                    "question": question,
                    "history": self._format_history(history),
                }
            ).strip()
        except Exception:
            # HyDE should improve recall, not make the whole request fail.
            return ""

    def _retrieve_mixed_relevant_documents(
        self,
        queries: list[tuple[str, str]],
        top_k: int | None = None,
    ) -> list[tuple[Document, float]]:
        normalized_top_k = self._normalize_top_k(top_k)
        candidates: dict[tuple[str, str], tuple[Document, float, int]] = {}

        for query_index, (_query_type, query) in enumerate(queries):
            for doc, score in self._raw_similarity_search(query, top_k=normalized_top_k):
                key = self._document_key(doc)
                current = candidates.get(key)
                if current is None or score > current[1]:
                    candidates[key] = (doc, score, query_index)

        min_score = self.settings.retrieval_min_relevance_score
        ranked = [
            (doc, score, query_index)
            for doc, score, query_index in candidates.values()
            if score >= min_score
        ]
        ranked.sort(key=lambda item: (-item[1], item[2]))
        return [(doc, score) for doc, score, _query_index in ranked[:normalized_top_k]]

    def _retrieve_relevant_documents(
        self,
        question: str,
        top_k: int | None = None,
    ) -> list[tuple[Document, float]]:
        normalized_top_k = self._normalize_top_k(top_k)
        scored_docs = self._raw_similarity_search(question, top_k=normalized_top_k)
        min_score = self.settings.retrieval_min_relevance_score
        return [(doc, score) for doc, score in scored_docs if score >= min_score]

    def _raw_similarity_search(self, question: str, top_k: int) -> list[tuple[Document, float]]:
        return self._get_vector_store().similarity_search_with_relevance_scores(
            question,
            k=top_k,
        )

    def _retrieval_unavailable_reason(self) -> str | None:
        if not local_embedding_dependencies_available():
            return (
                "Local embedding mode requires torch and sentence-transformers. "
                "Install runtime dependencies with: python -m pip install -r requirements.txt"
            )
        if not self.settings.chroma_persist_dir.exists():
            return f"Chroma vector database directory not found: {self.settings.chroma_persist_dir}"
        if not self.settings.embedding_model_dir.exists():
            return f"Embedding model directory not found: {self.settings.embedding_model_dir}"
        return None

    @classmethod
    def _document_key(cls, doc: Document) -> tuple[str, str]:
        metadata = doc.metadata or {}
        source = cls._source_value(metadata)
        chunk_id = str(
            metadata.get("chunk_id")
            or metadata.get("chunk_index")
            or metadata.get("start_index")
            or ""
        )
        content = doc.page_content.strip()
        return source, chunk_id or content[:500]

    def _normalize_top_k(self, top_k: int | None) -> int:
        default_k = max(1, self.settings.retriever_k)
        max_k = max(default_k, self.settings.retriever_max_k)
        if top_k is None:
            return min(default_k, max_k)
        return min(max(1, top_k), max_k)

    def _should_use_fallback(self, scored_docs: list[tuple[Document, float]]) -> bool:
        if not self.settings.deepseek_fallback_enabled:
            return False
        min_docs = max(1, self.settings.retrieval_min_accepted_docs)
        return len(scored_docs) < min_docs

    @staticmethod
    def _uses_direct_deepseek(retrieval_mode: str) -> bool:
        return retrieval_mode in {"deepseek_fallback", "deepseek_only"}

    def _invoke_rag(
        self,
        question: str,
        docs: list[Document],
        history: list[dict[str, str]],
    ) -> str:
        chain = self._prompt | self._get_llm() | StrOutputParser()
        response = chain.invoke(
            {
                "question": question,
                "context": self._format_documents(docs),
                "history": self._format_history(history),
            }
        )
        return response.strip()

    def _invoke_fallback(self, question: str, history: list[dict[str, str]]) -> str:
        chain = self._fallback_prompt | self._get_llm() | StrOutputParser()
        response = chain.invoke(
            {
                "question": question,
                "history": self._format_history(history),
            }
        )
        return response.strip()

    @staticmethod
    def _chunk_content(chunk: Any) -> str:
        content = getattr(chunk, "content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    parts.append(str(item.get("text") or item.get("content") or ""))
            return "".join(parts)
        return str(content) if content else ""

    def _get_vector_store(self) -> Chroma:
        if self._vector_store is not None:
            return self._vector_store
        self._validate_runtime_files()
        self._vector_store = Chroma(
            collection_name=self.settings.chroma_collection_name,
            embedding_function=create_embedding_function(self.settings),
            persist_directory=str(self.settings.chroma_persist_dir),
        )
        return self._vector_store

    def _get_llm(self) -> ChatOpenAI:
        if self._llm is not None:
            return self._llm
        if not self._api_key_configured():
            raise RuntimeError("DEEPSEEK_API_KEY is not configured.")
        self._llm = ChatOpenAI(
            api_key=self.settings.deepseek_api_key,
            base_url=self.settings.deepseek_base_url,
            model=self.settings.deepseek_model,
            temperature=self.settings.deepseek_temperature,
            timeout=self.settings.request_timeout,
        )
        return self._llm

    def _api_key_configured(self) -> bool:
        api_key = self.settings.deepseek_api_key.strip()
        if not api_key:
            return False
        placeholders = {
            "replace-with-your-deepseek-api-key",
            "your-deepseek-api-key",
        }
        return api_key not in placeholders

    def _validate_runtime_files(self) -> None:
        if not self.settings.chroma_persist_dir.exists():
            raise FileNotFoundError(f"Chroma vector database directory not found: {self.settings.chroma_persist_dir}")
        if not self.settings.embedding_model_dir.exists():
            raise FileNotFoundError(f"Embedding model directory not found: {self.settings.embedding_model_dir}")

    def _read_manifest(self) -> dict[str, Any] | None:
        manifest_path = self.settings.chroma_persist_dir / "build_manifest.json"
        if not manifest_path.exists():
            return None
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    def _health_warnings(self, manifest: dict[str, Any] | None) -> list[str]:
        warnings: list[str] = []
        if not manifest:
            if not local_embedding_dependencies_available():
                warnings.append("Local embedding dependencies are missing. Run: python -m pip install -r requirements.txt")
            return warnings
        if not local_embedding_dependencies_available():
            warnings.append("Local embedding dependencies are missing. Run: python -m pip install -r requirements.txt")
        if manifest.get("collection_name") != self.settings.chroma_collection_name:
            warnings.append("CHROMA_COLLECTION_NAME differs from build_manifest.json.")
        if manifest.get("query_instruction") != self.settings.embedding_query_instruction:
            warnings.append("EMBEDDING_QUERY_INSTRUCTION differs from build_manifest.json.")
        return warnings

    def _format_history(self, history: list[dict[str, str]]) -> str:
        if not history:
            return "无"
        lines: list[str] = []
        for turn in history[-self.settings.max_history_turns * 2 :]:
            content = turn.get("content", "").strip()
            if content:
                lines.append(f"{'用户' if turn.get('role') == 'user' else '助手'}: {content}")
        return "\n".join(lines) if lines else "无"

    @staticmethod
    def _source_value(metadata: dict[str, Any]) -> str:
        return str(
            metadata.get("relative_source")
            or metadata.get("source_name")
            or metadata.get("source")
            or metadata.get("filename")
            or "unknown"
        )

    @classmethod
    def _format_documents(cls, docs: list[Document]) -> str:
        if not docs:
            return "未检索到相关内容。"
        blocks: list[str] = []
        for index, doc in enumerate(docs, start=1):
            source = cls._source_value(doc.metadata or {})
            blocks.append(f"[{index}] {source}\n{doc.page_content.strip()}")
        return "\n\n".join(blocks)

    @classmethod
    def _format_sources(cls, docs: list[Document]) -> list[Source]:
        sources: list[Source] = []
        seen: set[tuple[str, str]] = set()
        for doc in docs:
            metadata = doc.metadata or {}
            source = cls._source_value(metadata)
            preview = doc.page_content.strip().replace("\n", " ")
            preview = preview[:180] + ("..." if len(preview) > 180 else "")
            key = (source, preview)
            if key in seen:
                continue
            seen.add(key)
            sources.append(
                Source(
                    title=str(metadata.get("filename") or Path(source).name or source or "未知来源"),
                    source=source,
                    category=str(metadata.get("category") or ""),
                    preview=preview,
                )
            )
        return sources
