from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import BASE_DIR, get_settings
from app.rag import RAGService


logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

settings = get_settings()
rag_service = RAGService(settings)

app = FastAPI(title=settings.app_name)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8000", "http://localhost:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatTurn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    history: list[ChatTurn] = Field(default_factory=list)
    top_k: int | None = Field(default=None, ge=1, le=20)
    use_hyde: bool | None = None


class SourceResponse(BaseModel):
    title: str
    source: str
    category: str
    preview: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceResponse]
    retrieval_mode: str
    hyde_used: bool


@app.get("/api/health")
def health() -> dict:
    return rag_service.health()


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    try:
        result = rag_service.answer(
            question=payload.question,
            history=[turn.model_dump() for turn in payload.history],
            top_k=payload.top_k,
            use_hyde=payload.use_hyde,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logging.exception("RAG request failed")
        raise HTTPException(status_code=500, detail="RAG request failed.") from exc

    return ChatResponse(
        answer=result.answer,
        sources=[SourceResponse(**source.__dict__) for source in result.sources],
        retrieval_mode=result.retrieval_mode,
        hyde_used=result.hyde_used,
    )


@app.post("/api/chat/stream")
def chat_stream(payload: ChatRequest) -> StreamingResponse:
    def event_stream():
        try:
            for event in rag_service.stream_answer(
                question=payload.question,
                history=[turn.model_dump() for turn in payload.history],
                top_k=payload.top_k,
                use_hyde=payload.use_hyde,
            ):
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            yield json.dumps(
                {"type": "error", "detail": str(exc)},
                ensure_ascii=False,
            ) + "\n"
        except Exception:
            logging.exception("Streaming RAG request failed")
            yield json.dumps(
                {"type": "error", "detail": "RAG request failed."},
                ensure_ascii=False,
            ) + "\n"

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson; charset=utf-8",
    )


static_dir = Path(BASE_DIR / "static")
app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
