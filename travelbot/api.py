"""FastAPI server: a small chat page at / and a JSON API at /chat."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .rag import TravelRAG

app = FastAPI(title="India Travel RAG Chatbot", version="2.0.0")
INDEX_HTML = (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def get_rag() -> TravelRAG:
    return TravelRAG()


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(5, ge=1, le=10)


class Source(BaseModel):
    name: str
    city: str
    state: str
    type: str
    rating: float
    entrance_fee_inr: int
    score: float


class ChatResponse(BaseModel):
    answer: str
    mode: str
    filters: dict
    sources: list[Source]


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return INDEX_HTML


@app.get("/health")
def health() -> dict:
    rag = get_rag()
    return {"status": "ok", "places": len(rag.places), "llm_configured": rag.llm is not None}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    ans = get_rag().ask(req.message, k=req.top_k)
    return ChatResponse(
        answer=ans.text,
        mode=ans.mode,
        filters=ans.filters,
        sources=[
            Source(
                name=r.place.name, city=r.place.city, state=r.place.state, type=r.place.type,
                rating=r.place.rating, entrance_fee_inr=r.place.entrance_fee_inr, score=round(r.score, 4),
            )
            for r in ans.sources
        ],
    )
