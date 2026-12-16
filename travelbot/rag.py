"""Retrieval-augmented answering: retrieve matching places, then let the LLM answer from them only."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from .data import Place, load_places
from .llm import LLMClient, LLMConfig
from .retriever import HybridRetriever, Result

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a travel assistant for places in India.
Answer ONLY from the numbered places in the context. Cite them like [1] or [2].
If the context does not contain the answer, say you don't have that information.
Keep answers short and practical: what the place is, where it is, entry fee, best time, time needed.
Do not invent opening hours, prices, history or directions that are not in the context."""


@dataclass
class Answer:
    text: str
    sources: list[Result]
    mode: str  # "llm" when the LLM wrote the answer, "retrieval-only" otherwise
    filters: dict


def build_context(results: list[Result]) -> str:
    return "\n".join(f"[{i}] {r.place.summary()}" for i, r in enumerate(results, start=1))


def retrieval_only_answer(query: str, results: list[Result], relaxed: list[str] | None = None) -> str:
    if not results:
        return "I couldn't find any places in my dataset that match that question."
    lines = []
    if relaxed:
        lines.append(f"No place in my dataset matches everything you asked for (relaxed: {', '.join(relaxed)}).")
    lines.append("Here are the closest matches from my dataset of Indian tourist places:")
    lines += [f"[{i}] {r.place.summary()}" for i, r in enumerate(results, start=1)]
    return "\n".join(lines)


class TravelRAG:
    def __init__(self, places: list[Place] | None = None, llm: LLMClient | None = None):
        self.places = places if places is not None else load_places()
        self.retriever = HybridRetriever(self.places)
        if llm is None:
            config = LLMConfig.from_env()
            llm = LLMClient(config) if config else None
        self.llm = llm

    def ask(self, query: str, k: int = 5) -> Answer:
        results, filters = self.retriever.search(query, k=k)
        if self.llm is None or not results:
            return Answer(retrieval_only_answer(query, results, filters.relaxed), results, "retrieval-only", filters.describe())
        note = ""
        if filters.relaxed:
            note = ("\nNote: no place in the dataset matched every condition in the question, so these "
                    f"conditions were relaxed: {', '.join(filters.relaxed)}. Say so in the answer.\n")
        user = f"Context:\n{build_context(results)}\n{note}\nQuestion: {query}"
        try:
            text = self.llm.complete(SYSTEM_PROMPT, user)
            return Answer(text, results, "llm", filters.describe())
        except Exception:  # network error, bad key, rate limit: still give the user something useful
            log.exception("LLM call failed; falling back to retrieval-only answer")
            return Answer(retrieval_only_answer(query, results, filters.relaxed), results, "retrieval-only", filters.describe())
