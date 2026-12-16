"""Minimal client for any OpenAI-compatible chat-completions API.

Works with OpenAI, Google Gemini (OpenAI-compatible endpoint), Groq, a local Ollama server, etc.
Configuration comes from environment variables, so no key is ever stored in the code:

    LLM_API_KEY   API key (OPENAI_API_KEY is also accepted)
    LLM_BASE_URL  default https://api.openai.com/v1
    LLM_MODEL     default gpt-4o-mini
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import httpx


@dataclass
class LLMConfig:
    api_key: str
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    timeout_s: float = 30.0

    @classmethod
    def from_env(cls) -> "LLMConfig | None":
        key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not key:
            return None
        return cls(
            api_key=key,
            base_url=os.getenv("LLM_BASE_URL", cls.base_url).rstrip("/"),
            model=os.getenv("LLM_MODEL", cls.model),
        )


class LLMClient:
    def __init__(self, config: LLMConfig, transport: httpx.BaseTransport | None = None):
        self.config = config
        self._http = httpx.Client(timeout=config.timeout_s, transport=transport)

    def complete(self, system: str, user: str) -> str:
        resp = self._http.post(
            f"{self.config.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.config.api_key}"},
            json={
                "model": self.config.model,
                "temperature": 0.2,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            },
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
