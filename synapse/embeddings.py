"""Ollama embeddings client.

Uses /api/embed endpoint. Designed for nomic-embed-text but works with any
Ollama embedding model.
"""

from __future__ import annotations

import os
from typing import Iterable

import httpx

DEFAULT_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_MODEL = os.getenv("SYNAPSE_EMBED_MODEL", "nomic-embed-text")


class OllamaEmbedder:
    def __init__(self, base_url: str = DEFAULT_BASE_URL, model: str = DEFAULT_MODEL,
                 timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._client = httpx.Client(timeout=timeout)

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        # Ollama /api/embed accepts list input
        resp = self._client.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model, "input": texts},
        )
        resp.raise_for_status()
        data = resp.json()
        return data["embeddings"]

    def health(self) -> bool:
        try:
            r = self._client.get(f"{self.base_url}/", timeout=5.0)
            return r.status_code == 200
        except Exception:
            return False

    def close(self) -> None:
        self._client.close()
