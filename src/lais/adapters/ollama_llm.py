"""Ollama backend adapter (async, via httpx).

Talks to the local Ollama server. Used for the CODE modality with
``qwen3-coder:30b``. This is a thin, well-typed client with explicit errors.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx

from ..core.errors import BackendUnavailable


class OllamaLLM:
    """Concrete :class:`LLMBackend` for a local Ollama server."""

    def __init__(self, base_url: str = "http://127.0.0.1:11434", timeout: float = 300.0) -> None:
        self._base = base_url.rstrip("/")
        self._timeout = timeout

    async def is_up(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                r = await client.get(f"{self._base}/api/version")
                return r.status_code == 200
        except httpx.HTTPError:
            return False

    async def list_models(self) -> list[str]:
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                r = await client.get(f"{self._base}/api/tags")
                r.raise_for_status()
                data = r.json()
        except httpx.HTTPError as exc:
            raise BackendUnavailable(f"Ollama not reachable at {self._base}: {exc}") from exc
        return [m["name"] for m in data.get("models", [])]

    async def generate(self, model: str, prompt: str, *, max_tokens: int = 0) -> str:
        # num_predict = -1 means "generate until the model stops" (unlimited,
        # bounded only by the context window). 0 or negative from the caller ->
        # unlimited, since local generation has no per-token cost.
        num_predict = max_tokens if max_tokens > 0 else -1
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": num_predict},
        }
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                r = await client.post(f"{self._base}/api/generate", json=payload)
                r.raise_for_status()
                data = r.json()
        except httpx.HTTPError as exc:
            raise BackendUnavailable(f"Ollama generate failed: {exc}") from exc
        return str(data.get("response", ""))

    async def generate_stream(
        self, model: str, prompt: str, *, max_tokens: int = 0
    ) -> AsyncIterator[str]:
        """Yield generated text incrementally (Ollama stream=true, JSONL).

        ``max_tokens<=0`` -> unlimited (num_predict=-1): generate until the model
        emits its stop token, bounded only by the context window.
        """
        num_predict = max_tokens if max_tokens > 0 else -1
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": True,
            "options": {"num_predict": num_predict},
        }
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                async with client.stream("POST", f"{self._base}/api/generate", json=payload) as r:
                    r.raise_for_status()
                    async for line in r.aiter_lines():
                        if not line.strip():
                            continue
                        chunk = json.loads(line)
                        piece = chunk.get("response", "")
                        if piece:
                            yield piece
                        if chunk.get("done"):
                            return
        except httpx.HTTPError as exc:
            raise BackendUnavailable(f"Ollama stream failed: {exc}") from exc

    async def loaded_models(self) -> list[dict[str, object]]:
        """Models currently resident in memory (Ollama /api/ps)."""
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                r = await client.get(f"{self._base}/api/ps")
                r.raise_for_status()
                data = r.json()
        except httpx.HTTPError as exc:
            raise BackendUnavailable(f"Ollama ps failed: {exc}") from exc
        out: list[dict[str, object]] = []
        for m in data.get("models", []):
            size = int(m.get("size", 0))
            size_vram = int(m.get("size_vram", 0))
            out.append({
                "name": m["name"],
                "size_gib": round(size / (1024**3), 2),
                "vram_gib": round(size_vram / (1024**3), 2),
                "ram_gib": round((size - size_vram) / (1024**3), 2),
            })
        return out

    async def unload(self, model: str) -> None:
        """Free a model from memory immediately (keep_alive=0)."""
        payload = {"model": model, "prompt": "", "keep_alive": 0}
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                await client.post(f"{self._base}/api/generate", json=payload)
        except httpx.HTTPError as exc:
            raise BackendUnavailable(f"Ollama unload failed: {exc}") from exc
