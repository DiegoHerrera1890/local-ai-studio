"""Port for a code/text LLM backend."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class LLMBackend(Protocol):
    """A local LLM that can list models and generate completions."""

    async def is_up(self) -> bool:
        ...

    async def list_models(self) -> list[str]:
        ...

    async def generate(self, model: str, prompt: str, *, max_tokens: int = 512) -> str:
        ...
