"""Live integration test against the local Ollama server.

Marked ``live``; skipped automatically if Ollama is not running so CI without a
server stays green. Run just these with:  pytest -m live
"""

from __future__ import annotations

import pytest

from lais.adapters.ollama_llm import OllamaLLM

pytestmark = pytest.mark.live


async def _require_up(llm: OllamaLLM) -> None:
    if not await llm.is_up():
        pytest.skip("Ollama server not running on 127.0.0.1:11434")


async def test_ollama_lists_qwen3_coder() -> None:
    llm = OllamaLLM()
    await _require_up(llm)
    models = await llm.list_models()
    assert any("qwen3-coder" in m for m in models), f"models present: {models}"


async def test_ollama_generates_code() -> None:
    llm = OllamaLLM()
    await _require_up(llm)
    out = await llm.generate(
        "qwen3-coder:30b",
        "Reply with ONLY this Python one-liner and nothing else: print('hello lais')",
        max_tokens=64,
    )
    assert "hello lais" in out.lower() or "print" in out.lower()
