"""Orchestrator tests: planning + fail-fast + GPU lease serialization."""

from __future__ import annotations

import asyncio

import pytest

from lais.app.orchestrator import GpuLease, Orchestrator
from lais.core.errors import InsufficientMemory
from lais.core.models import MemoryBudget, OffloadStrategy

from test_estimator import QWEN3_CODER_30B


class FakeMetrics:
    """A MetricsProvider that returns a fixed budget (for deterministic tests)."""

    def __init__(self, budget: MemoryBudget) -> None:
        self._budget = budget

    def snapshot(self) -> MemoryBudget:
        return self._budget


def _budget(vram_free: float, ram_free: float) -> MemoryBudget:
    return MemoryBudget(
        total_vram_gib=8.0,
        free_vram_gib=vram_free,
        total_ram_gib=32.0,
        free_ram_gib=ram_free,
    )


def test_plan_code_picks_moe_offload_on_8gb() -> None:
    orch = Orchestrator(FakeMetrics(_budget(vram_free=8, ram_free=28)))
    plan = orch.plan_code(QWEN3_CODER_30B, ctx_len=8192)
    assert plan.strategy is OffloadStrategy.MOE_CPU_EXPERTS


def test_plan_code_fails_fast_when_infeasible() -> None:
    orch = Orchestrator(FakeMetrics(_budget(vram_free=8, ram_free=4)))
    with pytest.raises(InsufficientMemory) as ei:
        orch.plan_code(QWEN3_CODER_30B, ctx_len=8192)
    assert ei.value.needed_gb > ei.value.available_gb


async def test_gpu_lease_serializes_access() -> None:
    lease = GpuLease()
    order: list[str] = []

    async def worker(tag: str, hold: float) -> None:
        async with lease.acquire():
            order.append(f"{tag}-start")
            await asyncio.sleep(hold)
            order.append(f"{tag}-end")

    await asyncio.gather(worker("a", 0.05), worker("b", 0.01))
    # Whoever starts first must fully finish before the other starts.
    assert order in (
        ["a-start", "a-end", "b-start", "b-end"],
        ["b-start", "b-end", "a-start", "a-end"],
    )
