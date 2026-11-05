"""Orchestrator: turns a request into an OOM-safe run plan and serializes GPU use.

Responsibilities:
* Take a live memory snapshot (MetricsProvider).
* Estimate the job footprint (estimator) and decide a plan (policy).
* Refuse infeasible jobs *before* loading (raise InsufficientMemory).
* Guarantee that only one heavy model holds VRAM at a time (GpuLease), so an
  image job and a video job never collide on the 8 GB GPU.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from collections.abc import AsyncIterator

from ..core import estimator, policy
from ..core.errors import InsufficientMemory
from ..core.models import MemoryBudget, ModelSpec, OffloadPlan
from ..ports.metrics import MetricsProvider


class GpuLease:
    """A single-holder async lock representing exclusive use of the GPU."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()

    @property
    def busy(self) -> bool:
        return self._lock.locked()

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[None]:
        await self._lock.acquire()
        try:
            yield
        finally:
            self._lock.release()


class Orchestrator:
    def __init__(self, metrics: MetricsProvider) -> None:
        self._metrics = metrics
        self._lease = GpuLease()

    @property
    def lease(self) -> GpuLease:
        return self._lease

    def budget(self) -> MemoryBudget:
        return self._metrics.snapshot()

    # --- planning (pure decision, no GPU held) -----------------------------

    def plan_code(self, spec: ModelSpec, ctx_len: int, *, kv_dtype_bytes: int = 2) -> OffloadPlan:
        budget = self._metrics.snapshot()
        est = estimator.estimate_llm(spec, ctx_len, kv_dtype_bytes=kv_dtype_bytes)
        plan = policy.plan_llm(spec, est, budget)
        return self._guard(plan, budget)

    def plan_image(
        self, spec: ModelSpec, *, width: int, height: int, steps: int = 20, frames: int = 1
    ) -> OffloadPlan:
        budget = self._metrics.snapshot()
        est = estimator.estimate_diffusion(
            spec, width=width, height=height, steps=steps, frames=frames
        )
        plan = policy.plan_diffusion(est, budget)
        return self._guard(plan, budget)

    @staticmethod
    def _guard(plan: OffloadPlan, budget: MemoryBudget) -> OffloadPlan:
        """Convert a REJECT plan into a fail-fast, explanatory exception."""
        if not plan.feasible:
            raise InsufficientMemory(
                needed_gb=plan.estimate.total_gib,
                available_gb=budget.usable_vram_gib + budget.usable_ram_gib,
                detail=" ".join(plan.notes),
            )
        return plan
