"""Port for live hardware telemetry."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..core.models import MemoryBudget


@runtime_checkable
class MetricsProvider(Protocol):
    """Provides a point-in-time snapshot of RAM/VRAM availability."""

    def snapshot(self) -> MemoryBudget:
        """Return current memory availability. Must never raise; degrade to
        has_gpu=False if the GPU cannot be queried."""
        ...
