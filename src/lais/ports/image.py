"""Ports for diffusion image/video backends."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from ..core.models import OffloadPlan


@runtime_checkable
class ImageBackend(Protocol):
    """Text(+image) -> image generation, configured by an OffloadPlan."""

    def load(self, plan: OffloadPlan) -> None:
        ...

    def generate(
        self,
        prompt: str,
        *,
        width: int,
        height: int,
        steps: int,
        init_image: Path | None = None,
        out_path: Path | None = None,
    ) -> Path:
        ...

    def unload(self) -> None:
        ...
