"""Explicit domain error hierarchy.

Robust-software principle (Robust Python, ch. on error handling): make failure
modes part of the type system. Callers catch a *specific* error, never a bare
Exception, and never a silent None.
"""

from __future__ import annotations


class LaisError(Exception):
    """Base class for every error raised by Local AI Studio."""


class ConfigError(LaisError):
    """Invalid or missing configuration."""


class BackendUnavailable(LaisError):
    """A required backend (Ollama, GPU, model file) is not reachable."""


class InsufficientMemory(LaisError):
    """The requested job cannot fit in VRAM+RAM even with maximum offload.

    Raised by the policy layer *before* anything is loaded, so we fail fast
    instead of OOM-crashing mid-generation.
    """

    def __init__(self, needed_gb: float, available_gb: float, detail: str = "") -> None:
        self.needed_gb = needed_gb
        self.available_gb = available_gb
        msg = f"need ~{needed_gb:.1f} GB but only ~{available_gb:.1f} GB usable"
        super().__init__(f"{msg}. {detail}".strip())


class OutOfMemoryDuringRun(LaisError):
    """A backend hit an OOM at runtime despite the pre-flight estimate.

    The orchestrator catches this to trigger the fallback ladder (more offload,
    lower resolution, fewer frames).
    """


class ModelNotFound(BackendUnavailable):
    """A model id / weight file does not exist locally."""
