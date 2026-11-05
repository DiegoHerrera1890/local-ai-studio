"""Live RAM/VRAM telemetry via psutil + NVML.

Degrades gracefully: if NVML is unavailable (no NVIDIA driver, laptop on iGPU,
etc.) it reports ``has_gpu=False`` and zeroed VRAM instead of raising, so the
policy layer treats the job as CPU-only rather than crashing.
"""

from __future__ import annotations

import psutil

from ..core.models import MemoryBudget

_GIB = 1024**3


class SystemMetrics:
    """Concrete :class:`MetricsProvider`. NVML handle is opened lazily once."""

    def __init__(self, gpu_index: int = 0) -> None:
        self._gpu_index = gpu_index
        self._nvml_ok = False
        self._pynvml = None
        self._init_nvml()

    def _init_nvml(self) -> None:
        try:
            import pynvml  # provided by the nvidia-ml-py package

            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._nvml_ok = True
        except Exception:
            self._nvml_ok = False

    def _vram(self) -> tuple[float, float, bool]:
        if not self._nvml_ok or self._pynvml is None:
            return 0.0, 0.0, False
        try:
            h = self._pynvml.nvmlDeviceGetHandleByIndex(self._gpu_index)
            info = self._pynvml.nvmlDeviceGetMemoryInfo(h)
            return info.total / _GIB, info.free / _GIB, True
        except Exception:
            return 0.0, 0.0, False

    def snapshot(self) -> MemoryBudget:
        vm = psutil.virtual_memory()
        total_vram, free_vram, has_gpu = self._vram()
        return MemoryBudget(
            total_vram_gib=total_vram,
            free_vram_gib=free_vram,
            total_ram_gib=vm.total / _GIB,
            free_ram_gib=vm.available / _GIB,
            has_gpu=has_gpu,
        )

    def close(self) -> None:
        if self._nvml_ok and self._pynvml is not None:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml_ok = False
