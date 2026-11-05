"""Domain value objects: quantization, model specs, memory budgets and plans.

All immutable dataclasses (frozen) so they are safe to pass across the async
orchestrator without aliasing bugs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

_GIB = 1024**3


class Modality(str, Enum):
    CODE = "code"
    IMAGE = "image"
    VIDEO = "video"


class Quant(str, Enum):
    """Weight quantization. Value is the label; bits-per-weight in ``BPW``."""

    F32 = "f32"
    F16 = "f16"
    BF16 = "bf16"
    FP8 = "fp8"
    INT8 = "int8"
    Q8_0 = "q8_0"
    Q6_K = "q6_k"
    Q5_K_M = "q5_k_m"
    Q5_K_S = "q5_k_s"
    Q4_K_M = "q4_k_m"
    Q4_K_S = "q4_k_s"
    Q3_K_M = "q3_k_m"
    Q2_K = "q2_k"


# Approximate effective bits-per-weight for GGUF k-quants (includes the small
# amount of higher-precision metadata each block carries).
BPW: dict[Quant, float] = {
    Quant.F32: 32.0,
    Quant.F16: 16.0,
    Quant.BF16: 16.0,
    Quant.FP8: 8.0,
    Quant.INT8: 8.0,
    Quant.Q8_0: 8.5,
    Quant.Q6_K: 6.56,
    Quant.Q5_K_M: 5.69,
    Quant.Q5_K_S: 5.52,
    Quant.Q4_K_M: 4.85,
    Quant.Q4_K_S: 4.58,
    Quant.Q3_K_M: 3.91,
    Quant.Q2_K: 3.35,
}


def bytes_per_param(quant: Quant) -> float:
    return BPW[quant] / 8.0


@dataclass(frozen=True)
class LLMArch:
    """Transformer shape needed to size the KV cache."""

    n_layers: int
    n_kv_heads: int
    head_dim: int
    active_params_b: float | None = None  # set for MoE models (e.g. 3.3 for A3B)

    @property
    def is_moe(self) -> bool:
        return self.active_params_b is not None


@dataclass(frozen=True)
class ModelSpec:
    """Enough about a model to estimate its memory footprint."""

    name: str
    modality: Modality
    params_b: float  # total parameters in billions
    quant: Quant
    arch: LLMArch | None = None  # required for CODE/LLM models
    weight_file_gib: float | None = None  # measured on-disk size; overrides estimate
    # Difusión: GiB de activación por megapíxel y fotograma latente, medido con el
    # backend real (p. ej. Wan con su modo de baja memoria). None = valor genérico.
    act_gib_per_mp_frame: float | None = None

    @property
    def weights_gib(self) -> float:
        # Prefer the real file size when known (most accurate); otherwise estimate
        # from params x bits-per-weight.
        if self.weight_file_gib is not None:
            return self.weight_file_gib
        return self.params_b * 1e9 * bytes_per_param(self.quant) / _GIB


@dataclass(frozen=True)
class MemoryBudget:
    """A live snapshot of what hardware is available, in GiB."""

    total_vram_gib: float
    free_vram_gib: float
    total_ram_gib: float
    free_ram_gib: float
    has_gpu: bool = True
    # Safety headroom we never allocate into.
    vram_headroom_gib: float = 1.0
    ram_headroom_gib: float = 2.0

    @property
    def usable_vram_gib(self) -> float:
        return max(0.0, self.free_vram_gib - self.vram_headroom_gib)

    @property
    def usable_ram_gib(self) -> float:
        return max(0.0, self.free_ram_gib - self.ram_headroom_gib)


@dataclass(frozen=True)
class MemoryEstimate:
    """Predicted footprint of a job, broken down by component (GiB)."""

    weights_gib: float
    kv_cache_gib: float = 0.0
    activations_gib: float = 0.0
    overhead_gib: float = 0.0

    @property
    def total_gib(self) -> float:
        return self.weights_gib + self.kv_cache_gib + self.activations_gib + self.overhead_gib


class OffloadStrategy(str, Enum):
    FULL_GPU = "full_gpu"                 # everything in VRAM (fastest)
    PARTIAL_OFFLOAD = "partial_offload"   # LLM: some layers on GPU, rest in RAM
    MOE_CPU_EXPERTS = "moe_cpu_experts"   # MoE: attention on GPU, experts in RAM
    MODEL_CPU_OFFLOAD = "model_cpu_offload"      # diffusers: whole modules swap
    SEQUENTIAL_OFFLOAD = "sequential_offload"    # diffusers: per-submodule (slowest)
    REJECT = "reject"                     # cannot fit even with max offload


@dataclass(frozen=True)
class OffloadPlan:
    """The decision the policy layer hands to an adapter."""

    strategy: OffloadStrategy
    estimate: MemoryEstimate
    gpu_gib: float                 # how much we expect to sit in VRAM
    ram_gib: float                 # how much spills to system RAM
    n_gpu_layers: int | None = None  # LLM partial offload (llama.cpp semantics)
    vae_tiling: bool = False       # diffusion: tile VAE decode to avoid OOM
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def feasible(self) -> bool:
        return self.strategy is not OffloadStrategy.REJECT
