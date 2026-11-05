"""Pre-flight memory estimation.

Given a :class:`ModelSpec` and the job parameters (context length for an LLM;
resolution / steps / frames for diffusion) predict the VRAM+RAM footprint,
broken into weights / KV-cache / activations / overhead.

The constants are empirical and marked as CALIBRATABLE: they are deliberately
slightly conservative so the policy layer errs toward *not* OOM-ing. They live
here (one place) so they can be tuned against measured runs.
"""

from __future__ import annotations

from .models import LLMArch, MemoryEstimate, Modality, ModelSpec

_GIB = 1024**3

# --- CALIBRATABLE constants -------------------------------------------------
# Fraction of weight size reserved for CUDA context + compute buffers (LLM).
_LLM_OVERHEAD_FRAC = 0.10
# Diffusion transformer activation cost, in GiB per output megapixel per frame,
# at bf16 compute. Calibrate against `nvidia-smi` peak during a real run.
_DIFF_ACT_GIB_PER_MP_FRAME = 1.2
# Fixed diffusion overhead: CUDA context + scheduler + residual buffers.
_DIFF_FIXED_OVERHEAD_GIB = 0.6
# Compresión temporal del VAE de video (Wan 2.x).
_VIDEO_TEMPORAL_COMPRESSION = 4
# ---------------------------------------------------------------------------


def estimate_llm(
    spec: ModelSpec,
    ctx_len: int,
    *,
    kv_dtype_bytes: int = 2,
) -> MemoryEstimate:
    """Estimate footprint of an autoregressive LLM at a given context length.

    ``kv_dtype_bytes`` = 2 for fp16 KV cache, 1 if the KV cache is quantized
    (llama.cpp ``--cache-type-k q8_0``), which roughly halves the KV term.
    """
    if spec.modality is not Modality.CODE or spec.arch is None:
        raise ValueError("estimate_llm requires a CODE model with an LLMArch")
    if ctx_len <= 0:
        raise ValueError("ctx_len must be positive")

    arch: LLMArch = spec.arch
    weights = spec.weights_gib
    kv_bytes = 2 * arch.n_layers * arch.n_kv_heads * arch.head_dim * ctx_len * kv_dtype_bytes
    kv = kv_bytes / _GIB
    overhead = _LLM_OVERHEAD_FRAC * weights
    return MemoryEstimate(weights_gib=weights, kv_cache_gib=kv, overhead_gib=overhead)


def estimate_diffusion(
    spec: ModelSpec,
    *,
    width: int,
    height: int,
    steps: int = 20,
    frames: int = 1,
) -> MemoryEstimate:
    """Estimate footprint of a diffusion image/video generation.

    ``frames`` = 1 for a still image; > 1 for video. Activation cost scales with
    output pixels and frame count (the denoising latent grows with both).
    ``steps`` does not change peak memory (it is reused across steps) but is
    kept in the signature for callers/telemetry.
    """
    if spec.modality not in (Modality.IMAGE, Modality.VIDEO):
        raise ValueError("estimate_diffusion requires an IMAGE or VIDEO model")
    if width <= 0 or height <= 0 or frames <= 0 or steps <= 0:
        raise ValueError("width, height, frames and steps must be positive")

    weights = spec.weights_gib
    megapixels = (width * height) / (1024 * 1024)
    # El VAE de video (Wan) comprime el tiempo x4: N fotogramas -> (N-1)//4 + 1
    # latentes. Calibrado: Wan 2.2 832x480x25 -> ~3 GB de activación medida.
    latent_frames = (frames - 1) // _VIDEO_TEMPORAL_COMPRESSION + 1 if frames > 1 else 1
    per_mp_frame = spec.act_gib_per_mp_frame or _DIFF_ACT_GIB_PER_MP_FRAME
    activations = per_mp_frame * megapixels * latent_frames
    return MemoryEstimate(
        weights_gib=weights,
        activations_gib=activations,
        overhead_gib=_DIFF_FIXED_OVERHEAD_GIB,
    )
