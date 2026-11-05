"""Unit tests for the memory estimator (pure, deterministic)."""

from __future__ import annotations

import pytest

from lais.core import estimator
from lais.core.models import LLMArch, Modality, ModelSpec, Quant

QWEN3_CODER_30B = ModelSpec(
    name="qwen3-coder:30b",
    modality=Modality.CODE,
    params_b=30.5,
    quant=Quant.Q4_K_M,
    arch=LLMArch(n_layers=48, n_kv_heads=4, head_dim=128, active_params_b=3.3),
)

FLUX_DEV_Q4 = ModelSpec(
    name="flux1-dev-Q4_K_S",
    modality=Modality.IMAGE,
    params_b=12.0,
    quant=Quant.Q4_K_S,
)


def test_llm_weights_match_real_file_size() -> None:
    # qwen3-coder:30b Q4 is ~18 GB on disk; estimate should land in the ballpark.
    est = estimator.estimate_llm(QWEN3_CODER_30B, ctx_len=8192)
    assert 15.0 < est.weights_gib < 19.0
    assert est.kv_cache_gib > 0
    assert est.overhead_gib == pytest.approx(0.10 * est.weights_gib)


def test_kv_cache_grows_with_context() -> None:
    small = estimator.estimate_llm(QWEN3_CODER_30B, ctx_len=4096)
    big = estimator.estimate_llm(QWEN3_CODER_30B, ctx_len=32768)
    assert big.kv_cache_gib > small.kv_cache_gib
    # Quantized KV cache should be about half of fp16.
    q8 = estimator.estimate_llm(QWEN3_CODER_30B, ctx_len=32768, kv_dtype_bytes=1)
    assert q8.kv_cache_gib == pytest.approx(big.kv_cache_gib / 2)


def test_flux_weights_match_file() -> None:
    est = estimator.estimate_diffusion(FLUX_DEV_Q4, width=1024, height=1024)
    # The GGUF file is 6.4 GB; estimate should be close.
    assert 5.5 < est.weights_gib < 7.0
    assert est.activations_gib > 0


def test_activations_scale_with_pixels_and_frames() -> None:
    small = estimator.estimate_diffusion(FLUX_DEV_Q4, width=512, height=512)
    large = estimator.estimate_diffusion(FLUX_DEV_Q4, width=1024, height=1024)
    assert large.activations_gib > small.activations_gib
    video = estimator.estimate_diffusion(FLUX_DEV_Q4, width=512, height=512, frames=16)
    assert video.activations_gib > small.activations_gib


def test_estimator_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        estimator.estimate_llm(QWEN3_CODER_30B, ctx_len=0)
    with pytest.raises(ValueError):
        estimator.estimate_diffusion(FLUX_DEV_Q4, width=0, height=512)
    with pytest.raises(ValueError):
        estimator.estimate_llm(FLUX_DEV_Q4, ctx_len=1024)  # not a CODE model


def test_model_calibrated_activation_factor_wins() -> None:
    wan = ModelSpec("wan", Modality.VIDEO, 5.0, Quant.Q4_K_M, weight_file_gib=10.8, act_gib_per_mp_frame=0.05)
    est = estimator.estimate_diffusion(wan, width=832, height=480, frames=97)
    # 832x480 = 0.381 MP, 97 fotogramas -> 25 latentes
    assert est.activations_gib == pytest.approx(0.05 * (832 * 480 / 1024**2) * 25)
