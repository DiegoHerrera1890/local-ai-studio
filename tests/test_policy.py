"""Unit tests for the anti-OOM policy layer."""

from __future__ import annotations

from lais.core import estimator, policy
from lais.core.models import MemoryBudget, OffloadStrategy

from test_estimator import FLUX_DEV_Q4, QWEN3_CODER_30B


def budget(vram_free: float, ram_free: float, has_gpu: bool = True) -> MemoryBudget:
    return MemoryBudget(
        total_vram_gib=8.0,
        free_vram_gib=vram_free,
        total_ram_gib=32.0,
        free_ram_gib=ram_free,
        has_gpu=has_gpu,
    )


def test_llm_full_gpu_when_it_fits() -> None:
    est = estimator.estimate_llm(QWEN3_CODER_30B, ctx_len=8192)
    plan = policy.plan_llm(QWEN3_CODER_30B, est, budget(vram_free=40, ram_free=64))
    assert plan.strategy is OffloadStrategy.FULL_GPU
    assert plan.ram_gib == 0


def test_moe_offloads_experts_to_ram_on_8gb() -> None:
    est = estimator.estimate_llm(QWEN3_CODER_30B, ctx_len=8192)
    plan = policy.plan_llm(QWEN3_CODER_30B, est, budget(vram_free=8, ram_free=28))
    assert plan.strategy is OffloadStrategy.MOE_CPU_EXPERTS
    assert plan.ram_gib > 0
    assert any("n-cpu-moe" in n for n in plan.notes)


def test_llm_rejected_when_no_ram_either() -> None:
    est = estimator.estimate_llm(QWEN3_CODER_30B, ctx_len=8192)
    plan = policy.plan_llm(QWEN3_CODER_30B, est, budget(vram_free=8, ram_free=4))
    assert plan.strategy is OffloadStrategy.REJECT
    assert not plan.feasible


def test_diffusion_full_gpu_on_big_card() -> None:
    est = estimator.estimate_diffusion(FLUX_DEV_Q4, width=1024, height=1024)
    plan = policy.plan_diffusion(est, budget(vram_free=24, ram_free=32))
    assert plan.strategy is OffloadStrategy.FULL_GPU


def test_diffusion_model_offload_on_8gb() -> None:
    est = estimator.estimate_diffusion(FLUX_DEV_Q4, width=1024, height=1024)
    plan = policy.plan_diffusion(est, budget(vram_free=8, ram_free=28))
    assert plan.strategy is OffloadStrategy.MODEL_CPU_OFFLOAD
    assert plan.ram_gib > 0


def test_diffusion_rejected_when_activations_explode() -> None:
    # A 100-frame 1024p video: activations dwarf VRAM+RAM.
    est = estimator.estimate_diffusion(FLUX_DEV_Q4, width=1024, height=1024, frames=100)
    plan = policy.plan_diffusion(est, budget(vram_free=8, ram_free=28))
    assert plan.strategy is OffloadStrategy.REJECT
