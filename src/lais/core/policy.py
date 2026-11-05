"""Decide *how* to run a job so it fits, or refuse it before loading anything.

This is the anti-OOM brain. It maps (estimate, budget) -> OffloadPlan. It never
raises for an infeasible job by itself; it returns a REJECT plan and lets the
caller decide (the orchestrator turns REJECT into :class:`InsufficientMemory`).
"""

from __future__ import annotations

from .models import (
    MemoryBudget,
    MemoryEstimate,
    ModelSpec,
    OffloadPlan,
    OffloadStrategy,
)


def plan_llm(spec: ModelSpec, est: MemoryEstimate, budget: MemoryBudget) -> OffloadPlan:
    """Choose a run strategy for an LLM.

    Order of preference: full GPU > MoE experts in RAM > partial layer offload >
    reject. KV cache and overhead must live on the GPU (they are touched every
    token), so only weights are candidates for offload.
    """
    if spec.arch is None:
        raise ValueError("plan_llm requires an LLM ModelSpec")

    vram = budget.usable_vram_gib
    fixed_gpu = est.kv_cache_gib + est.overhead_gib  # must be resident on GPU

    # 1. Everything fits in VRAM.
    if budget.has_gpu and est.total_gib <= vram:
        return OffloadPlan(
            strategy=OffloadStrategy.FULL_GPU,
            estimate=est,
            gpu_gib=est.total_gib,
            ram_gib=0.0,
            n_gpu_layers=spec.arch.n_layers,
            notes=("Fits entirely in VRAM.",),
        )

    # Total capacity check: if it doesn't fit in VRAM+RAM, refuse.
    if est.total_gib > vram + budget.usable_ram_gib:
        return OffloadPlan(
            strategy=OffloadStrategy.REJECT,
            estimate=est,
            gpu_gib=0.0,
            ram_gib=0.0,
            notes=("Exceeds VRAM+RAM even with full offload.",),
        )

    weight_budget = vram - fixed_gpu  # VRAM left for weights after KV+overhead
    if weight_budget <= 0:
        # Can't even hold the KV cache on the GPU -> not viable on this GPU.
        return OffloadPlan(
            strategy=OffloadStrategy.REJECT,
            estimate=est,
            gpu_gib=0.0,
            ram_gib=0.0,
            notes=("KV cache alone exceeds usable VRAM; lower context length.",),
        )

    # 2. MoE: keep attention+KV on GPU, push expert FFNs to RAM. Because only a
    # few experts fire per token, the RAM spill is cheap (see qwen3-coder-30b).
    if spec.arch.is_moe:
        return OffloadPlan(
            strategy=OffloadStrategy.MOE_CPU_EXPERTS,
            estimate=est,
            gpu_gib=min(vram, fixed_gpu + weight_budget),
            ram_gib=max(0.0, est.weights_gib - weight_budget),
            n_gpu_layers=spec.arch.n_layers,
            notes=(
                "MoE: attention+KV on GPU, experts in RAM "
                "(llama.cpp --n-cpu-moe / --n-gpu-layers 99).",
            ),
        )

    # 3. Dense partial offload: put as many whole layers on the GPU as fit.
    per_layer = est.weights_gib / spec.arch.n_layers
    layers_on_gpu = int(weight_budget // per_layer) if per_layer > 0 else 0
    layers_on_gpu = max(0, min(spec.arch.n_layers, layers_on_gpu))
    gpu_weights = layers_on_gpu * per_layer
    return OffloadPlan(
        strategy=OffloadStrategy.PARTIAL_OFFLOAD,
        estimate=est,
        gpu_gib=fixed_gpu + gpu_weights,
        ram_gib=est.weights_gib - gpu_weights,
        n_gpu_layers=layers_on_gpu,
        notes=(
            f"Dense offload: {layers_on_gpu}/{spec.arch.n_layers} layers on GPU, "
            "rest in RAM (slower).",
        ),
    )


def plan_diffusion(est: MemoryEstimate, budget: MemoryBudget) -> OffloadPlan:
    """Choose a run strategy for a diffusion image/video job.

    Preference: full GPU > model_cpu_offload (whole modules swap, peak =
    largest_module + activations) > sequential_offload (per-submodule, only a
    fraction resident) > reject. VAE tiling is enabled whenever activations are
    the dominant cost, since VAE decode is the classic OOM spot.
    """
    vram = budget.usable_vram_gib
    tiling = est.activations_gib > 1.5  # heuristic: tile when activations are large

    if budget.has_gpu and est.total_gib <= vram:
        return OffloadPlan(
            strategy=OffloadStrategy.FULL_GPU,
            estimate=est,
            gpu_gib=est.total_gib,
            ram_gib=0.0,
            vae_tiling=tiling,
            notes=("Fits entirely in VRAM.",),
        )

    if est.total_gib > vram + budget.usable_ram_gib:
        return OffloadPlan(
            strategy=OffloadStrategy.REJECT,
            estimate=est,
            gpu_gib=0.0,
            ram_gib=0.0,
            notes=("Exceeds VRAM+RAM; reduce resolution or frames.",),
        )

    # model_cpu_offload: only the active module + activations must fit VRAM.
    # Approximate the largest single module as ~40% of the weights.
    largest_module = 0.40 * est.weights_gib
    model_offload_peak = largest_module + est.activations_gib + est.overhead_gib
    if budget.has_gpu and model_offload_peak <= vram:
        return OffloadPlan(
            strategy=OffloadStrategy.MODEL_CPU_OFFLOAD,
            estimate=est,
            gpu_gib=model_offload_peak,
            ram_gib=est.weights_gib - largest_module,
            vae_tiling=tiling,
            notes=("diffusers enable_model_cpu_offload(): modules swap VRAM<->RAM.",),
        )

    # sequential_offload: submodules stream one at a time. Peak ~ activations +
    # a small residency. Slowest, but fits the biggest models.
    seq_peak = est.activations_gib + est.overhead_gib + 0.25 * largest_module
    if budget.has_gpu and seq_peak <= vram:
        return OffloadPlan(
            strategy=OffloadStrategy.SEQUENTIAL_OFFLOAD,
            estimate=est,
            gpu_gib=seq_peak,
            ram_gib=est.weights_gib,
            vae_tiling=True,
            notes=("diffusers enable_sequential_cpu_offload(): slow but tiny VRAM.",),
        )

    return OffloadPlan(
        strategy=OffloadStrategy.REJECT,
        estimate=est,
        gpu_gib=0.0,
        ram_gib=0.0,
        notes=("Activations exceed usable VRAM even when offloading weights.",),
    )
