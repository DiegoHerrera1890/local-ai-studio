"""Fase-0/2 smoke check: live RAM/VRAM, Ollama, and OOM-safe plans.

Run:  python scripts/check.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

try:  # make accents/em-dashes render on the Windows console
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except Exception:
    pass

from lais.adapters.ollama_llm import OllamaLLM  # noqa: E402
from lais.adapters.sys_metrics import SystemMetrics  # noqa: E402
from lais.app.orchestrator import Orchestrator  # noqa: E402
from lais.core.errors import InsufficientMemory, LaisError  # noqa: E402
from lais.core.models import LLMArch, Modality, ModelSpec, Quant  # noqa: E402

QWEN = ModelSpec(
    name="qwen3-coder:30b",
    modality=Modality.CODE,
    params_b=30.5,
    quant=Quant.Q4_K_M,
    arch=LLMArch(n_layers=48, n_kv_heads=4, head_dim=128, active_params_b=3.3),
)
FLUX = ModelSpec(
    name="flux1-dev-Q4_K_S", modality=Modality.IMAGE, params_b=12.0, quant=Quant.Q4_K_S
)


def _plan_line(title: str, plan) -> None:  # type: ignore[no-untyped-def]
    e = plan.estimate
    print(f"  {title}")
    print(f"    estrategia : {plan.strategy.value}")
    print(f"    estimado   : {e.total_gib:.1f} GiB  (pesos {e.weights_gib:.1f}"
          f" | kv {e.kv_cache_gib:.1f} | activ {e.activations_gib:.1f}"
          f" | overhead {e.overhead_gib:.1f})")
    print(f"    reparto    : ~{plan.gpu_gib:.1f} GiB VRAM  +  ~{plan.ram_gib:.1f} GiB RAM")
    if plan.n_gpu_layers is not None:
        print(f"    gpu_layers : {plan.n_gpu_layers}")
    if plan.vae_tiling:
        print("    vae_tiling : on")
    for n in plan.notes:
        print(f"    nota       : {n}")


async def main() -> int:
    print("=" * 60)
    print(" LOCAL AI STUDIO — chequeo Fase 0/2")
    print("=" * 60)

    metrics = SystemMetrics()
    snap = metrics.snapshot()
    print("\n[Telemetría en vivo]")
    print(f"  GPU detectada : {snap.has_gpu}")
    print(f"  VRAM          : {snap.free_vram_gib:.1f} / {snap.total_vram_gib:.1f} GiB libres")
    print(f"  RAM           : {snap.free_ram_gib:.1f} / {snap.total_ram_gib:.1f} GiB libres")

    orch = Orchestrator(metrics)
    print("\n[Planes anti-OOM con tu hardware actual]")
    try:
        _plan_line("Código  · qwen3-coder:30b @ ctx 8192", orch.plan_code(QWEN, 8192))
    except InsufficientMemory as e:
        print(f"  Código: NO CABE -> {e}")
    try:
        _plan_line("Imagen  · FLUX.1-dev @ 1024x1024", orch.plan_image(FLUX, width=1024, height=1024))
    except InsufficientMemory as e:
        print(f"  Imagen: NO CABE -> {e}")
    try:
        _plan_line("Imagen  · FLUX.1-dev @ 1536x1536", orch.plan_image(FLUX, width=1536, height=1536))
    except InsufficientMemory as e:
        print(f"  Imagen 1536: NO CABE -> {e}")

    print("\n[Backend Ollama]")
    llm = OllamaLLM()
    if await llm.is_up():
        try:
            models = await llm.list_models()
            print(f"  servidor OK. modelos: {', '.join(models) or '(ninguno)'}")
        except LaisError as e:
            print(f"  error listando: {e}")
    else:
        print("  servidor NO responde en 127.0.0.1:11434")

    metrics.close()
    print("\nOK: chequeo completado.")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
