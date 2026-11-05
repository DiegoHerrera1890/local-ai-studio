"""Prueba real de Qwen-Image 2.1 con los pesos de ComfyUI (usa la GPU).

Uso: python scripts/smoke_qwen_image21.py [--size 512] [--steps 8]
Imprime tiempos, memoria pico y la ruta de la imagen generada.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from lais.config import outputs_dir

import psutil
import torch

from lais.adapters.qwen_image21 import QwenImage21Assets, QwenImage21Image
from lais.core.models import MemoryEstimate, OffloadPlan, OffloadStrategy


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--prompt", default="A milk thistle flower in a sunny field, macro photography, soft light")
    a = ap.parse_args()

    out = outputs_dir()
    backend = QwenImage21Image(QwenImage21Assets.default(), out)
    plan = OffloadPlan(
        strategy=OffloadStrategy.MODEL_CPU_OFFLOAD,
        estimate=MemoryEstimate(weights_gib=16.6),
        gpu_gib=4.0,
        ram_gib=16.6,
        vae_tiling=True,
    )
    t0 = time.time()
    backend.load(plan)
    print(f"carga: {time.time() - t0:.1f} s | RAM proceso: {psutil.Process().memory_info().rss / 2**30:.1f} GB")
    for part, report in backend.load_report.items():
        print(f"  {part}: {report}")
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    path = backend.generate(a.prompt, width=a.size, height=a.size, steps=a.steps, seed=42,
                            out_path=out / f"smoke_qwen21_{a.size}.png")
    print(f"generación: {time.time() - t1:.1f} s | VRAM pico: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    print("imagen:", path)


if __name__ == "__main__":
    main()
