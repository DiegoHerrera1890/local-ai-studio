"""Prueba real de Wan 2.2 TI2V-5B con los pesos locales (usa la GPU).

Uso: python scripts/smoke_wan22.py [--frames 25] [--steps 20] [--image ruta.png]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from lais.config import outputs_dir

import psutil
import torch

from lais.adapters.wan_video import Wan22Assets, Wan22Video
from lais.core.models import MemoryEstimate, OffloadPlan, OffloadStrategy


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--frames", type=int, default=25)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--image", default=None)
    ap.add_argument("--prompt", default="A purple milk thistle flower swaying gently in the wind in a sunny field, cinematic")
    a = ap.parse_args()

    import threading

    def memory_log() -> None:
        proc = psutil.Process()
        while True:
            vm = psutil.virtual_memory()
            vram = torch.cuda.memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
            print(f"[mem] proceso {proc.memory_info().rss / 2**30:.1f} GB | libre sistema "
                  f"{vm.available / 2**30:.1f} GB | VRAM {vram:.2f} GB", flush=True)
            time.sleep(5)

    threading.Thread(target=memory_log, daemon=True).start()
    out = outputs_dir()
    backend = Wan22Video(Wan22Assets.default(), out)
    plan = OffloadPlan(strategy=OffloadStrategy.MODEL_CPU_OFFLOAD, estimate=MemoryEstimate(weights_gib=10.8),
                       gpu_gib=4.0, ram_gib=10.8, vae_tiling=True)
    t0 = time.time()
    backend.load(plan)
    print(f"carga: {time.time() - t0:.1f} s | RAM proceso: {psutil.Process().memory_info().rss / 2**30:.1f} GB")
    for part, report in backend.load_report.items():
        print(f"  {part}: {report}")
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    path = backend.generate(a.prompt, width=a.width, height=a.height, frames=a.frames, steps=a.steps,
                            init_image=Path(a.image) if a.image else None, seed=42,
                            out_path=out / f"smoke_wan22_{'i2v' if a.image else 't2v'}.mp4")
    print(f"generación: {time.time() - t1:.1f} s | VRAM pico: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    print("video:", path)


if __name__ == "__main__":
    main()
