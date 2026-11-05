"""Genera UN video con Wan 2.2 (texto→video o imagen→video) y mide cada fase.

Uso:
    python scripts/render_video.py "prompt" --image outputs/smoke_qwen21_1024.png
    python scripts/render_video.py "prompt" --size 832x480 --frames 97 --steps 15 --out outputs/x.mp4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from lais.config import outputs_dir

NEGATIVE = "blurry, distorted, deformed, low quality, static, jittery, watermark, text"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--image", type=Path)
    ap.add_argument("--size", default="832x480")
    ap.add_argument("--frames", type=int, default=97)
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    import torch

    from lais.adapters.wan_video import Wan22Assets, Wan22Video
    from lais.core.models import MemoryEstimate, OffloadPlan, OffloadStrategy

    w, h = (int(x) for x in a.size.split("x"))
    out = a.out or outputs_dir() / f"{'i2v' if a.image else 't2v'}_{w}x{h}_{a.frames}f_{a.steps}p.mp4"
    plan = OffloadPlan(strategy=OffloadStrategy.MODEL_CPU_OFFLOAD, estimate=MemoryEstimate(weights_gib=11.0),
                       gpu_gib=4.0, ram_gib=16.0, vae_tiling=True)
    backend = Wan22Video(Wan22Assets.default(), out.parent)
    t = time.time()
    backend.load(plan)
    report = {"carga_s": round(time.time() - t, 1)}

    # scheduler.step se llama una vez al final de cada paso: marca de tiempo por paso.
    stamps: list[float] = []
    sched = backend._pipe.scheduler
    original_step = sched.step

    def timed_step(*args, **kwargs):
        stamps.append(time.time())
        return original_step(*args, **kwargs)

    sched.step = timed_step
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    path = backend.generate(a.prompt, width=w, height=h, frames=a.frames, steps=a.steps, seed=a.seed,
                            init_image=a.image, out_path=out, negative_prompt=NEGATIVE)
    t_end = time.time()
    per_step = (stamps[-1] - stamps[0]) / max(1, len(stamps) - 1)
    report.update(
        archivo=str(path), segundos_video=round(a.frames / 24, 1), pasos=a.steps,
        paso_s=round(per_step, 1), prep_s=round(stamps[0] - t0 - per_step, 1),
        decod_s=round(t_end - stamps[-1], 1), generacion_s=round(t_end - t0, 1),
        vram_pico_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
    )
    print("RESULTADO " + json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
