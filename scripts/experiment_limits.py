"""Experimento: resolución máxima de imagen y video más largo que caben en esta PC.

UNA PRUEBA POR PROCESO: el director (sin argumentos) lanza cada prueba como un
proceso Python independiente (--single ...), espera a que termine y libere toda
la memoria, y pasa a la siguiente. Así cada medición parte de memoria limpia.
En cada grupo, si una prueba falla (OOM u otro error), no se prueban las mayores.

Resultados en outputs/limits/results.json (se añade uno por prueba).

Uso:
    python scripts/experiment_limits.py                  # director: todas las pruebas
    python scripts/experiment_limits.py --only video
    python scripts/experiment_limits.py --single image 3072 0     # una prueba suelta
    python scripts/experiment_limits.py --single video 832x480 121
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from lais.config import outputs_dir

ROOT = Path(__file__).resolve().parent.parent
OUT = outputs_dir() / "limits"
RESULTS = OUT / "results.json"
STEPS = 4  # la memoria pico no depende del número de pasos

IMAGE_GROUP = [("image", str(s), 0) for s in (1024, 1536, 2048, 2560, 3072, 3584, 4096)]
VIDEO_GROUPS = [
    [("video", "832x480", f) for f in (49, 81, 121, 161, 241, 361)],
    [("video", "1280x704", f) for f in (49, 81, 121, 161, 241)],
]


def load_results() -> list[dict]:
    return json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else []


def single(kind: str, size: str, frames: int) -> None:
    """Ejecuta UNA prueba en este proceso y añade el resultado."""
    import psutil
    import torch

    from lais.core.errors import OutOfMemoryDuringRun
    from lais.core.models import MemoryEstimate, OffloadPlan, OffloadStrategy

    plan = OffloadPlan(strategy=OffloadStrategy.MODEL_CPU_OFFLOAD, estimate=MemoryEstimate(weights_gib=16.0),
                       gpu_gib=4.0, ram_gib=16.0, vae_tiling=True)
    t_load = time.time()
    if kind == "image":
        from lais.adapters.qwen_image21 import QwenImage21Assets, QwenImage21Image

        s = int(size)
        label = f"{s}x{s} ({s * s / 1e6:.1f} MP, {STEPS} pasos)"
        backend = QwenImage21Image(QwenImage21Assets.default(), OUT)
        run = lambda: backend.generate(  # noqa: E731
            "A purple milk thistle flower in a sunny field, macro photography, highly detailed",
            width=s, height=s, steps=STEPS, seed=1, out_path=OUT / f"img_{s}.png")
    else:
        from lais.adapters.wan_video import Wan22Assets, Wan22Video

        w, h = (int(x) for x in size.split("x"))
        label = f"{w}x{h}, {frames} fotogramas = {frames / 24:.1f} s a 24 fps ({STEPS} pasos)"
        backend = Wan22Video(Wan22Assets.default(), OUT)
        run = lambda: backend.generate(  # noqa: E731
            "A purple milk thistle flower swaying in the wind in a sunny field, cinematic",
            width=w, height=h, frames=frames, steps=STEPS, seed=1, out_path=OUT / f"vid_{w}x{h}_{frames}.mp4")
    entry: dict = {"tipo": "imagen" if kind == "image" else "video", "prueba": label}
    try:
        backend.load(plan)
        entry["carga_s"] = round(time.time() - t_load, 1)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        entry.update(ok=True, archivo=str(run()), generacion_s=round(time.time() - t0, 1))
    except (OutOfMemoryDuringRun, torch.cuda.OutOfMemoryError) as exc:
        entry.update(ok=False, error=f"OOM de GPU: {str(exc)[:150]}")
    except MemoryError as exc:
        entry.update(ok=False, error=f"sin RAM: {str(exc)[:150]}")
    except Exception as exc:  # noqa: BLE001
        entry.update(ok=False, error=f"{type(exc).__name__}: {str(exc)[:200]}")
    entry.update(
        vram_pico_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
        ram_proceso_gb=round(psutil.Process().memory_info().rss / 2**30, 1),
        ram_libre_gb=round(psutil.virtual_memory().available / 2**30, 1),
    )
    results = load_results()
    results.append(entry)
    RESULTS.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(entry, ensure_ascii=False), flush=True)


def director(only: str | None) -> None:
    import psutil

    groups: list[list[tuple[str, str, int]]] = []
    if only in (None, "image"):
        groups.append(IMAGE_GROUP)
    if only in (None, "video"):
        groups.extend(VIDEO_GROUPS)
    done = {(r["tipo"], r["prueba"].split(" (")[0]) for r in load_results() if r.get("ok")}
    for group in groups:
        for kind, size, frames in group:
            print(f"--- inicio: {kind} {size} {frames or ''} | RAM libre "
                  f"{psutil.virtual_memory().available / 2**30:.1f} GB", flush=True)
            proc = subprocess.run(
                [sys.executable, __file__, "--single", kind, size, str(frames)],
                cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            last = load_results()[-1] if load_results() else {}
            if proc.returncode != 0 and (not last or last.get("prueba", "").find(size) < 0):
                last = {"ok": False, "error": f"el proceso terminó con código {proc.returncode}: "
                                               f"{proc.stderr.strip().splitlines()[-1][:200] if proc.stderr.strip() else ''}"}
                print(json.dumps({"tipo": kind, "prueba": f"{size} {frames}", **last}, ensure_ascii=False), flush=True)
            else:
                print(json.dumps(last, ensure_ascii=False), flush=True)
            time.sleep(3)  # dejar que el sistema recupere la memoria del proceso terminado
            if not last.get("ok"):
                break  # las configuraciones mayores de este grupo tampoco cabrán
    print("FIN", flush=True)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=("image", "video"))
    ap.add_argument("--single", nargs=3, metavar=("TIPO", "TAMAÑO", "FOTOGRAMAS"))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.single:
        single(a.single[0], a.single[1], int(a.single[2]))
    else:
        director(a.only)


if __name__ == "__main__":
    main()
