"""Punto dulce entre calidad y duración de video (Wan 2.2 TI2V-5B) con un límite de tiempo.

1. ``measure``: para cada resolución y duración, una generación corta (3 pasos) en su
   propio proceso mide los segundos por paso, la preparación (texto) y la
   decodificación (VAE + mp4). Si una duración falla, no se prueban las mayores.
2. ``plan``: con esas medidas calcula cuántos pasos caben en el límite (15 min).
3. ``render``: genera un candidato con esos pasos (mismo prompt y semilla en todos)
   para compararlos a ojo.

UNA PRUEBA POR PROCESO. Resultados en <outputs>/sweet_spot/results.json.
El tiempo contado es el de generar (texto + pasos + VAE); la carga del modelo
(~30 s) no cuenta porque en la app se hace una sola vez.

Uso:
    python scripts/sweet_spot.py measure
    python scripts/sweet_spot.py plan [--budget 900]
    python scripts/sweet_spot.py render 832x480 121 34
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
OUT = outputs_dir() / "sweet_spot"
RESULTS = OUT / "results.json"
MEASURE_STEPS = 3  # 2 intervalos entre pasos → segundos por paso sin la preparación
MAX_STEPS = 50  # más allá casi no mejora
MIN_STEPS = 25  # por debajo la calidad baja claramente
PROMPT = ("A hummingbird hovering next to a purple milk thistle flower in a sunny meadow, "
          "wings fluttering, shallow depth of field, cinematic lighting")
SEED = 42

# (resolución, duraciones en fotogramas 4k+1: 3.4 s, 5 s, 6.7 s, 8 s)
GRID = [
    ("832x480", (81, 121, 161, 193)),
    ("1024x576", (81, 121, 161)),
    ("1280x704", (49, 81, 121)),
]


def load_results() -> list[dict]:
    return json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else []


def save(entry: dict) -> None:
    results = load_results()
    results.append(entry)
    RESULTS.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(entry, ensure_ascii=False), flush=True)


def single(mode: str, size: str, frames: int, steps: int) -> None:
    """Una generación en este proceso, con tiempos por fase."""
    import torch

    from lais.adapters.wan_video import Wan22Assets, Wan22Video
    from lais.core.models import MemoryEstimate, OffloadPlan, OffloadStrategy

    w, h = (int(x) for x in size.split("x"))
    entry: dict = {"modo": mode, "tamaño": size, "fotogramas": frames,
                   "segundos_video": round(frames / 24, 1), "pasos": steps}
    plan = OffloadPlan(strategy=OffloadStrategy.MODEL_CPU_OFFLOAD, estimate=MemoryEstimate(weights_gib=11.0),
                       gpu_gib=4.0, ram_gib=16.0, vae_tiling=True)
    backend = Wan22Video(Wan22Assets.default(), OUT)
    try:
        t_load = time.time()
        backend.load(plan)
        entry["carga_s"] = round(time.time() - t_load, 1)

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
        path = backend.generate(PROMPT, width=w, height=h, frames=frames, steps=steps, seed=SEED,
                                out_path=OUT / f"{mode}_{size}_{frames}f_{steps}p.mp4")
        t_end = time.time()
        per_step = (stamps[-1] - stamps[0]) / (len(stamps) - 1)
        entry.update(
            ok=True, archivo=str(path),
            paso_s=round(per_step, 1),
            prep_s=round(stamps[0] - t0 - per_step, 1),
            decod_s=round(t_end - stamps[-1], 1),
            total_s=round(t_end - t0, 1),
        )
    except torch.cuda.OutOfMemoryError as exc:
        entry.update(ok=False, error=f"OOM de GPU: {str(exc)[:150]}")
    except Exception as exc:  # noqa: BLE001
        entry.update(ok=False, error=f"{type(exc).__name__}: {str(exc)[:200]}")
    entry["vram_pico_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    save(entry)


def measure() -> None:
    done = {(r["tamaño"], r["fotogramas"]) for r in load_results() if r.get("modo") == "medir" and r.get("ok")}
    for size, frame_list in GRID:
        for frames in frame_list:
            if (size, frames) in done:
                continue
            print(f"--- medir {size} {frames} fotogramas", flush=True)
            before = len(load_results())
            proc = subprocess.run([sys.executable, __file__, "single", "medir", size, str(frames), str(MEASURE_STEPS)],
                                  cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
            results = load_results()
            if len(results) == before:  # el proceso murió sin escribir resultado
                err = proc.stderr.strip().splitlines()[-1][:200] if proc.stderr.strip() else ""
                save({"modo": "medir", "tamaño": size, "fotogramas": frames, "ok": False,
                      "error": f"proceso terminó con código {proc.returncode}: {err}"})
                results = load_results()
            time.sleep(3)  # dejar que el sistema recupere la memoria del proceso
            if not results[-1].get("ok"):
                break  # duraciones mayores con esta resolución tampoco cabrán
    print("FIN", flush=True)


def plan(budget: float) -> None:
    rows = [r for r in load_results() if r.get("modo") == "medir" and r.get("ok")]
    print(f"Límite: {budget / 60:.0f} min de generación (sin contar la carga del modelo)\n")
    print(f"{'resolución':<10} {'duración':>8} {'s/paso':>7} {'prep+VAE':>9} {'pasos que caben':>16}")
    for r in rows:
        fixed = r["prep_s"] + r["decod_s"]
        steps = min(MAX_STEPS, int((budget - fixed) // r["paso_s"]))
        flag = "" if steps >= MIN_STEPS else "  (poca calidad)"
        print(f"{r['tamaño']:<10} {r['segundos_video']:>6.1f} s {r['paso_s']:>7.1f} {fixed:>8.0f}s {steps:>16}{flag}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("measure")
    p = sub.add_parser("plan")
    p.add_argument("--budget", type=float, default=900)
    r = sub.add_parser("render")
    r.add_argument("size")
    r.add_argument("frames", type=int)
    r.add_argument("steps", type=int)
    s = sub.add_parser("single")
    s.add_argument("mode")
    s.add_argument("size")
    s.add_argument("frames", type=int)
    s.add_argument("steps", type=int)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "measure":
        measure()
    elif a.cmd == "plan":
        plan(a.budget)
    elif a.cmd == "render":
        single("render", a.size, a.frames, a.steps)
    else:
        single(a.mode, a.size, a.frames, a.steps)


if __name__ == "__main__":
    main()
