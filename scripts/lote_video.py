"""Lote de clips de video con Wan 2.2 TI2V-5B local, reanudable.

Lee un JSON con la lista de planos (claves: width, height, output_dir, planos), carga el
modelo UNA vez y genera cada clip imagen→video con el MISMO tamaño y fotogramas
(width/height/frames del JSON).

Uso:
    python scripts\\lote_video.py SPEC.json [--only 1,4,9] [--frames 161] [--steps 15]

* Reanudable: salta los clips que ya existen (plano_NN.mp4). Cada clip se escribe a
  un .tmp y luego se renombra, así un corte nunca deja un MP4 a medias.
* Si un clip falla por memoria, se reintenta UNA vez con 97 fotogramas (4 s) y,
  si vuelve a fallar, se marca y se sigue con el siguiente.
* Mantiene Windows despierto mientras corre.
* Código de salida 0 = todo hecho; 2 = error de configuración; 3 = reinicio por
  memoria (el .bat reabre el modelo); 1 = hubo clips con error.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path

from lais.adapters.wan_video_a14b import Wan22A14BAssets, Wan22A14BVideo
from lais.core.errors import OutOfMemoryDuringRun
from lais.core.models import MemoryEstimate, OffloadPlan, OffloadStrategy

EXIT_MEMORIA = 3
MARGEN_RAM_GB, MARGEN_COMMIT_GB = 3.0, 1.0
CRITICO_RAM_GB, CRITICO_COMMIT_GB = 1.5, 0.5
FPS = 24


def keep_awake() -> None:
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


class _MemStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def memoria_libre() -> tuple[float, float]:
    st = _MemStatus()
    st.dwLength = ctypes.sizeof(_MemStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return st.ullAvailPhys / 1024**3, st.ullAvailPageFile / 1024**3


def vigilar_memoria(log) -> None:  # type: ignore[no-untyped-def]
    import threading

    def loop() -> None:
        seguidas = 0
        while True:
            ram, commit = memoria_libre()
            if ram < CRITICO_RAM_GB or commit < CRITICO_COMMIT_GB:
                seguidas += 1
                if seguidas >= 3:
                    log(f"MEMORIA CRÍTICA (RAM libre {ram:.1f} GB, commit libre {commit:.1f} GB): cierro y reabro")
                    os._exit(EXIT_MEMORIA)
            else:
                seguidas = 0
            time.sleep(2)

    threading.Thread(target=loop, daemon=True).start()


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--only", help="números de plano separados por comas")
    ap.add_argument("--frames", type=int)
    ap.add_argument("--steps", type=int)
    a = ap.parse_args()

    spec_mtime = Path(a.spec).stat().st_mtime
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    width, height = int(spec["width"]), int(spec["height"])
    assert width % 16 == 0 and height % 16 == 0, "width/height deben ser múltiplos de 16"
    frames = a.frames or int(spec.get("frames", 161))
    steps = a.steps or int(spec.get("steps", 15))
    seed_base = int(spec.get("seed_base", 1000))
    out_dir = Path(spec["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    planos = spec["planos"]
    if a.only:
        wanted = {int(x) for x in a.only.split(",")}
        planos = [p for p in planos if int(p["n"]) in wanted]
    log_path = out_dir / "lote_video.log"

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    pending = [p for p in planos if not (out_dir / f"plano_{int(p['n']):02d}.mp4").exists()]
    log(f"inicio: {len(pending)} clips pendientes de {len(planos)} "
        f"({width}x{height}, {frames} fotogramas ≈ {frames / FPS:.1f} s, {steps} pasos)")
    if not pending:
        return 0

    for p in pending:
        img = Path(p["imagen"])
        if not img.is_file():
            log(f"ERROR falta el keyframe del plano {p['n']}: {img}")
            return 2

    keep_awake()
    ram, commit = memoria_libre()
    log(f"memoria antes de cargar: RAM libre {ram:.1f} GB, commit libre {commit:.1f} GB")
    vigilar_memoria(log)
    backend = Wan22A14BVideo(Wan22A14BAssets.default(), out_dir)
    plan = OffloadPlan(strategy=OffloadStrategy.MODEL_CPU_OFFLOAD, estimate=MemoryEstimate(weights_gib=18.0),
                       gpu_gib=4.0, ram_gib=18.0, vae_tiling=True)
    t0 = time.time()
    backend.load(plan)
    log(f"modelo cargado en {time.time() - t0:.0f} s")

    failures = 0
    for i, p in enumerate(pending, 1):
        n = int(p["n"])
        final = out_dir / f"plano_{n:02d}.mp4"
        tmp = final.with_suffix(".tmp.mp4")
        seed = seed_base + n
        t1 = time.time()
        ok = False
        for intento, f in enumerate((frames, 97), 1):
            try:
                backend.generate(p["prompt"], width=width, height=height, frames=f, steps=steps,
                                 init_image=Path(p["imagen"]), out_path=tmp, seed=seed)
                os.replace(tmp, final)
                log(f"[{i}/{len(pending)}] OK plano_{n:02d}.mp4 ({f}f, {time.time() - t1:.0f} s)")
                ok = True
                break
            except (OutOfMemoryDuringRun, RuntimeError, MemoryError) as exc:
                msg = f"{type(exc).__name__}: {str(exc)[:120]}"
                if intento == 1 and f > 97:
                    log(f"[{i}/{len(pending)}] REINTENTO plano {n} con 97f ({msg})")
                    tmp.unlink(missing_ok=True)
                    continue
                log(f"[{i}/{len(pending)}] ERROR plano {n}: {msg}")
                tmp.unlink(missing_ok=True)
        if not ok:
            failures += 1
        if Path(a.spec).stat().st_mtime != spec_mtime and i < len(pending):
            log("el JSON cambió: recargo")
            return EXIT_MEMORIA
        ram, commit = memoria_libre()
        if (ram < MARGEN_RAM_GB or commit < MARGEN_COMMIT_GB) and i < len(pending):
            log(f"memoria baja (RAM libre {ram:.1f} GB, commit libre {commit:.1f} GB): cierro y reabro limpio")
            return EXIT_MEMORIA
    log(f"fin: {len(pending) - failures} clips hechos, {failures} con error")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
