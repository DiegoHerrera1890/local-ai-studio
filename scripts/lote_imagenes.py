"""Lote nocturno de imágenes con Qwen-Image 2.1 local, reanudable.

Lee un JSON con la lista de prompts (claves: width, height, output_dir, imagenes),
carga el modelo UNA vez y genera cada imagen con el MISMO tamaño (width/height del JSON).

Uso:
    python scripts\\lote_imagenes.py SPEC.json [--seeds 1,2,3,4] [--steps 40] [--only P-01,L-03]

* Orden por semilla: primero las 27 con la semilla 1, luego con la 2... Si la noche se
  corta, ya tienes al menos una versión de cada imagen.
* Reanudable: salta las que ya existen (<id>_s<semilla>.png). Cada imagen se escribe
  primero a un .tmp y luego se renombra, así un corte nunca deja un PNG a medias.
* Mantiene Windows despierto (sin suspender ni hibernar) mientras corre.
* Código de salida 0 = todo hecho; otro = hay que relanzar (ver lote_imagenes.bat).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path

from lais.adapters.qwen_image21 import QwenImage21Assets, QwenImage21Image
from lais.core.models import MemoryEstimate, OffloadPlan, OffloadStrategy


def keep_awake() -> None:
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


# --- vigilante de memoria ----------------------------------------------------------
# Código de salida 3 = "reiniciar por memoria": el .bat reabre el modelo en un proceso
# nuevo (libera TODO) sin contarlo como fallo.
EXIT_MEMORIA = 3
# Entre imágenes: si queda menos que esto, se cierra el modelo y se reabre limpio.
# Con un archivo de paginación de 14 GB (límite ~45 GB) este modelo trabaja normalmente
# con ~1 GB de commit libre (medido: memoria_servidor.csv), así que el commit solo se
# trata como peligro cerca de 0; la RAM física es la señal principal.
MARGEN_RAM_GB, MARGEN_COMMIT_GB = 2.0, 0.3
# Durante una imagen: por debajo de esto se corta ya, antes de que Windows lo mate.
CRITICO_RAM_GB, CRITICO_COMMIT_GB = 1.0, 0.25


class _MemStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def memoria_libre() -> tuple[float, float]:
    """(RAM disponible, memoria comprometida disponible) del sistema, en GB."""
    st = _MemStatus()
    st.dwLength = ctypes.sizeof(_MemStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return st.ullAvailPhys / 1024**3, st.ullAvailPageFile / 1024**3


def vigilar_memoria(log) -> None:  # type: ignore[no-untyped-def]
    """Hilo: si la memoria llega a nivel crítico en mitad de una imagen, sale ya."""
    import threading

    def loop() -> None:
        seguidas = 0  # lecturas críticas consecutivas: los picos breves (p. ej. al terminar
        while True:   # de cargar el modelo) no cuentan; solo un nivel crítico sostenido.
            ram, commit = memoria_libre()
            if ram < CRITICO_RAM_GB or commit < CRITICO_COMMIT_GB:
                seguidas += 1
                if seguidas >= 3:  # ~6 s seguidos
                    log(f"MEMORIA CRÍTICA (RAM libre {ram:.1f} GB, commit libre {commit:.1f} GB): "
                        "cierro el modelo y se reabre")
                    os._exit(EXIT_MEMORIA)
            else:
                seguidas = 0
            time.sleep(2)

    threading.Thread(target=loop, daemon=True).start()


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--only", help="ids separados por comas")
    a = ap.parse_args()

    spec_mtime = Path(a.spec).stat().st_mtime
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    width, height = int(spec["width"]), int(spec["height"])
    assert width % 16 == 0 and height % 16 == 0, "width/height deben ser múltiplos de 16"
    steps = a.steps or int(spec.get("steps", 40))
    seeds = [int(s) for s in a.seeds.split(",")]
    out_dir = Path(spec["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    items = spec["imagenes"]
    if a.only:
        wanted = set(a.only.split(","))
        items = [it for it in items if it["id"] in wanted]
    log_path = out_dir / "lote.log"

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    pending = [(s, it) for s in seeds for it in items
               if not (out_dir / f"{it['id']}_s{s}.png").exists()]
    log(f"inicio: {len(pending)} pendientes de {len(seeds) * len(items)} ({width}x{height}, {steps} pasos)")
    if not pending:
        return 0
    def refs_de(it: dict) -> list[Path]:  # "ref" puede ser una ruta o una lista de rutas
        r = it.get("ref")
        return [Path(p) for p in (r if isinstance(r, list) else [r])] if r else []

    for _, it in pending:
        for ref in refs_de(it):
            if not ref.is_file():
                log(f"ERROR falta la imagen de referencia de {it['id']}: {ref}")
                return 2

    keep_awake()
    ram, commit = memoria_libre()
    log(f"memoria antes de cargar: RAM libre {ram:.1f} GB, commit libre {commit:.1f} GB")
    vigilar_memoria(log)
    backend = QwenImage21Image(QwenImage21Assets.default(), out_dir)
    plan = OffloadPlan(strategy=OffloadStrategy.MODEL_CPU_OFFLOAD, estimate=MemoryEstimate(weights_gib=16.6),
                       gpu_gib=4.0, ram_gib=16.6, vae_tiling=True)
    t0 = time.time()
    backend.load(plan)
    log(f"modelo cargado en {time.time() - t0:.0f} s")

    style, suffix = spec.get("estilo", ""), spec.get("sufijo", "")
    failures = 0
    for i, (seed, it) in enumerate(pending, 1):
        final = out_dir / f"{it['id']}_s{seed}.png"
        tmp = final.with_suffix(".tmp.png")
        # Fondos y objetos sin gente usan su propio inicio de estilo: con el de personajes
        # ("anime screenshot... expressive eyes") el modelo mete un personaje en primer plano.
        start = spec.get("estilo_escenario", style) if it.get("escenario") else style
        prompt = " ".join(p for p in (start, it["prompt"] + ",", suffix) if p)
        ref = refs_de(it) or None
        t1 = time.time()
        try:
            backend.generate(prompt, width=width, height=height, steps=steps, seed=seed,
                             init_image=ref, out_path=tmp)
            os.replace(tmp, final)
            ram, commit = memoria_libre()
            log(f"[{i}/{len(pending)}] OK {final.name} ({time.time() - t1:.0f} s) "
                f"[RAM libre {ram:.1f} GB, commit libre {commit:.1f} GB]")
        except Exception as exc:  # noqa: BLE001 - una imagen fallida no detiene el lote
            failures += 1
            log(f"[{i}/{len(pending)}] ERROR {it['id']} s{seed}: {type(exc).__name__}: {exc}")
            tmp.unlink(missing_ok=True)
        if Path(a.spec).stat().st_mtime != spec_mtime and i < len(pending):
            log("el JSON de prompts cambió: recargo para usar los prompts nuevos")
            return EXIT_MEMORIA  # mismo camino: el .bat reabre y relee el JSON
        ram, commit = memoria_libre()
        if (ram < MARGEN_RAM_GB or commit < MARGEN_COMMIT_GB) and i < len(pending):
            log(f"memoria baja (RAM libre {ram:.1f} GB, commit libre {commit:.1f} GB): "
                "cierro el modelo y se reabre limpio")
            return EXIT_MEMORIA
    log(f"fin: {len(pending) - failures} hechas, {failures} con error")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
