"""Escalera anti-OOM: versiones cada vez más ligeras de un trabajo de imagen/video.

Si un trabajo no cabe (lo rechaza el plan o da OOM en plena generación), se
reintenta con el siguiente peldaño en vez de fallar. Cada peldaño explica qué se
redujo para que la interfaz se lo muestre al usuario.

* Imagen: resolución al 75 % y luego al 50 % (múltiplos de 64).
* Video: fotogramas a la mitad (manteniendo 4k+1, lo que exige Wan), luego
  resolución al 75 %, luego 17 fotogramas.
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Rung:
    width: int
    height: int
    frames: int = 1
    note: str = ""


def _round_to(value: int, multiple: int, minimum: int) -> int:
    return max(minimum, (value // multiple) * multiple)


def _video_frames(frames: int) -> int:
    """Número válido de fotogramas para Wan (4k+1), al menos 5."""
    return max(5, ((frames - 1) // 4) * 4 + 1)


def image_ladder(width: int, height: int) -> list[Rung]:
    rungs = [Rung(width, height)]
    for factor, label in ((0.75, "75 %"), (0.5, "50 %")):
        w = _round_to(int(width * factor), 64, 256)
        h = _round_to(int(height * factor), 64, 256)
        if (w, h) != (rungs[-1].width, rungs[-1].height):
            rungs.append(Rung(w, h, note=f"resolución reducida al {label}: {w}x{h}"))
    return rungs


def video_ladder(width: int, height: int, frames: int) -> list[Rung]:
    first = Rung(width, height, _video_frames(frames))
    rungs = [first]
    half = _video_frames(first.frames // 2 + 1)
    if half < first.frames:
        rungs.append(replace(first, frames=half, note=f"fotogramas reducidos a {half}"))
    last = rungs[-1]
    w = _round_to(int(width * 0.75), 32, 256)
    h = _round_to(int(height * 0.75), 32, 256)
    if (w, h) != (last.width, last.height):
        rungs.append(Rung(w, h, last.frames, note=f"resolución reducida al 75 %: {w}x{h}"))
    last = rungs[-1]
    if last.frames > 17:
        rungs.append(replace(last, frames=17, note="fotogramas reducidos a 17"))
    return rungs
