"""Cliente de la API de imágenes de Local AI Studio (para automatizar desde otra sesión).

Genera UNA imagen y, al terminar, imprime la ruta absoluta donde se guardó.
Requiere el servidor en marcha (http://127.0.0.1:8000). Ver docs/API.md.
--image y --out-dir con rutas externas requieren LAIS_ALLOW_EXTERNAL_PATHS=1 en el servidor.

Uso:
    python scripts/api_image.py "prompt" [--image RUTA] [--out-dir DIR] [--name archivo.png]
                                [--width 1024] [--height 1024] [--steps 40] [--seed N]

Salida: una línea "OK <ruta>" (código 0) o "ERROR <mensaje>" (código 1).
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request

API = "http://127.0.0.1:8000/api/image"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--image", help="imagen de referencia (ruta absoluta) para editar/transformar")
    ap.add_argument("--out-dir", help="carpeta donde guardar (por defecto outputs/)")
    ap.add_argument("--name", help="nombre del archivo, p. ej. escena_01.png")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--model", default="qwen-image-2.1")
    a = ap.parse_args()

    body = {"model": a.model, "prompt": a.prompt, "width": a.width, "height": a.height,
            "steps": a.steps, "seed": a.seed, "init_image": a.image,
            "output_dir": a.out_dir, "output_name": a.name}
    req = urllib.request.Request(API, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        # Sin límite de espera: la generación puede tardar varios minutos.
        with urllib.request.urlopen(req) as resp:
            result = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        print(f"ERROR no se pudo conectar con {API}: {exc}")
        return 1
    if result.get("ok"):
        print(f"OK {result['path']}  ({result['seconds']} s)")
        return 0
    print(f"ERROR {result.get('error', result)}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
