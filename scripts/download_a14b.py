"""Descarga Wan 2.2 I2V-A14B (Q2_K) para reemplazar al 5B.

Baja los DOS transformers (HighNoise + LowNoise) en Q2_K (~9.9 GB) y las configs
del repo diffusers. Reutiliza el umt5_xxl y la VAE ya descargados.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from lais.config import models_dir

from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402

ROOT = models_dir()
GGUF = "QuantStack/Wan2.2-I2V-A14B-GGUF"
CFG = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"

# (ruta en el repo, carpeta destino local)
FILES = [
    ("HighNoise/Wan2.2-I2V-A14B-HighNoise-Q2_K.gguf", "diffusion_models"),
    ("LowNoise/Wan2.2-I2V-A14B-LowNoise-Q2_K.gguf", "diffusion_models"),
    ("VAE/Wan2.1_VAE.safetensors", "vae"),
]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    print("configs:", CFG, flush=True)
    # Solo configs (json/tokenizer/scheduler). Los pesos bf16 del repo NO se bajan.
    snapshot_download(CFG, allow_patterns=["*.json", "*.txt", "*.jinja", "tokenizer/*", "scheduler/*"])
    for name, folder in FILES:
        dest = ROOT / folder / Path(name).name
        if dest.exists():
            print("ya existe:", dest, flush=True)
            continue
        print(f"descargando {name} ...", flush=True)
        staging = ROOT / ".staging"
        p = Path(hf_hub_download(GGUF, name, local_dir=staging))
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), dest)
        print(f"  -> {dest}", flush=True)
    shutil.rmtree(ROOT / ".staging", ignore_errors=True)
    print("listo", flush=True)


if __name__ == "__main__":
    main()
