"""Descarga los pesos locales (formato ComfyUI) a ``LAIS_MODELS_DIR`` (por defecto ``~/.local-ai-studio/models``).

Deja cada archivo en la ruta que esperan ``QwenImage21Assets.default()`` y
``Wan22Assets.default()``, y precarga en la caché de HF (estándar de Hugging Face) las
configuraciones/tokenizadores de los repos diffusers (solo unos MB).

Uso:
    python scripts\\download_models.py            # Qwen-Image 2.1 (~17.3 GB)
    python scripts\\download_models.py --wan      # + Wan 2.2 TI2V-5B (~11.6 GB)
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from lais.config import models_dir

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402

ROOT = models_dir()

# (repo, archivo en el repo, destino relativo a ROOT)
QWEN = [
    ("Comfy-Org/Qwen-Image-2.1", "diffusion_models/qwen_image_2.1_int8_convrot.safetensors",
     "diffusion_models/qwen_image_2.1_int8_convrot.safetensors"),
    ("Comfy-Org/Qwen-Image-2.1", "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
     "text_encoders/qwen3vl_8b_int8_convrot.safetensors"),
    ("Comfy-Org/Qwen-Image-2.1", "vae/qwen_image_2.1_vae_bf16.safetensors",
     "vae/qwen_image_2.1_vae_bf16.safetensors"),
]
WAN = [
    ("QuantStack/Wan2.2-TI2V-5B-GGUF", "Wan2.2-TI2V-5B-Q4_K_M.gguf",
     "diffusion_models/Wan2.2-TI2V-5B-Q4_K_M.gguf"),
    ("Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
     "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
    ("Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/vae/wan2.2_vae.safetensors",
     "vae/wan2.2_vae.safetensors"),
]
# Solo configuración: los pesos de estos repos NO se usan (se cargan los de ComfyUI).
CONFIGS = {
    "Qwen/Qwen-Image-2.1": ["*.json", "*.jinja", "*.txt", "processor/*"],
    "Wan-AI/Wan2.2-TI2V-5B-Diffusers": ["*.json", "tokenizer/*", "scheduler/*"],
}


def fetch(repo: str, filename: str, dest: str) -> None:
    target = ROOT / dest
    if target.exists():
        print(f"ya existe: {target}")
        return
    print(f"descargando {repo}/{filename} ...")
    staging = ROOT / ".staging"
    path = Path(hf_hub_download(repo, filename, local_dir=staging))
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), target)
    print(f"  -> {target}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wan", action="store_true", help="descargar también Wan 2.2 TI2V-5B (video)")
    args = parser.parse_args()

    jobs = QWEN + (WAN if args.wan else [])
    repos = ["Qwen/Qwen-Image-2.1"] + (["Wan-AI/Wan2.2-TI2V-5B-Diffusers"] if args.wan else [])
    for repo in repos:
        print(f"configs: {repo}")
        snapshot_download(repo, allow_patterns=CONFIGS[repo])
    for job in jobs:
        fetch(*job)
    shutil.rmtree(ROOT / ".staging", ignore_errors=True)
    print("listo")


if __name__ == "__main__":
    main()
