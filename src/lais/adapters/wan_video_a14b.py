"""Backend de video Wan 2.2 I2V-A14B (dos etapas: HighNoise + LowNoise).

A diferencia del 5B (un solo transformer), el A14B usa DOS transformers GGUF:

* ``transformer``  = HighNoise (etapa de ruido alto, timesteps >= boundary)
* ``transformer_2`` = LowNoise  (etapa de ruido bajo, timesteps < boundary)

``boundary_ratio = 0.9`` y ``expand_timesteps = True`` (Wan 2.2 i2v usa
first_frame_mask). El codificador de texto (umt5_xxl) se reutiliza del 5B.
La VAE se carga directo del repo diffusers (ya en formato diffusers, sin
conversión de claves). Memoria: los dos transformers + umt5 + VAE quedan en
RAM (~18 GB en Q2_K) y se cargan a la GPU bloque a bloque con group offloading.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import models_dir
from ..core.errors import BackendUnavailable, ModelNotFound, OutOfMemoryDuringRun
from ..core.models import OffloadPlan, OffloadStrategy

REPO = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"

DEFAULT_NEGATIVE = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，"
    "低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，"
    "形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


@dataclass(frozen=True)
class Wan22A14BAssets:
    transformer_gguf: Path      # HighNoise
    transformer_2_gguf: Path    # LowNoise
    text_encoder: Path

    @classmethod
    def default(cls, root: Path | None = None) -> "Wan22A14BAssets":
        root = root or models_dir()
        return cls(
            transformer_gguf=root / "diffusion_models" / "Wan2.2-I2V-A14B-HighNoise-Q2_K.gguf",
            transformer_2_gguf=root / "diffusion_models" / "Wan2.2-I2V-A14B-LowNoise-Q2_K.gguf",
            text_encoder=root / "text_encoders" / "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        )

    def check(self) -> None:
        for label, path in (
            ("transformer HighNoise", self.transformer_gguf),
            ("transformer_2 LowNoise", self.transformer_2_gguf),
            ("text_encoder", self.text_encoder),
        ):
            if not path.exists():
                raise ModelNotFound(f"Wan 2.2 A14B {label} no encontrado: {path}")


class Wan22A14BVideo:
    """Genera video (mp4) imagen→video con Wan 2.2 I2V-A14B."""

    def __init__(self, assets: Wan22A14BAssets, out_dir: Path) -> None:
        self._assets = assets
        self._out_dir = out_dir
        self._pipe: Any | None = None
        self._torch: Any | None = None
        self.load_report: dict[str, Any] = {}

    def load(self, plan: OffloadPlan) -> None:
        if not plan.feasible:
            raise BackendUnavailable("la política rechazó el trabajo (memoria insuficiente)")
        self._assets.check()
        try:
            import torch
            from diffusers import (
                AutoencoderKLWan,
                GGUFQuantizationConfig,
                UniPCMultistepScheduler,
                WanImageToVideoPipeline,
                WanTransformer3DModel,
            )
            from transformers import AutoConfig, AutoTokenizer, UMT5EncoderModel
        except ImportError as exc:
            raise BackendUnavailable("falta el stack de inferencia (torch + diffusers + transformers)") from exc

        from .comfy_formats import load_comfy_quantized, load_tensors

        self._torch = torch
        dtype = torch.bfloat16

        # --- dos transformers GGUF (HighNoise + LowNoise) -------------------
        transformer = WanTransformer3DModel.from_single_file(
            str(self._assets.transformer_gguf),
            quantization_config=GGUFQuantizationConfig(compute_dtype=dtype),
            config=REPO, subfolder="transformer", torch_dtype=dtype,
        )
        transformer_2 = WanTransformer3DModel.from_single_file(
            str(self._assets.transformer_2_gguf),
            quantization_config=GGUFQuantizationConfig(compute_dtype=dtype),
            config=REPO, subfolder="transformer_2", torch_dtype=dtype,
        )

        # --- texto umt5_xxl (mismo que el 5B) -------------------------------
        with torch.device("meta"):
            text_encoder = UMT5EncoderModel(AutoConfig.from_pretrained(REPO, subfolder="text_encoder"))
        state = load_tensors(
            self._assets.text_encoder,
            lambda k: None if k in ("scaled_fp8", "spiece_model") else k,
        )
        self.load_report["text_encoder"] = load_comfy_quantized(text_encoder, state, dtype=dtype)
        del state
        text_encoder.encoder.embed_tokens = text_encoder.shared
        text_encoder.eval()

        # --- VAE (formato diffusers directo, sin conversión) ----------------
        vae = AutoencoderKLWan.from_pretrained(REPO, subfolder="vae", torch_dtype=torch.float32)

        pipe = WanImageToVideoPipeline(
            tokenizer=AutoTokenizer.from_pretrained(REPO, subfolder="tokenizer"),
            text_encoder=text_encoder,
            transformer=transformer,
            transformer_2=transformer_2,
            vae=vae,
            scheduler=UniPCMultistepScheduler.from_pretrained(REPO, subfolder="scheduler"),
            boundary_ratio=0.9,
            expand_timesteps=False,
        )
        self._apply_offload(pipe, plan)
        self._pipe = pipe

    def _apply_offload(self, pipe: Any, plan: OffloadPlan) -> None:
        from diffusers.hooks import apply_group_offloading

        torch = self._torch
        cuda = torch.device("cuda")
        pipe.vae.enable_tiling()
        from .wan_lowmem import enable_wan_lowmem, enable_wan_vae_lowmem

        enable_wan_lowmem(pipe.transformer)
        enable_wan_lowmem(pipe.transformer_2)
        enable_wan_vae_lowmem(pipe.vae)
        if plan.strategy is OffloadStrategy.FULL_GPU:
            pipe.to(cuda)
            return
        apply_group_offloading(pipe.text_encoder.encoder, onload_device=cuda, offload_type="block_level",
                               num_blocks_per_group=1, use_stream=False, low_cpu_mem_usage=True)
        pipe.text_encoder.shared.to(cuda)
        apply_group_offloading(pipe.transformer, onload_device=cuda, offload_type="block_level",
                               num_blocks_per_group=1, use_stream=False, low_cpu_mem_usage=True)
        apply_group_offloading(pipe.transformer_2, onload_device=cuda, offload_type="block_level",
                               num_blocks_per_group=1, use_stream=False, low_cpu_mem_usage=True)
        pipe.vae.to(cuda)

    def generate(
        self,
        prompt: str,
        *,
        width: int = 832,
        height: int = 480,
        frames: int = 161,
        steps: int = 15,
        fps: int = 24,
        init_image: Path,
        out_path: Path | None = None,
        seed: int | None = None,
        negative_prompt: str | None = None,
    ) -> Path:
        if self._pipe is None or self._torch is None:
            raise BackendUnavailable("llama a load() antes de generate()")
        torch = self._torch
        from diffusers.utils import export_to_video
        from PIL import Image, ImageOps

        self._out_dir.mkdir(parents=True, exist_ok=True)
        target = out_path or (self._out_dir / "video.mp4")
        kwargs: dict[str, Any] = {
            "prompt": prompt, "width": width, "height": height,
            "num_frames": frames, "num_inference_steps": steps, "guidance_scale": 5.0,
            "negative_prompt": negative_prompt or DEFAULT_NEGATIVE,
            "image": ImageOps.fit(Image.open(init_image).convert("RGB"), (width, height),
                                  Image.Resampling.LANCZOS),
        }
        if seed is not None:
            kwargs["generator"] = torch.Generator("cpu").manual_seed(seed)
        try:
            with torch.inference_mode():
                result = self._pipe(**kwargs)
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise OutOfMemoryDuringRun("CUDA OOM generando el video") from exc
        export_to_video(result.frames[0], str(target), fps=fps)
        return target

    def unload(self) -> None:
        self._pipe = None
        if self._torch is not None:
            import gc

            gc.collect()
            try:
                self._torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
