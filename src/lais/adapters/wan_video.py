"""Backend de video Wan 2.2 TI2V-5B (texto→video e imagen→video) con los pesos locales.

* transformer ``Wan2.2-TI2V-5B-Q4_K_M.gguf`` (GGUF, diffusers GGUFQuantizationConfig)
* texto ``umt5_xxl_fp8_e4m3fn_scaled.safetensors`` (fp8 escalado, :mod:`comfy_formats`)
* VAE ``wan2.2_vae.safetensors`` (formato original → diffusers)

Del repo ``Wan-AI/Wan2.2-TI2V-5B-Diffusers`` solo se descargan configuraciones,
scheduler y tokenizador. Memoria: group offloading por bloques SIN streams (con
streams diffusers no devuelve a la CPU los pesos guardados como buffers).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import models_dir
from ..core.errors import BackendUnavailable, ModelNotFound, OutOfMemoryDuringRun
from ..core.models import OffloadPlan, OffloadStrategy

REPO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
# Prompt negativo oficial de Wan 2.2 (penaliza, entre otras cosas, el video estático:
# 静态/静止/静止不动的画面). Sin él el modelo tiende a mover solo la cámara.
DEFAULT_NEGATIVE = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，"
    "低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，"
    "形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


@dataclass(frozen=True)
class Wan22Assets:
    transformer_gguf: Path
    text_encoder: Path
    vae: Path

    @classmethod
    def default(cls, root: Path | None = None) -> Wan22Assets:
        root = root or models_dir()
        return cls(
            transformer_gguf=root / "diffusion_models" / "Wan2.2-TI2V-5B-Q4_K_M.gguf",
            text_encoder=root / "text_encoders" / "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
            vae=root / "vae" / "wan2.2_vae.safetensors",
        )

    def check(self) -> None:
        for label, path in (("transformer", self.transformer_gguf), ("text_encoder", self.text_encoder), ("vae", self.vae)):
            if not path.exists():
                raise ModelNotFound(f"Wan 2.2 {label} no encontrado: {path}")


class Wan22Video:
    """Genera video (mp4) con Wan 2.2 TI2V-5B."""

    def __init__(self, assets: Wan22Assets, out_dir: Path) -> None:
        self._assets = assets
        self._out_dir = out_dir
        self._pipe: Any | None = None
        self._i2v: Any | None = None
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
                WanPipeline,
                WanTransformer3DModel,
            )
            from transformers import AutoConfig, AutoTokenizer, UMT5EncoderModel
        except ImportError as exc:
            raise BackendUnavailable("falta el stack de inferencia (torch + diffusers + transformers)") from exc

        from .comfy_formats import fit_shapes_to_model, load_comfy_quantized, load_tensors, wan22_vae_key

        self._torch = torch
        dtype = torch.bfloat16

        transformer = WanTransformer3DModel.from_single_file(
            str(self._assets.transformer_gguf),
            quantization_config=GGUFQuantizationConfig(compute_dtype=dtype),
            config=REPO, subfolder="transformer", torch_dtype=dtype,
        )

        with torch.device("meta"):
            text_encoder = UMT5EncoderModel(AutoConfig.from_pretrained(REPO, subfolder="text_encoder"))
        state = load_tensors(
            self._assets.text_encoder,
            lambda k: None if k in ("scaled_fp8", "spiece_model") else k,
        )
        self.load_report["text_encoder"] = load_comfy_quantized(text_encoder, state, dtype=dtype)
        del state
        # encoder.embed_tokens comparte pesos con shared (atados en UMT5).
        text_encoder.encoder.embed_tokens = text_encoder.shared
        text_encoder.eval()

        with torch.device("meta"):
            vae = AutoencoderKLWan.from_config(AutoencoderKLWan.load_config(REPO, subfolder="vae"))
        state = load_tensors(self._assets.vae, wan22_vae_key)
        fit_shapes_to_model(state, vae)
        vae.load_state_dict({k: v.to(torch.float32) for k, v in state.items()}, strict=True, assign=True)
        del state

        pipe = WanPipeline(
            tokenizer=AutoTokenizer.from_pretrained(REPO, subfolder="tokenizer"),
            text_encoder=text_encoder,
            transformer=transformer,
            vae=vae,
            scheduler=UniPCMultistepScheduler.from_pretrained(REPO, subfolder="scheduler"),
            expand_timesteps=True,
        )
        self._apply_offload(pipe, plan)
        self._pipe = pipe

    def _apply_offload(self, pipe: Any, plan: OffloadPlan) -> None:
        from diffusers.hooks import apply_group_offloading

        torch = self._torch
        cuda = torch.device("cuda")
        # Siempre por tiles: aunque el transformer use poca memoria, decodificar
        # decenas de fotogramas de golpe es justo donde el VAE de video hace OOM.
        pipe.vae.enable_tiling()
        # Modo de baja memoria (resultado idéntico): modulación compacta + bloques y
        # autoatención por trozos. Debe instalarse ANTES del group offloading, que
        # envuelve el forward de cada bloque.
        from .wan_lowmem import enable_wan_lowmem, enable_wan_vae_lowmem

        enable_wan_lowmem(pipe.transformer)
        enable_wan_vae_lowmem(pipe.vae)
        if plan.strategy is OffloadStrategy.FULL_GPU:
            pipe.to(cuda)
            return
        # UMT5: bloques en encoder.block (anidados) → se aplica al encoder.
        apply_group_offloading(pipe.text_encoder.encoder, onload_device=cuda, offload_type="block_level",
                               num_blocks_per_group=1, use_stream=False, low_cpu_mem_usage=True)
        pipe.text_encoder.shared.to(cuda)
        apply_group_offloading(pipe.transformer, onload_device=cuda, offload_type="block_level",
                               num_blocks_per_group=1, use_stream=False, low_cpu_mem_usage=True)
        pipe.vae.to(cuda)

    def generate(
        self,
        prompt: str,
        *,
        width: int = 832,
        height: int = 480,
        frames: int = 97,
        steps: int = 15,
        fps: int = 24,
        init_image: Path | None = None,
        out_path: Path | None = None,
        seed: int | None = None,
        negative_prompt: str | None = None,
    ) -> Path:
        if self._pipe is None or self._torch is None:
            raise BackendUnavailable("llama a load() antes de generate()")
        torch = self._torch
        from diffusers.utils import export_to_video

        self._out_dir.mkdir(parents=True, exist_ok=True)
        target = out_path or (self._out_dir / "video.mp4")
        kwargs: dict[str, Any] = {
            "prompt": prompt, "width": width, "height": height,
            "num_frames": frames, "num_inference_steps": steps, "guidance_scale": 5.0,
            "negative_prompt": negative_prompt or DEFAULT_NEGATIVE,
        }
        if seed is not None:
            kwargs["generator"] = torch.Generator("cpu").manual_seed(seed)
        pipe = self._pipe
        if init_image is not None:
            from diffusers import WanImageToVideoPipeline
            from PIL import Image, ImageOps

            if self._i2v is None:
                # components no incluye la config: TI2V necesita expand_timesteps=True.
                self._i2v = WanImageToVideoPipeline(**pipe.components, expand_timesteps=True)
            pipe = self._i2v
            # Recorte centrado a la proporción del video (sin deformar la imagen).
            kwargs["image"] = ImageOps.fit(Image.open(init_image).convert("RGB"), (width, height),
                                           Image.Resampling.LANCZOS)
        try:
            with torch.inference_mode():
                result = pipe(**kwargs)
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise OutOfMemoryDuringRun("CUDA OOM generando el video") from exc
        export_to_video(result.frames[0], str(target), fps=fps)
        return target

    def unload(self) -> None:
        self._pipe = None
        self._i2v = None
        if self._torch is not None:
            import gc

            gc.collect()
            try:
                self._torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
