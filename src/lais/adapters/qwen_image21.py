"""Backend Qwen-Image 2.1 (texto→imagen y edición con imagen) con los pesos de ComfyUI.

Usa ``diffusers.QwenImage21Pipeline`` montado a mano con los archivos locales:

* DiT ``qwen_image_2.1_int8_convrot.safetensors`` (int8 + ConvRot, 7.3 GB)
* texto ``qwen3vl_8b_int8_convrot.safetensors`` (Qwen3-VL int8 + ConvRot, 8.7 GB)
* VAE ``qwen_image_2.1_vae_bf16.safetensors``

Del repo ``Qwen/Qwen-Image-2.1`` solo se descargan las configuraciones, el
scheduler y el procesador (unos MB). Los pesos int8 se usan tal cual (sin
descomprimir) con :mod:`lais.adapters.comfy_formats`.

Memoria: con 8 GB de VRAM, DiT y codificador de texto no caben enteros, así que
se usa *group offloading* por bloques (los bloques pasan a la GPU justo antes de
usarse, con streams CUDA). El OffloadPlan de la política decide la estrategia.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import models_dir
from ..core.errors import BackendUnavailable, ModelNotFound, OutOfMemoryDuringRun
from ..core.models import OffloadPlan, OffloadStrategy

REPO = "Qwen/Qwen-Image-2.1"


@dataclass(frozen=True)
class QwenImage21Assets:
    transformer: Path
    text_encoder: Path
    vae: Path

    @classmethod
    def default(cls, root: Path | None = None) -> QwenImage21Assets:
        root = root or models_dir()
        return cls(
            transformer=root / "diffusion_models" / "qwen_image_2.1_int8_convrot.safetensors",
            text_encoder=root / "text_encoders" / "qwen3vl_8b_int8_convrot.safetensors",
            vae=root / "vae" / "qwen_image_2.1_vae_bf16.safetensors",
        )

    def check(self) -> None:
        for label, path in (("transformer", self.transformer), ("text_encoder", self.text_encoder), ("vae", self.vae)):
            if not path.exists():
                raise ModelNotFound(f"Qwen-Image 2.1 {label} no encontrado: {path}")


class QwenImage21Image:
    """Concreto de :class:`ImageBackend` para Qwen-Image 2.1."""

    def __init__(self, assets: QwenImage21Assets, out_dir: Path) -> None:
        self._assets = assets
        self._out_dir = out_dir
        self._pipe: Any | None = None
        self._torch: Any | None = None
        self.load_report: dict[str, Any] = {}

    # ------------------------------------------------------------------ carga
    def load(self, plan: OffloadPlan) -> None:
        if not plan.feasible:
            raise BackendUnavailable("la política rechazó el trabajo (memoria insuficiente)")
        self._assets.check()
        try:
            import torch
            from accelerate import init_empty_weights
            from diffusers import (
                AutoencoderKLQwenImage21,
                FlowMatchEulerDiscreteScheduler,
                QwenImage21Pipeline,
                QwenImage21Transformer2DModel,
            )
            from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration
        except ImportError as exc:
            raise BackendUnavailable(
                "falta el stack de inferencia (torch + diffusers main + transformers): "
                "see the Install section of the README"
            ) from exc

        from .comfy_formats import (
            fit_shapes_to_model,
            load_comfy_quantized,
            load_tensors,
            qwen3vl_text_encoder_key,
            split_fused_gate_up,
            wan22_vae_key,
        )

        self._torch = torch
        dtype = torch.bfloat16

        with init_empty_weights():
            transformer = QwenImage21Transformer2DModel.from_config(
                QwenImage21Transformer2DModel.load_config(REPO, subfolder="transformer")
            )
        state = load_tensors(self._assets.transformer)
        split_fused_gate_up(state)
        self.load_report["transformer"] = load_comfy_quantized(transformer, state, dtype=dtype)
        del state

        with init_empty_weights():
            text_encoder = Qwen3VLForConditionalGeneration(AutoConfig.from_pretrained(REPO, subfolder="text_encoder"))
        state = load_tensors(self._assets.text_encoder, qwen3vl_text_encoder_key)
        self.load_report["text_encoder"] = load_comfy_quantized(text_encoder, state, dtype=dtype)
        del state
        text_encoder.eval()

        with init_empty_weights():
            vae = AutoencoderKLQwenImage21.from_config(AutoencoderKLQwenImage21.load_config(REPO, subfolder="vae"))
        state = load_tensors(self._assets.vae, wan22_vae_key)
        fit_shapes_to_model(state, vae)
        state = {k: v.to(dtype) for k, v in state.items()}
        vae.load_state_dict(state, strict=True, assign=True)
        del state

        pipe = QwenImage21Pipeline(
            scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(REPO, subfolder="scheduler"),
            vae=vae,
            text_encoder=text_encoder,
            processor=AutoProcessor.from_pretrained(REPO, subfolder="processor"),
            transformer=transformer,
        )
        self._apply_offload(pipe, plan)
        self._pipe = pipe

    def _apply_offload(self, pipe: Any, plan: OffloadPlan) -> None:
        """Traduce el OffloadPlan a la colocación de módulos en GPU/CPU."""
        from diffusers.hooks import apply_group_offloading

        torch = self._torch
        cuda = torch.device("cuda")
        if plan.vae_tiling and hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()

        if plan.strategy is OffloadStrategy.FULL_GPU:
            pipe.to(cuda)
            return
        # El codificador de texto (8.7 GB) nunca cabe entero en 8 GB: por bloques.
        # OJO: group offloading solo agrupa las ModuleList que son hijas DIRECTAS del
        # módulo; en Qwen3-VL las capas están en model.language_model.layers y
        # model.visual.blocks, así que se aplica a esos submódulos por separado.
        # Sin CUDA streams: con use_stream + low_cpu_mem_usage, diffusers no devuelve a
        # la CPU los buffers (nuestros pesos int8 son buffers) y la VRAM crece capa a
        # capa hasta el OOM (medido: 7.7 GB con streams frente a 1.4 GB sin ellos).
        streamed = False
        text_model = pipe.text_encoder.model
        for part in (text_model.language_model, text_model.visual):
            apply_group_offloading(
                part, onload_device=cuda, offload_type="block_level",
                num_blocks_per_group=1, use_stream=streamed, low_cpu_mem_usage=True,
            )
        pipe.text_encoder.lm_head.to(cuda)
        apply_group_offloading(
            pipe.transformer, onload_device=cuda, offload_type="block_level",
            num_blocks_per_group=1, use_stream=streamed, low_cpu_mem_usage=True,
        )
        pipe.vae.to(cuda)

    # ------------------------------------------------------------- generación
    def generate(
        self,
        prompt: str,
        *,
        width: int,
        height: int,
        steps: int,
        init_image: Path | list[Path] | None = None,
        out_path: Path | None = None,
        seed: int | None = None,
    ) -> Path:
        """``init_image`` admite una ruta o una lista de rutas (varias referencias)."""
        if self._pipe is None or self._torch is None:
            raise BackendUnavailable("llama a load() antes de generate()")
        torch = self._torch
        from PIL import Image

        self._out_dir.mkdir(parents=True, exist_ok=True)
        target = out_path or (self._out_dir / "image.png")
        kwargs: dict[str, Any] = {"prompt": prompt, "width": width, "height": height, "num_inference_steps": steps}
        if init_image:
            refs = init_image if isinstance(init_image, list) else [init_image]
            images = [Image.open(p).convert("RGB") for p in refs]
            kwargs["image"] = images if len(images) > 1 else images[0]
        if seed is not None:
            kwargs["generator"] = torch.Generator("cpu").manual_seed(seed)
        try:
            with torch.inference_mode():
                result = self._pipe(**kwargs)
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise OutOfMemoryDuringRun("CUDA OOM generando la imagen") from exc
        result.images[0].save(target)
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
