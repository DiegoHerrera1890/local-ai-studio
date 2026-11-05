"""FLUX image backend via HuggingFace ``diffusers`` (no ComfyUI dependency).

The heavy imports (torch, diffusers) are lazy and happen inside ``load()`` so
that the rest of the app (core, estimator, policy, tests) runs without the
multi-GB inference stack installed. The :class:`OffloadPlan` decided by the
policy layer is translated here into concrete diffusers offload calls, which
replicate ComfyUI's VRAM<->RAM behaviour programmatically.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..core.errors import BackendUnavailable, ModelNotFound, OutOfMemoryDuringRun
from ..core.models import OffloadPlan, OffloadStrategy


@dataclass(frozen=True)
class FluxAssets:
    """Local file paths for a FLUX pipeline assembled from separate files."""

    transformer_gguf: Path  # e.g. flux1-dev-Q4_K_S.gguf
    clip_l: Path            # clip_l.safetensors
    t5_gguf: Path           # t5-v1_1-xxl-encoder-Q5_K_M.gguf
    vae: Path               # ae.safetensors

    def check(self) -> None:
        for label, p in {
            "transformer": self.transformer_gguf,
            "clip_l": self.clip_l,
            "t5": self.t5_gguf,
            "vae": self.vae,
        }.items():
            if not p.exists():
                raise ModelNotFound(f"FLUX {label} weight missing: {p}")


class DiffusersFluxImage:
    """Concrete :class:`ImageBackend` for FLUX.1-dev in GGUF form."""

    def __init__(self, assets: FluxAssets, out_dir: Path) -> None:
        self._assets = assets
        self._out_dir = out_dir
        self._pipe: Any | None = None
        self._torch: Any | None = None

    def load(self, plan: OffloadPlan) -> None:
        if not plan.feasible:
            raise BackendUnavailable("policy rejected this job (insufficient memory)")
        self._assets.check()
        try:
            import torch
            from diffusers import FluxPipeline, FluxTransformer2DModel, GGUFQuantizationConfig
        except ImportError as exc:  # inference extra not installed yet
            raise BackendUnavailable(
                "inference stack missing; install with the 'infer' extra "
                "(torch + diffusers + gguf). Estimator/policy still work without it."
            ) from exc

        self._torch = torch
        transformer = FluxTransformer2DModel.from_single_file(
            str(self._assets.transformer_gguf),
            quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
            torch_dtype=torch.bfloat16,
        )
        pipe = FluxPipeline.from_pretrained(
            "black-forest-labs/FLUX.1-dev",
            transformer=transformer,
            torch_dtype=torch.bfloat16,
        )
        self._apply_offload(pipe, plan)
        self._pipe = pipe

    def _apply_offload(self, pipe: Any, plan: OffloadPlan) -> None:
        """Map our OffloadPlan onto diffusers' memory features."""
        if plan.vae_tiling:
            pipe.enable_vae_tiling()
            pipe.enable_vae_slicing()

        if plan.strategy is OffloadStrategy.FULL_GPU:
            pipe.to("cuda")
        elif plan.strategy is OffloadStrategy.MODEL_CPU_OFFLOAD:
            pipe.enable_model_cpu_offload()
        elif plan.strategy is OffloadStrategy.SEQUENTIAL_OFFLOAD:
            pipe.enable_sequential_cpu_offload()
        else:
            # Any other strategy on a diffusion pipe -> safest is model offload.
            pipe.enable_model_cpu_offload()

    def generate(
        self,
        prompt: str,
        *,
        width: int,
        height: int,
        steps: int,
        init_image: Path | None = None,
        out_path: Path | None = None,
    ) -> Path:
        if self._pipe is None or self._torch is None:
            raise BackendUnavailable("call load() before generate()")
        torch = self._torch
        self._out_dir.mkdir(parents=True, exist_ok=True)
        target = out_path or (self._out_dir / "image.png")
        try:
            result = self._pipe(
                prompt=prompt,
                width=width,
                height=height,
                num_inference_steps=steps,
            )
        except torch.cuda.OutOfMemoryError as exc:  # type: ignore[attr-defined]
            torch.cuda.empty_cache()
            raise OutOfMemoryDuringRun("CUDA OOM during image generation") from exc
        result.images[0].save(target)
        return target

    def unload(self) -> None:
        if self._pipe is not None:
            del self._pipe
            self._pipe = None
        if self._torch is not None:
            try:
                self._torch.cuda.empty_cache()
            except Exception:
                pass
