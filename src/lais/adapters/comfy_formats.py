"""Carga de pesos en formatos de ComfyUI dentro de modelos diffusers/transformers.

Formatos soportados (según los archivos de pesos en formato ComfyUI):

* ``int8_tensorwise`` + ConvRot (comfy-quants): cada Linear cuantizada guarda
  ``<capa>.weight`` int8 [out, in], ``<capa>.weight_scale`` fp32 [out, 1] y un
  marcador ``<capa>.comfy_quant`` (JSON en uint8) con
  ``{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}``.
  ConvRot rota los pesos con una matriz de Hadamard "regular" H (Kronecker de
  H4, normalizada) en grupos de 256 columnas: ``W_rot = W @ H^T``. Como H es
  simétrica y ortogonal, en el forward basta rotar la activación:
  ``y = (x @ H) @ (q * s)^T``. Matemática tomada de comfy_kitchen (Apache-2.0),
  que se usa como backend rápido si está instalado.
* ``fp8_e4m3fn`` escalado (``*_fp8_e4m3fn_scaled``): ``<capa>.weight`` fp8 y
  ``<capa>.scale_weight`` escalar fp32; peso real = ``weight.float() * scale``.
* VAE de Wan 2.2 / Qwen-Image 2.1 en formato original (``encoder.downsamples``…):
  renombrado al formato diffusers con el mismo mapeo que el script oficial
  ``scripts/convert_wan_to_diffusers.py`` de diffusers (Apache-2.0).

Todo es "perezoso": los imports pesados (torch, safetensors) ocurren dentro de las
funciones, para que el resto de la app funcione sin el stack de inferencia.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Hadamard / ConvRot (implementación propia y portable; misma matemática que
# comfy_kitchen.tensor.int8_utils)
# ---------------------------------------------------------------------------
_HADAMARD_CACHE: dict[tuple[int, str, Any], Any] = {}


def build_hadamard(size: int, device: Any = "cpu", dtype: Any = None) -> Any:
    """Hadamard regular normalizado de tamaño potencia de 4 (simétrico y ortogonal)."""
    import torch

    dtype = dtype or torch.float32
    key = (size, str(device), dtype)
    if key in _HADAMARD_CACHE:
        return _HADAMARD_CACHE[key]
    if size < 4 or (size & (size - 1)) != 0 or math.log(size, 4) % 1 != 0:
        raise ValueError(f"el tamaño de Hadamard debe ser potencia de 4, llegó {size}")
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=dtype, device=device
    )
    h = h4
    while h.shape[0] < size:
        h = torch.kron(h, h4)
    h = h / (size**0.5)
    _HADAMARD_CACHE[key] = h
    return h


def rotate_groups(x: Any, group: int) -> Any:
    """Aplica ``x @ H`` por grupos de ``group`` en la última dimensión."""
    shape = x.shape
    h = build_hadamard(group, device=x.device, dtype=x.dtype)
    return (x.reshape(-1, shape[-1] // group, group) @ h).reshape(shape)


def _comfy_kitchen() -> Any | None:
    try:
        import comfy_kitchen  # type: ignore[import-not-found]

        return comfy_kitchen if hasattr(comfy_kitchen, "int8_linear") else None
    except Exception:  # noqa: BLE001 - backend opcional
        return None


def _make_modules() -> tuple[type, type, type]:
    """Crea las clases nn.Module (import perezoso de torch)."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    ck = _comfy_kitchen()

    class Int8ConvRotLinear(nn.Module):
        """Linear con peso int8 por filas (+ConvRot opcional), sin descomprimir en memoria."""

        def __init__(self, in_features: int, out_features: int, bias: bool,
                     convrot: bool, group: int) -> None:
            super().__init__()
            self.in_features, self.out_features = in_features, out_features
            self.convrot, self.group = convrot, group
            self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.int8))
            self.register_buffer("weight_scale", torch.empty(out_features, 1, dtype=torch.float32))
            if bias:
                self.register_buffer("bias", torch.empty(out_features, dtype=torch.bfloat16))
            else:
                self.bias = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if ck is not None and x.is_cuda:
                return ck.int8_linear(
                    x, self.weight, self.weight_scale, self.bias, out_dtype=x.dtype,
                    convrot=self.convrot, convrot_groupsize=self.group,
                )
            if self.convrot:
                x = rotate_groups(x, self.group)
            w = self.weight.to(x.dtype) * self.weight_scale.to(x.dtype)
            b = None if self.bias is None else self.bias.to(x.dtype)
            return F.linear(x, w, b)

        def dequantized(self) -> torch.Tensor:
            """Peso original en fp32 (para pruebas)."""
            w = self.weight.float() * self.weight_scale
            if self.convrot:
                w = rotate_groups(w, self.group)  # H simétrica: H^-1 = H
            return w

    class Int8ConvRotEmbedding(nn.Module):
        """Embedding int8 por filas: descomprime solo las filas consultadas."""

        def __init__(self, num: int, dim: int, convrot: bool, group: int) -> None:
            super().__init__()
            self.num_embeddings, self.embedding_dim = num, dim
            self.convrot, self.group = convrot, group
            self.register_buffer("weight", torch.empty(num, dim, dtype=torch.int8))
            self.register_buffer("weight_scale", torch.empty(num, 1, dtype=torch.float32))

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            # La tabla puede quedarse en CPU (offloading): se consultan allí solo las
            # filas pedidas y el resultado vuelve al dispositivo de los ids.
            target = ids.device
            local = ids.to(self.weight.device)
            rows = F.embedding(local, self.weight).float() * F.embedding(local, self.weight_scale)
            if self.convrot:
                rows = rotate_groups(rows, self.group)
            return rows.to(device=target, dtype=torch.bfloat16)

    class Fp8ScaledLinear(nn.Module):
        """Linear con peso fp8 e4m3 y escala escalar (formato *_fp8_e4m3fn_scaled).

        El fp8 se guarda como ``qweight``; ``weight`` devuelve un tensor mínimo del
        tipo de cálculo (bf16). Motivo: T5/UMT5 de transformers convierte la
        activación a ``wo.weight.dtype`` antes de llamar a la capa, y con un peso
        fp8 convertiría la activación a fp8 (sin soporte de mul en CUDA y con
        pérdida de precisión).
        """

        def __init__(self, in_features: int, out_features: int, bias: bool) -> None:
            super().__init__()
            self.in_features, self.out_features = in_features, out_features
            self.register_buffer("qweight", torch.empty(out_features, in_features, dtype=torch.float8_e4m3fn))
            self.register_buffer("scale_weight", torch.ones((), dtype=torch.float32))
            self.register_buffer("dtype_probe", torch.zeros(1, dtype=torch.bfloat16), persistent=False)
            if bias:
                self.register_buffer("bias", torch.empty(out_features, dtype=torch.float16))
            else:
                self.bias = None

        @property
        def weight(self) -> torch.Tensor:  # type: ignore[override]
            return self.dtype_probe

        def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):  # type: ignore[no-untyped-def]
            if prefix + "weight" in state_dict:
                state_dict[prefix + "qweight"] = state_dict.pop(prefix + "weight")
            super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            dtype = x.dtype if x.is_floating_point() and x.element_size() >= 2 else torch.bfloat16
            x = x.to(dtype)
            w = self.qweight.to(dtype) * self.scale_weight.to(dtype)
            b = None if self.bias is None else self.bias.to(dtype)
            return F.linear(x, w, b)

    return Int8ConvRotLinear, Int8ConvRotEmbedding, Fp8ScaledLinear


_MODULES: tuple[type, type, type] | None = None


def quant_modules() -> tuple[type, type, type]:
    global _MODULES
    if _MODULES is None:
        _MODULES = _make_modules()
    return _MODULES


# ---------------------------------------------------------------------------
# Lectura de archivos
# ---------------------------------------------------------------------------
def read_header(path: Path) -> dict[str, dict[str, Any]]:
    import struct

    with Path(path).open("rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(n))
    header.pop("__metadata__", None)
    return header


def _torch_dtypes() -> dict[str, Any]:
    import torch

    return {
        "F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
        "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2,
        "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8,
        "U8": torch.uint8, "BOOL": torch.bool,
    }


def load_tensors(path: Path, rename: Callable[[str], str | None] = lambda k: k) -> dict[str, Any]:
    """Carga todos los tensores (en CPU) aplicando ``rename`` (None = descartar).

    Lee cada tensor con lecturas de archivo normales usando los offsets de la
    cabecera, SIN mmap: en Windows, ``safe_open`` mapea el archivo entero y eso
    compromete memoria por su tamaño completo ("paging file is too small", os
    error 1455) cuando se cargan varios modelos grandes seguidos.
    """
    import struct

    import torch

    dtypes = _torch_dtypes()
    out: dict[str, Any] = {}
    with Path(path).open("rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(n))
        header.pop("__metadata__", None)
        base = 8 + n
        for key, info in sorted(header.items(), key=lambda item: item[1]["data_offsets"][0]):
            new = rename(key)
            if new is None:
                continue
            start, end = info["data_offsets"]
            fh.seek(base + start)
            buffer = bytearray(end - start)
            fh.readinto(buffer)
            dtype = dtypes[info["dtype"]]
            tensor = torch.frombuffer(buffer, dtype=dtype) if buffer else torch.empty(0, dtype=dtype)
            out[new] = tensor.reshape(info["shape"])
    return out


def quant_markers(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """{nombre_capa: config} a partir de los tensores ``.comfy_quant``."""
    markers: dict[str, dict[str, Any]] = {}
    for key in [k for k in state if k.endswith(".comfy_quant")]:
        raw = bytes(state.pop(key).tolist()).decode("utf-8")
        markers[key[: -len(".comfy_quant")]] = json.loads(raw)
    return markers


def split_fused_gate_up(state: dict[str, Any]) -> None:
    """ComfyUI fusiona gate y up del SwiGLU de Qwen-Image 2.1 ("gate rows first").

    Parte ``*.img_mlp.gate_up.*`` en ``gate_layer`` y ``proj`` (peso y escala por fila).
    """
    for key in [k for k in state if ".img_mlp.gate_up." in k]:
        value = state.pop(key)
        gate_key = key.replace("gate_up", "gate_layer")
        up_key = key.replace("gate_up", "proj")
        if key.endswith(".comfy_quant"):
            state[gate_key] = value
            state[up_key] = value.clone()
        else:
            gate, up = value.chunk(2, dim=0)
            state[gate_key] = gate.contiguous()
            state[up_key] = up.contiguous()


# ---------------------------------------------------------------------------
# Sustitución de módulos y carga
# ---------------------------------------------------------------------------
def _set_submodule(root: Any, name: str, module: Any) -> None:
    parent_name, _, child = name.rpartition(".")
    parent = root.get_submodule(parent_name) if parent_name else root
    setattr(parent, child, module)


def load_comfy_quantized(model: Any, state: dict[str, Any], *, dtype: Any = None) -> dict[str, int]:
    """Carga ``state`` (formato ComfyUI) en ``model`` (creado con init_empty_weights).

    Sustituye cada nn.Linear/nn.Embedding cuantizada por su versión int8/fp8 y
    carga el resto de pesos convertidos a ``dtype``. Devuelve un resumen.
    """
    import torch
    from torch import nn

    dtype = dtype or torch.bfloat16
    Int8Linear, Int8Embedding, Fp8Linear = quant_modules()
    markers = quant_markers(state)
    counts = {"int8": 0, "int8_embedding": 0, "fp8": 0, "plain": 0}

    for layer, conf in markers.items():
        module = model.get_submodule(layer)
        convrot = bool(conf.get("convrot", False))
        group = int(conf.get("convrot_groupsize", 256))
        if isinstance(module, nn.Embedding):
            new = Int8Embedding(module.num_embeddings, module.embedding_dim, convrot, group)
            counts["int8_embedding"] += 1
        else:
            new = Int8Linear(module.in_features, module.out_features, module.bias is not None, convrot, group)
            counts["int8"] += 1
        _set_submodule(model, layer, new)

    fp8_layers = {k[: -len(".scale_weight")] for k in state if k.endswith(".scale_weight")}
    for layer in fp8_layers:
        module = model.get_submodule(layer)
        _set_submodule(model, layer, Fp8Linear(module.in_features, module.out_features, module.bias is not None))
        counts["fp8"] += 1

    quantized_prefixes = set(markers) | fp8_layers
    for key, tensor in state.items():
        layer = key.rsplit(".", 1)[0]
        if layer in quantized_prefixes:
            continue
        if tensor.is_floating_point():
            state[key] = tensor.to(dtype)
            counts["plain"] += 1
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    counts["missing"] = len(missing)
    counts["unexpected"] = len(unexpected)
    if missing or unexpected:
        counts["missing_examples"] = list(missing)[:5]  # type: ignore[assignment]
        counts["unexpected_examples"] = list(unexpected)[:5]  # type: ignore[assignment]
    return counts


# ---------------------------------------------------------------------------
# VAE Wan 2.2 / Qwen-Image 2.1: formato original -> diffusers
# (mapeo de diffusers/scripts/convert_wan_to_diffusers.py::convert_vae_22)
# ---------------------------------------------------------------------------
_RESIDUAL_RENAMES = (
    (".residual.0.gamma", ".norm1.gamma"),
    (".residual.2.weight", ".conv1.weight"),
    (".residual.2.bias", ".conv1.bias"),
    (".residual.3.gamma", ".norm2.gamma"),
    (".residual.6.weight", ".conv2.weight"),
    (".residual.6.bias", ".conv2.bias"),
    (".shortcut.weight", ".conv_shortcut.weight"),
    (".shortcut.bias", ".conv_shortcut.bias"),
)


def wan22_vae_key(key: str) -> str:
    """Renombra una clave del VAE Wan 2.2 (formato original) al formato diffusers."""
    fixed = {
        "conv1.weight": "quant_conv.weight", "conv1.bias": "quant_conv.bias",
        "conv2.weight": "post_quant_conv.weight", "conv2.bias": "post_quant_conv.bias",
        "encoder.conv1.weight": "encoder.conv_in.weight", "encoder.conv1.bias": "encoder.conv_in.bias",
        "decoder.conv1.weight": "decoder.conv_in.weight", "decoder.conv1.bias": "decoder.conv_in.bias",
        "encoder.head.0.gamma": "encoder.norm_out.gamma", "encoder.head.2.weight": "encoder.conv_out.weight",
        "encoder.head.2.bias": "encoder.conv_out.bias", "decoder.head.0.gamma": "decoder.norm_out.gamma",
        "decoder.head.2.weight": "decoder.conv_out.weight", "decoder.head.2.bias": "decoder.conv_out.bias",
    }
    if key in fixed:
        return fixed[key]
    for part in ("encoder", "decoder"):
        # middle.0 / middle.2 = resnets 0 / 1 ; middle.1 = attention
        for index, resnet in (("0", "0"), ("2", "1")):
            prefix = f"{part}.middle.{index}."
            if key.startswith(prefix):
                rest = "." + key[len(prefix):]
                for old, new in _RESIDUAL_RENAMES:
                    rest = rest.replace(old, new)
                return f"{part}.mid_block.resnets.{resnet}{rest}"
        prefix = f"{part}.middle.1."
        if key.startswith(prefix):
            return f"{part}.mid_block.attentions.0." + key[len(prefix):]
    for side, blocks, sampler in (("encoder", "downsamples", "downsampler"), ("decoder", "upsamples", "upsampler")):
        prefix = f"{side}.{blocks}."
        if not key.startswith(prefix):
            continue
        new_key = key.replace(prefix, f"{side}.{'down' if side == 'encoder' else 'up'}_blocks.")
        if "residual" in new_key or "shortcut" in new_key:
            new_key = new_key.replace(f".{blocks}.", ".resnets.")
            for old, new in _RESIDUAL_RENAMES:
                if old in new_key:
                    new_key = new_key.replace(old, new)
                    break
        elif "resample" in new_key or "time_conv" in new_key:
            parts = new_key.split(".")
            if len(parts) >= 4 and parts[3] == blocks:
                new_key = ".".join(parts[:3] + [sampler] + parts[5:])
        return new_key
    return key


def rename_all(keys: Iterable[str], fn: Callable[[str], str]) -> dict[str, str]:
    return {k: fn(k) for k in keys}


def qwen3vl_text_encoder_key(key: str) -> str:
    """ComfyUI guarda el lenguaje de Qwen3-VL como ``model.layers``/``model.embed_tokens``/
    ``model.norm``; transformers 5.x lo espera bajo ``model.language_model.*``."""
    for part in ("model.layers.", "model.embed_tokens.", "model.norm."):
        if key.startswith(part):
            return "model.language_model." + key[len("model."):]
    return key


def fit_shapes_to_model(state: dict[str, Any], model: Any) -> int:
    """Ajusta pesos con una dimensión temporal de tamaño 1 sobrante.

    El VAE de Qwen-Image 2.1 viene con convoluciones 3D ``[o, i, 1, kh, kw]`` y el
    modelo de diffusers las usa 2D ``[o, i, kh, kw]``. Devuelve cuántos ajustó.
    """
    expected = model.state_dict()
    fixed = 0
    for key, tensor in list(state.items()):
        target = expected.get(key)
        if target is None or tuple(target.shape) == tuple(tensor.shape):
            continue
        if tensor.dim() == target.dim() + 1 and tensor.shape[2] == 1:
            state[key] = tensor.squeeze(2)
            fixed += 1
    return fixed
