"""Pruebas en CPU de los formatos de ComfyUI (int8 + ConvRot, fp8 escalado, VAE)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from lais.adapters.comfy_formats import (  # noqa: E402
    build_hadamard,
    qwen3vl_text_encoder_key,
    quant_modules,
    rotate_groups,
    split_fused_gate_up,
    wan22_vae_key,
)


def quantize_convrot(w: torch.Tensor, group: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    """Cuantización de referencia según el spec de comfy-quants (int8_w8a8.md)."""
    h = build_hadamard(group)
    out, inp = w.shape
    w_rot = (w.float().view(out, inp // group, group) @ h.T).reshape(out, inp)
    scale = (w_rot.abs().amax(dim=1, keepdim=True) / 127).clamp(min=1e-30)
    q = torch.round(w_rot / scale).clamp(-128, 127).to(torch.int8)
    return q, scale


def test_hadamard_is_symmetric_orthogonal() -> None:
    h = build_hadamard(256)
    assert torch.allclose(h, h.T)
    assert torch.allclose(h @ h, torch.eye(256), atol=1e-5)


def test_int8_convrot_linear_matches_float() -> None:
    torch.manual_seed(0)
    w = torch.randn(64, 512) * 0.05
    b = torch.randn(64) * 0.01
    q, s = quantize_convrot(w)
    Int8Linear, _, _ = quant_modules()
    layer = Int8Linear(512, 64, True, convrot=True, group=256)
    layer.weight.copy_(q)
    layer.weight_scale.copy_(s)
    layer.bias = b.to(torch.bfloat16)
    x = torch.randn(3, 7, 512)
    expected = torch.nn.functional.linear(x, w, b)
    layer_out = layer.to(torch.float32)(x)
    # error relativo de cuantización int8 (~1 %)
    assert (layer_out - expected).norm() / expected.norm() < 0.02
    # el peso descomprimido recupera el original
    assert (layer.dequantized() - w).abs().max() < 2e-3


def test_matches_comfy_kitchen_reference_if_available() -> None:
    eager = pytest.importorskip("comfy_kitchen.backends.eager.quantization")
    torch.manual_seed(1)
    w = torch.randn(32, 256) * 0.1
    q, s = quantize_convrot(w)
    ours = quant_modules()[0](256, 32, False, convrot=True, group=256)
    ours.weight.copy_(q)
    ours.weight_scale.copy_(s)
    ref = eager.dequantize_int8_convrot_weight(q, s, 256)
    assert torch.allclose(ours.dequantized(), ref, atol=1e-6)


def test_int8_embedding_rows() -> None:
    torch.manual_seed(2)
    table = torch.randn(100, 256) * 0.2
    q, s = quantize_convrot(table)
    _, Int8Emb, _ = quant_modules()
    emb = Int8Emb(100, 256, convrot=True, group=256)
    emb.weight.copy_(q)
    emb.weight_scale.copy_(s)
    ids = torch.tensor([[1, 5, 99]])
    assert (emb(ids).float() - table[ids]).abs().max() < 2e-2


def test_fp8_scaled_linear() -> None:
    torch.manual_seed(3)
    w = torch.randn(16, 32)
    scale = w.abs().max() / 448
    _, _, Fp8Linear = quant_modules()
    layer = Fp8Linear(32, 16, False)
    layer.qweight.copy_((w / scale).to(torch.float8_e4m3fn))
    layer.scale_weight.fill_(scale)
    x = torch.randn(4, 32)
    expected = x @ w.T
    # fp8 e4m3 tiene ~3 bits de mantisa: error relativo esperado de unos pocos %
    assert (layer(x) - expected).norm() / expected.norm() < 0.08


def test_split_fused_gate_up_gate_rows_first() -> None:
    gate, up = torch.ones(4, 8), torch.zeros(4, 8)
    state = {"transformer_blocks.0.img_mlp.gate_up.weight": torch.cat([gate, up])}
    split_fused_gate_up(state)
    assert torch.equal(state["transformer_blocks.0.img_mlp.gate_layer.weight"], gate)
    assert torch.equal(state["transformer_blocks.0.img_mlp.proj.weight"], up)


def test_key_renames() -> None:
    assert qwen3vl_text_encoder_key("model.layers.0.mlp.up_proj.weight") == (
        "model.language_model.layers.0.mlp.up_proj.weight"
    )
    assert qwen3vl_text_encoder_key("model.visual.blocks.0.attn.qkv.weight").startswith("model.visual")
    assert wan22_vae_key("encoder.conv1.weight") == "encoder.conv_in.weight"
    assert wan22_vae_key("decoder.middle.1.to_qkv.weight") == "decoder.mid_block.attentions.0.to_qkv.weight"
    assert wan22_vae_key("conv2.bias") == "post_quant_conv.bias"
