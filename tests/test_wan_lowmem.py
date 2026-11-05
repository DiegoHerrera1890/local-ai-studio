"""El modo de baja memoria de Wan debe dar el MISMO resultado que el original."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")

from lais.adapters.wan_lowmem import enable_wan_lowmem, enable_wan_vae_lowmem  # noqa: E402


def tiny_wan() -> "diffusers.WanTransformer3DModel":
    torch.manual_seed(0)
    model = diffusers.WanTransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=16, in_channels=4,
        out_channels=4, text_dim=32, freq_dim=32, ffn_dim=64, num_layers=2, rope_max_seq_len=64,
    )
    # scale_shift_table se inicializa con ruido pequeño: darle valores útiles.
    for p in model.parameters():
        p.data.normal_(0, 0.05)
    return model.eval()


@pytest.mark.parametrize("chunk", [5, 7, 1000])
def test_lowmem_matches_original(chunk: int) -> None:
    model = tiny_wan()
    latents = torch.randn(1, 4, 3, 8, 8)  # 3 fotogramas latentes, 8x8 -> 3*4*4 = 48 tokens
    tokens = 3 * 4 * 4
    # TI2V: timestep por token; el primer fotograma distinto (como en imagen->video)
    timestep = torch.full((1, tokens), 700.0)
    timestep[:, :16] = 0.0
    text = torch.randn(1, 10, 32)
    with torch.no_grad():
        expected = model(latents, timestep, text, return_dict=False)[0]
        enable_wan_lowmem(model, chunk_size=chunk)
        got = model(latents, timestep, text, return_dict=False)[0]
    assert got.shape == expected.shape
    assert torch.allclose(got, expected, atol=1e-5, rtol=1e-4), (got - expected).abs().max()


def test_vae_lowmem_matches_original() -> None:
    torch.manual_seed(0)
    # Como el VAE de Wan 2.2 (patch_size 2, residual) pero diminuto.
    vae = diffusers.AutoencoderKLWan(
        base_dim=8, decoder_base_dim=8, z_dim=4, dim_mult=[1, 2, 2], num_res_blocks=1,
        temperal_downsample=[False, True], attn_scales=[], is_residual=True, in_channels=12, out_channels=12,
        patch_size=2, scale_factor_spatial=8, scale_factor_temporal=2,
        latents_mean=[0.0] * 4, latents_std=[1.0] * 4,
    ).eval()
    vae.enable_tiling(tile_sample_min_height=32, tile_sample_min_width=32,
                      tile_sample_stride_height=24, tile_sample_stride_width=24)
    z = torch.randn(1, 4, 3, 7, 9)  # tiles que no encajan exactos en alto ni ancho
    with torch.no_grad():
        expected = vae.decode(z).sample
        enable_wan_vae_lowmem(vae)
        got = vae.decode(z).sample
    assert got.shape == expected.shape
    assert torch.allclose(got, expected, atol=1e-6), (got - expected).abs().max()
