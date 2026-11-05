"""Modo de baja memoria para Wan 2.2 TI2V (diffusers ``WanTransformer3DModel``).

Resultado matemáticamente equivalente al original, con mucho menos VRAM pico en
videos largos o de alta resolución (medido: 1280x704x81 fallaba a 8 GB).

Qué consume la memoria en el original (N = tokens, 172 000 para 1280x704x193):
* TI2V lleva la modulación por token: ``timestep_proj`` [B, N, 6, 3072] (6.3 GB en
  bf16), y cada bloque hace ``temb.float()`` (otros 12.7 GB), aunque casi todos los
  tokens comparten el mismo timestep (solo cambia el primer fotograma en i2v).
* Cada bloque materializa a la vez norm, Q, K, V y la salida de atención
  completas [B, N, 3072], más la intermedia del feed-forward [B, N, 14336].

Qué hace este modo:
1. **Modulación compacta**: se calcula solo para los timesteps ÚNICOS y un índice
   por token; cada trozo toma sus filas con un gather pequeño.
2. **Bloque por trozos**: normas, modulación, atención cruzada y feed-forward son
   por token → se procesan en trozos de ``chunk_size`` tokens.
3. **Autoatención por trozos de consulta**: K y V se calculan (por trozos) para
   todos los tokens; luego Q, atención y proyección de salida por trozos, sumando
   el residual al instante. Nunca coexisten Q/K/V/salida completas.

Se instala con :func:`enable_wan_lowmem` sobre un transformer ya cargado. Está
escrito contra diffusers 0.41.0.dev0 (transformer_wan.py); si diffusers cambia su
forward, el test de equivalencia (tests/test_wan_lowmem.py) lo detecta.
"""

from __future__ import annotations

import types
from typing import Any


class CompactTemb:
    """Modulación por token sin materializar: tabla de valores únicos + índice."""

    def __init__(self, table: Any, index: Any) -> None:
        self.table = table  # [U, 6, dim]
        self.index = index  # [B, N] (long)
        self.ndim = 4  # el bloque original lo trata como caso TI2V

    def rows(self, start: int, end: int) -> Any:
        return self.table[self.index[:, start:end]]  # [B, n, 6, dim]


def _rope(x: Any, cos: Any, sin: Any) -> Any:
    """Igual que apply_rotary_emb de WanAttnProcessor, para un trozo."""
    import torch

    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
    c = cos[..., 0::2]
    s = sin[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out.type_as(x)


def _block_forward_lowmem(self: Any, hidden_states: Any, encoder_hidden_states: Any,
                          temb: Any, rotary_emb: Any) -> Any:
    if not isinstance(temb, CompactTemb):
        return self._lais_original_forward(hidden_states, encoder_hidden_states, temb, rotary_emb)

    from torch.nn import functional as F

    chunk = self._lais_chunk_size
    batch, tokens, _ = hidden_states.shape
    attn = self.attn1
    heads = attn.heads
    cos, sin = rotary_emb
    table = self.scale_shift_table.unsqueeze(0)  # [1, 6, dim]

    def modulation(start: int, end: int) -> Any:
        return table + temb.rows(start, end).float()  # [B, n, 6, dim]

    def norm1_chunk(start: int, end: int) -> Any:
        mod = modulation(start, end)
        shift, scale = mod[:, :, 0], mod[:, :, 1]
        return (self.norm1(hidden_states[:, start:end].float()) * (1 + scale) + shift).type_as(hidden_states)

    # --- 1. Autoatención: K y V completas (calculadas por trozos) --------------
    # Se guardan YA en el orden que usa scaled_dot_product_attention
    # [B, cabezas, tokens, dim]. Antes se guardaban como [B, tokens, cabezas, dim]
    # y dispatch_attention_fn las reordenaba (copia de ~1 GB cada una) en CADA
    # trozo de Q: miles de copias por paso en videos largos.
    head_dim = attn.to_k.out_features // heads
    key = hidden_states.new_empty(batch, heads, tokens, head_dim)
    value = hidden_states.new_empty(batch, heads, tokens, head_dim)
    for start in range(0, tokens, chunk):
        end = min(start + chunk, tokens)
        x = norm1_chunk(start, end)
        k = attn.norm_k(attn.to_k(x)).unflatten(2, (heads, -1))
        key[:, :, start:end] = _rope(k, cos[:, start:end], sin[:, start:end]).transpose(1, 2)
        value[:, :, start:end] = attn.to_v(x).unflatten(2, (heads, -1)).transpose(1, 2)
        del x, k

    # Q, atención y salida por trozos; el residual se escribe en un tensor nuevo
    # (no se modifica la entrada, igual que el original).
    out = torch_empty_like(hidden_states)
    for start in range(0, tokens, chunk):
        end = min(start + chunk, tokens)
        x = norm1_chunk(start, end)
        q = attn.norm_q(attn.to_q(x)).unflatten(2, (heads, -1))
        q = _rope(q, cos[:, start:end], sin[:, start:end]).transpose(1, 2)  # [B, H, n, D]
        o = F.scaled_dot_product_attention(q, key, value, dropout_p=0.0, is_causal=False)
        o = o.transpose(1, 2).flatten(2, 3).type_as(q)
        o = attn.to_out[1](attn.to_out[0](o))
        gate = modulation(start, end)[:, :, 2]
        out[:, start:end] = (hidden_states[:, start:end].float() + o * gate).type_as(hidden_states)
        del x, q, o
    del key, value

    # --- 2. Atención cruzada y 3. feed-forward, por trozos ----------------------
    for start in range(0, tokens, chunk):
        end = min(start + chunk, tokens)
        x = out[:, start:end]
        x = x + self.attn2(self.norm2(x.float()).type_as(x), encoder_hidden_states, None, None)
        mod = modulation(start, end)
        c_shift, c_scale, c_gate = mod[:, :, 3], mod[:, :, 4], mod[:, :, 5]
        n3 = (self.norm3(x.float()) * (1 + c_scale) + c_shift).type_as(x)
        ff = self.ffn(n3)
        out[:, start:end] = (x.float() + ff.float() * c_gate).type_as(x)
        del x, n3, ff, mod
    return out


def torch_empty_like(t: Any) -> Any:
    import torch

    return torch.empty_like(t)


def _model_forward_lowmem(self: Any, hidden_states: Any, timestep: Any, encoder_hidden_states: Any,
                          encoder_hidden_states_image: Any = None, return_dict: bool = True,
                          attention_kwargs: Any = None) -> Any:
    import torch
    from diffusers.models.modeling_outputs import Transformer2DModelOutput

    if timestep.ndim != 2 or encoder_hidden_states_image is not None:
        return self._lais_original_forward(hidden_states, timestep, encoder_hidden_states,
                                           encoder_hidden_states_image, return_dict, attention_kwargs)

    batch_size, _, num_frames, height, width = hidden_states.shape
    p_t, p_h, p_w = self.config.patch_size
    ppf, pph, ppw = num_frames // p_t, height // p_h, width // p_w

    rotary_emb = self.rope(hidden_states)
    hidden_states = self.patch_embedding(hidden_states).flatten(2).transpose(1, 2).contiguous()

    # Modulación compacta: solo timesteps únicos (normalmente 1-2) + índice por token.
    unique, index = torch.unique(timestep, return_inverse=True)  # index: [B, N]
    temb_u, proj_u, encoder_hidden_states, _ = self.condition_embedder(
        unique, encoder_hidden_states, None, timestep_seq_len=None
    )
    proj_u = proj_u.unflatten(1, (6, -1))  # [U, 6, dim]
    compact = CompactTemb(proj_u, index)

    for block in self.blocks:
        hidden_states = block(hidden_states, encoder_hidden_states, compact, rotary_emb)

    # Salida: norm + modulación (shift/scale por token) + proyección, por trozos.
    final = (self.scale_shift_table.to(temb_u.device) + temb_u.unsqueeze(1))  # [U, 2, dim]
    chunk = self._lais_chunk_size
    tokens = hidden_states.shape[1]
    pieces = []
    for start in range(0, tokens, chunk):
        end = min(start + chunk, tokens)
        mod = final[index[:, start:end]]  # [B, n, 2, dim]
        shift = mod[:, :, 0].to(hidden_states.device)
        scale = mod[:, :, 1].to(hidden_states.device)
        x = (self.norm_out(hidden_states[:, start:end].float()) * (1 + scale) + shift).type_as(hidden_states)
        pieces.append(self.proj_out(x))
    hidden_states = torch.cat(pieces, dim=1)

    hidden_states = hidden_states.reshape(batch_size, ppf, pph, ppw, p_t, p_h, p_w, -1)
    hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
    output = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)
    if not return_dict:
        return (output,)
    return Transformer2DModelOutput(sample=output)


def _vae_tiled_decode_lowmem(self: Any, z: Any, return_dict: bool = True) -> Any:
    """``AutoencoderKLWan.tiled_decode`` con cada fotograma decodificado enviado a la CPU.

    El original guarda en la GPU todos los tiles de todos los fotogramas (fp32, con
    solape) y luego hace varias copias completas (unión, unpatchify, clamp): con
    193 fotogramas a 832x480 son ~4 GB extra → desborda a memoria compartida y OOM.
    Aquí la GPU solo tiene un fotograma de un tile; la mezcla y unión van en CPU.
    """
    import torch
    from diffusers.models.autoencoders.autoencoder_kl_wan import unpatchify
    from diffusers.models.autoencoders.vae import DecoderOutput

    _, _, num_frames, height, width = z.shape
    sample_height = height * self.spatial_compression_ratio
    sample_width = width * self.spatial_compression_ratio
    tile_latent_min_height = self.tile_sample_min_height // self.spatial_compression_ratio
    tile_latent_min_width = self.tile_sample_min_width // self.spatial_compression_ratio
    tile_latent_stride_height = self.tile_sample_stride_height // self.spatial_compression_ratio
    tile_latent_stride_width = self.tile_sample_stride_width // self.spatial_compression_ratio
    tile_sample_stride_height = self.tile_sample_stride_height
    tile_sample_stride_width = self.tile_sample_stride_width
    if self.config.patch_size is not None:
        sample_height = sample_height // self.config.patch_size
        sample_width = sample_width // self.config.patch_size
        tile_sample_stride_height = tile_sample_stride_height // self.config.patch_size
        tile_sample_stride_width = tile_sample_stride_width // self.config.patch_size
        blend_height = self.tile_sample_min_height // self.config.patch_size - tile_sample_stride_height
        blend_width = self.tile_sample_min_width // self.config.patch_size - tile_sample_stride_width
    else:
        blend_height = self.tile_sample_min_height - tile_sample_stride_height
        blend_width = self.tile_sample_min_width - tile_sample_stride_width

    rows = []
    for i in range(0, height, tile_latent_stride_height):
        row = []
        for j in range(0, width, tile_latent_stride_width):
            self.clear_cache()
            frames = []
            for k in range(num_frames):
                self._conv_idx = [0]
                tile = z[:, :, k : k + 1, i : i + tile_latent_min_height, j : j + tile_latent_min_width]
                tile = self.post_quant_conv(tile)
                decoded = self.decoder(tile, feat_cache=self._feat_map, feat_idx=self._conv_idx,
                                       first_chunk=(k == 0))
                frames.append(decoded.to("cpu"))
            row.append(torch.cat(frames, dim=2))
            del frames
        rows.append(row)
    self.clear_cache()

    result_rows = []
    for i, row in enumerate(rows):
        result_row = []
        for j, tile in enumerate(row):
            if i > 0:
                tile = self.blend_v(rows[i - 1][j], tile, blend_height)
            if j > 0:
                tile = self.blend_h(row[j - 1], tile, blend_width)
            result_row.append(tile[:, :, :, :tile_sample_stride_height, :tile_sample_stride_width])
        result_rows.append(torch.cat(result_row, dim=-1))
    dec = torch.cat(result_rows, dim=3)[:, :, :, :sample_height, :sample_width]
    del rows, result_rows
    if self.config.patch_size is not None:
        dec = unpatchify(dec, patch_size=self.config.patch_size)
    dec = torch.clamp(dec, min=-1.0, max=1.0)
    if not return_dict:
        return (dec,)
    return DecoderOutput(sample=dec)


def enable_wan_vae_lowmem(vae: Any) -> None:
    """Decodificación por tiles con el resultado en CPU (resultado idéntico)."""
    vae.tiled_decode = types.MethodType(_vae_tiled_decode_lowmem, vae)


def enable_wan_lowmem(transformer: Any, chunk_size: int = 16384) -> None:
    """Instala el modo de baja memoria en un ``WanTransformer3DModel`` cargado."""
    if getattr(transformer, "_lais_lowmem", False):
        transformer._lais_chunk_size = chunk_size
        for block in transformer.blocks:
            block._lais_chunk_size = chunk_size
        return
    transformer._lais_original_forward = transformer.forward
    transformer._lais_chunk_size = chunk_size
    transformer.forward = types.MethodType(_model_forward_lowmem, transformer)
    for block in transformer.blocks:
        block._lais_original_forward = block.forward
        block._lais_chunk_size = chunk_size
        block.forward = types.MethodType(_block_forward_lowmem, block)
    transformer._lais_lowmem = True
