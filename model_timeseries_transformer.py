
import math
from typing import Tuple, Optional, cast, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalSelfAttention(nn.Module):
    """Local window multi-head self-attention with optional shifted windows."""

    def __init__(self, dim: int, num_heads: int, window_size: int = 7, dropout: float = 0.0, shift: bool = True):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.window_size = window_size
        self.head_dim = dim // num_heads
        self.shift = shift
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def _window_partition(self, x: torch.Tensor, ws: int) -> tuple[torch.Tensor, tuple[int, int]]:
        """Partition [B, H, W, C] into [num_windows * B, ws * ws, C]."""
        B, H, W, C = x.shape
        x = x.view(B, H // ws, ws, W // ws, ws, C)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(-1, ws * ws, C)
        return x, (H // ws, W // ws)

    def _window_reverse(self, windows: torch.Tensor, ws: int, win_grid: tuple[int, int], B: int, H: int, W: int, C: int) -> torch.Tensor:
        """Reverse window partitioning."""
        gh, gw = win_grid
        x = windows.view(B, gh, gw, ws, ws, C)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(B, gh * ws, gw * ws, C)
        return x[:, :H, :W, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, C = x.shape
        ws = min(self.window_size, H, W)
        if ws < 1:
            raise ValueError("window_size must be >= 1")

        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h or pad_w:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
        Hp, Wp = x.shape[1], x.shape[2]

        if self.shift and ws > 1:
            shift_val = ws // 2
            x = torch.roll(x, shifts=(-shift_val, -shift_val), dims=(1, 2))
        else:
            shift_val = 0

        windows, win_grid = self._window_partition(x, ws)

        qkv = self.qkv(windows)
        qkv = qkv.view(qkv.shape[0], qkv.shape[1], 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn_out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=self.attn_drop.p if self.training else 0.0, is_causal=False
        )

        attn_out = attn_out.transpose(1, 2).reshape(windows.shape[0], windows.shape[1], C)
        out = self.proj(attn_out)
        out = self.proj_drop(out)

        out = self._window_reverse(out, ws, win_grid, B, Hp, Wp, C)

        if self.shift and shift_val > 0:
            out = torch.roll(out, shifts=(shift_val, shift_val), dims=(1, 2))

        if pad_h or pad_w:
            out = out[:, :H, :W, :]
        return out


class SpatialBlock(nn.Module):
    """Conv-stage follow-up block with local self-attention and MLP."""

    def __init__(self, dim: int, num_heads: int, window_size: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = LocalSelfAttention(dim, num_heads, window_size, dropout)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = dim * 4
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x_spatial = x.permute(0, 2, 3, 1)

        attn_input = self.norm1(x_spatial)
        attn_out = self.attn(attn_input)
        x_spatial = x_spatial + attn_out

        mlp_input = self.norm2(x_spatial)
        mlp_out = self.mlp(mlp_input)
        x_spatial = x_spatial + mlp_out

        return x_spatial.permute(0, 3, 1, 2).contiguous()


class PatchEmbed2D(nn.Module):
    """Hierarchical patch embedding with CNN stem and skip feature collection."""

    def __init__(
        self,
        in_chans: int = 3,
        d_model: int = 512,
        embed_dims: Tuple[int, ...] = (64, 128, 512),
        attn_heads: Optional[Tuple[int, ...]] = None,
        window_sizes: Optional[Tuple[int, ...]] = None,
        blocks_per_stage: Optional[Tuple[int, ...]] = None,
        attn_dropout: float = 0.0,
    ):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_stages = len(embed_dims)
        self.total_stride = 2 ** self.num_stages

        if attn_heads is None:
            attn_heads = tuple(max(1, dim // 64) for dim in embed_dims)
        if window_sizes is None:
            window_sizes = tuple(7 for _ in embed_dims)
        if blocks_per_stage is None:
            blocks_per_stage = tuple(2 for _ in embed_dims)

        if not (len(attn_heads) == len(window_sizes) == len(blocks_per_stage) == self.num_stages):
            raise ValueError("attn_heads, window_sizes, and blocks_per_stage must match embed_dims length")

        stages: list[nn.Sequential] = []
        spatial_blocks: list[nn.ModuleList] = []
        in_c = in_chans
        for idx, out_c in enumerate(embed_dims):
            block = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.GELU(),
            )
            conv = cast(nn.Conv2d, block[0])
            nn.init.kaiming_normal_(conv.weight, mode='fan_out', nonlinearity='relu')
            stages.append(block)

            stage_blocks = nn.ModuleList([
                SpatialBlock(dim=out_c, num_heads=attn_heads[idx], window_size=window_sizes[idx], dropout=attn_dropout)
                for _ in range(blocks_per_stage[idx])
            ])
            spatial_blocks.append(stage_blocks)
            in_c = out_c
        self.stages = nn.ModuleList(stages)
        self.spatial_blocks = nn.ModuleList(spatial_blocks)
        last_dim = embed_dims[-1]
        if last_dim != d_model:
            proj = nn.Conv2d(last_dim, d_model, kernel_size=1, bias=False)
            nn.init.kaiming_normal_(proj.weight, mode='fan_out', nonlinearity='relu')
            self.final_proj = nn.Sequential(
                proj,
                nn.BatchNorm2d(d_model),
                nn.GELU(),
            )
        else:
            self.final_proj = nn.Identity()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int], list[torch.Tensor]]:
        assert x.dim() == 5, f"PatchEmbed2D expects 5D input [B,T,H,W,C], got {x.dim()}D"
        x = x.permute(0, 1, 4, 2, 3).contiguous()
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)

        target_H = math.ceil(H / self.total_stride) * self.total_stride
        target_W = math.ceil(W / self.total_stride) * self.total_stride
        pad_h = target_H - H
        pad_w = target_W - W
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        feature_maps: list[torch.Tensor] = []
        for stage_idx, stage in enumerate(self.stages):
            x = stage(x)
            stage_blocks = cast(nn.ModuleList, self.spatial_blocks[stage_idx])
            for block in stage_blocks:
                x = block(x)
            C_i, H_i, W_i = x.shape[1:]
            feature_maps.append(x.view(B, T, C_i, H_i, W_i))

        x = self.final_proj(x)
        Hp, Wp = x.shape[-2:]
        D = x.shape[1]
        tokens = x.view(B, T, D, Hp * Wp).transpose(2, 3).contiguous()
        return tokens, (Hp, Wp), feature_maps


class STFusionLocalAttn(nn.Module):
    """Lightweight spatial-temporal fusion: per-time-step local window attention over spatial grid.

    Input/Output: tokens [B, T, N, D], with N = H*W. Uses LocalSelfAttention on each time slice.
    Keeps interface minimal and computational cost low.
    """

    def __init__(self, d_model: int, nhead: int, window_size: int = 7, dropout: float = 0.0, shift: bool = True):
        super().__init__()
        self.d_model = d_model
        self.window_size = window_size
        self.norm = nn.LayerNorm(d_model)
        self.attn = LocalSelfAttention(dim=d_model, num_heads=nhead, window_size=window_size, dropout=dropout, shift=shift)

    def forward(self, tokens: torch.Tensor, grid_hw: tuple[int, int]) -> torch.Tensor:
        B, T, N, D = tokens.shape
        H, W = grid_hw
        assert N == H * W, f"STFusionLocalAttn expects N==H*W, got N={N}, H*W={H*W}"

        x = self.norm(tokens)
        x = x.view(B * T, H, W, D)
        x = self.attn(x)
        x = x.view(B, T, N, D)
        return tokens + x

class ConvUpsample2D(nn.Module):
    """Hierarchical upsampling decoder with skip connections mirroring PatchEmbed2D."""

    def __init__(
        self,
        in_chans: int,
        out_chans: int,
        embed_dims: Tuple[int, ...] = (64, 128, 512),
    ):
        super().__init__()
        decoder_dims = list(embed_dims[::-1])
        self.embed_dims = embed_dims

        self.input_proj = nn.Conv2d(in_chans, decoder_dims[0], kernel_size=1, bias=False)
        nn.init.kaiming_normal_(self.input_proj.weight, mode='fan_out', nonlinearity='relu')
        self.input_norm = nn.Sequential(nn.BatchNorm2d(decoder_dims[0]), nn.GELU())

        self.up_blocks = nn.ModuleList()
        self.skip_projs = nn.ModuleList()
        self.merge_norms = nn.ModuleList()

        prev_c = decoder_dims[0]
        skip_dims = decoder_dims
        for idx, out_c in enumerate(decoder_dims):
            merge_c = prev_c

            skip_in = skip_dims[idx]
            proj = nn.Conv2d(skip_in, merge_c, kernel_size=1, bias=False)
            nn.init.kaiming_normal_(proj.weight, mode='fan_out', nonlinearity='relu')
            self.skip_projs.append(nn.Sequential(proj, nn.BatchNorm2d(merge_c)))

            self.merge_norms.append(nn.Sequential(nn.BatchNorm2d(merge_c), nn.GELU()))

            up = nn.Sequential(
                nn.ConvTranspose2d(prev_c, out_c, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.GELU(),
            )
            deconv = cast(nn.ConvTranspose2d, up[0])
            nn.init.kaiming_normal_(deconv.weight, mode='fan_out', nonlinearity='relu')
            self.up_blocks.append(up)

            prev_c = out_c

        self.head = nn.Conv2d(decoder_dims[-1], out_chans, kernel_size=1)
        nn.init.kaiming_normal_(self.head.weight, mode='fan_out', nonlinearity='relu')
        if self.head.bias is not None:
            nn.init.zeros_(self.head.bias)

    def forward(
        self,
        x: torch.Tensor,
        skips: list[torch.Tensor],
        output_hw: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        if not skips:
            raise ValueError("ConvUpsample2D requires skip feature maps from the encoder")
        
        assert x.dim() == 5, f"ConvUpsample2D expects 5D input [B,T,Hp,Wp,C], got {x.dim()}D"
        B, T, Hp, Wp, C = x.shape
        x = x.view(B * T, C, Hp, Wp)
        x = self.input_norm(self.input_proj(x))

        skips_rev = list(reversed(skips))
        if len(skips_rev) != len(self.up_blocks):
            raise ValueError("Number of skip maps must match number of decoder stages")

        for idx, up in enumerate(self.up_blocks):
            skip = skips_rev[idx]
            B_s, T_s, C_s, H_s, W_s = skip.shape

            skip_bt = skip[:, -1].unsqueeze(1)
            skip_bt = skip_bt.expand(-1, T, -1, -1, -1).reshape(B * T, C_s, H_s, W_s)

            if skip_bt.shape[-2:] != x.shape[-2:]:
                raise RuntimeError(
                    f"Skip feature map shape {skip_bt.shape[-2:]} does not match decoder state {x.shape[-2:]}.")

            skip_bt = self.skip_projs[idx](skip_bt)
            x = self.merge_norms[idx](x + skip_bt)
            x = up(x)

        if output_hw is not None:
            H_target, W_target = output_hw
            if H_target > x.shape[-2] or W_target > x.shape[-1]:
                raise RuntimeError(
                    f"Decoder output spatial size {x.shape[-2:]} is smaller than requested crop {(H_target, W_target)}."
                )
            x = x[:, :, :H_target, :W_target]

        x = self.head(x)
        H_final, W_final = x.shape[-2:]
        x = x.view(B, T, -1, H_final, W_final).permute(0, 1, 3, 4, 2).contiguous()
        return x


def _get_1d_sincos_pos_embed(
    embed_dim: int,
    positions: torch.Tensor,
    *,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    if embed_dim % 2 != 0:
        raise ValueError("embed_dim for 1D sincos must be even")
    if dtype is None:
        dtype = positions.dtype if positions.is_floating_point() else torch.float32
    if device is None:
        device = positions.device
    positions = positions.to(device=device, dtype=dtype)

    omega = torch.arange(embed_dim // 2, device=device, dtype=dtype)
    omega = 1.0 / (10000 ** (omega / max(embed_dim // 2, 1)))
    out = positions.unsqueeze(1) * omega.unsqueeze(0)
    return torch.cat([out.sin(), out.cos()], dim=1)


def _get_2d_sincos_pos_embed(
    embed_dim: int,
    grid_size: tuple[int, int],
    *,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if embed_dim % 4 != 0:
        raise ValueError("embed_dim must be divisible by 4 for 2D sincos encoding")
    gh, gw = grid_size
    if device is None:
        device = torch.device('cpu')
    positions_h = torch.arange(gh, dtype=dtype, device=device)
    positions_w = torch.arange(gw, dtype=dtype, device=device)
    half_dim = embed_dim // 2
    emb_h = _get_1d_sincos_pos_embed(half_dim, positions_h, device=device, dtype=dtype)
    emb_w = _get_1d_sincos_pos_embed(half_dim, positions_w, device=device, dtype=dtype)
    emb_h = emb_h.unsqueeze(1).repeat(1, gw, 1)
    emb_w = emb_w.unsqueeze(0).repeat(gh, 1, 1)
    emb = torch.cat([emb_h, emb_w], dim=-1).view(gh * gw, embed_dim)
    return emb


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (_rotate_half(x) * sin)


class RotaryEmbedding(nn.Module):
    """Precomputes rotary positional embeddings for a fixed head dimension."""

    def __init__(self, dim: int, base: float = 10000.0, max_seq_len: int = 4096):
        super().__init__()
        self.dim = dim
        self.base = base
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq, persistent=False)
        self.register_buffer('_cos_cached', torch.empty(0), persistent=False)
        self.register_buffer('_sin_cached', torch.empty(0), persistent=False)
        self._set_cache(max_seq_len, device=inv_freq.device)

    def _set_cache(self, seq_len: int, device: torch.device) -> None:
        dtype = cast(torch.dtype, self.inv_freq.dtype)
        positions = torch.arange(seq_len, device=device, dtype=dtype)
        freqs = torch.einsum('i,j->ij', positions, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos().unsqueeze(0).unsqueeze(2)
        sin = emb.sin().unsqueeze(0).unsqueeze(2)
        self._cos_cached = cos
        self._sin_cached = sin

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self._cos_cached.size(1) or self._cos_cached.device != device:
            cache_len = max(seq_len, self.max_seq_len)
            self._set_cache(cache_len, device=device)
        cos = self._cos_cached[:, :seq_len].to(dtype=dtype, device=device)
        sin = self._sin_cached[:, :seq_len].to(dtype=dtype, device=device)
        return cos, sin


class RotarySelfAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float, rotary_emb: RotaryEmbedding):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        if self.head_dim % 2 != 0:
            raise ValueError("Rotary embedding requires an even head dimension")

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.o_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5
        self.rotary_emb = rotary_emb

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim)

        cos, sin = self.rotary_emb(T, device=x.device, dtype=x.dtype)
        q = _apply_rotary_pos_emb(q, cos, sin)
        k = _apply_rotary_pos_emb(k, cos, sin)

        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if key_padding_mask is not None:
            attn_mask = key_padding_mask.unsqueeze(1).unsqueeze(2)
            attn_scores = attn_scores.masked_fill(attn_mask, float('-inf'))

        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        context = torch.matmul(attn_weights, v)
        context = context.permute(0, 2, 1, 3).contiguous().view(B, T, self.embed_dim)
        return self.o_proj(context)


class RotaryEncoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float, max_seq_len: int):
        super().__init__()
        rotary = RotaryEmbedding(d_model // nhead, max_seq_len=max_seq_len)
        self.self_attn = RotarySelfAttention(d_model, nhead, dropout, rotary)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.activation = nn.GELU()
        self.norm_first = True

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.norm_first:
            x = x + self._sa_block(self.norm1(x), key_padding_mask)
            x = x + self._ff_block(self.norm2(x))
        else:
            x = self.norm1(x + self._sa_block(x, key_padding_mask))
            x = self.norm2(x + self._ff_block(x))
        return x

    def _sa_block(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor]) -> torch.Tensor:
        return self.dropout1(self.self_attn(x, key_padding_mask=key_padding_mask))

    def _ff_block(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout2(x)


class LearnedQueryDecoder(nn.Module):
    """
    Lightweight Transformer decoder that uses H_out learned queries and attends to encoder outputs in time.
    Encoder memory: [B*N, T_in, D]
    Decoder target: [B*N, H_out, D] (learned query embeddings)
    Output:        [B*N, H_out, out_dim]
    """
    def __init__(self, d_model: int, nhead: int, num_layers: int, dim_feedforward: int, dropout: float, horizon: int, out_dim: int):
        super().__init__()
        self.query_embed = nn.Parameter(torch.randn(horizon, d_model) * 0.02)
        layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, norm_first=True,
            activation='gelu'
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.nhead = nhead
        self.head_dim = d_model // nhead
        if self.head_dim % 2 != 0:
            raise ValueError("Rotary embedding requires an even head dimension for decoder queries")
        self.tgt_rotary = RotaryEmbedding(self.head_dim, max_seq_len=horizon)

        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_dim)

    def forward(self, memory: torch.Tensor, memory_key_padding_mask: Optional[torch.Tensor]=None) -> torch.Tensor:
        assert memory.dim() == 3, f"Decoder expects 3D memory [Bn,T,D], got {memory.dim()}D"
        Bn, T, D = memory.shape
        query_dim = self.query_embed.shape[1]
        assert D == query_dim, f"Memory dim {D} != query embed dim {query_dim}"
        H_out = self.query_embed.shape[0]
        tgt = self.query_embed.unsqueeze(0).expand(Bn, H_out, D).to(memory.dtype)

        q = tgt.view(Bn, H_out, self.nhead, self.head_dim)
        cos, sin = self.tgt_rotary(H_out, device=tgt.device, dtype=tgt.dtype)
        q = _apply_rotary_pos_emb(q, cos, sin)
        tgt = q.view(Bn, H_out, D)

        out = self.decoder(
            tgt=tgt,
            memory=memory,
            tgt_mask=None,
            memory_mask=None,
            tgt_key_padding_mask=None,
            memory_key_padding_mask=memory_key_padding_mask
        )
        out = self.out_norm(out)
        out = self.head(out)
        return out


class TimeSeriesEncoder(nn.Module):
    """
    Encoder-only Transformer over the time axis with rotary positional embeddings.
    Input expected as [B*N_tokens, T_in, D]
    """
    def __init__(self, d_model: int=512, nhead: int=8, num_layers: int=8, dim_feedforward: int=2048, dropout: float=0.1, max_len: int = 4096):
        super().__init__()
        self.layers = nn.ModuleList([
            RotaryEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, max_seq_len=max_len)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor]=None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, key_padding_mask=key_padding_mask)
        x = self.norm(x)
        return x

class WindTransformer(nn.Module):
    """
    Spatiotemporal Transformer for ERA5 u/v forecasting at 100m.
    - Patch embedding to reduce spatial tokens.
    - Time-series encoder along time for each spatial token independently.
    - Lightweight decoder with learned queries to produce multi-step forecasts.
    - ConvTranspose upsampling restores the full spatial resolution for [u, v].

    Shapes:
        Input x: [B, T_in, H, W, C]
        Output y: [B, H_out, H, W, 2] recovered to the original spatial size
    """
    def __init__(
        self,
        in_chans: int = 3,
        out_chans: int = 2,
        d_model: int = 256,
        nhead: int = 8,
        enc_layers: int = 4,
        enc_ff: int = 1024,
        dec_layers: int = 2,
        dec_ff: int = 1024,
        dropout: float = 0.1,
        horizon: int = 1,
        img_size: Tuple[int, int] = (81, 161),
        encoder_dims: Optional[Tuple[int, ...]] = None,
        window_sizes: Optional[Tuple[int, ...]] = None,
        blocks_per_stage: Optional[Tuple[int, ...]] = None,
        device: Optional[Union[str, torch.device]] = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.img_size = img_size
        self._device = torch.device(device) if device is not None else None
        if encoder_dims is None:
            encoder_dims = (64, 128, d_model)
        self.encoder_dims = encoder_dims

        self.patch = PatchEmbed2D(in_chans=in_chans, d_model=d_model, embed_dims=encoder_dims, window_sizes=window_sizes, blocks_per_stage=blocks_per_stage, attn_dropout=dropout)
        self.total_stride = self.patch.total_stride
        
        self.grid_size = (
            math.ceil(img_size[0] / self.total_stride),
            math.ceil(img_size[1] / self.total_stride),
        )
        num_patches = self.grid_size[0] * self.grid_size[1]
        
        sincos = _get_2d_sincos_pos_embed(
            d_model,
            self.grid_size,
            device=self._device,
            dtype=torch.float32,
        )
        self.register_buffer('pos_embed_sincos', sincos.unsqueeze(0), persistent=False)
        self.pos_embed_bias = nn.Parameter(torch.zeros(1, num_patches, d_model))
        torch.nn.init.trunc_normal_(self.pos_embed_bias, std=.02)
        self.time_encoder = TimeSeriesEncoder(d_model=d_model, nhead=nhead, num_layers=enc_layers, dim_feedforward=enc_ff, dropout=dropout)
        self.decoder = LearnedQueryDecoder(d_model=d_model, nhead=nhead, num_layers=dec_layers, dim_feedforward=dec_ff, dropout=dropout, horizon=horizon, out_dim=out_chans)
        self.upsample = ConvUpsample2D(in_chans=out_chans, out_chans=out_chans, embed_dims=encoder_dims)
        self.st_fusion = STFusionLocalAttn(
            d_model=d_model,
            nhead=nhead,
            window_size=window_sizes[-1] if window_sizes else 7,
            dropout=dropout,
            shift=True,
        )

        if self._device is not None:
            self.to(self._device)

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor]=None) -> torch.Tensor:
        assert x.dim() == 5, f"Input must be 5D [B,T,H,W,C], got shape {x.shape}"
        B, T_in, H, W, C = x.shape
        assert H == self.img_size[0], f"Input height {H} != expected {self.img_size[0]}"
        assert W == self.img_size[1], f"Input width {W} != expected {self.img_size[1]}"
        
        if self._device is not None and x.device != self._device:
            x = x.to(self._device)
        if self._device is not None and key_padding_mask is not None and key_padding_mask.device != self._device:
            key_padding_mask = key_padding_mask.to(self._device)

        tokens, (Hp, Wp), skips = self.patch(x)
        B, T, N, D = tokens.shape
        
        base = cast(torch.Tensor, self.pos_embed_sincos)[:, :N, :]
        bias = self.pos_embed_bias[:, :N, :]
        pos_embed = (base + bias).to(tokens.dtype)
        tokens = tokens + pos_embed.unsqueeze(1)
        tokens = self.st_fusion(tokens, grid_hw=(Hp, Wp))
        
        tokens = tokens.reshape(B*N, T, D)
        memory = self.time_encoder(tokens, key_padding_mask=key_padding_mask)
        
        dec = self.decoder(memory, memory_key_padding_mask=key_padding_mask)
        H_out = dec.shape[1]
        dec = dec.view(B, N, H_out, -1).permute(0, 2, 1, 3).contiguous()
        dec = dec.view(B, H_out, Hp, Wp, -1)
        dec = self.upsample(dec, skips, output_hw=(H, W))

        return dec


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    from _Config_ import Config
    cfg = Config()
    model = WindTransformer(
        in_chans=cfg.C, out_chans=2,
        encoder_dims=cfg.encoder_dims,
        window_sizes=cfg.window_sizes,
        blocks_per_stage=cfg.blocks_per_stage,
        d_model=cfg.d_model, nhead=cfg.nhead,
        enc_layers=cfg.enc_layers, enc_ff=cfg.enc_ff,
        dec_layers=cfg.dec_layers, dec_ff=cfg.dec_ff,
        dropout=cfg.dropout, horizon=cfg.H_out,img_size=(cfg.H,cfg.W),
        device=cfg.device
    )
    x = torch.randn(cfg.batch_size, cfg.T_in, cfg.H, cfg.W, cfg.C)
    if torch.cuda.is_available():
        model = model.to(cfg.device)
        x = x.to(cfg.device)
    import time
    test_times = 50
    start_time = time.time()
    for i in range(test_times):
        with torch.no_grad():
            y = model(x)
    end_time = time.time()
    print(f"Forward pass time: {(end_time - start_time)/test_times:.4f} seconds")
    print("Trainable params (M):", round(count_parameters(model)/1e6, 4))
    print("Trainable params (B):", round(count_parameters(model)/1e9, 6))
