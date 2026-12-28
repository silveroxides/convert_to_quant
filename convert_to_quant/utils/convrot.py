"""Group-wise Hadamard rotation for INT8 quantization quality improvement.

Originally from: https://github.com/newgrit1004/ComfyUI-ZImage-Triton
License: MIT

Spreads activation outliers across channels using orthogonal Hadamard matrices.
Based on QuaRot (2024) and ConvRot (2025) approaches, adapted for DiT models
with group-wise rotation to avoid row-wise outlier amplification.
"""

from typing import Optional, Tuple

import torch
from scipy.linalg import hadamard as scipy_hadamard

from ..constants import W3A8_ALS_ITERS, W3A8_CODEBOOK_SIZE, W3A8_DEFAULT_CODEBOOK, W3A8_DEFAULT_CONVROT_GROUP_SIZE, W3A8_GATE_KURTOSIS, W3A8_KURTOSIS_SAMPLE, W4A8_ALS_ITERS, W4A8_CODEBOOK_SIZE, W4A8_DEFAULT_CODEBOOK, W4A8_DEFAULT_CONVROT_GROUP_SIZE, W4A8_GATE_KURTOSIS, W4A8_KURTOSIS_SAMPLE, W5A8_LEVELS

# Cache Hadamard matrices by (size, device, dtype) to avoid recomputation
_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def build_hadamard(
    size: int,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build a normalized REGULAR orthogonal Hadamard matrix (ConvRot).

    Size must be a power of 4 (e.g., 4, 16, 64, 256, 1024...).
    Uses the Kronecker construction from Theorem 3.3 to avoid the all-1s
    column of standard Sylvester Hadamard matrices, which amplifies
    row-wise outliers in diffusion models.
    """
    import math
    cache_key = (size, str(device), dtype)
    if cache_key in _HADAMARD_CACHE:
        return _HADAMARD_CACHE[cache_key]

    if size < 4 or (size & (size - 1)) != 0:
        raise ValueError(f"Hadamard size must be a power of 2, got {size}")

    # Standard Sylvester Hadamard fallback for non-power-of-4 sizes (e.g. 512)
    is_power_of_4 = (math.log(size, 4) % 1 == 0)
    if not is_power_of_4:
        H_np = scipy_hadamard(size)
        H_normalized = torch.from_numpy(H_np).to(device=device, dtype=dtype) / (size**0.5)
        _HADAMARD_CACHE[cache_key] = H_normalized
        return H_normalized

    # Base H4 from Theorem 3.3 (Eq 9 in the paper)
    # Notice how every row and column sums to exactly 2
    H4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=dtype, device=device)

    H = H4
    current_size = 4

    # Kronecker construction for larger sizes: H_{4^{k+1}} = H_{4^k} \otimes H_4
    while current_size < size:
        H = torch.kron(H, H4)
        current_size *= 4

    # Normalize to make it orthogonal
    H_normalized = H / (size**0.5)
    _HADAMARD_CACHE[cache_key] = H_normalized

    return H_normalized


def rotate_weight(
    weight: torch.Tensor,
    H: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Rotate weight matrix offline: W_rot = W @ H_block^T.

    For Linear(in, out) with weight shape (out, in):
    Each row of W is split into groups of group_size and rotated by H^T.

    Args:
        weight: Shape (out_features, in_features).
        H: Normalized Hadamard matrix, shape (group_size, group_size).
        group_size: Group size for block-diagonal rotation.

    Returns:
        Rotated weight, same shape as input.
    """
    out_f, in_f = weight.shape
    if in_f % group_size != 0:
        raise ValueError(f"in_features {in_f} not divisible by group_size {group_size}")
    n_groups = in_f // group_size

    # (out, in) → (out, n_groups, group_size)
    W_grouped = weight.view(out_f, n_groups, group_size)
    # Apply H^T to each group: (..., group_size) @ (group_size, group_size)
    H_t = H.T.to(dtype=weight.dtype, device=weight.device)
    W_rot = torch.matmul(W_grouped, H_t)
    return W_rot.reshape(out_f, in_f)


def rotate_activation(
    x: torch.Tensor,
    H: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Rotate activation online: x_rot = x @ H_block.

    Group-wise Hadamard spreads outliers across channels within each group.

    Args:
        x: Shape (..., features). Last dim must be divisible by group_size.
        H: Normalized Hadamard matrix, shape (group_size, group_size).
        group_size: Group size for block-diagonal rotation.

    Returns:
        Rotated activation, same shape as input.
    """
    orig_shape = x.shape
    features = orig_shape[-1]
    if features % group_size != 0:
        raise ValueError(f"features {features} not divisible by group_size {group_size}")
    n_groups = features // group_size

    # (..., features) → (..., n_groups, group_size)
    x_grouped = x.view(*orig_shape[:-1], n_groups, group_size)
    H_dev = H.to(dtype=x.dtype, device=x.device)
    x_rot = torch.matmul(x_grouped, H_dev)
    return x_rot.view(orig_shape)


def resolve_int8_convrot_group_size(
    in_features: int,
    requested_group_size: int,
) -> int | None:
    """Resolve the static ConvRot group for a primary row-wise INT8 layer."""
    if in_features % requested_group_size == 0:
        return requested_group_size
    if requested_group_size == 256 and in_features % 64 == 0:
        return 64
    return None


def find_max_compatible_group_size(
    in_features: int,
    min_group_size: int = 256,
    max_group_size: int | None = None,
) -> int | None:
    """Find the largest power of 4 group size in [min_group_size, max_group_size] that divides in_features."""
    upper = min(in_features, max_group_size) if max_group_size is not None else in_features
    if upper < min_group_size:
        return None

    import math
    max_k = int(math.log(upper, 4))
    group_size = 4**max_k

    while group_size >= min_group_size:
        if in_features % group_size == 0:
            return group_size
        group_size //= 4
    return None


def quantize_int4_rowwise(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-wise symmetric INT4 quantization: scale = absmax / 7, range [-7, 7].

    Matches comfy-kitchen's ``quantize_signed_int4_rowwise`` formula exactly
    so packed output round-trips against comfy-kitchen's kernels.

    Args:
        x: Shape (..., rows, cols), any float dtype.

    Returns:
        Tuple of (qdata, scale):
        - qdata: torch.int8, same shape as x, values in [-7, 7] (unpacked, one byte per value).
        - scale: torch.float32, shape (..., rows).
    """
    absmax = x.abs().amax(dim=-1).clamp(min=1e-10)
    scale = absmax / 7.0
    qdata = (x / scale.unsqueeze(-1)).round().clamp(-7, 7).to(torch.int8)
    return qdata, scale.to(torch.float32)


def pack_int4_row_major(qdata: torch.Tensor) -> torch.Tensor:
    """Pack signed int4 values (stored as int8 in [-7, 7]) 2-per-byte, row-major.

    Even column index -> low nibble, odd column index -> high nibble.

    Args:
        qdata: torch.int8, shape (..., rows, cols), cols must be even.

    Returns:
        torch.int8, shape (..., rows, cols // 2).
    """
    if qdata.shape[-1] % 2 != 0:
        raise ValueError(f"pack_int4_row_major requires an even number of columns, got {qdata.shape[-1]}")
    low = qdata[..., 0::2].to(torch.uint8) & 0x0F
    high = qdata[..., 1::2].to(torch.uint8) & 0x0F
    packed = (low | (high << 4)).to(torch.int8)
    return packed


def unpack_int4_row_major(qdata_packed: torch.Tensor) -> torch.Tensor:
    """Inverse of pack_int4_row_major.

    Args:
        qdata_packed: torch.int8, shape (..., rows, packed_cols).

    Returns:
        torch.int8, shape (..., rows, packed_cols * 2), values in [-7, 7].
    """
    packed_u8 = qdata_packed.to(torch.uint8)
    low = packed_u8 & 0x0F
    high = (packed_u8 >> 4) & 0x0F

    def _to_signed_nibble(v: torch.Tensor) -> torch.Tensor:
        # 4-bit two's complement: values 8-15 represent -8..-1
        return torch.where(v >= 8, v.to(torch.int16) - 16, v.to(torch.int16)).to(torch.int8)

    low_signed = _to_signed_nibble(low)
    high_signed = _to_signed_nibble(high)

    *batch_dims, packed_cols = qdata_packed.shape
    out = torch.empty(*batch_dims, packed_cols * 2, dtype=torch.int8, device=qdata_packed.device)
    out[..., 0::2] = low_signed
    out[..., 1::2] = high_signed
    return out


def dequantize_int4_rowwise(qdata_packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Unpack and dequantize row-wise INT4 data.

    Args:
        qdata_packed: torch.int8, shape (..., rows, packed_cols).
        scale: torch.float32, shape (..., rows).

    Returns:
        torch.float32, shape (..., rows, packed_cols * 2).
    """
    qdata = unpack_int4_row_major(qdata_packed)
    return qdata.to(torch.float32) * scale.to(torch.float32).unsqueeze(-1)


_W6A8_LEVELS = 31
_W6A8_ALS_ITERS = 2
_W6A8_SCALE_SEARCH_FP32_STEP = 0.03
_W6A8_E4M3_MAX_FINITE_BITS = 0x7E


def is_power_of_four(value: int) -> bool:
    """Return True if value >= 4 is an exact power of 4."""
    if value < 4 or (value & (value - 1)) != 0:
        return False
    import math
    return math.log(value, 4) % 1 == 0


def validate_w6a8_shape(k: int, group_size: int, convrot_groupsize: int) -> None:
    """Validate K, group_size, and convrot_groupsize for W6A8 storage."""
    if k <= 0 or k % 32 != 0 or group_size < 16 or group_size % 16 != 0 or k % group_size != 0:
        raise ValueError(
            "W6A8 storage requires K divisible by 32 and group_size a multiple of 16 "
            f"dividing K, got K={k}, group_size={group_size}"
        )
    if convrot_groupsize != 256 or k % 256 != 0:
        raise ValueError(
            f"W6A8 ConvRot requires convrot_groupsize=256 dividing K={k} "
            f"(comfy-kitchen fused ConvRot kernel only supports group_size 256), "
            f"got convrot_groupsize={convrot_groupsize}"
        )


def resolve_w6a8_convrot_group_size(
    in_features: int,
    requested_group_size: int = 256,
    dynamic: bool = False,
) -> int | None:
    """Resolve ConvRot group size for W6A8.

    comfy-kitchen's CUDA W4A8/W6A8 fused ConvRot kernel strictly requires
    convrot_groupsize == 256 and K % 256 == 0.
    """
    _ = dynamic
    if requested_group_size == 256 and in_features > 0 and in_features % 256 == 0:
        return 256
    return None


def pack_int6_w6a8(unsigned_codes: torch.Tensor) -> torch.Tensor:
    """Pack unsigned 6-bit codes [N, K] (in [0, 63]) into int8 [N, 3*K//4].

    Matches comfy-kitchen's ``_pack_codes(..., bits=6)`` contract:
    first K/2 bytes hold low nibbles (even col = low nibble, odd col = high nibble),
    followed by K/4 bytes holding each code's top 2 bits (col c at byte c//4, bits 2*(c%4)).
    """
    if unsigned_codes.ndim != 2:
        raise ValueError(f"pack_int6_w6a8 expects a 2D tensor, got shape {tuple(unsigned_codes.shape)}")
    k = unsigned_codes.shape[1]
    if k % 32 != 0:
        raise ValueError(f"pack_int6_w6a8 requires K divisible by 32, got {k}")
    u = unsigned_codes.to(torch.int32)
    low = ((u[:, 0::2] & 0xF) | ((u[:, 1::2] & 0xF) << 4)).to(torch.int8)
    hi = (u[:, 0::4] >> 4) & 0x3
    for j in range(1, 4):
        hi |= ((u[:, j::4] >> 4) & 0x3) << (2 * j)
    return torch.cat([low, hi.to(torch.int8)], dim=1).contiguous()


def unpack_int6_w6a8(qdata_packed: torch.Tensor, k: int) -> torch.Tensor:
    """Inverse of pack_int6_w6a8: int8 [N, 3*K//4] -> int32 [N, K] unsigned codes."""
    if qdata_packed.ndim != 2 or qdata_packed.dtype != torch.int8:
        raise ValueError(f"unpack_int6_w6a8 expects a 2D int8 tensor, got {qdata_packed.dtype} {tuple(qdata_packed.shape)}")
    n, cols = qdata_packed.shape
    if k <= 0 or k % 32 != 0 or cols != (3 * k) // 4:
        raise ValueError(f"unpack_int6_w6a8 expected cols={(3 * k) // 4} for K={k}, got cols={cols}")
    packed = qdata_packed.view(torch.uint8).to(torch.int32)
    low = packed[:, :k // 2]
    codes = torch.empty(n, k, dtype=torch.int32, device=qdata_packed.device)
    codes[:, 0::2] = low & 0xF
    codes[:, 1::2] = (low >> 4) & 0xF
    shifts = torch.tensor([0, 2, 4, 6], device=qdata_packed.device, dtype=torch.int32)
    hi = (packed[:, k // 2:].unsqueeze(-1) >> shifts) & 0x3
    codes |= hi.reshape(n, k) << 4
    return codes


def _w6a8_grid_levels(level_table: torch.Tensor, s_rel: torch.Tensor) -> torch.Tensor:
    """INT8 values each level of every group decodes to: round(clamp(level * s_rel, -127, 127))."""
    return (level_table.view(1, 1, -1) * s_rel.float().unsqueeze(-1)).round_().clamp_(-127, 127)


def _w6a8_assign_grid(
    grouped_weight: torch.Tensor,
    levels: torch.Tensor,
    s_channel: torch.Tensor,
    target: torch.Tensor | None = None,
) -> torch.Tensor:
    """Assign each grouped weight to its nearest decoded INT8 grid level index (0..62)."""
    n, groups, gsize = grouped_weight.shape
    last = levels.shape[-1] - 1
    lv = levels.reshape(n * groups, last + 1).contiguous()
    if target is None:
        target = grouped_weight / s_channel.view(-1, 1, 1)
    tg = target.reshape(n * groups, gsize).contiguous()
    pos = torch.searchsorted(lv, tg)
    lo = (pos - 1).clamp(0, last)
    hi = pos.clamp(0, last)
    dlo = tg.sub(torch.gather(lv, 1, lo)).abs_()
    dhi = tg.sub(torch.gather(lv, 1, hi)).abs_()
    return torch.where(dhi < dlo, hi, lo).to(torch.int32).reshape(n, groups, gsize)


def _w6a8_search_group_scale(
    grouped_weight: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: torch.Tensor,
    level_table: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Grid-aware group-scale search over stored-dtype neighbours of s_rel."""
    target = grouped_weight / s_channel.view(-1, 1, 1)

    def score(cand: torch.Tensor):
        levels = _w6a8_grid_levels(level_table, cand)
        idx = _w6a8_assign_grid(grouped_weight, levels, s_channel, target=target)
        err = torch.gather(levels, 2, idx.long()).sub_(target).pow_(2).sum(-1)
        return cand, err, idx

    if s_rel.dtype == torch.float8_e4m3fn:
        raw_i16 = s_rel.view(torch.uint8).to(torch.int16)
        candidates = [
            s_rel.float(),
            (raw_i16 - 1).clamp(1, _W6A8_E4M3_MAX_FINITE_BITS).to(torch.uint8).view(torch.float8_e4m3fn).float(),
            (raw_i16 + 1).clamp(1, _W6A8_E4M3_MAX_FINITE_BITS).to(torch.uint8).view(torch.float8_e4m3fn).float(),
        ]
    else:
        base = s_rel.float()
        candidates = [
            base,
            base * (1 - _W6A8_SCALE_SEARCH_FP32_STEP),
            base * (1 + _W6A8_SCALE_SEARCH_FP32_STEP),
        ]

    best_scale, best_err, best_idx = score(candidates[0])
    for cand in candidates[1:]:
        cand, err, idx = score(cand)
        better = err < best_err
        torch.where(better, err, best_err, out=best_err)
        torch.where(better, cand, best_scale, out=best_scale)
        torch.where(better.unsqueeze(-1), idx, best_idx, out=best_idx)
    return best_scale.to(s_rel.dtype).contiguous(), best_idx


def quantize_w6a8_grouped(
    W_rot: torch.Tensor,
    group_size: int = 16,
    scale_dtype: torch.dtype = torch.float8_e4m3fn,
    scale_search: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize an already ConvRot-rotated weight [N, K] into W6A8 codes and dual scales.

    Matches comfy-kitchen's ``_quantize_rotated_w4a8_int8_weight(..., bits=6)`` exactly.

    Returns:
        Tuple of (unsigned_codes [N, K] in [1, 63], s_rel [N, K//G], s_channel [N] float32).
    """
    if scale_dtype not in (torch.float32, torch.float8_e4m3fn):
        raise ValueError(f"scale_dtype must be float32 or float8_e4m3fn, got {scale_dtype}")
    n, k = W_rot.shape
    if k <= 0 or k % 32 != 0 or group_size < 16 or group_size % 16 != 0 or k % group_size != 0:
        raise ValueError(f"W6A8 requires K%32==0 and group_size%16==0 dividing K, got K={k}, group_size={group_size}")

    groups = k // group_size
    grouped_weight = W_rot.float().view(n, groups, group_size)
    level_table = torch.arange(-_W6A8_LEVELS, _W6A8_LEVELS + 1, device=W_rot.device, dtype=torch.float32)

    amax = grouped_weight.abs().amax(dim=-1, keepdim=True)
    group_scale = (amax / float(_W6A8_LEVELS)).clamp(min=1e-8)

    def _assign(normalized: torch.Tensor) -> torch.Tensor:
        return (normalized.round_().clamp_(-_W6A8_LEVELS, _W6A8_LEVELS) + _W6A8_LEVELS).to(torch.int32)

    quantized = _assign(grouped_weight / group_scale)
    for _ in range(_W6A8_ALS_ITERS):
        quantized_levels = level_table[quantized]
        group_scale = (
            (grouped_weight * quantized_levels).sum(-1, keepdim=True) /
            (quantized_levels * quantized_levels).sum(-1, keepdim=True).clamp(min=1e-8)
        ).clamp(min=1e-8)
        quantized = _assign(grouped_weight / group_scale)

    shifted_weight = level_table[quantized] * group_scale
    s_channel = (shifted_weight.abs().amax(dim=(1, 2)) / 127.0).clamp(min=1e-8)
    s_rel = (group_scale.squeeze(-1) / s_channel.unsqueeze(1)).float().contiguous()
    if scale_dtype != torch.float32:
        s_rel = s_rel.to(scale_dtype).contiguous()

    if scale_search:
        s_rel, unsigned = _w6a8_search_group_scale(grouped_weight, s_rel, s_channel, level_table)
    else:
        levels = _w6a8_grid_levels(level_table, s_rel)
        unsigned = _w6a8_assign_grid(grouped_weight, levels, s_channel)

    unsigned = unsigned.clone()
    unsigned.add_(1)  # level index 0..62 -> stored code q+32 in 1..63
    return unsigned.view(n, k), s_rel, s_channel.float().contiguous()


def dequantize_w6a8_to_int8_grid(
    qdata_packed: torch.Tensor,
    s_rel: torch.Tensor,
    group_size: int = 16,
) -> torch.Tensor:
    """Decode packed W6A8 weights to the grouped INT8 grid consumed by the GEMM."""
    n, _ = qdata_packed.shape
    k = s_rel.shape[1] * group_size
    groups = k // group_size
    codes = unpack_int6_w6a8(qdata_packed, k)
    values = codes.float() - 32.0
    values = values.view(n, groups, group_size) * s_rel.float().unsqueeze(-1)
    return values.view(n, k).round().clamp_(-127, 127).to(torch.int8)


def dequantize_w6a8_rotated(
    qdata_packed: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: torch.Tensor,
    group_size: int = 16,
) -> torch.Tensor:
    """Decode packed W6A8 weights to float32 in the rotated ConvRot basis."""
    int8_weight = dequantize_w6a8_to_int8_grid(qdata_packed, s_rel, group_size=group_size)
    return (int8_weight.float() * s_channel.float().view(-1, 1)).contiguous()


def validate_w4a8_shape(rows: int, cols: int, group_size: int, convrot_group_size: int) -> None:
    """Validate N (rows), K (cols), group_size, and convrot_group_size for W4A8 storage."""
    if rows <= 0 or cols <= 0:
        raise ValueError(f"W4A8 requires positive 2D shape, got ({rows}, {cols})")
    if cols % 32 != 0 or group_size < 16 or group_size % 16 != 0 or cols % group_size != 0:
        raise ValueError(
            "W4A8 storage requires K divisible by 32 and group_size a multiple of 16 "
            f"dividing K, got K={cols}, group_size={group_size}"
        )
    if convrot_group_size != 256 or cols % 256 != 0:
        raise ValueError(
            f"W4A8 ConvRot requires convrot_group_size=256 dividing K={cols} "
            f"(comfy-kitchen fused ConvRot kernel only supports group_size 256), "
            f"got convrot_group_size={convrot_group_size}"
        )


def resolve_w4a8_convrot_group_size(
    in_features: int,
    requested_group_size: Optional[int] = None,
    dynamic: bool = False,
) -> Optional[int]:
    """Resolve ConvRot group size for W4A8 (delegates to W6A8's 256-only constraint)."""
    req = W4A8_DEFAULT_CONVROT_GROUP_SIZE if requested_group_size is None else requested_group_size
    return resolve_w6a8_convrot_group_size(in_features, requested_group_size=req, dynamic=dynamic)


def default_w4a8_codebook(device: Optional[torch.device] = None) -> torch.Tensor:
    """Return the default 16-entry W4A8 float32 codebook."""
    return torch.tensor(W4A8_DEFAULT_CODEBOOK, dtype=torch.float32, device=device)


def _fit_w4a8_codebook(
    normalized: torch.Tensor,
    levels: int = 16,
    iterations: int = 25,
    sample_size: int = 300000,
) -> torch.Tensor:
    """Fit a sorted 1D Lloyd-Max k-means codebook matching comfy-kitchen W4A8."""
    x = normalized.detach().float().reshape(-1)
    if x.numel() == 0:
        if levels == W4A8_CODEBOOK_SIZE:
            return default_w4a8_codebook(device=normalized.device)
        return torch.linspace(-1.0, 1.0, levels, device=normalized.device, dtype=torch.float32)

    if x.numel() > sample_size:
        idx = torch.linspace(0, x.numel() - 1, sample_size, device=x.device).long()
        x = x[idx]

    x_sorted = x.sort().values
    q = torch.linspace(0.5 / levels, 1.0 - 0.5 / levels, levels, device=x.device, dtype=torch.float32)
    init_idx = (q * (x_sorted.numel() - 1)).round().long().clamp(0, x_sorted.numel() - 1)
    centroids = x_sorted[init_idx].clone()

    for _ in range(iterations):
        mids = 0.5 * (centroids[:-1] + centroids[1:])
        buckets = torch.searchsorted(mids, x)
        counts = torch.bincount(buckets, minlength=levels)
        sums = torch.zeros(levels, device=x.device, dtype=torch.float32)
        sums.scatter_add_(0, buckets, x)
        nonempty = counts > 0
        new_centroids = torch.where(nonempty, sums / counts.clamp(min=1).float(), centroids)
        if (new_centroids - centroids).abs().max().item() < 1e-6:
            centroids = new_centroids
            break
        centroids = new_centroids

    return centroids.sort().values.contiguous()


def select_w4a8_codebook(normalized: torch.Tensor, levels: int = 16) -> torch.Tensor:
    """Select default or Lloyd-Max W4A8 codebook via excess kurtosis gate."""
    flat = normalized.detach().float().reshape(-1)
    if flat.numel() == 0:
        return default_w4a8_codebook(device=normalized.device)
    if flat.numel() > W4A8_KURTOSIS_SAMPLE:
        idx = torch.linspace(0, flat.numel() - 1, W4A8_KURTOSIS_SAMPLE, device=flat.device).long()
        sample = flat[idx]
    else:
        sample = flat
    centered = sample - sample.mean()
    var = centered.pow(2).mean()
    if var.item() < 1e-12:
        return default_w4a8_codebook(device=normalized.device)
    kurtosis = (centered.pow(4).mean() / (var * var) - 3.0).item()
    if levels == W4A8_CODEBOOK_SIZE and kurtosis <= W4A8_GATE_KURTOSIS:
        return default_w4a8_codebook(device=normalized.device)
    return _fit_w4a8_codebook(normalized, levels=levels)


def _w4a8_assign_codes(normalized: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """Assign normalized values to nearest sorted codebook index (ties -> lower index, int32)."""
    cb = codebook.contiguous()
    last = cb.numel() - 1
    pos = torch.searchsorted(cb, normalized.contiguous())
    lo = (pos - 1).clamp(0, last)
    hi = pos.clamp(0, last)
    dlo = (normalized - cb[lo]).abs()
    dhi = (normalized - cb[hi]).abs()
    return torch.where(dhi < dlo, hi, lo).to(torch.int32)


def pack_int4_w4a8(unsigned: torch.Tensor) -> torch.Tensor:
    """Pack unsigned 4-bit codebook indices [N, K] (in [0, 15]) into int8 [N, K//2]."""
    if unsigned.ndim != 2:
        raise ValueError(f"pack_int4_w4a8 expects a 2D tensor, got shape {tuple(unsigned.shape)}")
    k = unsigned.shape[1]
    if k <= 0 or k % 2 != 0:
        raise ValueError(f"pack_int4_w4a8 requires positive even K, got {k}")
    u = unsigned.to(torch.int32)
    return ((u[:, 0::2] & 15) | ((u[:, 1::2] & 15) << 4)).to(torch.int8).contiguous()


def unpack_int4_w4a8(packed: torch.Tensor, k: int) -> torch.Tensor:
    """Inverse of pack_int4_w4a8: int8 [N, K//2] -> int32 [N, K] unsigned indices in [0, 15]."""
    if packed.ndim != 2 or packed.dtype != torch.int8:
        raise ValueError(f"unpack_int4_w4a8 expects a 2D int8 tensor, got {packed.dtype} {tuple(packed.shape)}")
    n, cols = packed.shape
    if k <= 0 or k % 2 != 0 or cols != k // 2:
        raise ValueError(f"unpack_int4_w4a8 expected cols={k // 2} for K={k}, got cols={cols}")
    u8 = packed.view(torch.uint8).to(torch.int32)
    codes = torch.empty((n, k), dtype=torch.int32, device=packed.device)
    codes[:, 0::2] = u8 & 0xF
    codes[:, 1::2] = (u8 >> 4) & 0xF
    return codes


def quantize_w4a8_grouped(
    W_rot: torch.Tensor,
    group_size: int = 16,
    scale_dtype: torch.dtype = torch.float8_e4m3fn,
    codebook_override: Optional[torch.Tensor] = None,
    scale_search: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize an already ConvRot-rotated weight [N, K] into W4A8 codebook indices and dual scales.

    Returns:
        Tuple of (unsigned_codes [N, K] in [0, 15], s_rel [N, K//G], s_channel [N] float32, codebook [16] float32).
    """
    if scale_dtype not in (torch.float32, torch.float8_e4m3fn):
        raise ValueError(f"scale_dtype must be float32 or float8_e4m3fn, got {scale_dtype}")
    n, k = W_rot.shape
    if k <= 0 or k % 32 != 0 or group_size < 16 or group_size % 16 != 0 or k % group_size != 0:
        raise ValueError(f"W4A8 requires K%32==0 and group_size%16==0 dividing K, got K={k}, group_size={group_size}")

    groups = k // group_size
    grouped_weight = W_rot.float().view(n, groups, group_size)
    amax = grouped_weight.abs().amax(dim=-1, keepdim=True)
    group_scale = amax.clamp(min=1e-8)

    if codebook_override is not None:
        codebook = codebook_override.to(device=W_rot.device, dtype=torch.float32).reshape(-1)
        if codebook.numel() != W4A8_CODEBOOK_SIZE:
            raise ValueError(f"W4A8 codebook must have {W4A8_CODEBOOK_SIZE} entries, got {codebook.numel()}")
        codebook = codebook.sort().values.contiguous()
    else:
        codebook = select_w4a8_codebook(grouped_weight / group_scale, levels=W4A8_CODEBOOK_SIZE)

    quantized = _w4a8_assign_codes(grouped_weight / group_scale, codebook)
    for _ in range(W4A8_ALS_ITERS):
        q_vals = codebook[quantized]
        group_scale = (
            (grouped_weight * q_vals).sum(-1, keepdim=True) / (q_vals * q_vals).sum(-1, keepdim=True).clamp(min=1e-8)
        ).clamp(min=1e-8)
        quantized = _w4a8_assign_codes(grouped_weight / group_scale, codebook)

    shifted_weight = codebook[quantized] * group_scale
    s_channel = (shifted_weight.abs().amax(dim=(1, 2)) / 127.0).clamp(min=1e-8)
    s_rel = (group_scale.squeeze(-1) / s_channel.unsqueeze(1)).float().contiguous()
    if scale_dtype != torch.float32:
        s_rel = s_rel.to(scale_dtype).contiguous()

    if scale_search:
        s_rel, unsigned = _w6a8_search_group_scale(grouped_weight, s_rel, s_channel, codebook)
    else:
        levels = _w6a8_grid_levels(codebook, s_rel)
        unsigned = _w6a8_assign_grid(grouped_weight, levels, s_channel)

    return unsigned.view(n, k), s_rel, s_channel.float().contiguous(), codebook.float().contiguous()


def dequantize_w4a8_to_int8_grid(
    codes: torch.Tensor,
    s_rel: torch.Tensor,
    codebook: torch.Tensor,
    group_size: int = 16,
) -> torch.Tensor:
    """Decode packed or unpacked W4A8 codes to the grouped INT8 grid consumed by the GEMM."""
    n = codes.shape[0]
    groups = s_rel.shape[1]
    k = groups * group_size
    if codes.dtype == torch.int8 and codes.shape[1] == k // 2:
        idx = unpack_int4_w4a8(codes, k).long()
    else:
        idx = codes.long()
    cb = codebook.to(device=codes.device, dtype=torch.float32)
    values = cb[idx].view(n, groups, group_size) * s_rel.to(device=codes.device, dtype=torch.float32).unsqueeze(-1)
    return values.view(n, k).round().clamp_(-127, 127).to(torch.int8)


def dequantize_w4a8_rotated(
    codes: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: torch.Tensor,
    codebook: torch.Tensor,
    group_size: int = 16,
) -> torch.Tensor:
    """Decode packed or unpacked W4A8 weights to float32 in the rotated ConvRot basis."""
    int8_weight = dequantize_w4a8_to_int8_grid(codes, s_rel, codebook, group_size=group_size)
    return (int8_weight.float() * s_channel.to(device=int8_weight.device, dtype=torch.float32).view(-1, 1)).contiguous()


def _pack_bit_plane(unsigned: torch.Tensor, shift: int, width: int) -> torch.Tensor:
    """Pack a `width`-bit plane starting at bit `shift` from unsigned int32 codes [N, K] into int8."""
    per_byte = 8 // width
    mask = (1 << width) - 1
    plane = (unsigned[:, 0::per_byte] >> shift) & mask
    for j in range(1, per_byte):
        plane |= ((unsigned[:, j::per_byte] >> shift) & mask) << (width * j)
    return plane.to(torch.int8)


def _unpack_bit_plane(packed: torch.Tensor, n: int, k: int, width: int) -> torch.Tensor:
    """Unpack a `width`-bit plane from uint8-promoted int32 bytes into int32 [N, K]."""
    shifts = torch.arange(0, 8, width, device=packed.device, dtype=torch.int32)
    return (packed.unsqueeze(-1) >> shifts).bitwise_and_((1 << width) - 1).reshape(n, k)


def validate_w5a8_shape(k: int, group_size: int, convrot_groupsize: int) -> None:
    """Validate K, group_size, and convrot_groupsize for W5A8 storage."""
    if k <= 0 or k % 64 != 0 or group_size < 16 or group_size % 16 != 0 or k % group_size != 0:
        raise ValueError(
            "W5A8 storage requires K divisible by 64 and group_size a multiple of 16 "
            f"dividing K, got K={k}, group_size={group_size}"
        )
    if convrot_groupsize != 256 or k % 256 != 0:
        raise ValueError(
            f"W5A8 ConvRot requires convrot_groupsize=256 dividing K={k} "
            f"(comfy-kitchen fused ConvRot kernel only supports group_size 256), "
            f"got convrot_groupsize={convrot_groupsize}"
        )


def resolve_w5a8_convrot_group_size(
    in_features: int,
    requested_group_size: int = 256,
    dynamic: bool = False,
) -> int | None:
    """Resolve ConvRot group size for W5A8 (delegates to W6A8's 256-only constraint)."""
    req = 256 if requested_group_size is None else requested_group_size
    return resolve_w6a8_convrot_group_size(in_features, requested_group_size=req, dynamic=dynamic)


def pack_int5_w5a8(unsigned_codes: torch.Tensor) -> torch.Tensor:
    """Pack unsigned 5-bit codes [N, K] (in [0, 31]) into int8 [N, 5*K//8].

    Matches comfy-kitchen's ``_pack_codes(..., bits=5)`` contract:
    first K/2 bytes hold low nibbles (even col = low nibble, odd col = high nibble),
    followed by K/8 bytes holding each code's top bit (col c at byte c//8, bit c%8).
    """
    if unsigned_codes.ndim != 2:
        raise ValueError(f"pack_int5_w5a8 expects a 2D tensor, got shape {tuple(unsigned_codes.shape)}")
    k = unsigned_codes.shape[1]
    if k <= 0 or k % 64 != 0:
        raise ValueError(f"pack_int5_w5a8 requires positive K divisible by 64, got {k}")
    u = unsigned_codes.to(torch.int32)
    low = ((u[:, 0::2] & 0xF) | ((u[:, 1::2] & 0xF) << 4)).to(torch.int8)
    hi = _pack_bit_plane(u, 4, 1)
    return torch.cat([low, hi], dim=1).contiguous()


def unpack_int5_w5a8(qdata_packed: torch.Tensor, k: int) -> torch.Tensor:
    """Inverse of pack_int5_w5a8: int8 [N, 5*K//8] -> int32 [N, K] unsigned codes."""
    if qdata_packed.ndim != 2 or qdata_packed.dtype != torch.int8:
        raise ValueError(f"unpack_int5_w5a8 expects a 2D int8 tensor, got {qdata_packed.dtype} {tuple(qdata_packed.shape)}")
    n, cols = qdata_packed.shape
    if k <= 0 or k % 64 != 0 or cols != (k * 5) // 8:
        raise ValueError(f"unpack_int5_w5a8 expected cols={(k * 5) // 8} for K={k}, got cols={cols}")
    packed = qdata_packed.view(torch.uint8).to(torch.int32)
    return _unpack_bit_plane(packed[:, :k // 2], n, k, 4) | (_unpack_bit_plane(packed[:, k // 2:], n, k, 1) << 4)


def quantize_w5a8_grouped(
    W_rot: torch.Tensor,
    group_size: int = 16,
    scale_dtype: torch.dtype = torch.float8_e4m3fn,
    scale_search: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize an already ConvRot-rotated weight [N, K] into W5A8 codes and dual scales.

    Returns:
        Tuple of (unsigned_codes [N, K] in [1, 31], s_rel [N, K//G], s_channel [N] float32).
    """
    if scale_dtype not in (torch.float32, torch.float8_e4m3fn):
        raise ValueError(f"scale_dtype must be float32 or float8_e4m3fn, got {scale_dtype}")
    n, k = W_rot.shape
    if k <= 0 or k % 64 != 0 or group_size < 16 or group_size % 16 != 0 or k % group_size != 0:
        raise ValueError(f"W5A8 requires K%64==0 and group_size%16==0 dividing K, got K={k}, group_size={group_size}")

    groups = k // group_size
    grouped_weight = W_rot.float().view(n, groups, group_size)
    level_table = torch.arange(-W5A8_LEVELS, W5A8_LEVELS + 1, device=W_rot.device, dtype=torch.float32)

    amax = grouped_weight.abs().amax(dim=-1, keepdim=True)
    group_scale = (amax / float(W5A8_LEVELS)).clamp(min=1e-8)

    def _assign(normalized: torch.Tensor) -> torch.Tensor:
        return (normalized.round_().clamp_(-W5A8_LEVELS, W5A8_LEVELS) + W5A8_LEVELS).to(torch.int32)

    quantized = _assign(grouped_weight / group_scale)
    for _ in range(_W6A8_ALS_ITERS):
        quantized_levels = level_table[quantized]
        group_scale = (
            (grouped_weight * quantized_levels).sum(-1, keepdim=True) /
            (quantized_levels * quantized_levels).sum(-1, keepdim=True).clamp(min=1e-8)
        ).clamp(min=1e-8)
        quantized = _assign(grouped_weight / group_scale)

    shifted_weight = level_table[quantized] * group_scale
    s_channel = (shifted_weight.abs().amax(dim=(1, 2)) / 127.0).clamp(min=1e-8)
    s_rel = (group_scale.squeeze(-1) / s_channel.unsqueeze(1)).float().contiguous()
    if scale_dtype != torch.float32:
        s_rel = s_rel.to(scale_dtype).contiguous()

    if scale_search:
        s_rel, unsigned = _w6a8_search_group_scale(grouped_weight, s_rel, s_channel, level_table)
    else:
        levels = _w6a8_grid_levels(level_table, s_rel)
        unsigned = _w6a8_assign_grid(grouped_weight, levels, s_channel)

    unsigned = unsigned.clone()
    unsigned.add_(1)  # level index 0..30 -> stored code q+16 in 1..31
    return unsigned.view(n, k), s_rel, s_channel.float().contiguous()


def dequantize_w5a8_to_int8_grid(
    codes: torch.Tensor,
    s_rel: torch.Tensor,
    group_size: int = 16,
) -> torch.Tensor:
    """Decode packed or unpacked W5A8 codes to the grouped INT8 grid consumed by the GEMM."""
    n = codes.shape[0]
    groups = s_rel.shape[1]
    k = groups * group_size
    if codes.dtype == torch.int8 and codes.shape[1] == (k * 5) // 8:
        unsigned = unpack_int5_w5a8(codes, k)
    else:
        unsigned = codes
    values = (unsigned.float() - 16.0).view(n, groups, group_size) * s_rel.to(device=codes.device,
                                                                              dtype=torch.float32).unsqueeze(-1)
    return values.view(n, k).round().clamp_(-127, 127).to(torch.int8)


def dequantize_w5a8_rotated(
    codes: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: torch.Tensor,
    group_size: int = 16,
) -> torch.Tensor:
    """Decode packed or unpacked W5A8 weights to float32 in the rotated ConvRot basis."""
    int8_weight = dequantize_w5a8_to_int8_grid(codes, s_rel, group_size=group_size)
    return (int8_weight.float() * s_channel.to(device=int8_weight.device, dtype=torch.float32).view(-1, 1)).contiguous()


def validate_w3a8_shape(k: int, group_size: int, convrot_groupsize: int) -> None:
    """Validate K, group_size, and convrot_groupsize for W3A8 storage."""
    if k <= 0 or k % 64 != 0 or group_size < 16 or group_size % 16 != 0 or k % group_size != 0:
        raise ValueError(
            "W3A8 storage requires K divisible by 64 and group_size a multiple of 16 "
            f"dividing K, got K={k}, group_size={group_size}"
        )
    if convrot_groupsize != 256 or k % 256 != 0:
        raise ValueError(
            f"W3A8 ConvRot requires convrot_groupsize=256 dividing K={k} "
            f"(comfy-kitchen fused ConvRot kernel only supports group_size 256), "
            f"got convrot_groupsize={convrot_groupsize}"
        )


def resolve_w3a8_convrot_group_size(
    in_features: int,
    requested_group_size: int = W3A8_DEFAULT_CONVROT_GROUP_SIZE,
    dynamic: bool = False,
) -> int | None:
    """Resolve ConvRot group size for W3A8 (delegates to W6A8's 256-only constraint)."""
    req = W3A8_DEFAULT_CONVROT_GROUP_SIZE if requested_group_size is None else requested_group_size
    return resolve_w6a8_convrot_group_size(in_features, requested_group_size=req, dynamic=dynamic)


def default_w3a8_codebook(device: Optional[torch.device] = None) -> torch.Tensor:
    """Return the default 8-entry W3A8 float32 codebook."""
    return torch.tensor(W3A8_DEFAULT_CODEBOOK, dtype=torch.float32, device=device)


def select_w3a8_codebook(normalized: torch.Tensor, levels: int = W3A8_CODEBOOK_SIZE) -> torch.Tensor:
    """Select default or Lloyd-Max W3A8 codebook via excess kurtosis gate."""
    flat = normalized.detach().float().reshape(-1)
    if flat.numel() == 0:
        if levels == W3A8_CODEBOOK_SIZE:
            return default_w3a8_codebook(device=normalized.device)
        return torch.linspace(-1.0, 1.0, levels, device=normalized.device, dtype=torch.float32)
    if flat.numel() > W3A8_KURTOSIS_SAMPLE:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(0)
        idx = torch.randint(0, flat.numel(), (W3A8_KURTOSIS_SAMPLE, ), generator=gen).to(device=flat.device)
        sample = flat[idx]
    else:
        sample = flat
    centered = sample - sample.mean()
    var = centered.pow(2).mean()
    if var.sqrt().item() < 1e-6:
        if levels == W3A8_CODEBOOK_SIZE:
            return default_w3a8_codebook(device=normalized.device)
        return torch.linspace(-1.0, 1.0, levels, device=normalized.device, dtype=torch.float32)
    excess_kurtosis = (centered.pow(4).mean() / (var * var) - 3.0).item()
    if levels == W3A8_CODEBOOK_SIZE and excess_kurtosis <= W3A8_GATE_KURTOSIS:
        return default_w3a8_codebook(device=normalized.device)
    return _fit_w4a8_codebook(normalized, levels=levels)


def pack_int3_w3a8(unsigned_codes: torch.Tensor) -> torch.Tensor:
    """Pack unsigned 3-bit codebook indices [N, K] (in [0, 7]) into int8 [N, 3*K//8].

    Matches comfy-kitchen's ``_pack_codes(..., bits=3)`` contract:
    first K/4 bytes hold low 2 bits (4 cols per byte), followed by K/8 bytes
    holding each code's top bit (8 cols per byte).
    """
    if unsigned_codes.ndim != 2:
        raise ValueError(f"pack_int3_w3a8 expects a 2D tensor, got shape {tuple(unsigned_codes.shape)}")
    k = unsigned_codes.shape[1]
    if k <= 0 or k % 64 != 0:
        raise ValueError(f"pack_int3_w3a8 requires positive K divisible by 64, got {k}")
    u = unsigned_codes.to(torch.int32)
    return torch.cat([_pack_bit_plane(u, 0, 2), _pack_bit_plane(u, 2, 1)], dim=1).contiguous()


def unpack_int3_w3a8(qdata_packed: torch.Tensor, k: int) -> torch.Tensor:
    """Inverse of pack_int3_w3a8: int8 [N, 3*K//8] -> int32 [N, K] unsigned indices in [0, 7]."""
    if qdata_packed.ndim != 2 or qdata_packed.dtype != torch.int8:
        raise ValueError(f"unpack_int3_w3a8 expects a 2D int8 tensor, got {qdata_packed.dtype} {tuple(qdata_packed.shape)}")
    n, cols = qdata_packed.shape
    if k <= 0 or k % 64 != 0 or cols != (k * 3) // 8:
        raise ValueError(f"unpack_int3_w3a8 expected cols={(k * 3) // 8} for K={k}, got cols={cols}")
    packed = qdata_packed.view(torch.uint8).to(torch.int32)
    return _unpack_bit_plane(packed[:, :k // 4], n, k, 2) | (_unpack_bit_plane(packed[:, k // 4:], n, k, 1) << 2)


def quantize_w3a8_grouped(
    W_rot: torch.Tensor,
    group_size: int = 16,
    scale_dtype: torch.dtype = torch.float8_e4m3fn,
    scale_search: bool = False,
    codebook_override: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize an already ConvRot-rotated weight [N, K] into W3A8 codebook indices and dual scales.

    Returns:
        Tuple of (unsigned_codes [N, K] in [0, 7], s_rel [N, K//G], s_channel [N] float32, codebook [8] float32).
    """
    if scale_dtype not in (torch.float32, torch.float8_e4m3fn):
        raise ValueError(f"scale_dtype must be float32 or float8_e4m3fn, got {scale_dtype}")
    n, k = W_rot.shape
    if k <= 0 or k % 64 != 0 or group_size < 16 or group_size % 16 != 0 or k % group_size != 0:
        raise ValueError(f"W3A8 requires K%64==0 and group_size%16==0 dividing K, got K={k}, group_size={group_size}")

    groups = k // group_size
    grouped_weight = W_rot.float().view(n, groups, group_size)
    amax = grouped_weight.abs().amax(dim=-1, keepdim=True)
    group_scale = amax.clamp(min=1e-8)

    if codebook_override is not None:
        codebook = codebook_override.to(device=W_rot.device, dtype=torch.float32).reshape(-1)
        if codebook.numel() != W3A8_CODEBOOK_SIZE:
            raise ValueError(f"W3A8 codebook must have {W3A8_CODEBOOK_SIZE} entries, got {codebook.numel()}")
        codebook = codebook.sort().values.contiguous()
    else:
        codebook = select_w3a8_codebook(grouped_weight / group_scale, levels=W3A8_CODEBOOK_SIZE)

    quantized = _w4a8_assign_codes(grouped_weight / group_scale, codebook)
    for _ in range(W3A8_ALS_ITERS):
        q_vals = codebook[quantized]
        group_scale = (
            (grouped_weight * q_vals).sum(-1, keepdim=True) / (q_vals * q_vals).sum(-1, keepdim=True).clamp(min=1e-8)
        ).clamp(min=1e-8)
        quantized = _w4a8_assign_codes(grouped_weight / group_scale, codebook)

    shifted_weight = codebook[quantized] * group_scale
    s_channel = (shifted_weight.abs().amax(dim=(1, 2)) / 127.0).clamp(min=1e-8)
    s_rel = (group_scale.squeeze(-1) / s_channel.unsqueeze(1)).float().contiguous()
    if scale_dtype != torch.float32:
        s_rel = s_rel.to(scale_dtype).contiguous()

    if scale_search:
        s_rel, unsigned = _w6a8_search_group_scale(grouped_weight, s_rel, s_channel, codebook)
    else:
        levels = _w6a8_grid_levels(codebook, s_rel)
        unsigned = _w6a8_assign_grid(grouped_weight, levels, s_channel)

    return unsigned.view(n, k), s_rel, s_channel.float().contiguous(), codebook.float().contiguous()


def dequantize_w3a8_to_int8_grid(
    codes: torch.Tensor,
    s_rel: torch.Tensor,
    codebook: torch.Tensor,
    group_size: int = 16,
) -> torch.Tensor:
    """Decode packed or unpacked W3A8 codes to the grouped INT8 grid consumed by the GEMM."""
    n = codes.shape[0]
    groups = s_rel.shape[1]
    k = groups * group_size
    if codes.dtype == torch.int8 and codes.shape[1] == (k * 3) // 8:
        idx = unpack_int3_w3a8(codes, k).long()
    else:
        idx = codes.long()
    cb = codebook.to(device=codes.device, dtype=torch.float32)
    values = cb[idx].view(n, groups, group_size) * s_rel.to(device=codes.device, dtype=torch.float32).unsqueeze(-1)
    return values.view(n, k).round().clamp_(-127, 127).to(torch.int8)


def dequantize_w3a8_rotated(
    codes: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: torch.Tensor,
    codebook: torch.Tensor,
    group_size: int = 16,
) -> torch.Tensor:
    """Decode packed or unpacked W3A8 weights to float32 in the rotated ConvRot basis."""
    int8_weight = dequantize_w3a8_to_int8_grid(codes, s_rel, codebook, group_size=group_size)
    return (int8_weight.float() * s_channel.to(device=int8_weight.device, dtype=torch.float32).view(-1, 1)).contiguous()
