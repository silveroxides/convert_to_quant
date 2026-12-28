"""
W5A8 ConvRot converter for convert_to_quant.

Implements uniform symmetric 5-bit grouped quantization with group-wise Hadamard
rotation (ConvRot), dual scaling (fp8/fp32 per-group s_rel + fp32 per-channel s_channel),
SVD-guided AdaRound (learned soft rounding), and 5-bit (nibble + 1-bit high plane)
packing for ComfyUI's w5a8_int8 (AsymW4A8Int8Layout with bits=5) runtime format.
"""

import gc
from typing import Dict, Optional, Tuple

import torch

from ..constants import COMPUTE_DTYPE, SCALE_DTYPE, TARGET_W5A8_DTYPE, W5A8_DEFAULT_CONVROT_GROUP_SIZE, W5A8_DEFAULT_GROUP_SIZE, W5A8_LEVELS, W5A8_SCALE_REL_DTYPE
from ..pinned_transfer import transfer_to_gpu_pinned
from ..utils.convrot import _w6a8_assign_grid, _w6a8_grid_levels, build_hadamard, dequantize_w5a8_rotated, pack_int5_w5a8, quantize_w5a8_grouped, resolve_w5a8_convrot_group_size, rotate_weight, validate_w5a8_shape
from ..utils.logging import verbose
from ..utils.tensor_utils import prepare_calibration_data
from .base_converter import BaseLearnedConverter


class W5A8Converter(BaseLearnedConverter):
    """
    Converter for W5A8 (5-bit uniform weight, INT8 activation) ConvRot quantization.

    Targets ComfyUI's ``w5a8_int8`` format (``AsymW4A8Int8Layout`` with ``bits=5``):
    - Group-wise Hadamard rotation (default 256, fallback to compatible power of 4).
    - Uniform symmetric 5-bit levels [-15, 15] stored as q + 16 in [1, 31].
    - Per-group relative scale ``s_rel`` (default float8_e4m3fn) and per-channel
      ``s_channel`` (float32).
    - Fast simple quantization (--simple) matching comfy-kitchen's 2-pass ALS +
      grid-aware group-scale search bit-for-bit.
    - SVD-guided AdaRound (learned soft rounding) with Prodigy, AdamW, RAdam, or SGD,
      plus optional DualRound scale refinement.
    """

    def __init__(
        self,
        convrot: bool = True,
        convrot_group_size: int = W5A8_DEFAULT_CONVROT_GROUP_SIZE,
        group_size: int = W5A8_DEFAULT_GROUP_SIZE,
        block_size: Optional[int] = None,
        dynamic_convrot: bool = False,
        scale_dtype: torch.dtype = W5A8_SCALE_REL_DTYPE,
        scale_search: bool = True,
        device: Optional[str] = None,
        no_learned_rounding: bool = True,
        calib_scale: float = 1.0,
        has_bias: bool = False,
        scale_optimization: str = "fixed",
        scale_refinement_rounds: int = 1,
        optimizer: str = "prodigy",
        num_iter: int = 2000,
        lr: float = 1.0,
        top_p: float = 0.2,
        min_k: int = 128,
        max_k: int = 1280,
        full_matrix: bool = False,
        lr_schedule: str = "plateau",
        lr_gamma: float = 0.99,
        lr_patience: int = 1,
        lr_factor: float = 0.95,
        lr_min: float = 1e-8,
        lr_cooldown: int = 0,
        lr_threshold: float = 0.0,
        lr_adaptive_mode: str = "simple-reset",
        lr_shape_influence: float = 1.0,
        lr_threshold_mode: str = "rel",
        lr_small_mult: Optional[float] = None,
        early_stop_loss: float = 5e-9,
        early_stop_lr: float = 1.01e-8,
        early_stop_stall: int = 2000,
        use_speed: bool = False,
        **kwargs,
    ):
        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        super().__init__(
            optimizer=optimizer,
            num_iter=num_iter,
            lr=lr,
            top_p=top_p,
            min_k=min_k,
            max_k=max_k,
            full_matrix=full_matrix,
            no_learned_rounding=no_learned_rounding,
            lr_schedule=lr_schedule,
            lr_gamma=lr_gamma,
            lr_patience=lr_patience,
            lr_factor=lr_factor,
            lr_min=lr_min,
            lr_cooldown=lr_cooldown,
            lr_threshold=lr_threshold,
            lr_adaptive_mode=lr_adaptive_mode,
            lr_shape_influence=lr_shape_influence,
            lr_threshold_mode=lr_threshold_mode,
            lr_small_mult=lr_small_mult,
            early_stop_loss=early_stop_loss,
            early_stop_lr=early_stop_lr,
            early_stop_stall=early_stop_stall,
            device=resolved_device,
            use_speed=use_speed,
            **kwargs,
        )
        effective_group_size = block_size if block_size is not None else group_size
        if effective_group_size < 16 or effective_group_size % 16 != 0:
            raise ValueError(f"W5A8 requires group_size >= 16 and divisible by 16, got {effective_group_size}")
        if convrot_group_size != W5A8_DEFAULT_CONVROT_GROUP_SIZE:
            raise ValueError(
                f"W5A8 ConvRot requires convrot_group_size={W5A8_DEFAULT_CONVROT_GROUP_SIZE} "
                f"(comfy-kitchen fused ConvRot kernel only supports group_size 256), got {convrot_group_size}"
            )
        if scale_dtype not in (torch.float8_e4m3fn, torch.float32):
            raise ValueError(f"W5A8 scale_dtype must be float8_e4m3fn or float32, got {scale_dtype}")
        if scale_optimization == "none":
            scale_optimization = "fixed"
        if scale_optimization not in ("fixed", "dualround", "iterative", "joint"):
            raise ValueError(
                f"W5A8 scale_optimization must be one of 'fixed', 'none', 'dualround', 'iterative', 'joint', "
                f"got {scale_optimization!r}"
            )

        self.convrot = True if convrot is None else bool(convrot)
        self.convrot_group_size = convrot_group_size
        self.group_size = effective_group_size
        self.block_size = effective_group_size
        self.dynamic_convrot = dynamic_convrot
        self.scale_dtype = scale_dtype
        self.scale_search = scale_search
        self.calib_scale = calib_scale
        self.has_bias = has_bias
        self.scale_optimization = scale_optimization
        self.scale_refinement_rounds = max(1, int(scale_refinement_rounds))
        self.optimizer_choice = optimizer
        self.last_group_size: Optional[int] = None
        self.last_quant_group_size: Optional[int] = None
        self._current_extra_tensors: Dict[str, torch.Tensor] = {}

    def _effective_scale(self, s_rel: torch.Tensor, s_channel: torch.Tensor) -> torch.Tensor:
        """Compute full float32 elementwise effective scale [N, K] = s_rel * s_channel."""
        return (
            s_rel.to(device=self.device, dtype=COMPUTE_DTYPE).repeat_interleave(self.group_size, dim=1) *
            s_channel.to(device=self.device, dtype=COMPUTE_DTYPE).unsqueeze(1)
        )

    def _optimize_w5a8_adaround(
        self,
        W_rot: torch.Tensor,
        unsigned_codes: torch.Tensor,
        s_rel: torch.Tensor,
        s_channel: torch.Tensor,
        X_rot: torch.Tensor,
        Y_ref: torch.Tensor,
        joint_scales: bool = False,
        num_iter_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Apply SVD-guided Grid-Level AdaRound (learned soft rounding) over rotated W5A8 weights,
        directly interpolating between adjacent valid ComfyUI INT8 grid levels.
        """
        level_table = torch.arange(-W5A8_LEVELS, W5A8_LEVELS + 1, device=self.device, dtype=torch.float32)
        return self._optimize_grouped_int8_adaround(
            W_rot=W_rot,
            unsigned_codes=unsigned_codes,
            s_rel=s_rel,
            s_channel=s_channel,
            level_table=level_table,
            X_rot=X_rot,
            Y_ref=Y_ref,
            group_size=self.group_size,
            code_offset=1,
            scale_dtype=self.scale_dtype,
            desc_tag="W5A8",
            joint_scales=joint_scales,
            num_iter_override=num_iter_override,
        )

    def _refine_w5a8_scales_als(
        self,
        W_rot: torch.Tensor,
        unsigned_codes: torch.Tensor,
        chunk_rows: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Row-chunked closed-form ALS dual-scale refinement on W5A8 signed levels [-15, 15],
        reassigning unsigned codes [1, 31] on the updated INT8 grid.
        """
        rows, K = W_rot.shape
        groups = K // self.group_size
        level_table = torch.arange(-W5A8_LEVELS, W5A8_LEVELS + 1, device=self.device, dtype=torch.float32)
        s_rel_new = torch.empty((rows, groups), dtype=self.scale_dtype, device=self.device)
        s_channel_new = torch.empty(rows, dtype=SCALE_DTYPE, device=self.device)
        with torch.no_grad():
            for r0 in range(0, rows, chunk_rows):
                r1 = min(r0 + chunk_rows, rows)
                row_slice = slice(r0, r1)
                u_c = self._move_for_chunk(unsigned_codes, row_slice)
                W_rot_c_g = W_rot[row_slice].view(r1 - r0, groups, self.group_size)
                q_vals = (u_c.float() - 16.0).view(r1 - r0, groups, self.group_size)
                group_scale_opt = ((W_rot_c_g * q_vals).sum(-1) / (q_vals * q_vals).sum(-1).clamp(min=1e-8)).clamp(min=1e-8)
                s_ch_c = ((q_vals * group_scale_opt.unsqueeze(-1)).abs().amax(dim=(1, 2)) / 127.0).clamp(min=1e-8
                                                                                                         ).to(SCALE_DTYPE)
                s_rel_c = (group_scale_opt / s_ch_c.unsqueeze(1)).float().to(self.scale_dtype).contiguous()
                levels_c = _w6a8_grid_levels(level_table, s_rel_c)
                u_reassigned = (_w6a8_assign_grid(W_rot_c_g, levels_c, s_ch_c) + 1).view(r1 - r0, K)

                s_channel_new[row_slice] = s_ch_c
                s_rel_new[row_slice] = s_rel_c
                unsigned_codes[row_slice] = u_reassigned
                del u_c, W_rot_c_g, q_vals, group_scale_opt, s_ch_c, s_rel_c, levels_c, u_reassigned

        gc.collect()
        self._maybe_empty_cache(force=True)
        return unsigned_codes, s_rel_new, s_channel_new

    def convert(
        self,
        W_orig: torch.Tensor,
        key: Optional[str] = None,
        depth: int = -1,
        calibration_data: Optional[torch.Tensor] = None,
        has_bias: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Convert a 2D weight tensor to packed W5A8 ConvRot format.

        Returns:
            Tuple of (packed_qdata, s_rel, s_channel, dequantized_weight, extra_tensors):
            - packed_qdata: torch.int8 of shape (N, 5 * K // 8)
            - s_rel: torch.float8_e4m3fn or torch.float32 of shape (N, K // group_size)
            - s_channel: torch.float32 of shape (N,)
            - dequantized_weight: torch.float32 of shape (N, K) in original (un-rotated) basis
            - extra_tensors: Dict containing bias_correction if computed
        """
        layer_has_bias = self.has_bias if has_bias is None else has_bias
        W_float32 = transfer_to_gpu_pinned(W_orig, self.device, COMPUTE_DTYPE)

        rows, K = W_float32.shape
        layer_convrot_gs = resolve_w5a8_convrot_group_size(
            K,
            requested_group_size=self.convrot_group_size,
            dynamic=self.dynamic_convrot,
        )
        if layer_convrot_gs is None:
            raise ValueError(
                f"W5A8 ConvRot requires in_features ({K}) divisible by {W5A8_DEFAULT_CONVROT_GROUP_SIZE} "
                "(comfy-kitchen fused ConvRot kernel only supports group_size 256)."
            )
        validate_w5a8_shape(K, self.group_size, layer_convrot_gs)
        self.last_group_size = layer_convrot_gs
        self.last_quant_group_size = self.group_size

        if torch.all(W_float32 == 0):
            verbose("  - Tensor is all zeros, skipping optimization.")
            packed_zeros = torch.zeros((rows, (5 * K) // 8), dtype=TARGET_W5A8_DTYPE, device=self.device)
            s_rel_ones = torch.ones((rows, K // self.group_size), dtype=self.scale_dtype, device=self.device)
            s_channel_ones = torch.ones(rows, dtype=SCALE_DTYPE, device=self.device)
            dequant_zeros = torch.zeros_like(W_float32)
            return packed_zeros, s_rel_ones, s_channel_ones, dequant_zeros, {}

        # Apply group-wise Hadamard rotation
        H = build_hadamard(layer_convrot_gs, device=self.device, dtype=COMPUTE_DTYPE)
        W_rot = rotate_weight(W_float32, H, layer_convrot_gs)
        verbose(
            f"    - Applied ConvRot Hadamard rotation (convrot_groupsize={layer_convrot_gs}, group_size={self.group_size})."
        )

        # Prepare calibration activations if provided
        X_rot = None
        Y_ref = None
        if calibration_data is not None:
            X_rot, Y_ref, _ = prepare_calibration_data(
                W_rot,
                calibration_data,
                True,
                layer_convrot_gs,
                self.device,
                COMPUTE_DTYPE,
                calib_scale=self.calib_scale,
            )

        # Baseline quantization (simple 2-pass ALS + grid-aware scale search)
        out_device = self._chunk_output_device()
        chunk_rows = self._compute_chunk_rows(rows, K, step=1)
        if chunk_rows < rows:
            chunk_desc = (
                f"row_chunk_size={self.row_chunk_size}" if self.row_chunk_size is not None else f"budget={self.chunk_budget}"
            )
            verbose(f"    - Processing W5A8 quantization in row chunks of {chunk_rows}/{rows} ({chunk_desc})...")
            unsigned_codes = torch.empty((rows, K), dtype=torch.int32, device=out_device)
            s_rel = torch.empty((rows, K // self.group_size), dtype=self.scale_dtype, device=out_device)
            s_channel = torch.empty(rows, dtype=torch.float32, device=out_device)
            for r0 in range(0, rows, chunk_rows):
                r1 = min(r0 + chunk_rows, rows)
                row_slice = slice(r0, r1)
                u_chunk, s_rel_chunk, s_ch_chunk = quantize_w5a8_grouped(
                    W_rot[row_slice],
                    group_size=self.group_size,
                    scale_dtype=self.scale_dtype,
                    scale_search=self.scale_search,
                )
                self._store_chunk(unsigned_codes, row_slice, u_chunk)
                self._store_chunk(s_rel, row_slice, s_rel_chunk)
                self._store_chunk(s_channel, row_slice, s_ch_chunk)
                del u_chunk, s_rel_chunk, s_ch_chunk
            self._maybe_empty_cache()
        else:
            unsigned_codes, s_rel, s_channel = quantize_w5a8_grouped(
                W_rot,
                group_size=self.group_size,
                scale_dtype=self.scale_dtype,
                scale_search=self.scale_search,
            )

        # Learned AdaRound optimization path
        if not self.no_learned_rounding and self.num_iter > 0 and X_rot is not None:
            if not self._devices_equal(unsigned_codes.device, self.device):
                unsigned_codes = unsigned_codes.to(self.device)
            if not self._devices_equal(s_rel.device, self.device):
                s_rel = s_rel.to(self.device)
            if not self._devices_equal(s_channel.device, self.device):
                s_channel = s_channel.to(self.device)
            if self.scale_optimization == "dualround":
                verbose("    - Scale Optimization: DUALROUND (Pass 1)")
                unsigned_codes, s_rel, s_channel = self._optimize_w5a8_adaround(
                    W_rot, unsigned_codes, s_rel, s_channel, X_rot, Y_ref
                )

                verbose("    - Scale Optimization: Re-estimating dual scales via ALS on Pass 1 levels...")
                unsigned_codes, s_rel, s_channel = self._refine_w5a8_scales_als(W_rot, unsigned_codes, chunk_rows)

                verbose("    - Scale Optimization: DUALROUND (Pass 2)")
                unsigned_codes, s_rel, s_channel = self._optimize_w5a8_adaround(
                    W_rot, unsigned_codes, s_rel, s_channel, X_rot, Y_ref
                )
            elif self.scale_optimization == "iterative":
                rounds = max(2, self.scale_refinement_rounds)
                iters_per_round = max(1, self.num_iter // rounds)
                verbose(f"    - Scale Optimization: ITERATIVE ({rounds} rounds x {iters_per_round} iters)")
                for r in range(rounds):
                    verbose(f"    - Scale Optimization: ITERATIVE (Round {r + 1}/{rounds})")
                    unsigned_codes, s_rel, s_channel = self._optimize_w5a8_adaround(
                        W_rot,
                        unsigned_codes,
                        s_rel,
                        s_channel,
                        X_rot,
                        Y_ref,
                        num_iter_override=iters_per_round,
                    )
                    if r + 1 < rounds:
                        verbose("    - Scale Optimization: Re-estimating dual scales via ALS...")
                        unsigned_codes, s_rel, s_channel = self._refine_w5a8_scales_als(W_rot, unsigned_codes, chunk_rows)
            elif self.scale_optimization == "joint":
                verbose("    - Scale Optimization: JOINT (AdaRound + learnable scales)")
                unsigned_codes, s_rel, s_channel = self._optimize_w5a8_adaround(
                    W_rot,
                    unsigned_codes,
                    s_rel,
                    s_channel,
                    X_rot,
                    Y_ref,
                    joint_scales=True,
                )
            else:
                verbose("    - Applying SVD-guided AdaRound optimization for W5A8 ConvRot...")
                unsigned_codes, s_rel, s_channel = self._optimize_w5a8_adaround(
                    W_rot, unsigned_codes, s_rel, s_channel, X_rot, Y_ref
                )

        # Pack 5-bit codes (nibble plane + 1-bit high plane) into int8 [rows, 5 * K // 8]
        packed = pack_int5_w5a8(unsigned_codes)
        del unsigned_codes

        use_chunked_dequant = chunk_rows < rows or self.low_memory
        compute_bias = layer_has_bias and X_rot is not None and Y_ref is not None
        extra_tensors: Dict[str, torch.Tensor] = {}

        if use_chunked_dequant:
            dequantized = torch.empty((rows, K), dtype=COMPUTE_DTYPE, device=out_device)
            bias_adj = torch.empty(rows, dtype=COMPUTE_DTYPE, device=self.device) if compute_bias else None
            with torch.no_grad():
                for r0 in range(0, rows, chunk_rows):
                    r1 = min(r0 + chunk_rows, rows)
                    row_slice = slice(r0, r1)
                    packed_c = self._move_for_chunk(packed, row_slice)
                    s_rel_c = self._move_for_chunk(s_rel, row_slice)
                    s_ch_c = self._move_for_chunk(s_channel, row_slice)
                    dq_rot_chunk = dequantize_w5a8_rotated(packed_c, s_rel_c, s_ch_c, group_size=self.group_size)
                    if compute_bias:
                        y_quant_chunk = X_rot @ dq_rot_chunk.T
                        bias_adj[row_slice] = (Y_ref[:, row_slice] - y_quant_chunk).mean(dim=0)
                        del y_quant_chunk
                    dq_chunk = rotate_weight(dq_rot_chunk, H, layer_convrot_gs)
                    self._store_chunk(dequantized, row_slice, dq_chunk)
                    del packed_c, s_rel_c, s_ch_c, dq_rot_chunk, dq_chunk
            if compute_bias:
                extra_tensors["bias_correction"] = bias_adj.cpu()
                verbose(f"    - Phase 4: Residual Bias Calibration (bias correction norm: {bias_adj.norm().item():.6f})")
                del bias_adj
            self._maybe_empty_cache()
            dequantized_rotated = None
        else:
            # Dequantize in rotated space through the exact runtime INT8 grid
            dequantized_rotated = dequantize_w5a8_rotated(packed, s_rel, s_channel, group_size=self.group_size)

            # Un-rotate to return dequantized weights in the original basis
            dequantized = rotate_weight(dequantized_rotated, H, layer_convrot_gs)

            # Residual bias calibration
            if compute_bias:
                with torch.no_grad():
                    Y_quant = X_rot @ dequantized_rotated.T
                    bias_adj = (Y_ref - Y_quant).mean(dim=0)
                    extra_tensors["bias_correction"] = bias_adj.cpu()
                    verbose(f"    - Phase 4: Residual Bias Calibration (bias correction norm: {bias_adj.norm().item():.6f})")

        self._cleanup_tensors(W_float32, W_rot, X_rot, Y_ref, dequantized_rotated, H)

        return (
            packed,
            s_rel.to(device=self.device, dtype=self.scale_dtype),
            s_channel.to(device=self.device, dtype=SCALE_DTYPE),
            dequantized,
            extra_tensors,
        )
