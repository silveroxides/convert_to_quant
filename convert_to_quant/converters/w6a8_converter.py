"""
W6A8 ConvRot converter for convert_to_quant.

Implements uniform symmetric 6-bit grouped quantization with group-wise Hadamard
rotation (ConvRot), dual scaling (fp8/fp32 per-group s_rel + fp32 per-channel s_channel),
SVD-guided AdaRound (learned soft rounding), and 6-bit (nibble + 2-bit high plane)
packing for ComfyUI's w6a8_int8 (AsymW4A8Int8Layout) runtime format.
"""

import gc
from typing import Dict, Optional, Tuple

import torch
from torch.optim import AdamW, RAdam
from tqdm import tqdm

from ..constants import COMPUTE_DTYPE, SCALE_DTYPE, TARGET_W6A8_DTYPE, W6A8_DEFAULT_CONVROT_GROUP_SIZE, W6A8_DEFAULT_GROUP_SIZE, W6A8_LEVELS, W6A8_SCALE_REL_DTYPE
from ..pinned_transfer import transfer_to_gpu_pinned
from ..utils.convrot import _w6a8_grid_levels, build_hadamard, dequantize_w6a8_rotated, pack_int6_w6a8, quantize_w6a8_grouped, resolve_w6a8_convrot_group_size, rotate_weight, validate_w6a8_shape
from ..utils.logging import debug, info, verbose
from ..utils.tensor_utils import prepare_calibration_data
from .base_converter import BaseLearnedConverter


class W6A8Converter(BaseLearnedConverter):
    """
    Converter for W6A8 (6-bit uniform weight, INT8 activation) ConvRot quantization.

    Targets ComfyUI's ``w6a8_int8`` format (``AsymW4A8Int8Layout`` with ``bits=6``):
    - Group-wise Hadamard rotation (default 256, fallback to compatible power of 4).
    - Uniform symmetric 6-bit levels [-31, 31] stored as q + 32 in [1, 63].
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
        convrot_group_size: int = W6A8_DEFAULT_CONVROT_GROUP_SIZE,
        group_size: int = W6A8_DEFAULT_GROUP_SIZE,
        block_size: Optional[int] = None,
        dynamic_convrot: bool = False,
        scale_dtype: torch.dtype = W6A8_SCALE_REL_DTYPE,
        scale_search: bool = True,
        device: Optional[str] = None,
        no_learned_rounding: bool = True,
        calib_scale: float = 1.0,
        has_bias: bool = False,
        scale_optimization: str = "fixed",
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
            raise ValueError(f"W6A8 requires group_size >= 16 and divisible by 16, got {effective_group_size}")
        if convrot_group_size != W6A8_DEFAULT_CONVROT_GROUP_SIZE:
            raise ValueError(
                f"W6A8 ConvRot requires convrot_group_size={W6A8_DEFAULT_CONVROT_GROUP_SIZE} "
                f"(comfy-kitchen fused ConvRot kernel only supports group_size 256), got {convrot_group_size}"
            )
        if scale_dtype not in (torch.float8_e4m3fn, torch.float32):
            raise ValueError(f"W6A8 scale_dtype must be float8_e4m3fn or float32, got {scale_dtype}")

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

    def _optimize_w6a8_adaround(
        self,
        W_rot: torch.Tensor,
        unsigned_codes: torch.Tensor,
        s_rel: torch.Tensor,
        s_channel: torch.Tensor,
        X_rot: torch.Tensor,
        Y_ref: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Apply SVD-guided Grid-Level AdaRound (learned soft rounding) over rotated W6A8 weights,
        directly interpolating between adjacent valid ComfyUI INT8 grid levels.
        """
        M, N = W_rot.shape
        groups = N // self.group_size

        # 1. Compute SVD components of rotated parameter matrix
        U_k, Vh_k, k = self._compute_svd_components(W_rot, verbose=True)

        # 2. Compute exact ComfyUI INT8 grid levels for each group
        level_table = torch.arange(-W6A8_LEVELS, W6A8_LEVELS + 1, device=self.device, dtype=torch.float32)
        levels = _w6a8_grid_levels(level_table, s_rel)  # [M, groups, 63]

        # Target weight in INT8 units
        s_channel_2d = s_channel.view(-1, 1).to(device=self.device, dtype=COMPUTE_DTYPE)
        target = (W_rot / s_channel_2d).view(M, groups, self.group_size)

        # Bracket target between adjacent valid grid levels
        levels_exp = levels.unsqueeze(2).expand(M, groups, self.group_size, 63)
        diff = target.unsqueeze(-1) - levels_exp
        idx_lo = ((diff >= 0).sum(dim=-1) - 1).clamp(0, 61)
        idx_hi = idx_lo + 1

        val_lo = torch.gather(levels, 2, idx_lo)  # [M, groups, group_size]
        val_hi = torch.gather(levels, 2, idx_hi)  # [M, groups, group_size]

        denom = (val_hi - val_lo).clamp_min(1e-6)
        frac = ((target - val_lo) / denom).clamp(1e-4, 1.0 - 1e-4)

        T_start, T_end = 20.0, 2.0
        V_init = -torch.log((1.0 / frac) - 1.0) * T_start
        V = V_init.clone().detach().requires_grad_(True)

        val_lo_flat = val_lo.view(M, N)
        val_diff_flat = (val_hi - val_lo).view(M, N)

        # 3. Setup optimizer
        curr_lr = self.lr
        if self.optimizer_choice == "adamw":
            optimizer = AdamW([V], lr=curr_lr)
        elif self.optimizer_choice == "radam":
            optimizer = RAdam([V], lr=curr_lr)
        elif self.optimizer_choice == "prodigy":
            from prodigyplus.prodigy_plus_schedulefree import ProdigyPlusScheduleFree

            optimizer = ProdigyPlusScheduleFree([V], lr=curr_lr, use_schedulefree=False, use_speed=self.use_speed)
        else:
            optimizer = None  # Manual SGD

        # 4. Compute initial metrics for dynamic self-tuning regularization
        with torch.no_grad():
            init_idx = (unsigned_codes.long() - 1).view(M, groups, self.group_size)
            init_grid = torch.gather(levels, 2, init_idx).view(M, N)
            init_W_rounded_dequant = init_grid * s_channel_2d
            init_mse_rounded = torch.nn.functional.mse_loss(X_rot @ init_W_rounded_dequant.T, Y_ref)
            init_svd_rounded = torch.linalg.norm(U_k.T @ (init_W_rounded_dequant - W_rot) @ Vh_k.T)

        if init_svd_rounded.item() > 1e-8:
            alpha_svd = 0.01 * (init_mse_rounded.item() / init_svd_rounded.item())
        else:
            alpha_svd = 0.0

        schedule_name = self.lr_schedule
        best_loss = float("inf")
        best_V = V.detach().clone()
        best_converged_ratio = 0.0
        worse_loss_counter = 0
        plateau_counter = 0
        cooldown_counter = 0

        effective_patience, effective_factor, effective_cooldown = None, None, None
        if schedule_name == "plateau":
            effective_patience, effective_factor, effective_cooldown = self._compute_shape_aware_plateau_params(M, N)

        decay_factor = self.lr_factor if self.lr_factor is not None else 0.95
        if decay_factor >= 1.0:
            decay_factor = 0.95

        window_size = max(5, int(2.5 / (1.0 - decay_factor)))
        loss_span_threshold = self.early_stop_loss / (1.0 - decay_factor)
        target_converged_ratio = 0.90

        loss_history = []
        pbar = tqdm(
            range(self.num_iter),
            desc=f"    Optimizing (AdaRound-W6A8-{self.optimizer_choice}-{schedule_name})",
            leave=False,
            dynamic_ncols=True,
        )

        for i in pbar:
            if optimizer is not None:
                optimizer.zero_grad()

            temp = T_start + (T_end - T_start) * (i / self.num_iter)
            h_V = torch.sigmoid(V / temp).view(M, N)
            grid_soft = val_lo_flat + h_V * val_diff_flat
            W_dequant = grid_soft * s_channel_2d

            converged_ratio = ((torch.sigmoid(V) < 0.05) | (torch.sigmoid(V) > 0.95)).float().mean().item()

            # Loss 1: Output activation MSE
            Y_pred = X_rot @ W_dequant.T
            loss_mse = torch.nn.functional.mse_loss(Y_pred, Y_ref)

            # Loss 2: SVD-guided weight-space projection error
            weight_error = W_dequant - W_rot
            projected_error = U_k.T @ weight_error @ Vh_k.T
            loss_svd = torch.linalg.norm(projected_error)

            # Loss 3: Soft rounding binary regularizer
            loss_reg = (1.0 - (2.0 * h_V - 1.0).pow(2)).mean()

            loss_mse_scaled = loss_mse / max(init_mse_rounded.item(), 1e-12)
            if alpha_svd > 0 and init_svd_rounded.item() > 1e-8:
                loss_svd_scaled = loss_svd / init_svd_rounded.item()
            else:
                loss_svd_scaled = 0.0

            loss = loss_mse_scaled + 0.01 * loss_svd_scaled + 0.1 * loss_reg

            scaled_loss = loss * 1e5

            if optimizer is not None:
                scaled_loss.backward()
                if V.grad is not None:
                    V.grad.div_(1e5)
                optimizer.step()
            else:
                if V.grad is not None:
                    V.grad.zero_()
                scaled_loss.backward()
                with torch.no_grad():
                    V -= curr_lr * (V.grad / 1e5)

            current_loss_val = loss.item()
            prev_worse_counter = worse_loss_counter
            improved = self._check_improvement(current_loss_val, best_loss)

            loss_history.append(current_loss_val)
            if len(loss_history) > window_size:
                loss_history.pop(0)

            if converged_ratio >= target_converged_ratio and len(loss_history) == window_size:
                loss_span = max(loss_history) - min(loss_history)
                if loss_span < loss_span_threshold:
                    verbose(
                        f"\n      - Discretization early stop: {converged_ratio*100:.2f}% parameters converged. Loss span: {loss_span:.2e} (< {loss_span_threshold:.2e}). Stopping."
                    )
                    break

            if improved:
                best_loss = current_loss_val
                best_V = V.detach().clone()
                best_converged_ratio = converged_ratio
                plateau_counter = 0
                if self.lr_adaptive_mode == "simple-reset":
                    worse_loss_counter = 0
            else:
                worse_loss_counter += 1
                plateau_counter += 1

            prodigy_warmup = self.optimizer_choice == "prodigy" and i < 50

            if not prodigy_warmup:
                if schedule_name == "cosine":
                    curr_lr, improved_lr = self._adaptive_lr_update_cosine(
                        curr_lr, improved, prev_worse_counter, i, (M, N), self.lr_min, decay_factor
                    )
                    if improved_lr and optimizer:
                        for pg in optimizer.param_groups:
                            pg["lr"] = curr_lr
                elif schedule_name == "plateau":
                    if plateau_counter > effective_patience and cooldown_counter == 0:
                        old_lr = curr_lr
                        curr_lr = max(curr_lr * effective_factor, self.lr_min)
                        plateau_counter = 0
                        cooldown_counter = effective_cooldown
                        debug(
                            f"\n      - Shape-Aware Plateau: Reduced LR from {old_lr:.2e} to {curr_lr:.2e} (patience={effective_patience}, factor={effective_factor:.2f})"
                        )
                        if optimizer:
                            for pg in optimizer.param_groups:
                                pg["lr"] = curr_lr

                    if cooldown_counter > 0:
                        cooldown_counter -= 1

            pbar.set_postfix(
                {
                    "loss": f"{current_loss_val:.3e}",
                    "best": f"{best_loss:.3e}",
                    "lr": f"{curr_lr:.2e}",
                    "plateau": f"{plateau_counter}/{effective_patience if effective_patience else self.lr_patience}",
                }
            )

            if curr_lr <= self.early_stop_lr or worse_loss_counter > self.early_stop_stall or best_loss <= self.early_stop_loss:
                if curr_lr <= self.early_stop_lr:
                    info("\n      - Learning rate is below early stop threshold. Stopping early.")
                elif worse_loss_counter > self.early_stop_stall:
                    info("\n      - Loss has stalled. Stopping early.")
                elif best_loss <= self.early_stop_loss:
                    info("\n      - Loss is negligible. Stopping early.")
                break

        pbar.close()

        # Discretize: choose between level idx_lo and idx_hi based on best_V
        with torch.no_grad():
            final_round_up = (best_V > 0).long()
            final_idx = torch.where(final_round_up == 1, idx_hi, idx_lo)
            final_unsigned = (final_idx + 1).view(M, N).to(torch.int32)
            verbose(
                f"    - Discretization audit: {best_converged_ratio * 100:.2f}% of parameters converged to strict boundaries."
            )

        self._cleanup_tensors(U_k, Vh_k, V, best_V, levels, target, val_lo, val_hi, val_lo_flat, val_diff_flat)
        del U_k, Vh_k, V, best_V, levels, target, val_lo, val_hi, val_lo_flat, val_diff_flat
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return final_unsigned, s_rel, s_channel

    def convert(
        self,
        W_orig: torch.Tensor,
        key: Optional[str] = None,
        depth: int = -1,
        calibration_data: Optional[torch.Tensor] = None,
        has_bias: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Convert a 2D weight tensor to packed W6A8 ConvRot format.

        Returns:
            Tuple of (packed_qdata, s_rel, s_channel, dequantized_weight, extra_tensors):
            - packed_qdata: torch.int8 of shape (N, 3 * K // 4)
            - s_rel: torch.float8_e4m3fn or torch.float32 of shape (N, K // group_size)
            - s_channel: torch.float32 of shape (N,)
            - dequantized_weight: torch.float32 of shape (N, K) in original (un-rotated) basis
            - extra_tensors: Dict containing bias_correction if computed
        """
        layer_has_bias = self.has_bias if has_bias is None else has_bias
        W_float32 = transfer_to_gpu_pinned(W_orig, self.device, COMPUTE_DTYPE)

        rows, K = W_float32.shape
        layer_convrot_gs = resolve_w6a8_convrot_group_size(
            K,
            requested_group_size=self.convrot_group_size,
            dynamic=self.dynamic_convrot,
        )
        if layer_convrot_gs is None:
            raise ValueError(
                f"W6A8 ConvRot requires in_features ({K}) divisible by {W6A8_DEFAULT_CONVROT_GROUP_SIZE} "
                "(comfy-kitchen fused ConvRot kernel only supports group_size 256)."
            )
        validate_w6a8_shape(K, self.group_size, layer_convrot_gs)
        self.last_group_size = layer_convrot_gs
        self.last_quant_group_size = self.group_size

        if torch.all(W_float32 == 0):
            verbose("  - Tensor is all zeros, skipping optimization.")
            packed_zeros = torch.zeros((rows, (3 * K) // 4), dtype=TARGET_W6A8_DTYPE, device=self.device)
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
            verbose(f"    - Processing W6A8 quantization in row chunks of {chunk_rows}/{rows} ({chunk_desc})...")
            unsigned_codes = torch.empty((rows, K), dtype=torch.int32, device=out_device)
            s_rel = torch.empty((rows, K // self.group_size), dtype=self.scale_dtype, device=out_device)
            s_channel = torch.empty(rows, dtype=torch.float32, device=out_device)
            for r0 in range(0, rows, chunk_rows):
                r1 = min(r0 + chunk_rows, rows)
                row_slice = slice(r0, r1)
                u_chunk, s_rel_chunk, s_ch_chunk = quantize_w6a8_grouped(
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
            unsigned_codes, s_rel, s_channel = quantize_w6a8_grouped(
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
                unsigned_codes, s_rel, s_channel = self._optimize_w6a8_adaround(
                    W_rot, unsigned_codes, s_rel, s_channel, X_rot, Y_ref
                )

                verbose("    - Scale Optimization: Re-estimating dual scales based on Pass 1 output...")
                groups = K // self.group_size
                if chunk_rows < rows:
                    group_max_opt = torch.empty((rows, groups), dtype=COMPUTE_DTYPE, device=self.device)
                    row_max_opt = torch.empty(rows, dtype=COMPUTE_DTYPE, device=self.device)
                    with torch.no_grad():
                        for r0 in range(0, rows, chunk_rows):
                            r1 = min(r0 + chunk_rows, rows)
                            row_slice = slice(r0, r1)
                            u_c = self._move_for_chunk(unsigned_codes, row_slice, dtype=COMPUTE_DTYPE)
                            sr_c = self._move_for_chunk(s_rel, row_slice)
                            sc_c = self._move_for_chunk(s_channel, row_slice)
                            eff_c = self._effective_scale(sr_c, sc_c)
                            dq_opt_c = (u_c - 32.0) * eff_c
                            group_max_opt[row_slice] = dq_opt_c.view(r1 - r0, groups, self.group_size).abs().amax(dim=-1)
                            row_max_opt[row_slice] = dq_opt_c.abs().amax(dim=-1)
                            del u_c, sr_c, sc_c, eff_c, dq_opt_c
                    group_scale_opt = (group_max_opt / float(W6A8_LEVELS)).clamp(min=1e-8)
                    s_channel = (row_max_opt / 127.0).clamp(min=1e-8).to(SCALE_DTYPE)
                    s_rel = (group_scale_opt / s_channel.unsqueeze(1)).float()
                    if self.scale_dtype != torch.float32:
                        s_rel = s_rel.to(self.scale_dtype)
                    s_rel = s_rel.contiguous()
                    del group_max_opt, row_max_opt, group_scale_opt
                    for r0 in range(0, rows, chunk_rows):
                        r1 = min(r0 + chunk_rows, rows)
                        row_slice = slice(r0, r1)
                        u_chunk, _, _ = quantize_w6a8_grouped(
                            W_rot[row_slice],
                            group_size=self.group_size,
                            scale_dtype=self.scale_dtype,
                            scale_search=self.scale_search,
                        )
                        self._store_chunk(unsigned_codes, row_slice, u_chunk)
                        del u_chunk
                    self._maybe_empty_cache()
                else:
                    eff_scale_p1 = self._effective_scale(s_rel, s_channel)
                    dequant_opt = (unsigned_codes.to(COMPUTE_DTYPE) - 32.0) * eff_scale_p1
                    group_max_opt = dequant_opt.view(rows, groups, self.group_size).abs().amax(dim=-1)
                    group_scale_opt = (group_max_opt / float(W6A8_LEVELS)).clamp(min=1e-8)
                    s_channel = (dequant_opt.abs().amax(dim=-1) / 127.0).clamp(min=1e-8).to(SCALE_DTYPE)
                    s_rel = (group_scale_opt / s_channel.unsqueeze(1)).float()
                    if self.scale_dtype != torch.float32:
                        s_rel = s_rel.to(self.scale_dtype)
                    s_rel = s_rel.contiguous()
                    unsigned_codes, _, _ = quantize_w6a8_grouped(
                        W_rot,
                        group_size=self.group_size,
                        scale_dtype=self.scale_dtype,
                        scale_search=self.scale_search,
                    )
                    del eff_scale_p1, dequant_opt, group_max_opt, group_scale_opt

                gc.collect()
                self._maybe_empty_cache(force=True)

                verbose("    - Scale Optimization: DUALROUND (Pass 2)")
                unsigned_codes, s_rel, s_channel = self._optimize_w6a8_adaround(
                    W_rot, unsigned_codes, s_rel, s_channel, X_rot, Y_ref
                )
            else:
                verbose("    - Applying SVD-guided AdaRound optimization for W6A8 ConvRot...")
                unsigned_codes, s_rel, s_channel = self._optimize_w6a8_adaround(
                    W_rot, unsigned_codes, s_rel, s_channel, X_rot, Y_ref
                )

        # Pack 6-bit codes (nibble plane + 2-bit high plane)
        packed = pack_int6_w6a8(unsigned_codes)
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
                    dq_rot_chunk = dequantize_w6a8_rotated(packed_c, s_rel_c, s_ch_c, group_size=self.group_size)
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
            dequantized_rotated = dequantize_w6a8_rotated(packed, s_rel, s_channel, group_size=self.group_size)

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
