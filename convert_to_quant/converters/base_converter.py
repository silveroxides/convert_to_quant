"""
Base converter class for learned rounding quantization.

Provides shared infrastructure for LearnedRoundingConverter (FP8/INT8)
and LearnedNVFP4Converter (NVFP4). Contains common initialization,
SVD computation, LR scheduling, and early stopping logic.
"""

import gc
import math
from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple, Union

import torch

from ..constants import DEFAULT_CHUNK_ELEM_BUDGET
from ..utils.logging import warning


class BaseLearnedConverter(ABC):
    """
    Abstract base class for learned rounding quantization converters.

    Provides shared infrastructure:
    - SVD computation for principal component optimization
    - Tier-based adaptive LR scheduling
    - Early stopping with configurable thresholds

    Subclasses must implement:
    - convert(): Format-specific quantization logic
    """

    def __init__(
        self,
        optimizer: str = "prodigy",
        num_iter: int = 2000,
        lr: float = 1.0,
        top_p: float = 0.2,
        min_k: int = 128,
        max_k: int = 1280,
        full_matrix: bool = False,
        no_learned_rounding: bool = False,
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
        device: Optional[str] = None,
        # LoRA extraction parameters
        extract_lora: bool = False,
        lora_rank: int = 32,
        lora_depth: int = 1,
        lora_target: Optional[str] = None,
        lora_ar_threshold: float = 0.0,
        use_speed: bool = False,
        chunk_budget: Optional[int] = DEFAULT_CHUNK_ELEM_BUDGET,
        row_chunk_size: Optional[int] = None,
        chunk_empty_cache: bool = True,
        oom_cpu_fallback: bool = False,
        oom_fallback_device: str = "cpu",
        oom_fallback_simple: bool = False,
        oom_max_attempts: int = 10,
        low_memory: bool = False,
        **kwargs,
    ):
        """
        Initialize base converter with shared optimization parameters.

        Args:
            optimizer: Optimization algorithm ("original", "adamw", "radam")
            num_iter: Number of optimization iterations
            top_p: Proportion of principal components to use
            min_k: Minimum number of SVD components
            max_k: Maximum number of SVD components
            full_matrix: Use full SVD instead of lowrank
            no_learned_rounding: Skip optimization, use simple quantization
            lr_schedule: LR schedule ("adaptive", "exponential", "plateau")
            lr_gamma: Decay factor for exponential schedule
            lr_patience: Steps before decay for plateau schedule
            lr_factor: LR reduction factor for plateau
            lr_min: Minimum learning rate
            lr_cooldown: Cooldown steps after LR reduction
            lr_threshold: Minimum improvement threshold
            lr_adaptive_mode: Counter reset mode ("simple-reset", "no-reset")
            lr_shape_influence: Shape-aware LR scaling (0.0-1.0)
            lr_threshold_mode: Threshold mode ("rel", "abs")
            lr_small_mult: Dimension-aware multiplier (default 1.0)
            early_stop_loss: Stop when loss drops below this
            early_stop_lr: Stop when LR drops below this
            early_stop_stall: Stop after this many steps without improvement
            device: Device to use for optimization (default: auto-detect)
            chunk_budget: Max elements per chunk; None uses default, <= 0 disables chunking
            row_chunk_size: Fixed rows per chunk; overrides chunk_budget when set (0 disables)
            chunk_empty_cache: Call torch.cuda.empty_cache() between chunks when on CUDA
            oom_cpu_fallback: Retry on fallback device/simple mode on CUDA OOM
            oom_fallback_device: Valid torch.device string for OOM fallback
            oom_fallback_simple: Allow simple quantization fallback after OOM retries
            oom_max_attempts: Maximum OOM recovery attempts (>= 1)
            low_memory: Offload finished chunk buffers to CPU when running on CUDA
            **kwargs: Additional optimizer-specific parameters (e.g., lr)
        """
        if chunk_budget is None:
            chunk_budget = DEFAULT_CHUNK_ELEM_BUDGET
        if row_chunk_size is not None and row_chunk_size < 0:
            raise ValueError("row_chunk_size must be >= 0 or None.")
        if oom_max_attempts < 1:
            raise ValueError("oom_max_attempts must be >= 1.")
        try:
            torch.device(oom_fallback_device)
        except (RuntimeError, ValueError, TypeError) as exc:
            raise ValueError(f"Invalid oom_fallback_device: {oom_fallback_device!r}") from exc

        if device is not None:
            self.device = device
        else:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # SVD parameters
        self.top_p = top_p
        self.min_k = min_k
        self.max_k = max_k
        self.full_matrix = full_matrix

        # Chunking and OOM fallback configuration
        self.chunk_budget = chunk_budget
        self.row_chunk_size = row_chunk_size
        self.chunk_empty_cache = chunk_empty_cache
        self.oom_cpu_fallback = oom_cpu_fallback
        self.oom_fallback_device = oom_fallback_device
        self.oom_fallback_simple = oom_fallback_simple
        self.oom_max_attempts = oom_max_attempts
        self.low_memory = low_memory

        # Optimizer configuration
        self.optimizer_choice = optimizer
        self.use_speed = use_speed
        if self.optimizer_choice == "prodigy":
            try:
                import prodigyplus.prodigy_plus_schedulefree
            except ImportError:
                raise ImportError("User needs to run `pip install prodigy-plus-schedule-free` to use the prodigy optimizer.")

        self.num_iter = num_iter
        self.lr = lr
        self.no_learned_rounding = no_learned_rounding
        self.optimizer_kwargs = kwargs

        # LR schedule configuration
        self.lr_schedule = lr_schedule
        self.lr_gamma = lr_gamma
        self.lr_patience = lr_patience
        self.lr_factor = lr_factor
        self.lr_min = lr_min
        self.lr_cooldown = lr_cooldown
        self.lr_threshold = lr_threshold
        self.lr_adaptive_mode = lr_adaptive_mode
        self.lr_shape_influence = lr_shape_influence
        self.lr_threshold_mode = lr_threshold_mode
        self.lr_small_mult = lr_small_mult

        # Early stopping thresholds
        self.early_stop_loss = early_stop_loss
        self.early_stop_lr = early_stop_lr
        self.early_stop_stall = early_stop_stall

        # LoRA extraction configuration
        self.extract_lora = extract_lora
        self.lora_rank = lora_rank
        self.lora_depth = lora_depth
        self.lora_ar_threshold = lora_ar_threshold
        self.lora_target_regex = None
        if lora_target:
            import re

            try:
                self.lora_target_regex = re.compile(lora_target)
            except re.error:
                warning(f"      [LoRA] Invalid target regex '{lora_target}', ignoring.")

    def _compute_chunk_rows(self, total_rows: int, in_features: int, step: int = 1) -> int:
        """
        Compute row chunk size bounded by row_chunk_size or chunk_budget and aligned to step.

        When self.row_chunk_size is not None, it takes precedence over self.chunk_budget:
        0 disables chunking (returns total_rows), and positive values are step-aligned
        and clamped to total_rows. Otherwise, self.chunk_budget <= 0 or in_features <= 0
        disables chunking.

        Args:
            total_rows: Total rows (M/N).
            in_features: Columns (K).
            step: Row alignment factor (e.g. block size or MMA requirement).

        Returns:
            Number of rows per chunk (>= step when chunked, <= total_rows).
        """
        if self.row_chunk_size is not None:
            if self.row_chunk_size == 0:
                return total_rows
            rows_by_size = max(step, (self.row_chunk_size // step) * step) if step > 1 else self.row_chunk_size
            return min(total_rows, rows_by_size)
        if self.chunk_budget <= 0 or in_features <= 0:
            return total_rows
        rows_by_budget = max(1, self.chunk_budget // max(in_features, 1))
        if step > 1:
            rows_by_budget = max(step, (rows_by_budget // step) * step)
        return min(total_rows, rows_by_budget)

    def _should_extract_lora(self, key: str, shape: torch.Size, depth: int = -1) -> bool:
        """
        Determine if LoRA should be extracted for the given layer.

        Heuristics:
        1. Explicitly enabled via self.extract_lora.
        2. Key matches lora_target_regex (if provided).
        3. Block index < lora_depth (e.g. .0. blocks).
        4. Sensitive layers (qkv, proj, attn) that are not too skewed.
        """
        if not self.extract_lora:
            return False

        # 1. Explicit Regex Match
        if self.lora_target_regex and self.lora_target_regex.search(key):
            return True

        # 2. Block Index Check
        block_idx = depth
        if block_idx == -1:
            # Try to extract from key if not provided
            import re

            block_match = re.search(r"\.(\d+)\.", key)
            if block_match:
                block_idx = int(block_match.group(1))

        if block_idx != -1:
            # Global Depth Limit: depth=1 targets only block 0
            if block_idx >= self.lora_depth:
                return False

            # Calculate Aspect Ratio
            if len(shape) >= 2:
                rows, cols = shape[0], shape[1]
                ar = max(rows, cols) / min(rows, cols)

                # 3. User Aspect Ratio Threshold Override (LESS THAN targets square layers)
                if self.lora_ar_threshold > 0.0:
                    return ar < self.lora_ar_threshold

                # Case 3: AR > 4.0 -> Too large. Never extract (default logic).
                if ar > 4.0:
                    return False

                # Case 1: AR < 3.0 -> Safe zone. Extract if below depth (default logic).
                if ar < 3.0:
                    return True

                # Case 2: 3.0 <= AR <= 4.0 -> Marginal zone.
                # Extract if Block 0 OR specific sensitive type (QKV/Attn).
                if block_idx == 0:
                    return True

                k_lower = key.lower()
                if "qkv" in k_lower or "attn" in k_lower or "proj" in k_lower:
                    return True

                return False

        return False

    def _extract_error_lora(self, W_orig: torch.Tensor, W_dequant: torch.Tensor) -> Optional[Dict[str, torch.Tensor]]:
        """
        Extract quantization error into low-rank components (U, V).
        Error = W_orig - W_dequant
        """
        if self.lora_rank <= 0:
            return None

        with torch.no_grad():
            # Ensure everything is on same device and float32 for SVD
            W_dequant_dev = W_dequant.to(device=W_orig.device, dtype=torch.float32)
            error = W_orig.to(dtype=torch.float32) - W_dequant_dev
            del W_dequant_dev

            # Flatten if necessary (for convs)
            if error.ndim > 2:
                error = error.flatten(1)

            M, N = error.shape
            actual_rank = min(self.lora_rank, M, N)

            if actual_rank <= 0:
                return None

            try:
                # Use svd_lowrank for efficiency
                U, S, V = torch.svd_lowrank(error, q=actual_rank, niter=4)

                # LoRA Up = U * diag(S)
                # LoRA Down = V^T
                # Return as float16 CPU tensors for storage efficiency
                return {
                    "lora_up": (U @ torch.diag(S)).to(torch.float32).cpu().contiguous(),
                    "lora_down": V.t().to(torch.float32).cpu().contiguous()
                }
            except Exception as e:
                warning(f"      [LoRA] SVD failed for error extraction: {e}")
                return None

    def _compute_svd_components(self, W_float32: torch.Tensor, verbose: bool = True) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Compute SVD components for optimization.

        Args:
            W_float32: Input tensor (2D)
            verbose: Print SVD computation info

        Returns:
            Tuple of (U_k, Vh_k, k) where k is number of components used
        """
        M, N = W_float32.shape
        max_rank = min(M, N)
        k = min(self.max_k, max(self.min_k, int(math.floor(self.top_p * max_rank))))
        k = min(k, max_rank)

        if verbose:
            print(f"    - Tensor shape: [{M}, {N}], Max rank: {max_rank}. Using k={k} components.")

        if self.full_matrix:
            if verbose:
                print("    - Using torch.linalg.svd with full_matrices=True")
            U, _, Vh = torch.linalg.svd(W_float32, full_matrices=True, driver="gesvd")
        else:
            try:
                if verbose:
                    print("    - Trying svd_lowrank")
                U, _, Vh = torch.svd_lowrank(W_float32, q=min(k + 10, max_rank), niter=4)
                Vh = Vh.T
            except RuntimeError:
                if verbose:
                    print("    - svd_lowrank failed, falling back to full SVD.")
                U, _, Vh = torch.linalg.svd(W_float32, full_matrices=False)

        return U[:, :k], Vh[:k, :], k

    def _adaptive_lr_update_cosine(
        self, curr_lr: float, improved: bool, worse_loss_counter: int, iteration: int, tensor_shape: Tuple[int, int],
        min_lr: float = 1e-10, small_mult: float = 1.0
    ) -> Tuple[float, bool]:
        """
        Cosine-based adaptive LR update with shape-awareness.

        Uses a U-shaped cosine curve for both boost and decay that is:
        - Gentle at start of stall (multiplier close to 1.0)
        - Most aggressive at midpoint of early_stop_stall
        - Gentle again near end to prevent bottoming out too early

        Decay is only applied every `lr_cooldown` steps to prevent
        compounding too rapidly over thousands of iterations.

        IMPLEMENTATION LOCATIONS:
        This method should be called from the adaptive LR branch in:
        - learned_rounding.py: _optimize_original() ~line 417
        - learned_rounding.py: _optimize_int8_original() ~line 1020
        - learned_mxfp8.py: _optimize_original() ~line 430
        - learned_nvfp4.py: _optimize_original() ~line 490

        Replace the existing tier-based if/elif chain with:
            new_lr, lr_updated = self._adaptive_lr_update_cosine(
                curr_lr, improved, worse_loss_counter, iteration,
                (M, N), self.early_stop_lr, small_mult
            )
            if lr_updated:
                curr_lr = new_lr

        Args:
            curr_lr: Current learning rate
            improved: Whether loss improved this iteration
            worse_loss_counter: Steps since last improvement (BEFORE reset if improved)
            iteration: Current optimization iteration
            tensor_shape: (M, N) dimensions of weight tensor
            min_lr: Minimum allowed learning rate
            small_mult: Dimension-aware multiplier (default 1.0)

        Returns:
            Tuple of (new_lr, lr_was_updated)
        """
        M, N = tensor_shape
        shape_ratio = abs(M - N) / max(M, N)  # 0 for square, ~1 for very skewed

        # Cosine U-curve: gentle at start/end of stall, aggressive at midpoint
        t = min(worse_loss_counter / max(self.early_stop_stall, 1), 1.0)
        u_factor = (1 + math.cos(2 * math.pi * t)) / 2

        if improved:
            # Boost: scale distance from 1.0 by shape factor
            # More skewed tensors get slightly stronger boost
            base_boost = 1.25
            distance = base_boost - 1.0
            scaled_distance = distance * (1.0 + 0.5 * shape_ratio)

            # Aggressiveness: gentle at start of stall (u_factor near 1.0)
            # Most aggressive at midpoint (u_factor near 0.0)
            # This prevents compounding boosts when already improving rapidly.
            boost_mult = 1.0 + scaled_distance * (1.0 - u_factor)

            # Apply small_mult
            boost_mult *= small_mult

            new_lr = min(curr_lr * boost_mult, 100.0)
            return new_lr, True
        else:
            # Decay: only update every lr_cooldown steps
            cooldown = max(self.lr_cooldown, 1)
            if iteration % cooldown != 0:
                return curr_lr, False

            # Decay range: shape-aware
            # More skewed tensors = slightly stronger decay at midpoint
            # Uses self.lr_factor as base (default 0.95)
            min_decay = self.lr_factor - 0.03 * shape_ratio
            max_decay = 0.995

            decay_mult = min_decay + (max_decay - min_decay) * u_factor

            # Apply small_mult
            decay_mult *= small_mult

            new_lr = max(curr_lr * decay_mult, min_lr)
            return new_lr, True

    def _compute_shape_aware_plateau_params(self, M: int, N: int) -> Tuple[int, float, int]:
        """
        Compute shape-aware parameters for plateau LR schedule.

        Args:
            M: First dimension
            N: Second dimension

        Returns:
            Tuple of (effective_patience, effective_factor, effective_cooldown)
        """
        if self.lr_schedule == "plateau" and self.lr_shape_influence > 0:
            aspect_ratio = max(M, N) / min(M, N)
            ar_factor = math.sqrt(aspect_ratio)
            blend = self.lr_shape_influence

            effective_patience = self.lr_patience
            raw_factor = self.lr_factor
            aggressive_factor = raw_factor**ar_factor
            effective_factor = raw_factor + (aggressive_factor - raw_factor) * blend
            effective_cooldown = self.lr_cooldown
        else:
            effective_patience = self.lr_patience
            effective_factor = self.lr_factor
            effective_cooldown = self.lr_cooldown

        return effective_patience, effective_factor, effective_cooldown

    def _check_improvement(self, current_loss: float, best_loss: float) -> bool:
        """
        Check if current loss is a significant improvement.

        Supports both relative and absolute threshold modes.

        Args:
            current_loss: Current iteration loss
            best_loss: Best loss seen so far

        Returns:
            True if improvement is significant
        """
        if self.lr_threshold > 0:
            if self.lr_threshold_mode == "rel":
                return current_loss < best_loss * (1.0 - self.lr_threshold)
            else:  # 'abs'
                return (best_loss - current_loss) > self.lr_threshold
        return current_loss < best_loss

    def _step_lr_schedule(
        self,
        *,
        schedule_name: str,
        curr_lr: float,
        improved: bool,
        prev_worse_counter: int,
        worse_loss_counter: int,
        plateau_counter: int,
        cooldown_counter: int,
        iteration: int,
        tensor_shape: Tuple[int, int],
        effective_patience: int,
        effective_factor: float,
        effective_cooldown: int,
        prodigy_warmup: bool,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ) -> Tuple[float, int, int, int]:
        """Advance learning rate and stall/plateau counters for exponential, plateau, or adaptive schedules."""
        if schedule_name not in ("exponential", "plateau", "adaptive", "cosine"):
            raise ValueError(f"Unsupported lr_schedule '{schedule_name}'. Expected one of: adaptive, exponential, plateau.")

        if prodigy_warmup:
            return curr_lr, 0, 0, cooldown_counter

        if improved:
            plateau_counter = 0
            if schedule_name not in ("adaptive", "cosine") or self.lr_adaptive_mode == "simple-reset":
                worse_loss_counter = 0
        else:
            worse_loss_counter += 1
            plateau_counter += 1

        lr_updated = False
        if schedule_name == "exponential":
            new_lr = max(curr_lr * self.lr_gamma, self.lr_min)
            lr_updated = new_lr != curr_lr
            curr_lr = new_lr
        elif schedule_name == "plateau":
            if cooldown_counter > 0:
                cooldown_counter -= 1
                plateau_counter = 0
            elif plateau_counter >= effective_patience:
                if curr_lr > self.lr_min:
                    curr_lr = max(curr_lr * effective_factor, self.lr_min)
                    lr_updated = True
                    cooldown_counter = effective_cooldown
                plateau_counter = 0
        else:  # "adaptive" (or programmatic "cosine" alias)
            counter_for_update = prev_worse_counter if improved else worse_loss_counter
            adaptive_min_lr = self.early_stop_lr if self.early_stop_lr > 0 else self.lr_min
            small_mult = self.lr_small_mult if self.lr_small_mult is not None else 1.0
            curr_lr, lr_updated = self._adaptive_lr_update_cosine(
                curr_lr,
                improved,
                counter_for_update,
                iteration,
                tensor_shape,
                min_lr=adaptive_min_lr,
                small_mult=small_mult,
            )
            if improved and self.lr_adaptive_mode == "no-reset":
                worse_loss_counter = 0

        if lr_updated and optimizer is not None:
            for pg in optimizer.param_groups:
                pg["lr"] = curr_lr

        return curr_lr, worse_loss_counter, plateau_counter, cooldown_counter

    def _optimize_grouped_int8_adaround(
        self,
        *,
        W_rot: torch.Tensor,
        unsigned_codes: torch.Tensor,
        s_rel: torch.Tensor,
        s_channel: torch.Tensor,
        level_table: torch.Tensor,
        X_rot: torch.Tensor,
        Y_ref: torch.Tensor,
        group_size: int,
        code_offset: int,
        scale_dtype: torch.dtype,
        desc_tag: str,
        joint_scales: bool = False,
        num_iter_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """SVD-guided Grid-Level AdaRound over exact ComfyUI INT8 levels for grouped-INT8 formats.

        Uses O(M*N) searchsorted bracketing, Nagel et al. rectified sigmoid (gamma=-0.1, zeta=1.1)
        with beta annealing (20 -> 2), stationary pre-step hard-discretized best_V selection,
        all 4 CLI optimizers (prodigy, adamw/radam with weight_decay=0, RMS-normalized original),
        all 3 CLI LR schedules (plateau, exponential, adaptive), and optional STE joint scales.
        """
        from torch.optim import AdamW, RAdam
        from tqdm import tqdm

        from ..constants import COMPUTE_DTYPE, SCALE_DTYPE
        from ..utils.convrot import _w6a8_grid_levels
        from ..utils.logging import info, verbose

        if self.optimizer_choice not in ("original", "adamw", "radam", "prodigy"):
            raise ValueError(
                f"Unsupported optimizer '{self.optimizer_choice}'. Expected one of: original, adamw, radam, prodigy."
            )
        schedule_name = self.lr_schedule
        if schedule_name not in ("exponential", "plateau", "adaptive", "cosine"):
            raise ValueError(f"Unsupported lr_schedule '{schedule_name}'. Expected one of: adaptive, exponential, plateau.")

        M, N = W_rot.shape
        groups = N // group_size
        num_levels = int(level_table.numel())
        total_iters = max(1, int(num_iter_override if num_iter_override is not None else self.num_iter))

        U_k, Vh_k, _ = self._compute_svd_components(W_rot, verbose=True)

        lt = level_table.to(device=self.device, dtype=torch.float32)
        levels = _w6a8_grid_levels(lt, s_rel).contiguous()  # [M, groups, num_levels]
        s_channel_2d = s_channel.view(-1, 1).to(device=self.device, dtype=COMPUTE_DTYPE).clamp_min(1e-12)
        target = (W_rot / s_channel_2d).view(M, groups, group_size).contiguous()

        # O(M*N) exact bracketing via searchsorted (avoids [M, N, num_levels] allocation)
        pos = torch.searchsorted(
            levels.reshape(M * groups, num_levels),
            target.reshape(M * groups, group_size),
            right=True,
        )
        idx_lo = (pos - 1).clamp(0, num_levels - 2).view(M, groups, group_size)
        idx_hi = idx_lo + 1
        del pos

        val_lo = torch.gather(levels, 2, idx_lo)
        val_hi = torch.gather(levels, 2, idx_hi)
        val_diff = val_hi - val_lo
        active_mask = (val_diff > 0).view(M, N)
        if not bool(active_mask.any().item()):
            self._cleanup_tensors(U_k, Vh_k, levels, target, val_lo, val_hi, val_diff)
            return unsigned_codes, s_rel, s_channel

        # Baseline RTN metrics on exact ComfyUI INT8 grid
        with torch.no_grad():
            init_idx = (unsigned_codes.long() - code_offset).clamp(0, num_levels - 1).view(M, groups, group_size)
            init_grid = torch.gather(levels, 2, init_idx).view(M, N)
            init_W_rounded = init_grid * s_channel_2d
            init_mse_val = torch.nn.functional.mse_loss(X_rot @ init_W_rounded.T, Y_ref).item()
            init_svd_val = torch.linalg.norm(U_k.T @ (init_W_rounded - W_rot) @ Vh_k.T).item()
            del init_idx, init_grid, init_W_rounded

        if init_mse_val <= 1e-12:
            self._cleanup_tensors(U_k, Vh_k, levels, target, val_lo, val_hi, val_diff)
            return unsigned_codes, s_rel, s_channel

        # Rectified sigmoid initialization (Nagel et al., ICML 2020): gamma=-0.1, zeta=1.1
        gamma_stretch, zeta_stretch = -0.1, 1.1
        stretch_span = zeta_stretch - gamma_stretch  # 1.2
        frac = ((target - val_lo) / val_diff.clamp_min(1e-6)).clamp(1e-4, 1.0 - 1e-4)
        frac = torch.where(val_diff > 0, frac, torch.full_like(frac, 1e-4))
        V = (-torch.log(stretch_span / (frac - gamma_stretch) - 1.0)).detach().clone().requires_grad_(True)
        del target, frac

        val_lo_flat = val_lo.view(M, N)
        val_hi_flat = val_hi.view(M, N)
        val_diff_flat = val_diff.view(M, N)
        del levels, val_lo, val_hi, val_diff

        params = [V]
        s_rel_param = None
        s_ch_param = None
        lv_lo = None
        lv_hi = None
        if joint_scales:
            lv_lo = lt[idx_lo]
            lv_hi = lt[idx_hi]
            s_rel_param = (
                s_rel.to(device=self.device, dtype=COMPUTE_DTYPE).clamp_min(1e-8).detach().clone().requires_grad_(True)
            )
            s_ch_param = (
                s_channel.to(device=self.device, dtype=COMPUTE_DTYPE).clamp_min(1e-8).detach().clone().requires_grad_(True)
            )
            params.extend([s_rel_param, s_ch_param])

        curr_lr = self.lr
        if self.optimizer_choice == "adamw":
            optimizer = AdamW(params, lr=curr_lr, weight_decay=0.0)
        elif self.optimizer_choice == "radam":
            optimizer = RAdam(params, lr=curr_lr, weight_decay=0.0)
        elif self.optimizer_choice == "prodigy":
            from prodigyplus.prodigy_plus_schedulefree import ProdigyPlusScheduleFree

            optimizer = ProdigyPlusScheduleFree(params, lr=curr_lr, use_schedulefree=False, use_speed=self.use_speed)
        else:
            optimizer = None  # Scale-invariant RMS-normalized manual GD ("original")

        effective_patience, effective_factor, effective_cooldown = self._compute_shape_aware_plateau_params(M, N)
        decay_factor = effective_factor if schedule_name == "plateau" else (self.lr_factor if self.lr_factor < 1.0 else 0.95)
        decay_factor = min(max(decay_factor, 1e-4), 0.9999)
        window_size = max(5, int(2.5 / (1.0 - decay_factor)))
        loss_span_threshold = self.early_stop_loss / (1.0 - decay_factor)

        best_hard_loss = float("inf")
        best_V = V.detach().clone()
        best_s_rel = s_rel
        best_s_channel = s_channel
        best_converged_ratio = 0.0
        worse_loss_counter = 0
        plateau_counter = 0
        cooldown_counter = 0
        hard_loss_history = []
        use_svd = init_svd_val > 1e-8
        inv_init_mse = 1.0 / max(init_mse_val, 1e-12)
        inv_init_svd = (1.0 / init_svd_val) if use_svd else 0.0

        def _eval_hard(cur_v: torch.Tensor, cur_lo: torch.Tensor, cur_hi: torch.Tensor, cur_sc: torch.Tensor) -> float:
            with torch.no_grad():
                W_h = torch.where(cur_v.view(M, N) > 0, cur_hi, cur_lo) * cur_sc
                h_mse = torch.nn.functional.mse_loss(X_rot @ W_h.T, Y_ref).item() * inv_init_mse
                if use_svd:
                    h_svd = torch.linalg.norm(U_k.T @ (W_h - W_rot) @ Vh_k.T).item() * inv_init_svd
                    return h_mse + 0.01 * h_svd
                return h_mse

        pbar = tqdm(
            range(total_iters),
            desc=f"    Optimizing (AdaRound-{desc_tag}-{self.optimizer_choice}-{schedule_name})",
            leave=False,
            dynamic_ncols=True,
        )

        for i in pbar:
            if optimizer is not None:
                optimizer.zero_grad()
            else:
                for p in params:
                    if p.grad is not None:
                        p.grad.zero_()

            h_V = torch.clamp(torch.sigmoid(V) * stretch_span + gamma_stretch, 0.0, 1.0).view(M, N)
            if joint_scales:
                if scale_dtype == torch.float8_e4m3fn:
                    sr_c = s_rel_param.clamp(1e-8, 448.0)
                    sr_q = sr_c.to(torch.float8_e4m3fn).float()
                    sr_ste = sr_q.detach() + (sr_c - sr_c.detach())
                else:
                    sr_ste = s_rel_param.clamp_min(1e-8)
                raw_lo = (lv_lo * sr_ste.unsqueeze(-1)).clamp(-127.0, 127.0)
                raw_hi = (lv_hi * sr_ste.unsqueeze(-1)).clamp(-127.0, 127.0)
                cur_lo_ste = (raw_lo.round().detach() + (raw_lo - raw_lo.detach())).view(M, N)
                cur_hi_ste = (raw_hi.round().detach() + (raw_hi - raw_hi.detach())).view(M, N)
                cur_sc_ste = s_ch_param.clamp_min(1e-8).view(-1, 1)
                W_dequant = (cur_lo_ste + h_V * (cur_hi_ste - cur_lo_ste)) * cur_sc_ste
                cur_lo_eval = raw_lo.round().detach().view(M, N)
                cur_hi_eval = raw_hi.round().detach().view(M, N)
                cur_sc_eval = cur_sc_ste.detach()
            else:
                W_dequant = (val_lo_flat + h_V * val_diff_flat) * s_channel_2d
                cur_lo_eval = val_lo_flat
                cur_hi_eval = val_hi_flat
                cur_sc_eval = s_channel_2d

            # Stationary pre-step hard-discretized evaluation (eliminates moving-target lock & post-step lag)
            hard_loss = _eval_hard(V.detach(), cur_lo_eval, cur_hi_eval, cur_sc_eval)
            with torch.no_grad():
                converged_ratio = ((h_V <= 0.05) | (h_V >= 0.95))[active_mask].float().mean().item()

            prev_worse_counter = worse_loss_counter
            improved = self._check_improvement(hard_loss, best_hard_loss)
            if improved:
                best_hard_loss = hard_loss
                best_V = V.detach().clone()
                best_converged_ratio = converged_ratio
                if joint_scales:
                    sr_out = s_rel_param.detach().clamp(1e-8, 448.0 if scale_dtype == torch.float8_e4m3fn else 1e30)
                    best_s_rel = sr_out.to(scale_dtype).contiguous()
                    best_s_channel = s_ch_param.detach().clamp_min(1e-8).to(SCALE_DTYPE).contiguous()

            # Protect Prodigy d-estimation warmup (i < 50) and RAdam variance-rectification warmup
            # (rho_t <= 4 for t <= 4 and small r_t through t = 15) from premature LR decay / early stop.
            prodigy_warmup = (self.optimizer_choice == "prodigy" and i < 50) or (self.optimizer_choice == "radam" and i < 15)
            hard_loss_history.append(hard_loss)
            if len(hard_loss_history) > window_size:
                hard_loss_history.pop(0)

            if (
                not prodigy_warmup and converged_ratio >= 0.90 and len(hard_loss_history) == window_size
                and (max(hard_loss_history) - min(hard_loss_history)) < loss_span_threshold
            ):
                verbose(
                    f"\n      - Discretization early stop: {converged_ratio * 100:.2f}% active parameters converged. "
                    f"Hard-loss span: {max(hard_loss_history) - min(hard_loss_history):.2e}. Stopping."
                )
                break

            # Soft training loss with beta annealing (20.0 -> 2.0)
            beta = 20.0 + (2.0 - 20.0) * (i / max(total_iters - 1, 1))
            loss_mse_scaled = torch.nn.functional.mse_loss(X_rot @ W_dequant.T, Y_ref) * inv_init_mse
            if use_svd:
                loss_svd_scaled = torch.linalg.norm(U_k.T @ (W_dequant - W_rot) @ Vh_k.T) * inv_init_svd
            else:
                loss_svd_scaled = 0.0
            loss_reg = (1.0 - (2.0 * h_V[active_mask] - 1.0).abs().clamp_min(1e-7).pow(beta)).mean()
            loss_train = loss_mse_scaled + 0.01 * loss_svd_scaled + 0.1 * loss_reg
            loss_train.backward()

            if optimizer is not None:
                optimizer.step()
            else:
                with torch.no_grad():
                    g_v = V.grad
                    if g_v is not None:
                        g_rms = g_v.pow(2).mean().sqrt().clamp_min(1e-12)
                        V.sub_(curr_lr * (g_v / g_rms))
                    if joint_scales:
                        for sp in (s_rel_param, s_ch_param):
                            if sp.grad is not None:
                                sp_rms = sp.grad.pow(2).mean().sqrt().clamp_min(1e-12)
                                sp.sub_((curr_lr * 0.1) * (sp.grad / sp_rms))

            if joint_scales:
                with torch.no_grad():
                    s_rel_param.clamp_(1e-8, 448.0 if scale_dtype == torch.float8_e4m3fn else 1e30)
                    s_ch_param.clamp_(min=1e-8)

            curr_lr, worse_loss_counter, plateau_counter, cooldown_counter = self._step_lr_schedule(
                schedule_name=schedule_name,
                curr_lr=curr_lr,
                improved=improved,
                prev_worse_counter=prev_worse_counter,
                worse_loss_counter=worse_loss_counter,
                plateau_counter=plateau_counter,
                cooldown_counter=cooldown_counter,
                iteration=i,
                tensor_shape=(M, N),
                effective_patience=effective_patience,
                effective_factor=effective_factor,
                effective_cooldown=effective_cooldown,
                prodigy_warmup=prodigy_warmup,
                optimizer=optimizer,
            )

            pbar.set_postfix(
                {
                    "hard": f"{hard_loss:.3e}",
                    "best": f"{best_hard_loss:.3e}",
                    "conv": f"{converged_ratio * 100:.0f}%",
                    "lr": f"{curr_lr:.2e}",
                }
            )

            if not prodigy_warmup and (
                best_hard_loss <= self.early_stop_loss or curr_lr <= self.early_stop_lr
                or worse_loss_counter > self.early_stop_stall
            ):
                if curr_lr <= self.early_stop_lr:
                    info("\n      - Learning rate is below early stop threshold. Stopping early.")
                elif worse_loss_counter > self.early_stop_stall:
                    info("\n      - Loss has stalled. Stopping early.")
                elif best_hard_loss <= self.early_stop_loss:
                    info("\n      - Loss is negligible. Stopping early.")
                break

        pbar.close()

        # Final post-step check so the last optimizer update is never discarded
        with torch.no_grad():
            if joint_scales:
                sr_fin = s_rel_param.detach().clamp(1e-8, 448.0 if scale_dtype == torch.float8_e4m3fn else 1e30)
                sr_fin_q = sr_fin.to(scale_dtype).float()
                cur_lo_fin = (lv_lo * sr_fin_q.unsqueeze(-1)).round().clamp(-127.0, 127.0).view(M, N)
                cur_hi_fin = (lv_hi * sr_fin_q.unsqueeze(-1)).round().clamp(-127.0, 127.0).view(M, N)
                cur_sc_fin = s_ch_param.detach().clamp_min(1e-8).view(-1, 1)
                final_hard = _eval_hard(V.detach(), cur_lo_fin, cur_hi_fin, cur_sc_fin)
            else:
                final_hard = _eval_hard(V.detach(), val_lo_flat, val_hi_flat, s_channel_2d)
            if final_hard < best_hard_loss:
                best_hard_loss = final_hard
                best_V = V.detach().clone()
                if joint_scales:
                    best_s_rel = sr_fin.to(scale_dtype).contiguous()
                    best_s_channel = s_ch_param.detach().clamp_min(1e-8).to(SCALE_DTYPE).contiguous()

            final_idx = torch.where(best_V > 0, idx_hi, idx_lo)
            final_unsigned = (final_idx + code_offset).clamp(code_offset, code_offset + num_levels - 1).view(M,
                                                                                                             N).to(torch.int32)
            verbose(
                f"    - Discretization audit: {best_converged_ratio * 100:.2f}% active parameters converged "
                f"(hard loss {best_hard_loss:.4f} vs RTN 1.0000)."
            )

        self._cleanup_tensors(U_k, Vh_k, V, best_V, val_lo_flat, val_hi_flat, val_diff_flat, active_mask, idx_lo, idx_hi)
        return final_unsigned, best_s_rel, best_s_channel

    @staticmethod
    def _is_cuda_device(device: Optional[Union[str, torch.device]]) -> bool:
        """Return True if device resolves to a CUDA device, False on None or invalid spec."""
        if device is None:
            return False
        try:
            return torch.device(device).type == "cuda"
        except (RuntimeError, ValueError, TypeError):
            return False

    @staticmethod
    def _devices_equal(
        d1: Optional[Union[str, torch.device]],
        d2: Optional[Union[str, torch.device]],
    ) -> bool:
        """Compare two device specs after normalizing implicit CUDA/CPU indices."""
        if d1 is None or d2 is None:
            return False
        try:
            dev1 = torch.device(d1)
            dev2 = torch.device(d2)

            def _normalize(dev: torch.device) -> Tuple[str, int]:
                if dev.index is not None:
                    return (dev.type, dev.index)
                if dev.type == "cuda" and torch.cuda.is_available():
                    return (dev.type, torch.cuda.current_device())
                return (dev.type, 0)

            return _normalize(dev1) == _normalize(dev2)
        except (RuntimeError, ValueError, TypeError):
            return False

    def _chunk_output_device(self) -> Union[str, torch.device]:
        """Return CPU when low-memory offloading is enabled on CUDA, else self.device."""
        if self.low_memory and self._is_cuda_device(self.device):
            return "cpu"
        return self.device

    def _store_chunk(self, dst: torch.Tensor, row_slice: slice, src: torch.Tensor) -> None:
        """Assign src into dst[row_slice], moving device/dtype synchronously only when needed."""
        if src.device != dst.device or src.dtype != dst.dtype:
            transferred = src.to(device=dst.device, dtype=dst.dtype, non_blocking=False)
            dst[row_slice] = transferred
            del transferred
        else:
            dst[row_slice] = src

    def _move_for_chunk(
        self,
        tensor: torch.Tensor,
        row_slice: slice,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Return tensor[row_slice] on self.device (cast to dtype if given) without extra copies."""
        chunk = tensor[row_slice]
        needs_device = not self._devices_equal(chunk.device, self.device)
        needs_dtype = dtype is not None and chunk.dtype != dtype
        if not needs_device and not needs_dtype:
            return chunk
        if needs_device and needs_dtype:
            return chunk.to(device=self.device, dtype=dtype)
        if needs_device:
            return chunk.to(device=self.device)
        return chunk.to(dtype=dtype)

    def _maybe_empty_cache(self, force: bool = False) -> None:
        """Clear CUDA cache when enabled or forced and converter device is CUDA."""
        if (self.chunk_empty_cache or force) and self._is_cuda_device(self.device) and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _cleanup_tensors(self, *tensors) -> None:
        """Delete tensors and clear GPU cache."""
        for t in tensors:
            del t
        gc.collect()
        self._maybe_empty_cache(force=True)

    @abstractmethod
    def convert(self, W_orig: torch.Tensor, key: Optional[str] = None, depth: int = -1, **kwargs) -> Tuple:
        """
        Convert tensor to quantized format.

        Args:
            W_orig: Input tensor (2D)
            key: Layer name for filtering/heuristics
            depth: Block depth for filtering

        Returns:
            Tuple of quantized tensors (format-specific) + optional extra_tensors dict
        """
        pass
