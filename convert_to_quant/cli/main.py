"""
CLI main function for convert_to_quant.

Entry point that handles argument parsing and dispatches to appropriate conversion functions.
"""

import argparse
import json
import os
import sys
from typing import Optional

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from ..config.layer_config import MODEL_QUANT_PRESETS, QUANT_STRATEGIES, export_quant_preset, export_quant_strategy, format_quant_presets_table, format_quant_strategies_table, generate_config_template, load_layer_config, load_quant_preset, load_quant_strategy
from ..constants import DEFAULT_CHUNK_ELEM_BUDGET, MODEL_FILTERS, TARGET_FP8_DTYPE
from ..formats.format_migration import convert_fp8_scaled_to_comfy_quant
from ..formats.fp8_conversion import convert_to_fp8_scaled
from ..formats.hybrid_mxfp8_conversion import convert_to_hybrid_mxfp8
from ..formats.int8_conversion import convert_int8_to_comfy_quant
from ..formats.legacy_utils import add_legacy_input_scale, cleanup_fp8_scaled
from ..formats.mxfp8_conversion import convert_to_mxfp8
from ..formats.nvfp4_conversion import convert_to_nvfp4
from ..pinned_transfer import set_verbose as set_pinned_verbose
from ..utils.comfy_quant import edit_comfy_quant
from .argument_parser import ADVANCED_ARGS, EXPERIMENTAL_ARGS, FILTER_ARGS, LEARNED_ROUNDING_ARGS, LORA_ARGS, MODES_ARGS, PRESET_ARGS, MultiHelpArgumentParser


def load_input_scales(path: str) -> dict:
    """Load input scales from JSON or safetensors file.

    Args:
        path: Path to JSON file or safetensors model with .input_scale tensors

    Returns:
        Dict mapping layer base names to input_scale values (float)
    """
    if path.endswith(".json"):
        with open(path) as f:
            return json.load(f)
    elif path.endswith(".safetensors"):
        scales = {}
        with safe_open(path, framework="pt") as f:
            for key in f.keys():
                if key.endswith(".input_scale"):
                    base = key.rsplit(".input_scale", 1)[0]
                    scales[base] = f.get_tensor(key).item()
        return scales
    else:
        raise ValueError(f"Unsupported input scales format: {path}. Use .json or .safetensors")


def extract_filter_flags(args) -> dict:
    """Extract model filter flags from parsed args with validation.

    Validates that every filter in MODEL_FILTERS has a corresponding
    argparse attribute. Fails fast if argparse is missing a filter,
    which indicates a bug (filter added to constants.py but not argument_parser.py).

    Args:
        args: Parsed argparse namespace

    Returns:
        Dict mapping filter names to bool values, e.g. {"radiance": True, "t5xxl": False}
    """
    flags = {}
    for name in MODEL_FILTERS.keys():
        if not hasattr(args, name):
            raise RuntimeError(f"BUG: Filter '{name}' in MODEL_FILTERS but not in argparse. Add --{name} to argument_parser.py")
        if getattr(args, name):
            flags[name] = True

    # Text model aliases: these flags imply generic_text input_scale behavior
    TEXT_MODEL_ALIASES = {"qwen35", "qwen_vlm"}
    if any(flags.get(alias) for alias in TEXT_MODEL_ALIASES):
        flags["generic_text"] = True

    return flags


from ..utils.logging import setup_logging


class _ListQuantPresetsAction(argparse.Action):
    """Print built-in per-model quantization presets and exit before -i/--input validation."""

    def __call__(self, parser, namespace, values, option_string=None):
        print(format_quant_presets_table())
        parser.exit(0)


class _ExportQuantPresetAction(argparse.Action):
    """Export a built-in quantization preset to JSON and exit before -i/--input validation."""

    def __call__(self, parser, namespace, values, option_string=None):
        preset_name = values[0]
        out_path = values[1] if len(values) > 1 else f"{preset_name.strip().lower()}_layer_config.json"
        try:
            written = export_quant_preset(preset_name, out_path)
        except ValueError as exc:
            parser.error(str(exc))
            return
        print(f"Exported quantization preset '{preset_name}' to {written}")
        parser.exit(0)


class _ListQuantStrategiesAction(argparse.Action):
    """Print header-driven consumer-GPU quantization strategies and exit before -i/--input validation."""

    def __call__(self, parser, namespace, values, option_string=None):
        print(format_quant_strategies_table())
        parser.exit(0)


class _ExportQuantStrategyAction(argparse.Action):
    """Resolve and export a header-driven quantization strategy to JSON and exit before -i/--input validation."""

    def __call__(self, parser, namespace, values, option_string=None):
        if len(values) not in (2, 3):
            parser.error("--export-quant-strategy requires 2 or 3 arguments: STRATEGY INPUT_SAFETENSORS [OUTPUT_JSON]")
            return
        strategy_name = values[0]
        input_path = values[1]
        out_path = (
            values[2]
            if len(values) == 3 else f"{os.path.splitext(input_path)[0]}_{strategy_name.strip().lower()}_layer_config.json"
        )
        try:
            written = export_quant_strategy(input_path, strategy_name, out_path)
        except (ValueError, RuntimeError, OSError) as exc:
            parser.error(str(exc))
            return
        print(f"Exported quantization strategy '{strategy_name}' for '{input_path}' to {written}")
        parser.exit(0)


def get_parser() -> MultiHelpArgumentParser:
    """Create and return the argument parser."""
    parser = MultiHelpArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=
        "Convert safetensors weights to quantized formats (FP8, INT8, INT4, W6A8, W5A8, W4A8, W3A8, NVFP4, MXFP8).\n\n"
        "Default behavior: FP8 quantization with per-tensor scaling.\n"
        "For INT8, INT4, W6A8, W5A8, W4A8, W3A8, and other experimental options, see --help-experimental.\n"
        "For model-specific layer exclusions, see --help-filters.\n"
        "For built-in per-model quantization presets and JSON layer configs, see --help-presets.\n"
        "For advanced LR tuning, early stopping, chunking, and OOM recovery, see --help-advanced.\n"
        "For conversion and utility modes, see --help-modes.",
        experimental_args=EXPERIMENTAL_ARGS,
        filter_args=FILTER_ARGS,
        preset_args=PRESET_ARGS,
        advanced_args=ADVANCED_ARGS,
        learned_rounding_args=LEARNED_ROUNDING_ARGS,
        modes_args=MODES_ARGS,
        lora_args=LORA_ARGS,
    )

    parser.add_argument("-i", "--input", type=str, required=True, help="Input safetensors file path.")
    parser.add_argument("-o", "--output", type=str, help="Output safetensors file path. Auto-generated if not provided.")
    parser.add_argument(
        "--comfy_quant", "--comfy-quant", action="store_true", dest="comfy_quant", help="Use Comfy quantization method."
    )
    parser.add_argument("--int8", action="store_true", help="Use INT8 block-wise quantization instead of FP8.")
    parser.add_argument(
        "--int4", action="store_true",
        help="Use INT4 ConvRot W4A4 (4-bit weight, 4-bit activation) quantization with group-wise Hadamard rotation."
    )
    parser.add_argument(
        "--w3a8", action="store_true",
        help="Use W3A8 (3-bit uniform ConvRot weight, INT8 activation) quantization (ComfyUI w3a8_int8 format)."
    )
    parser.add_argument(
        "--w4a8", action="store_true",
        help="Use W4A8 (4-bit asymmetric codebook ConvRot weight, INT8 activation) quantization (ComfyUI asym_w4a8_int8 format)."
    )
    parser.add_argument(
        "--w5a8", action="store_true",
        help="Use W5A8 (5-bit uniform ConvRot weight, INT8 activation) quantization (ComfyUI w5a8_int8 format)."
    )
    parser.add_argument(
        "--w6a8", action="store_true",
        help="Use W6A8 (6-bit uniform ConvRot weight, INT8 activation) quantization (ComfyUI w6a8_int8 format)."
    )
    parser.add_argument(
        "--convrot", action="store_true",
        help="Enable group-wise Hadamard rotation (ConvRot) for INT8 row-wise quantization to improve quality."
    )
    parser.add_argument(
        "--convrot-group-size", "--convrot_group_size", type=int, default=256, dest="convrot_group_size",
        help="Group size for ConvRot (must be power of 4: 4, 16, 64, 256, 1024). Default: 256"
    )
    parser.add_argument(
        "--dynamic-convrot", "--dynamic_convrot", action="store_true", dest="dynamic_convrot", help=
        "Enable dynamic group-wise Hadamard rotation (ConvRot) for INT8 row-wise scaling (minimum 256 group size) based on each layer's max compatible group size."
    )
    parser.add_argument(
        "--nvfp4", action="store_true",
        help="Use NVFP4 (FP4 E2M1) block quantization. Requires Blackwell GPU (SM >= 10.0/12.0) for inference."
    )
    parser.add_argument(
        "--mxfp8", action="store_true",
        help="Use MXFP8 (Microscaling FP8) block quantization. Requires Blackwell GPU (SM >= 10.0) for inference."
    )
    parser.add_argument(
        "--make-hybrid-mxfp8", "--make_hybrid_mxfp8", action="store_true", dest="make_hybrid_mxfp8",
        help="Convert an existing MXFP8 model to Hybrid MXFP8 (adds tensorwise fallback for Ada GPUs)."
    )
    parser.add_argument(
        "--tensor-scales", "--tensor_scales", type=str, default=None, dest="tensor_scales_path",
        help="Path to tensorwise FP8 model to steal scales from (for --make-hybrid-mxfp8)."
    )
    parser.add_argument(
        "--fallback", type=str, default=None, choices=["fp8", "int8", "mxfp8", "nvfp4", "int4", "w6a8", "w5a8", "w4a8", "w3a8"],
        help="Fallback quantization type for excluded layers (instead of keeping original precision)."
    )
    parser.add_argument(
        "--custom-layers", "--custom_layers", type=str, default=None, dest="custom_layers",
        help="Regex pattern for layers to quantize with custom type. Takes priority over exclusions."
    )
    parser.add_argument(
        "--exclude-layers", "--exclude_layers", type=str, default=None, dest="exclude_layers",
        help="Regex pattern for layers to exclude from quantization (keep original precision or use fallback)."
    )
    parser.add_argument(
        "--output-dtype", "--output_dtype", type=str, default="bfloat16", dest="output_dtype", choices=["bfloat16", "float16"],
        help="Compute dtype recorded for quantized layers and output dtype for unquantized 2D weights."
    )
    parser.add_argument(
        "--preserve-layers", "--preserve_layers", type=str, default=None, dest="preserve_layers",
        help="Regex for unquantized 2D weight keys that must retain their source dtype."
    )
    parser.add_argument(
        "--custom-type", "--custom_type", type=str, default=None, dest="custom_type",
        choices=["fp8", "int8", "mxfp8", "nvfp4", "int4", "w6a8", "w5a8", "w4a8",
                 "w3a8"], help="Quantization type for custom layer matches."
    )
    # Custom-type parameter overrides
    parser.add_argument(
        "--custom-block-size", "--custom_block_size", type=int, default=None, dest="custom_block_size",
        help="Block size for custom-type layers (default: inherit --block_size)"
    )
    parser.add_argument(
        "--custom-scaling-mode", "--custom_scaling_mode", type=str, default=None, dest="custom_scaling_mode",
        choices=["tensor", "row", "block", "block3d", "block2d"], help=
        "FP8 scaling mode for custom-type layers (default: inherit --scaling_mode). 'block2d' is deprecated alias for 'block'."
    )
    parser.add_argument(
        "--custom-simple", "--custom_simple", action="store_true", dest="custom_simple",
        help="Use simple quantization for custom-type layers"
    )
    parser.add_argument(
        "--custom-heur", "--custom_heur", action="store_true", dest="custom_heur",
        help="Apply performance heuristics to custom-type layers"
    )
    parser.add_argument(
        "--custom-full-precision-mm", "--custom-fpmm", action="store_true", dest="custom_full_precision_mm",
        help="Enable full_precision_matrix_mult=True in .comfy_quant metadata specifically for custom layers."
    )
    parser.add_argument(
        "--custom-convrot", action="store_true", dest="custom_convrot",
        help="Enable group-wise Hadamard rotation (ConvRot) specifically for custom layers."
    )
    parser.add_argument(
        "--custom-convrot-group-size", type=int, default=256, dest="custom_convrot_group_size",
        help="Group size for custom layer ConvRot (must be power of 4). Default: 256"
    )
    # Fallback-type parameter overrides
    parser.add_argument(
        "--fallback-block-size", "--fallback_block_size", type=int, default=None, dest="fallback_block_size",
        help="Block size for fallback-type layers (default: inherit --block_size)"
    )
    parser.add_argument(
        "--fallback-simple", "--fallback_simple", action="store_true", dest="fallback_simple",
        help="Use simple quantization for fallback-type layers"
    )
    parser.add_argument("--simple", action="store_true", help="Skip SVD optimization, use simple quantization.")
    parser.add_argument(
        "--full_precision_matrix_mult", "--full-precision-matrix-mult", "-fpmm", action="store_true",
        dest="full_precision_matrix_mult", help="Add full_precision_matrix_mult=True to .comfy_quant metadata."
    )
    parser.add_argument(
        "--heur", action="store_true", help="Skip layers with poor quantization characteristics (aspect ratio, size)."
    )
    parser.add_argument(
        "--device", type=str, default=None, help=
        "Device to use for quantization (e.g., 'cpu', 'cuda'). Overrides auto-detection. Recommended with --simple for FP8/INT8."
    )
    parser.add_argument(
        "--input_scale", "--input-scale", action="store_true", dest="input_scale", help=
        "Include input_scale tensor (fp32, 1.0) for quantized layers. Works with oconvert-fp8-scaled and --convert-int8-scaled. Always enabled for T5XXL."
    )
    parser.add_argument(
        "--verbose", type=str, default="NORMAL", choices=["DEBUG", "VERBOSE", "NORMAL", "MINIMAL"],
        help="Set verbosity: NORMAL (default), VERBOSE (increased), MINIMAL (reduced), DEBUG (all)."
    )
    # Model filter flags - generated from MODEL_FILTERS registry

    for filter_name, filter_cfg in MODEL_FILTERS.items():
        parser.add_argument(
            f"--{filter_name}", action="store_true", help=filter_cfg.get("help", f"Apply {filter_name} model exclusions")
        )
    parser.add_argument(
        "--full_matrix", "--full-matrix", action="store_true", dest="full_matrix",
        help="If should use torch.linalg.svd with full matices instead of the torch.svd_lowrank."
    )
    parser.add_argument(
        "--scaling_mode",
        "--scaling-mode",
        type=str,
        default="tensor",
        dest="scaling_mode",
        choices=["tensor", "row", "block", "block3d", "block2d"],
        help=
        "FP8 scaling mode: 'tensor' (1 global scale), 'row' (per-row scale), 'block' (2D tiles like INT8), 'block3d' (per-row-group 3D, legacy). 'block2d' is deprecated alias for 'block'.",
    )

    parser.add_argument(
        "--block_size", "--block-size", "--group_size", "--group-size", type=int, default=None, dest="block_size", help=
        "Block/group size for block-wise quantization. Defaults to 128 when using block scaling mode. Common values: 64, 128."
    )
    parser.add_argument(
        "--calib_samples", "--calib-samples", type=int, default=3072, dest="calib_samples",
        help="Number of random samples for bias correction."
    )
    parser.add_argument(
        "--calib_cpu", "--calib-cpu", action="store_true", dest="calib_cpu", help=
        "Store calibration data cache on CPU instead of disk (when using --low-memory). Always True if --low-memory is not used."
    )
    parser.add_argument(
        "--calib-scale", "--calib_scale", type=float, default=1.0, dest="calib_scale",
        help="Calibration sample scaling multiplier."
    )
    parser.add_argument(
        "--manual_seed", "--manual-seed", type=int, default=-1, dest="manual_seed",
        help="Set a manual seed for reproducibility. Use -1 for random."
    )
    parser.add_argument(
        "--optimizer", type=str, default="prodigy", choices=["original", "adamw", "radam", "prodigy"],
        help="Optimization algorithm."
    )
    parser.add_argument(
        "--num_iter", "--num-iter", type=int, default=4000, dest="num_iter", help="Total optimization iterations per tensor."
    )
    parser.add_argument("--lr", type=float, default=1.0, help="[AdamW/RAdam/Original] Initial learning rate.")
    parser.add_argument(
        "--use_speed", "--use-speed", action="store_true", dest="use_speed",
        help="[Prodigy] Enabled the use_speed parameter for Prodigy optimizer."
    )
    parser.add_argument(
        "--lr_schedule", "--lr-schedule", type=str, default="plateau", dest="lr_schedule",
        choices=["adaptive", "exponential", "plateau"],
        help="LR schedule for optimizer: 'adaptive' (special custom), 'exponential' (gamma decay), 'plateau' (reduce on stall)"
    )
    parser.add_argument(
        "--lr_gamma", "--lr-gamma", type=float, default=0.99, dest="lr_gamma",
        help="[exponential] Decay factor per step (default: 0.99)"
    )
    parser.add_argument(
        "--lr_patience", "--lr-patience", type=int, default=1, dest="lr_patience", help="[plateau] Steps before decay"
    )
    parser.add_argument(
        "--lr_factor", "--lr-factor", type=float, default=0.95, dest="lr_factor", help="[plateau, adaptive] LR reduction factor"
    )
    parser.add_argument("--lr_min", "--lr-min", type=float, default=1e-8, dest="lr_min", help="[plateau] Minimum LR bound")
    parser.add_argument(
        "--lr_cooldown", "--lr-cooldown", type=int, default=0, dest="lr_cooldown", help=
        "[plateau, adaptive] Steps to wait after reduction(plateau, adaptive) or improvement(adaptive) before resuming normal operation"
    )
    parser.add_argument(
        "--lr_threshold", "--lr-threshold", type=float, default=0.0, dest="lr_threshold",
        help="[plateau] Min improvement to reset patience"
    )
    parser.add_argument(
        "--lr_adaptive_mode", "--lr-adaptive-mode", type=str, default="simple-reset", dest="lr_adaptive_mode",
        choices=["simple-reset", "no-reset"], help="[adaptive] Counter reset behavior (see MANUAL.md)"
    )
    parser.add_argument(
        "--lr-threshold-mode", "--lr_threshold_mode", type=str, default="rel", choices=["rel", "abs"], dest="lr_threshold_mode",
        help="[plateau] How to interpret --lr_threshold: 'rel' (relative to best loss) or 'abs' (absolute). (default: rel)"
    )
    parser.add_argument(
        "--lr-shape-influence", "--lr_shape_influence", type=float, default=1.0, dest="lr_shape_influence", help=
        "[plateau] Scale factor based on tensor aspect ratio. 0.0=disabled, 1.0=full effect. Elongated tensors get more aggressive decay. (default: 1.0)"
    )
    # Early stopping thresholds (--help-advanced)
    parser.add_argument(
        "--early-stop-loss", "--early_stop_loss", "-esloss", type=float, default=5e-9, dest="early_stop_loss",
        help="Early stop when loss drops below this value. (default: 1e-8)"
    )
    parser.add_argument(
        "--early-stop-lr", "--early_stop_lr", "-eslr", type=float, default=1.01e-8, dest="early_stop_lr",
        help="Early stop when LR drops below this value. (default: 1e-10)"
    )
    parser.add_argument(
        "--early-stop-stall", "--early_stop_stall", "-esstall", type=int, default=2000, dest="early_stop_stall",
        help="Early stop when worse_loss_counter exceeds this. (default: 1000)"
    )
    # NVFP4 scale optimization (--help-advanced)
    parser.add_argument(
        "--scale-refinement", "--scale_refinement", type=int, default=1, dest="scale_refinement_rounds",
        help="[NVFP4] Number of scale refinement rounds for 'iterative' mode (default: 1)"
    )
    parser.add_argument(
        "--scale-optimization", "--scale_optimization", type=str, default="fixed", dest="scale_optimization",
        choices=["fixed", "iterative", "joint", "dualround"],
        help="Scale optimization mode: 'fixed' (default), 'iterative', 'joint', 'dualround' (dual-pass AdaRound for INT8)"
    )
    parser.add_argument(
        "--top_p", "--top-p", type=float, default=0.2, dest="top_p", help="Proportion of principal components (SVD) to use."
    )
    parser.add_argument(
        "--min_k", "--min-k", type=int, default=256, dest="min_k", help="Minimum number of principal components."
    )
    parser.add_argument(
        "--max_k", "--max-k", type=int, default=1280, dest="max_k", help="Maximum number of principal components."
    )

    # LoRA extraction options (--help-lora)
    parser.add_argument(
        "--extract-lora", "--extract_lora", action="store_true", dest="extract_lora",
        help="Extract quantization error into separate LoRA adapter layers."
    )
    parser.add_argument(
        "--lora-rank", "--lora_rank", type=int, default=32, dest="lora_rank",
        help="Rank for extracted LoRA layers (default: 32)."
    )
    parser.add_argument(
        "--lora-target", "--lora_target", type=str, default=None, dest="lora_target",
        help="Regex pattern for layers to target for LoRA extraction (e.g., 'attn.qkv')."
    )
    parser.add_argument(
        "--lora-depth", "--lora_depth", type=int, default=1, dest="lora_depth",
        help="Maximum block depth for LoRA extraction. Targets only block index < depth. (default: 1)."
    )
    parser.add_argument(
        "--lora-ar-threshold", "--lora_ar_threshold", type=float, default=0.0, dest="lora_ar_threshold", help=
        "Aspect ratio threshold for LoRA extraction. Only layers with AR < threshold are targeted (targeting square layers). 0.0 for all layers (default: 0.0)."
    )
    parser.add_argument(
        "--lora-output", "--lora_output", type=str, default=None, dest="lora_output",
        help="Path to save extracted LoRA adapter (.safetensors). Auto-generated if not provided."
    )

    # FP8 scaled to comfy_quant conversion mode
    parser.add_argument(
        "--convert-fp8-scaled", "--convert_fp8_scaled", action="store_true", dest="convert_fp8_scaled",
        help="Convert fp8_scaled model to comfy_quant format (no quantization, just format conversion)"
    )
    parser.add_argument(
        "--hp-filter", "--hp_filter", type=str, default=None, dest="hp_filter",
        help="Regex pattern for high-precision layers to validate (error if they have FP8 weights)"
    )
    parser.add_argument(
        "--full-precision-mm", "--full_precision_mm", action="store_true", dest="full_precision_mm",
        help="Set full_precision_matrix_mult=True in .comfy_quant metadata (for --convert-fp8-scaled)"
    )

    # INT8 to comfy_quant conversion mode
    parser.add_argument(
        "--convert-int8-scaled", "--convert_int8_scaled", action="store_true", dest="convert_int8_scaled",
        help="Convert legacy INT8 model (.scale_weight) to comfy_quant format (.weight_scale + metadata)"
    )

    # Legacy input scale addition mode
    parser.add_argument(
        "--legacy_input_add", "--legacy-input-add", action="store_true", dest="legacy_input_add",
        help="Add .scale_input tensors to legacy fp8_scaled models (keeps legacy format, adds missing input scales)"
    )

    # Legacy FP8 cleanup mode
    parser.add_argument(
        "--cleanup-fp8-scaled", "--cleanup_fp8_scaled", action="store_true", dest="cleanup_fp8_scaled",
        help="Clean up legacy fp8_scaled model: remove orphaned scales, set scaled_fp8 marker, normalize scales"
    )
    parser.add_argument(
        "--scaled-fp8-marker", "--scaled_fp8_marker", type=int, default=0, choices=[0, 2], dest="scaled_fp8_marker",
        help="Size for scaled_fp8 marker tensor: 0=empty((0)), 2=empty((2)). (default: 0)"
    )

    # Activation scale calibration mode
    parser.add_argument(
        "--actcal", action="store_true", dest="actcal",
        help="Calibrate input_scale values using simulated PTQ. Patches existing FP8 model with computed scales."
    )
    parser.add_argument(
        "--actcal-samples", "--actcal_samples", type=int, default=64, dest="actcal_samples",
        help="Number of calibration samples for --actcal (default: 64)"
    )
    parser.add_argument(
        "--actcal-percentile", "--actcal_percentile", type=float, default=99.9, dest="actcal_percentile",
        help="Percentile for absmax in calibration (default: 99.9, use 100 for true max)"
    )
    parser.add_argument(
        "--actcal-lora", "--actcal_lora", dest="actcal_lora",
        help="LoRA file for informed calibration (uses LoRA_A as input directions)"
    )
    parser.add_argument(
        "--actcal-seed", "--actcal_seed", type=int, default=42, dest="actcal_seed",
        help="Random seed for calibration (default: 42). Use for reproducible results."
    )
    parser.add_argument(
        "--actcal-device", "--actcal_device", type=str, default=None, dest="actcal_device",
        help="Device for calibration: 'cpu', 'cuda', 'cuda:0', etc. (default: auto-detect CUDA)"
    )

    # Metadata saving option
    parser.add_argument(
        "--save-quant-metadata", "--save_quant_metadata", action="store_true", dest="save_quant_metadata",
        help="Save quantization metadata in safetensors header (under _quantization_metadata key)"
    )

    # Scale normalization toggle (for testing)
    parser.add_argument(
        "--no-normalize-scales", "--no_normalize_scales", action="store_true", dest="no_normalize_scales",
        help="Disable normalization of 1-element scale arrays to scalars (for testing/compatibility)"
    )

    # NVFP4 input scales (from calibration or another NVFP4 model)
    parser.add_argument(
        "--input-scales", "--input_scales", type=str, default=None, dest="input_scales_path", help=
        "Path to input scales file (.json or .safetensors). JSON format: {'layer.name': 0.015, ...}. Safetensors: extracts .input_scale tensors from an existing NVFP4 model."
    )

    # ComfyQuant layer config editing mode
    parser.add_argument(
        "--edit-quant", "--edit_quant", action="store_true", dest="edit_quant",
        help="Edit .comfy_quant tensors and _quantization_metadata header (add/remove keys)"
    )
    parser.add_argument(
        "--remove-keys", "--remove_keys", type=str, default=None, dest="remove_keys",
        help="Comma-separated keys to remove (e.g., 'full_precision_matrix_mult,group_size')"
    )
    parser.add_argument(
        "--add-keys", "--add_keys", type=str, default=None, dest="add_keys",
        help="Python-like key:value pairs to add or update (e.g., \"'full_precision_matrix_mult': true, 'group_size': 64\")"
    )
    parser.add_argument(
        "--quant-filter", "--quant_filter", type=str, default=None, dest="quant_filter",
        help="Regex pattern to filter which layers to edit (default: all layers)"
    )

    # Per-layer quantization config (JSON file)
    parser.add_argument(
        "--layer-config",
        "--layer_config",
        type=str,
        default=None,
        dest="layer_config",
        help="""Path to JSON file with per-layer quantization settings (regex patterns).
Example config:
{
  "_default": {"format": "float8_e4m3fn"},
  "attn": {"format": "float8_e4m3fn", "full_precision_matrix_mult": true},
  "\\\\.0\\\\.img_mod": {"skip": true}
}
By default, patterns use re.search (substring match). Use --fullmatch for full string matching.
In JSON, backslashes must be doubled (\\\\. for literal dot). See DEVELOPMENT.md for details.""",
    )
    parser.add_argument(
        "--fullmatch", action="store_true", dest="layer_config_fullmatch", help=
        "Use re.fullmatch instead of re.search for --layer-config patterns. With fullmatch, patterns must match the entire layer name (use .* for wildcards)."
    )
    parser.add_argument(
        "--quant-preset",
        "--quant_preset",
        type=str,
        default=None,
        choices=sorted(MODEL_QUANT_PRESETS.keys()),
        dest="quant_preset",
        help=
        "Apply a verified built-in per-model, per-format quantization preset (dedicated path; does not alter existing model filter flags). See --list-quant-presets.",
    )
    parser.add_argument(
        "--list-quant-presets",
        "--list_quant_presets",
        nargs=0,
        action=_ListQuantPresetsAction,
        dest="list_quant_presets",
        help="List all built-in --quant-preset configurations and exit.",
    )
    parser.add_argument(
        "--export-quant-preset",
        "--export_quant_preset",
        nargs="+",
        metavar=("PRESET", "OUTPUT_JSON"),
        action=_ExportQuantPresetAction,
        dest="export_quant_preset",
        help="Export a built-in --quant-preset configuration to an editable --layer-config JSON file and exit.",
    )
    parser.add_argument(
        "--quant-strategy",
        "--quant_strategy",
        type=str,
        default=None,
        choices=sorted(QUANT_STRATEGIES.keys()),
        dest="quant_strategy",
        help=
        "Apply a header-driven consumer-GPU quantization strategy (resolves per-layer format from model safetensors header without altering legacy filter flags). See --list-quant-strategies.",
    )
    parser.add_argument(
        "--list-quant-strategies",
        "--list_quant_strategies",
        nargs=0,
        action=_ListQuantStrategiesAction,
        dest="list_quant_strategies",
        help="List all built-in --quant-strategy consumer-GPU profiles and exit.",
    )
    parser.add_argument(
        "--export-quant-strategy",
        "--export_quant_strategy",
        nargs="+",
        metavar=("STRATEGY INPUT_SAFETENSORS", "OUTPUT_JSON"),
        action=_ExportQuantStrategyAction,
        dest="export_quant_strategy",
        help=
        "Resolve a --quant-strategy against INPUT_SAFETENSORS and export an editable --layer-config JSON file (STRATEGY INPUT_SAFETENSORS [OUTPUT_JSON]) and exit.",
    )

    # Dry run / template generation
    parser.add_argument(
        "--dry-run", "--dry_run", type=str, nargs="?", const="analyze", default=None, dest="dry_run",
        choices=["analyze", "create-template"],
        help="Dry run mode: 'analyze' shows what would be processed, 'create-template' generates config template"
    )

    # Verbose output for pinned memory transfers
    parser.add_argument(
        "--verbose-pinned", "--verbose_pinned", action="store_true", dest="verbose_pinned",
        help="Print per-tensor pinned memory transfer details"
    )

    # Memory-efficient loading mode
    parser.add_argument(
        "--low-memory", "--low_memory", "-lm", action="store_true", dest="low_memory",
        help="Use streaming tensor loading to reduce RAM usage (recommended for models >50%% of available RAM)"
    )

    # Row-chunked streaming & memory control (advanced)
    parser.add_argument(
        "--chunk-budget",
        "--chunk_budget",
        type=int,
        default=None,
        dest="chunk_budget",
        help=(
            "Max weights (rows * cols) processed per chunk to lower peak VRAM on large 2D layers; "
            f"smaller uses less VRAM, 0 processes the whole layer at once (default: {DEFAULT_CHUNK_ELEM_BUDGET})."
        ),
    )
    parser.add_argument(
        "--row-chunk-size",
        "--row_chunk_size",
        type=int,
        default=None,
        dest="row_chunk_size",
        help=(
            "Fixed number of rows per chunk (overrides --chunk-budget; must be > 0). "
            "Lower uses less VRAM; rounded down to the format's block alignment when needed."
        ),
    )
    parser.add_argument(
        "--no-row-chunking",
        "--no_row_chunking",
        action="store_true",
        dest="no_row_chunking",
        help=(
            "Turn off row chunking and process each full weight matrix at once. "
            "Fastest when VRAM is plentiful; cannot be combined with --chunk-budget > 0 or --row-chunk-size."
        ),
    )
    parser.add_argument(
        "--no-chunk-empty-cache",
        "--no_chunk_empty_cache",
        action="store_true",
        dest="no_chunk_empty_cache",
        help=(
            "Skip clearing the CUDA cache between row chunks. "
            "Usually faster, but may raise peak VRAM on tight GPUs; OOM recovery still clears the cache."
        ),
    )

    # OOM recovery options for LearnedRoundingConverter FP8/INT8 paths (advanced)
    parser.add_argument(
        "--oom-cpu-fallback",
        "--oom_cpu_fallback",
        action="store_true",
        dest="oom_cpu_fallback",
        help=(
            "If CUDA runs out of memory even after retries, retry that layer on --oom-fallback-device "
            "instead of aborting (FP8/INT8 learned-rounding paths only; off by default)."
        ),
    )
    parser.add_argument(
        "--oom-fallback-device",
        "--oom_fallback_device",
        type=str,
        default="cpu",
        dest="oom_fallback_device",
        help=(
            "Device to move a layer to when --oom-cpu-fallback triggers (e.g. cpu); "
            "non-default values require --oom-cpu-fallback."
        ),
    )
    parser.add_argument(
        "--oom-fallback-simple",
        "--oom_fallback_simple",
        action="store_true",
        dest="oom_fallback_simple",
        help=(
            "Switch the OOM fallback retry to fast simple rounding instead of learned rounding "
            "so CPU fallback stays fast. Requires --oom-cpu-fallback."
        ),
    )
    parser.add_argument(
        "--oom-max-attempts",
        "--oom_max_attempts",
        type=int,
        default=10,
        dest="oom_max_attempts",
        help=(
            "Number of OOM retry attempts (shrinking SVD/calibration params each try) before failing "
            "or falling back in FP8/INT8 learned-rounding paths (must be >= 1)."
        ),
    )

    return parser


def run_conversion(args, parser: Optional[argparse.ArgumentParser] = None):
    """Run the conversion process with the provided arguments."""
    if parser is None:
        parser = get_parser()

    # Apply default block_size=128 when block scaling mode is active and no explicit value given
    if args.block_size is None:
        needs_block = (args.int8 and getattr(args, "scaling_mode", "tensor")
                       != "tensor") or getattr(args, "scaling_mode", "tensor") in ("block", "block2d", "block3d")
        if needs_block:
            args.block_size = 128

    # Apply default block_size=128 for custom/fallback INT8 if not set
    if args.custom_type == "int8" and args.custom_scaling_mode != "tensor" and args.custom_block_size is None:
        args.custom_block_size = args.block_size if args.block_size else 128
    if args.fallback == "int8" and args.fallback_block_size is None:
        args.fallback_block_size = args.block_size if args.block_size else 128

    # Initialize logging framework with user's verbosity preference
    setup_logging(args.verbose)

    # Extract and validate row-chunking and OOM recovery flags before any early returns
    chunk_budget = getattr(args, "chunk_budget", None)
    row_chunk_size = getattr(args, "row_chunk_size", None)
    no_row_chunking = getattr(args, "no_row_chunking", False)
    no_chunk_empty_cache = getattr(args, "no_chunk_empty_cache", False)
    oom_cpu_fallback = getattr(args, "oom_cpu_fallback", False)
    oom_fallback_device = getattr(args, "oom_fallback_device", "cpu")
    oom_fallback_simple = getattr(args, "oom_fallback_simple", False)
    oom_max_attempts = getattr(args, "oom_max_attempts", 10)

    if chunk_budget is not None and chunk_budget < 0:
        parser.error("--chunk-budget must be >= 0 (0 disables row chunking).")
    if row_chunk_size is not None and row_chunk_size <= 0:
        parser.error("--row-chunk-size must be > 0 (use --no-row-chunking or --chunk-budget 0 to disable).")
    if oom_max_attempts < 1:
        parser.error("--oom-max-attempts must be >= 1.")
    if no_row_chunking and ((chunk_budget is not None and chunk_budget > 0) or row_chunk_size is not None):
        parser.error("--no-row-chunking cannot be combined with --chunk-budget > 0 or --row-chunk-size.")
    quant_preset = getattr(args, "quant_preset", None)
    quant_strategy = getattr(args, "quant_strategy", None)
    layer_config_path = getattr(args, "layer_config", None)
    active_config_sources = [
        flag for flag, active in (
            ("--layer-config", bool(layer_config_path)),
            ("--quant-preset", bool(quant_preset)),
            ("--quant-strategy", bool(quant_strategy)),
        ) if active
    ]
    if len(active_config_sources) > 1:
        parser.error(
            f"{' and '.join(active_config_sources)} cannot be combined "
            "(use --export-quant-preset or --export-quant-strategy to customize)."
        )
    if quant_preset or quant_strategy:
        args.comfy_quant = True
    has_layer_config = bool(layer_config_path or quant_preset or quant_strategy)
    if (oom_fallback_simple or oom_fallback_device != "cpu") and not oom_cpu_fallback:
        parser.error("--oom-fallback-simple and --oom-fallback-device require --oom-cpu-fallback.")
    if oom_cpu_fallback:
        try:
            torch.device(oom_fallback_device)
        except (RuntimeError, ValueError, TypeError):
            parser.error(f"Invalid --oom-fallback-device: {oom_fallback_device!r}")

    resolved_chunk_budget = (
        0 if no_row_chunking else (chunk_budget if chunk_budget is not None else DEFAULT_CHUNK_ELEM_BUDGET)
    )
    resolved_row_chunk_size = None if no_row_chunking else row_chunk_size
    resolved_chunk_empty_cache = not no_chunk_empty_cache

    # Set global scale normalization flag from CLI
    global NORMALIZE_SCALES_ENABLED
    NORMALIZE_SCALES_ENABLED = not args.no_normalize_scales

    # Set pinned memory verbosity
    set_pinned_verbose(args.verbose_pinned)

    # Handle dry-run create-template mode (separate workflow)
    if args.dry_run == "create-template":
        if not os.path.exists(args.input):
            print(f"Error: Input file not found: {args.input}")
            return

        template_path = os.path.splitext(args.input)[0] + "_layer_config_template.json"
        generate_config_template(args.input, template_path, block_size=args.block_size or 128)
        return

    # Handle fp8_scaled conversion mode first (separate workflow)
    if args.convert_fp8_scaled:
        if not args.output:
            base = os.path.splitext(args.input)[0]
            args.output = f"{base}_fp8mixed.safetensors"

        if not os.path.exists(args.input):
            print(f"Error: Input file not found: {args.input}")
            return

        if os.path.abspath(args.input) == os.path.abspath(args.output):
            print("Error: Output file cannot be same as input.")
            return

        convert_fp8_scaled_to_comfy_quant(
            args.input, args.output, hp_filter=args.hp_filter, full_precision_mm=args.full_precision_mm,
            include_input_scale=args.input_scale
        )
        return

    # Handle int8 to comfy_quant conversion mode (separate workflow)
    if args.convert_int8_scaled:
        if not args.output:
            base = os.path.splitext(args.input)[0]
            args.output = f"{base}_int8_comfy.safetensors"

        if not os.path.exists(args.input):
            print(f"Error: Input file not found: {args.input}")
            return

        if os.path.abspath(args.input) == os.path.abspath(args.output):
            print("Error: Output file cannot be same as input.")
            return

        # Use block_size from args or default to 128
        int8_block_size = args.block_size if args.block_size else 128

        convert_int8_to_comfy_quant(
            args.input, args.output, block_size=int8_block_size, include_input_scale=args.input_scale,
            save_quant_metadata=args.save_quant_metadata
        )
        return

    # Handle NVFP4 quantization mode (separate workflow OR unified if mixing formats)
    if args.nvfp4:
        # Check if we need mixed format support
        needs_mixing = args.custom_type or args.fallback or has_layer_config

        if needs_mixing:
            # Route through unified path for mixed format support
            print("NVFP4 with custom/fallback: using unified quantization path")
            if not args.output:
                base = os.path.splitext(args.input)[0]
                args.output = f"{base}_nvfp4_mixed.safetensors"
            # Fall through to convert_to_fp8_scaled with target_format="nvfp4"
            args.int8 = False  # Ensure not INT8
            # Continue to main FP8 path below with nvfp4 as target_format
        else:
            # Use dedicated NVFP4 path for simple cases
            if not args.output:
                base = os.path.splitext(args.input)[0]
                # Build filename: {simple_|learned_}nvfp4[mixed]
                prefix = "simple_" if args.simple else "learned_"
                # Check for filters or custom-layers
                filter_flags = extract_filter_flags(args)
                has_filters = any(filter_flags.values())
                has_custom = bool(args.custom_layers)
                mixed_suffix = "mixed" if (has_filters or has_custom) else ""
                args.output = f"{base}_{prefix}nvfp4{mixed_suffix}.safetensors"

            if not os.path.exists(args.input):
                print(f"Error: Input file not found: {args.input}")
                return

            if os.path.abspath(args.input) == os.path.abspath(args.output):
                print("Error: Output file cannot be same as input.")
                return

            # Compute seed early (same logic as FP8)
            seed = int(torch.randint(0, 2**32 - 1, ()).item()) if args.manual_seed == -1 else args.manual_seed
            print(f"Using seed: {seed}")

            # Extract filter flags with validation
            filter_flags = extract_filter_flags(args)

            # Load input scales if provided
            input_scales = None
            if args.input_scales_path:
                if not os.path.exists(args.input_scales_path):
                    print(f"Error: Input scales file not found: {args.input_scales_path}")
                    return
                input_scales = load_input_scales(args.input_scales_path)
                print(f"Loaded {len(input_scales)} input scales from: {args.input_scales_path}")

            # Call convert_to_nvfp4 with explicit args (no **kwargs footgun)
            convert_to_nvfp4(
                args.input,
                args.output,
                # Filter flags
                filter_flags=filter_flags,
                exclude_layers=args.exclude_layers,
                output_dtype=args.output_dtype,
                preserve_layers=args.preserve_layers,
                # Quantization options
                simple=args.simple,
                num_iter=args.num_iter,
                heur=args.heur,
                calib_samples=args.calib_samples,
                seed=seed,
                # Optimizer/LR options
                optimizer=args.optimizer,
                lr=args.lr,
                lr_schedule=args.lr_schedule,
                top_p=args.top_p,
                min_k=args.min_k,
                max_k=args.max_k,
                full_matrix=args.full_matrix,
                # LR schedule tuning
                lr_gamma=args.lr_gamma,
                lr_patience=args.lr_patience,
                lr_factor=args.lr_factor,
                lr_min=args.lr_min,
                lr_cooldown=args.lr_cooldown,
                lr_threshold=args.lr_threshold,
                lr_adaptive_mode=args.lr_adaptive_mode,
                lr_shape_influence=args.lr_shape_influence,
                lr_threshold_mode=args.lr_threshold_mode,
                # Early stopping
                early_stop_loss=args.early_stop_loss,
                early_stop_lr=args.early_stop_lr,
                early_stop_stall=args.early_stop_stall,
                # Scale optimization
                scale_refinement_rounds=args.scale_refinement_rounds,
                scale_optimization=args.scale_optimization,
                # Input scales
                input_scales=input_scales,
                # Memory mode
                low_memory=args.low_memory,
                # Prodigy specific
                use_speed=args.use_speed,
                # LoRA options
                extract_lora=args.extract_lora,
                lora_rank=args.lora_rank,
                lora_target=args.lora_target,
                lora_depth=args.lora_depth,
                lora_ar_threshold=args.lora_ar_threshold,
                lora_output=args.lora_output,
                # Row-chunked streaming
                chunk_budget=resolved_chunk_budget,
                row_chunk_size=resolved_row_chunk_size,
                chunk_empty_cache=resolved_chunk_empty_cache,
            )
            return

    # Handle Hybrid MXFP8 conversion mode (separate workflow)
    if args.make_hybrid_mxfp8:
        if not args.output:
            base = os.path.splitext(args.input)[0]
            args.output = f"{base}_hybrid.safetensors"

        if not os.path.exists(args.input):
            print(f"Error: Input file not found: {args.input}")
            return

        if os.path.abspath(args.input) == os.path.abspath(args.output):
            print("Error: Output file cannot be same as input.")
            return

        convert_to_hybrid_mxfp8(args.input, args.output, tensor_scales_path=args.tensor_scales_path)
        return

    # Handle MXFP8 quantization mode (separate workflow OR unified if mixing formats)
    if args.mxfp8:
        # Check if we need mixed format support
        needs_mixing = args.custom_type or args.fallback or has_layer_config

        if needs_mixing:
            # Route through unified path for mixed format support
            print("MXFP8 with custom/fallback: using unified quantization path")
            if not args.output:
                base = os.path.splitext(args.input)[0]
                args.output = f"{base}_mxfp8_mixed.safetensors"
            # Fall through to convert_to_fp8_scaled with target_format="mxfp8"
            args.int8 = False  # Ensure not INT8
            # Continue to main FP8 path below with mxfp8 as target_format
        else:
            # Use dedicated MXFP8 path for simple cases
            if not args.output:
                base = os.path.splitext(args.input)[0]
                # Build filename: {simple_|learned_}mxfp8[mixed]
                prefix = "simple_" if args.simple else "learned_"
                # Check for filters or custom-layers
                filter_flags = extract_filter_flags(args)
                has_filters = any(filter_flags.values())
                has_custom = bool(args.custom_layers)
                mixed_suffix = "mixed" if (has_filters or has_custom) else ""
                args.output = f"{base}_{prefix}mxfp8{mixed_suffix}.safetensors"

            if not os.path.exists(args.input):
                print(f"Error: Input file not found: {args.input}")
                return

            if os.path.abspath(args.input) == os.path.abspath(args.output):
                print("Error: Output file cannot be same as input.")
                return

            # Compute seed early (same logic as FP8/NVFP4)
            seed = int(torch.randint(0, 2**32 - 1, ()).item()) if args.manual_seed == -1 else args.manual_seed
            print(f"Using seed: {seed}")

            # Extract filter flags with validation
            filter_flags = extract_filter_flags(args)

            # Call convert_to_mxfp8 with explicit args
            convert_to_mxfp8(
                args.input,
                args.output,
                # Filter flags
                filter_flags=filter_flags,
                exclude_layers=args.exclude_layers,
                output_dtype=args.output_dtype,
                preserve_layers=args.preserve_layers,
                # Quantization options
                simple=args.simple,
                num_iter=args.num_iter,
                heur=args.heur,
                calib_samples=args.calib_samples,
                seed=seed,
                # Optimizer/LR options
                optimizer=args.optimizer,
                lr=args.lr,
                lr_schedule=args.lr_schedule,
                top_p=args.top_p,
                min_k=args.min_k,
                max_k=args.max_k,
                full_matrix=args.full_matrix,
                # LR schedule tuning
                lr_gamma=args.lr_gamma,
                lr_patience=args.lr_patience,
                lr_factor=args.lr_factor,
                lr_min=args.lr_min,
                lr_cooldown=args.lr_cooldown,
                lr_threshold=args.lr_threshold,
                lr_adaptive_mode=args.lr_adaptive_mode,
                lr_shape_influence=args.lr_shape_influence,
                lr_threshold_mode=args.lr_threshold_mode,
                # Early stopping
                early_stop_loss=args.early_stop_loss,
                early_stop_lr=args.early_stop_lr,
                early_stop_stall=args.early_stop_stall,
                # Scale optimization
                scale_refinement_rounds=args.scale_refinement_rounds,
                scale_optimization=args.scale_optimization,
                # Memory mode
                low_memory=args.low_memory,
                # Prodigy specific
                use_speed=args.use_speed,
                # LoRA options
                extract_lora=args.extract_lora,
                lora_rank=args.lora_rank,
                lora_target=args.lora_target,
                lora_depth=args.lora_depth,
                lora_ar_threshold=args.lora_ar_threshold,
                lora_output=args.lora_output,
                # Row-chunked streaming
                chunk_budget=resolved_chunk_budget,
                row_chunk_size=resolved_row_chunk_size,
                chunk_empty_cache=resolved_chunk_empty_cache,
            )
            return

    # Handle INT4 ConvRot W4A4 quantization mode
    if args.int4:
        needs_mixing = args.custom_type or args.fallback or has_layer_config
        if needs_mixing:
            print("INT4 with custom/fallback/layer_config: using unified quantization path")
            if not args.output:
                base = os.path.splitext(args.input)[0]
                args.output = f"{base}_int4_convrot_mixed.safetensors"
            args.int8 = False
        else:
            if not args.output:
                base = os.path.splitext(args.input)[0]
                prefix = "simple_" if args.simple else "learned_"
                filter_flags = extract_filter_flags(args)
                has_filters = any(filter_flags.values())
                has_custom = bool(args.custom_layers)
                mixed_suffix = "mixed" if (has_filters or has_custom) else ""
                args.output = f"{base}_{prefix}int4_convrot_w4a4{mixed_suffix}.safetensors"

            if not os.path.exists(args.input):
                print(f"Error: Input file not found: {args.input}")
                return

            if os.path.abspath(args.input) == os.path.abspath(args.output):
                print("Error: Output file cannot be same as input.")
                return

            seed = int(torch.randint(0, 2**32 - 1, ()).item()) if args.manual_seed == -1 else args.manual_seed
            print(f"Using seed: {seed}")
            filter_flags = extract_filter_flags(args)

            from ..formats.int4_conversion import convert_to_int4
            convert_to_int4(
                args.input,
                args.output,
                filter_flags=filter_flags,
                exclude_layers=args.exclude_layers,
                output_dtype=args.output_dtype,
                preserve_layers=args.preserve_layers,
                simple=args.simple,
                convrot=True,
                convrot_group_size=args.convrot_group_size,
                dynamic_convrot=args.dynamic_convrot,
                calib_scale=getattr(args, "calib_scale", 1.0),
                device=args.device,
                calib_samples=args.calib_samples,
                seed=seed,
                comfy_quant=args.comfy_quant,
                save_quant_metadata=args.save_quant_metadata,
                full_precision_matrix_mult=args.full_precision_matrix_mult,
                low_memory=args.low_memory,
                optimizer=args.optimizer,
                num_iter=args.num_iter,
                lr=args.lr,
                lr_schedule=args.lr_schedule,
                top_p=args.top_p,
                min_k=args.min_k,
                max_k=args.max_k,
                full_matrix=args.full_matrix,
                scale_optimization=args.scale_optimization,
                scale_refinement_rounds=getattr(args, "scale_refinement_rounds", 1),
                use_speed=args.use_speed,
                lr_gamma=args.lr_gamma,
                lr_patience=args.lr_patience,
                lr_factor=args.lr_factor,
                lr_min=args.lr_min,
                lr_cooldown=args.lr_cooldown,
                lr_threshold=args.lr_threshold,
                lr_adaptive_mode=getattr(args, "lr_adaptive_mode", "simple-reset"),
                lr_shape_influence=getattr(args, "lr_shape_influence", 1.0),
                lr_threshold_mode=getattr(args, "lr_threshold_mode", "rel"),
                early_stop_loss=args.early_stop_loss,
                early_stop_lr=args.early_stop_lr,
                early_stop_stall=args.early_stop_stall,
                chunk_budget=resolved_chunk_budget,
                row_chunk_size=resolved_row_chunk_size,
                chunk_empty_cache=resolved_chunk_empty_cache,
            )
            return

    # Handle W3A8 (w3a8_int8) ConvRot quantization mode
    if getattr(args, "w3a8", False):
        needs_mixing = args.custom_type or args.fallback or has_layer_config
        if needs_mixing:
            print("W3A8 with custom/fallback/layer_config: using unified quantization path")
            if not args.output:
                base = os.path.splitext(args.input)[0]
                args.output = f"{base}_w3a8_int8_mixed.safetensors"
            args.int8 = False
        else:
            if not args.output:
                base = os.path.splitext(args.input)[0]
                prefix = "simple_" if args.simple else "learned_"
                filter_flags = extract_filter_flags(args)
                has_filters = any(filter_flags.values())
                has_custom = bool(args.custom_layers)
                mixed_suffix = "mixed" if (has_filters or has_custom) else ""
                args.output = f"{base}_{prefix}w3a8_int8{mixed_suffix}.safetensors"

            if not os.path.exists(args.input):
                print(f"Error: Input file not found: {args.input}")
                return

            if os.path.abspath(args.input) == os.path.abspath(args.output):
                print("Error: Output file cannot be same as input.")
                return

            seed = int(torch.randint(0, 2**32 - 1, ()).item()) if args.manual_seed == -1 else args.manual_seed
            print(f"Using seed: {seed}")
            filter_flags = extract_filter_flags(args)

            from ..formats.w3a8_conversion import convert_to_w3a8
            convert_to_w3a8(
                args.input,
                args.output,
                filter_flags=filter_flags,
                exclude_layers=args.exclude_layers,
                output_dtype=args.output_dtype,
                preserve_layers=args.preserve_layers,
                simple=args.simple,
                convrot=True,
                group_size=args.block_size if args.block_size is not None else 16,
                convrot_group_size=args.convrot_group_size,
                dynamic_convrot=args.dynamic_convrot,
                calib_scale=getattr(args, "calib_scale", 1.0),
                device=args.device,
                calib_samples=args.calib_samples,
                calib_cpu=args.calib_cpu,
                seed=seed,
                comfy_quant=args.comfy_quant,
                save_quant_metadata=args.save_quant_metadata,
                full_precision_matrix_mult=args.full_precision_matrix_mult,
                low_memory=args.low_memory,
                optimizer=args.optimizer,
                num_iter=args.num_iter,
                lr=args.lr,
                lr_schedule=args.lr_schedule,
                top_p=args.top_p,
                min_k=args.min_k,
                max_k=args.max_k,
                full_matrix=args.full_matrix,
                scale_optimization=args.scale_optimization,
                scale_refinement_rounds=getattr(args, "scale_refinement_rounds", 1),
                use_speed=args.use_speed,
                lr_gamma=args.lr_gamma,
                lr_patience=args.lr_patience,
                lr_factor=args.lr_factor,
                lr_min=args.lr_min,
                lr_cooldown=args.lr_cooldown,
                lr_threshold=args.lr_threshold,
                lr_adaptive_mode=getattr(args, "lr_adaptive_mode", "simple-reset"),
                lr_shape_influence=getattr(args, "lr_shape_influence", 1.0),
                lr_threshold_mode=getattr(args, "lr_threshold_mode", "rel"),
                early_stop_loss=args.early_stop_loss,
                early_stop_lr=args.early_stop_lr,
                early_stop_stall=args.early_stop_stall,
                chunk_budget=resolved_chunk_budget,
                row_chunk_size=resolved_row_chunk_size,
                chunk_empty_cache=resolved_chunk_empty_cache,
            )
            return

    # Handle W4A8 (asym_w4a8_int8) ConvRot quantization mode
    if args.w4a8:
        needs_mixing = args.custom_type or args.fallback or has_layer_config
        if needs_mixing:
            print("W4A8 with custom/fallback/layer_config: using unified quantization path")
            if not args.output:
                base = os.path.splitext(args.input)[0]
                args.output = f"{base}_asym_w4a8_int8_mixed.safetensors"
            args.int8 = False
        else:
            if not args.output:
                base = os.path.splitext(args.input)[0]
                prefix = "simple_" if args.simple else "learned_"
                filter_flags = extract_filter_flags(args)
                has_filters = any(filter_flags.values())
                has_custom = bool(args.custom_layers)
                mixed_suffix = "mixed" if (has_filters or has_custom) else ""
                args.output = f"{base}_{prefix}asym_w4a8_int8{mixed_suffix}.safetensors"

            if not os.path.exists(args.input):
                print(f"Error: Input file not found: {args.input}")
                return

            if os.path.abspath(args.input) == os.path.abspath(args.output):
                print("Error: Output file cannot be same as input.")
                return

            seed = int(torch.randint(0, 2**32 - 1, ()).item()) if args.manual_seed == -1 else args.manual_seed
            print(f"Using seed: {seed}")
            filter_flags = extract_filter_flags(args)

            from ..formats.w4a8_conversion import convert_to_w4a8
            convert_to_w4a8(
                args.input,
                args.output,
                filter_flags=filter_flags,
                exclude_layers=args.exclude_layers,
                output_dtype=args.output_dtype,
                preserve_layers=args.preserve_layers,
                simple=args.simple,
                convrot=True,
                group_size=args.block_size if args.block_size is not None else 16,
                convrot_group_size=args.convrot_group_size,
                dynamic_convrot=args.dynamic_convrot,
                calib_scale=getattr(args, "calib_scale", 1.0),
                device=args.device,
                calib_samples=args.calib_samples,
                calib_cpu=args.calib_cpu,
                seed=seed,
                comfy_quant=args.comfy_quant,
                save_quant_metadata=args.save_quant_metadata,
                full_precision_matrix_mult=args.full_precision_matrix_mult,
                low_memory=args.low_memory,
                optimizer=args.optimizer,
                num_iter=args.num_iter,
                lr=args.lr,
                lr_schedule=args.lr_schedule,
                top_p=args.top_p,
                min_k=args.min_k,
                max_k=args.max_k,
                full_matrix=args.full_matrix,
                scale_optimization=args.scale_optimization,
                scale_refinement_rounds=getattr(args, "scale_refinement_rounds", 1),
                use_speed=args.use_speed,
                lr_gamma=args.lr_gamma,
                lr_patience=args.lr_patience,
                lr_factor=args.lr_factor,
                lr_min=args.lr_min,
                lr_cooldown=args.lr_cooldown,
                lr_threshold=args.lr_threshold,
                lr_adaptive_mode=getattr(args, "lr_adaptive_mode", "simple-reset"),
                lr_shape_influence=getattr(args, "lr_shape_influence", 1.0),
                lr_threshold_mode=getattr(args, "lr_threshold_mode", "rel"),
                early_stop_loss=args.early_stop_loss,
                early_stop_lr=args.early_stop_lr,
                early_stop_stall=args.early_stop_stall,
                chunk_budget=resolved_chunk_budget,
                row_chunk_size=resolved_row_chunk_size,
                chunk_empty_cache=resolved_chunk_empty_cache,
            )
            return

    # Handle W5A8 (w5a8_int8) ConvRot quantization mode
    if getattr(args, "w5a8", False):
        needs_mixing = args.custom_type or args.fallback or has_layer_config
        if needs_mixing:
            print("W5A8 with custom/fallback/layer_config: using unified quantization path")
            if not args.output:
                base = os.path.splitext(args.input)[0]
                args.output = f"{base}_w5a8_int8_mixed.safetensors"
            args.int8 = False
        else:
            if not args.output:
                base = os.path.splitext(args.input)[0]
                prefix = "simple_" if args.simple else "learned_"
                filter_flags = extract_filter_flags(args)
                has_filters = any(filter_flags.values())
                has_custom = bool(args.custom_layers)
                mixed_suffix = "mixed" if (has_filters or has_custom) else ""
                args.output = f"{base}_{prefix}w5a8_int8{mixed_suffix}.safetensors"

            if not os.path.exists(args.input):
                print(f"Error: Input file not found: {args.input}")
                return

            if os.path.abspath(args.input) == os.path.abspath(args.output):
                print("Error: Output file cannot be same as input.")
                return

            seed = int(torch.randint(0, 2**32 - 1, ()).item()) if args.manual_seed == -1 else args.manual_seed
            print(f"Using seed: {seed}")
            filter_flags = extract_filter_flags(args)

            from ..formats.w5a8_conversion import convert_to_w5a8
            convert_to_w5a8(
                args.input,
                args.output,
                filter_flags=filter_flags,
                exclude_layers=args.exclude_layers,
                output_dtype=args.output_dtype,
                preserve_layers=args.preserve_layers,
                simple=args.simple,
                convrot=True,
                group_size=args.block_size if args.block_size is not None else 16,
                convrot_group_size=args.convrot_group_size,
                dynamic_convrot=args.dynamic_convrot,
                calib_scale=getattr(args, "calib_scale", 1.0),
                device=args.device,
                calib_samples=args.calib_samples,
                calib_cpu=args.calib_cpu,
                seed=seed,
                comfy_quant=args.comfy_quant,
                save_quant_metadata=args.save_quant_metadata,
                full_precision_matrix_mult=args.full_precision_matrix_mult,
                low_memory=args.low_memory,
                optimizer=args.optimizer,
                num_iter=args.num_iter,
                lr=args.lr,
                lr_schedule=args.lr_schedule,
                top_p=args.top_p,
                min_k=args.min_k,
                max_k=args.max_k,
                full_matrix=args.full_matrix,
                scale_optimization=args.scale_optimization,
                scale_refinement_rounds=getattr(args, "scale_refinement_rounds", 1),
                use_speed=args.use_speed,
                lr_gamma=args.lr_gamma,
                lr_patience=args.lr_patience,
                lr_factor=args.lr_factor,
                lr_min=args.lr_min,
                lr_cooldown=args.lr_cooldown,
                lr_threshold=args.lr_threshold,
                lr_adaptive_mode=getattr(args, "lr_adaptive_mode", "simple-reset"),
                lr_shape_influence=getattr(args, "lr_shape_influence", 1.0),
                lr_threshold_mode=getattr(args, "lr_threshold_mode", "rel"),
                early_stop_loss=args.early_stop_loss,
                early_stop_lr=args.early_stop_lr,
                early_stop_stall=args.early_stop_stall,
                chunk_budget=resolved_chunk_budget,
                row_chunk_size=resolved_row_chunk_size,
                chunk_empty_cache=resolved_chunk_empty_cache,
            )
            return

    # Handle W6A8 (w6a8_int8) ConvRot quantization mode
    if args.w6a8:
        needs_mixing = args.custom_type or args.fallback or has_layer_config
        if needs_mixing:
            print("W6A8 with custom/fallback/layer_config: using unified quantization path")
            if not args.output:
                base = os.path.splitext(args.input)[0]
                args.output = f"{base}_w6a8_int8_mixed.safetensors"
            args.int8 = False
        else:
            if not args.output:
                base = os.path.splitext(args.input)[0]
                prefix = "simple_" if args.simple else "learned_"
                filter_flags = extract_filter_flags(args)
                has_filters = any(filter_flags.values())
                has_custom = bool(args.custom_layers)
                mixed_suffix = "mixed" if (has_filters or has_custom) else ""
                args.output = f"{base}_{prefix}w6a8_int8{mixed_suffix}.safetensors"

            if not os.path.exists(args.input):
                print(f"Error: Input file not found: {args.input}")
                return

            if os.path.abspath(args.input) == os.path.abspath(args.output):
                print("Error: Output file cannot be same as input.")
                return

            seed = int(torch.randint(0, 2**32 - 1, ()).item()) if args.manual_seed == -1 else args.manual_seed
            print(f"Using seed: {seed}")
            filter_flags = extract_filter_flags(args)

            from ..formats.w6a8_conversion import convert_to_w6a8
            convert_to_w6a8(
                args.input,
                args.output,
                filter_flags=filter_flags,
                exclude_layers=args.exclude_layers,
                output_dtype=args.output_dtype,
                preserve_layers=args.preserve_layers,
                simple=args.simple,
                convrot=True,
                group_size=args.block_size if args.block_size is not None else 16,
                convrot_group_size=args.convrot_group_size,
                dynamic_convrot=args.dynamic_convrot,
                calib_scale=getattr(args, "calib_scale", 1.0),
                device=args.device,
                calib_samples=args.calib_samples,
                calib_cpu=args.calib_cpu,
                seed=seed,
                comfy_quant=args.comfy_quant,
                save_quant_metadata=args.save_quant_metadata,
                full_precision_matrix_mult=args.full_precision_matrix_mult,
                low_memory=args.low_memory,
                optimizer=args.optimizer,
                num_iter=args.num_iter,
                lr=args.lr,
                lr_schedule=args.lr_schedule,
                top_p=args.top_p,
                min_k=args.min_k,
                max_k=args.max_k,
                full_matrix=args.full_matrix,
                scale_optimization=args.scale_optimization,
                scale_refinement_rounds=getattr(args, "scale_refinement_rounds", 1),
                use_speed=args.use_speed,
                lr_gamma=args.lr_gamma,
                lr_patience=args.lr_patience,
                lr_factor=args.lr_factor,
                lr_min=args.lr_min,
                lr_cooldown=args.lr_cooldown,
                lr_threshold=args.lr_threshold,
                lr_adaptive_mode=getattr(args, "lr_adaptive_mode", "simple-reset"),
                lr_shape_influence=getattr(args, "lr_shape_influence", 1.0),
                lr_threshold_mode=getattr(args, "lr_threshold_mode", "rel"),
                early_stop_loss=args.early_stop_loss,
                early_stop_lr=args.early_stop_lr,
                early_stop_stall=args.early_stop_stall,
                chunk_budget=resolved_chunk_budget,
                row_chunk_size=resolved_row_chunk_size,
                chunk_empty_cache=resolved_chunk_empty_cache,
            )
            return

    # Handle legacy input scale addition mode (separate workflow)
    if args.legacy_input_add:
        if not args.output:
            base = os.path.splitext(args.input)[0]
            args.output = f"{base}_with_input_scale.safetensors"

        if not os.path.exists(args.input):
            print(f"Error: Input file not found: {args.input}")
            return

        if os.path.abspath(args.input) == os.path.abspath(args.output):
            print("Error: Output file cannot be same as input.")
            return

        add_legacy_input_scale(args.input, args.output)
        return

    # Handle legacy FP8 cleanup mode (separate workflow)
    if args.cleanup_fp8_scaled:
        if not args.output:
            base = os.path.splitext(args.input)[0]
            args.output = f"{base}_cleaned.safetensors"

        if not os.path.exists(args.input):
            print(f"Error: Input file not found: {args.input}")
            return

        if os.path.abspath(args.input) == os.path.abspath(args.output):
            print("Error: Output file cannot be same as input.")
            return

        cleanup_fp8_scaled(args.input, args.output, marker_size=args.scaled_fp8_marker, add_scale_input=args.input_scale)
        return

    # Handle activation scale calibration mode (separate workflow)
    if args.actcal:
        try:
            from .calibrate_activation_scales import calibrate_model, load_lora_tensors, patch_model_with_scales
        except ImportError:
            from calibrate_activation_scales import calibrate_model, load_lora_tensors, patch_model_with_scales

        if not args.output:
            base = os.path.splitext(args.input)[0]
            args.output = f"{base}_calibrated.safetensors"

        if not os.path.exists(args.input):
            print(f"Error: Input file not found: {args.input}")
            return

        if os.path.abspath(args.input) == os.path.abspath(args.output):
            print("Error: Output file cannot be same as input.")
            return

        print(f"Loading model: {args.input}")
        tensors = load_file(args.input)
        print(f"  Total tensors: {len(tensors)}")

        # Load LoRA if specified
        lora_tensors = None
        if args.actcal_lora:
            if not os.path.exists(args.actcal_lora):
                print(f"Error: LoRA file not found: {args.actcal_lora}")
                return
            print(f"\nLoading LoRA: {args.actcal_lora}")
            lora_tensors = load_lora_tensors(args.actcal_lora)
            print(f"  LoRA layers found: {len(lora_tensors)}")

        mode = "LoRA-informed" if lora_tensors else "random"
        print(f"\nCalibrating input_scale using {mode} PTQ ({args.actcal_samples} samples)...")
        scales = calibrate_model(
            tensors, calib_samples=args.actcal_samples, seed=args.actcal_seed, percentile=args.actcal_percentile, verbose=True,
            lora_tensors=lora_tensors, device=args.actcal_device
        )
        print(f"\nCalibrated {len(scales)} layers")

        print("\nPatching model with calibrated scales...")
        patched = patch_model_with_scales(tensors, scales)

        print(f"Saving to: {args.output}")
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        save_file(patched, args.output)
        print("Done!")
        return

    # Handle comfy_quant editing mode (separate workflow)
    if args.edit_quant:
        if not args.output:
            base = os.path.splitext(args.input)[0]
            args.output = f"{base}_edited.safetensors"

        if not os.path.exists(args.input):
            print(f"Error: Input file not found: {args.input}")
            return

        if os.path.abspath(args.input) == os.path.abspath(args.output):
            print("Error: Output file cannot be same as input.")
            return

        if not args.remove_keys and not args.add_keys and not args.save_quant_metadata:
            print("Error: --edit-quant requires at least one of --remove-keys, --add-keys, or --save-quant-metadata")
            return

        # Parse remove_keys from comma-separated string
        remove_keys_list = None
        if args.remove_keys:
            remove_keys_list = [k.strip() for k in args.remove_keys.split(",") if k.strip()]

        edit_comfy_quant(
            args.input, args.output, remove_keys=remove_keys_list, add_keys_str=args.add_keys, layer_filter=args.quant_filter,
            save_quant_metadata=args.save_quant_metadata
        )
        return

    # Determine which formats require block_size
    primary_needs_block_size = args.int8 and args.scaling_mode != "tensor"
    custom_needs_block_size = args.custom_type == "int8" and args.custom_scaling_mode != "tensor"
    fallback_needs_block_size = args.fallback == "int8"

    # Validate block_size for primary format
    if primary_needs_block_size and args.block_size is None:
        print("Error: --block_size is required when using INT8 quantization.")
        print("       Example: --block_size 128")
        sys.exit(1)

    # Validate custom-block-size for custom format
    if args.custom_type and custom_needs_block_size and args.custom_block_size is None:
        print(f"Error: --custom-block-size is required when using --custom-type {args.custom_type}.")
        print("       Example: --custom-block-size 128")
        sys.exit(1)

    # Validate fallback-block-size for fallback format
    if args.fallback and fallback_needs_block_size and args.fallback_block_size is None:
        print(f"Error: --fallback-block-size is required when using --fallback {args.fallback}.")
        print("       Example: --fallback-block-size 128")
        sys.exit(1)

    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        return

    # Auto-enable comfy_quant if custom-type is used (required for mixed precision)
    if args.custom_type and not args.comfy_quant:
        print("Note: --comfy_quant auto-enabled (required for --custom-type mixed precision)")
        args.comfy_quant = True

    # Only check FP8 support if not using INT8/INT4/W6A8/W5A8/W4A8/W3A8
    if (
        not args.int8 and not args.int4 and not args.w6a8 and not getattr(args, "w5a8", False) and not args.w4a8
        and not getattr(args, "w3a8", False)
    ):
        try:
            _ = torch.zeros(1, dtype=TARGET_FP8_DTYPE, device="cuda" if torch.cuda.is_available() else "cpu")
        except (RuntimeError, TypeError):
            print("Error: This hardware/PyTorch version does not support the target FP8 dtype.")
            return

    if not args.output:
        base = os.path.splitext(args.input)[0]
        # Build filename: {simple_|learned_}{format}[mixed]_{scaling}
        # TODO: SVD stats (k, top_p, lr) should be saved to _convert_to_quant_stats metadata entry
        prefix = "simple_" if args.simple else "learned_"
        if args.int8:
            format_str = "int8"
            if args.scaling_mode == "tensor":
                scaling_str = "_tensorwise"
            elif args.scaling_mode == "row":
                scaling_str = "_rowwise"
            else:
                scaling_str = f"_bs{args.block_size}"
        else:
            format_str = "fp8"
            scaling_str = f"_{args.scaling_mode}"
        # Check for filters or custom-layers (metadata tracks specifics)
        filter_flags = extract_filter_flags(args)
        has_filters = any(filter_flags.values())
        has_custom = bool(args.custom_layers)
        mixed_suffix = "mixed" if (has_filters or has_custom) else ""
        if quant_preset:
            output_file = f"{base}_{quant_preset}.safetensors"
        elif quant_strategy:
            output_file = f"{base}_{quant_strategy}.safetensors"
        else:
            output_file = f"{base}_{prefix}{format_str}{mixed_suffix}{scaling_str}.safetensors"
    else:
        output_file = args.output

    # Extract filter flags (needed for convert_to_fp8_scaled call)
    # This is done after output filename logic to avoid duplicate call when auto-generating filename
    if args.output:
        filter_flags = extract_filter_flags(args)

    if os.path.abspath(args.input) == os.path.abspath(output_file):
        print("Error: Output file cannot be same as input.")
        return

    seed = int(torch.randint(0, 2**32 - 1, ()).item()) if args.manual_seed == -1 else args.manual_seed
    print(f"Using seed: {seed}")

    # Load layer config if specified
    layer_config_data = None
    if getattr(args, "layer_config", None):
        layer_config_data = load_layer_config(args.layer_config)
    elif quant_preset:
        layer_config_data = load_quant_preset(quant_preset)
    elif quant_strategy:
        layer_config_data = load_quant_strategy(args.input, quant_strategy)

    # Call convert_to_fp8_scaled with explicit args (no **kwargs footgun)
    # Determine primary_format for NVFP4/MXFP8 mixed mode (when they fall through here)
    primary_format = None
    if args.int4:
        primary_format = "int4"
    elif getattr(args, "w3a8", False):
        primary_format = "w3a8"
    elif args.w4a8:
        primary_format = "w4a8"
    elif getattr(args, "w5a8", False):
        primary_format = "w5a8"
    elif args.w6a8:
        primary_format = "w6a8"
    elif args.nvfp4 and (args.custom_type or args.fallback or has_layer_config):
        primary_format = "nvfp4"
    elif args.mxfp8 and (args.custom_type or args.fallback or has_layer_config):
        primary_format = "mxfp8"

    convert_to_fp8_scaled(
        args.input,
        output_file,
        args.comfy_quant,
        # Filter flags
        filter_flags=filter_flags,
        # Calibration
        calib_samples=args.calib_samples,
        calib_cpu=args.calib_cpu,
        calib_scale=getattr(args, "calib_scale", 1.0),
        seed=seed,
        # Format options
        int8=args.int8,
        primary_format=primary_format,
        fallback=args.fallback,
        # Custom layer options
        custom_layers=args.custom_layers,
        exclude_layers=args.exclude_layers,
        output_dtype=args.output_dtype,
        preserve_layers=args.preserve_layers,
        custom_type=args.custom_type,
        custom_block_size=args.custom_block_size,
        custom_scaling_mode=args.custom_scaling_mode,
        custom_simple=args.custom_simple,
        custom_heur=args.custom_heur,
        custom_full_precision_mm=args.custom_full_precision_mm,
        custom_convrot=args.custom_convrot,
        custom_convrot_group_size=args.custom_convrot_group_size,
        convrot=args.convrot,
        convrot_group_size=args.convrot_group_size,
        dynamic_convrot=args.dynamic_convrot,
        # Fallback options
        fallback_block_size=args.fallback_block_size,
        fallback_simple=args.fallback_simple,
        # Precision options
        full_precision_matrix_mult=args.full_precision_matrix_mult,
        skip_inefficient_layers=args.heur,
        include_input_scale=args.input_scale,
        no_learned_rounding=args.simple,
        # Layer config
        layer_config=layer_config_data,
        layer_config_fullmatch=args.layer_config_fullmatch,
        # Output options
        save_quant_metadata=args.save_quant_metadata,
        low_memory=args.low_memory,
        device=args.device,
        # Optimizer/LR options (passed to LearnedRoundingConverter)
        optimizer=args.optimizer,
        num_iter=args.num_iter,
        lr=args.lr,
        lr_schedule=args.lr_schedule,
        top_p=args.top_p,
        min_k=args.min_k,
        max_k=args.max_k,
        full_matrix=args.full_matrix,
        scaling_mode=args.scaling_mode,
        block_size=args.block_size,
        # LR schedule tuning
        lr_gamma=args.lr_gamma,
        lr_patience=args.lr_patience,
        lr_factor=args.lr_factor,
        lr_min=args.lr_min,
        lr_cooldown=args.lr_cooldown,
        lr_threshold=args.lr_threshold,
        lr_adaptive_mode=args.lr_adaptive_mode,
        lr_shape_influence=args.lr_shape_influence,
        lr_threshold_mode=args.lr_threshold_mode,
        # Early stopping
        early_stop_loss=args.early_stop_loss,
        early_stop_lr=args.early_stop_lr,
        early_stop_stall=args.early_stop_stall,
        # Scale optimization
        scale_optimization=args.scale_optimization,
        scale_refinement_rounds=getattr(args, "scale_refinement_rounds", 1),
        # Prodigy specific
        use_speed=args.use_speed,
        # LoRA options
        extract_lora=args.extract_lora,
        lora_rank=args.lora_rank,
        lora_target=args.lora_target,
        lora_depth=args.lora_depth,
        lora_ar_threshold=args.lora_ar_threshold,
        lora_output=args.lora_output,
        # Row-chunked streaming & OOM recovery
        chunk_budget=resolved_chunk_budget,
        row_chunk_size=resolved_row_chunk_size,
        chunk_empty_cache=resolved_chunk_empty_cache,
        oom_cpu_fallback=oom_cpu_fallback,
        oom_fallback_device=oom_fallback_device,
        oom_fallback_simple=oom_fallback_simple,
        oom_max_attempts=oom_max_attempts,
    )


def main():
    parser = get_parser()
    args = parser.parse_args()
    run_conversion(args, parser=parser)


if __name__ == "__main__":
    main()
