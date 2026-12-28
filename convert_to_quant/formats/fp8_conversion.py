"""
FP8 conversion functions for convert_to_quant.

Main quantization function that processes safetensors files and applies
FP8/INT8 quantization with learned rounding optimization.
"""

import gc
import json
import os
import re
import shutil
import tempfile
from typing import Any, Dict, Optional

import torch
from safetensors.torch import save_file

from ..config.layer_config import get_layer_settings
from ..constants import (
    COMPUTE_DTYPE,
    FP8_MAX,
    FP8_MIN,
    INT8_SYMMETRIC_MAX,
    NORMALIZE_SCALES_ENABLED,
    SCALE_DTYPE,
    T5XXL_REMOVE_KEY_NAMES,
    TARGET_FP8_DTYPE,
    TARGET_INT4_DTYPE,
    TARGET_INT8_DTYPE,
    TARGET_W3A8_DTYPE,
    TARGET_W4A8_DTYPE,
    TARGET_W5A8_DTYPE,
    TARGET_W6A8_DTYPE,
    W3A8_DEFAULT_CONVROT_GROUP_SIZE,
    W3A8_DEFAULT_GROUP_SIZE,
    W4A8_DEFAULT_CONVROT_GROUP_SIZE,
    W4A8_DEFAULT_GROUP_SIZE,
    W5A8_DEFAULT_CONVROT_GROUP_SIZE,
    W5A8_DEFAULT_GROUP_SIZE,
    W6A8_DEFAULT_CONVROT_GROUP_SIZE,
    W6A8_DEFAULT_GROUP_SIZE,
    key_matches_model_filters,
    resolve_model_filter_patterns,
    resolve_model_filter_regexes,
)
from ..converters.learned_mxfp8 import LearnedMXFP8Converter
from ..converters.learned_nvfp4 import LearnedNVFP4Converter
from ..converters.learned_rounding import LearnedRoundingConverter
from ..utils.comfy_quant import create_comfy_quant_tensor, extract_comfy_quant_dicts, should_skip_layer_for_performance
from ..utils.logging import error, info, log_debug, minimal, verbose, warning
from ..utils.memory_efficient_loader import MemoryEfficientSafeOpen
from ..utils.output_dtype import cast_unquantized_weights, compile_preserve_layers, resolve_output_dtype
from ..utils.tensor_utils import normalize_tensorwise_scales


def resolve_layer_config_format(fmt: str) -> str:
    """Map a --layer-config entry's "format" string to the internal
    layer_format used to select a converter (see create_converter_for_format)."""
    if fmt.startswith("float8"):
        return "fp8"
    elif fmt.startswith("int8"):
        return "int8"
    elif fmt.startswith("int4") or fmt == "convrot_w4a4":
        return "int4"
    elif fmt in ("w3a8_int8", "w3a8"):
        return "w3a8"
    elif fmt in ("asym_w4a8_int8", "w4a8"):
        return "w4a8"
    elif fmt in ("w5a8_int8", "w5a8"):
        return "w5a8"
    elif fmt in ("w6a8_int8", "w6a8"):
        return "w6a8"
    elif fmt == "nvfp4":
        return "nvfp4"
    elif fmt == "mxfp8":
        return "mxfp8"
    else:
        return "fp8"  # fallback


@log_debug
def convert_to_fp8_scaled(
    input_file: str,
    output_file: str,
    comfy_quant: bool,
    filter_flags: Dict[str, bool],
    calib_samples: int,
    seed: int,
    calib_cpu: bool = False,
    int8: bool = False,
    primary_format: Optional[str] = None,  # Override: "nvfp4", "mxfp8", or None (use int8 flag)
    fallback: Optional[str] = None,
    custom_layers: Optional[str] = None,
    exclude_layers: Optional[str] = None,
    custom_type: Optional[str] = None,
    custom_block_size: Optional[int] = None,
    custom_scaling_mode: Optional[str] = None,
    custom_simple: bool = False,
    custom_heur: bool = False,
    custom_full_precision_mm: bool = False,
    custom_convrot: bool = False,
    custom_convrot_group_size: int = 256,
    convrot: bool = False,
    convrot_group_size: int = 256,
    dynamic_convrot: bool = False,
    fallback_block_size: Optional[int] = None,
    fallback_simple: bool = False,
    full_precision_matrix_mult: bool = False,
    skip_inefficient_layers: bool = False,
    include_input_scale: bool = False,
    no_learned_rounding: bool = False,
    save_quant_metadata: bool = True,
    layer_config: Optional[Dict[str, Any]] = None,
    layer_config_fullmatch: bool = False,
    low_memory: bool = False,
    device: Optional[str] = None,
    # LoRA extraction options
    extract_lora: bool = False,
    lora_rank: int = 16,
    lora_target: Optional[str] = None,
    lora_depth: int = -1,
    lora_ar_threshold: float = 0.0,
    lora_save_path: Optional[str] = None,
    # Added for CLI compatibility
    lora_output: Optional[str] = None,
    output_dtype: str = "bfloat16",
    preserve_layers: Optional[str] = None,
    **converter_kwargs,
):
    # Ensure filter_flags is a dict
    filter_flags = filter_flags or {}

    try:
        resolved_output_dtype = resolve_output_dtype(output_dtype)
        preserve_pattern = compile_preserve_layers(preserve_layers)
    except ValueError as exc:
        error(f"ERROR: {exc}")
        return
    quantized_orig_dtype = str(resolved_output_dtype)

    # Determine target format (priority: primary_format > int8 > fp8)
    if primary_format:
        target_format = primary_format
        format_name = primary_format.upper()
    elif int8:
        target_format = "int8"
        format_name = "INT8"
    else:
        target_format = "fp8"
        format_name = "FP8"

    info(f"Processing: {input_file}\nOutput will be saved to: {output_file}")
    info("-" * 60)
    if target_format == "w3a8":
        info("Target format: W3A8 (w3a8_int8, asymmetric 3-bit codebook ConvRot + INT8 activations)")
    elif target_format == "w4a8":
        info("Target format: W4A8 (asym_w4a8_int8, asymmetric 4-bit codebook ConvRot + INT8 activations)")
    elif target_format == "w5a8":
        info("Target format: W5A8 (w5a8_int8, uniform 5-bit ConvRot + INT8 activations)")
    elif target_format == "w6a8":
        info("Target format: W6A8 (w6a8_int8, uniform 6-bit ConvRot + INT8 activations)")
    elif target_format == "int4":
        info("Target format: INT4 ConvRot W4A4 (convrot_w4a4)")
    elif int8:
        scaling_mode = converter_kwargs.get("scaling_mode", "block")
        if scaling_mode == "row":
            info("Target format: INT8 (row-wise quantization)")
        elif scaling_mode == "tensor":
            info("Target format: INT8 (tensor-wise quantization)")
        else:
            info("Target format: INT8 (block-wise quantization)")
        info(f"INT8 Range: [{-INT8_SYMMETRIC_MAX}, {INT8_SYMMETRIC_MAX}]")
    else:
        info(f"Target FP8 format: {TARGET_FP8_DTYPE}\nFP8 Range: [{FP8_MIN}, {FP8_MAX}]")
    info("-" * 60)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Enforce CUDA for kernel-dependent formats if they are the PRIMARY target
    if target_format in ("mxfp8", "nvfp4") and device == "cpu":
        warning(f"Format {target_format} requires CUDA kernels. Forcing device='cuda'.")
        device = "cuda"

    # Calibration cache configuration
    calib_cache_dir = None
    if low_memory and not calib_cpu:
        out_dir = os.path.dirname(os.path.abspath(output_file)) or "."
        os.makedirs(out_dir, exist_ok=True)
        calib_cache_dir = tempfile.mkdtemp(prefix="ctq_calib_", dir=out_dir)
        info(f"Using disk-based calibration cache: {calib_cache_dir}")
        seed_device = "cpu"
    else:
        seed_device = "cpu"  # Always use CPU for generation to avoid VRAM leak

    seed_generator = torch.Generator(device=seed_device)
    seed_generator.manual_seed(seed)

    if comfy_quant:
        info("Comfy quantization mode enabled: Using comfy_quant layer names and settings.")
        comfy_quant = True
    else:
        comfy_quant = True

    # Use unified loader (handles both standard and low-memory modes)
    try:
        loader = MemoryEfficientSafeOpen(input_file, low_memory=low_memory)
    except Exception as e:
        error(f"FATAL: Error loading '{input_file}': {e}")
        if calib_cache_dir and os.path.exists(calib_cache_dir):
            shutil.rmtree(calib_cache_dir)
        return

    all_keys = loader.keys()
    tensor_shapes = {
        k: loader.get_shape(k)
        for k in all_keys if k.endswith(".weight") or k == "adaln_t_table" or k.endswith(".adaln_t_table")
    }
    comfy_quant_dicts = (extract_comfy_quant_dicts(loader) if any(k.endswith(".comfy_quant") for k in all_keys) else None)
    resolved_filter_patterns = resolve_model_filter_patterns(
        filter_flags,
        all_keys,
        tensor_shapes=tensor_shapes,
        comfy_quant_dicts=comfy_quant_dicts,
    )
    resolved_filter_regexes = resolve_model_filter_regexes(filter_flags)

    # Read original file metadata to preserve during conversion
    original_metadata = loader.metadata()

    # Initialize metadata collection if enabled
    quant_metadata_layers = {} if save_quant_metadata else None
    quantized_weight_keys = set()

    # Add target_format and no_learned_rounding to converter kwargs
    converter_kwargs["target_format"] = target_format
    converter_kwargs["no_learned_rounding"] = no_learned_rounding
    converter_kwargs["device"] = device
    converter_kwargs["low_memory"] = low_memory

    # Add ConvRot options to converter kwargs
    converter_kwargs["convrot"] = convrot
    converter_kwargs["convrot_group_size"] = convrot_group_size
    converter_kwargs["dynamic_convrot"] = dynamic_convrot

    # Add LoRA options to converter kwargs
    converter_kwargs["extract_lora"] = extract_lora
    converter_kwargs["lora_rank"] = lora_rank
    converter_kwargs["lora_target"] = lora_target
    converter_kwargs["lora_depth"] = lora_depth
    converter_kwargs["lora_ar_threshold"] = lora_ar_threshold

    # Get format-aware block_size default (converters handle their own fixed sizes)
    # This is only used for metadata/display; converters use their __init__ defaults
    format_block_sizes = {
        "nvfp4": 16,
        "mxfp8": 32,
        "int8": 128,
        "fp8": 64,
        "int4": 64,
        "w6a8": W6A8_DEFAULT_GROUP_SIZE,
        "w5a8": W5A8_DEFAULT_GROUP_SIZE,
        "w4a8": W4A8_DEFAULT_GROUP_SIZE,
        "w3a8": W3A8_DEFAULT_GROUP_SIZE,
    }
    block_size = converter_kwargs.get("block_size") or format_block_sizes.get(target_format, 64)

    # Helper function to create converter for a specific format type
    def create_converter_for_format(
        fmt: str,
        overrides: dict = None,
        is_primary: bool = True,
        primary_int8_convrot_compat: Optional[bool] = None,
    ):
        """Create appropriate converter instance for the given format.

        Args:
            fmt: Format string (fp8, int8, mxfp8, nvfp4, int4, w6a8, w5a8, w4a8, w3a8)
            overrides: Parameter overrides for this specific converter
            is_primary: If True, inherit no_learned_rounding from global --simple.
                        If False (custom/fallback), only use override value.
        """
        kwargs = converter_kwargs.copy()
        kwargs["target_format"] = fmt
        if primary_int8_convrot_compat is None:
            primary_int8_convrot_compat = bool(is_primary and fmt == "int8")
        kwargs["primary_int8_convrot_compat"] = primary_int8_convrot_compat

        # Custom/fallback should NOT inherit global no_learned_rounding
        # They use their own --custom-simple / --fallback-simple flags
        if not is_primary:
            kwargs["no_learned_rounding"] = False  # Default to learned rounding

        if overrides:
            kwargs.update({k: v for k, v in overrides.items() if k != "primary_int8_convrot_compat"})

        if fmt == "mxfp8":
            # MXFP8 has fixed block_size=32, remove incompatible kwargs
            mxfp8_kwargs = {
                k: v
                for k, v in kwargs.items()
                if k not in ("target_format", "scaling_mode", "block_size", "primary_int8_convrot_compat")
            }
            return LearnedMXFP8Converter(**mxfp8_kwargs)
        elif fmt == "nvfp4":
            # NVFP4 has fixed block_size=16, remove incompatible kwargs
            nvfp4_kwargs = {
                k: v
                for k, v in kwargs.items()
                if k not in ("target_format", "scaling_mode", "block_size", "primary_int8_convrot_compat")
            }
            return LearnedNVFP4Converter(**nvfp4_kwargs)
        elif fmt == "int4":
            from ..converters.int4_converter import INT4Converter
            grp_size = None
            if overrides and "convrot_group_size" in overrides:
                grp_size = overrides["convrot_group_size"]
            elif kwargs.get("convrot_group_size") and kwargs.get("convrot_group_size") != 256:
                grp_size = kwargs.get("convrot_group_size")
            else:
                grp_size = 64

            int4_kwargs = {
                k: v
                for k, v in kwargs.items()
                if k not in ("target_format", "scaling_mode", "block_size", "primary_int8_convrot_compat")
            }
            int4_kwargs["convrot"] = True
            int4_kwargs["convrot_group_size"] = grp_size
            int4_kwargs["has_bias"] = True
            if overrides:
                int4_kwargs.update({k: v for k, v in overrides.items() if k != "primary_int8_convrot_compat"})
            return INT4Converter(**int4_kwargs)
        elif fmt == "w3a8":
            from ..converters.w3a8_converter import W3A8Converter
            excluded_keys = {"target_format", "scaling_mode", "primary_int8_convrot_compat"}
            if not is_primary:
                excluded_keys.add("block_size")
            w3a8_kwargs = {k: v for k, v in kwargs.items() if k not in excluded_keys}
            w3a8_kwargs["convrot"] = True
            w3a8_kwargs["dynamic_convrot"] = False
            if w3a8_kwargs.get("convrot_group_size") is None:
                w3a8_kwargs["convrot_group_size"] = W3A8_DEFAULT_CONVROT_GROUP_SIZE
            if w3a8_kwargs.get("block_size") is None and "group_size" not in w3a8_kwargs:
                w3a8_kwargs["group_size"] = W3A8_DEFAULT_GROUP_SIZE
            w3a8_kwargs["has_bias"] = True
            if overrides:
                filtered_overrides = {k: v for k, v in overrides.items() if k != "primary_int8_convrot_compat"}
                if "group_size" in filtered_overrides and "block_size" not in filtered_overrides:
                    w3a8_kwargs.pop("block_size", None)
                w3a8_kwargs.update(filtered_overrides)
            return W3A8Converter(**w3a8_kwargs)
        elif fmt == "w4a8":
            from ..converters.w4a8_converter import W4A8Converter
            excluded_keys = {"target_format", "scaling_mode", "primary_int8_convrot_compat"}
            if not is_primary:
                excluded_keys.add("block_size")
            w4a8_kwargs = {k: v for k, v in kwargs.items() if k not in excluded_keys}
            w4a8_kwargs["convrot"] = True
            w4a8_kwargs["dynamic_convrot"] = False
            if w4a8_kwargs.get("convrot_group_size") is None:
                w4a8_kwargs["convrot_group_size"] = W4A8_DEFAULT_CONVROT_GROUP_SIZE
            if w4a8_kwargs.get("block_size") is None and "group_size" not in w4a8_kwargs:
                w4a8_kwargs["group_size"] = W4A8_DEFAULT_GROUP_SIZE
            w4a8_kwargs["has_bias"] = True
            if overrides:
                filtered_overrides = {k: v for k, v in overrides.items() if k != "primary_int8_convrot_compat"}
                if "group_size" in filtered_overrides and "block_size" not in filtered_overrides:
                    w4a8_kwargs.pop("block_size", None)
                w4a8_kwargs.update(filtered_overrides)
            return W4A8Converter(**w4a8_kwargs)
        elif fmt == "w5a8":
            from ..converters.w5a8_converter import W5A8Converter
            excluded_keys = {"target_format", "scaling_mode", "primary_int8_convrot_compat"}
            if not is_primary:
                excluded_keys.add("block_size")
            w5a8_kwargs = {k: v for k, v in kwargs.items() if k not in excluded_keys}
            w5a8_kwargs["convrot"] = True
            w5a8_kwargs["dynamic_convrot"] = False
            if w5a8_kwargs.get("convrot_group_size") is None:
                w5a8_kwargs["convrot_group_size"] = W5A8_DEFAULT_CONVROT_GROUP_SIZE
            if w5a8_kwargs.get("block_size") is None and "group_size" not in w5a8_kwargs:
                w5a8_kwargs["group_size"] = W5A8_DEFAULT_GROUP_SIZE
            w5a8_kwargs["has_bias"] = True
            if overrides:
                filtered_overrides = {k: v for k, v in overrides.items() if k != "primary_int8_convrot_compat"}
                if "group_size" in filtered_overrides and "block_size" not in filtered_overrides:
                    w5a8_kwargs.pop("block_size", None)
                w5a8_kwargs.update(filtered_overrides)
            return W5A8Converter(**w5a8_kwargs)
        elif fmt == "w6a8":
            from ..converters.w6a8_converter import W6A8Converter
            excluded_keys = {"target_format", "scaling_mode", "primary_int8_convrot_compat"}
            if not is_primary:
                excluded_keys.add("block_size")
            w6a8_kwargs = {k: v for k, v in kwargs.items() if k not in excluded_keys}
            w6a8_kwargs["convrot"] = True
            w6a8_kwargs["dynamic_convrot"] = False
            if w6a8_kwargs.get("convrot_group_size") is None:
                w6a8_kwargs["convrot_group_size"] = W6A8_DEFAULT_CONVROT_GROUP_SIZE
            if w6a8_kwargs.get("block_size") is None and "group_size" not in w6a8_kwargs:
                w6a8_kwargs["group_size"] = W6A8_DEFAULT_GROUP_SIZE
            w6a8_kwargs["has_bias"] = True
            if overrides:
                filtered_overrides = {k: v for k, v in overrides.items() if k != "primary_int8_convrot_compat"}
                if "group_size" in filtered_overrides and "block_size" not in filtered_overrides:
                    w6a8_kwargs.pop("block_size", None)
                w6a8_kwargs.update(filtered_overrides)
            return W6A8Converter(**w6a8_kwargs)
        else:
            return LearnedRoundingConverter(**kwargs)

    # Helper function to get format metadata
    def get_format_info(fmt: str) -> dict:
        """Returns dtype and format name for a quantization format."""
        format_map = {
            "w3a8": {
                "dtype": TARGET_W3A8_DTYPE,
                "name": "W3A8"
            },
            "w4a8": {
                "dtype": TARGET_W4A8_DTYPE,
                "name": "W4A8"
            },
            "w5a8": {
                "dtype": TARGET_W5A8_DTYPE,
                "name": "W5A8"
            },
            "w6a8": {
                "dtype": TARGET_W6A8_DTYPE,
                "name": "W6A8"
            },
            "int4": {
                "dtype": TARGET_INT4_DTYPE,
                "name": "INT4"
            },
            "int8": {
                "dtype": TARGET_INT8_DTYPE,
                "name": "INT8"
            },
            "fp8": {
                "dtype": TARGET_FP8_DTYPE,
                "name": "FP8"
            },
            "mxfp8": {
                "dtype": torch.uint8,
                "name": "MXFP8"
            },
            "nvfp4": {
                "dtype": torch.uint8,
                "name": "NVFP4"
            }
        }
        return format_map.get(fmt, format_map["fp8"])

    # Create converters for each format type used
    converters = {"primary": create_converter_for_format(target_format)}

    # Create fallback converter with optional overrides
    if fallback:
        fallback_overrides = {}
        if fallback_block_size is not None:
            fallback_overrides["block_size"] = fallback_block_size
        if fallback_simple:
            fallback_overrides["no_learned_rounding"] = True
        converters["fallback"] = create_converter_for_format(
            fallback, fallback_overrides if fallback_overrides else None, is_primary=False
        )
        override_note = f" (block_size={fallback_block_size})" if fallback_block_size else ""
        override_note += " (simple)" if fallback_simple else ""
        info(f"Fallback quantization enabled: {fallback.upper()}{override_note} for excluded layers")

    # Create custom converter with optional overrides
    if custom_layers and custom_type:
        custom_overrides = {}
        if custom_block_size is not None:
            custom_overrides["block_size"] = custom_block_size
        if custom_scaling_mode is not None:
            custom_overrides["scaling_mode"] = custom_scaling_mode
        if custom_simple:
            custom_overrides["no_learned_rounding"] = True
        if custom_convrot:
            custom_overrides["convrot"] = True
            custom_overrides["convrot_group_size"] = custom_convrot_group_size
        converters["custom"] = create_converter_for_format(
            custom_type, custom_overrides if custom_overrides else None, is_primary=False
        )
        override_note = f" (block_size={custom_block_size})" if custom_block_size else ""
        override_note += f" (scaling_mode={custom_scaling_mode})" if custom_scaling_mode else ""
        override_note += " (simple)" if custom_simple else ""
        info(f"Custom layer quantization enabled: {custom_type.upper()}{override_note} for pattern '{custom_layers}'")

    # Compile custom_layers regex pattern
    custom_pattern = None
    if custom_layers:
        try:
            custom_pattern = re.compile(custom_layers)
        except re.error as e:
            error(f"ERROR: Invalid regex pattern '{custom_layers}': {e}")
            if calib_cache_dir and os.path.exists(calib_cache_dir):
                shutil.rmtree(calib_cache_dir)
            return

    # Compile exclude_layers regex pattern
    exclude_pattern = None
    if exclude_layers:
        try:
            exclude_pattern = re.compile(exclude_layers)
            info(f"Layer exclusion enabled: pattern '{exclude_layers}'")
        except re.error as e:
            error(f"ERROR: Invalid regex pattern '{exclude_layers}': {e}")
            if calib_cache_dir and os.path.exists(calib_cache_dir):
                shutil.rmtree(calib_cache_dir)
            return

    calibration_data_cache = {}
    # Generate calibration data for bias correction (always, even in simple mode)
    minimal("Scanning model and generating simulated calibration data...")
    for key in all_keys:
        if key.endswith(".weight"):
            shape = loader.get_shape(key)
            if len(shape) == 2:
                in_features = shape[1]
                if in_features not in calibration_data_cache:
                    verbose(f"  - Found new input dimension: {in_features}.")
                    calib_tensor = torch.randn(
                        calib_samples, in_features, dtype=COMPUTE_DTYPE, generator=seed_generator, device=seed_device
                    )

                    if calib_cache_dir:
                        # Save to disk as safetensors
                        cache_path = os.path.join(calib_cache_dir, f"calib_{in_features}.safetensors")
                        save_file({"calib_data": calib_tensor}, cache_path)
                        calibration_data_cache[in_features] = cache_path
                        del calib_tensor
                    else:
                        # Store in CPU memory
                        calibration_data_cache[in_features] = calib_tensor
    info("Simulated calibration data generated.\n")

    new_tensors: Dict[str, torch.Tensor] = {}
    lora_tensors: Dict[str, torch.Tensor] = {}
    weight_keys = sorted([key for key in all_keys if key.endswith(".weight") and loader.get_ndim(key) == 2])
    total_weights = len(weight_keys)
    skipped_count = 0
    processed_count = 0
    custom_count = 0
    dequant_w = None  # Track dequantized weights for bias correction
    fallback_count = 0

    info(f"Found {total_weights} weight tensors to potentially process.")
    info("-" * 60)

    for i, key in enumerate(weight_keys):
        exclusion_reason = ""
        use_custom = False
        use_fallback = False
        use_layer_config = False
        layer_format = target_format  # default to primary
        layer_settings = None  # Per-layer settings from config

        # Pre-compute text encoder filter for input scale handling
        text_encoder_filter = filter_flags.get("t5xxl") or filter_flags.get("mistral") or filter_flags.get(
            "visual"
        ) or filter_flags.get("generic_text")

        # T5XXL decoder tensors are always removed (not quantized, not kept)
        if filter_flags.get("t5xxl") and any(n in key for n in T5XXL_REMOVE_KEY_NAMES):
            info(f"({i + 1}/{total_weights}) Removing T5XXL decoder tensor: {key}")
            skipped_count += 1
            continue

        # Check layer_config FIRST (highest priority)
        if layer_config:
            layer_settings = get_layer_settings(key, layer_config, fullmatch=layer_config_fullmatch)
            if layer_settings:
                if layer_settings.get("skip", False):
                    info(f"({i + 1}/{total_weights}) Skipping (layer-config): {key}")
                    original_tensor = loader.get_tensor(key)
                    new_tensors[key] = original_tensor.to(device="cpu", dtype=original_tensor.dtype)
                    loader.mark_processed(key)
                    skipped_count += 1
                    continue
                use_layer_config = True
                # Map format to layer_format type
                fmt = layer_settings["format"]
                layer_format = resolve_layer_config_format(fmt)

        # Check --exclude-layers regex pattern (second priority: overrides --custom-layers and model filters)
        if not use_layer_config and exclude_pattern and exclude_pattern.search(key):
            exclusion_reason = "regex exclusion (--exclude-layers)"

        # Check for custom pattern match (third priority: overrides built-in model filters, not --exclude-layers)
        if not use_layer_config and not exclusion_reason and custom_pattern and custom_pattern.search(key):
            use_custom = True
            layer_format = custom_type

        # Check exclusion filters (only matters if not excluded, not custom matched, and not layer_config matched)
        # Uses MODEL_FILTERS registry for centralized filter definitions
        if not exclusion_reason and not use_custom and not use_layer_config:
            matched_filter = key_matches_model_filters(key, resolved_filter_patterns, resolved_filter_regexes)
            if matched_filter is not None:
                exclusion_reason = f"{matched_filter} skip"

        # Defensive guard: MiniMax-H3 folded SVD rank-8 adaln_proj must stay unquantized
        # (even if --fallback or custom overrides are active)
        if filter_flags.get("minimaxh3") and "adaln_proj" in key and "final_layer" not in key:
            shape = loader.get_shape(key)
            if len(shape) == 2 and shape[1] <= 8:
                info(f"({i + 1}/{total_weights}) Skipping MiniMax-H3 folded rank-8 layer: {key}")
                original_tensor = loader.get_tensor(key)
                new_tensors[key] = original_tensor.to(device="cpu", dtype=original_tensor.dtype)
                loader.mark_processed(key)
                skipped_count += 1
                continue

        # Handle excluded layers: use fallback if available, otherwise skip
        if exclusion_reason and not use_custom and not use_layer_config:
            if fallback:
                use_fallback = True
                layer_format = fallback
                info(f"({i + 1}/{total_weights}) Processing (fallback {fallback.upper()}): {key} (was: {exclusion_reason})")
            else:
                info(f"({i + 1}/{total_weights}) Skipping tensor: {key} (Reason: {exclusion_reason})")
                original_tensor = loader.get_tensor(key)
                new_tensors[key] = original_tensor.to(device="cpu", dtype=original_tensor.dtype)
                loader.mark_processed(key)
                skipped_count += 1
                continue

        # Log what we're doing - User requested NORMAL (DEFAULT) be detailed per-tensor
        if use_layer_config:
            fmt = layer_settings["format"]
            cfg_tags = []
            if layer_settings.get("scaling_mode") == "row":
                cfg_tags.append("row")
            if layer_settings.get("group_size") is not None:
                cfg_tags.append(f"gs={layer_settings['group_size']}")
            elif layer_settings.get("block_size") is not None:
                cfg_tags.append(f"bs={layer_settings['block_size']}")
            if layer_settings.get("convrot") or layer_settings.get("dynamic_convrot"):
                cgs = layer_settings.get("convrot_group_size") or layer_settings.get("convrot_groupsize") or 256
                cfg_tags.append(f"convrot={cgs}")
            if layer_settings.get("full_precision_matrix_mult"):
                cfg_tags.append("fpmm")
            cfg_label = f"{fmt} ({', '.join(cfg_tags)})" if cfg_tags else fmt
            info(f"({i + 1}/{total_weights}) Processing (config {cfg_label}): {key}")
            custom_count += 1  # Count layer_config as custom
        elif use_custom:
            info(f"({i + 1}/{total_weights}) Processing (custom {custom_type.upper()}): {key}")
            custom_count += 1
        elif use_fallback:
            fallback_count += 1
        else:
            info(f"({i + 1}/{total_weights}) Processing ({format_name}): {key}")

        processed_count += 1
        original_tensor = loader.get_tensor(key)

        if original_tensor.numel() == 0 or original_tensor.ndim != 2:
            info(f"  - Skipping empty or non-2D tensor: {key}")
            new_tensors[key] = original_tensor.to(device="cpu", dtype=original_tensor.dtype)
            continue

        # Check performance heuristics for inefficient layers
        # Custom layers use custom_heur flag, others use global skip_inefficient_layers
        apply_heur = custom_heur if use_custom else skip_inefficient_layers
        if apply_heur:
            should_skip, skip_perf_reason = should_skip_layer_for_performance(original_tensor, block_size)
            if should_skip:
                info(f"  - Skipping for performance: {skip_perf_reason}")
                new_tensors[key] = original_tensor.to(device="cpu", dtype=original_tensor.dtype)
                loader.mark_processed(key)
                skipped_count += 1
                continue

        # Select the appropriate converter based on layer format
        if use_layer_config:
            # Create converter dynamically from layer_config settings
            cfg_overrides = {}
            cfg_block_size = layer_settings.get("group_size")
            if cfg_block_size is None:
                cfg_block_size = layer_settings.get("block_size")
            cfg_scaling_mode = layer_settings.get("scaling_mode")
            cfg_simple = layer_settings.get("simple", False)
            cfg_convrot = layer_settings.get("convrot", False)
            cfg_dynamic_convrot = layer_settings.get("dynamic_convrot", False)
            cfg_convrot_group_size = layer_settings.get("convrot_group_size")
            if cfg_convrot_group_size is None:
                cfg_convrot_group_size = layer_settings.get("convrot_groupsize")
            cfg_convrot_max_group_size = layer_settings.get("convrot_max_group_size")
            if cfg_block_size is not None:
                cfg_overrides["block_size"] = cfg_block_size
            if cfg_scaling_mode is not None:
                cfg_overrides["scaling_mode"] = cfg_scaling_mode
            if cfg_simple:
                cfg_overrides["no_learned_rounding"] = True
            if cfg_convrot or cfg_dynamic_convrot:
                cfg_overrides["convrot"] = True
                cfg_overrides["dynamic_convrot"] = cfg_dynamic_convrot
                if cfg_convrot_group_size is not None:
                    cfg_overrides["convrot_group_size"] = cfg_convrot_group_size
            elif cfg_convrot_group_size is not None:
                cfg_overrides["convrot_group_size"] = cfg_convrot_group_size
            if cfg_convrot_max_group_size is not None:
                cfg_overrides["convrot_max_group_size"] = cfg_convrot_max_group_size
            converter = create_converter_for_format(
                layer_format,
                cfg_overrides if cfg_overrides else None,
                primary_int8_convrot_compat=False,
            )
        elif use_custom:
            converter = converters["custom"]
        elif use_fallback:
            converter = converters["fallback"]
        else:
            converter = converters["primary"]

        # Determine format type for this layer
        is_int8 = layer_format == "int8"
        is_int4 = layer_format == "int4"
        is_w6a8 = layer_format == "w6a8"
        is_w5a8 = layer_format == "w5a8"
        is_w4a8 = layer_format == "w4a8"
        is_w3a8 = layer_format == "w3a8"
        is_mxfp8 = layer_format == "mxfp8"
        is_nvfp4 = layer_format == "nvfp4"

        # W3A8 requires K % 64 == 0 and K % 256 == 0 for comfy-kitchen fused ConvRot kernel;
        # auto-fallback to INT8 rowwise + ConvRot-64 when K % 64 == 0, else skip.
        if is_w3a8:
            from ..utils.convrot import resolve_w3a8_convrot_group_size
            in_features = original_tensor.shape[1]
            w3a8_group_size = getattr(converter, "group_size", W3A8_DEFAULT_GROUP_SIZE)
            w3a8_convrot_gs = resolve_w3a8_convrot_group_size(
                in_features,
                requested_group_size=getattr(converter, "convrot_group_size", W3A8_DEFAULT_CONVROT_GROUP_SIZE),
                dynamic=False,
            )
            if in_features % 64 != 0 or in_features % w3a8_group_size != 0 or w3a8_convrot_gs is None:
                if in_features % 64 == 0:
                    if "w3a8_int8_convrot64_fallback" not in converters:
                        converters["w3a8_int8_convrot64_fallback"] = create_converter_for_format(
                            "int8",
                            {
                                "scaling_mode": "row",
                                "convrot": True,
                                "convrot_group_size": 64,
                                "dynamic_convrot": False,
                                "no_learned_rounding": getattr(converter, "no_learned_rounding", no_learned_rounding),
                            },
                            is_primary=False,
                        )
                    info(
                        f"({i + 1}/{total_weights}) Falling back to INT8 rowwise + ConvRot-64 "
                        f"(K={in_features} not compatible with W3A8): {key}"
                    )
                    converter = converters["w3a8_int8_convrot64_fallback"]
                    is_w3a8 = False
                    is_int8 = True
                else:
                    info(
                        f"({i + 1}/{total_weights}) Skipping W3A8 (incompatible shape K={in_features} for "
                        f"group_size={w3a8_group_size}, convrot_group_size={W3A8_DEFAULT_CONVROT_GROUP_SIZE}, "
                        "and not divisible by 64 for INT8 ConvRot-64): "
                        f"{key}"
                    )
                    new_tensors[key] = original_tensor.to(device="cpu")
                    loader.mark_processed(key)
                    skipped_count += 1
                    continue

        # W4A8 requires K % 256 == 0 for comfy-kitchen fused ConvRot kernel;
        # auto-fallback to INT8 rowwise + ConvRot-64 when K % 64 == 0, else skip.
        if is_w4a8:
            from ..utils.convrot import resolve_w4a8_convrot_group_size
            in_features = original_tensor.shape[1]
            w4a8_group_size = getattr(converter, "group_size", W4A8_DEFAULT_GROUP_SIZE)
            w4a8_convrot_gs = resolve_w4a8_convrot_group_size(
                in_features,
                requested_group_size=getattr(converter, "convrot_group_size", W4A8_DEFAULT_CONVROT_GROUP_SIZE),
                dynamic=False,
            )
            if in_features % w4a8_group_size != 0 or w4a8_convrot_gs is None:
                if in_features % 64 == 0:
                    if "w4a8_int8_convrot64_fallback" not in converters:
                        converters["w4a8_int8_convrot64_fallback"] = create_converter_for_format(
                            "int8",
                            {
                                "scaling_mode": "row",
                                "convrot": True,
                                "convrot_group_size": 64,
                                "dynamic_convrot": False,
                                "no_learned_rounding": getattr(converter, "no_learned_rounding", no_learned_rounding),
                            },
                            is_primary=False,
                        )
                    info(
                        f"({i + 1}/{total_weights}) Falling back to INT8 rowwise + ConvRot-64 "
                        f"(K={in_features} not divisible by 256 for W4A8): {key}"
                    )
                    converter = converters["w4a8_int8_convrot64_fallback"]
                    is_w4a8 = False
                    is_int8 = True
                else:
                    info(
                        f"({i + 1}/{total_weights}) Skipping W4A8 (incompatible shape K={in_features} for "
                        f"group_size={w4a8_group_size}, convrot_group_size={W4A8_DEFAULT_CONVROT_GROUP_SIZE}, "
                        "and not divisible by 64 for INT8 ConvRot-64): "
                        f"{key}"
                    )
                    new_tensors[key] = original_tensor.to(device="cpu")
                    loader.mark_processed(key)
                    skipped_count += 1
                    continue

        # W5A8 requires K % 64 == 0 and K % 256 == 0 for comfy-kitchen fused ConvRot kernel;
        # auto-fallback to INT8 rowwise + ConvRot-64 when K % 64 == 0, else skip.
        if is_w5a8:
            from ..utils.convrot import resolve_w5a8_convrot_group_size
            in_features = original_tensor.shape[1]
            w5a8_group_size = getattr(converter, "group_size", W5A8_DEFAULT_GROUP_SIZE)
            w5a8_convrot_gs = resolve_w5a8_convrot_group_size(
                in_features,
                requested_group_size=getattr(converter, "convrot_group_size", W5A8_DEFAULT_CONVROT_GROUP_SIZE),
                dynamic=False,
            )
            if in_features % 64 != 0 or in_features % w5a8_group_size != 0 or w5a8_convrot_gs is None:
                if in_features % 64 == 0:
                    if "w5a8_int8_convrot64_fallback" not in converters:
                        converters["w5a8_int8_convrot64_fallback"] = create_converter_for_format(
                            "int8",
                            {
                                "scaling_mode": "row",
                                "convrot": True,
                                "convrot_group_size": 64,
                                "dynamic_convrot": False,
                                "no_learned_rounding": getattr(converter, "no_learned_rounding", no_learned_rounding),
                            },
                            is_primary=False,
                        )
                    info(
                        f"({i + 1}/{total_weights}) Falling back to INT8 rowwise + ConvRot-64 "
                        f"(K={in_features} not compatible with W5A8): {key}"
                    )
                    converter = converters["w5a8_int8_convrot64_fallback"]
                    is_w5a8 = False
                    is_int8 = True
                else:
                    info(
                        f"({i + 1}/{total_weights}) Skipping W5A8 (incompatible shape K={in_features} for "
                        f"group_size={w5a8_group_size}, convrot_group_size={W5A8_DEFAULT_CONVROT_GROUP_SIZE}, "
                        "and not divisible by 64 for INT8 ConvRot-64): "
                        f"{key}"
                    )
                    new_tensors[key] = original_tensor.to(device="cpu")
                    loader.mark_processed(key)
                    skipped_count += 1
                    continue

        # W6A8 requires K % 256 == 0 for comfy-kitchen fused ConvRot kernel;
        # auto-fallback to INT8 rowwise + ConvRot-64 when K % 64 == 0, else skip.
        if is_w6a8:
            from ..utils.convrot import resolve_w6a8_convrot_group_size
            in_features = original_tensor.shape[1]
            w6a8_group_size = getattr(converter, "group_size", W6A8_DEFAULT_GROUP_SIZE)
            w6a8_convrot_gs = resolve_w6a8_convrot_group_size(
                in_features,
                requested_group_size=getattr(converter, "convrot_group_size", W6A8_DEFAULT_CONVROT_GROUP_SIZE),
                dynamic=False,
            )
            if in_features % 32 != 0 or in_features % w6a8_group_size != 0 or w6a8_convrot_gs is None:
                if in_features % 64 == 0:
                    if "w6a8_int8_convrot64_fallback" not in converters:
                        converters["w6a8_int8_convrot64_fallback"] = create_converter_for_format(
                            "int8",
                            {
                                "scaling_mode": "row",
                                "convrot": True,
                                "convrot_group_size": 64,
                                "dynamic_convrot": False,
                                "no_learned_rounding": getattr(converter, "no_learned_rounding", no_learned_rounding),
                            },
                            is_primary=False,
                        )
                    info(
                        f"({i + 1}/{total_weights}) Falling back to INT8 rowwise + ConvRot-64 "
                        f"(K={in_features} not divisible by 256 for W6A8): {key}"
                    )
                    converter = converters["w6a8_int8_convrot64_fallback"]
                    is_w6a8 = False
                    is_int8 = True
                else:
                    info(
                        f"({i + 1}/{total_weights}) Skipping W6A8 (incompatible shape K={in_features} for "
                        f"group_size={w6a8_group_size}, convrot_group_size={W6A8_DEFAULT_CONVROT_GROUP_SIZE}, "
                        "and not divisible by 64 for INT8 ConvRot-64): "
                        f"{key}"
                    )
                    new_tensors[key] = original_tensor.to(device="cpu")
                    loader.mark_processed(key)
                    skipped_count += 1
                    continue

        # Extract block depth from key (look for .0. .1. etc patterns)
        depth = -1
        depth_match = re.search(r"\.(\d+)\.", key)
        if depth_match:
            depth = int(depth_match.group(1))

        # Check if convrot was effectively applied by this converter
        convrot_applied = False
        convrot_group_size = 256
        target_primary_int8_convrot = bool(
            is_int8 and getattr(converter, "primary_int8_convrot_compat", False)
            and not getattr(converter, "dynamic_convrot", False)
        )
        if (
            not target_primary_int8_convrot and hasattr(converter, "convrot") and getattr(converter, "convrot")
            and getattr(converter, "scaling_mode", "") == "row"
        ):
            in_features = original_tensor.shape[1]
            dynamic_convrot = getattr(converter, "dynamic_convrot", False)
            if dynamic_convrot:
                from ..utils.convrot import find_max_compatible_group_size
                min_gs = getattr(converter, "convrot_group_size", 256)
                max_gs = getattr(converter, "convrot_max_group_size", None)
                layer_gs = find_max_compatible_group_size(
                    in_features,
                    min_group_size=min_gs,
                    max_group_size=max_gs,
                )
                if layer_gs is not None:
                    convrot_group_size = layer_gs
                    convrot_applied = True
            else:
                convrot_group_size = getattr(converter, "convrot_group_size", 256)
                if in_features % convrot_group_size == 0:
                    convrot_applied = True
        elif is_int4:
            convrot_applied = getattr(converter, "convrot", True)
            convrot_group_size = getattr(converter, "last_group_size", None) or getattr(converter, "convrot_group_size", 64)

        # Check if the layer actually has a bias in the original model
        temp_base_name = key[:key.rfind(".weight")]
        has_bias = f"{temp_base_name}.bias" in all_keys

        # Call converter and unpack based on format type
        # Different converters have different return signatures
        if is_mxfp8:
            # MXFP8: (qdata_fp8, block_scales_e8m0, dequant_w, extra_tensors)
            q_tensor, block_scales, dequant_w, extra_tensors = converter.convert(
                original_tensor, key=key, depth=depth, has_bias=has_bias
            )
            dequant_s = block_scales  # For bias correction compatibility
        elif is_nvfp4:
            # NVFP4: (packed_qdata, block_scales_fp8, per_tensor_scale, dequant_w, extra_tensors)
            q_tensor, block_scales, per_tensor_scale, dequant_w, extra_tensors = converter.convert(
                original_tensor, key=key, depth=depth, has_bias=has_bias
            )
            dequant_s = block_scales  # For bias correction compatibility
        elif is_w3a8:
            # W3A8: (packed_qdata, s_rel, s_channel, codebook, dequant_w, extra_tensors)
            in_features = original_tensor.shape[1]
            cache_entry = calibration_data_cache.get(in_features)
            calib_data_loaded = False
            if isinstance(cache_entry, str):
                with MemoryEfficientSafeOpen(cache_entry, low_memory=True, quiet=True) as calib_loader:
                    calibration_data = calib_loader.get_tensor("calib_data")
                calib_data_loaded = True
            else:
                calibration_data = cache_entry

            q_tensor, w3a8_s_rel, w3a8_s_channel, w3a8_codebook, dequant_w, extra_tensors = converter.convert(
                original_tensor, key=key, depth=depth, calibration_data=calibration_data, has_bias=has_bias
            )
            dequant_s = w3a8_s_rel

            if calib_data_loaded and calibration_data is not None:
                del calibration_data
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        elif is_w4a8:
            # W4A8: (packed_qdata, s_rel, s_channel, codebook, dequant_w, extra_tensors)
            in_features = original_tensor.shape[1]
            cache_entry = calibration_data_cache.get(in_features)
            calib_data_loaded = False
            if isinstance(cache_entry, str):
                with MemoryEfficientSafeOpen(cache_entry, low_memory=True, quiet=True) as calib_loader:
                    calibration_data = calib_loader.get_tensor("calib_data")
                calib_data_loaded = True
            else:
                calibration_data = cache_entry

            q_tensor, w4a8_s_rel, w4a8_s_channel, w4a8_codebook, dequant_w, extra_tensors = converter.convert(
                original_tensor, key=key, depth=depth, calibration_data=calibration_data, has_bias=has_bias
            )
            dequant_s = w4a8_s_rel

            if calib_data_loaded and calibration_data is not None:
                del calibration_data
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        elif is_w5a8:
            # W5A8: (packed_qdata, s_rel, s_channel, dequant_w, extra_tensors)
            in_features = original_tensor.shape[1]
            cache_entry = calibration_data_cache.get(in_features)
            calib_data_loaded = False
            if isinstance(cache_entry, str):
                with MemoryEfficientSafeOpen(cache_entry, low_memory=True, quiet=True) as calib_loader:
                    calibration_data = calib_loader.get_tensor("calib_data")
                calib_data_loaded = True
            else:
                calibration_data = cache_entry

            q_tensor, w5a8_s_rel, w5a8_s_channel, dequant_w, extra_tensors = converter.convert(
                original_tensor, key=key, depth=depth, calibration_data=calibration_data, has_bias=has_bias
            )
            dequant_s = w5a8_s_rel

            if calib_data_loaded and calibration_data is not None:
                del calibration_data
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        elif is_w6a8:
            # W6A8: (packed_qdata, s_rel, s_channel, dequant_w, extra_tensors)
            in_features = original_tensor.shape[1]
            cache_entry = calibration_data_cache.get(in_features)
            calib_data_loaded = False
            if isinstance(cache_entry, str):
                with MemoryEfficientSafeOpen(cache_entry, low_memory=True, quiet=True) as calib_loader:
                    calibration_data = calib_loader.get_tensor("calib_data")
                calib_data_loaded = True
            else:
                calibration_data = cache_entry

            q_tensor, w6a8_s_rel, w6a8_s_channel, dequant_w, extra_tensors = converter.convert(
                original_tensor, key=key, depth=depth, calibration_data=calibration_data, has_bias=has_bias
            )
            dequant_s = w6a8_s_rel

            if calib_data_loaded and calibration_data is not None:
                del calibration_data
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        else:
            # FP8/INT8: (q_tensor, scale, dequant_w, extra_tensors)
            in_features = original_tensor.shape[1]
            cache_entry = calibration_data_cache.get(in_features)
            calib_data_loaded = False
            if isinstance(cache_entry, str):
                # Load from disk cache
                with MemoryEfficientSafeOpen(cache_entry, low_memory=True, quiet=True) as calib_loader:
                    calibration_data = calib_loader.get_tensor("calib_data")
                calib_data_loaded = True
            else:
                calibration_data = cache_entry

            q_tensor, dequant_s, dequant_w, extra_tensors = converter.convert(
                original_tensor, key=key, depth=depth, calibration_data=calibration_data, has_bias=has_bias
            )

            if target_primary_int8_convrot:
                applied_group = converter.last_primary_convrot_group_size
                convrot_applied = applied_group is not None
                if convrot_applied:
                    convrot_group_size = applied_group

            # Cleanup calibration_data immediately if loaded from disk to prevent OOM
            if calib_data_loaded and calibration_data is not None:
                del calibration_data
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        new_tensors[key] = q_tensor.to(device="cpu")
        quantized_weight_keys.add(key)
        base_name = key[:key.rfind(".weight")]

        bias_key = f"{base_name}.bias"

        if comfy_quant is True:
            # Use the converter's block_size (respects custom/fallback overrides)
            layer_block_size = getattr(converter, "block_size", None) or block_size

            # Determine full_precision_matrix_mult: per-layer config takes priority over global, then custom layers
            layer_full_precision_mm = full_precision_matrix_mult
            if use_layer_config and "full_precision_matrix_mult" in layer_settings:
                layer_full_precision_mm = layer_settings["full_precision_matrix_mult"]
            elif use_custom and custom_full_precision_mm:
                layer_full_precision_mm = True

            # Variables for metadata collection
            comfy_quant_format = None
            block_size_for_meta = None

            # Use appropriate scale key name and format based on quantization type
            if is_mxfp8:
                # MXFP8 format - E8M0 block scales
                new_tensors[f"{base_name}.weight_scale"] = block_scales.to(device="cpu")
                comfy_quant_format = "mxfp8"
                block_size_for_meta = 32  # MXFP8 fixed block size
                comfy_quant_tensor = create_comfy_quant_tensor(
                    "mxfp8",
                    block_size=32,
                    full_precision_matrix_mult=layer_full_precision_mm if layer_full_precision_mm else None,
                    orig_dtype=quantized_orig_dtype,
                )
            elif is_nvfp4:
                # NVFP4 format - dual scaling (block + per-tensor)
                new_tensors[f"{base_name}.weight_scale"] = block_scales.to(device="cpu")
                new_tensors[f"{base_name}.weight_scale_2"] = per_tensor_scale.to(device="cpu", dtype=torch.float32)
                comfy_quant_format = "nvfp4"
                block_size_for_meta = 16  # NVFP4 fixed block size
                comfy_quant_tensor = create_comfy_quant_tensor(
                    "nvfp4",
                    block_size=16,
                    full_precision_matrix_mult=layer_full_precision_mm if layer_full_precision_mm else None,
                    orig_dtype=quantized_orig_dtype,
                )
            elif is_int4:
                new_tensors[f"{base_name}.weight_scale"] = dequant_s.to(device="cpu", dtype=SCALE_DTYPE).detach().clone()
                comfy_quant_format = "convrot_w4a4"
                block_size_for_meta = None
                resolved_groupsize = getattr(converter, "last_group_size",
                                             None) or getattr(converter, "convrot_group_size", convrot_group_size)
                comfy_quant_tensor = create_comfy_quant_tensor(
                    "convrot_w4a4",
                    convrot=True,
                    convrot_groupsize=resolved_groupsize,
                    full_precision_matrix_mult=layer_full_precision_mm if layer_full_precision_mm else None,
                    orig_dtype=quantized_orig_dtype,
                )
            elif is_w3a8:
                new_tensors[f"{base_name}.weight_s_rel"] = w3a8_s_rel.to(device="cpu").detach().clone()
                new_tensors[f"{base_name}.weight_s_channel"] = w3a8_s_channel.to(device="cpu",
                                                                                 dtype=SCALE_DTYPE).detach().clone()
                new_tensors[f"{base_name}.weight_codebook"] = w3a8_codebook.to(device="cpu",
                                                                               dtype=torch.float32).detach().clone()
                comfy_quant_format = "w3a8_int8"
                block_size_for_meta = getattr(converter, "last_quant_group_size",
                                              None) or getattr(converter, "group_size", W3A8_DEFAULT_GROUP_SIZE)
                w3a8_convrot_groupsize = getattr(converter, "last_group_size", None
                                                 ) or getattr(converter, "convrot_group_size", W3A8_DEFAULT_CONVROT_GROUP_SIZE)
                comfy_quant_tensor = create_comfy_quant_tensor(
                    "w3a8_int8",
                    block_size=block_size_for_meta,
                    convrot_groupsize=w3a8_convrot_groupsize,
                    full_precision_matrix_mult=layer_full_precision_mm if layer_full_precision_mm else None,
                    orig_dtype=quantized_orig_dtype,
                )
            elif is_w4a8:
                new_tensors[f"{base_name}.weight_s_rel"] = w4a8_s_rel.to(device="cpu").detach().clone()
                new_tensors[f"{base_name}.weight_s_channel"] = w4a8_s_channel.to(device="cpu",
                                                                                 dtype=SCALE_DTYPE).detach().clone()
                new_tensors[f"{base_name}.weight_codebook"] = w4a8_codebook.to(device="cpu",
                                                                               dtype=torch.float32).detach().clone()
                comfy_quant_format = "asym_w4a8_int8"
                block_size_for_meta = getattr(converter, "last_quant_group_size",
                                              None) or getattr(converter, "group_size", W4A8_DEFAULT_GROUP_SIZE)
                w4a8_convrot_groupsize = getattr(converter, "last_group_size", None
                                                 ) or getattr(converter, "convrot_group_size", W4A8_DEFAULT_CONVROT_GROUP_SIZE)
                comfy_quant_tensor = create_comfy_quant_tensor(
                    "asym_w4a8_int8",
                    block_size=block_size_for_meta,
                    convrot_groupsize=w4a8_convrot_groupsize,
                    full_precision_matrix_mult=layer_full_precision_mm if layer_full_precision_mm else None,
                    orig_dtype=quantized_orig_dtype,
                )
            elif is_w5a8:
                new_tensors[f"{base_name}.weight_s_rel"] = w5a8_s_rel.to(device="cpu").detach().clone()
                new_tensors[f"{base_name}.weight_s_channel"] = w5a8_s_channel.to(device="cpu",
                                                                                 dtype=SCALE_DTYPE).detach().clone()
                comfy_quant_format = "w5a8_int8"
                block_size_for_meta = getattr(converter, "last_quant_group_size",
                                              None) or getattr(converter, "group_size", W5A8_DEFAULT_GROUP_SIZE)
                w5a8_convrot_groupsize = getattr(converter, "last_group_size", None
                                                 ) or getattr(converter, "convrot_group_size", W5A8_DEFAULT_CONVROT_GROUP_SIZE)
                comfy_quant_tensor = create_comfy_quant_tensor(
                    "w5a8_int8",
                    block_size=block_size_for_meta,
                    convrot_groupsize=w5a8_convrot_groupsize,
                    full_precision_matrix_mult=layer_full_precision_mm if layer_full_precision_mm else None,
                    orig_dtype=quantized_orig_dtype,
                )
            elif is_w6a8:
                new_tensors[f"{base_name}.weight_s_rel"] = w6a8_s_rel.to(device="cpu").detach().clone()
                new_tensors[f"{base_name}.weight_s_channel"] = w6a8_s_channel.to(device="cpu",
                                                                                 dtype=SCALE_DTYPE).detach().clone()
                comfy_quant_format = "w6a8_int8"
                block_size_for_meta = getattr(converter, "last_quant_group_size",
                                              None) or getattr(converter, "group_size", W6A8_DEFAULT_GROUP_SIZE)
                w6a8_convrot_groupsize = getattr(converter, "last_group_size", None
                                                 ) or getattr(converter, "convrot_group_size", W6A8_DEFAULT_CONVROT_GROUP_SIZE)
                comfy_quant_tensor = create_comfy_quant_tensor(
                    "w6a8_int8",
                    block_size=block_size_for_meta,
                    convrot_groupsize=w6a8_convrot_groupsize,
                    full_precision_matrix_mult=layer_full_precision_mm if layer_full_precision_mm else None,
                    orig_dtype=quantized_orig_dtype,
                )
            elif is_int8:
                new_tensors[f"{base_name}.weight_scale"] = dequant_s.to(device="cpu", dtype=SCALE_DTYPE).detach().clone()
                if converter.scaling_mode in ("tensor", "row"):
                    comfy_quant_format = "int8_tensorwise"
                    block_size_for_meta = None
                    if converter.scaling_mode == "row":
                        per_row = True
                else:
                    comfy_quant_format = "int8_blockwise"
                    block_size_for_meta = layer_block_size

                # Use correct INT8 format
                comfy_quant_tensor = create_comfy_quant_tensor(
                    comfy_quant_format,
                    block_size=block_size_for_meta,
                    full_precision_matrix_mult=layer_full_precision_mm if layer_full_precision_mm else None,
                    convrot=convrot_applied,
                    convrot_groupsize=convrot_group_size if convrot_applied else None,
                    per_row=per_row if converter.scaling_mode == "row" else None,
                    orig_dtype=quantized_orig_dtype,
                )
                # Add input_scale only for block-wise INT8 (dynamic quantization for rowwise doesn't use it)
                if comfy_quant_format == "int8_blockwise":
                    new_tensors[f"{base_name}.input_scale"] = torch.tensor(1.0, dtype=torch.float32, device="cpu")
            else:
                # FP8 format - determine format based on scaling_mode or layer_config
                new_tensors[f"{base_name}.weight_scale"] = dequant_s.to(device="cpu", dtype=SCALE_DTYPE).detach().clone()

                # Select FP8 format type based on layer_config or scaling mode
                if use_layer_config:
                    # Use format directly from layer_config
                    fp8_format = layer_settings["format"]
                    fp8_block_size = layer_settings.get("block_size", layer_block_size)
                elif converter.scaling_mode == "row":
                    fp8_format = "float8_e4m3fn_rowwise"
                    fp8_block_size = None
                elif converter.scaling_mode in ("block", "block2d"):
                    # 2D block-wise - 'block' is primary, 'block2d' is deprecated alias
                    fp8_format = "float8_e4m3fn_blockwise"
                    fp8_block_size = layer_block_size
                elif converter.scaling_mode == "block3d":
                    # 3D per-row-group uses base format (not recommended)
                    fp8_format = "float8_e4m3fn"
                    fp8_block_size = None
                else:
                    # 'tensor' mode
                    fp8_format = "float8_e4m3fn"
                    fp8_block_size = None

                comfy_quant_format = fp8_format
                block_size_for_meta = fp8_block_size

                comfy_quant_tensor = create_comfy_quant_tensor(
                    fp8_format,
                    block_size=fp8_block_size,
                    full_precision_matrix_mult=layer_full_precision_mm if layer_full_precision_mm else None,
                    orig_dtype=quantized_orig_dtype,
                )
                # Add input_scale for FP8: use weight_scale for t5xxl/mistral/visual, 1.0 otherwise
                if include_input_scale or text_encoder_filter:
                    if text_encoder_filter:
                        new_tensors[f"{base_name}.input_scale"] = dequant_s.to(device="cpu", dtype=SCALE_DTYPE).detach().clone()
                    else:
                        new_tensors[f"{base_name}.input_scale"] = torch.tensor(1.0, dtype=torch.float32, device="cpu")
            new_tensors[f"{base_name}.comfy_quant"] = comfy_quant_tensor.to(device="cpu")

            # Collect metadata if enabled
            if save_quant_metadata:
                # Reconstruct the dict that was used to create the tensor
                meta_entry = {"format": comfy_quant_format}
                meta_entry["orig_dtype"] = quantized_orig_dtype
                block_based_formats = {
                    "int8_blockwise", "float8_e4m3fn_blockwise", "mxfp8", "nvfp4", "w6a8_int8", "w5a8_int8", "asym_w4a8_int8",
                    "w3a8_int8"
                }
                if block_size_for_meta is not None and comfy_quant_format in block_based_formats:
                    meta_entry["group_size"] = block_size_for_meta
                if layer_full_precision_mm:
                    meta_entry["full_precision_matrix_mult"] = True
                if is_w3a8:
                    meta_entry["convrot_groupsize"] = w3a8_convrot_groupsize
                elif is_w4a8:
                    meta_entry["convrot_groupsize"] = w4a8_convrot_groupsize
                elif is_w5a8:
                    meta_entry["convrot_groupsize"] = w5a8_convrot_groupsize
                elif is_w6a8:
                    meta_entry["convrot_groupsize"] = w6a8_convrot_groupsize
                elif convrot_applied:
                    meta_entry["convrot"] = True
                    meta_entry["convrot_groupsize"] = convrot_group_size

                quant_metadata_layers[base_name] = meta_entry

        else:
            # Non-comfy (legacy) path - FP8/INT8 only
            new_tensors[f"{base_name}.scale_weight"] = dequant_s.to(device="cpu", dtype=SCALE_DTYPE).detach().clone()
            # Add scale_input for non-comfy mode: use dequant_s for t5xxl/mistral, ones for others
            if include_input_scale or text_encoder_filter:
                if text_encoder_filter:
                    new_tensors[f"{base_name}.scale_input"] = dequant_s.to(device="cpu", dtype=SCALE_DTYPE).detach().clone()
                else:
                    # Shape matches scale_weight, filled with 1.0
                    new_tensors[f"{base_name}.scale_input"] = torch.ones_like(dequant_s, dtype=SCALE_DTYPE, device="cpu")

        # Determine if this layer uses simple mode (skip bias correction to save memory)
        layer_uses_simple = custom_simple if use_custom else (fallback_simple if use_fallback else no_learned_rounding)

        # Check if we should adjust bias for ConvRot/Bias Correction
        if "bias_correction" in extra_tensors:
            if bias_key in all_keys:
                with torch.no_grad():
                    bias_correction = extra_tensors["bias_correction"].cpu()
                    info(f"  - Adjusting corresponding bias using ConvRot-specific calibration: {bias_key}")
                    original_bias = loader.get_tensor(bias_key)
                    b_new = (original_bias.to(dtype=COMPUTE_DTYPE) +
                             bias_correction.to(dtype=COMPUTE_DTYPE)).to(dtype=original_bias.dtype)
                    new_tensors[bias_key] = b_new
                    print(
                        f"    - Original bias mean : {original_bias.mean().item():.6f}\n    - Corrected bias mean: {new_tensors[bias_key].mean().item():.6f}"
                    )
        elif bias_key in all_keys:
            # Apply bias correction even in simple mode for better accuracy
            # Only if we have dequantized weights to calculate error from
            if dequant_w is not None:
                info(f"  - Adjusting corresponding bias: {bias_key}")
                with torch.no_grad():
                    original_bias = loader.get_tensor(bias_key)
                    in_features = original_tensor.shape[1]
                    if in_features not in calibration_data_cache:
                        warning(f"  - WARNING: No calibration data for bias correction of {bias_key}.")
                        new_tensors[bias_key] = original_bias
                    else:
                        cache_entry = calibration_data_cache[in_features]
                        if isinstance(cache_entry, str):
                            # Disk cache: load using MemoryEfficientSafeOpen
                            with MemoryEfficientSafeOpen(cache_entry, low_memory=True, quiet=True) as calib_loader:
                                calib_data = calib_loader.get_tensor("calib_data")
                        else:
                            # CPU cache
                            calib_data = cache_entry

                        total_samples = calib_data.shape[0]
                        current_samples = total_samples
                        min_samples = max(1, int(total_samples * 0.1))
                        retry_count = 0
                        max_retries = 10

                        X_calib_dev = None
                        W_orig_dev = None
                        W_dequant_dev = None
                        b_orig_dev = None
                        weight_error = None
                        output_error = None
                        bias_correction = None
                        b_new = None
                        w_orig_c = None
                        w_deq_c = None
                        weight_error_c = None
                        output_error_c = None
                        while True:
                            try:
                                X_calib_dev = calib_data[:current_samples].to(device=device)
                                if low_memory and torch.device(device).type == "cuda":
                                    out_features = original_tensor.shape[0]
                                    row_chunk_sz = converter_kwargs.get("row_chunk_size")
                                    if row_chunk_sz == 0:
                                        row_chunk_sz = out_features
                                    elif row_chunk_sz is None:
                                        budget = converter_kwargs.get("chunk_budget")
                                        if budget is None:
                                            budget = 4 * 1024 * 1024
                                        row_chunk_sz = out_features if budget <= 0 else max(1, budget // max(1, in_features))
                                    bias_correction = torch.empty(out_features, device="cpu", dtype=COMPUTE_DTYPE)
                                    for r0 in range(0, out_features, row_chunk_sz):
                                        r1 = min(r0 + row_chunk_sz, out_features)
                                        w_orig_c = original_tensor[r0:r1].to(device=device, dtype=COMPUTE_DTYPE)
                                        w_deq_c = dequant_w[r0:r1].to(device=device, dtype=COMPUTE_DTYPE)
                                        weight_error_c = w_orig_c - w_deq_c
                                        output_error_c = X_calib_dev @ weight_error_c.T
                                        bias_correction[r0:r1] = output_error_c.mean(dim=0).to(device="cpu")
                                        w_orig_c = w_deq_c = weight_error_c = output_error_c = None
                                    b_new = original_bias.to(device="cpu", dtype=COMPUTE_DTYPE) - bias_correction
                                    new_tensors[bias_key] = b_new.to(dtype=original_bias.dtype)
                                else:
                                    W_orig_dev = original_tensor.to(device=device, dtype=COMPUTE_DTYPE)
                                    W_dequant_dev = dequant_w.to(device=device, dtype=COMPUTE_DTYPE)
                                    b_orig_dev = original_bias.to(device=device, dtype=COMPUTE_DTYPE)
                                    weight_error = W_orig_dev - W_dequant_dev
                                    output_error = X_calib_dev @ weight_error.T
                                    bias_correction = output_error.mean(dim=0)
                                    b_new = b_orig_dev - bias_correction
                                    new_tensors[bias_key] = b_new.to(device="cpu", dtype=original_bias.dtype)
                                print(
                                    f"    - Original bias mean : {original_bias.mean().item():.6f}\n    - Corrected bias mean: {new_tensors[bias_key].mean().item():.6f}"
                                )
                                X_calib_dev = None
                                W_orig_dev = None
                                W_dequant_dev = None
                                b_orig_dev = None
                                weight_error = None
                                output_error = None
                                bias_correction = None
                                b_new = None
                                w_orig_c = None
                                w_deq_c = None
                                weight_error_c = None
                                output_error_c = None
                                if device == "cuda":
                                    torch.cuda.empty_cache()
                                break
                            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                                is_oom = isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()
                                if not is_oom:
                                    raise

                                X_calib_dev = None
                                W_orig_dev = None
                                W_dequant_dev = None
                                b_orig_dev = None
                                weight_error = None
                                output_error = None
                                bias_correction = None
                                b_new = None
                                w_orig_c = None
                                w_deq_c = None
                                weight_error_c = None
                                output_error_c = None
                                gc.collect()
                                if device == "cuda":
                                    torch.cuda.empty_cache()

                                retry_count += 1
                                if retry_count > max_retries or current_samples <= min_samples:
                                    warning("  - WARNING: OOM during bias correction even after reducing samples. Giving up.")
                                    raise

                                current_samples = max(min_samples, int(current_samples * 0.7))
                                warning(
                                    f"  - WARNING: OOM during bias correction. Retrying with {current_samples} samples (attempt {retry_count})."
                                )

                        if isinstance(cache_entry, str):
                            del calib_data
                            gc.collect()
            else:
                # No dequant_w available (shouldn't happen with learned rounding)
                new_tensors[bias_key] = loader.get_tensor(bias_key)

        # T5XXL/Mistral fallback: ensure input scale exists with correct key format
        if text_encoder_filter and not (is_w6a8 or is_w5a8 or is_w4a8 or is_w3a8 or is_int4 or is_mxfp8 or is_nvfp4):
            if comfy_quant and f"{base_name}.input_scale" not in new_tensors:
                new_tensors[f"{base_name}.input_scale"] = dequant_s.to(device="cpu", dtype=SCALE_DTYPE).detach().clone()
            elif not comfy_quant and f"{base_name}.scale_input" not in new_tensors:
                new_tensors[f"{base_name}.scale_input"] = dequant_s.to(device="cpu", dtype=SCALE_DTYPE).detach().clone()

        # Get scale key name based on comfy_quant mode
        scale_key = f"{base_name}.weight_scale" if comfy_quant else f"{base_name}.scale_weight"
        if scale_key in new_tensors:
            new_scale = new_tensors[scale_key]
            if dequant_s.ndim == 1:
                info(f"    - Final Dequant Scale value: {new_scale}\n    - Final Weight shape       : {q_tensor.shape}")
            else:
                info(f"    - Final Dequant Scale shape: {new_scale.shape}\n    - Final Weight shape       : {q_tensor.shape}")
        elif is_w3a8 and f"{base_name}.weight_s_rel" in new_tensors:
            info(
                f"    - Final W3A8 s_rel shape    : {new_tensors[f'{base_name}.weight_s_rel'].shape} ({new_tensors[f'{base_name}.weight_s_rel'].dtype})\n"
                f"    - Final W3A8 s_channel shape: {new_tensors[f'{base_name}.weight_s_channel'].shape}\n"
                f"    - Final W3A8 codebook shape : {new_tensors[f'{base_name}.weight_codebook'].shape}\n"
                f"    - Final Weight shape        : {q_tensor.shape}"
            )
        elif is_w4a8 and f"{base_name}.weight_s_rel" in new_tensors:
            info(
                f"    - Final W4A8 s_rel shape    : {new_tensors[f'{base_name}.weight_s_rel'].shape} ({new_tensors[f'{base_name}.weight_s_rel'].dtype})\n"
                f"    - Final W4A8 s_channel shape: {new_tensors[f'{base_name}.weight_s_channel'].shape}\n"
                f"    - Final W4A8 codebook shape : {new_tensors[f'{base_name}.weight_codebook'].shape}\n"
                f"    - Final Weight shape        : {q_tensor.shape}"
            )
        elif is_w5a8 and f"{base_name}.weight_s_rel" in new_tensors:
            info(
                f"    - Final W5A8 s_rel shape    : {new_tensors[f'{base_name}.weight_s_rel'].shape} ({new_tensors[f'{base_name}.weight_s_rel'].dtype})\n"
                f"    - Final W5A8 s_channel shape: {new_tensors[f'{base_name}.weight_s_channel'].shape}\n"
                f"    - Final Weight shape        : {q_tensor.shape}"
            )
        elif is_w6a8 and f"{base_name}.weight_s_rel" in new_tensors:
            info(
                f"    - Final W6A8 s_rel shape    : {new_tensors[f'{base_name}.weight_s_rel'].shape} ({new_tensors[f'{base_name}.weight_s_rel'].dtype})\n"
                f"    - Final W6A8 s_channel shape: {new_tensors[f'{base_name}.weight_s_channel'].shape}\n"
                f"    - Final Weight shape        : {q_tensor.shape}"
            )
        info("-" * 60)

        # Immediate VRAM reclamation for low_memory mode
        q_tensor = None
        dequant_s = None
        w3a8_s_rel = None
        w3a8_s_channel = None
        w3a8_codebook = None
        w4a8_s_rel = None
        w4a8_s_channel = None
        w4a8_codebook = None
        w5a8_s_rel = None
        w5a8_s_channel = None
        w6a8_s_rel = None
        w6a8_s_channel = None
        dequant_w = None
        extra_tensors = None
        original_tensor = None
        comfy_quant_tensor = None
        bias_correction = None
        if low_memory:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Copy remaining tensors (bias, norms, etc.)
    for key in all_keys:
        if any(n in key for n in T5XXL_REMOVE_KEY_NAMES) and filter_flags.get("t5xxl"):
            continue
        if key not in new_tensors:
            new_tensors[key] = loader.get_tensor(key)

    cast_count = cast_unquantized_weights(
        new_tensors,
        quantized_weight_keys,
        resolved_output_dtype,
        preserve_pattern,
        filter_flags,
        exclude_pattern=exclude_pattern,
    )
    if cast_count:
        info(f"Converted {cast_count} unquantized 2D weight tensors to the output dtype policy")

    # Close loader to release file handle
    loader.close()

    # Free calibration data and force garbage collection before save
    calibration_data_cache.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Add scaled_fp8 marker only for legacy non-comfy_quant FP8 format
    # Use empty((0)) when input_scale is present (t5xxl, mistral, or --input_scale flag)
    if not comfy_quant and not int8 and not custom_layers and "scaled_fp8" not in new_tensors:
        has_text_encoder_filter = filter_flags.get("t5xxl") or filter_flags.get("mistral") or filter_flags.get("visual")
        new_tensors["scaled_fp8"] = torch.empty(
            (0), dtype=TARGET_FP8_DTYPE
        ) if (has_text_encoder_filter or include_input_scale) else torch.empty((2), dtype=TARGET_FP8_DTYPE)

    info(f"Saving {len(new_tensors)} tensors to {output_file}")
    try:
        os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)

        # Prepare metadata args - preserve original metadata and merge with quant metadata
        output_metadata = dict(original_metadata)  # Start with original file metadata
        if save_quant_metadata and quant_metadata_layers:
            full_metadata = {"format_version": "1.0", "layers": quant_metadata_layers}
            output_metadata["_quantization_metadata"] = json.dumps(full_metadata)
            info(f"  Adding quantization metadata for {len(quant_metadata_layers)} layers")
        save_kwargs = {"metadata": output_metadata} if output_metadata else {}

        # Normalize any 1-element scale tensors to scalars
        new_tensors, normalized_count = normalize_tensorwise_scales(new_tensors, NORMALIZE_SCALES_ENABLED)
        if normalized_count > 0:
            info(f"  Normalized {normalized_count} scale tensors to scalars")
        save_file(new_tensors, output_file, **save_kwargs)

        # Save extracted LoRA adapter if any
        if lora_tensors:
            if not lora_save_path:
                lora_save_path = lora_output or output_file.replace(".safetensors", "_lora.safetensors")

            info(f"Saving {len(lora_tensors)} LoRA tensors to {lora_save_path}")
            save_file(lora_tensors, lora_save_path)

        info("Conversion complete!")
    except Exception as e:
        error(f"FATAL: Error saving file '{output_file}': {e}")
        if calib_cache_dir and os.path.exists(calib_cache_dir):
            shutil.rmtree(calib_cache_dir)
        return

    if calib_cache_dir and os.path.exists(calib_cache_dir):
        shutil.rmtree(calib_cache_dir)
        verbose(f"Cleaned up calibration cache: {calib_cache_dir}")

    info("-" * 60)
    info("Summary:")
    summary_parts = [f"  - Original tensor count : {len(all_keys)}", f"  - Weights processed     : {processed_count}"]
    if custom_count > 0:
        summary_parts.append(f"    - Custom type layers  : {custom_count}")
    if fallback_count > 0:
        summary_parts.append(f"    - Fallback type layers: {fallback_count}")
    summary_parts.extend([f"  - Weights skipped       : {skipped_count}", f"  - Final tensor count    : {len(new_tensors)}"])
    info("\n".join(summary_parts))
    info("-" * 60)
