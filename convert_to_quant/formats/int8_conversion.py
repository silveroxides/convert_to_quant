"""
INT8 conversion utilities for convert_to_quant.

Converts legacy INT8 quantized models to comfy_quant format.
"""

import os
from typing import Dict

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tqdm import tqdm

from ..constants import NORMALIZE_SCALES_ENABLED, detect_minimax_h3_variant
from ..utils.comfy_quant import create_comfy_quant_tensor, extract_comfy_quant_dicts, fix_comfy_quant_params_structure
from ..utils.logging import error, info, minimal, verbose, warning
from ..utils.tensor_utils import normalize_tensorwise_scales, tensor_to_dict


def convert_int8_to_comfy_quant(
    input_file: str, output_file: str, block_size: int = 128, include_input_scale: bool = False,
    save_quant_metadata: bool = True
):
    """
    Convert legacy INT8 quantized models to comfy_quant format.

    This is a format conversion only - NO quantization is performed.
    INT8 layers are detected by weight dtype (torch.int8).
    High-precision layers may have dummy .scale_weight which are removed.

    Args:
        input_file: Path to input INT8 safetensors file
        output_file: Path to output comfy_quant safetensors file
        block_size: Block size to use in comfy_quant metadata (default 128)
        include_input_scale: If True, add input_scale tensor (1.0 fp32) when missing
    """
    info(f"Converting INT8 model to comfy_quant format: {input_file}")
    info("-" * 60)
    info(f"Block size: {block_size}")
    info("-" * 60)

    # Load input tensors and preserve original metadata
    tensors: Dict[str, torch.Tensor] = {}
    original_metadata: Dict[str, str] = {}
    try:
        with safe_open(input_file, framework="pt", device="cpu") as f:
            original_metadata = f.metadata() or {}
            minimal(f"Loading {len(f.keys())} tensors from source file...")
            for key in tqdm(f.keys(), desc="Loading tensors"):
                tensors[key] = f.get_tensor(key)
    except Exception as e:
        error(f"FATAL: Error loading '{input_file}': {e}")
        return

    # Initialize metadata collection if enabled
    quant_metadata_layers = {} if save_quant_metadata else None

    # Group tensors by layer base name
    layer_info: Dict[str, Dict[str, torch.Tensor]] = {}
    other_tensors: Dict[str, torch.Tensor] = {}

    for key, tensor in tensors.items():
        # Skip any existing markers
        if key in ("scaled_fp8", "scaled_int8"):
            continue

        # Parse layer and suffix
        if key.endswith(".weight"):
            base = key[:-len(".weight")]
            if base not in layer_info:
                layer_info[base] = {}
            layer_info[base]["weight"] = tensor
        elif key.endswith(".scale_weight"):
            base = key[:-len(".scale_weight")]
            if base not in layer_info:
                layer_info[base] = {}
            layer_info[base]["scale_weight"] = tensor
        elif key.endswith(".scale_input"):
            base = key[:-len(".scale_input")]
            if base not in layer_info:
                layer_info[base] = {}
            layer_info[base]["scale_input"] = tensor
        elif key.endswith(".weight_scale"):
            # Already in new format - might be partial conversion
            base = key[:-len(".weight_scale")]
            if base not in layer_info:
                layer_info[base] = {}
            layer_info[base]["weight_scale"] = tensor
        elif key.endswith(".input_scale"):
            base = key[:-len(".input_scale")]
            if base not in layer_info:
                layer_info[base] = {}
            layer_info[base]["input_scale"] = tensor
        else:
            other_tensors[key] = tensor

    tensor_shapes = {k: tuple(t.shape) for k, t in tensors.items()}
    comfy_quant_dicts = extract_comfy_quant_dicts(tensors) if any(k.endswith(".comfy_quant") for k in tensors) else None
    minimax_variant = detect_minimax_h3_variant(
        tensors.keys(),
        tensor_shapes=tensor_shapes,
        comfy_quant_dicts=comfy_quant_dicts,
    )

    # Process layers
    output_tensors: Dict[str, torch.Tensor] = {}
    int8_layers = []
    hp_layers = []
    already_converted = []
    folded_adaln_bases = set()
    detected_formats = {}  # Track format detection counts
    detected_format = "int8_blockwise"
    detected_block_size = block_size

    for base_name, layer_data in tqdm(layer_info.items(), desc="Processing layers"):
        weight = layer_data.get("weight")
        scale_weight = layer_data.get("scale_weight")
        scale_input = layer_data.get("scale_input")
        weight_scale = layer_data.get("weight_scale")  # New format
        input_scale = layer_data.get("input_scale")  # New format

        if weight is None:
            # No weight tensor - just copy any scales through (unusual case)
            if scale_weight is not None:
                warning(f"  WARNING: {base_name} has scale_weight but no weight tensor")
                output_tensors[f"{base_name}.scale_weight"] = scale_weight
            if weight_scale is not None:
                output_tensors[f"{base_name}.weight_scale"] = weight_scale
            continue

        is_folded_adaln = (
            minimax_variant == "folded" and "adaln_proj" in base_name and "final_layer" not in base_name and weight.ndim == 2
            and weight.shape[1] <= 8
        )
        if is_folded_adaln:
            folded_adaln_bases.add(base_name)

        # Detect if this is an INT8 layer by weight dtype (bypassing folded MiniMax-H3 rank-8 adaln_proj)
        is_int8 = weight.dtype == torch.int8 and not is_folded_adaln

        # Check if already has new format keys (already converted)
        has_new_format = weight_scale is not None

        if is_int8:
            int8_layers.append(base_name)
            output_tensors[f"{base_name}.weight"] = weight

            if has_new_format:
                # Already converted - preserve existing
                already_converted.append(base_name)
                output_tensors[f"{base_name}.weight_scale"] = weight_scale
                if input_scale is not None:
                    output_tensors[f"{base_name}.input_scale"] = input_scale
                elif include_input_scale:
                    # No input_scale but flag is set - add default (fp32, 1.0 scalar)
                    output_tensors[f"{base_name}.input_scale"] = torch.tensor(1.0, dtype=torch.float32)
                # Always detect and verify format based on weight_scale shape
                # This fixes models with faulty metadata (e.g. blockwise label for rowwise scales)
                M, K = weight.shape[0], weight.shape[1] if weight.ndim >= 2 else 1

                detected_format = "int8_blockwise"
                detected_block_size = None
                if weight_scale is None:
                    detected_block_size = block_size
                    verbose(f"    → Format: {detected_format} (no scale, assumed blockwise)")
                elif weight_scale.ndim == 2:
                    scale_dim0, scale_dim1 = weight_scale.shape
                    if scale_dim0 == K and scale_dim1 == 1:
                        detected_format = "int8_tensorwise"
                        verbose(f"    → Format: {detected_format} (per-row, scale shape={weight_scale.shape})")
                    # Check if it's blockwise: (M//bs, N//bs)
                    elif M % scale_dim0 == 0 and K % scale_dim1 == 0:
                        bs_M = M // scale_dim0
                        bs_K = K // scale_dim1
                        detected_block_size = bs_M if bs_M == bs_K else min(bs_M, bs_K)
                        verbose(f"    → Format: {detected_format} (scale shape={weight_scale.shape}, bs={detected_block_size})")
                    else:
                        detected_block_size = block_size
                        verbose(f"    → Format: {detected_format} (scale 2D, cannot identify layout)")
                elif weight_scale.ndim == 1:
                    if weight_scale.shape[0] == K:
                        detected_format = "int8_tensorwise"
                        verbose(f"    → Format: {detected_format} (per-row, scale shape={weight_scale.shape})")
                    else:
                        detected_block_size = block_size
                        verbose(f"    → Format: {detected_format} (scale ndim={weight_scale.ndim}, assumed blockwise)")
                else:
                    detected_block_size = block_size
                    verbose(f"    → Format: {detected_format} (scale ndim={weight_scale.ndim}, assumed blockwise)")

                # Re-create .comfy_quant metadata if it doesn't exist or is incorrect
                existing_comfy_quant = other_tensors.get(f"{base_name}.comfy_quant")
                needs_update = False
                if existing_comfy_quant is None:
                    needs_update = True
                else:
                    # Check if existing format matches detected format
                    try:
                        config = tensor_to_dict(existing_comfy_quant)
                        if config.get("format") != detected_format:
                            info(f"    - Fixing metadata for {base_name}: {config.get('format')} → {detected_format}")
                            needs_update = True
                        elif detected_format == "int8_blockwise" and config.get("group_size") != detected_block_size:
                            info(f"    - Fixing group_size for {base_name}: {config.get('group_size')} → {detected_block_size}")
                            needs_update = True
                    except Exception:
                        needs_update = True

                if needs_update:
                    detected_formats[detected_format] = detected_formats.get(detected_format, 0) + 1
                    comfy_quant_tensor = create_comfy_quant_tensor(
                        detected_format, block_size=detected_block_size, full_precision_matrix_mult=None
                    )
                    output_tensors[f"{base_name}.comfy_quant"] = comfy_quant_tensor

                    # Ensure corresponding metadata entry is updated
                    if save_quant_metadata and quant_metadata_layers is not None:
                        meta_entry = {"format": detected_format}
                        if detected_format == "int8_blockwise" and detected_block_size is not None:
                            meta_entry["group_size"] = detected_block_size
                        quant_metadata_layers[base_name] = meta_entry
                else:
                    # Keep existing
                    output_tensors[f"{base_name}.comfy_quant"] = existing_comfy_quant
                    if save_quant_metadata and quant_metadata_layers is not None:
                        quant_metadata_layers[base_name] = tensor_to_dict(existing_comfy_quant)
            else:
                # Convert old format to new format
                if scale_weight is not None:
                    output_tensors[f"{base_name}.weight_scale"] = scale_weight
                else:
                    warning(f"  WARNING: INT8 layer {base_name} missing scale_weight")

                # Handle scale_input -> input_scale
                if scale_input is not None:
                    output_tensors[f"{base_name}.input_scale"] = scale_input
                elif include_input_scale:
                    # No scale_input but flag is set - add default input_scale (fp32, 1.0 scalar)
                    output_tensors[f"{base_name}.input_scale"] = torch.tensor(1.0, dtype=torch.float32)

                # Detect INT8 format and block_size from scale_weight shape
                # Scale shape conventions from quant_ops.py layouts:
                # - BlockWiseINT8Layout: (M//bs, N//bs) - 2D block grid
                # - RowWiseINT8Layout: (N, 1) or (N,)
                M, K = weight.shape[0], weight.shape[1] if weight.ndim >= 2 else 1

                detected_format = "int8_blockwise"
                detected_block_size = None
                if scale_weight is None:
                    detected_block_size = block_size
                    verbose(f"    → Format: {detected_format} (no scale, assumed blockwise)")
                elif scale_weight.ndim == 2:
                    scale_dim0, scale_dim1 = scale_weight.shape
                    if scale_dim0 == K and scale_dim1 == 1:
                        detected_format = "int8_tensorwise"
                        verbose(f"    → Format: {detected_format} (per-row, scale shape={scale_weight.shape})")
                    # Check if it's blockwise: (M//bs, N//bs)
                    elif M % scale_dim0 == 0 and K % scale_dim1 == 0:
                        bs_M = M // scale_dim0
                        bs_K = K // scale_dim1
                        detected_block_size = bs_M if bs_M == bs_K else min(bs_M, bs_K)
                        verbose(f"    → Format: {detected_format} (scale shape={scale_weight.shape}, bs={detected_block_size})")
                    else:
                        detected_block_size = block_size
                        verbose(f"    → Format: {detected_format} (scale 2D, cannot identify layout)")
                elif scale_weight.ndim == 1:
                    if scale_weight.shape[0] == K:
                        detected_format = "int8_tensorwise"
                        verbose(f"    → Format: {detected_format} (per-row, scale shape={scale_weight.shape})")
                    else:
                        detected_block_size = block_size
                        verbose(f"    → Format: {detected_format} (scale ndim={scale_weight.ndim}, assumed blockwise)")
                else:
                    detected_block_size = block_size
                    verbose(f"    → Format: {detected_format} (scale ndim={scale_weight.ndim}, assumed blockwise)")

                # Create .comfy_quant metadata
                detected_formats[detected_format] = detected_formats.get(detected_format, 0) + 1
                comfy_quant_tensor = create_comfy_quant_tensor(
                    detected_format, block_size=detected_block_size, full_precision_matrix_mult=None
                )
                output_tensors[f"{base_name}.comfy_quant"] = comfy_quant_tensor

                # Collect metadata if enabled
                if save_quant_metadata and quant_metadata_layers is not None:
                    meta_entry = {"format": detected_format}
                    if detected_format == "int8_blockwise" and detected_block_size is not None:
                        meta_entry["group_size"] = detected_block_size

                    quant_metadata_layers[base_name] = meta_entry

        else:
            # High-precision layer: keep weight, remove dummy scales
            hp_layers.append(base_name)
            output_tensors[f"{base_name}.weight"] = weight

            if scale_weight is not None:
                verbose(f"  Removing dummy scale_weight from high-precision layer: {base_name}")
            if scale_input is not None:
                verbose(f"  Removing dummy scale_input from high-precision layer: {base_name}")
            if weight_scale is not None:
                verbose(f"  Removing dummy weight_scale from high-precision layer: {base_name}")
            if input_scale is not None:
                verbose(f"  Removing dummy input_scale from high-precision layer: {base_name}")

    # Add other tensors (bias, norms, etc.) - also fix any incorrect comfy_quant structures
    fixed_comfy_quant_count = 0
    for key, tensor in other_tensors.items():
        if key.endswith(".comfy_quant"):
            base_name = key[:-len(".comfy_quant")]
            if base_name in folded_adaln_bases:
                verbose(f"  Skipping .comfy_quant for folded MiniMax-H3 rank-8 layer: {base_name}")
                continue
            fixed_tensor, was_fixed = fix_comfy_quant_params_structure(tensor)
            if was_fixed:
                fixed_comfy_quant_count += 1
            output_tensors[key] = fixed_tensor
        else:
            output_tensors[key] = tensor

    # Summary
    info("\n" + "-" * 60)
    info("Conversion Summary:")
    info(f"  INT8 layers:           {len(int8_layers)}")
    if already_converted:
        info(f"    (already converted): {len(already_converted)}")
    info(f"  High-precision layers: {len(hp_layers)}")
    info(f"  Other tensors:         {len(other_tensors)}")
    info(f"  Total output tensors:  {len(output_tensors)}")
    if detected_formats:
        info("  Detected formats:")
        for fmt, count in sorted(detected_formats.items(), key=lambda x: -x[1]):
            info(f"    {fmt}: {count} layers")
    else:
        info(f"  INT8 format (CLI):     {detected_format}")
        info(f"  Block size (CLI):      {detected_block_size}")
    if fixed_comfy_quant_count > 0:
        info(f"  Fixed comfy_quant:     {fixed_comfy_quant_count} (nested params → flat)")
    info("-" * 60)

    # Save output
    info(f"\nSaving to {output_file}...")
    try:
        os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else ".", exist_ok=True)
        # Prepare metadata - preserve original and add quant metadata if enabled
        output_metadata = dict(original_metadata)
        if save_quant_metadata and quant_metadata_layers:
            import json

            full_metadata = {"format_version": "1.0", "layers": quant_metadata_layers}
            output_metadata["_quantization_metadata"] = json.dumps(full_metadata)
        save_kwargs = {"metadata": output_metadata} if output_metadata else {}

        # Normalize any 1-element scale tensors to scalars
        output_tensors, normalized_count = normalize_tensorwise_scales(output_tensors, NORMALIZE_SCALES_ENABLED)
        if normalized_count > 0:
            verbose(f"  Normalized {normalized_count} scale tensors to scalars")
        save_file(output_tensors, output_file, **save_kwargs)

        info("Conversion complete!")
    except Exception as e:
        error(f"FATAL: Error saving file '{output_file}': {e}")
        return
