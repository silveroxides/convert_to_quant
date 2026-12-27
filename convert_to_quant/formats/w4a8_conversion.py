"""
W4A8 ConvRot conversion functions for convert_to_quant.

Converts safetensors models to W4A8 (4-bit codebook ConvRot weights, INT8 activations)
format with group-wise Hadamard rotation, dual scaling (weight_s_rel + weight_s_channel),
and per-layer float32 codebook (weight_codebook) for ComfyUI asym_w4a8_int8
(AsymW4A8Int8Layout) inference.
"""

import gc
import json
import os
import re
import shutil
import tempfile
from typing import Any, Dict, Optional

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from ..constants import COMPUTE_DTYPE, DEFAULT_CHUNK_ELEM_BUDGET, NORMALIZE_SCALES_ENABLED, SCALE_DTYPE, T5XXL_REMOVE_KEY_NAMES, W4A8_DEFAULT_CONVROT_GROUP_SIZE, W4A8_DEFAULT_GROUP_SIZE, W4A8_SCALE_REL_DTYPE, key_matches_model_filters, resolve_model_filter_patterns, resolve_model_filter_regexes
from ..converters.w4a8_converter import W4A8Converter
from ..utils.comfy_quant import create_comfy_quant_tensor, extract_comfy_quant_dicts
from ..utils.convrot import resolve_w4a8_convrot_group_size
from ..utils.logging import error, info, log_debug, minimal, verbose
from ..utils.memory_efficient_loader import UnifiedSafetensorsLoader
from ..utils.output_dtype import cast_unquantized_weights, compile_preserve_layers, resolve_output_dtype
from ..utils.tensor_utils import normalize_tensorwise_scales


@log_debug
def convert_to_w4a8(
    input_file: str,
    output_file: str,
    # Filter flags
    filter_flags: Optional[Dict[str, bool]] = None,
    exclude_layers: Optional[str] = None,
    # Quantization options
    simple: bool = True,
    convrot: bool = True,
    group_size: int = W4A8_DEFAULT_GROUP_SIZE,
    convrot_group_size: int = W4A8_DEFAULT_CONVROT_GROUP_SIZE,
    dynamic_convrot: bool = False,
    scale_dtype: torch.dtype = W4A8_SCALE_REL_DTYPE,
    scale_search: bool = False,
    calib_scale: float = 1.0,
    device: Optional[str] = None,
    # Calibration options for bias correction
    calib_samples: int = 256,
    calib_cpu: bool = False,
    seed: int = 42,
    # Metadata & preservation
    comfy_quant: bool = True,
    save_quant_metadata: bool = True,
    full_precision_matrix_mult: bool = False,
    low_memory: bool = False,
    output_dtype: str = "bfloat16",
    preserve_layers: Optional[str] = None,
    # Layer config overrides
    layer_config: Optional[dict] = None,
    layer_config_fullmatch: bool = False,
    # Memory-bounded optimization chunking
    chunk_budget: Optional[int] = None,
    row_chunk_size: Optional[int] = None,
    chunk_empty_cache: bool = True,
    **kwargs,
):
    """
    Convert a safetensors checkpoint to ComfyUI W4A8 (asym_w4a8_int8) format.
    """
    if not os.path.exists(input_file):
        error(f"ERROR: Input file does not exist: {input_file}")
        return

    out_dir = os.path.dirname(output_file)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    info(f"Processing: {input_file}\nOutput will be saved to: {output_file}")
    info("-" * 60)
    info("Target format: W4A8 (asym_w4a8_int8, 4-bit codebook ConvRot + INT8 activations)")
    info(f"Group size: {group_size}")
    info(f"ConvRot group size: {convrot_group_size}")
    info(f"Device: {target_device}")
    info("-" * 60)

    filter_flags = filter_flags or {}
    exclude_pattern = None
    if exclude_layers:
        try:
            exclude_pattern = re.compile(exclude_layers)
            info(f"Layer exclusion pattern enabled: '{exclude_layers}'")
        except re.error as e:
            error(f"ERROR: Invalid regex pattern '{exclude_layers}': {e}")
            return

    resolved_output_dtype = resolve_output_dtype(output_dtype)
    preserve_compiled = compile_preserve_layers(preserve_layers)

    loader = UnifiedSafetensorsLoader(input_file, low_memory=low_memory)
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
    existing_meta = loader.metadata()

    # Calibration cache configuration
    calib_cache_dir = None
    if low_memory and not calib_cpu:
        out_dir = os.path.dirname(os.path.abspath(output_file)) or "."
        os.makedirs(out_dir, exist_ok=True)
        calib_cache_dir = tempfile.mkdtemp(prefix="ctq_calib_", dir=out_dir)
        info(f"Using disk-based calibration cache: {calib_cache_dir}")

    # Pre-generate simulated calibration data by in_features if needed
    calibration_data_cache: Dict[int, Any] = {}
    torch.manual_seed(seed)
    seed_generator = torch.Generator(device="cpu")
    seed_generator.manual_seed(seed)
    minimal("Scanning model and preparing calibration data for bias adjustments...")
    for key in all_keys:
        if key.endswith(".weight") and loader.get_ndim(key) == 2:
            shape = loader.get_shape(key)
            in_features = shape[1]
            if in_features not in calibration_data_cache:
                verbose(f"  - Found new input dimension: {in_features}.")
                calib_tensor = torch.randn(
                    calib_samples,
                    in_features,
                    dtype=COMPUTE_DTYPE,
                    generator=seed_generator,
                    device="cpu",
                )
                if calib_cache_dir:
                    cache_path = os.path.join(calib_cache_dir, f"calib_{in_features}.safetensors")
                    save_file({"calib_data": calib_tensor}, cache_path)
                    calibration_data_cache[in_features] = cache_path
                    del calib_tensor
                else:
                    calibration_data_cache[in_features] = calib_tensor
    info("Simulated calibration data generated.\n")

    resolved_chunk_budget = DEFAULT_CHUNK_ELEM_BUDGET if chunk_budget is None else chunk_budget
    converter = W4A8Converter(
        convrot=convrot,
        convrot_group_size=convrot_group_size,
        group_size=group_size,
        dynamic_convrot=dynamic_convrot,
        scale_dtype=scale_dtype,
        scale_search=scale_search,
        device=target_device,
        no_learned_rounding=simple,
        calib_scale=calib_scale,
        has_bias=True,
        low_memory=low_memory,
        chunk_budget=resolved_chunk_budget,
        row_chunk_size=row_chunk_size,
        chunk_empty_cache=chunk_empty_cache,
        **kwargs,
    )
    int8_convrot64_converter = None

    weight_keys = sorted([k for k in all_keys if k.endswith(".weight") and loader.get_ndim(k) == 2])
    total_weights = len(weight_keys)
    info(f"Found {total_weights} 2D weight tensors to process.")

    new_tensors: Dict[str, torch.Tensor] = {}
    quant_metadata_layers: Optional[Dict[str, dict]] = {} if save_quant_metadata else None
    quantized_weight_keys = set()
    skipped_count = 0
    processed_count = 0

    for i, key in enumerate(weight_keys):
        base_name = key[:-7]  # strip '.weight'
        bias_key = f"{base_name}.bias"
        has_bias = bias_key in all_keys

        # T5XXL decoder tensors are always removed (not quantized, not kept)
        if filter_flags.get("t5xxl") and any(n in key for n in T5XXL_REMOVE_KEY_NAMES):
            info(f"({i + 1}/{total_weights}) Removing T5XXL decoder tensor: {key}")
            skipped_count += 1
            continue

        # Check explicit layer config skip
        if layer_config:
            from ..config.layer_config import get_layer_settings

            cfg = get_layer_settings(key, layer_config, fullmatch=layer_config_fullmatch)
            if cfg and cfg.get("skip", False):
                info(f"({i + 1}/{total_weights}) Skipping (layer-config): {key}")
                new_tensors[key] = loader.get_tensor(key).to(device="cpu")
                loader.mark_processed(key)
                skipped_count += 1
                continue

        # Check filter exclusions
        is_excluded = False
        exclusion_reason = ""
        matched_filter = key_matches_model_filters(key, resolved_filter_patterns, resolved_filter_regexes)
        if matched_filter is not None:
            is_excluded = True
            exclusion_reason = f"{matched_filter} filter"

        if not is_excluded and exclude_pattern and exclude_pattern.search(key):
            is_excluded = True
            exclusion_reason = "regex exclusion"

        if is_excluded:
            info(f"({i + 1}/{total_weights}) Skipping (exclusion: {exclusion_reason}): {key}")
            new_tensors[key] = loader.get_tensor(key).to(device="cpu")
            loader.mark_processed(key)
            skipped_count += 1
            continue

        original_tensor = loader.get_tensor(key)
        if original_tensor.numel() == 0 or original_tensor.ndim != 2:
            new_tensors[key] = original_tensor.to(device="cpu")
            skipped_count += 1
            continue

        if (
            filter_flags.get("minimaxh3") and "adaln_proj" in key and "final_layer" not in key and original_tensor.ndim == 2
            and original_tensor.shape[1] <= 8
        ):
            info(f"({i + 1}/{total_weights}) Skipping MiniMax-H3 folded rank-8 layer: {key}")
            new_tensors[key] = original_tensor.to(device="cpu", dtype=original_tensor.dtype)
            loader.mark_processed(key)
            skipped_count += 1
            continue

        in_features = original_tensor.shape[1]
        resolved_convrot_gs = resolve_w4a8_convrot_group_size(
            in_features,
            requested_group_size=convrot_group_size,
            dynamic=dynamic_convrot,
        )
        w4a8_compatible = (in_features % group_size == 0 and resolved_convrot_gs is not None)
        use_int8_convrot64_fallback = (not w4a8_compatible) and (in_features % 64 == 0)
        if not w4a8_compatible and not use_int8_convrot64_fallback:
            info(
                f"({i + 1}/{total_weights}) Skipping (incompatible shape K={in_features} for "
                f"group_size={group_size}, convrot_group_size={convrot_group_size}, and not divisible by 64 for INT8 ConvRot-64): {key}"
            )
            new_tensors[key] = original_tensor.to(device="cpu")
            loader.mark_processed(key)
            skipped_count += 1
            continue

        calib_entry = calibration_data_cache.get(in_features)
        calib_data_loaded = False
        if isinstance(calib_entry, str):
            with safe_open(calib_entry, framework="pt", device="cpu") as f:
                calib_data = f.get_tensor("calib_data")
            calib_data_loaded = True
        else:
            calib_data = calib_entry

        quantized_orig_dtype = str(resolved_output_dtype)
        if use_int8_convrot64_fallback:
            if int8_convrot64_converter is None:
                from ..converters.learned_rounding import LearnedRoundingConverter

                int8_convrot64_converter = LearnedRoundingConverter(
                    target_format="int8",
                    scaling_mode="row",
                    convrot=True,
                    convrot_group_size=64,
                    dynamic_convrot=False,
                    no_learned_rounding=simple,
                    device=target_device,
                    calib_scale=calib_scale,
                    low_memory=low_memory,
                    chunk_budget=resolved_chunk_budget,
                    row_chunk_size=row_chunk_size,
                    chunk_empty_cache=chunk_empty_cache,
                    **kwargs,
                )
            info(
                f"({i + 1}/{total_weights}) Falling back to INT8 rowwise + ConvRot-64 "
                f"(K={in_features} not compatible with W4A8): {key}"
            )
            q_tensor, dequant_s, dequant_w, extra_tensors = int8_convrot64_converter.convert(
                original_tensor,
                key=key,
                depth=-1,
                calibration_data=calib_data,
                has_bias=has_bias,
            )
            if calib_data_loaded and calib_data is not None:
                del calib_data

            new_tensors[key] = q_tensor.to(device="cpu")
            new_tensors[f"{base_name}.weight_scale"] = dequant_s.to(device="cpu", dtype=SCALE_DTYPE).detach().clone()
            quantized_weight_keys.add(key)
            processed_count += 1

            if comfy_quant:
                new_tensors[f"{base_name}.comfy_quant"] = create_comfy_quant_tensor(
                    "int8_tensorwise",
                    convrot=True,
                    convrot_groupsize=64,
                    per_row=True,
                    full_precision_matrix_mult=full_precision_matrix_mult if full_precision_matrix_mult else None,
                    orig_dtype=quantized_orig_dtype,
                )
            if save_quant_metadata and quant_metadata_layers is not None:
                meta_entry = {
                    "format": "int8_tensorwise",
                    "orig_dtype": quantized_orig_dtype,
                    "convrot": True,
                    "convrot_groupsize": 64,
                }
                if full_precision_matrix_mult:
                    meta_entry["full_precision_matrix_mult"] = True
                quant_metadata_layers[base_name] = meta_entry

            info(f"    - Final Weight shape        : {list(q_tensor.shape)}")
            info(f"    - Final Dequant Scale shape : {list(dequant_s.shape)}")
            info("-" * 60)
            s_rel = s_channel = codebook = None
        else:
            info(f"({i + 1}/{total_weights}) Processing (W4A8 asym_w4a8_int8): {key}")
            q_tensor, s_rel, s_channel, codebook, dequant_w, extra_tensors = converter.convert(
                original_tensor,
                key=key,
                depth=-1,
                calibration_data=calib_data,
                has_bias=has_bias,
            )

            if calib_data_loaded and calib_data is not None:
                del calib_data

            new_tensors[key] = q_tensor.to(device="cpu")
            new_tensors[f"{base_name}.weight_s_rel"] = s_rel.to(device="cpu")
            new_tensors[f"{base_name}.weight_s_channel"] = s_channel.to(device="cpu", dtype=SCALE_DTYPE)
            new_tensors[f"{base_name}.weight_codebook"] = codebook.to(device="cpu", dtype=torch.float32)
            quantized_weight_keys.add(key)
            processed_count += 1
            used_convrot_gs = converter.last_group_size or resolved_convrot_gs
            used_quant_gs = converter.last_quant_group_size or group_size

            if comfy_quant:
                comfy_meta = create_comfy_quant_tensor(
                    "asym_w4a8_int8",
                    block_size=used_quant_gs,
                    convrot_groupsize=used_convrot_gs,
                    full_precision_matrix_mult=full_precision_matrix_mult if full_precision_matrix_mult else None,
                    orig_dtype=quantized_orig_dtype,
                )
                new_tensors[f"{base_name}.comfy_quant"] = comfy_meta

            if save_quant_metadata and quant_metadata_layers is not None:
                meta_entry = {
                    "format": "asym_w4a8_int8",
                    "orig_dtype": quantized_orig_dtype,
                    "group_size": used_quant_gs,
                    "convrot_groupsize": used_convrot_gs,
                }
                if full_precision_matrix_mult:
                    meta_entry["full_precision_matrix_mult"] = True
                quant_metadata_layers[base_name] = meta_entry

            # Final shape outputs
            info(f"    - Final Weight shape        : {list(q_tensor.shape)}")
            info(f"    - Final W4A8 s_rel shape    : {list(s_rel.shape)} ({s_rel.dtype})")
            info(f"    - Final W4A8 s_channel shape: {list(s_channel.shape)}")
            info(f"    - Final W4A8 codebook shape : {list(codebook.shape)} ({codebook.dtype})")
            info("-" * 60)

        # Apply residual bias correction if generated
        if has_bias and "bias_correction" in extra_tensors:
            with torch.no_grad():
                original_bias = loader.get_tensor(bias_key)
                bias_adj = extra_tensors["bias_correction"].to(dtype=COMPUTE_DTYPE)
                corrected_bias = (original_bias.to(dtype=COMPUTE_DTYPE) + bias_adj).to(dtype=original_bias.dtype)
                new_tensors[bias_key] = corrected_bias.cpu()
                loader.mark_processed(bias_key)
                info(f"  - Applied residual bias correction to: {bias_key}")
                verbose(
                    f"    - Original bias mean : {original_bias.mean().item():.6f}\n"
                    f"    - Corrected bias mean: {corrected_bias.mean().item():.6f}"
                )

        loader.mark_processed(key)
        del original_tensor, q_tensor, s_rel, s_channel, codebook, dequant_w
        if low_memory:
            gc.collect()
        if target_device == "cuda":
            torch.cuda.empty_cache()

    # Copy remaining tensors (bias, norms, embeddings, etc.)
    for key in all_keys:
        if filter_flags.get("t5xxl") and any(n in key for n in T5XXL_REMOVE_KEY_NAMES):
            continue
        if key not in new_tensors:
            new_tensors[key] = loader.get_tensor(key)

    cast_count = cast_unquantized_weights(
        new_tensors,
        quantized_weight_keys,
        resolved_output_dtype,
        preserve_compiled,
        filter_flags,
        exclude_pattern=exclude_pattern,
    )
    if cast_count > 0:
        info(f"Cast {cast_count} unquantized tensors to {resolved_output_dtype}.")

    new_tensors, _ = normalize_tensorwise_scales(new_tensors, NORMALIZE_SCALES_ENABLED)

    # Metadata assembly matching ComfyUI format_version 1.0 schema
    final_meta = dict(existing_meta) if existing_meta else {}
    if save_quant_metadata and quant_metadata_layers:
        full_metadata = {
            "format_version": "1.0",
            "layers": quant_metadata_layers,
        }
        final_meta["_quantization_metadata"] = json.dumps(full_metadata)

    loader.close()
    if calib_cache_dir and os.path.exists(calib_cache_dir):
        shutil.rmtree(calib_cache_dir)

    info(f"Saving {len(new_tensors)} tensors to {output_file}...")
    save_file(new_tensors, output_file, metadata=final_meta)
    info(f"Successfully converted model to W4A8 (asym_w4a8_int8): {output_file}")
    info("-" * 60)
    info("Summary:")
    info(f"  - Original tensor count : {len(all_keys)}")
    info(f"  - Weights processed     : {processed_count}")
    info(f"  - Weights skipped       : {skipped_count}")
    info(f"  - Final tensor count    : {len(new_tensors)}")
    info("-" * 60)
    info("Conversion complete!")
