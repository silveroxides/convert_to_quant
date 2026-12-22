"""Output dtype policy for quantized and unquantized model weights."""

import re
from typing import Dict, Iterable, Optional, Pattern, Union

import torch

from ..constants import AVOID_KEY_NAMES, key_matches_model_filters, resolve_model_filter_patterns, resolve_model_filter_regexes
from .comfy_quant import extract_comfy_quant_dicts

OUTPUT_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}

_CASTABLE_WEIGHT_DTYPES = {
    torch.bfloat16,
    torch.float16,
    torch.float32,
    torch.float64,
}


def resolve_output_dtype(value: Union[str, torch.dtype]) -> torch.dtype:
    if isinstance(value, torch.dtype):
        if value not in OUTPUT_DTYPES.values():
            raise ValueError("output_dtype must be torch.bfloat16 or torch.float16")
        return value

    try:
        return OUTPUT_DTYPES[value]
    except (KeyError, TypeError) as exc:
        raise ValueError("output_dtype must be 'bfloat16' or 'float16'") from exc


def compile_preserve_layers(pattern: Optional[str]) -> Optional[Pattern[str]]:
    if not pattern:
        return None
    try:
        return re.compile(pattern)
    except re.error as exc:
        raise ValueError(f"Invalid preserve-layers regex '{pattern}': {exc}") from exc


def _is_excluded_key(
    key: str,
    exclude_pattern: Optional[Pattern[str]],
    resolved_filter_patterns: Dict[str, tuple],
    resolved_filter_regexes: Optional[Dict[str, tuple]] = None,
) -> bool:
    """Return True when *key* is excluded/skipped via --exclude-layers, AVOID_KEY_NAMES, or any active filter."""
    if exclude_pattern and exclude_pattern.search(key):
        return True
    if any(pattern in key for pattern in AVOID_KEY_NAMES):
        return True
    return key_matches_model_filters(key, resolved_filter_patterns, resolved_filter_regexes) is not None


def cast_unquantized_weights(
    tensors: Dict[str, torch.Tensor],
    quantized_weight_keys: Iterable[str],
    output_dtype: Union[str, torch.dtype],
    preserve_pattern: Optional[Pattern[str]],
    filter_flags: Optional[Dict[str, bool]],
    exclude_pattern: Optional[Pattern[str]] = None,
) -> int:
    target_dtype = resolve_output_dtype(output_dtype)
    quantized_keys = set(quantized_weight_keys)
    cast_count = 0
    tensor_shapes = {k: tuple(t.shape) for k, t in tensors.items()}
    comfy_quant_dicts = extract_comfy_quant_dicts(tensors) if any(k.endswith(".comfy_quant") for k in tensors) else None
    resolved_filter_patterns = resolve_model_filter_patterns(
        filter_flags or {},
        tensors.keys(),
        tensor_shapes=tensor_shapes,
        comfy_quant_dicts=comfy_quant_dicts,
    )
    resolved_filter_regexes = resolve_model_filter_regexes(filter_flags or {})

    for key, tensor in tensors.items():
        if not key.endswith(".weight") or key in quantized_keys or tensor.ndim != 2:
            continue
        if tensor.dtype not in _CASTABLE_WEIGHT_DTYPES:
            continue

        if (preserve_pattern and preserve_pattern.search(key)
            ) or _is_excluded_key(key, exclude_pattern, resolved_filter_patterns, resolved_filter_regexes):
            requested_dtype = tensor.dtype
        else:
            requested_dtype = target_dtype

        if tensor.dtype != requested_dtype:
            tensors[key] = tensor.to(dtype=requested_dtype)
            cast_count += 1

    return cast_count
