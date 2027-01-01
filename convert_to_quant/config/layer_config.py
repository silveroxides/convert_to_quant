"""
Layer configuration loading and matching for convert_to_quant.

Provides regex-based layer pattern matching for per-layer quantization settings.
"""

import json
import math
import os
import re
import struct
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

from ..constants import VALID_QUANT_FORMATS


def pattern_specificity(pattern: str) -> tuple:
    """
    Calculate specificity score for a regex pattern.
    Higher score = more specific pattern.

    Priority rules:
    1. Tier 0 (highest): Pattern has explicit numbers (``\\d`` or literal digits) AND 8+ literal chars
    2. Tier 1: Longer literal length

    Returns:
        (tier, score) tuple for sorting - lower tier and higher score = more specific
    """
    if pattern.startswith("_"):
        return (999, 0)  # Special keys like _default have lowest priority

    # Count literal characters (exclude regex metacharacters)
    # Remove common regex patterns to get approximate literal length
    literal_pattern = re.sub(r"\\.|\\[.*?\\]|\\(.*?\\)|[.*+?^${}|\\\\]", "", pattern)
    literal_len = len(literal_pattern)

    # Check if pattern has explicit numbers (literal digits or \\d patterns)
    has_number = bool(re.search(r"\\d|\\\\d", pattern))

    # Tier 0: numbers + 8+ literal chars (very specific layers)
    tier = 0 if (has_number and literal_len >= 8) else 1

    return (tier, literal_len)


def validate_and_compile_layer_config(config: Dict[str, Any], source: str = "layer config") -> Dict[str, Any]:
    """
    Validate and compile a layer configuration dict (regex mode).

    Shallow-copies the input dict before storing ``_compiled_patterns`` so caller
    dicts (such as built-in presets) are never mutated.

    Raises:
        ValueError: If config has invalid format, unknown quant format, or invalid regex

    Returns:
        Validated config dict with compiled regex patterns
    """
    if not isinstance(config, dict):
        raise ValueError(f"{source} must be a JSON object, got {type(config).__name__}")

    config = dict(config)

    # Validate each entry and compile regex patterns
    compiled_patterns = {}
    for key, settings in config.items():
        if key.startswith("_"):
            # Validate _default has valid format if format is specified
            if key == "_default" and isinstance(settings, dict):
                if "format" in settings:
                    fmt = settings["format"]
                    if not fmt:  # Empty string check
                        raise ValueError("_default has empty 'format' field. Use skip:true to skip, or specify a valid format.")
                    if fmt not in VALID_QUANT_FORMATS:
                        raise ValueError(f"_default has invalid format '{fmt}'. Valid formats: {sorted(VALID_QUANT_FORMATS)}")
            continue

        if not isinstance(settings, dict):
            raise ValueError(f"Layer config entry '{key}' must be an object, got {type(settings).__name__}")

        # Validate regex pattern
        try:
            compiled_patterns[key] = re.compile(key)
        except re.error as e:
            raise ValueError(f"Layer config entry '{key}' has invalid regex pattern: {e}")

        # skip:true entries don't need format
        if settings.get("skip", False):
            continue

        if "format" not in settings:
            raise ValueError(f"Layer config entry '{key}' missing required 'format' field (or set skip:true)")

        fmt = settings["format"]
        if not fmt:  # Empty string check
            raise ValueError(
                f"Layer config entry '{key}' has empty 'format' field. Use skip:true to skip, or specify a valid format."
            )
        if fmt not in VALID_QUANT_FORMATS:
            raise ValueError(
                f"Layer config entry '{key}' has invalid format '{fmt}'. Valid formats: {sorted(VALID_QUANT_FORMATS)}"
            )

    # Store compiled patterns in config for reuse
    config["_compiled_patterns"] = compiled_patterns

    print(f"Loaded {source} with {len([k for k in config if not k.startswith('_')])} layer patterns (regex mode)")
    return config


def load_layer_config(config_path: str) -> Dict[str, Any]:
    """
    Load and validate layer configuration from JSON file.

    Patterns are now regex patterns (using re.search matching).

    Raises:
        FileNotFoundError: If config file doesn't exist
        ValueError: If config has invalid format, unknown quant format, or invalid regex

    Returns:
        Validated config dict with compiled regex patterns
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Layer config file not found: {config_path}")

    with open(config_path, "r") as f:
        config = json.load(f)

    return validate_and_compile_layer_config(config, source=f"layer config '{config_path}'")


def get_layer_settings(layer_key: str, config: Dict[str, Any], fullmatch: bool = False) -> Optional[Dict[str, Any]]:
    """
    Find the most specific matching config entry for a layer using regex.

    Args:
        layer_key: Full layer name (e.g., "double_blocks.0.img_attn.proj.weight")
        config: Layer config dict (with _compiled_patterns from load_layer_config)
        fullmatch: If True, use re.fullmatch (pattern must match entire string).
                   If False (default), use re.search (pattern matches anywhere).

    Returns:
        Settings dict for the layer, or None if no match and no _default
    """
    # Strip .weight suffix for matching
    base_key = layer_key[:-7] if layer_key.endswith(".weight") else layer_key

    # Get compiled patterns (or compile on demand for backwards compatibility)
    compiled_patterns = config.get("_compiled_patterns", {})

    # Find all matching patterns using regex
    matches = []
    for pattern, settings in config.items():
        if pattern.startswith("_"):
            continue

        # Use pre-compiled pattern if available, otherwise compile
        regex = compiled_patterns.get(pattern)
        if regex is None:
            try:
                regex = re.compile(pattern)
            except re.error:
                continue  # Skip invalid patterns

        # Use fullmatch or search based on flag
        match_result = regex.fullmatch(base_key) if fullmatch else regex.search(base_key)
        if match_result:
            specificity = pattern_specificity(pattern)
            matches.append((specificity, pattern, settings))

    if matches:
        # Sort by (tier asc, score desc) - most specific first
        matches.sort(key=lambda x: (x[0][0], -x[0][1]))
        _, best_pattern, best_settings = matches[0]
        return best_settings

    # Fall back to _default if present
    return config.get("_default")


def generate_config_template(input_file: str, output_path: str, block_size: int = 128):
    """
    Generate a JSON config template from model, with viable layers and empty format.

    Args:
        input_file: Path to input safetensors file
        output_path: Path to write the template JSON
        block_size: Block size to check divisibility against (for block-based formats)

    Returns:
        Tuple of (viable_count, skipped_count)
    """
    print(f"Generating layer config template from: {input_file}")
    print("-" * 60)

    # Load tensor shapes directly from safetensors JSON header (zero safe_open / mmap)
    try:
        weight_shapes = read_safetensors_weight_shapes(input_file)
    except Exception as e:
        raise RuntimeError(f"Error reading model file: {e}")

    weight_keys = list(weight_shapes.keys())
    print(f"Found {len(weight_keys)} weight tensors")

    config = {"_default": {"format": ""}, "_exclusions": []}

    viable_count = 0
    skipped_count = 0
    skipped_reasons = {}

    for key in tqdm(weight_keys, desc="Analyzing layers"):
        shape = weight_shapes[key]
        base_name = key[:-7]  # Remove .weight suffix

        # Check viability
        skip_reason = None
        if math.prod(shape) == 0:
            skip_reason = "empty tensor"
        elif len(shape) != 2:
            skip_reason = f"non-2D ({len(shape)}D)"
        elif shape[0] < 16 or shape[1] < 16:
            skip_reason = f"too small ({shape})"

        if skip_reason:
            skipped_count += 1
            skipped_reasons.setdefault(skip_reason, []).append(base_name)
            continue

        # Add to template with shape info as comment
        config[base_name] = {"format": "", "_shape": list(shape)}
        viable_count += 1

    # Write template
    with open(output_path, "w") as f:
        json.dump(config, f, indent=2)

    print("-" * 60)
    print("Template Summary:")
    print(f"  Viable layers:  {viable_count}")
    print(f"  Skipped layers: {skipped_count}")
    if skipped_reasons:
        print("  Skip reasons:")
        for reason, layers in skipped_reasons.items():
            print(f"    {reason}: {len(layers)} layers")
    print(f"\nTemplate written to: {output_path}")
    print("Edit the template to set 'format' for each layer (float8_e4m3fn, int8_blockwise, etc.)")

    return viable_count, skipped_count


# --- Built-in Per-Model, Per-Format Quantization Presets ---
# Derived directly from decoded Comfy-Org *.comfy_quant and _quantization_metadata payloads.
# Accessed strictly through --quant-preset / --list-quant-presets / --export-quant-preset;
# never alters existing MODEL_FILTERS boolean CLI flags.
_INT8_CONVROT_256 = {
    "format": "int8_tensorwise",
    "scaling_mode": "row",
    "convrot": True,
    "convrot_group_size": 256,
}
_INT8_CONVROT_64 = {
    "format": "int8_tensorwise",
    "scaling_mode": "row",
    "convrot": True,
    "convrot_group_size": 64,
}
_INT8_CONVROT_16 = {
    "format": "int8_tensorwise",
    "scaling_mode": "row",
    "convrot": True,
    "convrot_group_size": 16,
}
_W3A8_DEFAULT = {
    "format": "w3a8_int8",
    "group_size": 16,
    "convrot": True,
    "convrot_group_size": 256,
}
_W4A8_DEFAULT = {
    "format": "asym_w4a8_int8",
    "group_size": 16,
    "convrot": True,
    "convrot_group_size": 256,
}
_W5A8_DEFAULT = {
    "format": "w5a8_int8",
    "group_size": 16,
    "convrot": True,
    "convrot_group_size": 256,
}
_W6A8_DEFAULT = {
    "format": "w6a8_int8",
    "group_size": 32,
    "convrot": True,
    "convrot_group_size": 256,
}

MODEL_QUANT_PRESETS: Dict[str, Dict[str, Any]] = {
    # --- Boogu-Image ---
    "boogu_fp8_scaled": {
        "family": "boogu",
        "description": "Boogu-Image FP8 scaled: 7 BF16 skips + 124 to_k/to_v full_precision_matrix_mult=true",
        "config": {
            "_default": {
                "format": "float8_e4m3fn"
            },
            r"(?:^|\.)(?:norm_out\.linear_[12]|ref_image_patch_embedder|time_caption_embed\.|x_embedder|image_index_embedding)":
            {
                "skip": True
            },
            r"\.(?:to_k|to_v|img_to_k|img_to_v|instruct_to_k|instruct_to_v)$": {
                "format": "float8_e4m3fn",
                "full_precision_matrix_mult": True
            },
        },
    },
    "boogu_nvfp4": {
        "family": "boogu",
        "description": "Boogu-Image NVFP4: 7 BF16 skips + FPMM=true on to_k/to_v/to_out/linear_2/norm1",
        "config": {
            "_default": {
                "format": "nvfp4"
            },
            r"(?:^|\.)(?:norm_out\.linear_[12]|ref_image_patch_embedder|time_caption_embed\.|x_embedder|image_index_embedding)":
            {
                "skip": True
            },
            r"\.(?:to_k|to_v|img_to_k|img_to_v|instruct_to_k|instruct_to_v|to_out\.|img_out|instruct_out|(?:img_|instruct_)?feed_forward\.linear_2|norm\d\.linear|img_norm\d\.linear|instruct_norm\d\.linear)":
            {
                "format": "nvfp4",
                "full_precision_matrix_mult": True,
            },
        },
    },
    "boogu_int8_convrot": {
        "family": "boogu",
        "description":
        "Boogu-Image INT8 ConvRot (hotfix): 7 BF16 skips + 364 ConvRot-16 + 130 ConvRot-256 (feed_forward.linear_2/norm*.linear)",
        "config": {
            "_default": dict(_INT8_CONVROT_16),
            r"(?:^|\.)(?:norm_out\.linear_[12]|ref_image_patch_embedder|time_caption_embed\.|x_embedder|image_index_embedding)":
            {
                "skip": True
            },
            r"\.(?:(?:img_|instruct_)?feed_forward\.linear_2|(?:img_|instruct_)?norm\d\.linear)$": dict(_INT8_CONVROT_256),
        },
    },
    # --- Ideogram-4 ---
    "ideogram4_fp8_scaled": {
        "family": "ideogram4",
        "description": "Ideogram-4 FP8 scaled: skips only embed_image_indicator (211 quantized, 1 BF16)",
        "config": {
            "_default": {
                "format": "float8_e4m3fn"
            },
            r"embed_image_indicator": {
                "skip": True
            },
        },
    },
    "ideogram4_nvfp4_mixed": {
        "family": "ideogram4",
        "description": "Ideogram-4 NVFP4 mixed: 170 NVFP4 + 41 FP8 (adaln/final/input/t_embedding/llm_cond) + 1 BF16",
        "config": {
            "_default": {
                "format": "nvfp4"
            },
            r"embed_image_indicator": {
                "skip": True
            },
            r"(?:adaln_modulation|adaln_proj|final_layer\.|input_proj|llm_cond_proj|t_embedding\.)": {
                "format": "float8_e4m3fn"
            },
        },
    },
    "ideogram4_int8_convrot": {
        "family": "ideogram4",
        "description":
        "Ideogram-4 INT8 ConvRot-256: 8 BF16 skips (embed_image_indicator, adaln_proj, final_layer, input_proj, llm_cond_proj, t_embedding)",
        "config": {
            "_default": dict(_INT8_CONVROT_256),
            r"(?:embed_image_indicator|adaln_proj|final_layer\.|input_proj|llm_cond_proj|t_embedding\.)": {
                "skip": True
            },
        },
    },
    # --- HiDream-O1-Image ---
    "hidream_o1_fp8_scaled": {
        "family": "hidream_o1",
        "description": "HiDream-O1-Image FP8 scaled: FPMM=true everywhere except language_model mlp.gate_proj/up_proj",
        "config": {
            "_default": {
                "format": "float8_e4m3fn",
                "full_precision_matrix_mult": True
            },
            r"(?:visual\.patch_embed|visual\.pos_embed)": {
                "skip": True
            },
            r"language_model\.layers\.\d+\.mlp\.(?:gate_proj|up_proj)$": {
                "format": "float8_e4m3fn",
                "full_precision_matrix_mult": False
            },
        },
    },
    "hidream_o1_mxfp8": {
        "family": "hidream_o1",
        "description":
        "HiDream-O1-Image MXFP8: skips patch_embed/pos_embed/embed_tokens + FPMM=true except mlp.gate_proj/up_proj",
        "config": {
            "_default": {
                "format": "mxfp8",
                "full_precision_matrix_mult": True
            },
            r"(?:visual\.patch_embed|visual\.pos_embed|embed_tokens)": {
                "skip": True
            },
            r"language_model\.layers\.\d+\.mlp\.(?:gate_proj|up_proj)$": {
                "format": "mxfp8",
                "full_precision_matrix_mult": False
            },
        },
    },
    # --- Krea-2 ---
    "krea2_fp8_scaled": {
        "family": "krea2",
        "description": "Krea-2 FP8 scaled: 8 BF16 skips + 96 FPMM=true on attn.(gate|wo) and mlp.down",
        "config": {
            "_default": {
                "format": "float8_e4m3fn"
            },
            r"(?:^|\.)(?:firs|las|tml|last\.modulation|tpro|txtfusion\.projector|txtmlp\.)": {
                "skip": True
            },
            r"(?:blocks\.\d+\.attn\.(?:gate|wo)|blocks\.\d+\.mlp\.down)$": {
                "format": "float8_e4m3fn",
                "full_precision_matrix_mult": True
            },
        },
    },
    "krea2_mxfp8": {
        "family": "krea2",
        "description": "Krea-2 MXFP8: 8 BF16 skips + 96 FPMM=true on attn.(gate|wo) and mlp.down",
        "config": {
            "_default": {
                "format": "mxfp8"
            },
            r"(?:^|\.)(?:firs|las|tml|last\.modulation|tpro|txtfusion\.projector|txtmlp\.)": {
                "skip": True
            },
            r"(?:blocks\.\d+\.attn\.(?:gate|wo)|blocks\.\d+\.mlp\.down)$": {
                "format": "mxfp8",
                "full_precision_matrix_mult": True
            },
        },
    },
    "krea2_nvfp4": {
        "family": "krea2",
        "description": "Krea-2 NVFP4: 8 BF16 skips + 96 FPMM=true on attn.(gate|wo) and mlp.down",
        "config": {
            "_default": {
                "format": "nvfp4"
            },
            r"(?:^|\.)(?:firs|las|tml|last\.modulation|tpro|txtfusion\.projector|txtmlp\.)": {
                "skip": True
            },
            r"(?:blocks\.\d+\.attn\.(?:gate|wo)|blocks\.\d+\.mlp\.down)$": {
                "format": "nvfp4",
                "full_precision_matrix_mult": True
            },
        },
    },
    "krea2_int8_convrot": {
        "family": "krea2",
        "description": "Krea-2 INT8 ConvRot-256: 40 BF16 skips including txtfusion and txtmlp",
        "config": {
            "_default": dict(_INT8_CONVROT_256),
            r"(?:^|\.)(?:firs|las|tml|txtfusion\.|txtmlp\.|last\.modulation|tpro)": {
                "skip": True
            },
        },
    },
    # --- Wan / Bernini-R / SCAIL-2 / Wan-Dancer ---
    "wan_bernini_fp8_scaled": {
        "family": "wan",
        "description": "Wan 2.2 Bernini-R FP8 scaled: skips 6 non-block layers + 40 blocks.*.cross_attn.o (46 F16 skips)",
        "config": {
            "_default": {
                "format": "float8_e4m3fn"
            },
            r"(?:text_embedding|time_embedding|time_projection|head\.head|blocks\.\d+\.cross_attn\.o$)": {
                "skip": True
            },
        },
    },
    "wan_bernini_int8_convrot": {
        "family": "wan",
        "description": "Wan 2.2 Bernini-R INT8 ConvRot-256: skips 6 non-block layers (quantizes cross_attn.o)",
        "config": {
            "_default": dict(_INT8_CONVROT_256),
            r"(?:text_embedding|time_embedding|time_projection|head\.head)": {
                "skip": True
            },
        },
    },
    "wan_bernini_mxfp8": {
        "family": "wan",
        "description": "Wan 2.2 Bernini-R MXFP8: skips 6 non-block layers (quantizes cross_attn.o)",
        "config": {
            "_default": {
                "format": "mxfp8"
            },
            r"(?:text_embedding|time_embedding|time_projection|head\.head)": {
                "skip": True
            },
        },
    },
    "wan_dancer_fp8_scaled": {
        "family": "wan",
        "description": "Wan 2.2 Dancer FP8 scaled: FPMM=true on all 480 quantized transformer block layers",
        "config": {
            "_default": {
                "format": "float8_e4m3fn",
                "full_precision_matrix_mult": True
            },
            r"(?:text_embedding|time_embedding|time_projection|head\.head|head_global\.head|img_emb\.proj|img_emb_refimage\.proj|face_encoder|face_adapter|motion_encoder|music_encoder|music_injector|music_projection)":
            {
                "skip": True
            },
        },
    },
    "scail2_int8_convrot": {
        "family": "wan",
        "description": "Wan 2.1 SCAIL-2 INT8 ConvRot-256: 8 F16 skips including img_emb.proj",
        "config": {
            "_default": dict(_INT8_CONVROT_256),
            r"(?:img_emb\.proj|text_embedding|time_embedding|time_projection|head\.head)": {
                "skip": True
            },
        },
    },
    "scail2_nvfp4_mxfp8_mix": {
        "family": "wan",
        "description":
        "Wan 2.1 SCAIL-2 NVFP4/MXFP8 mix: 376 NVFP4 + 104 MXFP8 (all self_attn.o/v + blocks 0-3 & 36-39 ffn.0/self_attn.k/q) + 8 BF16 skips",
        "config": {
            "_default": {
                "format": "nvfp4"
            },
            r"(?:img_emb\.proj|text_embedding|time_embedding|time_projection|head\.head)": {
                "skip": True
            },
            r"(?:blocks\.\d+\.self_attn\.(?:o|v)|blocks\.(?:[0-3]|3[6-9])\.(?:ffn\.0|self_attn\.[kq]))$": {
                "format": "mxfp8"
            },
        },
    },
    # --- Z-Image / Z-Image-Turbo ---
    "zimage_int8_convrot": {
        "family": "zimage",
        "description": "Z-Image / Turbo INT8 ConvRot-256: 6 F32 skips (quantizes context_refiner and noise_refiner)",
        "config": {
            "_default": dict(_INT8_CONVROT_256),
            r"(?:t_embedder\.mlp|cap_embedder\.|final_layer\.|x_embedder)": {
                "skip": True
            },
        },
    },
    "zimage_nvfp4": {
        "family": "zimage",
        "description": "Z-Image / Turbo NVFP4: 28 BF16 skips including context_refiner and noise_refiner",
        "config": {
            "_default": {
                "format": "nvfp4"
            },
            r"(?:t_embedder\.mlp|cap_embedder\.|final_layer\.|x_embedder|context_refiner\.|noise_refiner\.)": {
                "skip": True
            },
        },
    },
    # --- Qwen-Image / Edit / Layered ---
    "qwen_image_fp8_mixed": {
        "family": "qwen_image",
        "description":
        "Qwen-Image FP8 mixed: 7 BF16 skips (incl. transformer_blocks.0.img_mod.1) + FPMM=true on all 839 transformer layers",
        "config": {
            "_default": {
                "format": "float8_e4m3fn",
                "full_precision_matrix_mult": True
            },
            r"(?:^|\.)(?:img_in|txt_in|norm_out\.linear|proj_out|time_text_embed\.timestep_embedder\.|transformer_blocks\.0\.img_mod\.1$)":
            {
                "skip": True
            },
        },
    },
    "qwen_image_int8_convrot": {
        "family": "qwen_image",
        "description": "Qwen-Image INT8 ConvRot-256: 6 BF16 skips",
        "config": {
            "_default": dict(_INT8_CONVROT_256),
            r"(?:^|\.)(?:img_in|txt_in|norm_out\.linear|proj_out|time_text_embed\.timestep_embedder\.)": {
                "skip": True
            },
        },
    },
    "qwen_image_nvfp4": {
        "family": "qwen_image",
        "description":
        "Qwen-Image NVFP4 mixed: 360 NVFP4 (attn.to_*/img_mlp) + 240 FP8 (img_mod/txt_mod/txt_mlp) + 246 BF16 skips (add_*_proj/to_add_out/embed/norm/out)",
        "config": {
            "_default": {
                "format": "nvfp4"
            },
            r"(?:^|\.)(?:img_in|txt_in|norm_out\.linear|proj_out|time_text_embed\.timestep_embedder\.)": {
                "skip": True
            },
            r"transformer_blocks\.\d+\.attn\.(?:add_[qkv]_proj|to_add_out)$": {
                "skip": True
            },
            r"transformer_blocks\.\d+\.(?:img_mod\.|txt_mod\.|txt_mlp\.)": {
                "format": "float8_e4m3fn"
            },
        },
    },
    # --- Qwen3.5 / Qwen3-VL / Gemma-4 Text Encoders ---
    "qwen35_int8_convrot": {
        "family": "qwen_vlm",
        "description":
        "Qwen3.5 INT8 ConvRot: 209 ConvRot-256 LM/MTP/embed/lm_head + 81 ConvRot-64 visual attn/fc1 + 27 ConvRot-16 visual fc2 + 52 BF16 skips",
        "config": {
            "_default": dict(_INT8_CONVROT_256),
            r"(?:linear_attn\.in_proj_[ab]|visual\.merger\.|visual\.pos_embed|mtp\.fc$)": {
                "skip": True
            },
            r"visual\.blocks\.\d+\.(?:attn\.|mlp\.linear_fc1$)": dict(_INT8_CONVROT_64),
            r"visual\.blocks\.\d+\.mlp\.linear_fc2$": dict(_INT8_CONVROT_16),
        },
    },
    "qwen35_w4a8": {
        "family": "qwen_vlm",
        "description":
        "Qwen3.5 W4A8 mixed: 200 asym_w4a8_int8 LM layers + 2 int8-256 (lm_head/embed_tokens) + 167 BF16 skips (visual.blocks/in_proj_a/b/merger/pos_embed/mtp)",
        "config": {
            "_default": dict(_W4A8_DEFAULT),
            r"(?:visual\.blocks\.|linear_attn\.in_proj_[ab]|visual\.merger\.|visual\.pos_embed|mtp\.)": {
                "skip": True
            },
            r"(?:^lm_head$|embed_tokens$)": dict(_INT8_CONVROT_256),
        },
    },
    "qwen38_27b_w4a8": {
        "family": "qwen_vlm",
        "description":
        "Qwen3.8-27B W4A8 mixed: 400 asym_w4a8_int8 LM + 81 int8-64 visual attn/fc1 + 27 int8-16 visual fc2 + 9 int8-256 (lm_head/embed_tokens/mtp.layers) + 100 BF16 skips",
        "config": {
            "_default": dict(_W4A8_DEFAULT),
            r"(?:linear_attn\.in_proj_[ab]|visual\.merger\.|visual\.pos_embed|mtp\.fc$)": {
                "skip": True
            },
            r"visual\.blocks\.\d+\.(?:attn\.|mlp\.linear_fc1$)": dict(_INT8_CONVROT_64),
            r"visual\.blocks\.\d+\.mlp\.linear_fc2$": dict(_INT8_CONVROT_16),
            r"(?:^lm_head$|embed_tokens$|mtp\.layers\.)": dict(_INT8_CONVROT_256),
        },
    },
    "qwen38_27b_wxa8_gptq": {
        "family": "qwen_vlm",
        "description":
        "Qwen3.8-27B WxA8 mixed: 208 asym_w4a8_int8 LM attn + 192 w3a8_int8 LM MLP + 1 w5a8_int8 lm_head + 7 w6a8_int8 mtp.layers + 81 int8-64 visual attn/fc1 + 27 int8-16 visual fc2 + 2 int8-256 (embed_tokens/mtp.fc) + 99 BF16 skips",
        "config": {
            "_default": dict(_W4A8_DEFAULT),
            r"(?:linear_attn\.in_proj_[ab]|visual\.merger\.|visual\.pos_embed)": {
                "skip": True
            },
            r"model\.language_model\.layers\.\d+\.mlp\.": dict(_W3A8_DEFAULT),
            r"^lm_head$": dict(_W5A8_DEFAULT),
            r"mtp\.layers\.": dict(_W6A8_DEFAULT),
            r"visual\.blocks\.\d+\.(?:attn\.|mlp\.linear_fc1$)": dict(_INT8_CONVROT_64),
            r"visual\.blocks\.\d+\.mlp\.linear_fc2$": dict(_INT8_CONVROT_16),
            r"(?:embed_tokens$|mtp\.fc$)": dict(_INT8_CONVROT_256),
        },
    },
    "qwen3vl_fp8_scaled": {
        "family": "qwen_vlm",
        "description": "Qwen3-VL FP8 scaled: skips visual tower, embed_tokens, lm_head",
        "config": {
            "_default": {
                "format": "float8_e4m3fn"
            },
            r"(?:visual\.|embed_tokens|lm_head)": {
                "skip": True
            },
        },
    },
    "qwen3vl_nvfp4": {
        "family": "qwen_vlm",
        "description": "Qwen3-VL NVFP4 mixed: 252 NVFP4 LM layers + 2 FP8 (lm_head/embed_tokens) + 117 BF16 visual skips",
        "config": {
            "_default": {
                "format": "nvfp4"
            },
            r"visual\.": {
                "skip": True
            },
            r"(?:^lm_head$|embed_tokens$)": {
                "format": "float8_e4m3fn",
                "full_precision_matrix_mult": False
            },
        },
    },
    "qwen3vl_w4a8": {
        "family": "qwen_vlm",
        "description":
        "Qwen3-VL W4A8 mixed: 252 asym_w4a8_int8 LM layers + 2 int8-256 (lm_head/embed_tokens) + 117 BF16 visual skips",
        "config": {
            "_default": dict(_W4A8_DEFAULT),
            r"visual\.": {
                "skip": True
            },
            r"(?:^lm_head$|embed_tokens$)": dict(_INT8_CONVROT_256),
        },
    },
    "qwen3vl_w6a8": {
        "family": "qwen_vlm",
        "description":
        "Qwen3-VL W6A8 mixed: 252 w6a8_int8 LM layers + 2 int8-256 (lm_head/embed_tokens) + 117 BF16 visual skips",
        "config": {
            "_default": dict(_W6A8_DEFAULT),
            r"visual\.": {
                "skip": True
            },
            r"(?:^lm_head$|embed_tokens$)": dict(_INT8_CONVROT_256),
        },
    },
    "qwen25_vl_7b_nvfp4": {
        "family": "qwen_vlm",
        "description":
        "Qwen2.5-VL 7B NVFP4 mixed: 196 NVFP4 LM layers + 2 FP8 FPMM=true (lm_head/embed_tokens) + 162 BF16 visual skips",
        "config": {
            "_default": {
                "format": "nvfp4"
            },
            r"visual\.": {
                "skip": True
            },
            r"(?:^lm_head$|embed_tokens$)": {
                "format": "float8_e4m3fn",
                "full_precision_matrix_mult": True
            },
        },
    },
    "gemma4_int8_convrot": {
        "family": "gemma4",
        "description":
        "Gemma-4 INT8 ConvRot-256: quantizes LM + audio/vision layers, skips projection/embedder BF16 layers (E2B/E4B/12B)",
        "config": {
            "_default": dict(_INT8_CONVROT_256),
            r"(?:audio_model\.output_proj|audio_model\.subsample_conv_projection\.input_proj_linear|audio_projector\.embedding_projection|per_layer_model_projection|multi_modal_projector\.embedding_projection|vision_model\.patch_embedder\.input_proj|vision_model\.patch_dense)":
            {
                "skip": True
            },
        },
    },
    "gemma4_w4a8": {
        "family": "gemma4",
        "description":
        "Gemma-4 W4A8 consumer-GPU mix: asym_w4a8_int8 LM + int8-256 embeddings/vision/audio towers + BF16 projection skips (E2B/E4B/12B)",
        "config": {
            "_default":
            dict(_W4A8_DEFAULT),
            r"(?:audio_model\.output_proj|audio_model\.subsample_conv_projection\.input_proj_linear|audio_projector\.embedding_projection|per_layer_model_projection|multi_modal_projector\.embedding_projection|vision_model\.patch_embedder\.input_proj|vision_model\.patch_dense)":
            {
                "skip": True
            },
            r"(?:embed_tokens$|embed_tokens_per_layer$|vision_model\.encoder\.layers\.|audio_model\.layers\.|per_layer_input_gate|per_layer_projection)":
            dict(_INT8_CONVROT_256),
        },
    },
    "gemma4_wxa8": {
        "family": "gemma4",
        "description":
        "Gemma-4 WxA8 compact consumer-GPU mix: asym_w4a8_int8 LM attn + w3a8_int8 LM MLP + int8-256 embeddings/vision/audio towers + BF16 skips (E2B/E4B/12B)",
        "config": {
            "_default":
            dict(_W4A8_DEFAULT),
            r"(?:audio_model\.output_proj|audio_model\.subsample_conv_projection\.input_proj_linear|audio_projector\.embedding_projection|per_layer_model_projection|multi_modal_projector\.embedding_projection|vision_model\.patch_embedder\.input_proj|vision_model\.patch_dense)":
            {
                "skip": True
            },
            r"(?:^|\.)layers\.\d+\.mlp\.(?:gate_proj|up_proj|down_proj|gate_up_proj)$":
            dict(_W3A8_DEFAULT),
            r"(?:embed_tokens$|embed_tokens_per_layer$|vision_model\.encoder\.layers\.|audio_model\.layers\.|per_layer_input_gate|per_layer_projection)":
            dict(_INT8_CONVROT_256),
        },
    },
    "gemma4_w6a8": {
        "family": "gemma4",
        "description":
        "Gemma-4 W6A8 quality consumer-GPU mix: w6a8_int8 LM + int8-256 embeddings/vision/audio towers + BF16 projection skips (E2B/E4B/12B)",
        "config": {
            "_default":
            dict(_W6A8_DEFAULT),
            r"(?:audio_model\.output_proj|audio_model\.subsample_conv_projection\.input_proj_linear|audio_projector\.embedding_projection|per_layer_model_projection|multi_modal_projector\.embedding_projection|vision_model\.patch_embedder\.input_proj|vision_model\.patch_dense)":
            {
                "skip": True
            },
            r"(?:embed_tokens$|embed_tokens_per_layer$|vision_model\.encoder\.layers\.|audio_model\.layers\.|per_layer_input_gate|per_layer_projection)":
            dict(_INT8_CONVROT_256),
        },
    },
    # --- MiniMax-H3 ---
    "minimax_h3_fp8_scaled": {
        "family": "minimaxh3",
        "description": "MiniMax-H3 FP8 scaled: FPMM=true on blocks.*.mlp.fc2 + standard embed/final/refiner skips",
        "config": {
            "_default": {
                "format": "float8_e4m3fn"
            },
            r"(?:audio_patch_proj|condition_proj|final_layer\.|time_embedder|token_refiner|video_patch_proj|adaln_proj|adaln_t_table)":
            {
                "skip": True
            },
            r"^blocks\.\d+\.mlp\.fc2$": {
                "format": "float8_e4m3fn",
                "full_precision_matrix_mult": True
            },
        },
    },
    "minimax_h3_w6a8": {
        "family": "minimaxh3",
        "description":
        "MiniMax-H3 W6A8 mixed: 201 w6a8_int8 (blocks + final_layer.video_out) + 8 int8-256 (token_refiner.blocks) + 55 unquantized skips",
        "config": {
            "_default": dict(_W6A8_DEFAULT),
            r"(?:audio_patch_proj|condition_proj|final_layer\.audio_out|final_layer\.adaln_proj|time_embedder|video_patch_proj|adaln_proj|adaln_t_table)":
            {
                "skip": True
            },
            r"token_refiner\.blocks\.": dict(_INT8_CONVROT_256),
        },
    },
    # --- Verified Comfy-Org Architectures Without Existing MODEL_FILTERS ---
    "ace_music_flash_int8_convrot": {
        "family": "ace_music_flash",
        "description":
        "ACE-Music-V1-Flash INT8 ConvRot-256: skips linear_attn.in_proj_a/b, embed_tokens, initial_state, diffusion embeddings/projections",
        "config": {
            "_default": dict(_INT8_CONVROT_256),
            r"(?:linear_attn\.in_proj_[ab]|embed_tokens|lm_head|initial_state|lm\.projection$|embeddings\.|flow_head|lyric_proj|proj_in|proj_out|prompt_proj|src_proj|t_embed\.mlp\.|target_proj)":
            {
                "skip": True
            },
        },
    },
    "joyai_int8_convrot": {
        "family": "joyai",
        "description": "JoyAI-Image-Edit INT8 ConvRot-256: 320 quantized layers + 6 condition_embedder/proj_out skips",
        "config": {
            "_default": dict(_INT8_CONVROT_256),
            r"(?:condition_embedder\.(?:text_embedder|time_embedder|time_proj)|proj_out$)": {
                "skip": True
            },
        },
    },
    "sensenova_u1_int8_convrot": {
        "family": "sensenova",
        "description":
        "SenseNova-U1 MoT INT8 ConvRot-256: skips 4 fm_modules embedder layers + FPMM=true on language_model.model.layers.0.mlp.down_proj",
        "config": {
            "_default": dict(_INT8_CONVROT_256),
            r"fm_modules\.(?:noise_scale_embedder|timestep_embedder)\.mlp": {
                "skip": True
            },
            r"language_model\.model\.layers\.0\.mlp\.down_proj$": {
                **_INT8_CONVROT_256,
                "full_precision_matrix_mult": True,
            },
        },
    },
    "yue2_int8_convrot": {
        "family": "yue2",
        "description": "YuE2 3B INT8 ConvRot-256: skips vae2llm projection",
        "config": {
            "_default": dict(_INT8_CONVROT_256),
            r"vae2llm": {
                "skip": True
            },
        },
    },
    "chroma1_hd_fp8": {
        "family": "chroma",
        "description": "Chroma1-HD FP8: skips distilled_guidance_layer, final_layer.linear, img_in, txt_in",
        "config": {
            "_default": {
                "format": "float8_e4m3fn"
            },
            r"(?:distilled_guidance_layer\.|final_layer\.linear|img_in$|txt_in$)": {
                "skip": True
            },
        },
    },
}


def get_all_quant_preset_names() -> Tuple[str, ...]:
    """Return sorted names of all static model presets and header-driven auto presets."""
    return tuple(sorted(list(MODEL_QUANT_PRESETS.keys()) + list(AUTO_QUANT_PRESETS.keys())))


def load_quant_preset(preset_name: str, input_file: Optional[str] = None) -> Dict[str, Any]:
    """Resolve, validate, and compile a built-in static or header-driven auto quantization preset."""
    key = preset_name.strip().lower()
    if key in MODEL_QUANT_PRESETS:
        return validate_and_compile_layer_config(MODEL_QUANT_PRESETS[key]["config"], source=f"quant preset '{key}'")
    if key in AUTO_QUANT_PRESETS:
        if not input_file:
            raise ValueError(f"Auto preset '{key}' requires an input safetensors file to inspect header shapes.")
        weight_shapes = read_safetensors_weight_shapes(input_file)
        raw_cfg = build_auto_preset_config(weight_shapes, key)
        return validate_and_compile_layer_config(raw_cfg, source=f"auto quant preset '{key}'")
    available = ", ".join(get_all_quant_preset_names())
    raise ValueError(f"Unknown --quant-preset '{preset_name}'. Available presets: {available}")


_CHECKPOINT_EXTENSIONS: Tuple[str, ...] = (".safetensors", ".pt", ".pth", ".bin", ".ckpt", ".gguf")


def export_quant_preset(preset_name: str, output_path: str, input_file: Optional[str] = None) -> str:
    """Write a built-in static or header-driven auto quantization preset to an editable JSON file."""
    key = preset_name.strip().lower()
    if key not in MODEL_QUANT_PRESETS and key not in AUTO_QUANT_PRESETS:
        available = ", ".join(get_all_quant_preset_names())
        raise ValueError(f"Unknown --export-quant-preset '{preset_name}'. Available presets: {available}")
    if output_path.lower().endswith(_CHECKPOINT_EXTENSIONS
                                    ) or (input_file and os.path.abspath(output_path) == os.path.abspath(input_file)):
        raise ValueError(
            f"Refusing to overwrite checkpoint path '{output_path}' with JSON. "
            "For model presets use: --export-quant-preset <PRESET> [OUTPUT_JSON]; "
            "for auto_* presets use: --export-quant-preset <AUTO_PRESET> <INPUT_SAFETENSORS> [OUTPUT_JSON]."
        )
    if key in MODEL_QUANT_PRESETS:
        cfg_to_write = MODEL_QUANT_PRESETS[key]["config"]
    else:
        if not input_file:
            raise ValueError(f"Auto preset '{key}' requires an input safetensors file to inspect header shapes.")
        weight_shapes = read_safetensors_weight_shapes(input_file)
        cfg_to_write = build_auto_preset_config(weight_shapes, key)
        validate_and_compile_layer_config(cfg_to_write, source=f"auto quant preset '{key}'")
    parent_dir = os.path.dirname(output_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(cfg_to_write, fh, indent=2)
    return output_path


def format_quant_presets_table() -> str:
    """Format built-in auto and per-model quantization presets grouped by family for CLI display."""
    by_family: Dict[str, List[Tuple[str, str]]] = {}
    for name, entry in sorted(MODEL_QUANT_PRESETS.items()):
        by_family.setdefault(entry["family"], []).append((name, entry["description"]))
    lines = ["Available --quant-preset configurations:", "=" * 60]
    lines.append("\n[auto] (header-driven consumer-GPU profiles — works on any ComfyUI model)")
    for name, entry in AUTO_QUANT_PRESETS.items():
        lines.append(f"  {name:<30} {entry['description']}")
    for family, items in sorted(by_family.items()):
        lines.append(f"\n[{family}]")
        for name, desc in items:
            lines.append(f"  {name:<30} {desc}")
    return "\n".join(lines)


# --- Architecture-Agnostic Shape-Aware Auto Quantization Presets (ComfyUI Keys Only) ---
_STRATEGY_WXA8_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "w3a8": _W3A8_DEFAULT,
    "w4a8": _W4A8_DEFAULT,
    "w5a8": _W5A8_DEFAULT,
    "w6a8": _W6A8_DEFAULT,
}

_INT8_CONVROT_BY_GS: Dict[int, Dict[str, Any]] = {
    256: _INT8_CONVROT_256,
    64: _INT8_CONVROT_64,
    16: _INT8_CONVROT_16,
}

AUTO_QUANT_PRESETS: Dict[str, Dict[str, Any]] = {
    "auto_int8": {
        "description": "Universal consumer-GPU INT8 ConvRot (adaptive 256/64/16 from K) with BF16 bottleneck skips",
        "tiers": {
            "bottleneck": "skip",
            "embedding": "int8",
            "multimodal_encoder": "int8",
            "boundary_block": "int8",
            "lm_head": "int8",
            "aux_head": "int8",
            "lm_mlp": "int8",
            "backbone": "int8",
        },
    },
    "auto_w4a8": {
        "description":
        "Consumer-GPU W4A8 ConvRot (asym_w4a8_int8) backbone + adaptive INT8 ConvRot embeddings/multimodal towers + BF16 skips",
        "tiers": {
            "bottleneck": "skip",
            "embedding": "int8",
            "multimodal_encoder": "int8",
            "boundary_block": "int8",
            "lm_head": "int8",
            "aux_head": "int8",
            "lm_mlp": "w4a8",
            "backbone": "w4a8",
        },
    },
    "auto_wxa8": {
        "description":
        "Qwen3.8-style mixed WxA8: W4A8 LM attn/backbone + W3A8 LM MLPs + W5A8 lm_head + W6A8 aux heads + adaptive INT8 embeddings/towers + BF16 skips",
        "tiers": {
            "bottleneck": "skip",
            "embedding": "int8",
            "multimodal_encoder": "int8",
            "boundary_block": "int8",
            "lm_head": "w5a8",
            "aux_head": "w6a8",
            "lm_mlp": "w3a8",
            "backbone": "w4a8",
        },
    },
    "auto_w6a8": {
        "description":
        "High-fidelity W6A8 ConvRot (w6a8_int8) backbone + adaptive INT8 ConvRot embeddings/multimodal towers + BF16 skips",
        "tiers": {
            "bottleneck": "skip",
            "embedding": "int8",
            "multimodal_encoder": "int8",
            "boundary_block": "int8",
            "lm_head": "int8",
            "aux_head": "w6a8",
            "lm_mlp": "w6a8",
            "backbone": "w6a8",
        },
    },
}

ALL_QUANT_PRESET_NAMES: Tuple[str, ...] = get_all_quant_preset_names()

# Strictly ComfyUI-format key classifiers (no raw HF Gemma 4 prefixes).
_COMFYUI_BOTTLENECK_RE = re.compile(
    r"vision_model\.patch_dense"
    r"|vision_model\.patch_embedder\.input_proj"
    r"|audio_projector\.embedding_projection"
    r"|multi_modal_projector\.embedding_projection"
    r"|audio_model\.output_proj"
    r"|audio_model\.subsample_conv_projection\.input_proj_linear"
    r"|per_layer_model_projection"
    r"|visual\.merger\."
    r"|visual\.pos_embed"
    r"|linear_attn\.in_proj_[ab]$"
    r"|mtp\.fc$"
    r"|relative_attention_bias"
    r"|embed_image_indicator"
    r"|(?:^|\.)(?:x_embedder|pixel_embedder|patch_embed|ref_image_patch_embedder|img_in|vid_in|vid_out|txt_in|img_emb\.proj)"
    r"|(?:^|\.)(?:audio_patch_proj|video_patch_proj|condition_proj|llm_cond_proj|input_proj)"
    r"|(?:^|\.)(?:time_embed|t_embed|s_embed|time_in|vector_in|guidance_in|time_projection|time_caption_embed|time_text_embed|text_embedding)"
    r"|(?:^|\.)(?:adaln_modulation|adaLN_modulation|adaln_proj|adaln_t_table)"
    r"|(?:^|\.)(?:final_layer\.|head\.head|norm_out\.linear|proj_out$)"
)
_COMFYUI_EMBEDDING_RE = re.compile(r"(?:^|\.)(?:embed_tokens|embed_tokens_per_layer)$")
_COMFYUI_MULTIMODAL_ENCODER_RE = re.compile(
    r"(?:^|\.)(?:visual\.blocks\.|vision_model\.encoder\.layers\.|audio_model\.layers\.|token_refiner\.blocks\.|context_refiner\.|per_layer_input_gate|per_layer_projection)"
)
_COMFYUI_LM_HEAD_RE = re.compile(r"^lm_head$")
_COMFYUI_AUX_HEAD_RE = re.compile(r"(?:^|\.)mtp\.layers\.")
_COMFYUI_LM_MLP_RE = re.compile(r"(?:^|\.)layers\.\d+\.mlp\.(?:gate_proj|up_proj|down_proj|gate_up_proj)$")
_BLOCK_STACK_RE = re.compile(r"^(?P<stack>.+?)\.(?P<idx>\d+)\.(?P<subkey>.+)$")


def largest_convrot_group_size(in_features: int, max_group_size: int = 256) -> Optional[int]:
    """Return the largest supported ConvRot group size (256, 64, 16) dividing in_features, or None."""
    if in_features <= 0:
        return None
    for gs in (256, 64, 16):
        if gs <= max_group_size and in_features % gs == 0:
            return gs
    return None


def read_safetensors_weight_shapes(input_file: str) -> Dict[str, Tuple[int, ...]]:
    """Read `.weight` tensor shapes directly from the safetensors JSON header without `safe_open` or mmap."""
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Input safetensors file not found: {input_file}")
    if not os.path.isfile(input_file):
        raise ValueError(f"Input safetensors path is not a file: {input_file}")
    try:
        file_size = os.path.getsize(input_file)
        if file_size < 8:
            raise ValueError(f"Invalid safetensors file (too small: {file_size} bytes): {input_file}")
        with open(input_file, "rb") as fh:
            header_size = struct.unpack("<Q", fh.read(8))[0]
            if header_size == 0 or header_size > file_size - 8 or header_size > 100 * 1024 * 1024:
                raise ValueError(f"Invalid safetensors header size ({header_size} bytes): {input_file}")
            header = json.loads(fh.read(header_size).decode("utf-8"))
    except (ValueError, OSError):
        raise
    except Exception as exc:
        raise ValueError(f"Failed to read safetensors header from '{input_file}': {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"Invalid safetensors header object in '{input_file}'")
    shapes: Dict[str, Tuple[int, ...]] = {}
    for key, meta in header.items():
        if key == "__metadata__" or not key.endswith(".weight"):
            continue
        if not isinstance(meta, dict) or "shape" not in meta:
            raise ValueError(f"Invalid safetensors tensor metadata for '{key}' in '{input_file}'")
        shapes[key] = tuple(int(dim) for dim in meta["shape"])
    return shapes


def classify_comfyui_layer_role(base_key: str, shape: Tuple[int, ...]) -> str:
    """Classify a ComfyUI-format layer weight into a semantic quantization tier role."""
    if len(shape) != 2 or min(shape) < 16:
        return "bottleneck"
    key = base_key[:-7] if base_key.endswith(".weight") else base_key
    if _COMFYUI_BOTTLENECK_RE.search(key):
        return "bottleneck"
    if _COMFYUI_EMBEDDING_RE.search(key):
        return "embedding"
    if _COMFYUI_LM_HEAD_RE.search(key):
        return "lm_head"
    if _COMFYUI_AUX_HEAD_RE.search(key):
        return "aux_head"
    if _COMFYUI_MULTIMODAL_ENCODER_RE.search(key):
        return "multimodal_encoder"
    if _COMFYUI_LM_MLP_RE.search(key):
        return "lm_mlp"
    return "backbone"


def discover_block_stacks(shapes_2d: Dict[str, Tuple[int, ...]]) -> Dict[str, Any]:
    """Infer repeated transformer block stacks and DiT boundary blocks from 2D ComfyUI weight shapes."""
    total_params = 0
    stack_indices: Dict[str, Any] = {}
    stack_params: Dict[str, int] = {}
    stack_has_lm_mlp: Dict[str, bool] = {}
    raw_locations: Dict[str, Tuple[str, int]] = {}

    for tensor_key, shape in shapes_2d.items():
        if len(shape) != 2:
            continue
        base_key = tensor_key[:-7] if tensor_key.endswith(".weight") else tensor_key
        params = int(shape[0]) * int(shape[1])
        total_params += params
        match = _BLOCK_STACK_RE.match(base_key)
        if match is None:
            continue
        stack_prefix = match.group("stack")
        block_idx = int(match.group("idx"))
        if stack_prefix not in stack_indices:
            stack_indices[stack_prefix] = set()
            stack_params[stack_prefix] = 0
            stack_has_lm_mlp[stack_prefix] = False
        stack_indices[stack_prefix].add(block_idx)
        stack_params[stack_prefix] += params
        if _COMFYUI_LM_MLP_RE.search(base_key):
            stack_has_lm_mlp[stack_prefix] = True
        raw_locations[base_key] = (stack_prefix, block_idx)

    repeated_stacks = sorted(prefix for prefix, idxs in stack_indices.items() if len(idxs) >= 4)
    if not repeated_stacks:
        return {
            "enabled": False,
            "total_params": total_params,
            "primary_stacks": [],
            "secondary_stacks": [],
            "boundary_blocks_protected": {},
            "key_locations": {},
        }

    repeated_set = set(repeated_stacks)
    total_stack_params = sum(stack_params[prefix] for prefix in repeated_stacks)
    max_stack = max(repeated_stacks, key=lambda prefix: (stack_params[prefix], prefix))
    primary_stacks = sorted(
        prefix for prefix in repeated_stacks
        if prefix == max_stack or (total_stack_params > 0 and (stack_params[prefix] / total_stack_params) >= 0.20)
    )
    primary_set = set(primary_stacks)
    secondary_stacks = sorted(prefix for prefix in repeated_stacks if prefix not in primary_set)

    boundary_blocks_protected: Dict[str, List[int]] = {}
    for prefix in primary_stacks:
        sorted_idxs = sorted(stack_indices[prefix])
        num_blocks = len(sorted_idxs)
        if num_blocks >= 16 and not stack_has_lm_mlp.get(prefix, False):
            boundary_width = max(1, min(4, num_blocks // 10))
            protected = sorted(set(sorted_idxs[:boundary_width]) | set(sorted_idxs[-boundary_width:]))
            boundary_blocks_protected[prefix] = protected

    key_locations = {base_key: loc for base_key, loc in raw_locations.items() if loc[0] in repeated_set}

    return {
        "enabled": True,
        "total_params": total_params,
        "primary_stacks": primary_stacks,
        "secondary_stacks": secondary_stacks,
        "boundary_blocks_protected": boundary_blocks_protected,
        "key_locations": key_locations,
    }


def _classify_structural_layer_role(
    base_key: str,
    shape: Tuple[int, int],
    total_params: int,
    primary_set: Any,
    secondary_set: Any,
    boundary_sets: Dict[str, Any],
    key_locations: Dict[str, Tuple[str, int]],
) -> str:
    """Classify a 2D ComfyUI weight using the inferred structural block graph.

    Tensors outside >=4-block repeated stacks (singletons and shallow <4-block
    refiners/encoders) preserve known ComfyUI bottleneck, head, embedding, and
    multimodal-encoder role precedence before defaulting to ``bottleneck``.
    """
    rows, cols = int(shape[0]), int(shape[1])
    min_dim = min(rows, cols)
    if min_dim < 16:
        return "bottleneck"

    location = key_locations.get(base_key)
    if location is None:
        if _COMFYUI_BOTTLENECK_RE.search(base_key):
            return "bottleneck"
        if _COMFYUI_LM_HEAD_RE.search(base_key):
            return "lm_head"
        if _COMFYUI_AUX_HEAD_RE.search(base_key):
            return "aux_head"
        if rows >= 32000 or _COMFYUI_EMBEDDING_RE.search(base_key):
            return "embedding"
        if _COMFYUI_MULTIMODAL_ENCODER_RE.search(base_key):
            return "multimodal_encoder"
        return "bottleneck"

    stack_prefix, block_idx = location
    is_micro_proj = min_dim <= 64 and total_params > 0 and ((rows * cols) / total_params) < 0.001
    if stack_prefix in secondary_set:
        if is_micro_proj or _COMFYUI_BOTTLENECK_RE.search(base_key):
            return "bottleneck"
        if _COMFYUI_AUX_HEAD_RE.search(base_key):
            return "aux_head"
        return "multimodal_encoder"

    if stack_prefix in primary_set:
        if is_micro_proj or _COMFYUI_BOTTLENECK_RE.search(base_key):
            return "bottleneck"
        if _COMFYUI_MULTIMODAL_ENCODER_RE.search(base_key):
            return "multimodal_encoder"
        if _COMFYUI_LM_MLP_RE.search(base_key):
            return "lm_mlp"
        if block_idx in boundary_sets.get(stack_prefix, ()):
            return "boundary_block"
        return "backbone"

    return "bottleneck"


def _resolve_strategy_entry(tier_kind: str, in_features: int) -> Tuple[Dict[str, Any], bool]:
    """Resolve a tier kind for in_features, stepping down WxA8 -> adaptive INT8 (256/64/16) -> skip."""
    if tier_kind == "skip":
        return {"skip": True}, False
    if tier_kind in _STRATEGY_WXA8_TEMPLATES:
        template = _STRATEGY_WXA8_TEMPLATES[tier_kind]
        gs = int(template["group_size"])
        if in_features > 0 and in_features % 256 == 0 and in_features % gs == 0 and in_features % 32 == 0:
            return dict(template), False
        int8_gs = largest_convrot_group_size(in_features)
        if int8_gs is not None:
            return dict(_INT8_CONVROT_BY_GS[int8_gs]), True
        return {"skip": True}, True
    if tier_kind == "int8":
        int8_gs = largest_convrot_group_size(in_features)
        if int8_gs is not None:
            return dict(_INT8_CONVROT_BY_GS[int8_gs]), int8_gs != 256
        return {"skip": True}, True
    raise ValueError(f"Unknown strategy tier '{tier_kind}'")


def build_auto_preset_config(weight_shapes: Dict[str, Tuple[int, ...]], preset_name: str) -> Dict[str, Any]:
    """Build a shape-aware layer config dict from `.weight` shapes and an auto quantization preset."""
    key = preset_name.strip().lower()
    if key not in AUTO_QUANT_PRESETS:
        available = ", ".join(sorted(AUTO_QUANT_PRESETS))
        raise ValueError(f"Unknown auto --quant-preset '{preset_name}'. Available auto presets: {available}")

    preset = AUTO_QUANT_PRESETS[key]
    tiers: Dict[str, str] = preset["tiers"]

    resolved_2d: List[Tuple[str, str, Dict[str, Any], bool]] = []
    non_2d_count = 0
    role_counts: Dict[str, int] = {}
    format_counts: Dict[str, int] = {}
    entry_counts: Dict[Tuple[Tuple[str, Any], ...], Tuple[int, Dict[str, Any]]] = {}
    quantized_count = 0
    skipped_count = 0
    downgraded_count = 0

    shapes_2d: Dict[str, Tuple[int, int]] = {}
    for tensor_key, shape in sorted(weight_shapes.items()):
        if len(shape) != 2:
            non_2d_count += 1
            continue
        base_key = tensor_key[:-7] if tensor_key.endswith(".weight") else tensor_key
        shapes_2d[base_key] = (int(shape[0]), int(shape[1]))

    graph = discover_block_stacks(shapes_2d)
    structural_enabled = bool(graph["enabled"])
    primary_set = set(graph["primary_stacks"])
    secondary_set = set(graph["secondary_stacks"])
    boundary_sets = {prefix: set(idxs) for prefix, idxs in graph["boundary_blocks_protected"].items()}
    key_locations = graph["key_locations"]
    total_params = int(graph["total_params"])

    for base_key, shape in shapes_2d.items():
        in_features = shape[1]
        if structural_enabled:
            role = _classify_structural_layer_role(
                base_key,
                shape,
                total_params,
                primary_set,
                secondary_set,
                boundary_sets,
                key_locations,
            )
        else:
            role = classify_comfyui_layer_role(base_key, shape)
        entry, downgraded = _resolve_strategy_entry(tiers[role], in_features)
        resolved_2d.append((base_key, role, entry, downgraded))

        role_counts[role] = role_counts.get(role, 0) + 1
        if downgraded:
            downgraded_count += 1
        if entry.get("skip", False):
            skipped_count += 1
            format_counts["skip"] = format_counts.get("skip", 0) + 1
        else:
            quantized_count += 1
            fmt_label = str(entry["format"])
            if "convrot_group_size" in entry and fmt_label == "int8_tensorwise":
                fmt_label = f"{fmt_label}_cr{entry['convrot_group_size']}"
            format_counts[fmt_label] = format_counts.get(fmt_label, 0) + 1
            sig = tuple(sorted(entry.items()))
            prev_count, prev_entry = entry_counts.get(sig, (0, entry))
            entry_counts[sig] = (prev_count + 1, prev_entry)

    if entry_counts:
        _, dominant_entry = max(entry_counts.items(), key=lambda item: (item[1][0], str(item[0])))
        default_entry = dict(dominant_entry[1])
    else:
        default_entry = {"skip": True}

    config: Dict[str, Any] = {
        "_auto_preset_summary": {
            "preset": key,
            "description": preset["description"],
            "total_2d_weights": len(resolved_2d),
            "non_2d_weights": non_2d_count,
            "quantized_2d_weights": quantized_count,
            "skipped_2d_weights": skipped_count,
            "downgraded_2d_weights": downgraded_count,
            "role_counts": dict(sorted(role_counts.items())),
            "format_counts": dict(sorted(format_counts.items())),
            "structural_graph": {
                "enabled": structural_enabled,
                "primary_stacks": list(graph["primary_stacks"]),
                "secondary_stacks": list(graph["secondary_stacks"]),
                "boundary_blocks_protected": {
                    prefix: list(idxs)
                    for prefix, idxs in graph["boundary_blocks_protected"].items()
                },
            },
        },
        "_default": default_entry,
    }

    for base_key, _, entry, _ in resolved_2d:
        if entry != default_entry:
            config[f"^{re.escape(base_key)}$"] = dict(entry)

    return config
