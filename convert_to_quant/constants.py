"""
Constants and configuration values for convert_to_quant.

Contains model-specific key name filters and dtype settings.
"""

import re

import torch

# --- Model-specific exclusion lists (layers to skip quantization) ---
AVOID_KEY_NAMES = [
    "norm",
    "bias",
    "embed_tokens",
    "lm_head",
    "shared",
    "patch_embedding",
    "audio_model.patch_embedding",
    "ref_conv",
    "control_adapter",
    "motion_encoder.enc.net_app",
    "face_encoder.conv",
    "pose_patch_embedding",
    "motion_encoder.enc.fc",
    "img_emb.proj",
    "k_norm",
    "q_norm",
    "motion_encoder.dec",
    "head.modulation",
    "casual_audio_encoder",
    "cond_encoder",
    "frame_packer",
    "norm_k",
    "norm_q",
    "tekken_model",
    "multi_modal_projector",
    "patch_conv",
    "ln_pre",
    "input_layernorm",
    "attention_norm",
    "post_attention_layernorm",
    "mm_input_projection_weight",
]
T5XXL_REMOVE_KEY_NAMES = ["decoder", "lm_head"]
VISUAL_AVOID_KEY_NAMES = ["mlp.down_proj", "mlp.up_proj", "mlp.gate_proj"]
QWEN_AVOID_KEY_NAMES = ["norm_added_k", "norm_added_q", "norm_k", "norm_q", "txt_norm"]
HUNYUAN_AVOID_KEY_NAMES = [
    "layernorm", "img_attn_k_norm", "img_attn_q_norm", "txt_attn_k_norm", "txt_attn_q_norm", "norm1", "norm2",
    "vision_in.proj.0", "vision_in.proj.4", "img_in.proj", "cond_type_embedding"
]
ZIMAGE_AVOID_KEY_NAMES = [
    "cap_embedder.0", "cap_pad_token", "attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2", "k_norm", "q_norm",
    "x_pad_token"
]
GEMMA4_AVOID_KEY_NAMES = ["audio", "per_layer_input_gate", "per_layer_projection", "vision", "multi_modal_projector"]

# --- Layer key names for specific models (layers to include as high-precision) ---
FLUX2_LAYER_KEYNAMES = ["stream_modulation", "guidance_in", "time_in", "final_layer", "img_in", "txt_in"]
DISTILL_LAYER_KEYNAMES_LARGE = ["distilled_guidance_layer", "final_layer", "img_in", "txt_in"]
DISTILL_LAYER_KEYNAMES_SMALL = ["distilled_guidance_layer"]
NERF_LAYER_KEYNAMES_LARGE = ["distilled_guidance_layer", "nerf_blocks", "nerf_image_embedder", "txt_in", "_attn.proj"]
NERF_LAYER_KEYNAMES_SMALL = ["distilled_guidance_layer", "nerf_blocks", "nerf_image_embedder"]
RADIANCE_LAYER_KEYNAMES = ["img_in_patch", "nerf_final_layer_conv", "__x0__"]
WAN_LAYER_KEYNAMES = [
    "text_embedding", "time_embedding", "audio_model.text_embedding", "casual_audio_encoder", "frame_packer",
    "trainable_cond_mask", "cond_encoder", "audio_model.time_embedding", "time_projection", "video_model.time_projection",
    "head.head", "face_encoder.out_proj", "face_adapter", "audio_injector"
]
QWEN_LAYER_KEYNAMES = ["time_text_embed", "img_in", "norm_out", "proj_out", "transformer_blocks.0.img_mod.1", "txt_in"]
ZIMAGE_LAYER_KEYNAMES = [
    "x_embedder", "clip_text_pooled_proj", "final_layer", "cap_embedder.1", "adaLN_modulation", "t_embedder", "time_text_embed"
]
ZIMAGE_REFINER_LAYER_KEYNAMES = ["context_refiner", "noise_refiner"]
ANIMA_LAYER_KEYNAMES = [
    "net.blocks.0.", "net.blocks.1.adaln_modulation", "final_layer", "llm_adapter", "t_embedder", "x_embedder"
]
LENS_LAYER_KEYNAMES = ["time_text_embed", "img_in", "norm_out", "proj_out", "img_mod.1", "txt_mod.1", "txt_in"]
QWEN_VLM_AVOID_KEY_NAMES = [
    ".layers.0.", "lm_head", "embed_tokens", "in_proj_a", "in_proj_b", "visual.", "mtp."
]
QWEN35_AVOID_KEY_NAMES = QWEN_VLM_AVOID_KEY_NAMES
LTXV2_LAYER_KEYNAMES = [
    "scale_shift_table",
    "text_embedding_projection",
    "audio_vae",
    "audio_embeddings_connector",
    "adaln_single",
    "audio_adaln_single",
    "audio_patchify_proj",
    "audio_proj_out",
    "audio_prompt_adaln_single",
    "av_ca_a2v_gate_adaln_single",
    "av_ca_audio_scale_shift_adaln_single",
    "av_ca_v2a_gate_adaln_single",
    "av_ca_video_scale_shift_adaln_single",
    "patchify_proj",
    "proj_out",
    "prompt_adaln_single",
    "transformer_blocks.0.",
    "transformer_blocks.1.",
    "transformer_blocks.46.",
    "transformer_blocks.47.",
    "video_embeddings_connector",
    "vae.decoder",
    "vae.encoder",
    "vocoder",
    "to_gate_logits",
]

KREA2_LAYER_KEYNAMES = ["firs", "las", "tml", "txtfusion", "last.modulatio", "tpro"]
BOOGU_LAYER_KEYNAMES = [
    "image_index_embedding", "ref_image_patch_embedder", "time_caption_embed", "x_embedder", "norm_out.linear_1",
    "norm_out.linear_2"
]
IDEOGRAM4_LAYER_KEYNAMES = ["embed_image_indicator", "t_embedding", "llm_cond_proj", "adaln_proj", "final_layer", "input_proj"]
MINIMAXH3_LAYER_KEYNAMES = [
    "audio_patch_proj", "condition_proj", "final_layer", "time_embedder", "token_refiner", "video_patch_proj"
]

# --- Model Filter Registry ---
# Each entry maps a CLI flag (--radiance, --flux2, etc.) to its layer patterns.
# Keys:
#   "help"     - Help text for CLI
#   "category" - For grouping in --help-filters (text, diffusion, video, image)
#   "exclude"  - Layers to skip quantization entirely (extends AVOID_KEY_NAMES)
#   "highprec" - Layers to keep in high precision (not quantized)
#   "remove"   - Layers to remove from output entirely (rare, e.g., T5XXL decoder)

MODEL_FILTERS = {
    # Text Encoders
    "gemma4": {
        "help":
        "Gemma4 text/multimodal model: skip audio, per_layer_input_gate, per_layer_projection, vision, multi_modal_projector",
        "category": "text",
        "exclude": GEMMA4_AVOID_KEY_NAMES
    },
    "qwen_vlm": {
        "help": "Qwen VLM family: skip first/last language layers, embeddings, MTP, and the full visual encoder",
        "category": "text",
        "exclude": QWEN_VLM_AVOID_KEY_NAMES,
        "exclude_final_language_layer": True,
        "preserve_dtype": {
            "bfloat16": [r".*"]
        },
    },
    "qwen35": {
        "help": "Compatibility alias for --qwen_vlm",
        "category": "text",
        "alias_for": "qwen_vlm",
    },
    "t5xxl": {
        "help": "T5-XXL text encoder: skip norms/biases, remove decoder layers",
        "category": "text",
        "exclude": AVOID_KEY_NAMES,
        "remove": T5XXL_REMOVE_KEY_NAMES
    },
    "mistral": {
        "help": "Mistral text encoder exclusions",
        "category": "text",
        "exclude": AVOID_KEY_NAMES
    },
    "visual": {
        "help": "Visual encoder: skip MLP layers (down/up/gate proj)",
        "category": "text",
        "exclude": VISUAL_AVOID_KEY_NAMES
    },
    "generic_text": {
        "help": "Generic text encoder: skip MLP layers (down/up/gate proj)",
        "category": "text"
    },
    # Diffusion Models (Flux-style)
    "anima": {
        "help": "Anima diffusion model: keep first blocks, adaln_modulation, final/embedding layers high-precision",
        "category": "diffusion",
        "highprec": ANIMA_LAYER_KEYNAMES
    },
    "lens": {
        "help": "LENS diffusion model: keep time_text_embed, img_in, norm_out, proj_out, some mod layers high-precision",
        "category": "diffusion",
        "highprec": LENS_LAYER_KEYNAMES
    },
    "flux2": {
        "help": "Flux.2: keep modulation/guidance/time/final layers high-precision",
        "category": "diffusion",
        "highprec": FLUX2_LAYER_KEYNAMES
    },
    "distillation_large": {
        "help": "Chroma/distilled (large): keep distilled_guidance, final, img/txt_in high-precision",
        "category": "diffusion",
        "highprec": DISTILL_LAYER_KEYNAMES_LARGE
    },
    "distillation_small": {
        "help": "Chroma/distilled (small): keep only distilled_guidance high-precision",
        "category": "diffusion",
        "highprec": DISTILL_LAYER_KEYNAMES_SMALL
    },
    "nerf_large": {
        "help": "NeRF (large): keep nerf_blocks, distilled_guidance, txt_in high-precision",
        "category": "diffusion",
        "highprec": NERF_LAYER_KEYNAMES_LARGE
    },
    "nerf_small": {
        "help": "NeRF (small): keep nerf_blocks, distilled_guidance high-precision",
        "category": "diffusion",
        "highprec": NERF_LAYER_KEYNAMES_SMALL
    },
    "radiance": {
        "help": "Radiance model: keep img_in_patch, nerf_final_layer high-precision",
        "category": "diffusion",
        "highprec": RADIANCE_LAYER_KEYNAMES
    },
    "krea2": {
        "help": "Krea2: keep firs, las, tml, txtfusion, last.modulation, tpro layers high-precision",
        "category": "diffusion",
        "highprec": KREA2_LAYER_KEYNAMES,
        "preserve_dtype": {
            "float32": [
                r"(?:^|\.)(?:first|last\.linear|tmlp\.(?:0|2)|tproj\.1|txtfusion\.projector|txtmlp\.(?:1|3))\.weight$"
            ]
        },
    },
    "ideogram4": {
        "help": "Ideogram4: keep embed_image_indicator, t_embedding, adaln_proj, final_layer, input_proj layers high-precision",
        "category": "diffusion",
        "highprec": IDEOGRAM4_LAYER_KEYNAMES
    },
    # Video Models
    "wan": {
        "help": "WAN video model: skip embeddings, encoders, head",
        "category": "video",
        "exclude": AVOID_KEY_NAMES,
        "highprec": WAN_LAYER_KEYNAMES
    },
    "hunyuan": {
        "help": "Hunyuan Video 1.5: skip layernorm, attn norms, vision_in",
        "category": "video",
        "exclude": HUNYUAN_AVOID_KEY_NAMES
    },
    "minimaxh3": {
        "help": "MiniMax H3: keep patch/condition/final/time and token-refiner layers high-precision",
        "category": "video",
        "highprec": MINIMAXH3_LAYER_KEYNAMES
    },
    # Image Models
    "qwen": {
        "help": "Qwen Image: skip added norms, keep time_text_embed high-precision",
        "category": "image",
        "exclude": QWEN_AVOID_KEY_NAMES,
        "highprec": QWEN_LAYER_KEYNAMES
    },
    "zimage": {
        "help": "Z-Image: skip cap_embedder/norms, keep x_embedder/final high-precision",
        "category": "image",
        "exclude": ZIMAGE_AVOID_KEY_NAMES,
        "highprec": ZIMAGE_LAYER_KEYNAMES
    },
    "zimage_refiner": {
        "help": "Z-Image Refiner: keep context/noise refiner high-precision",
        "category": "image",
        "exclude": ZIMAGE_AVOID_KEY_NAMES,
        "highprec": ZIMAGE_REFINER_LAYER_KEYNAMES
    },
    "boogu": {
        "help": "Boogu: keep image_index_embedding, ref_image_patch_embedder, time_caption_embed, x_embedder high-precision",
        "category": "image",
        "highprec": BOOGU_LAYER_KEYNAMES
    },
    "ltxv2": {
        "help": "LTXv2: keep some transformer blocks high-precision and exclude vae and vocoder",
        "category": "video",
        "highprec": LTXV2_LAYER_KEYNAMES
    },
}


def get_model_filter_config(filter_name: str) -> dict:
    config = MODEL_FILTERS[filter_name]
    alias_for = config.get("alias_for")
    if alias_for:
        return MODEL_FILTERS[alias_for]
    return config


def resolve_model_filter_patterns(active_filters: dict, tensor_keys=()) -> dict:
    resolved = {}
    language_layer_re = re.compile(
        r"(?:^|\.)(?P<prefix>(?:model\.)?language_model\.layers|model\.layers)\.(?P<index>\d+)\."
    )
    tensor_keys = tuple(tensor_keys)

    for name, enabled in active_filters.items():
        if not enabled or name not in MODEL_FILTERS:
            continue
        config = get_model_filter_config(name)
        patterns = list(config.get("exclude", [])) + list(config.get("highprec", []))

        if config.get("exclude_final_language_layer"):
            final_indices = {}
            for key in tensor_keys:
                match = language_layer_re.search(key)
                if not match:
                    continue
                prefix = match.group("prefix")
                index = int(match.group("index"))
                final_indices[prefix] = max(index, final_indices.get(prefix, index))
            patterns.extend(f"{prefix}.{index}." for prefix, index in final_indices.items())

        resolved[name] = tuple(dict.fromkeys(patterns))

    return resolved


def build_exclusion_patterns(active_filters: dict, tensor_keys=()) -> tuple:
    """
    Build layer skip/remove patterns from active filter flags.

    "exclude" and "highprec" keys in MODEL_FILTERS are functionally identical:
    both mean "do not quantize this layer". Only "remove" is distinct (layer
    deleted from output entirely, used only by t5xxl).

    Args:
        active_filters: Dict of filter_name -> bool (e.g., {"radiance": True, "t5xxl": False})

    Returns:
        Tuple of (skip_patterns, skip_patterns, remove_patterns)
        First two elements are identical (combined exclude+highprec) for backwards compat.
    """
    skip = []
    remove = []

    for name, patterns in resolve_model_filter_patterns(active_filters, tensor_keys).items():
        skip.extend(patterns)
        remove.extend(get_model_filter_config(name).get("remove", []))

    return skip, skip, remove


# --- Dtype settings ---
TARGET_FP8_DTYPE = torch.float8_e4m3fn
TARGET_INT8_DTYPE = torch.int8
COMPUTE_DTYPE = torch.float32
SCALE_DTYPE = torch.float32

# FP8 constants
FP8_MIN = float(torch.finfo(TARGET_FP8_DTYPE).min)
FP8_MAX = float(torch.finfo(TARGET_FP8_DTYPE).max)
FP8_MIN_POS = float(torch.finfo(TARGET_FP8_DTYPE).tiny)

# INT8 constants (using symmetric range [-127, 127] for symmetric quantization)
INT8_MIN = int(torch.iinfo(TARGET_INT8_DTYPE).min)  # -128
INT8_MAX = int(torch.iinfo(TARGET_INT8_DTYPE).max)  # 127
INT8_SYMMETRIC_MAX = min(abs(INT8_MIN), INT8_MAX)  # 127 (symmetric range)

# INT4 constants (using symmetric range [-7, 7] for symmetric quantization)
TARGET_INT4_DTYPE = torch.int8  # Packed format (2 signed 4-bit values per byte, stored as int8)
INT4_MIN = -8
INT4_MAX = 7
INT4_SYMMETRIC_MAX = 7  # [-7, 7] symmetric range, matches comfy-kitchen
INT4_QUANT_GROUP_SIZE = 64  # Default INT4 ConvRot group size

# W6A8 (6-bit uniform ConvRot weights, INT8 activations) constants
TARGET_W6A8_DTYPE = torch.int8  # Packed format: K/2 low-nibble + K/4 high-2-bit bytes per row
W6A8_LEVELS = 31  # Symmetric uniform integer levels [-31, 31], stored as q + 32 in [1, 63]
W6A8_DEFAULT_GROUP_SIZE = 16  # Default per-group s_rel size (must be >= 16 and multiple of 16)
W6A8_DEFAULT_CONVROT_GROUP_SIZE = 256  # Default ConvRot Hadamard rotation group size
W6A8_SCALE_REL_DTYPE = torch.float8_e4m3fn  # Per-group relative scale dtype (required for fast CUDA paths)

# Streaming chunk element budget (~4M elements, ~16 MB FP32 buffer per chunk)
# Used to cap peak host/device working set across all converters on massive layers
DEFAULT_CHUNK_ELEM_BUDGET = 1 << 22  # 4194304 elems

# FP4 NVFP4 E2M1 constants
TARGET_FP4_DTYPE = torch.uint8  # Packed format (2 values per byte)
FP4_E2M1_MAX = 6.0
FP4_E2M1_EPS = 0.5
FP4_BLOCK_SIZE = 16  # NVFP4 uses 16-element blocks

# MXFP8 (Microscaling FP8) constants
# MXFP8 uses FP8 E4M3 data with E8M0 (power-of-2 exponent) block scales
MXFP8_BLOCK_SIZE = 32  # MXFP8 uses 32-element blocks
MXFP8_DTYPE = torch.float8_e4m3fn  # Data stored as FP8 E4M3
E8M0_BIAS = 127  # Exponent bias for E8M0 format (value = 2^(exp - 127))

# --- Adaptive LR Tier Configuration ---
# Used by 'original' optimizer in LearnedRoundingConverter and LearnedNVFP4Converter.
# Format: List of (counter_threshold, improvement_mult, decay_mult, min_lr)
#   - counter_threshold: worse_loss_counter must be >= this to use this tier
#   - improvement_mult: LR multiplier when loss improves (boost)
#   - decay_mult: LR multiplier when loss worsens (decay)
#   - min_lr: minimum LR floor for decay operations at this tier
ADAPTIVE_LR_TIERS_IMPROVE = [
    # (counter_threshold, multiplier, max_lr)
    (0, 1.25, 100.0),  # counter < 50: boost by 1.25x
    (50, 1.375, 100.0),  # 50 <= counter < 75
    (75, 1.5, 100.0),  # 75 <= counter < 100
    (100, 1.75, 100.0),  # 100 <= counter < 125
    (125, 2.0, 100.0),  # 125 <= counter < 150
    (150, 2.25, 100.0),  # 150 <= counter < 200
    (200, 2.5, 100.0),  # 200 <= counter < 250
    (250, 2.75, 100.0),  # 250 <= counter < 300
    (300, 3.0, 100.0),  # counter >= 300
]

ADAPTIVE_LR_TIERS_DECAY = [
    # (counter_threshold, multiplier, min_lr)
    (0, 0.95, 9e-8),  # counter < 26: decay by 0.95x
    (26, 0.97, 8e-8),  # 26 <= counter < 51
    (51, 0.985, 7e-8),  # 51 <= counter < 76
    (76, 0.9875, 6e-8),  # 76 <= counter < 101
    (101, 0.98875, 5e-8),  # 101 <= counter < 151
    (151, 0.99, 4e-8),  # 151 <= counter < 201
    (201, 0.99125, 3e-8),  # 201 <= counter < 251
    (251, 0.9925, 2e-8),  # 251 <= counter < 301
    (301, 0.995, 5e-9),  # counter >= 301
]

# Formats whose serialized weight tensor has a DIFFERENT shape than the source
# (e.g. w4a8 packs two 4-bit codes per byte -> [N, K/2]). These can only be
# applied to Linear weights: non-Linear tensors (embeddings, norms, heads...)
# must never be quantized with them or the runtime cannot load the weights.
# Conversion paths must seed AVOID_KEY_NAMES as base exclusions for these.
SHAPE_PACKED_FORMATS = {"w4a8"}

# Embedding-like patterns that appear in VLM checkpoints (e.g. Qwen-VL
# model.visual.pos_embed.weight, loaded as a raw Embedding Parameter by the
# runtime) but are NOT covered by AVOID_KEY_NAMES. Seeded alongside
# AVOID_KEY_NAMES as base exclusions for shape-packed formats only.
SHAPE_PACKED_AVOID_KEY_NAMES = [
    # tok_embeddings : Mistral-native flat layout name for the token embedding table
    "tok_embeddings",
    "pos_embed",
    "pos_emb",
    "patch_embed",
    "patch_embedder",
    # Embeddings are not Linears; label_emb/attn2.to_k drive ComfyUI's config
    # detection (raw shape read); text encoders and VAE never get quant ops.
    "token_embedding",
    "position_embedding",
    "label_emb",
    "attn2.to_k",
    "conditioner.embedders",
    "first_stage_model",
    "vae.",
]

# Valid quantization formats (maps to QUANT_ALGOS in quant_ops.py)
VALID_QUANT_FORMATS = {
    "float8_e4m3fn",
    "float8_e4m3fn_rowwise",
    "float8_e4m3fn_blockwise",
    "float8_e4m3fn_block3d",
    "int8_blockwise",
    "int8_tensorwise",
    "int4_convrot_w4a4",  # INT4 W4A4 ConvRot quantization
    "convrot_w4a4",  # ComfyUI metadata format name
    "w6a8_int8",  # W6A8 uniform 6-bit ConvRot quantization (ComfyUI format name)
    "w6a8",  # Alias for w6a8_int8
    "nvfp4",  # NVIDIA FP4 E2M1 block quantization
    "mxfp8",  # Microscaling FP8 block quantization
    "hybrid_mxfp8",  # Hybrid MXFP8 (MXFP8 + tensorwise fallback)
    "w4a8",  # W4A8-ConvRot (asym_w4a8_int8) 4-bit codebook + INT8 dynamic activations
}

# Global config: normalize 1-element scale arrays to scalars (set from CLI)
NORMALIZE_SCALES_ENABLED = True
