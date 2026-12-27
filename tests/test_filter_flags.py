"""
Filter flag regression tests.

Creates a small synthetic model containing 1D/2D/3D/4D tensors with a spread
of layer names, then runs each conversion path (FP8, NVFP4, MXFP8) through
convert_to_fp8_scaled / convert_to_nvfp4 / convert_to_mxfp8 with various
filter_flags combinations and checks that:

  - Excluded layers (via filter "exclude", "highprec", or "remove") are handled correctly
  - 1D/3D/4D tensors are never quantized regardless of layer name
  - AVOID_KEY_NAMES (norm, bias, embed_tokens…) are skipped in nvfp4/mxfp8 paths
  - TEXT_MODEL_ALIASES (qwen35 -> generic_text) propagate correctly
  - Quantized layers produce .weight_scale and .comfy_quant
  - Skipped layers do NOT produce .weight_scale / .comfy_quant / .input_scale
  - "remove" key deletes layers entirely from output (t5xxl decoder removal)

All tests run on CPU with simple=True to avoid GPU and keep runtimes short.
Real .safetensors files are written to CWD and cleaned up in tearDown.
"""

import json
import os
import tempfile
import types
import unittest

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from convert_to_quant.cli.main import extract_filter_flags, get_parser
from convert_to_quant.constants import MODEL_FILTERS, detect_minimax_h3_variant, key_matches_model_filters, resolve_model_filter_patterns, resolve_model_filter_regexes
from convert_to_quant.formats.fp8_conversion import convert_to_fp8_scaled
from convert_to_quant.formats.mxfp8_conversion import convert_to_mxfp8
from convert_to_quant.formats.nvfp4_conversion import convert_to_nvfp4
from convert_to_quant.utils.comfy_quant import extract_comfy_quant_dicts
from convert_to_quant.utils.tensor_utils import dict_to_tensor, tensor_to_dict

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _has_quant_artifacts(tensors: dict, base: str) -> bool:
    """Return True if any quantization artifact exists for a given base name."""
    return any(
        k.startswith(base + ".") and k != base + ".weight" for k in tensors if k not in (base + ".weight", base + ".bias")
    )


def _is_quantized(tensors: dict, base: str) -> bool:
    """Return True if weight_scale (comfy path), scale_weight (legacy), or weight_s_rel (w6a8) exists."""
    return (f"{base}.weight_scale" in tensors or f"{base}.scale_weight" in tensors or f"{base}.weight_s_rel" in tensors)


def _has_comfy_quant(tensors: dict, base: str) -> bool:
    return f"{base}.comfy_quant" in tensors


def _has_input_scale(tensors: dict, base: str) -> bool:
    return f"{base}.input_scale" in tensors or f"{base}.scale_input" in tensors


def _build_model() -> dict:
    """
    Build a small synthetic model with:
      - Several 2D .weight tensors (quantizable)
      - 1D / 3D / 4D tensors (must never be quantized)
      - Layer names covering: normal layers, AVOID_KEY_NAMES hits,
        custom filter patterns (for anima, Qwen VLM, t5xxl)
    """
    t = {}

    # ---- 2D weights that SHOULD be quantized (no filter active) ----
    t["transformer.blocks.2.attn.qkv.weight"] = torch.randn(64, 64)
    t["transformer.blocks.2.attn.proj.weight"] = torch.randn(64, 64)
    t["transformer.blocks.2.mlp.fc1.weight"] = torch.randn(128, 64)
    t["transformer.blocks.2.mlp.fc2.weight"] = torch.randn(64, 128)
    t["net.blocks.2.attn.weight"] = torch.randn(64, 64)

    # ---- 2D weights that match anima highprec patterns ----
    # "net.blocks.0."  "net.blocks.1.adaln_modulation"  "final_layer"
    # "llm_adapter"    "t_embedder"                     "x_embedder"
    t["net.blocks.0.attn.weight"] = torch.randn(64, 64)
    t["net.blocks.1.adaln_modulation.weight"] = torch.randn(64, 64)
    t["final_layer.linear.weight"] = torch.randn(64, 64)
    t["llm_adapter.proj.weight"] = torch.randn(64, 64)
    t["t_embedder.mlp.0.weight"] = torch.randn(64, 64)
    t["x_embedder.proj.weight"] = torch.randn(64, 64)

    # ---- 2D weights that match MiniMax H3 highprec patterns ----
    t["audio_patch_proj.weight"] = torch.randn(64, 64)
    t["condition_proj.weight"] = torch.randn(64, 64)
    t["final_layer.audio_out.weight"] = torch.randn(64, 64)
    t["time_embedder.proj_in.weight"] = torch.randn(64, 64)
    t["token_refiner.blocks.0.attn.qkv_proj.weight"] = torch.randn(64, 64)
    t["video_patch_proj.weight"] = torch.randn(64, 64)

    # ---- 2D weights that match Qwen VLM exclude patterns ----
    t["model.layers.0.attn.weight"] = torch.randn(64, 64)
    t["model.layers.63.attn.weight"] = torch.randn(64, 64)
    t["model.language_model.layers.0.attn.weight"] = torch.randn(64, 64)
    t["model.language_model.layers.34.attn.weight"] = torch.randn(64, 64)
    t["model.language_model.layers.35.attn.weight"] = torch.randn(64, 64)
    t["lm_head.weight"] = torch.randn(64, 64)
    t["embed_tokens.weight"] = torch.randn(64, 64)
    t["in_proj_a.weight"] = torch.randn(64, 64)
    t["in_proj_b.weight"] = torch.randn(64, 64)
    t["visual.merger.dense.weight"] = torch.randn(64, 64)
    t["model.visual.deepstack_merger_list.2.linear_fc1.weight"] = torch.randn(64, 64)
    t["model.visual.blocks.23.attn.weight"] = torch.randn(64, 64)
    t["mtp.fc.weight"] = torch.randn(64, 64)
    t["model.mtp.layers.2.attn.weight"] = torch.randn(64, 64)
    t["visual.pos_embed.weight"] = torch.randn(64, 64)
    t["visual.patch_embed.proj.weight"] = torch.randn(64, 64)
    t["visual.blocks.0.attn.weight"] = torch.randn(64, 64)

    # ---- 2D weights matching t5xxl "remove" pattern (decoder) ----
    t["decoder.block.0.attn.weight"] = torch.randn(64, 64)
    t["lm_head.proj.weight"] = torch.randn(64, 64)  # also lm_head

    # ---- 1D tensors (bias / norm / embedding vectors) — never quantized ----
    t["transformer.blocks.2.attn.qkv.bias"] = torch.randn(64)
    t["transformer.norm.weight"] = torch.randn(64)  # hits AVOID_KEY_NAMES "norm"
    t["transformer.norm.bias"] = torch.randn(64)  # hits AVOID_KEY_NAMES "bias"

    # ---- 3D tensor ----
    t["conv1d_layer.weight"] = torch.randn(16, 8, 3)

    # ---- 4D tensor (conv2d) ----
    t["conv2d_layer.weight"] = torch.randn(16, 8, 3, 3)

    return t


# FP8 conversion kwargs shared across FP8 tests (CPU, simple, no learned rounding)
_FP8_KWARGS = dict(
    comfy_quant=True,
    calib_samples=4,
    seed=0,
    int8=False,
    no_learned_rounding=True,
    save_quant_metadata=False,
    low_memory=False,
    device="cpu",
    scaling_mode="tensor",
    optimizer="prodigy",
    num_iter=1,
    lr=1.0,
    lr_schedule="plateau",
    top_p=0.2,
    min_k=8,
    max_k=64,
    full_matrix=False,
    lr_gamma=0.99,
    lr_patience=1,
    lr_factor=0.95,
    lr_min=1e-8,
    lr_cooldown=0,
    lr_threshold=0.0,
    lr_adaptive_mode="simple-reset",
    lr_shape_influence=1.0,
    lr_threshold_mode="rel",
    early_stop_loss=5e-9,
    early_stop_lr=1.01e-8,
    early_stop_stall=2000,
    use_speed=False,
    extract_lora=False,
    lora_rank=4,
    lora_target=None,
    lora_depth=-1,
    lora_ar_threshold=0.0,
)

# NVFP4 kwargs
_NVFP4_KWARGS = dict(
    simple=True,
    calib_samples=4,
    seed=0,
    num_iter=1,
    optimizer="prodigy",
    lr=1.0,
    lr_schedule="plateau",
    top_p=0.2,
    min_k=8,
    max_k=64,
    full_matrix=False,
    lr_gamma=0.99,
    lr_patience=1,
    lr_factor=0.95,
    lr_min=1e-8,
    lr_cooldown=0,
    lr_threshold=0.0,
    lr_adaptive_mode="simple-reset",
    lr_shape_influence=1.0,
    lr_threshold_mode="rel",
    early_stop_loss=5e-9,
    early_stop_lr=1.01e-8,
    early_stop_stall=2000,
    low_memory=False,
    use_speed=False,
    extract_lora=False,
    lora_rank=4,
    lora_target=None,
    lora_depth=-1,
    lora_ar_threshold=0.0,
)

# MXFP8 kwargs
_MXFP8_KWARGS = dict(
    simple=True,
    calib_samples=4,
    seed=0,
    num_iter=1,
    optimizer="prodigy",
    lr=1.0,
    lr_schedule="plateau",
    top_p=0.2,
    min_k=8,
    max_k=64,
    full_matrix=False,
    lr_gamma=0.99,
    lr_patience=1,
    lr_factor=0.95,
    lr_min=1e-8,
    lr_cooldown=0,
    lr_threshold=0.0,
    lr_adaptive_mode="simple-reset",
    lr_shape_influence=1.0,
    lr_threshold_mode="rel",
    early_stop_loss=5e-9,
    early_stop_lr=1.01e-8,
    early_stop_stall=2000,
    low_memory=False,
    use_speed=False,
    extract_lora=False,
    lora_rank=4,
    lora_target=None,
    lora_depth=-1,
    lora_ar_threshold=0.0,
)

# ---------------------------------------------------------------------------
# Test class
# ---------------------------------------------------------------------------


class TestFilterFlags(unittest.TestCase):

    def setUp(self):
        self.input_file = "_test_filter_input.safetensors"
        self.output_file = "_test_filter_output.safetensors"
        save_file(_build_model(), self.input_file)

    def tearDown(self):
        for f in [self.input_file, self.output_file]:
            if os.path.exists(f):
                os.remove(f)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _run_fp8(self, filter_flags, **extra):
        kw = {**_FP8_KWARGS, **extra}
        convert_to_fp8_scaled(self.input_file, self.output_file, filter_flags=filter_flags, **kw)
        return load_file(self.output_file)

    def _run_nvfp4(self, filter_flags, **extra):
        kw = {**_NVFP4_KWARGS, **extra}
        convert_to_nvfp4(self.input_file, self.output_file, filter_flags=filter_flags, **kw)
        return load_file(self.output_file)

    def _run_mxfp8(self, filter_flags, **extra):
        kw = {**_MXFP8_KWARGS, **extra}
        convert_to_mxfp8(self.input_file, self.output_file, filter_flags=filter_flags, **kw)
        return load_file(self.output_file)

    # ------------------------------------------------------------------
    # 1. Non-2D tensors are never quantized (all paths)
    # ------------------------------------------------------------------

    def test_fp8_non2d_never_quantized(self):
        """1D/3D/4D tensors must be copied verbatim with no quant artifacts."""
        out = self._run_fp8({})
        for base in ("conv1d_layer", "conv2d_layer"):
            self.assertIn(f"{base}.weight", out, f"{base}.weight missing from output")
            self.assertFalse(_is_quantized(out, base), f"{base} should not be quantized (non-2D)")
            self.assertFalse(_has_comfy_quant(out, base), f"{base} must not have comfy_quant (non-2D)")

    def test_nvfp4_non2d_never_quantized(self):
        out = self._run_nvfp4({})
        for base in ("conv1d_layer", "conv2d_layer"):
            self.assertIn(f"{base}.weight", out)
            self.assertFalse(_is_quantized(out, base))
            self.assertFalse(_has_comfy_quant(out, base))

    def test_mxfp8_non2d_never_quantized(self):
        out = self._run_mxfp8({})
        for base in ("conv1d_layer", "conv2d_layer"):
            self.assertIn(f"{base}.weight", out)
            self.assertFalse(_is_quantized(out, base))
            self.assertFalse(_has_comfy_quant(out, base))

    # ------------------------------------------------------------------
    # 2. 1D tensors (bias/norm) are passed through untouched
    # ------------------------------------------------------------------

    def test_fp8_1d_passthrough(self):
        """1D tensors must appear in output unchanged."""
        out = self._run_fp8({})
        self.assertIn("transformer.blocks.2.attn.qkv.bias", out)
        self.assertIn("transformer.norm.weight", out)
        self.assertIn("transformer.norm.bias", out)
        # No quant artifacts on 1D layers
        self.assertFalse(_is_quantized(out, "transformer.norm"))

    def test_nvfp4_1d_passthrough(self):
        out = self._run_nvfp4({})
        self.assertIn("transformer.blocks.2.attn.qkv.bias", out)

    # ------------------------------------------------------------------
    # 3. Normal 2D layers ARE quantized with no filters active
    # ------------------------------------------------------------------

    def test_fp8_normal_layers_quantized(self):
        out = self._run_fp8({})
        for base in ("transformer.blocks.2.attn.qkv", "transformer.blocks.2.mlp.fc1", "net.blocks.2.attn"):
            self.assertTrue(_is_quantized(out, base), f"{base} should be quantized")
            self.assertTrue(_has_comfy_quant(out, base), f"{base} should have comfy_quant")

    def test_nvfp4_normal_layers_quantized(self):
        out = self._run_nvfp4({})
        for base in ("transformer.blocks.2.attn.qkv", "transformer.blocks.2.mlp.fc1"):
            self.assertTrue(_is_quantized(out, base), f"{base} should be quantized (nvfp4)")
            self.assertTrue(_has_comfy_quant(out, base))

    def test_mxfp8_normal_layers_quantized(self):
        out = self._run_mxfp8({})
        for base in ("transformer.blocks.2.attn.qkv", "transformer.blocks.2.mlp.fc1"):
            self.assertTrue(_is_quantized(out, base), f"{base} should be quantized (mxfp8)")

    # ------------------------------------------------------------------
    # 4. --anima filter (highprec) — FP8 path
    # ------------------------------------------------------------------

    ANIMA_SKIPPED = [
        "net.blocks.0.attn", "net.blocks.1.adaln_modulation", "final_layer.linear", "llm_adapter.proj", "t_embedder.mlp.0",
        "x_embedder.proj"
    ]
    ANIMA_KEPT = ["transformer.blocks.2.attn.qkv", "net.blocks.2.attn"]

    def test_fp8_anima_flag_skips_highprec_layers(self):
        """--anima must prevent quantization of its highprec patterns."""
        out = self._run_fp8({"anima": True})
        for base in self.ANIMA_SKIPPED:
            self.assertFalse(_is_quantized(out, base), f"--anima: {base} should NOT be quantized")
            self.assertFalse(_has_comfy_quant(out, base), f"--anima: {base} must not have comfy_quant")
            # Original weight must still be in output
            self.assertIn(f"{base}.weight", out, f"--anima: {base}.weight must be preserved")

    def test_fp8_anima_flag_keeps_other_layers(self):
        """--anima must not affect layers outside its patterns."""
        out = self._run_fp8({"anima": True})
        for base in self.ANIMA_KEPT:
            self.assertTrue(_is_quantized(out, base), f"--anima: {base} should still be quantized")

    def test_nvfp4_anima_flag_skips_highprec_layers(self):
        out = self._run_nvfp4({"anima": True})
        for base in self.ANIMA_SKIPPED:
            self.assertFalse(_is_quantized(out, base), f"nvfp4 --anima: {base} should NOT be quantized")
            self.assertIn(f"{base}.weight", out)

    def test_mxfp8_anima_flag_skips_highprec_layers(self):
        out = self._run_mxfp8({"anima": True})
        for base in self.ANIMA_SKIPPED:
            self.assertFalse(_is_quantized(out, base), f"mxfp8 --anima: {base} should NOT be quantized")
            self.assertIn(f"{base}.weight", out)

    MINIMAXH3_SKIPPED = [
        "audio_patch_proj",
        "condition_proj",
        "final_layer.audio_out",
        "time_embedder.proj_in",
        "token_refiner.blocks.0.attn.qkv_proj",
        "video_patch_proj",
    ]

    def test_fp8_minimaxh3_flag_skips_highprec_layers(self):
        out = self._run_fp8({"minimaxh3": True})
        for base in self.MINIMAXH3_SKIPPED:
            self.assertFalse(_is_quantized(out, base), f"--minimaxh3: {base} should NOT be quantized")
            self.assertIn(f"{base}.weight", out)
        self.assertTrue(_is_quantized(out, "transformer.blocks.2.attn.qkv"))

    def test_minimaxh3_cli_flag_is_registered(self):
        args = get_parser().parse_args(["-i", "model.safetensors", "--minimaxh3"])
        self.assertTrue(args.minimaxh3)

    def test_nvfp4_minimaxh3_flag_skips_highprec_layers(self):
        out = self._run_nvfp4({"minimaxh3": True})
        for base in self.MINIMAXH3_SKIPPED:
            self.assertFalse(_is_quantized(out, base), f"nvfp4 --minimaxh3: {base} should NOT be quantized")
            self.assertIn(f"{base}.weight", out)
        self.assertTrue(_is_quantized(out, "transformer.blocks.2.attn.qkv"))

    def test_mxfp8_minimaxh3_flag_skips_highprec_layers(self):
        out = self._run_mxfp8({"minimaxh3": True})
        for base in self.MINIMAXH3_SKIPPED:
            self.assertFalse(_is_quantized(out, base), f"mxfp8 --minimaxh3: {base} should NOT be quantized")
            self.assertIn(f"{base}.weight", out)
        self.assertTrue(_is_quantized(out, "transformer.blocks.2.attn.qkv"))

    # ------------------------------------------------------------------
    # 5. --qwen35 filter (exclude) — all paths
    # ------------------------------------------------------------------

    QWEN35_SKIPPED = [
        "in_proj_a",
        "in_proj_b",
        "visual.merger.dense",
        "mtp.fc",
        "model.mtp.layers.2.attn",
        "visual.pos_embed",
    ]
    QWEN35_KEPT = [
        "transformer.blocks.2.attn.qkv",
        "net.blocks.2.attn",
        "model.layers.0.attn",
        "model.layers.63.attn",
        "model.language_model.layers.0.attn",
        "model.language_model.layers.34.attn",
        "model.language_model.layers.35.attn",
        "lm_head",
        "embed_tokens",
        "model.visual.deepstack_merger_list.2.linear_fc1",
        "model.visual.blocks.23.attn",
        "visual.patch_embed.proj",
        "visual.blocks.0.attn",
    ]

    def test_fp8_qwen35_flag_skips_excluded_layers(self):
        out = self._run_fp8({"qwen35": True, "generic_text": True})
        for base in self.QWEN35_SKIPPED:
            self.assertFalse(_is_quantized(out, base), f"--qwen35: {base} should NOT be quantized")
            self.assertFalse(_has_comfy_quant(out, base))
            self.assertIn(f"{base}.weight", out, f"--qwen35: {base}.weight must be preserved")

    def test_fp8_qwen35_flag_keeps_other_layers(self):
        out = self._run_fp8({"qwen35": True, "generic_text": True})
        for base in self.QWEN35_KEPT:
            self.assertTrue(_is_quantized(out, base), f"--qwen35: {base} should still be quantized")

    def test_fp8_qwen_vlm_flag_matches_qwen35_alias(self):
        out = self._run_fp8({"qwen_vlm": True, "generic_text": True})
        for base in self.QWEN35_SKIPPED:
            self.assertFalse(_is_quantized(out, base), f"--qwen_vlm: {base} should NOT be quantized")
        for base in self.QWEN35_KEPT:
            self.assertTrue(_is_quantized(out, base), f"--qwen_vlm: {base} should still be quantized")

    def test_fp8_composable_text_embed_head_and_visual_tower_filters(self):
        out = self._run_fp8({"qwen_vlm": True, "text_embed_head": True, "visual_tower": True, "generic_text": True})
        for base in (
            "lm_head",
            "embed_tokens",
            "model.visual.deepstack_merger_list.2.linear_fc1",
            "model.visual.blocks.23.attn",
            "visual.patch_embed.proj",
            "visual.blocks.0.attn",
        ):
            self.assertFalse(_is_quantized(out, base), f"composable filters: {base} should NOT be quantized")
            self.assertIn(f"{base}.weight", out)
        self.assertTrue(_is_quantized(out, "model.language_model.layers.34.attn"))

    def test_nvfp4_qwen35_flag_skips_excluded_layers(self):
        out = self._run_nvfp4({"qwen35": True, "generic_text": True})
        for base in self.QWEN35_SKIPPED:
            self.assertFalse(_is_quantized(out, base), f"nvfp4 --qwen35: {base} should NOT be quantized")
            self.assertIn(f"{base}.weight", out)

    def test_mxfp8_qwen35_flag_skips_excluded_layers(self):
        out = self._run_mxfp8({"qwen35": True, "generic_text": True})
        for base in self.QWEN35_SKIPPED:
            self.assertFalse(_is_quantized(out, base), f"mxfp8 --qwen35: {base} should NOT be quantized")
            self.assertIn(f"{base}.weight", out)

    # ------------------------------------------------------------------
    # 6. TEXT_MODEL_ALIASES: qwen35 via extract_filter_flags injects generic_text
    # ------------------------------------------------------------------

    def test_extract_filter_flags_qwen35_injects_generic_text(self):
        """extract_filter_flags must set generic_text=True when qwen35 is set."""
        # Build a fake args namespace with all MODEL_FILTERS keys set to False
        # except qwen35
        import types

        from convert_to_quant.constants import MODEL_FILTERS

        ns = types.SimpleNamespace()
        for name in MODEL_FILTERS.keys():
            setattr(ns, name, False)
        setattr(ns, "qwen35", True)

        flags = extract_filter_flags(ns)

        self.assertTrue(flags.get("qwen35"), "qwen35 must be True in flags")
        self.assertTrue(flags.get("generic_text"), "generic_text must be auto-injected when qwen35 is set")

    def test_extract_filter_flags_qwen_vlm_injects_generic_text(self):
        import types

        from convert_to_quant.constants import MODEL_FILTERS

        ns = types.SimpleNamespace()
        for name in MODEL_FILTERS.keys():
            setattr(ns, name, False)
        setattr(ns, "qwen_vlm", True)

        flags = extract_filter_flags(ns)

        self.assertTrue(flags.get("qwen_vlm"))
        self.assertTrue(flags.get("generic_text"))

    def test_extract_filter_flags_no_alias_without_qwen35(self):
        """generic_text must NOT be injected when qwen35 is not set."""
        import types

        from convert_to_quant.constants import MODEL_FILTERS

        ns = types.SimpleNamespace()
        for name in MODEL_FILTERS.keys():
            setattr(ns, name, False)

        flags = extract_filter_flags(ns)

        self.assertNotIn("generic_text", flags, "generic_text must not appear when no alias is active")

    # ------------------------------------------------------------------
    # 7. --qwen35 input_scale behavior via generic_text injection (FP8)
    # ------------------------------------------------------------------

    def test_fp8_qwen35_generic_text_produces_input_scale(self):
        """
        With qwen35 + generic_text active, quantized layers must have
        input_scale set to the computed weight scale (not 1.0 scalar),
        same as mistral/t5xxl behavior.
        """
        out = self._run_fp8({"qwen35": True, "generic_text": True})
        # A layer that is NOT excluded by qwen35 should have input_scale
        base = "transformer.blocks.2.attn.qkv"
        self.assertIn(f"{base}.weight_scale", out, f"{base} should be quantized")
        self.assertIn(f"{base}.input_scale", out, f"generic_text must produce input_scale for {base}")

    def test_fp8_no_text_filter_no_input_scale_by_default(self):
        """Without any text filter, input_scale must not be added."""
        out = self._run_fp8({})
        base = "transformer.blocks.2.attn.qkv"
        self.assertNotIn(f"{base}.input_scale", out, "No text filter active: input_scale must not appear")

    # ------------------------------------------------------------------
    # 8. t5xxl "remove" key deletes layers from output (FP8 path)
    # ------------------------------------------------------------------

    def test_fp8_t5xxl_remove_deletes_decoder_tensors(self):
        """
        --t5xxl must completely remove tensors matching T5XXL_REMOVE_KEY_NAMES
        (decoder.*, lm_head.*) from the output.
        """
        out = self._run_fp8({"t5xxl": True})

        # These contain "decoder" or "lm_head" — must be absent entirely
        removed = ["decoder.block.0.attn.weight", "lm_head.proj.weight", "lm_head.weight"]
        for key in removed:
            self.assertNotIn(key, out, f"t5xxl remove: {key} must be deleted from output")

    def test_fp8_t5xxl_remove_keeps_non_decoder_tensors(self):
        """Non-decoder layers must still be processed normally with --t5xxl."""
        out = self._run_fp8({"t5xxl": True})
        base = "transformer.blocks.2.attn.qkv"
        self.assertTrue(_is_quantized(out, base), f"t5xxl: {base} should still be quantized")

    # ------------------------------------------------------------------
    # 9. AVOID_KEY_NAMES: norm/bias/embed_tokens skipped by nvfp4/mxfp8 paths
    #    (these substring patterns are pre-loaded from AVOID_KEY_NAMES list
    #     in nvfp4/mxfp8 even with empty filter_flags)
    # ------------------------------------------------------------------

    def test_nvfp4_avoid_key_names_skipped(self):
        """embed_tokens and lm_head are in AVOID_KEY_NAMES; nvfp4 skips them."""
        out = self._run_nvfp4({})
        # embed_tokens is in AVOID_KEY_NAMES
        self.assertFalse(_is_quantized(out, "embed_tokens"), "embed_tokens (AVOID_KEY_NAMES) must not be quantized in nvfp4")
        self.assertFalse(_is_quantized(out, "lm_head"), "lm_head (AVOID_KEY_NAMES) must not be quantized in nvfp4")

    def test_mxfp8_avoid_key_names_skipped(self):
        out = self._run_mxfp8({})
        self.assertFalse(_is_quantized(out, "embed_tokens"))
        self.assertFalse(_is_quantized(out, "lm_head"))

    # ------------------------------------------------------------------
    # 10. exclude and highprec are functionally identical (FP8 path)
    # ------------------------------------------------------------------

    def test_fp8_highprec_skips_anima_target(self):
        """A filter using "highprec" must skip quantization of its patterns."""
        # anima uses highprec
        out = self._run_fp8({"anima": True})
        self.assertFalse(_is_quantized(out, "net.blocks.0.attn"), "highprec (anima): net.blocks.0.attn must not be quantized")

    def test_fp8_exclude_skips_qwen35_target(self):
        """A filter using "exclude" must skip quantization of its patterns."""
        # qwen35 uses exclude — use a separate output file to avoid Windows
        # file-lock when calling _run_fp8 twice in the same test method
        out = self._run_fp8({"qwen35": True})
        self.assertFalse(_is_quantized(out, "in_proj_a"), "exclude (qwen35): in_proj_a must not be quantized")

    # ------------------------------------------------------------------
    # 11. --exclude-layers regex (FP8 path)
    # ------------------------------------------------------------------

    def test_fp8_exclude_layers_regex(self):
        """--exclude-layers regex must skip matching layers."""
        out = self._run_fp8({}, exclude_layers=r"net\.blocks\.2")
        self.assertFalse(_is_quantized(out, "net.blocks.2.attn"), "exclude-layers regex: net.blocks.2.attn should be skipped")
        # Non-matching layer still quantized
        self.assertTrue(_is_quantized(out, "transformer.blocks.2.attn.qkv"))

    # ------------------------------------------------------------------
    # 12. Dimension shapes are preserved for skipped layers
    # ------------------------------------------------------------------

    def test_fp8_skipped_layer_weight_shape_and_output_dtype(self):
        model = _build_model()
        out = self._run_fp8({"anima": True})

        for base in self.ANIMA_SKIPPED:
            key = f"{base}.weight"
            if key in model:
                orig = model[key]
                self.assertEqual(out[key].shape, orig.shape, f"Shape mismatch for skipped {key}")
                self.assertEqual(out[key].dtype, orig.dtype, f"Output dtype mismatch for skipped {key}")

    def test_fp8_3d_4d_shape_preserved(self):
        """3D and 4D tensors must be copied with original shape and dtype."""
        model = _build_model()
        out = self._run_fp8({})
        for key in ("conv1d_layer.weight", "conv2d_layer.weight"):
            orig = model[key]
            self.assertEqual(out[key].shape, orig.shape)
            self.assertEqual(out[key].dtype, orig.dtype)


# ---------------------------------------------------------------------------
# MiniMax-H3 variant detection, metadata extraction, & new filter registry
# ---------------------------------------------------------------------------


class TestMiniMaxH3VariantAndMetadata(unittest.TestCase):

    def test_detect_minimax_h3_variant_cases(self):
        full_cq = {"blocks.0.adaln_proj.linear": {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 64}}
        cases = [
            (
                "full_dit_with_time_embedder_shape_and_cq",
                ["time_embedder.proj_in.weight", "blocks.0.adaln_proj.linear.weight"],
                {
                    "time_embedder.proj_in.weight": (64, 2688),
                    "blocks.0.adaln_proj.linear.weight": (96768, 2688)
                },
                full_cq,
                "full",
            ),
            (
                "full_dit_comfy_quant_only",
                ["blocks.0.attn.qkv.weight"],
                None,
                full_cq,
                "full",
            ),
            (
                "full_dit_time_embedder_only",
                ["time_embedder.proj_in.weight"],
                None,
                None,
                "full",
            ),
            (
                "full_dit_shape_only",
                ["blocks.0.adaln_proj.linear.weight"],
                {
                    "blocks.0.adaln_proj.linear.weight": (96768, 2688)
                },
                None,
                "full",
            ),
            (
                "folded_dit_adaln_t_table_and_rank8",
                ["adaln_t_table", "blocks.0.adaln_proj.linear.weight"],
                {
                    "adaln_t_table": (8, 8),
                    "blocks.0.adaln_proj.linear.weight": (96768, 8)
                },
                None,
                "folded",
            ),
            (
                "folded_dit_precedence_over_malformed_comfy_quant",
                ["adaln_t_table", "blocks.0.adaln_proj.linear.weight"],
                {
                    "adaln_t_table": (8, 8),
                    "blocks.0.adaln_proj.linear.weight": (96768, 8)
                },
                full_cq,
                "folded",
            ),
            (
                "folded_controlnet_rank8_without_adaln_t_table",
                ["control_blocks.0.adaln_proj.linear.weight", "control_proj_in.weight"],
                {
                    "control_blocks.0.adaln_proj.linear.weight": (96768, 8),
                    "control_proj_in.weight": (64, 64)
                },
                None,
                "folded",
            ),
            (
                "final_layer_adaln_proj_ignored",
                ["final_layer.adaln_proj.linear.weight"],
                {
                    "final_layer.adaln_proj.linear.weight": (64, 8)
                },
                None,
                "unknown",
            ),
            (
                "unknown_fallback",
                ["blocks.0.attn.qkv.weight"],
                {
                    "blocks.0.attn.qkv.weight": (64, 64)
                },
                None,
                "unknown",
            ),
        ]
        for label, keys, shapes, cq, expected in cases:
            with self.subTest(case=label):
                actual = detect_minimax_h3_variant(keys, tensor_shapes=shapes, comfy_quant_dicts=cq)
                self.assertEqual(actual, expected)

    def test_extract_comfy_quant_dicts_mapping_and_loader(self):
        valid_meta = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 64}
        tensors = {
            "blocks.0.adaln_proj.linear.weight": torch.zeros(4, 4),
            "blocks.0.adaln_proj.linear.comfy_quant": dict_to_tensor(valid_meta),
            "bad.layer.comfy_quant": torch.tensor(list(b"not-valid-json"), dtype=torch.uint8),
            "nondict.layer.comfy_quant": torch.tensor(list(b"[1, 2, 3]"), dtype=torch.uint8),
        }
        from_dict = extract_comfy_quant_dicts(tensors)
        self.assertEqual(from_dict, {"blocks.0.adaln_proj.linear": valid_meta})

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "cq_test.safetensors")
            save_file(tensors, path)
            with safe_open(path, framework="pt", device="cpu") as f:
                from_loader = extract_comfy_quant_dicts(f)
            self.assertEqual(from_loader, {"blocks.0.adaln_proj.linear": valid_meta})


class TestModelFiltersRegistryAndRegex(unittest.TestCase):

    NEW_FILTERS = (
        "moss_image",
        "fibo2",
        "pan2",
        "pixeldit",
        "seedvr2",
        "direct3d",
        "trellis2",
        "mage_flow",
        "ming_image",
        "minimax_music3",
        "hidream_o1",
        "umt5",
        "wevisone_vl",
    )

    def test_new_and_updated_model_filters_present_and_clean(self):
        for name in self.NEW_FILTERS:
            with self.subTest(filter_name=name):
                self.assertIn(name, MODEL_FILTERS)
                args = get_parser().parse_args(["-i", "model.safetensors", f"--{name}"])
                self.assertTrue(getattr(args, name))

        # Dead preserve_dtype key must be absent everywhere
        for name, cfg in MODEL_FILTERS.items():
            self.assertNotIn("preserve_dtype", cfg, f"Dead preserve_dtype still present on {name}")

        # Updated existing filters
        wan_patterns = set(MODEL_FILTERS["wan"]["highprec"])
        for expected in (
            "music_encoder",
            "music_injector",
            "music_projection",
            "audio_injector",
            "motion_encoder",
            "head_global.head",
            "img_emb_refimage.proj",
            "face_encoder.out_proj",
            "face_adapter",
            "video_model.time_projection",
        ):
            self.assertIn(expected, wan_patterns)

        self.assertIn("modulation.1.", MODEL_FILTERS["qwen"]["highprec"])

        gemma4_patterns = set(MODEL_FILTERS["gemma4"]["exclude"])
        for expected in (
            "audio",
            "per_layer_input_gate",
            "per_layer_projection",
            "per_layer_model_projection",
            "audio_projector",
            "embedding_projection",
            "patch_dense",
            "patch_embedder.input_proj",
            "subsample_conv_projection",
            "audio_model.output_proj",
            "vision",
            "multi_modal_projector",
        ):
            self.assertIn(expected, gemma4_patterns)

        # TEXT_MODEL_ALIASES must not expand to gemma4 or wevisone_vl
        for flag_name in ("gemma4", "wevisone_vl"):
            ns = types.SimpleNamespace(**{k: (k == flag_name) for k in MODEL_FILTERS})
            flags = extract_filter_flags(ns)
            self.assertTrue(flags.get(flag_name))
            self.assertNotIn("generic_text", flags)

    def test_resolve_patterns_and_regexes_for_new_filters(self):
        sample_matches = [
            ("moss_image", "video_embedder.proj.weight", "blocks.0.attn.weight"),
            ("fibo2", "blocks.0.adaLN_modulation.1.weight", "blocks.0.attn.weight"),
            ("pan2", "blocks.0.norm1.linear.weight", "blocks.0.attn.weight"),
            ("pixeldit", "net.pixel_blocks.0.mlp.fc1.weight", "net.pixel_blocks.0.attn.qkv.weight"),
            ("pixeldit", "core.pixel_blocks.0.mlp.fc2.weight", "net.patch_blocks.0.mlp.fc1.weight"),
            ("seedvr2", "vid_in.proj.weight", "blocks.0.attn.weight"),
            ("direct3d", "decoder.res_blocks.0.conv.weight", "encoder.blocks.0.attn.weight"),
            ("trellis2", "blocks.0.adaLN_modulation.weight", "blocks.0.attn.weight"),
            ("mage_flow", "time_text_embed.timestep_embedder.linear_1.weight", "blocks.0.attn.weight"),
            ("ming_image", "cap_embedder.1.weight", "blocks.0.attn.weight"),
            ("minimax_music3", "to_timestep_embed.linear.weight", "blocks.0.attn.weight"),
            ("hidream_o1", "visual.patch_embed.proj.weight", "blocks.0.attn.weight"),
            ("umt5", "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight", "encoder.block.0.ffn.wi.weight"),
            ("wevisone_vl", "visual.blocks.0.attn.weight", "model.language_model.layers.31.attn.weight"),
        ]
        for filter_name, should_skip, should_quantize in sample_matches:
            with self.subTest(filter_name=filter_name, key=should_skip):
                flags = {filter_name: True}
                resolved = resolve_model_filter_patterns(flags, tensor_keys=(should_skip, should_quantize))
                regexes = resolve_model_filter_regexes(flags)
                self.assertEqual(key_matches_model_filters(should_skip, resolved, regexes), filter_name)
                self.assertIsNone(key_matches_model_filters(should_quantize, resolved, regexes))


class TestNewFilterAndMiniMaxH3Conversions(unittest.TestCase):

    def _run_converter(self, tmpdir, name, input_tensors, runner):
        in_path = os.path.join(tmpdir, f"{name}_in.safetensors")
        out_path = os.path.join(tmpdir, f"{name}_out.safetensors")
        save_file(input_tensors, in_path)
        runner(in_path, out_path)
        return load_file(out_path), out_path

    def _build_minimaxh3_folded_model(self) -> dict:
        return {
            "adaln_t_table": torch.randn(8, 8, dtype=torch.float32),
            "blocks.0.adaln_proj.linear.weight": torch.randn(64, 8, dtype=torch.float16),
            "control_blocks.0.adaln_proj.linear.weight": torch.randn(64, 8, dtype=torch.float32),
            "control_proj_in.weight": torch.randn(64, 256, dtype=torch.float32),
            "before_proj.weight": torch.randn(64, 256, dtype=torch.float32),
            "after_proj.weight": torch.randn(64, 256, dtype=torch.float32),
            "blocks.0.attn.qkv.weight": torch.randn(64, 256, dtype=torch.float32),
        }

    def _build_minimaxh3_full_model(self) -> dict:
        return {
            "time_embedder.proj_in.weight": torch.randn(64, 256, dtype=torch.float32),
            "blocks.0.adaln_proj.linear.weight": torch.randn(64, 256, dtype=torch.float32),
            "blocks.0.attn.qkv.weight": torch.randn(64, 256, dtype=torch.float32),
        }

    def test_minimaxh3_folded_vs_full_across_all_converters(self):
        from convert_to_quant.formats.int4_conversion import convert_to_int4
        from convert_to_quant.formats.w6a8_conversion import convert_to_w6a8

        folded_model = self._build_minimaxh3_folded_model()
        full_model = self._build_minimaxh3_full_model()
        flags = {"minimaxh3": True}

        runners = [
            ("fp8", lambda i, o: convert_to_fp8_scaled(i, o, filter_flags=flags, **_FP8_KWARGS)),
            (
                "fp8_fallback",
                lambda i, o: convert_to_fp8_scaled(i, o, filter_flags=flags, fallback="fp8", **_FP8_KWARGS),
            ),
            (
                "int8",
                lambda i, o:
                convert_to_fp8_scaled(i, o, filter_flags=flags, **{
                    **_FP8_KWARGS, "int8": True,
                    "scaling_mode": "row"
                }),
            ),
            ("nvfp4", lambda i, o: convert_to_nvfp4(i, o, filter_flags=flags, **_NVFP4_KWARGS)),
            ("mxfp8", lambda i, o: convert_to_mxfp8(i, o, filter_flags=flags, **_MXFP8_KWARGS)),
            (
                "int4",
                lambda i, o: convert_to_int4(
                    i,
                    o,
                    filter_flags=flags,
                    simple=True,
                    convrot=True,
                    convrot_group_size=64,
                    calib_samples=4,
                    seed=0,
                    device="cpu",
                    comfy_quant=True,
                    save_quant_metadata=False,
                ),
            ),
            (
                "w6a8",
                lambda i, o: convert_to_w6a8(
                    i,
                    o,
                    filter_flags=flags,
                    simple=True,
                    convrot=True,
                    group_size=16,
                    convrot_group_size=256,
                    calib_samples=4,
                    seed=0,
                    device="cpu",
                    comfy_quant=True,
                    save_quant_metadata=False,
                ),
            ),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            for label, runner in runners:
                with self.subTest(converter=label, variant="folded"):
                    out, _ = self._run_converter(tmpdir, f"folded_{label}", folded_model, runner)
                    for base in ("blocks.0.adaln_proj.linear", "control_blocks.0.adaln_proj.linear"):
                        self.assertFalse(_is_quantized(out, base), f"{label}: folded {base} must stay unquantized")
                        self.assertFalse(_has_comfy_quant(out, base))
                        self.assertEqual(out[f"{base}.weight"].dtype, folded_model[f"{base}.weight"].dtype)
                    if label != "fp8_fallback":
                        for ctrl in ("control_proj_in", "before_proj", "after_proj"):
                            self.assertFalse(_is_quantized(out, ctrl), f"{label}: {ctrl} must stay unquantized")
                    self.assertTrue(_is_quantized(out, "blocks.0.attn.qkv"), f"{label}: attn.qkv must be quantized")

                if label == "fp8_fallback":
                    continue
                with self.subTest(converter=label, variant="full"):
                    out, _ = self._run_converter(tmpdir, f"full_{label}", full_model, runner)
                    self.assertFalse(_is_quantized(out, "time_embedder.proj_in"))
                    self.assertTrue(
                        _is_quantized(out, "blocks.0.adaln_proj.linear"),
                        f"{label}: full adaln_proj.linear must be quantized",
                    )
                    self.assertTrue(_is_quantized(out, "blocks.0.attn.qkv"))

    def test_pixeldit_regex_matching_and_dtype_preservation(self):
        from convert_to_quant.formats.int4_conversion import convert_to_int4
        from convert_to_quant.formats.w6a8_conversion import convert_to_w6a8

        model = {
            "net.pixel_blocks.0.mlp.fc1.weight": torch.randn(64, 256, dtype=torch.float32),
            "core.pixel_blocks.0.mlp.fc2.weight": torch.randn(64, 256, dtype=torch.float16),
            "net.pixel_blocks.0.attn.qkv.weight": torch.randn(64, 256, dtype=torch.float32),
            "net.patch_blocks.0.mlp.fc1.weight": torch.randn(64, 256, dtype=torch.float32),
        }
        flags = {"pixeldit": True}
        runners = [
            ("fp8", lambda i, o: convert_to_fp8_scaled(i, o, filter_flags=flags, output_dtype="bfloat16", **_FP8_KWARGS)),
            ("nvfp4", lambda i, o: convert_to_nvfp4(i, o, filter_flags=flags, output_dtype="bfloat16", **_NVFP4_KWARGS)),
            ("mxfp8", lambda i, o: convert_to_mxfp8(i, o, filter_flags=flags, output_dtype="bfloat16", **_MXFP8_KWARGS)),
            (
                "int4",
                lambda i, o: convert_to_int4(
                    i,
                    o,
                    filter_flags=flags,
                    simple=True,
                    convrot=True,
                    convrot_group_size=64,
                    calib_samples=4,
                    seed=0,
                    device="cpu",
                    comfy_quant=True,
                    save_quant_metadata=False,
                    output_dtype="bfloat16",
                ),
            ),
            (
                "w6a8",
                lambda i, o: convert_to_w6a8(
                    i,
                    o,
                    filter_flags=flags,
                    simple=True,
                    convrot=True,
                    group_size=16,
                    convrot_group_size=256,
                    calib_samples=4,
                    seed=0,
                    device="cpu",
                    comfy_quant=True,
                    save_quant_metadata=False,
                    output_dtype="bfloat16",
                ),
            ),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            for label, runner in runners:
                with self.subTest(converter=label):
                    out, _ = self._run_converter(tmpdir, f"pixeldit_{label}", model, runner)
                    for base in ("net.pixel_blocks.0.mlp.fc1", "core.pixel_blocks.0.mlp.fc2"):
                        self.assertFalse(_is_quantized(out, base), f"{label}: {base} should be skipped")
                        self.assertEqual(out[f"{base}.weight"].dtype, model[f"{base}.weight"].dtype)
                    for base in ("net.pixel_blocks.0.attn.qkv", "net.patch_blocks.0.mlp.fc1"):
                        self.assertTrue(_is_quantized(out, base), f"{label}: {base} should be quantized")

    def test_int4_qwen_vlm_exclude_final_language_layer_key_ordering(self):
        from unittest.mock import patch

        from convert_to_quant.constants import MODEL_FILTERS
        from convert_to_quant.formats.int4_conversion import convert_to_int4

        model = {
            "model.language_model.layers.0.attn.weight": torch.randn(64, 256, dtype=torch.float32),
            "model.language_model.layers.1.attn.weight": torch.randn(64, 256, dtype=torch.float32),
            "model.language_model.layers.2.attn.weight": torch.randn(64, 256, dtype=torch.float32),
        }
        patched_filters = dict(MODEL_FILTERS)
        patched_filters["_test_final_layer"] = {
            "help": "Test filter with exclude_final_language_layer",
            "category": "text",
            "exclude": [".layers.0."],
            "exclude_final_language_layer": True,
        }
        with patch.dict(MODEL_FILTERS, patched_filters, clear=False):
            with tempfile.TemporaryDirectory() as tmpdir:
                out, _ = self._run_converter(
                    tmpdir,
                    "int4_final_layer",
                    model,
                    lambda i, o: convert_to_int4(
                        i,
                        o,
                        filter_flags={"_test_final_layer": True},
                        simple=True,
                        convrot=True,
                        convrot_group_size=64,
                        calib_samples=4,
                        seed=0,
                        device="cpu",
                        comfy_quant=True,
                        save_quant_metadata=False,
                    ),
                )
            self.assertFalse(_is_quantized(out, "model.language_model.layers.0.attn"))
            self.assertTrue(_is_quantized(out, "model.language_model.layers.1.attn"))
            self.assertFalse(_is_quantized(out, "model.language_model.layers.2.attn"))

    def test_migration_hybrid_and_int8_folded_minimaxh3_rank8_guard(self):
        from convert_to_quant.formats.format_migration import convert_fp8_scaled_to_comfy_quant
        from convert_to_quant.formats.hybrid_mxfp8_conversion import convert_to_hybrid_mxfp8
        from convert_to_quant.formats.int8_conversion import convert_int8_to_comfy_quant

        bad_cq = dict_to_tensor({"format": "float8_e4m3fn"})
        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. format_migration (legacy FP8 -> comfy_quant)
            fp8_legacy = {
                "scaled_fp8": torch.empty(0, dtype=torch.float8_e4m3fn),
                "adaln_t_table": torch.randn(8, 8, dtype=torch.float32),
                "blocks.0.adaln_proj.linear.weight": torch.zeros(64, 8, dtype=torch.float8_e4m3fn),
                "blocks.0.adaln_proj.linear.scale_weight": torch.tensor(1.0, dtype=torch.float32),
                "blocks.0.adaln_proj.linear.comfy_quant": bad_cq.clone(),
                "control_blocks.0.adaln_proj.linear.weight": torch.randn(64, 8, dtype=torch.float16),
                "control_blocks.0.adaln_proj.linear.scale_weight": torch.tensor(1.0, dtype=torch.float32),
                "control_blocks.0.adaln_proj.linear.comfy_quant": bad_cq.clone(),
                "blocks.0.attn.qkv.weight": torch.zeros(64, 256, dtype=torch.float8_e4m3fn),
                "blocks.0.attn.qkv.scale_weight": torch.tensor(0.5, dtype=torch.float32),
            }
            out_fp8, out_fp8_path = self._run_converter(
                tmpdir,
                "mig_fp8",
                fp8_legacy,
                lambda i, o: convert_fp8_scaled_to_comfy_quant(i, o, save_quant_metadata=True),
            )
            self.assertEqual(out_fp8["control_blocks.0.adaln_proj.linear.weight"].dtype, torch.float16)
            for base in ("blocks.0.adaln_proj.linear", "control_blocks.0.adaln_proj.linear"):
                self.assertNotIn(f"{base}.weight_scale", out_fp8)
                self.assertNotIn(f"{base}.scale_weight", out_fp8)
                self.assertNotIn(f"{base}.comfy_quant", out_fp8)
            self.assertIn("blocks.0.attn.qkv.weight_scale", out_fp8)
            self.assertIn("blocks.0.attn.qkv.comfy_quant", out_fp8)
            with safe_open(out_fp8_path, framework="pt", device="cpu") as f:
                meta = json.loads(f.metadata()["_quantization_metadata"])
            self.assertNotIn("blocks.0.adaln_proj.linear", meta["layers"])
            self.assertNotIn("control_blocks.0.adaln_proj.linear", meta["layers"])
            self.assertIn("blocks.0.attn.qkv", meta["layers"])

            # 2. hybrid_mxfp8_conversion
            mxfp8_cq = dict_to_tensor({"format": "mxfp8", "orig_dtype": "torch.bfloat16"})
            hybrid_in = {
                "adaln_t_table": torch.randn(8, 8, dtype=torch.float32),
                "blocks.0.adaln_proj.linear.weight": torch.zeros(64, 8, dtype=torch.float8_e4m3fn),
                "blocks.0.adaln_proj.linear.weight_scale": torch.ones(64, 1, dtype=torch.uint8),
                "blocks.0.adaln_proj.linear.comfy_quant": mxfp8_cq.clone(),
                "blocks.0.attn.qkv.weight": torch.zeros(64, 256, dtype=torch.float8_e4m3fn),
                "blocks.0.attn.qkv.weight_scale": torch.full((64, 8), 127, dtype=torch.uint8),
                "blocks.0.attn.qkv.comfy_quant": mxfp8_cq.clone(),
            }
            out_hybrid, _ = self._run_converter(
                tmpdir,
                "hybrid_mxfp8",
                hybrid_in,
                lambda i, o: convert_to_hybrid_mxfp8(i, o),
            )
            self.assertEqual(tensor_to_dict(out_hybrid["blocks.0.adaln_proj.linear.comfy_quant"])["format"], "mxfp8")
            self.assertNotIn("blocks.0.adaln_proj.linear.weight_scalar", out_hybrid)
            self.assertEqual(tensor_to_dict(out_hybrid["blocks.0.attn.qkv.comfy_quant"])["format"], "hybrid_mxfp8")
            self.assertIn("blocks.0.attn.qkv.weight_scalar", out_hybrid)

            # 3. int8_conversion (legacy INT8 -> comfy_quant)
            int8_legacy = {
                "adaln_t_table": torch.randn(8, 8, dtype=torch.float32),
                "blocks.0.adaln_proj.linear.weight": torch.zeros(64, 8, dtype=torch.int8),
                "blocks.0.adaln_proj.linear.scale_weight": torch.ones(64, dtype=torch.float32),
                "blocks.0.adaln_proj.linear.comfy_quant": dict_to_tensor({"format": "int8_tensorwise"}),
                "blocks.0.attn.qkv.weight": torch.zeros(64, 256, dtype=torch.int8),
                "blocks.0.attn.qkv.scale_weight": torch.ones(64, dtype=torch.float32),
            }
            out_int8, out_int8_path = self._run_converter(
                tmpdir,
                "mig_int8",
                int8_legacy,
                lambda i, o: convert_int8_to_comfy_quant(i, o, save_quant_metadata=True),
            )
            self.assertNotIn("blocks.0.adaln_proj.linear.weight_scale", out_int8)
            self.assertNotIn("blocks.0.adaln_proj.linear.scale_weight", out_int8)
            self.assertNotIn("blocks.0.adaln_proj.linear.comfy_quant", out_int8)
            self.assertIn("blocks.0.attn.qkv.weight_scale", out_int8)
            self.assertIn("blocks.0.attn.qkv.comfy_quant", out_int8)
            with safe_open(out_int8_path, framework="pt", device="cpu") as f:
                int8_meta = json.loads(f.metadata()["_quantization_metadata"])
            self.assertNotIn("blocks.0.adaln_proj.linear", int8_meta["layers"])
            self.assertIn("blocks.0.attn.qkv", int8_meta["layers"])

    def test_format_migration_folded_minimaxh3_strips_dummy_weight_scale(self):
        from convert_to_quant.formats.format_migration import convert_fp8_scaled_to_comfy_quant

        bad_cq = dict_to_tensor({"format": "float8_e4m3fn"})
        with tempfile.TemporaryDirectory() as tmpdir:
            fp8_mixed = {
                "scaled_fp8": torch.empty(0, dtype=torch.float8_e4m3fn),
                "adaln_t_table": torch.randn(8, 8, dtype=torch.float32),
                "blocks.0.adaln_proj.linear.weight": torch.randn(96, 8, dtype=torch.float32),
                "blocks.0.adaln_proj.linear.weight_scale": torch.tensor([1.0], dtype=torch.float32),
                "blocks.0.adaln_proj.linear.input_scale": torch.tensor([1.0], dtype=torch.float32),
                "blocks.0.adaln_proj.linear.comfy_quant": bad_cq,
                "blocks.0.attn.qkv.weight": torch.zeros(64, 256, dtype=torch.float8_e4m3fn),
                "blocks.0.attn.qkv.scale_weight": torch.tensor(0.5, dtype=torch.float32),
            }
            out_fp8, _ = self._run_converter(
                tmpdir,
                "mig_fp8_dummy_weight_scale",
                fp8_mixed,
                lambda i, o: convert_fp8_scaled_to_comfy_quant(i, o, save_quant_metadata=True),
            )
            self.assertEqual(out_fp8["blocks.0.adaln_proj.linear.weight"].dtype, torch.float32)
            self.assertNotIn("blocks.0.adaln_proj.linear.comfy_quant", out_fp8)
            self.assertNotIn("blocks.0.adaln_proj.linear.weight_scale", out_fp8)
            self.assertNotIn("blocks.0.adaln_proj.linear.input_scale", out_fp8)
            self.assertIn("blocks.0.attn.qkv.comfy_quant", out_fp8)


if __name__ == "__main__":
    unittest.main()
