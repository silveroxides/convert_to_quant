"""
Unit tests for mapping a --layer-config entry's "format" string to the
internal layer_format used to select a converter.

Regression test for: "format": "nvfp4" (or "mxfp8") in --layer-config
silently becoming "fp8" because the fmt -> layer_format narrowing switch
had no branch for those formats. See BUG_layer_config_nvfp4.md.
"""

import unittest

from convert_to_quant.config.layer_config import MODEL_QUANT_PRESETS, get_layer_settings, load_quant_preset
from convert_to_quant.formats.fp8_conversion import resolve_layer_config_format
from convert_to_quant.utils.convrot import find_max_compatible_group_size


class TestResolveLayerConfigFormat(unittest.TestCase):

    def test_nvfp4_maps_to_nvfp4(self):
        self.assertEqual(resolve_layer_config_format("nvfp4"), "nvfp4")

    def test_mxfp8_maps_to_mxfp8(self):
        self.assertEqual(resolve_layer_config_format("mxfp8"), "mxfp8")

    def test_float8_variants_map_to_fp8(self):
        self.assertEqual(resolve_layer_config_format("float8_e4m3fn"), "fp8")

    def test_int8_variants_map_to_int8(self):
        self.assertEqual(resolve_layer_config_format("int8_symmetric"), "int8")

    def test_unknown_format_falls_back_to_fp8(self):
        self.assertEqual(resolve_layer_config_format("bogus"), "fp8")


class TestModelQuantPresetsAndConvrotCap(unittest.TestCase):

    def test_all_presets_compile_cleanly(self):
        self.assertGreaterEqual(len(MODEL_QUANT_PRESETS), 25)
        for name in MODEL_QUANT_PRESETS:
            compiled = load_quant_preset(name)
            self.assertIn("_compiled_patterns", compiled)
            self.assertIn("_default", compiled)

    def test_key_multiformat_preset_resolutions(self):
        boogu_fp8 = load_quant_preset("boogu_fp8_scaled")
        self.assertTrue(get_layer_settings("single_stream_layers.0.attn.to_k.weight", boogu_fp8)["full_precision_matrix_mult"])
        self.assertTrue(get_layer_settings("norm_out.linear_1.weight", boogu_fp8)["skip"])
        self.assertEqual(get_layer_settings("single_stream_layers.0.attn.to_q.weight", boogu_fp8)["format"], "float8_e4m3fn")

        ideo_nvfp4 = load_quant_preset("ideogram4_nvfp4_mixed")
        self.assertTrue(get_layer_settings("embed_image_indicator.weight", ideo_nvfp4)["skip"])
        self.assertEqual(get_layer_settings("layers.0.adaln_modulation.weight", ideo_nvfp4)["format"], "float8_e4m3fn")
        self.assertEqual(get_layer_settings("layers.0.attention.qkv.weight", ideo_nvfp4)["format"], "nvfp4")

        q35_int8 = load_quant_preset("qwen35_int8_convrot")
        q35_w4a8 = load_quant_preset("qwen35_w4a8")
        self.assertEqual(get_layer_settings("model.visual.blocks.0.attn.qkv.weight", q35_int8)["format"], "int8_tensorwise")
        self.assertTrue(get_layer_settings("model.visual.blocks.0.attn.qkv.weight", q35_w4a8)["skip"])
        self.assertEqual(get_layer_settings("lm_head.weight", q35_w4a8)["format"], "int8_tensorwise")
        self.assertEqual(get_layer_settings("model.language_model.embed_tokens.weight", q35_w4a8)["format"], "int8_tensorwise")

        q3vl_w4a8 = load_quant_preset("qwen3vl_w4a8")
        self.assertEqual(get_layer_settings("lm_head.weight", q3vl_w4a8)["format"], "int8_tensorwise")
        self.assertTrue(get_layer_settings("model.visual.blocks.0.attn.qkv.weight", q3vl_w4a8)["skip"])

        mm_w6a8 = load_quant_preset("minimax_h3_w6a8")
        self.assertEqual(get_layer_settings("final_layer.video_out.weight", mm_w6a8)["format"], "w6a8_int8")
        self.assertEqual(get_layer_settings("token_refiner.blocks.0.mlp.fc1.weight", mm_w6a8)["format"], "int8_tensorwise")
        self.assertTrue(get_layer_settings("blocks.0.adaln_proj.linear.weight", mm_w6a8)["skip"])

        qi_nvfp4 = load_quant_preset("qwen_image_nvfp4")
        self.assertEqual(get_layer_settings("transformer_blocks.0.attn.to_q.weight", qi_nvfp4)["format"], "nvfp4")
        self.assertEqual(
            get_layer_settings("transformer_blocks.0.txt_mlp.net.0.proj.weight", qi_nvfp4)["format"], "float8_e4m3fn"
        )
        self.assertTrue(get_layer_settings("transformer_blocks.0.attn.add_k_proj.weight", qi_nvfp4)["skip"])

        scail_mix = load_quant_preset("scail2_nvfp4_mxfp8_mix")
        self.assertEqual(get_layer_settings("blocks.0.self_attn.o.weight", scail_mix)["format"], "mxfp8")
        self.assertEqual(get_layer_settings("blocks.0.cross_attn.o.weight", scail_mix)["format"], "nvfp4")

        q38_w4a8 = load_quant_preset("qwen38_27b_w4a8")
        self.assertEqual(
            get_layer_settings("model.language_model.layers.0.mlp.down_proj.weight", q38_w4a8)["format"],
            "asym_w4a8_int8",
        )
        self.assertEqual(
            get_layer_settings("model.visual.blocks.0.mlp.linear_fc2.weight", q38_w4a8)["format"],
            "int8_tensorwise",
        )
        self.assertEqual(
            get_layer_settings("model.visual.blocks.0.mlp.linear_fc2.weight", q38_w4a8)["convrot_group_size"],
            16,
        )
        self.assertFalse(
            get_layer_settings("model.visual.blocks.0.mlp.linear_fc2.weight", q38_w4a8).get("dynamic_convrot", False)
        )
        self.assertEqual(
            get_layer_settings("model.visual.blocks.0.attn.qkv.weight", q38_w4a8)["convrot_group_size"],
            64,
        )
        self.assertEqual(get_layer_settings("lm_head.weight", q38_w4a8)["format"], "int8_tensorwise")
        self.assertEqual(get_layer_settings("mtp.layers.0.mlp.down_proj.weight", q38_w4a8)["format"], "int8_tensorwise")
        self.assertTrue(get_layer_settings("model.language_model.layers.0.linear_attn.in_proj_a.weight", q38_w4a8)["skip"])
        self.assertTrue(get_layer_settings("mtp.fc.weight", q38_w4a8)["skip"])

        hd_mxfp8 = load_quant_preset("hidream_o1_mxfp8")
        self.assertTrue(get_layer_settings("model.language_model.embed_tokens.weight", hd_mxfp8)["skip"])
        self.assertFalse(
            get_layer_settings("model.language_model.layers.0.mlp.gate_proj.weight", hd_mxfp8)["full_precision_matrix_mult"]
        )
        self.assertTrue(
            get_layer_settings("model.language_model.layers.0.mlp.down_proj.weight", hd_mxfp8)["full_precision_matrix_mult"]
        )

    def test_find_max_compatible_group_size_with_max_cap(self):
        self.assertEqual(find_max_compatible_group_size(4096, min_group_size=16, max_group_size=256), 256)
        self.assertEqual(find_max_compatible_group_size(1152, min_group_size=16, max_group_size=256), 64)
        self.assertEqual(find_max_compatible_group_size(3360, min_group_size=16, max_group_size=256), 16)
        self.assertEqual(find_max_compatible_group_size(4096, min_group_size=256), 4096)


if __name__ == "__main__":
    unittest.main()
