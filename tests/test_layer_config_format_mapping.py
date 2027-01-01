"""
Unit tests for mapping a --layer-config entry's "format" string to the
internal layer_format used to select a converter.

Regression test for: "format": "nvfp4" (or "mxfp8") in --layer-config
silently becoming "fp8" because the fmt -> layer_format narrowing switch
had no branch for those formats. See BUG_layer_config_nvfp4.md.
"""

import json
import os
import tempfile
import unittest

from convert_to_quant.config.layer_config import AUTO_QUANT_PRESETS, MODEL_QUANT_PRESETS, build_auto_preset_config, export_quant_preset, get_layer_settings, load_quant_preset, read_safetensors_weight_shapes, validate_and_compile_layer_config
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

    def test_w3a8_and_w5a8_variants_map_correctly(self):
        self.assertEqual(resolve_layer_config_format("w3a8_int8"), "w3a8")
        self.assertEqual(resolve_layer_config_format("w3a8"), "w3a8")
        self.assertEqual(resolve_layer_config_format("w5a8_int8"), "w5a8")
        self.assertEqual(resolve_layer_config_format("w5a8"), "w5a8")

    def test_unknown_format_falls_back_to_fp8(self):
        self.assertEqual(resolve_layer_config_format("bogus"), "fp8")


class TestModelQuantPresetsAndConvrotCap(unittest.TestCase):

    def test_all_presets_compile_cleanly(self):
        self.assertGreaterEqual(len(MODEL_QUANT_PRESETS), 43)
        self.assertEqual(set(AUTO_QUANT_PRESETS.keys()), {"auto_int8", "auto_w4a8", "auto_wxa8", "auto_w6a8"})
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

        q38_wxa8 = load_quant_preset("qwen38_27b_wxa8_gptq")
        # 1. asym_w4a8_int8 (LM linear_attn / self_attn)
        self.assertEqual(
            get_layer_settings("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", q38_wxa8)["format"],
            "asym_w4a8_int8",
        )
        self.assertEqual(
            get_layer_settings("model.language_model.layers.0.self_attn.q_proj.weight", q38_wxa8)["format"],
            "asym_w4a8_int8",
        )
        # 2. w3a8_int8 (LM MLP)
        w3_cfg = get_layer_settings("model.language_model.layers.0.mlp.down_proj.weight", q38_wxa8)
        self.assertEqual(w3_cfg["format"], "w3a8_int8")
        self.assertEqual(w3_cfg["group_size"], 16)
        self.assertEqual(w3_cfg["convrot_group_size"], 256)
        # 3. w5a8_int8 (lm_head)
        w5_cfg = get_layer_settings("lm_head.weight", q38_wxa8)
        self.assertEqual(w5_cfg["format"], "w5a8_int8")
        self.assertEqual(w5_cfg["group_size"], 16)
        self.assertEqual(w5_cfg["convrot_group_size"], 256)
        # 4. w6a8_int8 (mtp.layers.0)
        w6_cfg = get_layer_settings("mtp.layers.0.mlp.down_proj.weight", q38_wxa8)
        self.assertEqual(w6_cfg["format"], "w6a8_int8")
        self.assertEqual(w6_cfg["group_size"], 32)
        self.assertEqual(w6_cfg["convrot_group_size"], 256)
        self.assertEqual(
            get_layer_settings("mtp.layers.0.self_attn.q_proj.weight", q38_wxa8)["format"],
            "w6a8_int8",
        )
        # 5. int8-64 (visual attn & linear_fc1)
        vis64_cfg = get_layer_settings("model.visual.blocks.0.attn.qkv.weight", q38_wxa8)
        self.assertEqual(vis64_cfg["format"], "int8_tensorwise")
        self.assertEqual(vis64_cfg["convrot_group_size"], 64)
        self.assertEqual(
            get_layer_settings("model.visual.blocks.0.mlp.linear_fc1.weight", q38_wxa8)["convrot_group_size"],
            64,
        )
        # 6. int8-16 (visual linear_fc2)
        vis16_cfg = get_layer_settings("model.visual.blocks.0.mlp.linear_fc2.weight", q38_wxa8)
        self.assertEqual(vis16_cfg["format"], "int8_tensorwise")
        self.assertEqual(vis16_cfg["convrot_group_size"], 16)
        self.assertFalse(vis16_cfg.get("dynamic_convrot", False))
        # 7. int8-256 (embed_tokens & mtp.fc)
        emb_cfg = get_layer_settings("model.language_model.embed_tokens.weight", q38_wxa8)
        self.assertEqual(emb_cfg["format"], "int8_tensorwise")
        self.assertEqual(emb_cfg["convrot_group_size"], 256)
        mtp_fc_cfg = get_layer_settings("mtp.fc.weight", q38_wxa8)
        self.assertEqual(mtp_fc_cfg["format"], "int8_tensorwise")
        self.assertEqual(mtp_fc_cfg["convrot_group_size"], 256)
        # 8. skip (BF16)
        self.assertTrue(get_layer_settings("model.language_model.layers.0.linear_attn.in_proj_a.weight", q38_wxa8)["skip"])
        self.assertTrue(get_layer_settings("model.visual.merger.linear_fc1.weight", q38_wxa8)["skip"])
        self.assertTrue(get_layer_settings("model.visual.pos_embed.weight", q38_wxa8)["skip"])

        hd_mxfp8 = load_quant_preset("hidream_o1_mxfp8")
        self.assertTrue(get_layer_settings("model.language_model.embed_tokens.weight", hd_mxfp8)["skip"])
        self.assertFalse(
            get_layer_settings("model.language_model.layers.0.mlp.gate_proj.weight", hd_mxfp8)["full_precision_matrix_mult"]
        )
        self.assertTrue(
            get_layer_settings("model.language_model.layers.0.mlp.down_proj.weight", hd_mxfp8)["full_precision_matrix_mult"]
        )

        g4_int8 = load_quant_preset("gemma4_int8_convrot")
        self.assertTrue(get_layer_settings("vision_model.patch_dense.weight", g4_int8)["skip"])
        self.assertTrue(get_layer_settings("vision_model.patch_embedder.input_proj.weight", g4_int8)["skip"])
        self.assertTrue(get_layer_settings("audio_projector.embedding_projection.weight", g4_int8)["skip"])
        self.assertEqual(
            get_layer_settings("model.layers.0.self_attn.q_proj.weight", g4_int8)["format"],
            "int8_tensorwise",
        )

        g4_w4a8 = load_quant_preset("gemma4_w4a8")
        self.assertTrue(get_layer_settings("vision_model.patch_dense.weight", g4_w4a8)["skip"])
        self.assertEqual(get_layer_settings("model.embed_tokens.weight", g4_w4a8)["format"], "int8_tensorwise")
        self.assertEqual(
            get_layer_settings("vision_model.encoder.layers.0.mlp.down_proj.linear.weight", g4_w4a8)["format"],
            "int8_tensorwise"
        )
        self.assertEqual(get_layer_settings("model.layers.0.self_attn.q_proj.weight", g4_w4a8)["format"], "asym_w4a8_int8")

        g4_wxa8 = load_quant_preset("gemma4_wxa8")
        self.assertTrue(get_layer_settings("vision_model.patch_dense.weight", g4_wxa8)["skip"])
        self.assertEqual(
            get_layer_settings("vision_model.encoder.layers.0.mlp.down_proj.linear.weight", g4_wxa8)["format"],
            "int8_tensorwise"
        )
        self.assertEqual(get_layer_settings("model.layers.0.self_attn.q_proj.weight", g4_wxa8)["format"], "asym_w4a8_int8")
        self.assertEqual(get_layer_settings("model.layers.0.mlp.down_proj.weight", g4_wxa8)["format"], "w3a8_int8")

        g4_w6a8 = load_quant_preset("gemma4_w6a8")
        self.assertEqual(get_layer_settings("model.layers.0.self_attn.q_proj.weight", g4_w6a8)["format"], "w6a8_int8")
        self.assertEqual(get_layer_settings("model.embed_tokens.weight", g4_w6a8)["format"], "int8_tensorwise")

        from convert_to_quant.config.layer_config import format_quant_presets_table
        table = format_quant_presets_table()
        self.assertIn("[auto]", table)
        self.assertIn("auto_int8", table)
        self.assertIn("auto_w4a8", table)
        self.assertIn("auto_wxa8", table)
        self.assertIn("auto_w6a8", table)

    def test_auto_preset_compiler_comfyui_models_and_geometry_fallbacks(self):
        gemma4_12b_shapes = {
            "vision_model.patch_dense.weight": (1152, 768),
            "vision_model.patch_embedder.input_proj.weight": (1152, 768),
            "multi_modal_projector.embedding_projection.weight": (3840, 1152),
            "audio_projector.embedding_projection.weight": (3840, 1536),
            "per_layer_model_projection.weight": (256, 3840),
            "model.embed_tokens.weight": (262144, 3840),
            "model.layers.0.self_attn.q_proj.weight": (4096, 3840),
            "model.layers.0.mlp.down_proj.weight": (3840, 15360),
        }

        for preset_name, expected_q_fmt, expected_down_fmt in (
            ("auto_int8", "int8_tensorwise", "int8_tensorwise"),
            ("auto_w4a8", "asym_w4a8_int8", "asym_w4a8_int8"),
            ("auto_wxa8", "asym_w4a8_int8", "w3a8_int8"),
            ("auto_w6a8", "w6a8_int8", "w6a8_int8"),
        ):
            raw_cfg = build_auto_preset_config(gemma4_12b_shapes, preset_name)
            self.assertEqual(raw_cfg["_auto_preset_summary"]["preset"], preset_name)
            compiled = validate_and_compile_layer_config(raw_cfg)

            for proj_key in (
                "vision_model.patch_dense.weight",
                "vision_model.patch_embedder.input_proj.weight",
                "multi_modal_projector.embedding_projection.weight",
                "audio_projector.embedding_projection.weight",
                "per_layer_model_projection.weight",
            ):
                self.assertTrue(get_layer_settings(proj_key, compiled)["skip"], f"{preset_name}: {proj_key}")

            emb_cfg = get_layer_settings("model.embed_tokens.weight", compiled)
            self.assertEqual(emb_cfg["format"], "int8_tensorwise")
            self.assertEqual(emb_cfg["convrot_group_size"], 256)

            q_cfg = get_layer_settings("model.layers.0.self_attn.q_proj.weight", compiled)
            self.assertEqual(q_cfg["format"], expected_q_fmt)

            down_cfg = get_layer_settings("model.layers.0.mlp.down_proj.weight", compiled)
            self.assertEqual(down_cfg["format"], expected_down_fmt)

        mixed_shapes = {
            "lm_head.weight": (151936, 5120),
            "mtp.layers.0.mlp.down_proj.weight": (5120, 17408),
            "mtp.fc.weight": (5120, 10240),
            "model.layers.0.linear_attn.in_proj_a.weight": (48, 5120),
            "visual.blocks.0.attn.qkv.weight": (3456, 1152),
            "visual.blocks.0.mlp.linear_fc2.weight": (1152, 4304),
            "vision_model.encoder.layers.0.mlp.down_proj.linear.weight": (768, 3072),
            "audio_model.layers.0.feed_forward1.ffw_layer_1.linear.weight": (6144, 1536),
            "model.layers.1.self_attn.q_proj.weight": (1024, 192),
            "model.layers.2.self_attn.q_proj.weight": (1024, 80),
            "model.layers.3.self_attn.q_proj.weight": (1024, 24),
            "model.layers.4.self_attn.q_proj.weight": (1024, 8),
        }

        mixed_cfg = validate_and_compile_layer_config(build_auto_preset_config(mixed_shapes, "auto_wxa8"))
        self.assertEqual(get_layer_settings("lm_head.weight", mixed_cfg)["format"], "w5a8_int8")
        self.assertEqual(get_layer_settings("mtp.layers.0.mlp.down_proj.weight", mixed_cfg)["format"], "w6a8_int8")
        self.assertTrue(get_layer_settings("mtp.fc.weight", mixed_cfg)["skip"])
        self.assertTrue(get_layer_settings("model.layers.0.linear_attn.in_proj_a.weight", mixed_cfg)["skip"])

        vis_qkv_cfg = get_layer_settings("visual.blocks.0.attn.qkv.weight", mixed_cfg)
        self.assertEqual(vis_qkv_cfg["format"], "int8_tensorwise")
        self.assertEqual(vis_qkv_cfg["convrot_group_size"], 64)

        vis_fc2_cfg = get_layer_settings("visual.blocks.0.mlp.linear_fc2.weight", mixed_cfg)
        self.assertEqual(vis_fc2_cfg["format"], "int8_tensorwise")
        self.assertEqual(vis_fc2_cfg["convrot_group_size"], 16)

        g4_vis_cfg = get_layer_settings("vision_model.encoder.layers.0.mlp.down_proj.linear.weight", mixed_cfg)
        self.assertEqual(g4_vis_cfg["format"], "int8_tensorwise")
        self.assertEqual(g4_vis_cfg["convrot_group_size"], 256)

        g4_aud_cfg = get_layer_settings("audio_model.layers.0.feed_forward1.ffw_layer_1.linear.weight", mixed_cfg)
        self.assertEqual(g4_aud_cfg["format"], "int8_tensorwise")
        self.assertEqual(g4_aud_cfg["convrot_group_size"], 256)

        narrow_192_cfg = get_layer_settings("model.layers.1.self_attn.q_proj.weight", mixed_cfg)
        self.assertEqual(narrow_192_cfg["format"], "int8_tensorwise")
        self.assertEqual(narrow_192_cfg["convrot_group_size"], 64)

        narrow_80_cfg = get_layer_settings("model.layers.2.self_attn.q_proj.weight", mixed_cfg)
        self.assertEqual(narrow_80_cfg["format"], "int8_tensorwise")
        self.assertEqual(narrow_80_cfg["convrot_group_size"], 16)

        self.assertTrue(get_layer_settings("model.layers.3.self_attn.q_proj.weight", mixed_cfg)["skip"])
        self.assertTrue(get_layer_settings("model.layers.4.self_attn.q_proj.weight", mixed_cfg)["skip"])

    def test_structural_header_graph_unseen_models_and_dit_boundaries(self):
        # 1. Unseen 2027 multimodal architecture (zero known regex names)
        unseen_shapes = {
            "video_stem.proj.weight": (2048, 768),
            "vocab_table.weight": (65536, 2048),
        }
        for i in range(8):
            unseen_shapes[f"optic_enc.stages.{i}.proj.weight"] = (1024, 1024)
            unseen_shapes[f"core_stack.{i}.attn.weight"] = (2048, 2048)
            unseen_shapes[f"core_stack.{i}.tiny_gate.weight"] = (32, 2048)

        unseen_raw = build_auto_preset_config(unseen_shapes, "auto_w4a8")
        unseen_cfg = validate_and_compile_layer_config(unseen_raw)
        self.assertTrue(get_layer_settings("video_stem.proj.weight", unseen_cfg)["skip"])
        vocab_cfg = get_layer_settings("vocab_table.weight", unseen_cfg)
        self.assertEqual(vocab_cfg["format"], "int8_tensorwise")
        self.assertEqual(vocab_cfg["convrot_group_size"], 256)
        optic_cfg = get_layer_settings("optic_enc.stages.3.proj.weight", unseen_cfg)
        self.assertEqual(optic_cfg["format"], "int8_tensorwise")
        self.assertEqual(optic_cfg["convrot_group_size"], 256)
        self.assertEqual(get_layer_settings("core_stack.3.attn.weight", unseen_cfg)["format"], "asym_w4a8_int8")
        self.assertTrue(get_layer_settings("core_stack.3.tiny_gate.weight", unseen_cfg)["skip"])

        # 2. Flux-style dual-stream DiT (both stacks >= 20% stacked param share remain primary)
        flux_shapes = {}
        for i in range(8):
            flux_shapes[f"double_blocks.{i}.img_attn.weight"] = (2048, 2048)
            flux_shapes[f"double_blocks.{i}.txt_attn.weight"] = (2048, 2048)
            flux_shapes[f"single_blocks.{i}.linear1.weight"] = (2048, 2048)

        flux_raw = build_auto_preset_config(flux_shapes, "auto_w4a8")
        flux_cfg = validate_and_compile_layer_config(flux_raw)
        self.assertEqual(
            set(flux_raw["_auto_preset_summary"]["structural_graph"]["primary_stacks"]),
            {"double_blocks", "single_blocks"},
        )
        self.assertEqual(get_layer_settings("double_blocks.3.img_attn.weight", flux_cfg)["format"], "asym_w4a8_int8")
        self.assertEqual(get_layer_settings("single_blocks.3.linear1.weight", flux_cfg)["format"], "asym_w4a8_int8")

        # 3. 20-block Video DiT boundary-block protection (b = max(1, min(4, 20 // 10)) = 2)
        dit20_shapes = {f"blocks.{i}.attn.weight": (2048, 2048) for i in range(20)}
        dit20_raw = build_auto_preset_config(dit20_shapes, "auto_w4a8")
        dit20_cfg = validate_and_compile_layer_config(dit20_raw)
        self.assertEqual(
            dit20_raw["_auto_preset_summary"]["structural_graph"]["boundary_blocks_protected"],
            {"blocks": [0, 1, 18, 19]},
        )
        for i in range(20):
            blk_cfg = get_layer_settings(f"blocks.{i}.attn.weight", dit20_cfg)
            if i in (0, 1, 18, 19):
                self.assertEqual(blk_cfg["format"], "int8_tensorwise", f"boundary block {i}")
                self.assertEqual(blk_cfg["convrot_group_size"], 256, f"boundary block {i}")
            else:
                self.assertEqual(blk_cfg["format"], "asym_w4a8_int8", f"interior block {i}")

        # 4. Full-depth 16-layer ComfyUI LLM (no DiT boundary protection on LLM stacks)
        llm16_shapes = {}
        for i in range(16):
            llm16_shapes[f"model.layers.{i}.self_attn.q_proj.weight"] = (4096, 3840)
            llm16_shapes[f"model.layers.{i}.mlp.down_proj.weight"] = (3840, 15360)

        llm16_raw = build_auto_preset_config(llm16_shapes, "auto_wxa8")
        llm16_cfg = validate_and_compile_layer_config(llm16_raw)
        self.assertEqual(llm16_raw["_auto_preset_summary"]["structural_graph"]["boundary_blocks_protected"], {})
        for i in (0, 7, 15):
            self.assertEqual(
                get_layer_settings(f"model.layers.{i}.self_attn.q_proj.weight", llm16_cfg)["format"],
                "asym_w4a8_int8",
            )
            self.assertEqual(
                get_layer_settings(f"model.layers.{i}.mlp.down_proj.weight", llm16_cfg)["format"],
                "w3a8_int8",
            )

    def test_auto_preset_edge_cases_empty_all_skipped_and_shallow_refiners(self):
        empty_raw = build_auto_preset_config({}, "auto_w4a8")
        self.assertEqual(empty_raw["_default"], {"skip": True})
        self.assertTrue(validate_and_compile_layer_config(empty_raw)["_default"]["skip"])

        only_1d_raw = build_auto_preset_config({"model.norm.weight": (2048, ), "model.bias": (2048, )}, "auto_wxa8")
        self.assertEqual(only_1d_raw["_default"], {"skip": True})
        self.assertTrue(validate_and_compile_layer_config(only_1d_raw)["_default"]["skip"])

        all_skipped_raw = build_auto_preset_config(
            {
                "vision_model.patch_dense.weight": (1152, 768),
                "blocks.0.adaLN_modulation.weight": (1024, 1024),
                "model.layers.0.tiny_gate.weight": (8, 8),
            },
            "auto_w4a8",
        )
        self.assertEqual(all_skipped_raw["_default"], {"skip": True})
        all_skipped_cfg = validate_and_compile_layer_config(all_skipped_raw)
        self.assertTrue(get_layer_settings("vision_model.patch_dense.weight", all_skipped_cfg)["skip"])
        self.assertTrue(get_layer_settings("blocks.0.adaLN_modulation.weight", all_skipped_cfg)["skip"])

        dit_refiner_shapes = {f"blocks.{i}.attn.weight": (2048, 2048) for i in range(20)}
        dit_refiner_shapes["token_refiner.blocks.0.attn.weight"] = (1024, 1024)
        dit_refiner_shapes["token_refiner.blocks.1.attn.weight"] = (1024, 1024)
        dit_refiner_shapes["token_refiner.blocks.0.adaLN_modulation.weight"] = (1024, 1024)
        dit_refiner_cfg = validate_and_compile_layer_config(build_auto_preset_config(dit_refiner_shapes, "auto_w4a8"))
        self.assertEqual(
            get_layer_settings("token_refiner.blocks.0.attn.weight", dit_refiner_cfg)["format"],
            "int8_tensorwise",
        )
        self.assertTrue(get_layer_settings("token_refiner.blocks.0.adaLN_modulation.weight", dit_refiner_cfg)["skip"])
        self.assertEqual(
            get_layer_settings("blocks.10.attn.weight", dit_refiner_cfg)["format"],
            "asym_w4a8_int8",
        )

    def test_export_quant_preset_checkpoint_overwrite_guard_and_corrupt_header(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            fake_ckpt = os.path.join(tmp_dir, "model.safetensors")
            sentinel_bytes = b"sentinel-checkpoint-bytes"
            with open(fake_ckpt, "wb") as f:
                f.write(sentinel_bytes)

            with self.assertRaisesRegex(ValueError, "Refusing to overwrite checkpoint"):
                export_quant_preset("gemma4_wxa8", fake_ckpt)

            with open(fake_ckpt, "rb") as f:
                self.assertEqual(f.read(), sentinel_bytes)

            nested_json = os.path.join(tmp_dir, "nested", "subdir", "gemma4_wxa8.json")
            export_quant_preset("gemma4_wxa8", nested_json)
            self.assertTrue(os.path.isfile(nested_json))
            with open(nested_json, "r", encoding="utf-8") as f:
                parsed = json.load(f)
            self.assertIn("_default", parsed)

            corrupt_file = os.path.join(tmp_dir, "corrupt.safetensors")
            with open(corrupt_file, "wb") as f:
                f.write(b"not-a-valid-safetensors-header")
            with self.assertRaises(ValueError):
                read_safetensors_weight_shapes(corrupt_file)
            with self.assertRaises(ValueError):
                read_safetensors_weight_shapes(tmp_dir)

    def test_find_max_compatible_group_size_with_max_cap(self):
        self.assertEqual(find_max_compatible_group_size(4096, min_group_size=16, max_group_size=256), 256)
        self.assertEqual(find_max_compatible_group_size(1152, min_group_size=16, max_group_size=256), 64)
        self.assertEqual(find_max_compatible_group_size(3360, min_group_size=16, max_group_size=256), 16)
        self.assertEqual(find_max_compatible_group_size(4096, min_group_size=256), 4096)


if __name__ == "__main__":
    unittest.main()
