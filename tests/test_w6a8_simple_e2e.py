import json
import os
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from convert_to_quant.formats.w6a8_conversion import convert_to_w6a8
from convert_to_quant.utils.tensor_utils import tensor_to_dict


def test_convert_to_w6a8_simple_e2e():
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory() as tmp_dir:
        in_file = os.path.join(tmp_dir, "model_in.safetensors")
        out_file = os.path.join(tmp_dir, "model_out.safetensors")

        tensors = {
            "model.layers.0.attn.qkv.weight": torch.randn(32, 256, dtype=torch.bfloat16) * 0.05,
            "model.layers.0.attn.qkv.bias": torch.randn(32, dtype=torch.bfloat16),
            "model.layers.0.adaln_proj.linear.weight": torch.randn(16, 320, dtype=torch.bfloat16) * 0.05,
            "model.layers.0.incompatible.weight": torch.randn(16, 48, dtype=torch.bfloat16),
            "model.layers.0.norm.weight": torch.randn(256, dtype=torch.bfloat16),
        }
        save_file(tensors, in_file)

        convert_to_w6a8(
            input_file=in_file,
            output_file=out_file,
            simple=True,
            convrot=True,
            group_size=16,
            convrot_group_size=256,
            dynamic_convrot=True,
            device="cpu",
        )

        out = load_file(out_file)

        # Packed weight [32, 3*256//4 = 192]
        assert "model.layers.0.attn.qkv.weight" in out
        packed_w = out["model.layers.0.attn.qkv.weight"]
        assert packed_w.dtype == torch.int8
        assert packed_w.shape == (32, 192)

        # W6A8 dual scales (weight_s_rel + weight_s_channel), no weight_scale
        assert "model.layers.0.attn.qkv.weight_s_rel" in out
        assert "model.layers.0.attn.qkv.weight_s_channel" in out
        assert "model.layers.0.attn.qkv.weight_scale" not in out
        s_rel = out["model.layers.0.attn.qkv.weight_s_rel"]
        s_channel = out["model.layers.0.attn.qkv.weight_s_channel"]
        assert s_rel.dtype == torch.float8_e4m3fn and s_rel.shape == (32, 16)
        assert s_channel.dtype == torch.float32 and s_channel.shape == (32,)

        # comfy_quant metadata matches ComfyUI w6a8_int8 contract
        assert "model.layers.0.attn.qkv.comfy_quant" in out
        meta_dict = tensor_to_dict(out["model.layers.0.attn.qkv.comfy_quant"])
        assert meta_dict["format"] == "w6a8_int8"
        assert meta_dict["group_size"] == 16
        assert meta_dict["convrot_groupsize"] == 256
        assert meta_dict["orig_dtype"] == "torch.bfloat16"

        # Header _quantization_metadata follows format_version 1.0 schema
        with safe_open(out_file, framework="pt") as f:
            header_meta = f.metadata()
            assert "_quantization_metadata" in header_meta
            quant_meta = json.loads(header_meta["_quantization_metadata"])
            assert quant_meta.get("format_version") == "1.0"
            layer_entry = quant_meta["layers"]["model.layers.0.attn.qkv"]
            assert layer_entry["format"] == "w6a8_int8"
            assert layer_entry["group_size"] == 16
            assert layer_entry["convrot_groupsize"] == 256
            assert layer_entry["orig_dtype"] == "torch.bfloat16"

        # Incompatible K=48 weight skipped unquantized
        assert out["model.layers.0.incompatible.weight"].dtype == torch.bfloat16
        assert "model.layers.0.incompatible.comfy_quant" not in out

        # K=320 (% 256 != 0, % 64 == 0) auto-falls back to INT8 rowwise + ConvRot-64
        adaln_meta = tensor_to_dict(out["model.layers.0.adaln_proj.linear.comfy_quant"])
        assert adaln_meta["format"] == "int8_tensorwise"
        assert adaln_meta["convrot"] is True
        assert adaln_meta["convrot_groupsize"] == 64
        assert out["model.layers.0.adaln_proj.linear.weight"].dtype == torch.int8
        assert out["model.layers.0.adaln_proj.linear.weight"].shape == (16, 320)

        # Norm weight (1D) preserved unquantized
        assert torch.equal(out["model.layers.0.norm.weight"], tensors["model.layers.0.norm.weight"])
