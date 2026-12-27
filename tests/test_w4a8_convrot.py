import json
import os
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from convert_to_quant.config.layer_config import load_layer_config
from convert_to_quant.converters.w4a8_converter import W4A8Converter
from convert_to_quant.formats.fp8_conversion import convert_to_fp8_scaled
from convert_to_quant.formats.w4a8_conversion import convert_to_w4a8
from convert_to_quant.utils.comfy_quant import create_comfy_quant_tensor, edit_comfy_quant
from convert_to_quant.utils.convrot import build_hadamard, default_w4a8_codebook, dequantize_w4a8_rotated, pack_int4_w4a8, quantize_w4a8_grouped, rotate_weight, unpack_int4_w4a8
from convert_to_quant.utils.tensor_utils import tensor_to_dict


def test_pack_unpack_int4_w4a8_roundtrip():
    torch.manual_seed(0)
    codes = torch.randint(0, 16, (32, 256), dtype=torch.uint8)

    packed = pack_int4_w4a8(codes)
    assert packed.dtype == torch.int8
    assert packed.shape == (32, 128)

    # Verify nibble layout: even columns in low nibble, odd columns in high nibble
    packed_u8 = packed.view(torch.uint8)
    assert torch.equal(packed_u8 & 0x0F, codes[:, 0::2])
    assert torch.equal((packed_u8 >> 4) & 0x0F, codes[:, 1::2])

    unpacked = unpack_int4_w4a8(packed, 256)
    assert unpacked.shape == (32, 256)
    assert torch.equal(unpacked.to(torch.uint8), codes)


def test_quantize_dequantize_w4a8_matches_comfy_kitchen_contract():
    torch.manual_seed(7)
    W = torch.randn(64, 256, dtype=torch.float32) * 0.05
    H = build_hadamard(256, device="cpu", dtype=torch.float32)
    W_rot = rotate_weight(W, H, 256)

    codes, s_rel, s_channel, codebook = quantize_w4a8_grouped(W_rot, group_size=16)

    assert codes.shape == (64, 256)
    assert codes.min().item() >= 0 and codes.max().item() <= 15
    assert s_rel.dtype == torch.float8_e4m3fn and s_rel.shape == (64, 16)
    assert s_channel.dtype == torch.float32 and s_channel.shape == (64, )
    assert codebook.dtype == torch.float32 and codebook.shape == (16, )

    # Gaussian rotated weights should stay on the default codebook (kurtosis gate)
    default_cb = default_w4a8_codebook().to(device=codebook.device, dtype=codebook.dtype)
    assert torch.allclose(codebook, default_cb, atol=1e-6)

    packed = pack_int4_w4a8(codes)
    assert packed.dtype == torch.int8 and packed.shape == (64, 128)

    dq = dequantize_w4a8_rotated(packed, s_rel, s_channel, codebook, group_size=16)
    assert dq.shape == (64, 256)

    # Exact ComfyKitchen dequantization contract: round/clamp(codebook[code] * s_rel) -> int8 * s_channel
    int8_grid = (codebook[codes.long()].view(64, 16, 16) *
                 s_rel.float().unsqueeze(-1)).view(64, 256).round().clamp(-127, 127).to(torch.int8)
    expected = int8_grid.float() * s_channel.float().view(-1, 1)
    assert torch.allclose(dq, expected, atol=1e-5)

    # Heavy-tailed distribution triggers fitted codebook via kurtosis gate
    u = torch.randn(64, 256, dtype=torch.float32)
    W_rot_heavy = u * (u.abs()**2.5)
    _, _, _, cb_heavy = quantize_w4a8_grouped(W_rot_heavy, group_size=16)
    assert cb_heavy.shape == (16, )
    assert not torch.allclose(cb_heavy, default_cb, atol=1e-4)


def test_w4a8_adaround_reduces_reconstruction_error_vs_rtn():
    torch.manual_seed(42)
    out_features, in_features = 64, 256
    W = torch.randn(out_features, in_features, dtype=torch.float32) * 0.5
    calib = torch.randn(64, in_features, dtype=torch.float32)

    rtn_conv = W4A8Converter(
        convrot=True,
        convrot_group_size=256,
        group_size=16,
        dynamic_convrot=False,
        no_learned_rounding=True,
        device="cpu",
    )
    _, _, _, _, dequant_rtn, _ = rtn_conv.convert(W.clone(), key="layer", calibration_data=calib.clone(), has_bias=False)

    ada_conv = W4A8Converter(
        convrot=True,
        convrot_group_size=256,
        group_size=16,
        dynamic_convrot=False,
        no_learned_rounding=False,
        optimizer="adamw",
        num_iter=20,
        lr=1.0,
        device="cpu",
    )
    packed_ada, s_rel_ada, s_ch_ada, cb_ada, dequant_ada, _ = ada_conv.convert(
        W.clone(), key="layer", calibration_data=calib.clone(), has_bias=False
    )

    err_rtn = torch.nn.functional.mse_loss(calib @ dequant_rtn.T, calib @ W.T).item()
    err_ada = torch.nn.functional.mse_loss(calib @ dequant_ada.T, calib @ W.T).item()

    assert err_ada <= err_rtn
    codes = unpack_int4_w4a8(packed_ada, in_features)
    assert codes.min().item() >= 0 and codes.max().item() <= 15
    assert packed_ada.shape == (out_features, in_features // 2)
    assert s_rel_ada.shape == (out_features, in_features // 16)
    assert s_ch_ada.shape == (out_features, )
    assert cb_ada.shape == (16, )


def test_w4a8_adaround_dualround_and_optimizers():
    torch.manual_seed(99)
    out_features, in_features = 64, 256
    W = torch.randn(out_features, in_features, dtype=torch.float32) * 0.1
    calib = torch.randn(32, in_features, dtype=torch.float32)

    for opt_name in ("adamw", "radam", "prodigy"):
        conv = W4A8Converter(
            convrot=True,
            convrot_group_size=256,
            group_size=16,
            dynamic_convrot=False,
            no_learned_rounding=False,
            optimizer=opt_name,
            num_iter=5,
            lr=0.5,
            device="cpu",
        )
        packed, s_rel, s_channel, codebook, dequant, _ = conv.convert(
            W.clone(), key=f"test_{opt_name}", calibration_data=calib.clone(), has_bias=False
        )
        assert packed.dtype == torch.int8 and packed.shape == (out_features, in_features // 2)
        assert s_rel.shape == (out_features, in_features // 16)
        assert s_channel.shape == (out_features, )
        assert codebook.shape == (16, )
        assert dequant.shape == (out_features, in_features)
        codes = unpack_int4_w4a8(packed, in_features)
        assert codes.min().item() >= 0 and codes.max().item() <= 15

    dual_conv = W4A8Converter(
        convrot=True,
        convrot_group_size=256,
        group_size=16,
        dynamic_convrot=False,
        no_learned_rounding=False,
        scale_optimization="dualround",
        optimizer="adamw",
        num_iter=5,
        device="cpu",
    )
    packed_d, s_rel_d, s_ch_d, cb_d, _, _ = dual_conv.convert(
        W.clone(), key="test_dualround", calibration_data=calib.clone(), has_bias=False
    )
    assert packed_d.shape == (out_features, in_features // 2)
    assert s_rel_d.shape == (out_features, in_features // 16)
    assert s_ch_d.shape == (out_features, )
    assert cb_d.shape == (16, )


def test_convert_to_w4a8_simple_e2e_and_int8_fallback():
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory() as tmp_dir:
        in_file = os.path.join(tmp_dir, "model_in.safetensors")
        out_file = os.path.join(tmp_dir, "model_out.safetensors")

        tensors = {
            "model.layers.0.attn.qkv.weight": torch.randn(32, 256, dtype=torch.bfloat16) * 0.05,
            "model.layers.0.attn.qkv.bias": torch.randn(32, dtype=torch.bfloat16),
            "model.layers.0.adaln_proj.linear.weight": torch.randn(16, 128, dtype=torch.bfloat16) * 0.05,
            "model.layers.0.excluded_proj.weight": torch.randn(16, 256, dtype=torch.float16) * 0.05,
            "model.layers.0.norm.weight": torch.randn(256, dtype=torch.bfloat16),
        }
        save_file(tensors, in_file)

        convert_to_w4a8(
            input_file=in_file,
            output_file=out_file,
            exclude_layers="excluded_proj",
            simple=True,
            convrot=True,
            group_size=16,
            convrot_group_size=256,
            dynamic_convrot=True,
            device="cpu",
        )

        out = load_file(out_file)

        # K=256 layer: W4A8 packed [32, 128], dual scales, codebook, comfy_quant
        packed_w = out["model.layers.0.attn.qkv.weight"]
        assert packed_w.dtype == torch.int8
        assert packed_w.shape == (32, 128)
        assert "model.layers.0.attn.qkv.weight_scale" not in out

        s_rel = out["model.layers.0.attn.qkv.weight_s_rel"]
        s_channel = out["model.layers.0.attn.qkv.weight_s_channel"]
        codebook = out["model.layers.0.attn.qkv.weight_codebook"]
        assert s_rel.dtype == torch.float8_e4m3fn and s_rel.shape == (32, 16)
        assert s_channel.dtype == torch.float32 and s_channel.shape == (32, )
        assert codebook.dtype == torch.float32 and codebook.shape == (16, )

        meta_dict = tensor_to_dict(out["model.layers.0.attn.qkv.comfy_quant"])
        assert meta_dict["format"] == "asym_w4a8_int8"
        assert meta_dict["group_size"] == 16
        assert meta_dict["convrot_groupsize"] == 256
        assert meta_dict["orig_dtype"] == "torch.bfloat16"

        with safe_open(out_file, framework="pt") as f:
            header_meta = json.loads(f.metadata()["_quantization_metadata"])
            assert header_meta.get("format_version") == "1.0"
            layer_entry = header_meta["layers"]["model.layers.0.attn.qkv"]
            assert layer_entry["format"] == "asym_w4a8_int8"
            assert layer_entry["group_size"] == 16
            assert layer_entry["convrot_groupsize"] == 256

        # K=128 (% 256 != 0, % 64 == 0): auto-falls back to INT8 ConvRot-64
        adaln_meta = tensor_to_dict(out["model.layers.0.adaln_proj.linear.comfy_quant"])
        assert adaln_meta["format"] == "int8_tensorwise"
        assert adaln_meta["convrot"] is True
        assert adaln_meta["convrot_groupsize"] == 64
        assert out["model.layers.0.adaln_proj.linear.weight"].dtype == torch.int8
        assert out["model.layers.0.adaln_proj.linear.weight"].shape == (16, 128)

        # Excluded FP16 layer preserves source float16 dtype unquantized
        assert out["model.layers.0.excluded_proj.weight"].dtype == torch.float16
        assert "model.layers.0.excluded_proj.comfy_quant" not in out


def test_layer_config_and_custom_type_w4a8_mixed_routing():
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory() as tmp_dir:
        in_file = os.path.join(tmp_dir, "in.safetensors")
        out_cfg_file = os.path.join(tmp_dir, "out_cfg.safetensors")
        out_custom_file = os.path.join(tmp_dir, "out_custom.safetensors")
        cfg_file = os.path.join(tmp_dir, "cfg.json")

        tensors = {
            "model.layer1.weight": torch.randn(16, 256, dtype=torch.float32) * 0.05,
            "model.layer2.weight": torch.randn(16, 64, dtype=torch.float32) * 0.05,
        }
        save_file(tensors, in_file)

        cfg = {
            "model.layer1": {
                "format": "asym_w4a8_int8",
                "group_size": 16,
                "convrot_group_size": 256,
                "simple": True,
            },
            "model.layer2": {
                "format": "float8_e4m3fn",
                "simple": True
            },
        }
        with open(cfg_file, "w") as f:
            json.dump(cfg, f)

        layer_config = load_layer_config(cfg_file)
        convert_to_fp8_scaled(
            in_file,
            out_cfg_file,
            comfy_quant=True,
            filter_flags={},
            calib_samples=10,
            seed=42,
            layer_config=layer_config,
            device="cpu",
            no_learned_rounding=True,
        )

        out_cfg = load_file(out_cfg_file)
        assert out_cfg["model.layer1.weight"].dtype == torch.int8
        assert out_cfg["model.layer1.weight"].shape == (16, 128)
        assert out_cfg["model.layer1.weight_s_rel"].dtype == torch.float8_e4m3fn
        assert out_cfg["model.layer1.weight_s_rel"].shape == (16, 16)
        assert out_cfg["model.layer1.weight_s_channel"].dtype == torch.float32
        assert out_cfg["model.layer1.weight_s_channel"].shape == (16, )
        assert out_cfg["model.layer1.weight_codebook"].dtype == torch.float32
        assert out_cfg["model.layer1.weight_codebook"].shape == (16, )
        meta1 = tensor_to_dict(out_cfg["model.layer1.comfy_quant"])
        assert meta1["format"] == "asym_w4a8_int8"
        assert meta1["group_size"] == 16
        assert meta1["convrot_groupsize"] == 256
        assert out_cfg["model.layer2.weight"].dtype == torch.float8_e4m3fn

        # Verify custom_type="w4a8" routing in convert_to_fp8_scaled
        convert_to_fp8_scaled(
            in_file,
            out_custom_file,
            comfy_quant=True,
            filter_flags={},
            calib_samples=10,
            seed=42,
            custom_layers="layer1",
            custom_type="w4a8",
            custom_simple=True,
            device="cpu",
            no_learned_rounding=True,
        )

        out_custom = load_file(out_custom_file)
        assert out_custom["model.layer1.weight"].dtype == torch.int8
        assert out_custom["model.layer1.weight"].shape == (16, 128)
        assert out_custom["model.layer1.weight_s_rel"].dtype == torch.float8_e4m3fn
        assert out_custom["model.layer1.weight_s_channel"].dtype == torch.float32
        assert out_custom["model.layer1.weight_codebook"].dtype == torch.float32
        assert out_custom["model.layer1.weight_codebook"].shape == (16, )
        assert tensor_to_dict(out_custom["model.layer1.comfy_quant"])["format"] == "asym_w4a8_int8"
        assert out_custom["model.layer2.weight"].dtype == torch.float8_e4m3fn


def test_edit_comfy_quant_preserves_w4a8_metadata():
    with tempfile.TemporaryDirectory() as tmp_dir:
        in_file = os.path.join(tmp_dir, "in.safetensors")
        out_file = os.path.join(tmp_dir, "out.safetensors")

        tensors = {
            "layer.weight":
            torch.zeros((16, 128), dtype=torch.int8),
            "layer.weight_s_rel":
            torch.ones((16, 16), dtype=torch.float8_e4m3fn),
            "layer.weight_s_channel":
            torch.ones((16, ), dtype=torch.float32),
            "layer.weight_codebook":
            torch.linspace(-1.0, 1.0, 16, dtype=torch.float32),
            "layer.comfy_quant":
            create_comfy_quant_tensor(
                "asym_w4a8_int8",
                block_size=16,
                convrot_groupsize=256,
                orig_dtype="torch.bfloat16",
            ),
        }
        save_file(tensors, in_file)

        edit_comfy_quant(
            in_file,
            out_file,
            add_keys_str="'full_precision_matrix_mult': true",
            save_quant_metadata=True,
        )

        out = load_file(out_file)
        cfg = tensor_to_dict(out["layer.comfy_quant"])
        assert cfg["format"] == "asym_w4a8_int8"
        assert cfg["group_size"] == 16
        assert cfg["convrot_groupsize"] == 256
        assert cfg["full_precision_matrix_mult"] is True

        with safe_open(out_file, framework="pt") as f:
            meta = json.loads(f.metadata()["_quantization_metadata"])
        assert meta["layers"]["layer"]["format"] == "asym_w4a8_int8"
        assert meta["layers"]["layer"]["group_size"] == 16
        assert meta["layers"]["layer"]["convrot_groupsize"] == 256
        assert meta["layers"]["layer"]["full_precision_matrix_mult"] is True
