import json
import os
import tempfile

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from convert_to_quant.config.layer_config import load_layer_config
from convert_to_quant.converters.base_converter import BaseLearnedConverter
from convert_to_quant.converters.w3a8_converter import W3A8Converter
from convert_to_quant.converters.w5a8_converter import W5A8Converter
from convert_to_quant.formats.fp8_conversion import convert_to_fp8_scaled
from convert_to_quant.formats.w3a8_conversion import convert_to_w3a8
from convert_to_quant.formats.w5a8_conversion import convert_to_w5a8
from convert_to_quant.utils.convrot import build_hadamard, default_w3a8_codebook, dequantize_w3a8_rotated, dequantize_w5a8_rotated, pack_int3_w3a8, pack_int5_w5a8, quantize_w3a8_grouped, quantize_w5a8_grouped, rotate_weight, unpack_int3_w3a8, unpack_int5_w5a8
from convert_to_quant.utils.tensor_utils import tensor_to_dict


def test_pack_unpack_int3_w3a8_and_int5_w5a8_roundtrip():
    torch.manual_seed(0)
    n, k = 32, 256

    # 3-bit bit-plane layout: [N, K//4] 2-bit low plane + [N, K//8] 1-bit high plane
    codes3 = torch.randint(0, 8, (n, k), dtype=torch.uint8)
    packed3 = pack_int3_w3a8(codes3)
    assert packed3.dtype == torch.int8
    assert packed3.shape == (n, 3 * k // 8)
    assert packed3.is_contiguous()

    p3_u8 = packed3.view(torch.uint8)
    low2 = p3_u8[:, :k // 4]
    hi1_3 = p3_u8[:, k // 4:]
    for j in range(4):
        assert torch.equal((low2 >> (2 * j)) & 0x03, codes3[:, j::4] & 0x03)
    for j in range(8):
        assert torch.equal((hi1_3 >> j) & 0x01, (codes3[:, j::8] >> 2) & 0x01)

    unpacked3 = unpack_int3_w3a8(packed3, k)
    assert unpacked3.shape == (n, k)
    assert torch.equal(unpacked3.to(torch.uint8), codes3)

    # 5-bit bit-plane layout: [N, K//2] 4-bit nibble plane + [N, K//8] 1-bit high plane
    codes5 = torch.randint(0, 32, (n, k), dtype=torch.uint8)
    packed5 = pack_int5_w5a8(codes5)
    assert packed5.dtype == torch.int8
    assert packed5.shape == (n, 5 * k // 8)
    assert packed5.is_contiguous()

    p5_u8 = packed5.view(torch.uint8)
    low4 = p5_u8[:, :k // 2]
    hi1_5 = p5_u8[:, k // 2:]
    assert torch.equal(low4 & 0x0F, codes5[:, 0::2] & 0x0F)
    assert torch.equal((low4 >> 4) & 0x0F, codes5[:, 1::2] & 0x0F)
    for j in range(8):
        assert torch.equal((hi1_5 >> j) & 0x01, (codes5[:, j::8] >> 4) & 0x01)

    unpacked5 = unpack_int5_w5a8(packed5, k)
    assert unpacked5.shape == (n, k)
    assert torch.equal(unpacked5.to(torch.uint8), codes5)

    # K % 64 != 0 must raise ValueError
    with pytest.raises(ValueError):
        pack_int3_w3a8(torch.zeros((4, 32), dtype=torch.uint8))
    with pytest.raises(ValueError):
        pack_int5_w5a8(torch.zeros((4, 32), dtype=torch.uint8))


def test_quantize_dequantize_w3a8_w5a8_contract_and_optional_comfy_kitchen_parity():
    torch.manual_seed(7)
    W = torch.randn(64, 256, dtype=torch.float32) * 0.05
    H = build_hadamard(256, device="cpu", dtype=torch.float32)
    W_rot = rotate_weight(W, H, 256)

    # W3A8: 8-entry codebook, codes 0..7
    codes3, s_rel3, s_channel3, codebook3 = quantize_w3a8_grouped(W_rot, group_size=16)
    assert codes3.shape == (64, 256)
    assert codes3.min().item() >= 0 and codes3.max().item() <= 7
    assert s_rel3.dtype == torch.float8_e4m3fn and s_rel3.shape == (64, 16)
    assert s_channel3.dtype == torch.float32 and s_channel3.shape == (64, )
    assert codebook3.dtype == torch.float32 and codebook3.shape == (8, )

    default_cb3 = default_w3a8_codebook().to(device=codebook3.device, dtype=codebook3.dtype)
    assert torch.allclose(codebook3, default_cb3, atol=1e-6)

    packed3 = pack_int3_w3a8(codes3)
    assert packed3.dtype == torch.int8 and packed3.shape == (64, 96)

    dq3 = dequantize_w3a8_rotated(packed3, s_rel3, s_channel3, codebook3, group_size=16)
    assert dq3.shape == (64, 256)
    int8_grid3 = (codebook3[codes3.long()].view(64, 16, 16) *
                  s_rel3.float().unsqueeze(-1)).view(64, 256).round().clamp(-127, 127).to(torch.int8)
    expected3 = int8_grid3.float() * s_channel3.float().view(-1, 1)
    assert torch.allclose(dq3, expected3, atol=1e-5)

    # Heavy-tailed distribution triggers fitted 8-entry codebook via kurtosis gate
    u = torch.randn(64, 256, dtype=torch.float32)
    W_rot_heavy = u * (u.abs()**2.5)
    _, _, _, cb3_heavy = quantize_w3a8_grouped(W_rot_heavy, group_size=16)
    assert cb3_heavy.shape == (8, )
    assert not torch.allclose(cb3_heavy, default_cb3, atol=1e-4)

    # W5A8: uniform codes [1, 31], signed value c - 16.0, no codebook
    codes5, s_rel5, s_channel5 = quantize_w5a8_grouped(W_rot, group_size=16)
    assert codes5.shape == (64, 256)
    assert codes5.min().item() >= 1 and codes5.max().item() <= 31
    assert s_rel5.dtype == torch.float8_e4m3fn and s_rel5.shape == (64, 16)
    assert s_channel5.dtype == torch.float32 and s_channel5.shape == (64, )

    packed5 = pack_int5_w5a8(codes5)
    assert packed5.dtype == torch.int8 and packed5.shape == (64, 160)

    dq5 = dequantize_w5a8_rotated(packed5, s_rel5, s_channel5, group_size=16)
    assert dq5.shape == (64, 256)
    int8_grid5 = ((codes5.float() - 16.0).view(64, 16, 16) *
                  s_rel5.float().unsqueeze(-1)).view(64, 256).round().clamp(-127, 127).to(torch.int8)
    expected5 = int8_grid5.float() * s_channel5.float().view(-1, 1)
    assert torch.allclose(dq5, expected5, atol=1e-5)

    # Optional exact parity check against comfy_kitchen.tensor.w4a8_packed when available
    try:
        from comfy_kitchen.tensor import w4a8_packed as ck_packed
    except ImportError:
        ck_packed = None

    if ck_packed is not None and hasattr(ck_packed, "_pack_codes") and hasattr(ck_packed, "_unpack_codes"):
        assert torch.equal(packed3, ck_packed._pack_codes(codes3.to(torch.int32), 3))
        assert torch.equal(unpack_int3_w3a8(packed3, 256).to(torch.int32), ck_packed._unpack_codes(packed3, 256, 3))
        assert torch.equal(packed5, ck_packed._pack_codes(codes5.to(torch.int32), 5))
        assert torch.equal(unpack_int5_w5a8(packed5, 256).to(torch.int32), ck_packed._unpack_codes(packed5, 256, 5))
        if hasattr(ck_packed, "default_w4a8_codebook"):
            assert torch.allclose(default_cb3, ck_packed.default_w4a8_codebook(8), atol=1e-6)


def test_w3a8_and_w5a8_adaround_reduces_reconstruction_error():
    torch.manual_seed(42)
    out_features, in_features = 64, 256
    W = torch.randn(out_features, in_features, dtype=torch.float32) * 0.5
    calib = torch.randn(64, in_features, dtype=torch.float32)

    # W3A8 RTN vs AdaRound and DualRound
    rtn3 = W3A8Converter(
        convrot=True,
        convrot_group_size=256,
        group_size=16,
        dynamic_convrot=False,
        no_learned_rounding=True,
        device="cpu",
    )
    _, _, _, _, dequant_rtn3, _ = rtn3.convert(W.clone(), key="layer3", calibration_data=calib.clone(), has_bias=False)
    err_rtn3 = torch.nn.functional.mse_loss(calib @ dequant_rtn3.T, calib @ W.T).item()

    for scale_opt in ("none", "dualround"):
        ada3 = W3A8Converter(
            convrot=True,
            convrot_group_size=256,
            group_size=16,
            dynamic_convrot=False,
            no_learned_rounding=False,
            scale_optimization=scale_opt,
            optimizer="adamw",
            num_iter=20,
            lr=1.0,
            device="cpu",
        )
        packed3, s_rel3, s_ch3, cb3, dequant_ada3, _ = ada3.convert(
            W.clone(), key=f"layer3_{scale_opt}", calibration_data=calib.clone(), has_bias=False
        )
        err_ada3 = torch.nn.functional.mse_loss(calib @ dequant_ada3.T, calib @ W.T).item()
        assert err_ada3 <= err_rtn3
        codes3 = unpack_int3_w3a8(packed3, in_features)
        assert codes3.min().item() >= 0 and codes3.max().item() <= 7
        assert packed3.shape == (out_features, 3 * in_features // 8)
        assert s_rel3.shape == (out_features, in_features // 16)
        assert s_ch3.shape == (out_features, )
        assert cb3.shape == (8, )

    # W5A8 RTN vs AdaRound and DualRound
    rtn5 = W5A8Converter(
        convrot=True,
        convrot_group_size=256,
        group_size=16,
        dynamic_convrot=False,
        no_learned_rounding=True,
        device="cpu",
    )
    _, _, _, dequant_rtn5, _ = rtn5.convert(W.clone(), key="layer5", calibration_data=calib.clone(), has_bias=False)
    err_rtn5 = torch.nn.functional.mse_loss(calib @ dequant_rtn5.T, calib @ W.T).item()

    for scale_opt in ("none", "dualround"):
        ada5 = W5A8Converter(
            convrot=True,
            convrot_group_size=256,
            group_size=16,
            dynamic_convrot=False,
            no_learned_rounding=False,
            scale_optimization=scale_opt,
            optimizer="adamw",
            num_iter=20,
            lr=1.0,
            device="cpu",
        )
        packed5, s_rel5, s_ch5, dequant_ada5, _ = ada5.convert(
            W.clone(), key=f"layer5_{scale_opt}", calibration_data=calib.clone(), has_bias=False
        )
        err_ada5 = torch.nn.functional.mse_loss(calib @ dequant_ada5.T, calib @ W.T).item()
        assert err_ada5 <= err_rtn5
        codes5 = unpack_int5_w5a8(packed5, in_features)
        assert codes5.min().item() >= 1 and codes5.max().item() <= 31
        assert packed5.shape == (out_features, 5 * in_features // 8)
        assert s_rel5.shape == (out_features, in_features // 16)
        assert s_ch5.shape == (out_features, )


def test_convert_to_w3a8_and_w5a8_simple_e2e_and_int8_fallback():
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory() as tmp_dir:
        in_file = os.path.join(tmp_dir, "model_in.safetensors")
        out_w3_file = os.path.join(tmp_dir, "model_w3a8.safetensors")
        out_w5_file = os.path.join(tmp_dir, "model_w5a8.safetensors")

        tensors = {
            "model.layers.0.attn.qkv.weight": torch.randn(32, 256, dtype=torch.bfloat16) * 0.05,
            "model.layers.0.attn.qkv.bias": torch.randn(32, dtype=torch.bfloat16),
            "model.layers.0.adaln_proj.linear.weight": torch.randn(16, 192, dtype=torch.bfloat16) * 0.05,
            "model.layers.0.excluded_proj.weight": torch.randn(16, 256, dtype=torch.float16) * 0.05,
            "model.layers.0.norm.weight": torch.randn(256, dtype=torch.bfloat16),
        }
        save_file(tensors, in_file)

        convert_to_w3a8(
            input_file=in_file,
            output_file=out_w3_file,
            exclude_layers="excluded_proj",
            simple=True,
            convrot=True,
            group_size=16,
            convrot_group_size=256,
            dynamic_convrot=False,
            device="cpu",
        )

        out_w3 = load_file(out_w3_file)
        assert out_w3["model.layers.0.attn.qkv.weight"].dtype == torch.int8
        assert out_w3["model.layers.0.attn.qkv.weight"].shape == (32, 96)
        assert "model.layers.0.attn.qkv.weight_scale" not in out_w3
        assert out_w3["model.layers.0.attn.qkv.weight_s_rel"].dtype == torch.float8_e4m3fn
        assert out_w3["model.layers.0.attn.qkv.weight_s_rel"].shape == (32, 16)
        assert out_w3["model.layers.0.attn.qkv.weight_s_channel"].dtype == torch.float32
        assert out_w3["model.layers.0.attn.qkv.weight_s_channel"].shape == (32, )
        assert out_w3["model.layers.0.attn.qkv.weight_codebook"].dtype == torch.float32
        assert out_w3["model.layers.0.attn.qkv.weight_codebook"].shape == (8, )

        meta_w3 = tensor_to_dict(out_w3["model.layers.0.attn.qkv.comfy_quant"])
        assert meta_w3["format"] == "w3a8_int8"
        assert meta_w3["group_size"] == 16
        assert meta_w3["convrot_groupsize"] == 256
        assert meta_w3["orig_dtype"] == "torch.bfloat16"

        with safe_open(out_w3_file, framework="pt") as f:
            header_w3 = json.loads(f.metadata()["_quantization_metadata"])
            assert header_w3.get("format_version") == "1.0"
            entry_w3 = header_w3["layers"]["model.layers.0.attn.qkv"]
            assert entry_w3["format"] == "w3a8_int8"
            assert entry_w3["group_size"] == 16
            assert entry_w3["convrot_groupsize"] == 256

        # K=192 (% 256 != 0, % 64 == 0): auto-falls back to INT8 ConvRot-64
        fb_w3_meta = tensor_to_dict(out_w3["model.layers.0.adaln_proj.linear.comfy_quant"])
        assert fb_w3_meta["format"] == "int8_tensorwise"
        assert fb_w3_meta["convrot"] is True
        assert fb_w3_meta["convrot_groupsize"] == 64
        assert out_w3["model.layers.0.adaln_proj.linear.weight"].dtype == torch.int8
        assert out_w3["model.layers.0.adaln_proj.linear.weight"].shape == (16, 192)
        assert out_w3["model.layers.0.excluded_proj.weight"].dtype == torch.float16
        assert "model.layers.0.excluded_proj.comfy_quant" not in out_w3

        convert_to_w5a8(
            input_file=in_file,
            output_file=out_w5_file,
            exclude_layers="excluded_proj",
            simple=True,
            convrot=True,
            group_size=16,
            convrot_group_size=256,
            dynamic_convrot=False,
            device="cpu",
        )

        out_w5 = load_file(out_w5_file)
        assert out_w5["model.layers.0.attn.qkv.weight"].dtype == torch.int8
        assert out_w5["model.layers.0.attn.qkv.weight"].shape == (32, 160)
        assert "model.layers.0.attn.qkv.weight_scale" not in out_w5
        assert "model.layers.0.attn.qkv.weight_codebook" not in out_w5
        assert out_w5["model.layers.0.attn.qkv.weight_s_rel"].dtype == torch.float8_e4m3fn
        assert out_w5["model.layers.0.attn.qkv.weight_s_rel"].shape == (32, 16)
        assert out_w5["model.layers.0.attn.qkv.weight_s_channel"].dtype == torch.float32
        assert out_w5["model.layers.0.attn.qkv.weight_s_channel"].shape == (32, )

        meta_w5 = tensor_to_dict(out_w5["model.layers.0.attn.qkv.comfy_quant"])
        assert meta_w5["format"] == "w5a8_int8"
        assert meta_w5["group_size"] == 16
        assert meta_w5["convrot_groupsize"] == 256
        assert meta_w5["orig_dtype"] == "torch.bfloat16"

        with safe_open(out_w5_file, framework="pt") as f:
            header_w5 = json.loads(f.metadata()["_quantization_metadata"])
            assert header_w5.get("format_version") == "1.0"
            entry_w5 = header_w5["layers"]["model.layers.0.attn.qkv"]
            assert entry_w5["format"] == "w5a8_int8"
            assert entry_w5["group_size"] == 16
            assert entry_w5["convrot_groupsize"] == 256

        fb_w5_meta = tensor_to_dict(out_w5["model.layers.0.adaln_proj.linear.comfy_quant"])
        assert fb_w5_meta["format"] == "int8_tensorwise"
        assert fb_w5_meta["convrot"] is True
        assert fb_w5_meta["convrot_groupsize"] == 64
        assert out_w5["model.layers.0.adaln_proj.linear.weight"].dtype == torch.int8
        assert out_w5["model.layers.0.adaln_proj.linear.weight"].shape == (16, 192)
        assert out_w5["model.layers.0.excluded_proj.weight"].dtype == torch.float16
        assert "model.layers.0.excluded_proj.comfy_quant" not in out_w5


def test_mixed_layer_config_w3a8_w5a8_routing():
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory() as tmp_dir:
        in_file = os.path.join(tmp_dir, "in.safetensors")
        out_cfg_file = os.path.join(tmp_dir, "out_cfg.safetensors")
        cfg_file = os.path.join(tmp_dir, "cfg.json")

        tensors = {
            "model.layer_w3.weight": torch.randn(16, 256, dtype=torch.float32) * 0.05,
            "model.layer_w5.weight": torch.randn(16, 256, dtype=torch.float32) * 0.05,
            "model.layer_w4.weight": torch.randn(16, 256, dtype=torch.float32) * 0.05,
            "model.layer_w6.weight": torch.randn(16, 256, dtype=torch.float32) * 0.05,
            "model.layer_i8.weight": torch.randn(16, 64, dtype=torch.float32) * 0.05,
        }
        save_file(tensors, in_file)

        cfg = {
            "model.layer_w3": {
                "format": "w3a8_int8",
                "group_size": 16,
                "convrot": True,
                "convrot_group_size": 256,
                "simple": True,
            },
            "model.layer_w5": {
                "format": "w5a8_int8",
                "group_size": 16,
                "convrot": True,
                "convrot_group_size": 256,
                "simple": True,
            },
            "model.layer_w4": {
                "format": "asym_w4a8_int8",
                "group_size": 16,
                "convrot": True,
                "convrot_group_size": 256,
                "simple": True,
            },
            "model.layer_w6": {
                "format": "w6a8_int8",
                "group_size": 32,
                "convrot": True,
                "convrot_group_size": 256,
                "simple": True,
            },
            "model.layer_i8": {
                "format": "int8_tensorwise",
                "scaling_mode": "row",
                "convrot": True,
                "convrot_group_size": 64,
                "simple": True,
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

        out = load_file(out_cfg_file)

        assert out["model.layer_w3.weight"].dtype == torch.int8
        assert out["model.layer_w3.weight"].shape == (16, 96)
        assert out["model.layer_w3.weight_s_rel"].dtype == torch.float8_e4m3fn
        assert out["model.layer_w3.weight_s_rel"].shape == (16, 16)
        assert out["model.layer_w3.weight_s_channel"].dtype == torch.float32
        assert out["model.layer_w3.weight_codebook"].dtype == torch.float32
        assert out["model.layer_w3.weight_codebook"].shape == (8, )
        assert tensor_to_dict(out["model.layer_w3.comfy_quant"])["format"] == "w3a8_int8"

        assert out["model.layer_w5.weight"].dtype == torch.int8
        assert out["model.layer_w5.weight"].shape == (16, 160)
        assert out["model.layer_w5.weight_s_rel"].dtype == torch.float8_e4m3fn
        assert out["model.layer_w5.weight_s_rel"].shape == (16, 16)
        assert out["model.layer_w5.weight_s_channel"].dtype == torch.float32
        assert "model.layer_w5.weight_codebook" not in out
        assert tensor_to_dict(out["model.layer_w5.comfy_quant"])["format"] == "w5a8_int8"

        assert out["model.layer_w4.weight"].dtype == torch.int8
        assert out["model.layer_w4.weight"].shape == (16, 128)
        assert out["model.layer_w4.weight_codebook"].shape == (16, )
        assert tensor_to_dict(out["model.layer_w4.comfy_quant"])["format"] == "asym_w4a8_int8"

        assert out["model.layer_w6.weight"].dtype == torch.int8
        assert out["model.layer_w6.weight"].shape == (16, 192)
        assert "model.layer_w6.weight_codebook" not in out
        assert tensor_to_dict(out["model.layer_w6.comfy_quant"])["format"] == "w6a8_int8"

        assert out["model.layer_i8.weight"].dtype == torch.int8
        assert out["model.layer_i8.weight"].shape == (16, 64)
        i8_meta = tensor_to_dict(out["model.layer_i8.comfy_quant"])
        assert i8_meta["format"] == "int8_tensorwise"
        assert i8_meta["convrot_groupsize"] == 64


@pytest.mark.parametrize(
    "optimizer,lr",
    [
        ("original", 0.05),
        ("adamw", 0.05),
        ("radam", 0.05),
        ("prodigy", 1.0),
    ],
)
def test_w3a8_and_w5a8_all_optimizers_never_worse_than_rtn(optimizer, lr):
    torch.manual_seed(123)
    m, k = 32, 256
    W = torch.randn(m, k, dtype=torch.float32) * 0.5
    calib = torch.randn(16, k, dtype=torch.float32)
    ref_out = calib @ W.T

    rtn3 = W3A8Converter(
        convrot=True,
        convrot_group_size=256,
        group_size=16,
        dynamic_convrot=False,
        no_learned_rounding=True,
        device="cpu",
    )
    _, _, _, _, dequant_rtn3, _ = rtn3.convert(W.clone(), key="opt_w3_rtn", calibration_data=calib.clone(), has_bias=False)
    err_rtn3 = torch.nn.functional.mse_loss(calib @ dequant_rtn3.T, ref_out).item()

    conv3 = W3A8Converter(
        convrot=True,
        convrot_group_size=256,
        group_size=16,
        dynamic_convrot=False,
        no_learned_rounding=False,
        scale_optimization="fixed",
        optimizer=optimizer,
        num_iter=60,
        lr=lr,
        device="cpu",
    )
    packed3, s_rel3, s_ch3, cb3, dequant3, _ = conv3.convert(
        W.clone(), key=f"opt_w3_{optimizer}", calibration_data=calib.clone(), has_bias=False
    )
    assert packed3.dtype == torch.int8
    assert packed3.shape == (m, 3 * k // 8)
    assert torch.isfinite(s_rel3.float()).all()
    assert torch.isfinite(s_ch3).all()
    assert torch.isfinite(cb3).all()
    assert torch.isfinite(dequant3).all()
    codes3 = unpack_int3_w3a8(packed3, k)
    assert codes3.min().item() >= 0 and codes3.max().item() <= 7
    err_opt3 = torch.nn.functional.mse_loss(calib @ dequant3.T, ref_out).item()
    assert err_opt3 <= err_rtn3
    assert err_opt3 < err_rtn3

    rtn5 = W5A8Converter(
        convrot=True,
        convrot_group_size=256,
        group_size=16,
        dynamic_convrot=False,
        no_learned_rounding=True,
        device="cpu",
    )
    _, _, _, dequant_rtn5, _ = rtn5.convert(W.clone(), key="opt_w5_rtn", calibration_data=calib.clone(), has_bias=False)
    err_rtn5 = torch.nn.functional.mse_loss(calib @ dequant_rtn5.T, ref_out).item()

    conv5 = W5A8Converter(
        convrot=True,
        convrot_group_size=256,
        group_size=16,
        dynamic_convrot=False,
        no_learned_rounding=False,
        scale_optimization="fixed",
        optimizer=optimizer,
        num_iter=60,
        lr=lr,
        device="cpu",
    )
    packed5, s_rel5, s_ch5, dequant5, _ = conv5.convert(
        W.clone(), key=f"opt_w5_{optimizer}", calibration_data=calib.clone(), has_bias=False
    )
    assert packed5.dtype == torch.int8
    assert packed5.shape == (m, 5 * k // 8)
    assert torch.isfinite(s_rel5.float()).all()
    assert torch.isfinite(s_ch5).all()
    assert torch.isfinite(dequant5).all()
    codes5 = unpack_int5_w5a8(packed5, k)
    assert codes5.min().item() >= 1 and codes5.max().item() <= 31
    err_opt5 = torch.nn.functional.mse_loss(calib @ dequant5.T, ref_out).item()
    assert err_opt5 <= err_rtn5
    assert err_opt5 < err_rtn5


def test_w3a8_and_w5a8_all_lr_schedules_and_prodigy_warmup():
    # Direct unit verification of BaseLearnedConverter._step_lr_schedule
    conv_exp = W3A8Converter(
        lr=0.1,
        lr_schedule="exponential",
        lr_gamma=0.9,
        lr_min=1e-8,
        device="cpu",
    )
    assert isinstance(conv_exp, BaseLearnedConverter)
    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([param], lr=0.1)
    lr_exp, worse_exp, plat_exp, cd_exp = conv_exp._step_lr_schedule(
        schedule_name="exponential",
        curr_lr=0.1,
        improved=False,
        prev_worse_counter=0,
        worse_loss_counter=0,
        plateau_counter=0,
        cooldown_counter=0,
        iteration=0,
        tensor_shape=(32, 256),
        effective_patience=1,
        effective_factor=0.5,
        effective_cooldown=0,
        prodigy_warmup=False,
        optimizer=opt,
    )
    assert lr_exp == pytest.approx(0.09)
    assert opt.param_groups[0]["lr"] == pytest.approx(0.09)
    assert worse_exp == 1 and plat_exp == 1 and cd_exp == 0

    # Plateau: >= patience triggers decay, cooldown holds LR and resets plateau_counter
    conv_plat = W3A8Converter(
        lr=0.1,
        lr_schedule="plateau",
        lr_patience=2,
        lr_factor=0.5,
        lr_cooldown=2,
        lr_min=1e-8,
        device="cpu",
    )
    lr_p1, worse_p1, plat_p1, cd_p1 = conv_plat._step_lr_schedule(
        schedule_name="plateau",
        curr_lr=0.1,
        improved=False,
        prev_worse_counter=0,
        worse_loss_counter=0,
        plateau_counter=0,
        cooldown_counter=0,
        iteration=0,
        tensor_shape=(32, 256),
        effective_patience=2,
        effective_factor=0.5,
        effective_cooldown=2,
        prodigy_warmup=False,
    )
    assert lr_p1 == pytest.approx(0.1)
    assert plat_p1 == 1 and cd_p1 == 0

    lr_p2, worse_p2, plat_p2, cd_p2 = conv_plat._step_lr_schedule(
        schedule_name="plateau",
        curr_lr=lr_p1,
        improved=False,
        prev_worse_counter=worse_p1,
        worse_loss_counter=worse_p1,
        plateau_counter=plat_p1,
        cooldown_counter=cd_p1,
        iteration=1,
        tensor_shape=(32, 256),
        effective_patience=2,
        effective_factor=0.5,
        effective_cooldown=2,
        prodigy_warmup=False,
    )
    assert lr_p2 == pytest.approx(0.05)
    assert plat_p2 == 0 and cd_p2 == 2

    lr_p3, _, plat_p3, cd_p3 = conv_plat._step_lr_schedule(
        schedule_name="plateau",
        curr_lr=lr_p2,
        improved=False,
        prev_worse_counter=worse_p2,
        worse_loss_counter=worse_p2,
        plateau_counter=5,
        cooldown_counter=cd_p2,
        iteration=2,
        tensor_shape=(32, 256),
        effective_patience=2,
        effective_factor=0.5,
        effective_cooldown=2,
        prodigy_warmup=False,
    )
    assert lr_p3 == pytest.approx(0.05)
    assert plat_p3 == 0 and cd_p3 == 1

    # Adaptive: boost on improve, decay on stall, and no-reset post-call reset
    conv_adap = W3A8Converter(
        lr=0.1,
        lr_schedule="adaptive",
        lr_adaptive_mode="simple-reset",
        lr_cooldown=1,
        lr_min=1e-8,
        early_stop_lr=1e-8,
        early_stop_stall=100,
        device="cpu",
    )
    lr_boost, worse_boost, plat_boost, _ = conv_adap._step_lr_schedule(
        schedule_name="adaptive",
        curr_lr=0.1,
        improved=True,
        prev_worse_counter=50,
        worse_loss_counter=50,
        plateau_counter=5,
        cooldown_counter=0,
        iteration=50,
        tensor_shape=(32, 256),
        effective_patience=1,
        effective_factor=0.95,
        effective_cooldown=1,
        prodigy_warmup=False,
    )
    assert lr_boost > 0.1
    assert worse_boost == 0 and plat_boost == 0

    lr_decay, worse_decay, plat_decay, _ = conv_adap._step_lr_schedule(
        schedule_name="adaptive",
        curr_lr=0.1,
        improved=False,
        prev_worse_counter=49,
        worse_loss_counter=49,
        plateau_counter=49,
        cooldown_counter=0,
        iteration=50,
        tensor_shape=(32, 256),
        effective_patience=1,
        effective_factor=0.95,
        effective_cooldown=1,
        prodigy_warmup=False,
    )
    assert lr_decay < 0.1
    assert worse_decay == 50 and plat_decay == 50

    conv_noreset = W3A8Converter(
        lr=0.1,
        lr_schedule="adaptive",
        lr_adaptive_mode="no-reset",
        lr_cooldown=1,
        lr_min=1e-8,
        early_stop_lr=1e-8,
        early_stop_stall=100,
        device="cpu",
    )
    lr_nr, worse_nr, plat_nr, _ = conv_noreset._step_lr_schedule(
        schedule_name="adaptive",
        curr_lr=0.1,
        improved=True,
        prev_worse_counter=50,
        worse_loss_counter=50,
        plateau_counter=5,
        cooldown_counter=0,
        iteration=50,
        tensor_shape=(32, 256),
        effective_patience=1,
        effective_factor=0.95,
        effective_cooldown=1,
        prodigy_warmup=False,
    )
    assert lr_nr > 0.1
    assert worse_nr == 0 and plat_nr == 0

    # Prodigy warmup holds LR constant and resets stall/plateau counters
    lr_warm, worse_warm, plat_warm, cd_warm = conv_plat._step_lr_schedule(
        schedule_name="plateau",
        curr_lr=1.0,
        improved=False,
        prev_worse_counter=10,
        worse_loss_counter=10,
        plateau_counter=10,
        cooldown_counter=3,
        iteration=10,
        tensor_shape=(32, 256),
        effective_patience=1,
        effective_factor=0.5,
        effective_cooldown=2,
        prodigy_warmup=True,
    )
    assert lr_warm == pytest.approx(1.0)
    assert worse_warm == 0 and plat_warm == 0 and cd_warm == 3

    # End-to-end W3A8 and W5A8 across all 3 CLI LR schedules + adaptive no-reset
    torch.manual_seed(77)
    m, k = 32, 256
    W = torch.randn(m, k, dtype=torch.float32) * 0.5
    calib = torch.randn(16, k, dtype=torch.float32)
    ref_out = calib @ W.T

    rtn3 = W3A8Converter(
        convrot=True,
        convrot_group_size=256,
        group_size=16,
        dynamic_convrot=False,
        no_learned_rounding=True,
        device="cpu",
    )
    _, _, _, _, dequant_rtn3, _ = rtn3.convert(W.clone(), key="sched_w3_rtn", calibration_data=calib.clone(), has_bias=False)
    err_rtn3 = torch.nn.functional.mse_loss(calib @ dequant_rtn3.T, ref_out).item()

    rtn5 = W5A8Converter(
        convrot=True,
        convrot_group_size=256,
        group_size=16,
        dynamic_convrot=False,
        no_learned_rounding=True,
        device="cpu",
    )
    _, _, _, dequant_rtn5, _ = rtn5.convert(W.clone(), key="sched_w5_rtn", calibration_data=calib.clone(), has_bias=False)
    err_rtn5 = torch.nn.functional.mse_loss(calib @ dequant_rtn5.T, ref_out).item()

    for sched_name in ("plateau", "exponential", "adaptive"):
        conv3 = W3A8Converter(
            convrot=True,
            convrot_group_size=256,
            group_size=16,
            dynamic_convrot=False,
            no_learned_rounding=False,
            optimizer="adamw",
            lr=0.05,
            num_iter=30,
            lr_schedule=sched_name,
            lr_adaptive_mode="no-reset",
            device="cpu",
        )
        packed3, s_rel3, s_ch3, cb3, dequant3, _ = conv3.convert(
            W.clone(), key=f"sched_w3_{sched_name}", calibration_data=calib.clone(), has_bias=False
        )
        assert packed3.shape == (m, 3 * k // 8)
        assert torch.isfinite(dequant3).all()
        assert torch.isfinite(s_rel3.float()).all() and torch.isfinite(s_ch3).all() and torch.isfinite(cb3).all()
        err3 = torch.nn.functional.mse_loss(calib @ dequant3.T, ref_out).item()
        assert err3 <= err_rtn3

        conv5 = W5A8Converter(
            convrot=True,
            convrot_group_size=256,
            group_size=16,
            dynamic_convrot=False,
            no_learned_rounding=False,
            optimizer="adamw",
            lr=0.05,
            num_iter=30,
            lr_schedule=sched_name,
            lr_adaptive_mode="no-reset",
            device="cpu",
        )
        packed5, s_rel5, s_ch5, dequant5, _ = conv5.convert(
            W.clone(), key=f"sched_w5_{sched_name}", calibration_data=calib.clone(), has_bias=False
        )
        assert packed5.shape == (m, 5 * k // 8)
        assert torch.isfinite(dequant5).all()
        assert torch.isfinite(s_rel5.float()).all() and torch.isfinite(s_ch5).all()
        err5 = torch.nn.functional.mse_loss(calib @ dequant5.T, ref_out).item()
        assert err5 <= err_rtn5


@pytest.mark.parametrize("scale_optimization", ["fixed", "dualround", "iterative", "joint"])
def test_w3a8_and_w5a8_all_scale_optimization_modes(scale_optimization):
    torch.manual_seed(99)
    m, k = 32, 256
    W = torch.randn(m, k, dtype=torch.float32) * 0.5
    calib = torch.randn(16, k, dtype=torch.float32)
    ref_out = calib @ W.T
    rounds = 2 if scale_optimization == "iterative" else 1

    rtn3 = W3A8Converter(
        convrot=True,
        convrot_group_size=256,
        group_size=16,
        dynamic_convrot=False,
        no_learned_rounding=True,
        device="cpu",
    )
    _, _, _, _, dequant_rtn3, _ = rtn3.convert(W.clone(), key="sopt_w3_rtn", calibration_data=calib.clone(), has_bias=False)
    err_rtn3 = torch.nn.functional.mse_loss(calib @ dequant_rtn3.T, ref_out).item()

    conv3 = W3A8Converter(
        convrot=True,
        convrot_group_size=256,
        group_size=16,
        dynamic_convrot=False,
        no_learned_rounding=False,
        scale_optimization=scale_optimization,
        scale_refinement_rounds=rounds,
        optimizer="adamw",
        lr=0.05,
        num_iter=30,
        device="cpu",
    )
    packed3, s_rel3, s_ch3, cb3, dequant3, _ = conv3.convert(
        W.clone(), key=f"sopt_w3_{scale_optimization}", calibration_data=calib.clone(), has_bias=False
    )
    assert packed3.dtype == torch.int8 and packed3.shape == (m, 3 * k // 8)
    assert s_rel3.dtype == torch.float8_e4m3fn and s_rel3.shape == (m, k // 16)
    assert s_ch3.dtype == torch.float32 and s_ch3.shape == (m, )
    assert cb3.dtype == torch.float32 and cb3.shape == (8, )
    assert torch.isfinite(s_rel3.float()).all() and torch.isfinite(s_ch3).all()
    assert torch.isfinite(cb3).all() and torch.isfinite(dequant3).all()
    codes3 = unpack_int3_w3a8(packed3, k)
    assert codes3.min().item() >= 0 and codes3.max().item() <= 7
    err3 = torch.nn.functional.mse_loss(calib @ dequant3.T, ref_out).item()
    assert err3 <= err_rtn3

    rtn5 = W5A8Converter(
        convrot=True,
        convrot_group_size=256,
        group_size=16,
        dynamic_convrot=False,
        no_learned_rounding=True,
        device="cpu",
    )
    _, _, _, dequant_rtn5, _ = rtn5.convert(W.clone(), key="sopt_w5_rtn", calibration_data=calib.clone(), has_bias=False)
    err_rtn5 = torch.nn.functional.mse_loss(calib @ dequant_rtn5.T, ref_out).item()

    conv5 = W5A8Converter(
        convrot=True,
        convrot_group_size=256,
        group_size=16,
        dynamic_convrot=False,
        no_learned_rounding=False,
        scale_optimization=scale_optimization,
        scale_refinement_rounds=rounds,
        optimizer="adamw",
        lr=0.05,
        num_iter=30,
        device="cpu",
    )
    packed5, s_rel5, s_ch5, dequant5, _ = conv5.convert(
        W.clone(), key=f"sopt_w5_{scale_optimization}", calibration_data=calib.clone(), has_bias=False
    )
    assert packed5.dtype == torch.int8 and packed5.shape == (m, 5 * k // 8)
    assert s_rel5.dtype == torch.float8_e4m3fn and s_rel5.shape == (m, k // 16)
    assert s_ch5.dtype == torch.float32 and s_ch5.shape == (m, )
    assert torch.isfinite(s_rel5.float()).all() and torch.isfinite(s_ch5).all()
    assert torch.isfinite(dequant5).all()
    codes5 = unpack_int5_w5a8(packed5, k)
    assert codes5.min().item() >= 1 and codes5.max().item() <= 31
    err5 = torch.nn.functional.mse_loss(calib @ dequant5.T, ref_out).item()
    assert err5 <= err_rtn5


def test_w3a8_and_w5a8_degenerate_duplicate_int8_levels_and_invalid_options():
    # Two 256-wide ConvRot blocks per row: block 0 has O(1) weights setting s_channel,
    # while block 1 has tiny weights so FP8 s_rel collapses adjacent levels to val_hi == val_lo.
    torch.manual_seed(2026)
    m, k = 32, 512
    W_deg = torch.empty((m, k), dtype=torch.float32)
    W_deg[:, :256] = torch.randn(m, 256, dtype=torch.float32) * 1.0
    W_deg[:16, 256:] = torch.randn(16, 256, dtype=torch.float32) * 1e-3
    W_deg[16:, 256:] = torch.randn(16, 256, dtype=torch.float32) * 1e-2
    calib_deg = torch.randn(16, k, dtype=torch.float32)

    conv3 = W3A8Converter(
        convrot=True,
        convrot_group_size=256,
        group_size=16,
        dynamic_convrot=False,
        no_learned_rounding=False,
        scale_optimization="dualround",
        optimizer="adamw",
        lr=0.05,
        num_iter=30,
        device="cpu",
    )
    packed3, s_rel3, s_ch3, cb3, dequant3, _ = conv3.convert(
        W_deg.clone(), key="deg_w3", calibration_data=calib_deg.clone(), has_bias=False
    )
    assert packed3.dtype == torch.int8 and packed3.shape == (m, 3 * k // 8)
    assert torch.isfinite(s_rel3.float()).all()
    assert torch.isfinite(s_ch3).all()
    assert torch.isfinite(cb3).all()
    assert torch.isfinite(dequant3).all()

    conv5 = W5A8Converter(
        convrot=True,
        convrot_group_size=256,
        group_size=16,
        dynamic_convrot=False,
        no_learned_rounding=False,
        scale_optimization="dualround",
        optimizer="adamw",
        lr=0.05,
        num_iter=30,
        device="cpu",
    )
    packed5, s_rel5, s_ch5, dequant5, _ = conv5.convert(
        W_deg.clone(), key="deg_w5", calibration_data=calib_deg.clone(), has_bias=False
    )
    assert packed5.dtype == torch.int8 and packed5.shape == (m, 5 * k // 8)
    assert torch.isfinite(s_rel5.float()).all()
    assert torch.isfinite(s_ch5).all()
    assert torch.isfinite(dequant5).all()

    # Invalid scale_optimization, optimizer, and lr_schedule must raise ValueError
    W_small = torch.randn(16, 256, dtype=torch.float32) * 0.1
    calib_small = torch.randn(8, 256, dtype=torch.float32)
    for converter_cls in (W3A8Converter, W5A8Converter):
        with pytest.raises(ValueError):
            bad_sopt = converter_cls(no_learned_rounding=False, scale_optimization="bogus", device="cpu")
            bad_sopt.convert(W_small.clone(), calibration_data=calib_small.clone(), has_bias=False)

        with pytest.raises(ValueError):
            bad_opt = converter_cls(no_learned_rounding=False, optimizer="bogus", device="cpu")
            bad_opt.convert(W_small.clone(), calibration_data=calib_small.clone(), has_bias=False)

        with pytest.raises(ValueError):
            bad_sched = converter_cls(no_learned_rounding=False, lr_schedule="bogus", device="cpu")
            bad_sched.convert(W_small.clone(), calibration_data=calib_small.clone(), has_bias=False)
