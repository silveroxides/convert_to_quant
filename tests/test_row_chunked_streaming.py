"""
Tests for universal row-chunked streaming quantization across converters.
Verifies numerical parity between single-shot and chunked quantization.
"""

import pytest
import torch

import convert_to_quant.converters.learned_rounding as learned_rounding_module
from convert_to_quant.converters.base_converter import BaseLearnedConverter
from convert_to_quant.converters.int4_converter import INT4Converter
from convert_to_quant.converters.learned_mxfp8 import LearnedMXFP8Converter
from convert_to_quant.converters.learned_nvfp4 import LearnedNVFP4Converter
from convert_to_quant.converters.learned_rounding import LearnedRoundingConverter
from convert_to_quant.converters.w3a8_converter import W3A8Converter
from convert_to_quant.converters.w4a8_converter import W4A8Converter
from convert_to_quant.converters.w5a8_converter import W5A8Converter
from convert_to_quant.converters.w6a8_converter import W6A8Converter


def test_w6a8_row_chunked_parity():
    torch.manual_seed(1234)
    rows, cols = 128, 256
    W = torch.randn(rows, cols)

    # Full budget (single chunk)
    conv_full = W6A8Converter(no_learned_rounding=True, chunk_budget=1 << 28)
    p_full, s_rel_full, s_ch_full, dq_full, _ = conv_full.convert(W)

    # Small budget (forcing 32-row chunks)
    conv_chunked = W6A8Converter(no_learned_rounding=True, chunk_budget=32 * cols)
    p_chunked, s_rel_chunked, s_ch_chunked, dq_chunked, _ = conv_chunked.convert(W)

    assert torch.equal(p_full, p_chunked)
    assert torch.equal(s_rel_full.view(torch.uint8), s_rel_chunked.view(torch.uint8))
    assert torch.equal(s_ch_full, s_ch_chunked)
    assert torch.allclose(dq_full, dq_chunked, atol=1e-5)


def test_w4a8_row_chunked_parity():
    torch.manual_seed(1234)
    rows, cols = 128, 256
    W = torch.randn(rows, cols)

    # Full budget (single chunk)
    conv_full = W4A8Converter(no_learned_rounding=True, chunk_budget=1 << 28)
    p_full, s_rel_full, s_ch_full, cb_full, dq_full, _ = conv_full.convert(W)

    # Small budget (forcing 32-row chunks)
    conv_chunked = W4A8Converter(no_learned_rounding=True, chunk_budget=32 * cols)
    p_chunked, s_rel_chunked, s_ch_chunked, cb_chunked, dq_chunked, _ = conv_chunked.convert(W)

    assert torch.equal(p_full, p_chunked)
    assert torch.equal(s_rel_full.view(torch.uint8), s_rel_chunked.view(torch.uint8))
    assert torch.equal(s_ch_full, s_ch_chunked)
    assert torch.equal(cb_full, cb_chunked)
    assert torch.allclose(dq_full, dq_chunked, atol=1e-5)


def test_w3a8_row_chunked_parity():
    torch.manual_seed(1234)
    rows, cols = 128, 256
    W = torch.randn(rows, cols)

    # Full budget (single chunk)
    conv_full = W3A8Converter(no_learned_rounding=True, chunk_budget=1 << 28)
    p_full, s_rel_full, s_ch_full, cb_full, dq_full, _ = conv_full.convert(W)

    # Small budget (forcing 32-row chunks)
    conv_chunked = W3A8Converter(no_learned_rounding=True, chunk_budget=32 * cols)
    p_chunked, s_rel_chunked, s_ch_chunked, cb_chunked, dq_chunked, _ = conv_chunked.convert(W)

    assert torch.equal(p_full, p_chunked)
    assert torch.equal(s_rel_full.view(torch.uint8), s_rel_chunked.view(torch.uint8))
    assert torch.equal(s_ch_full, s_ch_chunked)
    assert torch.equal(cb_full, cb_chunked)
    assert torch.allclose(dq_full, dq_chunked, atol=1e-5)


def test_w5a8_row_chunked_parity():
    torch.manual_seed(1234)
    rows, cols = 128, 256
    W = torch.randn(rows, cols)

    # Full budget (single chunk)
    conv_full = W5A8Converter(no_learned_rounding=True, chunk_budget=1 << 28)
    p_full, s_rel_full, s_ch_full, dq_full, _ = conv_full.convert(W)

    # Small budget (forcing 32-row chunks)
    conv_chunked = W5A8Converter(no_learned_rounding=True, chunk_budget=32 * cols)
    p_chunked, s_rel_chunked, s_ch_chunked, dq_chunked, _ = conv_chunked.convert(W)

    assert torch.equal(p_full, p_chunked)
    assert torch.equal(s_rel_full.view(torch.uint8), s_rel_chunked.view(torch.uint8))
    assert torch.equal(s_ch_full, s_ch_chunked)
    assert torch.allclose(dq_full, dq_chunked, atol=1e-5)


def test_int4_row_chunked_parity():
    torch.manual_seed(1234)
    rows, cols = 128, 128
    W = torch.randn(rows, cols)

    conv_full = INT4Converter(no_learned_rounding=True, chunk_budget=1 << 28)
    p_full, s_full, dq_full, _ = conv_full.convert(W)

    conv_chunked = INT4Converter(no_learned_rounding=True, chunk_budget=32 * cols)
    p_chunked, s_chunked, dq_chunked, _ = conv_chunked.convert(W)

    assert torch.equal(p_full, p_chunked)
    assert torch.equal(s_full, s_chunked)
    assert torch.allclose(dq_full, dq_chunked, atol=1e-5)


def test_nvfp4_row_chunked_parity():
    torch.manual_seed(1234)
    rows, cols = 128, 128
    W = torch.randn(rows, cols)

    conv_full = LearnedNVFP4Converter(no_learned_rounding=True, chunk_budget=1 << 28)
    p_full, bs_full, pts_full, dq_full, _ = conv_full.convert(W)

    conv_chunked = LearnedNVFP4Converter(no_learned_rounding=True, chunk_budget=32 * cols)
    p_chunked, bs_chunked, pts_chunked, dq_chunked, _ = conv_chunked.convert(W)

    assert torch.equal(p_full, p_chunked)
    assert torch.equal(bs_full, bs_chunked)
    assert torch.equal(pts_full, pts_chunked)
    assert torch.equal(dq_full, dq_chunked)


def test_mxfp8_row_chunked_parity():
    torch.manual_seed(1234)
    rows, cols = 128, 128
    W = torch.randn(rows, cols)

    conv_full = LearnedMXFP8Converter(no_learned_rounding=True, chunk_budget=1 << 28)
    p_full, bs_full, dq_full, _ = conv_full.convert(W)

    conv_chunked = LearnedMXFP8Converter(no_learned_rounding=True, chunk_budget=32 * cols)
    p_chunked, bs_chunked, dq_chunked, _ = conv_chunked.convert(W)

    assert torch.equal(p_full.view(torch.uint8), p_chunked.view(torch.uint8))
    assert torch.equal(bs_full, bs_chunked)
    assert torch.equal(dq_full.view(torch.uint8), dq_chunked.view(torch.uint8))


def test_int8_blockwise_row_chunked_parity():
    torch.manual_seed(1234)
    rows, cols = 128, 128
    W = torch.randn(rows, cols)

    conv_full = LearnedRoundingConverter(
        target_format="int8",
        scaling_mode="block",
        block_size=32,
        no_learned_rounding=True,
        device="cpu",
        chunk_budget=1 << 28,
    )
    q_full, s_full, dq_full, _ = conv_full.convert(W)

    conv_chunked = LearnedRoundingConverter(
        target_format="int8",
        scaling_mode="block",
        block_size=32,
        no_learned_rounding=True,
        device="cpu",
        chunk_budget=32 * cols,
    )
    q_chunked, s_chunked, dq_chunked, _ = conv_chunked.convert(W)

    assert torch.equal(q_full, q_chunked)
    assert torch.allclose(s_full, s_chunked, rtol=1e-6, atol=1e-7)
    assert torch.allclose(dq_full, dq_chunked, atol=1e-5)


def test_int8_rowwise_convrot_row_chunked_parity():
    torch.manual_seed(1234)
    rows, cols = 128, 128
    W = torch.randn(rows, cols)
    calib = torch.randn(16, cols)

    conv_full = LearnedRoundingConverter(
        target_format="int8",
        scaling_mode="row",
        convrot=True,
        convrot_group_size=64,
        primary_int8_convrot_compat=True,
        no_learned_rounding=True,
        device="cpu",
        chunk_budget=1 << 28,
    )
    q_full, s_full, dq_full, extra_full = conv_full.convert(W, calibration_data=calib)

    conv_chunked = LearnedRoundingConverter(
        target_format="int8",
        scaling_mode="row",
        convrot=True,
        convrot_group_size=64,
        primary_int8_convrot_compat=True,
        no_learned_rounding=True,
        device="cpu",
        chunk_budget=32 * cols,
    )
    q_chunked, s_chunked, dq_chunked, extra_chunked = conv_chunked.convert(W, calibration_data=calib)

    assert torch.equal(q_full, q_chunked)
    assert torch.allclose(s_full, s_chunked, rtol=1e-6, atol=1e-7)
    assert torch.allclose(dq_full, dq_chunked, atol=1e-5)
    assert set(extra_full.keys()) == set(extra_chunked.keys())
    if "bias_correction" in extra_full:
        assert torch.allclose(extra_full["bias_correction"], extra_chunked["bias_correction"], atol=1e-5)


def test_int8_tensorwise_row_chunked_parity():
    torch.manual_seed(1234)
    rows, cols = 128, 128
    W = torch.randn(rows, cols)

    conv_full = LearnedRoundingConverter(
        target_format="int8",
        scaling_mode="tensor",
        no_learned_rounding=True,
        device="cpu",
        chunk_budget=1 << 28,
    )
    q_full, s_full, dq_full, _ = conv_full.convert(W)

    conv_chunked = LearnedRoundingConverter(
        target_format="int8",
        scaling_mode="tensor",
        no_learned_rounding=True,
        device="cpu",
        chunk_budget=32 * cols,
    )
    q_chunked, s_chunked, dq_chunked, _ = conv_chunked.convert(W)

    assert torch.equal(q_full, q_chunked)
    assert torch.allclose(s_full, s_chunked, rtol=1e-6, atol=1e-7)
    assert torch.allclose(dq_full, dq_chunked, atol=1e-5)


def test_row_chunk_size_alignment_and_disable_parity():
    torch.manual_seed(1234)
    # 1. Step-aligned block quantization (block_size=32, row_chunk_size=40 -> 32, non-divisible rows=96/40)
    W_block = torch.randn(96, 64)
    conv_block_chunked = LearnedRoundingConverter(
        target_format="int8",
        scaling_mode="block",
        block_size=32,
        no_learned_rounding=True,
        device="cpu",
        row_chunk_size=40,
    )
    assert conv_block_chunked._compute_chunk_rows(96, 64, step=32) == 32
    q_c, s_c, dq_c, _ = conv_block_chunked.convert(W_block)

    for disable_kwargs in ({"row_chunk_size": 0}, {"chunk_budget": 0}):
        conv_full = LearnedRoundingConverter(
            target_format="int8",
            scaling_mode="block",
            block_size=32,
            no_learned_rounding=True,
            device="cpu",
            **disable_kwargs,
        )
        assert conv_full._compute_chunk_rows(96, 64, step=32) == 96
        q_f, s_f, dq_f, _ = conv_full.convert(W_block)
        assert torch.equal(q_f, q_c)
        assert torch.allclose(s_f, s_c, rtol=1e-6, atol=1e-7)
        assert torch.allclose(dq_f, dq_c, atol=1e-5)

    mxfp8_c = LearnedMXFP8Converter(no_learned_rounding=True, device="cpu", row_chunk_size=40)
    mxfp8_f = LearnedMXFP8Converter(no_learned_rounding=True, device="cpu", row_chunk_size=0)
    p_c, bs_c, dq_m_c, _ = mxfp8_c.convert(W_block)
    p_f, bs_f, dq_m_f, _ = mxfp8_f.convert(W_block)
    assert torch.equal(p_f.view(torch.uint8), p_c.view(torch.uint8))
    assert torch.equal(bs_f, bs_c)
    assert torch.equal(dq_m_f.view(torch.uint8), dq_m_c.view(torch.uint8))

    # 2. Step=1 non-divisible rows (rows=100, row_chunk_size=37)
    W_step1 = torch.randn(100, 64)
    conv_t_c = LearnedRoundingConverter(
        target_format="int8",
        scaling_mode="tensor",
        no_learned_rounding=True,
        device="cpu",
        row_chunk_size=37,
    )
    assert conv_t_c._compute_chunk_rows(100, 64, step=1) == 37
    qt_c, st_c, dqt_c, _ = conv_t_c.convert(W_step1)

    for disable_kwargs in ({"row_chunk_size": 0}, {"chunk_budget": 0}):
        conv_t_f = LearnedRoundingConverter(
            target_format="int8",
            scaling_mode="tensor",
            no_learned_rounding=True,
            device="cpu",
            **disable_kwargs,
        )
        assert conv_t_f._compute_chunk_rows(100, 64, step=1) == 100
        qt_f, st_f, dqt_f, _ = conv_t_f.convert(W_step1)
        assert torch.equal(qt_f, qt_c)
        assert torch.allclose(st_f, st_c, rtol=1e-6, atol=1e-7)
        assert torch.allclose(dqt_f, dqt_c, atol=1e-5)

    int4_c = INT4Converter(no_learned_rounding=True, device="cpu", row_chunk_size=37)
    int4_f = INT4Converter(no_learned_rounding=True, device="cpu", chunk_budget=0)
    pi_c, si_c, dqi_c, _ = int4_c.convert(W_step1)
    pi_f, si_f, dqi_f, _ = int4_f.convert(W_step1)
    assert torch.equal(pi_f, pi_c)
    assert torch.equal(si_f, si_c)
    assert torch.allclose(dqi_f, dqi_c, atol=1e-5)


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {
            "row_chunk_size": -1
        },
        {
            "oom_max_attempts": 0
        },
        {
            "oom_fallback_device": "invalid_device:0"
        },
    ],
)
def test_base_converter_chunk_and_oom_validation(bad_kwargs):
    with pytest.raises(ValueError):
        LearnedRoundingConverter(no_learned_rounding=True, device="cpu", **bad_kwargs)


def test_oom_default_no_fallback_reraises_and_restores_state(monkeypatch):
    torch.manual_seed(1234)
    W = torch.randn(32, 32)
    empty_cache_calls = []
    attempts = 0

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_cache_calls.append(1))

    def fake_transfer(t, device, dtype):
        nonlocal attempts
        if BaseLearnedConverter._is_cuda_device(device):
            attempts += 1
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return t.to(dtype=dtype)

    monkeypatch.setattr(learned_rounding_module, "transfer_to_gpu_pinned", fake_transfer)

    conv = LearnedRoundingConverter(
        target_format="int8",
        scaling_mode="tensor",
        device="cuda:0",
        top_p=0.4,
        max_k=100,
        min_k=20,
        no_learned_rounding=False,
        oom_cpu_fallback=False,
        oom_max_attempts=3,
    )
    conv.calib_scale = 0.75
    with pytest.raises(torch.cuda.OutOfMemoryError):
        conv.convert(W)

    assert attempts == 3
    assert len(empty_cache_calls) == 3
    assert conv.device == "cuda:0"
    assert conv.top_p == 0.4
    assert conv.max_k == 100
    assert conv.min_k == 20
    assert conv.calib_scale == 0.75
    assert conv.no_learned_rounding is False


@pytest.mark.parametrize("target_format", ["int8", "fp8"])
@pytest.mark.parametrize("oom_fallback_simple", [False, True])
def test_oom_cpu_fallback_and_state_restoration(monkeypatch, target_format, oom_fallback_simple):
    torch.manual_seed(1234)
    W = torch.randn(32, 32)
    seen_devices = []
    observed_no_lr = []
    real_transfer = learned_rounding_module.transfer_to_gpu_pinned

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def fake_transfer(t, device, dtype):
        seen_devices.append(device)
        if BaseLearnedConverter._is_cuda_device(device):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return real_transfer(t, device, dtype)

    monkeypatch.setattr(learned_rounding_module, "transfer_to_gpu_pinned", fake_transfer)

    conv = LearnedRoundingConverter(
        target_format=target_format,
        scaling_mode="tensor",
        device="cuda:0",
        num_iter=2,
        top_p=0.35,
        max_k=64,
        min_k=16,
        no_learned_rounding=False,
        oom_cpu_fallback=True,
        oom_fallback_device="cpu",
        oom_fallback_simple=oom_fallback_simple,
        oom_max_attempts=2,
    )
    conv.calib_scale = 0.75

    inner_name = "_convert_int8_tensorwise" if target_format == "int8" else "_convert_fp8"
    orig_inner = getattr(conv, inner_name)

    def spy_inner(*args, **kwargs):
        observed_no_lr.append(conv.no_learned_rounding)
        return orig_inner(*args, **kwargs)

    monkeypatch.setattr(conv, inner_name, spy_inner)

    q, scale, dq, _ = conv.convert(W)
    assert q.device.type == "cpu"
    assert scale.device.type == "cpu"
    assert dq.device.type == "cpu"
    assert seen_devices == ["cuda:0", "cuda:0", "cpu"]
    assert observed_no_lr == [oom_fallback_simple]

    # finally: state restoration
    assert conv.device == "cuda:0"
    assert conv.top_p == 0.35
    assert conv.max_k == 64
    assert conv.min_k == 16
    assert conv.calib_scale == 0.75
    assert conv.no_learned_rounding is False


def test_oom_fallback_skips_when_normalized_device_matches(monkeypatch):
    torch.manual_seed(1234)
    W = torch.randn(32, 32)
    attempts = 0

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def fake_transfer(t, device, dtype):
        nonlocal attempts
        attempts += 1
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(learned_rounding_module, "transfer_to_gpu_pinned", fake_transfer)

    conv = LearnedRoundingConverter(
        target_format="fp8",
        device="cuda",
        oom_cpu_fallback=True,
        oom_fallback_device="cuda:0",
        oom_max_attempts=2,
    )
    assert conv._devices_equal("cuda", "cuda:0") is True
    with pytest.raises(torch.cuda.OutOfMemoryError):
        conv.convert(W)

    assert attempts == 2
    assert conv.device == "cuda"


@pytest.mark.parametrize(
    "make_converter",
    [
        lambda empty_cache: LearnedRoundingConverter(
            target_format="int8",
            scaling_mode="block",
            block_size=32,
            no_learned_rounding=True,
            device="cpu",
            row_chunk_size=32,
            chunk_empty_cache=empty_cache,
        ),
        lambda empty_cache: LearnedRoundingConverter(
            target_format="fp8",
            scaling_mode="block",
            block_size=32,
            no_learned_rounding=True,
            device="cpu",
            row_chunk_size=32,
            chunk_empty_cache=empty_cache,
        ),
        lambda empty_cache: LearnedMXFP8Converter(
            no_learned_rounding=True,
            device="cpu",
            row_chunk_size=32,
            chunk_empty_cache=empty_cache,
        ),
        lambda empty_cache: LearnedNVFP4Converter(
            no_learned_rounding=True,
            device="cpu",
            row_chunk_size=32,
            chunk_empty_cache=empty_cache,
        ),
        lambda empty_cache: INT4Converter(
            no_learned_rounding=True,
            device="cpu",
            row_chunk_size=32,
            chunk_empty_cache=empty_cache,
        ),
        lambda empty_cache: W6A8Converter(
            no_learned_rounding=True,
            device="cpu",
            row_chunk_size=32,
            chunk_empty_cache=empty_cache,
        ),
        lambda empty_cache: W3A8Converter(
            no_learned_rounding=True,
            device="cpu",
            row_chunk_size=32,
            chunk_empty_cache=empty_cache,
        ),
        lambda empty_cache: W5A8Converter(
            no_learned_rounding=True,
            device="cpu",
            row_chunk_size=32,
            chunk_empty_cache=empty_cache,
        ),
    ],
    ids=["lr-int8", "lr-fp8", "mxfp8", "nvfp4", "int4", "w6a8", "w3a8", "w5a8"],
)
def test_chunk_empty_cache_toggle_and_oom_force_flush(monkeypatch, make_converter):
    torch.manual_seed(1234)
    W = torch.randn(64, 256)
    empty_cache_calls = []

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_cache_calls.append(1))
    monkeypatch.setattr(BaseLearnedConverter, "_is_cuda_device", staticmethod(lambda d: True))

    def run_and_count_chunk_flushes(conv):
        chunk_flushes = 0
        orig_maybe = conv._maybe_empty_cache

        def wrapped_maybe(force: bool = False):
            nonlocal chunk_flushes
            before = len(empty_cache_calls)
            orig_maybe(force=force)
            if not force:
                chunk_flushes += len(empty_cache_calls) - before

        conv._maybe_empty_cache = wrapped_maybe
        conv.convert(W)
        return chunk_flushes

    conv_on = make_converter(True)
    assert run_and_count_chunk_flushes(conv_on) > 0

    empty_cache_calls.clear()
    conv_off = make_converter(False)
    assert run_and_count_chunk_flushes(conv_off) == 0

    # Forced OOM cleanup still flushes cache even when chunk_empty_cache=False
    before_force = len(empty_cache_calls)
    conv_off._maybe_empty_cache(force=True)
    assert len(empty_cache_calls) == before_force + 1
