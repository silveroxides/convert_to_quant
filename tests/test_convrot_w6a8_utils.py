import torch

from convert_to_quant.utils.convrot import build_hadamard, dequantize_w6a8_rotated, pack_int6_w6a8, quantize_w6a8_grouped, rotate_weight


def test_quantize_w6a8_scale_search_improves_quality():
    torch.manual_seed(7)
    W = torch.randn(64, 256, dtype=torch.float32) * 0.02
    H = build_hadamard(256, device="cpu", dtype=torch.float32)
    W_rot = rotate_weight(W, H, 256)

    c_search, srel_s, sch_s = quantize_w6a8_grouped(W_rot, group_size=16, scale_search=True)
    c_plain, srel_p, sch_p = quantize_w6a8_grouped(W_rot, group_size=16, scale_search=False)

    assert c_search.min().item() >= 1 and c_search.max().item() <= 63
    dq_s = dequantize_w6a8_rotated(pack_int6_w6a8(c_search), srel_s, sch_s, group_size=16)
    dq_p = dequantize_w6a8_rotated(pack_int6_w6a8(c_plain), srel_p, sch_p, group_size=16)

    err_s = ((dq_s - W_rot).norm() / W_rot.norm()).item()
    err_p = ((dq_p - W_rot).norm() / W_rot.norm()).item()
    assert err_s < err_p
