# convert_to_quant

**Convert safetensors weights to ComfyUI-compatible quantized formats (FP8, INT8 ConvRot, W3A8, W4A8, W5A8, W6A8, INT4, NVFP4, MXFP8) with built-in per-model presets and learned rounding optimization.**

[![PyPI version](https://badge.fury.io/py/convert-to-quant.svg)](https://badge.fury.io/py/convert-to-quant)
[![GitHub release](https://img.shields.io/github/v/release/silveroxides/convert_to_quant)](https://github.com/silveroxides/convert_to_quant/releases)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

*Last updated: 2026-12-27*

---

## Installation

```bash
pip install convert-to-quant
```

**Or install editable from source:**

```bash
git clone https://github.com/silveroxides/convert_to_quant.git
cd convert_to_quant
pip install -e .
```

CLI aliases installed: `ctq` (used below), `convert-to-quant`, and `convert_to_quant`.

> [!IMPORTANT]
> **PyTorch must be installed manually** with the correct CUDA version for your environment.
> This package intentionally does not install PyTorch automatically to avoid environment conflicts.

---

## Preset Commands (`--quant-preset`)

Built-in `--quant-preset` configs act as full per-layer `--layer-config` JSON schemas (mixed formats, per-layer `full_precision_matrix_mult`, explicit `convrot_group_size`, and exact skip layers). They auto-enable `--comfy-quant`, auto-name `<stem>_<preset>.safetensors` when `-o` is omitted, and do not affect existing boolean filter flags (`ctq -hf`).

```bash
# List all built-in presets (or view preset/layer-config flags with ctq --help-presets / ctq -hp)
ctq --list-quant-presets
ctq --help-presets

# Quantize with a built-in preset (learned rounding, low-memory streaming)
ctq -i model.safetensors --quant-preset qwen38_27b_w4a8 --low-memory

# Same preset with fast direct quantization (--simple) and explicit output
ctq -i model.safetensors -o model_w4a8.safetensors --quant-preset qwen38_27b_w4a8 --low-memory --simple

# Include _quantization_metadata header alongside *.comfy_quant tensors
ctq -i model.safetensors --quant-preset boogu_fp8_scaled --low-memory --save-quant-metadata

# Export a static model preset to JSON to inspect or customize, then run with --layer-config
ctq --export-quant-preset ideogram4_nvfp4_mixed ideogram4_nvfp4_mixed.json
ctq -i model.safetensors --layer-config ideogram4_nvfp4_mixed.json --comfy-quant --low-memory

# Architecture-aware auto presets: auto_int8, auto_w4a8, auto_wxa8, auto_w6a8
# (inspects tensor names & shapes from the model header)
ctq -i model.safetensors --quant-preset auto_w4a8 --low-memory
ctq --export-quant-preset auto_wxa8 model.safetensors model_wxa8.json
```

> [!NOTE]
> **Customizing presets & mixing learned rounding per format:** Export static model presets with `ctq --export-quant-preset <preset> [out.json]` (no model file required) or header-driven `auto_*` presets (`auto_int8`, `auto_w4a8`, `auto_wxa8`, `auto_w6a8`) with `ctq --export-quant-preset <auto_preset> <model.safetensors> [out.json]`. Pass the edited file via `--layer-config <out.json> --comfy-quant` (see `ctq --help-presets` / `ctq -hp`). To run learned rounding on only specific formats or layer groups, add `"simple": true` to every other rule (including `"_default"` if desired) and **omit** the global `--simple` flag (global `--simple` overrides all rules to simple quantization, and `--layer-config` takes precedence over `--custom-layers`).

---

## Supported Models & Built-in Presets (Updated: 2027-01-01)

| Model Family | Built-in `--quant-preset` Names |
|--------------|----------------------------------|
| **Any ComfyUI Model (`auto_*`)** | `auto_int8`, `auto_w4a8`, `auto_wxa8`, `auto_w6a8` |
| **ACE-Music-V1-Flash** | `ace_music_flash_int8_convrot` |
| **Boogu-Image** | `boogu_fp8_scaled`, `boogu_int8_convrot`, `boogu_nvfp4` |
| **Chroma1-HD** | `chroma1_hd_fp8` |
| **Gemma-4** | `gemma4_int8_convrot`, `gemma4_w4a8`, `gemma4_wxa8`, `gemma4_w6a8` |
| **HiDream-O1-Image** | `hidream_o1_fp8_scaled`, `hidream_o1_mxfp8` |
| **Ideogram-4** | `ideogram4_fp8_scaled`, `ideogram4_int8_convrot`, `ideogram4_nvfp4_mixed` |
| **JoyAI-Image-Edit** | `joyai_int8_convrot` |
| **Krea-2** | `krea2_fp8_scaled`, `krea2_int8_convrot`, `krea2_mxfp8`, `krea2_nvfp4` |
| **MiniMax-H3** | `minimax_h3_fp8_scaled`, `minimax_h3_w6a8` |
| **Qwen-Image** | `qwen_image_fp8_mixed`, `qwen_image_int8_convrot`, `qwen_image_nvfp4` |
| **Qwen VLM / Text** | `qwen25_vl_7b_nvfp4`, `qwen35_int8_convrot`, `qwen35_w4a8`, `qwen38_27b_w4a8`, `qwen38_27b_wxa8_gptq`, `qwen3vl_fp8_scaled`, `qwen3vl_nvfp4`, `qwen3vl_w4a8`, `qwen3vl_w6a8` |
| **SenseNova-U1** | `sensenova_u1_int8_convrot` |
| **Wan / Bernini / SCAIL** | `scail2_int8_convrot`, `scail2_nvfp4_mxfp8_mix`, `wan_bernini_fp8_scaled`, `wan_bernini_int8_convrot`, `wan_bernini_mxfp8`, `wan_dancer_fp8_scaled` |
| **YuE2** | `yue2_int8_convrot` |
| **Z-Image** | `zimage_int8_convrot`, `zimage_nvfp4` |

For standalone boolean model exclusion filters (40 flags including `--flux2`, `--wan`, `--qwen_vlm`, `--text_embed_head`, `--visual_tower`, `--minimaxh3`, `--t5xxl`, `--hunyuan`), run `ctq -hf`.

---

## Standalone Format Commands

```bash
# FP8 E4M3 (default format; add --simple to skip learned rounding)
ctq -i model.safetensors --comfy-quant --save-quant-metadata --low-memory

# INT8 ConvRot-256 (group 256 default; primary INT8 ConvRot falls back to group 64 when compatible)
ctq -i model.safetensors --int8 --scaling-mode row --convrot --convrot-group-size 256 --comfy-quant --low-memory

# W3A8 (w3a8_int8) / W4A8 (asym_w4a8_int8) / W5A8 (w5a8_int8) / W6A8 (w6a8_int8) / INT4 (convrot_w4a4)
ctq -i model.safetensors --w3a8 --comfy-quant --low-memory
ctq -i model.safetensors --w4a8 --comfy-quant --low-memory
ctq -i model.safetensors --w5a8 --comfy-quant --low-memory
ctq -i model.safetensors --w6a8 --comfy-quant --low-memory
ctq -i model.safetensors --int4 --comfy-quant --low-memory

# NVFP4 / MXFP8 (requires comfy-kitchen)
ctq -i model.safetensors --nvfp4 --comfy-quant --save-quant-metadata --low-memory
ctq -i model.safetensors --mxfp8 --comfy-quant --save-quant-metadata --low-memory

# Custom regex exclusions, mixed formats, or starter --layer-config template
ctq -i model.safetensors --exclude-layers "(double_blocks\.[01]|final_layer)" --comfy-quant
ctq -i model.safetensors --nvfp4 --custom-layers "adaln_modulation|final_layer" --custom-type fp8 --comfy-quant
ctq -i model.safetensors --dry-run create-template
```

**CLI Help Views:** `ctq --help` (core), `ctq -hf` (model filters), `ctq -hp` / `ctq --help-presets` (model & auto presets, layer-config), `ctq -ha` (LR tuning, chunking/OOM), `ctq -he` (formats/ConvRot), `ctq -hl` (learned rounding), `ctq -hm` (utility modes), `ctq -hlr` (LoRA extraction).

---

## Python Module Usage

```python
from convert_to_quant import quantize

quantize(
    input="./flux-2-klein-9b.safetensors",
    output="./flux-2-klein-9b-int8mixedrow.safetensors",
    comfy_quant=True,
    save_quant_metadata=True,
    low_memory=True,
    int8=True,
    scaling_mode="row",
    flux2=True,
    simple=True,
    calib_samples=8192,
)
```

Load the output `.safetensors` file in ComfyUI like any other model.

---

## Requirements & Dependencies

| Feature | Requirement |
|---------|-------------|
| **Minimum (FP8/INT8)** | Python 3.10+, PyTorch 2.8+, CUDA 12.8+ |
| **NVFP4 / MXFP8 / W3A8 / W4A8 / W5A8 / W6A8** | Python 3.12+, PyTorch 2.10+, CUDA 13.0+, **[comfy-kitchen](https://github.com/silveroxides/comfy-kitchen)** |
| **INT8 Kernels** | Triton (Linux native, Windows via `triton-windows`) |

```bash
# PyTorch (visit https://pytorch.org/get-started/locally/)
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Optional Triton (Linux / Windows per pyproject.toml)
pip install -U triton
pip install -U "triton-windows<3.5"   # torch 2.10
pip install -U "triton-windows<3.6"   # torch 2.11
pip install -U "triton-windows<3.7"   # torch 2.12
```

---

## Acknowledgements

Special thanks to:
- [Clybius](https://github.com/Clybius) – For [Learned-Rounding](https://github.com/Clybius/Learned-Rounding) inspiration.
- [lyogavin](https://github.com/lyogavin) – For ComfyUI `int8_blockwise` support.

---

## License

MIT License
