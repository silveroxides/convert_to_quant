import argparse
import ast
import os
import sys

import pytest

from convert_to_quant.cli.argument_parser import ADVANCED_ARGS, EXPERIMENTAL_ARGS, PRESET_ARGS
from convert_to_quant.cli.main import get_parser, run_conversion


def get_arg_dests(parser_path):
    with open(parser_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read())

    dests = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            # rudimentary check for add_argument calls
            if hasattr(node.func, "attr") and node.func.attr == "add_argument":
                # iterate keywords to find dest
                for kw in node.keywords:
                    if kw.arg == "dest":
                        if isinstance(kw.value, ast.Constant):
                            dests.add(kw.value.value)

    # Also manual list of args typically found in ADD_ARGUMENT calls manually
    # ideally we import the module, but that's risky if it has side effects.
    # Let's try basic AST regex-ish approach first or just "dest="

    return dests


def get_arg_accesses(main_path):
    with open(main_path, "r", encoding="utf-8") as f:
        content = f.read()

    # regex for args.NAME
    import re

    accesses = set(re.findall(r"args\.([a-zA-Z0-9_]+)", content))
    return accesses


def check_constants_filters():
    # Load constants to get MODEL_FILTERS keys
    # Load constants to get MODEL_FILTERS keys
    sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__))))
    from convert_to_quant.constants import MODEL_FILTERS

    return set(MODEL_FILTERS.keys())


def analyze():
    # Base dir is ../convert_to_quant relative to this script
    base_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "convert_to_quant")
    parser_path = os.path.join(base_dir, "cli", "argument_parser.py")
    main_path = os.path.join(base_dir, "cli", "main.py")

    # 1. Parse argument_parser.py to find definitions
    # Since it's complex, we might just grep for dest= or strings?
    # Actually, let's use a simpler heuristic: read the file content and look for 'dest='

    with open(parser_path, "r") as f:
        parser_content = f.read()

    import re

    defined_args = set(re.findall(r'dest="([^"]+)"', parser_content))
    defined_args.update(re.findall(r"dest='([^']+)'", parser_content))

    # Add manual ones that might be missed (like implicit dest from flags)
    # This is a limitation of static analysis without full import

    # 2. Add filter args from constants
    try:
        filters = check_constants_filters()
        defined_args.update(filters)
        print(f"Found {len(filters)} dynamic filter arguments.")
    except Exception as e:
        print(f"Warning: Could not load constants: {e}")

    # 3. Find usages in main.py
    accessed_args = get_arg_accesses(main_path)

    print(f"Defined Arguments (Approx {len(defined_args)}): {sorted(list(defined_args))}")
    print(f"Accessed Arguments (Approx {len(accessed_args)}): {sorted(list(accessed_args))}")

    # 4. Check for unused
    unused = defined_args - accessed_args
    # Filter out known false positives
    unused = {u for u in unused if u not in ["help", "version"]}

    print("\n" + "=" * 50)
    print("POTENTIALLY UNUSED ARGUMENTS (Defined but not accessed in main.py):")
    print("=" * 50)
    if unused:
        for u in sorted(list(unused)):
            print(f" - {u}")
    else:
        print("None found!")


if __name__ == "__main__":
    analyze()

CHUNK_OOM_DESTS = {
    "chunk_budget",
    "row_chunk_size",
    "no_row_chunking",
    "no_chunk_empty_cache",
    "oom_cpu_fallback",
    "oom_fallback_device",
    "oom_fallback_simple",
    "oom_max_attempts",
}


def test_chunk_and_oom_flags_parsing_kebab_and_snake():
    parser = get_parser()

    defaults = parser.parse_args(["-i", "model.safetensors"])
    assert defaults.chunk_budget is None
    assert defaults.row_chunk_size is None
    assert defaults.no_row_chunking is False
    assert defaults.no_chunk_empty_cache is False
    assert defaults.oom_cpu_fallback is False
    assert defaults.oom_fallback_device == "cpu"
    assert defaults.oom_fallback_simple is False
    assert defaults.oom_max_attempts == 10

    kebab = parser.parse_args(
        [
            "-i",
            "model.safetensors",
            "--chunk-budget",
            "4096",
            "--row-chunk-size",
            "64",
            "--no-row-chunking",
            "--no-chunk-empty-cache",
            "--oom-cpu-fallback",
            "--oom-fallback-device",
            "cpu:0",
            "--oom-fallback-simple",
            "--oom-max-attempts",
            "4",
        ]
    )
    snake = parser.parse_args(
        [
            "-i",
            "model.safetensors",
            "--chunk_budget",
            "4096",
            "--row_chunk_size",
            "64",
            "--no_row_chunking",
            "--no_chunk_empty_cache",
            "--oom_cpu_fallback",
            "--oom_fallback_device",
            "cpu:0",
            "--oom_fallback_simple",
            "--oom_max_attempts",
            "4",
        ]
    )

    for parsed in (kebab, snake):
        assert parsed.chunk_budget == 4096
        assert parsed.row_chunk_size == 64
        assert parsed.no_row_chunking is True
        assert parsed.no_chunk_empty_cache is True
        assert parsed.oom_cpu_fallback is True
        assert parsed.oom_fallback_device == "cpu:0"
        assert parsed.oom_fallback_simple is True
        assert parsed.oom_max_attempts == 4


def test_chunk_and_oom_flags_in_advanced_help(capsys):
    assert CHUNK_OOM_DESTS.issubset(ADVANCED_ARGS)

    parser = get_parser()
    standard_help = parser.format_help()
    expected_flags = [
        "--chunk-budget",
        "--row-chunk-size",
        "--no-row-chunking",
        "--no-chunk-empty-cache",
        "--oom-cpu-fallback",
        "--oom-fallback-device",
        "--oom-fallback-simple",
        "--oom-max-attempts",
    ]
    for flag in expected_flags:
        assert flag not in standard_help

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--help-advanced"])
    assert exc_info.value.code == 0

    adv_out = capsys.readouterr().out
    for flag in expected_flags:
        assert flag in adv_out


@pytest.mark.parametrize(
    "cli_args",
    [
        ["--chunk-budget", "-1"],
        ["--row-chunk-size", "0"],
        ["--row-chunk-size", "-8"],
        ["--oom-max-attempts", "0"],
        ["--no-row-chunking", "--chunk-budget", "1024"],
        ["--no-row-chunking", "--row-chunk-size", "32"],
        ["--oom-fallback-simple"],
        ["--oom-fallback-device", "cpu:0"],
        ["--oom-cpu-fallback", "--oom-fallback-device", "invalid_device:0"],
    ],
)
def test_chunk_and_oom_validation_errors(cli_args):
    parser = get_parser()
    args = parser.parse_args(["-i", "model.safetensors", *cli_args])
    with pytest.raises(SystemExit) as exc_info:
        run_conversion(args, parser)
    assert exc_info.value.code == 2


def test_run_conversion_minimal_namespace_compatibility():
    parser = get_parser()
    minimal_ns = argparse.Namespace(
        block_size=None,
        int8=False,
        custom_type=None,
        fallback=None,
        verbose="NORMAL",
        chunk_budget=-1,
    )
    with pytest.raises(SystemExit) as exc_info:
        run_conversion(minimal_ns, parser)
    assert exc_info.value.code == 2


def test_quant_preset_cli_flags_and_actions(capsys):
    import os
    import tempfile

    import torch
    from safetensors.torch import save_file

    from convert_to_quant.config.layer_config import load_layer_config

    preset_dests = {
        "quant_preset",
        "list_quant_presets",
        "export_quant_preset",
        "layer_config",
        "layer_config_fullmatch",
    }
    assert preset_dests.issubset(PRESET_ARGS)
    assert preset_dests.isdisjoint(ADVANCED_ARGS)
    assert preset_dests.isdisjoint(EXPERIMENTAL_ARGS)

    parser = get_parser()
    standard_help = parser.format_help()
    assert "--help-presets" in standard_help
    assert "-hp" in standard_help
    for flag in (
        "--quant-preset",
        "--list-quant-presets",
        "--export-quant-preset",
        "--layer-config",
        "--fullmatch",
    ):
        assert flag not in standard_help

    for help_flag in ("--help-presets", "-hp"):
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args([help_flag])
        assert exc_info.value.code == 0
        preset_help = capsys.readouterr().out
        for flag in (
            "--quant-preset",
            "--list-quant-presets",
            "--export-quant-preset",
            "--layer-config",
            "--fullmatch",
        ):
            assert flag in preset_help

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--help-filters"])
    assert exc_info.value.code == 0
    assert "--help-presets" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--list-quant-presets"])
    assert exc_info.value.code == 0
    list_out = capsys.readouterr().out
    assert "boogu_fp8_scaled" in list_out
    assert "ideogram4_nvfp4_mixed" in list_out
    assert "qwen38_27b_wxa8_gptq" in list_out
    for preset_name in (
        "auto_int8",
        "auto_w4a8",
        "auto_wxa8",
        "auto_w6a8",
        "gemma4_w4a8",
        "gemma4_wxa8",
        "gemma4_w6a8",
    ):
        assert preset_name in list_out

    with tempfile.TemporaryDirectory() as tmp_dir:
        out_json = os.path.join(tmp_dir, "boogu.json")
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(["--export-quant-preset", "boogu_fp8_scaled", out_json])
        assert exc_info.value.code == 0
        loaded = load_layer_config(out_json)
        assert loaded["_default"]["format"] == "float8_e4m3fn"

        args = parser.parse_args(["-i", "model.safetensors", "--quant-preset", "boogu_fp8_scaled", "--layer-config", out_json])
        with pytest.raises(SystemExit) as exc_info:
            run_conversion(args, parser)
        assert exc_info.value.code == 2

        dummy_model = os.path.join(tmp_dir, "gemma4_dummy.safetensors")
        save_file(
            {
                "vision_model.patch_dense.weight": torch.zeros((32, 256), dtype=torch.bfloat16),
                "model.embed_tokens.weight": torch.zeros((32, 256), dtype=torch.bfloat16),
                "model.layers.0.self_attn.q_proj.weight": torch.zeros((32, 256), dtype=torch.bfloat16),
                "model.layers.0.mlp.down_proj.weight": torch.zeros((32, 256), dtype=torch.bfloat16),
            },
            dummy_model,
        )
        auto_json = os.path.join(tmp_dir, "auto_wxa8.json")
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(["--export-quant-preset", "auto_wxa8", dummy_model, auto_json])
        assert exc_info.value.code == 0
        loaded_auto = load_layer_config(auto_json)
        assert loaded_auto["_auto_preset_summary"]["preset"] == "auto_wxa8"

        # Hardening guards: case-insensitive preset parsing, --fullmatch conflict,
        # checkpoint overwrite guard, unknown auto preset error, corrupt header, Python API.
        args_ci = parser.parse_args(["-i", "model.safetensors", "--quant-preset", "AUTO_W4A8"])
        assert args_ci.quant_preset == "auto_w4a8"

        with pytest.raises(SystemExit) as exc_info:
            args_fm = parser.parse_args(["-i", "model.safetensors", "--quant-preset", "gemma4_wxa8", "--fullmatch"])
            run_conversion(args_fm, parser)
        assert exc_info.value.code == 2

        with open(dummy_model, "rb") as f:
            original_dummy_bytes = f.read()
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(["--export-quant-preset", "gemma4_wxa8", dummy_model])
        assert exc_info.value.code == 2
        capsys.readouterr()
        with open(dummy_model, "rb") as f:
            assert f.read() == original_dummy_bytes

        capsys.readouterr()
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(["--export-quant-preset", "auto_int9", dummy_model, os.path.join(tmp_dir, "unused.json")])
        assert exc_info.value.code == 2
        assert "Unknown --export-quant-preset" in capsys.readouterr().err

        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(["--export-quant-preset", "auto_wxa8"])
        assert exc_info.value.code == 2
        capsys.readouterr()

        corrupt_model = os.path.join(tmp_dir, "corrupt.safetensors")
        with open(corrupt_model, "wb") as f:
            f.write(b"not-a-valid-safetensors-header")
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(["--export-quant-preset", "auto_wxa8", corrupt_model, os.path.join(tmp_dir, "corrupt_out.json")])
        assert exc_info.value.code == 2
        capsys.readouterr()

        import convert_to_quant

        with pytest.raises(SystemExit) as exc_info:
            convert_to_quant.quantize(dummy_model, quant_preset="AUTO_INT9")
        assert exc_info.value.code == 2
        capsys.readouterr()


def test_w3a8_and_w5a8_cli_flags_and_choices():
    parser = get_parser()

    defaults = parser.parse_args(["-i", "model.safetensors"])
    assert defaults.w3a8 is False
    assert defaults.w5a8 is False

    w3_args = parser.parse_args(["-i", "model.safetensors", "--w3a8"])
    assert w3_args.w3a8 is True
    assert w3_args.w5a8 is False

    w5_args = parser.parse_args(["-i", "model.safetensors", "--w5a8"])
    assert w5_args.w5a8 is True
    assert w5_args.w3a8 is False

    for fmt in ("w3a8", "w5a8"):
        fb_args = parser.parse_args(["-i", "model.safetensors", "--fallback", fmt])
        assert fb_args.fallback == fmt
        ct_args = parser.parse_args(["-i", "model.safetensors", "--custom-type", fmt])
        assert ct_args.custom_type == fmt
