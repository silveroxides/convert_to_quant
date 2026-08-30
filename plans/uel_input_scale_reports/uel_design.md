# UEL design for `load_input_scales`

## Decision

Change only the safetensors branch of `convert_to_quant.cli.main.load_input_scales` to use `unifiedefficientloader.UnifiedSafetensorsLoader` in low-memory mode. Keep the JSON branch, suffix dispatch, scalar extraction, result construction, and unsupported-format error unchanged.

Use the upstream class exported by the project's committed direct dependency (`unifiedefficientloader>=0.5.2`), not `convert_to_quant.utils.memory_efficient_loader.UnifiedSafetensorsLoader`. The compatibility wrapper deliberately prints `Low-memory mode: found ...` during construction; using it would make this previously silent helper emit an extra CLI line. UEL 0.5.2's direct class provides the required committed API without that compatibility print:

- `UnifiedSafetensorsLoader(filename, low_memory=True)` parses only the header;
- `keys()` returns the header's tensor-key list;
- `get_tensor(key)` reads only that tensor's byte range;
- context exit calls `close()` on success and exceptions.

No new UEL API, filter callback, preload operation, or full-file tensor dictionary is needed.

## Exact production shape

At module scope in `convert_to_quant/cli/main.py`:

1. Replace the now-single-use `from safetensors import safe_open` import with `from unifiedefficientloader import UnifiedSafetensorsLoader`.
2. Leave the existing `safetensors.torch.load_file` and `save_file` imports intact; their unrelated callers still need them.

The function should have this shape:

```python
def load_input_scales(path: str) -> dict:
    """Load input scales from JSON or safetensors file.

    Args:
        path: Path to JSON file or safetensors model with .input_scale tensors

    Returns:
        Dict mapping layer base names to input_scale values (float)
    """
    if path.endswith(".json"):
        with open(path) as f:
            return json.load(f)
    elif path.endswith(".safetensors"):
        scales = {}
        with UnifiedSafetensorsLoader(path, low_memory=True) as loader:
            for key in loader.keys():
                if key.endswith(".input_scale"):
                    base = key.rsplit(".input_scale", 1)[0]
                    scales[base] = loader.get_tensor(key).item()
        return scales
    else:
        raise ValueError(f"Unsupported input scales format: {path}. Use .json or .safetensors")
```

Do not route this through `stream_work_units`: the helper already knows the complete key list from the header, each matching tensor is an independent one-key targeted read, and adding work-unit machinery would broaden both behavior and scope.

## Preserved contract

| Observable | Required result after the change |
|---|---|
| JSON path | Byte-for-byte same branch: platform-default text open and unvalidated `json.load` result returned unchanged. |
| Format selection | Continue using case-sensitive string `endswith`; unsupported paths retain the exact existing `ValueError` text. |
| Safetensors selection | Visit keys in `loader.keys()` order, accept only the exact case-sensitive `.input_scale` suffix, and strip only its final occurrence. |
| Values | Continue calling `.item()` exactly once for each selected tensor. Preserve Python scalar dtype, accept any one-element shape, and let empty or multi-element tensors fail. Do not cast or validate. |
| Empty match set | Return `{}` without reading any tensor data. |
| Result order | Insert matching entries in loader key order; do not sort or prebuild a set. |
| Errors | Catch nothing. Header/open/read/dtype/materialization and `.item()` errors escape; no partial mapping is returned. The context manager must still close the loader on every exit. |
| Output | Do not add progress or informational stdout. The sole caller remains responsible for its existing `Loaded ... input scales` success line. |
| Caller/API | Keep the function name, `path: str` parameter, `-> dict` annotation, docstring, and returned shapes unchanged. Do not change `run_conversion`, argument parsing, or NVFP4 plumbing. |

Malformed-file exception wording is implementation-owned by the selected loader, just as it was implementation-owned by safetensors before; the contract is propagation rather than translation into a new project exception.

## Memory and lifetime

`low_memory=True` loads the safetensors header and key metadata only. `get_tensor` is invoked exclusively inside the suffix condition, so non-scale model tensors are never materialized. Each selected tensor is reduced immediately with `.item()` and is not retained in the result. Excluding Python/header metadata, peak tensor memory is therefore bounded by the largest single matching tensor, not total checkpoint size. If no scale key exists, UEL never needs to open the data stream. The `with` block closes the lazily opened handle after success or any failure, which is particularly important for Windows file replacement/deletion behavior.

## Focused validation contract

Add focused tests for `load_input_scales`; no conversion suite is required for this isolated read-path change.

| Case | Assertion |
|---|---|
| JSON object and non-object | Existing decoded value is returned unchanged and UEL is not constructed. |
| Mixed safetensors checkpoint | Only `.input_scale` keys appear, base names and insertion order are preserved, and float/integer/bool one-element tensors retain `.item()` results. |
| No matching keys | Returns `{}` and performs zero `get_tensor` calls. |
| Targeted reads | A spy loader records `low_memory is True` and records `get_tensor` calls only for matching keys, never ordinary model weights. |
| Scalar failure | Empty or multi-element matching tensor raises; loader cleanup still occurs and no partial dict is returned. |
| Unsupported suffix | Exact existing `ValueError` type and message remain unchanged. |
| Silence | Direct function invocation produces no new stdout. |

For the spy-loader test, monkeypatch `convert_to_quant.cli.main.UnifiedSafetensorsLoader`, because that is the name resolved by the function. Give the fake loader only the committed surface used here (`__enter__`, `__exit__`, `keys`, and `get_tensor`) so the test also prevents accidental use of eager/preload APIs.

## Scope guard

Do not edit the repository compatibility wrapper, `uel_io.py`, conversion loaders, CLI ordering, dependency bounds, or any other safetensors consumer. This change is a targeted replacement for `cli.main.load_input_scales` only.
