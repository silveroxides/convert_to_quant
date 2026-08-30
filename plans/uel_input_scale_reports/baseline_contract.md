# `load_input_scales` baseline contract (HEAD)

Source inspected: `convert_to_quant/cli/main.py` at HEAD, limited to `load_input_scales`, its sole direct caller in `run_conversion`, the CLI declaration needed to identify that call path, and direct/focused test references.

## Loader behavior

| Input/path condition | Exact behavior |
|---|---|
| `path.endswith(".json")` | Opens the path with `open(path)` using the platform/default text encoding and passes the file directly to `json.load`. The decoded value is returned unchanged. Despite the `-> dict` annotation and docstring, there is no top-level mapping check, key check, value check, float conversion, or copy. JSON object member order is retained by the normal Python decoder/dict behavior; duplicate object names have the decoder's normal last-value-wins behavior. |
| `path.endswith(".safetensors")` | Opens with `safe_open(path, framework="pt")`. Iterates `f.keys()` once and considers only keys whose names end exactly and case-sensitively with `.input_scale`. For each match it removes the final suffix with `key.rsplit(".input_scale", 1)[0]`, reads the tensor, calls `.item()`, and inserts that Python scalar under the stripped base name. Nonmatching tensors are silently ignored. No matching tensors produces `{}`. The returned dict's insertion order is the order in which matching keys are yielded by `f.keys()`; the loader does not independently sort them. |
| Any other suffix | Raises `ValueError` with exactly `Unsupported input scales format: {path}. Use .json or .safetensors`. Suffix matching is case-sensitive, so `.JSON`, `.SAFETENSORS`, extensionless paths, and trailing characters are unsupported. |

Dispatch is based only on the path string suffix, not file contents. A non-string/path-like object without a compatible `endswith` method fails before format handling; the type annotation promises `str` but runtime validation is absent.

## Values, dtypes, and scalar assumptions

- JSON values are not normalized. A mapping may contain floats, integers, strings, booleans, nulls, lists, nested objects, or any other result accepted by `json.load`; a non-object JSON document is also returned as-is.
- Safetensors values must be tensors for which PyTorch `.item()` succeeds: in practice, a tensor containing exactly one element (a rank-0 tensor is not specifically required). Multi-element and zero-element tensors fail at `.item()`.
- There is no safetensors dtype restriction or float cast. `.item()` returns the dtype's corresponding Python scalar (for example, float, int, bool, or complex), even though the docstring describes float values.
- Base names are literal. A key named `.input_scale` yields the empty-string base; there is no layer-name validation.

## Errors and partial results

The loader catches nothing. File-open errors, permission errors, text-decoding errors, `json.JSONDecodeError`, safetensors header/data errors, framework/tensor materialization errors, and `.item()` scalar-conversion errors propagate to the caller. If safetensors processing fails after earlier keys were inserted, no partial dict is returned.

The loader itself does not test existence. Its sole caller performs an existence-only check first; directories or otherwise unreadable existing paths pass that check and then fail during loading.

## Sole direct caller and ordering

`run_conversion(args)` calls the loader only when all of the following hold:

1. `args.nvfp4` is true.
2. Neither `args.custom_type` nor `args.fallback` is set (`needs_mixing` is false), selecting the dedicated NVFP4 workflow.
3. `args.input_scales_path` is truthy.

The relevant execution order is:

1. Default the output path if needed.
2. Check that the model input exists; on failure print `Error: Input file not found: {args.input}` and return.
3. Reject an input/output absolute-path match; print `Error: Output file cannot be same as input.` and return.
4. Compute and print the seed.
5. Validate/extract filter flags.
6. Initialize `input_scales = None`.
7. If an input-scales path is truthy, check `os.path.exists`. If absent, print `Error: Input scales file not found: {path}` and return without calling the loader.
8. Load. On success print `Loaded {len(input_scales)} input scales from: {path}`.
9. Pass the returned value unchanged as `input_scales=input_scales` to `convert_to_nvfp4`.

There is no caller-side exception handling or shape/type/content validation. Consequently, loader exceptions escape `run_conversion`. The success print itself assumes the returned JSON value supports `len()`; JSON numbers, booleans, and null therefore fail there, while other sized non-dicts can reach `convert_to_nvfp4` unchanged.

## Scope constraints and test coverage

- The CLI accepts `--input-scales` and `--input_scales`, stores it as `input_scales_path`, and advertises only `.json` and `.safetensors`.
- When NVFP4 uses `custom_type` or `fallback`, execution takes the unified mixed-format path and does not call `load_input_scales`; there is no other reference that consumes `input_scales_path`. Non-NVFP4 paths likewise do not call it.
- There are no other direct callers of `load_input_scales` in HEAD.
- There are no direct or focused Python tests referring to `load_input_scales`, `input_scales_path`, either CLI spelling, or its load/error messages. The behaviors and edge cases above are therefore implementation-observed, not test-pinned.
