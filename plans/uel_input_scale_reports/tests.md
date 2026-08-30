# Focused tests for UEL input-scale loading

Add one new test module, `tests/test_uel_input_scales.py`, importing only
`convert_to_quant.cli.main.load_input_scales` plus the UEL-backed
`UnifiedSafetensorsLoader`. Keep this at two tests. There is no reason to run
the CLI, a converter, or a writer workflow for this checkpoint.

## Shared recording loader

Define a tiny test-only subclass of `UnifiedSafetensorsLoader` and monkeypatch
the loader name used by `convert_to_quant.cli.main`.

- Record constructor arguments, every `get_tensor(key)` call, every
  `metadata()` call, and every `close()` call.
- Delegate construction, tensor reads, and closing to the real loader so the
  test still exercises UEL against an actual safetensors file.
- Make `metadata()` raise `AssertionError`. Header metadata is not an input to
  this function, so any metadata access is immediately visible.
- Retain the constructed instance for post-call lifecycle assertions.

The constructor assertion must be exact enough to distinguish the migration:
the path is the supplied path and `low_memory=True`. This is what makes
`get_tensor` a targeted read; using the loader's default eager mode would make
the per-key call assertions misleading.

## Minimal test matrix

| Test | Fixture and action | Required assertions |
|---|---|---|
| `test_load_input_scales_targets_matching_tensors_and_closes` | Save a real file containing `block.float.input_scale = torch.tensor(0.25, dtype=torch.float32)`, `block.int.input_scale = torch.tensor([7], dtype=torch.int64)`, `block.bool.input_scale = torch.tensor(True)`, and a multi-element `unrelated.weight`. Give the file nonempty header metadata, including a deliberately input-scale-looking metadata value. Call `load_input_scales`. | The result is exactly `{"block.bool": True, "block.float": 0.25, "block.int": 7}` (use binary-exact float values); additionally assert `type(...) is bool/float/int` so no float coercion is introduced. `get_tensor` was called once for each of the three matching tensor keys and never for `unrelated.weight`. `metadata()` was never called. The loader was constructed with `low_memory=True`, `close()` ran exactly once, and the retained loader has no open source handle after return. The rank-1 singleton integer pins the existing rule that one element, rather than rank zero or floating dtype, is the scalar requirement. |
| `test_load_input_scales_preserves_item_error_and_closes` | Save `bad.input_scale = torch.tensor([1.0, 2.0])` plus an unrelated tensor, then call through the same recording loader. | Assert `RuntimeError` with `a Tensor with 2 elements cannot be converted to Scalar`, matching the current direct `.item()` failure rather than replacing it with new validation or a wrapped exception. Assert the only requested key was `bad.input_scale`, metadata was not accessed, `close()` ran exactly once despite the exception, and the retained loader has no open source handle. |

Compare requested keys as a set (and assert the call count separately), because
the contract preserves the loader's key iteration order rather than imposing a
new sort order. Use `try/finally` inside the recording `close()` override so
the close counter remains useful without weakening real cleanup.

`close()` is the relevant release assertion here. In low-memory, CPU-only UEL
reads are not retained in the eager tensor cache and `direct_gpu` is false, so
requiring `mark_processed()` would prescribe an unnecessary implementation
detail without proving additional release behavior. On Windows, an optional
final `path.unlink()` after each assertion can provide a practical second check
that the file handle was released.

## Before/after signal

On the pre-migration implementation, the semantic mapping and `.item()` error
are the baseline, but the recording UEL is never constructed; therefore the
targeted-loader and lifecycle assertions fail. After migration, all assertions
must pass without relaxing the old mapping, Python scalar types, exception
type/message, suffix stripping, or metadata independence.

Run only:

```text
pytest -q tests/test_uel_input_scales.py
```

Do not add JSON, argument-parser, conversion, saving, or broad CLI tests in this
checkpoint; those paths are untouched and would dilute the targeted-read
regression signal.
