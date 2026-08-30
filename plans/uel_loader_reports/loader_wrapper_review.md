# Loader wrapper review

## Scope

Reviewed only the current working-tree diff for
`convert_to_quant/utils/memory_efficient_loader.py` against `HEAD`, and the
installed `unifiedefficientloader` 0.5.2 implementation that the wrapper
subclasses. This was a static contract review; no tests were run and no
production code was changed.

## Conclusion

The wrapper preserves the important legacy mechanics: its two-argument
constructor signature, eager low-memory file handle, terminal low-memory
`close()` behavior for valid keys, standard-mode cache release, restricted
legacy dtype set, float8 conversion behavior, and alias identity. One concrete
error-precedence regression remains. Console/progress behavior is also no
longer compatible, and inheritance exposes several UEL-only operations that
the legacy class did not have.

| Priority | Location | Finding | Recommended action |
|---|---|---|---|
| P1 | `get_tensor`, lines 27-32 | After closing a low-memory loader, every key now raises `AttributeError` before key validation. Legacy behavior raised `KeyError("Tensor '<key>' not found in file")` for an unknown key even after close, and raised the `None.seek` `AttributeError` only for a known key. | In the `_closed and low_memory` branch, perform the legacy membership check first, then raise the terminal-handle `AttributeError` for known keys. |
| P2 | Constructor delegation, lines 15-21 | Legacy construction always emitted status output: low-memory mode printed one discovery line, while standard mode printed the loading line and always enabled the `tqdm` progress iterator. UEL 0.5.2 routes these through an unconfigured logger and disables `tqdm` unless INFO logging is enabled; its low-memory messages are VERBOSE and differently worded. In the default logging state, the wrapper is silent. | If stdout/progress output is part of the compatibility target, emit the original messages in the wrapper and restore the original progress policy. Otherwise explicitly narrow the stated compatibility claim to the data-loading API. |
| P3 | Class declaration, line 12 | Subclassing adds observable public surface absent from the legacy class: `get_dtype`, `load_all`, and `async_stream`, plus pickling support through `__getstate__`/`__setstate__`. It also adds `direct_gpu`, `use_mmap`, mmap, and GPU-pool state even though the preserved constructor cannot request those modes. This is additive rather than a normal caller break, but strict reflection/feature-detection and pickling behavior differ. | Accept and document this as intentional UEL exposure, or use a narrow facade/composition wrapper if exact legacy surface is required. Do not duplicate these inherited methods merely to hide them. |

## Detailed evidence

### 1. Closed-loader error precedence

The legacy method checked `key not in self._header` before attempting
`self._file.seek(...)`. Consequently, after `close()`:

- a missing key still produced the explicit legacy `KeyError`; and
- an existing key reached `_file.seek` with `_file is None` and produced
  `AttributeError: 'NoneType' object has no attribute 'seek'`.

The wrapper's `_closed` guard runs before the inherited UEL key check, so the
first case now produces the second case's exception. This is a direct,
externally observable regression and the only data/error-path mismatch found
in the custom compatibility logic.

The smallest contract-preserving shape is:

```python
if self._closed and self.low_memory:
    if key not in self._header:
        raise KeyError(f"Tensor '{key}' not found in file")
    raise AttributeError("'NoneType' object has no attribute 'seek'")
return super().get_tensor(key)
```

### 2. Construction output and progress

In `HEAD`, low-memory construction used `print(...)`, and standard construction
used `print(...)` followed by an unconditional `tqdm(...)`. UEL 0.5.2 instead:

- emits low-memory information at its custom VERBOSE level;
- emits the standard loading line at INFO/NORMAL; and
- sets `disable=not logger.isEnabledFor(INFO)` on `tqdm`.

Importing UEL does not call its `setup_logging()`. Thus, absent application
logging configuration, these records are filtered and the progress bar is
disabled. Applications that captured the legacy output or relied on visible
load progress will observe this change.

UEL also catches `ImportError` for `tqdm` and loads without a progress bar,
whereas the legacy standard path failed at construction if `tqdm` was absent.
That is technically an error-contract change but is a robustness improvement;
reintroducing that failure is not recommended.

### 3. Inherited surface

UEL 0.5.2's class has a wider purpose than the legacy implementation. The
two-argument override correctly blocks constructor use of `direct_gpu` and
`use_mmap`, but inheritance still makes UEL-only methods and state visible.
Most notably, UEL's `__getstate__` drops `_file`, so a low-memory wrapper can be
pickled and later lazily reopen the path; the legacy object ordinarily failed
to pickle because it contained an open file handle. This does not impair
ordinary legacy callers, but it means the docstring's unqualified
"preserving ... original loader API" claim is broader than the actual surface
compatibility.

## Unnecessary-code assessment

No custom compatibility override is presently removable without changing an
identified legacy behavior:

- eager `self._file` opening preserves the legacy lifetime and replacement-path
  semantics that UEL's lazy open changes;
- `_closed` and the `get_tensor` override prevent UEL from reopening after
  `close()`;
- `_deserialize_tensor`, `_get_torch_dtype`, and `_convert_float8` preserve the
  legacy streaming dtype whitelist and its failure messages instead of UEL's
  broader dtype conversion.

Against UEL 0.5.2 specifically, `self._file is None` in the constructor guard
is always true whenever `low_memory` is true. Retaining the guard is still
reasonable defensive code: it avoids leaking/replacing a handle if a future
UEL version restores eager opening. The material unnecessary exposure is the
inherited UEL-only API/state described above, not any of the wrapper's explicit
compatibility branches.

## Suggested disposition

Fix the closed/missing-key precedence before merging. Decide explicitly
whether legacy console output is contractual; the current implementation does
not preserve it. The wider inherited API can remain if this module is intended
to be both a compatibility entry point and an upgrade path, but its
documentation should then say that core legacy behavior is preserved rather
than implying exact surface equivalence.
