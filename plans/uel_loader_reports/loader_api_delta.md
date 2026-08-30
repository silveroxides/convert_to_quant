# Loader API/observable-contract delta

## Scope and evidence

Read-only source comparison only; no migration paths or tests were inspected or run.

| Side | Inspected source |
|---|---|
| Existing contract | `HEAD` (`5d2f539477dc398cfdaf39434a287d9d7b80e680`), `convert_to_quant/utils/memory_efficient_loader.py` |
| Candidate implementation | Installed distribution `unifiedefficientloader==0.5.2`, `C:\Users\ishim\AppData\Roaming\Python\Python313\site-packages\unifiedefficientloader\memory_efficient_loader.py` |
| Candidate dependencies relevant to behavior | Installed `unifiedefficientloader/__init__.py`, `tensor_utils.py`, and `logging_utils.py` |

## Compatibility findings a wrapper must preserve

| Contract surface | `HEAD` behavior | Installed 0.5.2 behavior | Minimal-wrapper requirement |
|---|---|---|---|
| Local type identity | The class is `convert_to_quant.utils.memory_efficient_loader.UnifiedSafetensorsLoader`; the compatibility name is the identical class object (`MemoryEfficientSafeOpen is UnifiedSafetensorsLoader`). | A direct re-export has `__module__ == "unifiedefficientloader.memory_efficient_loader"`. Its own two exported names are aliases, but they identify the foreign class. | Define/export a local class under the existing qualified name and bind both local names to that same class. This preserves imports, introspection, and pickle references to the local qualified name. A bare re-export is not exact compatibility. |
| Constructor signature | `(filename: str, low_memory: bool = False)`; a third positional argument or `direct_gpu`/`use_mmap` keyword raises `TypeError`. | `(filename: str, low_memory: bool = False, direct_gpu: bool = False, use_mmap: bool = False)`. | Give the local wrapper the old explicit two-parameter signature if signature/introspection and rejection of formerly invalid calls are part of compatibility. The two old arguments map directly. |
| Low-memory file lifetime | Construction parses the header **and immediately opens and retains** the data file in `_file`. The file stays open until `close()`/context exit. | Construction parses the header but leaves `_file = None`; `get_tensor()` opens it lazily. | Eagerly open/retain the file for `low_memory=True`. This preserves descriptor timing, Windows file-lock behavior, and continued use of the already-open file rather than reopening by pathname. |
| Behavior after `close()` in low-memory mode | `close()` closes and nulls `_file`. A later non-empty `get_tensor()` cannot read and fails when it attempts `self._file.seek(...)` (while header-only methods continue to work). | A later `get_tensor()` sees `_file is None`, silently reopens the path, and succeeds. Thus `close()` is not terminal for reads. | Prevent post-close reopening. Preserve the old closed lifecycle (ideally with an explicit closed guard; exact exception text/type is only necessary if callers assert it). Eager opening alone is insufficient because the installed method will reopen after close. |
| Construction diagnostics | Low-memory construction calls `print("Low-memory mode: found … tensors (streaming)")`. Standard construction calls `print("Loading … tensors from source file...")` and then uses a visible `tqdm` iterator. | Both messages go through package logging (`VERBOSE` for low-memory, `NORMAL` for standard). With the package's unconfigured default logger, those records are suppressed; standard `tqdm` is also disabled because the logger is not enabled for `NORMAL`. Text also differs. | If CLI output is relied on, emit the two old messages on stdout and preserve the standard-mode progress behavior instead of delegating diagnostic policy to UEL logging. |
| `tqdm` absence in standard mode | `from tqdm import tqdm` is unconditional in the standard branch, so standard construction fails with `ImportError` when `tqdm` is unavailable (after printing the loading message). | `ImportError` is caught and loading continues without a progress bar. | Preserve this only if dependency-failure behavior is contractual; otherwise document it as an intentional compatibility widening. It is a concrete observable difference. |
| `safetensors` dependency timing | `torch` and `safetensors.safe_open` are imported when the local module is imported; missing `safetensors` makes the import fail immediately. | Package import pre-checks `torch` only. `safe_open` is resolved by `_ensure_safetensors()` when a loader is constructed. | If import-time failure is relied on, import/validate `safetensors` in the wrapper module. Otherwise this is a safe delay but not an exact re-export contract. |
| Low-memory dtype acceptance/failure | Private conversion accepts `F64`, `F32`, `F16`, `BF16`, signed integers, `U8`, `BOOL`, and available `F8_E5M2`/`F8_E4M3`. Unsupported values raise `ValueError("Unsupported dtype: …")`; unavailable float8 has the same or the float8-specific error. | Shared conversion additionally accepts `C64` and available `U16`/`U32`/`U64`; its failure text is `Unsupported or unavailable dtype: …`. | For strict malformed/extended-header compatibility, validate against the old dtype set and retain old failures before delegating. For ordinary files using the old supported set, tensor dtype/shape behavior is compatible and no shim is needed. |
| Public method annotations/introspection | `get_tensor` has a concrete `torch.Tensor` return annotation because `torch` is eagerly imported. | `get_tensor` exposes the string annotation `'torch.Tensor'`. | A locally declared forwarding method restores the old signature/annotation if consumers inspect raw `__annotations__`; `typing.get_type_hints` otherwise resolves equivalent meaning. |

## Compatible old surface (no wrapper logic needed)

For calls valid under `HEAD`, the installed implementation retains `__enter__`, `__exit__`, `close`, `keys`, `metadata`, `get_shape`, `get_ndim`, `get_tensor`, and `mark_processed` with the same argument shapes and the same normal tensor results. Missing-key behavior is also equivalent: low-memory paths explicitly raise `KeyError("Tensor '<key>' not found in file")`, while standard paths propagate dictionary `KeyError`. Standard-mode `mark_processed` deletes the cached tensor and runs `gc.collect()` in both implementations.

UEL 0.5.2 adds `get_dtype`, `load_all`, `async_stream`, pickling hooks, mmap/direct-GPU options, and extra instance state. Those additions do not break an existing valid caller, so a minimal compatibility wrapper need not reproduce or hide them unless exact surface enumeration is required.

## Unresolved risks

- No runtime probe was performed for Windows rename/delete locking or post-close exception details; the lifecycle differences above follow directly from the two source paths.
- Private local helpers `_get_torch_dtype` and `_convert_float8` do not exist on the installed class. They were excluded from the required public contract, but external code that imported/called underscored helpers would need explicit shims.
- Exact stdout/stderr capture behavior can also depend on application logging and `tqdm` configuration. The default divergence is source-confirmed; application-specific handler behavior was not inspected.
- Pickle compatibility across an already persisted local-class instance was not executed. A bare foreign-class re-export necessarily changes the qualified class reference; a real local wrapper class avoids that identity change, although its state-restoration behavior should be checked if persisted loader objects exist.
