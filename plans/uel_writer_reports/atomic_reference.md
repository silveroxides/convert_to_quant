# Atomic UEL writer reference

## Reference contract

Source inspected: `nodes/uel_io.py` at commit `9ef1b49` in the supplied reference checkout.

`atomic_uel_writer(output_path: str, metadata: dict | None = None)` is decorated with `@contextmanager` and has this exact lifecycle:

1. Resolve the destination directory as `os.path.dirname(output_path) or "."` and create it with `os.makedirs(..., exist_ok=True)`.
2. Build a unique, colocated temporary path as `.<destination basename>.<uuid.uuid4().hex>.tmp` in that directory.
3. Enter `IncrementalSafetensorsWriter(temporary, metadata=metadata or {}, max_workers=1)` and yield that writer to the caller.
4. Let the incremental writer context exit and finalize successfully before calling `os.replace(temporary, output_path)`.
5. In a `finally` block, remove the temporary path if it still exists.

Practical consequences:

- The destination name is not exposed until writer finalization succeeds. A pre-existing destination remains untouched when writer entry, writing, or finalization fails.
- The temporary file is on the destination filesystem, which is required for the intended atomic rename/replace behavior. A successful replace overwrites an existing destination.
- Cleanup runs after success, writer failure, or replace failure. Exceptions propagate; cleanup itself is not suppressed, so an `os.remove` failure can replace an earlier exception.
- `None` and an empty/falsy metadata dictionary are normalized to a new empty dictionary; a non-empty dictionary is passed through. The worker count is deliberately fixed at one.
- This provides atomic namespace publication, not an `fsync` durability guarantee. It adds no destination lock; concurrent successful writers use distinct temporary names and the last successful `os.replace` wins.
- Directory creation occurs before the `try/finally`, so a directory-creation failure simply propagates and creates no temporary artifact.

## Current `save_file` shapes

There are 15 production `safetensors.torch.save_file` calls. Their argument shapes, rather than their individual conversion algorithms, determine the minimal adapter surface.

| Shape | Count | Current examples | Adapter input |
|---|---:|---|---|
| Metadata omitted | 6 | CLI/calibration outputs, FP8 calibration cache, and three LoRA outputs | `metadata=None` |
| Conditional `**save_kwargs` | 6 | Comfy utility, format migration, FP8, INT8, and two legacy paths | `save_kwargs.get("metadata")` |
| Explicit optional metadata | 2 | MXFP8 and NVFP4 primary outputs | Pass the existing dictionary-or-`None` value |
| Explicit metadata | 1 | Hybrid MXFP8 primary output | Pass the existing metadata dictionary |

Most primary output paths already create their parent directory before `save_file`; retaining those calls is harmless but redundant with the reference helper. The auxiliary LoRA saves do not perform a separate adjacent directory creation, so the helper's own parent creation must not be removed. The FP8 calibration-cache path relies on its cache-directory setup elsewhere.

## Minimal adaptation constraints

- Preserve the helper as a generator context manager. The replace must remain after the inner `IncrementalSafetensorsWriter` context exits; replacing while the writer is open would publish an incomplete artifact.
- Keep the temporary file in the destination directory and retain unconditional best-effort-by-existence cleanup in `finally`. Do not substitute a default system temporary directory or a copy/move sequence.
- Preserve `metadata or {}` and `max_workers=1` unless an intentional format/parallelism change is separately specified and tested.
- Treat `atomic_uel_writer` as an incremental-writer API, not as a drop-in replacement for `save_file(tensors, path, ...)`. It yields a writer object and does not yield its temporary filename, so nesting an existing `save_file` call inside it cannot implement the reference contract.
- For a new UEL incremental path, call it as `with atomic_uel_writer(output_path, metadata) as writer:` and perform all tensor writes through the yielded writer.
- If the existing materialized tensor-dictionary paths also need atomic publication, add a separate one-shot wrapper that calls `save_file(tensors, temporary, metadata=...)` and then uses the same colocated-temp, `os.replace`, and `finally` cleanup lifecycle. Do not force those calls through the incremental-writer context merely to share a name.
- Preserve all current metadata choices when adapting call sites. In particular, do not drop existing source metadata or manufacture metadata for the six calls that currently omit it.
- Required imports for a direct copy of the reference helper are `contextmanager`, `os`, `uuid`, and the repository's selected `IncrementalSafetensorsWriter` implementation. The writer dependency and its tensor-write/finalization API must be resolved before production integration; the atomic wrapper alone does not define that API.
