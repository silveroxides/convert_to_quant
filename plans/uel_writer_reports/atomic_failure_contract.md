# UEL 0.5.2 atomic-writer failure contract

## Inspected implementation

This report is limited to the installed `unifiedefficientloader==0.5.2`
implementation of `IncrementalSafetensorsWriter` in
`unifiedefficientloader/incremental_writer.py`.

## Writer lifecycle findings

| Path | Installed behavior | Consequence for an atomic wrapper |
|---|---|---|
| `__enter__` succeeds | Creates the destination parent, opens the supplied path with `"wb"`, writes the eight-byte reserved-header length, seeks past the reserved header, and creates a `ThreadPoolExecutor`. | Never give it the real destination path. Opening truncates immediately and the file is invalid until exit finalizes the header. |
| Body succeeds and workers succeed | `__exit__` shuts down the executor with `wait=True`, calls every future's `result()`, finalizes the header, then closes the file. | `os.replace` may run only after this entire exit path returns normally. |
| Body raises | `__exit__` still waits for all workers. Worker exceptions are logged but not substituted for the active body exception. Header finalization is skipped, the file is closed, and `__exit__` implicitly returns `None`, so the body exception propagates. | Delete the temporary file; never publish it. |
| Background worker raises after a successful body | `__exit__` waits for workers and then re-raises the first failed future. The raise occurs before header finalization and before the ordinary file-close block. `_executor` has already been set to `None`, but `_file` can remain open. | Defensively close `_file` before unlinking, especially on Windows. Delete the unfinalized temporary file and preserve the destination. |
| `_finalize_header()` raises | The main known case is a JSON header larger than `max_header_bytes`; serialization or file I/O can also fail. The exception occurs before the ordinary file-close block, so `_file` can remain open. | Defensively close `_file`, delete the temporary file, and preserve the destination. |
| `__enter__` raises partway through | There is no context-manager exit call. If failure occurs after `open()`, `_file` can remain open; executor creation can also fail after the file has been opened and positioned. | Keep the writer object available to outer cleanup and close any resources it acquired before deleting the temporary file. |
| Publication fails | This happens outside UEL, after successful writer finalization and close. | Delete the still-adjacent temporary file. A pre-existing destination must remain untouched. |

`_finalize_header()` is not a standalone public commit operation. It serializes
and pads the manifest, seeks to byte 8, and writes the reserved header, but does
not flush, close, or synchronize the file. The complete success boundary is a
normal return from `IncrementalSafetensorsWriter.__exit__`, not merely a return
from the body that queued writes.

## Minimal adjacent-temp atomic wrapper

The shared helper should implement this order:

1. Resolve the destination's parent (using `.` for a bare relative filename)
   and create the parent directory if needed.
2. Create a collision-safe temporary file in that exact parent directory, for
   example with `tempfile.mkstemp`. Close the returned `mkstemp` descriptor
   immediately so UEL can reopen the path with `"wb"` on Windows.
3. Construct `IncrementalSafetensorsWriter(temp_path, metadata=metadata, ...)`
   and yield/use it through its context manager.
4. Treat normal return from the writer's `with` statement as the only
   successful-finalization signal.
5. Run defensive resource cleanup even when `__enter__` or `__exit__` raised:
   shut down a still-present executor with `wait=True`, then close a
   still-present `_file`, and clear those attributes. This necessarily relies
   on UEL 0.5.2 private attributes because its failure paths expose no public
   `close()` method.
6. Only after the writer is finalized and all handles are closed, publish with
   `os.replace(temp_path, destination)`. Because the temporary file is adjacent,
   the rename stays on the same filesystem and replaces an existing destination
   atomically when the call succeeds.
7. In an outer `finally`, if publication did not succeed, first repeat the
   idempotent defensive close and then unlink the temporary path if it exists.

The helper must pass metadata through unchanged and must not rewrite, reload,
or reserialize tensor values. It should expose the UEL writer itself so callers
use its existing `write`, `write_batch`, or `write_dict` methods.

## Windows cleanup and failure requirements

- Never call `os.replace` or unlink while UEL's file handle or worker executor
  may still be active. Windows commonly rejects replacement/deletion of an open
  file rather than using POSIX-style unlink semantics.
- Cleanup order is executor join, file close, then unlink. Joining first prevents
  a worker from seeking or writing through a handle that cleanup has closed.
- Cleanup must cover partial `__enter__`, body exceptions, worker exceptions,
  header-finalization exceptions, `os.replace` exceptions, and interruption
  anywhere after temporary creation.
- A cleanup failure must not be reported as conversion success. Preserve the
  original exception in chaining/context and include the surviving temporary
  path in the cleanup error so it can be recovered manually.
- The destination path is never opened by UEL. Therefore every failure before
  successful `os.replace` leaves an existing destination byte-for-byte intact.
- Successful replacement leaves no temporary file because the rename consumes
  it; failed paths must unlink it after handles close.

## Atomicity boundary and non-goals

This contract provides failure atomicity for ordinary process-level errors:
readers see either the previous destination or the completely finalized new
file. UEL closes the file, which flushes Python buffers, but it does not call
`fsync`; `os.replace` also does not make the parent directory durable by itself.
Power-loss durability would require a separate, explicit file/directory sync
policy and is not implied by this minimal wrapper.

