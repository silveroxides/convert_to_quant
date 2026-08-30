"""Small, tested UnifiedEfficientLoader I/O primitives."""

from contextlib import contextmanager
import os
import sys
import tempfile

from unifiedefficientloader import IncrementalSafetensorsWriter


class UELAtomicCleanupError(RuntimeError):
    """Raised when an atomic writer's temporary resources cannot be cleaned."""


class UELStreamCleanupError(RuntimeError):
    """Raised when source release fails during streamed work cleanup."""


def _close_writer_resources(writer: IncrementalSafetensorsWriter) -> list[BaseException]:
    """Attempt every UEL cleanup stage and return any failures."""
    errors = []
    executor = getattr(writer, "_executor", None)
    if executor is not None:
        try:
            executor.shutdown(wait=True)
        except BaseException as error:
            errors.append(error)
        finally:
            writer._executor = None

    file = getattr(writer, "_file", None)
    if file is not None:
        try:
            file.close()
        except BaseException as error:
            errors.append(error)
        finally:
            writer._file = None
    return errors


@contextmanager
def atomic_uel_writer(
    output_path: str,
    metadata: dict | None = None,
):
    """Yield an incremental writer and atomically publish it on success."""
    output_path = os.fspath(output_path)
    output_dir = os.path.dirname(output_path) or "."
    os.makedirs(output_dir, exist_ok=True)
    descriptor = None
    temporary = None
    writer = None
    primary_error = None
    try:
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{os.path.basename(output_path)}.",
            suffix=".tmp",
            dir=output_dir,
        )
        os.close(descriptor)
        descriptor = None
        writer = IncrementalSafetensorsWriter(
            temporary,
            metadata=metadata or {},
            max_workers=1,
        )
        with writer as active_writer:
            yield active_writer
        close_errors = _close_writer_resources(writer)
        if close_errors:
            raise UELAtomicCleanupError(
                f"Writer cleanup failed for temporary output: {temporary}"
            ) from close_errors[0]
        os.replace(temporary, output_path)
    except BaseException as error:
        primary_error = error
        raise
    finally:
        cleanup_errors = []
        if writer is not None:
            cleanup_errors.extend(_close_writer_resources(writer))
        if descriptor is not None:
            try:
                os.close(descriptor)
            except BaseException as error:
                cleanup_errors.append(error)
        if temporary is not None and os.path.exists(temporary):
            try:
                os.remove(temporary)
            except BaseException as error:
                cleanup_errors.append(error)
        if cleanup_errors:
            if temporary is not None and os.path.exists(temporary):
                message = f"Failed to clean temporary output; recover it at: {temporary}"
            else:
                message = "Temporary output was removed, but writer resource cleanup failed"
            cleanup_error = UELAtomicCleanupError(message)
            if primary_error is not None:
                raise cleanup_error from primary_error
            raise cleanup_error from cleanup_errors[0]


def _load_unit_source(handler, keys, *, pin_memory):
    """Load and fully close one source stream before exposing its tensors."""
    keys = tuple(keys)
    if not keys:
        return [], []
    if not handler.low_memory:
        yielded = []
        consumed = []
        try:
            for key in keys:
                tensor = handler.get_tensor(key)
                consumed.append(key)
                yielded.append((key, tensor))
            return yielded, consumed
        except BaseException as error:
            release_errors = _release_source_keys(handler, consumed)
            if release_errors:
                raise UELStreamCleanupError(
                    "Source release failed while handling a preload error"
                ) from error
            raise

    stream = handler.async_stream(
        keys=list(keys),
        batch_size=1,
        prefetch_batches=1,
        pin_memory=pin_memory,
    )
    yielded = []
    consumed = []
    position = 0
    protocol_error = None
    primary_error = None
    close_error = None
    try:
        for batch in stream:
            for yielded_key, tensor in batch:
                consumed.append(yielded_key)
                if position >= len(keys):
                    protocol_error = RuntimeError(
                        f"Async stream yielded unplanned key '{yielded_key}'"
                    )
                    continue
                expected_key = keys[position]
                position += 1
                if yielded_key != expected_key:
                    protocol_error = RuntimeError(
                        f"Async stream order mismatch: expected '{expected_key}', "
                        f"received '{yielded_key}'"
                    )
                    continue
                yielded.append((yielded_key, tensor))
        if protocol_error is None and position != len(keys):
            protocol_error = RuntimeError(
                f"Async stream ended after {position} of {len(keys)} planned keys"
            )
        if protocol_error is not None:
            raise protocol_error
    except BaseException as error:
        primary_error = error
    finally:
        close = getattr(stream, "close", None)
        if close is not None:
            try:
                close()
            except BaseException as error:
                close_error = error

    if primary_error is not None or close_error is not None:
        release_errors = _release_source_keys(handler, consumed)
        if primary_error is not None and (close_error is not None or release_errors):
            raise UELStreamCleanupError(
                "Stream cleanup failed while handling another stream error"
            ) from primary_error
        if primary_error is not None:
            raise primary_error
        if release_errors:
            raise UELStreamCleanupError("Source release failed after stream close") from close_error
        raise close_error
    return yielded, consumed


def _release_source_keys(handler, keys):
    errors = []
    for key in keys:
        try:
            handler.mark_processed(key)
        except BaseException as error:
            errors.append(error)
    return errors


def _iter_work_units(handlers, work_units, *, pin_memory):
    """Yield fully loaded logical units and release every consumed source key."""
    work_units = tuple(work_units)
    for logical_key, entries in work_units:
        loaded = {}
        consumed = []
        try:
            for source, keys in entries.items():
                source_items, source_consumed = _load_unit_source(
                    handlers[source], keys, pin_memory=pin_memory
                )
                consumed.extend((source, key) for key in source_consumed)
                loaded.update(
                    ((source, key), tensor) for key, tensor in source_items
                )
            yield logical_key, loaded
        finally:
            active_error = sys.exc_info()[1]
            loaded.clear()
            release_errors = []
            for source, key in consumed:
                release_errors.extend(
                    _release_source_keys(handlers[source], [key])
                )
            if release_errors:
                if active_error is not None:
                    raise UELStreamCleanupError(
                        "Source release failed while handling another stream error"
                    ) from active_error
                raise release_errors[0]


@contextmanager
def stream_work_units(handlers, work_units, *, pin_memory=False):
    """Own a bounded logical-unit iterator and close it on every exit path."""
    iterator = _iter_work_units(
        handlers, work_units, pin_memory=pin_memory
    )
    try:
        yield iterator
    finally:
        iterator.close()
