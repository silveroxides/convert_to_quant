"""Small, tested UnifiedEfficientLoader I/O primitives."""

from contextlib import contextmanager
import os
import tempfile

from unifiedefficientloader import IncrementalSafetensorsWriter


class UELAtomicCleanupError(RuntimeError):
    """Raised when an atomic writer's temporary resources cannot be cleaned."""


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
