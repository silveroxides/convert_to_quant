import os

import pytest
import torch
from safetensors import safe_open

from convert_to_quant.utils.uel_io import UELAtomicCleanupError, atomic_uel_writer


def _temporary_outputs(destination):
    return list(destination.parent.glob(f".{destination.name}.*.tmp"))


def test_atomic_writer_roundtrip(tmp_path):
    destination = tmp_path / "model.safetensors"
    destination.write_bytes(b"old destination")
    tensors = {
        "first": torch.arange(6, dtype=torch.float32).reshape(2, 3),
        "second": torch.tensor([1, 2, 3], dtype=torch.int16),
    }
    metadata = {"format": "pt", "contract": "preserved"}

    with atomic_uel_writer(destination, metadata) as writer:
        writer.write_batch(list(tensors.items()))
        assert destination.read_bytes() == b"old destination"

    with safe_open(destination, framework="pt", device="cpu") as file:
        assert file.metadata() == metadata
        assert set(file.keys()) == set(tensors)
        for key, expected in tensors.items():
            assert torch.equal(file.get_tensor(key), expected)
    assert _temporary_outputs(destination) == []
    assert metadata == {"format": "pt", "contract": "preserved"}


def test_atomic_writer_body_failure_preserves_destination(tmp_path):
    destination = tmp_path / "model.safetensors"
    original = b"existing destination"
    destination.write_bytes(original)

    with pytest.raises(RuntimeError, match="sentinel"):
        with atomic_uel_writer(destination) as writer:
            writer.write("tensor", torch.ones(4))
            raise RuntimeError("sentinel")

    assert destination.read_bytes() == original
    assert _temporary_outputs(destination) == []


def test_atomic_writer_closes_before_finalization_failure_cleanup(
    tmp_path, monkeypatch
):
    destination = tmp_path / "model.safetensors"
    original = b"existing destination"
    destination.write_bytes(original)
    failure = RuntimeError("planned finalization failure")
    failed_writers = []

    def fail_finalization(writer):
        failed_writers.append(writer)
        raise failure

    from convert_to_quant.utils import uel_io

    real_remove = uel_io.os.remove
    cleanup_closed_state = []

    def assert_closed_then_remove(path):
        writer = failed_writers[-1]
        cleanup_closed_state.append(writer._file is None or writer._file.closed)
        real_remove(path)

    monkeypatch.setattr(
        uel_io.IncrementalSafetensorsWriter,
        "_finalize_header",
        fail_finalization,
    )
    monkeypatch.setattr(uel_io.os, "remove", assert_closed_then_remove)

    with pytest.raises(RuntimeError) as caught:
        with atomic_uel_writer(destination) as writer:
            writer.write("tensor", torch.ones(4))

    assert caught.value is failure
    assert cleanup_closed_state == [True]
    assert destination.read_bytes() == original
    assert _temporary_outputs(destination) == []


def test_atomic_writer_worker_failure_cleans_up(tmp_path, monkeypatch):
    destination = tmp_path / "model.safetensors"
    original = b"existing destination"
    destination.write_bytes(original)

    from convert_to_quant.utils import uel_io

    def fail_worker(self, offset, tensor):
        raise RuntimeError("worker failed")

    monkeypatch.setattr(
        uel_io.IncrementalSafetensorsWriter,
        "_worker_write",
        fail_worker,
    )
    active_writers = []
    with pytest.raises(RuntimeError, match="worker failed"):
        with atomic_uel_writer(destination) as writer:
            active_writers.append(writer)
            writer.write("tensor", torch.ones(4))

    assert active_writers[0]._executor is None
    assert active_writers[0]._file is None
    assert destination.read_bytes() == original
    assert _temporary_outputs(destination) == []


def test_atomic_writer_partial_entry_failure_cleans_up(tmp_path, monkeypatch):
    destination = tmp_path / "model.safetensors"
    original = b"existing destination"
    destination.write_bytes(original)

    from convert_to_quant.utils import uel_io

    entered_writers = []
    original_enter = uel_io.IncrementalSafetensorsWriter.__enter__

    def fail_after_enter(writer):
        original_enter(writer)
        entered_writers.append(writer)
        raise RuntimeError("entry failed")

    monkeypatch.setattr(
        uel_io.IncrementalSafetensorsWriter,
        "__enter__",
        fail_after_enter,
    )
    with pytest.raises(RuntimeError, match="entry failed"):
        with atomic_uel_writer(destination):
            pass

    assert entered_writers[0]._executor is None
    assert entered_writers[0]._file is None
    assert destination.read_bytes() == original
    assert _temporary_outputs(destination) == []


def test_atomic_writer_cleanup_failure_chains_original(tmp_path, monkeypatch):
    destination = tmp_path / "model.safetensors"
    destination.write_bytes(b"existing destination")

    from convert_to_quant.utils import uel_io

    monkeypatch.setattr(
        uel_io.os,
        "remove",
        lambda path: (_ for _ in ()).throw(PermissionError("remove failed")),
    )
    with pytest.raises(UELAtomicCleanupError) as caught:
        with atomic_uel_writer(destination):
            raise RuntimeError("body failed")

    assert isinstance(caught.value.__cause__, RuntimeError)
    assert "recover it at" in str(caught.value)
    temporary = str(caught.value).split("recover it at: ", 1)[1]
    assert os.path.exists(temporary)
    os.unlink(temporary)


def test_atomic_writer_reserves_temp_before_writer_construction(
    tmp_path, monkeypatch
):
    destination = tmp_path / "model.safetensors"
    destination.write_bytes(b"existing destination")

    from convert_to_quant.utils import uel_io

    reserved_paths = []
    real_mkstemp = uel_io.tempfile.mkstemp

    def record_reservation(*args, **kwargs):
        descriptor, path = real_mkstemp(*args, **kwargs)
        assert os.path.exists(path)
        reserved_paths.append(path)
        return descriptor, path

    class ConstructionFailure:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("construction failed")

    monkeypatch.setattr(uel_io.tempfile, "mkstemp", record_reservation)
    monkeypatch.setattr(uel_io, "IncrementalSafetensorsWriter", ConstructionFailure)

    with pytest.raises(RuntimeError, match="construction failed"):
        with atomic_uel_writer(destination):
            pass

    assert len(reserved_paths) == 1
    assert not os.path.exists(reserved_paths[0])
    assert destination.read_bytes() == b"existing destination"


def test_atomic_writer_descriptor_close_failure_still_unlinks(
    tmp_path, monkeypatch
):
    destination = tmp_path / "model.safetensors"

    from convert_to_quant.utils import uel_io

    real_close = uel_io.os.close
    close_calls = 0

    def fail_once(descriptor):
        nonlocal close_calls
        close_calls += 1
        if close_calls == 1:
            raise OSError("descriptor close failed")
        real_close(descriptor)

    monkeypatch.setattr(uel_io.os, "close", fail_once)
    with pytest.raises(OSError, match="descriptor close failed"):
        with atomic_uel_writer(destination):
            pass

    assert close_calls == 2
    assert not destination.exists()
    assert _temporary_outputs(destination) == []


def test_atomic_writer_shutdown_failure_still_closes_and_unlinks(
    tmp_path, monkeypatch
):
    destination = tmp_path / "model.safetensors"
    destination.write_bytes(b"existing destination")
    active_writers = []

    with pytest.raises(UELAtomicCleanupError) as caught:
        with atomic_uel_writer(destination) as writer:
            active_writers.append(writer)
            monkeypatch.setattr(
                writer._executor,
                "shutdown",
                lambda wait=True: (_ for _ in ()).throw(
                    RuntimeError("shutdown failed")
                ),
            )
            raise RuntimeError("body failed")

    assert isinstance(caught.value.__cause__, RuntimeError)
    assert "recover it at" not in str(caught.value)
    assert active_writers[0]._executor is None
    assert active_writers[0]._file is None
    assert destination.read_bytes() == b"existing destination"
    assert _temporary_outputs(destination) == []


def test_atomic_writer_file_close_failure_retries_before_unlink(tmp_path):
    destination = tmp_path / "model.safetensors"
    destination.write_bytes(b"existing destination")
    active_writers = []

    class CloseFailure(RuntimeError):
        pass

    class FailCloseOnce:
        def __init__(self, wrapped):
            self.wrapped = wrapped
            self.close_calls = 0

        def __getattr__(self, name):
            return getattr(self.wrapped, name)

        def close(self):
            self.close_calls += 1
            if self.close_calls == 1:
                raise CloseFailure("file close failed")
            self.wrapped.close()

    proxy = None
    with pytest.raises(CloseFailure, match="file close failed") as caught:
        with atomic_uel_writer(destination) as writer:
            active_writers.append(writer)
            proxy = FailCloseOnce(writer._file)
            writer._file = proxy
            raise RuntimeError("body failed")

    assert isinstance(caught.value.__context__, RuntimeError)
    assert proxy.close_calls == 2
    assert proxy.wrapped.closed
    assert active_writers[0]._file is None
    assert destination.read_bytes() == b"existing destination"
    assert _temporary_outputs(destination) == []


def test_atomic_writer_replace_failure_cleans_up(tmp_path, monkeypatch):
    destination = tmp_path / "model.safetensors"
    original = b"existing destination"
    destination.write_bytes(original)

    def fail_replace(source, target):
        assert os.path.dirname(source) == os.path.dirname(os.fspath(target))
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        with atomic_uel_writer(destination) as writer:
            writer.write("tensor", torch.ones(4))

    assert destination.read_bytes() == original
    assert _temporary_outputs(destination) == []
