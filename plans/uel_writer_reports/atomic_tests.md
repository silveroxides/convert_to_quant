# Minimal atomic UEL writer tests

Add these four tests to `tests/test_uel_io.py`. They assume the shared context
manager is `uel_io.atomic_uel_writer(output_path, metadata=None)` and the
optional iterable convenience API remains
`uel_io.write_safetensors_atomic(items, output_path, metadata=None)`.

```python
class FinalizationFailure(RuntimeError):
    pass


def _adjacent_temps(output: Path) -> list[Path]:
    return list(output.parent.glob(f".{output.name}.*.tmp"))


def test_atomic_writer_roundtrips_tensors_and_metadata(tmp_path):
    output = tmp_path / "output.safetensors"
    output.write_bytes(b"old destination")
    metadata = {"format": "test", "source": "exact"}
    expected = {
        "float": torch.tensor([[1.25, -2.5]], dtype=torch.float32),
        "integer": torch.tensor([1, -3, 7], dtype=torch.int64),
    }

    with uel_io.atomic_uel_writer(str(output), metadata) as writer:
        writer.write_batch(list(expected.items()))
        assert output.read_bytes() == b"old destination"

    actual = load_file(output)
    assert set(actual) == set(expected)
    for name, tensor in expected.items():
        assert actual[name].dtype == tensor.dtype
        assert torch.equal(actual[name], tensor)
    with safe_open(output, framework="pt", device="cpu") as handle:
        assert handle.metadata() == metadata
    assert metadata == {"format": "test", "source": "exact"}
    assert _adjacent_temps(output) == []


def test_atomic_writer_preserves_destination_on_body_failure(tmp_path):
    output = tmp_path / "output.safetensors"
    original = b"existing destination bytes"
    output.write_bytes(original)

    with pytest.raises(RuntimeError, match="planned body failure"):
        with uel_io.atomic_uel_writer(str(output)) as writer:
            writer.write("new", torch.tensor([2.0]))
            raise RuntimeError("planned body failure")

    assert output.read_bytes() == original
    assert _adjacent_temps(output) == []


def test_atomic_writer_closes_before_cleanup_on_finalization_failure(
    tmp_path, monkeypatch
):
    output = tmp_path / "output.safetensors"
    original = b"existing destination bytes"
    output.write_bytes(original)
    failure = FinalizationFailure("planned finalization failure")
    finalized_writers = []

    def fail_finalization(writer):
        finalized_writers.append(writer)
        raise failure

    real_remove = uel_io.os.remove
    cleanup_observations = []

    def assert_closed_then_remove(path):
        active_writer = finalized_writers[-1]
        cleanup_observations.append(
            active_writer._file is None or active_writer._file.closed
        )
        real_remove(path)

    monkeypatch.setattr(
        uel_io.IncrementalSafetensorsWriter,
        "_finalize_header",
        fail_finalization,
    )
    monkeypatch.setattr(uel_io.os, "remove", assert_closed_then_remove)

    with pytest.raises(FinalizationFailure) as caught:
        with uel_io.atomic_uel_writer(str(output)) as writer:
            writer.write("new", torch.tensor([2.0]))

    assert caught.value is failure
    assert cleanup_observations == [True]
    assert finalized_writers[0]._file is None or finalized_writers[0]._file.closed
    assert output.read_bytes() == original
    assert _adjacent_temps(output) == []


def test_write_safetensors_atomic_rejects_duplicate_names_without_publication(
    tmp_path,
):
    output = tmp_path / "output.safetensors"

    with pytest.raises(ValueError, match="already been written"):
        uel_io.write_safetensors_atomic(
            [
                ("duplicate", torch.tensor([1])),
                ("duplicate", torch.tensor([2])),
            ],
            str(output),
        )

    assert not output.exists()
    assert _adjacent_temps(output) == []
```

Required imports are `Path`, `pytest`, `torch`, `safe_open`, `load_file`, and
`convert_to_quant.utils.uel_io as uel_io`. The private `_finalize_header` and
`_file` accesses in the third test are intentional: UEL 0.5.2 has no public
failure-finalization hook or close method, and this is the smallest test that
proves Windows-safe close-before-unlink ordering while also ensuring the
original finalization exception is not masked. Omit only the fourth test if the
iterable convenience API is not added; duplicate rejection is already UEL's
`writer.write` contract.
