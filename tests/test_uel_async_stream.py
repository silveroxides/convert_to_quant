import pytest

from convert_to_quant.utils.uel_io import (
    UELStreamCleanupError,
    stream_work_units,
)


class RecordingStream:
    def __init__(self, events, close_error=None):
        self.events = iter(events)
        self.close_calls = 0
        self.close_error = close_error

    def __iter__(self):
        return self

    def __next__(self):
        event = next(self.events)
        if isinstance(event, BaseException):
            raise event
        return event

    def close(self):
        self.close_calls += 1
        if self.close_error is not None:
            raise self.close_error


class RecordingLoader:
    def __init__(
        self,
        tensors,
        *,
        low_memory=True,
        events=None,
        release_error=None,
        close_error=None,
        get_error=None,
    ):
        self.tensors = tensors
        self.low_memory = low_memory
        self.events = events
        self.release_error = release_error
        self.close_error = close_error
        self.get_error = get_error
        self.stream_calls = []
        self.streams = []
        self.get_calls = []
        self.release_calls = []

    def async_stream(self, keys, **kwargs):
        self.stream_calls.append({"keys": keys, **kwargs})
        events = self.events
        if events is None:
            events = [[(key, self.tensors[key])] for key in keys]
        stream = RecordingStream(events, self.close_error)
        self.streams.append(stream)
        return stream

    def get_tensor(self, key):
        self.get_calls.append(key)
        if self.get_error == key:
            raise RuntimeError(f"get failed: {key}")
        return self.tensors[key]

    def mark_processed(self, key):
        self.release_calls.append(key)
        if self.release_error == key:
            raise RuntimeError(f"release failed: {key}")


def _single_unit(keys):
    return [("layer", {"model": keys})]


def test_stream_unit_is_ordered_bounded_released_and_closed():
    tensors = {key: object() for key in ["c", "a", "b"]}
    loader = RecordingLoader(tensors)

    with stream_work_units(
        {"model": loader}, _single_unit(["c", "a", "b"]), pin_memory=True
    ) as units:
        logical_key, loaded = next(units)
        assert logical_key == "layer"
        assert list(loaded) == [
            ("model", "c"),
            ("model", "a"),
            ("model", "b"),
        ]
        assert loaded[("model", "c")] is tensors["c"]
        assert loaded[("model", "a")] is tensors["a"]
        assert loaded[("model", "b")] is tensors["b"]
        with pytest.raises(StopIteration):
            next(units)
    assert loaded == {}
    assert loader.stream_calls == [
        {
            "keys": ["c", "a", "b"],
            "batch_size": 1,
            "prefetch_batches": 1,
            "pin_memory": True,
        }
    ]
    assert loader.release_calls == ["c", "a", "b"]
    assert loader.streams[0].close_calls == 1


def test_stream_order_mismatch_releases_actual_key_and_closes():
    tensors = {"a": object(), "b": object()}
    loader = RecordingLoader(tensors, events=[[("b", tensors["b"])]])

    with pytest.raises(RuntimeError, match="expected 'a', received 'b'"):
        with stream_work_units({"model": loader}, _single_unit(["a"])) as units:
            list(units)

    assert loader.release_calls == ["b"]
    assert loader.streams[0].close_calls == 1


def test_consumer_failure_releases_complete_unit():
    tensors = {"a": object(), "b": object()}
    loader = RecordingLoader(tensors)
    with pytest.raises(RuntimeError, match="consumer failed"):
        with stream_work_units(
            {"model": loader}, _single_unit(["a", "b"])
        ) as units:
            for _, loaded in units:
                assert set(loaded) == {("model", "a"), ("model", "b")}
                raise RuntimeError("consumer failed")

    assert loader.release_calls == ["a", "b"]
    assert loader.streams[0].close_calls == 1


def test_producer_failure_releases_prior_item_and_closes():
    tensors = {"a": object(), "b": object()}
    failure = RuntimeError("producer failed")
    loader = RecordingLoader(
        tensors,
        events=[[("a", tensors["a"])], failure],
    )

    with pytest.raises(RuntimeError) as caught:
        with stream_work_units(
            {"model": loader}, _single_unit(["a", "b"])
        ) as units:
            list(units)

    assert caught.value is failure
    assert loader.release_calls == ["a"]
    assert loader.streams[0].close_calls == 1


def test_release_failure_attempts_later_releases():
    tensors = {"a": object(), "b": object()}
    loader = RecordingLoader(tensors, release_error="a")

    with pytest.raises(RuntimeError, match="release failed: a"):
        with stream_work_units(
            {"model": loader}, _single_unit(["a", "b"])
        ) as units:
            list(units)

    assert loader.release_calls == ["a", "b"]
    assert loader.streams[0].close_calls == 1


def test_preload_mode_never_uses_async_stream():
    tensors = {"b": object(), "a": object()}
    loader = RecordingLoader(tensors, low_memory=False)

    with stream_work_units(
        {"model": loader}, _single_unit(["b", "a"])
    ) as units:
        list(units)

    assert loader.stream_calls == []
    assert loader.get_calls == ["b", "a"]
    assert loader.release_calls == ["b", "a"]


def test_stream_close_failure_releases_consumed_keys():
    tensors = {"a": object(), "b": object()}
    close_error = RuntimeError("close failed")
    loader = RecordingLoader(tensors, close_error=close_error)

    with pytest.raises(RuntimeError) as caught:
        with stream_work_units(
            {"model": loader}, _single_unit(["a", "b"])
        ) as units:
            list(units)

    assert caught.value is close_error
    assert loader.release_calls == ["a", "b"]
    assert loader.streams[0].close_calls == 1


def test_partial_preload_failure_releases_prior_keys():
    tensors = {"a": object(), "b": object()}
    loader = RecordingLoader(tensors, low_memory=False, get_error="b")

    with pytest.raises(RuntimeError, match="get failed: b"):
        with stream_work_units(
            {"model": loader}, _single_unit(["a", "b"])
        ) as units:
            list(units)

    assert loader.get_calls == ["a", "b"]
    assert loader.release_calls == ["a"]


def test_stream_and_release_failure_preserves_primary_cause():
    tensors = {"a": object()}
    producer_error = RuntimeError("producer failed")
    loader = RecordingLoader(
        tensors,
        events=[[("a", tensors["a"])], producer_error],
        release_error="a",
    )

    with pytest.raises(UELStreamCleanupError) as caught:
        with stream_work_units(
            {"model": loader}, _single_unit(["a"])
        ) as units:
            list(units)

    assert caught.value.__cause__ is producer_error
    assert loader.release_calls == ["a"]
    assert loader.streams[0].close_calls == 1
