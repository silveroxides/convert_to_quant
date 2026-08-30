# Focused tests for a bounded UEL tensor cursor

## Recommended test surface

Add one new file, `tests/test_uel_async_cursor.py`, and test the helper directly
before changing any converter caller.  The contract-driving API should be a
context-managed iterable, for example:

```python
with bounded_tensor_cursor(loader, requested_keys) as tensors:
    for key, tensor in tensors:
        consume(key, tensor)
```

The context boundary is material: a bare generator is not reliably finalized
when the consumer's loop body raises.  UEL's `async_stream` is currently a
synchronous generator, so these should be ordinary pytest tests; no
`pytest-asyncio` dependency is needed.

Use a tiny recording fake instead of real safetensors files or threads:

- `RecordingStream` is an iterator over scripted batches/exceptions, records
  `close()` calls, and raises an exact sentinel exception when scripted.
- `RecordingLoader` exposes `low_memory`, records the complete
  `async_stream(keys, **kwargs)` call, records `get_tensor(key)` and
  `mark_processed(key)` calls, and can raise for selected releases.
- Use distinct `object()` values as tensors.  Assertions then test ownership
  and lifecycle only, not torch behavior.

## Smallest focused suite

| Test | Script and action | Required assertions |
|---|---|---|
| `test_cursor_preserves_order_forces_single_item_bounds_and_cleans_success` | Low-memory loader; request `['c', 'a', 'b']`; stream those three singleton batches; exhaust the cursor. | Result is exactly `[(c, tc), (a, ta), (b, tb)]`; `async_stream` is called once with the requested order, `batch_size=1`, and `prefetch_batches=1`; releases are exactly `['c', 'a', 'b']` with no duplicates; source `close()` is called exactly once. This single happy-path test covers order, explicit bounds, exactly-once release, and success closure. |
| `test_cursor_rejects_source_order_mismatch_before_exposing_tensor` | Request `['a', 'b']`; source's first batch is `[('b', tb)]`; attempt to fetch the first item. | A deterministic protocol/order error names expected `a` and received `b`; no tensor reaches the consumer; `b` is released exactly once because it was successfully yielded by the source; `a` is not released; source closes exactly once. This prevents a helper from silently sorting either side or trusting UEL order. |
| `test_cursor_consumer_failure_releases_current_and_closes_source` | Source can yield `a` then `b`; enter the cursor, fetch `a`, and raise a sentinel `ConsumerError` from inside the `with` block. | The exact consumer exception escapes; releases are exactly `['a']`; prefetched-but-never-yielded-to-the-caller `b` is not marked processed by the helper; source closes exactly once. |
| `test_cursor_producer_failure_releases_prior_item_and_closes_source` | Source yields singleton `a`, then raises a sentinel `ProducerError`; exhaust the cursor. | The exact producer exception escapes; `a` is released exactly once; no unyielded requested key is released; source closes exactly once. This should use an exception after one successful item, because it also proves the definition of "successfully yielded." |
| `test_cursor_release_failure_does_not_skip_later_release_or_close` | Source yields `a` then `b`; configure `mark_processed('a')` to raise sentinel `ReleaseError`; exhaust the cursor. | Both items are still exposed in order; release attempts are exactly `['a', 'b']`; source closes exactly once; after cleanup the exact first release error escapes (or is the primary error inside the project's dedicated cleanup aggregate). The assertion must forbid retrying `a`. |
| `test_cursor_preload_mode_never_calls_async_stream` | Set `low_memory=False`; make `async_stream` fail the test if called; provide `get_tensor` results for `['b', 'a']`; exhaust normally. | Results preserve `['b', 'a']`; calls to `get_tensor` are exactly `['b', 'a']`; `async_stream` has zero calls; each exposed key is released exactly once. |

The release-failure test requires the cursor to record a cleanup failure and
continue advancing/cleaning, then report it after later release and close
attempts.  Raising immediately from `mark_processed('a')` would make the
required cleanup guarantee untestable and would strand `b`.

## Event assertions worth keeping strict

Prefer exact lists and counts over loose membership checks:

```python
assert loader.stream_calls == [
    {
        "keys": ["c", "a", "b"],
        "batch_size": 1,
        "prefetch_batches": 1,
    }
]
assert loader.release_attempts == ["c", "a", "b"]
assert stream.close_calls == 1
```

For sentinel failures, assert identity (`exc_info.value is producer_error`),
not merely exception type.  That catches accidental wrapping or replacement
of the primary producer/consumer error.  For the mismatch case, also assert
that validation happens before yielding the mismatched tensor to the caller.

## Deliberate exclusions

Do not involve converter functions, real UEL worker threads, CUDA, tensor
contents, writer behavior, or timing/queue-size observations in this file.
Those would obscure the cursor's ownership contract and belong in later caller
smoke tests.  Also avoid asserting UEL implementation internals beyond the
public `async_stream`, `mark_processed`, `get_tensor`, and generator `close`
interactions.
