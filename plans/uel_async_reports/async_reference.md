# ModelUtils asynchronous UEL reference

Reference inspected: `nodes/uel_io.py` at `9ef1b49b414f651ba0ed94d924514161faa798e7`, limited to `AsyncTensorCursor` and `stream_work_units`.

## Exact lifecycle

### Planning and stream creation

1. `stream_work_units` creates one empty key plan for every source in `handlers`.
2. It makes a complete first pass over `work_units`. For each logical unit, it appends each entry's keys to that source's plan. The resulting order is logical-unit order, then `entries` mapping iteration order, then key order within each entry.
3. It constructs one `AsyncTensorCursor` per handler. A cursor freezes its plan as a tuple, starts at position zero, and owns a FIFO `pending` deque.
4. A non-empty cursor immediately calls `handler.async_stream` with the complete ordered key list, `batch_size=1`, `prefetch_batches=1`, and the caller's `pin_memory` value. An empty cursor creates no stream.

The reference therefore requires `work_units` to be replayable: it is traversed once to plan the streams and again to yield logical units. A one-shot iterator is exhausted by planning and silently yields no work.

### Ordered consumption

For every logical unit in the second pass:

1. A fresh `loaded` mapping and `consumed` list are created.
2. Sources follow `entries` mapping order; their keys follow the supplied sequence order.
3. `cursor.take(key)` first verifies that the cursor still has a planned position and that the requested key exactly equals the key planned at that position.
4. When `pending` is empty, `take` obtains exactly the next backend batch with `next(stream)` and appends that batch to `pending`. It removes one `(yielded_key, tensor)` pair from the left, verifies the yielded key against the request, advances the position, and returns the tensor.
5. The tensor is stored under `(source, key)` and only a successful `take` is appended to `consumed`.
6. Once the complete logical unit is loaded, the generator yields `(logical_key, loaded)` and suspends.

There are two independent order checks: requested order versus the frozen plan, then backend-yielded key versus the request. Extra requests, reordered requests, and wrong backend keys fail immediately.

### Bounds

- Each non-empty source stream is explicitly configured for one tensor per batch and one prefetched batch.
- A cursor buffers only its current backend batch in `pending`; with a conforming backend and the requested batch size, that is at most one tensor per cursor.
- `stream_work_units` loads sources sequentially, but retains every tensor belonging to the current logical unit in `loaded` across the yield. Peak generator-owned tensor residency is therefore the current logical unit plus cursor/backend prefetch, not one tensor globally.
- The complete plans retain key metadata only. A consumer can extend tensor lifetime by keeping tensor references after advancing.

### Release and shutdown

When the consumer advances, throws into, or explicitly closes the generator, the current unit's inner `finally` runs:

1. `loaded.clear()` drops the generator's references before notifying handlers. Because the yielded mapping is the same object, a consumer that retains that mapping observes it become empty after advancement/close.
2. Every successfully consumed `(source, key)` is released in consumption order through `handler.mark_processed(key)`.

Release is delayed until after consumer use of the yielded unit. If loading fails partway through a unit, the same `finally` releases only keys whose `take` completed. If one `mark_processed` call raises, later entries in that unit are not released by this implementation.

After normal exhaustion of all logical units, every cursor is checked in handler iteration order:

1. `finish` requires the planned position to be exactly exhausted and `pending` to be empty.
2. It probes a non-empty stream once more. `StopIteration` is the only successful result; another batch is rejected as unplanned output.

An outer `finally` then closes every cursor on normal completion, load/release/finish failure, explicit generator close, or an exception thrown into the generator. `cursor.close` calls the backend iterator's optional `close`, sets its stream to `None`, and clears `pending`; it is effectively safe to call again. Closing does not call `mark_processed` for unconsumed planned keys.

Deterministic release requires exhaustion or explicit `.close()`. Merely breaking from iteration does not itself close a Python generator; cleanup may otherwise depend on when the generator object is finalized.

## Minimal reusable helper design

Keep exactly two private building blocks:

| Helper | Owns | Required contract |
|---|---|---|
| `_AsyncTensorCursor` | One handler, its frozen ordered key plan, backend iterator, pending batch, and current position | `take(key)`, `release(key)`, `finish()`, and idempotent `close()` with the reference checks and stream settings |
| `stream_work_units(...)` | Cross-source planning, logical-unit assembly, yield boundary, per-unit release, final validation, and closing all cursors | Yield `(logical_key, {(source, key): tensor})`; use nested `try/finally` exactly as above |

The smallest safe public inputs are:

- `handlers`: a mapping from source to an object implementing `async_stream(keys, batch_size, prefetch_batches, pin_memory)` and `mark_processed(key)`;
- `work_units`: ordered `(logical_key, entries)` pairs, where `entries` maps known sources to ordered key sequences;
- `pin_memory`: forwarded unchanged to every non-empty stream.

For a generally reusable extraction, normalize only the outer iterable once (`work_units = tuple(work_units)`) so one-shot callers remain correct. This adds metadata residency but does not retain tensors. Preserve mapping and key iteration order; do not regroup or sort. Wrap consumption in `contextlib.closing(stream_work_units(...))` (or an equivalent owner that always calls `.close()`) whenever callers may stop early.

Do not move `mark_processed` into `take`: doing so would permit the handler to reclaim backing storage while the consumer still uses the yielded tensor. Do not release only on normal iteration: the inner `finally` is what covers partial-unit failures and explicit closure, while the outer `finally` is what guarantees all backend streams close.
