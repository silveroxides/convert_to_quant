# UEL 0.5.2 async failure and cleanup contract

## Inspection scope

This report is based only on the installed `unifiedefficientloader==0.5.2`
implementation at
`C:\Users\ishim\AppData\Roaming\Python\Python313\site-packages\unifiedefficientloader\memory_efficient_loader.py`.
It covers ordered `async_stream(..., batch_size=1, prefetch_batches=1)`
consumption, `mark_processed`, generator termination, and failure behavior. No
repository implementation or tests were used as evidence.

## Operational conclusion

`async_stream` preserves requested key order, but it does **not** provide a
safe early-close or failure-cleanup contract. A caller that stops consuming,
closes the generator, or raises while processing a yielded tensor can leave the
daemon producer blocked on its queue with its executor and worker-owned file
handles still alive. `loader.close()` does not cancel or join that producer and
does not close its thread-local handles.

For a reliable ordered conversion loop, use async streaming only with
`low_memory=True`, call `mark_processed(key)` after each successfully handled
item (most importantly for direct-GPU mode), and consume the stream through its
sentinel on the success path. UEL 0.5.2 alone cannot guarantee cleanup on an
early consumer exit; external orchestration must account for that limitation.

## Ordered batch-size-one behavior

| Property | Installed 0.5.2 behavior | Consequence |
|---|---|---|
| Yield order | The producer stores futures in key order and always waits on/pops the first future; the queue is FIFO. | Results and failures reach the consumer in requested key order, even if later reads finish first. A slow first read head-of-line blocks later results. |
| Batch shape | With `batch_size=1`, each normal yield is a one-element list of `(key, tensor)`. | One `mark_processed(key)` call can be paired with each completed item. |
| Worker floor | `max_workers = min(16, max(4, batch_size))`, therefore four workers. | `batch_size=1` does not make I/O sequential. |
| Prefetch floor | `max_in_flight = max(max_workers, prefetch_batches * batch_size)`, therefore four rather than one. | `prefetch_batches=1` does not limit the pipeline to one unread tensor. |
| Queue bound | Queue capacity is `max_in_flight + max_workers`, therefore eight. | The producer can run substantially ahead. With eight queued results, one result blocked in `q.put`, and three remaining futures, as many as twelve keys can be queued/held/in flight despite the requested prefetch of one. |

## `mark_processed` by mode

| Loader mode | `mark_processed(key)` | Cleanup limitation |
|---|---|---|
| Preload (`low_memory=False`) | Deletes that key from `_tensors` and immediately calls `gc.collect()`. | It is destructive: a repeated occurrence of the same key later cannot be served from the cache. |
| Low-memory CPU | No action. Streamed CPU tensors are not cached by the loader. | Releasing the caller's reference is what permits tensor memory reclamation. |
| Low-memory direct GPU | Pops the key's recorded GPU-buffer index and returns the index to the pool. Repeated calls become no-ops after the first pop. | The caller must not continue using the yielded tensor after marking it: its backing slab may be reused. Unmarked indices are not released by `loader.close()`. |

The direct-GPU index is registered only after the consumer synchronizes the
copy and dequeues the result. Staging pinned buffers are also released at that
point, before yield. Results left in the queue by early termination have not
reached either cleanup action.

## Normal completion and generator close

On normal exhaustion, the producer exits its `ThreadPoolExecutor`, then enqueues
a `None` sentinel. The consumer drains results, sees the sentinel, optionally
yields the final partial batch, and ends. For `batch_size=1`, there is no partial
batch unless the inputs or parameters are unusual.

There is no `try/finally` around the generator loop and no stop event, future
cancellation, thread join, queue drain, or resource cleanup tied to generator
closure.

| Termination | Observed contract |
|---|---|
| Generator created but never advanced | Its body has not run, so no producer thread exists. Closing it is harmless. |
| Generator closed while suspended at a yield | The consumer frame exits, but the daemon producer continues. Once the eight-slot queue fills, it can block indefinitely in `q.put`; the executor context cannot exit while the producer is blocked. |
| Caller breaks or raises in the loop body | Python does not make UEL's producer cancellation happen. Even if the caller explicitly closes the generator, the preceding early-close behavior applies. |
| Loader context exits | `loader.close()` closes only `self._file`, clears preload `_tensors`, and drops mmap references. Async workers use separate thread-local file handles, so it neither closes those handles nor stops/joins their producer. |
| Direct-GPU stream exits early | Already yielded buffers remain reserved until their keys are marked. Queued results retain pinned/GPU buffer reservations because consumer-side synchronization/registration/release never runs. `loader.close()` does not return them to either pool. |

Dropping mmap references while an active async producer still expects
`self._mmap_view` can additionally turn outstanding reads into failures. Thus a
loader context manager is not a substitute for stream lifecycle management.

## Producer and consumer failures

### Ordinary worker failure

`_worker_load` catches ordinary `Exception` values and returns them as ordered
queue results. The consumer logs a warning and calls `get_tensor(key)` as a
synchronous fallback. If fallback succeeds, the stream continues in order. If
fallback fails, that exception is raised to the consumer.

This fallback changes resource behavior: low-memory, non-mmap `get_tensor`
opens the loader-owned `self._file`, which `loader.close()` does close. That is
separate from the async workers' thread-local file handles.

### Producer-thread failure

The producer function has no outer exception handler and no `finally` that
enqueues the sentinel. Although ordinary worker exceptions are normally
converted to result tuples, any exception escaping `Future.result()`, executor
submission, or producer queue/control code terminates the daemon thread without
notifying the consumer. The consumer then waits indefinitely in `q.get()` once
already queued results are exhausted.

### Consumer-side failure

Exceptions from synchronous fallback, CUDA event synchronization, direct-GPU
reshape/type handling, queue-result unpacking, or caller processing terminate
consumer progress. UEL does not signal the producer in response. The producer
can therefore continue until it blocks on the full queue, with the same thread,
handle, and buffer retention described above. Pinning failures are the
exception: they are caught, logged as warnings, and the unpinned tensor is still
yielded.

## Preload versus low-memory async use

| Mode | What `async_stream` actually does | Recommendation |
|---|---|---|
| Low-memory | `_header` is populated and workers perform the intended parallel reads/deserialization (or direct-GPU path). | This is the supported implementation path, subject to the early-close/failure limitations above. |
| Preload | `_header` is `None`. Each worker's metadata lookup fails, that failure is returned through the queue, and the consumer normally recovers by calling `get_tensor` from the preload cache. | Do not call `async_stream` in preload mode. Apparent success is a per-key error-and-fallback path, emits warnings, adds four-worker overhead, and becomes fragile if `mark_processed` or duplicate keys remove a cache entry needed later. Iterate the preloaded cache instead. |

`direct_gpu=True` forces `low_memory=True` in the constructor, so the direct-GPU
branch cannot remain a true preload-mode configuration.

## Required caller assumptions

For code that must use this exact release, the narrowest safe assumptions are:

1. Use `async_stream` only on a low-memory loader.
2. Treat requested prefetch one as a concurrency hint that resolves to four
   in-flight workers, not as a one-tensor memory bound.
3. On the success path, consume to exhaustion and let the sentinel complete the
   producer lifecycle.
4. After successfully committing/handling each yielded key, call
   `mark_processed(key)` before advancing when direct-GPU buffers are in use;
   never retain or read that tensor afterward.
5. Do not claim that generator `close()`, loop `break`, an exception, or
   `loader.close()` provides deterministic async cleanup in UEL 0.5.2.
6. Do not rely on UEL to propagate an unexpected producer-thread exception;
   the observable failure may be an indefinitely blocked consumer instead.
