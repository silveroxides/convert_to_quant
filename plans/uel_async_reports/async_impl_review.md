# Async implementation review

**Result: PASS**

| Area | Result | Review |
|---|---|---|
| Cleanup | PASS | Each low-memory source is consumed through exhaustion before its tensors are exposed, and its stream is closed exactly once. Producer/protocol failures, close failures, and per-key release failures all trigger cleanup attempts without skipping later owned keys. A primary stream error remains available as the cause when cleanup also fails. |
| Release ownership | PASS | Ownership is recorded immediately after each successful low-memory yield or preload `get_tensor`. Normal consumer completion and context exit release the complete exposed unit; partial producer, protocol, close, and preload failures release only successfully acquired keys. Release loops attempt every recorded key and do not retry failed releases. |
| Preload behavior | PASS | `low_memory=False` never calls `async_stream`, preserves requested order through `get_tensor`, and delays successful-unit releases until consumer ownership ends. Partial preload failure releases already acquired keys before propagating the load error. |
| Context API | PASS | `stream_work_units` is a context-managed iterable whose exit closes the private generator. Consumer exceptions therefore clear the live yielded mapping and attempt all unit releases deterministically at the API boundary. |
| Scope | PASS | The additions remain confined to the reusable UEL I/O helper and focused fake-based lifecycle tests. They do not change converter callers, use real threads/CUDA/files, or mix in writer and conversion behavior. |
| Focused tests | PASS | The suite now verifies live tensor identity and ordering before the mapping is cleared, exact stream bounds, order mismatch, consumer and producer failure, continued release after a release error, preload bypass, stream-close failure, partial preload failure, and preservation of the primary cause during combined stream/release failure. |

## Remaining issues

No blocking issue remains in the reviewed scope.

UEL 0.5.2 still cannot guarantee termination when its internal producer thread fails without enqueuing a sentinel, and closing its consumer generator cannot cancel or join a producer already blocked on the queue. The helper avoids the early-consumer-exit case by fully draining each successful source stream before exposing tensors, but it cannot repair that backend-internal hang contract. This is an upstream limitation already identified in `async_failure_contract.md`, not a regression in these additions.

No tests were run; this was a bounded source-and-test review against the three reports in this directory.
