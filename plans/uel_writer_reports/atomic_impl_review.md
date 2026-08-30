# Atomic writer implementation review

Scope: current uncommitted `convert_to_quant/utils/uel_io.py` and
`tests/test_uel_atomic_writer.py`, reviewed only against the three reports in
this directory. No production code was changed and no tests were run.

## Outcome

The implementation covers the ordinary success, body-failure,
header-finalization-failure, and replace-failure paths, but it does not yet meet
the hardened cleanup and collision requirements in `atomic_failure_contract.md`.

| Severity | Location | Finding | Required correction |
|---|---|---|---|
| High | `uel_io.py:10-20`, `uel_io.py:49-52` | Cleanup is not failure-resilient. If executor shutdown raises, file close and unlink are skipped; if file close raises, unlink is skipped; and if `os.remove` raises while another exception is active, the cleanup exception becomes primary without an explicit recovery error naming the surviving temporary path. This violates the required executor-join -> file-close -> unlink ordering across cleanup failures and the requirement to retain the original exception in chaining/context while reporting the recoverable temp path. | Make cleanup attempt every remaining stage even when an earlier cleanup stage fails. Raise a cleanup/recovery error that identifies the temporary path and explicitly chains the original failure. Keep publication disabled unless all writer finalization and handle cleanup succeeded. |
| Medium | `uel_io.py:34-43` | The UUID-derived pathname is only probabilistically unique and is not exclusively reserved. UEL later opens it with `"wb"`, so a collision with a pre-existing file or link can truncate that object. `atomic_failure_contract.md` requires collision-safe adjacent creation (for example, `mkstemp`, followed by closing its descriptor before UEL reopens it on Windows). | Reserve the adjacent temp path atomically, close the reservation descriptor, and then give that path to UEL. Add a test that forces candidate-name collision or otherwise proves exclusive reservation. |
| Medium | `test_uel_atomic_writer.py:50-60`, `test_uel_atomic_writer.py:63-100` | The tests cover header-finalization failure twice but never exercise the distinct background-worker failure path. That path is singled out in the failure contract because UEL can leave `_file` open after its executor has already surfaced a failed future. The suite therefore does not prove executor-join/file-close/unlink behavior for queued work failure. | Replace or complement the redundant header-size case with a controlled failed worker/future case and assert destination preservation, joined executor, closed file, and no adjacent temp. |
| Medium | `test_uel_atomic_writer.py` | No test covers a partial `__enter__` failure or a failure of executor shutdown, file close, or unlink. Those are explicit required failure paths, and the current cleanup implementation's highest-severity defect would pass the suite. | Add focused fault-injection tests for partial entry and cleanup-stage failures, including exception chaining and the recovery-path diagnostic when deletion cannot complete. |
| Low | `uel_io.py:24-29`, `test_uel_atomic_writer.py:50-60` | `max_header_bytes` expands the public helper beyond the exact two-argument reference signature. It appears to exist mainly to induce a test failure, while the following test already induces finalization failure by patching `_finalize_header`. This is dependency-specific API scope drift rather than an atomic-publication requirement. | Remove the public keyword unless callers genuinely need it; use the controlled finalization patch for failure testing. If retained intentionally, document it as a deliberate API extension. |
| Low | `test_uel_atomic_writer.py:29` | The round-trip test requires safetensors key iteration order to equal input dictionary order. `atomic_tests.md` requires set equality, tensor equality, and dtype preservation, not serialization/header ordering. This assertion constrains behavior outside the atomic-writer contract and can become brittle across writer versions. | Compare key sets, then validate tensors by key as the report specifies. |

## Report inconsistency affecting acceptance

Two source reports encode different strength levels. `atomic_reference.md`
describes the original UUID-name implementation and explicitly allows cleanup
failure to replace an earlier exception. `atomic_failure_contract.md` supersedes
those two behaviors with exclusive collision-safe creation and recovery-aware
exception handling. The current code matches the former reference on those
points but fails the latter hardened contract. Acceptance should use the failure
contract if Windows-safe recovery is the intended deliverable.

The extra replace-failure test is relevant and should remain: it directly
proves that a finalized temporary output is not published and is removed when
`os.replace` fails.
