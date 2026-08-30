# UnifiedEfficientLoader Migration

## Recovery state

- Safe baseline: `main` at `5d2f539`, matching `origin/main`.
- Rejected repository-wide draft: preserved at
  `backup/uel-drift-150a75e` and excluded from current `main`.
- Completed ConvRot implementation remains unchanged at `7554e18`.

## Locked execution order

1. Integrate UnifiedEfficientLoader behind the existing loader module only.
2. Prove the existing loader API and observable behavior remain compatible.
3. Commit the loader-only checkpoint.
4. Do not change any converter, save path, metadata behavior, quantization
   behavior, CLI behavior, or auxiliary workflow before that checkpoint passes.
5. After the loader checkpoint, migrate one saving workflow at a time, recording
   its existing contract and equivalence evidence before proceeding.

## Loader-only scope

Allowed files:

- `convert_to_quant/utils/memory_efficient_loader.py`
- `requirements.txt`
- `pyproject.toml`
- `tests/test_memory_efficient_loader.py`
- this plan and subagent reports under `plans/uel_loader_reports/`

The compatibility module must preserve:

- `UnifiedSafetensorsLoader` and `MemoryEfficientSafeOpen` names;
- alias identity between those names;
- constructor signature `(filename: str, low_memory: bool = False)`;
- preload and low-memory behavior;
- `keys`, `metadata`, `get_shape`, `get_ndim`, `get_tensor`,
  `mark_processed`, context management, and cleanup;
- legacy `_get_torch_dtype` and `_convert_float8` helpers.

## Continuous evidence log

### 2026-08-30 — recovery

- User identified scope drift and removed contracts in checkpoint `150a75e`.
- Review confirmed default conversion failure, unsafe writer cleanup, fixed
  header risk, targeted-read regressions, and out-of-scope behavior changes.
- Created backup branch `backup/uel-drift-150a75e`.
- Reset `main` to safe `5d2f539`; untracked session and test artifacts were
  preserved.

### 2026-08-30 — loader-only implementation started

- Replaced only the local loader implementation with a UEL-backed compatibility
  subclass.
- Preserved the original constructor and legacy dtype helper surface.
- Added `unifiedefficientloader>=0.5.2` to both dependency declarations.
- Added focused compatibility tests for both loading modes, metadata, shapes,
  dtypes, empty tensors, release behavior, cleanup, alias identity, signature,
  and legacy helpers.
- No converter or saving path has been changed.

### 2026-08-30 — first loader validation

- Focused run produced `1 failed, 3 passed`.
- Failure was limited to quoted annotations in the public constructor signature,
  caused by `from __future__ import annotations` in the wrapper.
- Removed that import to restore the exact original runtime signature display.
- Retry passed: `4 passed in 2.38s`.

### 2026-08-30 — contract-test review

- Subagent evidence recorded in
  `plans/uel_loader_reports/loader_contract_tests.md`.
- Added explicit UEL-subclass proof, context identity, missing-key behavior,
  unknown-key release behavior, and exception-path cleanup coverage.
- Expanded focused suite passed: `6 passed in 2.93s`.

### 2026-08-30 — API-delta review

- Subagent evidence recorded in `plans/uel_loader_reports/loader_api_delta.md`.
- Bare re-export was rejected because it changes local type identity,
  constructor surface, low-memory file lifetime, post-close behavior, and
  legacy dtype handling.
- Compatibility subclass now eagerly retains the low-memory file, makes close
  terminal, preserves the old dtype set/deserializer, and retains the local
  qualified class identity and concrete `torch.Tensor` return annotation.
- API-delta changes passed the focused suite: `6 passed in 2.50s`.

### 2026-08-30 — dependency review

- Subagent evidence recorded in
  `plans/uel_loader_reports/uel_dependency_check.md`.
- Both install routes contain only the required
  `unifiedefficientloader>=0.5.2` addition; no version, build-system, or optional
  dependency changes were made.

### 2026-08-30 — existing-consumer smoke

- Subagent evidence recorded in
  `plans/uel_loader_reports/loader_consumer_smoke.md`.
- Both existing external-style consumers were checked against the wrapper:
  evaluator low-memory/context/manual-close usage and quantization-error
  preload/metadata/alias usage pass.

### 2026-08-30 — scope audit

- Subagent evidence recorded in
  `plans/uel_loader_reports/loader_diff_scope.md`.
- Audit passed: no converter, saver, CLI, quantization, metadata, or auxiliary
  implementation file changed.
- `git diff --check` passed; only line-ending conversion warnings were emitted.

### 2026-08-30 — wrapper review

- Subagent evidence recorded in
  `plans/uel_loader_reports/loader_wrapper_review.md`.
- Fixed closed-loader error precedence: missing keys still raise the legacy
  `KeyError`; known keys retain terminal post-close failure.
- Restored the two legacy construction status lines and their tests.
- UEL-only inherited methods are intentionally additive because later stages
  require `async_stream`; the legacy constructor still rejects new options.
- UEL controls progress-bar policy internally; no global logging mutation or
  duplicate preload implementation was introduced solely to force its display.
- First wrapper-review validation produced `1 failed, 5 passed`; the test had
  incorrectly required the low-memory missing-key message in preload mode.
  Corrected it to preserve preload's plain dictionary `KeyError` contract.
- Corrected wrapper-review suite passed: `6 passed in 2.42s`.

## Validation ledger

| Gate | State | Evidence |
| --- | --- | --- |
| Diff restricted to loader-only allowlist | Pass | Scoped `git status` contains only the five allowed implementation/test/plan areas |
| Focused loader contract tests | Pass | `6 passed in 2.93s` |
| Existing loader consumers remain compatible | Pass | `plans/uel_loader_reports/loader_consumer_smoke.md` |
| Dependency declaration minimal | Pass | `plans/uel_loader_reports/uel_dependency_check.md` |
| Loader-only checkpoint committed | Pass | `2f794ec refactor: delegate loader to UEL` |

## Atomic-writer checkpoint scope

This checkpoint begins only after the loader checkpoint passes. It may add one
shared atomic UEL writer helper and its focused tests. It must not change any
converter, CLI, metadata producer, quantization path, or existing save caller.

Required behavior:

- create a unique temporary file beside the destination;
- write through `IncrementalSafetensorsWriter`;
- expose the destination only with `os.replace` after successful finalization;
- preserve an existing destination on all failures;
- close writer resources before temporary-file deletion on Windows;
- preserve supplied metadata and tensor values exactly;
- leave no adjacent temporary file after success or failure.

### 2026-08-30 — atomic-writer analysis started

- Loader checkpoint is complete and recoverable.
- Three small subagent tracks now write directly under
  `plans/uel_writer_reports/`: reference extraction, failure cleanup contract,
  and focused test design.
- No existing saving workflow is being changed in this checkpoint.

### 2026-08-30 — atomic-writer helper implemented

- Reference evidence recorded in
  `plans/uel_writer_reports/atomic_reference.md`.
- Failure-contract evidence recorded in
  `plans/uel_writer_reports/atomic_failure_contract.md`.
- Added only `utils/uel_io.py` with an adjacent-temp `atomic_uel_writer`.
- The helper follows the reference success boundary and adds defensive executor
  and file closure for UEL 0.5.2 finalization failures on Windows.
- Added focused success, body-failure, header-finalization-failure, and
  replacement-failure tests. No existing saving caller changed.
- Test-design evidence recorded in `plans/uel_writer_reports/atomic_tests.md`.
- Added explicit proof that the old destination remains visible during writes,
  caller metadata is not mutated, the original finalization exception survives,
  and the writer file is closed before Windows cleanup.
- Loader plus atomic-writer focused suite passed: `11 passed in 2.36s`.

### 2026-08-30 — atomic implementation review

- Review recorded in `plans/uel_writer_reports/atomic_impl_review.md`.
- Replaced probabilistic UUID naming with exclusive adjacent `mkstemp`
  reservation.
- Cleanup now attempts executor shutdown, file close, and unlink independently;
  cleanup failure reports the recoverable temporary path and chains the original
  operation failure.
- Removed the test-only public header-size extension and brittle key-order
  assertion.
- Added worker-failure, partial-entry-failure, and cleanup-failure coverage.
- Hardened loader plus atomic-writer suite passed: `13 passed in 4.22s`.

### 2026-08-30 — atomic final-gate corrections

- Final-gate report recorded in
  `plans/uel_writer_reports/atomic_final_gate.md`; initial verdict was `FAIL`.
- Extended cleanup ownership to begin immediately after exclusive temporary-file
  reservation, including descriptor-close and writer-construction failures.
- Recovery-path messages now claim a recoverable file only when it still exists.
- Added explicit worker resource-state, exclusive reservation, descriptor-close,
  and executor-shutdown failure tests.
- Corrected loader plus atomic-writer suite passed: `16 passed in 2.37s`.
- Second final gate reduced the remaining gap to file-close fault injection only.
- Added a fail-once file proxy test proving close retry, original exception
  context, destination preservation, handle closure, and unlink completion.
- Full loader plus atomic-writer checkpoint suite passed: `17 passed in 2.36s`.
- Final independent atomic gate: `PASS`; no unresolved helper/test findings.

Atomic-writer checkpoint acceptance:

| Gate | State | Evidence |
| --- | --- | --- |
| Reference lifecycle preserved | Pass | `plans/uel_writer_reports/atomic_reference.md` |
| Windows failure cleanup hardened | Pass | `plans/uel_writer_reports/atomic_failure_contract.md` |
| Focused failure matrix | Pass | `17 passed in 2.36s` |
| No existing save caller changed | Pass | `plans/uel_writer_reports/atomic_diff_scope.md` |
| Independent final review | Pass | `plans/uel_writer_reports/atomic_final_gate.md` |
| Atomic-writer checkpoint committed | Pass | `ec2214e feat: add atomic UEL writer` |

## Bounded-async checkpoint scope

This checkpoint may add ordered bounded-stream helpers and focused tests only.
No existing loader caller, converter, save path, or workflow may change.

Required behavior:

- request `batch_size=1` and `prefetch_batches=1` explicitly;
- preserve the caller's requested key order and reject mismatches;
- release every successfully yielded source key exactly once;
- close async generators on success, consumer failure, and producer failure;
- attempt later releases/stream closures even when one release fails;
- never call `async_stream` on preload-mode loaders.

### 2026-08-30 — bounded-async analysis started

- Loader and atomic-writer checkpoints are committed and isolated.
- Three small subagent tracks write reference, failure, and test evidence under
  `plans/uel_async_reports/`.
- No existing production caller is changing in this checkpoint.

### 2026-08-30 — bounded-async helper implemented

- Reference evidence recorded in `plans/uel_async_reports/async_reference.md`.
- UEL 0.5.2 failure evidence recorded in
  `plans/uel_async_reports/async_failure_contract.md`.
- Test design recorded in `plans/uel_async_reports/async_tests.md`.
- The reference's model-wide persistent stream was not copied verbatim because
  UEL 0.5.2 cannot cancel or join its producer on early close and internally
  floors prefetch to four workers.
- Streams are scoped to one logical work unit and fully drained/closed before
  tensors are exposed to the consumer. This bounds retained tensors to the unit,
  avoids async use in preload mode, and makes consumer-failure cleanup
  deterministic without changing any existing caller.
- Added order, explicit settings, mismatch, consumer failure, producer failure,
  release failure, closure, and preload fallback tests.
- Loader, atomic-writer, and bounded-async suite passed: `23 passed in 2.37s`.

### 2026-08-30 — bounded-async implementation review

- Review recorded in `plans/uel_async_reports/async_impl_review.md`; initial
  verdict was `FAIL`.
- Added ownership transfer before preload operations can fail.
- Stream-close failures now release all consumed keys and no longer silently
  replace a primary producer/protocol error.
- Added live tensor identity/order assertions, close-failure coverage,
  partial-preload-failure coverage, and cleanup-error cause coverage.
- Corrected loader/writer/async suite passed: `26 passed in 2.39s`.
- Independent bounded-async review: `PASS`, with no blocking local issue.
- Accepted upstream boundary: UEL 0.5.2 cannot recover an internal producer
  thread that dies without enqueueing its sentinel. Unit-scoped full draining
  prevents ordinary early-consumer leaks but does not claim to repair that
  backend-internal hang.

Bounded-async checkpoint acceptance:

| Gate | State | Evidence |
| --- | --- | --- |
| Reference lifecycle understood | Pass | `plans/uel_async_reports/async_reference.md` |
| UEL failure limitations recorded | Pass | `plans/uel_async_reports/async_failure_contract.md` |
| Focused lifecycle matrix | Pass | `26 passed in 2.39s` |
| Independent implementation review | Pass | `plans/uel_async_reports/async_impl_review.md` |
| No existing caller changed | Pass | `plans/uel_async_reports/async_diff_scope.md` |
| Bounded-async checkpoint committed | Pass | `8697025 feat: add bounded UEL streaming` |

## First caller checkpoint: input-scale loading

Only `convert_to_quant.cli.main.load_input_scales` may change. The checkpoint
must replace its whole-file safetensors load with targeted UEL reads while
preserving its return mapping and errors. No conversion, saving, parser, or
other CLI behavior may change.

### 2026-08-30 — first caller analysis started

- Loader, atomic-writer, and bounded-async primitives are committed.
- Three small subagent tracks write baseline, design, and test evidence under
  `plans/uel_input_scale_reports/`.
- This checkpoint deliberately migrates one read-only caller before touching a
  saving or conversion workflow.

### 2026-08-30 — input-scale caller implemented

- Baseline recorded in
  `plans/uel_input_scale_reports/baseline_contract.md`.
- Targeted UEL design recorded in
  `plans/uel_input_scale_reports/uel_design.md`.
- Focused test design recorded in `plans/uel_input_scale_reports/tests.md`.
- Changed only the safetensors branch of `load_input_scales`: it now opens UEL
  in low-memory mode and materializes only matching `.input_scale` tensors.
- JSON handling, suffix dispatch, scalar `.item()` behavior, return values,
  errors, parser behavior, and caller plumbing remain unchanged.
- First focused run produced `26 passed, 2 errors`; test setup imported the CLI
  package's exported `main` function instead of the `cli.main` module. Corrected
  test import with `importlib.import_module`; production code was unaffected.
- Corrected primitive plus input-scale suite passed: `28 passed in 2.65s`.

### 2026-08-30 — input-scale review corrections

- Implementation review initially failed on import ordering and the recording
  test's close counter not using `try/finally`; corrected both without changing
  production behavior.
- Initial scope report incorrectly treated preserved session and test artifacts
  as checkpoint changes. They remain untracked, unstaged, and excluded; scope
  is evaluated against repository-intended delta and exact staging.
- Focused suite after review corrections passed: `28 passed in 2.51s`.
- Ruff still reports the file's pre-existing whole-import-block formatting and
  deferred-import errors; its dry-run diff would reformat unrelated imports, so
  no broad autoformat was applied. The new UEL import is in the correct
  third-party block.
- Independent implementation and diff-scope re-reviews both pass.

Input-scale caller checkpoint acceptance:

| Gate | State | Evidence |
| --- | --- | --- |
| Baseline contract preserved | Pass | `plans/uel_input_scale_reports/baseline_contract.md` |
| Only matching tensors materialized | Pass | Focused spy-loader test |
| Success/error cleanup | Pass | Focused real-UEL lifecycle tests |
| Primitive plus caller tests | Pass | `28 passed in 2.51s` |
| Independent implementation review | Pass | `plans/uel_input_scale_reports/impl_review.md` |
| Exact checkpoint scope | Pass | `plans/uel_input_scale_reports/diff_scope.md` |
| Input-scale checkpoint committed | Pass | `818c18a refactor: target UEL input-scale reads` |

## Subagent reports

- `plans/uel_loader_reports/loader_api_delta.md`
- `plans/uel_loader_reports/loader_contract_tests.md`
- `plans/uel_loader_reports/uel_dependency_check.md`
- `plans/uel_loader_reports/loader_consumer_smoke.md`
- `plans/uel_loader_reports/loader_diff_scope.md`
- `plans/uel_loader_reports/loader_wrapper_review.md`
- `plans/uel_writer_reports/atomic_reference.md`
- `plans/uel_writer_reports/atomic_failure_contract.md`
- `plans/uel_writer_reports/atomic_tests.md`
- `plans/uel_writer_reports/atomic_impl_review.md`
- `plans/uel_writer_reports/atomic_diff_scope.md`
- `plans/uel_writer_reports/atomic_final_gate.md`
- `plans/uel_async_reports/async_reference.md`
- `plans/uel_async_reports/async_failure_contract.md`
- `plans/uel_async_reports/async_tests.md`
- `plans/uel_async_reports/async_impl_review.md`
- `plans/uel_async_reports/async_diff_scope.md`
- `plans/uel_input_scale_reports/baseline_contract.md`
- `plans/uel_input_scale_reports/uel_design.md`
- `plans/uel_input_scale_reports/tests.md`
- `plans/uel_input_scale_reports/impl_review.md`
- `plans/uel_input_scale_reports/diff_scope.md`
