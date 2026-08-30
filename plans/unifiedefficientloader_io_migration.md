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
| Loader-only checkpoint committed | Pending | All validation gates now pass; staging audit next |

## Subagent reports

- `plans/uel_loader_reports/loader_api_delta.md`
- `plans/uel_loader_reports/loader_contract_tests.md`
- `plans/uel_loader_reports/uel_dependency_check.md`
- `plans/uel_loader_reports/loader_consumer_smoke.md`
- `plans/uel_loader_reports/loader_diff_scope.md`
- `plans/uel_loader_reports/loader_wrapper_review.md`
