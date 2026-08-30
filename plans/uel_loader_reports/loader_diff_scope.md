# Loader diff scope audit

Date: 2026-08-30

Result: **PASS**. Every changed or new repository-intended file reported by `git diff --name-only` and `git status --short --untracked-files=all` is within the loader-only allowlist in `plans/unifiedefficientloader_io_migration.md` (lines 22–28). No converter, save/saver, or CLI implementation file is changed or new.

| Repository-intended path | Status | Allowlist basis |
| --- | --- | --- |
| `convert_to_quant/utils/memory_efficient_loader.py` | modified | explicitly allowed |
| `pyproject.toml` | modified | explicitly allowed |
| `requirements.txt` | modified | explicitly allowed |
| `tests/test_memory_efficient_loader.py` | new | explicitly allowed |
| `plans/unifiedefficientloader_io_migration.md` | new | migration plan itself |
| `plans/uel_loader_reports/loader_api_delta.md` | new | allowed subagent report |
| `plans/uel_loader_reports/loader_consumer_smoke.md` | new | allowed subagent report |
| `plans/uel_loader_reports/loader_contract_tests.md` | new | allowed subagent report |
| `plans/uel_loader_reports/uel_dependency_check.md` | new | allowed subagent report |
| `plans/uel_loader_reports/loader_diff_scope.md` | new | allowed subagent report (this audit) |

Evidence:

- `git diff --name-only` reported only the three modified tracked files listed above.
- Path-scoped `git status --short -- convert_to_quant tests requirements.txt pyproject.toml plans` reported only the loader module, dependency metadata, loader test, plan, and report directory.
- Filtering the complete porcelain status for converter/converters, save/saver, or CLI path components returned no matches.
- Other untracked status entries are generated pytest/safetensors scratch artifacts and session-recovery files; they are not repository-intended source, test, dependency, plan, or report changes and are excluded from the allowlist comparison.

