# Unified Efficient Loader dependency check

## Inspected files

- `pyproject.toml`
- `requirements.txt`

## Current dependency evidence

- `pyproject.toml` line 24 currently declares `dependencies = ["prodigy-plus-schedule-free"]`.
- `requirements.txt` currently lists the core dependencies `torch>=2.1.0`, `safetensors>=0.4.2`, and `tqdm`.
- Neither file currently declares `unifiedefficientloader`.

## Exact minimal edits

1. In `pyproject.toml`, replace the existing dependency declaration with:

   ```toml
   dependencies = ["prodigy-plus-schedule-free", "unifiedefficientloader>=0.5.2"]
   ```

2. In the core dependency block of `requirements.txt`, add this standalone line (preferably after `tqdm`):

   ```text
   unifiedefficientloader>=0.5.2
   ```

No optional-dependency, build-system, project-version, or other unrelated packaging changes are needed. Strictly, the `pyproject.toml` edit is sufficient to declare the dependency in installed package metadata; the `requirements.txt` edit keeps the repository's separate requirements-based installation route aligned.
