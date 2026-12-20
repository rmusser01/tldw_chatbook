# Design: Ratcheted Static Type-Checking Gate (`TASK-45706`)

**Date:** 2026-12-14  
**Task:** [TASK-45706](../../../backlog/tasks/task-45706%20-%20Add-ratcheted-static-type-checking-gate-to-CI.md)  
**ADR:** [ADR-385](../../../backlog/decisions/385-static-typecheck-gate.md) (`backlog/decisions/385-static-typecheck-gate.md`)  
**Status:** Proposed for review

---

## 1. Problem & Goals

`pyproject.toml` defines `[tool.mypy]`, but no CI workflow or local preflight check runs `mypy`. Interface mismatches across `app_services.py`, `DB/`, `Utils/`, and `Agents/` contracts therefore escape into slow integration runs or post-merge bugs.

### Goals

- Enforce a pinned, deterministic static typecheck gate (`mypy==2.3.0`) across the lower architectural layers (`kernel` + `DB/` + `app_services.py` + `Agents/`, 265 files) in both `.github/workflows/lint.yml` and `scripts/preflight.sh`.
- Produce identical results across macOS, Linux, Windows, local `.venv`s with arbitrary optional extras, and bare CI runners (`pip install mypy==2.3.0`).
- Prevent any new type error in any gated file while allowing existing debt (917 findings across 110 files / 267 `(file, code)` pairs) to shrink freely without forcing baseline merge conflicts on feature PRs.
- Forbid `syntax` and uncoded error diagnostics unconditionally.
- Self-test the gate logic in CI with stdlib-only `unittest` (`Tests/lint/test_mypy_gate.py`).

### Non-Goals

- Fixing existing baselined type errors across `kernel`, `DB/`, or `Agents/` in this task.
- Gating `presentation` (`UI/`, `Widgets/`, `Event_Handlers/`) or remaining `domain` packages yet (enabled incrementally in future PRs by adding entries to `[tool.mypy].files`).
- Installing project runtime dependencies or third-party type stubs in the `lint.yml` `gate-typecheck` job.

---

## 2. Architecture & Components

### 2.1 Configuration Single Source of Truth (`pyproject.toml`)

Update `[tool.mypy]` in `pyproject.toml`:

```toml
# Typecheck gate (TASK-45706, ADR-385): syntax/uncoded errors must stay at zero;
# remaining errors in gated layers are ratcheted per file via
# Tests/lint/mypy_baseline.tsv. CI pins mypy==2.3.0 (see .github/workflows/lint.yml).
[tool.mypy]
python_version = "3.12"
platform = "linux"
no_site_packages = true
ignore_missing_imports = true
warn_return_any = false
warn_unused_configs = true
follow_imports = "skip"
disable_error_code = ["annotation-unchecked"]
files = [
    "tldw_chatbook/__init__.py",
    "tldw_chatbook/config.py",
    "tldw_chatbook/Constants.py",
    "tldw_chatbook/Logging_Config.py",
    "tldw_chatbook/app_services.py",
    "tldw_chatbook/Utils",
    "tldw_chatbook/Metrics",
    "tldw_chatbook/state",
    "tldw_chatbook/runtime_policy",
    "tldw_chatbook/DB",
    "tldw_chatbook/Agents",
]
exclude = [
    "tldw_chatbook/Local_Ingestion/API_Endpoint_Sample.py",
]
```

- Preserves `python_version = "3.12"` (asserted by `Tests/Packaging/test_python_runtime_floor.py:32`).
- Pins `platform = "linux"` and `no_site_packages = true` so macOS, Windows, and Ubuntu CI evaluate identical branches and ignore optional-extra site packages.

### 2.2 Per-File Mypy Gate (`Tests/lint/mypy_gate.py`, `Tests/lint/mypy_baseline.tsv`)

1. **Pure stdlib implementation (Python >= 3.12):**
   - `load_target_files(pyproject_path: Path) -> list[str]`: reads `[tool.mypy].files` via `tomllib` (wrapped cleanly in `main()` to catch `(OSError, ValueError, tomllib.TOMLDecodeError)` and return exit 1 without traceback).
   - `resolve_mypy(repo_root: Path = REPO_ROOT) -> str`: searches `Path(sys.executable).parent` → `Path(sys.executable).resolve().parent` → `repo_root / ".venv" / "bin"` (and `Scripts/mypy.exe`) → `shutil.which("mypy")`; fails loud (exit 1) with `pip install mypy==2.3.0` if missing.
   - `get_mypy_version(mypy_bin: str) -> str`: parses `mypy --version` and normalizes to `mypy <X.Y.Z>` (stripping `(compiled: yes|no)` so compiled vs pure-Python wheels never trigger false mismatches).

2. **Mypy invocation & strict NDJSON parsing (`run_mypy`):**
   - Resolves `config_path = args.config.resolve()` before passing `--config-file`.
   - Invokes:
     ```text
     mypy --config-file <resolved_config> --output json --no-site-packages
          --follow-imports=skip --ignore-missing-imports --python-version 3.12
          --platform linux --show-error-codes --no-color-output
          --cache-dir <cache_dir> <targets...>
     ```
   - Default cache dir is `<repo_root>/.mypy_cache/gate` (inside git-ignored `.mypy_cache/`, isolated from IDE/manual caches; verified identical cold and warm NDJSON counts). Supports `--no-incremental` (passing `--no-incremental --cache-dir <os.devnull>`, cross-platform) for isolated unit tests.
   - Exit-code and NDJSON handling (verified empirically on `mypy 2.3.0`):
     - `mypy` returns `0` (clean), `1` (type errors), or `2` (blocking `syntax` errors OR config/internal crashes). On a blocking `syntax` error, `mypy --output json` emits valid NDJSON with `"code": "syntax"` on `stdout` and empty `stderr`.
     - `run_mypy` parses NDJSON lines when `returncode in (0, 1)` or when `returncode == 2` and `stdout` is valid NDJSON containing at least one `syntax`/uncoded error — routing those to the structured hard-zero failure output (exit 1). Any other `returncode >= 2` or non-JSON line on `stdout` fails loud with `ERROR: mypy exited <rc>` + `stderr`/`stdout` (exit 1).
   - Filters entries where `entry.get("severity") == "error"`. Normalizes `entry["file"]` to a POSIX repo-relative path via `normalize_rel_path(filename, repo_root)`.
   - Maps `code = entry.get("code")` to `"uncoded"` when missing/non-string so uncoded errors are never dropped.

3. **Zero-`syntax` / zero-uncoded policy & per-file ratchet:**
   - `is_hard_zero_code(code: str) -> bool`: returns `True` for `"syntax"` and `"uncoded"`.
   - Any hard-zero error ALWAYS fails both normal checks and `--update-baseline`, and is rejected if hand-edited into `mypy_baseline.tsv`.
   - Baseline file `Tests/lint/mypy_baseline.tsv`:
     ```text
     # mypy per-file ratchet baseline (TASK-45706; ADR-385 backlog/decisions/385-static-typecheck-gate.md)
     # generated with: mypy 2.3.0
     # platform: linux; python_version: 3.12; no_site_packages: true
     # format: <posix_rel_path>\t<error_code>\t<count>
     # regenerate (with the pinned CI version!): python Tests/lint/mypy_gate.py --update-baseline
     ```
     Sorted lexicographically by `(path, code)` (~267 rows, 917 findings across 110 files).
   - Version check: compares normalized `mypy X.Y.Z` against `# generated with: mypy <ver>`; warns on stderr during checks, refuses `--update-baseline` unless `--allow-version-change` is passed.
   - Allow-shrink semantics: `current > allowed` fails (exit 1) with line numbers (capped at 8 + `,...`); `current <= allowed` passes (exit 0) and prints up to 25 improved rows.

### 2.3 Local Preflight & CI Integration

1. **`scripts/preflight.sh`:**
   - Appends one check at the end (after the 13 derived-artifact `CHECKERS`, `ruff_gate.py`, `suppression_gate.py`, and `test_layer_direction.py`):
     ```bash
     run_check "mypy per-file typecheck ratchet" \
       "$PYTHON" Tests/lint/mypy_gate.py
     ```
   - Preserves `Tests/CI/test_derived_artifacts_workflow.py::test_local_preflight_runs_the_same_checker_inventory_in_order`.

2. **`.github/workflows/lint.yml` & runner routing:**
   - Adds `gate-typecheck` job using the exact ADR-359 `runs-on` expression, Python `3.12`, `pip install mypy==2.3.0`, running:
     1. `python Tests/lint/mypy_gate.py`
     2. `python -m unittest Tests/lint/test_mypy_gate.py -v`
   - Registers `("lint.yml", "gate-typecheck", "control", "ubuntu-latest")` in `Tests/CI/test_self_hosted_runner_routing.py::ROUTES`.

---

## 3. Error Handling & Edge Cases

- **Missing or malformed `pyproject.toml` / `mypy_baseline.tsv`:** Prints a concise error to stderr and exits `1` (no uncaught traceback).
- **Non-JSON stdout or `mypy` exit code `>= 2`:** Prints stdout/stderr diagnostics and exits `1`.
- **Renamed/deleted files:** Deleted files drop to `0 <= allowed` and report as improvements; renamed files carrying errors fail as new files until fixed or intentionally re-baselined.
- **Symlinked `.venv` interpreters (`uv`):** `resolve_mypy` checks `Path(sys.executable).parent` before `Path(sys.executable).resolve().parent` (matching `ruff_gate.py`).

---

## 4. Testing Strategy

Create stdlib `unittest` suite `Tests/lint/test_mypy_gate.py`:

1. `test_load_target_files_reads_pyproject`: verifies `[tool.mypy].files` loads from `pyproject.toml` and contains `tldw_chatbook/DB`, `tldw_chatbook/Agents`, and `tldw_chatbook/app_services.py`.
2. `test_normalize_mypy_version_strips_compiled_suffix`: verifies `"mypy 2.3.0 (compiled: yes)"` and `"mypy 2.3.0 (compiled: no)"` both normalize to `"mypy 2.3.0"`.
3. `test_per_file_ratchet_fails_when_other_file_adds_same_code`: moving an `attr-defined` from `a.py` to `b.py` fails even when repo total stays constant.
4. `test_hard_zero_codes_fail_and_cannot_be_baselined`: `syntax` and `uncoded` errors fail evaluation and raise `ValueError` in `load_baseline`.
5. `test_load_baseline_rejects_malformed_and_duplicate_rows`: validates strict TSV parsing.
6. `test_shrink_passes_and_reports_improvement`: shrinking counts returns empty failures and non-empty improvements.
7. `test_main_handles_missing_config_and_version_mismatch`: missing `--config` exits 1 cleanly; version mismatch refuses `--update-baseline` without `--allow-version-change`.
8. `test_end_to_end_real_mypy_per_file_ratchet` (quiet `@unittest.skipUnless(_has_mypy(), ...)`): in a temp directory with real `mypy`, seeds baseline → passes → detects cross-module `arg-type` regression in `b.py` → passes on shrink → refuses `syntax` error in both check and `--update-baseline`.
9. Run `Tests/CI/test_self_hosted_runner_routing.py`, `Tests/CI/test_derived_artifacts_workflow.py`, and `Tests/Packaging/test_python_runtime_floor.py` (`test_active_runtime_checks_require_python_312` + mypy floor assertion).
