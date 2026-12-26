# Design: Lint & Suppression Hardening (`TASK-45705`)

**Date:** 2026-12-14  
**Task:** [TASK-45705](../../../backlog/tasks/task-45705%20-%20Harden-Ruff-lint-gate-with-per-file-ratchets,-suppression-cap,-and-preflight-wiring.md)  
**ADR:** Amends [ADR-355](../../../backlog/decisions/355-ruff-lint-gate.md) (`backlog/decisions/355-ruff-lint-gate.md`)  
**Status:** Proposed for review

---

## 1. Problem & Goals

ADR-355 established a Ruff CI gate (`F` at zero; `B`, `ASYNC`, `PLE` ratcheted via repo-wide per-rule totals in `Tests/lint/ruff_baseline.txt`). Four gaps remain:

1. **Cross-file debt masking:** Repo-wide per-rule totals allow a PR that fixes one baselined finding in File A to silently introduce a new finding of the same rule in File B.
2. **Unguarded inline suppression escape hatches:** `tldw_chatbook/` currently carries 3,618 inline suppression comments (`3,024` line-level `# noqa`, `6` file-level `# ruff: noqa`, `395` `# type: ignore`, and `193` `# pragma: no cover`). Over 2,400 of those are `# noqa: BLE001` for a rule not even enabled in `pyproject.toml`, which agents copy by imitation.
3. **Blind exception handling (`BLE001`) and unused `noqa` (`RUF100`) are unmonitored:** New `except Exception:` catches and stale `# noqa` directives enter silently.
4. **Local inner loop omits static lint and layer guards:** `scripts/preflight.sh` runs the 13 derived-artifact checks but not the Ruff gate, the suppression cap, or the layer-direction AST guard, so authors discover failures only after pushing to CI.

### Goals

- Prevent any new `B`, `ASYNC`, `PLE`, `BLE001`, or `RUF100` finding in any individual file while keeping `F` strictly at zero.
- Prevent any net growth of inline suppressions (`file_noqa`, `noqa`, `type_ignore`, `pragma_no_cover`) per file, and ban bare line-level `# noqa` (without explicit rule codes) completely.
- Preserve low-friction feature PRs: shrinking debt in a file passes without requiring baseline edits (`current <= baseline`), while printing improved rows so gains can be locked deliberately via `--update-baseline`.
- Wire all three fast static checks into `scripts/preflight.sh` and CI (`.github/workflows/lint.yml`), with stdlib-only gate tests running on every PR.

### Non-Goals

- Mass-fixing existing `BLE001`, `B*`, `ASYNC*`, `PLE*`, or `RUF100` debt inside this change.
- Static type-checking (`mypy` / `pyright` / `ty`) — tracked separately in `TASK-45706`.
- Enforcing strict stale-row failure on partial debt shrinkage (explicitly deferred to avoid baseline merge conflicts across concurrent feature PRs).

---

## 2. Architecture & Components

### 2.1 Ruff Selection & Per-File Ratchet (`Tests/lint/ruff_gate.py`, `Tests/lint/ruff_baseline.tsv`)

1. **`pyproject.toml` is the single source of truth for rule selection:**
   - Update `[tool.ruff.lint]` to:
     ```toml
     select = ["F", "B", "ASYNC", "PLE", "BLE001", "RUF100"]
     ```
   - Keep the existing `tldw_chatbook/UI/Screens/library_screen.py = ["F401"]` per-file ignore (pinned by `Tests/Architecture/test_library_support_layer_surface.py`).
   - `ruff_gate.py` reads `[tool.ruff.lint].select` from `pyproject.toml` using Python 3.12 stdlib `tomllib` instead of duplicating a hardcoded `SELECT` constant.

2. **Ruff binary resolution & version guard:**
   - Resolve `ruff` in deterministic order:
     1. `Path(sys.executable).with_name("ruff")` (and `ruff.exe` on Windows)
     2. `REPO_ROOT / ".venv" / "bin" / "ruff"` (and `.venv/Scripts/ruff.exe` on Windows)
     3. `shutil.which("ruff")`
   - If not found, fail loudly (exit 1) with the pinned install instruction (`pip install ruff==0.16.6`).
   - Compare `ruff --version` against `# generated with: ruff <ver>` in `ruff_baseline.tsv`:
     - During normal checks, print a clear warning to `stderr` if versions differ (so local drift is never silent).
     - During `--update-baseline`, exit 1 on version mismatch unless `--allow-version-change` is explicitly passed.

3. **Per-file baseline format (`Tests/lint/ruff_baseline.tsv`):**
   - Replaces `Tests/lint/ruff_baseline.txt` (old file deleted).
   - Header comments record task/ADR reference, pinned `ruff --version`, active `select` list, and regeneration command.
   - Body: sorted rows of `<posix_rel_path>\t<RULE>\t<count>`, sorted lexicographically by `(path, rule)`.
   - Ruff is invoked with `--config <pyproject_path> --output-format json` (passing `--config` explicitly prevents nested or parent `pyproject.toml`/`ruff.toml` files from silently overriding rules, and ensures temp-directory unit tests use the exact repo config). Every finding's `filename` is normalized via:
     ```python
     Path(entry["filename"]).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
     ```
     guaranteeing identical keys across macOS (`/private` symlinks), Linux, and Windows (`\`).
   - Update stale comments referencing `Tests/lint/ruff_baseline.txt` in `pyproject.toml` and `.github/workflows/lint.yml`.

4. **Enforcement semantics:**
   - **Hard zero-`F` invariant:** Any finding whose rule code starts with `F` (e.g. `F401`, `F821`) ALWAYS fails the gate immediately, even if someone hand-edits an `F*` row into `ruff_baseline.tsv`. Loading a baseline containing any `F*` rule also fails immediately. `--update-baseline` refuses to write if any `F*` finding exists.
   - **Per-`(file, rule)` ceiling:** Any `(path, rule)` absent from `ruff_baseline.tsv` defaults to `0`.
     - `current > allowed`: fail (exit 1), printing each offending `(path, rule)` with `current > allowed (+delta)` and the exact offending line numbers from Ruff's JSON payload.
     - `current <= allowed` for all pairs: pass (exit 0). Print total findings vs baseline; if any `(path, rule)` shrank (including baselined rows that dropped to 0), print a concise summary (up to 25 rows + overflow count) reminding the author to lock gains with `--update-baseline`.

### 2.2 Inline Suppression Ratchet (`Tests/lint/suppression_gate.py`, `Tests/lint/suppression_baseline.tsv`)

1. **Tokenize-based scanner (100% stdlib, fast pre-filtered):**
   - Walks every `*.py` file under `tldw_chatbook/` sorted by POSIX relative path.
   - Pre-filters raw file bytes against `rb"noqa|ignore|pragma"` (case-insensitive) so clean files (~2/3 of the repo) skip Python tokenization (~4x faster, ~3.8 s CPU vs ~15 s), while every candidate file still runs `tokenize.open()` + `tokenize.generate_tokens()` inspecting ONLY `tokenize.COMMENT` tokens — eliminating false positives from docstrings or string literals.
   - Raises a loud failure (exit 1) if any candidate source file fails to tokenize.

2. **Tracked suppression kinds (4 separate buckets, counted at most once per `(line, kind)`):**
   - `file_noqa`: file-level suppressions — `#\s*(?:(?:ruff|flake8):\s*noqa|mypy:\s*ignore-errors)\b` (case-insensitive). Kept separate from line-level `noqa` so a file cannot swap a single line-level suppression for a file-wide silencer.
   - `noqa`: line-level `#\s*noqa\b` (matched anywhere in the `COMMENT` token via `re.search`, so combined lines like `# type: ignore[name-defined] # noqa: F821` and `# For Markdown  # noqa: F401` are both caught accurately).
   - `type_ignore`: `#\s*(?:type|pyright|ty):\s*ignore\b` (case-insensitive, future-proofing `TASK-45706` regardless of chosen typechecker).
   - `pragma_no_cover`: `#\s*pragma:\s*no\s+cover\b` (case-insensitive).
   - Each comment token is checked independently for all four buckets and increments each matched bucket at most once per line (preventing prose mentioning `noqa` after a directive from double-counting).

3. **Zero bare line-level `# noqa` policy:**
   - A line-level `#\s*noqa\b(?!\s*:\s*[A-Z0-9])` (omitting explicit rule codes) currently occurs `0` times across `tldw_chatbook/`.
   - `suppression_gate.py` enforces **zero bare line-level `# noqa`** unconditionally (never baselined).

4. **Per-file baseline format (`Tests/lint/suppression_baseline.tsv`):**
   - Header comments + sorted rows of `<posix_rel_path>\t<kind>\t<count>`.
   - Same allow-shrink semantics as `ruff_gate.py`:
     - Any `(path, kind)` with `current > allowed` fails (exit 1) and prints exact `path:line` occurrences.
     - Failure guidance explicitly notes: *"For intentional re-exports, declare `__all__` instead of adding `# noqa: F401`."*
     - Shrinking passes (exit 0) and prints improved rows; `--update-baseline` rewrites the TSV deterministically (refusing if any bare line-level `# noqa` exists).

### 2.3 Layer-Direction Stdlib CLI (`Tests/Architecture/test_layer_direction.py`)

- Add a pure-stdlib `main() -> int` function and `if __name__ == "__main__": sys.exit(main())` entrypoint to `Tests/Architecture/test_layer_direction.py`.
- `main()` runs the four pure-AST checks in order:
  1. `test_no_new_upward_import`
  2. `test_allowlist_has_no_stale_rows`
  3. `test_chachanotes_db_imports_no_chat_module`
  4. `test_widgets_import_nothing_from_ui_screens_at_module_level`
- Deliberately excludes `test_change_review_provider_imports_without_textual` from `main()` because that test spawns a subprocess importing `tldw_chatbook` (which requires installed app dependencies rather than bare stdlib). It continues running under `pytest`.
- Each failing check prints its assertion message without stopping the remaining checks, returning `1` if any failed and `0` otherwise.

### 2.4 Local Preflight & CI Integration

1. **`scripts/preflight.sh`:**
   - Keeps all 13 existing derived-artifact checks in their exact current order (preserving `Tests/CI/test_derived_artifacts_workflow.py::test_local_preflight_runs_the_same_checker_inventory_in_order`).
   - Appends 3 static checks at the end (all continue on failure so one run reports all drift):
     1. `ruff per-file ratchet (and zero-F gate)` → `"$PYTHON" Tests/lint/ruff_gate.py`
     2. `inline suppression ratchet` → `"$PYTHON" Tests/lint/suppression_gate.py`
     3. `layer direction guard` → `"$PYTHON" Tests/Architecture/test_layer_direction.py`

2. **`.github/workflows/lint.yml`:**
   - Keeps `gate-new` (`ruff check tldw_chatbook --select F --output-format concise`, pinned `ruff==0.16.6`).
   - Keeps `gate-ratchet` (`python Tests/lint/ruff_gate.py`, pinned `ruff==0.16.6`) and runs `python -m unittest Tests/lint/test_lint_gates.py` (which exercises all `ruff_gate`, `suppression_gate`, and layer-direction CLI tests, including real-`ruff` integration cases).
   - Adds `gate-suppressions` (stdlib-only, no `pip install`, ADR-359 `runs-on` expression matching `gate-new` and `gate-ratchet`): runs `python Tests/lint/suppression_gate.py` and the stdlib-only unit tests in `Tests/lint/test_lint_gates.py` (any test requiring a live `ruff` binary uses `unittest.skipUnless` when `ruff` is absent, while running unconditionally in `gate-ratchet`).
   - Registers `("lint.yml", "gate-suppressions", "control", "ubuntu-latest")` in `Tests/CI/test_self_hosted_runner_routing.py::ROUTES`.

---

## 3. Error Handling & Edge Cases

- **Deleted or renamed files:** A deleted file drops its count to `0 <= allowed` and passes (printed as an improvement to prune on the next `--update-baseline`). A renamed file that still contains findings fails as a new file until the author either fixes the findings or updates the baseline intentionally — preventing silent debt smuggling via renames.
- **Malformed baseline files:** Invalid line format, negative counts, duplicate `(path, key)` rows, or any `F*` row in `ruff_baseline.tsv` raise a clear error and exit 1.
- **Strings containing `# noqa`:** Ignored by `tokenize.COMMENT` filtering (e.g., `build_remote_worker_bundle.py:815` emitting `"# ruff: noqa"` inside a Python string literal is NOT counted as a suppression in `build_remote_worker_bundle.py`, while line 54 of `remote_worker_bundle.py` IS counted as `file_noqa`).
- **Non-zero Ruff errors (`returncode >= 2`) or invalid JSON:** Syntax/config errors fail loud with stderr printed (exit 1). Unit tests invoking real `ruff` pass `--no-cache` so temp-dir fixtures never pollute the repo's `.ruff_cache`.

---

## 4. Testing Strategy

Create `Tests/lint/test_lint_gates.py` using Python stdlib `unittest` (so it runs both under `pytest` and under bare `python -m unittest` in CI without installing packages):

1. **`ruff_gate` tests (using temp repo trees / injected fake findings + real `ruff` where available):**
   - Fails when File B adds a finding even when File A removes an existing finding of the same rule.
   - Fails when a clean file adds any baselined rule (`BLE001`, `RUF100`, `B904`, etc.).
   - Fails unconditionally on any `F*` finding, and rejects a baseline containing an `F*` row.
   - Refuses `--update-baseline` when any `F*` finding exists or when `ruff` version mismatches without `--allow-version-change`.
   - Passes and reports improvement when debt shrinks.
   - Normalizes Windows and symlinked paths to POSIX repo-relative paths.
2. **`suppression_gate` tests (using temp source trees):**
   - Counts `file_noqa`, `noqa`, `type_ignore`, and `pragma_no_cover` separately.
   - Ignores `# noqa`, `# type: ignore`, `# pragma: no cover`, and `# ruff: noqa` inside string literals and docstrings.
   - Fails when a file swaps a line-level `# noqa` for `# ruff: noqa`.
   - Fails on any bare line-level `# noqa` without explicit rule codes.
   - Fails when any file exceeds its per-kind baseline; passes and prints improvements when counts shrink.
3. **Layer-direction CLI & CI contract tests:**
   - Verify `Tests/Architecture/test_layer_direction.py::main()` returns `0` on the clean repo and `1` when a static check raises `AssertionError`.
   - Run existing `Tests/CI/test_self_hosted_runner_routing.py` and `Tests/CI/test_derived_artifacts_workflow.py` to confirm all workflow and preflight invariants stay green.
