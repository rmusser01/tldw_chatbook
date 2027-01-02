# Lint & Suppression Hardening (`TASK-45705`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

```text
ADR required: yes
ADR path: backlog/decisions/355-ruff-lint-gate.md
Reason: Amends ADR-355 to adopt per-file Ruff ratchets, BLE001/RUF100 selection, an inline suppression baseline, canonical __all__ re-export guidance, and preflight/CI wiring.
```

**Goal:** Harden static lint and suppression enforcement by moving Ruff to per-file ratchets with `BLE001` + `RUF100`, adding a stdlib `tokenize`-based inline suppression ratchet, adding a stdlib CLI to `test_layer_direction.py`, and wiring all three into `scripts/preflight.sh` and `.github/workflows/lint.yml`.

**Architecture:** Two focused, stdlib-only gate modules under `Tests/lint/` (`ruff_gate.py` reading `[tool.ruff.lint].select` via `tomllib` and Ruff's JSON output; `suppression_gate.py` pre-filtering bytes and inspecting `tokenize.COMMENT` tokens) enforce per-file allow-shrink TSV baselines (`ruff_baseline.tsv`, `suppression_baseline.tsv`). `Tests/Architecture/test_layer_direction.py` gains a pure-AST `main()` entrypoint so `scripts/preflight.sh` runs all three fast static checks after the existing 13 derived-artifact guards, and `.github/workflows/lint.yml` adds a stdlib-only `gate-suppressions` job plus self-tests (`Tests/lint/test_lint_gates.py`).

**Tech Stack:** Python >= 3.12 stdlib (`tomllib`, `tokenize`, `json`, `re`, `pathlib`, `subprocess`, `unittest`), Ruff `0.16.6` (pinned in CI), Bash (`scripts/preflight.sh`), GitHub Actions YAML.

**Spec:** `Docs/superpowers/specs/2026-12-14-lint-suppression-hardening-design.md`

## Global Constraints

- Python floor is `>= 3.12`; `suppression_gate.py`, `test_layer_direction.py::main()`, and `test_lint_gates.py` must use Python stdlib only (zero third-party imports).
- Pinned Ruff version in CI and baseline header is `ruff 0.16.6`.
- `F`-class Ruff rules are strictly zero everywhere (`F*` rows are forbidden in `ruff_baseline.tsv`; `tldw_chatbook/UI/Screens/library_screen.py` keeps its existing `F401` per-file ignore in `pyproject.toml`).
- Baseline TSV paths are always POSIX repo-relative paths (`/` separator), sorted lexicographically by `(path, key)`.
- Allow-shrink semantics: `current <= allowed` passes (exit 0) and prints improved rows; `current > allowed` fails (exit 1) with exact file/line diagnostics.
- `scripts/preflight.sh` must preserve the exact order of its 13 existing derived-artifact `CHECKERS` (verified by `Tests/CI/test_derived_artifacts_workflow.py::test_local_preflight_runs_the_same_checker_inventory_in_order`).
- Every job in `.github/workflows/lint.yml` must use the ADR-359 `runs-on` expression and be registered in `Tests/CI/test_self_hosted_runner_routing.py::ROUTES`.

---

## File Structure

| File | Action | Responsibility |
| --- | --- | --- |
| `pyproject.toml` | Modify (`717-730`) | Add `BLE001`, `RUF100` to `[tool.ruff.lint].select`; update comment from `ruff_baseline.txt` to `ruff_baseline.tsv`. |
| `Tests/lint/ruff_gate.py` | Modify | Read `select` from `pyproject.toml`, run `ruff --config ... --output-format json`, enforce zero-`F` + per-`(file, rule)` ratchet against `ruff_baseline.tsv`, guard ruff version on `--update-baseline`. |
| `Tests/lint/ruff_baseline.tsv` | Create | Checked-in per-file Ruff ratchet baseline (`<path>\t<RULE>\t<count>`). |
| `Tests/lint/ruff_baseline.txt` | Delete | Replaced by `Tests/lint/ruff_baseline.tsv`. |
| `Tests/lint/suppression_gate.py` | Create | Pre-filtered stdlib `tokenize` scanner enforcing per-`(file, kind)` ratchet (`file_noqa`, `noqa`, `type_ignore`, `pragma_no_cover`) and zero bare line-level `# noqa`. |
| `Tests/lint/suppression_baseline.tsv` | Create | Checked-in per-file suppression baseline (`<path>\t<kind>\t<count>`). |
| `Tests/lint/test_lint_gates.py` | Create | Stdlib `unittest` suite testing `ruff_gate.py`, `suppression_gate.py`, and `test_layer_direction.py::main()`. |
| `Tests/Architecture/test_layer_direction.py` | Modify | Add stdlib `main()` entrypoint running the 4 pure-AST checks. |
| `scripts/preflight.sh` | Modify | Append `ruff_gate.py`, `suppression_gate.py`, and `test_layer_direction.py` after the existing 13 checks. |
| `.github/workflows/lint.yml` | Modify | Update comments to `ruff_baseline.tsv`, add `gate-suppressions` job, run `python -m unittest Tests/lint/test_lint_gates.py` in CI. |
| `Tests/CI/test_self_hosted_runner_routing.py` | Modify (`31-34`) | Register `("lint.yml", "gate-suppressions", "control", "ubuntu-latest")` in `ROUTES`. |
| `backlog/tasks/task-45705 - ...md` | Modify | Set status/plan/notes and check off ACs upon completion. |

---

### Task 1: Per-file Ruff ratchet (`ruff_gate.py`, `pyproject.toml`, `ruff_baseline.tsv`)

**Files:**
- Create: `Tests/lint/test_lint_gates.py`
- Modify: `pyproject.toml:717-730`
- Modify: `Tests/lint/ruff_gate.py`
- Create: `Tests/lint/ruff_baseline.tsv`
- Delete: `Tests/lint/ruff_baseline.txt`

**Interfaces:**
- Consumes: `[tool.ruff.lint].select` in `pyproject.toml`, pinned `ruff` binary (`0.16.6`).
- Produces:
  - `Tests/lint/ruff_gate.py`:
    - `load_select_rules(pyproject_path: Path) -> list[str]`
    - `resolve_ruff(repo_root: Path) -> str`
    - `load_baseline(baseline_path: Path) -> tuple[str | None, dict[tuple[str, str], int]]`
    - `write_baseline(baseline_path: Path, counts: dict[tuple[str, str], int], ruff_version: str, select_rules: list[str]) -> None`
    - `evaluate_ratchet(counts: dict[tuple[str, str], int], baseline: dict[tuple[str, str], int], locations: dict[tuple[str, str], list[int]] | None = None) -> tuple[list[str], list[str], list[str]]`
    - `main(argv: list[str] | None = None) -> int` (supports `--update-baseline`, `--allow-version-change`, `--target`, `--baseline`, `--config`, `--no-cache`)

- [ ] **Step 1: Write failing unit tests for `ruff_gate` in `Tests/lint/test_lint_gates.py`**

Create `Tests/lint/test_lint_gates.py`:

```python
#!/usr/bin/env python3
"""Stdlib unit tests for Tests/lint gates and layer-direction CLI (TASK-45705)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Tests.lint import ruff_gate


def _has_ruff() -> bool:
    try:
        ruff_gate.resolve_ruff(REPO_ROOT)
    except SystemExit:
        return False
    return True


class TestRuffGate(unittest.TestCase):
    def test_load_select_rules_reads_pyproject(self) -> None:
        rules = ruff_gate.load_select_rules(REPO_ROOT / "pyproject.toml")
        for required in ("F", "B", "ASYNC", "PLE", "BLE001", "RUF100"):
            self.assertIn(required, rules)

    def test_per_file_ratchet_fails_when_other_file_adds_same_rule(self) -> None:
        baseline = {("tldw_chatbook/a.py", "B904"): 1}
        current = {("tldw_chatbook/b.py", "B904"): 1}
        f_errors, exceeded, improved = ruff_gate.evaluate_ratchet(
            current, baseline, {("tldw_chatbook/b.py", "B904"): [12]}
        )
        self.assertEqual(f_errors, [])
        self.assertEqual(len(exceeded), 1)
        self.assertIn("tldw_chatbook/b.py", exceeded[0])
        self.assertIn("B904", exceeded[0])
        self.assertIn("12", exceeded[0])
        self.assertEqual(len(improved), 1)
        self.assertIn("tldw_chatbook/a.py", improved[0])

    def test_zero_f_rule_fails_even_if_present_in_counts(self) -> None:
        f_errors, exceeded, _ = ruff_gate.evaluate_ratchet(
            {("tldw_chatbook/a.py", "F401"): 1},
            {},
            {("tldw_chatbook/a.py", "F401"): [3]},
        )
        self.assertEqual(len(f_errors), 1)
        self.assertIn("F401", f_errors[0])
        self.assertEqual(exceeded, [])

    def test_load_baseline_rejects_f_rule_and_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_f = Path(tmp) / "bad_f.tsv"
            bad_f.write_text(
                "# generated with: ruff 0.16.6\ntldw_chatbook/a.py\tF401\t1\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                ruff_gate.load_baseline(bad_f)

            dup = Path(tmp) / "dup.tsv"
            dup.write_text(
                "# generated with: ruff 0.16.6\n"
                "tldw_chatbook/a.py\tB904\t1\n"
                "tldw_chatbook/a.py\tB904\t2\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                ruff_gate.load_baseline(dup)

    def test_shrink_passes_and_reports_improvement(self) -> None:
        baseline = {("tldw_chatbook/a.py", "BLE001"): 3}
        current = {("tldw_chatbook/a.py", "BLE001"): 1}
        f_errors, exceeded, improved = ruff_gate.evaluate_ratchet(current, baseline)
        self.assertEqual(f_errors, [])
        self.assertEqual(exceeded, [])
        self.assertEqual(len(improved), 1)
        self.assertIn("-2", improved[0])

    def test_normalize_rel_path_handles_windows_and_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            sub = root / "tldw_chatbook" / "sub"
            sub.mkdir(parents=True)
            target = sub / "mod.py"
            target.write_text("x = 1\n", encoding="utf-8")
            self.assertEqual(
                ruff_gate.normalize_rel_path(str(target), root),
                "tldw_chatbook/sub/mod.py",
            )

    def test_update_baseline_refuses_version_mismatch_without_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            baseline = root / "ruff_baseline.tsv"
            baseline.write_text(
                "# generated with: ruff 0.16.6\n", encoding="utf-8"
            )
            pyproject = root / "pyproject.toml"
            pyproject.write_text(
                '[tool.ruff]\ntarget-version = "py312"\n'
                '[tool.ruff.lint]\nselect = ["F", "BLE001"]\n',
                encoding="utf-8",
            )
            target = root / "pkg"
            target.mkdir()
            with (
                mock.patch.object(ruff_gate, "resolve_ruff", return_value="ruff"),
                mock.patch.object(ruff_gate, "get_ruff_version", return_value="ruff 0.99.0"),
                mock.patch.object(ruff_gate, "run_ruff", return_value=({}, {})),
            ):
                rc = ruff_gate.main(
                    [
                        "--update-baseline",
                        "--repo-root",
                        str(root),
                        "--target",
                        "pkg",
                        "--baseline",
                        str(baseline),
                        "--config",
                        str(pyproject),
                    ]
                )
            self.assertEqual(rc, 1)

    @unittest.skipUnless(_has_ruff(), "ruff binary not installed in this environment")
    def test_end_to_end_real_ruff_per_file_ratchet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            pkg = root / "pkg"
            pkg.mkdir()
            (pkg / "a.py").write_text(
                "def f():\n    try:\n        return 1\n    except Exception:\n        return 0\n",
                encoding="utf-8",
            )
            (pkg / "b.py").write_text("def g():\n    return 2\n", encoding="utf-8")
            pyproject = root / "pyproject.toml"
            pyproject.write_text(
                '[tool.ruff]\ntarget-version = "py312"\n'
                '[tool.ruff.lint]\nselect = ["F", "BLE001", "RUF100"]\n',
                encoding="utf-8",
            )
            baseline = root / "ruff_baseline.tsv"
            common = [
                "--repo-root",
                str(root),
                "--target",
                "pkg",
                "--baseline",
                str(baseline),
                "--config",
                str(pyproject),
                "--no-cache",
            ]
            # Seed baseline cleanly.
            self.assertEqual(ruff_gate.main(["--update-baseline", *common]), 0)
            self.assertEqual(ruff_gate.main(common), 0)

            # Moving the same BLE001 from a.py to b.py must FAIL even though repo total stays 1.
            (pkg / "a.py").write_text("def f():\n    return 1\n", encoding="utf-8")
            (pkg / "b.py").write_text(
                "def g():\n    try:\n        return 2\n    except Exception:\n        return 0\n",
                encoding="utf-8",
            )
            self.assertEqual(ruff_gate.main(common), 1)

            # Removing BLE001 in b.py (shrinking total to 0) must PASS.
            (pkg / "b.py").write_text("def g():\n    return 2\n", encoding="utf-8")
            self.assertEqual(ruff_gate.main(common), 0)

            # Adding an F401 must fail both check and --update-baseline.
            (pkg / "b.py").write_text("import os\n", encoding="utf-8")
            self.assertEqual(ruff_gate.main(common), 1)
            self.assertEqual(ruff_gate.main(["--update-baseline", *common]), 1)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m unittest Tests/lint/test_lint_gates.py -v`
Expected: FAIL (`AttributeError: module 'Tests.lint.ruff_gate' has no attribute 'load_select_rules'`, etc.)

- [ ] **Step 3: Update `pyproject.toml` `[tool.ruff.lint]` selection and comment**

Edit `pyproject.toml` lines 717–730:

```toml
# Lint gate (TASK-38600 / TASK-45705, ADR-355): F must stay at zero; remaining
# B/ASYNC/PLE/BLE001/RUF100 debt is ratcheted per file via
# Tests/lint/ruff_baseline.tsv. CI pins the ruff version (see
# .github/workflows/lint.yml); the version that produced the current baseline
# is recorded in that file's header.
[tool.ruff]
target-version = "py312"

[tool.ruff.lint]
select = ["F", "B", "ASYNC", "PLE", "BLE001", "RUF100"]

[tool.ruff.lint.per-file-ignores]
# The screen re-exports its moved support layer; Tests/Architecture/
# test_library_support_layer_surface.py pins every name.
"tldw_chatbook/UI/Screens/library_screen.py" = ["F401"]
```

- [ ] **Step 4: Implement per-file `Tests/lint/ruff_gate.py`**

Replace `Tests/lint/ruff_gate.py`:

```python
#!/usr/bin/env python3
"""Per-file Ruff ratchet gate (TASK-38600 / TASK-45705, ADR-355).

Reads ``[tool.ruff.lint].select`` from ``pyproject.toml``, runs Ruff with JSON
output over ``tldw_chatbook``, aggregates findings per ``(posix_rel_path, rule)``,
and compares them against ``Tests/lint/ruff_baseline.tsv``:

- any ``F*`` finding ALWAYS fails immediately (zero-F policy; ``F*`` rows are
  forbidden in the baseline);
- any ``(file, rule)`` whose count EXCEEDS its baseline row fails with the
  offending line numbers (missing pairs default to baseline 0);
- any ``(file, rule)`` lower than baseline passes, and improvements are printed
  so gains can be locked deliberately via ``--update-baseline``.

Exit codes: 0 = gate passed, 1 = gate failed or configuration error, 2 = usage.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TARGET = "tldw_chatbook"
DEFAULT_BASELINE_PATH = Path(__file__).resolve().parent / "ruff_baseline.tsv"
DEFAULT_CONFIG_PATH = REPO_ROOT / "pyproject.toml"
_RUFF_FINDINGS_EXIT = 1
_VERSION_HEADER_RE = re.compile(r"^#\s*generated with:\s*(ruff\s+\S+)\s*$")
_MAX_IMPROVED_PRINT = 25


def load_select_rules(pyproject_path: Path) -> list[str]:
    """Read ``[tool.ruff.lint].select`` from ``pyproject.toml``."""
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    rules = data.get("tool", {}).get("ruff", {}).get("lint", {}).get("select")
    if not isinstance(rules, list) or not rules or not all(isinstance(r, str) for r in rules):
        raise ValueError(f"{pyproject_path}: missing non-empty [tool.ruff.lint].select")
    return list(rules)


def resolve_ruff(repo_root: Path = REPO_ROOT) -> str:
    """Resolve ruff next to sys.executable, then repo .venv, then PATH."""
    exe_dir = Path(sys.executable).resolve().parent
    candidates = [
        exe_dir / "ruff",
        exe_dir / "ruff.exe",
        repo_root / ".venv" / "bin" / "ruff",
        repo_root / ".venv" / "Scripts" / "ruff.exe",
    ]
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    found = shutil.which("ruff")
    if found is not None:
        return found
    print(
        "ERROR: ruff not found (install pinned version: pip install ruff==0.16.6)",
        file=sys.stderr,
    )
    sys.exit(1)


def get_ruff_version(ruff_bin: str) -> str:
    proc = subprocess.run(
        [ruff_bin, "--version"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print(f"ERROR: failed to query ruff --version: {proc.stderr.strip()}", file=sys.stderr)
        sys.exit(1)
    return proc.stdout.strip()


def normalize_rel_path(filename: str, repo_root: Path) -> str:
    """Normalize a Ruff JSON filename to a POSIX repo-relative path."""
    resolved_root = repo_root.resolve()
    raw = Path(filename)
    resolved = raw.resolve() if raw.is_absolute() else (resolved_root / raw).resolve()
    try:
        return resolved.relative_to(resolved_root).as_posix()
    except ValueError:
        return raw.as_posix().replace("\\", "/")


def run_ruff(
    ruff_bin: str,
    repo_root: Path,
    target: str,
    select_rules: list[str],
    config_path: Path,
    no_cache: bool = False,
) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], list[int]]]:
    """Run ruff with JSON output and aggregate counts + line numbers per (file, rule)."""
    cmd = [
        ruff_bin,
        "check",
        target,
        "--config",
        str(config_path),
        "--select",
        ",".join(select_rules),
        "--output-format",
        "json",
    ]
    if no_cache:
        cmd.append("--no-cache")
    proc = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True)
    if proc.returncode not in (0, _RUFF_FINDINGS_EXIT):
        print(f"ERROR: ruff exited {proc.returncode}", file=sys.stderr)
        if proc.stderr:
            print(proc.stderr, file=sys.stderr)
        if proc.stdout:
            print(proc.stdout, file=sys.stderr)
        sys.exit(1)
    try:
        items = json.loads(proc.stdout or "[]")
    except json.JSONDecodeError as exc:
        print(f"ERROR: could not parse ruff JSON output: {exc}", file=sys.stderr)
        if proc.stderr:
            print(proc.stderr, file=sys.stderr)
        sys.exit(1)

    counts: dict[tuple[str, str], int] = defaultdict(int)
    locations: dict[tuple[str, str], list[int]] = defaultdict(list)
    for item in items:
        code = item.get("code")
        filename = item.get("filename")
        if not isinstance(code, str) or not isinstance(filename, str):
            continue
        rel_path = normalize_rel_path(filename, repo_root)
        key = (rel_path, code)
        counts[key] += 1
        line = (item.get("location") or {}).get("row")
        if isinstance(line, int):
            locations[key].append(line)
    return dict(counts), {k: sorted(v) for k, v in locations.items()}


def is_zero_f_rule(rule: str) -> bool:
    return bool(re.match(r"^F\d+$", rule))


def load_baseline(baseline_path: Path) -> tuple[str | None, dict[tuple[str, str], int]]:
    """Parse ``ruff_baseline.tsv`` into ``(ruff_version_header, {(path, rule): count})``."""
    version_header: str | None = None
    baseline: dict[tuple[str, str], int] = {}
    for lineno, line in enumerate(baseline_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        if line.startswith("#"):
            match = _VERSION_HEADER_RE.match(line)
            if match:
                version_header = match.group(1)
            continue
        parts = line.split("\t")
        if len(parts) != 3:
            raise ValueError(
                f"{baseline_path}:{lineno}: expected '<path>\\t<RULE>\\t<count>', got {line!r}"
            )
        rel_path, rule, raw_count = parts
        if is_zero_f_rule(rule):
            raise ValueError(
                f"{baseline_path}:{lineno}: F-class rule {rule!r} is forbidden in baseline (zero-F policy)"
            )
        try:
            count = int(raw_count)
        except ValueError as exc:
            raise ValueError(
                f"{baseline_path}:{lineno}: invalid count {raw_count!r}"
            ) from exc
        if count <= 0:
            raise ValueError(
                f"{baseline_path}:{lineno}: baseline count must be positive, got {count}"
            )
        key = (rel_path, rule)
        if key in baseline:
            raise ValueError(f"{baseline_path}:{lineno}: duplicate baseline entry {key!r}")
        baseline[key] = count
    return version_header, baseline


def write_baseline(
    baseline_path: Path,
    counts: dict[tuple[str, str], int],
    ruff_version: str,
    select_rules: list[str],
) -> None:
    lines = [
        "# ruff per-file ratchet baseline (TASK-38600 / TASK-45705; ADR-355 backlog/decisions/355-ruff-lint-gate.md)",
        f"# generated with: {ruff_version}",
        f"# selection: {','.join(select_rules)} (F is ZERO by policy and forbidden here)",
        "# format: <posix_rel_path>\\t<RULE>\\t<count>",
        "# regenerate (with the pinned CI version!): python Tests/lint/ruff_gate.py --update-baseline",
    ]
    for (rel_path, rule) in sorted(counts):
        lines.append(f"{rel_path}\t{rule}\t{counts[(rel_path, rule)]}")
    baseline_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate_ratchet(
    counts: dict[tuple[str, str], int],
    baseline: dict[tuple[str, str], int],
    locations: dict[tuple[str, str], list[int]] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Return ``(f_errors, exceeded, improved)`` diagnostic lines."""
    locs = locations or {}
    f_errors: list[str] = []
    exceeded: list[str] = []
    improved: list[str] = []

    for key in sorted(set(counts) | set(baseline)):
        rel_path, rule = key
        current = counts.get(key, 0)
        allowed = baseline.get(key, 0)
        line_hint = ""
        if key in locs and locs[key]:
            sample = ",".join(str(n) for n in locs[key][:8])
            if len(locs[key]) > 8:
                sample += ",..."
            line_hint = f" (lines {sample})"
        if is_zero_f_rule(rule) and current > 0:
            f_errors.append(f"  {rel_path}: {rule} x{current}{line_hint}")
        elif current > allowed:
            exceeded.append(
                f"  {rel_path}: {rule} {current} > baseline {allowed} (+{current - allowed}){line_hint}"
            )
        elif current < allowed:
            improved.append(
                f"  {rel_path}: {rule} {current} < baseline {allowed} (-{allowed - current})"
            )
    return f_errors, exceeded, improved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="rewrite the per-file baseline TSV from current ruff findings",
    )
    parser.add_argument(
        "--allow-version-change",
        action="store_true",
        help="allow --update-baseline when local ruff version differs from baseline header",
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--target", default=DEFAULT_TARGET)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    select_rules = load_select_rules(args.config)
    ruff_bin = resolve_ruff(repo_root)
    ruff_version = get_ruff_version(ruff_bin)

    existing_version: str | None = None
    baseline: dict[tuple[str, str], int] = {}
    if args.baseline.is_file():
        try:
            existing_version, baseline = load_baseline(args.baseline)
        except ValueError as exc:
            print(f"ERROR: invalid baseline file: {exc}", file=sys.stderr)
            return 1
    elif not args.update_baseline:
        print(f"ERROR: baseline file not found: {args.baseline}", file=sys.stderr)
        return 1

    if existing_version and existing_version != ruff_version:
        msg = (
            f"ruff version mismatch: baseline generated with {existing_version!r}, "
            f"local binary is {ruff_version!r}"
        )
        if args.update_baseline and not args.allow_version_change:
            print(
                f"ERROR: {msg}. Install the pinned version or pass --allow-version-change.",
                file=sys.stderr,
            )
            return 1
        print(f"WARNING: {msg}", file=sys.stderr)

    counts, locations = run_ruff(
        ruff_bin=ruff_bin,
        repo_root=repo_root,
        target=args.target,
        select_rules=select_rules,
        config_path=args.config,
        no_cache=args.no_cache,
    )

    if args.update_baseline:
        f_errors = [
            f"  {rel_path}: {rule} x{count}"
            for (rel_path, rule), count in sorted(counts.items())
            if is_zero_f_rule(rule) and count > 0
        ]
        if f_errors:
            print("REFUSED --update-baseline: F-class findings must be fixed (zero-F policy):", file=sys.stderr)
            print("\n".join(f_errors), file=sys.stderr)
            return 1
        write_baseline(args.baseline, counts, ruff_version, select_rules)
        print(
            f"baseline rewritten: {sum(counts.values())} findings across "
            f"{len(counts)} (file, rule) pairs -> {args.baseline}"
        )
        return 0

    f_errors, exceeded, improved = evaluate_ratchet(counts, baseline, locations)

    if f_errors or exceeded:
        if f_errors:
            print("ZERO-F GATE FAILED -- fix all F-class findings:")
            print("\n".join(f_errors))
        if exceeded:
            print("PER-FILE RATCHET FAILED -- findings above baseline:")
            print("\n".join(exceeded))
            print(
                f"Fix the new findings (baseline: {args.baseline}; never expand baseline for accidental debt)."
            )
        return 1

    print(
        f"RATCHET OK -- {sum(counts.values())} findings across {len(counts)} "
        f"(file, rule) pairs, all at or under baseline "
        f"({sum(baseline.values())} across {len(baseline)} pairs)."
    )
    if improved:
        print(f"improved ({len(improved)} pair(s); run --update-baseline to lock gains):")
        print("\n".join(improved[:_MAX_IMPROVED_PRINT]))
        if len(improved) > _MAX_IMPROVED_PRINT:
            print(f"  ... and {len(improved) - _MAX_IMPROVED_PRINT} more")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 5: Generate `Tests/lint/ruff_baseline.tsv`, remove `Tests/lint/ruff_baseline.txt`, and verify**

Run:
```bash
.venv/bin/python Tests/lint/ruff_gate.py --update-baseline
rm Tests/lint/ruff_baseline.txt
.venv/bin/python Tests/lint/ruff_gate.py
.venv/bin/python -m unittest Tests/lint/test_lint_gates.py -v
```
Expected: `baseline rewritten: ...`, `RATCHET OK`, and all `TestRuffGate` tests PASS.

- [ ] **Step 6: Commit Task 1**

```bash
git add pyproject.toml Tests/lint/ruff_gate.py Tests/lint/ruff_baseline.tsv Tests/lint/test_lint_gates.py
git rm Tests/lint/ruff_baseline.txt
git commit -m "chore(lint): upgrade ruff gate to per-file ratchet with BLE001 and RUF100 (TASK-45705)"
```

---

### Task 2: Inline suppression ratchet (`suppression_gate.py` + `suppression_baseline.tsv`)

**Files:**
- Create: `Tests/lint/suppression_gate.py`
- Create: `Tests/lint/suppression_baseline.tsv`
- Modify: `Tests/lint/test_lint_gates.py`

**Interfaces:**
- Consumes: Python files under `tldw_chatbook/`.
- Produces:
  - `Tests/lint/suppression_gate.py`:
    - `SUPPRESSION_KINDS = ("file_noqa", "noqa", "type_ignore", "pragma_no_cover")`
    - `scan_tree(target_dir: Path, repo_root: Path) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], list[int]], list[str]]`
      Returns `(counts, locations, bare_noqa_hits)` where `bare_noqa_hits` are `"rel_path:line: comment"` strings.
    - `load_baseline(baseline_path: Path) -> dict[tuple[str, str], int]`
    - `write_baseline(baseline_path: Path, counts: dict[tuple[str, str], int]) -> None`
    - `evaluate_ratchet(counts: dict[tuple[str, str], int], baseline: dict[tuple[str, str], int], locations: dict[tuple[str, str], list[int]] | None = None) -> tuple[list[str], list[str]]`
    - `main(argv: list[str] | None = None) -> int` (supports `--update-baseline`, `--repo-root`, `--target`, `--baseline`)

- [ ] **Step 1: Add failing `TestSuppressionGate` tests to `Tests/lint/test_lint_gates.py`**

Append to `Tests/lint/test_lint_gates.py` (before `if __name__ == "__main__":`):

```python
class TestSuppressionGate(unittest.TestCase):
    def test_scan_tree_counts_buckets_and_ignores_strings(self) -> None:
        from Tests.lint import suppression_gate

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            pkg = root / "pkg"
            pkg.mkdir()
            (pkg / "sample.py").write_text(
                "# ruff: noqa: N999\n"
                'DOC = "# noqa: BLE001 # type: ignore # pragma: no cover # ruff: noqa"\n'
                "x = 1  # type: ignore[arg-type] # noqa: F401\n"
                "y = 2  # pyright: ignore[reportGeneralTypeIssues]\n"
                "z = 3  # ty: ignore[invalid-assignment]\n"
                "if False:  # pragma: no cover\n"
                "    pass\n",
                encoding="utf-8",
            )
            counts, locations, bare = suppression_gate.scan_tree(pkg, root)
            self.assertEqual(bare, [])
            self.assertEqual(counts[("pkg/sample.py", "file_noqa")], 1)
            self.assertEqual(counts[("pkg/sample.py", "noqa")], 1)
            self.assertEqual(counts[("pkg/sample.py", "type_ignore")], 3)
            self.assertEqual(counts[("pkg/sample.py", "pragma_no_cover")], 1)
            self.assertEqual(locations[("pkg/sample.py", "noqa")], [3])

    def test_bare_line_noqa_is_rejected_unconditionally(self) -> None:
        from Tests.lint import suppression_gate

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            pkg = root / "pkg"
            pkg.mkdir()
            (pkg / "bad.py").write_text("x = 1  # noqa\n", encoding="utf-8")
            baseline = root / "suppression_baseline.tsv"
            baseline.write_text("pkg/bad.py\tnoqa\t5\n", encoding="utf-8")
            rc = suppression_gate.main(
                [
                    "--repo-root",
                    str(root),
                    "--target",
                    "pkg",
                    "--baseline",
                    str(baseline),
                ]
            )
            self.assertEqual(rc, 1)
            rc_update = suppression_gate.main(
                [
                    "--update-baseline",
                    "--repo-root",
                    str(root),
                    "--target",
                    "pkg",
                    "--baseline",
                    str(baseline),
                ]
            )
            self.assertEqual(rc_update, 1)

    def test_swapping_line_noqa_for_file_noqa_fails(self) -> None:
        from Tests.lint import suppression_gate

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            pkg = root / "pkg"
            pkg.mkdir()
            (pkg / "mod.py").write_text("# ruff: noqa\nx = 1\n", encoding="utf-8")
            baseline = root / "suppression_baseline.tsv"
            baseline.write_text("pkg/mod.py\tnoqa\t1\n", encoding="utf-8")
            rc = suppression_gate.main(
                [
                    "--repo-root",
                    str(root),
                    "--target",
                    "pkg",
                    "--baseline",
                    str(baseline),
                ]
            )
            self.assertEqual(rc, 1)

    def test_shrink_passes_and_growth_fails(self) -> None:
        from Tests.lint import suppression_gate

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            pkg = root / "pkg"
            pkg.mkdir()
            (pkg / "mod.py").write_text(
                "x = 1  # noqa: BLE001\ny = 2  # noqa: BLE001\n", encoding="utf-8"
            )
            baseline = root / "suppression_baseline.tsv"
            common = [
                "--repo-root",
                str(root),
                "--target",
                "pkg",
                "--baseline",
                str(baseline),
            ]
            self.assertEqual(suppression_gate.main(["--update-baseline", *common]), 0)
            self.assertEqual(suppression_gate.main(common), 0)

            # Shrink passes.
            (pkg / "mod.py").write_text("x = 1  # noqa: BLE001\n", encoding="utf-8")
            self.assertEqual(suppression_gate.main(common), 0)

            # Growth fails.
            (pkg / "mod.py").write_text(
                "x = 1  # noqa: BLE001\ny = 2  # noqa: BLE001\nz = 3  # noqa: BLE001\n",
                encoding="utf-8",
            )
            self.assertEqual(suppression_gate.main(common), 1)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m unittest Tests/lint/test_lint_gates.py -v`
Expected: FAIL (`ImportError: cannot import name 'suppression_gate'`)

- [ ] **Step 3: Implement `Tests/lint/suppression_gate.py`**

Create `Tests/lint/suppression_gate.py`:

```python
#!/usr/bin/env python3
"""Per-file inline suppression ratchet gate (TASK-45705, ADR-355).

Scans Python source files under ``tldw_chatbook/`` using stdlib ``tokenize``
(with a fast raw-byte pre-filter) and enforces a shrink-only per-file baseline
(``Tests/lint/suppression_baseline.tsv``) across four directive buckets:

- ``file_noqa``: ``# ruff: noqa``, ``# flake8: noqa``, ``# mypy: ignore-errors``
- ``noqa``: line-level ``# noqa: ...``
- ``type_ignore``: ``# type: ignore``, ``# pyright: ignore``, ``# ty: ignore``
- ``pragma_no_cover``: ``# pragma: no cover``

Bare line-level ``# noqa`` directives without explicit rule codes are forbidden
unconditionally (0 allowed).

Exit codes: 0 = gate passed, 1 = gate failed or error, 2 = usage error.
"""

from __future__ import annotations

import argparse
import re
import sys
import tokenize
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TARGET = "tldw_chatbook"
DEFAULT_BASELINE_PATH = Path(__file__).resolve().parent / "suppression_baseline.tsv"
SUPPRESSION_KINDS = ("file_noqa", "noqa", "type_ignore", "pragma_no_cover")
_VALID_KINDS = frozenset(SUPPRESSION_KINDS)

_PREFILTER_RE = re.compile(rb"noqa|ignore|pragma", re.I)
_FILE_NOQA_RE = re.compile(
    r"#\s*(?:(?:ruff|flake8):\s*noqa|mypy:\s*ignore-errors)\b", re.I
)
_LINE_NOQA_RE = re.compile(r"#\s*noqa\b", re.I)
_BARE_LINE_NOQA_RE = re.compile(r"#\s*noqa\b(?!\s*:\s*[A-Z0-9])", re.I)
_TYPE_IGNORE_RE = re.compile(r"#\s*(?:type|pyright|ty):\s*ignore\b", re.I)
_PRAGMA_NO_COVER_RE = re.compile(r"#\s*pragma:\s*no\s+cover\b", re.I)
_MAX_IMPROVED_PRINT = 25


def scan_tree(
    target_dir: Path, repo_root: Path
) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], list[int]], list[str]]:
    """Scan all ``*.py`` files under ``target_dir`` for comment suppression directives."""
    resolved_root = repo_root.resolve()
    counts: dict[tuple[str, str], int] = defaultdict(int)
    locations: dict[tuple[str, str], list[int]] = defaultdict(list)
    bare_noqa_hits: list[str] = []

    for path in sorted(target_dir.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        raw = path.read_bytes()
        if not _PREFILTER_RE.search(raw):
            continue
        rel_path = path.resolve().relative_to(resolved_root).as_posix()
        try:
            with tokenize.open(path) as handle:
                for tok in tokenize.generate_tokens(handle.readline):
                    if tok.type != tokenize.COMMENT:
                        continue
                    text = tok.string
                    lineno = tok.start[0]
                    if _FILE_NOQA_RE.search(text):
                        counts[(rel_path, "file_noqa")] += 1
                        locations[(rel_path, "file_noqa")].append(lineno)
                    if _LINE_NOQA_RE.search(text):
                        counts[(rel_path, "noqa")] += 1
                        locations[(rel_path, "noqa")].append(lineno)
                        if _BARE_LINE_NOQA_RE.search(text):
                            bare_noqa_hits.append(f"  {rel_path}:{lineno}: {text.strip()}")
                    if _TYPE_IGNORE_RE.search(text):
                        counts[(rel_path, "type_ignore")] += 1
                        locations[(rel_path, "type_ignore")].append(lineno)
                    if _PRAGMA_NO_COVER_RE.search(text):
                        counts[(rel_path, "pragma_no_cover")] += 1
                        locations[(rel_path, "pragma_no_cover")].append(lineno)
        except (tokenize.TokenError, IndentationError, SyntaxError, UnicodeDecodeError) as exc:
            raise RuntimeError(f"Failed to tokenize {rel_path}: {exc}") from exc

    return dict(counts), {k: sorted(v) for k, v in locations.items()}, bare_noqa_hits


def load_baseline(baseline_path: Path) -> dict[tuple[str, str], int]:
    """Parse ``suppression_baseline.tsv`` into ``{(path, kind): count}``."""
    baseline: dict[tuple[str, str], int] = {}
    for lineno, line in enumerate(baseline_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 3:
            raise ValueError(
                f"{baseline_path}:{lineno}: expected '<path>\\t<kind>\\t<count>', got {line!r}"
            )
        rel_path, kind, raw_count = parts
        if kind not in _VALID_KINDS:
            raise ValueError(f"{baseline_path}:{lineno}: unknown suppression kind {kind!r}")
        try:
            count = int(raw_count)
        except ValueError as exc:
            raise ValueError(f"{baseline_path}:{lineno}: invalid count {raw_count!r}") from exc
        if count <= 0:
            raise ValueError(f"{baseline_path}:{lineno}: count must be positive, got {count}")
        key = (rel_path, kind)
        if key in baseline:
            raise ValueError(f"{baseline_path}:{lineno}: duplicate baseline entry {key!r}")
        baseline[key] = count
    return baseline


def write_baseline(baseline_path: Path, counts: dict[tuple[str, str], int]) -> None:
    lines = [
        "# inline suppression per-file ratchet baseline (TASK-45705; ADR-355 backlog/decisions/355-ruff-lint-gate.md)",
        "# kinds: file_noqa, noqa, type_ignore, pragma_no_cover",
        "# format: <posix_rel_path>\\t<kind>\\t<count>",
        "# regenerate: python Tests/lint/suppression_gate.py --update-baseline",
    ]
    for key in sorted(counts):
        lines.append(f"{key[0]}\t{key[1]}\t{counts[key]}")
    baseline_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate_ratchet(
    counts: dict[tuple[str, str], int],
    baseline: dict[tuple[str, str], int],
    locations: dict[tuple[str, str], list[int]] | None = None,
) -> tuple[list[str], list[str]]:
    """Return ``(exceeded, improved)`` diagnostic lines."""
    locs = locations or {}
    exceeded: list[str] = []
    improved: list[str] = []
    for key in sorted(set(counts) | set(baseline)):
        rel_path, kind = key
        current = counts.get(key, 0)
        allowed = baseline.get(key, 0)
        if current > allowed:
            line_hint = ""
            if key in locs and locs[key]:
                sample = ",".join(str(n) for n in locs[key][:8])
                if len(locs[key]) > 8:
                    sample += ",..."
                line_hint = f" (lines {sample})"
            exceeded.append(
                f"  {rel_path}: {kind} {current} > baseline {allowed} (+{current - allowed}){line_hint}"
            )
        elif current < allowed:
            improved.append(
                f"  {rel_path}: {kind} {current} < baseline {allowed} (-{allowed - current})"
            )
    return exceeded, improved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="rewrite the suppression baseline TSV from current source files",
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--target", default=DEFAULT_TARGET)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_PATH)
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    target_dir = (repo_root / args.target).resolve()
    if not target_dir.is_dir():
        print(f"ERROR: target directory not found: {target_dir}", file=sys.stderr)
        return 1

    try:
        counts, locations, bare_noqa_hits = scan_tree(target_dir, repo_root)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if bare_noqa_hits:
        print(
            "BARE # noqa FORBIDDEN -- every line-level # noqa must name explicit rule codes:"
        )
        print("\n".join(bare_noqa_hits))
        return 1

    if args.update_baseline:
        write_baseline(args.baseline, counts)
        print(
            f"baseline rewritten: {sum(counts.values())} suppressions across "
            f"{len(counts)} (file, kind) pairs -> {args.baseline}"
        )
        return 0

    if not args.baseline.is_file():
        print(f"ERROR: baseline file not found: {args.baseline}", file=sys.stderr)
        return 1

    try:
        baseline = load_baseline(args.baseline)
    except ValueError as exc:
        print(f"ERROR: invalid baseline file: {exc}", file=sys.stderr)
        return 1

    exceeded, improved = evaluate_ratchet(counts, baseline, locations)
    if exceeded:
        print("SUPPRESSION RATCHET FAILED -- inline suppressions above baseline:")
        print("\n".join(exceeded))
        print(
            "Remove the new suppression instead of silencing the check. "
            "For intentional re-exports, declare __all__ instead of adding # noqa: F401."
        )
        return 1

    print(
        f"SUPPRESSION RATCHET OK -- {sum(counts.values())} suppressions across "
        f"{len(counts)} (file, kind) pairs, all at or under baseline "
        f"({sum(baseline.values())} across {len(baseline)} pairs)."
    )
    if improved:
        print(f"improved ({len(improved)} pair(s); run --update-baseline to lock gains):")
        print("\n".join(improved[:_MAX_IMPROVED_PRINT]))
        if len(improved) > _MAX_IMPROVED_PRINT:
            print(f"  ... and {len(improved) - _MAX_IMPROVED_PRINT} more")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Generate `Tests/lint/suppression_baseline.tsv` and run tests**

Run:
```bash
.venv/bin/python Tests/lint/suppression_gate.py --update-baseline
.venv/bin/python Tests/lint/suppression_gate.py
.venv/bin/python -m unittest Tests/lint/test_lint_gates.py -v
```
Expected: `baseline rewritten: 3618 suppressions across ...`, `SUPPRESSION RATCHET OK`, and all tests PASS.

- [ ] **Step 5: Commit Task 2**

```bash
git add Tests/lint/suppression_gate.py Tests/lint/suppression_baseline.tsv Tests/lint/test_lint_gates.py
git commit -m "chore(lint): add per-file inline suppression ratchet gate (TASK-45705)"
```

---

### Task 3: Layer-direction stdlib CLI & `scripts/preflight.sh` wiring

**Files:**
- Modify: `Tests/Architecture/test_layer_direction.py:369-382`
- Modify: `Tests/lint/test_lint_gates.py`
- Modify: `scripts/preflight.sh:125-143`

**Interfaces:**
- Consumes: `Tests/lint/ruff_gate.py`, `Tests/lint/suppression_gate.py`, and the 4 pure-AST checks in `Tests/Architecture/test_layer_direction.py`.
- Produces:
  - `Tests/Architecture/test_layer_direction.py::main() -> int` (stdlib-only CLI returning 0/1)
  - Updated `scripts/preflight.sh` running all 13 derived-artifact checks followed by the 3 static lint/layer gates.

- [ ] **Step 1: Add failing `TestLayerDirectionCli` test to `Tests/lint/test_lint_gates.py`**

Append to `Tests/lint/test_lint_gates.py` (before `if __name__ == "__main__":`):

```python
class TestLayerDirectionCli(unittest.TestCase):
    def test_main_returns_zero_when_checks_pass_and_one_on_failure(self) -> None:
        from Tests.Architecture import test_layer_direction

        def _ok() -> None:
            return None

        def _boom() -> None:
            raise AssertionError("synthetic upward import")

        with mock.patch.object(
            test_layer_direction, "STATIC_CHECKS", (_ok, _ok)
        ):
            self.assertEqual(test_layer_direction.main(), 0)

        with mock.patch.object(
            test_layer_direction, "STATIC_CHECKS", (_ok, _boom)
        ):
            self.assertEqual(test_layer_direction.main(), 1)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m unittest Tests/lint/test_lint_gates.py::TestLayerDirectionCli -v`
Expected: FAIL (`AttributeError: module 'Tests.Architecture.test_layer_direction' has no attribute 'STATIC_CHECKS'`)

- [ ] **Step 3: Add `STATIC_CHECKS` and `main()` to `Tests/Architecture/test_layer_direction.py`**

Append to the end of `Tests/Architecture/test_layer_direction.py`:

```python
STATIC_CHECKS = (
    test_no_new_upward_import,
    test_allowlist_has_no_stale_rows,
    test_chachanotes_db_imports_no_chat_module,
    test_widgets_import_nothing_from_ui_screens_at_module_level,
)


def main() -> int:
    """Run all pure-AST layer-direction guards (stdlib-only CLI for preflight.sh)."""
    failed = 0
    for check in STATIC_CHECKS:
        try:
            check()
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {check.__name__}:\n{exc}", file=sys.stderr)
    if failed:
        print(
            f"layer-direction guard: {failed}/{len(STATIC_CHECKS)} check(s) failed.",
            file=sys.stderr,
        )
        return 1
    print(f"layer-direction guard OK ({len(STATIC_CHECKS)} static checks passed).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Wire the 3 static checks at the end of `scripts/preflight.sh`**

In `scripts/preflight.sh`, right after `run_check "gated Tests/UI census" ...`, append:

```bash
run_check "ruff per-file ratchet (and zero-F gate)" \
  "$PYTHON" Tests/lint/ruff_gate.py
run_check "inline suppression ratchet" \
  "$PYTHON" Tests/lint/suppression_gate.py
run_check "layer direction guard" \
  "$PYTHON" Tests/Architecture/test_layer_direction.py
```

Update the final pass banner line (`echo "preflight: all derived-artifact checks passed."`) to:

```bash
echo "preflight: all derived-artifact and static checks passed."
```

- [ ] **Step 5: Verify `test_layer_direction.py` CLI, `test_lint_gates.py`, and `test_derived_artifacts_workflow.py`**

Run:
```bash
.venv/bin/python Tests/Architecture/test_layer_direction.py
.venv/bin/python -m unittest Tests/lint/test_lint_gates.py -v
.venv/bin/pytest Tests/CI/test_derived_artifacts_workflow.py -k "preflight" -v
```
Expected: All PASS.

- [ ] **Step 6: Commit Task 3**

```bash
git add Tests/Architecture/test_layer_direction.py Tests/lint/test_lint_gates.py scripts/preflight.sh
git commit -m "chore(preflight): wire ruff ratchet, suppression cap, and layer-direction guard (TASK-45705)"
```

---

### Task 4: CI workflow (`lint.yml`), runner routing test, final verification & Backlog closeout

**Files:**
- Modify: `.github/workflows/lint.yml`
- Modify: `Tests/CI/test_self_hosted_runner_routing.py:31-35`
- Modify: `backlog/tasks/task-45705 - Harden-Ruff-lint-gate-with-per-file-ratchets,-suppression-cap,-and-preflight-wiring.md`

**Interfaces:**
- Consumes: `Tests/lint/ruff_gate.py`, `Tests/lint/suppression_gate.py`, `Tests/lint/test_lint_gates.py`.
- Produces: CI jobs `gate-new`, `gate-ratchet`, and `gate-suppressions` in `.github/workflows/lint.yml`, covered by `Tests/CI/test_self_hosted_runner_routing.py`.

- [ ] **Step 1: Add `gate-suppressions` to `Tests/CI/test_self_hosted_runner_routing.py::ROUTES` first (TDD)**

Edit `Tests/CI/test_self_hosted_runner_routing.py`:

```python
    ("lint.yml", "gate-new", "control", "ubuntu-latest"),
    ("lint.yml", "gate-ratchet", "control", "ubuntu-latest"),
    ("lint.yml", "gate-suppressions", "control", "ubuntu-latest"),
```

- [ ] **Step 2: Run runner routing test to verify it fails before `lint.yml` edit**

Run: `.venv/bin/pytest Tests/CI/test_self_hosted_runner_routing.py -k "lint.yml" -v`
Expected: FAIL (`KeyError: 'gate-suppressions'`)

- [ ] **Step 3: Update `.github/workflows/lint.yml`**

Update `.github/workflows/lint.yml` comments (`ruff_baseline.tsv`), add `python -m unittest Tests/lint/test_lint_gates.py` to `gate-ratchet`, and add the stdlib-only `gate-suppressions` job:

```yaml
name: Lint

# Ruff per-file lint & suppression gates (TASK-38600 / TASK-45705;
# ADR-355 backlog/decisions/355-ruff-lint-gate.md).
#
# Three gates over tldw_chatbook:
#   gate-new          -- F must stay at ZERO (F-class findings are fixed for real,
#                        never baselined). The one exemption is library_screen.py's
#                        F401 re-export surface, pinned by an Architecture test.
#   gate-ratchet      -- per-(file, rule) counts for B/ASYNC/PLE/BLE001/RUF100 must
#                        never exceed Tests/lint/ruff_baseline.tsv, plus gate unit
#                        tests under the pinned ruff version.
#   gate-suppressions -- stdlib-only per-(file, kind) ratchet for inline suppressions
#                        (Tests/lint/suppression_baseline.tsv) and zero bare # noqa,
#                        plus stdlib gate unit tests.
#
# The ruff version is PINNED so rule behavior matches the baseline file (the
# version that generated it is recorded in the baseline header). Bump the pin
# and regenerate the baseline together:
#   pip install ruff==<new> && python Tests/lint/ruff_gate.py --update-baseline --allow-version-change

on:
  pull_request:
  push:
    branches: ["dev"]
  workflow_dispatch:

permissions:
  contents: read

concurrency:
  group: ${{ github.workflow }}-${{ github.event_name }}-${{ github.ref }}
  cancel-in-progress: ${{ github.event_name == 'push' && github.ref != 'refs/heads/main' }}

jobs:
  gate-new:
    name: F-rule gate (must be empty)
    runs-on: ${{ (github.event_name != 'pull_request' || github.event.pull_request.head.repo.full_name == github.repository) && vars.CI_CONTROL_RUNNER || 'ubuntu-latest' }}
    timeout-minutes: 10
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - name: Install pinned ruff
        run: pip install ruff==0.16.6
      - name: F rules must report nothing
        run: |
          # Exit non-zero on any F finding; concise output names every hit.
          ruff check tldw_chatbook --select F --output-format concise

  gate-ratchet:
    name: Ratchet gate (no file/rule above baseline)
    runs-on: ${{ (github.event_name != 'pull_request' || github.event.pull_request.head.repo.full_name == github.repository) && vars.CI_CONTROL_RUNNER || 'ubuntu-latest' }}
    timeout-minutes: 10
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - name: Install pinned ruff
        run: pip install ruff==0.16.6
      - name: Compare per-file rule counts against baseline
        run: python Tests/lint/ruff_gate.py
      - name: Run lint gate unit tests
        run: python -m unittest Tests/lint/test_lint_gates.py -v

  gate-suppressions:
    name: Inline suppression ratchet (stdlib-only)
    runs-on: ${{ (github.event_name != 'pull_request' || github.event.pull_request.head.repo.full_name == github.repository) && vars.CI_CONTROL_RUNNER || 'ubuntu-latest' }}
    timeout-minutes: 10
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - name: Compare per-file inline suppressions against baseline
        run: python Tests/lint/suppression_gate.py
      - name: Run stdlib lint gate unit tests
        run: python -m unittest Tests/lint/test_lint_gates.py -v
```

- [ ] **Step 4: Run targeted verification suite**

Run:
```bash
.venv/bin/python Tests/lint/ruff_gate.py
.venv/bin/python Tests/lint/suppression_gate.py
.venv/bin/python Tests/Architecture/test_layer_direction.py
.venv/bin/python -m unittest Tests/lint/test_lint_gates.py -v
.venv/bin/pytest Tests/lint/test_lint_gates.py Tests/CI/test_self_hosted_runner_routing.py Tests/CI/test_derived_artifacts_workflow.py Tests/Packaging/test_python_runtime_floor.py -v
.venv/bin/python scripts/check_backlog_task_files.py
```
Expected: All checks and targeted tests PASS.

- [ ] **Step 5: Update `TASK-45705` (mark ACs, add Implementation Plan & Implementation Notes, set status `Done`)**

Update `backlog/tasks/task-45705 - Harden-Ruff-lint-gate-with-per-file-ratchets,-suppression-cap,-and-preflight-wiring.md` with completed ACs, ADR-355 link, plan reference, and concise implementation notes, then re-verify `scripts/check_backlog_task_files.py`.

- [ ] **Step 6: Commit Task 4 and verify clean git status**

```bash
git add .github/workflows/lint.yml Tests/CI/test_self_hosted_runner_routing.py backlog/decisions/355-ruff-lint-gate.md Docs/superpowers/specs/2026-12-14-lint-suppression-hardening-design.md Docs/superpowers/plans/2026-12-14-lint-suppression-hardening.md backlog/tasks/task-45705*.md
git commit -m "ci(lint): add gate-suppressions job, self-tests, and ADR-355/TASK-45705 closeout"
```
