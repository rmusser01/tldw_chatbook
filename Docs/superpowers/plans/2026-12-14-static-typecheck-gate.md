# Ratcheted Static Type-Checking Gate (`TASK-45706`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

```text
ADR required: yes
ADR path: backlog/decisions/429-static-typecheck-gate.md
Reason: Introduces pinned mypy==2.3.0 static type-checking in CI and preflight, --no-site-packages + --platform linux determinism rules, layer-ordered scope progression, and per-file ratcheting.
```

**Goal:** Add a pinned, deterministic, per-file ratcheted `mypy==2.3.0` static type-checking gate covering `kernel`, `DB/`, `app_services.py`, and `Agents/` in `.github/workflows/lint.yml` and `scripts/preflight.sh`, backed by stdlib-only unit tests.

**Architecture:** `pyproject.toml` `[tool.mypy]` is the single source of truth for the gated file list (`files = [...]`) and deterministic flags (`python_version = "3.12"`, `platform = "linux"`, `no_site_packages = true`, `follow_imports = "skip"`). `Tests/lint/mypy_gate.py` (pure stdlib) invokes `mypy --output json`, parses NDJSON diagnostics, rejects `syntax`/uncoded errors unconditionally, and enforces an allow-shrink per-`(file, code)` baseline in `Tests/lint/mypy_baseline.tsv` using an isolated `.mypy_cache/gate` cache dir. `.github/workflows/lint.yml` adds `gate-typecheck` (registered in `Tests/CI/test_self_hosted_runner_routing.py`) and `scripts/preflight.sh` runs `mypy_gate.py` after the existing static checks.

**Tech Stack:** Python >= 3.12 stdlib (`tomllib`, `json`, `os`, `re`, `shutil`, `subprocess`, `pathlib`, `unittest`), `mypy==2.3.0` (pinned in CI), Bash (`scripts/preflight.sh`), GitHub Actions YAML.

**Spec:** `Docs/superpowers/specs/2026-12-14-static-typecheck-gate-design.md`

## Global Constraints

- Python floor is `>= 3.12`; `Tests/lint/mypy_gate.py` and `Tests/lint/test_mypy_gate.py` must use Python stdlib only (zero third-party imports).
- `pyproject.toml` `[tool.mypy].python_version` must remain `"3.12"` (asserted by `Tests/Packaging/test_python_runtime_floor.py:32`).
- Pinned mypy version in CI and baseline header is `mypy 2.3.0` (normalized semantic version, ignoring `(compiled: yes|no)`).
- Deterministic flags everywhere: `--no-site-packages`, `--follow-imports=skip`, `--ignore-missing-imports`, `--python-version 3.12`, `--platform linux`.
- Hard-zero codes: `"syntax"` and `"uncoded"` (`code is None`) always fail both normal checks and `--update-baseline`, and are forbidden in `Tests/lint/mypy_baseline.tsv`.
- Baseline TSV paths are always POSIX repo-relative paths (`/` separator), sorted lexicographically by `(path, code)`.
- Allow-shrink semantics: `current <= allowed` passes (exit 0) and prints improved rows; `current > allowed` fails (exit 1) with offending line numbers.
- `scripts/preflight.sh` must preserve the exact order of its 13 existing derived-artifact `CHECKERS`.
- Every job in `.github/workflows/lint.yml` must use the ADR-359 `runs-on` expression and be registered in `Tests/CI/test_self_hosted_runner_routing.py::ROUTES`.

---

## File Structure

| File | Action | Responsibility |
| --- | --- | --- |
| `pyproject.toml` | Modify (`706-716`) | Pin `platform = "linux"`, `no_site_packages = true`, and canonical initial `files = [...]` under `[tool.mypy]`. |
| `Tests/lint/mypy_gate.py` | Create | Stdlib-only per-file mypy ratchet CLI reading `[tool.mypy].files`, invoking `mypy --output json`, enforcing zero-syntax/uncoded + per-`(file, code)` baseline. |
| `Tests/lint/mypy_baseline.tsv` | Create | Checked-in per-file mypy ratchet baseline (`<posix_rel_path>\t<code>\t<count>`). |
| `Tests/lint/test_mypy_gate.py` | Create | Stdlib `unittest` suite testing `mypy_gate.py` unit behavior and end-to-end real-`mypy` runs. |
| `scripts/preflight.sh` | Modify | Append `mypy per-file typecheck ratchet` after `layer direction guard`. |
| `.github/workflows/lint.yml` | Modify | Add `gate-typecheck` job (ADR-359 `runs-on`, `pip install mypy==2.3.0`, runs `mypy_gate.py` + `test_mypy_gate.py`). |
| `Tests/CI/test_self_hosted_runner_routing.py` | Modify (`31-35`) | Register `("lint.yml", "gate-typecheck", "control", "ubuntu-latest")` in `ROUTES`. |
| `backlog/tasks/task-45706 - ...md` | Modify | Record status, plan, implementation notes, and checked ACs upon completion. |

---

### Task 1: Mypy config, `Tests/lint/mypy_gate.py`, `mypy_baseline.tsv`, and `test_mypy_gate.py`

**Files:**
- Create: `Tests/lint/test_mypy_gate.py`
- Modify: `pyproject.toml:706-716`
- Create: `Tests/lint/mypy_gate.py`
- Create: `Tests/lint/mypy_baseline.tsv`

**Interfaces:**
- Consumes: `[tool.mypy].files` in `pyproject.toml`, pinned `mypy==2.3.0`.
- Produces:
  - `Tests/lint/mypy_gate.py`:
    - `load_target_files(pyproject_path: Path) -> list[str]`
    - `find_mypy(repo_root: Path = REPO_ROOT) -> str | None`
    - `resolve_mypy(repo_root: Path = REPO_ROOT) -> str`
    - `normalize_mypy_version(raw: str) -> str`
    - `get_mypy_version(mypy_bin: str) -> str`
    - `normalize_rel_path(filename: str, repo_root: Path) -> str`
    - `is_hard_zero_code(code: str) -> bool`
    - `run_mypy(mypy_bin: str, repo_root: Path, targets: list[str], config_path: Path, cache_dir: Path | None = None, no_incremental: bool = False) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], list[int]]]`
    - `load_baseline(baseline_path: Path) -> tuple[str | None, dict[tuple[str, str], int]]`
    - `write_baseline(baseline_path: Path, counts: dict[tuple[str, str], int], mypy_version: str) -> None`
    - `evaluate_ratchet(counts: dict[tuple[str, str], int], baseline: dict[tuple[str, str], int], locations: dict[tuple[str, str], list[int]] | None = None) -> tuple[list[str], list[str], list[str]]`
    - `main(argv: list[str] | None = None) -> int`

- [ ] **Step 1: Write failing unit tests in `Tests/lint/test_mypy_gate.py`**

Create `Tests/lint/test_mypy_gate.py`:

```python
#!/usr/bin/env python3
"""Stdlib unit tests for Tests/lint/mypy_gate.py (TASK-45706, ADR-429)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _has_mypy() -> bool:
    try:
        from Tests.lint import mypy_gate
    except ImportError:
        return False
    return mypy_gate.find_mypy(REPO_ROOT) is not None


class TestMypyGate(unittest.TestCase):
    def test_load_target_files_reads_pyproject(self) -> None:
        from Tests.lint import mypy_gate

        targets = mypy_gate.load_target_files(REPO_ROOT / "pyproject.toml")
        for required in (
            "tldw_chatbook/app_services.py",
            "tldw_chatbook/Utils",
            "tldw_chatbook/DB",
            "tldw_chatbook/Agents",
        ):
            self.assertIn(required, targets)

    def test_normalize_mypy_version_strips_compiled_suffix(self) -> None:
        from Tests.lint import mypy_gate

        self.assertEqual(
            mypy_gate.normalize_mypy_version("mypy 2.3.0 (compiled: yes)"),
            "mypy 2.3.0",
        )
        self.assertEqual(
            mypy_gate.normalize_mypy_version("mypy 2.3.0 (compiled: no)\n"),
            "mypy 2.3.0",
        )
        with self.assertRaises(ValueError):
            mypy_gate.normalize_mypy_version("not-a-version")

    def test_per_file_ratchet_fails_when_other_file_adds_same_code(self) -> None:
        from Tests.lint import mypy_gate

        baseline = {("tldw_chatbook/a.py", "attr-defined"): 1}
        current = {("tldw_chatbook/b.py", "attr-defined"): 1}
        hard_errors, exceeded, improved = mypy_gate.evaluate_ratchet(
            current, baseline, {("tldw_chatbook/b.py", "attr-defined"): [42]}
        )
        self.assertEqual(hard_errors, [])
        self.assertEqual(len(exceeded), 1)
        self.assertIn("tldw_chatbook/b.py", exceeded[0])
        self.assertIn("attr-defined", exceeded[0])
        self.assertIn("42", exceeded[0])
        self.assertEqual(len(improved), 1)
        self.assertIn("tldw_chatbook/a.py", improved[0])

    def test_hard_zero_codes_fail_and_cannot_be_baselined(self) -> None:
        from Tests.lint import mypy_gate

        hard_errors, exceeded, _ = mypy_gate.evaluate_ratchet(
            {("tldw_chatbook/a.py", "syntax"): 1, ("tldw_chatbook/b.py", "uncoded"): 1},
            {},
            {("tldw_chatbook/a.py", "syntax"): [7], ("tldw_chatbook/b.py", "uncoded"): [9]},
        )
        self.assertEqual(len(hard_errors), 2)
        self.assertEqual(exceeded, [])

        with tempfile.TemporaryDirectory() as tmp:
            for code in ("syntax", "uncoded"):
                bad = Path(tmp) / f"bad_{code}.tsv"
                bad.write_text(
                    f"# generated with: mypy 2.3.0\ntldw_chatbook/a.py\t{code}\t1\n",
                    encoding="utf-8",
                )
                with self.assertRaises(ValueError):
                    mypy_gate.load_baseline(bad)

    def test_load_baseline_rejects_malformed_and_duplicate_rows(self) -> None:
        from Tests.lint import mypy_gate

        with tempfile.TemporaryDirectory() as tmp:
            bad_cols = Path(tmp) / "bad_cols.tsv"
            bad_cols.write_text("tldw_chatbook/a.py\tattr-defined\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                mypy_gate.load_baseline(bad_cols)

            dup = Path(tmp) / "dup.tsv"
            dup.write_text(
                "tldw_chatbook/a.py\tattr-defined\t1\n"
                "tldw_chatbook/a.py\tattr-defined\t2\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                mypy_gate.load_baseline(dup)

    def test_shrink_passes_and_reports_improvement(self) -> None:
        from Tests.lint import mypy_gate

        baseline = {("tldw_chatbook/a.py", "union-attr"): 4}
        current = {("tldw_chatbook/a.py", "union-attr"): 1}
        hard_errors, exceeded, improved = mypy_gate.evaluate_ratchet(current, baseline)
        self.assertEqual(hard_errors, [])
        self.assertEqual(exceeded, [])
        self.assertEqual(len(improved), 1)
        self.assertIn("-3", improved[0])

    def test_main_handles_missing_config_and_version_mismatch(self) -> None:
        from Tests.lint import mypy_gate

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            rc_missing = mypy_gate.main(
                [
                    "--repo-root",
                    str(root),
                    "--config",
                    str(root / "missing.toml"),
                    "--baseline",
                    str(root / "mypy_baseline.tsv"),
                ]
            )
            self.assertEqual(rc_missing, 1)

            pyproject = root / "pyproject.toml"
            pyproject.write_text(
                '[tool.mypy]\npython_version = "3.12"\nfiles = ["pkg"]\n',
                encoding="utf-8",
            )
            baseline = root / "mypy_baseline.tsv"
            baseline.write_text("# generated with: mypy 2.3.0\n", encoding="utf-8")
            with (
                mock.patch.object(mypy_gate, "resolve_mypy", return_value="/usr/bin/mypy"),
                mock.patch.object(mypy_gate, "get_mypy_version", return_value="mypy 9.9.9"),
                mock.patch.object(mypy_gate, "run_mypy", return_value=({}, {})),
            ):
                rc_ver = mypy_gate.main(
                    [
                        "--update-baseline",
                        "--repo-root",
                        str(root),
                        "--config",
                        str(pyproject),
                        "--baseline",
                        str(baseline),
                    ]
                )
                self.assertEqual(rc_ver, 1)

                rc_allow = mypy_gate.main(
                    [
                        "--update-baseline",
                        "--allow-version-change",
                        "--repo-root",
                        str(root),
                        "--config",
                        str(pyproject),
                        "--baseline",
                        str(baseline),
                    ]
                )
                self.assertEqual(rc_allow, 0)

    @unittest.skipUnless(_has_mypy(), "mypy binary not installed in this environment")
    def test_end_to_end_real_mypy_per_file_ratchet(self) -> None:
        from Tests.lint import mypy_gate

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            pkg = root / "pkg"
            pkg.mkdir()
            (pkg / "a.py").write_text(
                "def greet(x: int) -> str:\n    return str(x)\n"
                'bad_a: int = greet(1)\n',
                encoding="utf-8",
            )
            (pkg / "b.py").write_text(
                "from a import greet\nval: str = greet(2)\n",
                encoding="utf-8",
            )
            pyproject = root / "pyproject.toml"
            pyproject.write_text(
                '[tool.mypy]\n'
                'python_version = "3.12"\n'
                'platform = "linux"\n'
                'no_site_packages = true\n'
                'ignore_missing_imports = true\n'
                'follow_imports = "skip"\n'
                'files = ["pkg"]\n',
                encoding="utf-8",
            )
            baseline = root / "mypy_baseline.tsv"
            common = [
                "--repo-root",
                str(root),
                "--config",
                str(pyproject),
                "--baseline",
                str(baseline),
                "--no-incremental",
            ]
            # Seed baseline cleanly.
            self.assertEqual(mypy_gate.main(["--update-baseline", *common]), 0)
            self.assertEqual(mypy_gate.main(common), 0)

            # Moving the assignment error from a.py to b.py must FAIL even though repo total stays 1.
            (pkg / "a.py").write_text(
                "def greet(x: int) -> str:\n    return str(x)\n",
                encoding="utf-8",
            )
            (pkg / "b.py").write_text(
                "from a import greet\nval: int = greet(2)\n",
                encoding="utf-8",
            )
            self.assertEqual(mypy_gate.main(common), 1)

            # Fixing b.py (shrinking to 0) must PASS.
            (pkg / "b.py").write_text(
                "from a import greet\nval: str = greet(2)\n",
                encoding="utf-8",
            )
            self.assertEqual(mypy_gate.main(common), 0)

            # Syntax error must FAIL both check and --update-baseline.
            (pkg / "b.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
            self.assertEqual(mypy_gate.main(common), 1)
            self.assertEqual(mypy_gate.main(["--update-baseline", *common]), 1)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m unittest Tests/lint/test_mypy_gate.py -v`
Expected: FAIL (`ImportError: cannot import name 'mypy_gate'`)

- [ ] **Step 3: Update `[tool.mypy]` in `pyproject.toml`**

Edit `pyproject.toml` lines 706–716:

```toml
# Typecheck gate (TASK-45706, ADR-429): syntax/uncoded errors must stay at zero;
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

- [ ] **Step 4: Implement `Tests/lint/mypy_gate.py`**

Create `Tests/lint/mypy_gate.py`:

```python
#!/usr/bin/env python3
"""Per-file mypy ratchet gate (TASK-45706, ADR-429).

Reads ``[tool.mypy].files`` from ``pyproject.toml``, runs mypy with NDJSON
output (pinned ``--python-version 3.12``, ``--platform linux``,
``--no-site-packages``, ``--follow-imports=skip``), aggregates error counts per
``(posix_rel_path, error_code)``, and compares them against
``Tests/lint/mypy_baseline.tsv``:

- ``syntax`` and uncoded (``code is None``) errors ALWAYS fail immediately and
  are forbidden in the baseline;
- any ``(file, code)`` exceeding its baseline row fails with line numbers;
- any ``(file, code)`` at or under baseline passes, printing improvements so
  gains can be locked deliberately via ``--update-baseline``.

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
DEFAULT_BASELINE_PATH = Path(__file__).resolve().parent / "mypy_baseline.tsv"
DEFAULT_CONFIG_PATH = REPO_ROOT / "pyproject.toml"
HARD_ZERO_CODES = frozenset({"syntax", "uncoded"})
_MYPY_VERSION_RE = re.compile(r"^(mypy\s+\S+)")
_VERSION_HEADER_RE = re.compile(r"^#\s*generated with:\s*(mypy\s+\S+)\s*$")
_MAX_IMPROVED_PRINT = 25


def load_target_files(pyproject_path: Path) -> list[str]:
    """Read ``[tool.mypy].files`` from ``pyproject.toml``."""
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    files = data.get("tool", {}).get("mypy", {}).get("files")
    if not isinstance(files, list) or not files or not all(isinstance(f, str) for f in files):
        raise ValueError(f"{pyproject_path}: missing non-empty [tool.mypy].files")
    return list(files)


def find_mypy(repo_root: Path = REPO_ROOT) -> str | None:
    """Locate an absolute path to the mypy binary without printing errors."""
    raw_exe_dir = Path(sys.executable).parent
    resolved_exe_dir = Path(sys.executable).resolve().parent
    candidates = [
        raw_exe_dir / "mypy",
        raw_exe_dir / "mypy.exe",
        resolved_exe_dir / "mypy",
        resolved_exe_dir / "mypy.exe",
        repo_root / ".venv" / "bin" / "mypy",
        repo_root / ".venv" / "Scripts" / "mypy.exe",
    ]
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate.absolute())
    found = shutil.which("mypy")
    if found is not None:
        return str(Path(found).absolute())
    return None


def resolve_mypy(repo_root: Path = REPO_ROOT) -> str:
    """Resolve mypy binary or exit 1 with the pinned install hint."""
    found = find_mypy(repo_root)
    if found is not None:
        return found
    print(
        "ERROR: mypy not found (install pinned version: pip install mypy==2.3.0)",
        file=sys.stderr,
    )
    sys.exit(1)


def normalize_mypy_version(raw: str) -> str:
    """Normalize ``mypy 2.3.0 (compiled: yes)`` to ``mypy 2.3.0``."""
    match = _MYPY_VERSION_RE.match(raw.strip())
    if not match:
        raise ValueError(f"Unrecognized mypy --version output: {raw!r}")
    return match.group(1)


def get_mypy_version(mypy_bin: str) -> str:
    proc = subprocess.run([mypy_bin, "--version"], capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"ERROR: failed to query mypy --version: {proc.stderr.strip()}", file=sys.stderr)
        sys.exit(1)
    try:
        return normalize_mypy_version(proc.stdout)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


def normalize_rel_path(filename: str, repo_root: Path) -> str:
    """Normalize a mypy JSON filename to a POSIX repo-relative path."""
    resolved_root = repo_root.resolve()
    raw = Path(filename)
    resolved = raw.resolve() if raw.is_absolute() else (resolved_root / raw).resolve()
    try:
        return resolved.relative_to(resolved_root).as_posix()
    except ValueError:
        return raw.as_posix().replace("\\", "/")


def is_hard_zero_code(code: str) -> bool:
    return code in HARD_ZERO_CODES


def _parse_ndjson(
    stdout: str, repo_root: Path
) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], list[int]]]:
    counts: dict[tuple[str, str], int] = defaultdict(int)
    locations: dict[tuple[str, str], list[int]] = defaultdict(list)
    for line in stdout.splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError(f"expected JSON object, got {type(item).__name__}")
        if item.get("severity") != "error":
            continue
        filename = item.get("file")
        if not isinstance(filename, str) or not filename:
            raise ValueError(f"mypy error missing file field: {item!r}")
        raw_code = item.get("code")
        code = raw_code if isinstance(raw_code, str) and raw_code else "uncoded"
        rel_path = normalize_rel_path(filename, repo_root)
        key = (rel_path, code)
        counts[key] += 1
        lineno = item.get("line")
        if isinstance(lineno, int):
            locations[key].append(lineno)
    return dict(counts), {k: sorted(v) for k, v in locations.items()}


def run_mypy(
    mypy_bin: str,
    repo_root: Path,
    targets: list[str],
    config_path: Path,
    cache_dir: Path | None = None,
    no_incremental: bool = False,
) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], list[int]]]:
    """Run mypy with NDJSON output and aggregate errors per (file, code)."""
    resolved_config = config_path.resolve()
    cmd = [
        mypy_bin,
        "--config-file",
        str(resolved_config),
        "--output",
        "json",
        "--no-site-packages",
        "--follow-imports=skip",
        "--ignore-missing-imports",
        "--python-version",
        "3.12",
        "--platform",
        "linux",
        "--show-error-codes",
        "--no-color-output",
    ]
    if no_incremental:
        cmd.extend(["--no-incremental", "--cache-dir", os.devnull])
    else:
        effective_cache = (
            cache_dir.resolve()
            if cache_dir is not None
            else (repo_root / ".mypy_cache" / "gate").resolve()
        )
        cmd.extend(["--cache-dir", str(effective_cache)])
    cmd.extend(targets)

    proc = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True)

    if proc.returncode not in (0, 1, 2):
        print(f"ERROR: mypy exited {proc.returncode}", file=sys.stderr)
        if proc.stderr:
            print(proc.stderr, file=sys.stderr)
        if proc.stdout:
            print(proc.stdout, file=sys.stderr)
        sys.exit(1)

    try:
        counts, locations = _parse_ndjson(proc.stdout, repo_root)
    except (json.JSONDecodeError, ValueError) as exc:
        print(
            f"ERROR: mypy exited {proc.returncode} with non-JSON output ({exc})",
            file=sys.stderr,
        )
        if proc.stderr:
            print(proc.stderr, file=sys.stderr)
        if proc.stdout:
            print(proc.stdout, file=sys.stderr)
        sys.exit(1)

    if proc.returncode == 2:
        has_hard_zero = any(is_hard_zero_code(code) for _, code in counts)
        if not has_hard_zero:
            print("ERROR: mypy exited 2 (configuration or internal error)", file=sys.stderr)
            if proc.stderr:
                print(proc.stderr, file=sys.stderr)
            if proc.stdout:
                print(proc.stdout, file=sys.stderr)
            sys.exit(1)

    return counts, locations


def load_baseline(baseline_path: Path) -> tuple[str | None, dict[tuple[str, str], int]]:
    """Parse ``mypy_baseline.tsv`` into ``(mypy_version_header, {(path, code): count})``."""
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
                f"{baseline_path}:{lineno}: expected '<path>\\t<code>\\t<count>', got {line!r}"
            )
        rel_path, code, raw_count = parts
        if not rel_path or "\\" in rel_path:
            raise ValueError(
                f"{baseline_path}:{lineno}: path must be non-empty POSIX relative path, got {rel_path!r}"
            )
        if is_hard_zero_code(code):
            raise ValueError(
                f"{baseline_path}:{lineno}: {code!r} is forbidden in baseline (hard-zero policy)"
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
        key = (rel_path, code)
        if key in baseline:
            raise ValueError(f"{baseline_path}:{lineno}: duplicate baseline entry {key!r}")
        baseline[key] = count
    return version_header, baseline


def write_baseline(
    baseline_path: Path,
    counts: dict[tuple[str, str], int],
    mypy_version: str,
) -> None:
    """Write sorted per-file mypy ratchet baseline TSV."""
    lines = [
        "# mypy per-file ratchet baseline (TASK-45706; ADR-429 backlog/decisions/429-static-typecheck-gate.md)",
        f"# generated with: {mypy_version}",
        "# platform: linux; python_version: 3.12; no_site_packages: true",
        "# format: <posix_rel_path>\\t<code>\\t<count>",
        "# regenerate (with the pinned CI version!): python Tests/lint/mypy_gate.py --update-baseline",
    ]
    for key in sorted(counts):
        lines.append(f"{key[0]}\t{key[1]}\t{counts[key]}")
    baseline_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate_ratchet(
    counts: dict[tuple[str, str], int],
    baseline: dict[tuple[str, str], int],
    locations: dict[tuple[str, str], list[int]] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Return ``(hard_errors, exceeded, improved)`` diagnostic lines."""
    locs = locations or {}
    hard_errors: list[str] = []
    exceeded: list[str] = []
    improved: list[str] = []

    for key in sorted(set(counts) | set(baseline)):
        rel_path, code = key
        current = counts.get(key, 0)
        allowed = baseline.get(key, 0)
        line_hint = ""
        if key in locs and locs[key]:
            sample = ",".join(str(n) for n in locs[key][:8])
            if len(locs[key]) > 8:
                sample += ",..."
            line_hint = f" (lines {sample})"
        if is_hard_zero_code(code) and current > 0:
            hard_errors.append(f"  {rel_path}: {code} x{current}{line_hint}")
        elif current > allowed:
            exceeded.append(
                f"  {rel_path}: {code} {current} > baseline {allowed} (+{current - allowed}){line_hint}"
            )
        elif current < allowed:
            improved.append(
                f"  {rel_path}: {code} {current} < baseline {allowed} (-{allowed - current})"
            )
    return hard_errors, exceeded, improved


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for the per-file mypy ratchet gate."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="rewrite the per-file mypy baseline TSV from current findings",
    )
    parser.add_argument(
        "--allow-version-change",
        action="store_true",
        help="allow --update-baseline when local mypy version differs from baseline header",
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--no-incremental", action="store_true")
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    try:
        targets = load_target_files(args.config)
    except (OSError, ValueError, tomllib.TOMLDecodeError) as exc:
        print(f"ERROR: invalid mypy config: {exc}", file=sys.stderr)
        return 1

    mypy_bin = resolve_mypy(repo_root)
    mypy_version = get_mypy_version(mypy_bin)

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

    if existing_version and existing_version != mypy_version:
        msg = (
            f"mypy version mismatch: baseline generated with {existing_version!r}, "
            f"local binary is {mypy_version!r}"
        )
        if args.update_baseline and not args.allow_version_change:
            print(
                f"ERROR: {msg}. Install the pinned version or pass --allow-version-change.",
                file=sys.stderr,
            )
            return 1
        print(f"WARNING: {msg}", file=sys.stderr)

    counts, locations = run_mypy(
        mypy_bin=mypy_bin,
        repo_root=repo_root,
        targets=targets,
        config_path=args.config,
        cache_dir=args.cache_dir,
        no_incremental=args.no_incremental,
    )

    if args.update_baseline:
        hard_errors, _, _ = evaluate_ratchet(counts, {}, locations)
        if hard_errors:
            print(
                "REFUSED --update-baseline: syntax/uncoded errors must be fixed (hard-zero policy):",
                file=sys.stderr,
            )
            print("\n".join(hard_errors), file=sys.stderr)
            return 1
        write_baseline(args.baseline, counts, mypy_version)
        print(
            f"baseline rewritten: {sum(counts.values())} findings across "
            f"{len(counts)} (file, code) pairs -> {args.baseline}"
        )
        return 0

    hard_errors, exceeded, improved = evaluate_ratchet(counts, baseline, locations)
    if hard_errors or exceeded:
        if hard_errors:
            print("HARD-ZERO MYPY GATE FAILED -- fix all syntax/uncoded errors:")
            print("\n".join(hard_errors))
        if exceeded:
            print("MYPY PER-FILE RATCHET FAILED -- findings above baseline:")
            print("\n".join(exceeded))
            print(
                f"Fix the new type errors (baseline: {args.baseline}; "
                "do not add # type: ignore, which is ratcheted by suppression_gate.py)."
            )
        return 1

    print(
        f"MYPY RATCHET OK -- {sum(counts.values())} findings across {len(counts)} "
        f"(file, code) pairs, all at or under baseline "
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

- [ ] **Step 5: Generate `Tests/lint/mypy_baseline.tsv` and run unit & lint checks**

Run:
```bash
.venv/bin/python Tests/lint/mypy_gate.py --update-baseline
.venv/bin/python Tests/lint/mypy_gate.py
.venv/bin/python -m unittest Tests/lint/test_mypy_gate.py -v
.venv/bin/ruff check Tests/lint/mypy_gate.py Tests/lint/test_mypy_gate.py
```
Expected: `baseline rewritten: 917 findings across 267 (file, code) pairs`, `MYPY RATCHET OK`, 8/8 tests PASS, Ruff clean.

- [ ] **Step 6: Commit Task 1**

```bash
git add pyproject.toml Tests/lint/mypy_gate.py Tests/lint/mypy_baseline.tsv Tests/lint/test_mypy_gate.py
git commit --only -m "chore(typing): add per-file mypy ratchet gate and baseline (TASK-45706)" -- pyproject.toml Tests/lint/mypy_gate.py Tests/lint/mypy_baseline.tsv Tests/lint/test_mypy_gate.py
```

---

### Task 2: Wire `mypy_gate.py` into `scripts/preflight.sh`

**Files:**
- Modify: `scripts/preflight.sh:130-146`

**Interfaces:**
- Consumes: `Tests/lint/mypy_gate.py` (from Task 1).
- Produces: Updated `scripts/preflight.sh` executing `mypy_gate.py` after `test_layer_direction.py` while preserving the exact order of the 13 derived-artifact `CHECKERS` and the Python 3.12 floor contract.

- [ ] **Step 1: Append `mypy_gate.py` check to `scripts/preflight.sh`**

Right after:
```bash
run_check "layer direction guard" \
  "$PYTHON" Tests/Architecture/test_layer_direction.py
```
append:
```bash
run_check "mypy per-file typecheck ratchet" \
  "$PYTHON" Tests/lint/mypy_gate.py
```

- [ ] **Step 2: Verify preflight contracts and floor tests**

Run:
```bash
.venv/bin/python Tests/lint/mypy_gate.py
.venv/bin/pytest --noconftest Tests/CI/test_derived_artifacts_workflow.py -k "preflight" -v
.venv/bin/pytest --noconftest Tests/Packaging/test_python_runtime_floor.py -k "runtime_checks_require_python_312 or mypy or pyproject" -v
```
Expected: All PASS.

- [ ] **Step 3: Commit Task 2**

```bash
git add scripts/preflight.sh
git commit --only -m "chore(preflight): wire mypy per-file typecheck ratchet (TASK-45706)" -- scripts/preflight.sh
```

---

### Task 3: Add `gate-typecheck` to `.github/workflows/lint.yml`, runner routing test, verification & `TASK-45706` closeout

**Files:**
- Modify: `Tests/CI/test_self_hosted_runner_routing.py:31-35`
- Modify: `.github/workflows/lint.yml`
- Modify: `backlog/tasks/task-45706 - Add-ratcheted-static-type-checking-gate-to-CI.md`

**Interfaces:**
- Consumes: `Tests/lint/mypy_gate.py`, `Tests/lint/mypy_baseline.tsv`, `Tests/lint/test_mypy_gate.py`.
- Produces: `gate-typecheck` CI job in `.github/workflows/lint.yml` using ADR-359 runner routing and pinned `mypy==2.3.0`, covered by `Tests/CI/test_self_hosted_runner_routing.py`.

- [ ] **Step 1: Add `gate-typecheck` to `Tests/CI/test_self_hosted_runner_routing.py::ROUTES` first (TDD)**

Edit `Tests/CI/test_self_hosted_runner_routing.py`:

```python
    ("lint.yml", "gate-new", "control", "ubuntu-latest"),
    ("lint.yml", "gate-ratchet", "control", "ubuntu-latest"),
    ("lint.yml", "gate-suppressions", "control", "ubuntu-latest"),
    ("lint.yml", "gate-typecheck", "control", "ubuntu-latest"),
```

- [ ] **Step 2: Run runner routing test to verify it fails before `lint.yml` edit**

Run: `.venv/bin/pytest --noconftest Tests/CI/test_self_hosted_runner_routing.py -k "lint.yml" -v`
Expected: FAIL (`KeyError: 'gate-typecheck'`)

- [ ] **Step 3: Add `gate-typecheck` job and header documentation to `.github/workflows/lint.yml`**

Update the header comment in `.github/workflows/lint.yml` to list `gate-typecheck` alongside the existing three jobs, and append the `gate-typecheck` job:

```yaml
  gate-typecheck:
    name: Typecheck ratchet (pinned mypy)
    runs-on: ${{ (github.event_name != 'pull_request' || github.event.pull_request.head.repo.full_name == github.repository) && vars.CI_CONTROL_RUNNER || 'ubuntu-latest' }}
    timeout-minutes: 10
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - name: Install pinned mypy
        run: pip install mypy==2.3.0
      - name: Compare per-file mypy errors against baseline
        run: python Tests/lint/mypy_gate.py
      - name: Run mypy gate unit tests
        run: python -m unittest Tests/lint/test_mypy_gate.py -v
```

- [ ] **Step 4: Run targeted verification suite**

Run:
```bash
.venv/bin/python Tests/lint/mypy_gate.py
.venv/bin/python -m unittest Tests/lint/test_mypy_gate.py -v
.venv/bin/python Tests/lint/ruff_gate.py
.venv/bin/python Tests/lint/suppression_gate.py
.venv/bin/pytest --noconftest Tests/CI/test_self_hosted_runner_routing.py Tests/CI/test_derived_artifacts_workflow.py -q
.venv/bin/python scripts/check_backlog_task_files.py
```
Expected: All PASS.

- [ ] **Step 5: Update `TASK-45706` (`status: Done`, checked ACs, Implementation Plan & Implementation Notes)**

Update `backlog/tasks/task-45706 - Add-ratcheted-static-type-checking-gate-to-CI.md` with checked ACs (`#1`–`#4`), ADR-429 / spec / plan links, concise Implementation Notes, and `status: Done`, then re-run `.venv/bin/python scripts/check_backlog_task_files.py`.

- [ ] **Step 6: Commit Task 3**

```bash
git add .github/workflows/lint.yml Tests/CI/test_self_hosted_runner_routing.py backlog/tasks/task-45706*.md
git commit --only -m "ci(typing): add gate-typecheck job, runner routing, and TASK-45706 closeout" -- .github/workflows/lint.yml Tests/CI/test_self_hosted_runner_routing.py backlog/tasks/task-45706*.md
```
