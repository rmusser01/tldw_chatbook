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
    proc = subprocess.run(
        [mypy_bin, "--version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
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
    raw = Path(filename.replace("\\", "/"))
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

    proc = subprocess.run(
        cmd,
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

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

    if proc.returncode == 1 and not counts:
        print(
            "ERROR: mypy exited 1 with no parsed error diagnostics",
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
        if not rel_path or "\\" in rel_path or rel_path.startswith("/"):
            raise ValueError(
                f"{baseline_path}:{lineno}: path must be non-empty POSIX relative path, got {rel_path!r}"
            )
        if not code or code != code.strip():
            raise ValueError(
                f"{baseline_path}:{lineno}: code must be non-empty without surrounding whitespace, got {code!r}"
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
                "fix the underlying type error rather than silencing it with # type: ignore)."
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
