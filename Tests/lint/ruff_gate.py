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


def find_ruff(repo_root: Path = REPO_ROOT) -> str | None:
    """Locate an executable ruff binary without printing errors or exiting."""
    raw_exe_dir = Path(sys.executable).parent
    resolved_exe_dir = Path(sys.executable).resolve().parent
    if os.name == "nt":
        candidates = [
            raw_exe_dir / "ruff.exe",
            raw_exe_dir / "ruff",
            resolved_exe_dir / "ruff.exe",
            resolved_exe_dir / "ruff",
            repo_root / ".venv" / "Scripts" / "ruff.exe",
            repo_root / ".venv" / "bin" / "ruff",
        ]
    else:
        candidates = [
            raw_exe_dir / "ruff",
            raw_exe_dir / "ruff.exe",
            resolved_exe_dir / "ruff",
            resolved_exe_dir / "ruff.exe",
            repo_root / ".venv" / "bin" / "ruff",
            repo_root / ".venv" / "Scripts" / "ruff.exe",
        ]
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return shutil.which("ruff")


def resolve_ruff(repo_root: Path = REPO_ROOT) -> str:
    """Resolve ruff next to sys.executable, then repo .venv, then PATH."""
    found = find_ruff(repo_root)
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
        encoding="utf-8",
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
    proc = subprocess.run(
        cmd, cwd=repo_root, capture_output=True, text=True, encoding="utf-8"
    )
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
            print(
                f"ERROR: unexpected ruff diagnostic missing code or filename: {item!r}",
                file=sys.stderr,
            )
            sys.exit(1)
        rel_path = normalize_rel_path(filename, repo_root)
        key = (rel_path, code)
        counts[key] += 1
        line = (item.get("location") or {}).get("row")
        if isinstance(line, int):
            locations[key].append(line)
    return dict(counts), {k: sorted(v) for k, v in locations.items()}


def is_zero_f_rule(rule: str) -> bool:
    return bool(re.match(r"^F\d+$", rule))


def is_unbaselinable_rule(rule: str) -> bool:
    return is_zero_f_rule(rule) or rule == "invalid-syntax"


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
        if is_unbaselinable_rule(rule):
            raise ValueError(
                f"{baseline_path}:{lineno}: rule {rule!r} is forbidden in baseline (zero-F / valid-syntax policy)"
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
    baseline_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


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
        if is_unbaselinable_rule(rule) and current > 0:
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
            if is_unbaselinable_rule(rule) and count > 0
        ]
        if f_errors:
            print("REFUSED --update-baseline: F-class / syntax findings must be fixed (zero-F policy):", file=sys.stderr)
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
