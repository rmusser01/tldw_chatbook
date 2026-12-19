#!/usr/bin/env python3
"""Per-file inline suppression ratchet gate (TASK-45705, ADR-355).

Scans Python source files under ``tldw_chatbook/`` using stdlib ``tokenize``
(with a fast raw-byte pre-filter) and enforces a shrink-only per-file baseline
(``Tests/lint/suppression_baseline.tsv``) across four directive buckets:

- ``file_noqa``: ``# ruff: noqa``, ``# ruff: disable[...]``, ``# flake8: noqa``, ``# mypy: ignore-errors``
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

_PREFILTER_RE = re.compile(rb"noqa|ignore|pragma|disable", re.I)
_FILE_NOQA_RE = re.compile(
    r"#\s*(?:(?:ruff|flake8):\s*noqa|ruff:\s*disable|mypy:\s*ignore-errors)\b", re.I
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
        try:
            rel_path = path.resolve().relative_to(resolved_root).as_posix()
        except ValueError:
            rel_path = path.as_posix().replace("\\", "/")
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
    """Write ``suppression_baseline.tsv`` sorted lexicographically by ``(path, kind)``."""
    lines = [
        "# inline suppression per-file ratchet baseline (TASK-45705; ADR-355 backlog/decisions/355-ruff-lint-gate.md)",
        "# kinds: file_noqa, noqa, type_ignore, pragma_no_cover",
        "# format: <posix_rel_path>\\t<kind>\\t<count>",
        "# regenerate: python Tests/lint/suppression_gate.py --update-baseline",
    ]
    for key in sorted(counts):
        lines.append(f"{key[0]}\t{key[1]}\t{counts[key]}")
    baseline_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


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
    """CLI entrypoint for the inline suppression ratchet gate."""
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
