#!/usr/bin/env python3
"""Track post-merge revert and short-window fixup rates per subsystem (TASK-45707).

Scans first-parent git history offline (no network, Python stdlib only) using
``git -c core.quotepath=false log -m --first-parent --no-renames --name-only``
so each merged PR counts as one landed change with its exact diff against its
first parent.

Classification rules:
- ``revert``: subject or PR title (first non-empty body line) matches
  ``Revert "..."``, ``revert:``, ``revert(...)``, or branch ``revert-...`` /
  ``revert/...``, or the commit body contains ``This reverts commit``.
- ``fix``: subject or PR title matches conventional ``fix:`` / ``fix(...)``,
  or merge branch contains ``/fix/``, ``/hotfix/``, or ``/bugfix/``.
- ``short_window_fixup`` (per subsystem): a ``fix`` or ``revert`` touching at
  least one ``tldw_chatbook/`` file inside that subsystem that was already
  modified by an earlier landed commit within ``--followup-days`` (default 7).
- ``escape``: ``revert`` OR ``short_window_fixup`` (union, never double-counted).

Product subsystem attribution maps ``tldw_chatbook/<Pkg>/...`` -> ``<Pkg>`` and
``tldw_chatbook/<file>.py`` -> ``<root>`` (matching ``Docs/Architecture/layer-map.md``).
Non-product paths (``Tests/``, ``Docs/``, ``backlog/``, ``.github/``, etc.) are
excluded from subsystem denominators so documentation churn does not dilute rates.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

SCHEMA_VERSION = 1
PACKAGE_PREFIX = "tldw_chatbook/"
_RECORD_SEP = "\x1e"
_FIELD_SEP = "\x1f"

_REVERT_HEADLINE_RE = re.compile(
    r'(?:^revert(?:\s+"|(?:\([^)]*\))?!?:)|from\s+\S+/revert[-/])',
    re.IGNORECASE,
)
_ISO_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_REVERT_BODY_RE = re.compile(r"\bThis reverts commit\s+[0-9a-f]{7,40}\b", re.IGNORECASE)
_FIX_HEADLINE_RE = re.compile(
    r"(?:^(?:fix|hotfix|bugfix)(?:\([^)]*\))?!?:|from\s+\S+/(?:fix|hotfix|bugfix)[-/])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class LandedCommit:
    """One first-parent landed commit with its classification and product files."""

    sha: str
    timestamp: int
    subject: str
    body: str
    product_files: tuple[str, ...]
    is_revert: bool
    is_fix: bool


def subsystem_for_path(path: str) -> str | None:
    """Map a repo-relative path under ``tldw_chatbook/`` to its top-level subsystem.

    Args:
        path: POSIX-style repo-relative file path.

    Returns:
        Top-level package name under ``tldw_chatbook/``, ``"<root>"`` for direct
        package-root files, or ``None`` for non-product paths.
    """
    norm = path.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    norm = norm.lstrip("/")
    if not norm.startswith(PACKAGE_PREFIX):
        return None
    rest = norm.removeprefix(PACKAGE_PREFIX)
    if not rest:
        return None
    parts = rest.split("/")
    if len(parts) == 1:
        return "<root>"
    return parts[0]


def classify_message(subject: str, body: str) -> tuple[bool, bool]:
    """Classify a commit's subject and body into ``(is_revert, is_fix)``."""
    first_body_line = next((line.strip() for line in body.splitlines() if line.strip()), "")
    headlines = (subject.strip(), first_body_line)
    is_revert = bool(_REVERT_BODY_RE.search(body)) or any(
        _REVERT_HEADLINE_RE.search(line) for line in headlines if line
    )
    if is_revert:
        return True, False
    is_fix = any(_FIX_HEADLINE_RE.search(line) for line in headlines if line)
    return False, is_fix


def _parse_iso_utc_timestamp(raw: str, *, end_of_day: bool = False) -> datetime | None:
    """Parse an ISO-8601 date or datetime string into an aware UTC datetime."""
    text = raw.strip()
    is_date_only = bool(_ISO_DATE_ONLY_RE.match(text))
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    if end_of_day and is_date_only:
        dt = dt.replace(hour=23, minute=59, second=59)
    return dt


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value!r}")
    return parsed


def load_first_parent_commits(
    repo_root: Path,
    ref: str,
    commit_range: str | None = None,
    since: str | None = None,
    until: str | None = None,
    limit: int | None = None,
) -> list[LandedCommit]:
    """Read first-parent commits in chronological order (oldest first).

    Args:
        repo_root: Path to the local git repository.
        ref: Git ref to walk when ``commit_range`` is not given.
        commit_range: Explicit git revision range (e.g. ``A..B``).
        since: Optional ``--since`` date passed to git.
        until: Optional ``--until`` date passed to git.
        limit: Optional maximum number of first-parent commits to fetch.

    Returns:
        Chronologically ordered list of ``LandedCommit`` entries.

    Raises:
        RuntimeError: If git exits with a non-zero status.
    """
    rev_spec = commit_range if commit_range else ref
    if not rev_spec or rev_spec.startswith("-"):
        raise RuntimeError(f"invalid git revision spec: {rev_spec!r}")
    fmt = "%x1e%H%x1f%ct%x1f%s%x1f%b%x1f"
    cmd = [
        "git",
        "-c",
        "core.quotepath=false",
        "log",
        "-m",
        "--first-parent",
        "--no-renames",
        "--name-only",
        f"--format={fmt}",
    ]
    if since:
        cmd.append(f"--since={since}")
    if until:
        cmd.append(f"--until={until}")
    if limit is not None:
        cmd.extend(["-n", str(limit)])
    cmd.extend([rev_spec, "--"])

    try:
        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError as exc:
        raise RuntimeError(f"git log failed: {exc}") from exc
    if proc.returncode != 0:
        raise RuntimeError(
            f"git log failed (exit {proc.returncode}): {proc.stderr.strip()}"
        )

    commits: list[LandedCommit] = []
    for raw_record in proc.stdout.split(_RECORD_SEP):
        if not raw_record.strip():
            continue
        fields = raw_record.split(_FIELD_SEP, 4)
        if len(fields) < 5:
            continue
        sha, raw_ts, subject, body, files_blob = fields
        ts = int(raw_ts.strip())
        product_files = tuple(
            sorted(
                {
                    line.strip()
                    for line in files_blob.splitlines()
                    if line.strip() and subsystem_for_path(line.strip()) is not None
                }
            )
        )
        is_revert, is_fix = classify_message(subject, body)
        commits.append(
            LandedCommit(
                sha=sha.strip(),
                timestamp=ts,
                subject=subject.strip(),
                body=body.strip(),
                product_files=product_files,
                is_revert=is_revert,
                is_fix=is_fix,
            )
        )
    # Reverse to chronological order (oldest -> newest) for lookback attribution.
    commits.reverse()
    return commits


def analyze_commits(
    commits: list[LandedCommit],
    followup_days: int,
    window_start_ts: int | None = None,
    window_end_ts: int | None = None,
    window_limit: int | None = None,
) -> dict[str, object]:
    """Compute overall and per-subsystem revert and short-window fixup rates.

    Args:
        commits: Chronologically ordered ``LandedCommit`` entries (may include
            pre-window lookback commits before ``window_start_ts``).
        followup_days: Short-window threshold in days for post-merge fixups.
        window_start_ts: Optional UNIX timestamp; commits strictly earlier than
            this seed file-touch history without entering window totals.
        window_end_ts: Optional inclusive UNIX timestamp upper bound.
        window_limit: Optional cap on the newest in-window commits counted in
            totals while retaining earlier commits for lookback seeding.

    Returns:
        Schema-v1 JSON-serializable report dictionary.
    """
    window_seconds = followup_days * 86_400
    last_touch_by_file: dict[str, int] = {}

    bounded = [
        commit
        for commit in commits
        if window_end_ts is None or commit.timestamp <= window_end_ts
    ]
    eligible_indices = [
        idx
        for idx, commit in enumerate(bounded)
        if window_start_ts is None or commit.timestamp >= window_start_ts
    ]
    if window_limit is not None and len(eligible_indices) > window_limit:
        counted_indices = set(eligible_indices[-window_limit:])
    else:
        counted_indices = set(eligible_indices)

    commits_scanned = 0
    product_commits = 0
    total_reverts = 0
    total_fixes = 0
    total_short_window_fixups = 0
    total_escapes = 0

    sub_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "landed": 0,
            "reverts": 0,
            "fixes": 0,
            "short_window_fixups": 0,
            "escapes": 0,
        }
    )

    for idx, commit in enumerate(bounded):
        in_window = idx in counted_indices
        if in_window:
            commits_scanned += 1
            if commit.product_files:
                product_commits += 1
                if commit.is_revert:
                    total_reverts += 1
                if commit.is_fix:
                    total_fixes += 1

                files_by_sub: dict[str, list[str]] = defaultdict(list)
                for path in commit.product_files:
                    sub = subsystem_for_path(path)
                    if sub is not None:
                        files_by_sub[sub].append(path)

                commit_had_fixup = False
                for sub, paths in files_by_sub.items():
                    row = sub_counts[sub]
                    row["landed"] += 1
                    if commit.is_revert:
                        row["reverts"] += 1
                    if commit.is_fix:
                        row["fixes"] += 1

                    sub_has_recent_touch = any(
                        (prev := last_touch_by_file.get(path)) is not None
                        and 0 <= (commit.timestamp - prev) <= window_seconds
                        for path in paths
                    )
                    sub_is_short_fixup = (
                        (commit.is_fix or commit.is_revert) and sub_has_recent_touch
                    )
                    if sub_is_short_fixup:
                        row["short_window_fixups"] += 1
                        commit_had_fixup = True
                    if commit.is_revert or sub_is_short_fixup:
                        row["escapes"] += 1

                if commit_had_fixup:
                    total_short_window_fixups += 1
                if commit.is_revert or commit_had_fixup:
                    total_escapes += 1

        for path in commit.product_files:
            prev = last_touch_by_file.get(path)
            if prev is None or commit.timestamp > prev:
                last_touch_by_file[path] = commit.timestamp

    subsystems = []
    for sub, row in sub_counts.items():
        landed = row["landed"]
        rate = round(row["escapes"] / landed, 4) if landed else 0.0
        subsystems.append(
            {
                "subsystem": sub,
                "landed": landed,
                "reverts": row["reverts"],
                "fixes": row["fixes"],
                "short_window_fixups": row["short_window_fixups"],
                "escapes": row["escapes"],
                "escape_rate": rate,
            }
        )

    subsystems.sort(
        key=lambda r: (-r["escape_rate"], -r["escapes"], -r["landed"], r["subsystem"])
    )

    overall_rate = (
        round(total_escapes / product_commits, 4) if product_commits else 0.0
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "totals": {
            "commits_scanned": commits_scanned,
            "product_commits": product_commits,
            "reverts": total_reverts,
            "fixes": total_fixes,
            "short_window_fixups": total_short_window_fixups,
            "escapes": total_escapes,
            "escape_rate": overall_rate,
        },
        "subsystems": subsystems,
    }


def format_table(report: dict[str, object]) -> str:
    """Format a report payload as a human-readable ranked summary table."""
    window = report["window"]
    totals = report["totals"]
    subsystems = report["subsystems"]
    assert isinstance(window, dict)
    assert isinstance(totals, dict)
    assert isinstance(subsystems, list)

    header_parts = [f"ref={window['ref']}"]
    if window["range"]:
        header_parts = [f"range={window['range']}"]
    if window["since"]:
        header_parts.append(f"since={window['since']}")
    if window["until"]:
        header_parts.append(f"until={window['until']}")
    if window["limit"]:
        header_parts.append(f"limit={window['limit']}")
    header_parts.append(f"followup_days={window['followup_days']}")

    lines = [
        f"Defect escape report ({', '.join(header_parts)})",
        (
            f"Totals: commits={totals['commits_scanned']} "
            f"product={totals['product_commits']} "
            f"reverts={totals['reverts']} "
            f"fixes={totals['fixes']} "
            f"short_window_fixups={totals['short_window_fixups']} "
            f"escapes={totals['escapes']} "
            f"escape_rate={totals['escape_rate'] * 100:.1f}%"
        ),
        "",
    ]
    if not subsystems:
        lines.append("No product subsystem commits found in this window.")
        return "\n".join(lines)

    name_width = max(len("Subsystem"), *(len(str(r["subsystem"])) for r in subsystems))
    lines.append(
        f"{'Subsystem':<{name_width}}  {'Landed':>6}  {'Reverts':>7}  "
        f"{'Fixes':>5}  {'Fixups':>6}  {'Escapes':>7}  {'Rate':>6}"
    )
    lines.append("-" * len(lines[-1]))
    for row in subsystems:
        lines.append(
            f"{row['subsystem']:<{name_width}}  {row['landed']:>6d}  "
            f"{row['reverts']:>7d}  {row['fixes']:>5d}  "
            f"{row['short_window_fixups']:>6d}  {row['escapes']:>7d}  "
            f"{row['escape_rate'] * 100:>5.1f}%"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for offline post-merge defect and fixup rate tracking."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--ref", default="HEAD", help="git ref to scan (default: HEAD)")
    parser.add_argument("--range", dest="commit_range", default=None, help="explicit git range A..B")
    parser.add_argument("--since", default=None, help="only include commits on or after this date")
    parser.add_argument("--until", default=None, help="only include commits on or before this date")
    parser.add_argument("--limit", type=_positive_int, default=None, help="max first-parent commits")
    parser.add_argument(
        "--followup-days",
        type=_positive_int,
        default=7,
        help="days within which a fix touching the same file counts as a short-window fixup (default: 7)",
    )
    parser.add_argument(
        "--format",
        choices=("table", "json"),
        default="table",
        help="output format (default: table)",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    git_since = args.since
    window_start_ts: int | None = None
    if args.since:
        parsed_since = _parse_iso_utc_timestamp(args.since)
        if parsed_since is not None:
            window_start_ts = int(parsed_since.timestamp())
            lookback_dt = parsed_since - timedelta(days=args.followup_days)
            git_since = lookback_dt.isoformat()

    git_until = args.until
    window_end_ts: int | None = None
    if args.until:
        parsed_until = _parse_iso_utc_timestamp(args.until, end_of_day=True)
        if parsed_until is not None:
            window_end_ts = int(parsed_until.timestamp())
            git_until = parsed_until.isoformat()

    # Keep the full lookback buffer when --since is bounded; apply --limit to
    # in-window commits inside analyze_commits instead of truncating git log.
    git_limit = None if window_start_ts is not None else args.limit
    window_limit = args.limit if window_start_ts is not None else None

    try:
        commits = load_first_parent_commits(
            repo_root=repo_root,
            ref=args.ref,
            commit_range=args.commit_range,
            since=git_since,
            until=git_until,
            limit=git_limit,
        )
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    report = analyze_commits(
        commits=commits,
        followup_days=args.followup_days,
        window_start_ts=window_start_ts,
        window_end_ts=window_end_ts,
        window_limit=window_limit,
    )
    report["window"] = {
        "ref": None if args.commit_range else args.ref,
        "range": args.commit_range,
        "since": args.since,
        "until": args.until,
        "limit": args.limit,
        "followup_days": args.followup_days,
    }

    if args.format == "json":
        print(json.dumps(report, indent=2, sort_keys=False))
    else:
        print(format_table(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
