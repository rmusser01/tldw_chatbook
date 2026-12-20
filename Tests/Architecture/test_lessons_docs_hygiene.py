"""Hygiene guards for active `backlog/docs/lessons-*.md` rulebooks (ADR-415).

Keeps active lessons prose concise, subsystem-indexed, and link-valid while
long-form chronological postmortems live under `backlog/docs/lessons-archive/`.
"""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import unquote

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = REPO_ROOT / "backlog" / "docs"
LESSONS_INDEX = DOCS_DIR / "lessons-index.md"
LESSONS_ARCHIVE_DIR = DOCS_DIR / "lessons-archive"
AGENTS_MD = REPO_ROOT / "AGENTS.md"

MAX_ACTIVE_LESSONS_LINES = 250

EXPECTED_ARCHIVE_FILES: tuple[str, ...] = (
    "lessons-testing-evidence-archive.md",
    "lessons-live-verification-archive.md",
    "lessons-textual-archive.md",
    "lessons-backlog-hygiene-archive.md",
    "lessons-console-wiring-archive.md",
)

_FENCED_CODE_RE = re.compile(
    r"^[ \t]{0,3}(`{3,}|~{3,})[^\n]*(?:\n.*?)?(?:\n[ \t]{0,3}\1[ \t]*$|\Z)",
    re.MULTILINE | re.DOTALL,
)
_INLINE_CODE_RE = re.compile(r"(?<!`)(`+)(?!`)[^\n]+?(?<!`)\1(?!`)")
_MARKDOWN_LINK_RE = re.compile(
    r"(?<!!)\[[^\]]+\]\((<[^>\n]+>(?:[ \t]+[^)\n]*)?|(?:[^()\n]|\([^()\n]*\))+)\)"
)
_EXTERNAL_SCHEMES = ("http://", "https://", "mailto:")


def strip_code_regions(markdown: str) -> str:
    """Remove fenced and inline code regions before scanning markdown links."""
    without_fences = _FENCED_CODE_RE.sub("", markdown)
    return _INLINE_CODE_RE.sub(" ", without_fences)


def extract_relative_markdown_targets(markdown: str) -> list[str]:
    """Extract relative file targets from markdown links, stripping fragments."""
    cleaned = strip_code_regions(markdown)
    targets: list[str] = []
    for raw_target in _MARKDOWN_LINK_RE.findall(cleaned):
        target = raw_target.strip()
        if not target or target.startswith("#"):
            continue
        if target.startswith("<") and ">" in target:
            target = target[1 : target.index(">")].strip()
        else:
            # Drop optional markdown link title: path/to/file.md "Title"
            target = target.split()[0]
        if target.lower().startswith(_EXTERNAL_SCHEMES):
            continue
        path_only = target.split("#", 1)[0].strip()
        if not path_only:
            continue
        targets.append(unquote(path_only))
    return targets


def find_broken_relative_links(
    markdown_file: Path,
    *,
    repo_root: Path | None = None,
) -> list[tuple[str, Path]]:
    """Return `(target, resolved_path)` pairs that are invalid or missing."""
    root = (repo_root or REPO_ROOT).resolve()
    text = markdown_file.read_text(encoding="utf-8")
    broken: list[tuple[str, Path]] = []
    for target in extract_relative_markdown_targets(text):
        if target.startswith("/") or Path(target).is_absolute():
            broken.append((target, Path(target)))
            continue
        resolved = (markdown_file.parent / target).resolve()
        if not resolved.is_relative_to(root) or not resolved.exists():
            broken.append((target, resolved))
    return broken


def find_oversized_files(
    files: list[Path],
    *,
    max_lines: int = MAX_ACTIVE_LESSONS_LINES,
) -> list[tuple[Path, int]]:
    """Return `(path, line_count)` pairs exceeding `max_lines`."""
    oversized: list[tuple[Path, int]] = []
    for path in files:
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        if line_count > max_lines:
            oversized.append((path, line_count))
    return oversized


def active_lessons_files(docs_dir: Path = DOCS_DIR) -> list[Path]:
    """Return all active `lessons-*.md` files excluding `lessons-index.md`."""
    return sorted(
        path
        for path in docs_dir.glob("lessons-*.md")
        if path.is_file() and path.name != "lessons-index.md"
    )


def test_lessons_index_exists_and_links_every_active_lessons_file() -> None:
    assert LESSONS_INDEX.is_file(), (
        f"Missing canonical lessons index: {LESSONS_INDEX.relative_to(REPO_ROOT)}"
    )
    active = active_lessons_files()
    assert len(active) >= 12, (
        f"Expected at least 12 active lessons-*.md files, found {len(active)}"
    )

    index_targets = {
        (LESSONS_INDEX.parent / target).resolve()
        for target in extract_relative_markdown_targets(
            LESSONS_INDEX.read_text(encoding="utf-8")
        )
    }
    missing = [
        path.name for path in active if path.resolve() not in index_targets
    ]
    assert missing == [], (
        "backlog/docs/lessons-index.md is missing relative markdown links for: "
        f"{missing}"
    )


def test_all_relative_links_in_active_lessons_resolve() -> None:
    assert LESSONS_INDEX.is_file(), "backlog/docs/lessons-index.md must exist"
    files_to_check = [LESSONS_INDEX, *active_lessons_files()]
    failures: list[str] = []
    for md_file in files_to_check:
        for target, resolved in find_broken_relative_links(md_file):
            rel_file = md_file.relative_to(REPO_ROOT).as_posix()
            failures.append(f"{rel_file}: broken link ({target}) -> {resolved}")
    assert failures == [], "\n".join(failures)


def test_active_lessons_and_index_respect_line_budget() -> None:
    assert LESSONS_INDEX.is_file(), "backlog/docs/lessons-index.md must exist"
    files_to_check = [LESSONS_INDEX, *active_lessons_files()]
    oversized = find_oversized_files(
        files_to_check, max_lines=MAX_ACTIVE_LESSONS_LINES
    )
    assert oversized == [], (
        f"Active lessons files must stay <= {MAX_ACTIVE_LESSONS_LINES} lines "
        "(ADR-415; move verbose chronological narratives to "
        "backlog/docs/lessons-archive/):\n"
        + "\n".join(
            f"  {path.relative_to(REPO_ROOT).as_posix()}: {count} lines"
            for path, count in oversized
        )
    )


def test_archived_historical_lessons_exist_and_are_non_empty() -> None:
    assert LESSONS_ARCHIVE_DIR.is_dir(), (
        "Missing archive directory: backlog/docs/lessons-archive/"
    )
    missing_or_empty: list[str] = []
    for name in EXPECTED_ARCHIVE_FILES:
        archive_path = LESSONS_ARCHIVE_DIR / name
        if not archive_path.is_file() or archive_path.stat().st_size == 0:
            missing_or_empty.append(name)
    assert missing_or_empty == [], (
        "Expected non-empty historical archives under "
        f"backlog/docs/lessons-archive/: {missing_or_empty}"
    )

    assert LESSONS_INDEX.is_file(), "backlog/docs/lessons-index.md must exist"
    index_targets = {
        (LESSONS_INDEX.parent / target).resolve()
        for target in extract_relative_markdown_targets(
            LESSONS_INDEX.read_text(encoding="utf-8")
        )
    }
    unlinked = [
        name
        for name in EXPECTED_ARCHIVE_FILES
        if (LESSONS_ARCHIVE_DIR / name).resolve() not in index_targets
    ]
    assert unlinked == [], (
        "backlog/docs/lessons-index.md is missing relative markdown links for "
        f"archived logs: {unlinked}"
    )


def test_agents_md_references_lessons_index() -> None:
    text = AGENTS_MD.read_text(encoding="utf-8")
    assert "backlog/docs/lessons-index.md" in text, (
        "AGENTS.md must reference backlog/docs/lessons-index.md as the "
        "canonical entry point for active lessons (ADR-415)."
    )


def test_extract_relative_markdown_targets_filters_external_anchors_and_code() -> None:
    sample = "\n".join(
        [
            "See [active](lessons-textual.md#focus) and [dir](lessons-archive/).",
            'With title: [adr](../decisions/415-harness-defaults-pit-of-success-and-lessons-archive.md "ADR").',
            "Encoded spaces: [task](../tasks/task-42%20-%20Demo.md).",
            "Code label: [`code-label`](target.md) and parens [ver](foo_(v2).md).",
            "Inline fence mention ``` should not swallow [after](after-inline.md).",
            "Double backticks: ``use `x` [fake](missing-double.md)``.",
            "Ignore [ext](https://example.com/a), [http](http://example.com), "
            "[mail](mailto:a@b.c), [anchor](#section), ![img](pic.png).",
            "Ignore inline `[fake](missing.md)`.",
            "```markdown",
            "[fenced](also-missing.md)",
            "```",
            "After fence: [post](post-fence.md).",
        ]
    )
    assert extract_relative_markdown_targets(sample) == [
        "lessons-textual.md",
        "lessons-archive/",
        "../decisions/415-harness-defaults-pit-of-success-and-lessons-archive.md",
        "../tasks/task-42 - Demo.md",
        "target.md",
        "foo_(v2).md",
        "after-inline.md",
        "post-fence.md",
    ]


def test_find_broken_relative_links_and_oversized_files_catch_violations(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("# Outside\n", encoding="utf-8")

    existing = repo / "good.md"
    existing.write_text("# Good\n", encoding="utf-8")
    parens = repo / "foo_(v2).md"
    parens.write_text("# Version 2\n", encoding="utf-8")

    doc = repo / "lessons-sample.md"
    doc.write_text(
        "[ok](good.md#top) and [v2](foo_(v2).md) and [`bad-code-label`](missing.md#frag) "
        "and [abs](/tmp) and [escape](../outside.md)\n"
        + ("line\n" * (MAX_ACTIVE_LESSONS_LINES + 5)),
        encoding="utf-8",
    )

    broken = find_broken_relative_links(doc, repo_root=repo)
    assert [target for target, _ in broken] == [
        "missing.md",
        "/tmp",
        "../outside.md",
    ]

    oversized = find_oversized_files([existing, doc], max_lines=MAX_ACTIVE_LESSONS_LINES)
    assert len(oversized) == 1
    assert oversized[0][0] == doc
    assert oversized[0][1] > MAX_ACTIVE_LESSONS_LINES
