"""Exercise the fixed local external-search worker with synthetic directories."""

from contextlib import contextmanager
from time import monotonic

import pytest

from tldw_chatbook.Tools.external_file_scan import (
    ExternalFileMatch,
    ExternalReadBudget,
    external_file_worker_available,
    read_external_file,
    scan_external_files,
)
from tldw_chatbook.Utils.filesystem_identity import capture_directory_chain
from tldw_chatbook.Utils.sensitive_paths import SensitiveExclusion

pytestmark = pytest.mark.skipif(
    not external_file_worker_available(),
    reason="requires verified native directory handles",
)


def test_zero_hit_scan_stops_at_the_work_limit(tmp_path):
    for index in range(10):
        (tmp_path / f"fixture-{index}.txt").write_text(
            "nothing to match", encoding="utf-8"
        )
    result = scan_external_files(
        capture_directory_chain(tmp_path),
        query="needle",
        mode="text",
        budget=ExternalReadBudget(entries=3),
    )
    assert result.partial_reason == "entry_limit"
    assert result.entries_visited == 3
    assert result.bytes_inspected == 3 * len("nothing to match")
    assert result.matches == ()


@pytest.mark.parametrize(
    ("limits", "reason"),
    [
        ({"entries": 2}, "entry_limit"),
        ({"matches": 1}, "match_limit"),
        ({"output_bytes": len("more/fixture.txtneedle")}, "output_limit"),
    ],
)
def test_search_reports_its_stopping_limit_after_an_unsupported_file(
    tmp_path, limits, reason
):
    root = tmp_path / "fixtures"
    more = root / "more"
    more.mkdir(parents=True)
    (root / "binary.bin").write_bytes(b"\x00binary")
    (more / "fixture.txt").write_text("needle")

    result = scan_external_files(
        capture_directory_chain(root),
        query="needle",
        mode="text",
        budget=ExternalReadBudget(**limits),
    )

    assert result.partial_reason == reason


@pytest.mark.parametrize(
    "relative_path",
    [
        "fixture:2026.txt",
        "~fixture.txt",
        r"archive\fixture.txt",
        r"~archive\2026:12/nested-fixture.txt",
    ],
)
def test_literal_posix_path_survives_search_and_followup_read(tmp_path, relative_path):
    candidate = tmp_path / relative_path
    candidate.parent.mkdir(parents=True, exist_ok=True)
    candidate.write_text("supplier renewal\nfollow-up\n", encoding="utf-8")
    root = capture_directory_chain(tmp_path)

    for mode, query in (("name", candidate.name), ("text", "supplier renewal")):
        result = scan_external_files(root, query=query, mode=mode)
        assert result.partial_reason is None
        (match,) = result.matches
        assert match.relative_path == relative_path
        read = read_external_file(root, match, start_line=2, line_count=1)
        assert read.text == "follow-up"
        assert read.partial_reason is None


@pytest.mark.parametrize(
    "relative_path",
    [
        "/fixture",
        "../fixture",
        "other/../fixture",
        "./fixture",
        "other//fixture",
        "a\0b",
    ],
)
def test_matched_paths_require_literal_relative_components(relative_path):
    with pytest.raises(ValueError):
        ExternalFileMatch(relative_path, (0,) * 6)


def test_excluded_entries_are_filtered_before_discovery(tmp_path):
    secret = tmp_path / "filtered"
    secret.mkdir()
    (secret / "needle.txt").write_text("needle in a private fixture", encoding="utf-8")
    (tmp_path / "needle.txt").write_text(
        "needle in an approved fixture", encoding="utf-8"
    )
    result = scan_external_files(
        capture_directory_chain(tmp_path),
        query="needle",
        mode="text",
        exclusions=(SensitiveExclusion("subtree", "filtered"),),
    )
    assert [match.relative_path for match in result.matches] == ["needle.txt"]
    assert result.bytes_inspected == len("needle in an approved fixture")
    assert "private fixture" not in str(result)


def test_followup_read_requires_the_observed_file_revision(tmp_path):
    candidate = tmp_path / "fixture.txt"
    candidate.write_text("first line\nneedle\nlast line\n", encoding="utf-8")
    root = capture_directory_chain(tmp_path)
    (match,) = scan_external_files(root, query="needle", mode="text").matches
    result = read_external_file(root, match, start_line=2, line_count=1)
    assert result.text == "needle"
    assert result.partial_reason is None
    swap = tmp_path / "replacement.txt"
    swap.write_text("unreviewed content\n", encoding="utf-8")
    swap.replace(candidate)
    result = read_external_file(root, match, start_line=1, line_count=3)
    assert result.partial_reason == "search_again"
    assert result.text == ""


def test_name_search_includes_binary_names_without_returning_bytes(tmp_path):
    (tmp_path / "fixture-name.bin").write_bytes(b"\0payload")
    root = capture_directory_chain(tmp_path)
    result = scan_external_files(root, query="fixture-name", mode="name")
    assert [match.relative_path for match in result.matches] == ["fixture-name.bin"]
    assert result.bytes_inspected == 0
    read = read_external_file(root, result.matches[0], start_line=1, line_count=3)
    assert read.partial_reason == "unsupported_content"
    assert read.text == ""


def test_workspace_exclusions_use_the_same_case_and_unicode_rules_as_file_tools():
    from pathlib import Path
    from types import SimpleNamespace

    from tldw_chatbook.Chat.console_external_file_search import ConsoleExternalFiles

    directory = SimpleNamespace(canonical_root=Path("/Work/FÓLDER"))
    paths = frozenset({Path("/work/fo\u0301lder/Hidden/Notes")})
    assert ConsoleExternalFiles._root_exclusions(directory, paths) == (
        SensitiveExclusion("subtree", "Hidden/Notes"),
    )


def test_descriptor_exit_refusal_discards_only_that_directory(tmp_path, monkeypatch):
    from tldw_chatbook.Tools import external_file_scan as worker

    monkeypatch.chdir(tmp_path)
    stable = tmp_path / "stable-needle.txt"
    stable.write_text("needle")
    displaced = tmp_path / "displaced"
    displaced.mkdir()
    (displaced / "unproved.txt").write_text("needle")
    nested = displaced / "nested"
    nested.mkdir()
    (nested / "unproved.txt").write_text("needle")
    open_directory = worker._directory

    @contextmanager
    def verify_directory(path, exclusions, **kwargs):
        with open_directory(path, exclusions, **kwargs) as descriptor:
            yield descriptor
        if path == displaced.name:
            raise worker.UnsafeCapture("fixture_exit_refusal")

    monkeypatch.setattr(worker, "_directory", verify_directory)
    request = worker._LocalScanRequest(
        "test-operation",
        capture_directory_chain(tmp_path),
        ExternalReadBudget(),
        (),
        query="needle",
    )
    result = worker._ScanWork(request, monotonic()).scan()
    assert [match.relative_path for match in result.matches] == [stable.name]
    assert result.partial_reason == "unavailable_files"
    assert result.bytes_inspected == 2 * len("needle")
