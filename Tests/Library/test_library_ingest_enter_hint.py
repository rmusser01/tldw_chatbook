"""TASK-34000.33 (L-30a): the Enter chip and the Start label name what THIS press does.

Owner ruling 2026-12-03 (folders two-step): a file or URL keeps arm-and-fire
("check, then import"); a folder's armed press -- Enter or Start -- only
checks and shows its file count ("import N files" / "Import N files"); a
blank field has no Enter chip. The predicates are the ones a submit obeys
(the controller delegates to them), so the footer cannot drift from Enter.
"""

from __future__ import annotations

import pytest

from tldw_chatbook.Library.ingest_preflight import analyze_path
from tldw_chatbook.Library.ingest_types import PreflightResult
from tldw_chatbook.Library.library_ingest_state import (
    LibraryIngestFormState,
    build_library_ingest_state,
    ingest_enter_hint,
    ingest_precheck_is_current,
    ingest_verdict_is_path_problem,
)


def _verdict(**fields) -> PreflightResult:
    base = dict(
        type_groups={"generic": ["/x/a.md"]},
        warnings=[],
        errors=[],
        total_size=10,
        truncated=False,
        total_files=1,
    )
    base.update(fields)
    return PreflightResult(**base)


def _hint(**fields) -> str | None:
    base = dict(
        path="/x/a.md",
        precheck_current=True,
        rechecks=False,
        start_enabled=True,
        source_is_folder=False,
        import_count=1,
    )
    base.update(fields)
    return ingest_enter_hint(**base)


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        (dict(path=""), None),
        (dict(path="   "), None),
        (dict(precheck_current=False), "check, then import"),
        (dict(precheck_current=False, source_is_folder=True), "check, then import"),
        (dict(), "start import"),
        (dict(source_is_folder=True, import_count=3), "import 3 files"),
        (dict(source_is_folder=True, import_count=1), "import 1 file"),
        (dict(rechecks=True, start_enabled=False), "check again, then import"),
        (dict(rechecks=True, start_enabled=False, source_is_folder=True), "check again"),
        (dict(start_enabled=False), None),
    ],
    ids=[
        "blank", "whitespace", "no-verdict-file", "no-verdict-folder", "file-open",
        "folder-open", "folder-of-one", "path-problem", "folder-refused", "gate-shut-otherwise",
    ],
)
def test_the_enter_chip_names_what_this_press_does(fields, expected):
    assert _hint(**fields) == expected


def _form(path: str, preflight=None, *, checking=False, described=None) -> LibraryIngestFormState:
    form = LibraryIngestFormState()
    form.path = path
    form.preflight = preflight
    form.preflight_checking = checking
    form.preflight_path = path.strip() if described is None else described
    return form


def test_the_shared_predicates_read_the_form_echo():
    assert ingest_precheck_is_current(_form("/x/a.md", _verdict())) is True
    assert ingest_precheck_is_current(_form("/x/a.md")) is False
    assert ingest_precheck_is_current(_form("/x/a.md", _verdict(), checking=True)) is False
    assert ingest_precheck_is_current(_form("/x/b.md", _verdict(), described="/x/a.md")) is False
    assert ingest_verdict_is_path_problem(_form("/x/a.md", _verdict(path_invalid=True))) is True
    assert ingest_verdict_is_path_problem(_form("/x/a.md")) is False


def test_the_start_label_counts_files_only_on_a_current_open_folder_verdict():
    """Owner ruling (Q4): Start reads "Import N files" once a folder's count is known."""
    folder = _verdict(
        source_is_folder=True,
        total_files=3,
        type_groups={"generic": ["/x/a.md", "/x/b.md", "/x/c.md"]},
    )
    assert build_library_ingest_state((), form=_form("/x", folder)).start_label == "Import 3 files"
    stale = _form("/x", folder, described="/elsewhere")
    assert build_library_ingest_state((), form=stale).start_label == "Start import"
    assert build_library_ingest_state((), form=_form("/x/a.md", _verdict())).start_label == "Start import"
    assert build_library_ingest_state((), form=_form("")).start_label == "Start import"


def test_the_precheck_marks_a_folder_as_a_folder(tmp_path):
    (tmp_path / "a.md").write_text("# A\n", encoding="utf-8")
    assert analyze_path(str(tmp_path), probe_url=False).source_is_folder is True
    assert analyze_path(str(tmp_path / "a.md"), probe_url=False).source_is_folder is False
