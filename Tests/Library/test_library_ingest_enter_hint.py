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
        # Fix round 1 (I2): nothing new to import keeps the generic copy; the
        # line beside Start says what starting does (task-2223 keeps it open).
        (dict(source_is_folder=True, import_count=0), "start import"),
        # Fix round 2 (N1): a scan stopped at its cap is exact -- the submit
        # walks the folder with the same cap -- so the count carries no "+".
        (dict(source_is_folder=True, import_count=1000), "import 1000 files"),
        # Fix round 2 (N2): a capped duplicate probe makes the count a
        # ceiling, hedged as the summary hedges it ("at most N will import").
        (dict(source_is_folder=True, import_count=4, import_is_ceiling=True), "import up to 4 files"),
        (dict(rechecks=True, start_enabled=False), "check again, then import"),
        (dict(rechecks=True, start_enabled=False, source_is_folder=True), "check again"),
        (dict(start_enabled=False), None),
    ],
    ids=[
        "blank", "whitespace", "no-verdict-file", "no-verdict-folder", "file-open",
        "folder-open", "folder-of-one", "folder-nothing-new", "folder-at-scan-cap",
        "folder-ceiling", "path-problem", "folder-refused", "gate-shut-otherwise",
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


def _folder(count: int, **fields) -> PreflightResult:
    paths = [f"/x/f{n}.md" for n in range(count)]
    base = dict(source_is_folder=True, total_files=count, type_groups={"generic": paths})
    base.update(fields)
    return _verdict(**base)


def test_a_folder_with_nothing_new_keeps_the_generic_start_label():
    """Fix round 1 (I2): every file a predicted duplicate -- Start stays open
    (task-2223) and its label must not promise "Import 3 files"."""
    state = build_library_ingest_state((), form=_form("/x", _folder(3, already_in_library=3)))
    assert state.start_enabled is True
    assert state.forecast.will_import == 0
    assert state.start_label == "Start import"


def test_a_folder_counted_at_the_scan_cap_states_the_exact_count():
    """Fix round 2 (N1): the submit walks the folder with the same
    ``collect_directory_files`` and the same scan cap, so a truncated scan's
    count is exactly what the press imports -- "1000+" promised files it
    leaves behind."""
    state = build_library_ingest_state((), form=_form("/x", _folder(1000, truncated=True)))
    assert state.start_label == "Import 1000 files"


def test_a_capped_duplicate_probe_makes_the_count_a_ceiling():
    """Fix round 2 (N2): the probe stopped at its candidate cap with 20
    matches, so "5 will import" is a ceiling; the label hedges it the way the
    summary line does."""
    from tldw_chatbook.Library.library_ingest_state import forecast_summary_line

    verdict = _folder(25, already_in_library=20, already_in_library_capped=True)
    state = build_library_ingest_state((), form=_form("/x", verdict))
    assert forecast_summary_line(state.forecast).startswith("at most 5 will import")
    assert state.start_label == "Import up to 5 files"


def test_a_folder_press_may_import_only_on_the_count_it_was_made_on():
    """Fix round 1 (I1): a re-check of the same text may let an armed folder
    press import only when the verdict it replaces was the same folder."""
    from tldw_chatbook.Library.library_ingest_state import folder_verdict_unchanged

    seen = _folder(3)
    assert folder_verdict_unchanged(seen, _folder(3)) is True
    assert folder_verdict_unchanged(None, _folder(3)) is False
    assert folder_verdict_unchanged(seen, _folder(4)) is False
    assert folder_verdict_unchanged(seen, _folder(3, already_in_library=1)) is False
    assert folder_verdict_unchanged(_folder(0), _folder(1)) is False
    assert folder_verdict_unchanged(_verdict(), _verdict()) is False
    renamed = _folder(3, type_groups={"generic": ["/x/a.md", "/x/b.md", "/x/c.md"]})
    assert folder_verdict_unchanged(seen, renamed) is False
