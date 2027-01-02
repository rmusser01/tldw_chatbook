"""Shortened paths are measured in terminal cells (TASK-56387)."""

from __future__ import annotations

import unicodedata

import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from rich.cells import cell_len

from tldw_chatbook.UI.Wizards.first_run_protect_state import config_path_line
from tldw_chatbook.Utils.Utils import elide_path_middle, fold_path_lines
from tldw_chatbook.Widgets.Library.library_note_import_canvas import (
    _bounded_source_name,
    bounded_row_name,
)

pytestmark = pytest.mark.unit

#: 33 characters, 61 cells.
WIDE_PATH = "日記/二〇二六年/九月十四日の朝のページと振り返りのメモ書き.md"


@pytest.mark.parametrize(
    ("path", "budget", "shown"),
    (
        ("notes/a.md", 48, "notes/a.md"),
        ("Daily notes/2026/September/pages.md", 20, "Daily notes…pages.md"),
        ("Daily notes/2026/September/pages.md", 9, "…pages.md"),
        ("Daily notes/2026/September/pages.md", 6, "…es.md"),
        ("C:\\Users\\me\\vault\\pages.md", 14, "C:\\Us…pages.md"),
        ("pages.md", 1, "…"),
    ),
)
def test_a_plain_path_is_shortened_as_before(
    path: str, budget: int, shown: str
) -> None:
    assert elide_path_middle(path, budget) == shown


@pytest.mark.parametrize(
    ("path", "budget", "shown"),
    (
        # The name alone is too wide: its end stays, with the extension.
        (WIDE_PATH, 30, "…ページと振り返りのメモ書き.md"),
        # An odd cell is left empty; no character is split.
        (WIDE_PATH, 29, "…ージと振り返りのメモ書き.md"),
        ("日記/二〇二六年/朝.md", 12, "日記/…朝.md"),
        ("vault/inbox/🎉🎉🎉.md", 12, "va…🎉🎉🎉.md"),
        # A flag is two code points that Rich measures apart.
        ("🇯🇵🇫🇷trip/note.md", 11, "🇯🇵…note.md"),
        ("🇯🇵🇫🇷trip/note.md", 9, "…note.md"),
    ),
)
def test_a_wide_path_keeps_the_end_of_its_name(
    path: str, budget: int, shown: str
) -> None:
    assert elide_path_middle(path, budget) == shown


@example("日日日", 2)
@given(
    st.text(alphabet="ab/\\.é日記🎉🇯🇵\u0301\u200d\ufe0f", max_size=90),
    st.integers(min_value=1, max_value=60),
)
def test_a_shortened_path_fits_in_cells_and_in_characters(
    path: str, budget: int
) -> None:
    """Characters too: a sync receipt label is refused above 160 of them."""
    shown = elide_path_middle(path, budget)
    assert cell_len(shown) <= budget
    assert len(shown) <= budget
    row = bounded_row_name(path)
    assert max(cell_len(row), len(row)) <= 56


def test_a_path_that_fits_both_limits_is_not_shortened() -> None:
    path = unicodedata.normalize("NFD", "📁 Résumés/été 2026.md")
    assert elide_path_middle(path, max(len(path), cell_len(path))) == path


def test_a_folded_wide_path_breaks_at_its_separators() -> None:
    lines = fold_path_lines("/日記/二〇二六年/九月十四日", 16).split("\n")
    assert lines == ["/日記/", "二〇二六年/", "九月十四日"]


def test_a_decomposed_name_stays_within_the_character_limit() -> None:
    """macOS stores "é" as two characters in one cell."""
    path = unicodedata.normalize("NFD", "é" * 100 + "/résumé.md")
    shown = elide_path_middle(path, 160)
    assert len(shown) <= 160
    assert shown.endswith(unicodedata.normalize("NFD", "/résumé.md")[1:])


def test_a_name_that_just_fits_is_kept_whole() -> None:
    name = unicodedata.normalize("NFD", "café 日記.md")
    assert elide_path_middle(f"vault/{name}", 13) == f"…{name}"


def test_an_accent_is_not_cut_from_its_letter() -> None:
    cafe = unicodedata.normalize("NFD", "café")
    assert elide_path_middle(f"notes/{cafe * 20}.md", 20) == f"…{cafe * 3}.md"


def test_the_setup_config_line_folds_a_wide_path() -> None:
    path = "/Users/me/文書/個人用の設定/仕事の設定/config.toml"
    lines = config_path_line(path, 50).split("\n")
    assert lines[0] == "Config file:"
    assert "".join(lines[1:]) == path
    assert max(map(cell_len, lines)) <= 50


def test_an_import_row_keeps_folder_and_extension_of_a_wide_name() -> None:
    shown = bounded_row_name("vault/Inbox/" + "朝のページ" * 10 + ".md")
    assert cell_len(shown) <= 56
    assert shown.startswith("vault/Inbox/朝のページ")
    assert shown.endswith(".md")


def test_a_wide_source_name_fits_its_budget() -> None:
    shown = _bounded_source_name("朝のページ" * 10 + ".md", budget=21)
    assert shown == "朝のページ朝のページ…"


def test_an_import_row_keeps_flags_whole() -> None:
    shown = bounded_row_name("vault/" + "🇯🇵" * 40 + ".md")
    head, tail = shown.split("…")
    assert set(head.removeprefix("vault/").split("🇯🇵")) == {""}
    assert set(tail.removesuffix(".md").split("🇯🇵")) == {""}
