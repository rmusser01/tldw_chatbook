"""TASK-34781.1: the Writing outline rail paints user titles literally.

Textual's ``Tree.process_label`` runs every ``str`` label through Rich's
``Text.from_markup``. The retired ``WritingOutlineTree`` built its project,
manuscript, chapter and scene rows from user titles as ``str``, so a title
with a stray closing tag (``[/]``) raised ``MarkupError`` while the outline
loaded, and a title carrying ``[b]...[/b]`` was restyled and lost its
brackets. These tests mount the live ``WritingOutlineRail`` (which replaced
``WritingOutlineTree`` in TASK-34908), load hostile titles through
``set_structure``, and read what the Tree paints.
"""

from __future__ import annotations

import pytest
from textual.app import App, ComposeResult

# Collection-time import of the app (Tests/UI RecoveryRequired at setup); see
# Tests/UI/test_smart_content_tree_perf.py for the same pattern.
import tldw_chatbook.app  # noqa: F401,E402
from tldw_chatbook.Widgets.Writing.writing_outline_rail import WritingOutlineRail

pytestmark = pytest.mark.unit


class _OutlineHostApp(App[None]):
    """Minimal host app mounting a single WritingOutlineRail."""

    def compose(self) -> ComposeResult:
        yield WritingOutlineRail(id="writing-outline-rail")


def _structure(*, closing_tag: bool) -> dict:
    """A project whose every user title is markup-shaped.

    With ``closing_tag`` the chapter titles close tags that were never opened,
    which Rich's parser rejects with ``MarkupError``; without it every title
    parses, so on str-label code the tags vanish and restyle the row.
    """
    chapter = "Chapter [/] one" if closing_tag else "Chapter [red]one"
    stray = "Stray [/b] chapter" if closing_tag else "Stray [u]chapter[/u]"
    return {
        "project": {"id": "p1", "title": "[b]bold[/b] project", "version": 1},
        "manuscripts": [
            {
                "id": "m1",
                "title": "Book [i]one[/i]",
                "chapters": [
                    {
                        "id": "c1",
                        "title": chapter,
                        "scenes": [{"id": "s1", "title": "Open [bold]scene"}],
                    }
                ],
                "scenes": [{"id": "s2", "title": None}],
            }
        ],
        "unassigned_chapters": [
            {"id": "c2", "title": stray, "scenes": [{"id": "s3", "title": "[dim]x"}]}
        ],
    }


def _expected_rows(structure: dict) -> list[str]:
    """Tree rows in display order: user titles verbatim, app copy as before."""
    manuscript = structure["manuscripts"][0]
    chapter = manuscript["chapters"][0]
    stray = structure["unassigned_chapters"][0]
    return [
        structure["project"]["title"],
        manuscript["title"],
        chapter["title"],
        chapter["scenes"][0]["title"],
        "Untitled Scene",
        "Unassigned Chapters",
        stray["title"],
        stray["scenes"][0]["title"],
    ]


def _painted_rows(tree: WritingOutlineRail) -> list[str]:
    """Plain text of every row label the Tree has laid out, in order."""
    return [line.node.label.plain for line in tree._tree_lines]


def _painted_text(tree: WritingOutlineRail) -> str:
    """The characters the Tree actually paints, line by line."""
    return "\n".join(tree.render_line(y).text for y in range(len(tree._tree_lines)))


@pytest.mark.parametrize(
    "closing_tag",
    [
        pytest.param(True, id="closing-tag-raises-on-str-labels"),
        pytest.param(False, id="tags-restyle-on-str-labels"),
    ],
)
async def test_markup_shaped_titles_paint_literally(closing_tag: bool) -> None:
    structure = _structure(closing_tag=closing_tag)
    expected = _expected_rows(structure)
    app = _OutlineHostApp()
    async with app.run_test(size=(100, 30)) as pilot:
        outline = app.query_one(WritingOutlineRail)

        outline.set_structure(
            [structure["project"]],
            active_project_id="p1",
            structure=structure,
            active_scene_id=None,
        )
        await pilot.pause()
        await pilot.pause()

        assert _painted_rows(outline) == expected
        painted = _painted_text(outline)
        for title in expected:
            assert title in painted, (title, painted)

        # Literal and unstyled: no markup span survived into a user title.
        user_rows = [
            line.node
            for line in outline._tree_lines
            if line.node.label.plain not in {"Untitled Scene", "Unassigned Chapters"}
        ]
        assert user_rows
        for node in user_rows:
            assert node.label.spans == [], (node.label.plain, node.label.spans)
            assert not node.label.style, (node.label.plain, node.label.style)

        # The data stored on the project node keeps the same literal title.
        proj_node = outline.find_node("project", "p1")
        assert proj_node is not None and proj_node.data is not None
        assert proj_node.data["title"] == structure["project"]["title"]

        # Clearing empties the outline cleanly.
        outline.clear()
        await pilot.pause()
        assert _painted_rows(outline) == []
