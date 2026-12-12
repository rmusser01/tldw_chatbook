"""TASK-34781.2: the Writing detail and source panels paint user text literally.

``WritingDetailPanel`` showed the selected item's title, the newest version's
content preview and the trash list (``"<kind>: <title>"`` per trashed item) in
markup-enabled ``Static`` widgets, and ``WritingSourcePanel`` put each project
title in a markup-enabled ``Static`` inside its list row. Textual parses such a
string as markup:

- ``[b]x[/b]`` painted a bold ``x`` and lost its brackets, and
  ``[@click=app.quit]x`` painted a live click action, on all four surfaces;
- ``[/]`` (a closing tag with nothing to close) raises ``MarkupError``. A
  project row builds its ``Static`` with the title, which Textual parses at
  layout, so the error escaped the render pass and exited the app. The detail
  panel calls ``Static.update``, which parses at once; ``_refresh_mounted``
  swallowed the error, so the surface kept painting the PREVIOUS text (another
  item's title, an older version's body, an old trash list).

TASK-34781 and TASK-34781.1 fixed the same defect in ``SmartContentTree`` and
the Writing outline tree. Each test mounts the real panel in a minimal host,
feeds it through the public setter ``WritingWindow`` calls, and reads what is
painted: the cells that carry ``@click`` meta, each ``Static``'s ``render()``
and the compositor's rows.
"""

from __future__ import annotations

import pytest
from textual.app import App, ComposeResult
from textual.widgets import ListView, Static

# Collection-time import of the app (Tests/UI RecoveryRequired at setup); see
# Tests/UI/test_smart_content_tree_perf.py for the same pattern.
import tldw_chatbook.app  # noqa: F401,E402
from Tests.UI.roleplay_frame_harness import click_meta_cells, painted_rows
from tldw_chatbook.Widgets.Writing.writing_detail_panel import WritingDetailPanel
from tldw_chatbook.Widgets.Writing.writing_source_panel import WritingSourcePanel

pytestmark = pytest.mark.unit

SIZE = (120, 40)

HOSTILE = (
    pytest.param("Draft [/] one", id="closing-tag-raises"),
    pytest.param("[b]bold[/b] draft", id="bold-tag-restyles"),
    pytest.param("[@click=app.quit]quit draft", id="click-action-paints-live"),
)


class _DetailHost(App[None]):
    """Minimal host mounting one WritingDetailPanel with room for every row."""

    CSS = "#writing-detail-editor { height: 4; }"

    def compose(self) -> ComposeResult:
        yield WritingDetailPanel(id="writing-detail-panel")


class _SourceHost(App[None]):
    """Minimal host mounting one WritingSourcePanel."""

    def compose(self) -> ComposeResult:
        yield WritingSourcePanel(id="writing-source-panel")


async def _settle(pilot) -> None:
    await pilot.pause()
    await pilot.pause()


def _painted(app: App) -> str:
    return "\n".join(painted_rows(app.screen))


def _rendered(app: App, selector: str) -> str:
    return str(app.query_one(selector, Static).render())


def _assert_literal(app: App, selector: str, expected: str) -> None:
    """``expected`` is painted verbatim in ``selector`` and nothing is clickable."""
    assert click_meta_cells(app.screen) == []
    assert _rendered(app, selector) == expected
    painted = _painted(app)
    for row in expected.splitlines():
        assert row in painted, (row, painted)


def _chapter(title: str) -> tuple[dict, dict]:
    node = {"kind": "chapter", "source": "local", "id": "c1", "title": "outline"}
    return node, {"id": "c1", "title": title, "status": "draft"}


def _versions(body: str) -> list[dict]:
    return [
        {"id": "v-2", "version_number": 2, "payload": {"content_markdown": body}},
        {"id": "v-1", "version_number": 1, "payload": {}},
    ]


@pytest.mark.parametrize("text", HOSTILE)
async def test_detail_title_paints_a_hostile_title_literally(text: str) -> None:
    app = _DetailHost()
    async with app.run_test(size=SIZE) as pilot:
        panel = app.query_one(WritingDetailPanel)
        panel.load_entity(*_chapter("First chapter"))
        await _settle(pilot)
        _assert_literal(app, "#writing-detail-title", "First chapter")

        panel.load_entity(*_chapter(text))
        await _settle(pilot)

        assert panel.title == text
        _assert_literal(app, "#writing-detail-title", text)


@pytest.mark.parametrize("text", HOSTILE)
async def test_version_preview_paints_hostile_content_literally(text: str) -> None:
    app = _DetailHost()
    async with app.run_test(size=SIZE) as pilot:
        panel = app.query_one(WritingDetailPanel)
        panel.set_versions(_versions("Older body"))
        await _settle(pilot)
        _assert_literal(app, "#writing-version-preview", "Older body")

        panel.set_versions(_versions(text))
        await _settle(pilot)

        assert panel.version_preview_text == text
        _assert_literal(app, "#writing-version-preview", text)
        # The version labels are app copy (v<int>) and still paint.
        _assert_literal(app, "#writing-version-list", "v2\nv1")


@pytest.mark.parametrize("text", HOSTILE)
async def test_trash_list_paints_hostile_titles_literally(text: str) -> None:
    app = _DetailHost()
    async with app.run_test(size=SIZE) as pilot:
        panel = app.query_one(WritingDetailPanel)
        panel.set_trash([{"entity_kind": "scene", "entity_id": "s0", "title": "Old"}])
        await _settle(pilot)
        _assert_literal(app, "#writing-trash-list", "scene: Old")

        panel.set_trash(
            [
                {"entity_kind": "scene", "entity_id": "s1", "title": text},
                {"entity_kind": "chapter", "entity_id": "c9", "title": None},
            ]
        )
        await _settle(pilot)

        expected = [f"scene: {text}", "chapter: Untitled"]
        assert panel.trash_labels == expected
        _assert_literal(app, "#writing-trash-list", "\n".join(expected))


@pytest.mark.parametrize("text", HOSTILE)
async def test_project_rows_paint_hostile_titles_literally(text: str) -> None:
    app = _SourceHost()
    async with app.run_test(size=SIZE) as pilot:
        panel = app.query_one(WritingSourcePanel)
        panel.set_projects([{"id": "p1", "title": text}, {"id": "p2", "title": ""}])
        await panel.refresh_project_list()
        await _settle(pilot)

        expected = [text, "Untitled Project"]
        assert panel.project_titles == expected
        assert click_meta_cells(app.screen) == []
        project_list = app.query_one("#writing-project-list", ListView)
        rows = [str(item.query_one(Static).render()) for item in project_list.children]
        assert rows == expected
        assert [item.project_id for item in project_list.children] == ["p1", "p2"]
        painted = _painted(app)
        for row in expected:
            assert row in painted, (row, painted)


async def test_fixed_app_copy_still_paints_as_before() -> None:
    """The panels' own copy has no markup, so it paints unchanged."""
    app = _DetailHost()
    async with app.run_test(size=SIZE) as pilot:
        panel = app.query_one(WritingDetailPanel)
        await _settle(pilot)
        _assert_literal(app, "#writing-detail-title", "No selection")
        assert "Writing Detail" in _painted(app)

        panel.load_node({"kind": "scene", "source": "local", "title": None})
        panel.set_versions(_versions("Body"))
        panel.set_trash([{"entity_kind": "scene", "entity_id": "s1", "title": None}])
        await _settle(pilot)
        _assert_literal(app, "#writing-detail-title", "Untitled")
        _assert_literal(app, "#writing-version-list", "v2\nv1")
        _assert_literal(app, "#writing-version-preview", "Body")
        _assert_literal(app, "#writing-trash-list", "scene: Untitled")

    source_app = _SourceHost()
    async with source_app.run_test(size=SIZE) as pilot:
        panel = source_app.query_one(WritingSourcePanel)
        panel.set_projects([{"id": "p1", "title": None}])
        await panel.refresh_project_list()
        await _settle(pilot)
        painted = _painted(source_app)
        assert "Writing Projects" in painted
        assert "Untitled Project" in painted
