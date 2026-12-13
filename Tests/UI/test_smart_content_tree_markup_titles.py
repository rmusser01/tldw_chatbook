"""TASK-34781: SmartContentTree renders markup-shaped titles literally.

Textual's ``Tree.process_label`` runs every ``str`` label through Rich's
``Text.from_markup``. A conversation or note titled with a stray closing tag
(``[/b]``) raised ``MarkupError`` while the tree was populated, and a title
carrying ``[tag]`` text silently lost it from the label. These tests mount the
real widget, let its mount-time worker load the content, paint the tree, and
drive the real Select All / Select None / Invert buttons, which relabel every
row with the selection check mark, a search, whose rebuild re-marks the
selected rows that survive the filter, and ``set_selections``.
"""

from __future__ import annotations

import asyncio

import pytest
from textual.app import App, ComposeResult
from textual.containers import Container
from textual.widgets import Input, Tree

# Collection-time import of the app (Tests/UI RecoveryRequired at setup); see
# Tests/UI/test_smart_content_tree_perf.py for the same pattern.
import tldw_chatbook.app  # noqa: F401,E402
from tldw_chatbook.Chatbooks.chatbook_models import ContentType
from tldw_chatbook.UI.Widgets.SmartContentTree import ContentNodeData, SmartContentTree

pytestmark = pytest.mark.unit


class _TreeHostApp(App[None]):
    """Minimal host app mounting a single SmartContentTree."""

    def __init__(self, tree: SmartContentTree) -> None:
        super().__init__()
        self._tree = tree

    def compose(self) -> ComposeResult:
        with Container():
            yield self._tree


#: A conversation whose title closes a tag that was never opened: Rich's
#: parser raises ``MarkupError`` on it. The subtitle carries tag-shaped text.
CLOSING_TAG_ITEM = ContentNodeData(
    type=ContentType.CONVERSATION,
    id="conv-1",
    title="Draft [/b] plan",
    subtitle="edited [tag] today",
)
#: Notes whose titles parse as markup without raising: the tags vanish from
#: the label (``Keep  visible``) instead of rendering.
TAG_ONLY_ITEMS = (
    ContentNodeData(type=ContentType.NOTE, id="note-1", title="Keep [tag] visible"),
    ContentNodeData(type=ContentType.NOTE, id="note-2", title="[bold]not bold[/bold]"),
)


async def _wait_for_rows(pilot, tree: SmartContentTree, count: int) -> None:
    """Wait until the worker-driven load has added ``count`` content rows.

    A failed population (the ``MarkupError`` this file pins) crashes the
    app through the load worker; re-raise it at once instead of timing out.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 5.0
    while len(tree.all_nodes) < count:
        await pilot.pause(0.05)
        crash = getattr(pilot.app, "_exception", None)
        if crash is not None:
            raise crash
        if loop.time() > deadline:
            raise TimeoutError(
                f"SmartContentTree loaded {len(tree.all_nodes)} of {count} rows"
            )


async def _settle_search(pilot, tree: SmartContentTree, query: str) -> None:
    """Type ``query`` into the search box and wait out the debounced filter."""
    tree.query_one("#content-search", Input).value = query
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 5.0
    while tree.search_query != query.lower() or tree._search_debounce_timer:
        await pilot.pause(0.05)
        if loop.time() > deadline:
            raise TimeoutError(f"search {query!r} never applied")
    await pilot.pause()


def _painted_labels(tree: SmartContentTree) -> dict[str, str]:
    """Plain text of every content row the Tree has laid out, by item id."""
    widget = tree.query_one("#content-tree", Tree)
    return {
        line.node.data.id: line.node.label.plain
        for line in widget._tree_lines
        if line.node.data is not None
    }


def _expected(item: ContentNodeData) -> str:
    return f"{item.title} ({item.subtitle})" if item.subtitle else item.title


@pytest.mark.parametrize(
    "items",
    [
        pytest.param(
            (CLOSING_TAG_ITEM, *TAG_ONLY_ITEMS), id="closing-tag-raises-on-dev"
        ),
        pytest.param(TAG_ONLY_ITEMS, id="tag-text-vanishes-on-dev"),
    ],
)
async def test_markup_shaped_titles_render_literally_and_survive_selection(items):
    def load() -> dict:
        content: dict = {}
        for item in items:
            content.setdefault(item.type, []).append(
                ContentNodeData(
                    type=item.type, id=item.id, title=item.title, subtitle=item.subtitle
                )
            )
        return content

    tree = SmartContentTree(load_content=load)
    app = _TreeHostApp(tree)
    async with app.run_test(size=(100, 40)) as pilot:
        await _wait_for_rows(pilot, tree, len(items))
        await pilot.pause()

        expected = {item.id: _expected(item) for item in items}
        assert _painted_labels(tree) == expected

        # Select All relabels every row as "✓ <label>"; Select None restores it.
        await pilot.click("#select-all")
        await pilot.pause()
        assert _painted_labels(tree) == {
            item_id: f"✓ {label}" for item_id, label in expected.items()
        }
        assert tree.selected_count == len(items)

        await pilot.click("#select-none")
        await pilot.pause()
        assert _painted_labels(tree) == expected
        assert tree.selected_count == 0

        # Invert selects every (unselected) row through the same relabel.
        await pilot.click("#select-invert")
        await pilot.pause()
        selected = {item_id: f"✓ {label}" for item_id, label in expected.items()}
        assert _painted_labels(tree) == selected
        assert tree.selected_count == len(items)

        # A search rebuilds the rows and re-marks the selected survivors
        # (_render_filtered_content -> _mark_node_selected). The query is
        # itself markup-shaped and matches by title or subtitle text.
        await _settle_search(pilot, tree, "[tag]")
        matching = {
            item.id
            for item in items
            if "[tag]" in f"{item.title} {item.subtitle or ''}".lower()
        }
        assert matching and matching != set(expected)
        assert _painted_labels(tree) == {
            item_id: label for item_id, label in selected.items() if item_id in matching
        }

        # Clearing the search re-marks every row; selection survived the filter.
        await _settle_search(pilot, tree, "")
        assert _painted_labels(tree) == selected
        assert tree.selected_count == len(items)

        # set_selections unmarks every row, then re-marks only the given ids.
        first = items[0]
        tree.set_selections({first.type: [first.id]})
        await pilot.pause()
        assert _painted_labels(tree) == {
            item_id: selected[item_id] if item_id == first.id else label
            for item_id, label in expected.items()
        }
        assert tree.selected_count == 1
