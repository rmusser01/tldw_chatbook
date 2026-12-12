"""A delete confirmation shows the item's name literally (TASK-46190).

``DeleteConfirmationDialog`` overrides ``ConfirmationDialog.compose`` and
rendered its message, item details and warning with markup on, so a
conversation or task title such as ``[/b] plan`` raised ``MarkupError`` and
``[bold]x[/bold]`` lost its brackets: the class of TASK-32802.2.
"""

from __future__ import annotations

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Label

from tldw_chatbook.Widgets.delete_confirmation_dialog import DeleteConfirmationDialog


class _Harness(App):
    def compose(self) -> ComposeResult:
        yield Label("host")


SUBJECTS = ["[/b] plan", "[bold]not actually bold[/bold]", "[TODO] Q3 plan", "plain"]


async def _rendered(subject: str) -> dict[str, str]:
    app = _Harness()
    async with app.run_test() as pilot:
        await app.push_screen(
            DeleteConfirmationDialog(
                item_type="Conversation",
                item_name=subject,
                additional_warning=f"Messages in {subject} are removed too.",
            )
        )
        await pilot.pause()
        return {
            name: app.screen.query_one(selector).render().plain
            for name, selector in (
                ("title", ".dialog-title"),
                ("message", ".dialog-message"),
                ("details", ".item-details"),
                ("warning", ".warning-message"),
            )
        }


@pytest.mark.asyncio
@pytest.mark.parametrize("subject", SUBJECTS)
async def test_delete_confirmation_names_the_item_verbatim(subject):
    rendered = await _rendered(subject)
    for name in ("message", "details", "warning"):
        assert subject in rendered[name], (name, rendered[name])
    assert rendered["title"] == "Delete Conversation?"
