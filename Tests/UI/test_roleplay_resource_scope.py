"""Visible guidance distinguishes samples, chat links and stored card copies."""

import pytest
from textual.app import ComposeResult
from textual.widgets import Button, Static, TabbedContent

from Tests.UI.consolidated_css import ConsolidatedCSSApp
from tldw_chatbook.Widgets.Persona_Widgets.personas_character_dictionaries import (
    PersonasCharacterDictionariesWidget,
)
from tldw_chatbook.Widgets.Persona_Widgets.personas_character_world_books import (
    PersonasCharacterWorldBooksWidget,
)
from tldw_chatbook.Widgets.Persona_Widgets.personas_dictionary_detail import (
    PersonasDictionaryDetailWidget,
)
from tldw_chatbook.Widgets.Persona_Widgets.personas_lore_detail import (
    PersonasLoreDetailWidget,
)
from tldw_chatbook.Widgets.Persona_Widgets.personas_dictionary_tryit import (
    PersonasDictionaryTryItWidget,
)
from tldw_chatbook.Widgets.Persona_Widgets.personas_lore_tryit import (
    PersonasLoreTryItWidget,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("panel", "kind", "mode"),
    [
        (PersonasCharacterDictionariesWidget, "dicts", "Dictionaries"),
        (PersonasCharacterWorldBooksWidget, "worldbooks", "Lore"),
    ],
)
async def test_card_copy_guidance_is_visible_without_hover(panel, kind, mode):
    class Host(ConsolidatedCSSApp):
        def compose(self) -> ComposeResult:
            yield panel()

    async with Host().run_test(size=(80, 24)) as pilot:
        prefix = f"#personas-char-{kind}"
        assert await pilot.click(prefix + "-toggle")
        hint = pilot.app.query_one(prefix + "-scope", Static)
        assert hint.region.height > 0
        assert f"{mode} > Attachments > Link to chat" in str(hint.render())
        assert (
            str(pilot.app.query_one(prefix + "-add", Button).label) == "Copy to card…"
        )
        assert (
            str(pilot.app.query_one(prefix + "-detach", Button).label) == "Remove copy"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("preview", "limit"),
    [
        (PersonasDictionaryTryItWidget, "500 tokens, sorted evenly"),
        (PersonasLoreTryItWidget, "no chat history"),
    ],
)
async def test_sample_limits_remain_visible_when_ready(preview, limit):
    class Host(ConsolidatedCSSApp):
        def compose(self) -> ComposeResult:
            yield preview()

    async with Host().run_test(size=(80, 24)) as pilot:
        widget = pilot.app.query_one(preview)
        widget.set_ready(True)
        hint = widget.query_one(".roleplay-sample-scope", Static)
        assert hint.region.height > 0
        assert "Sample only" in str(hint.render())
        assert limit in str(hint.render())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("detail", "kind"),
    [(PersonasDictionaryDetailWidget, "dict"), (PersonasLoreDetailWidget, "lore")],
)
async def test_chat_link_explains_effect_of_editing(detail, kind):
    class Host(ConsolidatedCSSApp):
        def compose(self) -> ComposeResult:
            yield detail()

    async with Host().run_test(size=(100, 30)) as pilot:
        prefix = f"#personas-{kind}"
        pilot.app.query_one(
            prefix + "-tabs", TabbedContent
        ).active = f"personas-{kind}-tab-attachments"
        await pilot.pause()
        hint = pilot.app.query_one(prefix + "-link-scope", Static)
        assert hint.region.height > 0
        assert "Edits affect linked chats" in str(hint.render())
        assert (
            str(pilot.app.query_one(prefix + "-attach-add", Button).label)
            == "Link to chat…"
        )
        assert (
            str(pilot.app.query_one(prefix + "-attach-detach", Button).label)
            == "Unlink"
        )
