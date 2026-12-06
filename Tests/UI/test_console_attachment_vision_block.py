"""TASK-33620.2: a staged image the model can't take is its own blocker.

On dev f9baac8706 the screen passed the vision refusal ("Console send
blocked: <model> can't accept images. Remove the attachment, ...") through
the composer's ``setup_blocked_reason`` slot. ``build_console_disabled_reason``
then matched the word "model" in it and painted "Send blocked — choose a
model to continue ›", and the setup-blocked class turned that strip into an
``app.run_setup_wizard`` link: one click sent a set-up user into the
first-run wizard.

Every test here drives the real ChatScreen, store and composer. The model is
the harness's llama.cpp ``local-model``, which the real capability tables do
not list, so the real classifier refuses the image: nothing is stubbed.
"""

from __future__ import annotations

from dataclasses import replace
import time

import pytest
from textual.widgets import Button, Input, Static

from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
from Tests.UI.test_console_dictation import _mounted_console, _ready_host
from Tests.UI.test_console_native_chat_flow import _sync_console_control_bar_now
from tldw_chatbook.Chat.attachment_core import PendingAttachment
from tldw_chatbook.UI.Console_Modules.deck_tray import DeckItemKind
from tldw_chatbook.Widgets.Console import ConsoleComposerBar
from tldw_chatbook.Widgets.Console.console_deck_tray import ConsoleDeckTray
from tldw_chatbook.Widgets.Console.console_draft_text_area import ConsoleDraftTextArea

# The harness mounts the real ChatScreen, controller and store.
pytestmark = pytest.mark.bootstrap_profile

MODEL = "local-model"
NOTICE = f"{MODEL} can't accept images"
# The bounded Send strip omits model IDs; the row and tooltip still name it.
STRIP_REASON = "Send blocked — this model can't accept images"


def _image() -> PendingAttachment:
    return PendingAttachment(
        file_path="/tmp/leaf.png",
        display_name="leaf.png",
        file_type="image",
        insert_mode="attachment",
        data=b"\x89PNG-bytes",
        mime_type="image/png",
        original_size=116,
        processed_size=116,
    )


async def _stage_image(
    console, pilot, draft: str = "", *, strip_reason: str = STRIP_REASON
):
    composer = console.query_one("#console-native-composer", ConsoleComposerBar)
    store = console._ensure_console_chat_store()
    session_id = store.ensure_session().id
    composer.load_draft(draft)
    assert store.add_pending_attachment(session_id, _image())
    console._sync_console_control_bar()
    strip = composer.query_one("#console-send-disabled-reason", Static)
    await _wait_for_render(pilot, lambda: strip.content.plain == strip_reason)
    # A synchronous control update still needs the original layout yield before
    # the next test action can hit a button in the newly displayed row.
    await pilot.pause()
    return composer, store, session_id


async def _wait_for_render(pilot, predicate):
    """Observe the real coalesced refresh; a single pause does not await it."""
    deadline = time.monotonic() + 5
    while not predicate() and time.monotonic() < deadline:
        await pilot.pause(0.05)
    assert predicate(), "Console control-bar replay did not publish the expected state"


def _row_text(app, widget) -> str:
    """The text the compositor paints across ``widget``'s own region."""
    region = widget.region
    assert region.width > 0 and region.height > 0, widget
    screen = app.screen
    assert screen.region.contains_region(region), (widget, region, screen.region)
    hit, _ = app.get_widget_at(region.x, region.y)
    assert hit is widget or widget in hit.ancestors_with_self, (hit, widget)
    strips = screen._compositor.render_strips()
    return "".join(
        strip.crop(region.x, region.right).text
        for strip in strips[region.y : region.bottom]
    )


@pytest.mark.asyncio
async def test_a_vision_block_names_the_model_and_never_links_to_setup():
    _app, host = _ready_host()
    async with host.run_test(size=(235, 52)) as pilot:
        console = await _mounted_console(host, pilot)
        composer, _store, _session = await _stage_image(console, pilot)

        # The real classifier's verbatim refusal is what the screen holds.
        verbatim = console._console_attachment_blocked_reason()
        assert verbatim.startswith(
            f"Console send blocked: {MODEL} can't accept images."
        )

        strip = composer.query_one("#console-send-disabled-reason", Static)
        assert strip.content.plain == STRIP_REASON
        assert "choose a model" not in strip.content.plain
        assert "run_setup_wizard" not in strip.content.markup
        assert not composer.has_class("console-composer-setup-blocked")
        send = composer.query_one("#console-send-message", Button)
        assert send.disabled
        assert send.tooltip == verbatim

        block = console.query_one("#console-deck-tray", ConsoleDeckTray)
        assert block.display
        copy = block.query_one("#console-attachment-block-copy", Static)
        assert copy.content.plain == f"! {NOTICE}"
        labels = [str(b.label) for b in block.query(".console-deck-tray-action")]
        assert labels == ["Remove imgs", "Switch model"]
        assert list(block.query("#console-attachment-block-switch-model"))
        assert list(block.query("#console-attachment-block-remove"))


@pytest.mark.asyncio
async def test_switch_model_opens_the_console_model_picker_and_keeps_draft_and_image():
    from tldw_chatbook.Widgets.Console.console_model_popover import ConsoleModelPopover

    _app, host = _ready_host()
    async with host.run_test(size=(235, 52)) as pilot:
        console = await _mounted_console(host, pilot)
        composer, store, session_id = await _stage_image(
            console, pilot, draft="what colour is this leaf?"
        )

        assert await pilot.click("#console-attachment-block-switch-model")
        await pilot.pause()

        assert isinstance(host.screen, ConsoleModelPopover), host.screen_stack
        assert composer.draft_text() == "what colour is this leaf?"
        assert [p.display_name for p in store.pending_attachments(session_id)] == [
            "leaf.png"
        ]


@pytest.mark.asyncio
async def test_remove_image_clears_the_image_and_the_block_and_keeps_the_draft():
    _app, host = _ready_host()
    async with host.run_test(size=(235, 52)) as pilot:
        console = await _mounted_console(host, pilot)
        composer, store, session_id = await _stage_image(
            console, pilot, draft="never mind the picture"
        )

        assert store.add_pending_attachment(
            session_id,
            replace(_image(), file_path="/tmp/second.png", display_name="second.png"),
        )
        console._sync_console_control_bar()
        await pilot.pause()
        assert len(store.pending_attachments(session_id)) == 2
        remove = console.query_one("#console-attachment-block-remove", Button)
        assert str(remove.label) == "Remove imgs"
        assert "Remove imgs" in _row_text(host, remove)
        await pilot.click("#console-attachment-block-remove")
        await pilot.pause()

        assert store.pending_attachments(session_id) == []
        await _wait_for_render(
            pilot, lambda: not console.query_one("#console-deck-tray").display
        )
        assert not console.query_one("#console-deck-tray").display
        assert composer.draft_text() == "never mind the picture"
        assert not composer.query_one("#console-send-message", Button).disabled


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (235, 52)], ids=["80x24", "235x52"])
async def test_the_chip_the_block_copy_and_both_actions_are_painted_whole(size):
    _app, host = _ready_host()
    async with host.run_test(size=size) as pilot:
        console = await _mounted_console(host, pilot)
        composer, _store, _session = await _stage_image(console, pilot)
        await pilot.pause()

        chip = composer.query_one("#console-attachment-indicator", Static)
        draft = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        block = console.query_one("#console-deck-tray", ConsoleDeckTray)
        # ConsoleDeckTray owns per-item attachment chips; duplicate inline indicator is hidden.
        assert not chip.display
        copy = block.query_one("#console-attachment-block-copy", Static)
        if size[0] < 120:
            assert draft.content_region.width >= 19
            # At 80 cols with >=2 active deck items, summary truncates cleanly so actions stay whole.
            assert _row_text(host, copy).strip().startswith("! local-")
        else:
            pill = block.query_one("#console-deck-tray-pill-1", Button)
            assert "leaf.png" in _row_text(host, pill)
            assert _row_text(host, copy).strip() == f"! {NOTICE}"
        for button_id, label in (
            ("#console-attachment-block-remove", "Remove imgs"),
            ("#console-attachment-block-switch-model", "Switch model"),
        ):
            assert label in _row_text(host, block.query_one(button_id, Button))


@pytest.mark.asyncio
async def test_both_actions_are_a_shift_tab_away_and_enter_opens_the_picker():
    from tldw_chatbook.Widgets.Console.console_model_popover import ConsoleModelPopover

    _app, host = _ready_host()
    async with host.run_test(size=(80, 24)) as pilot:
        console = await _mounted_console(host, pilot)
        composer, store, session_id = await _stage_image(console, pilot)
        composer.focus()
        await pilot.pause()

        reached = []
        for _ in range(8):
            await pilot.press("shift+tab")
            await pilot.pause()
            reached.append(host.focused.id)
            if host.focused.id == "console-attachment-block-remove":
                break
        assert reached[-2:] == [
            "console-attachment-block-switch-model",
            "console-attachment-block-remove",
        ], reached

        await pilot.press("tab")
        await pilot.pause()
        assert host.focused.id == "console-attachment-block-switch-model"
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(host.screen, ConsoleModelPopover), host.screen_stack
        assert len(store.pending_attachments(session_id)) == 1


@pytest.mark.asyncio
async def test_a_switch_that_clears_the_block_leaves_the_keyboard_in_the_draft(
    monkeypatch,
):
    """Live 2026-10-29: after Switch model fixed the block, typed keys vanished."""
    import weakref

    from tldw_chatbook.Chat import attachment_core
    from tldw_chatbook.Widgets.modal_dismissal import _restore_focus_after_dismissal

    capable = {"on": False}
    monkeypatch.setattr(
        attachment_core, "is_vision_capable", lambda _p, _m: capable["on"]
    )
    _app, host = _ready_host()
    async with host.run_test(size=(235, 52)) as pilot:
        console = await _mounted_console(host, pilot)
        composer, store, session_id = await _stage_image(
            console, pilot, draft="describe it"
        )
        switch = console.query_one("#console-attachment-block-switch-model", Button)
        switch.focus()
        await pilot.pause()
        # Warm readiness before the dismissal/sync pair must run in one tick.
        await _sync_console_control_bar_now(console)
        assert host.focused is switch

        capable["on"] = True  # the picked model reads images
        _restore_focus_after_dismissal(  # the picker's dismissal: row shown
            host, console, weakref.ref(switch), switch.id
        )
        assert console._sync_console_control_bar() is True  # then the sync
        await pilot.pause()

        tray = console.query_one("#console-deck-tray", ConsoleDeckTray)
        assert not any(it.kind is DeckItemKind.ATTACHMENT_BLOCK for it in tray.state.items)
        assert list(tray.query("#console-attachment-block-switch-model")) == []
        assert composer.draft_has_focus, host.focused
        await pilot.press("Z")
        await pilot.pause()
        assert composer.draft_text() == "describe itZ"
        assert len(store.pending_attachments(session_id)) == 1


@pytest.mark.asyncio
async def test_enter_on_remove_image_hands_the_keyboard_back_to_the_composer():
    _app, host = _ready_host()
    async with host.run_test(size=(80, 24)) as pilot:
        console = await _mounted_console(host, pilot)
        composer, store, session_id = await _stage_image(
            console, pilot, draft="keep typing after this"
        )
        console.query_one("#console-attachment-block-remove", Button).focus()
        await pilot.pause()

        await pilot.press("enter")
        await pilot.pause()

        assert store.pending_attachments(session_id) == []
        assert composer.draft_has_focus, host.focused
        assert composer.draft_text() == "keep typing after this"


@pytest.mark.asyncio
async def test_with_no_model_chosen_setup_owns_the_strip_and_the_row_stays_hidden(
    monkeypatch,
):
    """No model chosen is the setup blocker's to say, not the vision row's."""
    from dataclasses import replace

    _app, host = _ready_host()
    async with host.run_test(size=(235, 52)) as pilot:
        console = await _mounted_console(host, pilot)
        selection = console._build_console_provider_selection
        model_chosen = {"on": False}

        def no_model_until_chosen():
            chosen = selection()
            if model_chosen["on"]:
                return chosen
            return replace(chosen, explicit_model=None, configured_model=None)

        monkeypatch.setattr(
            console, "_build_console_provider_selection", no_model_until_chosen
        )
        composer, store, session_id = await _stage_image(
            console, pilot, strip_reason="Send blocked — choose a model to continue ›"
        )

        assert console._console_setup_blocked_reason()
        strip = composer.query_one("#console-send-disabled-reason", Static)
        assert strip.content.plain == "Send blocked — choose a model to continue ›"
        assert composer.query_one("#console-send-message", Button).disabled
        tray = console.query_one("#console-deck-tray", ConsoleDeckTray)
        assert not any(it.kind is DeckItemKind.ATTACHMENT_BLOCK for it in tray.state.items)
        assert list(tray.query("#console-attachment-block-copy")) == []
        assert len(store.pending_attachments(session_id)) == 1

        model_chosen["on"] = True
        console._sync_console_control_bar()
        await _wait_for_render(
            pilot,
            lambda: bool(list(tray.query("#console-attachment-block-copy"))),
        )

        assert any(it.kind is DeckItemKind.ATTACHMENT_BLOCK for it in tray.state.items)
        copy = tray.query_one("#console-attachment-block-copy", Static)
        assert copy.content.plain == f"! {NOTICE}"
        assert strip.content.plain == STRIP_REASON


@pytest.mark.asyncio
async def test_a_long_model_id_is_ellipsized_and_both_actions_stay_whole_at_80x24(
    monkeypatch,
):
    """AC#5 for an id too long for the row: the copy gives, the actions don't."""
    from dataclasses import replace

    long_model = "qwen2.5-coder-32b-instruct-q4_k_m.gguf"
    _app, host = _ready_host()
    async with host.run_test(size=(80, 24)) as pilot:
        console = await _mounted_console(host, pilot)
        selection = console._build_console_provider_selection
        monkeypatch.setattr(
            console,
            "_build_console_provider_selection",
            lambda: replace(selection(), explicit_model=long_model),
        )
        _composer, _store, _session = await _stage_image(console, pilot)
        await pilot.pause()

        tray = console.query_one("#console-deck-tray", ConsoleDeckTray)
        copy = tray.query_one("#console-attachment-block-copy", Static)
        assert copy.content.plain == f"! {long_model} can't accept images"
        painted = _row_text(host, copy).strip()
        assert painted.startswith(f"! {long_model[:5]}") and painted.endswith("…"), painted
        assert copy.tooltip.startswith(
            f"Console send blocked: {long_model} can't accept images."
        )
        for button_id, label in (
            ("#console-attachment-block-remove", "Remove imgs"),
            ("#console-attachment-block-switch-model", "Switch model"),
        ):
            assert label in _row_text(host, tray.query_one(button_id, Button))


@pytest.mark.asyncio
async def test_attachment_action_hover_uses_shared_colors_and_keeps_focus_visible():
    from tldw_chatbook.UI.Console_Modules.composer_run_controls import (
        attachment_block_strip,
    )

    class ActionHarness(ConsolidatedCSSApp):
        CSS_PATH = [str(path) for path in APP_STYLESHEETS]

        def compose(self):
            row = attachment_block_strip()
            row.add_class("-visible")
            row.disabled = False
            yield row
            yield Button("Reference", id="shared-button")
            yield Input(id="focus-owner")

    host = ActionHarness()
    async with host.run_test(size=(80, 24)) as pilot:
        host.query_one("#focus-owner", Input).focus()
        reference = host.query_one("#shared-button", Button)
        action = host.query_one("#console-attachment-block-remove", Button)
        await pilot.pause()
        resting = (action.styles.background, action.styles.color)
        assert await pilot.hover("#shared-button")
        await pilot.pause()
        expected = (reference.styles.background, reference.styles.color)
        assert await pilot.hover("#console-attachment-block-remove")
        await pilot.pause()
        hovered = (action.styles.background, action.styles.color)
        assert hovered == expected
        assert hovered != resting
        action.focus()
        await pilot.pause()
        assert action.has_focus
        assert action.styles.text_style.bold and action.styles.text_style.underline
        assert (action.styles.background, action.styles.color) != hovered
