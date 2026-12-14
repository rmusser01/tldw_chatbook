"""Mounted native reasoning editor draft and privacy contracts."""

import asyncio

import pytest
from textual.widgets import Button, TextArea

from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
from tldw_chatbook.Chat.reasoning_prefill import PrefillValue
from tldw_chatbook.Constants import WIDE_VIEWPORT_COLUMNS
from tldw_chatbook.Widgets.Console.console_reasoning_prefill_modal import (
    ConsoleReasoningPrefillModal,
    ReasoningPrefillApplyResult,
    ReasoningPrefillEdit,
)


def test_editor_result_repr_never_contains_authored_seed():
    edit = ReasoningPrefillEdit(
        "chat-a", 3, "next_send", PrefillValue(text="PRIVATE-SEED-CANARY")
    )
    assert "PRIVATE-SEED-CANARY" not in repr(edit)


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(200, 50), (120, 40), (80, 24)])
async def test_two_drafts_save_independently_and_guard_other_dirty_draft(size):
    submitted = []

    async def apply(edit):
        submitted.append(edit)
        return ReasoningPrefillApplyResult(True, edit.expected_revision + 1)

    app = ConsolidatedCSSApp(css_path=list(APP_STYLESHEETS))
    modal = ConsoleReasoningPrefillModal(session_id="chat-a", revision=3, apply=apply)
    async with app.run_test(size=size) as pilot:
        app.set_class(size[0] >= WIDE_VIEWPORT_COLUMNS, "-wide-viewport")
        app.push_screen(modal)
        await pilot.pause()
        next_area = modal.query_one("#reasoning-next_send-text", TextArea)
        pin_area = modal.query_one("#reasoning-pinned-text", TextArea)
        frame = modal.query_one("#reasoning-prefill-modal")
        assert frame.region.width == size[0] * 90 // 100
        assert app.focused is next_area
        next_area.load_text("  next\nseed ")
        pin_area.load_text(" dirty pin\n")
        await pilot.pause()
        modal.query_one("#reasoning-next_send-save", Button).press()
        await pilot.pause()
        assert app.screen is modal
        assert submitted[0].value.text == "  next\nseed "
        assert not modal.section_dirty("next_send")
        assert modal.section_dirty("pinned")
        assert pin_area.text == " dirty pin\n"
        await pilot.click(offset=(0, 0))
        assert app.screen is modal
        assert modal.query_one("#reasoning-discard", Button).display
        await pilot.press("escape")
        assert app.screen is modal
        assert modal.query_one("#reasoning-discard", Button).display
        modal.query_one("#reasoning-pinned-save", Button).press()
        await pilot.pause()
        assert submitted[-1].expected_revision == 4
        assert not modal.section_dirty("pinned")
        assert await modal.confirm_quit()
        await pilot.press("escape")
        await pilot.pause()
        assert app.screen is not modal


@pytest.mark.asyncio
async def test_save_supersedes_review_without_cancelling_other_modal_work():
    reviewing, release = asyncio.Event(), asyncio.Event()

    async def refresh(*, durable=False):
        if durable:
            reviewing.set()
            await release.wait()
            return 0, "Stale review", {"next_send": None}
        return 1, "Saved", {}

    async def apply(edit):
        return ReasoningPrefillApplyResult(True, edit.expected_revision + 1)

    app = ConsolidatedCSSApp(css_path=list(APP_STYLESHEETS))
    modal = ConsoleReasoningPrefillModal(
        session_id="chat", revision=0, apply=apply, refresh=refresh
    )
    async with app.run_test() as pilot:
        await app.push_screen(modal)
        modal.query_one("#reasoning-next_send-text", TextArea).load_text("draft")
        other = modal.run_worker(release.wait())
        modal.query_one("#reasoning-refresh", Button).press()
        await asyncio.wait_for(reviewing.wait(), timeout=5)
        modal.query_one("#reasoning-next_send-save", Button).press()
        await pilot.pause()
        release.set()
        await pilot.pause()
        assert not other.is_cancelled
        assert modal.expected_revision == 1
        assert not modal.section_dirty("next_send")


@pytest.mark.asyncio
@pytest.mark.parametrize("success", [True, False])
async def test_typing_during_save_preserves_exact_newer_text_and_focus(success):
    started, release = asyncio.Event(), asyncio.Event()

    async def apply(edit):
        started.set()
        await release.wait()
        return ReasoningPrefillApplyResult(
            success, 1, None if success else "save_failed"
        )

    app = ConsolidatedCSSApp(css_path=list(APP_STYLESHEETS))
    modal = ConsoleReasoningPrefillModal(session_id="chat-a", revision=0, apply=apply)
    async with app.run_test() as pilot:
        app.push_screen(modal)
        await pilot.pause()
        area = modal.query_one("#reasoning-next_send-text", TextArea)
        area.load_text("submitted")
        modal.query_one("#reasoning-next_send-save", Button).press()
        await started.wait()
        area.load_text("new exact\n typing ")
        area.focus()
        assert modal.query_one("#reasoning-pinned-save", Button).disabled
        release.set()
        await pilot.pause()
        assert area.text == "new exact\n typing "
        assert modal.section_dirty("next_send")
        assert app.focused is area
        await pilot.press("escape")
        assert app.screen is modal


@pytest.mark.asyncio
async def test_clear_keeps_other_draft_and_reset_unlocks_pin():
    async def apply(edit):
        return ReasoningPrefillApplyResult(True, edit.expected_revision + 1)

    app = ConsolidatedCSSApp(css_path=list(APP_STYLESHEETS))
    modal = ConsoleReasoningPrefillModal(
        session_id="a",
        revision=0,
        apply=apply,
        next_send=PrefillValue(text="override"),
        recovery=True,
    )
    async with app.run_test(size=(80, 24)) as pilot:
        app.push_screen(modal)
        await pilot.pause()
        pin = modal.query_one("#reasoning-pinned-text", TextArea)
        pin.load_text("new pin draft")
        modal.query_one("#reasoning-next_send-clear", Button).press()
        await pilot.pause()
        assert modal.query_one("#reasoning-next_send-text", TextArea).text == ""
        assert pin.text == "new pin draft" and modal.section_dirty("pinned")
        modal.query_one("#reasoning-pinned-reset", Button).press()
        await pilot.pause()
        assert not modal.query_one("#reasoning-pinned-save", Button).disabled
        assert app.screen is modal


@pytest.mark.asyncio
async def test_layout_action_and_focus_are_painted_at_narrow_size():
    async def apply(edit):
        return ReasoningPrefillApplyResult(True, 1)

    app = ConsolidatedCSSApp(css_path=list(APP_STYLESHEETS))
    modal = ConsoleReasoningPrefillModal(
        session_id="a",
        revision=0,
        apply=apply,
        summary="Unverified: target not qualified.\nEnabled input blocks sending.",
    )
    async with app.run_test(size=(80, 24)) as pilot:
        await app.push_screen(modal)
        await pilot.pause()
        painted = "\n".join(strip.text for strip in modal._compositor.render_strips())
        assert "Reasoning prefill" in painted
        modal.query_one("#reasoning-sections").scroll_home(
            animate=False, immediate=True
        )
        await pilot.pause(0.1)
        assert "Unverified" in "\n".join(
            strip.text for strip in modal._compositor.render_strips()
        )
        modal.query_one("#reasoning-next_send-text", TextArea).focus()
        await pilot.pause()
        assert "Close" in painted
        area = modal.query_one("#reasoning-next_send-text", TextArea)
        assert area.region.height >= 3 and area.region.width > 20
        assert area.has_focus
        button = modal.query_one("#reasoning-pinned-save", Button)
        button.focus()
        await pilot.pause(0.3)
        painted = "\n".join(strip.text for strip in modal._compositor.render_strips())
        assert "Save" in painted
        assert 0 <= button.region.y < 24
        assert button.has_focus
