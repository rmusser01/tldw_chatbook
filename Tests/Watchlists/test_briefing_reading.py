"""Rendered keyboard paths for Watchlists briefing text, evidence and optional audio."""

import asyncio

import pytest
from textual.widgets import Button, DataTable

from Tests.UI.app_factory import _build_test_app
from Tests.Watchlists.test_watchlists_artifacts_pane import (
    _open_artifacts,
    _painted,
    _painted_widget,
    _seed_complete_briefing,
    _seed_complete_script,
    _seed_watchlist,
    _seeded_item_rows,
    _select_briefing_and_script,
)
from tldw_chatbook.Subscriptions import briefing_audio
from tldw_chatbook.UI.Watchlists_Modules.artifacts_pane import ArtifactsPane
from tldw_chatbook.UI.Watchlists_Modules.content_pane import ContentPane

pytestmark = [pytest.mark.ui, pytest.mark.bootstrap_profile, pytest.mark.asyncio]


async def test_only_written_text_offers_scripts(monkeypatch):
    monkeypatch.setattr(briefing_audio, "PYDUB_AVAILABLE", False)
    app = _build_test_app()
    wid = _seed_watchlist(app)
    async with _open_artifacts(app, wid, size=(100, 30), visual=True) as (
        screen,
        pilot,
        _,
    ):
        pane = screen.query_one(ArtifactsPane)
        for status in ("failed", "empty", "generating", "complete"):
            row = {"id": 42, "status": status, "body_markdown": ""}
            pane.set_reactive(ArtifactsPane.selected_briefing, row)
            await pane.recompose()
            await pilot.pause()
            assert not pane.query("#artifacts-cast-button"), status
            assert not pane.query("#artifacts-scripts-table"), status
            assert "Press Cast" not in _painted(screen, screen.region)
        pane.set_reactive(
            ArtifactsPane.selected_briefing, dict(row, body_markdown="A real text")
        )
        await pane.recompose()
        await pilot.pause()
        assert pane.query_one("#artifacts-cast-button", Button).disabled
        pane.query_one("#artifacts-reader").focus()
        await pilot.press("tab", "tab")
        await pilot.wait_for_scheduled_animations()
        await pilot.pause()
        assert "Optional scripts" not in _painted(screen, screen.region)
        assert pane.query_one("#artifacts-optional-audio").collapsed
        await pilot.press("enter", "tab")
        await pilot.pause()
        await pilot.wait_for_scheduled_animations()
        assert pane.query_one("#artifacts-audio-requirements").has_focus
        copy = _painted(screen, screen.region)
        for phrase in (
            "Optional scripts",
            "preset",
            "voice",
            "pydub",
            "paid",
            "text only",
        ):
            assert phrase in copy, copy
        assert (
            str(pane.query_one("#artifacts-cast-button", Button).label)
            == "Create audio script"
        )


@pytest.mark.parametrize("size", [(100, 30), (160, 42), (235, 52)])
async def test_read_older_text_follow_citation_and_return_by_keyboard(size):
    app = _build_test_app()
    wid = _seed_watchlist(app)
    db = app.watchlist_bundle_service.db
    item_id = _seeded_item_rows(app)[0]["id"]
    with db.transaction() as conn:
        conn.execute(
            "UPDATE subscription_items SET title=? WHERE id=?",
            ("Long story " * 16 + "last word", item_id),
        )
    body = (
        f"Opening [item 99999] [item {item_id}]\n\n" + "Paragraph.\n\n" * 40 + "Ending"
    )
    older = _seed_complete_briefing(app, wid, body=body)
    db.update_briefing(
        older, model_used="local/fixture", covers_from_ts="2025-07-25T00:00:00.123456Z"
    )
    _seed_complete_briefing(app, wid)
    async with _open_artifacts(app, wid, size=size, visual=True) as (
        screen,
        pilot,
        host,
    ):
        history = screen.query_one("#artifacts-table", DataTable)
        history.focus()
        await pilot.press("down")
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert screen.query_one(ArtifactsPane).selected_briefing["id"] == older
        await pilot.press("tab")
        await pilot.pause()
        await pilot.wait_for_scheduled_animations()
        frame = _painted(screen, screen.region)
        assert "Opening" in frame and "Provider" in frame and "local" in frame, frame
        assert "123456" not in frame and "through item" not in frame
        await pilot.press("end")
        await pilot.pause()
        await pilot.wait_for_scheduled_animations()
        frame = _painted(screen, screen.region)
        assert "Ending" in frame, (screen.focused, frame)
        pane = screen.query_one(ArtifactsPane)
        pane.refresh(recompose=True)
        await pilot.pause()
        await pilot.wait_for_scheduled_animations()
        assert screen.focused is pane.query_one("#artifacts-reader")
        assert "Ending" in _painted(screen, screen.region)
        await pilot.press("tab")
        await pilot.pause()
        await pilot.wait_for_scheduled_animations()
        citations = screen.query_one("#artifacts-citations-table", DataTable)
        assert citations.has_focus, screen.focused
        assert "Not available" in _painted(screen, screen.region)
        await pilot.press("enter")
        assert citations.has_focus and screen.active_section == "artifacts"
        await pilot.press("down")
        await pilot.pause()
        await pilot.wait_for_scheduled_animations()
        frame = _painted(screen, screen.region)
        assert "last word" in frame, frame
        await pilot.resize_terminal(size[0] - 8, size[1])
        await pilot.resize_terminal(*size)
        await pilot.pause()
        await pilot.wait_for_scheduled_animations()
        assert citations.has_focus and citations.cursor_row == 1, screen.focused
        await pilot.press("enter")
        async with asyncio.timeout(12):
            while not any(widget.item for widget in screen.query(ContentPane)):
                await pilot.pause(0.02)
        content = screen.query_one(ContentPane)
        assert content.item["item_id"] == item_id
        await pilot.pause()
        assert "Long story" in _painted_widget(screen, content)
        await pilot.press("6")
        async with asyncio.timeout(12):
            while getattr(screen.focused, "id", None) != "artifacts-citations-table":
                await pilot.pause(0.02)
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert screen.query_one(ArtifactsPane).selected_briefing["id"] == older
        citations = screen.query_one("#artifacts-citations-table", DataTable)
        assert citations.has_focus and citations.cursor_row == 1, screen.focused
        assert "t Schedule" in _painted(screen, screen.region)
        await pilot.press("tab", "enter")
        await pilot.pause()
        await pilot.wait_for_scheduled_animations()
        details = _painted(screen, screen.region)
        assert "2025-07-25T00:00:00.123456" in details and "UTC" in details, details
        assert (
            "Through item 5" in details and f"Cited items 99999, {item_id}" in details
        )
        await pilot.press("shift+tab")
        await pilot.pause()
        assert citations.has_focus
        await pilot.press("t")
        await pilot.pause()
        assert screen.focused is screen.query_one("#artifacts-edit-schedule")
        assert host.screen is screen


async def test_missing_audio_extra_keeps_script_readable_but_prevents_synthesis(
    monkeypatch,
):
    monkeypatch.setattr(briefing_audio, "PYDUB_AVAILABLE", False)
    app = _build_test_app()
    wid = _seed_watchlist(app)
    briefing_id, script_id = _seed_complete_script(app, wid)
    async with _open_artifacts(app, wid, visual=True) as (screen, pilot, host):
        await _select_briefing_and_script(screen, pilot, host, briefing_id, script_id)
        assert screen.query_one("#artifacts-synthesize-button", Button).disabled
        assert not screen.query_one("#artifacts-optional-audio").collapsed
        screen.query_one("#artifacts-script-reader").focus()
        await pilot.wait_for_scheduled_animations()
        frame = _painted(screen, screen.region)
        assert "Solo" in frame and "pydub" in frame, frame


@pytest.mark.parametrize("mode", ["auto", "auto_featured", "curated"])
async def test_preview_explains_included_picks_and_omissions(mode):
    from tldw_chatbook.Subscriptions.briefing_readiness import BriefingInputs
    from tldw_chatbook.UI.Watchlists_Modules.artifacts_pane import (
        _input_preview,
        _inputs_summary,
    )

    inputs = BriefingInputs(
        1,
        "ready",
        mode=mode,
        member_count=1,
        checked_count=1,
        eligible_count=40,
        featured_count=3,
        overflow_count=7,
        titles=("Today in Kyoto",),
    )
    preview = _input_preview(inputs)
    assert (
        "Today in Kyoto" in preview
        and "40 included" in preview
        and "7 omitted" in preview
    )
    queued = {"auto": 0, "auto_featured": 3, "curated": 40}[mode]
    assert f"{queued} via queue" in preview
    assert "queued" in preview.lower()
    assert "Preview inputs" not in _inputs_summary(inputs, False, guided=True)
    if mode != "curated":
        assert "7 days" in preview
