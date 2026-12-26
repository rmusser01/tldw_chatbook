"""Production-shell checks for the short-terminal daily briefing path."""

import pytest
from textual.widgets import Button, Input, Select

from Tests.UI.app_factory import _build_test_app
from Tests.UI.full_app_destination_context import full_app_destination_context
from Tests.UI.test_watchlists_source_create_form import CREATE_FIELD_ORDER
from Tests.Watchlists.test_first_briefing_setup import _wait

pytestmark = [pytest.mark.ui, pytest.mark.asyncio, pytest.mark.bootstrap_profile]

SHORT = (80, 24)


def frame(screen):
    return "\n".join(
        strip.text.rstrip() for strip in screen._compositor.render_strips()
    )


def visible(screen, target):
    widget = screen.focused
    assert widget and widget.id == target, (target, widget, frame(screen))
    assert screen.region.contains_region(widget.region), (
        widget,
        widget.region,
        frame(screen),
    )
    assert widget in screen._compositor.visible_widgets, (widget, frame(screen))


async def test_short_feed_form_walk_resize_and_validation():
    app = _build_test_app()
    name = "Morning briefing for a very long named destination in a compact terminal"
    wid = app.watchlist_bundle_service.create(name)["id"]
    host = full_app_destination_context(app, "watchlists_collections")
    async with host.run_test(size=SHORT) as pilot:
        screen = host.context_screen
        await _wait(pilot, lambda: screen._tree_watchlists, "rail")
        preferred = screen.region_layout
        screen.action_new_source()
        await _wait(
            pilot,
            lambda: getattr(screen.focused, "id", None) == "sources-create-name",
            "Name",
        )
        screen.query_one("#sources-create-name", Input).value = "News"
        screen.query_one("#sources-create-url", Input).value = "invalid"
        screen.query_one("#sources-create-watchlist", Select).value = wid
        await pilot.pause()
        labels = [
            "Name",
            "URL",
            "Type",
            "Active",
            "Watchlist",
            "New Watchlist",
            "Tags",
            "Feed checks",
            "Add and check",
            "Create",
            "Cancel",
        ]
        for direction, indices in (("tab", range(11)), ("shift+tab", range(9, -1, -1))):
            for i in indices:
                if i or direction != "tab":
                    await pilot.press(direction)
                await pilot.pause()
                visible(screen, CREATE_FIELD_ORDER[i])
                painted = frame(screen)
                assert labels[i] in painted, painted
                if i == 4:
                    detail = screen.query_one("#sources-destination-value")
                    text = " ".join(
                        line.text[detail.region.x : detail.region.right].strip()
                        for line in screen._compositor.render_strips()[
                            detail.region.y : detail.region.bottom
                        ]
                    )
                    assert text == name, painted
                if i == 7:
                    assert "Every" in painted and "briefings separately" in painted, (
                        painted
                    )
                if i >= 8:
                    assert "Create" in painted and "Cancel" in painted
        await pilot.press(*(["tab"] * 9), "enter")
        await _wait(
            pilot,
            lambda: getattr(screen.focused, "id", None) == "sources-create-url",
            "error",
        )
        for size in (SHORT, (100, 30), (160, 42), SHORT):
            await pilot.resize_terminal(*size)
            await pilot.pause()
            visible(screen, "sources-create-url")
            assert "Enter a full URL" in frame(screen), frame(screen)
            assert "invalid" in frame(screen), frame(screen)
            assert screen.query_one("#sources-create-url", Input).value == "invalid"
            assert screen.query_one("#sources-create-watchlist", Select).value == wid
            assert screen.region_layout == preferred
        assert not app.watchlist_bundle_service.list_sources(wid)


@pytest.mark.parametrize("ready", [True, False])
async def test_provider_and_remedy_paint_at_action(monkeypatch, ready):
    from Tests.Watchlists.test_watchlists_artifacts_pane import (
        _open_artifacts,
        _seed_watchlist,
        _FakeChat,
        _use_fake_chat,
    )
    from tldw_chatbook.Subscriptions.briefing_service import BriefingProvider
    from tldw_chatbook.UI.Watchlists_Modules import briefing_reader

    app = _build_test_app()
    wid = _seed_watchlist(app)
    chat = _FakeChat()
    _use_fake_chat(monkeypatch, chat)
    route = BriefingProvider(
        "anthropic",
        "reader",
        "configured" if ready else "",
        "" if ready else "Add an API key",
    )
    monkeypatch.setattr(
        briefing_reader, "inspect_briefing_provider", lambda preset: route
    )
    async with _open_artifacts(app, wid, size=SHORT, visual=True) as (
        screen,
        pilot,
        host,
    ):
        screen.query_one("#artifacts-start-setup", Button).press()
        await _wait(pilot, lambda: screen.query("#briefing-setup-back"), "guide")
        action = "artifacts-generate-button" if ready else "artifacts-provider-settings"
        for size in (SHORT, (100, 30), (120, 36), (160, 42), (235, 52)):
            await pilot.resize_terminal(*size)
            screen.query_one("#" + action).focus()
            await pilot.pause()
            visible(screen, action)
            painted = frame(screen)
            assert (
                screen.query_one("#artifacts-generate-button", Button).disabled
                is not ready
            )
            expected = (
                (
                    "titles",
                    "quota",
                    "Generate once",
                    "Choose a schedule",
                    "Reload history",
                    "Saved on this device",
                )
                if ready
                else ("API key", "Ctrl+5", "Open Settings")
            )
            assert all(
                word in painted for word in ("anthropic", "reader", *expected)
            ), painted
        assert not chat.calls


async def test_schedule_consequences_stay_with_confirmation(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-api-key")
    from Tests.Watchlists.test_watchlists_artifacts_pane import (
        _open_artifacts,
        _seed_watchlist,
        _open_schedule_draft,
    )

    app = _build_test_app()
    wid = _seed_watchlist(app, items=0)
    db = app.subscriptions_db
    async with _open_artifacts(app, wid, size=SHORT, visual=True) as (
        screen,
        pilot,
        host,
    ):
        dialog = await _open_schedule_draft(screen, pilot, host)
        kind = dialog.query_one("#briefing-schedule-kind", Select)
        for mode in ("interval", "daily_local"):
            kind.value = mode
            if mode == "daily_local":
                dialog.query_one(
                    "#briefing-schedule-zone", Select
                ).value = "Asia/Kathmandu"
            await pilot.pause()
            for size in (SHORT, (160, 42), SHORT):
                await pilot.resize_terminal(*size)
                dialog.query_one("#briefing-schedule-save", Button).focus()
                await pilot.pause()
                visible(dialog, "briefing-schedule-save")
                painted = frame(dialog)
                words = (
                    "Morning AI Brief",
                    "Chatbook",
                    "open",
                    "quota",
                    "No new",
                    "Schedule anyway",
                    dialog.row["provider_setup"].model_used,
                    "Asia/Kathmandu" if mode == "daily_local" else "now",
                )
                assert all(word in painted for word in words), painted
        await pilot.press("escape")
        assert not db.list_briefing_schedules() and not db.list_briefings(wid)


async def test_short_settings_repair_return_is_read_only(monkeypatch):
    from Tests.Watchlists.test_watchlists_artifacts_pane import (
        _seed_watchlist,
        _FakeChat,
        _use_fake_chat,
    )
    from tldw_chatbook.UI.Watchlists_Modules.watchlist_tree import TreeScope

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    app = _build_test_app()
    app._cli_no_splash = True
    chat = _FakeChat()
    _use_fake_chat(monkeypatch, chat)
    async with app.run_test(size=SHORT) as pilot:
        await _wait(pilot, lambda: app._ui_ready, "shell startup")
        wid = _seed_watchlist(app)
        db = app.watchlist_bundle_service.db
        preset = db.insert_briefing_preset(
            "Analyst", roster_json="[]", provider="anthropic", model="briefing-model"
        )
        db.set_watchlist_briefing_settings(wid, default_preset_id=preset)
        await pilot.press("ctrl+5")
        await _wait(
            pilot, lambda: getattr(app.screen, "_tree_watchlists", None), "rail"
        )
        screen = app.screen
        scope = TreeScope(kind="watchlist", watchlist_id=wid)
        screen._commit_management_tree_scope(scope)
        screen.active_section = "artifacts"
        await _wait(
            pilot, lambda: screen.query("#artifacts-provider-settings"), "missing key"
        )
        screen.query_one("#artifacts-provider-settings").focus()
        await pilot.press("enter")
        await _wait(
            pilot,
            lambda: app.screen.query("#settings-provider-api-key"),
            "provider settings",
        )
        await pilot.pause()
        for size in (SHORT, (100, 30)):
            await pilot.resize_terminal(*size)
            await pilot.pause()
            await pilot.wait_for_scheduled_animations()
            visible(app.screen, "settings-provider-api-key")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture-new-key")
        await pilot.press("ctrl+5")
        await _wait(
            pilot,
            lambda: (
                app.screen.query("#artifacts-generate-button")
                and not app.screen.query_one("#artifacts-generate-button").disabled
            ),
            "revalidated provider",
        )
        await pilot.pause()
        assert app.screen.tree_scope == scope
        assert "fixture-new-key" not in frame(app.screen)
        assert (
            not chat.calls
            and not db.list_briefings(wid)
            and not db.list_briefing_schedules()
        )


async def test_short_stop_stays_available_after_invalid_draft(monkeypatch):
    from Tests.Watchlists.test_watchlists_artifacts_pane import (
        _open_artifacts,
        _seed_watchlist,
        _open_schedule_draft,
    )

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app = _build_test_app()
    wid = _seed_watchlist(app)
    name = "Morning AI Brief [research] with a very long destination name " + "A" * 34
    app.watchlist_bundle_service.rename(wid, name)
    db = app.subscriptions_db
    db.set_watchlist_briefing_settings(wid, briefing_cadence_seconds=86400)
    async with _open_artifacts(app, wid, size=SHORT, visual=True) as (
        screen,
        pilot,
        host,
    ):
        dialog = await _open_schedule_draft(screen, pilot, host)
        kind = dialog.query_one("#briefing-schedule-kind", Select)
        save = dialog.query_one("#briefing-schedule-save", Button)
        await pilot.pause()
        assert save.disabled and "working provider" in frame(dialog)
        kind.value = "daily_local"
        time = dialog.query_one("#briefing-schedule-time", Input)
        time.value = "28:77"
        await pilot.resize_terminal(100, 30)
        await pilot.resize_terminal(*SHORT)
        await pilot.pause()
        assert save.disabled and time.value == "28:77"
        kind.value = "off"
        await pilot.pause()
        assert not save.disabled
        save.focus()
        await pilot.pause()
        visible(dialog, "briefing-schedule-save")
        painted = frame(dialog)
        for word in (
            "[research]",
            "Stop scheduled writing",
            "history",
            "already in progress",
            "Turn off briefing",
        ):
            assert word in painted, painted
        await pilot.press("shift+tab", "enter")
        await pilot.pause()
        assert host.screen is screen
        assert db.get_briefing_schedule(wid)["briefing_cadence_seconds"] == 86400
        assert not db.list_briefings(wid)


async def test_scheduled_local_list_has_a_provider_repair_path_from_server(monkeypatch):
    from Tests.Watchlists.test_watchlists_artifacts_pane import (
        _open_artifacts,
        _seed_watchlist,
    )
    from tldw_chatbook.Subscriptions.briefing_service import BriefingProvider
    from tldw_chatbook.UI.Watchlists_Modules import briefing_reader

    monkeypatch.setattr(
        briefing_reader,
        "inspect_briefing_provider",
        lambda preset: BriefingProvider("anthropic", "reader", "", "Add an API key"),
    )
    app = _build_test_app()
    wid = _seed_watchlist(app)
    db = app.subscriptions_db
    db.set_watchlist_briefing_settings(wid, briefing_cadence_seconds=86400)
    before = db.get_briefing_schedule(wid)
    async with _open_artifacts(app, wid, size=SHORT, visual=True) as (
        screen,
        pilot,
        host,
    ):
        screen.runtime_backend = "server"
        await pilot.pause()
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert screen.query_one("#watchlists-backend-select").disabled
        assert not screen.query("#artifacts-provider-settings")
        switch = screen.query_one("#artifacts-start-setup", Button)
        assert "Switch to Local" in str(switch.label)
        switch.focus()
        await pilot.press("enter")
        await _wait(
            pilot, lambda: screen.query("#artifacts-provider-settings"), "repair"
        )
        assert screen.runtime_backend == "local"
        assert screen._briefing_watchlist_id() == wid
        assert screen.query("#artifacts-input-off")
        assert screen.query_one("#artifacts-generate-button").disabled
        assert db.get_briefing_schedule(wid) == before and not db.list_briefings(wid)


async def test_parked_read_lease_does_not_expand_compact_sources():
    from tldw_chatbook.UI.Watchlists_Modules.region_layout import Region

    app = _build_test_app()
    host = full_app_destination_context(app, "watchlists_collections")
    # Below 101 columns Read shows one pane and has no grips to open a rail with.
    async with host.run_test(size=(102, 30)) as pilot:
        screen = host.context_screen
        nav = Region.LEFT_RAIL
        assert screen.active_section == "items"
        assert screen._effective_region_layout.is_collapsed(nav)
        screen.query_one("#wl-grip-left_rail", Button).press()
        await pilot.pause()
        assert not screen._effective_region_layout.is_collapsed(nav)
        screen.active_section = "sources"
        await pilot.resize_terminal(100, 30)
        await pilot.pause()
        assert screen._responsive_priority_lease.read_mode
        assert screen._effective_region_layout.is_collapsed(nav)
        screen.query_one("#wl-grip-left_rail", Button).press()
        await pilot.pause()
        assert not screen._effective_region_layout.is_collapsed(nav)
