"""Isolated first-briefing qualification. Run as a module to retain plain-text frames."""

from __future__ import annotations

import asyncio
import io
from contextlib import asynccontextmanager
import os
import subprocess
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from scripts.capture_user_guide import _isolate as isolate_profile, _wait as wait_until


@asynccontextmanager
async def boot_real_app(size: tuple[int, int], before_boot=None):
    """Run the production app inside the guide's isolated child process."""
    from tldw_chatbook.app import TldwCli
    from tldw_chatbook.Chat.console_exchange_capture import (
        install_safe_capture_trimming,
    )
    from tldw_chatbook.Chat.console_semantic_revision import (
        install_semantic_coordination,
    )
    from tldw_chatbook.Sync_Interop.chat_sync_source import install_chat_sync_hashing

    loop = asyncio.get_running_loop()
    previous = loop.get_task_factory()
    loop.set_task_factory(asyncio.eager_task_factory)
    try:
        install_semantic_coordination()
        install_chat_sync_hashing()
        install_safe_capture_trimming()
        if before_boot is not None:
            before_boot()
        app = TldwCli()
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            yield app, pilot
    finally:
        loop.set_task_factory(previous)


def _frame_text(app) -> str:
    """Capture painted terminal cells including overlays, without an SVG export."""
    from rich.console import Console

    width, height = app.size
    output = io.StringIO()
    console = Console(
        width=width, height=height, file=output, color_system=None, safe_box=False
    )
    console.print(
        app.screen._compositor.render_update(
            full=True, screen_stack=app._background_screens, simplify=False
        )
    )
    return output.getvalue()


ZONE = "America/Los_Angeles"
FEED = "https://example.org/news.xml"


@pytest.mark.integration
@pytest.mark.timeout(460)
@pytest.mark.parametrize("mode", ["daily", "interval"])
def test_first_briefing_journey(mode, tmp_path):
    """Keep the guide driver's process-global isolation out of the pytest process."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "Tests.QA.test_watchlists_first_briefing_journey",
            mode,
            str(tmp_path),
        ],
        cwd=Path(__file__).resolve().parents[2],
        text=True,
        capture_output=True,
        timeout=420,
        check=False,
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-12000:]
    assert "second edition" in (tmp_path / f"{mode}-return.txt").read_text()


def _configure():
    from tldw_chatbook import config
    from tldw_chatbook.Chat.provider_setup_persistence import persist_provider_setup
    from tldw_chatbook.UI.Wizards import first_run_setup_state as wizard

    draft = wizard.FirstRunProviderDraft(
        provider="llama_cpp",
        endpoint="http://127.0.0.1:8791/v1/chat/completions",
        credential=wizard.ProviderCredentialDraft("none", "", 0),
    )
    mutation = wizard.build_first_run_provider_commit(
        draft,
        "guide-model",
        config.load_cli_config_and_ensure_existence(force_reload=True),
    )
    assert persist_provider_setup(mutation).fully_applied


def _capture(app, path):
    text = _frame_text(app)
    focus = getattr(app.focused, "id", None)
    assert focus and not app.focused.disabled
    assert app.focused in app.screen._compositor.visible_widgets
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(
        f"{app.size.width}×{app.size.height} · focus #{focus}\n"
        + "\n".join(line.rstrip() for line in text.splitlines())
        + "\n",
        encoding="utf-8",
    )
    return text


async def _journey(mode, output):
    import httpx
    from textual.events import Paste
    from tldw_chatbook.Subscriptions import briefing_service, monitoring_engine

    daily = mode == "daily"
    calls = []
    fetched = []

    async def feed(url, **kwargs):
        assert url == FEED
        fetched.append(url)
        n = len(fetched)
        return httpx.Response(
            200,
            request=httpx.Request("GET", url),
            headers={"content-type": "application/rss+xml"},
            text=f"""<rss version="2.0"><channel><title>City desk</title>
            <link>https://example.org/</link><description>Daily news</description>
            <item><guid>report-{n}</guid><title>City update {n}</title>
            <link>https://example.org/report-{n}</link>
            <description>Library opening hours for edition {n}.</description>
            </item></channel></rss>""",
        )

    async def provider(_chat, *, endpoint, model, user, **kwargs):
        calls.append((endpoint, model))
        n = len(calls)
        assert f"City update {n}" in user
        edition = "first" if n == 1 else "second"
        return f"Library hours, {edition} edition [item {n}]"

    monitoring_engine.guarded_fetch_httpx_async = feed
    briefing_service._invoke_chat = provider

    async def find(selector):
        try:
            await wait_until(pilot, lambda: app.screen.query(selector), selector)
        except TimeoutError as exc:
            raise AssertionError(
                f"{selector} unavailable on {type(app.screen).__name__}\n{_frame_text(app)}"
            ) from exc
        return app.screen.query_one(selector)

    async def paste(value):
        field = app.focused
        field.post_message(Paste(value))
        await pilot.pause()
        assert field.value == value

    async def focus(selector):
        target = await find(selector)
        for _ in range(80):
            if app.focused is target:
                return target
            await pilot.press("tab")
            target = app.screen.query_one(selector)
        raise AssertionError(f"Cannot reach {selector} from {app.focused}")

    async def activate(selector):
        print("activate", selector, file=sys.__stderr__, flush=True)
        if daily:
            await focus(selector)
            await pilot.press("enter")
        else:
            widget = await find(selector)
            widget.scroll_visible(animate=False)
            await pilot.pause()
            assert await pilot.click(selector, offset=(2, 0)), selector

    async with boot_real_app((160, 42), _configure) as (app, pilot):
        await wait_until(pilot, lambda: app._ui_ready, "app")
        db = app.subscriptions_db
        assert not app.watchlist_bundle_service.list_watchlists()
        await pilot.press("ctrl+5")
        await wait_until(
            pilot,
            lambda: app.screen.query("#wc-setup-briefing, #wc-retry-local-snapshot"),
            "initial Watchlists snapshot",
        )
        if app.screen.query("#wc-retry-local-snapshot"):
            await activate("#wc-retry-local-snapshot")
        await activate("#wc-setup-briefing")
        await find("#watchlist-name-input")
        await paste("Morning Brief")
        await pilot.press("enter")
        await activate("#artifacts-input-add")
        await wait_until(
            pilot,
            lambda: getattr(app.focused, "id", None) == "sources-create-name",
            "source name",
        )
        await paste("City desk")
        await pilot.press("tab")
        await paste(FEED)
        await activate("#sources-create-submit")
        await activate("#artifacts-input-check")
        await wait_until(
            pilot,
            lambda: (
                app.screen.query("#artifacts-input-preview")
                and "City update 1"
                in str(app.screen.query_one("#artifacts-input-preview").content)
            ),
            "feed preview",
        )
        assert len(fetched) == 1 and not calls
        wid = app.watchlist_bundle_service.list_watchlists()[0]["id"]
        sources = app.watchlist_bundle_service.list_sources(wid)
        assert len(sources) == 1
        await activate("#artifacts-generate-button")
        await find("#briefing-open-latest")
        assert len(calls) == 1 and not db.list_briefing_schedules()
        await activate("#briefing-open-latest")
        await find("#artifacts-citations-table")
        await focus("#artifacts-reader")
        text = _capture(app, output / f"{mode}-first.txt")
        assert "first edition" in text
        await pilot.press("tab")
        assert app.focused.id == "artifacts-citations-table"
        assert "City update 1" in _frame_text(app)
        await activate("#artifacts-edit-schedule")
        kind = await focus("#briefing-schedule-kind")
        assert kind.value == "off"
        if daily:
            await pilot.press("enter", "down", "enter")
        else:
            # The SelectCurrent child receives the click, so witness the opened menu.
            await pilot.click("#briefing-schedule-kind", offset=(2, 0))
            assert kind.expanded
            overlay = await find("#briefing-schedule-kind SelectOverlay")
            y = overlay.content_region.y - overlay.region.y + 2
            await pilot.click(overlay, offset=(3, y))
            assert kind.value == "interval"
        if daily:
            zone = await focus("#briefing-schedule-zone")
            if zone.value != ZONE:
                await pilot.press("enter", *"los_angeles", "enter")
            assert zone.value == ZONE
        else:
            assert (await find("#briefing-schedule-interval")).value == 86400
        await focus("#briefing-schedule-save")
        assert not db.list_briefing_schedules()
        preview = _capture(app, output / f"{mode}-preview.txt")
        assert ("08:00" if daily else "Every 24 hours") in preview
        await activate("#briefing-schedule-save")
        await find("#artifacts-input-off")
        row = db.get_briefing_schedule(wid)
        if daily:
            assert (row["briefing_local_time"], row["briefing_timezone"]) == (
                "08:00",
                ZONE,
            )
            local = datetime.fromisoformat(row["briefing_activated_at"]).astimezone(
                ZoneInfo(ZONE)
            )
            due = local.replace(hour=8, minute=0, second=0, microsecond=0)
            if due <= local:
                due += timedelta(days=1)
            due = due.astimezone(UTC)
        else:
            assert row["briefing_cadence_seconds"] == 86400
            due = datetime.fromisoformat(row["last_attempt_at"])
            if due.tzinfo is None:
                due = due.replace(tzinfo=UTC)
            due += timedelta(days=1)
        await focus("#artifacts-input-off")
        receipt = _capture(app, output / f"{mode}-saved.txt")
        assert "Morning Brief" in receipt
        assert (ZONE if daily else "Every 24 hours") in receipt
        shown_due = due.astimezone(ZoneInfo(ZONE) if daily else None).strftime(
            "%Y-%m-%d %H:%M"
        )
        assert shown_due in preview and shown_due in receipt
        assert len(calls) == 1

    print("restarting", flush=True)
    async with boot_real_app((235, 52)) as (app, pilot):
        await wait_until(
            pilot, lambda: app._ui_ready and app.scheduler_loop.running, "restart"
        )
        db = app.subscriptions_db
        assert db.get_briefing_schedule(wid) == row
        coordinator = app.watchlists_operation_coordinator
        await coordinator.accept_checks(sources)
        await coordinator.wait_idle(timeout=15)
        assert len(fetched) == 2
        scheduler = app.scheduler_loop
        assert scheduler.queue.briefing_projection.list_jobs()[0].next_run_at == due
        now = due + timedelta(minutes=3)
        scheduler.clock = lambda: now
        app._briefing_job_handler._clock = lambda: now

        async def reload_jobs():
            assert await scheduler.wait_for_reload(
                scheduler.request_reload(), timeout=15
            )
            await wait_until(
                pilot,
                lambda: (
                    scheduler._last_success_at == now
                    and not app._briefing_job_handler._pending_generations
                ),
                "completed scheduler tick",
            )

        await reload_jobs()
        await wait_until(
            pilot,
            lambda: (
                len(db.list_briefings(wid)) == 2
                and db.list_briefings(wid)[0]["status"] == "complete"
            ),
            "scheduled text",
        )
        now += timedelta(seconds=1)
        await reload_jobs()
        rows = db.list_briefings(wid)
        assert [row["status"] for row in rows] == ["complete", "complete"]
        assert [row["covers_through_item_id"] for row in rows] == [2, 1]
        for briefing in rows:
            assert db.get_briefing_provenance_for_agent(briefing["id"])["cited"]
        assert calls == [("llama_cpp", "guide-model")] * 2
        await pilot.press("ctrl+7")
        manage = await find("#scheduling-manage-briefings")
        await wait_until(pilot, lambda: not manage.disabled, "summary")
        await activate("#scheduling-manage-briefings")
        await find("#artifacts-citations-table")
        await focus("#artifacts-reader")
        text = _capture(app, output / f"{mode}-return.txt")
        assert "second edition" in text
        await pilot.press("tab")
        assert app.focused.id == "artifacts-citations-table"
        assert "City update 2" in _frame_text(app)
        assert app.screen.tree_scope.watchlist_id == wid
        await pilot.resize_terminal(100, 30)
        await activate("#artifacts-input-off")
        await focus("#briefing-schedule-save")
        assert "Turn off briefing" in _capture(app, output / f"{mode}-stop.txt")
        await activate("#briefing-schedule-save")
        await wait_until(pilot, lambda: not db.list_briefing_schedules(), "off")
        await wait_until(
            pilot,
            lambda: app.screen.query("#artifacts-edit-schedule"),
            "back in Briefings",
        )
        now += timedelta(days=2)
        await reload_jobs()
        assert not scheduler.queue.briefing_projection.list_jobs()
        assert len(calls) == 2 and len(db.list_briefings(wid)) == 2
        assert app.watchlist_bundle_service.list_sources(wid) == sources
        assert db.get_subscription(sources[0])["is_active"]


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in {"daily", "interval"}:
        raise SystemExit("Expected daily or interval and a capture directory")
    with tempfile.TemporaryDirectory() as temp:
        isolate_profile(Path(temp).resolve())
        with Path(os.environ["TLDW_CONFIG_PATH"]).open("a") as config:
            config.write("\n[scheduling]\nwatchlist_checks_enabled = false\n")
        asyncio.run(_journey(sys.argv[1], Path(sys.argv[2])))
