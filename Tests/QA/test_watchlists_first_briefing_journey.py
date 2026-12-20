"""Isolated first-briefing qualification. Run as a module to retain plain-text frames."""

from __future__ import annotations

import asyncio
import io
import json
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


CASES = [
    f"{clock}-{first}-{method}"
    for clock in ("daily", "interval")
    for first in ("manual", "schedule")
    for method in ("keys", "click")
]

MULTI_LIST = "daily-manual-multiple-click"


@pytest.mark.integration
@pytest.mark.timeout(460)
@pytest.mark.parametrize("mode", [*CASES, MULTI_LIST, "poll"])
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
    if mode == "poll":
        assert "City update 2" in (tmp_path / "poll.txt").read_text()
    else:
        assert "second edition" in (tmp_path / f"{mode}-return.txt").read_text()
        assert (tmp_path / f"{mode}-proof.json").is_file()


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
    from textual.events import MouseScrollDown, MouseScrollUp, Paste
    from Tests.UI.schedules_test_helpers import painted_glyphs_at
    from tldw_chatbook.Subscriptions import briefing_service, monitoring_engine

    from tldw_chatbook.Scheduling.services.briefing_projection import (
        next_briefing_eligibility,
    )

    daily = mode.startswith("daily")
    schedule_first = "-schedule-" in mode
    pointer = mode.endswith("-click") or mode == "interval"
    steps = []
    notices = []

    def observe_completion():
        # Observe the real dispatch without replacing the notification path.
        dispatch_service = app._briefing_job_handler.dispatch_service
        dispatch = dispatch_service.dispatch

        def record(**kwargs):
            result = dispatch(**kwargs)
            if kwargs.get("category") == "briefing":
                notices.append(
                    {k: kwargs[k] for k in ("title", "message", "source_entity_id")}
                )
            return result

        dispatch_service.dispatch = record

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

    async def paste(field_id, value):
        if pointer:
            await click("#" + field_id)
        await wait_until(
            pilot, lambda: getattr(app.focused, "id", None) == field_id, field_id
        )
        field = app.focused
        field.post_message(Paste(value))
        await wait_until(pilot, lambda: field.value == value, f"paste in {field_id}")
        assert field.value == value

    async def focus(selector):
        target = await find(selector)
        for count in range(80):
            if app.focused is target:
                await pilot.wait_for_scheduled_animations()
                steps.append({"target": selector, "tabs": count})
                return target
            await pilot.press("tab")
            target = await find(selector)
        raise AssertionError(f"Cannot reach {selector} from {app.focused}")

    async def click(selector):
        # Use actual mouse events, including wheel input if a control is clipped.
        await pilot.wait_for_scheduled_animations()
        for _ in range(24):
            target = await find(selector)
            x, y = target.content_region.offset
            x += 2
            if 0 <= y < app.size.height and 0 <= x < app.size.width:
                hit, _ = app.screen.get_widget_at(x, y)
                if hit is target or target in hit.ancestors:
                    steps.append({"target": selector, "click": [x, y]})
                    await pilot.click(offset=(x, y))
                    return
            pane = await find("#watchlists-artifacts-pane")
            middle = pane.content_region.y + pane.content_region.height // 2
            wheel = MouseScrollUp if y < middle else MouseScrollDown
            await pilot._post_mouse_events(
                [wheel], offset=(pane.content_region.x + 2, middle)
            )
            await pilot.wait_for_scheduled_animations()
        raise AssertionError(f"Cannot click {selector}\n{_frame_text(app)}")

    async def activate(selector):
        print("activate", selector, file=sys.__stderr__, flush=True)
        if pointer:
            await click(selector)
        else:
            await focus(selector)
            await pilot.press("enter")

    async def tick(instant):
        scheduler = app.scheduler_loop
        scheduler.clock = lambda: instant
        app._briefing_job_handler._clock = scheduler.clock
        assert await scheduler.wait_for_reload(scheduler.request_reload(), timeout=15)
        await wait_until(
            pilot,
            lambda: (
                scheduler._last_success_at == instant
                and not app._briefing_job_handler._pending_generations
            ),
            "completed scheduler tick",
        )

    async def read_edition(number):
        await find("#artifacts-citations-table")
        if not pointer:
            await focus("#artifacts-reader")
        else:
            await click("#artifacts-reader")
        await pilot.pause()
        stage = "first" if number == 1 else "return"
        text = _capture(app, output / f"{mode}-{stage}.txt")
        assert ("first edition" if number == 1 else "second edition") in text, text
        if not pointer:
            await pilot.press("tab")
            assert app.focused.id == "artifacts-citations-table"
        assert f"City update {number}" in _frame_text(app)
        assert app.screen.tree_scope.watchlist_id == wid

    async with boot_real_app((160, 42), _configure) as (app, pilot):
        await wait_until(pilot, lambda: app._ui_ready, "app")
        db = app.subscriptions_db
        observe_completion()
        bundle = app.watchlist_bundle_service
        assert not bundle.list_watchlists()
        if mode == MULTI_LIST:
            other = bundle.create("Archive")["id"]
            wid = bundle.create("Morning Brief")["id"]
            assert [w["id"] for w in bundle.list_watchlists()] == [other, wid]
            untouched = db.get_briefing_schedule(other)
        await pilot.press("ctrl+5")
        if mode == MULTI_LIST:
            await pilot.press("6")
            await activate("#artifacts-start-setup")
            await find(f"#briefing-list-{other}")
            await activate(f"#briefing-list-{wid}")
        else:
            await wait_until(
                pilot,
                lambda: app.screen.query(
                    "#wc-setup-briefing, #wc-retry-local-snapshot"
                ),
                "initial Watchlists snapshot",
            )
            if app.screen.query("#wc-retry-local-snapshot"):
                await activate("#wc-retry-local-snapshot")
            await activate("#wc-setup-briefing")
            await find("#watchlist-name-input")
            await paste("watchlist-name-input", "Morning Brief")
            if pointer:
                await click("#watchlist-name-submit")
            else:
                await pilot.press("enter")
        await activate("#artifacts-input-add")
        if mode != MULTI_LIST:
            (created,) = bundle.list_watchlists()
            wid = created["id"]
        await paste("sources-create-name", "City desk")
        if not pointer:
            await pilot.press("tab")
        await paste("sources-create-url", FEED)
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
        assert app.screen.tree_scope.watchlist_id == wid
        sources = app.watchlist_bundle_service.list_sources(wid)
        assert len(sources) == 1
        if mode == "poll":
            # Let the production watchlist handler, not the manual coordinator,
            # fetch the next issue when the feed's own check becomes due.
            (feed_job,) = app.scheduler_loop.queue.watchlist_projection.list_jobs()
            assert feed_job.id == f"watchlist:{sources[0]}"
            await tick(feed_job.next_run_at)
            assert len(fetched) == 2 and not calls and not db.list_briefings(wid)
            await activate("#artifacts-refresh-button")
            await wait_until(
                pilot, lambda: "City update 2" in _frame_text(app), "automatic check"
            )
            _capture(app, output / "poll.txt")
            return

        if not schedule_first:
            await activate("#artifacts-generate-button")
            await find("#briefing-open-latest")
            assert len(calls) == 1 and not db.list_briefing_schedules()
            await wait_until(
                pilot, lambda: app.screen.query(f"#wl-tree-latest-{wid}"), "rail latest"
            )
            await activate("#briefing-open-latest")
            await read_edition(1)
        await activate("#artifacts-edit-schedule")
        await find("#briefing-schedule-save")
        kind = (
            await find("#briefing-schedule-kind")
            if pointer
            else await focus("#briefing-schedule-kind")
        )
        assert kind.value == "off"
        if not pointer:
            await pilot.press(
                "enter", *(["down"] if daily else ["down", "down"]), "enter"
            )
        else:
            await pilot.click("#briefing-schedule-kind", offset=(2, 0))
            assert kind.expanded
            overlay = await find("#briefing-schedule-kind SelectOverlay")
            y = overlay.content_region.y - overlay.region.y + (1 if daily else 2)
            await pilot.click(overlay, offset=(3, y))
        assert kind.value == ("daily_local" if daily else "interval")
        if daily:
            zone = (
                await find("#briefing-schedule-zone")
                if pointer
                else await focus("#briefing-schedule-zone")
            )
            if zone.value != ZONE:
                if pointer:
                    await pilot.click(zone, offset=(2, 0))
                else:
                    await pilot.press("enter")
                await pilot.press(*"los_angeles", "enter")
            assert zone.value == ZONE
        else:
            assert (await find("#briefing-schedule-interval")).value == 86400
        if not pointer:
            await focus("#briefing-schedule-save")
        await pilot.pause()
        assert not db.list_briefing_schedules()
        assert len(calls) == len(db.list_briefings(wid)) == int(not schedule_first)
        preview = _capture(app, output / f"{mode}-preview.txt")
        if daily:
            from scripts.capture_user_guide import write_guide_svg

            write_guide_svg(output / "briefing-preview.svg", app.export_screenshot())
        assert ("08:00" if daily else "Every 24 hours") in preview
        assert "guide-model" in preview and "paid API quota" in preview
        if schedule_first and not daily:
            assert "May use quota immediately" in preview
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
            if schedule_first:
                await wait_until(pilot, lambda: notices, "immediate scheduled delivery")
                row = db.get_briefing_schedule(wid)
                assert notices[0]["title"] == "Daily brief ready"
            anchor = max(
                datetime.fromisoformat(row[k])
                for k in ("last_attempt_at", "last_completed_at")
                if row.get(k)
            )
            due = anchor.astimezone(UTC) + timedelta(days=1)
        rail_due = due.astimezone().strftime("%Y-%m-%d %H:%M")
        rail_action = "View schedule" if daily and schedule_first else "Open latest"

        def rail_is_current():
            timing = app.screen.query_one_optional(f"#wl-tree-schedule-{wid}")
            link = app.screen.query_one_optional(f"#wl-tree-latest-{wid}")
            return (
                timing is not None
                and link is not None
                and rail_due in painted_glyphs_at(app, timing)
                and rail_action in painted_glyphs_at(app, link)
            )

        await wait_until(pilot, rail_is_current, "current rail time and reading route")
        if not pointer:
            await focus("#artifacts-input-off")
        await pilot.pause()
        receipt = _capture(app, output / f"{mode}-saved.txt")
        assert (
            "Morning Brief" in receipt
            and (ZONE if daily else "Every 24 hours") in receipt
        ), receipt
        shown_due = due.astimezone(ZoneInfo(ZONE) if daily else None).strftime(
            "%Y-%m-%d %H:%M"
        )
        if daily or not schedule_first:
            assert shown_due in preview, preview
        assert f"Next attempt eligible at: {shown_due}" in receipt, receipt
        assert rail_is_current(), receipt
        assert len(calls) == int(not (schedule_first and daily))

    print("restarting", flush=True)
    async with boot_real_app((235, 52)) as (app, pilot):
        await wait_until(
            pilot, lambda: app._ui_ready and app.scheduler_loop.running, "restart"
        )
        observe_completion()
        db = app.subscriptions_db
        scheduler = app.scheduler_loop
        assert db.get_briefing_schedule(wid) == row
        assert scheduler.queue.briefing_projection.list_jobs()[0].next_run_at == due
        if schedule_first:
            now = due + timedelta(minutes=3)
            await tick(now)
            await tick(now + timedelta(seconds=1))
            # The unanchored interval already wrote at confirmation. Without
            # polling, its next occurrence must be quiet, including on replay.
            assert len(calls) == 1 and len(fetched) == 1
            assert [r["status"] for r in db.list_briefings(wid)] == (
                ["complete"] if daily else ["empty", "complete"]
            )
            if not daily:
                assert notices[-1]["title"] == "No new items"
            await pilot.press("ctrl+5")
            await activate(f"#wl-tree-latest-{wid}")
            await read_edition(1)
            due = next_briefing_eligibility(db.get_briefing_schedule(wid), now=now)
        coordinator = app.watchlists_operation_coordinator
        await coordinator.accept_checks(sources)
        await coordinator.wait_idle(timeout=15)
        assert len(fetched) == 2
        now = due + timedelta(minutes=3)
        await tick(now)
        await wait_until(
            pilot,
            lambda: (
                len(calls) == 2 and not app._briefing_job_handler._pending_generations
            ),
            "second edition",
        )
        await tick(now + timedelta(seconds=1))
        rows = db.list_briefings(wid)
        assert len(rows) == 2 + int(schedule_first and not daily)
        texts = [r for r in rows if r["status"] == "complete"]
        assert [r["covers_through_item_id"] for r in texts] == [2, 1]
        for briefing in texts:
            assert db.get_briefing_provenance_for_agent(briefing["id"])["cited"]
        assert calls == [("llama_cpp", "guide-model")] * 2
        assert len(notices) == 1 + int(schedule_first) + int(
            schedule_first and not daily
        ), notices
        assert notices[-1]["source_entity_id"] == str(texts[0]["id"])
        assert (
            "Open latest" in notices[-1]["message"]
            and "Turn off briefing" in notices[-1]["message"]
        )
        await pilot.press("ctrl+7")
        manage = await find("#scheduling-manage-briefings")
        await wait_until(pilot, lambda: not manage.disabled, "summary")
        await activate("#scheduling-manage-briefings")
        await read_edition(2)
        await pilot.resize_terminal(100, 30)
        await activate("#artifacts-input-off")
        await find("#briefing-schedule-save")
        if not pointer:
            await focus("#briefing-schedule-save")
        await pilot.pause()
        assert "Turn off briefing" in _capture(app, output / f"{mode}-stop.txt")
        await activate("#briefing-schedule-save")
        await wait_until(pilot, lambda: not db.list_briefing_schedules(), "off")
        await wait_until(
            pilot,
            lambda: app.screen.query("#artifacts-edit-schedule"),
            "back in Briefings",
        )
        now += timedelta(days=2)
        await tick(now)
        assert not scheduler.queue.briefing_projection.list_jobs()
        assert len(calls) == 2 and db.list_briefings(wid) == rows
        assert app.watchlist_bundle_service.list_sources(wid) == sources
        assert db.get_subscription(sources[0])["is_active"]
        if mode == MULTI_LIST:
            assert not app.watchlist_bundle_service.list_sources(other)
            assert not db.list_briefings(other)
            assert db.get_briefing_schedule(other) == untouched
        (output / f"{mode}-proof.json").write_text(
            json.dumps(
                {
                    "controls": steps,
                    "calls": calls,
                    "fetches": len(fetched),
                    "notifications": notices,
                    "statuses": [r["status"] for r in rows],
                    "stopped": True,
                    "retained_feed": True,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in {
        *CASES,
        MULTI_LIST,
        "daily",
        "interval",
        "poll",
    }:
        raise SystemExit("Expected CLOCK-FIRST-METHOD or poll and a capture directory")
    with tempfile.TemporaryDirectory() as temp:
        isolate_profile(Path(temp).resolve())
        with Path(os.environ["TLDW_CONFIG_PATH"]).open("a") as config:
            enabled = "true" if sys.argv[1] == "poll" else "false"
            config.write(f"\n[scheduling]\nwatchlist_checks_enabled = {enabled}\n")
        asyncio.run(_journey(sys.argv[1], Path(sys.argv[2])))
