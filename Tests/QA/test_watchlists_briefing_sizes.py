"""Measure forward Tab journeys in isolated production shells at five sizes.

Run with python -m Tests.QA.test_watchlists_briefing_sizes 80x24 <output-dir>.
Each launch captures the same focused action before and after a live resize.
Use provider instead of a size to exercise repair across all five widths.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from Tests.QA.test_watchlists_first_briefing_journey import (
    FEED,
    _configure,
    _frame_text,
    boot_real_app,
    isolate_profile,
    wait_until,
)

SIZES = ["80x24", "100x30", "120x36", "160x42", "235x52"]


@pytest.mark.integration
@pytest.mark.timeout(440)
@pytest.mark.parametrize("case", [*SIZES, "provider"])
def test_briefing_keyboard_and_resize(case, tmp_path):
    """Keep profile, network and model isolation inside one disposable child."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "Tests.QA.test_watchlists_briefing_sizes",
            case,
            str(tmp_path),
        ],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=420,
        check=False,
    )
    assert result.returncode == 0, result.stdout[-1000:] + result.stderr[-8000:]
    assert (tmp_path / f"{case}.txt").is_file()


def _dimensions(size):
    return tuple(map(int, size.split("x")))


async def _walk(case, output):
    import httpx
    from textual.events import Paste
    from tldw_chatbook.Subscriptions import briefing_service, monitoring_engine

    requests = []
    calls = []

    async def feed(url, **kwargs):
        requests.append(url)
        assert requests == [FEED]
        return httpx.Response(
            200,
            request=httpx.Request("GET", url),
            headers={"content-type": "application/rss+xml"},
            text="""<rss version="2.0"><channel><title>City desk</title>
            <link>https://example.org/</link><description>News</description>
            <item><guid>report-1</guid><title>City update</title>
            <link>https://example.org/report</link>
            <description>Library hours extended.</description>
            </item></channel></rss>""",
        )

    async def provider(_chat, *, endpoint, model, user, **kwargs):
        calls.append((endpoint, model))
        assert "City update" in user
        return "Library hours extended [item 1]"

    monitoring_engine.guarded_fetch_httpx_async = feed
    briefing_service._invoke_chat = provider
    repair = case == "provider"
    size = SIZES[0] if repair else case
    resized = SIZES[SIZES.index(size) - 1]
    frames = []
    trace = []

    def focus():
        return getattr(app.focused, "id", None)

    async def reach(target, limit=8):
        await wait_until(pilot, lambda: app.screen.query("#" + target), target)
        steps = [focus() or type(app.focused).__name__]
        while focus() != target and len(steps) <= limit:
            await pilot.press("tab")
            steps.append(focus() or type(app.focused).__name__)
        trace.append(
            f"{len(steps) - 1:2} Tabs to {target} · " + " → ".join(map(str, steps))
        )
        print(trace[-1], file=sys.__stderr__, flush=True)
        assert app.focused is app.screen.query_one("#" + target), (
            _frame_text(app),
            steps,  # Last, because a failure report keeps only the end.
        )

    async def capture(stage, label, *expected):
        target = focus()
        resize = stage in {
            "Entry",
            "Address error",
            "Feed submit",
            "Review",
            "Written",
            "Activate",
            "Active",
            "Stop",
        }
        route = (size, resized, size) if resize else (size,)
        if repair:
            route = (
                [*SIZES, size]
                if stage in {"Missing key", "Settings key", "Repaired"}
                else (size,)
            )
        for index, dimensions in enumerate(route):
            if tuple(app.size) != _dimensions(dimensions):
                await pilot.resize_terminal(*_dimensions(dimensions))
            await pilot.wait_for_scheduled_animations()
            text = _frame_text(app)
            assert target and focus() == target, text
            assert app.focused in app.screen._compositor.visible_widgets, text
            assert not app.focused.disabled, text
            region = app.focused.region
            assert tuple(app.size) == _dimensions(dimensions), text
            strips = app.screen._compositor.render_strips()
            crop = "\n".join(
                strip.crop(region.x, region.right).text
                for strip in strips[region.y : region.bottom]
            )
            if label:
                assert label in crop, (stage, region, label, crop, text)
            assert all(word in text for word in expected), (stage, expected, text)
            if (
                index and dimensions == size
            ):  # Recheck on return without duplicating the original frame.
                continue
            frames.append(
                f"{stage} · {dimensions} · focus #{target} {app.focused.region}\n"
                + "\n".join(row.rstrip() for row in text.splitlines())
            )

    async def paste(value):
        field = app.focused
        field.post_message(Paste(value))
        await wait_until(pilot, lambda: field.value == value, field.id)

    def publish():
        output.mkdir(exist_ok=True, parents=True)
        (output / f"{case}.txt").write_text(
            "\n".join(trace) + "\n\n" + "\n\n".join(frames) + "\n", encoding="utf-8"
        )

    async def repair_provider():
        await reach("artifacts-provider-settings", 1)
        assert app.screen.query_one("#artifacts-generate-button").disabled
        await capture("Missing key", "Open Settings", "anthropic", "API key", "Ctrl+5")
        await pilot.press("enter")
        await reach("settings-provider-api-key", 0)
        await capture("Settings key", "Paste API key")
        assert app.focused.password
        synthetic = "qa-anthropic-key-for-offline-use"
        await paste(synthetic)
        await pilot.press("escape", "s")
        await wait_until(
            pilot, lambda: "saved in config" in _frame_text(app), "provider saved"
        )
        trace.append(
            "Paste synthetic credential · Escape · s · saved in config · Ctrl+5"
        )
        await pilot.press("ctrl+5")
        await wait_until(
            pilot,
            lambda: (
                app.screen.query("#artifacts-generate-button")
                and not app.screen.query_one("#artifacts-generate-button").disabled
            ),
            "ready after repair",
        )
        await reach("artifacts-generate-button", 1)
        await capture(
            "Repaired",
            "Generate once",
            "anthropic",
            "briefing-model",
            "Configured",
            "quota",
        )
        assert app.screen.tree_scope.watchlist_id == wid
        assert not calls and requests == [FEED]
        assert not db.list_briefings(wid) and not db.list_briefing_schedules()
        assert all(synthetic not in frame for frame in frames)

    async with boot_real_app(_dimensions(size), _configure) as (app, pilot):
        await wait_until(pilot, lambda: app._ui_ready, "shell")
        db = app.subscriptions_db
        service = app.watchlist_bundle_service
        assert not service.list_watchlists()
        await pilot.press("ctrl+5")
        await wait_until(
            pilot,
            lambda: app.screen.query("#wc-setup-briefing, #wc-retry-local-snapshot"),
            "first Watchlists load",
        )
        if app.screen.query("#wc-retry-local-snapshot"):
            await pilot.click("#wc-retry-local-snapshot")
        await reach("wc-setup-briefing", 1)
        await capture("Entry", "Set up a daily briefing")
        await pilot.press("f1")
        await wait_until(
            pilot, lambda: app.screen.query("#workbench-help-body"), "help"
        )
        await capture("F1", None, "Watchlists", "First briefing")
        await pilot.press("escape")
        await reach("wc-setup-briefing")
        await pilot.press("enter")
        await reach("watchlist-name-input", 0)
        await paste("Morning Brief")
        await pilot.press("enter")
        await reach("artifacts-input-add", 1)
        await capture("Name saved", "Add feed")
        await pilot.press("enter")
        await reach("sources-create-name", 0)
        await paste("City desk")
        await capture("Feed name", "City desk")
        await reach("sources-create-url", 1)
        await paste("bad")
        await reach("sources-create-submit", 8)
        await pilot.press("enter")
        await reach("sources-create-url", 0)
        await capture("Address error", "bad", "Enter a full URL")
        await pilot.press("end", "backspace", "backspace", "backspace")
        await paste(FEED)
        # At 120 columns the Input scrolls one cell to show its end cursor.
        await capture("Feed URL", "example.org/news.xml")
        assert app.focused.value == FEED
        for field, label in (
            ("type", "RSS"),
            ("active", None),
            ("watchlist", "Morning Brief"),
            ("new-watchlist", "New Watchlist"),
            ("tags", "Optional"),
            ("frequency", "Every"),
            ("check", "Add and check"),
            ("submit", "Create"),
        ):
            await reach("sources-create-" + field, 1)
            await capture("Feed " + field, label, "Active · On")
        await pilot.press("enter")
        await reach("artifacts-input-check", 1)
        await capture("Feed saved", "Check now")
        wid = service.list_watchlists()[0]["id"]
        sources = service.list_sources(wid)
        assert len(sources) == 1 and not requests
        if repair:
            # Represent a saved preset whose provider has no credential in this profile.
            preset = db.insert_briefing_preset(
                "Analyst",
                roster_json="[]",
                provider="anthropic",
                model="briefing-model",
            )
            db.set_watchlist_briefing_settings(wid, default_preset_id=preset)
        await pilot.press("enter")
        await wait_until(
            pilot,
            lambda: (
                app.screen.query("#artifacts-input-preview")
                and "City update"
                in str(app.screen.query_one("#artifacts-input-preview").content)
            ),
            "headline",
        )
        assert requests == [FEED] and not calls
        if repair:
            await repair_provider()
            publish()
            return
        await reach("artifacts-generate-button", 1)
        await capture(
            "Review",
            "Generate once",
            "guide-model",
            "quota",
            "Choose a schedule",
            "City update",
        )
        await pilot.press("enter")
        await reach("briefing-open-latest", 1)
        await capture(
            "Written", "Open latest", "Saved Morning Brief", "1 story covered"
        )
        await pilot.press("enter")
        await reach("artifacts-reader", 0)
        await capture("Reader", "Library hours extended")
        await reach("artifacts-citations-table", 1)
        await capture("Citations", "City update")
        if size == "80x24":
            await reach("artifacts-edit-schedule", 80)
        else:
            trace.append("t from citations")
            await pilot.press("t")
            await reach("artifacts-edit-schedule", 0)
        await capture("Schedule", "Schedule briefing")
        await pilot.press("enter")
        await reach("briefing-schedule-kind")
        await pilot.press("enter", "down", "enter")
        await reach("briefing-schedule-back")
        await capture("Discard draft", "Back")
        await pilot.press("enter")
        assert not db.list_briefing_schedules()
        await reach("artifacts-edit-schedule")
        await pilot.press("enter")
        await reach("briefing-schedule-kind")
        await pilot.press("enter", "down", "enter")
        await reach("briefing-schedule-save")
        await capture("Activate", "Schedule anyway", "08:00", "quota", "open", "No new")
        assert not db.list_briefing_schedules()
        await pilot.press("enter")
        await reach("artifacts-input-off")
        await capture("Active", "Turn off briefing", "08:00")
        assert db.get_briefing_schedule(wid)["briefing_local_time"] == "08:00"
        await pilot.press("enter")
        await reach("briefing-schedule-save")
        await capture("Stop", "Turn off briefing", "On request only")
        await pilot.press("enter")
        await wait_until(pilot, lambda: not db.list_briefing_schedules(), "off")
        await reach("artifacts-edit-schedule")
        await capture("Stopped", "Schedule briefing")
        assert service.list_sources(wid) == sources
        assert db.get_subscription(sources[0])["is_active"]
        assert requests == [FEED] and calls == [("llama_cpp", "guide-model")]
        assert [row["status"] for row in db.list_briefings(wid)] == ["complete"]

    publish()


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in [*SIZES, "provider"]:
        raise SystemExit("Expected a terminal size or provider and a capture directory")
    with tempfile.TemporaryDirectory() as temp:
        isolate_profile(Path(temp).resolve())
        with Path(os.environ["TLDW_CONFIG_PATH"]).open("a") as config:
            config.write("\n[scheduling]\nwatchlist_checks_enabled = false\n")
        asyncio.run(_walk(sys.argv[1], Path(sys.argv[2])))
