#!/usr/bin/env python3
"""ADR-385 Rule 9 wall-clock Logs latency baseline: Textual vs Host Bridge RPC.

Measures identical Logs destination actions on a 500-record dataset on the current
machine with matched in-memory persistence (`persist=False`) and exact rendered-row
parity assertions across both arms:
1. Textual baseline: real ``LogsWindow`` inside a headless ``App.run_test()`` pilot,
   seeded via ``LogsWindow.load_from_app()`` (matching ``LogsScreen.on_mount()``)
   and driving ``#logs-filter-text`` ``Input.value`` for filter actions.
2. Host Bridge RPC arm: real ``LogsShellHostBridge`` over authenticated loopback
   TCP v3 (``CanvasControlBroker`` <-> ``CanvasControlClient``) serving the exact
   same ``LogsViewService`` snapshot and commands (ratatui ``TestBackend`` frame
   render time in ``shell-rs`` is < 1 ms per frame and measured separately by
   ``cargo test``).

Usage:
    python scripts/terminal_qualification/measure_logs_rule9_baseline.py [--runs 5] [--json]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _build_dataset(count: int = 500) -> list[tuple[str, str, str]]:
    levels = ("DEBUG", "INFO", "INFO", "WARNING", "ERROR")
    records: list[tuple[str, str, str]] = []
    for idx in range(count):
        lvl = levels[idx % len(levels)]
        logger_name = "tldw.app.tts" if idx % 7 == 0 else "tldw.app.console"
        msg = f"2026-12-28 16:00:{idx % 60:02d} - {logger_name} - {lvl} - event-{idx:04d} needle={idx % 13}"
        records.append((lvl, logger_name, msg))
    return records


async def _measure_textual_once(
    records: list[tuple[str, str, str]],
) -> tuple[dict[str, float], dict[str, int]]:
    from textual.app import App, ComposeResult
    from textual.widgets import Input

    from tldw_chatbook.UI.Logs_Window import LogsWindow
    from tldw_chatbook.Utils.logs_service import LogsViewService

    service = LogsViewService(
        read_buffer_snapshot=lambda: (len(records), tuple(records)),
        read_all_lines=lambda: tuple(msg for _l, _n, msg in records),
        read_setting=lambda _s, _k, default=None: default,
        save_settings=lambda _u: None,
    )

    class _BaselineApp(App[None]):
        def compose(self) -> ComposeResult:
            yield LogsWindow(id="logs-window", logs_service=service)

    timings_ms: dict[str, float] = {}
    counts: dict[str, int] = {}
    app = _BaselineApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        win = app.query_one(LogsWindow)
        filter_input = win.query_one("#logs-filter-text", Input)

        # Match LogsScreen.on_mount(): seed all 500 records into LogsWindow.
        t0 = time.perf_counter()
        win.load_from_app()
        await pilot.pause()
        timings_ms["initial_render"] = (time.perf_counter() - t0) * 1000.0
        counts["initial_render"] = win._service.rendered_count
        assert counts["initial_render"] > 0, "LogsWindow must render seeded records"

        t1 = time.perf_counter()
        win.action_level("error")
        await pilot.pause()
        timings_ms["level_errors"] = (time.perf_counter() - t1) * 1000.0
        counts["level_errors"] = win._service.rendered_count
        assert counts["level_errors"] > 0

        t2 = time.perf_counter()
        win.action_level("all")
        await pilot.pause()
        timings_ms["level_all"] = (time.perf_counter() - t2) * 1000.0
        counts["level_all"] = win._service.rendered_count
        assert counts["level_all"] == counts["initial_render"]

        t3 = time.perf_counter()
        filter_input.value = "needle=7"
        win._service.set_filter_text("needle=7")
        win._render_view()
        await pilot.pause()
        timings_ms["filter_apply"] = (time.perf_counter() - t3) * 1000.0
        counts["filter_apply"] = win._service.rendered_count
        assert 0 < counts["filter_apply"] < counts["level_all"]

        t4 = time.perf_counter()
        filter_input.value = ""
        win._service.set_filter_text("")
        win._render_view()
        await pilot.pause()
        timings_ms["filter_clear"] = (time.perf_counter() - t4) * 1000.0
        counts["filter_clear"] = win._service.rendered_count
        assert counts["filter_clear"] == counts["level_all"]

        t5 = time.perf_counter()
        win.action_toggle_pause()
        await pilot.pause()
        timings_ms["pause_toggle"] = (time.perf_counter() - t5) * 1000.0
        counts["pause_toggle"] = 1 if win._service.paused else 0
        assert counts["pause_toggle"] == 1

        t6 = time.perf_counter()
        copy_payload = win._service.build_copy_visible(filter_text=filter_input.value)
        win.action_copy_visible()
        await pilot.pause()
        timings_ms["copy_visible"] = (time.perf_counter() - t6) * 1000.0
        assert copy_payload.ok is True
        counts["copy_visible"] = len(copy_payload.text)

    return timings_ms, counts


async def _measure_protocol_bridge_once(
    records: list[tuple[str, str, str]],
) -> tuple[dict[str, float], dict[str, int]]:
    from tldw_chatbook.Canvas.control_protocol import CanvasControlBroker
    from tldw_chatbook.Logs.shell_host_bridge import LogsShellHostBridge
    from tldw_chatbook.Utils.logs_service import LogsViewService

    snapshot_id = "a" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    launch = broker.issue_child("rule9-logs-host")

    service = LogsViewService(
        read_buffer_snapshot=lambda: (len(records), tuple(records)),
        read_all_lines=lambda: tuple(msg for _l, _n, msg in records),
        read_setting=lambda _s, _k, default=None: default,
        save_settings=lambda _u: None,
    )
    bridge = LogsShellHostBridge.from_environment(
        dict(launch.environment),
        logs_service=service,
        runtime_snapshot_id=snapshot_id,
    )
    assert bridge is not None

    timings_ms: dict[str, float] = {}
    counts: dict[str, int] = {}
    try:
        await bridge.start()

        # Mirror Textual arm: time initial seeded snapshot over authenticated loopback.
        t0 = time.perf_counter()
        snap = await broker.request(
            "rule9-logs-host", "logs.snapshot.request", {"reseed": True}, timeout=5.0
        )
        assert snap.message_type == "logs.snapshot.response"
        timings_ms["initial_render"] = (time.perf_counter() - t0) * 1000.0
        counts["initial_render"] = int(snap.payload["rendered_count"])

        t1 = time.perf_counter()
        r1 = await broker.request(
            "rule9-logs-host",
            "logs.command.request",
            {"action": "set_level", "level_chip": "error", "persist": False},
            timeout=5.0,
        )
        assert r1.message_type == "logs.command.response"
        timings_ms["level_errors"] = (time.perf_counter() - t1) * 1000.0
        counts["level_errors"] = int(r1.payload["snapshot"]["rendered_count"])

        t2 = time.perf_counter()
        r2 = await broker.request(
            "rule9-logs-host",
            "logs.command.request",
            {"action": "set_level", "level_chip": "all", "persist": False},
            timeout=5.0,
        )
        assert r2.message_type == "logs.command.response"
        timings_ms["level_all"] = (time.perf_counter() - t2) * 1000.0
        counts["level_all"] = int(r2.payload["snapshot"]["rendered_count"])

        t3 = time.perf_counter()
        r3 = await broker.request(
            "rule9-logs-host",
            "logs.command.request",
            {"action": "set_filter", "filter_text": "needle=7", "persist": False},
            timeout=5.0,
        )
        assert r3.message_type == "logs.command.response"
        timings_ms["filter_apply"] = (time.perf_counter() - t3) * 1000.0
        counts["filter_apply"] = int(r3.payload["snapshot"]["rendered_count"])

        t4 = time.perf_counter()
        r4 = await broker.request(
            "rule9-logs-host",
            "logs.command.request",
            {"action": "set_filter", "filter_text": "", "persist": False},
            timeout=5.0,
        )
        assert r4.message_type == "logs.command.response"
        timings_ms["filter_clear"] = (time.perf_counter() - t4) * 1000.0
        counts["filter_clear"] = int(r4.payload["snapshot"]["rendered_count"])

        t5 = time.perf_counter()
        r5 = await broker.request(
            "rule9-logs-host",
            "logs.command.request",
            {"action": "toggle_pause"},
            timeout=5.0,
        )
        assert r5.message_type == "logs.command.response"
        timings_ms["pause_toggle"] = (time.perf_counter() - t5) * 1000.0
        counts["pause_toggle"] = 1 if r5.payload["snapshot"]["paused"] else 0

        t6 = time.perf_counter()
        r6 = await broker.request(
            "rule9-logs-host",
            "logs.command.request",
            {"action": "copy_visible"},
            timeout=5.0,
        )
        assert r6.message_type == "logs.command.response"
        assert r6.payload["copy"]["ok"] is True
        timings_ms["copy_visible"] = (time.perf_counter() - t6) * 1000.0
        counts["copy_visible"] = len(r6.payload["copy"]["text"])
    finally:
        await bridge.close()
        await broker.aclose()

    return timings_ms, counts


async def run_baseline(*, runs: int = 5, record_count: int = 500) -> dict[str, Any]:
    records = _build_dataset(record_count)
    textual_samples: dict[str, list[float]] = {}
    bridge_samples: dict[str, list[float]] = {}
    verified_counts: dict[str, int] = {}

    for _ in range(runs):
        t_res, t_counts = await _measure_textual_once(records)
        b_res, b_counts = await _measure_protocol_bridge_once(records)
        assert t_counts == b_counts, (
            f"Rule 9 parity mismatch between Textual ({t_counts}) and Host Bridge ({b_counts})"
        )
        verified_counts = t_counts
        for key, val in t_res.items():
            textual_samples.setdefault(key, []).append(val)
        for key, val in b_res.items():
            bridge_samples.setdefault(key, []).append(val)

    actions: dict[str, dict[str, float | int | bool]] = {}
    for key in textual_samples:
        t_med = round(statistics.median(textual_samples[key]), 3)
        b_med = round(statistics.median(bridge_samples[key]), 3)
        actions[key] = {
            "textual_median_ms": t_med,
            "host_bridge_rpc_median_ms": b_med,
            "speedup_x": round(t_med / max(b_med, 0.001), 2),
            "verified_count": verified_counts[key],
            "not_slower": b_med <= t_med,
        }

    return {
        "machine": platform.platform(),
        "python": platform.python_version(),
        "runs": runs,
        "record_count": record_count,
        "actions": actions,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--records", type=int, default=500)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    report = asyncio.run(
        run_baseline(runs=max(1, args.runs), record_count=max(10, args.records))
    )
    if args.as_json:
        print(json.dumps(report, indent=2))
        return 0

    print(
        f"ADR-385 Rule 9 Logs Baseline ({report['machine']}, Python {report['python']}, "
        f"{report['runs']} runs, {report['record_count']} records; parity verified)"
    )
    print(
        f"{'Action':<16} {'Count':>7} {'Textual (ms)':>14} {'Host Bridge (ms)':>18} {'Speedup':>10} {'Pass':>6}"
    )
    for action, row in report["actions"].items():
        print(
            f"{action:<16} {row['verified_count']:>7} {row['textual_median_ms']:>14.3f} "
            f"{row['host_bridge_rpc_median_ms']:>18.3f} {row['speedup_x']:>9.2f}x "
            f"{'YES' if row['not_slower'] else 'NO':>6}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
