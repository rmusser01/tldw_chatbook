"""The compaction note is said once, and context and cost stay on the strip.

TASK-47881: in the 2026-12-19 walkthrough a chat over its compaction trigger
read "May pause to compact" in the header badge, again in the idle run
segment at the start of the status strip, and a third time as the lead of the
Context segment. With a long local model name the strip overflowed at 211 and
235 columns and the Context/cost segment, last on the line, was off screen.
"""

from dataclasses import replace

import pytest
from textual.containers import HorizontalScroll
from textual.widgets import Static

from Tests.UI.test_console_native_chat_flow import (
    _configure_native_ready_console,
    _sync_console_control_bar_now,
)
from Tests.UI.test_console_workbench_contract import ConsoleHarness
from Tests.UI.test_destination_shells import _build_test_app, _wait_for_selector
from tldw_chatbook.Widgets.Console.console_status_chips import (
    ConsoleStatusChips,
    ConsoleStatusText,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

LONG_MODEL = "Qwen3-Coder-30B-A3B-Instruct-UD-Q4_K_XL"
MAY_PAUSE = "May pause to compact"


@pytest.mark.parametrize("size", [(211, 44), (235, 52)])
async def test_may_pause_is_said_once_and_context_and_cost_fit(size, monkeypatch):
    app = _build_test_app()
    _configure_native_ready_console(app, model=LONG_MODEL)
    host = ConsoleHarness(app)
    async with host.run_test(size=size) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        spend = console._context_spend
        real = spend._active_console_context_control_state

        def over_trigger(*args, **kwargs):
            # An agent chat over its displayed trigger: an inexact forecast.
            return replace(
                real(*args, **kwargs),
                forecast_high_context=True,
                forecast_unavailable_reason="the agent's tools are only estimated.",
            )

        monkeypatch.setattr(
            spend, "_active_console_context_control_state", over_trigger
        )
        status = console.query_one("#workbench-header-status", Static)
        for _ in range(20):  # The header reads the state the summary sync set.
            await _sync_console_control_bar_now(console)
            await console._sync_native_console_chat_ui()
            await pilot.pause()
            if str(status.content) == MAY_PAUSE:
                break

        badge = str(status.content)
        strip = console.query_one("#console-status-chips", ConsoleStatusChips)
        line = console.query_one("#console-status-text", ConsoleStatusText)
        plain = str(line.render())
        assert badge == MAY_PAUSE
        assert MAY_PAUSE not in plain, plain
        cost = strip.segment_text("cost")
        assert cost.startswith("Context "), cost
        assert MAY_PAUSE in spend._build_console_cost_state().tooltip
        scroller = console.query_one("#console-status-chip-scroll", HorizontalScroll)
        assert scroller.scroll_x == 0
        end = next(e for name, _s, e in line.segment_spans if name == "cost")
        assert end <= scroller.region.width, (end, scroller.region.width, plain)
