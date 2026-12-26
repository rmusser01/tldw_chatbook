"""Headless cost of repainting an open live thinking block (TASK-47854 bench).

It mounts ``ConsoleTranscript`` under the production stylesheet at 235x52,
opens one live thinking block and grows it by one 43-character delta per
step, timing ``set_messages`` + ``refresh_messages`` + one paint at each size.
Run 2026-12-21 (load 37-51): before the fix the median grew with the text,
36.7 ms at 2.6k characters to 106.4 ms at 181k; after it, 30.7 to 35.8 ms.

Optional: it measures, so it runs only with ``--run-optional``::

    pytest Tests/UI/test_console_thinking_live_tail_bench.py --run-optional -s -p no:xdist

For the "before" numbers, copy this file into a checkout of cea07dab0e (the
base of the change) and run the same command there.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import replace

import pytest

from Tests.UI.test_console_thinking_disclosures import (
    StyledThinkingTranscriptHarness,
    _assistant,
    _disclosure,
    _displayable,
)
from tldw_chatbook.Provider_Contract.thinking_blocks import ThinkingEnvelope
from tldw_chatbook.Widgets.Console.console_transcript import ConsoleTranscript

# bootstrap_profile, not a private-profile child: the child is not passed
# --run-optional (Tests/private_profile.py), so it would always skip.
pytestmark = [pytest.mark.optional, pytest.mark.bootstrap_profile]

CHUNK = "Row 12: ghost at (3, 4); pellet count 991. "
SIZES = (2_000, 30_000, 90_000, 180_000)
STEPS = 15


@pytest.mark.asyncio
async def test_an_open_live_blocks_repaint_does_not_grow_with_its_text():
    app = StyledThinkingTranscriptHarness()
    async with app.run_test(size=(235, 52)) as pilot:
        transcript = app.query_one(ConsoleTranscript)
        base = _assistant(blocks=(_displayable("x"),))
        transcript.set_messages([base], session_id="s")
        await transcript.refresh_messages()
        await pilot.pause()
        activity = _disclosure(transcript, base).activity_message_id
        text, medians = "", []
        for size in SIZES:
            text += CHUNK * max(0, (size - len(text)) // len(CHUNK))
            times = []
            for _ in range(STEPS):
                text += CHUNK
                message = replace(base, thinking=ThinkingEnvelope((_displayable(text),)))
                started = time.perf_counter()
                transcript.set_messages([message], session_id="s")
                await transcript.refresh_messages()
                await pilot.pause()
                times.append((time.perf_counter() - started) * 1000)
                # Open it (a long live block starts folded, TASK-47855).
                if activity not in transcript._expanded_tool_output_ids:
                    transcript.toggle_tool_output(activity)
                    await pilot.pause()
            medians.append(statistics.median(times[1:]))
            print(f"chars={len(text):>7}  median_ms={medians[-1]:7.1f}  max_ms={max(times):7.1f}")

    # Size-independent: the largest block costs about what the smallest does
    # (before the fix, 4.3 times as much).
    assert medians[-1] < 2 * medians[0], medians
