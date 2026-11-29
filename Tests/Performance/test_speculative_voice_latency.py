"""Deterministic latency and large-history gates for speculative voice."""

from __future__ import annotations

from pathlib import Path

import pytest

from Packaging.speculative_voice_history_gate import (
    BASELINE_LOCATOR_ROWS,
    LARGE_LOCATOR_ROWS,
    completed_pair_locator_inventory,
    _locator_distribution,
    run_completed_pair_history_gate,
)
from Packaging.speculative_voice_latency_gate import (
    LATENCY_TRIALS,
    measure_speculative_voice_latency,
)


@pytest.mark.asyncio
async def test_warm_speculative_voice_latency_distribution_meets_gate() -> None:
    report = await measure_speculative_voice_latency()

    assert report["trial_count"] == LATENCY_TRIALS == 40
    assert report["clock_boundaries"] == {
        "eos": "post_aec_admitted_speech_end",
        "dispatch": "attempt_dispatch_handoff",
        "audible_stop": "transport_abort_fence",
        "first_assistant_audio": "transport_playback_started",
    }
    assert report["eos_to_dispatch"]["p95_ms"] <= 850
    assert report["barge_to_audible_stop"]["p95_ms"] <= 150
    assert report["added_eos_to_replacement_dispatch"]["p95_ms"] <= 850
    assert report["eos_to_first_assistant_audio"]["median_ms"] <= 1_500
    assert report["eos_to_first_assistant_audio"]["p95_ms"] <= 2_500
    assert report["passed"] is True


def test_completed_pair_locator_inventory_is_complete_and_stable() -> None:
    # 31 locators, 27 of them forbidden ones that the distribution seeds, since
    # b40d12adb3 (TASK-42517, PR #3781) classified the v86 mix-in attempts'
    # result_revision_id: an attempt is sealed onto its own assistant message's
    # revision, so a row naming a promoted revision is that message's sidecar.
    # That commit left these pins at 30 and 26 and the gate's 1,000-row split
    # unchanged (TASK-42659). A new forbidden locator moves both pins and the
    # split in _locator_distribution; a new mandatory one moves only the first.
    # While the history node below keeps its strict xfail, leave its own count
    # pin alone: re-pinned under the marker it can XPASS, which fails the step.
    inventory = completed_pair_locator_inventory()

    assert inventory["count"] == 31
    assert {"table": "canvas_revisions", "column": "origin_message_id"} in inventory[
        "locators"
    ]
    distribution = _locator_distribution()
    mixin_locators = {
        ("console_prompt_mixin_attempts", "user_message_id"),
        ("console_prompt_mixin_attempts", "assistant_message_id"),
        ("console_prompt_mixin_attempts", "result_revision_id"),
    }
    assert {
        (row["table"], row["column"])
        for row in inventory["locators"]
        if row["table"] == "console_prompt_mixin_attempts"
    } == mixin_locators
    assert {
        (row["table"], row["column"])
        for row in distribution
        if row["table"] == "console_prompt_mixin_attempts"
    } == mixin_locators
    assert sum(row["baseline_rows"] for row in distribution) == BASELINE_LOCATOR_ROWS
    assert sum(row["large_rows"] for row in distribution) == LARGE_LOCATOR_ROWS
    assert all(row["large_rows"] == row["baseline_rows"] * 100 for row in distribution)
    assert len(distribution) == 27
    assert len(inventory["sha256"]) == 64
    assert len(inventory["locators"]) == inventory["count"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "TASK-36510: eight message-locator columns have no leading index, "
        "so the promotion scans them"
    ),
)
def test_completed_pair_history_gate_meets_large_history_thresholds(
    tmp_path: Path,
) -> None:
    report = run_completed_pair_history_gate(tmp_path)

    assert report["row_counts"] == {
        "baseline": BASELINE_LOCATOR_ROWS,
        "large": LARGE_LOCATOR_ROWS,
    }
    assert report["warmup_count"] == 10
    assert report["trial_count"] == 40
    assert report["measurement_order"] == "ABBA"
    assert report["scan_count"] == 0
    assert report["sqlite"]["pragmas_match"] is True
    assert report["inventory"]["count"] == 30
    assert all(
        locator["large_rows"] == locator["baseline_rows"] * 100
        for locator in report["distribution"]
    )
    assert report["fresh_commit"]["passed"] is True
    assert report["uncertain_retry"]["passed"] is True
    assert report["passed"] is True
