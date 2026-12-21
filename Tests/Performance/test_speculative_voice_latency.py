"""Deterministic latency and large-history gates for speculative voice."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from Packaging import speculative_voice_history_gate as history_gate
from Packaging.speculative_voice_history_gate import (
    BASELINE_LOCATOR_ROWS,
    LARGE_LOCATOR_ROWS,
    completed_pair_locator_inventory,
    _locator_distribution,
    run_shared_runner_history_gate,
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
    # Four mandatory locators plus 29 forbidden ones. A retry now also
    # checks the v96 undo items and v100 Research Chat message details.
    # Additional forbidden locators require updating the 1,000-row split
    # in _locator_distribution along with both counts (TASK-42659).
    inventory = completed_pair_locator_inventory()

    assert inventory["count"] == 33
    assert {"table": "canvas_revisions", "column": "origin_message_id"} in inventory[
        "locators"
    ]
    distribution = _locator_distribution()
    assert {
        ("chat_sync_undo_items", "message_id"),
        ("research_chat_message_details", "message_id"),
    } <= {(row["table"], row["column"]) for row in distribution}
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
    assert len(distribution) == 29
    assert len(inventory["sha256"]) == 64
    assert len(inventory["locators"]) == inventory["count"]


def test_completed_pair_history_gate_meets_large_history_thresholds(
    tmp_path: Path,
) -> None:
    report = run_shared_runner_history_gate(tmp_path)

    assert report["row_counts"] == {
        "baseline": BASELINE_LOCATOR_ROWS,
        "large": LARGE_LOCATOR_ROWS,
    }
    assert report["warmup_count"] == 10
    assert report["trial_count"] == 40
    assert report["measurement_order"] == "ABBA"
    assert report["scan_count"] == 0
    assert report["sqlite"]["pragmas_match"] is True
    assert report["inventory"]["count"] == 33
    for size in ("baseline", "large"):
        assert len(report["query_plans"][size]) == report["inventory"]["count"]
        path = tmp_path / f"completed-pair-{size}.sqlite"
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            assert (
                db.execute(
                    "SELECT 1 FROM sqlite_master WHERE name = 'sqlite_stat1'"
                ).fetchone()
                is None
            )
    assert all(
        locator["large_rows"] == locator["baseline_rows"] * 100
        for locator in report["distribution"]
    )
    for operation in ("fresh_commit", "uncertain_retry"):
        wall = report["wall_clock"][operation]
        assert len(wall["paired_delta"]["samples_ms"]) == 40
        assert wall["thresholds"] == {
            "large_p95_ms": 100,
            "median_paired_delta_ms": 2,
            "p95_paired_delta_ms": 10,
        }
        timing = report[operation]
        for clock, metrics in (("wall", wall), ("thread CPU", timing)):
            delta = metrics["paired_delta"]
            print(
                f"{operation} {clock} (ms) large p95={metrics['large']['p95_ms']:.3f}, "
                f"paired median={delta['median_ms']:.3f}, p95={delta['p95_ms']:.3f}, "
                f"within limits={metrics['passed']}"
            )
        assert timing["thresholds"] == wall["thresholds"]
        assert timing["large"]["p95_ms"] <= 100, operation
        assert timing["paired_delta"]["median_ms"] <= 2, operation
        assert timing["paired_delta"]["p95_ms"] <= 10, operation
        assert timing["passed"] is True, operation
    assert report["passed"] is True


def test_release_gate_still_rejects_wall_time_over_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Isolate the choice of clock from scheduler noise.
    pair = (history_gate._Timing(1, 1), history_gate._Timing(120, 1))
    monkeypatch.setattr(history_gate, "_measure_pair", lambda *a, **kw: pair)
    report = history_gate.run_completed_pair_history_gate(tmp_path)

    assert "wall_clock" not in report
    assert report["fresh_commit"]["large"]["p95_ms"] == 120
    assert report["passed"] is False


def test_shared_runner_rejects_scans_even_with_fast_timings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plans = history_gate._query_plans

    def without_message_index(connection: sqlite3.Connection):
        connection.execute("DROP INDEX idx_response_rule_assessments_message")
        return plans(connection)

    monkeypatch.setattr(history_gate, "_query_plans", without_message_index)
    pair = (history_gate._Timing(1, 1), history_gate._Timing(1, 1))
    monkeypatch.setattr(history_gate, "_measure_pair", lambda *a, **kw: pair)
    report = run_shared_runner_history_gate(tmp_path)

    assert report["scan_count"] == 2
    assert report["fresh_commit"]["passed"] is True
    assert report["uncertain_retry"]["passed"] is True
    assert report["passed"] is False
