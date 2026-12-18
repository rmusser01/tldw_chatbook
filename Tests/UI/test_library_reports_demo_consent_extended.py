"""120x36 arms of the Library Reports demo-consent pins (TASK-34000.23).

Same harness, helpers and assertions as `test_library_reports_demo_consent.py`;
kept out of the PR-gate lane so that file stays under its 35 s budget (the ten
tests together measured 35.3 s wall). AC#3 names 120x36 explicitly, so the
second size is pinned here rather than dropped.
"""

from __future__ import annotations

import pytest

from Tests.UI.test_library_reports_demo_consent import (
    test_cta_sits_under_the_empty_state_sentence as _cta_under_sentence,
    test_pressing_the_cta_without_confirming_writes_nothing as _press_writes_nothing,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


async def test_pressing_the_cta_without_confirming_writes_nothing_120x36(
    tmp_path, monkeypatch
):
    await _press_writes_nothing(tmp_path, monkeypatch, (120, 36))


async def test_cta_sits_under_the_empty_state_sentence_120x36(tmp_path, monkeypatch):
    await _cta_under_sentence(tmp_path, monkeypatch, (120, 36))


@pytest.mark.parametrize("failed", [False, True])
async def test_one_painted_watchlists_button_when_items_collapses(tmp_path, failed):
    from Tests.UI.test_library_reports_demo_consent import (
        _empty_reports,
        _painted_flat,
        _seed_daily_brief_schedule,
        _settle,
    )

    def seed(app):
        if failed:
            _seed_daily_brief_schedule(app, failed_run=True)

    async with _empty_reports(tmp_path, seed=seed) as (_, screen, pilot, _stub):
        controller = screen._artifacts_controller
        for items_open in (True, False, True):
            if controller.layout.items_open != items_open:
                controller.toggle_pane("items")
            await _settle(pilot)
            painted = [
                name
                for name in ("watchlists-items", "watchlists")
                if (
                    button := screen.query_one("#library-artifacts-" + name)
                ).is_on_screen
                and "Watchlists" in _painted_flat(screen, button.region)
            ]
            assert painted == ["watchlists-items" if items_open else "watchlists"]
