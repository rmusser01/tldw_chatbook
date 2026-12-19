"""A store the profile refuses degrades Watchlists tools and commands cleanly (TASK-47540)."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
from tldw_chatbook.Tools.watchlists_command_service import WatchlistsCommandService
from tldw_chatbook.Tools.watchlists_tool_service import WatchlistsToolService
from tldw_chatbook.Utils.private_paths import (
    PrivatePathError,
    PrivatePathResult,
    PrivatePathStatus,
)
from tldw_chatbook.Utils.storage_unavailable import (
    StorageUnavailableError,
    storage_unavailable_copy,
)


def _refusals():
    return (
        RecoveryRequired("storage_scope_not_enrolled"),
        PrivatePathError(
            PrivatePathResult(
                lexical_path=Path("/nope/x.db"),
                status=PrivatePathStatus.UNSAFE_PARENT,
                reason="missing_parent",
            )
        ),
    )


@pytest.mark.parametrize("refusal", _refusals(), ids=("outside", "missing"))
def test_tool_service_reports_a_refused_store_unavailable(refusal):
    def resolver():
        raise refusal

    service = WatchlistsToolService(
        db_resolver=resolver, runtime_source_loader=lambda: "local"
    )
    result = json.loads(service.search_items({"query": "x"}))
    assert result["status"] == "feature_unavailable"
    assert result["retryable"] is False


def test_tool_service_still_fails_loudly_for_an_unrelated_failure():
    def resolver():
        raise ZeroDivisionError

    service = WatchlistsToolService(
        db_resolver=resolver, runtime_source_loader=lambda: "local"
    )
    with pytest.raises(RuntimeError, match="execution error"):
        service.search_items({"query": "x"})


def _command_service(why, written, write=None):
    return WatchlistsCommandService(
        runtime_source_loader=lambda: "local",
        create_sources_batch=lambda rows: (
            written.append(("sources", rows))
            or [{"input_index": 0, "outcome": "created", "source": {"source_id": 7}}]
        ),
        create_collection=lambda **kw: {},
        update_collection_sources=lambda **kw: {},
        set_briefing_schedule=write
        or (lambda *a, **kw: written.append(("schedule", a))),
        scheduler_running=lambda: False,
        schedules_unavailable=lambda: why,
    )


def test_refused_schedules_store_fails_a_cadence_request_but_not_source_work():
    why = storage_unavailable_copy(
        "Schedules", "scheduled_tasks_db_path", "storage_scope_not_enrolled", None
    )
    written: list = []
    service = _command_service(why, written)
    result = json.loads(
        service.set_briefing_schedule(
            {"collection_id": "local:watchlist:1", "cadence": "every_24_hours"}
        )
    )
    assert result["status"] == "feature_unavailable"
    assert "Schedules is unavailable" in result["message"]
    assert not written  # nothing was saved, so nothing claims success
    created = json.loads(
        service.create_sources({"sources": [{"url": "https://example.com/feed.xml"}]})
    )
    assert created["status"] == "ok"
    assert written and written[0][0] == "sources"


def test_available_schedules_store_does_not_block_a_cadence_request():
    written: list = []
    service = _command_service(None, written)
    service.set_briefing_schedule(
        {"collection_id": "local:watchlist:1", "cadence": "every_24_hours"}
    )
    assert any(kind == "schedule" for kind, _ in written)


def test_apply_briefing_gate_says_why_on_a_refused_store():
    from tldw_chatbook.app_service_wiring import ServiceWiringMixin

    stub = SimpleNamespace(
        scheduler_loop=None,
        subscriptions_db=object(),
        storage_unavailable_note=lambda: " Schedules is unavailable: x",
    )
    with pytest.raises(StorageUnavailableError, match="Schedules is unavailable"):
        ServiceWiringMixin.apply_briefing_schedules_enabled(stub, True)


def test_missing_folder_copy_does_not_claim_a_restored_profile_folder():
    text = storage_unavailable_copy(
        "Watchlists",
        "subscriptions_db_path",
        "unsafe_parent:missing_parent",
        "/a/b/c.db",
    )
    assert "inside this profile's folder" not in text
    assert "database section, to a file in an existing folder" in text
    outside = storage_unavailable_copy(
        "Watchlists", "subscriptions_db_path", "storage_scope_not_enrolled", None
    )
    assert "inside this profile's folder" in outside


def test_off_cadence_passes_a_refused_schedules_store_but_an_active_one_does_not():
    why = "Schedules is unavailable: x"
    written: list = []
    service = _command_service(why, written)
    off = json.loads(
        service.set_briefing_schedule(
            {"collection_id": "local:watchlist:1", "cadence": "off"}
        )
    )
    # The stub stores nothing readable back, so only the guard's answer is judged.
    assert off.get("message") != why
    assert any(kind == "schedule" for kind, _ in written)
    written.clear()
    for extra in ({}, {"selection_mode": "auto"}, {"preset_id": 3}):
        refused = json.loads(
            service.set_briefing_schedule(
                {
                    "collection_id": "local:watchlist:1",
                    "cadence": "every_7_days",
                    **extra,
                }
            )
        )
        assert refused["status"] == "feature_unavailable", extra
    assert not written


@pytest.mark.asyncio
async def test_schedule_dialog_shows_the_schedules_copy_not_a_generic_failure():
    import asyncio

    from tldw_chatbook.UI.Watchlists_Modules.briefing_schedule_dialog import (
        BriefingScheduleDialog,
    )

    why = "Schedules is unavailable: its database [x] is outside."
    db = object()
    reader = SimpleNamespace(
        _briefing_settings_write_lock=asyncio.Lock(),
        _dom_is_live=True,
        active_section="artifacts",
        runtime_backend="local",
        _briefings_db=lambda: db,
        _briefing_watchlist_id=lambda: 1,
        app_instance=SimpleNamespace(
            watchlists_command_service=_command_service(why, [])
        ),
    )
    shown: list = []
    dialog = SimpleNamespace(
        reader=reader,
        db=db,
        wid=1,
        row={"briefing_schedule_revision": 1},
        reviewed=None,
        saving=True,
        is_attached=True,
        _draft=lambda: {"cadence": "every_24_hours"},
        query_one_optional=lambda *_a, **_k: SimpleNamespace(disabled=True),
        _render_review=shown.append,
    )
    dialog.app = SimpleNamespace(screen=dialog)
    await BriefingScheduleDialog._save(dialog)
    # The status Static is markup=False: the copy shows exactly, "[x]" and all.
    assert shown == [why], shown


@pytest.mark.asyncio
async def test_schedule_dialog_keeps_the_retry_copy_for_a_failed_write():
    """A retryable unavailable answer (a failed write) is not the Schedules refusal."""
    import asyncio

    from tldw_chatbook.UI.Watchlists_Modules.briefing_schedule_dialog import (
        BriefingScheduleDialog,
    )

    def failing_write(*_a, **_k):
        raise RuntimeError("disk I/O error")

    service = _command_service(None, [], write=failing_write)
    db = object()
    reader = SimpleNamespace(
        _briefing_settings_write_lock=asyncio.Lock(),
        _dom_is_live=True,
        active_section="artifacts",
        runtime_backend="local",
        _briefings_db=lambda: db,
        _briefing_watchlist_id=lambda: 1,
        app_instance=SimpleNamespace(watchlists_command_service=service),
    )
    shown: list = []
    dialog = SimpleNamespace(
        reader=reader,
        db=db,
        wid=1,
        row={"briefing_schedule_revision": 1},
        reviewed=None,
        saving=True,
        is_attached=True,
        _draft=lambda: {"cadence": "every_24_hours"},
        query_one_optional=lambda *_a, **_k: SimpleNamespace(disabled=True),
        _render_review=shown.append,
    )
    dialog.app = SimpleNamespace(screen=dialog)
    await BriefingScheduleDialog._save(dialog)
    assert shown == ["Could not save the schedule. Review the draft and try again."]


def test_schedule_preview_names_a_refused_schedules_store():
    from tldw_chatbook.UI.Watchlists_Modules.briefing_schedule_dialog import (
        _schedules_refused,
    )

    def app_with(text):
        return SimpleNamespace(
            app_instance=SimpleNamespace(storage_unavailable_text=lambda _f: text)
        )

    assert _schedules_refused(app_with("Schedules is unavailable: x")) == (
        "Schedules is unavailable: x"
    )
    assert _schedules_refused(app_with(None)) is None
    assert _schedules_refused(SimpleNamespace(app_instance=None)) is None


def test_daily_local_cadence_is_refused_when_schedules_is_refused():
    written: list = []
    service = _command_service("Schedules is unavailable: x", written)
    result = json.loads(
        service.set_briefing_schedule(
            {
                "collection_id": "local:watchlist:1",
                "cadence": "daily_local",
                "time_of_day": "08:00",
                "timezone": "UTC",
            }
        )
    )
    assert result["status"] == "feature_unavailable"
    assert not written
