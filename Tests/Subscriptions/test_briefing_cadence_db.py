"""Interval opt-in, omitted settings, schedule history and atomic receipts (ADR-407)."""

import pytest

from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.Subscriptions.watchlist_bundle_service import WatchlistBundleService

pytestmark = [pytest.mark.unit, pytest.mark.bootstrap_profile]


def _make_watchlist(db, name="w"):
    service = WatchlistBundleService(db)
    watchlist_id = service.create(name=name)["id"]
    source_id = db.add_subscription(
        name=name, type="rss", source=f"https://example.org/{watchlist_id}.xml"
    )
    service.add_source(watchlist_id, source_id)
    return watchlist_id


# --- set_watchlist_briefing_settings: briefing_cadence_seconds sentinel trio --


def test_briefing_cadence_seconds_unset_leaves_alone_and_none_clears():
    """The sentinel trio: set once, leave-alone (the one that catches
    sentinel inversion -- if `_UNSET` were mistaken for "clear", the second
    call here would wipe the value it never mentioned), then explicit
    `None` clears it back to NULL."""
    db = SubscriptionsDB(":memory:", "test")
    watchlist_id = _make_watchlist(db)

    # Set it once.
    db.set_watchlist_briefing_settings(watchlist_id, briefing_cadence_seconds=3600)
    row = db.conn.execute(
        "SELECT briefing_cadence_seconds FROM watchlists WHERE id = ?", (watchlist_id,)
    ).fetchone()
    assert row["briefing_cadence_seconds"] == 3600

    # Calling again without the argument (the `_UNSET` sentinel default)
    # must leave it alone -- a call that only wants to change
    # `selection_mode` must not accidentally clear the cadence.
    db.set_watchlist_briefing_settings(watchlist_id, selection_mode="auto")
    row = db.conn.execute(
        "SELECT briefing_cadence_seconds, briefing_selection_mode FROM watchlists "
        "WHERE id = ?",
        (watchlist_id,),
    ).fetchone()
    assert row["briefing_cadence_seconds"] == 3600
    assert row["briefing_selection_mode"] == "auto"

    # Passing `None` explicitly clears it.
    db.set_watchlist_briefing_settings(watchlist_id, briefing_cadence_seconds=None)
    row = db.conn.execute(
        "SELECT briefing_cadence_seconds FROM watchlists WHERE id = ?", (watchlist_id,)
    ).fetchone()
    assert row["briefing_cadence_seconds"] is None


def test_briefing_cadence_seconds_defaults_to_null_on_a_fresh_watchlist():
    """Locked Decision 4: scheduled briefings are opt-in -- a watchlist that
    never called `set_watchlist_briefing_settings` at all must read back
    NULL, not some non-opt-in default cadence."""
    db = SubscriptionsDB(":memory:", "test")
    watchlist_id = _make_watchlist(db)

    row = db.conn.execute(
        "SELECT briefing_cadence_seconds FROM watchlists WHERE id = ?", (watchlist_id,)
    ).fetchone()
    assert row["briefing_cadence_seconds"] is None


@pytest.mark.parametrize("bad_value", [0, -1, -3600])
def test_briefing_cadence_seconds_rejects_non_positive_values_naming_the_value(
    bad_value,
):
    db = SubscriptionsDB(":memory:", "test")
    watchlist_id = _make_watchlist(db)

    with pytest.raises(ValueError, match=str(bad_value)):
        db.set_watchlist_briefing_settings(
            watchlist_id, briefing_cadence_seconds=bad_value
        )


@pytest.mark.parametrize("bad_value", [True, "3600", 1.5])
def test_briefing_cadence_seconds_rejects_non_int_values_naming_the_value(bad_value):
    """Qodo review: the pre-fix check only tested `<= 0`, which raises a
    bare `TypeError` for a non-numeric value instead of the documented
    `ValueError` -- and, worse, silently accepts `True` as a one-second
    cadence, since `bool` is a subclass of `int` in Python. A schedule that
    means to be off (or misconfigured) must never resolve to "run every
    second"; `set_watchlist_briefing_settings` must require a genuine
    `int` (rejecting `bool`, numeric strings, and floats alike) and name
    the rejected value in the raised `ValueError`.
    """
    db = SubscriptionsDB(":memory:", "test")
    watchlist_id = _make_watchlist(db)

    with pytest.raises(ValueError, match=str(bad_value)):
        db.set_watchlist_briefing_settings(
            watchlist_id, briefing_cadence_seconds=bad_value
        )


def test_briefing_cadence_seconds_rejected_value_is_not_written():
    """A rejected call must not partially apply -- the column stays
    whatever it was before the raise."""
    db = SubscriptionsDB(":memory:", "test")
    watchlist_id = _make_watchlist(db)
    db.set_watchlist_briefing_settings(watchlist_id, briefing_cadence_seconds=1800)

    with pytest.raises(ValueError):
        db.set_watchlist_briefing_settings(watchlist_id, briefing_cadence_seconds=-1)

    row = db.conn.execute(
        "SELECT briefing_cadence_seconds FROM watchlists WHERE id = ?", (watchlist_id,)
    ).fetchone()
    assert row["briefing_cadence_seconds"] == 1800


# --- list_briefing_schedules -----------------------------------------------


def _force_created_at(db, briefing_id, timestamp):
    """Overwrite a `briefings` row's `created_at` directly.

    `insert_briefing` always stamps `CURRENT_TIMESTAMP`, which has only
    second resolution -- rows inserted in the same test within the same
    wall-clock second would otherwise share a `created_at` and make the
    status-allowlist tests below pass by accident (the MAX would land on
    the right value even if the WHERE clause leaked). Forcing a
    deliberately later timestamp on the row that must be *excluded* makes
    the assertion load-bearing: if the filter leaked, the excluded row's
    later timestamp would win the MAX and the test would catch it.
    """
    db.conn.execute(
        "UPDATE briefings SET created_at = ? WHERE id = ?", (timestamp, briefing_id)
    )
    db.conn.commit()


def test_list_briefing_schedules_excludes_null_cadence_watchlists_by_identity():
    """A count assertion alone would pass even if the NULL-cadence filter
    leaked (e.g. one cadenced + one un-cadenced watchlist both showing up
    would still yield len==1 if the filter dropped the wrong one by
    coincidence in a smaller fixture) -- assert on identity instead, and
    seed a second cadenced watchlist so the filter has something real to
    exclude between."""
    db = SubscriptionsDB(":memory:", "test")
    cadenced_a = _make_watchlist(db, name="cadenced-a")
    cadenced_b = _make_watchlist(db, name="cadenced-b")
    never_scheduled = _make_watchlist(db, name="never-scheduled")

    db.set_watchlist_briefing_settings(cadenced_a, briefing_cadence_seconds=3600)
    db.set_watchlist_briefing_settings(cadenced_b, briefing_cadence_seconds=86400)
    # never_scheduled: no cadence ever set -- stays NULL.

    schedules = db.list_briefing_schedules()

    assert {row["watchlist_id"] for row in schedules} == {cadenced_a, cadenced_b}
    assert never_scheduled not in {row["watchlist_id"] for row in schedules}


def test_list_briefing_schedules_reports_name_and_cadence():
    db = SubscriptionsDB(":memory:", "test")
    watchlist_id = _make_watchlist(db, name="My Watchlist")
    db.set_watchlist_briefing_settings(watchlist_id, briefing_cadence_seconds=7200)

    schedules = db.list_briefing_schedules()

    assert len(schedules) == 1
    row = schedules[0]
    assert row["watchlist_id"] == watchlist_id
    assert row["name"] == "My Watchlist"
    assert row["briefing_cadence_seconds"] == 7200


def test_list_briefing_schedules_never_briefed_cadenced_watchlist_has_null_last_completed_at():
    db = SubscriptionsDB(":memory:", "test")
    watchlist_id = _make_watchlist(db)
    db.set_watchlist_briefing_settings(watchlist_id, briefing_cadence_seconds=3600)

    schedules = db.list_briefing_schedules()

    assert len(schedules) == 1
    assert schedules[0]["last_completed_at"] is None


def test_list_briefing_schedules_last_completed_at_ignores_failed_and_generating_rows():
    """THE schedule-side mirror of the coverage invariant: a failed or
    still-generating briefing must never advance the schedule. Forces both
    excluded rows to a later `created_at` than the real `complete` row, so
    if the status allowlist leaked either one in, the MAX would jump to
    the excluded row's later timestamp and this assertion would catch it."""
    db = SubscriptionsDB(":memory:", "test")
    watchlist_id = _make_watchlist(db)
    db.set_watchlist_briefing_settings(watchlist_id, briefing_cadence_seconds=3600)

    complete_id = db.insert_briefing(watchlist_id, status="complete")
    _force_created_at(db, complete_id, "2020-01-01 00:00:00")

    failed_id = db.insert_briefing(watchlist_id, status="failed")
    _force_created_at(db, failed_id, "2099-01-01 00:00:00")

    generating_id = db.insert_briefing(watchlist_id, status="generating")
    _force_created_at(db, generating_id, "2099-06-01 00:00:00")

    schedules = db.list_briefing_schedules()

    assert len(schedules) == 1
    assert schedules[0]["last_completed_at"] == "2020-01-01 00:00:00"


def test_list_briefing_schedules_an_empty_briefing_does_advance_last_completed_at():
    """`empty` is in the same allowlist as `complete` -- a briefing run
    that found nothing new still counts as having run, and must advance
    the schedule like any other completed attempt."""
    db = SubscriptionsDB(":memory:", "test")
    watchlist_id = _make_watchlist(db)
    db.set_watchlist_briefing_settings(watchlist_id, briefing_cadence_seconds=3600)

    complete_id = db.insert_briefing(watchlist_id, status="complete")
    _force_created_at(db, complete_id, "2021-06-14 12:00:00")
    empty_id = db.insert_briefing(watchlist_id, status="empty")
    _force_created_at(db, empty_id, "2021-06-15 12:00:00")

    schedules = db.list_briefing_schedules()

    assert len(schedules) == 1
    assert schedules[0]["last_completed_at"] == "2021-06-15 12:00:00"
    assert schedules[0]["last_attempt_at"] == "2021-06-15 12:00:00"
    assert schedules[0]["last_written_at"] == "2021-06-14 12:00:00"


def test_list_briefing_schedules_last_attempt_at_is_null_when_never_attempted():
    """The counterpart null check to `last_completed_at`'s own: a cadenced
    watchlist with zero `briefings` rows at all must report `None` for
    `last_attempt_at` too -- the projection reads this as "due now", not
    some crash."""
    db = SubscriptionsDB(":memory:", "test")
    watchlist_id = _make_watchlist(db)
    db.set_watchlist_briefing_settings(watchlist_id, briefing_cadence_seconds=3600)

    schedules = db.list_briefing_schedules()

    assert len(schedules) == 1
    assert schedules[0]["last_attempt_at"] is None


def test_list_briefing_schedules_last_attempt_at_includes_failed_and_generating_rows():
    """Whole-branch review FIX 1: unlike `last_completed_at`, `last_attempt_at`
    is deliberately status-blind -- a failed (or still-`generating`) row must
    win the MAX here, since it is the thing the retry cadence needs to defer
    from. Seeds a `complete` row first (so `last_completed_at` stays pinned
    to it, proving the two columns diverge), then a later `failed` row that
    only `last_attempt_at` picks up."""
    db = SubscriptionsDB(":memory:", "test")
    watchlist_id = _make_watchlist(db)
    db.set_watchlist_briefing_settings(watchlist_id, briefing_cadence_seconds=3600)

    complete_id = db.insert_briefing(watchlist_id, status="complete")
    _force_created_at(db, complete_id, "2026-01-01 00:00:00")

    failed_id = db.insert_briefing(watchlist_id, status="failed")
    _force_created_at(db, failed_id, "2026-01-01 06:00:00")

    schedules = db.list_briefing_schedules()

    assert len(schedules) == 1
    row = schedules[0]
    # last_completed_at stays at the complete row -- the failed row must
    # not leak into this allowlisted column (the pre-existing pact,
    # unchanged by this fix).
    assert row["last_completed_at"] == "2026-01-01 00:00:00"
    # last_attempt_at, however, picks up the later failed row.
    assert row["last_attempt_at"] == "2026-01-01 06:00:00"


def test_list_briefing_schedules_reads_inside_a_transaction(monkeypatch):
    """Qodo rule 1011851: reads must go through `self.transaction()`, not a
    bare connection call, so rollback-on-exception is consistently wired
    even for read paths."""
    db = SubscriptionsDB(":memory:", "test")
    watchlist_id = _make_watchlist(db)
    db.set_watchlist_briefing_settings(watchlist_id, briefing_cadence_seconds=3600)

    called = {"transaction": False}
    real_transaction = SubscriptionsDB.transaction

    def spy_transaction(self):
        called["transaction"] = True
        return real_transaction(self)

    monkeypatch.setattr(SubscriptionsDB, "transaction", spy_transaction)

    db.list_briefing_schedules()

    assert called["transaction"] is True


def test_briefing_settings_write_returns_the_atomic_schedule_receipt(tmp_path):
    """The write result must describe the row committed by the same transaction.

    This catches a split write/read implementation: a later read can race another
    writer and cannot prove which cadence and generation choices were committed
    together.
    """
    db = SubscriptionsDB(tmp_path / "subscriptions.db", "test")
    watchlist_id = _make_watchlist(db, name="Threat Intel")
    preset_id = db.insert_briefing_preset(
        "Analyst",
        roster_json="[]",
        provider="anthropic",
        model="claude-test",
    )
    complete_id = db.insert_briefing(watchlist_id, status="complete")
    _force_created_at(db, complete_id, "2026-08-26 08:00:00")
    failed_id = db.insert_briefing(watchlist_id, status="failed")
    _force_created_at(db, failed_id, "2026-08-27 09:30:00")

    receipt = db.set_watchlist_briefing_settings(
        watchlist_id,
        selection_mode="curated",
        default_preset_id=preset_id,
        briefing_cadence_seconds=86_400,
    )

    assert receipt == {
        "watchlist_id": watchlist_id,
        "name": "Threat Intel",
        "briefing_selection_mode": "curated",
        "default_briefing_preset_id": preset_id,
        "default_preset_name": "Analyst",
        "preset_provider": "anthropic",
        "preset_model": "claude-test",
        "is_active": 1,
        "briefing_cadence_seconds": 86_400,
        "briefing_activated_at": None,
        "briefing_last_claimed_date": None,
        "briefing_timezone": None,
        "briefing_local_time": None,
        "briefing_schedule_revision": 1,
        "last_completed_at": "2026-08-26 08:00:00",
        "last_attempt_at": "2026-08-27 09:30:00",
        "last_success_at": "2026-08-26 08:00:00",
        "last_written_at": "2026-08-26 08:00:00",
        "member_count": 1,
        "checked_count": 0,
        "failed_count": 0,
        "last_checked_at": None,
    }


def test_invalid_optional_schedule_choice_rolls_back_every_field(tmp_path):
    """A bad optional value must not leave the valid cadence half-written."""
    db = SubscriptionsDB(tmp_path / "subscriptions.db", "test")
    watchlist_id = _make_watchlist(db)
    preset_id = db.insert_briefing_preset("Known", roster_json="[]")
    db.set_watchlist_briefing_settings(
        watchlist_id,
        selection_mode="auto",
        default_preset_id=preset_id,
        briefing_cadence_seconds=43_200,
    )

    with pytest.raises(ValueError):
        db.set_watchlist_briefing_settings(
            watchlist_id,
            selection_mode="not-a-mode",
            default_preset_id=None,
            briefing_cadence_seconds=86_400,
        )

    row = db.conn.execute(
        "SELECT briefing_selection_mode, default_briefing_preset_id, "
        "briefing_cadence_seconds FROM watchlists WHERE id = ?",
        (watchlist_id,),
    ).fetchone()
    assert tuple(row) == ("auto", preset_id, 43_200)


def test_mixed_timestamp_formats_keep_same_history_across_agent_and_schedule_reads():
    db = SubscriptionsDB(":memory:", "test")
    wid = _make_watchlist(db)
    for status, timestamp in (
        ("complete", "2026-12-15T07:00:00+00:00"),
        ("empty", "2026-12-15 08:00:00"),
        ("failed", "2026-12-15 09:00:00"),
    ):
        _force_created_at(db, db.insert_briefing(wid, status=status), timestamp)
    receipt = db.set_watchlist_briefing_settings(wid, briefing_cadence_seconds=9000)
    assert db.get_briefing_schedule(wid) == receipt
    assert db.list_briefing_schedules() == [receipt]
    agent = db.list_collections_for_agent()["items"][0]
    assert (
        receipt["last_attempt_at"]
        == agent["last_briefing_attempt_at"]
        == "2026-12-15 09:00:00"
    )
    assert (
        receipt["last_completed_at"]
        == agent["last_briefing_success_at"]
        == "2026-12-15 08:00:00"
    )
    assert (
        receipt["last_written_at"]
        == agent["last_written_at"]
        == "2026-12-15T07:00:00+00:00"
    )
