"""The zombie sweeps never fail a row inserted after their claim snapshot.

Each UI sweep snapshots the live-claim registry on the event loop, then runs
its UPDATE on a worker thread. A generation that claims and inserts its
`generating` row in between is not named by that snapshot, so without a
ceiling the sweep failed it as interrupted. The 2026-12-11 whole-directory
run caught it: a Generate press's own row was failed by the reload the
previous press queued, and `_start_generation` then raised "Briefing is not
generating" (TASK-45545). Each sweep now reads its table's highest id before
it snapshots, and touches nothing above that id.

Every test here inserts the late row from inside the sweep call itself, the
latest point the gap allows, so each one fails deterministically without
the ceiling.
"""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from Tests.UI.app_factory import _build_test_app
from Tests.Watchlists.test_watchlists_artifacts_pane import (
    ONE_SPEAKER_ROSTER,
    _FakeAudioService,
    _FakeChat,
    _open_artifacts,
    _prepare_cast,
    _press_cast,
    _press_generate,
    _press_synthesize,
    _seed_complete_script,
    _seed_watchlist,
    _select_briefing_and_script,
    _use_fake_audio_service,
    _use_fake_cast_chat,
    _use_fake_chat,
)
from tldw_chatbook.Subscriptions.briefing_cast import dump_roster
from tldw_chatbook.Subscriptions.startup_reconcile import latest_row_id
from tldw_chatbook.UI.Screens import watchlists_collections_screen as screen_module

pytestmark = [pytest.mark.ui, pytest.mark.bootstrap_profile]


def _insert_script(db, briefing_id: int) -> int:
    return db.insert_briefing_script(
        briefing_id,
        preset_id=None,
        preset_name="Solo",
        roster_snapshot_json=dump_roster(ONE_SPEAKER_ROSTER),
    )


def _briefing_status(db, briefing_id: int) -> str:
    return db.get_briefing(briefing_id)["status"]


def _script_status(db, briefing_id: int, script_id: int) -> str:
    rows = {row["id"]: row for row in db.list_briefing_scripts(briefing_id)}
    return rows[script_id]["status"]


def _new_audio(db, script_id: int) -> int:
    return db.create_briefing_audio(script_id, voice_snapshot_json="[]")


def _audio_status(db, audio_id: int) -> str:
    return db.get_briefing_audio(audio_id)["status"]


def test_the_ceiling_is_zero_for_an_empty_table_and_refuses_other_tables():
    """`0` is the empty-table ceiling, and it sweeps nothing: every row that
    appears after the read is above it. Only AUTOINCREMENT tables have a
    sound ceiling, so any other name is refused rather than interpolated."""
    app = _build_test_app()
    db = app.watchlist_bundle_service.db
    assert latest_row_id(db, "briefings") == 0
    watchlist_id = _seed_watchlist(app)
    live = db.insert_briefing(watchlist_id)
    assert screen_module.fail_interrupted_briefings(db, max_row_id=0) == 0
    assert _briefing_status(db, live) == "generating"
    assert latest_row_id(db, "briefings") == live
    with pytest.raises(ValueError):
        latest_row_id(db, "briefings; DROP TABLE briefings")


@pytest.mark.asyncio
async def test_the_load_sweep_spares_a_briefing_inserted_after_its_snapshot(
    monkeypatch,
):
    app = _build_test_app()
    watchlist_id = _seed_watchlist(app)
    db = app.watchlist_bundle_service.db

    async with _open_artifacts(app, watchlist_id) as (screen, _pilot, _host):
        # Control: a zombie that predates the sweep is still failed.
        zombie_id = db.insert_briefing(watchlist_id)
        assert await screen._fail_interrupted_briefings_if_safe(db, watchlist_id) == 1
        assert _briefing_status(db, zombie_id) == "failed"

        late: list[int] = []
        real_sweep = screen_module.fail_interrupted_briefings

        def _insert_then_sweep(db_arg, watchlist_id_arg=None, **kwargs):
            late.append(db_arg.insert_briefing(watchlist_id_arg))
            return real_sweep(db_arg, watchlist_id_arg, **kwargs)

        monkeypatch.setattr(
            screen_module, "fail_interrupted_briefings", _insert_then_sweep
        )

        assert await screen._fail_interrupted_briefings_if_safe(db, watchlist_id) == 0
        assert _briefing_status(db, late[0]) == "generating"


@pytest.mark.asyncio
async def test_the_load_sweep_spares_a_script_inserted_after_its_snapshot(
    monkeypatch,
):
    app = _build_test_app()
    watchlist_id = _seed_watchlist(app)
    db = app.watchlist_bundle_service.db
    briefing_id = db.insert_briefing(watchlist_id, status="complete")

    async with _open_artifacts(app, watchlist_id) as (screen, _pilot, _host):
        zombie_id = _insert_script(db, briefing_id)
        assert await screen._fail_interrupted_scripts_if_safe(db, briefing_id) == 1
        assert _script_status(db, briefing_id, zombie_id) == "failed"

        late: list[int] = []
        real_sweep = screen_module.fail_interrupted_scripts

        def _insert_then_sweep(db_arg, briefing_id_arg=None, **kwargs):
            late.append(_insert_script(db_arg, briefing_id_arg))
            return real_sweep(db_arg, briefing_id_arg, **kwargs)

        monkeypatch.setattr(screen_module, "fail_interrupted_scripts", _insert_then_sweep)

        assert await screen._fail_interrupted_scripts_if_safe(db, briefing_id) == 0
        assert _script_status(db, briefing_id, late[0]) == "generating"


@pytest.mark.asyncio
async def test_generate_refuses_over_a_briefing_inserted_after_its_snapshot(
    monkeypatch,
):
    """Another caller's generation lands between Generate's snapshot and its
    sweep: it must survive, and Generate must refuse rather than run."""
    app = _build_test_app()
    app.notify = Mock()
    watchlist_id = _seed_watchlist(app)
    chat = _FakeChat()
    _use_fake_chat(monkeypatch, chat)

    async with _open_artifacts(app, watchlist_id) as (screen, pilot, _host):
        late: list[int] = []
        after_sweep: list[str] = []
        real_sweep = screen_module.fail_interrupted_briefings

        def _insert_then_sweep(db_arg, watchlist_id_arg=None, **kwargs):
            # Only the Generate worker's own sweep runs with the flag claimed.
            if not screen._briefing_in_flight or late:
                return real_sweep(db_arg, watchlist_id_arg, **kwargs)
            late.append(db_arg.insert_briefing(watchlist_id_arg))
            count = real_sweep(db_arg, watchlist_id_arg, **kwargs)
            # Read here: the late row holds no real claim, so the reload
            # after this press rightly sweeps it as a zombie later on.
            after_sweep.append(_briefing_status(db_arg, late[0]))
            return count

        monkeypatch.setattr(
            screen_module, "fail_interrupted_briefings", _insert_then_sweep
        )

        await _press_generate(screen, pilot, app, watchlist_id)

        assert after_sweep == ["generating"], (
            "Generate's sweep must spare a row inserted after its snapshot"
        )
        assert chat.calls == [], "Generate must refuse over a live generation"


@pytest.mark.asyncio
async def test_cast_refuses_over_a_script_inserted_after_its_snapshot(monkeypatch):
    """The Cast sibling of the Generate test above."""
    app = _build_test_app()
    app.notify = Mock()
    watchlist_id = _seed_watchlist(app)
    _use_fake_chat(monkeypatch, _FakeChat())

    async with _open_artifacts(app, watchlist_id) as (screen, pilot, _host):
        briefing_id = await _prepare_cast(screen, pilot, app, watchlist_id)
        cast_chat = _FakeChat()
        _use_fake_cast_chat(monkeypatch, cast_chat)

        late: list[int] = []
        after_sweep: list[str] = []
        real_sweep = screen_module.fail_interrupted_scripts

        def _insert_then_sweep(db_arg, briefing_id_arg=None, **kwargs):
            if not screen._cast_in_flight or late:
                return real_sweep(db_arg, briefing_id_arg, **kwargs)
            late.append(_insert_script(db_arg, briefing_id_arg))
            count = real_sweep(db_arg, briefing_id_arg, **kwargs)
            after_sweep.append(_script_status(db_arg, briefing_id_arg, late[0]))
            return count

        monkeypatch.setattr(screen_module, "fail_interrupted_scripts", _insert_then_sweep)

        await _press_cast(screen, pilot, app, briefing_id)

        assert after_sweep == ["generating"], (
            "Cast's sweep must spare a row inserted after its snapshot"
        )
        assert cast_chat.calls == [], "Cast must refuse over a live cast"


@pytest.mark.asyncio
async def test_the_load_sweep_spares_audio_inserted_after_its_snapshot(monkeypatch):
    app = _build_test_app()
    watchlist_id = _seed_watchlist(app)
    db = app.watchlist_bundle_service.db
    _briefing_id, script_id = _seed_complete_script(app, watchlist_id)

    async with _open_artifacts(app, watchlist_id) as (screen, _pilot, _host):
        zombie_id = _new_audio(db, script_id)
        assert await screen._fail_interrupted_audio_if_safe(db, script_id) == 1
        assert _audio_status(db, zombie_id) == "failed"

        late: list[int] = []
        real_sweep = screen_module.fail_interrupted_audio

        def _insert_then_sweep(db_arg, script_id_arg=None, **kwargs):
            late.append(_new_audio(db_arg, script_id_arg))
            return real_sweep(db_arg, script_id_arg, **kwargs)

        monkeypatch.setattr(screen_module, "fail_interrupted_audio", _insert_then_sweep)

        assert await screen._fail_interrupted_audio_if_safe(db, script_id) == 0
        assert _audio_status(db, late[0]) == "generating"


@pytest.mark.asyncio
async def test_synthesize_refuses_over_audio_inserted_after_its_snapshot(
    monkeypatch,
):
    """The Synthesize sibling of the Generate and Cast tests above. Unlike
    Generate, this path runs in the shipped app too: no coordinator owns
    audio."""
    app = _build_test_app()
    app.notify = Mock()
    watchlist_id = _seed_watchlist(app)
    briefing_id, script_id = _seed_complete_script(app, watchlist_id)
    fake_audio = _FakeAudioService()
    _use_fake_audio_service(monkeypatch, fake_audio)

    async with _open_artifacts(app, watchlist_id) as (screen, pilot, host):
        await _select_briefing_and_script(screen, pilot, host, briefing_id, script_id)

        late: list[int] = []
        after_sweep: list[str] = []
        real_sweep = screen_module.fail_interrupted_audio

        def _insert_then_sweep(db_arg, script_id_arg=None, **kwargs):
            if not screen._audio_in_flight or late:
                return real_sweep(db_arg, script_id_arg, **kwargs)
            late.append(_new_audio(db_arg, script_id_arg))
            count = real_sweep(db_arg, script_id_arg, **kwargs)
            after_sweep.append(_audio_status(db_arg, late[0]))
            return count

        monkeypatch.setattr(screen_module, "fail_interrupted_audio", _insert_then_sweep)

        await _press_synthesize(screen, pilot, app, script_id)

        assert after_sweep == ["generating"], (
            "Synthesize's sweep must spare a row inserted after its snapshot"
        )
        assert fake_audio.calls == [], "Synthesize must refuse over a live render"
