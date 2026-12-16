"""Off-loop projections for the local Watchlists briefing reader."""

from datetime import datetime, timezone
from typing import Any

from ...Subscriptions.briefing_readiness import inspect_inputs
from ...Subscriptions.briefing_service import inspect_briefing_provider


def _read_watchlist_briefing_settings(db: Any, watchlist_id: int) -> dict[str, Any]:
    """Read the attempt anchor and the last actual text independently."""
    with db.transaction() as conn:
        row = db.get_briefing_schedule(watchlist_id)
        if not row:
            return {}
        written = conn.execute(
            "SELECT id, created_at, model_used FROM briefings "
            "WHERE watchlist_id = ? AND status = 'complete' "
            "ORDER BY created_at DESC, id DESC LIMIT 1",
            (watchlist_id,),
        ).fetchone()
    return {
        **dict(row),
        "last_written": dict(written) if written else None,
        "last_written_at": written["created_at"] if written else None,
    }


def read_watchlist_briefing_state(
    db: Any, watchlist_id: int, *, schedule_service: Any = None
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    """Load reader inputs, route, presets and audio availability in one worker hop."""
    settings_row = _read_watchlist_briefing_settings(db, watchlist_id)
    if settings_row:
        if schedule_service and (
            settings_row.get("briefing_local_time")
            or settings_row.get("briefing_cadence_seconds")
        ):
            metadata = schedule_service.briefing_schedule_metadata(settings_row)
            settings_row.update(metadata)
        settings_row["input_snapshot"] = inspect_inputs(
            db, watchlist_id, now=datetime.now(timezone.utc)
        )
    preset_rows = [dict(row) for row in db.list_briefing_presets()]
    if settings_row:
        preset_id = settings_row.get("default_briefing_preset_id")
        preset = next((row for row in preset_rows if row["id"] == preset_id), None)
        if preset_id is not None and preset is None:
            preset = db.get_briefing_preset(preset_id)
            if preset is not None:
                preset_rows.append(preset)
        route = inspect_briefing_provider(preset)
        settings_row["provider_setup"] = route
        settings_row["briefing_route_ready"] = route.ready
    # Task 5 (phase 3): a `limit=1` probe -- the Export Feed button
    # only needs a boolean, not the full episode page `export_feed_
    # directory` itself re-queries at export time, so this avoids
    # fetching a page nothing here reads (CLAUDE.md Performance Rules:
    # paginate DB results).
    has_audio_episodes = bool(db.list_watchlist_audio_episodes(watchlist_id, limit=1))
    return settings_row, preset_rows, has_audio_episodes


def read_scripts_with_audio(db: Any, script_ids: list[int]) -> dict[int, str]:
    """Return the newest audio status for each script that has a render."""
    result: dict[int, str] = {}
    for script_id in script_ids:
        rows = db.list_briefing_audio(script_id, limit=1)
        if rows:
            result[script_id] = str(rows[0].get("status") or "")
    return result
