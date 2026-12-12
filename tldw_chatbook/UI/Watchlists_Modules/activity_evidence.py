"""Read-only projections for Watchlists investigation and briefing review."""

from __future__ import annotations

import asyncio
from typing import Any

from ...Subscriptions.briefing_selection import DEFAULT_ITEM_CAP, select_briefing_items
from ...Subscriptions.html_text import strip_control_characters
from .runs_pane import RunsPane


def _label(value: Any) -> str:
    return " ".join(strip_control_characters(str(value or "Untitled")).split())[:180]


def briefing_inputs(
    db: Any, watchlist_id: int, mode: str, briefing_id: int | None
) -> str:
    """Preview the generation selector and compare immutable selected/cited rows."""
    selection = select_briefing_items(db, watchlist_id, mode=mode)
    lines = [
        f"Next briefing · {len(selection.items)} selected · "
        f"{selection.overflow_count} omitted by the {DEFAULT_ITEM_CAP}-item limit",
        {
            "auto": "Window only. The first window covers seven days.",
            "curated": "Queue only. This does not advance automatic coverage.",
            "auto_featured": "Queue first, then automatic window (first run: seven days).",
        }[mode],
        f"Window starts at {selection.covers_from_ts} UTC."
        if mode != "curated"
        else "Window dates do not limit this selection.",
        "Previously covered items in this Watchlist are excluded from its queue. Stars do not affect selection.",
        "Membership and arrivals can change before generation. Failed attempts do not advance coverage.",
    ]
    for item in selection.items:
        reason = "Queued" if item["item_id"] in selection.featured_ids else "Window"
        lines.append(
            f"{reason} · #{item['item_id']} · {_label(item['source_name'])} · {_label(item['title'])}"
        )
    if briefing_id is not None:
        row = db.get_briefing(briefing_id)
        if not row or row["watchlist_id"] != watchlist_id:
            lines.append("The selected briefing is no longer available here.")
        elif row["status"] not in {"complete", "empty"}:
            lines.append(f"Briefing #{briefing_id} · no completed coverage.")
        else:
            actual = db.get_briefing_provenance_for_agent(briefing_id)
            selected = actual["selected"]
            cited = sum(bool(item["cited"]) for item in selected)
            lines.append(
                f"Saved briefing #{briefing_id} · {len(selected)} selected · {cited} cited"
                + (" (first 50 only)" if actual["selected_has_more"] else "")
            )
            lines.append(
                "Saved inputs reflect what generation used then. The next preview uses current membership and coverage."
            )
            for item in selected:
                state = "Cited" if item["cited"] else "Uncited"
                if item["featured"]:
                    state += " · Featured"
                if item["live_item_id"] is None:
                    state += " · original unavailable"
                lines.append(
                    f"{state} · #{item['item_id']} · {_label(item['source_name'])} · {_label(item['item_title'])}"
                )
    return "\n".join(lines)


async def notification_evidence(
    row: dict[str, Any], backend: str, controller: Any, db: Any
) -> str:
    """Follow one trusted local identity without guessing a replacement."""
    if backend != "local" or row.get("source_backend") != "local":
        return (
            "No verified local target in this backend. Check the notification's origin."
        )
    raw = str(row.get("source_entity_id") or "")
    if not raw.isascii() or not raw.isdecimal() or len(raw) > 19 or int(raw) <= 0:
        return "This notification has no usable target ID."
    target = int(raw)
    kind = row.get("source_entity_kind")
    if kind == "watchlist_run":
        run = await controller.get_run(runtime_backend="local", run_id=target)
        if run.get("backend") == "local" and str(run.get("run_id")) == raw:
            return f"Run #{target}\n" + RunsPane._stats_text(run)
    elif kind == "watchlist_item":
        body = await controller.get_item_content(
            runtime_backend="local", item_id=target
        )
        if body:
            return f"Article #{target}\n{body}"
    elif kind == "briefing" and db is not None:
        briefing = await asyncio.to_thread(db.get_briefing, target)
        if briefing and briefing["id"] == target:
            return f"Briefing #{target} · {_label(briefing['status'])}\n" + (
                briefing.get("body_markdown")
                or "No saved body. Inspect the Watchlist's briefing history."
            )
    else:
        return "This event has no supported Watchlists detail view."
    return "The linked record is missing or has no stored content."
