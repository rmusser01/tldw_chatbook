"""Collapse duplicate prompt evidence while leaving selection and links intact."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Mapping
from typing import Any
from urllib.parse import quote

from ..Utils.input_validation import validate_url
from .db_offload import run_db_off_loop
from .radar_collection import coverage_by_source
from .radar_history import fingerprint, notices_for, supplier

_NARRATIVE = (
    "## Unverified model interpretation · literal text, item IDs identify sources only"
)
# The app's own words, so never under the model heading.
_WITHHELD = (
    "## Generated conclusions withheld\n\n"
    "Evidence changed during generation. Generated conclusions withheld. Review the affected papers."
)
_COMPARISONS = "\n\n## Paper comparisons\n\n"
_HISTORICAL = "**Historical report · Review before relying on these conclusions.** "


def _literal_narrative(body: str) -> str:
    """Indent every line as literal Markdown, including blank lines and fences."""
    return (
        _NARRATIVE
        + "\n\n"
        + "\n".join("    Model | " + line for line in body.splitlines())
    )


def empty_coverage(db, watchlist_id: int, mode: str) -> str | None:
    """Freeze an empty selection's coverage using only local IDs and typed states."""
    coverage = coverage_by_source(db, watchlist_id)
    if not coverage:
        return None
    lines = [receipt.describe(sid) for sid, receipt in coverage.items()]
    incomplete = any(not receipt.complete for receipt in coverage.values())
    heading = "Radar coverage incomplete" if incomplete else "Radar coverage complete"
    selection = (
        "No curated items selected"
        if mode == "curated"
        else "No eligible items selected"
    )
    return f"{heading} · {selection}. Review Runs.\n" + "\n".join(lines)


def _plain_text(value: object, *, limit: int = 160) -> str:
    """Render stored text without Markdown links, line breaks or citation syntax."""
    return re.sub(r"[^\w .,·=/+-]", " ", str(value))[:limit].strip()


def discovery_note(
    data: str | None, *, label: str = "", url: str | None = None
) -> tuple[str, str]:
    """Read immutable match evidence. Never reconstruct old predicates from a live profile."""
    try:
        saved = json.loads(data or "{}")
    except (TypeError, ValueError):
        saved = {}
    if not isinstance(saved, dict):
        saved = {}
    term = _plain_text(saved.get("radar_query") or label) or "academic search"
    evidence = saved.get("radar_discovery")
    if isinstance(evidence, dict):
        version = _plain_text(evidence.get("version") or "")
        provider = _plain_text(evidence.get("provider") or "")
        summary = f"{provider}" + (f" v{version}" if version else "")
        external = _plain_text(evidence.get("external") or term, limit=1024)
        scope = _plain_text(evidence.get("scope") or "unknown scope")
        reason = _plain_text(evidence.get("reason") or "criteria unknown", limit=34000)
        note = f"{summary} · {external} · {reason} · {scope}"
        url = evidence.get("url") or url
    else:
        note = "Legacy discovery · criteria unknown"
    if isinstance(url, str) and validate_url(url):
        note += " · <" + quote(url, safe=":/?&=%#+.,~-_") + ">"
    if isinstance(saved.get("radar_supplier"), dict):
        current = saved["radar_supplier"]
        note += " · Current input · " + _plain_text(current.get("provider", ""))
        if current.get("version"):
            note += " v" + _plain_text(current["version"])
        note += " · " + _plain_text(current.get("scope", ""))
        link = current.get("url")
        if isinstance(link, str) and validate_url(link):
            note += " · <" + quote(link, safe=":/?&=%#+.,~-_") + ">"
    return term, note


def _warning(notices):
    return ", ".join(sorted({r[0] for r in notices}))


def _quotations(db, ids):
    """Resolve only still-linked selections with the original input and span."""
    from .radar_analysis import retained_cards

    bindings = db.conn.execute(
        """SELECT p.*, m.subscription_id AS accessible
        FROM radar_passages p JOIN briefing_items bi USING(briefing_id,item_id)
        JOIN briefings b ON b.id=p.briefing_id
        LEFT JOIN subscription_items i ON i.id=bi.live_item_id
        LEFT JOIN watchlist_sources m ON m.watchlist_id=b.watchlist_id
          AND m.subscription_id=bi.source_id AND bi.live_item_id=p.item_id
          AND EXISTS (SELECT 1 FROM radar_observations o WHERE o.item_id=p.item_id
                      AND o.source_id=bi.source_id AND o.version=p.version
                      AND (NOT json_valid(i.extracted_data) OR (
                          o.version=coalesce(json_extract(i.extracted_data,'$.radar_supplier.version'),
                              json_extract(i.extracted_data,'$.radar_discovery.version'),o.version)
                          AND o.provider=coalesce(json_extract(i.extracted_data,'$.radar_supplier.provider'),o.provider)
                          AND o.record_id=coalesce(json_extract(i.extracted_data,'$.radar_supplier.record_id'),o.record_id))))
        WHERE p.briefing_id IN (SELECT value FROM json_each(?))
        ORDER BY p.briefing_id,p.item_id,p.start_offset""",
        (json.dumps(ids),),
    ).fetchall()
    cards = retained_cards(
        db, {(r["item_id"], r["job_key"]) for r in bindings if r["accessible"]}
    )
    quotes = {}
    for row in bindings:
        item = row["item_id"]
        lines = quotes.setdefault(row["briefing_id"], [])
        card = cards.get((item, row["job_key"]))
        passage = card.passage(row["field"]) if card else None
        if (
            not row["accessible"]
            or not passage
            or (passage.section, passage.start, passage.end)
            != (row["section"], row["start_offset"], row["end_offset"])
        ):
            missing = f"- [item {item}] · Verification unavailable"
            if missing not in lines:
                lines.append(missing)
            continue
        version = (
            "v" + _plain_text(row["version"]) if row["version"] else "version unknown"
        )
        # Indented code keeps quotation text literal, including Markdown headings.
        text = passage.quote.replace("\n", "\n        ")
        lines.append(
            f"- [item {item}] · {version} · input {row['job_key'][:12]} · {_plain_text(row['field'])} · "
            f"{passage.section} [{passage.start},{passage.end})\n\n        "
            + text
            + "\n"
        )
    return quotes


def _radar_links(db, ids):
    links = {}
    for report, item in db.conn.execute(
        """SELECT DISTINCT bi.briefing_id,bi.item_id
        FROM briefing_items bi JOIN radar_profiles p ON p.source_id=bi.source_id
        WHERE bi.briefing_id IN (SELECT value FROM json_each(?))""",
        (json.dumps(ids),),
    ):
        links.setdefault(report, []).append(item)
    return links


def _warning_lines(db, ids, links) -> dict[int, str]:
    """Describe what changed under each report since it was written."""
    items = list({i for group in links.values() for i in group})
    warnings = {key: _warning(value) for key, value in notices_for(db, items).items()}
    revised = {
        tuple(r)
        for r in db.conn.execute(
            """SELECT DISTINCT bi.briefing_id, bi.item_id
        FROM briefing_items bi JOIN briefings b ON b.id=bi.briefing_id
        JOIN radar_evidence e ON e.item_id=bi.item_id
        WHERE e.change_item IS NOT NULL AND julianday(e.retrieved)>=julianday(b.created_at)
        AND bi.briefing_id IN (SELECT value FROM json_each(?))""",
            (json.dumps(ids),),
        )
    }
    lines = {}
    for report, linked in links.items():
        details = []
        for item in sorted(linked):
            reason = warnings.get(item)
            if not reason and (report, item) in revised:
                reason = "revised evidence"
            if reason:
                details.append(f"[item {item}] {reason}")
        if details:
            lines[report] = _HISTORICAL + ", ".join(details)
    return lines


def same_report(source, copy) -> bool:
    """Match a copy to its report, with or without a warning line above it."""
    body, kept = source.get("body_markdown"), copy.get("body_markdown")
    return body == kept or bool(
        body
        and kept
        and kept.startswith(_HISTORICAL)
        and kept.partition("\n\n")[2] == body
    )


def with_warning(db, row):
    """Put current notices above a report that leaves the Reports view."""
    if not row or row.get("status") != "complete":
        return row
    ids = [row["id"]]
    line = _warning_lines(db, ids, _radar_links(db, ids)).get(row["id"])
    if not line:
        return row
    return dict(row, body_markdown=f"{line}\n\n{row.get('body_markdown') or ''}")


def reports_with_warnings(db, rows):
    """Overlay current warnings on historical reports without altering storage."""
    ids = [row["id"] for row in rows if row.get("status") == "complete"]
    if not ids:
        return rows
    links = _radar_links(db, ids)
    with db.transaction():
        quotes = _quotations(db, ids)
    warnings = _warning_lines(db, ids, links)
    result = []
    for row in rows:
        body = row.get("body_markdown") or ""
        if (
            row["id"] in links
            or row["id"] in quotes
            or body.startswith(("## Unverified model interpretation", _WITHHELD))
        ):
            row = dict(row, _radar_preview_owner=id(db))
            if not body.startswith((_NARRATIVE + "\n\n", _WITHHELD + "\n\n")):
                # Older bodies mix model prose with attribution. No delimiter
                # inside that text can authenticate a heading retrospectively.
                row = dict(row, body_markdown=_literal_narrative(body))
            elif _COMPARISONS in body:
                from .radar_pairs import briefing_reviews

                before, _, tail = body.partition(_COMPARISONS)
                saved, separator, overflow = tail.partition("\n\n---\n\n")
                current = briefing_reviews(db, links.get(row["id"], []))
                if saved != current:
                    row = dict(
                        row,
                        body_markdown=before
                        + _COMPARISONS
                        + "Review changed or unavailable."
                        + separator
                        + overflow,
                    )
        if line := warnings.get(row["id"]):
            row = dict(
                row, body_markdown=line + "\n\n" + (row.get("body_markdown") or "")
            )
        if lines := quotes.get(row["id"]):
            row = dict(
                row,
                body_markdown=(row.get("body_markdown") or "")
                + "\n\n## Exact quotations · model-assigned fields\n\n"
                + "\n".join(lines),
            )
        result.append(row)
    return result


def report_with_warnings(db, row):
    """Resolve one stored Reports preview on the database worker."""
    return reports_with_warnings(db, [row])[0] if row else row


async def refresh_for_export(db, preview: Mapping[str, Any]) -> Mapping[str, Any]:
    """Resolve a Radar preview again after the save dialog, before serializing it."""
    from .briefing_export import BriefingExportError

    if "_radar_preview_owner" not in preview:
        return preview

    def resolve():
        if id(db) != preview["_radar_preview_owner"]:
            return None
        with db.artifact_read_snapshot():
            row = db.get_briefing(preview["id"])
            if (
                not row
                or row["status"] != "complete"
                or any(row[k] != preview[k] for k in ("watchlist_id", "created_at"))
            ):
                return None
            return report_with_warnings(db, row)

    try:
        current = await run_db_off_loop(db, resolve)
    except Exception as exc:  # Never fall back to cached private passages.
        raise BriefingExportError(
            "Cannot verify report access. Reopen the report."
        ) from exc
    if current is None:
        raise BriefingExportError("Report changed or unavailable. Reopen the report.")
    return dict(current, watchlist_name=preview.get("watchlist_name"))


def recheck(db, items, body):
    """Withhold the whole model narrative when attribution can no longer be trusted."""
    selected = {i["item_id"]: i for i in items if "radar_input" in i}
    if not selected:
        return body
    current = notices_for(db, list(selected))
    inputs = {
        r[0]: fingerprint(r[1], r[2])
        for r in db.conn.execute(
            "SELECT id,title,content FROM subscription_items WHERE id IN (SELECT value FROM json_each(?))",
            (json.dumps(list(selected)),),
        )
    }
    changed = False
    for key, item in selected.items():
        warning = _warning(current.get(key, ()))
        if inputs.get(key) != item["radar_input"]:
            warning = warning or "revised evidence"
        if warning != item.get("editorial", ""):
            item["editorial"] = warning or "changed evidence"
            changed = True
    return _WITHHELD if changed else body


def _discovery_keys(items, groups, notices):
    """Match an unknown version only when the selected evidence is unambiguous."""
    versions = defaultdict(set)
    matching = defaultdict(set)
    rows = {}
    for item in items:
        key = item["item_id"]
        if key not in groups:
            continue
        work, version, _ = groups[key]
        scope = (work, _warning(notices.get(key, ())))
        text = (item.get("content") or "").strip()
        digest = fingerprint("", text) if text else None
        rows[key] = (scope, version, digest)
        if version:
            versions[scope].add(version)
            if digest:
                matching[scope, digest].add(version)

    # Resolve the version first, then allow title-only rows to share a single
    # available abstract. Neither decision depends on arrival or queue order.
    abstracts = defaultdict(set)
    for key, (scope, version, digest) in rows.items():
        if not version:
            candidates = matching.get((scope, digest)) or versions[scope]
            version = next(iter(candidates)) if len(candidates) == 1 else ""
            rows[key] = (scope, version, digest)
        if digest:
            abstracts[scope, version].add(digest)
    for key, (scope, version, digest) in rows.items():
        if not digest and len(abstracts[scope, version]) == 1:
            rows[key] = (scope, version, next(iter(abstracts[scope, version])))
    return rows


def annotate(db, watchlist_id: int, items: list[dict]) -> None:
    """Snapshot evidence scope and collection gaps in the existing DB worker."""
    if not items:
        return
    item_ids = [item["item_id"] for item in items]
    coverage = coverage_by_source(db, watchlist_id)
    if not coverage:
        return
    gaps = [
        receipt.describe(sid)
        for sid, receipt in coverage.items()
        if not receipt.complete
    ]
    if gaps:
        items[0]["coverage_warning"] = True
        items[0]["coverage_details"] = gaps
    if any(receipt.state == "conflict" for receipt in coverage.values()):
        items[0]["identifier_conflict"] = True
    # Recovery applies to the source, including event rows that have no
    # observation of their own. Keep the selection snapshot through dispatch.
    radar_ids = [
        row[0]
        for row in db.conn.execute(
            """SELECT i.id FROM subscription_items i
            JOIN radar_profiles p ON p.source_id=i.subscription_id
            WHERE i.id IN (SELECT value FROM json_each(?))""",
            (json.dumps(item_ids),),
        )
    ]
    if not radar_ids:
        return
    events = {}
    revisions = {}
    for key, kind, provider, target, link, work, version, abstract in db.conn.execute(
        """WITH chosen AS (SELECT value FROM json_each(?))
        SELECT e.change_item,'revision',e.provider,'item ' || e.item_id,e.url,
               a.work_id,e.version,e.abstract
        FROM radar_evidence e LEFT JOIN radar_aliases a USING(provider,record_id)
        WHERE e.change_item IN chosen
        UNION SELECT item_id,kind,provider,target,url,NULL,NULL,NULL FROM radar_events
        WHERE item_id IN chosen AND kind IN ('correction','retraction')""",
        (json.dumps(radar_ids),),
    ):
        origin = (
            f"{_plain_text(provider)} · {_plain_text(kind)} · {_plain_text(target)}"
        )
        if kind == "revision" and work is not None and abstract.strip():
            if version:
                origin += " · v" + _plain_text(version)
            revisions.setdefault(key, {})[
                (work, version, fingerprint("", abstract))
            ] = abstract
        if link and validate_url(link):
            origin += " · <" + quote(link, safe=":/?&=%#+.,~-_") + ">"
        events.setdefault(key, []).append(origin)
    groups = {}
    snapshots = {}
    for row in db.conn.execute(
        """SELECT o.item_id,a.work_id,o.version,i.extracted_data,s.name,o.url,o.provider
        FROM radar_observations o JOIN radar_aliases a USING(provider,record_id)
        JOIN subscription_items i ON i.id=o.item_id
        JOIN subscriptions s ON s.id=o.source_id
        WHERE o.item_id IN (SELECT value FROM json_each(?))""",
        (json.dumps(item_ids),),
    ):
        term, note = discovery_note(row[3], label=row[4], url=row[5])
        snapshots.setdefault(row[0], set()).add(note)
        if not row[5] or not validate_url(row[5]):
            link = ""
        else:
            link = "<" + quote(row[5], safe=":/?&=%#+.,~-_") + ">"
        if link and link not in note:
            version = f" v{_plain_text(row[2])}" if row[2] else ""
            snapshots[row[0]].add(f"{_plain_text(row[6])}{version} · {link}")
        if row[2] or row[0] not in groups:
            groups[row[0]] = (row[1], supplier(row[3]).get("version", row[2]), term)
    from .radar_analysis import cards_with_notices

    keys = {}
    cards, notices = cards_with_notices(db, radar_ids, keys=keys)
    discovery_keys = _discovery_keys(items, groups, notices)
    leaders = {}
    revision_leaders = {}
    for item in items:
        if item["item_id"] not in radar_ids:
            continue
        item["radar_input"] = fingerprint(item.get("title"), item.get("content"))
        warning = _warning(notices.get(item["item_id"], ()))
        if warning:
            item["editorial"] = warning
        data = groups.get(item["item_id"])
        if item["item_id"] in events or not data:
            item["radar_event"] = events.get(
                item["item_id"], ["Academic source update"]
            )
        if not data:
            # Briefing selection already puts queued items first. Keep every link
            # and receipt, collapsing only unambiguous, matching prompt excerpts.
            changes = revisions.get(item["item_id"], {})
            if not warning and len(changes) == 1:
                change, abstract = next(iter(changes.items()))
                leader = revision_leaders.setdefault(change, item)
                leader.setdefault("revision_sources", {})[item["item_id"]] = item[
                    "radar_event"
                ]
                if leader is item:
                    leader["radar_excerpt"] = {"content": abstract}
                else:
                    item["duplicate_evidence"] = True
            continue
        _, version, term = data
        leader = leaders.setdefault(discovery_keys[item["item_id"]], item)
        card = cards.get(item["item_id"])
        if card and card.passages:
            item["passages"] = [
                (field, keys[item["item_id"]], version or "", p.section, p.start, p.end)
                for field, p in card.passages.items()
            ]
        if card and card.passages and "card" not in leader:
            # Keep deterministic item linkage when a duplicate supplied the abstract.
            leader["card"] = f"Evidence for [item {item['item_id']}]\n" + card.render(
                reported_only=True
            ).replace("[item ", "(item ")
        if leader is not item:
            item["duplicate_evidence"] = True
            if (
                not leader.get("content")
                and item.get("content")
                and "radar_excerpt" not in leader
            ):
                # Preserve the queued title and its own input fingerprint.
                leader["radar_excerpt"] = {
                    "item_id": item["item_id"],
                    "url": item.get("url"),
                    "content": item["content"],
                }
        leader.setdefault("matches", {})[item["item_id"]] = term
        leader.setdefault("discovery_notes", {})[item["item_id"]] = sorted(
            snapshots[item["item_id"]]
        )


def evidence_note(item: dict) -> str:
    scope = "abstract" if item.get("content") else "title only"
    matches = ", ".join(f"{term} [item {key}]" for key, term in item["matches"].items())
    if excerpt := item.get("radar_excerpt"):
        return f"Matched {matches} · Abstract supplied by [item {excerpt['item_id']}]"
    return f"Matched {matches} · Evidence from {scope}"


def finalize(body: str, items: list[dict], pattern: re.Pattern) -> str:
    """Retain only in-selection citation IDs and append deterministic provenance."""
    notes = []
    for item in items:
        notes.extend(item.get("coverage_details", ()))
        for event in item.get("radar_event", ()):
            notes.append(f"[item {item['item_id']}] · {event}")
        if item.get("editorial"):
            notes.append(
                f"Editorial warning · {item['editorial']} [item {item['item_id']}] · findings withheld."
            )
        if item.get("matches"):
            title = _plain_text(item.get("title") or "") or "Untitled"
            notes.append(f"{title} · {evidence_note(item)}")
            for key, details in item.get("discovery_notes", {}).items():
                notes.extend(f"[item {key}] · {note}" for note in details)
    warning = any(item.get("coverage_warning") for item in items)
    if not notes and not warning:
        return body
    allowed = {str(item["item_id"]) for item in items}
    body = pattern.sub(
        lambda m: m[0] if m[1] in allowed else "(unverified citation)", body
    )
    if any(item.get("identifier_conflict") for item in items):
        notes.insert(
            0,
            "Coverage incomplete. Review identifier conflicts in Runs → Radar analysis.",
        )
    elif warning:
        notes.insert(0, "Coverage incomplete. Review provider checks in Runs.")
    if body != _WITHHELD and any("radar_input" in item for item in items):
        body = _literal_narrative(body)
    return (
        body + "\n\n## Research evidence\n\n" + "\n".join("- " + note for note in notes)
    )
