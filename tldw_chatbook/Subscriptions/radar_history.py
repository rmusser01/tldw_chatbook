"""Explicit publication links and editorial receipts for local Research Radar."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from datetime import date

from ..DB.research_radar import Publication
from .item_persist import persist_subscription_item


def _date(parts: list | tuple) -> str | None:
    if not isinstance(parts, (list, tuple)) or not parts or not parts[0]:
        return None
    try:
        if len(parts) == 3:
            return date(*parts).isoformat()
        return "-".join(f"{int(n):02d}" for n in parts[:2])
    except (TypeError, ValueError, OverflowError):
        return None


def _links(raw: dict, paper: Publication):
    if paper.provider == "openalex" and raw.get("retracted") is True:
        yield "retraction", paper.doi, str(raw.get("updated") or "")[:10] or None
    if not paper.doi:
        return
    if paper.provider == "arxiv" and raw.get("journal_doi"):
        journal = Publication.normalize_doi(raw["journal_doi"])
        if journal and journal != paper.doi:
            yield "preprint", journal, None
    if paper.provider != "crossref":
        return
    for key, kind in (
        ("is-preprint-of", "preprint"),
        ("has-preprint", "published"),
        ("is-version-of", "revision"),
    ):
        for link in raw.get("relations", {}).get(key, []):
            if link.get("id-type") == "doi":
                yield kind, link.get("id"), _date(raw.get("issued", []))
    for link in raw.get("updates", []):
        kind = link.get("type")
        if kind in ("retraction", "correction", "erratum", "corrigendum"):
            parts = (link.get("updated") or {}).get("date-parts") or [
                raw.get("issued", [])
            ]
            yield (
                "retraction" if kind == "retraction" else "correction",
                link.get("DOI"),
                _date(parts[0] if isinstance(parts, (list, tuple)) else []),
            )


def _retraction_key(conn, source, paper):
    """Resolve an OpenAlex self-notice without inferring a DOI or merging records."""
    alias = f"openalex:{paper.record_id}"
    row = conn.execute(
        """SELECT w.doi FROM radar_observations o
        JOIN radar_aliases a USING(provider,record_id)
        JOIN radar_works w ON w.id=a.work_id
        WHERE o.source_id=? AND o.provider='openalex' AND o.record_id=?
        AND o.item_id IS NOT NULL LIMIT 1""",
        (source, paper.record_id),
    ).fetchone()
    if not row:
        return paper.doi
    if row[0] and paper.doi and row[0] != paper.doi:
        return None
    if (
        not row[0]
        or conn.execute(
            "SELECT 1 FROM radar_events WHERE source_id=? AND origin=? AND target=? AND kind='retraction'",
            (source, alias, alias),
        ).fetchone()
    ):
        return alias
    return row[0]


def _known_target(conn, source, paper, target):
    """Only an existing unambiguous target can bypass discovery filters."""
    return (
        conn.execute(
            """SELECT 1 FROM radar_works w
        JOIN radar_aliases a ON a.work_id=w.id
        JOIN radar_observations o USING(provider,record_id)
        WHERE (w.doi=:target OR a.provider || ':' || a.record_id=:target)
        AND o.source_id=:source AND o.item_id IS NOT NULL
        AND NOT EXISTS (
            SELECT 1 FROM radar_aliases x JOIN radar_works y ON y.id=x.work_id
            WHERE x.provider=:provider AND x.record_id=:record AND y.doi<>:origin)
        AND NOT EXISTS (
            SELECT 1 FROM radar_conflicts c WHERE c.source_id=:source
            AND (c.doi=:target OR (c.provider=a.provider AND c.record_id=a.record_id)
                 OR (c.provider=:provider AND c.record_id=:record)))
        LIMIT 1""",
            dict(
                target=target,
                source=source,
                provider=paper.provider,
                record=paper.record_id,
                origin=paper.doi,
            ),
        ).fetchone()
        is not None
    )


def record_events(
    conn,
    source: int,
    paper: Publication,
    raw: dict,
    item_id: int | None,
    run: int,
    now,
    *,
    new_item: bool,
) -> int:
    """Join the collection commit. An initial notice can be its own reader item."""
    count = 0
    if item_id is None and not (raw.get("abstract") or "").strip():
        # A missing abstract can itself remove the required search term. Only
        # mark a previously admitted, unambiguous record. Keep excluded text out.
        previous = conn.execute(
            """SELECT item_id,url FROM radar_evidence WHERE source_id=? AND provider=?
               AND record_id=? AND version=? AND length(trim(abstract))>0
               ORDER BY run_id DESC LIMIT 1""",
            (source, paper.provider, paper.record_id, paper.version),
        ).fetchone()
        if previous and _known_target(
            conn, source, paper, f"{paper.provider}:{paper.record_id}"
        ):
            redacted = paper.model_copy(
                update={"title": "Filtered record", "url": previous["url"]}
            )
            record_evidence(conn, source, redacted, {}, previous["item_id"], run, now)
    for kind, target, stamp in _links(raw, paper):
        try:
            if paper.provider == "openalex" and kind == "retraction":
                origin = target = _retraction_key(conn, source, paper)
            else:
                origin = paper.doi
                target = Publication.normalize_doi(target)
            if stamp and len(stamp) == 10:
                date.fromisoformat(stamp)
        except (TypeError, ValueError, AttributeError):
            continue
        if not origin or not target:
            continue
        if item_id is None and (
            kind not in ("retraction", "correction")
            or not _known_target(conn, source, paper, target)
        ):
            continue
        key = (source, origin, target, kind)
        inserted = conn.execute(
            """INSERT INTO radar_events
            (source_id,origin,target,kind,provider,event_date,url,item_id)
            VALUES (?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING""",
            (*key, paper.provider, stamp, paper.url, item_id),
        )
        if not inserted.rowcount or kind not in ("retraction", "correction"):
            continue
        if new_item and origin != target:
            conn.execute(
                "UPDATE subscription_items SET title=? WHERE id=?",
                (f"{kind.title()} · {paper.title}", item_id),
            )
            continue
        notice = persist_subscription_item(
            conn,
            source,
            {
                "url": paper.url,
                "title": f"{kind.title()} · {paper.title if item_id else target}",
                "content": f"{kind.title()} affecting {target}",
                "published_date": stamp,
                "content_kind": "article",
                "content_format": "text",
                "content_hash": hashlib.sha256(repr(key).encode()).hexdigest(),
            },
            run,
            now.isoformat(),
        )
        conn.execute(
            "UPDATE radar_events SET item_id=? WHERE source_id=? AND origin=? AND target=? AND kind=?",
            (notice, *key),
        )
        count += 1
    return count


def notices_for(db, items: list[int]) -> dict[int, tuple]:
    """Resolve editorial targets, superseding versions and stale revision excerpts."""
    grouped = {}
    for row in db.conn.execute(
        """WITH chosen AS (SELECT value FROM json_each(?)),
        -- A correction or retraction names a public identifier, so it applies to
        -- that paper in every watch. Other links stay with the watch that saw them.
        editorial AS MATERIALIZED (
            SELECT kind,origin,target,event_date,url FROM radar_events
            WHERE kind IN ('correction','retraction')
        ),
        revisions AS (
            SELECT change_item,item_id,source_id,provider,record_id,version,run_id,url
            FROM radar_evidence WHERE change_item IN chosen
        ),
        selected(id,original) AS (
            SELECT value,value FROM chosen
            UNION SELECT change_item,item_id FROM revisions
        ), seed AS (
        SELECT i.id AS item_id,o.source_id,o.provider,o.record_id,o.version,w.doi
        FROM selected i JOIN radar_observations o ON o.item_id=i.original
        JOIN radar_aliases a USING(provider,record_id) JOIN radar_works w ON w.id=a.work_id
        )
        SELECT s.item_id,e.kind,e.origin,e.target,e.event_date,e.url FROM seed s
        JOIN radar_events e ON e.source_id=s.source_id
        AND e.target IN (s.doi,s.provider || ':' || s.record_id)
        WHERE e.kind='revision'
        UNION SELECT s.item_id,e.kind,e.origin,e.target,e.event_date,e.url FROM seed s
        JOIN editorial e ON e.target IN (s.doi,s.provider || ':' || s.record_id)
        UNION SELECT item_id,kind,origin,target,event_date,url FROM radar_events
        WHERE item_id IN chosen AND kind IN ('correction','retraction')
        UNION SELECT s.item_id,'superseded',s.version,n.version,n.observed_at,n.url FROM seed s
        JOIN radar_observations n USING(source_id,provider,record_id)
        WHERE s.version<>'' AND CAST(n.version AS INTEGER)>CAST(s.version AS INTEGER)
        -- Only substantive changes have a change_item. Compare the latest event
        -- on each supplying record, even when several receipts share one excerpt.
        UNION SELECT r.change_item,'revised evidence',r.provider,r.record_id,NULL,r.url
        FROM revisions r WHERE r.change_item <> (
            SELECT n.change_item FROM radar_evidence n
            WHERE n.source_id=r.source_id AND n.provider=r.provider
              AND n.record_id=r.record_id AND n.version=r.version
              AND n.run_id>r.run_id AND n.change_item IS NOT NULL
            ORDER BY n.run_id DESC LIMIT 1
        )
        UNION SELECT s.id,'abstract unavailable','','',NULL,i.url
        FROM selected s JOIN subscription_items i ON i.id=s.original
        WHERE CASE WHEN json_valid(i.extracted_data)
                   THEN json_extract(i.extracted_data,'$.radar_supplier.scope') END='abstract unavailable'
        ORDER BY 1,2,3,4,5,6""",
        (json.dumps(items),),
    ):
        grouped.setdefault(row[0], []).append(tuple(row[1:]))
    return {key: tuple(rows) for key, rows in grouped.items()}


def fingerprint(title: str, abstract: str) -> str:
    """Ignore whitespace and Unicode composition while preserving numbers and signs."""
    fields = [
        " ".join(unicodedata.normalize("NFC", text or "").split())
        for text in (title, abstract)
    ]
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest()


def supplier(data: str | None) -> dict:
    """Resolve the current input owner, falling back to pre-binding discovery metadata."""
    try:
        saved = json.loads(data or "{}")
    except (TypeError, ValueError):
        return {}
    if not isinstance(saved, dict):
        return {}
    bound = saved.get("radar_supplier") or saved.get("radar_discovery")
    return bound if isinstance(bound, dict) else {}


def _bind_input(conn, item, paper, abstract):
    """Only the supplying record can revise text. Prefer an abstract to a title alone."""
    title, content, data = conn.execute(
        "SELECT title,content,extracted_data FROM subscription_items WHERE id=?",
        (item,),
    ).fetchone()
    owner = supplier(data)
    if not (abstract.strip() and not (content or "").strip()):
        if (
            owner.get("provider") != paper.provider
            or owner.get("version") != paper.version
        ):
            return
        record = owner.get("record_id")
        if record is None and owner.get("url") != paper.url:
            # Older discovery snapshots recorded only a link. Require a matching receipt.
            if not conn.execute(
                """SELECT 1 FROM radar_evidence WHERE item_id=? AND provider=?
                AND record_id=? AND version=? AND url=?""",
                (
                    item,
                    paper.provider,
                    paper.record_id,
                    paper.version,
                    owner.get("url"),
                ),
            ).fetchone():
                return
        elif record is not None and record != paper.record_id:
            return
    if not abstract and (content or "").strip():
        # Missing metadata cannot replace a supplied text or take credit for its URL.
        if owner.get("scope") != "abstract unavailable":
            conn.execute(
                """UPDATE subscription_items SET extracted_data=
                json_set(extracted_data,'$.radar_supplier',json(?)) WHERE id=?""",
                (json.dumps(dict(owner, scope="abstract unavailable")), item),
            )
        return
    binding = dict(
        provider=paper.provider,
        record_id=paper.record_id,
        version=paper.version,
        url=paper.url,
        scope="abstract" if abstract else "title only",
    )
    unchanged = fingerprint(title, content) == fingerprint(paper.title, abstract)
    if unchanged and owner == binding:
        return
    conn.execute(
        """UPDATE subscription_items SET title=?,content=?,url=?,
        extracted_data=json_set(extracted_data,'$.radar_supplier',json(?)) WHERE id=?""",
        (
            title if unchanged else paper.title,
            content if unchanged else abstract,
            paper.url,
            json.dumps(binding),
            item,
        ),
    )


def record_evidence(conn, source, paper, raw, item, run, now) -> int:
    """Append the retrieval and issue one reader event for a changed supplying record."""
    abstract = raw.get("abstract") or ""
    if not abstract.strip():
        abstract = ""
    _bind_input(conn, item, paper, abstract)
    digest = fingerprint(paper.title, abstract)
    identity = (source, paper.provider, paper.record_id, paper.version)
    previous = conn.execute(
        """SELECT fingerprint,abstract FROM radar_evidence
        WHERE source_id=? AND provider=? AND record_id=? AND version=?
        AND length(trim(abstract))>0 ORDER BY run_id DESC LIMIT 1""",
        identity,
    ).fetchone()
    change = None
    created = False
    if abstract and previous and previous[0] != digest:
        # Title cleanup alone changes the stored input, without a new reader alert.
        revision = fingerprint("", abstract)
        if fingerprint("", previous[1]) != revision:
            # Resolve the work through live aliases, including late DOI consolidation.
            events = conn.execute(
                """SELECT change_item,abstract FROM radar_evidence
                WHERE source_id=? AND version=? AND change_item IS NOT NULL
                AND (provider,record_id) IN (
                    SELECT provider,record_id FROM radar_aliases WHERE work_id=(
                        SELECT work_id FROM radar_aliases WHERE provider=? AND record_id=?
                    )
                )""",
                (source, paper.version, paper.provider, paper.record_id),
            )
            same = next(
                (row for row in events if fingerprint("", row["abstract"]) == revision),
                None,
            )
            if same:
                change = same[0]
            else:
                change = persist_subscription_item(
                    conn,
                    source,
                    {
                        "title": f"Revised evidence · {paper.title}",
                        "url": paper.url,
                        "content": f"Abstract changed. Review publication history for item {item}.",
                        "content_kind": "article",
                        "content_format": "text",
                        "content_hash": hashlib.sha256(
                            repr((item, revision)).encode()
                        ).hexdigest(),
                    },
                    run,
                    now.isoformat(),
                )
                created = True
    receipt = (item, paper.doi, paper.url, digest, abstract, change)
    recent = [
        tuple(row)
        for row in conn.execute(
            """SELECT rowid,item_id,doi,url,fingerprint,abstract,change_item
            FROM radar_evidence WHERE source_id=? AND provider=? AND record_id=?
            AND version=? ORDER BY run_id DESC LIMIT 2""",
            identity,
        )
    ]
    if change is None and [row[1:] for row in recent] == [receipt, receipt]:
        # Unchanged text keeps its first and latest receipt, not one per check.
        conn.execute("DELETE FROM radar_evidence WHERE rowid=?", (recent[0][0],))
    conn.execute(
        """INSERT INTO radar_evidence
        (source_id,provider,record_id,version,run_id,item_id,retrieved,doi,url,fingerprint,title,abstract,change_item)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            *identity,
            run,
            item,
            now.isoformat(),
            paper.doi,
            paper.url,
            digest,
            paper.title,
            abstract,
            change,
        ),
    )
    return int(created)


def history(db, item_id: int) -> list[dict]:
    """Return only explicitly connected records, retaining each original URL."""
    requested = item_id
    linked = db.conn.execute(
        "SELECT item_id FROM radar_evidence WHERE change_item=?", (item_id,)
    ).fetchone()
    if linked:
        item_id = linked[0]
    rows = db.conn.execute(
        """
        WITH RECURSIVE owner AS (SELECT subscription_id FROM subscription_items WHERE id=?),
        events AS (SELECT * FROM radar_events WHERE source_id IN owner),
        seed(work_id,doi) AS (
          SELECT a.work_id,w.doi FROM radar_observations o JOIN radar_aliases a USING(provider,record_id)
          JOIN radar_works w ON w.id=a.work_id WHERE o.item_id=?
        ), related(doi) AS (
          SELECT doi FROM seed WHERE doi IS NOT NULL
          UNION SELECT provider || ':' || record_id FROM radar_aliases WHERE work_id IN (SELECT work_id FROM seed)
          UNION SELECT target FROM events WHERE item_id=?
          UNION SELECT e.origin FROM events e JOIN related r ON e.target=r.doi
          UNION SELECT e.target FROM events e JOIN related r ON e.origin=r.doi
        )
        SELECT * FROM (SELECT DISTINCT 'record' kind,o.provider,coalesce(i.published_date,o.observed_at) stamp,
            o.title title,o.url url,o.version version,o.item_id item_id
        FROM radar_observations o JOIN radar_aliases a USING(provider,record_id)
        JOIN radar_works w ON w.id=a.work_id LEFT JOIN subscription_items i ON i.id=o.item_id
        WHERE o.source_id IN owner AND (a.work_id IN (SELECT work_id FROM seed) OR w.doi IN related)
        UNION SELECT kind,provider,event_date,origin || ' → ' || target,url,'',item_id
            FROM events WHERE origin IN related)
        ORDER BY (kind='retraction') DESC,stamp DESC LIMIT 200""",
        (item_id, item_id, item_id),
    )
    records = [dict(row) for row in rows]
    receipts = db.conn.execute(
        """SELECT provider,record_id,version,url,title,abstract,retrieved,fingerprint,change_item
        FROM radar_evidence WHERE rowid IN (
          SELECT max(rowid) FROM radar_evidence WHERE item_id=? OR change_item=?
          GROUP BY provider,record_id,version,url,fingerprint,doi,change_item
        ) ORDER BY run_id DESC LIMIT 100""",
        (item_id, requested),
    )
    observed = False
    for r in receipts:
        observed = True
        text = (
            r["abstract"]
            if r["abstract"].strip()
            else "Abstract unavailable at retrieval."
        )
        records.append(
            dict(
                kind="revision" if r["change_item"] else "retrieval",
                provider=r["provider"],
                version=r["version"],
                url=r["url"],
                stamp=r["retrieved"],
                item_id=item_id,
                title=f"{r['record_id']} · {r['fingerprint']}\n{r['title']}\n{text}",
            )
        )
    if not observed:
        for record in records:
            if record["kind"] == "record":
                record["title"] += " · retrieval fingerprint unknown"
    return records
