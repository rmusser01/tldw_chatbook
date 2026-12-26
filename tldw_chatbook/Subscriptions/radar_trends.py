"""Discovery trends over three complete UTC periods of one local watch."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from itertools import combinations
from typing import TYPE_CHECKING

from ..Utils.input_validation import validate_text_input

if TYPE_CHECKING:
    from ..DB.Subscriptions_DB import SubscriptionsDB

MIN_WORKS = 5
MIN_HITS = 3
ONE_DAY = timedelta(days=1)


def record_day(conn, source, profile, previous, progress, now, *, conflicts=0) -> None:
    """Write coverage in the cursor transaction. A retry cannot erase a catch-up."""
    today = now.date()
    # Preserve the historical one-day default for unchanged adapters.
    # Crossref switched from publication to deposit dates, a new scope.
    legacy = profile.overlap_days == 1 and "crossref" not in profile.providers
    # The page size decides how a check reads its results, not which ones match.
    # Its default keeps the scope that existing watches already saved.
    default = type(profile).model_fields["limit"].default
    settings = profile.model_copy(update={"limit": default}).model_dump_json(
        exclude={"overlap_days"} if legacy else None
    )
    scope = hashlib.sha256(settings.encode()).hexdigest()
    complete = not conflicts and all(
        p in progress
        and progress[p].state == "complete"
        and not progress[p].skipped
        and progress[p].end == today
        for p in profile.providers
    )
    # A reset loses the prior bound even for a one-day lookback.
    backfill = any(w.state == "unreadable" for w in progress.values())
    for provider in profile.providers:
        old = previous.get(provider)
        if not old or not old.through:
            backfill |= profile.lookback_days > 1
        elif old.through < today - ONE_DAY:
            backfill = True
        if provider in progress and progress[provider].end < today:
            backfill = True
    conn.execute(
        """INSERT INTO radar_days(source_id,day,scope,complete,backfill)
        VALUES(?,?,?,?,?) ON CONFLICT(source_id,day) DO UPDATE SET
        complete=excluded.complete,backfill=MAX(backfill,excluded.backfill),
        scope=CASE WHEN scope=excluded.scope THEN scope ELSE 'mixed' END""",
        (source, today.isoformat(), scope, complete, backfill),
    )


@dataclass(frozen=True)
class Paper:
    item_id: int
    title: str
    url: str
    day: str


@dataclass(frozen=True)
class Trend:
    label: str
    text: str
    counts: tuple[int, ...]
    totals: tuple[int, ...]
    period_papers: tuple[tuple[Paper, ...], ...]

    @property
    def papers(self) -> tuple[Paper, ...]:
        return self.period_papers[-1]


def _summary(counts, totals, overlap, issues):
    a, b, c = counts
    delta = f"Δ {c - b:+d} works"
    if issues:
        return f"{delta} · comparison withheld ({', '.join(issues)})"
    x, y, z = (count / total for count, total in zip(counts, totals, strict=True))
    shares = " → ".join(f"{v:.1%}" for v in (x, y, z))
    if overlap is not None:
        label = "co-occurrence"
        if b >= MIN_HITS and z > y and overlap[2] > overlap[1]:
            label = "convergence (rising joint share and overlap)"
    elif b == 0 and c >= MIN_HITS:
        label = "emerging"
    elif b < MIN_HITS:
        label = "too few works for a direction"
    elif z < y:
        label = "declining"
    elif z > y and z - y > max(0, y - x) + 1e-10:
        label = "accelerating" if y > x else "growing"
    else:
        label = "growing" if z > y else "stable"
    change = (
        "relative change withheld · small baseline"
        if b < MIN_HITS
        else f"relative share change {(z - y) / y:+.1%}"
    )
    return f"{label} · {shares} · {delta} · {change}"


def report(
    db: SubscriptionsDB,
    source: int,
    topics: list[str],
    *,
    days: int = 7,
    end: date | None = None,
) -> list[Trend]:
    """Compare equal discovery periods including end, defaulting to yesterday UTC."""
    end = end or datetime.now(UTC).date() - ONE_DAY
    if not 1 <= days <= 365 or not 1 <= len(topics) <= 5:
        raise ValueError("Choose one to five topics and a period of 1–365 days")
    names = list(dict.fromkeys(t.strip().casefold() for t in topics))
    if any(
        not t or not t.isprintable() or not validate_text_input(t, 80) for t in names
    ):
        raise ValueError("Invalid topic")
    patterns = {t: re.compile(r"(?<!\w)" + re.escape(t) + r"(?!\w)") for t in names}
    groups = [(t,) for t in names] + list(combinations(names, 2))
    start = end - timedelta(days=3 * days - 1)
    matches = {key: [[], [], []] for key in groups}
    totals = [0, 0, 0]
    missing = False
    with db.transaction() as conn:
        records = conn.execute(
            """SELECT scope,complete,backfill FROM radar_days
            WHERE source_id=? AND day BETWEEN ? AND ?""",
            (source, start.isoformat(), end.isoformat()),
        ).fetchall()
        # Collapse aliases and versions BEFORE filtering dates. A later version
        # of a work discovered before this report must not count as new.
        for row in conn.execute(
            """WITH first_seen AS (
            SELECT a.work_id,MIN(o.item_id) AS id FROM radar_observations o
            JOIN radar_aliases a USING(provider,record_id)
            WHERE o.source_id=:source AND o.item_id IS NOT NULL GROUP BY a.work_id),
            discoveries AS (
              SELECT i.id,i.created_at,i.run_id FROM first_seen JOIN subscription_items i USING(id)
              WHERE i.created_at>=:start AND i.created_at<:stop),
            receipts AS (
              SELECT e.item_id,MIN(e.rowid) AS receipt FROM radar_evidence e
              JOIN discoveries d ON d.id=e.item_id AND d.run_id=e.run_id
              WHERE e.source_id=:source GROUP BY e.item_id)
            SELECT d.id,e.title,e.url,e.abstract AS content,substr(d.created_at,1,10) AS day
            FROM discoveries d LEFT JOIN receipts r ON r.item_id=d.id
            LEFT JOIN radar_evidence e ON e.rowid=r.receipt
            ORDER BY d.created_at,d.id""",
            dict(
                source=source, start=start.isoformat(), stop=(end + ONE_DAY).isoformat()
            ),
        ):
            period = (date.fromisoformat(row["day"]) - start).days // days
            totals[period] += 1
            if row["title"] is None:
                missing = True
                continue
            text = f"{row['title']} {row['content'] or ''}".casefold()
            hits = {t for t, p in patterns.items() if p.search(text)}
            paper = Paper(row["id"], row["title"], row["url"], row["day"])
            for key in groups:
                if hits.issuperset(key):
                    matches[key][period].append(paper)
    issues = ["discovery evidence unavailable"] if missing else []
    if len(records) != days * 3 or not all(r["complete"] for r in records):
        issues.append("incomplete coverage")
    if any(r["backfill"] for r in records):
        issues.append("backfill")
    scopes = {r["scope"] for r in records}
    if len(scopes) > 1 or "mixed" in scopes:
        issues.append("provider or search scope changed")
    if min(totals) < MIN_WORKS:
        issues.append("empty period" if not min(totals) else "fewer than five works")
    periods = " → ".join(
        f"{start + timedelta(days=days * i)}…{start + timedelta(days=days * (i + 1) - 1)}"
        for i in range(3)
    )
    results = []
    for key, windows in matches.items():
        counts = tuple(map(len, windows))
        fractions = " → ".join(f"{n}/{d}" for n, d in zip(counts, totals, strict=True))
        label = " + ".join(key)
        overlap = None
        if len(key) > 1:
            label = "Co-occurrence · " + label
            # Condition on the union too. A larger topic can raise the joint
            # count even while the overlap between the topics shrinks.
            overlap = [
                count
                / max(
                    1, len(matches[(key[0],)][i]) + len(matches[(key[1],)][i]) - count
                )
                for i, count in enumerate(counts)
            ]
        summary = (
            f"partial counts · comparison withheld ({', '.join(issues)})"
            if missing
            else _summary(counts, totals, overlap, issues)
        )
        examples = " · ".join(f"#{w[0].item_id} {w[0].title}" for w in windows if w)
        text = f"{label} · {periods}\n{fractions} · {summary}\n{examples}"
        results.append(
            Trend(label, text, counts, tuple(totals), tuple(tuple(w) for w in windows))
        )
    return results
