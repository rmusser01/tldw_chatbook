"""A bounded academic check under the Watchlists source claim (ADR-418)."""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from email.utils import format_datetime, parsedate_to_datetime
from itertools import groupby
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from ..DB.research_radar import RadarStore, SavedProfile
from ..Research_Interop.radar import (
    DATE_BASIS,
    DATE_LIMITS,
    PAGE_DEPTH,
    PAGE_RECOVERY,
    ProviderPage,
    RadarProfile,
    checked_page,
    page_key,
    preview_pages,
    provider_dates,
)
from ..runtime_policy.types import PolicyDeniedError
from .db_offload import run_db_off_loop
from .item_persist import persist_subscription_item
from .radar_history import record_events, record_evidence
from .radar_trends import record_day
from .watchlist_bundle_service import WatchlistBundleService
from .watchlist_failure import _bounded_retry_after


# Offset pages only add up while the provider's total holds still, so read a
# window in one check where possible instead of one page per check interval.
PAGES_PER_CHECK = 10
# arXiv asks clients to leave three seconds between requests.
PAGE_PAUSE = 3.0
# A malformed record gets this many checks to be corrected before it is skipped.
INVALID_CHECKS = 3


def now_utc() -> datetime:
    return datetime.now(UTC)


class Window(BaseModel):
    """Last complete bound plus any unconsumed page, never provider payloads."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)
    start: date
    end: date
    page: int = Field(default=1, ge=1)
    through: date | None = None
    state: Literal[
        "complete",
        "failed",
        "rate_limited",
        "truncated",
        "stale",
        "conflict",
        "short_page",
        "provider_error",
        "invalid_record",
        "outside_window",
        "inconsistent_page",
        "expired",
        "unreadable",
        "page_limit",
        "transient",
    ] = "complete"
    checked_at: AwareDatetime | None = None
    basis: Literal["submission", "publication", "update"] | None = None
    first_seen: AwareDatetime | None = None
    provider_dates: list[date] = Field(default_factory=list, max_length=2)
    replayed: bool = False
    failures: int = Field(default=0, ge=0, le=8)
    retry: AwareDatetime | None = None
    count: int = Field(default=0, ge=0)
    skipped: int = Field(default=0, ge=0)
    skip_invalid: bool = False
    expected_total: int | None = Field(default=None, ge=0)
    seen: list[str] = Field(default_factory=list)

    def receipt(self) -> dict:
        """Continuation evidence is private to the current cursor."""
        return self.model_dump(
            mode="json", exclude={"seen", "expected_total", "skip_invalid"}
        )

    def restart_pages(self) -> None:
        self.page = 1
        self.expected_total = None
        self.seen = []

    def narrow(self) -> None:
        """Halve a window whose total keeps moving, so fewer pages must agree.

        The end stays past the last complete date, so each success advances.
        """
        floor = self.start
        if self.through:
            floor = max(floor, self.through + timedelta(days=1))
        middle = self.start + (self.end - self.start) // 2
        self.end = min(self.end, max(floor, middle))


def _retry_at(page: ProviderPage, now: datetime, failures: int) -> datetime | None:
    """Honor server-style delta seconds and IMF-fixdate under the local retry bound."""
    if page.reason not in ("transient", "rate_limited", "provider_error"):
        return None
    value = page.retry_after
    seconds = _bounded_retry_after(value)
    if seconds is not None:
        return now + timedelta(seconds=seconds)
    if isinstance(value, str) and len(value) <= 128:
        try:
            when = parsedate_to_datetime(value)
            if format_datetime(
                when, usegmt=True
            ) == value and now < when <= now + timedelta(days=1):
                return when
        except (ValueError, TypeError, OverflowError):
            pass
    base = 900 if page.reason == "rate_limited" else 60
    return now + timedelta(seconds=min(3600, base * 2 ** (failures - 1)))


def _provider_dates(page: ProviderPage) -> list[date]:
    dates = set()
    for raw in page.items:
        days = provider_dates(page.provider, raw)
        if days and days[0] == days[1]:
            dates.add(days[0])
    return sorted({min(dates), max(dates)}) if dates else []


def save_watch(
    db,
    name: str,
    profile: RadarProfile,
    *,
    watchlist_id: int | None,
    frequency: int,
    new_list: str = "",
    source: int | None = None,
    revision: int | None = None,
    copy_memberships: tuple[int, ...] | None = None,
    paused: bool = False,
) -> int:
    """Confirm one reviewed profile and membership atomically."""
    store = RadarStore(db)
    bundles = WatchlistBundleService(db)
    with db.transaction(immediate=True) as conn:
        if copy_memberships is not None:
            if (
                source is None
                or len(copy_memberships) < 2
                or store.get(source).revision != revision
                or tuple(bundles.list_watchlists_for_source(source)) != copy_memberships
            ):
                raise ValueError("Shared watch changed. Reopen before copying.")
            source = None
        if source is None:
            source = store.create(name, profile, frequency=frequency, paused=paused)
            if new_list.strip():
                watchlist_id = bundles.create(name=new_list.strip())["id"]
            if not watchlist_id:
                raise ValueError("Choose a Watchlist")
            bundles.add_source(watchlist_id, source)
        else:
            if revision is None:
                raise ValueError("Missing revision")
            store.edit(source, revision, profile, paused=paused, frequency=frequency)
        conn.execute("UPDATE subscriptions SET is_active=1 WHERE id=?", (source,))
        return source


def authorize(policy: Any) -> None:
    """Recurring work requires an explicit local provider policy."""
    if not callable(getattr(policy, "require_allowed", None)):
        raise PermissionError("Local academic policy unavailable")
    try:
        decision = policy.require_allowed(
            action_id="research.search.providers.launch.local"
        )
    except PolicyDeniedError as exc:
        raise PermissionError("Local academic search denied") from exc
    if decision is False or getattr(decision, "allowed", True) is False:
        raise PermissionError("Local academic search denied")


def _read_window(cursor: str, profile: RadarProfile, now: datetime) -> Window | None:
    """Validate stored coverage before using it for display or continuation."""
    try:
        window = Window.model_validate_json(cursor)
    except ValueError:
        return None
    if window.start > window.end or (window.through and window.through > window.end):
        return None
    if window.state == "complete" and window.through != window.end:
        return None
    # Allow a clock rollback across UTC midnight, but never extend or
    # overwrite that receipt until the local date catches up.
    if (window.end - now.date()).days > 1:
        return None
    if window.checked_at is not None:
        # A frozen search cannot have covered dates beyond its check.
        end_day = datetime.combine(window.end, datetime.min.time(), tzinfo=UTC)
        if window.checked_at < end_day or window.checked_at - now > timedelta(days=1):
            return None
    # Both the last proven date and the eventual end of a pending page
    # must support the next overlap and lookback without date overflow.
    if (window.through or window.end) - date.min < timedelta(days=profile.overlap_days):
        return None
    if date.max - window.end < timedelta(days=profile.lookback_days):
        return None
    return window


def _load(db, source: int, now: datetime):
    with db.transaction() as conn:
        store = RadarStore(db)
        saved = store.get(source)
        if saved.profile.unsupported() or not store.authorized(source):
            raise PermissionError("Inactive academic subscription")
        progress = {}
        damaged = set()
        for provider, cursor in conn.execute(
            "SELECT provider,cursor FROM radar_progress WHERE source_id=?", (source,)
        ):
            if provider not in saved.profile.providers:
                continue
            window = _read_window(cursor, saved.profile, now)
            if window is None:
                damaged.add(provider)
            else:
                progress[provider] = window
        return saved, progress, damaged


def _window(profile: RadarProfile, old: Window | None, today: date) -> Window:
    if old and old.state not in ("complete", "stale"):
        return old.model_copy()
    last = old.through if old else None
    start = (
        (last - timedelta(days=profile.overlap_days))
        if last
        else today - timedelta(days=profile.lookback_days - 1)
    )
    end = min(today, last + timedelta(days=profile.lookback_days)) if last else today
    # The overlap reads a skipped record again. It has already had its checks.
    # ponytail: this window skips every invalid record, not only that one. Keep
    # the skipped record's identity if a new one needs its own three checks.
    return Window(
        start=min(start, end),
        end=end,
        through=last,
        skip_invalid=bool(old and old.skipped),
    )


async def fetch_page(
    profile: RadarProfile, provider: str, window: Window
) -> ProviderPage:
    """Fetch at most one dated page without the interactive retry loop."""
    request = profile.model_copy(update={"providers": (provider,)})
    skip = (
        window.skip_invalid
        or window.skipped
        or (window.state == "invalid_record" and window.failures >= INVALID_CHECKS)
    )
    return (
        await preview_pages(
            request,
            date_window=(window.start, window.end),
            page_number=window.page,
            **({"skip_invalid": True} if skip else {}),
        )
    )[0]


def explain_match(profile: RadarProfile, item: dict) -> tuple[bool, str]:
    """Use the same exact predicates for preview, collection and historical evidence."""
    fields = {
        "author.id": item.get("author_ids") or [],
        "primary_location.source.id": [item.get("journal")],
        "institutions.id": item.get("institution_ids") or [],
        "type": [item.get("publication_type")],
    }
    filters = profile.filters()
    for field, value in filters.items():
        if value not in fields[field]:
            return False, f"excluded · missing {field}={value}"
    if (
        profile.author
        and profile.institution
        and (profile.author, profile.institution)
        not in (item.get("affiliations") or [])
    ):
        return False, "excluded · affiliation does not match selected author"
    text = f"{item.get('title') or ''} {item.get('abstract') or ''}".casefold()
    for term in profile.exclusions:
        if term.casefold() in text:
            return False, f"excluded · contains {term}"
    for term in profile.required:
        if term.casefold() not in text:
            return False, f"excluded · missing {term}"
    reasons = [f"{key}={value}" for key, value in filters.items()]
    if profile.required:
        reasons.append("contains " + ", ".join(profile.required))
    if profile.exclusions:
        reasons.append("excludes " + ", ".join(profile.exclusions))
    return True, "included · " + (
        " · ".join(reasons) or "provider result, no local filters"
    )


def matches(profile: RadarProfile, item: dict) -> bool:
    return explain_match(profile, item)[0]


def _check_window(provider, window, page, limit):
    """Require a stable total and distinct records throughout this frozen window."""
    if page.provider != provider:
        return ProviderPage(provider, "", "failed", reason="invalid_record")
    page = checked_page(
        page, limit, window.page, date_window=(window.start, window.end)
    )
    if page.status == "failed":
        return page
    # Older hashes cannot prove disjointness after work-key normalization.
    prefix = {"arxiv": "arxiv2:", "openalex": "oa:"}.get(provider, "")
    keys = {
        prefix
        + hashlib.sha256(json.dumps([page_key(provider, raw), ""]).encode()).hexdigest()
        for raw in page.items
    } | {
        prefix + hashlib.sha256(f"skipped {window.page} {n}".encode()).hexdigest()
        for n in range(page.skipped)
    }
    if (
        any(not key.startswith(prefix) for key in window.seen)
        or not keys.isdisjoint(window.seen)
        or len(window.seen) != (window.page - 1) * limit
        or (window.page > 1 and window.expected_total != page.total)
    ):
        return ProviderPage(provider, "", "failed", reason="inconsistent_page")
    window.skipped += page.skipped
    if page.status == "truncated":
        window.seen = [*window.seen, *sorted(keys)]
        window.expected_total = page.total
    return page


# CROSS JOIN fixes the order: one work's few aliases first. Without statistics the
# planner would read every observation of the watch for every collected record.
_EXISTING_ITEM = """SELECT o.item_id FROM radar_aliases a
    CROSS JOIN radar_observations o USING(provider,record_id)
    WHERE o.source_id=? AND a.work_id=? AND o.item_id IS NOT NULL
      AND (o.version=? OR ?='' OR (o.version='' AND NOT EXISTS (
        SELECT 1 FROM radar_observations known
        WHERE known.item_id=o.item_id AND known.version<>'')))
    ORDER BY (o.provider=? AND o.record_id=? AND o.version=?) DESC,o.item_id LIMIT 1"""


def _persist(service, db, source, run, profile, page, window, now):
    store = RadarStore(db)
    count = 0
    filters = service._load_source_filters(db, source)
    alerts = service._load_content_alert_rules(db, source)
    publications = page.publications((window.start, window.end))
    for raw, validated in zip(page.items, publications, strict=True):
        included, reason = explain_match(profile, raw)
        paper = store.bind_record(source, validated)
        if paper is None:
            continue
        if not included:
            count += record_events(
                db.conn, source, paper, raw, None, run, now, new_item=False
            )
            continue
        item = dict(
            title=paper.title,
            url=paper.url,
            author=raw.get("authors"),
            published_date=raw.get("published_date"),
            content=raw.get("abstract") or "",
            content_kind="article",
            content_format="text",
            extracted_data={
                "radar_query": profile.query,
                "radar_discovery": {
                    "reason": reason,
                    "external": page.effective_query,
                    "provider": page.provider,
                    "version": paper.version,
                    "scope": "abstract" if raw.get("abstract") else "title only",
                    "url": paper.url,
                },
                "radar_references": raw.get("radar_references", []),
            },
        )
        kept = service._apply_filters_and_alerts([item], filters, alerts, run)
        if not kept:
            count += record_events(
                db.conn, source, paper, raw, None, run, now, new_item=False
            )
            continue
        resolved = store.observe(source, paper)
        if resolved.conflict:
            continue
        # A late DOI may have absorbed a placeholder. Always join the live alias.
        row = db.conn.execute(
            _EXISTING_ITEM,
            (
                source,
                resolved.work_id,
                paper.version,
                paper.version,
                paper.provider,
                paper.record_id,
                paper.version,
            ),
        ).fetchone()
        if row:
            item_id = row[0]
            # A different provider may have supplied the reader item first.
            if raw.get("radar_references"):
                db.conn.execute(
                    """UPDATE subscription_items SET extracted_data=
                    json_set(COALESCE(extracted_data,'{}'),'$.radar_references',json(?))
                    WHERE id=?""",
                    (json.dumps(raw["radar_references"]), item_id),
                )
        else:
            kept[0]["content_hash"] = hashlib.sha256(
                f"radar:{resolved.work_id}:{paper.version}".encode()
            ).hexdigest()
            item_id = persist_subscription_item(
                db.conn, source, kept[0], run, now.isoformat()
            )
            count += 1
        store.observe(source, paper, item_id=item_id)
        count += record_evidence(db.conn, source, paper, raw, item_id, run, now)
        count += record_events(
            db.conn, source, paper, raw, item_id, run, now, new_item=row is None
        )
    return count


def _check_owner(service, db, policy):
    if (
        service._db_instance is not db
        or service.radar_policy is not policy
        or (service.radar_owner is not None and not service.radar_owner())
    ):
        raise PermissionError("Radar owner changed")


def _commit(
    service,
    db,
    source: int,
    run: int,
    saved: SavedProfile,
    previous,
    pages,
    now,
    policy,
):
    with db.transaction(immediate=True) as conn:
        _check_owner(service, db, policy)
        authorize(policy)
        current, stored, damaged = _load(db, source, now)
        if (
            current != saved
            or stored != previous
            or not conn.execute(
                "SELECT 1 FROM local_watchlist_runs WHERE id=? AND source_id=? AND status='running'",
                (run, source),
            ).fetchone()
        ):
            # End this run without charging the replacement search a failure.
            return {"items_ingested": 0, "incomplete": True}, "failed"
        updates = {}
        # Stage a clean baseline under the claim. Only a later successful fetch
        # may advance it. Leave checked_at and through unset until then.
        for provider in damaged:
            window = _window(saved.profile, None, now.date())
            window.basis = DATE_BASIS[provider]
            window.state = "unreadable"
            updates[provider] = window
        inserted = 0
        for provider, window, page in pages:
            window.basis = DATE_BASIS[provider]
            # One check can hold several pages. Report them together.
            earlier = updates.get(provider)
            window.first_seen = earlier.first_seen if earlier else None
            dates = _provider_dates(page) + (earlier.provider_dates if earlier else [])
            window.provider_dates = sorted({min(dates), max(dates)}) if dates else []
            if page.status == "failed":
                window.state = page.reason or "failed"
                if window.state == "expired":
                    if window.replayed or window.page == 1:
                        window.state = "page_limit"
                    else:
                        window.restart_pages()
                        window.replayed = True
                elif window.state == "inconsistent_page":
                    if window.page > 1:
                        window.narrow()
                    window.skipped = 0
                    window.restart_pages()
                window.failures = min(window.failures + 1, 8)
                window.retry = _retry_at(page, now, window.failures)
            else:
                new_items = _persist(
                    service, db, source, run, saved.profile, page, window, now
                )
                if new_items:
                    window.first_seen = now
                inserted += new_items
                window.failures = 0
                window.retry = None
                if page.status == "truncated":
                    window.page += 1
                    window.state = "truncated"
                else:
                    window.restart_pages()
                    window.through = window.end
                    window.state = "stale" if window.end < now.date() else "complete"
            window.checked_at = now
            window.count = page.count + (earlier.count if earlier else 0)
            updates[provider] = window
        progress = previous | updates
        for provider, window in updates.items():
            conn.execute(
                """INSERT INTO radar_progress VALUES(?,?,?) ON CONFLICT(source_id,provider)
                DO UPDATE SET cursor=excluded.cursor""",
                (source, provider, window.model_dump_json()),
            )
        conflicts = RadarStore(db).conflict_counts(source).get(source, 0)
        if updates:
            record_day(
                conn,
                source,
                saved.profile,
                previous,
                progress,
                now,
                conflicts=conflicts,
            )
        incomplete = bool(conflicts) or any(
            w.state != "complete" or w.skipped or w.end > now.date()
            for w in progress.values()
        )
        # A check during cooldown has incomplete coverage but no new failure.
        failed = bool(pages) and all(p.status == "failed" for _, _, p in pages)
        # Pressing Check now during cooldown does not restart the clock.
        last_attempt = max(
            (w.checked_at for w in progress.values() if w.checked_at), default=now
        )
        # A due check with nothing to request still counts as this interval's
        # check. Otherwise the scheduler repeats it on every reload.
        if not pages and mark_attempted(conn, source, saved.frequency, now):
            last_attempt = now
        stats = dict(
            items_found=sum(p.count for _, _, p in pages),
            items_ingested=inserted,
            new_items_found=inserted,
            incomplete=incomplete,
            conflicts=conflicts,
            radar={key: w.receipt() for key, w in progress.items()},
            next_check=(last_attempt + timedelta(seconds=saved.frequency)).isoformat(),
        )
        if pages:
            db.record_check_result(
                source,
                items=None,
                stats=stats,
                error="Academic providers unavailable" if failed else None,
            )
        return stats, "failed" if failed else "completed"


def mark_attempted(conn, source: int, frequency: int, now: datetime) -> bool:
    """Close a due interval without touching errors. An early check changes nothing."""
    return bool(
        conn.execute(
            """UPDATE subscriptions SET last_checked=? WHERE id=?
            AND (last_checked IS NULL OR julianday(last_checked)<=julianday(?))""",
            (
                now.isoformat(),
                source,
                (now - timedelta(seconds=frequency)).isoformat(),
            ),
        ).rowcount
    )


def record_denied(db, source: int, frequency: int) -> None:
    """A denied check waits for its next interval like any other."""
    with db.transaction(immediate=True) as conn:
        mark_attempted(conn, source, frequency, now_utc())


async def collect(service, db, source: int, run: int):
    """Retry outstanding providers first. Fresh checks use the saved overlap."""
    policy = service.radar_policy
    now = now_utc()
    saved, previous, damaged = await run_db_off_loop(db, _load, db, source, now)
    pending = damaged | {k for k, w in previous.items() if w.state != "complete"}

    async def fetch(provider):
        prior = previous.get(provider)
        if prior and prior.end > now.date():
            return None
        # Never reuse a publication-date offset for update-date results.
        if prior and provider == "crossref" and prior.basis != "update":
            prior = Window(
                start=prior.start, end=prior.end, state="expired", retry=prior.retry
            )
        window = _window(saved.profile, prior, now.date())
        if window.state == "page_limit" or (window.retry and window.retry > now):
            return None
        results = []
        while True:
            page = await request(provider, window)
            page = _check_window(provider, window, page, saved.profile.limit)
            results.append((provider, window, page))
            if page.status != "truncated" or len(results) >= PAGES_PER_CHECK:
                return results
            window = window.model_copy(
                update={"page": window.page + 1, "state": "truncated", "failures": 0}
            )
            await asyncio.sleep(PAGE_PAUSE)

    async def request(provider, window):
        _check_owner(service, db, policy)
        authorize(policy)
        if not await run_db_off_loop(
            db, RadarStore(db).authorized, source, revision=saved.revision
        ):
            raise PermissionError("Detached academic subscription")
        _check_owner(service, db, policy)
        if window.page * saved.profile.limit > PAGE_DEPTH[provider]:
            return ProviderPage(provider, "", "failed", reason="page_limit")
        from .radar_execution import invoke

        return await invoke(db, fetch_page, saved.profile, provider, window)

    pages = await asyncio.gather(
        *(
            fetch(name)
            for name in saved.profile.providers
            if name not in damaged
            # Retry only gaps, including newly uncovered dates on a healthy
            # provider while another provider is still catching up.
            if not pending
            or name in pending
            or (
                name == "crossref"
                and name in previous
                and previous[name].basis != "update"
            )
            or name not in previous
            or previous[name].end < now.date()
        )
    )
    return await run_db_off_loop(
        db,
        _commit,
        service,
        db,
        source,
        run,
        saved,
        previous,
        [page for lane in pages if lane for page in lane],
        now,
        policy,
    )


def safe_coverage(stats: dict) -> dict:
    """Validate stored fields before rendering or retaining failed-run details."""
    values = stats.get("radar")
    if not isinstance(values, dict):
        return {}
    result = {}
    for provider in ("arxiv", "openalex", "crossref"):
        if provider in values:
            try:
                result[provider] = Window.model_validate(values[provider]).receipt()
            except ValueError:
                continue
    if not result:
        return {}
    try:
        due = datetime.fromisoformat(stats["next_check"]).isoformat()
    except (ValueError, TypeError, KeyError):
        due = None
    conflicts = stats.get("conflicts")
    if type(conflicts) is not int or not 0 < conflicts <= 2**63 - 1:
        conflicts = 0
    return {
        "radar": result,
        "next_check": due,
        "conflicts": conflicts,
        "incomplete": bool(conflicts)
        or any(w["state"] != "complete" or w["skipped"] for w in result.values()),
    }


def run_detail(stats: dict) -> str:
    validated = safe_coverage(stats)
    if not validated:
        return ""
    lines = []
    if validated["conflicts"]:
        lines.append(
            f"{validated['conflicts']} unresolved identifier conflicts · Review in Radar analysis"
        )
    for provider, w in validated["radar"].items():
        retry = f" · retry after {w['retry']}" if w["retry"] else ""
        lines.append(
            f"{provider} · {w['count']} records · {w['state']} · {w['start']} to {w['end']} · complete through {w['through'] or 'none'}{retry}"
        )
        basis = (
            DATE_LIMITS[provider]
            if w["basis"] == DATE_BASIS[provider]
            else "historical basis unknown"
        )
        dates = " to ".join(w["provider_dates"]) or "unknown"
        lines.append(
            f"Checked {w['checked_at'] or 'unknown'} · first seen (new items) {w['first_seen'] or 'none'} · provider dates {dates} · {basis}"
        )
        if w["skipped"]:
            lines.append(
                f"Invalid records skipped: {w['skipped']} · coverage incomplete"
            )
        if w["state"] in PAGE_RECOVERY:
            lines.append(PAGE_RECOVERY[w["state"]])
        elif w["state"] == "truncated":
            lines.append(
                "More pages remain · the next check continues. If this repeats, "
                "raise Records per page or narrow the search in Edit radar."
            )
        elif w["state"] == "page_limit":
            lines.append(
                "Page limit reached · narrow the search or shorten the lookback in Edit radar."
            )
        elif w["state"] == "unreadable":
            lines.append(
                "Saved progress unreadable · Check now to replay the displayed lookback "
                "from page one. Earlier coverage is unknown."
            )
        elif w["state"] == "expired":
            lines.append(
                "Continuation expired · Check now to replay these dates from page one."
            )
    lines.append(f"Next check · {validated['next_check'] or 'unknown'}")
    return "\n" + "\n".join(lines)


@dataclass(frozen=True)
class Coverage:
    state: str
    run_id: int | None
    details: tuple[str, ...]

    @property
    def complete(self) -> bool:
        return self.state in ("complete", "quiet")

    def describe(self, source: int) -> str:
        """Use only local identifiers and typed states in report diagnostics."""
        run = f"run {self.run_id}" if self.run_id else "no run yet"
        return f"Source {source} · {run} · " + ", ".join(self.details)


def _provider_state(cursor, now, frequency, profile):
    if cursor is None:
        return "unchecked"
    window = _read_window(cursor, profile, now)
    if window is None or window.end > now.date():
        return "incomplete"
    if window.state != "complete":
        return window.state
    if not window.checked_at or now - window.checked_at > timedelta(seconds=frequency):
        return "late"
    if window.skipped:
        return "skipped invalid records"
    return "checked" if window.count else "quiet"


def coverage_by_source(db, watchlist_id: int | None = None) -> dict[int, Coverage]:
    """Evaluate the configured lanes once at a single instant, including absent receipts."""
    now = now_utc()
    result = {}
    conflicts = RadarStore(db).conflict_counts()
    rows = db.conn.execute(
        """SELECT p.source_id,p.settings,s.check_frequency,s.last_error,
            r.id AS run_id,r.status,c.provider,c.cursor
        FROM radar_profiles p JOIN subscriptions s ON s.id=p.source_id
        LEFT JOIN radar_progress c ON c.source_id=p.source_id
        LEFT JOIN local_watchlist_runs r ON r.id=(
            SELECT max(id) FROM local_watchlist_runs WHERE source_id=p.source_id
            AND status NOT IN ('queued','running'))
        WHERE ? IS NULL OR p.source_id IN (
            SELECT subscription_id FROM watchlist_sources WHERE watchlist_id=?)
        ORDER BY p.source_id""",
        (watchlist_id, watchlist_id),
    )
    for sid, group in groupby(rows, key=lambda row: row["source_id"]):
        records = list(group)
        row = records[0]
        windows = {r["provider"]: r["cursor"] for r in records}
        try:
            profile = RadarProfile.model_validate_json(row["settings"])
        except ValueError:
            lanes = {}
        else:
            lanes = {
                name: _provider_state(
                    windows.get(name), now, row["check_frequency"], profile
                )
                for name in profile.providers
            }
        details = [f"{name} {state}" for name, state in lanes.items()] or [
            "invalid profile"
        ]
        failed = row["status"] == "failed" or row["last_error"]
        if failed:
            details.append("failed check")
        if conflicts.get(sid):
            details.append("identifier conflict")
            state = "conflict"
        elif failed or not lanes:
            state = "incomplete"
        elif set(lanes.values()) == {"unchecked"}:
            state = "unchecked"
        elif any(value not in ("checked", "quiet") for value in lanes.values()):
            state = "incomplete"
        else:
            state = "complete" if "checked" in lanes.values() else "quiet"
        result[sid] = Coverage(state, row["run_id"], tuple(details))
    return result


def read_coverage(db) -> dict[int, str]:
    """Project the same coverage used by empty and populated reports."""
    return {sid: coverage.state for sid, coverage in coverage_by_source(db).items()}


def reader_label(states: dict[int, str], sources) -> str:
    selected = {states[s] for s in sources if s in states}
    if "conflict" in selected:
        return "Radar incomplete · identifier conflict · Runs → Radar analysis"
    if "incomplete" in selected:
        return "Radar incomplete · Runs for details · Check now to retry"
    if "unchecked" in selected:
        return "Radar awaiting check"
    if "complete" in selected:
        return "Radar complete"
    return "Radar quiet · no records" if selected else ""
