"""Review and run a recurring Daily Report with real feeds.

The demo IS the product (ADR-323): everything it creates -- watchlist, RSS
sources, briefing preset, 24h cadence -- is real, persistent, user-owned
setup, and the run-now path is the same claim-guarded machinery the scheduler
uses tomorrow. Idempotency keys on configured briefing schedules
(`list_briefing_schedules`). A conflicting name blocks seeding to protect
the membership of an unscheduled list.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from loguru import logger

from tldw_chatbook.Subscriptions.briefing_audio import generate_script_audio
from tldw_chatbook.Subscriptions.briefing_cast import (
    dump_roster,
    generate_script,
    validate_roster,
)
from tldw_chatbook.Subscriptions.briefing_service import (
    STATUS_COMPLETE,
    STATUS_EMPTY,
    BriefingProvider,
    BriefingReview,
    GenerationInFlightError,
    briefing_source_ids,
    execute_accepted_briefing,
    generate_briefing,
)
from ..Chat.Chat_Functions import chat_api_call
from ..DB.Subscriptions_DB import SubscriptionsDB
from ..Utils.timestamps import utc_now_iso

DEMO_WATCHLIST_NAME = "Daily Brief"
DEMO_PRESET_NAME = "Daily Brief"
DEMO_CADENCE_SECONDS = 86_400
#: How often each seeded source is checked. `_seed` passes no cadence to
#: `create_source`, so every demo source inherits the
#: `subscriptions.check_frequency` column default (`DB/Subscriptions_DB.py`,
#: `DEFAULT 3600`); pinned against a real row by
#: `test_source_check_default_matches_the_constant` so the disclosure's
#: "hourly" cannot drift from what is stored (TASK-34000.23).
DEMO_SOURCE_CHECK_SECONDS = 3600
DEMO_STYLE_NOTES = (
    "A crisp daily news brief: top stories first, one short paragraph each, "
    "plain language, no filler."
)
#: Three stable RSS sources, all on the best-supported monitoring path.
#: Hacker News arrives via its official RSS feed (hnrss.org).
DEMO_SOURCES: tuple[dict[str, Any], ...] = (
    {
        "name": "Hacker News (front page)",
        "source_type": "rss",
        "url": "https://hnrss.org/frontpage",
    },
    {
        "name": "BBC World News",
        "source_type": "rss",
        "url": "https://feeds.bbci.co.uk/news/world/rss.xml",
    },
    {
        "name": "Ars Technica",
        "source_type": "rss",
        "url": "https://feeds.arstechnica.com/arstechnica/index",
    },
)
_AUDIO_SETTINGS_HINT = (
    "Audio skipped: add a TTS voice profile (Settings → Speech/TTS) and "
    "install the audio extra to hear tomorrow's brief."
)
_NO_PRESET_AUDIO_HINT = (
    "Audio skipped: this watchlist has no default briefing preset to cast with."
)
#: Consent copy when no persisted provider/model resolves: the run cannot
#: happen (`_run` refuses with `no-provider`), so the consequence copy says
#: what to set up instead of what would be billed (TASK-34000.23).
NO_PROVIDER_CONSEQUENCE = (
    "No LLM provider is set up, so a brief can't be written. Set one in "
    "Settings (F4) → API Keys, then come back."
)
#: Provider placeholder for the Artifacts tooltip when no pair resolves;
#: the Artifacts CTA stays enabled (the service refuses with `no-provider`).
_UNRESOLVED_PROVIDER_COPY = "your configured provider"


def _every(seconds: int) -> str:
    """Spell a cadence in hours: 3600 -> "hourly", 86400 -> "every 24 h"."""
    hours = max(1, round(seconds / 3600))
    return "hourly" if hours == 1 else f"every {hours} h"


def daily_report_demo_consequences(
    *, provider: str, model: str, existing: bool = False, existing_name: str = ""
) -> tuple[str, ...]:
    """The consequence copy both demo entry points show (ADR-323: "CTA copy
    says so"; TASK-34000.23 review finding L-10).

    Pure: built from `DEMO_SOURCES`, `DEMO_CADENCE_SECONDS` and
    `DEMO_SOURCE_CHECK_SECONDS`, so the Library confirm and the Artifacts
    tooltip cannot drift from each other or from what `_seed` creates.

    Args:
        provider: The canonical provider key the brief will be billed to.
        model: Its resolved model; an empty string names the provider alone.
        existing: A briefing schedule already exists, so a run reuses it
            (one call now) and seeds nothing.
        existing_name: The name of the watchlist that schedule belongs to.
            Final review of TASK-34000.23 (F3, 2026-10-20):
            `list_briefing_schedules()` returns ANY watchlist with a
            briefing cadence and the service reuses the first, so the
            reused one may be the user's own ("Tech news"), not a Daily
            Brief -- the copy names what Confirm will actually bill. Blank
            when the caller could not read a name.

    Returns:
        One sentence per line; the first line is the headline.
    """
    pair = f"{provider} · {model}" if model else provider
    # ADR-323 Consequences: "LLM + TTS; CTA copy says so". `_generate_audio`
    # runs whenever a voice profile exists: `generate_script` is a SECOND
    # model call and `generate_script_audio` spends through the TTS provider.
    audio = (
        "• With a TTS voice profile set up, also writes a cast script (a second "
        f"{provider} call) and records audio through your TTS provider."
    )
    if existing:
        name = " ".join(str(existing_name or "").split())
        headline = (
            f"Your “{name}” watchlist already has a scheduled brief."
            if name
            else "You already have a scheduled brief."
        )
        which = f"“{name}”" if name else "the Watchlist"
        return (
            f"{headline} This checks its sources now and writes today's brief "
            f"with {pair}, using your API quota.",
            audio,
            f"• To stop, open Watchlists (⌃5) → {which} → Briefings → Turn off briefing.",
        )
    stop = (
        "• Watchlists (⌃5) → Daily Brief → Briefings → Turn off briefing. "
        "Feed checks continue separately."
    )
    feeds = ", ".join(str(source["name"]) for source in DEMO_SOURCES)
    return (
        "This sets up a recurring Daily Brief.",
        f"• Watches {len(DEMO_SOURCES)} live RSS feeds — {feeds} — and checks "
        f"each {_every(DEMO_SOURCE_CHECK_SECONDS)}.",
        f"• Writes a brief {_every(DEMO_CADENCE_SECONDS)} with {pair}, using your "
        "API quota. Checks now and writes only when there are new items.",
        audio,
        stop,
    )


@dataclass(frozen=True)
class DemoConsent:
    """A reviewable call target. No credentials or provider response data."""

    lines: tuple[str, ...]
    available: bool = False
    watchlist_id: int | None = None
    name: str = DEMO_WATCHLIST_NAME
    preset_id: int | None = None
    provider: str = ""
    model: str = ""
    endpoint: str = ""
    source_ids: tuple[int, ...] = ()
    mode: str = "auto_featured"

    @property
    def existing(self) -> bool:
        return self.watchlist_id is not None


def resolve_demo_consent(db: SubscriptionsDB) -> DemoConsent:
    """Read the exact target the service will use. Fail closed on read errors."""
    from .briefing_service import inspect_briefing_provider
    from .watchlist_bundle_service import WatchlistBundleService

    try:
        schedules = db.list_briefing_schedules()
        watchlist_id = preset_id = preset = None
        name = DEMO_WATCHLIST_NAME
        if schedules:
            schedule = schedules[0]
            watchlist_id = int(schedule["watchlist_id"])
            name = " ".join(schedule["name"].split())
            preset_id = schedule["default_briefing_preset_id"]
            if preset_id:
                preset = db.get_briefing_preset(preset_id)
                if not preset:
                    return DemoConsent(
                        ("Choose an available preset in Watchlists and try again.",)
                    )
        elif WatchlistBundleService(db).get_watchlist_by_name_ci(name):
            return DemoConsent(
                (
                    "Daily Brief already exists. Edit its schedule or rename it before setup.",
                )
            )
        pair = inspect_briefing_provider(preset)
        if not pair.ready:
            return DemoConsent(
                (
                    NO_PROVIDER_CONSEQUENCE
                    if not pair.provider
                    else "Check your provider and model in Settings (F4) and try again.",
                )
            )
        lines = daily_report_demo_consequences(
            provider=pair.provider,
            model=pair.model,
            existing=bool(schedules),
            existing_name=name,
        )
        return DemoConsent(
            lines,
            True,
            watchlist_id,
            name,
            preset_id,
            pair.provider,
            pair.model,
            pair.endpoint,
            source_ids=briefing_source_ids(db, watchlist_id) if schedules else (),
            mode=schedule["briefing_selection_mode"] if schedules else "auto_featured",
        )
    except Exception as exc:  # noqa: BLE001 - fail closed on any unreadable setup
        logger.warning(f"Could not review daily brief setup: {type(exc).__name__}")
        return DemoConsent(("Cannot read setup. Check Watchlists and try again.",))


def daily_report_demo_tooltip() -> str:
    """One-line form of `daily_report_demo_consequences` for a button tooltip.

    Resolves the billed pair through `resolve_persisted_briefing_defaults`
    (the briefing's own rule) at call time; when nothing resolves -- or the
    persisted config cannot be read at all -- it names "your configured
    provider" instead of raising, because this runs inside a screen's
    `compose` and a compose that raises never reaches the user.
    """
    from tldw_chatbook.Subscriptions.briefing_service import (
        resolve_persisted_briefing_defaults,
    )

    try:
        provider, model = resolve_persisted_briefing_defaults()
    except Exception as exc:  # noqa: BLE001 - tooltip copy must never fail a compose
        logger.debug(f"Daily report demo tooltip: no pair ({type(exc).__name__})")
        provider, model = _UNRESOLVED_PROVIDER_COPY, ""
    return " ".join(
        line.removeprefix("• ")
        for line in daily_report_demo_consequences(provider=provider, model=model)
    )


#: Terminal run statuses `LocalWatchlistsService` records as a failure --
#: mirrors that module's own `_FAILED_RUN_STATUSES` (kept private there, so
#: restated here rather than imported across the boundary). The demo only
#: needs the yes/no question, never the distinctions between them.
_FAILED_RUN_STATUSES = frozenset({"failed", "error", "errored"})

# Qodo #11: one demo at a time may sit in the seed/check critical section.
# `asyncio.Lock` binds itself to the event loop it is first awaited on, and
# the module outlives test event loops (each pytest-asyncio case gets a
# fresh one), so the lock is held in a pair of module globals and rebound
# whenever the running loop changes -- in production there is exactly one
# loop for the process's whole life, so it behaves as a plain module-level
# lock; only the test harness ever triggers a rebind.
_DEMO_SECTION_LOCK: asyncio.Lock | None = None
_DEMO_SECTION_LOCK_LOOP: asyncio.AbstractEventLoop | None = None


def _demo_section_lock() -> asyncio.Lock:
    """The module-wide demo critical-section lock, loop-aware (Qodo #11)."""
    global _DEMO_SECTION_LOCK, _DEMO_SECTION_LOCK_LOOP
    loop = asyncio.get_running_loop()
    if _DEMO_SECTION_LOCK is None or _DEMO_SECTION_LOCK_LOOP is not loop:
        _DEMO_SECTION_LOCK = asyncio.Lock()
        _DEMO_SECTION_LOCK_LOOP = loop
    return _DEMO_SECTION_LOCK


class DailyReportDemoService:
    """Seed-and-run orchestration for the Daily Report demo.

    All collaborators are injected: late-bound app services arrive as getters
    (the app wires this service before some of them exist), the chat callable
    and the synthesize callable are DI seams for tests.
    """

    def __init__(
        self,
        subscriptions_db: SubscriptionsDB,
        *,
        local_watchlists_getter: Callable[[], Any | None],
        dispatch_service: Any | None,
        notify: Callable[..., Any] | None = None,
        tts_service_getter: Callable[[], Any | None] | None = None,
        tts_profile_service_getter: Callable[[], Any | None] | None = None,
        chat: Callable[..., Any] = chat_api_call,
        synthesize: Callable[..., Any] | None = None,
    ) -> None:
        self._db = subscriptions_db
        self._local_getter = local_watchlists_getter
        self._dispatch = dispatch_service
        self._toast = notify
        self._tts_getter = tts_service_getter or (lambda: None)
        self._tts_profiles_getter = tts_profile_service_getter or (lambda: None)
        self._chat = chat
        self._synthesize = synthesize
        #: Strong references to in-flight demo tasks (Qodo #10) -- same
        #: discipline as `BriefingJobHandler._pending_generations`: a bare
        #: `asyncio.create_task` result with no other reference is only
        #: weakly held by the event loop, and this set is also the
        #: double-start guard's source of truth. Discarded on completion.
        self._pending_demos: set[asyncio.Task[dict[str, Any]]] = set()

    def demo_in_progress(self) -> bool:
        """Whether a demo started through this service is still running.

        The testable seam behind `run_demo_detached`'s refusal: the pending
        set is the same strong-ref registry production uses, so an assertion
        here observes exactly what the guard observes.
        """
        return any(not task.done() for task in self._pending_demos)

    def run_demo_detached(
        self, *, consent: DemoConsent | None = None
    ) -> asyncio.Task[dict[str, Any]] | None:
        """Start one demo as an app-owned background task (Qodo #10).

        `run_demo` spans fetches and an LLM call -- minutes of wall time --
        and both CTAs (Artifacts empty state, Watchlists banner) used to run
        it INSIDE a screen-owned Textual worker. Textual cancels a widget's
        workers on unmount, so navigating away mid-demo cancelled the
        orchestration after some persistent state (watchlist, sources,
        preset) had already been committed, leaving partial seed state. The
        task this spawns is owned by the SERVICE, not any screen, so it
        survives navigation; completion and failure notifications already
        arrive through the dispatch service, so no screen needs the outcome.

        Refuses (and dispatches a calm "already running" notification) when
        a demo is still in flight: two near-simultaneous CTA presses must
        not both pass the empty-schedule check and double-seed (Qodo #11's
        other half -- the module-level lock in `_run` covers direct
        `run_demo` callers the same way).

        Returns:
            The spawned task -- already started, never awaited here; its
            result is the same outcome dict `run_demo` returns -- or `None`
            when a demo is already running.
        """
        if self.demo_in_progress():
            self._dispatch_notification(
                "A demo is already running",
                "Nothing else was started; watch the Watchlists artifacts pane.",
                severity="warning",
            )
            return None
        task = asyncio.create_task(
            self.run_demo(consent=consent), name="daily_report_demo"
        )
        self._pending_demos.add(task)
        task.add_done_callback(self._pending_demos.discard)
        return task

    async def run_demo(self, *, consent: DemoConsent | None = None) -> dict[str, Any]:
        """Run the whole demo; never raises (failures land in the outcome).

        Returns:
            The outcome dict. Keys: ``status`` (one of ``complete``, ``empty``,
            ``fetch_failed``, ``briefing_failed``, ``in_flight``,
            ``unavailable``, ``error``), ``watchlist_id`` (once resolved),
            ``briefing_id`` (once a briefing row exists), ``audio`` (once
            the audio stage was reached: ``complete``, ``skipped``, or
            ``failed``), and ``reasons`` (a list of machine-readable
            ``section:detail`` strings recording every skip/failure branch
            taken, e.g. ``existing-schedule``, ``empty-window``,
            ``audio:skipped:no-preset``).
        """
        outcome: dict[str, Any] = {
            "status": "error",
            "watchlist_id": None,
            "briefing_id": None,
            "audio": None,
            "reasons": [],
        }
        try:
            await self._run(outcome, consent)
        except Exception as exc:  # noqa: BLE001 - the UI shows the outcome, not a traceback
            logger.warning(f"Daily report demo crashed: {type(exc).__name__}")
            outcome["reasons"].append(f"error:{type(exc).__name__}")
        if outcome["status"] in ("error", "unavailable"):
            message = "Check Settings (F4) and review Watchlists before you try again."
            if consent and consent.existing:
                message = (
                    f"“{consent.name}” — {message} "
                    "To stop briefs, set Cadence to Off in Watchlists."
                )
            self._dispatch_notification(
                "Daily brief setup needs attention",
                message,
                severity="warning",
            )
        return outcome

    async def _run(self, outcome: dict[str, Any], consent: DemoConsent | None) -> None:
        from .briefing_outcomes import briefing_notice

        local = self._local_getter()
        if local is None:
            outcome["status"] = "unavailable"
            outcome["reasons"].append("no-local-watchlists-service")
            return

        # Serialize discovery through the final fetch. A second call cannot
        # silently turn an approved seed into a paid run on another list.
        async with _demo_section_lock():
            target = await asyncio.to_thread(resolve_demo_consent, self._db)
            if not target.available or (consent is not None and consent != target):
                outcome["status"] = "unavailable"
                outcome["reasons"].append(
                    "setup-changed" if consent else "setup-unavailable"
                )
                return

            async def notify(
                title: str, message: str, *, severity: str = "information"
            ) -> None:
                message = (
                    f"“{target.name}” — {message} "
                    "Watchlists → Briefings → Turn off briefing keeps your feeds and history."
                )
                await self._notify(title, message, severity=severity)

            receipt = None
            if target.watchlist_id is not None:
                watchlist_id, preset_id = target.watchlist_id, target.preset_id
                source_ids = target.source_ids
                audio_ready = await self._audio_ready_now()
                outcome["reasons"].append("existing-schedule")
            else:
                watchlist_id, preset_id, audio_ready, source_ids = await self._seed(
                    local
                )
                outcome["reasons"].append("seeded")
            outcome["watchlist_id"] = watchlist_id
            await notify("Fetching today's stories", "Checking sources…")
            fetched = await self._check_sources(local, source_ids)
            if not target.existing:
                receipt = await asyncio.to_thread(
                    self._activate_seed, watchlist_id, preset_id, source_ids, fetched
                )

        if not fetched:
            outcome["status"] = "fetch_failed"
            await notify(
                "Could not fetch sources",
                "No sources could be reached. Check your network and try again — your schedule is saved.",
                severity="warning",
            )
            return

        await notify("Writing your brief", "Checking for new items…")
        review = BriefingReview(
            watchlist_id,
            preset_id,
            target.mode,
            BriefingProvider(target.provider, target.model, target.endpoint),
            source_ids=source_ids,
        )
        try:
            if receipt is None:
                row = await generate_briefing(
                    self._db,
                    watchlist_id,
                    preset_id=preset_id,
                    chat=self._chat,
                    review=review,
                )
            elif receipt["_claim_acquired"]:
                row = await execute_accepted_briefing(
                    self._db, receipt["id"], chat=self._chat, review=review
                )
            else:
                row = receipt
        except GenerationInFlightError:
            row = {"status": "generating"}
        outcome["briefing_id"] = row.get("id")
        notice = briefing_notice(row)
        message = notice.message
        if notice.state == STATUS_EMPTY:
            outcome["status"] = "empty"
            outcome["audio"] = "skipped"
            outcome["reasons"].extend(("empty-window", "audio:skipped:empty-window"))
        elif notice.state == STATUS_COMPLETE:
            if audio_ready:
                await notify("Recording audio", "Synthesizing your audio brief…")
                outcome["audio"] = await self._generate_audio(
                    row, preset_id, outcome, target, notify
                )
            else:
                outcome["audio"] = "skipped"
                await notify("Audio skipped", _AUDIO_SETTINGS_HINT)
            outcome["status"] = "complete"
            message += (
                " Read it in Watchlists → Briefings → Open latest or Library → Reports."
            )
        else:
            outcome["status"] = (
                "in_flight" if notice.state == "generating" else "briefing_failed"
            )
        await notify(notice.title, message, severity=notice.severity)

    # -- seeding ---------------------------------------------------------

    async def _seed(self, local: Any) -> tuple[int, int, bool, tuple[int, ...]]:
        """Prepare the approved sources and preset with scheduling still off."""
        watchlist, created = await local.resolve_or_create_watchlist(
            DEMO_WATCHLIST_NAME
        )
        if not created:
            # A concurrent writer may have claimed this name after review.
            raise ValueError("Daily Brief already exists")
        watchlist_id = int(watchlist["id"])
        source_ids = []
        for payload in DEMO_SOURCES:
            row = await local.create_source(dict(payload))
            # Adaptation (disclosed in task-5-report): `create_source`
            # returns a normalized row whose `id` is namespaced
            # (`"local:subscription:3"`); the bare integer lives under
            # `source_id` (`normalize_local_subscription_row`).
            source_ids.append(int(row["source_id"]))
            await local.add_source_to_watchlist(
                watchlist_id=watchlist_id, source_id=int(row["source_id"])
            )
        roster, audio_ready = await self._build_roster()
        preset_id = await asyncio.to_thread(
            self._db.insert_briefing_preset,
            DEMO_PRESET_NAME,
            roster_json=dump_roster(validate_roster(roster)),
            style_notes=DEMO_STYLE_NOTES,
        )
        await asyncio.to_thread(
            self._db.set_watchlist_briefing_settings,
            watchlist_id,
            selection_mode="auto_featured",
            default_preset_id=preset_id,
        )
        return watchlist_id, preset_id, audio_ready, tuple(sorted(source_ids))

    def _activate_seed(
        self,
        watchlist_id: int,
        preset_id: int,
        source_ids: tuple[int, ...],
        fetched: bool,
    ) -> dict[str, Any] | None:
        """Publish the interval and its initial attempt together after all checks."""
        with self._db.transaction(immediate=True):
            current = self._db.get_briefing_schedule(watchlist_id)
            if (
                not current
                or current["default_briefing_preset_id"] != preset_id
                or current["briefing_selection_mode"] != "auto_featured"
                or briefing_source_ids(self._db, watchlist_id) != source_ids
            ):
                raise ValueError("Daily Brief setup changed")
            self._db.set_watchlist_briefing_settings(
                watchlist_id,
                expected_revision=0,
                briefing_cadence_seconds=DEMO_CADENCE_SECONDS,
            )
            if not fetched:
                return None
            return self._db.accept_briefing(
                watchlist_id,
                preset_id=preset_id,
                created_at=utc_now_iso(),
            )

    async def _build_roster(self) -> tuple[list[dict[str, Any]], bool]:
        """Cast roster from the user's real voice profiles.

        `resolve_roster_voices` raises for speakers without a profile id --
        there is no default-voice fallback -- so zero profiles means a
        placeholder single-speaker roster and audio skipped (spec deviation 1).
        """
        profile_service = self._tts_profiles_getter()
        if profile_service is None:
            return [{"name": "Host", "voice_profile_id": None}], False
        try:
            result = await profile_service.list_profiles()
            profiles = list(result.value.profiles)
        except Exception:  # noqa: BLE001 - audio is optional; never fail the demo here
            return [{"name": "Host", "voice_profile_id": None}], False
        usable = [p for p in profiles if getattr(p, "profile_id", None) is not None]
        if not usable:
            return [{"name": "Host", "voice_profile_id": None}], False
        speakers = [{"name": "Host", "voice_profile_id": str(usable[0].profile_id)}]
        if len(usable) > 1:
            speakers.append(
                {"name": "Analyst", "voice_profile_id": str(usable[1].profile_id)}
            )
        return speakers, True

    async def _audio_ready_now(self) -> bool:
        _roster, ready = await self._build_roster()
        return ready

    # -- run-now ---------------------------------------------------------

    async def _check_sources(self, local: Any, source_ids: tuple[int, ...]) -> bool:
        """Run every source's check now; whether this invocation got through.

        Qodo #9: the answer comes from the runs launched HERE, each of which
        returns its terminal run row (`LocalWatchlistsService.execute_run`
        records `failed`/`error`/`errored` for every failure it contains,
        and never raises for a fetch failure). The watchlist's LIFETIME item
        count is deliberately not consulted: on a reused schedule the
        historical items would mask a total current-fetch failure and hand
        the briefing an empty window indistinguishable from "nothing new".
        Any non-failed run -- completed with zero new items included -- is a
        fetch that got through, and the legitimate `empty` window is handled
        downstream by the briefing's own status.

        Returns:
            `True` when at least one launched run did not fail. `False`
            when every launched run failed, and also when no sources exist
            to launch (nothing was fetched either way; the seed path always
            attaches three).
        """
        any_success = False
        for source_id in source_ids:
            # Per-source isolation, matching the run pipeline's own
            # per-URL isolation: a source deleted between discovery and
            # launch raises `KeyError` from `launch_run`, and that must
            # cost one failed run, not the whole demo -- the other sources
            # still fetched.
            try:
                launched = await local.launch_run(source_id=source_id)
                run = await local.execute_run(launched["run_id"])
            except Exception as exc:  # noqa: BLE001 - one dead source is one failed run
                logger.warning(
                    f"Daily report demo: source {source_id} check failed: "
                    f"{type(exc).__name__}"
                )
                continue
            if str(run.get("status") or "").strip().lower() not in (
                _FAILED_RUN_STATUSES
            ):
                any_success = True
        return any_success

    async def _generate_audio(
        self,
        briefing_row: dict[str, Any],
        preset_id: int | None,
        outcome: dict[str, Any],
        target: DemoConsent,
        notify: Callable[..., Awaitable[None]],
    ) -> str:
        """Cast + synthesize; any failure degrades to a text-only success."""
        # Qodo #12: a reused schedule whose default preset was cleared has
        # nothing to cast with. `generate_script` resolves a preset by id,
        # so a fabricated 0 could only produce a guaranteed failure dressed
        # up as an audio problem -- skip, accurately, instead.
        if preset_id is None:
            outcome["reasons"].append("audio:skipped:no-preset")
            await notify("Audio skipped", _NO_PRESET_AUDIO_HINT)
            return "skipped"
        briefing_id = int(briefing_row["id"])
        try:
            script = await generate_script(
                self._db,
                briefing_id,
                preset_id=int(preset_id),
                chat=self._chat,
                provider=target.endpoint,
                model=target.model,
            )
            if str(script.get("status")) != "complete":
                outcome["reasons"].append(
                    f"script:{script.get('status')}:{script.get('error')}"
                )
                await notify("Audio skipped", _AUDIO_SETTINGS_HINT, severity="warning")
                return "skipped"
            kwargs: dict[str, Any] = {
                "tts_service": self._tts_getter(),
                "profile_service": self._tts_profiles_getter(),
            }
            if self._synthesize is not None:
                kwargs["synthesize"] = self._synthesize
            audio = await generate_script_audio(self._db, int(script["id"]), **kwargs)
            if str(audio.get("status")) != "complete":
                outcome["reasons"].append(
                    f"audio:{audio.get('status')}:{audio.get('error')}"
                )
                await notify(
                    "Audio could not be synthesized",
                    "Today's text brief is ready. " + _AUDIO_SETTINGS_HINT,
                    severity="warning",
                )
                return "failed"
            return "complete"
        except Exception as exc:  # noqa: BLE001 - audio is optional, never fatal
            outcome["reasons"].append(f"audio-error:{type(exc).__name__}")
            await notify(
                "Audio could not be synthesized",
                "Today's text brief is ready. " + _AUDIO_SETTINGS_HINT,
                severity="warning",
            )
            return "failed"

    # -- notifications ----------------------------------------------------

    def _dispatch_notification(
        self, title: str, message: str, *, severity: str = "information"
    ) -> None:
        """Dispatch one notification; never raises, no loop required.

        The sync core `_notify` wraps, so non-async callers (`run_demo_
        detached`'s refusal path, which must notify BEFORE returning) share
        the exact same containment and payload shape.
        """
        if self._dispatch is None:
            return
        try:
            self._dispatch.dispatch(
                notify=self._toast,
                category="briefing",
                title=title,
                message=message,
                severity=severity,
                source_entity_kind="daily_report_demo",
            )
        except Exception as exc:  # noqa: BLE001 - notifications must never fail the demo
            logger.warning(f"Demo stage notification failed: {type(exc).__name__}")

    async def _notify(
        self, title: str, message: str, *, severity: str = "information"
    ) -> None:
        """Dispatch one stage notification through `_dispatch_notification`."""
        self._dispatch_notification(title, message, severity=severity)
