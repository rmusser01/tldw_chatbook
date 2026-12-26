"""Read publication evidence and control optional analysis from a local run."""

from __future__ import annotations

import json

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Input, Select, Static

from ...DB.research_radar import RadarStore
from ...Subscriptions.db_offload import run_db_off_loop
from ...Subscriptions.radar_analysis import (
    AnalysisQueue,
    WatchInactive,
    cards_with_notices,
    default_route,
)
from ...Subscriptions.radar_history import history
from ...Subscriptions.radar_collection import run_detail
from ...Subscriptions.radar_briefing import discovery_note
from .radar_explore import DetailDialog, ExploreDialog


CONFLICT_PAGE = 10


def _conflict_page(db, source, offset):
    rows = RadarStore(db).conflicts(source, offset, CONFLICT_PAGE + 1)
    lines = [f"Identifier conflicts · source {source} · original items retained"]
    for row in rows[:CONFLICT_PAGE]:
        version = f" v{row['version']}" if row["version"] else ""
        lines.append(
            f"{row['provider']} · {row['record_id']}{version} · {row['title'] or 'Untitled'}"
            f"\nStored DOI · {row['original'] or 'unknown'}"
            f"\nCandidate DOI · {row['doi']}"
        )
    return "\n\n".join(lines) if rows else "", len(rows) > CONFLICT_PAGE


def _read(queue, source, item):
    if item:
        db = queue.db
        with db.artifact_read_snapshot() as conn:
            records = history(db, item)
            cards, notices = cards_with_notices(db, [item])
            card = cards.get(item)
            warnings = notices.get(item, ())
            results = "" if card else queue.results(item)
            row = conn.execute(
                """SELECT i.url,i.extracted_data,i.run_id,r.stats_json FROM subscription_items i
                LEFT JOIN local_watchlist_runs r ON r.id=i.run_id AND r.source_id=i.subscription_id
                WHERE i.id=?""",
                (item,),
            ).fetchone()
        receipt = ""
        if row:
            term, note = discovery_note(row[1], url=row[0])
            try:
                stats = json.loads(row[3] or "{}")
            except (TypeError, ValueError):
                stats = {}
            coverage = run_detail(stats) if isinstance(stats, dict) else ""
            receipt = f"Matched {term} · {note}\n" + (
                f"Discovery run {row[2]}{coverage}"
                if coverage
                else "Discovery coverage unavailable"
            )
        if warnings:
            reasons = ", ".join(sorted({r[0] for r in warnings}))
            receipt = (
                f"Editorial warning · {reasons}. Earlier findings withheld.\n" + receipt
            )
        elif results:
            receipt = (
                "Earlier analysis · check for stale inputs in Runs → Radar analysis.\n"
                + receipt
            )
        return (
            records,
            results,
            card,
            row[0] if row else None,
            receipt,
        )
    if not queue.db.conn.execute(
        "SELECT 1 FROM radar_profiles WHERE source_id=?", (source,)
    ).fetchone():
        return None
    settings = queue.db.conn.execute(
        "SELECT * FROM radar_analysis_settings WHERE source_id=?", (source,)
    ).fetchone()
    return (
        default_route(),
        dict(settings) if settings else {},
        queue.summary(source),
        _conflict_page(queue.db, source, 0),
    )


def _run_id(run) -> str | None:
    """Identify a run by id. Its record is replaced as the check progresses."""
    if not run:
        return None
    return str(run.get("run_id") or run.get("id") or "").rpartition(":")[2] or None


async def open_details(
    owner, *, source: int | None = None, item: int | None = None
) -> None:
    """Check the local context again after the off-thread snapshot."""
    app = owner.app_instance
    db = app.subscriptions_db
    policy = app.service_policy_enforcer
    scope = owner.tree_scope
    section = owner.active_section
    selected_run = _run_id(owner.selected_run)

    def current():
        return (
            owner.is_mounted
            and owner.runtime_backend == "local"
            and owner.tree_scope == scope
            and owner.active_section == section
            and (source is None or _run_id(owner.selected_run) == selected_run)
            and (
                item is None
                or str((owner._selected_content_item or {}).get("item_id")) == str(item)
            )
            and app.subscriptions_db is db
            and app.service_policy_enforcer is policy
        )

    if not current():
        return
    queue = AnalysisQueue(db, policy=policy)
    try:
        policy.require_allowed(
            action_id="watchlists.items.detail.local"
            if item
            else "watchlists.runs.detail.local"
        )
        if item:
            policy.require_allowed(action_id="watchlists.runs.detail.local")
        data = await run_db_off_loop(db, _read, queue, source, item)
    except Exception:  # noqa: BLE001 - private storage and policy exceptions
        owner.notify("Could not read local Radar details.", severity="warning")
        return
    if not current() or owner.app.screen is not owner:
        return
    if not data or (item and not data[0]):
        owner.notify("Select a Research Radar item or run.")
        return
    if item:
        owner.app.push_screen(
            HistoryDialog(*data),
            lambda url: (
                owner._open_item_in_browser({"url": url}) if url and current() else None
            ),
        )
    else:
        owner.app.push_screen(
            AnalysisDialog(
                queue,
                source,
                current,
                *data,
                local_app=app,
                open_url=lambda url: (
                    owner._open_item_in_browser({"url": url}) if current() else None
                ),
            )
        )


class HistoryDialog(DetailDialog):
    def __init__(self, records, results, card=None, url=None, receipt=""):
        self.receipt = receipt
        self.card = card
        self.url = url
        super().__init__()
        self.records = records
        self.results = results

    def compose(self) -> ComposeResult:
        with Vertical(id="radar-dialog"):
            yield Static("Research Radar · Publication history", classes="dialog-title")
            with VerticalScroll(id="radar-scroll"):
                if any(row["kind"] == "retraction" for row in self.records):
                    yield Static(
                        "Retraction reported · Review the notice before using this evidence.",
                        id="radar-warning",
                    )
                if self.receipt:
                    yield Static(self.receipt, id="radar-discovery", markup=False)
                options = []
                for n, row in enumerate(self.records):
                    label = f"{row['provider']} · {row['kind']} · {row['stamp'] or 'date unknown'}"
                    if row["version"]:
                        label += f" · v{row['version']}"
                    yield Static(f"{label}\n{row['title']}\n{row['url']}", markup=False)
                    if row["url"]:
                        options.append((Text(f"{label} · {row['title']}"), n))
                if self.card:
                    yield Static(self.card.render(), id="radar-card", markup=False)
                    if self.url:
                        yield Button("Open cited paper", id="radar-cited")
                elif self.results:
                    yield Static(
                        "Earlier unverified model output · check against the original\n"
                        + self.results,
                        markup=False,
                    )
                if options:
                    yield Select(
                        options,
                        value=options[0][1],
                        allow_blank=False,
                        id="radar-original",
                    )
            with Horizontal(classes="dialog-buttons button-group"):
                yield Button("Close", id="radar-close")
                if options:
                    yield Button("Open original", id="radar-open-original")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if event.button.id == "radar-open-original":
            self.dismiss_safe_once(self.records[self.query_one(Select).value]["url"])
        elif event.button.id == "radar-cited":
            self.dismiss_safe_once(self.url)
        elif event.button.id == "radar-close":
            self.dismiss_safe_once(None)


class AnalysisDialog(DetailDialog):
    def __init__(
        self,
        queue,
        source,
        current,
        route,
        settings,
        summary,
        conflicts=("", False),
        open_url=None,
        local_app=None,
    ):
        self.local_app = local_app
        self.open_url = open_url
        super().__init__()
        self.queue = queue
        self.source = source
        self.current = current
        self.route = route
        self.settings = settings
        self.summary = summary
        self.conflicts = conflicts
        self.conflict_offset = 0
        self.busy = False

    def compose(self) -> ComposeResult:
        with Vertical(id="radar-dialog"):
            yield Static("Research Radar · Paper analysis", classes="dialog-title")
            with VerticalScroll(id="radar-scroll"):
                if self.conflicts[0]:
                    yield Static(self.conflicts[0], id="radar-conflicts", markup=False)
                    if self.conflicts[1]:
                        yield Button(
                            "Previous conflicts", id="conflicts-prev", disabled=True
                        )
                        yield Button("Next conflicts", id="conflicts-next")
                yield Button("Explore papers and trends", id="analysis-explore")
                if self.local_app is not None:
                    yield Button("Review papers with Library", id="analysis-review")
                yield Static(self._status(), id="analysis-status", markup=False)
                yield Static(
                    "Enabling sends stored and future titles and abstracts for this source, across all linked lists, to the saved model. Approve revisions enables this route and authorizes up to 50 new or changed inputs, including prompt revisions. These can incur additional charges. Estimated budgets reset at UTC midnight. Disable cancels queued jobs. Requests already sent may still incur charges. Open a paper in Read and press v for results.",
                    markup=False,
                )
                yield Static(
                    f"Saved route · {self.route.endpoint} / {self.route.model}"
                    if self.route.ready
                    else "Configure a ready model in Settings to enable analysis.",
                    markup=False,
                )
                yield Static("Daily tokens · 1–1,000,000", classes="form-label")
                yield Input(
                    str(self.settings.get("tokens", 20000)),
                    id="analysis-tokens",
                    compact=True,
                )
                yield Static(
                    "Daily estimated USD · greater than 0, up to 100",
                    classes="form-label",
                )
                yield Input(
                    str(self.settings.get("usd", 1)), id="analysis-usd", compact=True
                )
                yield Button(
                    "Approve revisions",
                    id="analysis-revisions",
                    disabled=not self.route.ready,
                )
            with Horizontal(classes="dialog-buttons button-group"):
                yield Button("Close", id="analysis-close")
                yield Button("Disable", id="analysis-disable")
                yield Button("Retry", id="analysis-retry")
                yield Button(
                    "Enable / update",
                    id="analysis-enable",
                    disabled=not self.route.ready,
                )

    def _status(self) -> str:
        state = (
            f"Enabled · {self.settings['endpoint']} / {self.settings['model']}"
            if self.settings.get("enabled")
            else "Disabled"
        )
        return f"{state}\n{self.summary}"

    async def _perform_safe_cancel(self, *, source: str) -> None:
        if not self.busy:
            await super()._perform_safe_cancel(source=source)

    async def confirm_quit(self) -> bool:
        """Stay while a write runs, as Escape and Close do (ADR-299)."""
        if not self.busy:
            return True
        from ...Widgets.quit_while_working import refuse_quit_while_working

        return await refuse_quit_while_working(
            self, "The analysis settings are still saving."
        )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        action = event.button.id
        if self.busy or not action:
            return
        if action == "analysis-close":
            self.dismiss_safe_once(None)
            return
        if not self.current():
            self.notify("Local context changed. Reopen Runs.")
            return
        if action == "analysis-review":
            from .radar_review_dialog import ReviewDialog
            from ...Subscriptions.radar_review import ReviewSession

            self.app.push_screen(
                ReviewDialog(
                    ReviewSession(
                        self.local_app, self.queue.db, self.source, self.current
                    )
                )
            )
            return
        if action == "analysis-explore":
            self.app.push_screen(
                ExploreDialog(
                    self.queue.db,
                    self.source,
                    self.current,
                    self.queue.policy,
                    self.open_url,
                )
            )
            return
        # Set before returning, so a queued second press cannot approve twice.
        self.busy = True
        self.query_one("#analysis-status", Static).update("Working…")
        self.run_worker(self._act(action), group="radar-analysis-action")

    async def _act(self, action: str) -> None:
        try:
            q = self.queue
            if action in ("conflicts-prev", "conflicts-next"):
                q.policy.require_allowed(action_id="watchlists.runs.detail.local")
                offset = self.conflict_offset + (
                    CONFLICT_PAGE if action == "conflicts-next" else -CONFLICT_PAGE
                )
                text, more = await run_db_off_loop(
                    q.db, _conflict_page, q.db, self.source, offset
                )
                if self.current() and self.is_attached:
                    self.conflict_offset = offset
                    self.query_one("#radar-conflicts", Static).update(text)
                    self.query_one("#conflicts-prev", Button).disabled = offset == 0
                    self.query_one("#conflicts-next", Button).disabled = not more
                return
            q.policy.require_allowed(action_id="watchlists.update.local")
            if action == "analysis-disable":
                await run_db_off_loop(q.db, q.disable, self.source)
            elif action == "analysis-retry":
                await run_db_off_loop(q.db, q.retry, self.source)
            elif (
                action in ("analysis-enable", "analysis-revisions") and self.route.ready
            ):
                q.policy.require_allowed(action_id="chat.launch.local")
                await run_db_off_loop(
                    q.db,
                    q.enable,
                    self.source,
                    self.route.endpoint,
                    self.route.model,
                    approve_changes=action == "analysis-revisions",
                    tokens=int(self.query_one("#analysis-tokens", Input).value),
                    usd=float(self.query_one("#analysis-usd", Input).value),
                )
            _, self.settings, self.summary, _ = await run_db_off_loop(
                q.db, _read, q, self.source, None
            )
        except WatchInactive:
            self.notify(
                "Resume this watch in Sources → Edit radar, and link it to a Watchlist, first.",
                severity="warning",
            )
        except Exception:  # noqa: BLE001 - avoid surfacing private data
            self.notify(
                "Check the budget, model and local permissions.", severity="warning"
            )
        finally:
            self._settle()

    def _settle(self) -> None:
        self.busy = False
        if self.is_attached:
            self.query_one("#analysis-status", Static).update(self._status())
