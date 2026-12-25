"""Local ranking, reversible decisions and discovery periods for one watch."""

from __future__ import annotations

from pathlib import Path

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Select, Static

from ...DB.research_radar import RadarStore
from ...Subscriptions import radar_ranking as ranking
from ...Subscriptions.db_offload import run_db_off_loop
from ...Subscriptions.radar_trends import report
from ...Widgets.modal_dismissal import SafeModalDismissMixin


class DetailDialog(SafeModalDismissMixin, ModalScreen):
    CSS_PATH = str(
        Path(__file__).resolve().parents[2] / "css" / "screen_modal_research_radar.tcss"
    )
    SAFE_MODAL_CONTENT = "#radar-dialog"
    BINDINGS = [("escape", "request_safe_cancel", "Close")]

    def __init__(self, *, modal_id: str = "research-radar-modal"):
        super().__init__(id=modal_id)


class ExploreDialog(DetailDialog):
    """Keep the current paper selected as its rank changes."""

    def __init__(self, db, source, current, policy, open_url=None):
        super().__init__(modal_id="research-radar-explore-modal")
        self.db = db
        self.source = source
        self.current = current
        self.policy = policy
        self.open_url = open_url
        self.rows = []
        self.position = 0
        self.question = ""
        self.semantic = False
        self.busy = False
        self.confirm_clear = False

    def compose(self) -> ComposeResult:
        with Vertical(id="radar-dialog"):
            yield Static("Research Radar · Explore papers", classes="dialog-title")
            with VerticalScroll(id="radar-scroll"):
                yield Static(
                    "Research question · local preview only", classes="form-label"
                )
                yield Input(id="explore-question", compact=True, max_length=512)
                with Horizontal(classes="dialog-buttons button-group"):
                    yield Button("Rank by terms", id="explore-rank")
                    yield Button("Use local semantics", id="explore-semantic")
                yield Static("Loading papers…", id="explore-paper", markup=False)
                with Horizontal(classes="dialog-buttons button-group"):
                    yield Button("Previous", id="explore-prev")
                    yield Button("Next", id="explore-next")
                    yield Button("Open paper", id="explore-open")
                    yield Button("Toggle seed", id="explore-seed")
                yield Static(
                    "Feedback stays on this device and applies to this source across lists."
                )
                with Horizontal(classes="dialog-buttons button-group"):
                    yield Button("Relevant", id="explore-relevant")
                    yield Button("Irrelevant", id="explore-irrelevant")
                    yield Button("Already known", id="explore-already-known")
                    yield Button("Undo vote", id="explore-undo")
                yield Button("Clear all votes for this source", id="explore-clear")
                yield Static(
                    "Preview only · use Sources → Edit radar to review a new search.",
                    id="explore-preview",
                    markup=False,
                )
                yield Select(
                    [], id="explore-citations", prompt="Cited works from OpenAlex"
                )
                yield Button("Open citation", id="explore-cite")
                yield Static(
                    "Discovery trends · 1–5 comma-separated topics · three weeks ending yesterday (UTC)",
                    classes="form-label",
                )
                yield Input(id="explore-topics", compact=True, max_length=405)
                yield Button("Compare weeks", id="explore-trends")
                yield Static("", id="trend-report", markup=False)
                yield Select(
                    [], id="trend-papers", prompt="Matching papers by topic and day"
                )
                yield Button("Open matching paper", id="explore-match")
            with Horizontal(classes="dialog-buttons button-group"):
                yield Button("Close", id="explore-close")

    def on_mount(self) -> None:
        self._start("load")

    def _show(self) -> None:
        paper = self.query_one("#explore-paper", Static)
        refs = self.query_one("#explore-citations", Select)
        preview = self.query_one("#explore-preview", Static)
        if not self.rows:
            paper.update("No matching discoveries yet.")
            refs.set_options([])
            preview.update("")
            return
        row = self.rows[self.position]
        paper.update(
            f"{self.position + 1} of {len(self.rows)} · #{row.item_id} {row.title}\nScore {row.score:.2f} · {row.reason}\n{row.decision or 'Unrated'} · {'Seed' if row.seed else 'Not a seed'}"
        )
        preview.update(
            f"Suggested terms · {', '.join(row.suggestions) or 'none'}\nReview changes in Sources → Edit radar. {len(row.citations)} cited works available."
        )
        refs.set_options([(Text(url), url) for url in row.citations])

    def _start(self, action):
        self.busy = True
        self.run_worker(self._refresh(action), group="radar-explore", exclusive=True)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        action = (event.button.id or "").removeprefix("explore-")
        if action == "close":
            self.dismiss_safe_once(None)
            return
        if self.busy:
            self.notify("Still working on the last request.")
            return
        if not self.current():
            self.notify("Local context changed. Reopen Runs.")
            return
        clear = self.query_one("#explore-clear", Button)
        if action == "clear" and not self.confirm_clear:
            self.confirm_clear = True
            clear.label = "Confirm clear all votes"
            return
        self.confirm_clear = False
        clear.label = "Clear all votes for this source"
        if action in ("cite", "match", "open"):
            if action == "open":
                url = self.rows[self.position].url if self.rows else None
            else:
                selector = (
                    "#trend-papers" if action == "match" else "#explore-citations"
                )
                url = self.query_one(selector, Select).value
            if isinstance(url, str) and url and self.open_url:
                self.open_url(url)
            else:
                self.notify("Select a paper with a web address.")
        elif action in ("prev", "next"):
            if self.rows:
                self.position = (self.position + (1 if action == "next" else -1)) % len(
                    self.rows
                )
                self._show()
        elif action in ("trends", "rank", "semantic", "clear") or self.rows:
            self._start(action)

    async def _refresh(self, action):
        try:
            if not self.current():
                return
            self.policy.require_allowed(action_id="watchlists.items.detail.local")
            if action == "trends":
                topics = self.query_one("#explore-topics", Input).value.split(",")
                trends = await run_db_off_loop(
                    self.db, report, self.db, self.source, topics
                )
                if self.is_attached and self.current():
                    self.query_one("#trend-report", Static).update(
                        "\n\n".join(t.text for t in trends)
                    )
                    self.query_one("#trend-papers", Select).set_options(
                        [
                            (
                                Text(f"{t.label} · {p.day} · #{p.item_id} {p.title}"),
                                p.url,
                            )
                            for t in trends
                            for window in t.period_papers
                            for p in window
                            if p.url
                        ]
                    )
                return
            question = self.query_one("#explore-question", Input)
            if action == "load":
                saved = await run_db_off_loop(
                    self.db, RadarStore(self.db).get, self.source
                )
                question.value = saved.profile.query
            row = self.rows[self.position] if self.rows else None
            if action in ("load", "rank", "semantic"):
                self.semantic = action == "semantic"
                self.question = question.value
                row = None
            else:
                self.policy.require_allowed(action_id="watchlists.update.local")
                if action == "clear":
                    await run_db_off_loop(self.db, ranking.reset, self.db, self.source)
                elif action == "seed":
                    await run_db_off_loop(
                        self.db,
                        ranking.set_seed,
                        self.db,
                        self.source,
                        row.item_id,
                        not row.seed,
                    )
                else:
                    await run_db_off_loop(
                        self.db,
                        ranking.decide,
                        self.db,
                        self.source,
                        row.item_id,
                        None if action == "undo" else action,
                    )
            rows = await run_db_off_loop(
                self.db,
                ranking.rank,
                self.db,
                self.source,
                question=self.question,
                semantic=self.semantic,
            )
            if self.is_attached and self.current():
                self.rows = rows
                self.position = next(
                    (i for i, r in enumerate(rows) if row and r.item_id == row.item_id),
                    0,
                )
                self._show()
        except Exception:  # noqa: BLE001 - keep local content and policy errors private
            self.notify(
                "Check local permissions, question and topic lengths (1–80 characters).",
                severity="warning",
            )
        finally:
            self.busy = False
