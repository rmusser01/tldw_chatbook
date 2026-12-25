"""One local watch, one explicitly chosen workspace, no shared review state."""

from __future__ import annotations

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Select, SelectionList, Static
from textual.worker import get_current_worker

from ...Research_Workspace import QualifiedWorkspaceRef
from ...Research_Workspace.quick_notes import ResearchNoteConflictError
from ...Subscriptions import radar_pairs, radar_synthesis
from ...Subscriptions.db_offload import run_db_off_loop
from ...Subscriptions.radar_ranking import rank
from ...Subscriptions.radar_review import DESTINATION, ReviewSession
from .radar_explore import DetailDialog


class ReviewDialog(DetailDialog):
    def __init__(self, session: ReviewSession):
        super().__init__(modal_id="research-radar-review-modal")
        self.session = session
        self.comparison = None
        self.draft = None
        self.pair = None
        self._review_worker = None
        self._status = ""
        self.generation = 0

    def compose(self) -> ComposeResult:
        with Vertical(id="radar-dialog"):
            yield Static("Research Radar · Evidence review", classes="dialog-title")
            with VerticalScroll(id="radar-scroll"):
                yield Static(
                    "Select papers with Space · up to 12", classes="form-label"
                )
                yield SelectionList(id="review-papers")
                yield Static(
                    "Choose two distinct works with ready cards to review or revisit a pair. Judgments stay with this watch."
                )
                yield Button("Review pair", id="review-pair")
                yield Static("", id="pair-result", markup=False)
                with Horizontal(classes="dialog-buttons button-group"):
                    yield Button("Confirm", id="review-confirm", disabled=True)
                    yield Button("Dismiss", id="review-dismiss", disabled=True)
                yield Static("Compare with Library", classes="form-label")
                yield Static(DESTINATION, id="review-route")
                yield Select(
                    [], prompt="Choose a Local workspace", id="review-workspace"
                )
                yield Static(
                    "Only selected notes and media will be read. Choose up to 12."
                )
                yield SelectionList(id="review-evidence")
                yield Button("Allow and compare locally", id="review-compare")
                yield Static("", id="review-result", markup=False)
                yield Static(
                    "Synthesis · append paper evidence to an existing note",
                    classes="form-label",
                )
                yield Select(
                    [], prompt="Choose the destination note", id="review-target"
                )
                yield Button("Preview additions", id="review-draft", disabled=True)
                yield Static("", id="review-diff", markup=False)
                yield SelectionList(id="review-additions")
                with Horizontal(classes="dialog-buttons button-group"):
                    yield Button("Append selected", id="review-accept", disabled=True)
                    yield Button("Discard draft", id="review-discard")
            yield Static("", id="review-status", markup=False)
            with Horizontal(classes="dialog-buttons button-group"):
                yield Button("Close", id="review-close")

    def _message(self, text):
        self._status = text
        self.query_one("#review-status", Static).update(text)

    async def _perform_safe_cancel(self, *, source: str) -> None:
        if self._active_action != "accept":
            await super()._perform_safe_cancel(source=source)

    async def confirm_quit(self) -> bool:
        """Stay while a write runs, as Escape and Close do (ADR-299)."""
        if not self._active_action == "accept":
            return True
        from ...Widgets.quit_while_working import refuse_quit_while_working

        return await refuse_quit_while_working(self, "The note is still saving.")

    def _clear_draft(self):
        self.draft = None
        self.query_one("#review-diff", Static).update("")
        self.query_one("#review-additions", SelectionList).clear_options()
        self.query_one("#review-accept", Button).disabled = True

    def _clear(self):
        self._clear_draft()
        self.comparison = None
        self.query_one("#review-result", Static).update("")
        self.query_one("#review-draft", Button).disabled = True

    def _show_pair(self, pair):
        self.pair = pair
        self.query_one("#pair-result", Static).update(pair.text if pair else "")
        for button in ("confirm", "dismiss"):
            self.query_one("#review-" + button, Button).disabled = (
                not pair or pair.kind not in ("replication", "contradiction")
            )

    def on_mount(self) -> None:
        self._start("load")
        self.set_interval(5, self._recheck)

    @property
    def _active_action(self) -> str | None:
        worker = self._review_worker
        return worker.name if worker and not worker.is_finished else None

    def _recheck(self):
        if (
            not self._active_action
            and (self.comparison or self.pair)
            and self.app.screen is self
        ):
            self._start("validate")

    @on(Select.Changed, "#review-workspace")
    def workspace_changed(self, event: Select.Changed) -> None:
        self.generation += 1
        self._clear()
        self.query_one("#review-evidence", SelectionList).clear_options()
        self.query_one("#review-target", Select).set_options([])
        if isinstance(event.value, QualifiedWorkspaceRef):
            self._start("catalog")

    @on(Select.Changed, "#review-target")
    def target_changed(self) -> None:
        self._clear_draft()

    @on(SelectionList.SelectedChanged, "#review-evidence")
    @on(SelectionList.SelectedChanged, "#review-papers")
    def selection_changed(self, event: SelectionList.SelectedChanged) -> None:
        self.generation += 1
        self._clear()
        if event.control.id == "review-papers":
            self._show_pair(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        action = (event.button.id or "").removeprefix("review-")
        if self._active_action == "accept":
            return  # "Saving…" is on screen. A note write is never replaced.
        if action == "close":
            self.dismiss_safe_once(None)
        elif action == "discard":
            self.generation += 1
            self._clear_draft()
            self._message("Draft discarded.")
        elif self._active_action in (None, "validate"):
            # Explicit actions recheck their own inputs. They may supersede
            # a periodic read, but never interrupt another foreground action.
            self._start(action)
        else:
            self.notify("Still working on the last request.")

    def _start(self, action):
        if action == "accept":
            # Selection changes would replace or invalidate the write.
            self.query_one("#radar-scroll").disabled = True
        self._review_worker = self.run_worker(
            self._run_action(action), name=action, group="review-action", exclusive=True
        )

    async def _run_action(self, action):
        session = self.session
        db = session.db
        generation = self.generation
        working = ""

        def live():
            return (
                self.is_attached
                and self.app.screen is self
                and session.current()
                and generation == self.generation
            )

        try:
            session.check()
            ids = self.query_one("#review-papers", SelectionList).selected
            ref = self.query_one("#review-workspace", Select).value
            evidence = self.query_one("#review-evidence", SelectionList)
            if action == "validate":
                if self.comparison:
                    await session.validate(self.comparison)
                if self.pair:
                    await run_db_off_loop(db, radar_pairs.validate_pair, db, self.pair)
                return
            working = "Saving…" if action == "accept" else "Working…"
            self._message(working)
            if action == "load":
                rows = await run_db_off_loop(db, rank, db, session.source)
                if self.is_attached and session.current():
                    self.query_one("#review-papers", SelectionList).add_options(
                        [(Text(f"#{r.item_id} {r.title}"), r.item_id) for r in rows]
                    )
                workspaces = await session.workspaces()
                if self.is_attached and session.current():
                    self.query_one("#review-workspace", Select).set_options(
                        [(Text(w.name), w.ref) for w in workspaces]
                    )
                    if not workspaces:
                        self._message(
                            "No named Local workspace available. Paper pairs are still available."
                        )
            elif action == "catalog":
                sources = await session.catalog(ref)
                if (
                    self.is_attached
                    and session.current()
                    and ref == self.query_one("#review-workspace", Select).value
                ):
                    evidence.add_options(
                        [(Text(f"{s.kind} · {s.title or s.item}"), s) for s in sources]
                    )
                    self.query_one("#review-target", Select).set_options(
                        [
                            (Text(s.title or s.item), s.item)
                            for s in sources
                            if s.kind == "note"
                        ]
                    )
                    if not sources:
                        self._message(
                            "No accessible notes or media in this workspace scope."
                        )
            elif action in ("pair", "confirm", "dismiss"):
                if len(ids) != 2:
                    self._message("Select exactly two papers.")
                    return
                session.policy.require_allowed(action_id="watchlists.update.local")
                if action == "pair":
                    pair = await run_db_off_loop(
                        db, radar_pairs.inspect_pair, db, session.source, *ids
                    )
                else:
                    pair = await run_db_off_loop(
                        db,
                        radar_pairs.judge,
                        db,
                        self.pair,
                        "confirmed" if action == "confirm" else "dismissed",
                    )
                if live():
                    self._show_pair(pair)
            elif action == "compare":
                self._clear()
                if (
                    not isinstance(ref, QualifiedWorkspaceRef)
                    or not ids
                    or not evidence.selected
                ):
                    self._message("Choose papers, a workspace and Library evidence.")
                    return
                result = await session.compare(
                    ref, ids, evidence.selected, consent=True
                )
                if live():
                    self.comparison = result
                    self.query_one("#review-result", Static).update(result.text)
                    self.query_one("#review-draft", Button).disabled = False
            elif action == "draft":
                target = self.query_one("#review-target", Select).value
                if not isinstance(target, str):
                    self._message("Choose a destination note.")
                    return
                self._clear_draft()
                draft = await radar_synthesis.propose(session, self.comparison, target)
                if live() and self.query_one("#review-target", Select).value == target:
                    self.draft = draft
                    self.query_one("#review-diff", Static).update(draft.diff)
                    self.query_one("#review-additions", SelectionList).add_options(
                        [
                            (Text(a.content.splitlines()[0]), i)
                            for i, a in enumerate(draft.additions)
                        ]
                    )
                    self.query_one(
                        "#review-accept", Button
                    ).disabled = not draft.additions
            elif action == "accept":
                chosen = self.query_one("#review-additions", SelectionList).selected
                if not chosen:
                    self._message("Select additions with Space.")
                    return
                saved = await radar_synthesis.accept(session, self.draft, chosen)
                # The note is written. Report it even under a quit prompt.
                if self.is_attached:
                    self._clear()
                    self._message(f"Saved selected additions · note v{saved.version}.")
        except (ValueError, ResearchNoteConflictError):
            if self.is_attached:
                self._clear()
                self._show_pair(None)
                self._message(
                    "Check selection or changed note and evidence. Review again."
                )
        except Exception:  # noqa: BLE001 - never surface private content or policy details
            if self.is_attached:
                self._clear()
                self._show_pair(None)
                self._message(
                    "Local evidence unavailable or access changed. Reopen review."
                )
        finally:
            self._settle(action, working)

    def _settle(self, action, working) -> None:
        # A replacement action owns the status line once it has started.
        if not self.is_attached or self._review_worker is not get_current_worker():
            return
        if working and self._status == working:
            self._message("")
        if action == "accept":
            self.query_one("#radar-scroll").disabled = False
            if self.focused is None:
                self.query_one("#review-close", Button).focus()
