"""Review a local academic source before enabling its polling clock."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalGroup, VerticalScroll
from textual.css.query import NoMatches
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Select, Static

from ...DB.research_radar import RadarStore, SavedProfile
from ...Research_Interop import radar as academic
from ...Research_Interop.radar import RadarProfile
from ...Subscriptions import radar_collection as radar
from ...Subscriptions.db_offload import run_db_off_loop
from ...Widgets.modal_dismissal import SafeModalDismissMixin

# Providers list papers days after the date they filter on. arXiv announces
# Thursday and Friday submissions on Sunday or Monday, later around holidays.
DEFAULT_OVERLAP = 7
# Each check reads the overlap again, ten pages at most. Ten records per page
# falls behind at about 12 papers a day.
DEFAULT_LIMIT = 50


@dataclass(frozen=True)
class Draft:
    profile: RadarProfile
    frequency: int
    destination: int | None
    new_list: str
    label: str


def _load(service, source):
    saved = RadarStore(service.db).get(source) if source else None
    rows = service.list_rail_watchlists()
    memberships = service.list_watchlists_for_source(source) if source else []
    return saved, rows, memberships


async def open_radar(
    owner,
    *,
    query: str = "",
    source: int | None = None,
    watchlist: int | None = None,
    local: Callable[[], bool],
    done: Callable,
) -> None:
    """Resolve local state off the UI thread and recheck the originating scope."""
    app = owner.app_instance
    service = app.watchlist_bundle_service
    policy = app.service_policy_enforcer
    if not local() or service is None or policy is None:
        owner.notify("Research Radar requires local Watchlists.", severity="warning")
        return

    def current():
        return (
            owner.is_mounted
            and local()
            and app.watchlist_bundle_service is service
            and app.service_policy_enforcer is policy
        )

    try:
        policy.require_allowed(action_id="watchlists.list.local")
        saved, rows, memberships = await run_db_off_loop(
            service.db, _load, service, source
        )
    except Exception:  # noqa: BLE001 - never display storage or policy payloads
        owner.notify("Could not open this local academic watch.", severity="error")
        return
    if not current() or owner.screen is not owner.app.screen:
        return
    dialog = RadarDialog(
        service, policy, current, query, rows, source, saved, memberships, watchlist
    )
    owner.app.push_screen(dialog, done)


class RadarDialog(SafeModalDismissMixin, ModalScreen[int | None]):
    """Preview and save the exact same local search settings."""

    CSS_PATH = str(
        Path(__file__).resolve().parents[2] / "css" / "screen_modal_research_radar.tcss"
    )
    SAFE_MODAL_CONTENT = "#radar-dialog"
    BINDINGS = [("escape", "request_safe_cancel", "Cancel")]

    def __init__(
        self,
        service,
        policy,
        current,
        query,
        rows,
        source,
        saved: SavedProfile | None,
        memberships,
        watchlist,
    ):
        super().__init__(id="research-radar-modal")
        self.service = service
        self.policy = policy
        self.current = current
        self.question = query
        self.rows = rows
        self.source = source
        self.saved = saved
        self.memberships = memberships
        self.wid = watchlist
        self.reviewed: Draft | None = None
        self.generation = 0
        self.saving = False
        self.previewing = False

    def compose(self) -> ComposeResult:
        profile = self.saved.profile if self.saved else None
        with Vertical(id="radar-dialog"):
            yield Static("Research Radar · Local", classes="dialog-title")
            with VerticalScroll(id="radar-scroll"):
                yield Static(
                    "Preview sends the query and dates to the selected providers. Terms filter results locally. Saved searches repeat while scheduling is on. Briefings may send matched terms and abstracts to your model.",
                    markup=False,
                )
                yield Static("Research question", classes="form-label")
                yield Input(
                    profile.query if profile else self.question,
                    id="radar-query",
                    compact=True,
                )
                yield Static("Providers", classes="form-label")
                yield Select(
                    [
                        ("arXiv and OpenAlex", "arxiv,openalex"),
                        ("arXiv", "arxiv"),
                        ("OpenAlex", "openalex"),
                        ("Crossref", "crossref"),
                        ("arXiv and Crossref", "arxiv,crossref"),
                        ("OpenAlex and Crossref", "openalex,crossref"),
                        ("All three", "arxiv,openalex,crossref"),
                    ],
                    value=",".join(
                        p
                        for p in ("arxiv", "openalex", "crossref")
                        if p in profile.providers
                    )
                    if profile
                    else "arxiv,openalex",
                    allow_blank=False,
                    id="radar-providers",
                    compact=True,
                )
                yield Static(
                    "Interactive search only\n"
                    + "\n".join(
                        f"{p} · {reason}"
                        for p, reason in academic.CAPABILITIES.items()
                        if reason
                    ),
                    markup=False,
                )
                yield Static(
                    "Optional OpenAlex filters · Find sends a name to OpenAlex. Select a specific ID before previewing. Clear the name and selection to remove a filter.",
                    markup=False,
                )
                for kind in academic.ENTITY_TYPES:
                    key = getattr(profile, kind, "")
                    yield Input(
                        placeholder=kind.title() + " name",
                        id=f"radar-{kind}-name",
                        compact=True,
                    )
                    yield Button(
                        Text(f"Find {kind}"), id=f"radar-find-{kind}", compact=True
                    )
                    options = [("Any " + kind, "")]
                    if key:
                        options.append((key, key))
                    yield Select(
                        options,
                        value=key,
                        allow_blank=False,
                        id=f"radar-{kind}",
                        compact=True,
                    )
                yield Select(
                    [
                        ("Any publication type", ""),
                        *(
                            (k.title(), k)
                            for k in (
                                "article",
                                "review",
                                "preprint",
                                "book",
                                "dataset",
                            )
                        ),
                    ],
                    value=getattr(profile, "publication_type", ""),
                    id="radar-type",
                    allow_blank=False,
                    compact=True,
                )
                for field, label, value in (
                    (
                        "require",
                        "Require all · comma separated",
                        ", ".join(profile.required) if profile else "",
                    ),
                    (
                        "exclude",
                        "Exclude any · comma separated",
                        ", ".join(profile.exclusions) if profile else "",
                    ),
                    (
                        "days",
                        "Initial lookback in days · 1–3650",
                        str(profile.lookback_days if profile else 7),
                    ),
                    (
                        "overlap",
                        f"Overlap in days · 0–30 · default {DEFAULT_OVERLAP}",
                        str(profile.overlap_days if profile else DEFAULT_OVERLAP),
                    ),
                    (
                        "limit",
                        f"Records per page · 1–100 · up to {radar.PAGES_PER_CHECK} pages per provider per check",
                        str(profile.limit if profile else DEFAULT_LIMIT),
                    ),
                    (
                        "hours",
                        "Check interval in hours · 1–8760",
                        str(self.saved.frequency / 3600 if self.saved else 24),
                    ),
                ):
                    yield Static(label, classes="form-label")
                    yield Input(value, id=f"radar-{field}", compact=True)
                yield Static(
                    "\n".join(
                        f"{key} · {basis}"
                        for key, basis in academic.DATE_LIMITS.items()
                    )
                    + "\nInteractive ranked snapshots have unknown completeness.",
                    markup=False,
                )
                if self.saved:
                    yield Static(
                        f"Edits affect all {len(self.memberships)} linked Watchlists. Pause or resume uses the last saved settings."
                    )
                if len(self.memberships) > 1:
                    yield Select(
                        [
                            ("Edit shared watch", "edit"),
                            ("Create independent copy", "copy"),
                        ],
                        value="edit",
                        allow_blank=False,
                        id="radar-action",
                        compact=True,
                    )
                with VerticalGroup(id="radar-destination"):
                    # Select prompts parse markup; a list may be named "[/]".
                    options = [(Text(row["name"]), row["id"]) for row in self.rows]
                    yield Static(
                        "Source label · appears in schedules", classes="form-label"
                    )
                    yield Input("Research Radar", id="radar-label", compact=True)
                    yield Static("Save to Watchlist", classes="form-label")
                    yield Select(
                        [("New Watchlist", 0), *options],
                        value=self.wid
                        if self.wid in dict((v, k) for k, v in options)
                        else 0,
                        id="radar-list",
                        allow_blank=False,
                        compact=True,
                    )
                    yield Input(
                        placeholder="Name for new Watchlist",
                        id="radar-name",
                        compact=True,
                    )
                yield Static(
                    "Preview the first page before saving.",
                    id="radar-results",
                    markup=False,
                )
            with Horizontal(classes="dialog-buttons button-group"):
                yield Button("Cancel", id="radar-cancel")
                yield Button("Preview", id="radar-preview")
                if self.saved:
                    yield Button(
                        "Resume" if self.saved.paused else "Pause", id="radar-pause"
                    )
                yield Button(
                    "Save watch", variant="primary", disabled=True, id="radar-save"
                )

    def on_mount(self) -> None:
        self.query_one("#radar-destination").display = not self.saved
        self.query_one("#radar-name").display = (
            self.query_one("#radar-list", Select).value == 0
        )
        self.query_one("#radar-query").focus()

    def _draft(self) -> Draft:
        def text(key):
            return self.query_one("#radar-" + key, Input).value.strip()

        def terms(key):
            return tuple(t.strip() for t in text(key).split(",") if t.strip())

        profile = RadarProfile(
            query=text("query"),
            providers=tuple(
                self.query_one("#radar-providers", Select).value.split(",")
            ),
            **{
                kind: self.query_one("#radar-" + kind, Select).value
                for kind in academic.ENTITY_TYPES
            },
            publication_type=self.query_one("#radar-type", Select).value,
            required=terms("require"),
            exclusions=terms("exclude"),
            limit=int(text("limit")),
            lookback_days=int(text("days")),
            overlap_days=int(text("overlap")),
        )
        hours = float(text("hours"))
        if not 1 <= hours <= 8760:
            raise ValueError
        copying = (
            len(self.memberships) > 1
            and self.query_one("#radar-action", Select).value == "copy"
        )
        wid = (
            self.query_one("#radar-list", Select).value
            if not self.saved or copying
            else None
        )
        return Draft(
            profile,
            round(hours * 3600),
            wid,
            text("name") if wid == 0 else "",
            text("label") if wid is not None else "",
        )

    def _notice(self, text, *, scroll=True):
        try:
            output = self.query_one("#radar-results", Static)
        except NoMatches:
            return  # The dialog closed while the request was in flight.
        output.update(text)
        if scroll:
            output.scroll_visible(animate=False)

    def _changed(self):
        self.generation += 1
        if self.reviewed or self.previewing:
            # Leave the field being typed in on screen.
            self._notice("Settings changed. Preview again.", scroll=False)
        self.previewing = False
        self.reviewed = None
        self.query_one("#radar-save", Button).disabled = True

    def on_input_changed(self, event: Input.Changed) -> None:
        self._changed()
        for kind in academic.ENTITY_TYPES:
            if event.input.id == f"radar-{kind}-name":
                selector = self.query_one("#radar-" + kind, Select)
                selector.set_options([("Any " + kind, "")])
                selector.value = ""

    async def _find(self, kind: str, name: str, generation: int) -> None:
        try:
            radar.authorize(self.policy)
            choices = await academic.lookup_entities(kind, name)
        except Exception:  # noqa: BLE001 - never show remote errors or query data
            if generation == self.generation:
                self._notice(
                    "Lookup unavailable. Check the name and local permissions."
                )
            return
        if self.current() and generation == self.generation:
            try:
                selector = self.query_one("#radar-" + kind, Select)
            except NoMatches:
                return
            selector.set_options(
                [
                    ("Any " + kind, ""),
                    *((Text(label), key) for key, label in choices.items()),
                ]
            )
            selector.value = ""
            self._notice(
                "Select a matching ID, then preview."
                if choices
                else "No matches. Refine the name."
            )
            selector.focus()

    def on_select_changed(self, event: Select.Changed) -> None:
        self._changed()
        if event.select.id == "radar-action":
            copying = event.value == "copy"
            self.query_one("#radar-destination").display = copying
            self.query_one("#radar-pause").display = not copying
            self.query_one("#radar-save", Button).label = (
                "Save copy" if copying else "Save watch"
            )
        if event.select.id == "radar-list":
            self.query_one("#radar-name").display = event.value == 0

    async def _perform_safe_cancel(self, *, source: str) -> None:
        if not self.saving:
            await super()._perform_safe_cancel(source=source)

    async def confirm_quit(self) -> bool:
        """Stay while a write runs, as Escape and Close do (ADR-299)."""
        if not self.saving:
            return True
        from ...Widgets.quit_while_working import refuse_quit_while_working

        return await refuse_quit_while_working(self, "The watch is still saving.")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if self.saving:
            return
        action = event.button.id
        if action == "radar-cancel":
            self.dismiss_safe_once(None)
            return
        if not self.current():
            self._notice("Local context changed. Reopen Research Radar.")
            return
        if action and action.startswith("radar-find-"):
            kind = action.removeprefix("radar-find-")
            self._changed()
            name = self.query_one(f"#radar-{kind}-name", Input).value.strip()
            self.run_worker(
                self._find(kind, name, self.generation),
                exclusive=True,
                group="radar-find",
            )
            return
        if action == "radar-pause":
            self._save(None)
            return
        try:
            draft = self._draft()
        except (ValueError, OverflowError):
            self._notice(
                "Check the question, lookback, overlap, result limit and interval."
            )
            return
        for kind in academic.ENTITY_TYPES:
            if self.query_one(
                f"#radar-{kind}-name", Input
            ).value.strip() and not getattr(draft.profile, kind):
                self._notice(f"Find and select a specific {kind} ID before previewing.")
                return
        if draft.profile.unsupported():
            self._notice(
                "Unsupported filters · "
                + ", ".join(draft.profile.unsupported())
                + " cannot apply "
                + ", ".join(draft.profile.filters())
                + ". Choose OpenAlex only."
            )
            return
        if action == "radar-preview":
            self._changed()
            self.previewing = True
            self._notice("Checking providers…")
            self.run_worker(
                self._preview(draft, self.generation),
                exclusive=True,
                group="radar-preview",
            )
        elif action == "radar-save" and draft == self.reviewed:
            self._save(draft)

    async def _preview(self, draft: Draft, generation: int):
        try:
            radar.authorize(self.policy)
            profile = draft.profile
            window = radar._window(profile, None, radar.now_utc().date())
            pages = await asyncio.gather(
                *(radar.fetch_page(profile, p, window) for p in profile.providers)
            )
        except Exception:  # noqa: BLE001 - no provider payloads in errors
            if generation == self.generation:
                self._notice("Preview unavailable. Check local search permissions.")
            return
        if generation != self.generation:
            return
        self.previewing = False
        if not self.current():
            self._notice("Local context changed. Reopen Research Radar.")
            return
        lines = [
            f"{window.start} to {window.end} · UTC · overlap {profile.overlap_days} days"
        ]
        if profile.required:
            lines.append("Local · require " + ", ".join(profile.required))
        if profile.exclusions:
            lines.append("Local · exclude " + ", ".join(profile.exclusions))
        creating = draft.destination is not None
        if creating and self.saved:
            label = next(
                (row["name"] for row in self.rows if row["id"] == draft.destination),
                draft.new_list,
            )
            lines.append(
                f"Independent copy in {label} only. Original watch and its {len(self.memberships)} memberships stay unchanged. Starts with empty history and feedback, analysis off."
            )
        for page in pages:
            examples = [(i, radar.explain_match(profile, i)) for i in page.items]
            hits = [i for i, (passed, _) in examples if passed]
            lines.append(academic.DATE_LIMITS[page.provider])
            lines.append(
                f"{page.provider} · {page.effective_query} · {page.reason or page.status} · {len(hits)} matches in {page.count} records"
            )
            if page.reason in academic.PAGE_RECOVERY:
                lines.append(academic.PAGE_RECOVERY[page.reason])
            for included in (True, False):
                lines.extend(
                    [
                        f"{str(i.get('title') or 'Untitled')[:120]} · {why}"
                        for i, (passed, why) in examples
                        if passed == included
                    ][:2]
                )
        if creating and not draft.label:
            lines.append("Name the source, then preview again.")
        elif creating and not draft.destination and not draft.new_list:
            lines.append("Choose or name a Watchlist, then preview again.")
        elif any(p.status in ("complete", "truncated") for p in pages):
            try:
                save = self.query_one("#radar-save", Button)
            except NoMatches:
                return
            self.reviewed = draft
            save.disabled = False
        self._notice("\n".join(lines))

    def _save(self, draft):
        self.saving = True
        self.run_worker(self._write(draft), exclusive=True, group="radar-save")

    async def _write(self, draft):
        try:
            if not self.current():
                raise PermissionError
            self.policy.require_allowed(
                action_id="watchlists.update.local"
                if self.saved and (draft is None or draft.destination is None)
                else "watchlists.create.local"
            )
            db = self.service.db
            if draft is None:
                saved = self.saved
                if not saved:
                    return
                if saved.paused:
                    radar.authorize(self.policy)
                await run_db_off_loop(
                    db,
                    RadarStore(db).edit,
                    self.source,
                    saved.revision,
                    saved.profile,
                    frequency=saved.frequency,
                    paused=not saved.paused,
                )
                sid = self.source
            else:
                radar.authorize(self.policy)
                sid = await run_db_off_loop(
                    db,
                    radar.save_watch,
                    db,
                    draft.label,
                    draft.profile,
                    watchlist_id=draft.destination,
                    new_list=draft.new_list,
                    frequency=draft.frequency,
                    source=self.source,
                    revision=self.saved.revision if self.saved else None,
                    copy_memberships=tuple(self.memberships)
                    if self.saved and draft.destination is not None
                    else None,
                    paused=self.saved.paused if self.saved else False,
                )
        except Exception:  # noqa: BLE001 - keep form available for retry
            self.saving = False
            self._notice(
                "Save failed. Check permissions or reopen to load newer settings."
            )
            return
        # The write is done. Close even if a quit prompt covers this dialog now.
        self.dismiss_safe_once_when_on_top(sid)
