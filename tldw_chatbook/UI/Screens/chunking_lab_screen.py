"""Library-owned local authoring screen with durable, recoverable A/B state."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import time
from collections import deque
from functools import partial
from typing import ClassVar

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Input, OptionList, Select, Static, TextArea

from tldw_chatbook.Chunking import lab_state
from tldw_chatbook.Chunking.lab_models import RunResult
from tldw_chatbook.Chunking.lab_preflight import current_local_runtime, prepare_recipe
from tldw_chatbook.Chunking.lab_recovery import (
    MAX_ENVELOPE_BYTES,
    export_recovery,
    parse_recovery,
)
from tldw_chatbook.RAG_Admin.chunking_lab_service import (
    ExpectedTemplate,
    save_lab_template,
)
from tldw_chatbook.UI.Chunking_Lab_Modules import ChunkingTemplatesChanged
from tldw_chatbook.UI.Chunking_Lab_Modules.dialogs import LabDialog, TemplateDialog
from tldw_chatbook.UI.Chunking_Lab_Modules.editor_region import EditorRegion
from tldw_chatbook.UI.Chunking_Lab_Modules.results_region import ResultsRegion
from tldw_chatbook.UI.Chunking_Lab_Modules.sample_region import (
    SAMPLE_BYTES,
    RevisionTextArea,
    SampleRegion,
    read_sample_excerpt,
    read_sample_file,
    sample_source_label,
)
from tldw_chatbook.UI.Navigation.base_app_screen import BaseAppScreen
from tldw_chatbook.UI.Navigation.screen_registry import resolve_screen_route
from tldw_chatbook.Utils.path_validation import validate_path_simple
from tldw_chatbook.Utils.private_paths import (
    PrivateFileWritePrecondition,
    atomic_private_write_bytes,
    open_private_binary,
)


def _validation(draft: dict) -> str:
    if draft["parse_error"]:
        error = draft["parse_error"]
        return f"JSON line {error['line']}, column {error['column']}: {error['message']}. Correct it or Discard invalid edit."
    if draft["pending_controls"]:
        return (
            "Incomplete controls: "
            + ", ".join(draft["pending_controls"])
            + ". Correct them or Discard invalid edit before using JSON."
        )
    try:
        prepare_recipe(
            json.loads(draft["parsed_json"]), runtime=current_local_runtime()
        )
    except (TypeError, ValueError) as exc:
        return f"{exc}. Incompatible options are preserved; edit them explicitly in Full JSON."
    return "Ready for local preview. Advanced metadata is preserved; classifier rules do not run."


def _save_payload(session, role: str) -> tuple[dict, dict, dict | None, str]:
    candidate_id, candidate = next(
        (key, value)
        for key, value in session.candidates.items()
        if value["role"] == role
    )
    if role == "A":
        recipe = candidate["pinned_recipe"]
        body = json.loads(recipe["authored_json"])
        effective = json.loads(recipe["effective_json"])
        for section in ("preprocessing", "chunking", "postprocessing"):
            body[section] = effective[section]
        record = candidate.get("template_record") or {}
        fields = {
            key: record.get(key, [] if key == "tags" else "")
            for key in ("name", "description", "tags")
        }
        expected = (
            {
                key: record[key]
                for key in ("id", "uuid", "version", "is_builtin")
                if key in record
            }
            if all(key in record for key in ("id", "uuid", "version"))
            else None
        )
    else:
        draft = candidate["draft"]
        if draft["parse_error"] or draft["pending_controls"]:
            raise ValueError(
                "Correct or discard the current invalid edit before saving B"
            )
        body, fields, expected = (
            json.loads(draft["parsed_json"]),
            draft["record_fields"],
            draft["expected_record"],
        )
    prepare_recipe(body, runtime=current_local_runtime())
    return body, lab_state.captured_record_fields(fields), expected, candidate_id


def _export_template(session) -> bytes:
    """Preserve a syntactically valid authored object without Run/Save admission."""
    candidate = next(
        value for value in session.candidates.values() if value["role"] == "B"
    )
    draft = candidate["draft"]
    body = json.loads(draft["raw_json"])
    if not isinstance(body, dict):
        raise TypeError(
            "Template export requires a JSON object; use recovery export to preserve any raw draft"
        )
    return json.dumps(
        {
            **lab_state.captured_record_fields(draft["record_fields"]),
            "template_json": body,
            "version": "1.0",
            "source": "tldw_chatbook",
        },
        ensure_ascii=False,
        indent=2,
    ).encode("utf-8")


def _write_selected_file(selected: str, payload: bytes, overwrite: bool) -> None:
    path = validate_path_simple(selected, probe_existing=False)
    if not path.is_absolute():
        raise ValueError("Choose an absolute output path")
    precondition = PrivateFileWritePrecondition.missing()
    if path.exists():
        if not overwrite:
            raise ValueError(
                "File already exists; explicitly choose Replace existing file"
            )
        with open_private_binary(path) as opened:
            precondition = PrivateFileWritePrecondition.from_opened(opened)
    atomic_private_write_bytes(path, payload, target_precondition=precondition)


def _inspect_recovery(selected: str) -> tuple[bytes, str]:
    """Read and validate once for bounded inspection, with no store authority."""
    path = validate_path_simple(selected, require_exists=True)
    if not path.is_file():
        raise ValueError("Choose a regular recovery JSON file")
    with path.open("rb") as stream:
        payload = stream.read(MAX_ENVELOPE_BYTES + 1)
    imported = parse_recovery(payload)
    sample = imported.samples[imported.view["sample_hash"]]
    lines = [
        f"Sample: {len(sample['text']):,} characters · {len(sample['text'].encode('utf-8')):,} UTF-8 bytes",
        "Sample preview: "
        + sample["text"][:240]
        + ("…" if len(sample["text"]) > 240 else ""),
    ]
    for candidate in sorted(
        imported.candidates.values(), key=lambda value: value["role"]
    ):
        record = (
            (candidate.get("draft") or {}).get("record_fields")
            or candidate.get("template_record")
            or {}
        )
        lines.append(
            f"{candidate['role']}: {record.get('name', '')[:80] or 'Unnamed recipe'}"
        )
    for result in imported.results.values():
        report = result.get("report")
        lines.append(
            f"Retained result: {result['status']} · {len(report['chunks']) if report else 0:,} chunks · {result['request']['recipe']['runtime']['backend'][:80]}"
        )
    lines.append(
        "Replacement preserves the displaced session for Undo restore until a content edit."
    )
    return payload, "\n".join(lines)


def _inspection_runs(session, candidate_id: str) -> tuple[str | None, str | None]:
    """Keep current batch membership distinct from retained successful evidence."""
    candidate = session.candidates[candidate_id]
    current, previous = (
        candidate.get("current_run_id"),
        candidate.get("previous_run_id"),
    )
    if session.batch:
        member = next(
            (
                key
                for key, request in session.batch["requests"].items()
                if request["candidate_id"] == candidate_id
            ),
            None,
        )
        if member is not None and member != current:
            if session.results.get(current, {}).get("status") == "completed":
                previous = current
            current = member
    return current, previous


# 10 ms turns to wait for a change still on its way here: about 3 s, where a change
# normally needs a few milliseconds. Turns, so a stalled loop cannot use them up.
EDIT_WAIT_TURNS = 300
# After this many turns, about 0.3 s, the message line says that the Lab waits.
EDIT_NOTICE_TURNS = 30
EDIT_NOTICE = "Waiting for your last change to reach the draft…"
# A leave this soon after a refused one was asked for before the user could read why,
# for example by a second Escape that had to queue. It is refused too.
REFUSAL_READ_SECONDS = 1
# Labels that a field's id does not give away; "lab-name" is simply "Name".
FIELD_LABELS = {
    "lab-sample-text": "Sample",
    "lab-max-size": "Maximum size",
    "lab-min-size": "Minimum chunk size",
    "lab-preserve": "Preserve sentences",
    "lab-json": "Full JSON",
}


class ChunkingLabScreen(BaseAppScreen):
    """Compose native sample, authoring and captured-result regions."""

    BINDINGS: ClassVar = [
        # task-32064: the Lab is opened from Library and had no way back but
        # its own Back button -- Escape, the exit every other Library surface
        # answers to, did nothing.
        Binding("escape", "lab_back", "Back to Library"),
        Binding("r", "lab_run", "Run B", show=False),
        Binding("p", "lab_pin", "Pin A", show=False),
        Binding("s", "lab_save", "Save B", show=False),
    ]
    BUNDLED_CSS = """
    ChunkingLabScreen #lab-title, ChunkingLabScreen #lab-status, ChunkingLabScreen #lab-message { height: auto; padding: 0 1; }
    ChunkingLabScreen #lab-title { text-style: bold; background: $surface; }
    ChunkingLabScreen #lab-controls, ChunkingLabScreen #lab-actions { height: 3; }
    ChunkingLabScreen #lab-controls Button, ChunkingLabScreen #lab-actions Button { min-width: 8; width: auto; padding: 0 1; }
    ChunkingLabScreen #lab-menu-slot { width: 1fr; min-width: 20; height: 3; }
    ChunkingLabScreen #lab-menu { width: 100%; }
    ChunkingLabScreen #lab-work { height: 1fr; min-height: 0; }
    ChunkingLabScreen #lab-inputs { width: 2fr; height: 1fr; min-width: 0; }
    ChunkingLabScreen #lab-results-scroll { width: 3fr; height: 1fr; min-width: 0; min-height: 0; }
    ChunkingLabScreen #lab-result-choices { height: 1; }
    ChunkingLabScreen #lab-result-choices Button { height: 1; min-width: 10; width: auto; padding: 0 1; }
    ChunkingLabScreen ResultsRegion { width: 1fr; height: 1fr; min-width: 0; }
    ChunkingLabScreen.-narrow #lab-inputs, ChunkingLabScreen.-narrow #lab-results-scroll { width: 1fr; }
    ChunkingLabScreen.-narrow #lab-actions { height: 1; }
    ChunkingLabScreen.-narrow ResultsRegion { height: 20; min-height: 20; }
    ChunkingLabScreen.-narrow #result-tables { height: 7; min-height: 7; }
    ChunkingLabScreen.-narrow #chunk-inspector { height: 5; min-height: 5; }
    """

    def __init__(self, app_instance, **kwargs):
        super().__init__(app_instance, "chunking_lab", **kwargs)
        self.nav_bar_active = "library"
        self.coordinator = None
        self.return_route = "library"
        self.local_media_id = None
        self._ready = asyncio.Event()
        self._unsubscribe = None
        self._edits = deque()
        self._edit_task = None
        self._render_generation = 0
        self._input_generation = 0
        self._sample_load_generation = 0
        self._sample_input_revision = 0
        self._editor_input_revisions = {}
        self._late_changes = {}
        self._late_told = float("-inf")
        self._late_refusal = ""
        self._before_notice = ""
        self._locked_focus = None
        self._rendered_session = None
        self._results_cache = {}
        self._result_epoch = None
        self._result_revisions = {}
        self._active_region = "sample"
        self._initializing = True
        self._leaving = False
        self._pin_ready = False

    def compose_content(self) -> ComposeResult:
        yield Static(
            "Chunking Lab · Library · Local execution", id="lab-title", markup=False
        )
        yield Static("Loading local recovery…", id="lab-status", markup=False)
        with Horizontal(id="lab-controls"):
            yield Button("Back", id="lab-back")
            yield Button("Sample", id="lab-show-sample")
            yield Button("Configure", id="lab-show-configure")
            yield Button("Results", id="lab-show-results")
            with Vertical(id="lab-menu-slot"):
                yield Select(
                    [
                        (label, value)
                        for label, value in (
                            ("Load text file", "sample-file"),
                            ("Load explicit excerpt", "excerpt"),
                            ("Saved templates", "catalog"),
                            ("Import template JSON", "import-template"),
                            ("Export template B", "export-template"),
                            ("Export recovery", "export-recovery"),
                            ("Restore recovery", "restore"),
                            ("Undo restore", "undo-restore"),
                            ("Clear local recovery", "clear"),
                        )
                    ],
                    prompt="Files / Recovery",
                    id="lab-menu",
                )
        with Horizontal(id="lab-actions"):
            for label, identity in (
                ("Run B", "run"),
                ("Run both", "both"),
                ("Cancel", "cancel"),
                ("Pin A", "pin"),
                ("Save A", "save-a"),
                ("Save B", "save-b"),
                ("Retry", "retry"),
            ):
                yield Button(
                    label,
                    id=f"lab-{identity}",
                    disabled=True,
                    variant="primary" if identity == "run" else "default",
                )
        yield Static(
            "Full sample text and completed results are stored locally for recovery.",
            id="lab-message",
            markup=False,
        )
        with Horizontal(id="lab-work"):
            with Vertical(id="lab-inputs"):
                yield SampleRegion(id="lab-sample", disabled=True)
                yield EditorRegion(id="lab-editor", disabled=True)
            with VerticalScroll(id="lab-results-scroll"):
                with Horizontal(id="lab-result-choices"):
                    for side in ("a", "b"):
                        yield Button(
                            f"{side.upper()} current",
                            id=f"lab-current-{side}",
                            disabled=True,
                        )
                        yield Button(
                            f"{side.upper()} Previous",
                            id=f"lab-previous-{side}",
                            disabled=True,
                        )
                yield ResultsRegion(id="lab-results")

    def apply_navigation_context(self, context: dict) -> None:
        route = context.get("return_route", "library")
        self.return_route = (
            route
            if isinstance(route, str)
            and route != "chunking_lab"
            and resolve_screen_route(route)
            else "library"
        )
        media_id = context.get("local_media_id")
        if media_id is not None and (type(media_id) is not int or media_id < 1):
            raise ValueError("Chunking Lab requires a positive local media ID")
        self.local_media_id = media_id

    def on_mount(self) -> None:
        """Configure layout and defer recovery initialization until after refresh."""
        # Textual 8 binds TextArea F6 to select_line. Release only this screen's
        # instance maps so ADR-299's app-global pane key can reach its delegate.
        for editor in self.query(TextArea):
            editor._bindings.key_to_bindings.pop("f6", None)
        self._layout()
        # Mount dispatch can yield before Textual marks this screen mounted.
        # Starting earlier makes _load's teardown guard abandon initialization.
        self.call_after_refresh(
            self.run_worker,
            self._load,
            group="lab-load",
            exclusive=True,
            exit_on_error=False,
        )

    async def wait_until_ready(self) -> None:
        """Wait for load completion, including a visible failed-load outcome."""
        await self._ready.wait()

    async def _load(self) -> None:
        if not self.is_mounted or not self.query("#lab-message"):
            return
        self._ready.clear()
        try:
            owner = await self.app_instance.get_chunking_lab_coordinator()
            if not self.is_mounted or not self.query("#lab-message"):
                return
            self.coordinator = owner
            self._unsubscribe = self.coordinator.subscribe(self._coordinator_changed)
            region = self.coordinator.session.view.get("region", "sample")
            self._active_region = (
                region if region in ("sample", "configure", "results") else "sample"
            )
            self._initializing = False
            await self._refresh_session()
            if self.coordinator.recovery_warning:
                self._message(
                    "Recovered the previous valid local checkpoint; the newest checkpoint could not be read. Review the restored draft before continuing."
                )
            if self.local_media_id is not None:
                media_id, self.local_media_id = self.local_media_id, None
                try:
                    await self._load_local_media(media_id)
                except (ValueError, TypeError, OSError) as exc:
                    self._message(
                        f"Could not load Library source: {exc}. Your recovered draft is unchanged."
                    )
        except Exception as exc:  # noqa: BLE001 - load boundary must retain unavailable recovery, never replace it.
            if not self.is_mounted or not self.query("#lab-message"):
                return
            self._message(
                f"Could not load local recovery ({type(exc).__name__}). Retry reads it again; no empty draft is writable."
            )
            self.query_one("#lab-status", Static).update("Recovery load failed")
            self.query_one("#lab-retry", Button).disabled = False
        finally:
            self._ready.set()
            self._refresh_action_support()

    def _message(self, text: str) -> None:
        self.query_one("#lab-message", Static).update(text)

    def _coordinator_changed(self, event) -> None:
        if self.is_mounted:
            self._observe_result_revisions()
            self.run_worker(
                self._refresh_session,
                group="lab-render",
                exclusive=True,
                exit_on_error=False,
            )

    def _observe_result_revisions(self) -> None:
        """Remember result publication before any later UI delta advances revision."""
        if self.coordinator is None:
            return
        session = self.coordinator.session
        if self._result_epoch != session.epoch:
            self._result_epoch = session.epoch
            self._result_revisions.clear()
        self._result_revisions = {
            run_id: self._result_revisions.get(run_id, session.revision)
            for run_id in session.results
        }

    def _b_id(self, session=None) -> str:
        return next(
            key
            for key, value in (session or self.coordinator.session).candidates.items()
            if value["role"] == "B"
        )

    def queue_edit(self, operation, *args, applicable=None, **kwargs) -> None:
        """Queue a delta, never a stale whole-session computation."""
        if self._initializing or self.coordinator is None:
            return
        self._observe_result_revisions()
        self._input_generation += 1
        self._edits.append((partial(operation, *args, **kwargs), applicable))
        if self._edit_task is None or self._edit_task.done():
            self._edit_task = asyncio.create_task(self._apply_edits())

    async def _apply_edits(self) -> None:
        while True:
            while self._edits:
                edit, applicable = self._edits.popleft()
                while True:
                    if applicable is not None and not applicable():
                        break
                    before = self.coordinator.session
                    if self.coordinator.guarded:
                        await asyncio.sleep(0.01)
                        continue
                    try:
                        changed = await asyncio.to_thread(edit, before)
                        if applicable is not None and not applicable():
                            break
                        if self.coordinator.session is not before:
                            continue
                        self._observe_result_revisions()
                        self.coordinator.set_session(changed)
                    except (ValueError, TypeError, RuntimeError) as exc:
                        self._message(str(exc))
                    break
            await self._refresh_session(edit_complete=True)
            # Rendering yields: retain ownership of deltas queued during it.
            if not self._edits:
                return

    def _unhandled_changes(self) -> dict[str, int]:
        """The newest change of each field that this screen has not handled yet.

        A change crosses several message queues on its way here. Until it arrives
        the draft lacks it, so renders leave the fields alone and drains wait.
        """
        handled = {
            "lab-sample-text": self._sample_input_revision,
            **self._editor_input_revisions,
        }
        return {
            field.id: field.revision
            for field in self.query("RevisionInput, RevisionSelect, RevisionTextArea")
            if field.revision != handled.get(field.id, 0)
        }

    def _late_labels(self) -> str:
        """The fields of the unhandled changes, as the user knows them."""
        return ", ".join(
            FIELD_LABELS.get(key, key.removeprefix("lab-").capitalize())
            for key in self._unhandled_changes()
        )

    def _refuse(self, consequence: str) -> str:
        """The reason to show for a wait that ran out; it goes once untrue."""
        self._late_refusal = (
            f"Your last change ({self._late_labels()}) has not reached the draft yet, "
            f"so {consequence}"
        )
        return self._late_refusal

    def _late_changes_arrived(self) -> None:
        """The draft has every change now: take back what said otherwise."""
        shown = str(self.query_one("#lab-message", Static).content)
        if shown == EDIT_NOTICE:
            shown = self._before_notice
            self._message(shown)
        if shown and shown == self._late_refusal:
            self._message("Your last change has reached the draft now.")
        self._late_refusal = ""
        self._late_changes, self._late_told = {}, float("-inf")

    async def drain_edits(self, told: dict[str, int] | None = None) -> None:
        """Apply all edits made so far, before any Run/Save/export/leave snapshot.

        Args:
            told: Late changes the user was told about and now leaves without.

        Raises:
            TimeoutError: If another change is still on its way when the wait runs out.
        """
        for turn in range(EDIT_WAIT_TURNS):
            # Sleep first: a field may not have handled its last key itself yet.
            await asyncio.sleep(0.01)
            if self._unhandled_changes().items() <= (told or {}).items():
                return await self._settle_edits()
            if turn == EDIT_NOTICE_TURNS:
                # None if the Lab was closed during the wait.
                for line in self.query("#lab-message").results(Static):
                    if str(line.content) != EDIT_NOTICE:
                        self._before_notice = str(line.content)
                    line.update(EDIT_NOTICE)
        raise TimeoutError(
            self._refuse(
                "nothing was done. Try again. If this repeats, edit that field once more."
            )
        )

    async def _settle_edits(self) -> None:
        """Apply the edits this screen already has, without waiting for others."""
        while self._edits or (
            self._edit_task is not None and not self._edit_task.done()
        ):
            if self._edit_task is None or self._edit_task.done():
                self._edit_task = asyncio.create_task(self._apply_edits())
            await asyncio.shield(self._edit_task)

    @on(SampleRegion.Changed)
    def sample_changed(self, event: SampleRegion.Changed) -> None:
        event.stop()
        self._sample_input_revision = event.revision
        self.queue_edit(
            lambda session: lab_state.replace_sample(
                session, event.text, {"kind": "paste"}
            )
        )

    @on(EditorRegion.Edited)
    def editor_changed(self, event: EditorRegion.Edited) -> None:
        event.stop()
        self._editor_input_revisions[event.widget_id] = event.revision
        self._queue_editor_edit(event.kind, event.field, event.value)

    def _queue_editor_edit(self, kind: str, field: str, value: str) -> None:
        if kind == "record":
            field = "tags_text" if field == "tags" else field
            self.queue_edit(
                lambda session: lab_state.edit_record_fields(
                    session, self._b_id(session), {field: value}
                )
            )
        elif kind == "json":
            self.queue_edit(
                lambda session: lab_state.edit_json(session, self._b_id(session), value)
            )
        else:
            self.queue_edit(
                lambda session: lab_state.edit_control(
                    session, self._b_id(session), field, value
                )
            )

    async def _refresh_session(self, *, edit_complete: bool = False) -> None:
        if (
            self.coordinator is None
            or not self.is_mounted
            or not self.query("#lab-message")
        ):
            return
        self._observe_result_revisions()
        self._render_generation += 1
        generation, inputs = self._render_generation, self._input_generation
        session = self.coordinator.session
        draft = session.candidates[self._b_id(session)]["draft"]
        validation, document = await asyncio.to_thread(
            lambda: (
                _validation(draft),
                json.loads(draft["parsed_json"]) if draft["parsed_json"] else {},
            )
        )
        a = b = None
        pin_ready = False
        stale = set()
        previous_ids, previous_sides = set(), set()
        choices = session.view.get("result_choices", {})
        current_complete = True
        controls = {}
        for candidate_id, candidate in session.candidates.items():
            current_id, previous_id = _inspection_runs(session, candidate_id)
            current_complete &= (
                session.results.get(current_id, {}).get("status") == "completed"
            )
            previous = choices.get(candidate_id) == "previous"
            run_id = previous_id if previous else current_id
            controls[candidate["role"]] = (previous_id is not None, previous)
            if previous:
                previous_sides.add(candidate["role"])
                if run_id is not None:
                    previous_ids.add(run_id)
            result = None
            if run_id in session.results:
                stored = session.results[run_id]
                cached = self._results_cache.get(run_id)
                if cached is None or cached[0] is not stored:
                    cached = (
                        stored,
                        await asyncio.to_thread(RunResult.model_validate, stored),
                    )
                    self._results_cache[run_id] = cached
                result = cached[1]
                if await asyncio.to_thread(
                    lab_state.is_result_stale, session, candidate_id, run_id
                ):
                    stale.add(run_id)
            if candidate["role"] == "A":
                a = result
            else:
                b = result
                current_b = candidate.get("current_run_id")
                pin_ready = session.results.get(current_b, {}).get(
                    "status"
                ) == "completed" and not (
                    current_b in stale
                    if current_b == run_id
                    else await asyncio.to_thread(
                        lab_state.is_result_stale, session, candidate_id
                    )
                )
        # The consumer owns its final echo of the sample and the fields: a newer
        # same-session status render skips both while this edit task is running.
        # A removal can drop the siblings before the probe (TASK-47111).
        if (
            (generation != self._render_generation and not edit_complete)
            or session is not self.coordinator.session
            or not self.is_mounted
            or self._pruning
            or self._closing
            or not self.query("#lab-message")
        ):
            return
        self._results_cache = {
            key: value
            for key, value in self._results_cache.items()
            if key in session.results
        }
        # Never replace visible newer keystrokes with a delayed preparation.
        editing = self._edit_task is not None and not self._edit_task.done()
        if (
            inputs == self._input_generation
            and not self._unhandled_changes()
            and not self._edits
            and (edit_complete or not editing)
        ):
            snapshot = session.samples[session.view["sample_hash"]]
            sample = snapshot["text"]
            self.query_one("#lab-sample-source", Static).update(
                sample_source_label(snapshot["source"])
            )
            editor = self.query_one("#lab-sample-text", TextArea)
            with self.query_one(SampleRegion).prevent(TextArea.Changed):
                if editor.text != sample:
                    editor.load_text(sample)
            self.query_one(EditorRegion).present(draft, validation, document)
            self._late_changes_arrived()
        locked = self.coordinator.guarded or self._leaving
        # Locking a region takes the focus from its field: give it back on unlock.
        if locked and self.focused is not None:
            self._locked_focus = self.focused
        self.query_one(SampleRegion).disabled = locked
        self.query_one(EditorRegion).disabled = locked
        if not locked and self._locked_focus is not None:
            # Not to a field that was hidden meanwhile: keys would change it unseen.
            if self.focused is None and self._locked_focus in self.focus_chain:
                # As from_app_focus: a plain focus() would select the whole text,
                # and the next key would replace it.
                self.set_focus(
                    self._locked_focus, scroll_visible=False, from_app_focus=True
                )
            self._locked_focus = None
        results = self.query_one(ResultsRegion)
        for side in ("A", "B"):
            available, previous = controls.get(side, (False, False))
            for choice in ("current", "previous"):
                button = self.query_one(f"#lab-{choice}-{side.lower()}", Button)
                button.display = side in controls
                button.disabled = (
                    self.coordinator.guarded
                    or self._leaving
                    or (choice == "previous" and not available)
                )
                button.variant = (
                    "primary" if (choice == "previous") == previous else "default"
                )
        results.configure_view(
            session.view,
            previous_ids=frozenset(previous_ids),
            previous_sides=frozenset(previous_sides),
        )
        results.show_results(
            a,
            b,
            stale_ids=frozenset(stale),
            comparison_block="Inspecting Previous output; current batch is incomplete. Run both to compare."
            if previous_sides and not current_complete
            else None,
        )
        status = self.coordinator.save_status
        saved = (
            status.acknowledged is not None
            and status.acknowledged.revision == session.revision
            and status.state == "saved"
        )
        status_text = (
            "Saved locally"
            if saved
            else "Save conflict · Export recovery; reopen deliberately"
            if status.state == "conflict"
            else "Save failed · Retry or Export recovery"
            if status.state == "failed"
            else "Saving…"
            if status.state == "saving"
            else "Not yet saved"
        )
        unsaved_results = any(
            status.acknowledged is None
            or status.acknowledged.epoch != session.epoch
            or status.acknowledged.revision < revision
            for revision in self._result_revisions.values()
        )
        if unsaved_results:
            status_text += " · Unsaved result"
        self.query_one("#lab-status", Static).update(
            status_text + (" · Preview running" if self.coordinator.busy else "")
        )
        self._pin_ready = pin_ready
        self._refresh_action_support()
        self._rendered_session = session
        self._layout()

    def on_resize(self) -> None:
        if self.is_mounted:
            self._layout()

    def _layout(self) -> None:
        narrow = self.size.width < 120
        self.set_class(narrow, "-narrow")
        self.query_one("#lab-inputs").display = self._active_region != "results"
        self.query_one(SampleRegion).display = self._active_region == "sample"
        self.query_one(EditorRegion).display = self._active_region == "configure"
        self.query_one("#lab-results-scroll").display = (
            not narrow or self._active_region == "results"
        )

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        # ``lab_run``/``lab_pin``/``lab_save`` are bound to PRINTABLE keys, so
        # a focused text control has to keep them. ``lab_back`` is Escape,
        # which neither Input nor TextArea uses -- vetoing it there left the
        # reader stuck in a full-screen tool from its most-focused control
        # (review of PR #2531); an expanded Select consumes Escape itself.
        if (
            action.startswith("lab_")
            and action != "lab_back"
            and (
                isinstance(self.focused, (Input, TextArea, Select))
                # A locked field has lost the focus, but the user may be typing on.
                or isinstance(self._locked_focus, (Input, TextArea, Select, OptionList))
            )
        ):
            return False
        return super().check_action(action, parameters)

    def action_lab_back(self) -> None:
        """Leave the Lab for the Library canvas that opened it, from anywhere."""
        self.run_worker(self._safe(self._action("lab-back")), exit_on_error=False)

    def action_lab_run(self) -> None:
        self.run_worker(self._safe(self.run_candidates()), exit_on_error=False)

    def action_lab_pin(self) -> None:
        self.run_worker(self._safe(self._pin()), exit_on_error=False)

    def action_lab_save(self) -> None:
        self.run_worker(self._safe(self._save("B")), exit_on_error=False)

    def action_focus_next_workbench_pane(self) -> None:
        """Honor the global F6 delegate by cycling the three task regions."""
        regions = ("sample", "configure", "results")
        self._active_region = regions[
            (regions.index(self._active_region) + 1) % len(regions)
        ]
        self._layout()
        target = {
            "sample": "#lab-sample-text",
            "configure": "#lab-name",
            "results": "#view-b",
        }[self._active_region]
        self.call_after_refresh(self.query_one(target).focus)
        selected_region = self._active_region
        self.queue_edit(
            lambda session: lab_state.update_view(session, {"region": selected_region})
        )

    def _action_support(self) -> dict[str, bool]:
        """Project control gates and readiness without replacing action validation."""
        owner = self.coordinator
        available = owner is not None and not owner.guarded and not self._leaving
        has_a = owner is not None and any(
            candidate["role"] == "A" for candidate in owner.session.candidates.values()
        )
        return {
            "run": available and not owner.busy,
            "both": available and has_a and not owner.busy,
            # Pin/Run/Save still explain invalid or incomplete authored inputs.
            "pin": available,
            "pin-ready": available and self._pin_ready,
            "save-a": available and has_a,
            "save-b": available,
            "retry": not self._leaving
            and (available or (owner is None and self._ready.is_set())),
            "cancel": owner is not None and owner.busy,
        }

    def _shortcut_entries(
        self, support: dict[str, bool]
    ) -> tuple[tuple[str, str], ...]:
        hints = (("f6", "region"), ("f1", "help"))
        if not isinstance(self.focused, (Input, TextArea, Select)):
            hints += tuple(
                (key, label)
                for key, action, label in (
                    ("r", "run", "run B"),
                    ("p", "pin-ready", "pin A"),
                    ("s", "save-b", "save B"),
                )
                if support[action]
            )
        return hints

    def _refresh_action_support(self) -> None:
        """Refresh in place on state changes as well as focus changes."""
        if not self.query("#lab-run"):
            return
        support = self._action_support()
        for identity, enabled in support.items():
            if identity != "pin-ready":
                self.query_one(f"#lab-{identity}", Button).disabled = not enabled
        has_a = self.coordinator is not None and any(
            candidate["role"] == "A"
            for candidate in self.coordinator.session.candidates.values()
        )
        self.query_one("#lab-pin", Button).label = "Replace A" if has_a else "Pin A"
        self.register_footer_shortcuts(
            source="chunking_lab", shortcuts=self._shortcut_entries(support)
        )
        self.refresh_bindings()

    def on_descendant_focus(self) -> None:
        self._refresh_action_support()

    def action_show_workbench_help(self) -> None:
        """Describe this Lab's current actions, including compact/editor scope."""
        from tldw_chatbook.UI.Workbench.help import (
            WorkbenchHelpPanel,
            WorkbenchHelpState,
        )

        support = self._action_support()
        notes = [
            "Tab/Shift+Tab move between controls; F6 cycles Sample, Configure and "
            "Results. F1 opens or closes this help at every width.",
            "Printable r/p/s belong to Input, TextArea and Select while focused. "
            "Move focus to a button to use eligible Lab shortcuts; eligible action "
            "buttons are also available at narrow widths.",
            "Run and Save validate the current draft when activated; incomplete "
            "or unsupported inputs receive guidance without discarding edits.",
        ]
        if self.coordinator is None:
            notes.append(
                "Local recovery must load before authoring. Use Retry after a load "
                "failure; recovery inspection remains read-only."
            )
        elif self._leaving or self.coordinator.guarded:
            notes.append(
                "Authoring actions are unavailable while a session transition settles."
            )
        elif self.coordinator.busy:
            notes.append(
                "Preview running: Run B and Run both are unavailable until it "
                "finishes. Cancel stops the preview; eligible authoring and Save "
                "actions remain available."
            )
        if not support["pin-ready"]:
            notes.append(
                "Pin requires a completed current B result with unchanged inputs. "
                "When authoring is available, Pin still explains missing or stale results."
            )
        self.app.push_screen(
            WorkbenchHelpPanel(
                WorkbenchHelpState(
                    route_id="chunking_lab",
                    title="Chunking Lab",
                    notes_heading="Current actions and scope",
                    notes=tuple(notes),
                    shortcuts=(
                        ("escape", "Back to Library (an expanded Select closes first)"),
                    )
                    + self._shortcut_entries(support),
                )
            )
        )

    async def _safe(self, operation) -> None:
        try:
            await operation
        except Exception as exc:  # noqa: BLE001 - worker boundary reports recoverable action failures to the user.
            self._message(str(exc))

    async def run_candidates(self, both: bool = False) -> None:
        """Capture drained current inputs, then supervise real local execution."""
        await self.drain_edits()
        if self.coordinator is None:
            raise ValueError("Load local recovery before running")
        ids = tuple(self.coordinator.session.candidates) if both else (self._b_id(),)
        try:
            await self.coordinator.run(ids)
        finally:  # A render may have locked the fields before the Run was refused.
            await self._refresh_session()

    async def _pin(self) -> None:
        await self.drain_edits()
        replace = any(
            c["role"] == "A" for c in self.coordinator.session.candidates.values()
        )
        if (
            replace
            and await self._dialog(
                LabDialog(
                    "Replace pinned A?",
                    "Replace the frozen baseline with B's current completed result.",
                    accept="Replace A",
                )
            )
            is None
        ):
            return
        self.queue_edit(
            lambda session: lab_state.pin_baseline(session, replace=replace)
        )
        await self._settle_edits()

    async def _dialog(self, dialog: LabDialog) -> dict | None:
        opened = self.app.screen
        if isinstance(opened, LabDialog):
            # Another button, or the same one again, was pressed while the Lab waited.
            if opened.title_text != dialog.title_text:
                self._message(
                    f"Another dialog was open, so this one was not: {dialog.title_text}"
                )
            return None
        future = asyncio.get_running_loop().create_future()
        await self.app.push_screen(
            dialog,
            lambda result: future.set_result(result) if not future.done() else None,
        )
        return await future

    def _catalog_service(self):
        from tldw_chatbook.Chunking.chunking_interop_library import (
            ChunkingInteropService,
        )

        database = getattr(self.app_instance, "media_db", None)
        if database is None:
            raise ValueError(
                "The local Media database is unavailable; preview and recovery remain available"
            )
        return ChunkingInteropService(database)

    async def _save(self, role: str) -> None:
        await self.drain_edits()
        captured_session = self.coordinator.session
        body, fields, expected, candidate_id = await asyncio.to_thread(
            _save_payload, captured_session, role
        )
        answer = await self._dialog(
            LabDialog(
                f"Save {role} as local template",
                "Saving creates or updates a reusable template. Source content and defaults are unchanged.",
                fields={
                    "name": ("Name", fields.get("name", "")),
                    "description": ("Description", fields.get("description", "")),
                    "tags": (
                        "Tags · comma separated",
                        captured_session.candidates[candidate_id]["draft"][
                            "record_fields"
                        ].get("tags_text", ", ".join(fields.get("tags", [])))
                        if role == "B"
                        else ", ".join(fields.get("tags", [])),
                    ),
                },
                checks={"new": "Save as new (required for built-ins)"}
                if expected
                else {},
                checked=frozenset({"new"})
                if expected and expected.get("is_builtin")
                else frozenset(),
                accept="Save template",
                on_edit=(
                    lambda field, value: self._queue_editor_edit("record", field, value)
                )
                if role == "B"
                else None,
            )
        )
        if answer is None:
            return
        await self.drain_edits()
        if role == "B":
            # Capture again after the dialog's durable record edits have drained.
            captured_session = self.coordinator.session
            body, fields, expected, candidate_id = await asyncio.to_thread(
                _save_payload, captured_session, role
            )
        else:
            fields = {
                "name": answer["name"],
                "description": answer["description"],
                "tags": [
                    tag.strip() for tag in answer["tags"].split(",") if tag.strip()
                ],
            }
        try:
            await self.save_candidate(
                role,
                fields=fields,
                as_new=bool(answer.get("new")),
                captured=(body, expected, candidate_id, captured_session),
            )
        except Exception as exc:  # noqa: BLE001 - catalog failure must retain the authored draft.
            await self._dialog(
                LabDialog(
                    "Template was not saved",
                    f"{exc}\nYour draft is retained. Correct the name/options and Save again, choose Save as new, or reload through Saved templates.",
                    accept="Keep editing",
                )
            )
            self._message(str(exc))  # Another dialog may have kept that one away.

    async def save_candidate(
        self,
        role: str,
        *,
        fields: dict | None = None,
        as_new: bool = False,
        captured=None,
    ) -> dict:
        """Save captured authored B or pinned authored/effective A through the catalog."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        await self.drain_edits()
        session = self.coordinator.session
        if captured is None:
            body, authored_fields, expected, candidate_id = await asyncio.to_thread(
                _save_payload, session, role
            )
            fields = fields or authored_fields
        else:
            body, expected, candidate_id, session = captured
        candidate = session.candidates[candidate_id]
        draft, generation = candidate.get("draft"), candidate.get("draft_generation")
        record = await asyncio.to_thread(
            run_finite_local_worker,
            save_lab_template,
            self._catalog_service(),
            body=body,
            name=fields["name"],
            description=fields.get("description", ""),
            tags=fields.get("tags", []),
            expected=None
            if as_new or expected is None
            else ExpectedTemplate(
                **{key: expected[key] for key in ("id", "uuid", "version")}
            ),
        )
        if role == "B":
            self.queue_edit(
                lambda current: lab_state.associate_saved_record(
                    current,
                    candidate_id,
                    record,
                    captured_draft=draft,
                    captured_generation=generation,
                )
            )
            await self._settle_edits()
        self.post_message(ChunkingTemplatesChanged(record["id"], record["version"]))
        self._message(
            f"Saved local template: {record['name']}. Available in Library ingest."
        )
        return record

    async def _load_local_media(self, media_id: int) -> None:
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        database = getattr(self.app_instance, "media_db", None)
        if database is None:
            raise ValueError(
                "Local Library text is unavailable; paste text or choose a local UTF-8 file"
            )
        record = await asyncio.to_thread(
            run_finite_local_worker, database.get_media_by_id, media_id
        )
        if not record or record.get("deleted"):
            raise ValueError("That local Library item is no longer available")
        text = record.get("content")
        if not isinstance(text, str) or not text:
            raise ValueError(
                "This local item has no extracted text. Extract it in Library first."
            )
        source = {"kind": "local_media", "local_media_id": media_id}
        if await asyncio.to_thread(lambda: len(text.encode("utf-8"))) > SAMPLE_BYTES:
            choice = await self._dialog(
                LabDialog(
                    "Choose a Library excerpt",
                    "Full text exceeds 2 MiB. Select exact character positions; nothing is silently truncated.",
                    fields={
                        "start": ("Start · zero-based character", "0"),
                        "end": ("End · exclusive character", ""),
                    },
                    accept="Copy excerpt",
                )
            )
            if choice is None:
                return
            start, end = int(choice["start"]), int(choice["end"])
            if start < 0 or end <= start or end > len(text):
                raise ValueError("Choose a nonempty range within the Library text")
            text = text[start:end]
            source = {
                **source,
                "kind": "local_media_excerpt",
                "start": start,
                "end": end,
            }
        self.queue_edit(lambda session: lab_state.replace_sample(session, text, source))
        await self._settle_edits()

    @on(Select.Changed, "#lab-menu")
    def menu_changed(self, event: Select.Changed) -> None:
        event.stop()
        if not isinstance(event.value, str):
            return
        action = event.value
        with event.select.prevent(Select.Changed):
            event.select.value = Select.NULL
        self.run_worker(self._safe(self._menu_action(action)), exit_on_error=False)

    async def _menu_action(self, action: str) -> None:
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        if action != "export-recovery":  # file_operation waits, but goes on.
            await self.drain_edits()
        if self.coordinator is None and action != "restore":
            raise ValueError("Retry loading local recovery before authoring")
        if action == "undo-restore":
            await self.coordinator.undo_restore()
        elif action == "clear":
            if (
                await self._dialog(
                    LabDialog(
                        "Clear local recovery?",
                        "Remove the Lab sample, drafts and retained results. Saved reusable templates remain. This is not secure erasure.",
                        accept="Clear recovery",
                    )
                )
                is not None
            ):
                await self.coordinator.clear()
        elif action == "catalog":
            from tldw_chatbook.RAG_Admin.local_rag_admin_service import (
                LocalRAGAdminService,
            )

            service = self._catalog_service()
            records = await asyncio.to_thread(
                run_finite_local_worker,
                LocalRAGAdminService(
                    service.media_db, chunking_service=service
                ).list_templates
            )
            record = await self._dialog(TemplateDialog(records))
            if record is not None:
                self.queue_edit(
                    lambda session: lab_state.replace_template(
                        session,
                        self._b_id(session),
                        record["template_json"],
                        record_fields={
                            key: record.get(key, [] if key == "tags" else "")
                            for key in ("name", "description", "tags")
                        },
                        expected_record={
                            **{key: record[key] for key in ("id", "uuid", "version")},
                            "is_builtin": bool(record.get("is_builtin")),
                        },
                    )
                )
                await self._settle_edits()
                self._active_region = "configure"
        else:
            fields = {"path": ("Absolute file path", "")}
            if action == "excerpt":
                fields.update(
                    {
                        "start": ("Start · zero-based character", "0"),
                        "end": ("End · exclusive character", ""),
                    }
                )
            checks = (
                {"overwrite": "Replace existing file"}
                if action.startswith("export-")
                else {}
            )
            answer = await self._dialog(
                LabDialog(
                    action.replace("-", " ").capitalize(),
                    "Recovery files contain full sample text and results. Choose your own file path; imported data never chooses write targets.",
                    fields=fields,
                    checks=checks,
                )
            )
            if answer is not None:
                await self.file_operation(action, answer)
        await self._refresh_session()

    async def file_operation(self, action: str, choice: dict) -> None:
        """Execute one explicit user-selected bounded local file operation off-loop."""
        if action in {"sample-file", "excerpt"}:
            # A newer request revokes this intent even if its read later fails.
            self._sample_load_generation += 1
            load_generation = self._sample_load_generation
            editor = self.query_one("#lab-sample-text", RevisionTextArea)
            revision = editor.revision
            owner = self.coordinator
            epoch = owner.session.epoch
        try:
            await self.drain_edits()
        except TimeoutError:
            # Exporting recovery is the way out when saving fails as well.
            if action != "export-recovery":
                raise
            await self._settle_edits()
        selected = choice["path"]
        if action == "restore":
            payload, summary = await asyncio.to_thread(_inspect_recovery, selected)
            owner = self.coordinator
            unavailable = self._replacement_unavailable()
            answer = await self._dialog(
                LabDialog(
                    "Inspect recovery snapshot",
                    summary + ("\n\n" + unavailable if unavailable else ""),
                    accept="Replace current session",
                    accept_disabled=bool(unavailable),
                )
            )
            if answer is None:
                return
            if owner is not self.coordinator or self._replacement_unavailable():
                raise ValueError(
                    "Replacement authority changed; inspect the snapshot again after Retry"
                )
            # Retained bytes are immutable: replacement validates this same snapshot,
            # never a later file revision. Validation precedes coordinator quiescence.
            await owner.replace_recovery(payload)
            region = owner.session.view.get("region", "sample")
            self._active_region = (
                region if region in ("sample", "configure", "results") else "sample"
            )
            await self._refresh_session()
            return
        if action in {"sample-file", "excerpt"}:
            original_sample = owner.session.samples[owner.session.view["sample_hash"]]

            def applicable():
                current = owner.session
                return (
                    self.is_mounted
                    and not self._leaving
                    and self.coordinator is owner
                    and current.epoch == epoch
                    and load_generation == self._sample_load_generation
                    and editor.revision == revision
                    and current.samples[current.view["sample_hash"]] is original_sample
                )

            text, source = (
                await asyncio.to_thread(
                    read_sample_excerpt,
                    selected,
                    int(choice["start"]),
                    int(choice["end"]),
                )
                if action == "excerpt"
                else await asyncio.to_thread(read_sample_file, selected)
            )
            if not applicable():
                return
            # Recheck on the UI loop after the real queued transition computes.
            self.queue_edit(
                lambda session: lab_state.replace_sample(session, text, source),
                applicable=applicable,
            )
            await self._settle_edits()
        elif action in {"export-recovery", "export-template"}:
            late = self._late_labels()
            if action == "export-recovery":
                payload = await asyncio.to_thread(
                    export_recovery, self.coordinator.session
                )
            else:
                payload = await asyncio.to_thread(
                    _export_template, self.coordinator.session
                )
            await asyncio.to_thread(
                _write_selected_file, selected, payload, bool(choice.get("overwrite"))
            )
            self._message(
                f"Exported to the selected file, without your last change ({late})."
                if late
                else "Exported to the selected file."
            )
        else:

            def read():
                path = validate_path_simple(selected, require_exists=True)
                if not path.is_file():
                    raise ValueError("Choose a regular template JSON file")
                limit = 8 * 1024 * 1024
                # A regular path can become a FIFO after admission. Open without
                # waiting for a writer, then verify the actual descriptor before
                # reading. Imported files keep their existing permissions.
                flags = (
                    os.O_RDONLY
                    | getattr(os, "O_NONBLOCK", 0)
                    | getattr(os, "O_NOCTTY", 0)
                    | getattr(os, "O_BINARY", 0)
                )
                descriptor = os.open(path, flags)
                try:
                    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                        raise ValueError("Choose a regular template JSON file")
                    with os.fdopen(descriptor, "rb", closefd=False) as stream:
                        payload = stream.read(limit + 1)
                finally:
                    os.close(descriptor)
                if len(payload) > limit:
                    raise ValueError("Import exceeds the supported file limit")
                return payload

            payload = await asyncio.to_thread(read)
            if action == "import-template":

                def parse():
                    record = json.loads(payload.decode("utf-8"))
                    if not isinstance(record, dict):
                        raise TypeError("Template import must be a JSON object")
                    body = record.get("template_json", record)
                    fields = {
                        key: record.get(key, [] if key == "tags" else "")
                        for key in ("name", "description", "tags")
                    }
                    return body, fields

                body, fields = await asyncio.to_thread(parse)
                self.queue_edit(
                    lambda session: lab_state.replace_template(
                        session,
                        self._b_id(session),
                        body,
                        record_fields=fields,
                        expected_record=None,
                    )
                )
                await self._settle_edits()
                self._active_region = "configure"
            else:
                raise ValueError("Unknown file operation")
        await self._refresh_session()

    def _replacement_unavailable(self) -> str | None:
        if self.coordinator is None:
            return "Replacement unavailable: local recovery could not be loaded. Retry the existing store before replacing; this snapshot remains available for read-only inspection."
        if self.coordinator.guarded or self._leaving:
            return "Replacement unavailable while another session transition settles."
        if self.coordinator.save_status.state in ("failed", "conflict"):
            return "Replacement unavailable until local persistence and authority are repaired. Retry or deliberately reopen the profile so the displaced session can be preserved."
        return None

    @on(Button.Pressed)
    def pressed(self, event: Button.Pressed) -> None:
        identity = event.button.id or ""
        if not identity.startswith("lab-"):
            return
        event.stop()
        if identity.startswith(("lab-current-", "lab-previous-")):
            _, choice, side = identity.split("-")

            def select_result(session):
                candidate_id = next(
                    key
                    for key, candidate in session.candidates.items()
                    if candidate["role"] == side.upper()
                )
                return lab_state.update_view(
                    session,
                    {
                        "result_choices": {
                            **session.view.get("result_choices", {}),
                            candidate_id: choice,
                        }
                    },
                )

            self.queue_edit(select_result)
            return
        if identity.startswith("lab-show-"):
            self._active_region = identity.removeprefix("lab-show-")
            self._layout()
            self.queue_edit(
                lambda session: lab_state.update_view(
                    session, {"region": self._active_region}
                )
            )
            return
        self.run_worker(self._safe(self._action(identity)), exit_on_error=False)

    async def _action(self, identity: str) -> None:
        if identity == "lab-back":
            from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen

            self.app.post_message(NavigateToScreen(self.return_route))
        elif identity == "lab-retry":
            if self.coordinator is None:
                await self._load()
            else:
                await self._settle_edits()
                await self.coordinator.cancel()
                await self._refresh_session()
        elif identity in {"lab-run", "lab-both"}:
            await self.run_candidates(identity == "lab-both")
        elif identity == "lab-cancel":
            await self._settle_edits()
            await self.coordinator.cancel()
        elif identity == "lab-pin":
            await self._pin()
        elif identity in {"lab-save-a", "lab-save-b"}:
            await self._save(identity[-1].upper())
        elif identity == "lab-discard":
            self.queue_edit(
                lambda session: lab_state.discard_pending_edit(
                    session, self._b_id(session)
                )
            )
        elif identity == "lab-undo":
            self.queue_edit(lab_state.undo_edit)

    @on(ResultsRegion.SelectionChanged)
    def result_selection(self, event: ResultsRegion.SelectionChanged) -> None:
        event.stop()
        self.queue_edit(
            lambda session: lab_state.update_view(session, {"results": event.view})
        )

    @on(ResultsRegion.RerunRequested)
    def rerun_requested(self, event: ResultsRegion.RerunRequested) -> None:
        event.stop()
        self.run_worker(self._safe(self.run_candidates(True)), exit_on_error=False)

    async def confirm_navigation(self) -> bool:
        """Cancel and commit before route teardown; failures retain visible recovery.

        A change that does not reach the draft in time refuses the leave and tells the
        user. A leave after ``REFUSAL_READ_SECONDS`` goes without it, so a stuck change
        cannot keep them here.
        """
        if time.monotonic() - self._late_told < REFUSAL_READ_SECONDS:
            return False
        self._leaving = True
        self._refresh_action_support()
        try:
            try:
                await self.drain_edits(self._late_changes)
            except TimeoutError:
                self._late_changes = self._unhandled_changes()
                self._late_told = time.monotonic()
                return self._stay(
                    self._refuse(
                        "the Lab stays open. Edit that field once more to keep it, or "
                        "leave again to go without it."
                    )
                )
            if self.coordinator is not None:
                await self.coordinator.cancel()
            return True
        except Exception:  # noqa: BLE001 - any failed checkpoint must veto navigation.
            return self._stay(
                "Could not save local recovery. Stay here to Retry or Export recovery before leaving."
            )
        finally:
            self._leaving = False
            self._refresh_action_support()

    def _stay(self, reason: str) -> bool:
        """Refuse to leave: say why, and unlock fields a render locked meanwhile."""
        self._message(reason)
        self._coordinator_changed(None)
        return False

    async def confirm_quit(self) -> bool:
        return await self.confirm_navigation()

    async def prepare_for_quit(self) -> bool:
        return await self.confirm_navigation()

    async def on_unmount(self) -> None:
        if self._unsubscribe is not None:
            self._unsubscribe()
        await self._settle_edits()
        if self.coordinator is not None and self.coordinator.busy:
            await self.coordinator.cancel()
