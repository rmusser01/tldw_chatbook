"""App-free Workflows view service for ADR-385 Steps 1–2 and ADR-250.

Coordinates ``DocumentService``, ``DraftSession``, and an optional
``WorkflowSession`` with zero Textual or ``TldwCli`` imports so both Textual
and external Ratatui shells share one authoritative domain boundary.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from tldw_chatbook.Utils.input_validation import validate_workflow_name
from tldw_chatbook.Workflows.catalog import FIELDS, discover
from tldw_chatbook.Workflows.document_service import DocumentService
from tldw_chatbook.Workflows.draft_session import DraftSession
from tldw_chatbook.Workflows.models import (
    Draft,
    DraftConflict,
    DraftWriteFailed,
    InvalidDraft,
    Issue,
    Revision,
    RevisionConflict,
)
from tldw_chatbook.Workflows.session import (
    RunView,
    SessionError,
    WorkflowSession,
    admit_definition,
)
from tldw_chatbook.Workflows.session_permissions import EffectRequest

WorkflowsViewMode = Literal["library", "steps", "revisions", "run"]
WORKFLOWS_VIEW_MODES: tuple[str, ...] = ("library", "steps", "revisions", "run")
WORKFLOWS_DRAFT_STATUSES: tuple[str, ...] = (
    "clean",
    "dirty",
    "invalid_json",
    "inspecting",
    "locked",
    "unavailable",
)
AUTHORABLE_STEP_TYPES: tuple[str, ...] = (
    "media_ingest",
    "prompt",
    "llm",
    "wait_for_human",
    "notes",
)

_MAX_LIBRARY_ROWS = 100
_MAX_REVISIONS = 100
_MAX_RAW_EXCERPT_CHARS = 8_000
_MAX_FILTER_CHARS = 512
_ACTIVE_RUN_STATES: frozenset[str] = frozenset({"ready", "running", "review", "approval"})
_EFFECT_KIND_SUMMARIES: dict[str, str] = {
    "file": "file: Read local text file",
    "model": "model: Call local model",
    "note": "note: Create local note",
}


def _effect_digest(effect: EffectRequest) -> str:
    return hashlib.sha256(
        effect.payload_json.encode("utf-8", errors="replace")
    ).hexdigest()


def _format_effect_summary(effect: EffectRequest) -> str:
    kind = _safe_str(effect.kind, "effect")
    return _EFFECT_KIND_SUMMARIES.get(kind, f"{kind}: Approve workflow effect")


def _step_label(step: dict[str, Any]) -> str:
    entry = next(
        (item for item in discover() if item.step_type == step.get("type")), None
    )
    return str(step.get("name") or (entry.label if entry else step.get("type") or "step"))


def _type_label(step_type: str) -> str:
    entry = next((item for item in discover() if item.step_type == step_type), None)
    return str(entry.label) if entry is not None else step_type


def _safe_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value)


def _format_run_readiness(revision: Revision | None) -> tuple[bool, str]:
    if revision is None:
        return False, "No saved revision available."
    try:
        admit_definition(revision)
        return True, "Ready to run sequentially."
    except SessionError as err:
        return False, f"Not runnable ({err.code})."
    except Exception:  # noqa: BLE001 -- never leak internal validation tracebacks
        return False, "Not runnable (definition invalid)."


def _summarize_step(step: dict[str, Any]) -> str:
    config = step.get("config")
    if not isinstance(config, dict):
        return ""
    step_type = str(step.get("type") or "")
    if step_type == "prompt":
        tmpl = str(config.get("template") or "").strip()
        return tmpl[:120] if tmpl else "Empty template"
    if step_type == "llm":
        provider = str(config.get("provider") or "").strip()
        model = str(config.get("model") or "").strip()
        prompt = str(config.get("prompt") or "").strip()
        head = "/".join(part for part in (provider, model) if part)
        if head and prompt:
            return f"{head} · {prompt[:80]}"
        return head or prompt[:120] or "Model not configured"
    if step_type == "media_ingest":
        sources = config.get("sources")
        if isinstance(sources, list) and sources and isinstance(sources[0], dict):
            uri = str(sources[0].get("uri") or "").strip()
            if uri:
                return f"Source: {uri[:100]}"
        return "Source URI not configured"
    if step_type == "wait_for_human":
        instr = str(config.get("instructions") or "").strip()
        return instr[:120] if instr else "Human review gate"
    if step_type == "notes":
        title = str(config.get("title") or "").strip()
        action = str(config.get("action") or "create").strip()
        return f"{action}: {title[:100]}" if title else f"Notes ({action})"
    return f"Step type: {step_type}"


@dataclass(frozen=True)
class WorkflowSummaryRowView:
    workflow_id: str
    head_revision_id: str
    name: str
    step_count: int
    is_dirty: bool
    is_selected: bool


@dataclass(frozen=True)
class WorkflowStepFieldView:
    pointer: str
    label: str
    value_text: str
    value_type: str
    required: bool
    multiline: bool
    editable: bool


@dataclass(frozen=True)
class WorkflowStepRowView:
    step_id: str
    index: int
    step_type: str
    type_label: str
    name: str
    summary: str
    retry: int
    timeout_seconds: int
    issue_count: int


@dataclass(frozen=True)
class WorkflowStepDetailView:
    step_id: str
    index: int
    step_type: str
    type_label: str
    name: str
    retry: int
    timeout_seconds: int
    fields: tuple[WorkflowStepFieldView, ...]
    raw_json_excerpt: str
    can_move_up: bool
    can_move_down: bool
    can_duplicate: bool
    can_delete: bool


@dataclass(frozen=True)
class WorkflowRevisionRowView:
    revision_id: str
    parent_count: int
    is_head: bool
    is_inspected: bool
    step_count: int
    name: str


@dataclass(frozen=True)
class WorkflowIssueView:
    pointer: str
    code: str
    message: str


@dataclass(frozen=True)
class WorkflowDetailView:
    workflow_id: str
    head_revision_id: str
    name: str
    description: str
    step_count: int
    input_keys: tuple[str, ...]
    is_dirty: bool
    is_inspecting: bool
    inspected_revision_id: str
    draft_error: str
    raw_json_excerpt: str
    run_readiness_ok: bool
    run_readiness_reason: str
    can_save: bool
    can_discard: bool
    can_edit_steps: bool


@dataclass(frozen=True)
class WorkflowRunView:
    run_id: str
    workflow_id: str
    revision_id: str
    step_id: str
    state: str
    message_code: str
    review_instructions: str
    review_text: str
    note_id: str
    pending_effect_summary: str
    pending_effect_digest: str
    can_cancel: bool
    can_answer_review: bool
    can_answer_effect: bool


@dataclass(frozen=True)
class WorkflowsCapabilitiesView:
    authoring_available: bool
    session_available: bool
    can_create: bool
    can_save: bool
    can_edit: bool
    can_run_control: bool
    authorable_step_types: tuple[str, ...]


@dataclass(frozen=True)
class WorkflowsViewSnapshot:
    revision: int
    view: WorkflowsViewMode
    filter_text: str
    status_line: str
    draft_status: str
    total_workflows_count: int
    issue_count: int
    step_count: int
    revision_count: int
    selected_workflow_id: str
    selected_step_id: str
    selected_revision_id: str
    workflow_rows: tuple[WorkflowSummaryRowView, ...]
    step_rows: tuple[WorkflowStepRowView, ...]
    revision_rows: tuple[WorkflowRevisionRowView, ...]
    issues: tuple[WorkflowIssueView, ...]
    selected_workflow_detail: WorkflowDetailView | None
    selected_step_detail: WorkflowStepDetailView | None
    run_view: WorkflowRunView | None
    capabilities: WorkflowsCapabilitiesView


@dataclass(frozen=True)
class WorkflowsCommandResult:
    action: str
    accepted: bool
    revision: int
    status: str
    message: str
    severity: str = "information"
    reason: str | None = None
    snapshot: WorkflowsViewSnapshot | None = None


class WorkflowsViewService:
    """App-free service projecting Workflows authoring & run state for UI/protocol hosts."""

    def __init__(
        self,
        *,
        documents: DocumentService | None = None,
        drafts: DraftSession | None = None,
        session: WorkflowSession | None = None,
    ) -> None:
        owns_drafts = documents is not None and drafts is None
        if owns_drafts:
            assert documents is not None
            drafts = DraftSession(documents)
        if drafts is not None and documents is not None and drafts.documents is not documents:
            raise ValueError("Workflow document and draft owners must match")
        self._documents = documents
        self._drafts = drafts
        self._owns_drafts = owns_drafts
        self._session = session

        self._mutation_lock = asyncio.Lock()
        self._revision = 0
        self._loaded = False
        self._view: WorkflowsViewMode = "library"
        self._filter_text = ""
        self._selected_workflow_id = ""
        self._selected_step_id = ""
        self._selected_revision_id = ""
        self._inspection: Revision | None = None
        self._last_snapshot: WorkflowsViewSnapshot | None = None
        self._listeners: list[Callable[[WorkflowsViewSnapshot], None]] = []

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def documents(self) -> DocumentService | None:
        return self._documents

    @property
    def drafts(self) -> DraftSession | None:
        return self._drafts

    @property
    def session(self) -> WorkflowSession | None:
        return self._session

    async def aclose(self) -> None:
        """Close owned draft session resources cleanly (idempotent)."""
        if self._owns_drafts and self._drafts is not None:
            await self._drafts.close()

    def subscribe(
        self, listener: Callable[[WorkflowsViewSnapshot], None]
    ) -> Callable[[], None]:
        """Subscribe to snapshot updates; returns an idempotent unsubscribe callback."""
        self._listeners.append(listener)

        def _unsubscribe() -> None:
            try:
                self._listeners.remove(listener)
            except ValueError:
                pass

        return _unsubscribe

    def _notify_listeners(self, snapshot: WorkflowsViewSnapshot) -> None:
        for listener in list(self._listeners):
            try:
                listener(snapshot)
            except Exception:  # noqa: BLE001 -- isolate subscriber errors
                pass

    def _declined(
        self,
        action: str,
        reason: str,
        message: str,
        *,
        severity: str = "warning",
    ) -> WorkflowsCommandResult:
        return WorkflowsCommandResult(
            action=action,
            accepted=False,
            revision=self._revision,
            status="declined",
            message=message,
            severity=severity,
            reason=reason,
            snapshot=self._last_snapshot,
        )

    def _active_draft(self) -> Draft | None:
        if self._inspection is not None:
            rev = self._inspection
            return Draft(
                rev.workflow_id,
                rev.revision_id,
                0,
                rev.raw_json,
                rev.raw_json,
                None,
            )
        if self._drafts is None:
            return None
        return self._drafts.current

    def _validate_document(self, draft: Draft | None) -> tuple[Issue, ...]:
        if draft is None or self._documents is None:
            return ()
        if draft.error:
            return (Issue("", "invalid_json", draft.error),)
        try:
            issues = list(self._documents.dependency_issues(draft.last_valid_json))
            document = self._documents.project(draft.last_valid_json)
        except InvalidDraft as error:
            return (Issue("", "invalid_json", str(error)),)
        if not document.get("steps"):
            issues.append(
                Issue("/steps", "empty", "Add the first step before running")
            )
        for index, step in enumerate(document.get("steps", ())):
            step_type = str(step.get("type") or "")
            if step_type not in FIELDS:
                issues.append(
                    Issue(
                        f"/steps/{index}",
                        "unavailable",
                        "Local operation unavailable; preserved for inspection",
                    )
                )
            for field in FIELDS.get(step_type, ()):
                pointer = f"/steps/{index}/" + field.path
                if field.required and self._documents.projected_field_text(
                    document, pointer
                ) in ("", '""', "null"):
                    issues.append(
                        Issue(pointer, "required", field.label + " is required")
                    )
        return tuple(issues)

    def _project_run_view(self) -> WorkflowRunView | None:
        if self._session is None:
            return None
        rv: RunView | None = self._session.view()
        if rv is None:
            return None
        state = _safe_str(rv.state, "idle")
        run_id = _safe_str(rv.run_id)
        step_id = _safe_str(rv.step_id)
        pending_effect = rv.pending_effect
        pending_effect_summary = ""
        pending_effect_digest = ""
        if pending_effect is not None:
            pending_effect_summary = _format_effect_summary(pending_effect)
            pending_effect_digest = _effect_digest(pending_effect)
        return WorkflowRunView(
            run_id=run_id,
            workflow_id=_safe_str(rv.workflow_id),
            revision_id=_safe_str(rv.revision_id),
            step_id=step_id,
            state=state,
            message_code=_safe_str(rv.message_code),
            review_instructions=_safe_str(rv.review_instructions),
            review_text=_safe_str(rv.review_text),
            note_id=_safe_str(rv.note_id),
            pending_effect_summary=pending_effect_summary,
            pending_effect_digest=pending_effect_digest,
            can_cancel=bool(run_id) and state in _ACTIVE_RUN_STATES,
            can_answer_review=bool(run_id and step_id) and state == "review",
            can_answer_effect=bool(
                run_id and step_id and pending_effect is not None
            )
            and state == "approval",
        )

    async def _load_state_locked(self, *, bump_revision: bool) -> WorkflowsViewSnapshot:
        if bump_revision or self._revision == 0:
            self._revision += 1

        docs = self._documents
        drafts = self._drafts
        run_view = self._project_run_view()

        if docs is None or drafts is None:
            caps = WorkflowsCapabilitiesView(
                authoring_available=False,
                session_available=self._session is not None,
                can_create=False,
                can_save=False,
                can_edit=False,
                can_run_control=run_view is not None
                and (
                    run_view.can_cancel
                    or run_view.can_answer_review
                    or run_view.can_answer_effect
                ),
                authorable_step_types=AUTHORABLE_STEP_TYPES,
            )
            snap = WorkflowsViewSnapshot(
                revision=self._revision,
                view=self._view,
                filter_text=self._filter_text,
                status_line="Workflows authoring service is unavailable.",
                draft_status="unavailable",
                total_workflows_count=0,
                issue_count=0,
                step_count=0,
                revision_count=0,
                selected_workflow_id="",
                selected_step_id="",
                selected_revision_id="",
                workflow_rows=(),
                step_rows=(),
                revision_rows=(),
                issues=(),
                selected_workflow_detail=None,
                selected_step_detail=None,
                run_view=run_view,
                capabilities=caps,
            )
            self._loaded = True
            self._last_snapshot = snap
            return snap

        # Read matching workflow heads, total count, and revision step counts in one
        # worker-thread batch so we avoid N+1 event-loop hops.
        query = self._filter_text

        def _read_library_batch() -> tuple[
            tuple[tuple[str, str, str], ...],
            int,
            dict[str, tuple[int, str]],
        ]:
            matched = docs.list_workflow_summaries(
                page_size=_MAX_LIBRARY_ROWS, offset=0, query=query
            )
            all_rows = (
                matched
                if not query
                else docs.list_workflow_summaries(
                    page_size=_MAX_LIBRARY_ROWS, offset=0, query=""
                )
            )
            rev_meta: dict[str, tuple[int, str]] = {}
            for _raw_name, wf_id, rev_id in matched:
                try:
                    rev_obj = docs.get_revision(wf_id, rev_id)
                    proj = docs.project(rev_obj.raw_json)
                    rev_meta[wf_id] = (len(proj.get("steps", ())), rev_obj.raw_json)
                except (InvalidDraft, RevisionConflict):
                    rev_meta[wf_id] = (0, "")
            return matched, max(len(matched), len(all_rows)), rev_meta

        summaries, total_workflows_count, rev_meta = await asyncio.to_thread(
            _read_library_batch
        )

        # Reconcile selection against visible rows without diverging from a locked
        # or unflushable DraftSession.
        visible_ids = [wf_id for _name, wf_id, _rev_id in summaries]
        draft_locked = bool(drafts.editing_locked)
        if draft_locked:
            if drafts.current is not None and drafts.current.workflow_id in visible_ids:
                self._selected_workflow_id = drafts.current.workflow_id
            else:
                self._selected_workflow_id = ""
                self._inspection = None
        elif self._selected_workflow_id not in visible_ids:
            if drafts.current is not None and drafts.current.workflow_id in visible_ids:
                self._selected_workflow_id = drafts.current.workflow_id
            elif visible_ids:
                self._selected_workflow_id = visible_ids[0]
            else:
                self._selected_workflow_id = ""
                self._inspection = None

        # Ensure the DraftSession is aligned with the selected workflow when possible.
        selected_head: Revision | None = None
        if self._selected_workflow_id:
            selected_head = await asyncio.to_thread(
                docs.get_head, self._selected_workflow_id
            )
            if selected_head is not None and (
                drafts.current is None
                or drafts.current.workflow_id != self._selected_workflow_id
            ):
                if not drafts.editing_locked:
                    try:
                        await drafts.select(
                            selected_head.workflow_id, selected_head.revision_id
                        )
                    except (DraftWriteFailed, RevisionConflict):
                        # Keep selection aligned with the still-active draft if visible;
                        # never emit a selected_workflow_id with missing detail.
                        if (
                            drafts.current is not None
                            and drafts.current.workflow_id in visible_ids
                        ):
                            self._selected_workflow_id = drafts.current.workflow_id
                            selected_head = await asyncio.to_thread(
                                docs.get_head, self._selected_workflow_id
                            )
                        else:
                            self._selected_workflow_id = ""
                            selected_head = None
            if (
                self._inspection is not None
                and self._inspection.workflow_id != self._selected_workflow_id
            ):
                self._inspection = None
        else:
            self._inspection = None

        # Re-read locked flag after any select/flush attempt above.
        draft_locked = bool(drafts.editing_locked)

        # Active draft/inspected revision & issues.
        active_draft = (
            self._active_draft() if self._selected_workflow_id else None
        )
        if (
            active_draft is not None
            and active_draft.workflow_id != self._selected_workflow_id
        ):
            active_draft = None
        if active_draft is None and self._selected_workflow_id:
            self._selected_workflow_id = ""
            self._inspection = None

        # Hydrate summary rows with step counts + dirty flag.
        workflow_rows: list[WorkflowSummaryRowView] = []
        current_draft = drafts.current
        for raw_name, wf_id, rev_id in summaries:
            step_cnt, head_raw = rev_meta.get(wf_id, (0, ""))
            row_dirty = False
            if (
                head_raw
                and current_draft is not None
                and current_draft.workflow_id == wf_id
            ):
                row_dirty = current_draft.raw_text != head_raw
            workflow_rows.append(
                WorkflowSummaryRowView(
                    workflow_id=wf_id,
                    head_revision_id=rev_id,
                    name=_safe_str(raw_name, "Untitled workflow"),
                    step_count=step_cnt,
                    is_dirty=row_dirty,
                    is_selected=(wf_id == self._selected_workflow_id),
                )
            )

        raw_issues = self._validate_document(active_draft)
        issue_views = tuple(
            WorkflowIssueView(
                pointer=_safe_str(i.pointer),
                code=_safe_str(i.code, "issue"),
                message=_safe_str(i.message),
            )
            for i in raw_issues
        )

        # Project steps, revisions, and details for the selected workflow.
        step_rows: list[WorkflowStepRowView] = []
        revision_rows: list[WorkflowRevisionRowView] = []
        workflow_detail: WorkflowDetailView | None = None
        step_detail: WorkflowStepDetailView | None = None

        is_inspecting = self._inspection is not None
        if draft_locked:
            draft_status = "locked"
        elif not self._selected_workflow_id or active_draft is None:
            draft_status = "clean"
        elif is_inspecting:
            draft_status = "inspecting"
        elif active_draft.error:
            draft_status = "invalid_json"
        elif selected_head is not None and active_draft.raw_text != selected_head.raw_json:
            draft_status = "dirty"
        else:
            draft_status = "clean"

        can_edit_live = (
            bool(self._selected_workflow_id)
            and active_draft is not None
            and not is_inspecting
            and not draft_locked
            and not active_draft.error
        )

        if self._selected_workflow_id and active_draft is not None:
            revs = await asyncio.to_thread(
                lambda: docs.list_revisions(
                    self._selected_workflow_id, page_size=_MAX_REVISIONS, offset=0
                )
            )
            head_rev_id = selected_head.revision_id if selected_head is not None else ""
            inspected_rev_id = (
                self._inspection.revision_id if self._inspection is not None else ""
            )
            for rev_item in revs:
                rev_name = "Untitled workflow"
                rev_steps = 0
                try:
                    rproj = docs.project(rev_item.raw_json)
                    rev_name = _safe_str(rproj.get("name"), "Untitled workflow")
                    rev_steps = len(rproj.get("steps", ()))
                except InvalidDraft:
                    pass
                revision_rows.append(
                    WorkflowRevisionRowView(
                        revision_id=rev_item.revision_id,
                        parent_count=len(rev_item.parent_revision_ids),
                        is_head=(rev_item.revision_id == head_rev_id),
                        is_inspected=(rev_item.revision_id == inspected_rev_id),
                        step_count=rev_steps,
                        name=rev_name,
                    )
                )

            rev_ids = [r.revision_id for r in revision_rows]
            if self._selected_revision_id not in rev_ids:
                if inspected_rev_id and inspected_rev_id in rev_ids:
                    self._selected_revision_id = inspected_rev_id
                elif head_rev_id and head_rev_id in rev_ids:
                    self._selected_revision_id = head_rev_id
                elif rev_ids:
                    self._selected_revision_id = rev_ids[-1]
                else:
                    self._selected_revision_id = ""

            projected: dict[str, Any] = {}
            try:
                projected = docs.project(active_draft.last_valid_json)
            except InvalidDraft:
                projected = {}

            raw_steps = projected.get("steps")
            steps_list = raw_steps if isinstance(raw_steps, list) else []
            for idx, step_obj in enumerate(steps_list):
                if not isinstance(step_obj, dict):
                    continue
                sid = _safe_str(step_obj.get("id"), f"step_{idx}")
                stype = _safe_str(step_obj.get("type"), "unknown")
                prefix = f"/steps/{idx}"
                s_issues = sum(
                    1
                    for iss in raw_issues
                    if iss.pointer == prefix or iss.pointer.startswith(prefix + "/")
                )
                retry_val = step_obj.get("retry", 0)
                timeout_val = step_obj.get("timeout_seconds", 300)
                step_rows.append(
                    WorkflowStepRowView(
                        step_id=sid,
                        index=idx,
                        step_type=stype,
                        type_label=_type_label(stype),
                        name=_step_label(step_obj),
                        summary=_summarize_step(step_obj),
                        retry=int(retry_val) if isinstance(retry_val, int) and not isinstance(retry_val, bool) else 0,
                        timeout_seconds=int(timeout_val) if isinstance(timeout_val, int) and not isinstance(timeout_val, bool) else 300,
                        issue_count=s_issues,
                    )
                )

            step_ids = [s.step_id for s in step_rows]
            if self._selected_step_id not in step_ids:
                self._selected_step_id = step_ids[0] if step_ids else ""

            if self._selected_step_id:
                sel_idx = step_ids.index(self._selected_step_id)
                sel_row = step_rows[sel_idx]
                field_views: list[WorkflowStepFieldView] = []
                for fspec in FIELDS.get(sel_row.step_type, ()):
                    pointer = f"/steps/{sel_idx}/{fspec.path}"
                    val_text = docs.projected_field_text(
                        projected, pointer, as_json=False
                    )
                    editable = bool(
                        can_edit_live
                        and docs.projected_field_editable(
                            projected, pointer, fspec.value_type
                        )
                    )
                    field_views.append(
                        WorkflowStepFieldView(
                            pointer=pointer,
                            label=_safe_str(fspec.label, fspec.path),
                            value_text=_safe_str(val_text),
                            value_type=_safe_str(fspec.value_type, "string"),
                            required=bool(fspec.required),
                            multiline=bool(fspec.multiline),
                            editable=editable,
                        )
                    )
                step_excerpt = docs.projected_field_text(
                    projected, f"/steps/{sel_idx}", as_json=True
                )[:_MAX_RAW_EXCERPT_CHARS]
                step_detail = WorkflowStepDetailView(
                    step_id=sel_row.step_id,
                    index=sel_row.index,
                    step_type=sel_row.step_type,
                    type_label=sel_row.type_label,
                    name=sel_row.name,
                    retry=sel_row.retry,
                    timeout_seconds=sel_row.timeout_seconds,
                    fields=tuple(field_views),
                    raw_json_excerpt=step_excerpt,
                    can_move_up=can_edit_live and sel_idx > 0,
                    can_move_down=can_edit_live and (sel_idx + 1 < len(step_rows)),
                    can_duplicate=can_edit_live and len(step_rows) < 100,
                    can_delete=can_edit_live,
                )

            wf_name = _safe_str(projected.get("name"), "Untitled workflow")
            wf_desc = _safe_str(projected.get("description"))
            raw_inputs = projected.get("inputs")
            input_keys = (
                tuple(str(k) for k in raw_inputs.keys())
                if isinstance(raw_inputs, dict)
                else ()
            )
            is_dirty = (
                selected_head is not None
                and not is_inspecting
                and active_draft.raw_text != selected_head.raw_json
            )
            target_rev = self._inspection or selected_head
            run_ok, run_reason = _format_run_readiness(target_rev)
            workflow_detail = WorkflowDetailView(
                workflow_id=self._selected_workflow_id,
                head_revision_id=head_rev_id,
                name=wf_name,
                description=wf_desc,
                step_count=len(step_rows),
                input_keys=input_keys,
                is_dirty=is_dirty,
                is_inspecting=is_inspecting,
                inspected_revision_id=inspected_rev_id,
                draft_error=_safe_str(active_draft.error),
                raw_json_excerpt=active_draft.raw_text[:_MAX_RAW_EXCERPT_CHARS],
                run_readiness_ok=run_ok,
                run_readiness_reason=run_reason,
                can_save=bool(
                    is_dirty and not draft_locked and not active_draft.error
                ),
                can_discard=bool(is_dirty and not draft_locked),
                can_edit_steps=can_edit_live,
            )
        else:
            self._selected_step_id = ""
            self._selected_revision_id = ""

        caps = WorkflowsCapabilitiesView(
            authoring_available=True,
            session_available=self._session is not None,
            can_create=not draft_locked,
            can_save=bool(workflow_detail is not None and workflow_detail.can_save),
            can_edit=can_edit_live,
            can_run_control=run_view is not None
            and (
                run_view.can_cancel
                or run_view.can_answer_review
                or run_view.can_answer_effect
            ),
            authorable_step_types=AUTHORABLE_STEP_TYPES,
        )

        status_parts = [f"{total_workflows_count} workflows"]
        if workflow_detail is not None:
            status_parts.append(f"{len(step_rows)} steps")
            if issue_views:
                status_parts.append(f"{len(issue_views)} issues")
            if workflow_detail.is_inspecting:
                status_parts.append("inspecting revision")
            elif workflow_detail.is_dirty:
                status_parts.append("unsaved draft")
        elif draft_locked:
            status_parts.append("draft locked")
        if run_view is not None:
            status_parts.append(f"run: {run_view.state}")

        snap = WorkflowsViewSnapshot(
            revision=self._revision,
            view=self._view,
            filter_text=self._filter_text,
            status_line=" · ".join(status_parts),
            draft_status=draft_status,
            total_workflows_count=total_workflows_count,
            issue_count=len(issue_views),
            step_count=len(step_rows),
            revision_count=len(revision_rows),
            selected_workflow_id=self._selected_workflow_id,
            selected_step_id=self._selected_step_id,
            selected_revision_id=self._selected_revision_id,
            workflow_rows=tuple(workflow_rows),
            step_rows=tuple(step_rows),
            revision_rows=tuple(revision_rows),
            issues=issue_views,
            selected_workflow_detail=workflow_detail,
            selected_step_detail=step_detail,
            run_view=run_view,
            capabilities=caps,
        )
        self._loaded = True
        self._last_snapshot = snap
        return snap

    async def snapshot(self, *, refresh: bool = False) -> WorkflowsViewSnapshot:
        async with self._mutation_lock:
            if not self._loaded or refresh or self._last_snapshot is None:
                return await self._load_state_locked(bump_revision=refresh)
            return self._last_snapshot

    async def refresh(self) -> WorkflowsCommandResult:
        async with self._mutation_lock:
            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        return WorkflowsCommandResult(
            action="refresh",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message="Refreshed workflows.",
            snapshot=snap,
        )

    async def set_view(self, view: str) -> WorkflowsCommandResult:
        if view not in WORKFLOWS_VIEW_MODES:
            return self._declined(
                "set_view", "invalid_workflows_view", f"Unsupported view: {view}"
            )
        async with self._mutation_lock:
            self._view = view  # type: ignore[assignment]
            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        return WorkflowsCommandResult(
            action="set_view",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message="",
            snapshot=snap,
        )

    async def set_filter(self, filter_text: str) -> WorkflowsCommandResult:
        clean = str(filter_text).strip()
        if len(clean) > _MAX_FILTER_CHARS:
            return self._declined(
                "set_filter",
                "invalid_workflows_query",
                f"Filter query exceeds {_MAX_FILTER_CHARS} characters.",
            )
        async with self._mutation_lock:
            self._filter_text = clean
            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        return WorkflowsCommandResult(
            action="set_filter",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message="",
            snapshot=snap,
        )

    async def clear_filters(self) -> WorkflowsCommandResult:
        async with self._mutation_lock:
            self._filter_text = ""
            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        return WorkflowsCommandResult(
            action="clear_filters",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message="Cleared workflow filter.",
            snapshot=snap,
        )

    async def select_workflow(self, workflow_id: str) -> WorkflowsCommandResult:
        if self._documents is None or self._drafts is None:
            return self._declined(
                "select_workflow",
                "service_unavailable",
                "Workflows authoring service is unavailable.",
            )
        target_id = str(workflow_id).strip()
        if not target_id:
            return self._declined(
                "select_workflow", "workflow_not_found", "Workflow not found."
            )
        async with self._mutation_lock:
            head = await asyncio.to_thread(self._documents.get_head, target_id)
            if head is None:
                return self._declined(
                    "select_workflow", "workflow_not_found", "Workflow not found."
                )
            try:
                await self._drafts.select(head.workflow_id, head.revision_id)
            except (DraftWriteFailed, RevisionConflict) as err:
                return self._declined(
                    "select_workflow", "draft_locked", _safe_str(err, "Cannot switch workflow.")
                )
            self._selected_workflow_id = head.workflow_id
            self._inspection = None
            self._selected_step_id = ""
            self._selected_revision_id = head.revision_id
            if self._filter_text:
                # Ensure deep-selected workflow remains visible.
                visible = await asyncio.to_thread(
                    lambda: self._documents.list_workflow_summaries(  # type: ignore[union-attr]
                        page_size=_MAX_LIBRARY_ROWS, offset=0, query=self._filter_text
                    )
                )
                if not any(wf_id == head.workflow_id for _n, wf_id, _r in visible):
                    self._filter_text = ""
            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        return WorkflowsCommandResult(
            action="select_workflow",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message="",
            snapshot=snap,
        )

    async def select_step(self, step_id: str) -> WorkflowsCommandResult:
        target = str(step_id).strip()
        async with self._mutation_lock:
            if not self._loaded or self._last_snapshot is None:
                await self._load_state_locked(bump_revision=False)
            cur = self._last_snapshot
            assert cur is not None
            if not any(s.step_id == target for s in cur.step_rows):
                return self._declined(
                    "select_step", "step_not_found", "Step not found."
                )
            self._selected_step_id = target
            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        return WorkflowsCommandResult(
            action="select_step",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message="",
            snapshot=snap,
        )

    async def move_selection(self, direction: str) -> WorkflowsCommandResult:
        if direction not in ("up", "down"):
            return self._declined(
                "move_selection", "invalid_direction", "Direction must be up or down."
            )
        async with self._mutation_lock:
            if not self._loaded or self._last_snapshot is None:
                await self._load_state_locked(bump_revision=False)
            cur = self._last_snapshot
            assert cur is not None
            if self._view == "library":
                ids = [r.workflow_id for r in cur.workflow_rows]
                if ids:
                    try:
                        idx = ids.index(self._selected_workflow_id)
                    except ValueError:
                        idx = 0
                    next_idx = (
                        max(0, idx - 1)
                        if direction == "up"
                        else min(len(ids) - 1, idx + 1)
                    )
                    next_id = ids[next_idx]
                    if (
                        next_id != self._selected_workflow_id
                        and self._documents is not None
                        and self._drafts is not None
                    ):
                        head = await asyncio.to_thread(
                            self._documents.get_head, next_id
                        )
                        if head is not None:
                            try:
                                await self._drafts.select(
                                    head.workflow_id, head.revision_id
                                )
                            except (DraftWriteFailed, RevisionConflict):
                                return self._declined(
                                    "move_selection",
                                    "draft_locked",
                                    "Pending draft could not be flushed before switching.",
                                )
                        self._selected_workflow_id = next_id
                        self._inspection = None
                        self._selected_step_id = ""
                        self._selected_revision_id = ""
            elif self._view == "steps":
                ids = [r.step_id for r in cur.step_rows]
                if ids:
                    try:
                        idx = ids.index(self._selected_step_id)
                    except ValueError:
                        idx = 0
                    next_idx = (
                        max(0, idx - 1)
                        if direction == "up"
                        else min(len(ids) - 1, idx + 1)
                    )
                    self._selected_step_id = ids[next_idx]
            elif self._view == "revisions":
                ids = [r.revision_id for r in cur.revision_rows]
                if ids:
                    try:
                        idx = ids.index(self._selected_revision_id)
                    except ValueError:
                        idx = 0
                    next_idx = (
                        max(0, idx - 1)
                        if direction == "up"
                        else min(len(ids) - 1, idx + 1)
                    )
                    self._selected_revision_id = ids[next_idx]
            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        return WorkflowsCommandResult(
            action="move_selection",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message="",
            snapshot=snap,
        )

    async def apply_nav_context(
        self,
        *,
        workflow_id: str | None = None,
        view: str | None = None,
    ) -> WorkflowsCommandResult:
        if view is not None and view not in WORKFLOWS_VIEW_MODES:
            return self._declined(
                "apply_nav_context",
                "invalid_workflows_view",
                f"Unsupported view: {view}",
            )
        target_wf = workflow_id.strip() if isinstance(workflow_id, str) else None
        if target_wf == "":
            target_wf = None
        matched = False
        failed_snap: WorkflowsViewSnapshot | None = None
        failed_result: WorkflowsCommandResult | None = None
        async with self._mutation_lock:
            if target_wf is not None and self._documents is not None and self._drafts is not None:
                head = await asyncio.to_thread(self._documents.get_head, target_wf)
                if head is not None:
                    try:
                        await self._drafts.select(head.workflow_id, head.revision_id)
                    except (DraftWriteFailed, RevisionConflict) as err:
                        snap = await self._load_state_locked(bump_revision=True)
                        failed_snap = snap
                        failed_result = WorkflowsCommandResult(
                            action="apply_nav_context",
                            accepted=False,
                            revision=snap.revision,
                            status="declined",
                            message=_safe_str(
                                err, "Cannot switch workflow while draft is locked."
                            ),
                            severity="warning",
                            reason="draft_locked",
                            snapshot=snap,
                        )
                    else:
                        self._selected_workflow_id = head.workflow_id
                        self._inspection = None
                        self._selected_step_id = ""
                        self._selected_revision_id = head.revision_id
                        self._filter_text = ""
                        matched = True

            if failed_result is None:
                if view is not None:
                    self._view = view  # type: ignore[assignment]
                snap = await self._load_state_locked(bump_revision=True)
        if failed_result is not None:
            assert failed_snap is not None
            self._notify_listeners(failed_snap)
            return failed_result
        self._notify_listeners(snap)
        if target_wf is not None:
            msg = "Focused workflow." if matched else "Requested workflow not found."
        else:
            msg = ""
        return WorkflowsCommandResult(
            action="apply_nav_context",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message=msg,
            snapshot=snap,
        )

    async def create_workflow(self, name: str) -> WorkflowsCommandResult:
        if self._documents is None or self._drafts is None:
            return self._declined(
                "create_workflow",
                "service_unavailable",
                "Workflows authoring service is unavailable.",
            )
        try:
            clean_name = validate_workflow_name(name)
        except ValueError as err:
            return self._declined("create_workflow", "invalid_workflow_name", str(err))

        async with self._mutation_lock:
            if self._drafts.editing_locked:
                return self._declined(
                    "create_workflow",
                    "draft_locked",
                    "Cannot create a workflow while draft editing is locked.",
                )
            try:
                if self._drafts.current is not None:
                    await self._drafts.flush()
                raw = self._documents.edit_field(
                    '{"steps":[],"inputs":{}}', "/name", clean_name
                )
                rev = await asyncio.to_thread(self._documents.create, raw)
                await self._drafts.select(rev.workflow_id, rev.revision_id)
            except (InvalidDraft, DraftWriteFailed, RevisionConflict) as err:
                return self._declined(
                    "create_workflow", "create_refused", _safe_str(err, "Failed to create workflow.")
                )
            self._filter_text = ""
            self._selected_workflow_id = rev.workflow_id
            self._inspection = None
            self._selected_step_id = ""
            self._selected_revision_id = rev.revision_id
            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        return WorkflowsCommandResult(
            action="create_workflow",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message=f"Created workflow '{clean_name}'.",
            snapshot=snap,
        )

    async def save_revision(self) -> WorkflowsCommandResult:
        if self._documents is None or self._drafts is None:
            return self._declined(
                "save_revision",
                "service_unavailable",
                "Workflows authoring service is unavailable.",
            )
        async with self._mutation_lock:
            if self._inspection is not None:
                return self._declined(
                    "save_revision",
                    "inspecting_revision",
                    "Return to the live draft or copy this revision to head before saving.",
                )
            if self._drafts.current is None:
                return self._declined(
                    "save_revision", "no_workflow_selected", "Select a workflow first."
                )
            try:
                saved = await self._drafts.save_revision()
            except (InvalidDraft, DraftConflict, DraftWriteFailed, RevisionConflict) as err:
                return self._declined(
                    "save_revision", "save_refused", _safe_str(err, "Could not save revision.")
                )
            self._selected_revision_id = saved.revision_id
            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        return WorkflowsCommandResult(
            action="save_revision",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message=f"Saved revision {saved.revision_id[:8]}.",
            snapshot=snap,
        )

    async def discard_draft(self) -> WorkflowsCommandResult:
        if self._documents is None or self._drafts is None:
            return self._declined(
                "discard_draft",
                "service_unavailable",
                "Workflows authoring service is unavailable.",
            )
        async with self._mutation_lock:
            if self._inspection is not None:
                return self._declined(
                    "discard_draft",
                    "inspecting_revision",
                    "Cannot discard while inspecting an immutable revision.",
                )
            if self._drafts.current is None:
                return self._declined(
                    "discard_draft", "no_workflow_selected", "Select a workflow first."
                )
            try:
                await self._drafts.discard_draft()
            except (
                InvalidDraft,
                DraftConflict,
                DraftWriteFailed,
                RevisionConflict,
            ) as err:
                return self._declined(
                    "discard_draft", "discard_refused", _safe_str(err, "Could not discard draft.")
                )
            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        return WorkflowsCommandResult(
            action="discard_draft",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message="Discarded uncommitted draft changes.",
            snapshot=snap,
        )

    async def validate_draft(self) -> WorkflowsCommandResult:
        if self._documents is None or self._drafts is None:
            return self._declined(
                "validate_draft",
                "service_unavailable",
                "Workflows authoring service is unavailable.",
            )
        async with self._mutation_lock:
            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        msg = (
            "Validation passed (0 issues)."
            if snap.issue_count == 0
            else f"Validation found {snap.issue_count} issue(s)."
        )
        return WorkflowsCommandResult(
            action="validate_draft",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message=msg,
            severity="warning" if snap.issue_count > 0 else "information",
            snapshot=snap,
        )

    async def add_step(
        self,
        step_type: str,
        *,
        after_step_id: str | None = None,
    ) -> WorkflowsCommandResult:
        if self._documents is None or self._drafts is None:
            return self._declined(
                "add_step",
                "service_unavailable",
                "Workflows authoring service is unavailable.",
            )
        if step_type not in AUTHORABLE_STEP_TYPES:
            return self._declined(
                "add_step",
                "unsupported_step_type",
                f"Step type '{step_type}' is not authorable locally.",
            )
        async with self._mutation_lock:
            if self._inspection is not None:
                return self._declined(
                    "add_step",
                    "inspecting_revision",
                    "Return to the live draft before adding steps.",
                )
            draft = self._drafts.current
            if draft is None:
                return self._declined(
                    "add_step", "no_workflow_selected", "Select a workflow first."
                )
            if draft.error:
                return self._declined(
                    "add_step",
                    "invalid_draft",
                    "Repair raw JSON before adding steps.",
                )
            anchor = (after_step_id or "").strip()
            before_ids: set[str] = set()
            try:
                prev_doc = self._documents.project(draft.last_valid_json)
                before_ids = {
                    str(s.get("id")) for s in prev_doc.get("steps", ()) if isinstance(s, dict)
                }
                updated_raw = self._documents.edit_steps(
                    draft.raw_text, "add", anchor, step_type=step_type
                )
                updated_draft = self._drafts.update(updated_raw)
                await self._drafts.flush()
                new_doc = self._documents.project(updated_draft.last_valid_json)
                for s in new_doc.get("steps", ()):
                    if isinstance(s, dict):
                        sid = str(s.get("id") or "")
                        if sid and sid not in before_ids:
                            self._selected_step_id = sid
                            break
            except DraftWriteFailed as err:
                snap = await self._load_state_locked(bump_revision=True)
                err_msg = _safe_str(err, "Could not persist step addition.")
                failed_snap: WorkflowsViewSnapshot | None = snap
            except (InvalidDraft, ValueError, DraftConflict) as err:
                return self._declined(
                    "add_step", "edit_refused", _safe_str(err, "Could not add step.")
                )
            else:
                failed_snap = None
                err_msg = ""
                snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        if failed_snap is not None:
            return WorkflowsCommandResult(
                action="add_step",
                accepted=False,
                revision=failed_snap.revision,
                status="declined",
                message=err_msg,
                severity="warning",
                reason="draft_locked",
                snapshot=failed_snap,
            )
        return WorkflowsCommandResult(
            action="add_step",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message=f"Added {_type_label(step_type)} step.",
            snapshot=snap,
        )

    async def duplicate_step(self, step_id: str) -> WorkflowsCommandResult:
        if self._documents is None or self._drafts is None:
            return self._declined(
                "duplicate_step",
                "service_unavailable",
                "Workflows authoring service is unavailable.",
            )
        target = str(step_id).strip()
        async with self._mutation_lock:
            if self._inspection is not None:
                return self._declined(
                    "duplicate_step",
                    "inspecting_revision",
                    "Return to the live draft before duplicating steps.",
                )
            draft = self._drafts.current
            if draft is None or draft.error:
                return self._declined(
                    "duplicate_step",
                    "invalid_draft",
                    "Select a valid live draft before duplicating steps.",
                )
            try:
                prev_doc = self._documents.project(draft.last_valid_json)
                before_ids = {
                    str(s.get("id")) for s in prev_doc.get("steps", ()) if isinstance(s, dict)
                }
                updated_raw = self._documents.edit_steps(
                    draft.raw_text, "duplicate", target
                )
                updated_draft = self._drafts.update(updated_raw)
                await self._drafts.flush()
                new_doc = self._documents.project(updated_draft.last_valid_json)
                for s in new_doc.get("steps", ()):
                    if isinstance(s, dict):
                        sid = str(s.get("id") or "")
                        if sid and sid not in before_ids:
                            self._selected_step_id = sid
                            break
            except DraftWriteFailed as err:
                snap = await self._load_state_locked(bump_revision=True)
                err_msg = _safe_str(err, "Could not persist duplicated step.")
                failed_snap: WorkflowsViewSnapshot | None = snap
            except (InvalidDraft, DraftConflict) as err:
                return self._declined(
                    "duplicate_step", "edit_refused", _safe_str(err, "Could not duplicate step.")
                )
            else:
                failed_snap = None
                err_msg = ""
                snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        if failed_snap is not None:
            return WorkflowsCommandResult(
                action="duplicate_step",
                accepted=False,
                revision=failed_snap.revision,
                status="declined",
                message=err_msg,
                severity="warning",
                reason="draft_locked",
                snapshot=failed_snap,
            )
        return WorkflowsCommandResult(
            action="duplicate_step",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message="Duplicated step.",
            snapshot=snap,
        )

    async def move_step(self, step_id: str, direction: str) -> WorkflowsCommandResult:
        if direction not in ("up", "down"):
            return self._declined(
                "move_step", "invalid_direction", "Direction must be up or down."
            )
        if self._documents is None or self._drafts is None:
            return self._declined(
                "move_step",
                "service_unavailable",
                "Workflows authoring service is unavailable.",
            )
        target = str(step_id).strip()
        offset = -1 if direction == "up" else 1
        async with self._mutation_lock:
            if self._inspection is not None:
                return self._declined(
                    "move_step",
                    "inspecting_revision",
                    "Return to the live draft before moving steps.",
                )
            draft = self._drafts.current
            if draft is None or draft.error:
                return self._declined(
                    "move_step",
                    "invalid_draft",
                    "Select a valid live draft before moving steps.",
                )
            try:
                updated_raw = self._documents.edit_steps(
                    draft.raw_text, "move", target, offset=offset
                )
                self._drafts.update(updated_raw)
                await self._drafts.flush()
                self._selected_step_id = target
            except DraftWriteFailed as err:
                snap = await self._load_state_locked(bump_revision=True)
                err_msg = _safe_str(err, "Could not persist moved step.")
                failed_snap: WorkflowsViewSnapshot | None = snap
            except (InvalidDraft, DraftConflict) as err:
                return self._declined(
                    "move_step", "edit_refused", _safe_str(err, "Could not move step.")
                )
            else:
                failed_snap = None
                err_msg = ""
                snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        if failed_snap is not None:
            return WorkflowsCommandResult(
                action="move_step",
                accepted=False,
                revision=failed_snap.revision,
                status="declined",
                message=err_msg,
                severity="warning",
                reason="draft_locked",
                snapshot=failed_snap,
            )
        return WorkflowsCommandResult(
            action="move_step",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message=f"Moved step {direction}.",
            snapshot=snap,
        )

    async def delete_step(self, step_id: str) -> WorkflowsCommandResult:
        if self._documents is None or self._drafts is None:
            return self._declined(
                "delete_step",
                "service_unavailable",
                "Workflows authoring service is unavailable.",
            )
        target = str(step_id).strip()
        async with self._mutation_lock:
            if self._inspection is not None:
                return self._declined(
                    "delete_step",
                    "inspecting_revision",
                    "Return to the live draft before deleting steps.",
                )
            draft = self._drafts.current
            if draft is None or draft.error:
                return self._declined(
                    "delete_step",
                    "invalid_draft",
                    "Select a valid live draft before deleting steps.",
                )
            try:
                updated_raw = self._documents.edit_steps(
                    draft.raw_text, "delete", target
                )
                self._drafts.update(updated_raw)
                await self._drafts.flush()
                if self._selected_step_id == target:
                    self._selected_step_id = ""
            except DraftWriteFailed as err:
                snap = await self._load_state_locked(bump_revision=True)
                err_msg = _safe_str(err, "Could not persist deleted step.")
                failed_snap: WorkflowsViewSnapshot | None = snap
            except (InvalidDraft, DraftConflict) as err:
                return self._declined(
                    "delete_step", "edit_refused", _safe_str(err, "Could not delete step.")
                )
            else:
                failed_snap = None
                err_msg = ""
                snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        if failed_snap is not None:
            return WorkflowsCommandResult(
                action="delete_step",
                accepted=False,
                revision=failed_snap.revision,
                status="declined",
                message=err_msg,
                severity="warning",
                reason="draft_locked",
                snapshot=failed_snap,
            )
        return WorkflowsCommandResult(
            action="delete_step",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message="Deleted step.",
            snapshot=snap,
        )

    async def edit_field(
        self,
        pointer: str,
        value_text: str,
        *,
        as_json: bool = False,
    ) -> WorkflowsCommandResult:
        if self._documents is None or self._drafts is None:
            return self._declined(
                "edit_field",
                "service_unavailable",
                "Workflows authoring service is unavailable.",
            )
        ptr = str(pointer).strip()
        if not ptr.startswith("/"):
            return self._declined(
                "edit_field", "invalid_pointer", "Pointer must start with '/'."
            )
        async with self._mutation_lock:
            if self._inspection is not None:
                return self._declined(
                    "edit_field",
                    "inspecting_revision",
                    "Return to the live draft before editing fields.",
                )
            draft = self._drafts.current
            if draft is None:
                return self._declined(
                    "edit_field", "no_workflow_selected", "Select a workflow first."
                )
            if draft.error and not as_json:
                return self._declined(
                    "edit_field",
                    "invalid_draft",
                    "Repair raw JSON before editing fields.",
                )
            try:
                if as_json:
                    self._drafts.update_field(ptr, value_text)
                else:
                    updated_raw = self._documents.edit_field(
                        draft.raw_text, ptr, value_text
                    )
                    self._drafts.update(updated_raw)
                await self._drafts.flush()
            except DraftWriteFailed as err:
                snap = await self._load_state_locked(bump_revision=True)
                err_msg = _safe_str(err, "Could not persist field edit.")
                failed_snap: WorkflowsViewSnapshot | None = snap
            except (InvalidDraft, DraftConflict) as err:
                return self._declined(
                    "edit_field", "edit_refused", _safe_str(err, "Field edit rejected.")
                )
            else:
                failed_snap = None
                err_msg = ""
                snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        if failed_snap is not None:
            return WorkflowsCommandResult(
                action="edit_field",
                accepted=False,
                revision=failed_snap.revision,
                status="declined",
                message=err_msg,
                severity="warning",
                reason="draft_locked",
                snapshot=failed_snap,
            )
        return WorkflowsCommandResult(
            action="edit_field",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message=f"Updated {ptr}.",
            snapshot=snap,
        )

    async def inspect_revision(self, revision_id: str) -> WorkflowsCommandResult:
        if self._documents is None or self._drafts is None:
            return self._declined(
                "inspect_revision",
                "service_unavailable",
                "Workflows authoring service is unavailable.",
            )
        rev_id = str(revision_id).strip()
        async with self._mutation_lock:
            if not self._selected_workflow_id:
                return self._declined(
                    "inspect_revision", "no_workflow_selected", "Select a workflow first."
                )
            try:
                if self._drafts.current is not None:
                    await self._drafts.flush()
                rev = await asyncio.to_thread(
                    self._documents.get_revision, self._selected_workflow_id, rev_id
                )
            except (DraftWriteFailed, RevisionConflict) as err:
                return self._declined(
                    "inspect_revision",
                    "revision_not_found",
                    _safe_str(err, "Revision not found."),
                )
            self._inspection = rev
            self._selected_revision_id = rev.revision_id
            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        return WorkflowsCommandResult(
            action="inspect_revision",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message=f"Inspecting revision {rev.revision_id[:8]}.",
            snapshot=snap,
        )

    async def return_to_draft(self) -> WorkflowsCommandResult:
        async with self._mutation_lock:
            self._inspection = None
            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        return WorkflowsCommandResult(
            action="return_to_draft",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message="Returned to live draft.",
            snapshot=snap,
        )

    async def copy_inspected_to_head(self) -> WorkflowsCommandResult:
        if self._documents is None or self._drafts is None:
            return self._declined(
                "copy_inspected_to_head",
                "service_unavailable",
                "Workflows authoring service is unavailable.",
            )
        async with self._mutation_lock:
            if self._inspection is None:
                return self._declined(
                    "copy_inspected_to_head",
                    "not_inspecting",
                    "Inspect a historical revision first.",
                )
            try:
                if self._drafts.current is not None:
                    await self._drafts.flush()
                head = await asyncio.to_thread(
                    self._documents.get_head, self._inspection.workflow_id
                )
                if head is None:
                    return self._declined(
                        "copy_inspected_to_head",
                        "head_unavailable",
                        "Workflow saved head is unavailable.",
                    )
                await self._drafts.copy_revision_to_head(self._inspection, head)
                self._inspection = None
            except (
                InvalidDraft,
                DraftConflict,
                DraftWriteFailed,
                RevisionConflict,
            ) as err:
                return self._declined(
                    "copy_inspected_to_head",
                    "copy_refused",
                    _safe_str(err, "Could not copy revision to head."),
                )
            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        return WorkflowsCommandResult(
            action="copy_inspected_to_head",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message="Copied inspected revision into live head draft.",
            snapshot=snap,
        )

    async def cancel_run(self, run_id: str) -> WorkflowsCommandResult:
        if self._session is None:
            return self._declined(
                "cancel_run",
                "session_unavailable",
                "Workflow run session is not attached.",
            )
        target = str(run_id).strip()
        async with self._mutation_lock:
            rv = self._session.view()
            if rv is None or rv.run_id != target:
                return self._declined(
                    "cancel_run", "run_not_found", "Active workflow run not found."
                )
            if rv.state not in _ACTIVE_RUN_STATES:
                return self._declined(
                    "cancel_run",
                    "run_not_active",
                    f"Workflow run is already '{rv.state}' and cannot be cancelled.",
                )
            self._session.cancel(target)
            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        return WorkflowsCommandResult(
            action="cancel_run",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message="Requested workflow run cancellation.",
            snapshot=snap,
        )

    async def answer_review(
        self,
        run_id: str,
        step_id: str,
        *,
        accept: bool,
        review_text: str | None = None,
    ) -> WorkflowsCommandResult:
        if self._session is None:
            return self._declined(
                "answer_review",
                "session_unavailable",
                "Workflow run session is not attached.",
            )
        async with self._mutation_lock:
            if review_text is not None:
                updated = self._session.update_review(run_id, step_id, review_text)
                if not updated:
                    snap = await self._load_state_locked(bump_revision=True)
                    failed_snap: WorkflowsViewSnapshot | None = snap
                else:
                    failed_snap = None
            else:
                failed_snap = None

            if failed_snap is None:
                ok = self._session.answer_review(run_id, step_id, accept=bool(accept))
                if not ok:
                    return self._declined(
                        "answer_review",
                        "review_not_waiting",
                        "No matching human review gate is waiting.",
                    )
                snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        if failed_snap is not None:
            return WorkflowsCommandResult(
                action="answer_review",
                accepted=False,
                revision=failed_snap.revision,
                status="declined",
                message="Review text was rejected by the active workflow session.",
                severity="warning",
                reason="review_invalid",
                snapshot=failed_snap,
            )
        return WorkflowsCommandResult(
            action="answer_review",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message="Accepted review gate." if accept else "Rejected review gate.",
            snapshot=snap,
        )

    async def answer_effect(
        self,
        run_id: str,
        step_id: str,
        *,
        approved: bool,
        effect_digest: str,
    ) -> WorkflowsCommandResult:
        if self._session is None:
            return self._declined(
                "answer_effect",
                "session_unavailable",
                "Workflow run session is not attached.",
            )
        expected_digest = str(effect_digest).strip()
        if not expected_digest:
            return self._declined(
                "answer_effect",
                "effect_mismatch",
                "Effect approval requires a matching pending_effect_digest.",
            )
        async with self._mutation_lock:
            rv = self._session.view()
            if (
                rv is None
                or rv.state != "approval"
                or rv.run_id != run_id
                or rv.step_id != step_id
                or rv.pending_effect is None
            ):
                return self._declined(
                    "answer_effect",
                    "effect_not_waiting",
                    "No matching effect approval is waiting.",
                )
            actual_digest = _effect_digest(rv.pending_effect)
            if expected_digest != actual_digest:
                return self._declined(
                    "answer_effect",
                    "effect_mismatch",
                    "Pending workflow effect changed; refresh and confirm again.",
                )
            ok = self._session.answer_effect(
                run_id,
                step_id,
                rv.pending_effect.payload_json,
                approve=bool(approved),
            )
            if not ok:
                return self._declined(
                    "answer_effect",
                    "effect_not_waiting",
                    "No matching effect approval is waiting.",
                )
            snap = await self._load_state_locked(bump_revision=True)
        self._notify_listeners(snap)
        return WorkflowsCommandResult(
            action="answer_effect",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message="Approved workflow effect." if approved else "Denied workflow effect.",
            snapshot=snap,
        )
