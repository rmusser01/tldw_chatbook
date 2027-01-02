"""Local Research Workspace adapter over the existing workspace registry."""

from __future__ import annotations

import asyncio
from contextlib import closing
from threading import Event
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from tldw_chatbook.Chat.rag_scope import RagScope, ScopeItem
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDBError, ConflictError
from tldw_chatbook.Media.media_reading_scope_service import MediaReadingBackend
from tldw_chatbook.Workspaces import DEFAULT_WORKSPACE_ID
from tldw_chatbook.Workspaces.models import WorkspaceRecord
from tldw_chatbook.Workspaces.registry_service import (
    LocalWorkspaceRegistryService,
    WorkspaceRegistryServiceError,
    next_local_workspace_identity,
)

from .contracts import (
    BoundedPageResult,
    CapabilityUnavailableError,
    MAX_RESEARCH_SELECTION_IDS,
    QualifiedWorkspaceRef,
    ResearchCatalogItem,
    ResearchCapability,
    ResearchSourcePreview,
    ResearchSourcePage,
    ResearchSourceSummary,
    ResearchWorkspaceSummary,
    RetrievalMode,
    SourceSelectionResult,
    SourceReadiness,
    WorkspaceDataSource,
    require_capability,
)
from .quick_notes import (
    ResearchNoteConflictError,
    ResearchNotePage,
    ResearchNotePageRequest,
    ResearchNoteSaveRequest,
    ResearchQuickNote,
    encode_note_keywords,
    split_note_keywords,
)
from .source_operations import (
    CanonicalItemType,
    ResearchSourceOperation,
    SourceOperationStage,
    SourceOperationStatus,
)
from .source_operation_store import SourceOperationConflictError
from .source_readiness import normalize_local_readiness
from ..Backup_Recovery.runtime_producer_lifetime import (
    call_research_local as call_local,
)

if TYPE_CHECKING:
    from .chat_models import ResearchChatSessionRequest, ResearchChatTurnRequest
    from .local_chat import LocalResearchChat
    from .local_studio import LocalStudioAdapter
    from .studio_models import ResearchStudioRequest, StudioSpeechChoice, WorkspaceOutputRef
    from .studio_service import ResearchStudioService, StudioAttempts


_LOCAL_AVAILABLE = ResearchCapability(
    available=True,
    reason_code="available",
    user_message="Available in Local workspaces.",
    owner="local",
)
_LOCAL_DELETE = ResearchCapability(
    available=False,
    reason_code="settings_owned",
    user_message="Delete local workspaces from Settings.",
    owner="settings",
    recovery_action="Open Settings > Workspaces.",
)
_LOCAL_CAPABILITIES: Mapping[str, ResearchCapability] = {
    "list": _LOCAL_AVAILABLE,
    "get": _LOCAL_AVAILABLE,
    "create": _LOCAL_AVAILABLE,
    "update": _LOCAL_AVAILABLE,
    "duplicate": _LOCAL_AVAILABLE,
    "archive": _LOCAL_AVAILABLE,
    "restore": _LOCAL_AVAILABLE,
    "delete": _LOCAL_DELETE,
    "list_sources": _LOCAL_AVAILABLE,
    "search_catalog": _LOCAL_AVAILABLE,
    "attach_existing": _LOCAL_AVAILABLE,
    "remove_source": _LOCAL_AVAILABLE,
    "reorder_sources": _LOCAL_AVAILABLE,
    "preview_source": _LOCAL_AVAILABLE,
    "get_readiness": _LOCAL_AVAILABLE,
    "set_selected_scope": _LOCAL_AVAILABLE,
}
_LOCAL_NOTE_CAPABILITIES = ("list_notes", "get_note", "save_note", "delete_note")


def _page_bounds(limit: object, offset: object) -> tuple[int, int]:
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")
    if type(offset) is not int or not 0 <= offset <= 10_000:
        raise ValueError("offset must be between 0 and 10000")
    return limit, offset


def _bounded_query(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("query must be text")
    normalized = value.strip()
    if len(normalized) > 1000:
        raise ValueError("query is too long")
    return normalized


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class LocalResearchWorkspaceAdapter:
    """Expose Research notebook lifecycle without changing local ownership."""

    def __init__(
        self,
        service: LocalWorkspaceRegistryService,
        *,
        id_factory: Callable[[], str] | None = None,
        media_scope_service: Any | None = None,
        operation_store: Any | None = None,
        association_scheduler: Any | None = None,
        operation_id_factory: Callable[[], str] | None = None,
        now_factory: Callable[[], str] | None = None,
        notes_scope_service: Any | None = None,
        notes_user_id: str = "",
        chat: LocalResearchChat | None = None,
        studio: LocalStudioAdapter | None = None,
        studio_attempts: StudioAttempts | None = None,
    ) -> None:
        self._service = service
        self._id_factory = id_factory
        self._media_scope = media_scope_service
        self._operation_store = operation_store
        self._association_scheduler = association_scheduler
        self._operation_id_factory = operation_id_factory or (
            lambda: f"source-operation-{uuid4().hex}"
        )
        self._now_factory = now_factory or _utc_now
        self._notes_scope = notes_scope_service
        self._notes_user_id = notes_user_id.strip()
        self._note_write_lock = asyncio.Lock()
        self._chat = chat
        self._chat_turns = None
        self._studio = None
        if chat is not None:
            from .chat_service import ResearchChatService

            self._chat_turns = ResearchChatService(self._answer_chat_turn)
        if studio is not None and chat is not None:
            from .studio_generation import ResearchStudioGenerator
            from .studio_service import ResearchStudioService

            generator = ResearchStudioGenerator(
                self.capture_chat_sources, self._read_studio_evidence,
                chat.stream_studio, self._studio_approvals,
            )
            self._studio = ResearchStudioService(
                generator, studio, attempts=studio_attempts
            )

    async def list_workspaces(
        self, *, include_archived: bool = False
    ) -> tuple[ResearchWorkspaceSummary, ...]:
        require_capability(_LOCAL_CAPABILITIES, "list")
        records = await call_local(
            self._service.list_workspaces, include_archived=include_archived
        )
        return tuple(
            self._summary(record)
            for record in records
            if record.workspace_id != DEFAULT_WORKSPACE_ID
        )

    async def get_workspace(
        self, ref: QualifiedWorkspaceRef
    ) -> ResearchWorkspaceSummary | None:
        self._require_local_ref(ref)
        require_capability(_LOCAL_CAPABILITIES, "get")
        record = await call_local(self._service.get_workspace, ref.workspace_id)
        return self._matching_summary(ref, record) if record is not None else None

    async def create_workspace(
        self, *, name: str, description: str = "", template_id: str = ""
    ) -> ResearchWorkspaceSummary:
        require_capability(_LOCAL_CAPABILITIES, "create")
        if template_id.strip():
            raise CapabilityUnavailableError(
                ResearchCapability(
                    available=False,
                    reason_code="template_unavailable",
                    user_message="Local workspace templates are not available.",
                    owner="local",
                    recovery_action="Create a blank workspace.",
                )
            )
        record = await call_local(
            self._service.create_workspace,
            workspace_id=await self._next_workspace_id(),
            name=name,
            description=description,
        )
        return self._summary(record)

    async def update_workspace(
        self,
        ref: QualifiedWorkspaceRef,
        *,
        name: str | None = None,
        description: str | None = None,
        expected_version: int | None = None,
    ) -> ResearchWorkspaceSummary:
        self._require_local_ref(ref)
        require_capability(_LOCAL_CAPABILITIES, "update")
        if name is None and description is None:
            current = await self.get_workspace(ref)
            if current is None:
                raise ValueError(f"Workspace not found: {ref.workspace_id}")
            return current
        record = await call_local(
            self._service.update_workspace_metadata,
            ref.workspace_id,
            name=name,
            description=description,
        )
        return self._matching_summary(ref, record)

    async def duplicate_workspace(
        self, ref: QualifiedWorkspaceRef, *, name: str
    ) -> ResearchWorkspaceSummary:
        self._require_local_ref(ref)
        require_capability(_LOCAL_CAPABILITIES, "duplicate")
        source = await call_local(self._service.get_workspace, ref.workspace_id)
        if source is None:
            raise ValueError(f"Workspace not found: {ref.workspace_id}")
        record = await call_local(
            self._service.create_workspace,
            workspace_id=await self._next_workspace_id(),
            name=name,
            description=source.description,
        )
        return self._summary(record)

    async def archive_workspace(
        self,
        ref: QualifiedWorkspaceRef,
        *,
        expected_version: int | None = None,
    ) -> ResearchWorkspaceSummary:
        self._require_local_ref(ref)
        require_capability(_LOCAL_CAPABILITIES, "archive")
        record = await call_local(
            self._service.archive_workspace, ref.workspace_id
        )
        return self._matching_summary(ref, record)

    async def restore_workspace(
        self,
        ref: QualifiedWorkspaceRef,
        *,
        expected_version: int | None = None,
    ) -> ResearchWorkspaceSummary:
        self._require_local_ref(ref)
        require_capability(_LOCAL_CAPABILITIES, "restore")
        record = await call_local(
            self._service.unarchive_workspace, ref.workspace_id
        )
        return self._matching_summary(ref, record)

    async def delete_workspace(
        self,
        ref: QualifiedWorkspaceRef,
        *,
        expected_version: int | None = None,
    ) -> bool:
        self._require_local_ref(ref)
        require_capability(_LOCAL_CAPABILITIES, "delete")
        raise AssertionError("unreachable")

    async def capabilities(
        self, ref: QualifiedWorkspaceRef
    ) -> Mapping[str, ResearchCapability]:
        self._require_local_ref(ref)
        capabilities = dict(_LOCAL_CAPABILITIES)
        available = self._notes_scope is not None and bool(self._notes_user_id)
        if available:
            await self.reconcile_quick_notes()
        note_capability = (
            _LOCAL_AVAILABLE
            if available
            else ResearchCapability(
                available=False,
                reason_code="local_notes_unavailable",
                user_message="Local Quick Notes are unavailable.",
                owner="local_notes",
                recovery_action="Restart after Local Notes storage is available.",
            )
        )
        capabilities.update(
            {name: note_capability for name in _LOCAL_NOTE_CAPABILITIES}
        )
        chat_capability = await self.chat_capability(ref)
        capabilities.update(
            {
                "list_chat_sessions": chat_capability,
                "create_chat_session": chat_capability,
                "send_chat_turn": chat_capability,
            }
        )
        capabilities.update(await self.studio_capabilities(ref))
        return capabilities

    async def studio_capabilities(
        self, ref: QualifiedWorkspaceRef
    ) -> Mapping[str, ResearchCapability]:
        self._require_local_ref(ref)
        return self._studio.owner.capabilities() if self._studio is not None else {}

    async def studio_speech_choices(self, ref):
        return await self._require_studio(ref).owner.speech_choices()

    async def preview_studio_voice(
        self, ref: QualifiedWorkspaceRef, choice: StudioSpeechChoice, speed: float,
    ) -> bytes:
        return await self._require_studio(ref).owner.audio.preview(choice, speed)

    async def native_studio_capabilities(self, ref, route, sources):
        ready = bool(route and sources and await self.studio_speech_choices(ref))
        audio = ResearchCapability(
            ready, "available" if ready else "local_speech_unavailable",
            "Local speech is ready." if ready else "Local Audio Summary needs a ready on-device voice and saved history.",
            "local_audio", "" if ready else "Verify a voice in the on-device Speech runtime, then refresh Studio with ready sources.",
        )
        return {
            "generate_grounded_artifact": audio,
            "create_audio_speech": audio,
            "get_tts_history_entry": audio,
        }

    async def chat_capability(self, ref: QualifiedWorkspaceRef) -> ResearchCapability:
        self._require_local_ref(ref)
        if self._chat is not None:
            return _LOCAL_AVAILABLE
        return ResearchCapability(
            False,
            "local_chat_unavailable",
            "Local conversation storage is unavailable.",
            "local",
        )

    def _require_chat(self, ref: QualifiedWorkspaceRef) -> LocalResearchChat:
        self._require_local_ref(ref)
        if self._chat is None:
            raise ValueError("Local Research Chat is unavailable")
        return self._chat

    async def list_chat_sessions(
        self, ref: QualifiedWorkspaceRef, *, limit: int = 20, offset: int = 0
    ):
        return await self._require_chat(ref).list_sessions(
            ref, limit=limit, offset=offset
        )

    async def create_chat_session(
        self, ref: QualifiedWorkspaceRef, request: ResearchChatSessionRequest
    ):
        return await self._require_chat(ref).create_session(ref, request)

    async def load_chat_messages(
        self, ref: QualifiedWorkspaceRef, conversation_id: str, *, skip: int = 0
    ):
        return await self._require_chat(ref).load_messages(
            ref, conversation_id, skip=skip
        )

    def unsaved_chat_request(self, ref: QualifiedWorkspaceRef, conversation_id: str):
        return self._require_chat(ref).unsaved_request(ref, conversation_id)

    async def check_chat_message(self, ref, conversation_id, selected) -> None:
        await self._require_chat(ref).check_message(ref, conversation_id, selected)

    async def edit_chat_message(self, ref, conversation_id, selected, body):
        await self._require_chat(ref).edit(ref, conversation_id, selected, body)

    async def delete_chat_message(self, ref, conversation_id, selected):
        return await self._require_chat(ref).delete(ref, conversation_id, selected)

    async def restore_chat_messages(self, ref, conversation_id, tombstones):
        return await self._require_chat(ref).restore(ref, conversation_id, tombstones)

    async def branch_chat_session(
        self, ref, conversation_id, selected, *, at_question=False
    ):
        return await self._require_chat(ref).branch(
            ref,
            conversation_id,
            selected,
            at_question=at_question,
        )

    async def resolve_chat_route(
        self, ref: QualifiedWorkspaceRef, provider: str, model: str
    ):
        return await self._require_chat(ref).resolve_route(provider, model)

    async def capture_chat_sources(self, ref: QualifiedWorkspaceRef):
        from .chat_service import capture_selected_sources

        self._require_local_ref(ref)
        _, count = await call_local(
            self._service.list_workspace_source_memberships,
            ref.workspace_id,
            limit=1,
            offset=0,
        )
        if not count:
            return ()
        return await capture_selected_sources(self, ref)

    async def send_chat_turn(
        self, request: ResearchChatTurnRequest, on_chunk, cancel_event
    ):
        self._require_chat(request.workspace)
        return await self._chat_turns.send(request, on_chunk, cancel_event)

    async def _answer_chat_turn(
        self, request: ResearchChatTurnRequest, on_chunk, cancel_event
    ):
        return await self._require_chat(request.workspace).answer(
            request,
            on_chunk,
            cancel_event,
            self.capture_chat_sources,
        )

    async def stop_chat_turn(self, ref: QualifiedWorkspaceRef, turn_id: str) -> bool:
        self._require_chat(ref)
        return self._chat_turns.stop(ref, turn_id)

    @property
    def studio(self) -> ResearchStudioService | None:
        """The Studio operations kept for Retry, or None without a Studio."""
        return self._studio

    def _require_studio(self, ref: QualifiedWorkspaceRef):
        self._require_local_ref(ref)
        if self._studio is None:
            raise ValueError("Local Studio is unavailable")
        return self._studio

    async def _studio_approvals(self, ref: QualifiedWorkspaceRef) -> tuple[str, ...]:
        store = self._require_chat(ref).overlay
        saved = await call_local(store.load, ref) if store else None
        return saved.chat_egress_consents if saved else ()

    async def _read_studio_evidence(self, request: ResearchStudioRequest):
        from .studio_generation import StudioEvidence

        if request.generation.focus:
            return await self._require_chat(request.workspace).focused_studio_evidence(request)
        if request.effective_retrieval is not RetrievalMode.FTS:
            raise ValueError("Enter a retrieval focus to use Vector or Hybrid")
        rows = []
        for source in request.retrieval_sources[:request.generation.retrieval.top_k]:
            preview = await self.preview_source(request.workspace, source.source_id, max_chars=6000, snippet_limit=0)
            if preview.ref != request.workspace or preview.catalog_item_id != source.catalog_item_id:
                raise ValueError("A source changed while loading its excerpt")
            if preview.text:
                rows.append(
                    StudioEvidence(
                        source,
                        preview.title or f"Library media {source.catalog_item_id}",
                        preview.text,
                    )
                )
        return tuple(rows)

    async def list_outputs(self, ref: QualifiedWorkspaceRef, *, limit: int = 20, offset: int = 0):
        return await self._require_studio(ref).owner.list_outputs(ref, limit=limit, offset=offset)

    async def list_output_records(
        self, ref: QualifiedWorkspaceRef, *, limit: int = 20, offset: int = 0
    ):
        return await self._require_studio(ref).owner.list_output_records(
            ref, limit=limit, offset=offset
        )

    async def resolve_output(self, output_ref: WorkspaceOutputRef):
        return await self._require_studio(output_ref.workspace).owner.resolve_output(output_ref)

    async def get_imported_report(self, request: ResearchStudioRequest):
        return await self._require_studio(request.workspace).owner.get_imported_report(request)

    async def save_imported_report(self, request: ResearchStudioRequest, report, *, supersedes=None):
        if request.research_run_ref is None:
            raise ValueError("Choose a verified Research run to import")
        return await self._require_studio(request.workspace).owner.save(request, report, supersedes=supersedes)

    async def generate_output(self, request: ResearchStudioRequest, on_chunk, cancel_event, *, replace_output=None, supersedes=None):
        from .studio_mapping import STUDIO_OUTPUT_MAPPINGS

        studio = self._require_studio(request.workspace)
        mapping = STUDIO_OUTPUT_MAPPINGS[request.workspace.data_source, request.output_kind]
        require_capability(studio.owner.capabilities(), mapping.create_capability)
        return await studio.generate(
            request, on_chunk, cancel_event, replace_output=replace_output, supersedes=supersedes,
        )

    async def cancel_output(self, ref: QualifiedWorkspaceRef, operation_id: str) -> bool:
        return self._require_studio(ref).cancel(ref, operation_id)

    async def retry_output(self, ref: QualifiedWorkspaceRef, operation_id: str):
        return await self._require_studio(ref).retry(ref, operation_id)

    async def delete_output(self, output_ref: WorkspaceOutputRef) -> None:
        await self._require_studio(output_ref.workspace).owner.delete(output_ref)

    async def unlink_output(self, output_ref: WorkspaceOutputRef) -> None:
        await self._require_studio(output_ref.workspace).owner.unlink_missing(output_ref)

    async def edit_output(self, output_ref: WorkspaceOutputRef, body: str) -> None:
        await self._require_studio(output_ref.workspace).owner.edit_output(output_ref, body)

    async def export_output(self, output_ref: WorkspaceOutputRef, format: str) -> bytes:
        return await self._require_studio(output_ref.workspace).owner.export_output(output_ref, format)

    async def reconcile_quick_notes(self) -> None:
        """Resume one bounded global page of durable Local note receipts."""

        notes = self._require_notes_scope("list_notes")
        async with self._note_write_lock:
            await self._reconcile_quick_note_receipts(notes, workspace_id=None)

    async def list_notes(
        self, ref: QualifiedWorkspaceRef, page: ResearchNotePageRequest
    ) -> ResearchNotePage:
        self._require_local_ref(ref)
        notes = self._require_notes_scope("list_notes")
        if not isinstance(page, ResearchNotePageRequest):
            raise TypeError("page must be ResearchNotePageRequest")
        async with self._note_write_lock:
            await self._reconcile_quick_note_receipts(
                notes, workspace_id=ref.workspace_id
            )
        if not page.query:
            memberships, total = await call_local(
                self._service.list_workspace_note_memberships,
                ref.workspace_id,
                limit=page.limit,
                offset=page.offset,
            )
            rows = tuple(
                note
                for note in await asyncio.gather(
                    *(
                        self._load_local_note(notes, ref, item.item_id)
                        for item in memberships
                    )
                )
                if note is not None
            )
            return BoundedPageResult(
                items=rows,
                limit=page.limit,
                offset=page.offset,
                total=total,
                has_more=page.offset + len(memberships) < total,
            )

        cancelled = Event()
        if getattr(notes, "research_notes_memory_backed", False) or getattr(
            getattr(self._service, "db", None), "is_memory_db", False
        ):
            return self._filtered_note_page(notes, ref, page, cancelled)
        try:
            from tldw_chatbook.Backup_Recovery.participants import (
                run_finite_local_worker,
            )

            return await call_local(
                run_finite_local_worker,
                self._filtered_note_page,
                notes,
                ref,
                page,
                cancelled,
            )
        finally:
            cancelled.set()

    def _filtered_note_page(
        self,
        notes: Any,
        ref: QualifiedWorkspaceRef,
        page: ResearchNotePageRequest,
        cancelled: Event,
    ) -> ResearchNotePage:
        """Search both local owners in bounded batches, retaining only the requested window."""
        selected = []
        matches = 0
        with closing(self._service.iter_workspace_note_ids(ref.workspace_id)) as pages:
            for note_ids in pages:
                if cancelled.is_set():
                    break
                rows = notes.research_note_rows(
                    user_id=self._notes_user_id, note_ids=note_ids
                )
                for note_id in note_ids:
                    row = rows.get(note_id)
                    if row is None:
                        continue
                    note = self._note_from_row(ref, row)
                    if not self._note_matches(note, page.query):
                        continue
                    if matches >= page.offset + page.limit:
                        return BoundedPageResult(
                            items=tuple(selected),
                            limit=page.limit,
                            offset=page.offset,
                            total=None,
                            has_more=True,
                        )
                    if matches >= page.offset:
                        selected.append(note)
                    matches += 1
        return BoundedPageResult(
            items=tuple(selected),
            limit=page.limit,
            offset=page.offset,
            total=matches,
            has_more=False,
        )

    async def get_note(
        self, ref: QualifiedWorkspaceRef, note_id: str
    ) -> ResearchQuickNote | None:
        self._require_local_ref(ref)
        notes = self._require_notes_scope("get_note")
        if not await self._is_workspace_note(ref, str(note_id)):
            return None
        return await self._load_local_note(notes, ref, str(note_id))

    async def save_note(
        self, ref: QualifiedWorkspaceRef, request: ResearchNoteSaveRequest
    ) -> ResearchQuickNote:
        self._require_local_ref(ref)
        notes = self._require_notes_scope("save_note")
        if not isinstance(request, ResearchNoteSaveRequest):
            raise TypeError("request must be ResearchNoteSaveRequest")
        async with self._note_write_lock:
            return await self._save_note_locked(notes, ref, request)

    async def _save_note_locked(
        self,
        notes: Any,
        ref: QualifiedWorkspaceRef,
        request: ResearchNoteSaveRequest,
    ) -> ResearchQuickNote:
        if request.note_id is not None:
            if not await self._is_workspace_note(ref, request.note_id):
                raise ValueError("Local note is not associated with this workspace")
            try:
                row = await notes.save_note(
                    scope="local_note",
                    note_id=request.note_id,
                    title=request.title,
                    content=request.content,
                    keywords=encode_note_keywords(request),
                    version=request.expected_version,
                    user_id=self._notes_user_id,
                )
            except ConflictError as exc:
                raise ResearchNoteConflictError(ref, request.note_id) from exc
            if not isinstance(row, Mapping):
                raise ValueError("Local Notes returned an invalid saved note")
            note = self._note_from_row(ref, row)
            if note.note_id != request.note_id:
                raise ValueError("Local Notes returned a mismatched canonical note id")
            return note

        receipt = await call_local(
            self._service.claim_quick_note_create,
            ref.workspace_id,
            local_user_id=self._notes_user_id,
            operation_token=request.operation_id,
        )
        if receipt.state == "blocked":
            raise ResearchNoteConflictError(ref, receipt.canonical_note_id)
        note_id = receipt.canonical_note_id
        row = await self._load_local_note_row(notes, note_id)
        if row is None:
            try:
                row = await notes.save_note(
                    scope="local_note",
                    note_id=None,
                    create_note_id=note_id,
                    title=request.title,
                    content=request.content,
                    keywords=encode_note_keywords(request),
                    internal_research_owner_proof=receipt.owner_proof,
                    version=None,
                    user_id=self._notes_user_id,
                )
            except ConflictError as exc:
                row = await self._load_local_note_row(notes, note_id)
                if row is None:
                    # The ID is taken by a note this operation saved and someone deleted.
                    await self._discard_settled_receipt(receipt)
                    raise ResearchNoteConflictError(ref, note_id) from exc
        if not isinstance(row, Mapping):
            raise ValueError("Local Notes returned an invalid saved note")
        note = self._note_from_row(ref, row)
        if note.note_id != note_id:
            raise ValueError("Local Notes returned a mismatched canonical note id")
        is_workspace_note = await self._is_workspace_note(ref, note_id)
        has_proof = await notes.has_internal_research_quick_note_owner_proof(
            scope="local_note",
            note_id=note_id,
            owner_proof=receipt.owner_proof,
            user_id=self._notes_user_id,
        )
        if receipt.state == "pending" and not has_proof:
            # An earlier run finished this create. A blocked receipt here would make
            # every later Quick Notes read of the workspace fail.
            await self._discard_settled_receipt(receipt)
            if not is_workspace_note or not self._note_matches_request(note, request):
                raise ResearchNoteConflictError(ref, note_id)
            return note
        if (
            receipt.state != "projection_committed" and not has_proof
        ) or not self._note_matches_request(note, request):
            await call_local(
                self._service.record_quick_note_failure,
                receipt.receipt_id,
                self._notes_user_id,
                expected_revision=receipt.revision,
                expected_lease_token=receipt.lease_token,
                reason_code=("proof_mismatch" if not has_proof else "owner_conflict"),
                permanent=True,
            )
            raise ResearchNoteConflictError(ref, note_id)
        if receipt.state == "pending":
            receipt = await call_local(
                self._service.mark_quick_note_owner_committed,
                receipt.receipt_id,
                self._notes_user_id,
                expected_revision=receipt.revision,
                expected_lease_token=receipt.lease_token,
            )
        if receipt.state == "owner_committed":
            receipt = await call_local(
                self._service.project_quick_note_create,
                receipt.receipt_id,
                self._notes_user_id,
                expected_revision=receipt.revision,
                expected_lease_token=receipt.lease_token,
                title=note.title,
            )
        if has_proof:
            await notes.remove_internal_research_quick_note_owner_proof(
                scope="local_note",
                note_id=note.note_id,
                owner_proof=receipt.owner_proof,
                user_id=self._notes_user_id,
            )
        cleaned = await self._load_local_note_row(notes, note.note_id)
        proof_remains = await notes.has_internal_research_quick_note_owner_proof(
            scope="local_note",
            note_id=note.note_id,
            owner_proof=receipt.owner_proof,
            user_id=self._notes_user_id,
        )
        if cleaned is None or proof_remains:
            raise CharactersRAGDBError("Local Notes proof cleanup did not settle")
        completed = await call_local(
            self._service.complete_quick_note_create,
            receipt.receipt_id,
            self._notes_user_id,
            expected_revision=receipt.revision,
            expected_lease_token=receipt.lease_token,
        )
        if not completed:
            if not await self._is_workspace_note(ref, note.note_id):
                raise ValueError("Local Quick Note association did not settle")
        return note

    async def _discard_settled_receipt(self, receipt: Any) -> None:
        await call_local(
            self._service.discard_quick_note_receipt,
            receipt.receipt_id,
            self._notes_user_id,
            expected_revision=receipt.revision,
            expected_lease_token=receipt.lease_token,
        )

    async def _reconcile_quick_note_receipts(
        self, notes: Any, *, workspace_id: str | None
    ) -> None:
        """Resume a bounded receipt page without reading content from registry state."""

        from tldw_chatbook.DB.base_db import operation_owned_connection

        def list_receipts_in_worker(*args, **kwargs):
            with operation_owned_connection(getattr(self._service, "db", None)):
                return self._service.list_quick_note_receipts(*args, **kwargs)

        first_conflict: ResearchNoteConflictError | None = None
        for operation_kind in ("delete", "create"):
            receipts, _ = await call_local(
                list_receipts_in_worker,
                self._notes_user_id,
                workspace_id=workspace_id,
                operation_kind=operation_kind,
                limit=100,
                offset=0,
            )
            for receipt in receipts:
                try:
                    receipt = await call_local(
                        self._service.claim_quick_note_recovery,
                        receipt.receipt_id,
                        self._notes_user_id,
                        expected_revision=receipt.revision,
                        expected_lease_token=receipt.lease_token,
                    )
                except WorkspaceRegistryServiceError:
                    continue
                receipt_ref = QualifiedWorkspaceRef(
                    WorkspaceDataSource.LOCAL, receipt.workspace_id
                )
                try:
                    row = await self._load_local_note_row(
                        notes, receipt.canonical_note_id
                    )
                    if receipt.operation_kind == "create":
                        await self._reconcile_quick_note_create(
                            receipt, receipt_ref, row
                        )
                    else:
                        await self._reconcile_quick_note_delete(
                            notes, receipt, receipt_ref, row
                        )
                except ResearchNoteConflictError as exc:
                    first_conflict = first_conflict or exc
                except CharactersRAGDBError:
                    await call_local(
                        self._service.record_quick_note_failure,
                        receipt.receipt_id,
                        self._notes_user_id,
                        expected_revision=receipt.revision,
                        expected_lease_token=receipt.lease_token,
                        reason_code="owner_unavailable",
                    )
                except WorkspaceRegistryServiceError:
                    try:
                        await call_local(
                            self._service.record_quick_note_failure,
                            receipt.receipt_id,
                            self._notes_user_id,
                            expected_revision=receipt.revision,
                            expected_lease_token=receipt.lease_token,
                            reason_code="registry_failure",
                        )
                    except WorkspaceRegistryServiceError:
                        # A concurrent reconciler may already have advanced it.
                        continue
        if first_conflict is None:
            receipts, _ = await call_local(
                list_receipts_in_worker,
                self._notes_user_id,
                workspace_id=workspace_id,
                include_blocked=True,
                limit=100,
                offset=0,
            )
            blocked = next(
                (
                    receipt
                    for receipt in receipts
                    if receipt.state == "blocked"
                    and receipt.blocked_reason_code
                    in {"proof_mismatch", "owner_conflict"}
                ),
                None,
            )
            if blocked is not None:
                first_conflict = ResearchNoteConflictError(
                    QualifiedWorkspaceRef(
                        WorkspaceDataSource.LOCAL, blocked.workspace_id
                    ),
                    blocked.canonical_note_id,
                )
        if first_conflict is not None:
            raise first_conflict

    async def _reconcile_quick_note_create(
        self,
        receipt: Any,
        ref: QualifiedWorkspaceRef,
        row: Mapping[str, Any] | None,
    ) -> None:
        notes = self._require_notes_scope("save_note")
        if row is None:
            discarded = await call_local(
                self._service.discard_abandoned_quick_note_receipt,
                receipt.receipt_id,
                self._notes_user_id,
                expected_revision=receipt.revision,
                expected_lease_token=receipt.lease_token,
            )
            if not discarded:
                await call_local(
                    self._service.record_quick_note_failure,
                    receipt.receipt_id,
                    self._notes_user_id,
                    expected_revision=receipt.revision,
                    expected_lease_token=receipt.lease_token,
                    reason_code="owner_missing",
                )
            return
        has_proof = await notes.has_internal_research_quick_note_owner_proof(
            scope="local_note",
            note_id=receipt.canonical_note_id,
            owner_proof=receipt.owner_proof,
            user_id=self._notes_user_id,
        )
        if str(row.get("id") or "") != receipt.canonical_note_id or (
            receipt.state != "projection_committed" and not has_proof
        ):
            await call_local(
                self._service.record_quick_note_failure,
                receipt.receipt_id,
                self._notes_user_id,
                expected_revision=receipt.revision,
                expected_lease_token=receipt.lease_token,
                reason_code="proof_mismatch",
                permanent=True,
            )
            raise ResearchNoteConflictError(ref, receipt.canonical_note_id)
        if receipt.state == "pending":
            receipt = await call_local(
                self._service.mark_quick_note_owner_committed,
                receipt.receipt_id,
                self._notes_user_id,
                expected_revision=receipt.revision,
                expected_lease_token=receipt.lease_token,
            )
        note = self._note_from_row(ref, row)
        if receipt.state == "owner_committed":
            receipt = await call_local(
                self._service.project_quick_note_create,
                receipt.receipt_id,
                self._notes_user_id,
                expected_revision=receipt.revision,
                expected_lease_token=receipt.lease_token,
                title=note.title,
            )
        if has_proof:
            await notes.remove_internal_research_quick_note_owner_proof(
                scope="local_note",
                note_id=note.note_id,
                owner_proof=receipt.owner_proof,
                user_id=self._notes_user_id,
            )
            cleaned = await self._load_local_note_row(notes, note.note_id)
            proof_remains = await notes.has_internal_research_quick_note_owner_proof(
                scope="local_note",
                note_id=note.note_id,
                owner_proof=receipt.owner_proof,
                user_id=self._notes_user_id,
            )
            if cleaned is None or proof_remains:
                raise CharactersRAGDBError("Local Notes proof cleanup did not settle")
        await call_local(
            self._service.complete_quick_note_create,
            receipt.receipt_id,
            self._notes_user_id,
            expected_revision=receipt.revision,
            expected_lease_token=receipt.lease_token,
        )

    async def _reconcile_quick_note_delete(
        self,
        notes: Any,
        receipt: Any,
        ref: QualifiedWorkspaceRef,
        row: Mapping[str, Any] | None,
    ) -> None:
        if row is not None:
            owner_version = int(row.get("version") or 0)
            if owner_version != receipt.expected_version:
                await call_local(
                    self._service.record_quick_note_failure,
                    receipt.receipt_id,
                    self._notes_user_id,
                    expected_revision=receipt.revision,
                    expected_lease_token=receipt.lease_token,
                    reason_code="owner_conflict",
                    permanent=True,
                )
                raise ResearchNoteConflictError(ref, receipt.canonical_note_id)

            try:
                deleted = await self._delete_canonical_note(
                    notes, receipt.canonical_note_id, receipt.expected_version
                )
            except ConflictError as exc:
                await call_local(
                    self._service.record_quick_note_failure,
                    receipt.receipt_id,
                    self._notes_user_id,
                    expected_revision=receipt.revision,
                    expected_lease_token=receipt.lease_token,
                    reason_code="owner_conflict",
                    permanent=True,
                )
                raise ResearchNoteConflictError(ref, receipt.canonical_note_id) from exc
            if type(deleted) is not bool:
                raise CharactersRAGDBError(
                    "Local Notes returned an invalid delete result"
                )
            row = await self._load_local_note_row(notes, receipt.canonical_note_id)
            if row is not None:
                raise CharactersRAGDBError("Local Notes delete did not settle")
        if receipt.state == "pending":
            receipt = await call_local(
                self._service.mark_quick_note_owner_committed,
                receipt.receipt_id,
                self._notes_user_id,
                expected_revision=receipt.revision,
                expected_lease_token=receipt.lease_token,
            )
        await call_local(
            self._service.complete_quick_note_delete,
            receipt.receipt_id,
            self._notes_user_id,
            expected_revision=receipt.revision,
            expected_lease_token=receipt.lease_token,
        )

    async def delete_note(
        self, ref: QualifiedWorkspaceRef, note_id: str, expected_version: int
    ) -> bool:
        self._require_local_ref(ref)
        notes = self._require_notes_scope("delete_note")
        if type(expected_version) is not int or expected_version < 1:
            raise ValueError("expected_version must be a positive integer")
        async with self._note_write_lock:
            safe_note_id = str(note_id)
            if not await self._is_workspace_note(ref, safe_note_id):
                raise ValueError("Local note is not associated with this workspace")
            receipt = await call_local(
                self._service.claim_quick_note_delete,
                ref.workspace_id,
                local_user_id=self._notes_user_id,
                canonical_note_id=safe_note_id,
                expected_version=expected_version,
            )
            try:
                deleted = await self._delete_canonical_note(
                    notes, safe_note_id, expected_version
                )
            except ConflictError as exc:
                remaining = await self._load_local_note(notes, ref, safe_note_id)
                if remaining is not None:
                    await call_local(
                        self._service.discard_quick_note_receipt,
                        receipt.receipt_id,
                        self._notes_user_id,
                        expected_revision=receipt.revision,
                        expected_lease_token=receipt.lease_token,
                    )
                    raise ResearchNoteConflictError(ref, safe_note_id) from exc
                deleted = True
            if type(deleted) is not bool:
                raise ValueError("Local Notes returned an invalid delete result")
            if not deleted:
                remaining = await self._load_local_note(notes, ref, safe_note_id)
                if remaining is not None:
                    return False
                deleted = True
            receipt = await call_local(
                self._service.mark_quick_note_owner_committed,
                receipt.receipt_id,
                self._notes_user_id,
                expected_revision=receipt.revision,
                expected_lease_token=receipt.lease_token,
            )
            await call_local(
                self._service.complete_quick_note_delete,
                receipt.receipt_id,
                self._notes_user_id,
                expected_revision=receipt.revision,
                expected_lease_token=receipt.lease_token,
            )
            return deleted

    async def list_sources(
        self,
        ref: QualifiedWorkspaceRef,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> ResearchSourcePage:
        self._require_local_ref(ref)
        require_capability(_LOCAL_CAPABILITIES, "list_sources")
        page_limit, page_offset = _page_bounds(limit, offset)
        media_scope = self._require_media_scope()
        memberships, total = await call_local(
            self._service.list_workspace_source_memberships,
            ref.workspace_id,
            limit=page_limit,
            offset=page_offset,
        )
        desired_scope = await call_local(
            self._service.get_workspace_scope, ref.workspace_id
        )
        if desired_scope is None:
            exact_desired_ids = await call_local(
                self._service.list_workspace_media_source_ids, ref.workspace_id
            )
        else:
            exact_desired_ids = tuple(
                item.source_id
                for item in desired_scope.items
                if item.source_type == "media"
            )
        desired_ids = set(exact_desired_ids)
        details = (
            await media_scope.local_research_source_metadata(
                media_ids=tuple(item.item_id for item in memberships)
            )
            if memberships
            else {}
        )
        rows = tuple(
            self._source_summary(
                ref,
                membership,
                details.get(membership.item_id, {"status": "missing"}),
                selected=(membership.item_id in desired_ids),
                position=page_offset + index,
            )
            for index, membership in enumerate(memberships)
        )
        return ResearchSourcePage(
            items=rows,
            limit=page_limit,
            offset=page_offset,
            total=total,
            has_more=page_offset + len(rows) < total,
            desired_source_ids=exact_desired_ids,
        )

    async def search_catalog(
        self,
        ref: QualifiedWorkspaceRef,
        *,
        query: str = "",
        source_types: tuple[str, ...] = (),
        sort_by: str = "updated_desc",
        limit: int = 25,
        offset: int = 0,
    ) -> BoundedPageResult[ResearchCatalogItem]:
        self._require_local_ref(ref)
        require_capability(_LOCAL_CAPABILITIES, "search_catalog")
        page_limit, page_offset = _page_bounds(limit, offset)
        normalized_query = _bounded_query(query)
        allowed_sorts = {
            "relevance",
            "title_asc",
            "title_desc",
            "updated_asc",
            "updated_desc",
        }
        if sort_by not in allowed_sorts:
            raise ValueError("sort_by is unsupported")
        owner_sort = {
            "updated_asc": "last_modified_asc",
            "updated_desc": "last_modified_desc",
        }.get(sort_by, sort_by)
        if len(source_types) > 25 or any(
            not isinstance(value, str) or not value.strip() or len(value) > 128
            for value in source_types
        ):
            raise ValueError("source_types is invalid")
        result = await self._require_media_scope().search_media(
            mode=MediaReadingBackend.LOCAL,
            query=normalized_query or None,
            limit=page_limit,
            offset=page_offset,
            media_types=[value.strip() for value in source_types],
            sort_by=owner_sort,
        )
        raw_items = result.get("items") if isinstance(result, Mapping) else None
        if not isinstance(raw_items, list) or len(raw_items) > page_limit:
            raise ValueError("Local catalog returned an invalid bounded page")
        items = tuple(self._catalog_item(ref, item) for item in raw_items)
        total = result.get("total")
        if type(total) is not int or total < len(items):
            raise ValueError("Local catalog returned an invalid total")
        return BoundedPageResult(
            items=items,
            limit=page_limit,
            offset=page_offset,
            total=total,
            has_more=page_offset + len(items) < total,
        )

    async def attach_existing(
        self,
        ref: QualifiedWorkspaceRef,
        *,
        catalog_item_id: str,
        desired_selected: bool = True,
        idempotency_key: str,
    ) -> ResearchSourceOperation:
        self._require_local_ref(ref)
        require_capability(_LOCAL_CAPABILITIES, "attach_existing")
        if type(desired_selected) is not bool:
            raise ValueError("desired_selected must be bool")
        canonical_id = self._canonical_media_id(catalog_item_id)
        await self._require_media_scope().get_media_detail(
            mode=MediaReadingBackend.LOCAL, media_id=canonical_id
        )
        if self._operation_store is None or self._association_scheduler is None:
            raise CapabilityUnavailableError(
                ResearchCapability(
                    available=False,
                    reason_code="source_operation_unavailable",
                    user_message="Durable source attachment is unavailable.",
                    owner="local",
                    recovery_action="Restart and retry.",
                )
            )
        now = self._now_factory()
        operation = ResearchSourceOperation(
            operation_id=self._operation_id_factory(),
            idempotency_key=idempotency_key,
            data_source=WorkspaceDataSource.LOCAL,
            workspace_id=ref.workspace_id,
            canonical_item_type=CanonicalItemType.LOCAL_LIBRARY,
            desired_selected=desired_selected,
            created_at=now,
            updated_at=now,
        )
        try:
            operation = await call_local(self._operation_store.create, operation)
        except SourceOperationConflictError:
            existing = await call_local(
                self._operation_store.get_by_idempotency_key, idempotency_key
            )
            if not self._matching_attach_intent(
                existing,
                ref=ref,
                canonical_id=canonical_id,
                desired_selected=desired_selected,
            ):
                raise
            operation = existing
        if operation.catalog_status is SourceOperationStatus.PENDING:
            operation = await call_local(
                self._operation_store.advance_stage,
                operation.operation_id,
                stage=SourceOperationStage.CATALOG,
                status=SourceOperationStatus.SUCCEEDED,
                expected_revision=operation.revision,
                canonical_item_id=canonical_id,
            )
        settled = await self._association_scheduler.resume(operation.operation_id)
        if settled is None:
            raise RuntimeError("Durable source attachment did not settle")
        return settled

    async def remove_source(
        self,
        ref: QualifiedWorkspaceRef,
        source_id: str,
        *,
        expected_version: int | None = None,
    ) -> bool:
        self._require_local_ref(ref)
        if expected_version is not None:
            raise CapabilityUnavailableError(
                ResearchCapability(
                    available=False,
                    reason_code="version_precondition_unavailable",
                    user_message=(
                        "Version-checked source removal is unavailable for Local workspaces."
                    ),
                    owner="local",
                    recovery_action="Refresh sources, then remove without a version check.",
                )
            )
        require_capability(_LOCAL_CAPABILITIES, "remove_source")
        membership = await self._membership_for_source(ref, source_id)
        return await call_local(
            self._service.unlink_membership,
            ref.workspace_id,
            item_type="media",
            item_id=membership.item_id,
            role="source",
        )

    async def update_source(
        self,
        ref: QualifiedWorkspaceRef,
        source_id: str,
        *,
        title: str | None = None,
        expected_version: int | None = None,
    ) -> ResearchSourceSummary:
        self._require_local_ref(ref)
        raise CapabilityUnavailableError(
            ResearchCapability(
                available=False,
                reason_code="canonical_owner_required",
                user_message="Edit this source from the Library.",
                owner="local_library",
                recovery_action="Open the Library item.",
            )
        )

    async def preview_source(
        self,
        ref: QualifiedWorkspaceRef,
        source_id: str,
        *,
        max_chars: int = 3000,
        snippet_limit: int = 3,
    ) -> ResearchSourcePreview:
        self._require_local_ref(ref)
        if type(max_chars) is not int or not 1 <= max_chars <= 12_000:
            raise ValueError("max_chars must be between 1 and 12000")
        if type(snippet_limit) is not int or not 0 <= snippet_limit <= 10:
            raise ValueError("snippet_limit must be between 0 and 10")
        membership = await self._membership_for_source(ref, source_id)
        detail = await self._require_media_scope().get_media_detail(
            mode=MediaReadingBackend.LOCAL,
            media_id=membership.item_id,
        )
        text = str(detail.get("content") or detail.get("transcription") or "")[
            :max_chars
        ]
        return ResearchSourcePreview(
            ref=ref,
            source_id=source_id,
            catalog_item_id=membership.item_id,
            preview_mode="available" if text else "empty",
            text=text,
            snippets=(text,) if text and snippet_limit else (),
            title=str(detail.get("title") or ""),
        )

    async def get_readiness(
        self,
        ref: QualifiedWorkspaceRef,
        *,
        source_ids: tuple[str, ...] = (),
    ) -> tuple[SourceReadiness, ...]:
        self._require_local_ref(ref)
        require_capability(_LOCAL_CAPABILITIES, "get_readiness")
        if not isinstance(source_ids, tuple) or len(source_ids) > 100:
            raise ValueError("source_ids must be a bounded tuple")
        normalized_ids = tuple(self._membership_id(item) for item in source_ids)
        if len(set(normalized_ids)) != len(normalized_ids):
            raise ValueError("source_ids must be unique")
        if normalized_ids:
            by_id = await call_local(
                self._service.get_workspace_source_memberships, ref.workspace_id, normalized_ids
            )
            if len(by_id) != len(normalized_ids):
                raise ValueError("source_ids contains an unattached source")
            memberships = tuple(by_id[source_id] for source_id in normalized_ids)
        else:
            memberships, _ = await call_local(
                self._service.list_workspace_source_memberships, ref.workspace_id, limit=100, offset=0
            )
        details = (
            await self._require_media_scope().local_research_source_metadata(
                media_ids=tuple(item.item_id for item in memberships)
            )
            if memberships
            else {}
        )
        return tuple(
            normalize_local_readiness(
                ref=ref, source_id=item.membership_id, catalog_item_id=item.item_id,
                detail=details.get(item.item_id, {"status": "missing"}),
            )
            for item in memberships
        )

    async def set_selected_scope(
        self,
        ref: QualifiedWorkspaceRef,
        source_ids: tuple[str, ...],
    ) -> SourceSelectionResult:
        self._require_local_ref(ref)
        if (
            not isinstance(source_ids, tuple)
            or len(source_ids) > MAX_RESEARCH_SELECTION_IDS
        ):
            raise ValueError("source_ids must be a unique bounded list")
        desired = tuple(self._canonical_media_id(item) for item in source_ids)
        if len(desired) != len(set(desired)):
            raise ValueError("source_ids must be a unique bounded list")
        await call_local(
            self._service.set_workspace_scope,
            ref.workspace_id,
            RagScope(
                items=tuple(ScopeItem("media", item_id) for item_id in desired),
                updated_at=self._now_factory(),
                empty_is_scoped=True,
            ),
            require_attached_media=True,
        )
        return SourceSelectionResult(ref=ref, desired_source_ids=desired)

    async def reorder_sources(
        self,
        ref: QualifiedWorkspaceRef,
        ordered_source_ids: tuple[str, ...],
    ) -> tuple[ResearchSourceSummary, ...]:
        self._require_local_ref(ref)
        require_capability(_LOCAL_CAPABILITIES, "reorder_sources")
        self._require_media_scope()
        await call_local(
            self._service.reorder_workspace_sources, ref.workspace_id, ordered_source_ids
        )
        return (await self.list_sources(ref)).items

    def _require_media_scope(self) -> Any:
        if self._media_scope is None:
            raise CapabilityUnavailableError(
                ResearchCapability(
                    available=False,
                    reason_code="local_media_unavailable",
                    user_message="The Local Library is unavailable.",
                    owner="local_library",
                    recovery_action="Restart after Local Library storage is available.",
                )
            )
        return self._media_scope

    def _require_notes_scope(self, capability_name: str) -> Any:
        capabilities = {
            name: (
                _LOCAL_AVAILABLE
                if self._notes_scope is not None and self._notes_user_id
                else ResearchCapability(
                    False,
                    "local_notes_unavailable",
                    "Local Quick Notes are unavailable.",
                    "local_notes",
                    recovery_action=("Restart after Local Notes storage is available."),
                )
            )
            for name in _LOCAL_NOTE_CAPABILITIES
        }
        require_capability(capabilities, capability_name)
        return self._notes_scope

    async def _load_local_note(
        self, notes: Any, ref: QualifiedWorkspaceRef, note_id: str
    ) -> ResearchQuickNote | None:
        row = await self._load_local_note_row(notes, note_id)
        return None if row is None else self._note_from_row(ref, row)

    async def _delete_canonical_note(
        self, notes: Any, note_id: str, version: int
    ) -> bool:
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        def delete_in_worker() -> bool:
            # The local scope's async dispatch performs a synchronous SQLite write.
            return asyncio.run(  # policy-exception: worker-thread loop
                notes.delete_note(
                    scope="local_note",
                    note_id=note_id,
                    version=version,
                    user_id=self._notes_user_id,
                )
            )

        return await call_local(run_finite_local_worker, delete_in_worker)

    async def _load_local_note_row(
        self, notes: Any, note_id: str
    ) -> Mapping[str, Any] | None:
        """Load one canonical owner row including internal keywords."""

        row = await notes.get_note_detail(
            scope="local_note", note_id=note_id, user_id=self._notes_user_id
        )
        if row is None:
            return None
        if not isinstance(row, Mapping):
            raise ValueError("Local Notes returned an invalid note")
        keywords = row.get("keywords")
        get_keywords = getattr(notes, "get_note_keywords", None)
        if not isinstance(keywords, (list, tuple)) and callable(get_keywords):
            keywords = await get_keywords(
                scope="local_note",
                note_id=note_id,
                user_id=self._notes_user_id,
                include_internal=True,
            )
            row = {**row, "keywords": keywords}
        return row

    async def _is_workspace_note(
        self, ref: QualifiedWorkspaceRef, note_id: str
    ) -> bool:
        memberships = await call_local(
            self._service.get_item_memberships, "note", note_id
        )
        return any(
            item.workspace_id == ref.workspace_id and item.role == "note"
            for item in memberships
        )

    @staticmethod
    def _note_from_row(
        ref: QualifiedWorkspaceRef, row: Mapping[str, Any]
    ) -> ResearchQuickNote:
        tags, message_ids, source_ids = split_note_keywords(row.get("keywords"))
        return ResearchQuickNote(
            ref=ref,
            note_id=str(row.get("id") or ""),
            title=str(row.get("title") or ""),
            content=str(row.get("content") or ""),
            tags=tags,
            version=int(row.get("version") or 0),
            updated_at=str(row.get("last_modified") or row.get("updated_at") or ""),
            message_ids=message_ids,
            source_ids=source_ids,
        )

    @staticmethod
    def _note_matches(note: ResearchQuickNote, query: str) -> bool:
        needle = query.casefold()
        haystack = " ".join((note.title, note.content, *note.tags)).casefold()
        return needle in haystack

    @staticmethod
    def _note_matches_request(
        note: ResearchQuickNote, request: ResearchNoteSaveRequest
    ) -> bool:
        """Require exact canonical owner content before association promotion."""

        return (
            note.title == request.title
            and note.content == request.content
            and note.tags == request.tags
            and note.message_ids == request.message_ids
            and note.source_ids == request.source_ids
        )

    @staticmethod
    def _matching_attach_intent(
        operation: ResearchSourceOperation | None,
        *,
        ref: QualifiedWorkspaceRef,
        canonical_id: str,
        desired_selected: bool,
    ) -> bool:
        return bool(
            operation is not None
            and operation.data_source is WorkspaceDataSource.LOCAL
            and operation.workspace_id == ref.workspace_id
            and operation.desired_selected is desired_selected
            and operation.catalog_status is SourceOperationStatus.SUCCEEDED
            and operation.canonical_item_id == canonical_id
        )

    async def _membership_for_source(self, ref, source_id):
        membership = await call_local(
            self._service.get_workspace_source_membership,
            ref.workspace_id,
            self._membership_id(source_id),
        )
        if membership is not None:
            return membership
        raise ValueError("Workspace source does not exist")

    @staticmethod
    def _membership_id(value: object) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("source_ids must contain nonblank membership IDs")
        normalized = value.strip()
        if len(normalized) > 1024 or len(normalized.encode("utf-8")) > 4096:
            raise ValueError("source_ids contain an oversized membership ID")
        return normalized

    @staticmethod
    def _canonical_media_id(value: object) -> str:
        if isinstance(value, bool):
            raise ValueError("source_ids must contain positive canonical Media ids")
        normalized = str(value).strip()
        if not normalized.isdigit() or int(normalized) < 1:
            raise ValueError("source_ids must contain positive canonical Media ids")
        return str(int(normalized))

    @staticmethod
    def _catalog_item(
        ref: QualifiedWorkspaceRef, row: Mapping[str, Any]
    ) -> ResearchCatalogItem:
        catalog_id = row.get("backing_media_id", row.get("source_id"))
        version = row.get("version")
        return ResearchCatalogItem(
            ref=ref,
            catalog_item_id=str(catalog_id),
            title=str(row.get("title") or "Untitled"),
            source_type=str(row.get("media_type") or row.get("type") or "media"),
            catalog_item_version=version if type(version) is int else None,
            updated_at=str(row.get("updated_at") or ""),
        )

    async def bibliography_metadata(self, source: ResearchSourceSummary) -> Mapping[str, object]:
        self._require_local_ref(source.ref)
        detail = await self._require_media_scope().get_media_detail(mode=MediaReadingBackend.LOCAL, media_id=source.catalog_item_id)
        if str(detail.get("backing_media_id")) != source.catalog_item_id:
            raise ValueError("The Local Media owner returned a different bibliography source")
        return {key: detail[key] for key in ("author", "published_at", "year", "url") if key in detail}

    @staticmethod
    def _source_summary(ref, membership, detail, *, selected, position):
        version = detail.get("version")
        readiness = normalize_local_readiness(
            ref=ref,
            source_id=membership.membership_id,
            catalog_item_id=membership.item_id,
            detail=detail,
        )
        return ResearchSourceSummary(
            ref=ref,
            source_id=membership.membership_id,
            catalog_item_id=membership.item_id,
            title=str(detail.get("title") or membership.title or "Untitled"),
            source_type=str(detail.get("media_type") or detail.get("type") or "media"),
            ready=readiness.fts_ready,
            version=None,
            catalog_item_version=version if type(version) is int else None,
            selected=selected,
            position=position,
            updated_at=str(
                detail.get("updated_at") or detail.get("last_modified") or ""
            ),
        )

    async def _next_workspace_id(self) -> str:
        if self._id_factory is not None:
            return self._id_factory()
        workspace_id, _ = await call_local(
            next_local_workspace_identity, self._service
        )
        return workspace_id

    @staticmethod
    def _require_local_ref(ref: QualifiedWorkspaceRef) -> None:
        if ref.data_source is not WorkspaceDataSource.LOCAL:
            raise ValueError("Local adapter requires a Local workspace ref")

    @staticmethod
    def _summary(record: WorkspaceRecord) -> ResearchWorkspaceSummary:
        return ResearchWorkspaceSummary(
            ref=QualifiedWorkspaceRef(WorkspaceDataSource.LOCAL, record.workspace_id),
            name=record.name,
            description=record.description,
            archived=record.archived,
            updated_at=record.updated_at,
        )

    def _matching_summary(
        self, expected_ref: QualifiedWorkspaceRef, record: WorkspaceRecord
    ) -> ResearchWorkspaceSummary:
        summary = self._summary(record)
        if summary.ref != expected_ref:
            raise ValueError("Adapter returned a mismatched workspace ref")
        return summary
