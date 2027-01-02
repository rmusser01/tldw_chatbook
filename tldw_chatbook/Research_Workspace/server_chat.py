"""Server-owned Research Chat, including resumable canonical message append."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from tldw_chatbook.Chat.chat_conversation_scope_service import (
    ChatConversationScopeService,
)
from tldw_chatbook.Chat.server_chat_conversation_service import (
    ServerChatConversationService,
)
from tldw_chatbook.tldw_api.chat_completion_schemas import (
    ResearchChatCompletionRequest,
    ResearchChatRagCitation,
    ResearchChatRagContext,
    ResearchChatRagDocument,
    ResearchChatRagSearch,
    ResearchChatRagSettings,
    ResearchChatRagSource,
)
from tldw_chatbook.tldw_api.exceptions import (
    APIConnectionError,
    APIRequestError,
    APIResponseError,
    AuthenticationError,
)

from .chat_models import (
    MAX_CHAT_APPEND_RECEIPTS,
    RESEARCH_CHAT_TOPIC,
    ResearchChatAppendReceipt,
    ResearchChatMode,
    ResearchChatSession,
    ResearchChatSessionRequest,
    ResearchChatStaleError,
    ResearchChatTurnOutcome,
    ResearchChatTurnRequest,
    ResearchCitationRef,
    ResearchSourceVersionRef,
    validate_chat_draft,
    validate_chat_id,
)
from .chat_service import (
    TRUNCATED_NOTICE,
    ResearchChatStopped,
    collect_answer,
    unless_stopped,
)
from .contracts import (
    BoundedPageResult,
    ProcessingRoute,
    QualifiedWorkspaceRef,
    RetrievalMode,
    WorkspaceDataSource,
)
from .layout_state import ResearchPanePreferences
from .overlay_store import OverlayConflictError, ResearchPresentationOverlayStore

if TYPE_CHECKING:
    from .studio_models import ResearchStudioRequest

_EXCERPT_CHARS = 12_000
_HISTORY_CHARS = 64_000
#: ``ResearchChatRagSearch.query`` accepts no more than this.
MAX_SERVER_QUERY_CHARS = 20_000
_STAGES = {"pending": 0, "user_committed": 1, "assistant_committed": 2, "complete": 3}
ReadSources = Callable[
    [QualifiedWorkspaceRef], Awaitable[tuple[ResearchSourceVersionRef, ...]]
]


@dataclass(frozen=True, slots=True)
class _PendingAnswer:
    request: ResearchChatTurnRequest
    outcome: ResearchChatTurnOutcome
    text: str = field(repr=False)
    parent_id: str | None
    context: ResearchChatRagContext = field(repr=False)


class ServerResearchChat:
    def __init__(
        self,
        client_for: Callable[[QualifiedWorkspaceRef], Any],
        overlay: ResearchPresentationOverlayStore,
        *,
        policy_enforcer=None,
    ) -> None:
        self.client_for = client_for
        self.overlay = overlay
        self.policy_enforcer = policy_enforcer
        self._pending: dict[tuple[QualifiedWorkspaceRef, str], _PendingAnswer] = {}

    def _connection(self, ref: QualifiedWorkspaceRef):
        if ref.data_source is not WorkspaceDataSource.SERVER:
            raise ValueError("Server Research Chat requires a Server workspace")
        client = self.client_for(ref)
        service = ServerChatConversationService(
            client, policy_enforcer=self.policy_enforcer
        )
        return client, service

    @staticmethod
    def _session(
        ref: QualifiedWorkspaceRef, row: Mapping[str, Any]
    ) -> ResearchChatSession:
        if (
            row.get("scope_type") != "workspace"
            or row.get("workspace_id") != ref.workspace_id
            or row.get("topic_label") != RESEARCH_CHAT_TOPIC
        ):
            raise ValueError(
                "Server conversation does not belong to this Research workspace"
            )
        return ResearchChatSession(
            ref,
            validate_chat_id(row.get("id"), "conversation ID"),
            str(row.get("title") or "Research Chat"),
        )

    async def list_sessions(
        self, ref: QualifiedWorkspaceRef, *, limit: int = 20, offset: int = 0
    ):
        _, service = self._connection(ref)
        page = await service.list_conversations(
            scope_type="workspace",
            workspace_id=ref.workspace_id,
            topic_label=RESEARCH_CHAT_TOPIC,
            limit=limit,
            offset=offset,
        )
        pagination = page["pagination"]
        return BoundedPageResult(
            tuple(self._session(ref, row) for row in page["items"]),
            limit,
            offset,
            pagination["total"],
            pagination["has_more"],
        )

    async def create_session(
        self, ref: QualifiedWorkspaceRef, request: ResearchChatSessionRequest
    ) -> ResearchChatSession:
        _, service = self._connection(ref)
        scope = ChatConversationScopeService(local_service=None, server_service=service)
        row = await scope.create_conversation(
            mode="server",
            scope_type="workspace",
            workspace_id=ref.workspace_id,
            workspace_assistant_selection="none",
            topic_label=RESEARCH_CHAT_TOPIC,
            title=request.title,
            idempotency_key=_key(request.operation_id, "session"),
        )
        return self._session(ref, row)

    async def _read_messages(self, service, ref, conversation_id, limit, skip=0):
        row = await service.get_conversation(
            conversation_id, scope_type="workspace", workspace_id=ref.workspace_id
        )
        session = self._session(ref, row)
        if session.conversation_id != conversation_id:
            raise ValueError("Server returned a different conversation")
        count = row.get("message_count")
        if skip:
            count = count - skip if type(count) is int else 0
            if count <= 0:
                return ()
            limit = min(limit, count)
        offset = max(0, count - limit) if type(count) is int else 0
        rows = await service.get_messages_with_context(
            conversation_id,
            scope_type="workspace",
            workspace_id=ref.workspace_id,
            limit=limit,
            offset=offset,
            include_rag_context=True,
        )
        if not isinstance(rows, list) or any(
            row.get("conversation_id") != conversation_id for row in rows
        ):
            raise ValueError("Server returned messages from a different conversation")
        return tuple(rows)

    async def load_messages(
        self,
        ref: QualifiedWorkspaceRef,
        conversation_id: str,
        *,
        limit: int = 100,
        skip: int = 0,
    ):
        """Read the latest messages in order, leaving out the newest ``skip``."""
        _, service = self._connection(ref)
        return await self._read_messages(service, ref, conversation_id, limit, skip)

    async def _check_selected_message(self, ref, conversation_id, selected):
        client, service = self._connection(ref)
        scope = {"scope_type": "workspace", "workspace_id": ref.workspace_id}
        conversation = await service.get_conversation(conversation_id, **scope)
        if self._session(ref, conversation).conversation_id != conversation_id:
            raise ValueError("Server returned a different conversation")
        message_id = validate_chat_id(selected.get("id"), "message ID")
        version = selected.get("version")
        if type(version) is not int or version < 1:
            raise ValueError(
                "The selected message has no server version. Reload the conversation"
            )
        row = await client.get_character_message(message_id, **scope)
        if (
            row.id != message_id
            or row.conversation_id != conversation_id
            or row.version != version
        ):
            raise ValueError(
                "The selected message changed. Reload the conversation and try again"
            )
        if self.client_for(ref) is not client:
            raise ValueError("The selected server changed. Reopen the workspace")
        return service, row, {**scope, "expected_version": version}

    async def edit(self, ref, conversation_id, selected, body):
        if not validate_chat_draft(body).strip():
            raise ValueError("Write a message before saving")
        service, row, scope = await self._check_selected_message(
            ref, conversation_id, selected
        )
        if row.sender != "user":
            raise ValueError("Only questions are editable on the selected server")
        await service.edit_message(row.id, body, **scope)

    async def delete(self, ref, conversation_id, selected):
        service, row, scope = await self._check_selected_message(
            ref, conversation_id, selected
        )
        await service.delete_message(row.id, **scope)

    def resolve_route(
        self, ref: QualifiedWorkspaceRef, provider: str, model: str
    ) -> ProcessingRoute:
        client, _ = self._connection(ref)
        return self._route(client, provider, model)

    async def stream_studio(self, request: ResearchStudioRequest, messages):
        self._require_launch()
        ref, options, route = request.workspace, request.generation, request.processing_route
        client, _ = self._connection(ref)
        if self._route(client, route.provider, route.model) != route:
            raise ValueError("The selected Server route changed. Review it before generating")
        payload = ResearchChatCompletionRequest(
            messages=tuple(messages), model=route.model, api_provider=route.provider or None,
            stream=True, save_to_db=False, max_tokens=options.max_tokens,
            temperature=options.temperature, top_p=options.top_p,
        )
        async for chunk in client.stream_chat_completion(payload, workspace_id=ref.workspace_id):
            if self.client_for(ref) is not client:
                raise ValueError("The selected server changed. Reopen the workspace")
            yield chunk

    async def focused_studio_evidence(self, request: ResearchStudioRequest):
        from .studio_generation import StudioEvidence

        self._require_launch()
        ref, options = request.workspace, request.generation.retrieval
        client, _ = self._connection(ref)
        sources = {source.catalog_item_id: source for source in request.retrieval_sources}
        result = await client.search_research_chat(ResearchChatRagSearch(
            query=request.generation.focus, workspace_id=ref.workspace_id,
            include_media_ids=tuple(int(media_id) for media_id in sources),
            search_mode=_server_mode(request.effective_retrieval), top_k=options.top_k,
            min_score=options.threshold or 0, enable_reranking=options.rerank,
        ))
        if self.client_for(ref) is not client:
            raise ValueError("The selected server changed. Reopen the workspace")
        return tuple(StudioEvidence(sources[row.id], row.title, row.excerpt) for row in _read_documents(result, sources, options.top_k))

    @staticmethod
    def _route(client, provider, model):
        return ProcessingRoute(
            WorkspaceDataSource.SERVER,
            "server-chat",
            provider=provider,
            model=model or "auto",
            remote=True,
            endpoint_class="server",
            endpoint_fingerprint=sha256(client.base_url.encode()).hexdigest(),
        )

    async def answer(
        self,
        request: ResearchChatTurnRequest,
        on_chunk: Callable[[str], None],
        cancel: asyncio.Event,
        read_sources: ReadSources,
    ) -> ResearchChatTurnOutcome:
        ref = request.workspace
        client, service = self._connection(ref)
        route = request.processing_route
        pending_key = (ref, request.turn_id)
        if self._route(client, route.provider, route.model) != route:
            # An answer waiting to be saved still needs its original turn.
            changed = (
                ValueError if pending_key in self._pending else ResearchChatStaleError
            )
            raise changed("Server processing route changed. Review it before sending")
        overlay = await asyncio.to_thread(self.overlay.load, ref)
        if request.retry_user_message_id and not (
            overlay
            and any(
                row.conversation_id == request.conversation_id
                # A pending receipt lost its save reply, so it has no message ID.
                and (row.stage, row.user_message_id)
                in {("user_committed", request.retry_user_message_id), ("pending", "")}
                for row in overlay.chat_append_receipts
            )
        ):
            raise ValueError("No interrupted Server answer matches this saved question")
        receipt = (
            next(
                (
                    row
                    for row in overlay.chat_append_receipts
                    if row.turn_id == request.turn_id
                ),
                None,
            )
            if overlay
            else None
        )
        pending = self._pending.get(pending_key)
        if receipt is not None and pending is None:
            raise ValueError(
                "This answer was interrupted. Review the saved conversation to resume"
            )
        if pending is not None and pending.request != request:
            raise ValueError(
                "Retry must use the same conversation, draft, and source snapshot"
            )
        if pending is None:
            if len(self._pending) >= MAX_CHAT_APPEND_RECEIPTS:
                raise ValueError("Finish saving an interrupted answer first")
            pending = await self._generate(
                request, client, service, on_chunk, cancel, read_sources
            )
            if isinstance(pending, ResearchChatTurnOutcome):
                return pending
            self._pending[pending_key] = pending
        outcome = await self._append(pending, service, receipt)
        del self._pending[pending_key]
        return outcome

    def _require_launch(self) -> None:
        if self.policy_enforcer is not None:
            self.policy_enforcer.require_allowed(action_id="chat.launch.server")

    async def _generate(self, request, client, service, on_chunk, cancel, read_sources):
        ref = request.workspace
        self._require_launch()
        history = await self._read_messages(
            service,
            ref,
            request.conversation_id,
            max(1, request.retrieval.history_limit),
        )
        if request.retry_user_message_id:
            if (
                not history
                or history[-1]["id"] != request.retry_user_message_id
                or history[-1].get("content") != request.user_text
            ):
                raise ValueError(
                    "The interrupted question is no longer the conversation's latest message"
                )
            history = history[:-1]
        documents = ()
        sources = {
            source.catalog_item_id: source for source in request.retrieval_sources
        }
        mode = _server_mode(request.effective_retrieval)
        if sources:
            if len(request.user_text) > MAX_SERVER_QUERY_CHARS:
                raise ValueError(
                    f"The Server searches sources with at most {MAX_SERVER_QUERY_CHARS:,} "
                    f"characters, and this question has {len(request.user_text):,}. "
                    "Shorten it, or turn Sources off."
                )
            await _check_sources(ref, sources, read_sources)
            try:
                result = await unless_stopped(
                    client.search_research_chat(
                        ResearchChatRagSearch(
                            query=request.user_text,
                            workspace_id=ref.workspace_id,
                            include_media_ids=tuple(int(item) for item in sources),
                            search_mode=mode,
                            top_k=request.retrieval.top_k,
                            min_score=request.retrieval.threshold or 0,
                            enable_reranking=request.retrieval.rerank,
                        )
                    ),
                    cancel,
                )
            except ResearchChatStopped:
                return ResearchChatTurnOutcome.from_request(
                    request, status="cancelled", retrieved=False
                )
            documents = _read_documents(result, sources, request.retrieval.top_k)
            await _check_sources(ref, sources, read_sources)
        retrieved = bool(documents)
        if cancel.is_set():
            return ResearchChatTurnOutcome.from_request(
                request, status="cancelled", retrieved=retrieved
            )
        if request.mode is ResearchChatMode.RAG and not retrieved:
            raise ValueError(
                "No matching evidence was found in the selected Server sources"
            )

        # Check the active identity immediately before emitting the prompt. The
        # request uses the client captured before retrieval and never retargets.
        if self.client_for(ref) is not client:
            raise ValueError("Server identity changed before sending")
        citations = (
            tuple(
                ResearchChatRagCitation(
                    id=f"server-{request.turn_id[:32]}-{i}",
                    media_id=document.id,
                    marker=f"[S{i}]",
                    title=document.title,
                )
                for i, document in enumerate(documents, 1)
            )
            if request.retrieval.citations
            else ()
        )
        messages = _history_rows(history, request.retrieval.history_limit)
        if documents:
            evidence = "\n\n".join(
                f"[S{i}] {item.title}\n{item.excerpt}"
                for i, item in enumerate(documents, 1)
            )
            messages.insert(
                0,
                {
                    "role": "system",
                    "content": "Use this quoted evidence."
                    + (" Cite the supplied [S#] markers." if citations else "")
                    + "\n\n"
                    + evidence,
                },
            )
        messages.append(
            {"role": "user", "content": _literal_question(request.user_text)}
        )
        route = request.processing_route
        completion = ResearchChatCompletionRequest(
            conversation_id=request.conversation_id,
            messages=messages,
            model=route.model,
            api_provider=route.provider or None,
            stream=True,
            save_to_db=False,
        )
        answer = await collect_answer(
            client.stream_chat_completion(completion, workspace_id=ref.workspace_id),
            on_chunk,
            cancel,
            _stream_failure,
        )
        references = tuple(
            ResearchCitationRef(
                item.id, sources[item.media_id], item.marker, item.title
            )
            for item in citations
            if item.marker in answer.text
        )
        outcome = replace(
            ResearchChatTurnOutcome.from_request(
                request, status=answer.status, retrieved=retrieved, citations=references
            ),
            notice=answer.failure or (TRUNCATED_NOTICE if answer.truncated else ""),
            truncated=answer.truncated,
        )
        if not answer.text.strip():
            return outcome

        context = ResearchChatRagContext(
            search_query=request.user_text,
            search_mode=mode or "general",
            generated_answer=answer.text,
            retrieved_documents=documents,
            citations=tuple(item for item in citations if item.marker in answer.text),
            settings_snapshot=ResearchChatRagSettings(
                requested_mode=request.mode.value,
                requested_retrieval=_server_mode(request.retrieval.mode),
                effective_retrieval=mode,
                retrieved=retrieved,
                generation_state=answer.status,
                provider=route.provider,
                model=route.model,
                top_k=request.retrieval.top_k,
                threshold=request.retrieval.threshold,
                rerank=request.retrieval.rerank,
                processing_route_fingerprint=outcome.processing_route_fingerprint,
                sources=tuple(
                    ResearchChatRagSource(
                        source_id=item.source_id,
                        catalog_item_id=item.catalog_item_id,
                        association_version=item.association_version,
                        catalog_item_version=item.catalog_item_version,
                    )
                    for item in request.source_snapshot
                ),
            ),
        )
        return _PendingAnswer(
            request,
            outcome,
            answer.text,
            history[-1]["id"] if history else None,
            context,
        )

    async def _saved_message(self, service, request, role, content, parent_id):
        """Find a turn message whose save reply was lost.

        The server ignores the idempotency key for workspace conversations, so a
        resumed append must look before it posts again.
        """
        rows = await self._read_messages(
            service, request.workspace, request.conversation_id, 10
        )
        return next(
            (
                validate_chat_id(row.get("id"), "message ID")
                for row in reversed(rows)
                if (row.get("role") or row.get("sender")) == role
                and row.get("content") == content
                and row.get("parent_message_id") == parent_id
            ),
            None,
        )

    async def _append(self, pending: _PendingAnswer, service, receipt):
        request = pending.request
        ref = request.workspace
        resuming = receipt is not None
        if receipt is None:
            if request.retry_user_message_id:
                tail = await self._read_messages(
                    service, ref, request.conversation_id, 1
                )
                if not tail or tail[-1]["id"] != request.retry_user_message_id:
                    raise ValueError(
                        "The conversation advanced while regenerating the answer"
                    )
            receipt = ResearchChatAppendReceipt(
                request.turn_id,
                request.conversation_id,
                "user_committed" if request.retry_user_message_id else "pending",
                user_message_id=request.retry_user_message_id,
            )
            await asyncio.to_thread(self._save_receipt, request, receipt)
        if receipt.conversation_id != request.conversation_id:
            raise ValueError("Interrupted answer belongs to a different conversation")
        if receipt.stage == "pending":
            user_id = resuming and await self._saved_message(
                service, request, "user", request.user_text, pending.parent_id
            )
            self._check_client(ref, service.client)
            if not user_id:
                user = await service.create_message(
                    request.conversation_id,
                    workspace_id=ref.workspace_id,
                    role="user",
                    content=request.user_text,
                    parent_message_id=pending.parent_id,
                    idempotency_key=_key(request.turn_id, "user"),
                )
                _validate_append(user, request.conversation_id, pending.parent_id)
                user_id = user.id
            receipt = replace(receipt, stage="user_committed", user_message_id=user_id)
            await asyncio.to_thread(self._save_receipt, request, receipt)
        if receipt.stage == "user_committed":
            assistant_id = resuming and await self._saved_message(
                service, request, "assistant", pending.text, receipt.user_message_id
            )
            self._check_client(ref, service.client)
            if not assistant_id:
                assistant = await service.create_message(
                    request.conversation_id,
                    workspace_id=ref.workspace_id,
                    role="assistant",
                    content=pending.text,
                    parent_message_id=receipt.user_message_id,
                    idempotency_key=_key(request.turn_id, "assistant"),
                )
                _validate_append(
                    assistant, request.conversation_id, receipt.user_message_id
                )
                assistant_id = assistant.id
            receipt = replace(
                receipt, stage="assistant_committed", assistant_message_id=assistant_id
            )
            await asyncio.to_thread(self._save_receipt, request, receipt)
        if receipt.stage == "assistant_committed":
            self._check_client(ref, service.client)
            await service.persist_rag_context(
                receipt.assistant_message_id,
                pending.context,
                workspace_id=ref.workspace_id,
            )
            receipt = replace(receipt, stage="complete")
            await asyncio.to_thread(self._save_receipt, request, receipt)
        return replace(
            pending.outcome,
            user_message_id=receipt.user_message_id,
            assistant_message_id=receipt.assistant_message_id,
        )

    def _check_client(self, ref: QualifiedWorkspaceRef, client: Any) -> None:
        if self.client_for(ref) is not client:
            raise ValueError("Server identity changed while saving the answer")

    def _save_receipt(
        self, request: ResearchChatTurnRequest, receipt: ResearchChatAppendReceipt
    ) -> None:
        for _ in range(3):
            current = self.overlay.load(request.workspace)
            rows = list(current.chat_append_receipts) if current else []
            previous = next(
                (row for row in rows if row.turn_id == receipt.turn_id), None
            )
            if previous is not None:
                if (
                    previous.conversation_id != receipt.conversation_id
                    or _STAGES[previous.stage] > _STAGES[receipt.stage]
                ):
                    raise OverlayConflictError("Interrupted answer receipt changed")
                rows.remove(previous)
            elif len(rows) == MAX_CHAT_APPEND_RECEIPTS:
                # With none complete, drop the oldest abandoned answer: chat must
                # not stop working because of receipts nobody will resume.
                rows.remove(
                    next((row for row in rows if row.stage == "complete"), rows[0])
                )
            rows.append(receipt)
            if receipt.stage == "complete" and request.retry_user_message_id:
                rows = [
                    row
                    for row in rows
                    if not (
                        row.conversation_id == request.conversation_id
                        and (row.stage, row.user_message_id)
                        in {
                            ("user_committed", request.retry_user_message_id),
                            ("pending", ""),
                        }
                    )
                ]
            clear = (
                receipt.stage == "complete"
                and current is not None
                and current.chat_conversation_id in {"", request.conversation_id}
                and current.chat_draft == request.user_text
            )
            try:
                self.overlay.save(
                    request.workspace,
                    current.preferences if current else ResearchPanePreferences(),
                    expected_revision=current.revision if current else 0,
                    chat_append_receipts=tuple(rows),
                    chat_draft="" if clear else None,
                )
                return
            except OverlayConflictError:
                continue
        raise OverlayConflictError(
            "Workspace state changed while saving the answer receipt"
        )


def _key(operation_id: str, stage: str) -> str:
    return f"research-{sha256(operation_id.encode()).hexdigest()}:{stage}"


def _server_mode(mode: RetrievalMode | None):
    return "vector" if mode is RetrievalMode.SEMANTIC else mode.value if mode else None


async def _check_sources(ref, sources, read_sources):
    current = await read_sources(ref)
    if any(source not in current for source in sources.values()):
        raise ResearchChatStaleError(
            "Selected Server sources changed. Review and retry"
        )


def _stream_failure(exc: Exception) -> str:
    """Name the kind of Server failure, without repeating its own text."""
    if isinstance(exc, AuthenticationError):
        return "The Server rejected your sign-in. Sign in again."
    if isinstance(exc, (APIConnectionError, OSError)):
        return "The Server connection was lost."
    if isinstance(exc, APIRequestError):
        return "The Server refused the request. Check the provider and model."
    if isinstance(exc, APIResponseError):
        if exc.status_code == 429:
            return "The Server is limiting requests. Wait before trying again."
        return f"The Server reported error {exc.status_code}. Check the provider and model."
    return "The Server connection ended unexpectedly."


def _read_documents(result, sources, top_k):
    import math

    documents, remaining = [], _EXCERPT_CHARS
    raw_docs = result.get("documents") if isinstance(result, Mapping) else None
    for row in raw_docs if isinstance(raw_docs, (list, tuple)) else ():
        if not isinstance(row, Mapping):
            continue
        metadata = row.get("metadata")
        if not isinstance(metadata, Mapping):
            metadata = {}
        media_id = str(
            metadata.get("media_id")
            or metadata.get("source_id")
            or row.get("media_id")
            or row.get("id")
            or ""
        )
        source_type = (
            row.get("source") or row.get("source_type") or metadata.get("source_type")
        )
        content = row.get("content") or row.get("text") or row.get("excerpt")
        if (
            media_id not in sources
            or source_type not in {"media", "media_db"}
            or not isinstance(content, str)
            or not content.strip()
        ):
            continue
        title = str(row.get("title") or metadata.get("title") or "Source")[:300]
        excerpt = content.strip()[: min(remaining, 6000)]
        raw_score = row.get("score")
        score = (
            float(raw_score)
            if isinstance(raw_score, (int, float))
            and not isinstance(raw_score, bool)
            and math.isfinite(raw_score)
            else None
        )
        documents.append(
            ResearchChatRagDocument(
                id=media_id, title=title, excerpt=excerpt, score=score
            )
        )
        remaining -= len(excerpt)
        if remaining == 0 or len(documents) == top_k:
            break
    return tuple(documents)


def _history_rows(history, limit):
    messages, remaining = [], _HISTORY_CHARS
    for row in reversed(history if limit else ()):
        role, text = row.get("role") or row.get("sender"), row.get("content")
        if role not in {"user", "assistant"} or not isinstance(text, str) or not text:
            continue
        if len(text) > remaining:
            break
        remaining -= len(text)
        messages.append(
            {
                "role": role,
                "content": _literal_question(text) if role == "user" else text,
            }
        )
    return list(reversed(messages))


def _literal_question(text: str) -> str:
    # The legacy completion route dispatches leading slash commands before inference.
    return f"Question:\n{text}" if text.lstrip().startswith("/") else text


def _validate_append(row, conversation_id, parent_id):
    if row.conversation_id != conversation_id or row.parent_message_id != parent_id:
        raise ValueError("Server did not confirm the requested conversation and parent")
