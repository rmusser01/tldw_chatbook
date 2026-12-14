"""Source-aware chat conversation service seam."""

from __future__ import annotations

import asyncio
import inspect
from typing import Any, Mapping

from tldw_chatbook.Library.library_content_evidence import LibraryContentEvidence


_LOCAL_UNSUPPORTED_CAPABILITIES = [
    {
        "operation_id": "chat.loop.local",
        "source": "local",
        "supported": False,
        "reason_code": "local_contract_missing",
        "user_message": "Local chat loop run control is not implemented in Chatbook yet.",
        "affected_action_ids": [
            "chat.loop.launch.local",
            "chat.loop.observe.local",
            "chat.loop.approve.local",
            "chat.loop.cancel.local",
        ],
    },
    {
        "operation_id": "chat.adjunct_controls.local",
        "source": "local",
        "supported": False,
        "reason_code": "local_contract_missing",
        "user_message": "Server chat adjunct controls are not available in local Chatbook mode.",
        "affected_action_ids": [
            "chat.analytics.observe.local",
            "chat.commands.list.local",
            "chat.knowledge.create.local",
            "chat.share_links.create.local",
            "chat.share_links.detail.local",
            "chat.share_links.list.local",
            "chat.share_links.revoke.local",
        ],
    },
]

_SERVER_UNSUPPORTED_CAPABILITIES: list[dict[str, Any]] = []


class ChatConversationScopeService:
    """Route chat conversation operations to local or server backends with policy gates."""

    def __init__(
        self,
        *,
        local_service: Any,
        server_service: Any,
        policy_enforcer: Any = None,
        sync_scope_service: Any = None,
    ):
        self.local_service = local_service
        self.server_service = server_service
        self.policy_enforcer = policy_enforcer
        self.sync_scope_service = sync_scope_service

    @staticmethod
    def _normalize_mode(mode: str | None) -> str:
        normalized = str(mode or "local").strip().lower()
        if normalized not in {"local", "server"}:
            raise ValueError("mode must be 'local' or 'server'")
        return normalized

    @staticmethod
    def _action_id(action: str, mode: str) -> str:
        return f"chat.{action}.{mode}"

    @staticmethod
    def _loop_action_id(action: str, mode: str) -> str:
        return f"chat.loop.{action}.{mode}"

    @staticmethod
    def _commands_action_id(action: str, mode: str) -> str:
        return f"chat.commands.{action}.{mode}"

    @staticmethod
    def _knowledge_action_id(action: str, mode: str) -> str:
        return f"chat.knowledge.{action}.{mode}"

    @staticmethod
    def _share_links_action_id(action: str, mode: str) -> str:
        return f"chat.share_links.{action}.{mode}"

    @staticmethod
    def _analytics_action_id(action: str, mode: str) -> str:
        return f"chat.analytics.{action}.{mode}"

    def _enforce_policy(self, action_id: str) -> None:
        if self.policy_enforcer is None:
            return
        self.policy_enforcer.require_allowed(action_id=action_id)

    def _service_for_mode(self, mode: str) -> Any:
        service = self.server_service if mode == "server" else self.local_service
        if service is None:
            raise ValueError(f"Chat conversation {mode} service is unavailable.")
        return service

    def _require_sync_scope_service(self) -> Any:
        if self.sync_scope_service is None:
            raise ValueError("Sync scope service is unavailable.")
        return self.sync_scope_service

    def list_unsupported_capabilities(
        self, *, mode: str | None = None
    ) -> list[dict[str, Any]]:
        normalized_mode = self._normalize_mode(mode)
        if normalized_mode == "local":
            return [dict(item) for item in _LOCAL_UNSUPPORTED_CAPABILITIES]
        return [dict(item) for item in _SERVER_UNSUPPORTED_CAPABILITIES]

    def record_sync_mirror_report(
        self,
        *,
        mode: str | None = None,
        server_profile_id: str,
        authenticated_principal_id: str | None = None,
        workspace_scope: str | None = None,
        local_records: list[dict[str, Any]] | None = None,
        remote_records: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        if normalized_mode == "local":
            raise ValueError("Chat metadata mirror reports require server mode.")
        return self._require_sync_scope_service().record_dry_run_mirror_report(
            mode="server",
            domain="chat_metadata",
            entity_type="conversation",
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            source_scope="workspace",
            local_records=local_records or [],
            remote_records=remote_records or [],
        )

    @staticmethod
    async def _maybe_await(value: Any) -> Any:
        if inspect.isawaitable(value):
            return await value
        return value

    @staticmethod
    def _is_memory_backed(service: Any) -> bool:
        """True when a local service's backing DB is a per-connection ``:memory:`` store.

        Thread-local (file-backed) sqlite connections are safe to run via
        ``asyncio.to_thread``; a ``:memory:`` ChaChaNotes DB is only visible
        to the thread that created/migrated it, so threading it would hand
        the worker an empty, unmigrated database (same hazard documented at
        ``HomeScreen._home_content_seam_call``). Degrades to False (i.e.
        thread it) when the service shape doesn't expose ``.db`` -- the
        server service, for one, has no local sqlite connection at all.
        """
        db = getattr(service, "db", None)
        return bool(getattr(db, "is_memory_db", False))

    async def list_conversations(
        self, *, mode: str = "local", **kwargs: Any
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("list", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        list_conversations_fn = getattr(service, "list_conversations")
        # B4 (task-283): local list_conversations is a plain sync sqlite/FTS
        # call -- run_worker(coroutine) is not a thread, so without this the
        # debounce-fired Console browser search worker (chat_screen.py)
        # blocks the event loop on every fire. Server mode's list_conversations
        # is already a real coroutine (network I/O); threading it would just
        # hand back an unawaited coroutine object, so only local is eligible.
        if (
            normalized_mode == "local"
            and not inspect.iscoroutinefunction(list_conversations_fn)
            and not self._is_memory_backed(service)
        ):
            from tldw_chatbook.Chat.chat_conversation_service import (
                ChatConversationService,
            )
            from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

            db = service.db if type(service) is ChatConversationService else None
            if type(db) is CharactersRAGDB:
                def list_and_close() -> dict[str, Any]:
                    try:
                        return list_conversations_fn(**kwargs)
                    finally:
                        db.close_connection()

                return await asyncio.to_thread(list_and_close)
            from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

            return await asyncio.to_thread(
                run_finite_local_worker, list_conversations_fn, **kwargs
            )
        return await self._maybe_await(list_conversations_fn(**kwargs))

    async def _local_archive_call(
        self, method: str, action: str, mode: str, *args: Any, **kwargs: Any
    ) -> Any:
        normalized_mode = self._normalize_mode(mode)
        if normalized_mode != "local":
            raise ValueError(
                "Conversation archive and transcript review are local-only."
            )
        self._enforce_policy(self._action_id(action, normalized_mode))
        service = self._service_for_mode(normalized_mode)
        function = getattr(service, method)
        if not inspect.iscoroutinefunction(function) and not self._is_memory_backed(
            service
        ):
            # TASK-34100.16.1.5 review r1: every caller (Console archive,
            # Library transcript review) gets a worker that retires its handle.
            from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

            return await asyncio.to_thread(
                run_finite_local_worker, function, *args, **kwargs
            )
        return await self._maybe_await(function(*args, **kwargs))

    async def set_conversations_archived(
        self,
        conversation_ids: list[str],
        *,
        archived: bool,
        expected_versions: Mapping[str, int],
        mode: str = "local",
    ) -> dict[str, Any]:
        """Change local lifecycle off-loop; return only actual changed versions."""
        return await self._local_archive_call(
            "set_conversations_archived",
            "update",
            mode,
            conversation_ids,
            archived=archived,
            expected_versions=expected_versions,
        )

    async def get_conversation_archive_states(
        self,
        conversation_ids: list[str],
        *,
        mode: str = "local",
    ) -> dict[str, bool]:
        """Read local archive states in bounded batches off the UI loop."""
        return await self._local_archive_call(
            "get_conversation_archive_states",
            "detail",
            mode,
            conversation_ids,
        )

    async def get_library_conversation_messages(
        self,
        conversation_id: str,
        *,
        mode: str = "local",
        **kwargs: Any,
    ) -> dict[str, Any] | None:
        """Read bounded original transcript text, including archived chats."""
        return await self._local_archive_call(
            "get_library_conversation_messages",
            "detail",
            mode,
            conversation_id,
            **kwargs,
        )

    async def get_library_user_content_evidence(
        self, *, mode: str = "local"
    ) -> LibraryContentEvidence:
        """Return tri-state evidence for durably saved conversations."""
        normalized_mode = self._normalize_mode(mode)
        payload = await self.list_conversations(
            mode=normalized_mode,
            scope_type="all" if normalized_mode == "local" else "global",
            limit=1,
            offset=0,
            **({"archive_scope": "all"} if normalized_mode == "local" else {}),
        )
        if not isinstance(payload, Mapping):
            return LibraryContentEvidence.UNKNOWN
        items = payload.get("items")
        pagination = payload.get("pagination")
        total = pagination.get("total") if isinstance(pagination, Mapping) else None
        if (
            type(total) is not int
            or total < 0
            or not isinstance(items, list)
            or len(items) > 1
        ):
            return LibraryContentEvidence.UNKNOWN
        if total == 0:
            return (
                LibraryContentEvidence.EMPTY
                if normalized_mode == "local" and not items
                else LibraryContentEvidence.UNKNOWN
            )
        return (
            LibraryContentEvidence.HAS_USER_CONTENT
            if items
            else LibraryContentEvidence.UNKNOWN
        )

    async def locate_conversation_page(
        self,
        conversation_id: str,
        *,
        mode: str = "local",
        **kwargs: Any,
    ) -> dict[str, Any] | None:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("detail", normalized_mode))
        if normalized_mode == "server":
            raise ValueError("Server conversation page locator is unsupported.")

        service = self._service_for_mode(normalized_mode)
        locator_fn = getattr(service, "locate_conversation_page")
        if not inspect.iscoroutinefunction(locator_fn) and not self._is_memory_backed(
            service
        ):
            # TASK-34100.16.1.5 review r1: Library's open-source, inspection
            # admission and absence confirm all await this directly.
            from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

            return await asyncio.to_thread(
                run_finite_local_worker, locator_fn, conversation_id, **kwargs
            )
        return await self._maybe_await(locator_fn(conversation_id, **kwargs))

    async def get_conversation(
        self, conversation_id: str, *, mode: str = "local", **kwargs: Any
    ) -> dict[str, Any] | None:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("detail", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        if normalized_mode == "server":
            return await self._maybe_await(
                service.get_conversation(conversation_id, **kwargs)
            )
        return await self._maybe_await(
            service.get_conversation_metadata(conversation_id)
        )

    async def update_conversation(
        self,
        conversation_id: str,
        update_data: Mapping[str, Any],
        *,
        mode: str = "local",
        expected_version: int | None = None,
        **kwargs: Any,
    ) -> Any:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("update", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        payload = dict(update_data)
        if normalized_mode == "server":
            return await self._maybe_await(
                service.update_conversation(conversation_id, payload, **kwargs)
            )

        version = (
            expected_version
            if expected_version is not None
            else payload.pop("version", None)
        )
        if version is None:
            raise ValueError(
                "expected_version or update_data['version'] is required for local conversation updates."
            )

        keywords = payload.pop("keywords", None)
        metadata_updated = True
        if payload:
            metadata_updated = bool(
                await self._maybe_await(
                    service.update_conversation_metadata(
                        conversation_id, payload, int(version)
                    )
                )
            )
        if keywords is not None and metadata_updated:
            await self._maybe_await(
                service.replace_conversation_keywords(conversation_id, list(keywords))
            )
        return metadata_updated

    async def get_conversation_tree(
        self, conversation_id: str, *, mode: str = "local", **kwargs: Any
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("detail", normalized_mode))
        service_kwargs = dict(kwargs)
        if normalized_mode == "local":
            if "limit" in service_kwargs and "root_limit" not in service_kwargs:
                service_kwargs["root_limit"] = service_kwargs.pop("limit")
            if "offset" in service_kwargs and "root_offset" not in service_kwargs:
                service_kwargs["root_offset"] = service_kwargs.pop("offset")
            if "max_depth" in service_kwargs and "depth_cap" not in service_kwargs:
                service_kwargs["depth_cap"] = service_kwargs.pop("max_depth")
        service = self._service_for_mode(normalized_mode)
        reader = service.get_conversation_tree
        if (
            normalized_mode == "local"
            and not inspect.iscoroutinefunction(reader)
            and not self._is_memory_backed(service)
        ):

            def read_local_tree():
                try:
                    return reader(conversation_id, **service_kwargs)
                finally:
                    close = getattr(
                        getattr(service, "db", None), "close_connection", None
                    )
                    if callable(close):
                        close()

            result = await asyncio.to_thread(read_local_tree)
            self._enforce_policy(self._action_id("detail", normalized_mode))
            return await self._maybe_await(result)
        return await self._maybe_await(reader(conversation_id, **service_kwargs))

    async def get_messages_with_context(
        self,
        conversation_id: str,
        *,
        mode: str = "server",
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("detail", normalized_mode))
        return await self._maybe_await(
            self._service_for_mode(normalized_mode).get_messages_with_context(
                conversation_id, **kwargs
            )
        )

    async def get_citations(
        self, conversation_id: str, *, mode: str = "server"
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("detail", normalized_mode))
        return await self._maybe_await(
            self._service_for_mode(normalized_mode).get_citations(conversation_id)
        )

    async def list_commands(self, *, mode: str = "server") -> Any:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._commands_action_id("list", normalized_mode))
        if normalized_mode == "local":
            raise NotImplementedError(
                "Server chat commands are unavailable in local mode."
            )
        return await self._maybe_await(
            self._service_for_mode(normalized_mode).list_commands()
        )

    async def save_knowledge(self, *, mode: str = "server", **kwargs: Any) -> Any:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._knowledge_action_id("create", normalized_mode))
        if normalized_mode == "local":
            raise NotImplementedError(
                "Server chat knowledge-save is unavailable in local mode."
            )
        return await self._maybe_await(
            self._service_for_mode(normalized_mode).save_knowledge(**kwargs)
        )

    async def create_share_link(
        self,
        conversation_id: str,
        request_data: Mapping[str, Any],
        *,
        mode: str = "server",
        **kwargs: Any,
    ) -> Any:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._share_links_action_id("create", normalized_mode))
        if normalized_mode == "local":
            raise NotImplementedError(
                "Server chat share links are unavailable in local mode."
            )
        return await self._maybe_await(
            self._service_for_mode(normalized_mode).create_share_link(
                conversation_id, request_data, **kwargs
            )
        )

    async def list_share_links(
        self, conversation_id: str, *, mode: str = "server", **kwargs: Any
    ) -> Any:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._share_links_action_id("list", normalized_mode))
        if normalized_mode == "local":
            raise NotImplementedError(
                "Server chat share links are unavailable in local mode."
            )
        return await self._maybe_await(
            self._service_for_mode(normalized_mode).list_share_links(
                conversation_id, **kwargs
            )
        )

    async def revoke_share_link(
        self,
        conversation_id: str,
        share_id: str,
        *,
        mode: str = "server",
        **kwargs: Any,
    ) -> Any:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._share_links_action_id("revoke", normalized_mode))
        if normalized_mode == "local":
            raise NotImplementedError(
                "Server chat share links are unavailable in local mode."
            )
        return await self._maybe_await(
            self._service_for_mode(normalized_mode).revoke_share_link(
                conversation_id, share_id, **kwargs
            )
        )

    async def resolve_share_token(
        self, share_token: str, *, mode: str = "server", **kwargs: Any
    ) -> Any:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._share_links_action_id("detail", normalized_mode))
        if normalized_mode == "local":
            raise NotImplementedError(
                "Server chat share links are unavailable in local mode."
            )
        return await self._maybe_await(
            self._service_for_mode(normalized_mode).resolve_share_token(
                share_token, **kwargs
            )
        )

    async def get_analytics(self, *, mode: str = "server", **kwargs: Any) -> Any:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._analytics_action_id("observe", normalized_mode))
        if normalized_mode == "local":
            raise NotImplementedError(
                "Server chat analytics are unavailable in local mode."
            )
        return await self._maybe_await(
            self._service_for_mode(normalized_mode).get_analytics(**kwargs)
        )

    async def start_loop(
        self, *, mode: str = "server", messages: list[dict[str, Any]], **kwargs: Any
    ) -> Any:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._loop_action_id("launch", normalized_mode))
        if normalized_mode == "local":
            raise NotImplementedError(
                "Local chat loop runs are not implemented in Chatbook yet."
            )
        return await self._maybe_await(
            self._service_for_mode(normalized_mode).start_loop(
                messages=messages, **kwargs
            )
        )

    async def list_loop_events(
        self,
        run_id: str,
        *,
        mode: str = "server",
        after_seq: int = 0,
    ) -> Any:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._loop_action_id("observe", normalized_mode))
        if normalized_mode == "local":
            raise NotImplementedError(
                "Local chat loop runs are not implemented in Chatbook yet."
            )
        return await self._maybe_await(
            self._service_for_mode(normalized_mode).list_loop_events(
                run_id, after_seq=after_seq
            )
        )

    async def approve_loop_call(
        self,
        run_id: str,
        *,
        mode: str = "server",
        approval_id: str,
    ) -> Any:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._loop_action_id("approve", normalized_mode))
        if normalized_mode == "local":
            raise NotImplementedError(
                "Local chat loop runs are not implemented in Chatbook yet."
            )
        return await self._maybe_await(
            self._service_for_mode(normalized_mode).approve_loop_call(
                run_id, approval_id=approval_id
            )
        )

    async def reject_loop_call(
        self,
        run_id: str,
        *,
        mode: str = "server",
        approval_id: str,
    ) -> Any:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._loop_action_id("approve", normalized_mode))
        if normalized_mode == "local":
            raise NotImplementedError(
                "Local chat loop runs are not implemented in Chatbook yet."
            )
        return await self._maybe_await(
            self._service_for_mode(normalized_mode).reject_loop_call(
                run_id, approval_id=approval_id
            )
        )

    async def cancel_loop(self, run_id: str, *, mode: str = "server") -> Any:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._loop_action_id("cancel", normalized_mode))
        if normalized_mode == "local":
            raise NotImplementedError(
                "Local chat loop runs are not implemented in Chatbook yet."
            )
        return await self._maybe_await(
            self._service_for_mode(normalized_mode).cancel_loop(run_id)
        )

    async def create_conversation(self, *, mode: str = "local", **kwargs: Any) -> Any:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("create", normalized_mode))
        return await self._maybe_await(
            self._service_for_mode(normalized_mode).create_conversation(**kwargs)
        )

    async def delete_conversation(
        self,
        conversation_id: str,
        *,
        expected_version: int,
        mode: str = "local",
        **kwargs: Any,
    ) -> bool:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("delete", normalized_mode))
        return bool(
            await self._maybe_await(
                self._service_for_mode(normalized_mode).delete_conversation(
                    conversation_id,
                    expected_version=expected_version,
                    **kwargs,
                )
            )
        )
