"""
MCP Tools implementation for tldw_chatbook

This module provides the tool implementations that expose tldw_chatbook's
functionality through MCP.
"""

from typing import Dict, List, Optional, Any
import asyncio
import json
import logging

from loguru import logger

# Import tldw_chatbook components
from ..config import get_api_key
from ..DB.ChaChaNotes_DB import CharactersRAGDB
from ..DB.Client_Media_DB_v2 import MediaDatabase
from ..RAG_Search.simplified.search_service import SimplifiedRAGSearchService
from ..Utils.input_validation import validate_number_range, validate_text_input
from ..Utils.persistent_diagnostics import persist_event
from .activation import in_worker

# Bounds for `search_conversations`' free-text `query` / integer `limit`
# inputs, mirroring the same query+limit validation shape already used for
# the Library RAG search entry point (`Library/library_rag_state.py`'s
# `LIBRARY_RAG_QUERY_MAX_LENGTH` / `LIBRARY_RAG_TOP_K_MAX`) rather than
# inventing new bounds. An unvalidated `limit` reaches SQLite's `LIMIT ?`
# directly (`ChaChaNotes_DB.search_conversations_by_content`); a negative
# value there returns every matching row unbounded (SQLite's `LIMIT -1`
# means "no limit").
MAX_SEARCH_QUERY_LENGTH = 2000
MAX_SEARCH_RESULTS_LIMIT = 100

# `save_conversation_from_messages` (tldw_chatbook.Chat.Chat_Functions) and
# `chat_with_provider` (tldw_chatbook.LLM_Calls.LLM_API_Calls) were both
# removed/renamed upstream at some point without this module being updated
# (verified: neither name exists anywhere in the current tree, grepped
# across tldw_chatbook/**/*.py -- LLM_API_Calls.py only exposes
# provider-specific `chat_with_<provider>()` functions now, no unified
# dispatcher). `chat_with_character()` below is the only caller of either
# name; keep it failing loudly and gracefully (caught by its own
# try/except, same "not available yet" contract as
# `LocalMCPRuntimeDelegate._tool_chat_with_llm()` in
# local_runtime_delegate.py) rather than leaving a dangling import that
# breaks every OTHER tool in this module at import time too (QA round
# mcp-hub-phase3-2026-07, Defect 2).


def save_conversation_from_messages(*_args: Any, **_kwargs: Any) -> str:
    raise NotImplementedError(
        "MCP chat_with_character: no save_conversation_from_messages() persistence "
        "helper is available in this build (dead upstream reference)."
    )


def chat_with_provider(*, provider: str, **_kwargs: Any) -> str:
    raise NotImplementedError(
        f"MCP chat_with_character: no unified chat_with_provider() dispatcher is "
        f"available for provider={provider!r} in this build (dead upstream reference)."
    )


class MCPTools:
    """Container for MCP tool implementations."""

    #: TASK-32955: the standalone server sets a per-process CharacterReadGuard
    #: once it has published character_get ([mcp] expose_character_tools), so
    #: update_character refuses to replace a long field that was never read in
    #: full. None (switch off, or the in-process runtime) applies no guard.
    character_read_guard: Any = None
    #: TASK-32955: the standalone server sets the default profile's runtime
    #: source loader, so its character writes refuse in server mode. None (the
    #: in-process runtime) skips the check: the default profile's source is not
    #: the calling Console session's, so it would misjudge either direction.
    #: The Console's per-run MCPToolProvider applies the session's own check
    #: instead (TASK-33106).
    runtime_source_loader: Any = None

    def __init__(self, chachanotes_db: CharactersRAGDB, media_db: MediaDatabase):
        """Initialize tools with database connections."""
        self.chachanotes_db = chachanotes_db
        self.media_db = media_db
        self.rag_service = SimplifiedRAGSearchService(media_db)

    async def chat_with_character(
        self,
        message: str,
        character_id: int,
        provider: str = "openai",
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        conversation_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Chat with a specific character.

        Args:
            message: The message to send
            character_id: ID of the character to chat with
            provider: LLM provider
            model: Model to use
            temperature: Temperature for generation
            max_tokens: Maximum tokens in response
            conversation_id: Optional conversation ID to continue

        Returns:
            Dict with response and conversation details
        """
        try:
            # Get character
            character = self.chachanotes_db.get_character_card_by_id(character_id)
            if not character:
                return {"error": f"Character {character_id} not found"}

            # Get API key. `get_api_key()` is the declared accessor: it
            # checks the newer api_settings.<provider> structure, then the
            # legacy [API] section, then a bare env var -- a direct
            # get_cli_setting("API", ...) lookup only covered the middle
            # tier and silently missed a key configured either of the other
            # two ways (same defect TASK-968 fixed in server.py's
            # chat_with_llm; this sibling call site in the same MCP module
            # had the identical shape).
            api_key = get_api_key(provider)
            if not api_key:
                return {"error": f"No API key configured for {provider}"}

            # Build messages with character context
            messages = []

            # Add character system prompt
            system_prompt = (
                f"You are {character['name']}. {character.get('description', '')}"
            )
            if character.get("personality"):
                system_prompt += f"\n\nPersonality: {character['personality']}"
            messages.append({"role": "system", "content": system_prompt})

            # Load conversation history if continuing
            if conversation_id:
                conv_messages = self.chachanotes_db.get_conversation_messages(
                    conversation_id
                )
                for msg in conv_messages:
                    messages.append({"role": msg["role"], "content": msg["content"]})

            # Add new message
            messages.append({"role": "user", "content": message})

            # Call LLM
            response = await asyncio.to_thread(
                chat_with_provider,
                api_key=api_key,
                provider=provider,
                messages=messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
            )

            # Save conversation
            if not conversation_id:
                conversation_id = save_conversation_from_messages(
                    db=self.chachanotes_db,
                    messages=messages + [{"role": "assistant", "content": response}],
                    title=f"Chat with {character['name']}",
                    character_id=character_id,
                )
            else:
                # Add new messages to existing conversation
                self.chachanotes_db.add_message_to_conversation(
                    conversation_id=conversation_id, role="user", content=message
                )
                self.chachanotes_db.add_message_to_conversation(
                    conversation_id=conversation_id, role="assistant", content=response
                )

            return {
                "response": response,
                "conversation_id": conversation_id,
                "character_name": character["name"],
            }

        except Exception as e:
            logger.error(f"Error in chat_with_character: {e}")
            return {"error": str(e)}

    async def search_conversations(
        self, query: str, limit: int = 10, character_id: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Search conversations by message content.

        Args:
            query: Search query (FTS5 syntax, matched against message text).
            limit: Maximum number of conversations to return.
            character_id: Optional character ID to filter results by.

        Returns:
            List of matching conversations, each with id/title/preview/
            created/character_id/message_count. A single-item list with an
            ``error`` key if ``query``/``limit`` fail validation or the
            search itself raises.

        Note:
            This used to call ``self.chachanotes_db.search_all_content``,
            which does not exist anywhere on ``CharactersRAGDB`` (TASK-985).
            The real accessor, ``search_conversations_by_content(search_query,
            limit)``, returns conversation rows (``conversations`` table
            columns plus an aggregated ``message_count``) with no inline
            message content to preview -- the ``conversations`` table has no
            content column at all. Rather than guess at a substitute (e.g.
            truncating the title), ``preview`` is sourced from a second,
            deliberate query per matching conversation:
            ``search_messages_by_content(content_query=query,
            conversation_id=..., limit=1)``, the best-matching *message* in
            that conversation against the same FTS index. That is real
            seeded data -- the actual message text that made the
            conversation match ``query`` -- not fabricated from an
            unrelated field.
        """
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        if not isinstance(query, str) or not query.strip():
            return [{"error": "query must be a non-empty string"}]
        if not validate_text_input(
            query, max_length=MAX_SEARCH_QUERY_LENGTH, allow_html=False
        ):
            return [
                {
                    "error": (
                        "query must be plain text of at most "
                        f"{MAX_SEARCH_QUERY_LENGTH} characters"
                    )
                }
            ]
        if not validate_number_range(
            limit, min_val=1, max_val=MAX_SEARCH_RESULTS_LIMIT
        ):
            return [
                {"error": (f"limit must be between 1 and {MAX_SEARCH_RESULTS_LIMIT}")}
            ]
        limit = int(limit)

        try:
            results = await asyncio.to_thread(
                run_finite_local_worker,
                self.chachanotes_db.search_conversations_by_content,
                search_query=query,
                limit=limit,
                character_id=character_id,
            )

            conversations = []
            for result in results:
                preview = ""
                matching_messages = await asyncio.to_thread(
                    run_finite_local_worker,
                    self.chachanotes_db.search_messages_by_content,
                    content_query=query,
                    conversation_id=result["id"],
                    limit=1,
                    # task-34399: only `content` feeds the preview below;
                    # skip transferring image BLOBs (task-260 pattern).
                    include_image_data=False,
                )
                if matching_messages:
                    message_content = matching_messages[0].get("content") or ""
                    preview = (
                        message_content[:200] + "..."
                        if len(message_content) > 200
                        else message_content
                    )

                conversations.append(
                    {
                        "id": result["id"],
                        "title": result["title"],
                        "preview": preview,
                        "created": result["created_at"],
                        "character_id": result.get("character_id"),
                        "message_count": result.get("message_count", 0),
                    }
                )

            return conversations
        except Exception as e:
            logger.error(f"Error in search_conversations: {e}")
            return [{"error": str(e)}]

    async def perform_rag_search(
        self,
        query: str,
        limit: int = 10,
        media_types: Optional[List[str]] = None,
        use_semantic: bool = True,
    ) -> List[Dict[str, Any]]:
        """Perform RAG search across ingested media.

        Args:
            query: Search query
            limit: Maximum number of results
            media_types: Optional list of media types to filter
            use_semantic: False forces media keyword search; true or omitted
                follows the active RAG profile.

        Returns:
            List of search results with content and metadata. A
            single-item list with an ``error`` key if ``query``/``limit``
            fail validation (TASK-1077: an MCP tool handler is a boundary
            -- the caller is a model -- so inputs are validated here like
            every other tool in this module).
        """
        if not isinstance(query, str) or not query.strip():
            return [{"error": "query must be a non-empty string"}]
        if not validate_text_input(
            query, max_length=MAX_SEARCH_QUERY_LENGTH, allow_html=False
        ):
            return [
                {
                    "error": (
                        "query must be plain text of at most "
                        f"{MAX_SEARCH_QUERY_LENGTH} characters"
                    )
                }
            ]
        # Strict integer check (PR #2624 review): a float-based range
        # helper accepts fractional/Boolean/numeric-string values, and its
        # float() conversion raises OverflowError on huge ints -- both
        # escape the error-dict contract. Bools are ints by subclass, so
        # they are excluded explicitly.
        if isinstance(limit, bool) or not isinstance(limit, int):
            return [
                {
                    "error": (
                        "limit must be an integer between 1 and "
                        f"{MAX_SEARCH_RESULTS_LIMIT}"
                    )
                }
            ]
        if not 1 <= limit <= MAX_SEARCH_RESULTS_LIMIT:
            return [
                {"error": (f"limit must be between 1 and {MAX_SEARCH_RESULTS_LIMIT}")}
            ]

        try:
            if use_semantic:
                results = await self.rag_service.profile_search(
                    query=query,
                    limit=limit,
                    media_types=media_types,
                )
            else:
                results = await self.rag_service.keyword_search(
                    query=query,
                    limit=limit,
                    media_types=media_types,
                )

            # Format results
            formatted_results = []
            for result in results:
                formatted_results.append(
                    {
                        "id": result.get("id"),
                        "title": result.get("title", "Untitled"),
                        "content": result.get("content", ""),
                        "media_type": result.get("media_type", "unknown"),
                        "source": result.get("url") or result.get("file_path", ""),
                        "score": result.get("score", 0.0),
                        "metadata": result.get("metadata", {}),
                    }
                )

            return formatted_results
        except Exception as e:
            logger.error(f"Error in perform_rag_search: {e}")
            return [{"error": str(e)}]

    async def list_available_characters(self) -> List[Dict[str, Any]]:
        """List all available characters.

        Returns:
            List of character profiles
        """
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        try:
            characters = await asyncio.to_thread(
                run_finite_local_worker,
                self.chachanotes_db.list_character_cards
            )
            return [
                {
                    "id": char["id"],
                    "name": char["name"],
                    "version": char["version"],
                    "description": char.get("description", ""),
                    "message_count": char.get("message_count", 0),
                }
                for char in characters
            ]
        except Exception as e:
            logger.error(f"Error listing characters: {e}")
            return [{"error": str(e)}]

    async def create_character(
        self, name: str, fields: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Create a character through the validated local persona service.

        Args:
            name: Non-empty, unique character name.
            fields: Optional text/JSON card fields; images are unsupported.

        Returns:
            An id/name/version receipt or a structured application error.
        """
        from .character_authoring_models import MCPCharacterCreateRequest

        try:
            request = MCPCharacterCreateRequest.model_validate(
                {"name": name, "fields": fields}
            )
        except ValueError:
            return {
                "error_code": "invalid_arguments",
                "error": "Character fields failed validation.",
            }
        return await in_worker(
            self, self._write_character, {"name": request.name, **request.fields}
        )

    async def update_character(
        self, character_id: int, expected_version: int, fields: dict[str, Any]
    ) -> dict[str, Any]:
        """Edit selected card fields using the version read by the caller.

        Args:
            character_id: Positive character id.
            expected_version: Positive version returned by list/create/update.
            fields: Non-empty patch of supported text/JSON card fields.

        Returns:
            An id/name/version receipt or a structured application error.
        """
        from .character_authoring_models import MCPCharacterUpdateRequest

        try:
            request = MCPCharacterUpdateRequest.model_validate(
                {
                    "character_id": character_id,
                    "expected_version": expected_version,
                    "fields": fields,
                }
            )
        except ValueError:
            return {
                "error_code": "invalid_arguments",
                "error": "Character fields failed validation.",
            }
        return await in_worker(
            self,
            self._write_character,
            request.fields,
            request.character_id,
            request.expected_version,
        )

    def _write_character(
        self,
        fields: dict[str, Any],
        character_id: int | None = None,
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        from ..Character_Chat.local_character_persona_service import (
            LocalCharacterPersonaService,
        )
        from ..DB.ChaChaNotes_DB import ConflictError, InputError
        from ..Tools import character_tool_service as card_tools

        try:
            # TASK-32955: character editing is local-only, as in the Console.
            loader = self.runtime_source_loader
            if loader is not None and loader() == "server":
                return {"error_code": "unsupported", "error": card_tools.SERVER_REFUSAL}
            service = LocalCharacterPersonaService(self.chachanotes_db)
            if character_id is None:
                record = service.create_character(fields)
            else:
                current = self.chachanotes_db.get_character_card_by_id(character_id)
                if current is None:
                    return {
                        "error_code": "not_found",
                        "error": "Character was not found.",
                    }
                guard = self.character_read_guard
                if guard is not None and int(current["version"]) == expected_version:
                    unread = card_tools.first_unread_long_field(guard, current, fields)
                    if unread is not None:
                        return {
                            "error_code": "read_full_field_first",
                            "error": card_tools.read_full_field_first_message(unread),
                        }
                record = service.update_character(
                    character_id, fields, expected_version=expected_version
                )
            return {key: record[key] for key in ("id", "name", "version")}
        except ConflictError:
            return {
                "error_code": "conflict",
                "error": "Character name already exists or the version has changed. Read the roster before retrying.",
            }
        except (ValueError, InputError):
            return {
                "error_code": "invalid_arguments",
                "error": "Character fields failed validation.",
            }
        except Exception as exc:  # noqa: BLE001 -- bounded MCP error boundary
            # Keep structural traceback context, never card data, paths, or the
            # exception message: the persistent diagnostic schema enforces this.
            frame_fields = {}
            trace = exc.__traceback__
            while trace is not None:
                frame_fields = {
                    "raise_module": trace.tb_frame.f_globals.get("__name__", ""),
                    "raise_function": trace.tb_frame.f_code.co_name,
                    "raise_line": trace.tb_lineno,
                }
                trace = trace.tb_next
            try:
                persist_event(
                    "mcp",
                    "character_write_failed",
                    level=logging.ERROR,
                    operation=(
                        "create_character"
                        if character_id is None
                        else "update_character"
                    ),
                    exception_type=type(exc).__name__,
                    **frame_fields,
                )
            except Exception:  # noqa: BLE001, S110 -- diagnostics must not mask the error
                pass
            return {
                "error_code": "storage_error",
                "error": "Character could not be saved.",
            }

    async def get_conversation_history(
        self, conversation_id: int, limit: Optional[int] = None
    ) -> Dict[str, Any]:
        """Get conversation history.

        Args:
            conversation_id: ID of the conversation
            limit: Optional limit on number of messages

        Returns:
            Dict with conversation details and messages
        """
        try:
            # Get conversation details
            conv_details = self.chachanotes_db.get_conversation_by_id(conversation_id)
            if not conv_details:
                return {"error": f"Conversation {conversation_id} not found"}

            # Get messages. `get_conversation_messages` never existed on
            # CharactersRAGDB; the real method is `get_messages_for_conversation`,
            # which takes a string conversation id and already excludes
            # soft-deleted messages/conversations (QA follow-up review of
            # commit 4fd1e908).
            messages = self.chachanotes_db.get_messages_for_conversation(
                str(conversation_id)
            )
            if limit:
                messages = messages[-limit:]

            return {
                "id": conversation_id,
                "title": conv_details["title"],
                "created": conv_details["created_at"],
                "character_id": conv_details.get("character_id"),
                "messages": [
                    {
                        "role": msg["role"],
                        "content": msg["content"],
                        "timestamp": msg.get("timestamp"),
                    }
                    for msg in messages
                ],
            }
        except Exception as e:
            logger.error(f"Error getting conversation history: {e}")
            return {"error": str(e)}

    async def export_conversation(
        self, conversation_id: int, format: str = "markdown"
    ) -> Dict[str, Any]:
        """Export a conversation in various formats.

        Args:
            conversation_id: ID of the conversation
            format: Export format (markdown, json, text)

        Returns:
            Dict with exported content
        """
        try:
            # Get conversation data
            conv_data = await self.get_conversation_history(conversation_id)
            if "error" in conv_data:
                return conv_data

            if format == "markdown":
                # Export as markdown
                content = f"# {conv_data['title']}\n\n"
                content += f"*Created: {conv_data['created']}*\n\n"

                for msg in conv_data["messages"]:
                    role = msg["role"].capitalize()
                    content += f"## {role}\n\n{msg['content']}\n\n"

                return {"format": "markdown", "content": content}

            elif format == "json":
                # Export as JSON
                return {"format": "json", "content": json.dumps(conv_data, indent=2)}

            elif format == "text":
                # Export as plain text
                content = f"{conv_data['title']}\n"
                content += f"Created: {conv_data['created']}\n"
                content += "-" * 50 + "\n\n"

                for msg in conv_data["messages"]:
                    content += f"{msg['role'].upper()}: {msg['content']}\n\n"

                return {"format": "text", "content": content}

            else:
                return {"error": f"Unsupported format: {format}"}

        except Exception as e:
            logger.error(f"Error exporting conversation: {e}")
            return {"error": str(e)}
