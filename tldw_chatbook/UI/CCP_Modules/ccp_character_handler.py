"""Handler for character-related operations in the Personas screen."""

import asyncio
from functools import partial
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

from loguru import logger
from rich.text import Text
from textual.widgets import Input, Select, Static, TextArea

from tldw_chatbook.Utils.fts5_match_forms import quote_fts5_prefix
from tldw_chatbook.Utils.character_display_text import (
    sanitize_character_display_items,
    sanitize_character_display_label,
    sanitize_character_display_text,
)
from .ccp_messages import CharacterMessage

if TYPE_CHECKING:
    from ..Screens.personas_screen import PersonasScreen

logger = logger.bind(module="CCPCharacterHandler")
CharacterId = Union[int, str]

_OPTION_LABEL_MAX_CHARACTERS = 200
_STATIC_FIELD_MAX_CHARACTERS = 1_000
_READ_ONLY_TEXT_MAX_CHARACTERS = 20_000
_COLLECTION_MAX_ITEMS = 50
_COLLECTION_ITEM_MAX_CHARACTERS = 1_000
_COLLECTION_TOTAL_MAX_CHARACTERS = 20_000


def _coerce_local_character_id(character_id: CharacterId) -> CharacterId:
    """Normalize local CCP IDs before calling the character-card DB API."""
    raw_id = str(character_id).rsplit(":", 1)[-1]
    try:
        return int(raw_id)
    except (TypeError, ValueError):
        return raw_id


def _normalize_character_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    """Map widget field aliases into the local character-card schema."""
    payload = dict(data)
    if "first_mes" in payload and "first_message" not in payload:
        payload["first_message"] = payload["first_mes"]
    if "mes_example" in payload and "message_example" not in payload:
        payload["message_example"] = payload["mes_example"]
    return payload


def search_characters_fts(
    db: Any, search_term: str, limit: int = 50
) -> List[Dict[str, Any]]:
    """FTS search over character cards for large libraries.

    The user's raw term is wrapped as a quoted FTS5 prefix query
    (``"term"*``) so operator characters (``"``,  ``(``, ``-``, ...) are
    treated literally and matching is prefix-based, consistent with the
    in-memory substring filter used for small libraries.
    """
    term = (search_term or "").strip()
    if not term:
        return []
    if db is None:
        return []
    match_query = quote_fts5_prefix(term)
    return [
        _normalize_character_payload(row)
        # task-19558: this is a caller-BUILT prefix expression, so it goes
        # through `fts_match_query`, not the plain-text parameter (which
        # now quotes what it is given as a literal phrase and would have
        # double-quoted this one into a no-match).
        for row in db.search_character_cards(
            term, limit=limit, fts_match_query=match_query
        )
    ]


def fetch_all_characters(db: Any) -> List[Dict[str, Any]]:
    """Compatibility helper for CCP tests and UI refreshes."""
    from ...Character_Chat.Character_Chat_Lib import fetch_character_names

    characters = fetch_character_names(db)
    if isinstance(characters, dict):
        return [
            {"id": str(char_id), "name": name} for char_id, name in characters.items()
        ]

    return [
        {"id": str(character.get("id")), "name": character.get("name", "Unnamed")}
        for character in characters
        if character.get("id") is not None
    ]


def fetch_character_by_id(db: Any, character_id: CharacterId) -> Dict[str, Any]:
    """Compatibility helper for character loads."""
    character = db.get_character_card_by_id(
        _coerce_local_character_id(character_id)
    )
    return character or {}


def create_character(db: Any, data: Dict[str, Any]) -> CharacterId:
    """Compatibility helper for character creation."""
    return db.add_character_card(
        _normalize_character_payload(data)
    )


def update_character(
    db: Any,
    character_id: CharacterId,
    data: Dict[str, Any],
    expected_version: Optional[int] = None,
) -> bool:
    """Compatibility helper for character updates with optimistic locking.

    Honors ``expected_version`` or ``data["version"]`` when provided so stale
    saves cannot silently overwrite concurrent edits by re-reading the latest
    DB version. Falls back to fetching the current record only when neither
    version was supplied (e.g. legacy partial updates).

    Raises:
        ConflictError: Propagated from ``db.update_character_card`` when the
            supplied version no longer matches the database row.
    """
    local_id = _coerce_local_character_id(character_id)
    version: Optional[int] = expected_version
    if version is None and data.get("version") is not None:
        raw_version = data.get("version")
        if not isinstance(raw_version, bool):
            try:
                version = int(raw_version)
            except (TypeError, ValueError):
                version = None
    if version is None:
        current = db.get_character_card_by_id(local_id)
        if not current:
            return False
        version = int(current.get("version") or 1)
    return bool(
        db.update_character_card(
            local_id,
            _normalize_character_payload(data),
            int(version),
        )
    )


def delete_character(
    db: Any, character_id: CharacterId, expected_version: int
) -> bool:
    """Soft-delete a character card with optimistic locking.

    Thin seam over ``soft_delete_character_card`` for the destination
    workbench. Returns ``True`` on success (including the already-deleted
    idempotent case, which the DB API also reports as ``True``) and ``False``
    when the local DB is unavailable or the id is not a local numeric id.

    Raises:
        ConflictError: When ``expected_version`` no longer matches the DB
            record (or the record disappeared) - the optimistic lock was lost.
        CharactersRAGDBError: For other database failures.
    """
    local_id = _coerce_local_character_id(character_id)
    if db is None:
        logger.warning("delete_character: no local character DB available.")
        return False
    try:
        numeric_id = int(local_id)
    except (TypeError, ValueError):
        logger.warning(f"delete_character: non-numeric character id {character_id!r}.")
        return False
    return bool(db.soft_delete_character_card(numeric_id, int(expected_version)))


def import_character_card(db: Any, file_path: str) -> Any:
    """Compatibility helper for character import.

    Delegates to ``import_and_save_character_from_file``.
    Returns the imported character's DB id, or ``None`` when the file does
    not contain a valid character card.
    """
    from ...Character_Chat.Character_Chat_Lib import import_and_save_character_from_file

    return import_and_save_character_from_file(db, file_path)


def inspect_character_card_tts_attachment(file_input: Any) -> Any:
    """Read and validate only a local card's transient TTS attachment."""

    from ...Character_Chat.Character_Chat_Lib import (
        inspect_character_card_tts_attachment as inspect_attachment,
    )

    return inspect_attachment(file_input)


def import_character_card_with_outcome(db: Any, file_input: Any) -> Any:
    """Return the structured local import outcome used by Personas."""

    from ...Character_Chat.Character_Chat_Lib import (
        import_and_save_character_from_file_with_outcome,
    )

    return import_and_save_character_from_file_with_outcome(db, file_input)


class CCPCharacterHandler:
    """Handles all character-related operations for the Personas screen."""

    def __init__(self, window: "PersonasScreen"):
        """Initialize the character handler.

        Args:
            window: Reference to the parent Personas screen
        """
        self.window = window
        self.app_instance = window.app_instance
        self.current_character_id: Optional[CharacterId] = None
        self.current_character_data: Dict[str, Any] = {}
        self.character_list: List[Dict[str, Any]] = []
        self.pending_image_data: Optional[str] = None
        # TASK-19563: monotonic dispatch counter; see `_apply_loaded_character`.
        self._character_load_generation: int = 0

        logger.debug("CCPCharacterHandler initialized")

    def _current_mode(self) -> str:
        """Resolve the currently selected backend mode, defaulting to local."""
        candidates = (
            getattr(getattr(self.window, "state", None), "runtime_backend", None),
            getattr(self.window, "runtime_backend", None),
            getattr(self.app_instance, "runtime_backend", None),
            getattr(self.app_instance, "current_runtime_backend", None),
        )
        for candidate in candidates:
            if candidate in {"local", "server"}:
                return candidate
        return "local"

    def _notify(self, message: str, severity: str = "warning") -> None:
        """Surface a notification when CCP execution helpers cannot complete.

        Literal text (TASK-34400): messages quote server and exception text.
        """
        notifier = getattr(self.window, "notify", None)
        if callable(notifier):
            notifier(message, severity=severity, markup=False)

    def _call_from_thread(self, callback: Any, *args: Any) -> Any:
        """Schedule a callback on Textual's main thread from a handler worker."""
        call_from_thread = getattr(self.window, "call_from_thread", None)
        if callable(call_from_thread):
            return call_from_thread(callback, *args)
        return self.window.app.call_from_thread(callback, *args)

    def _current_chat_id(self, chat_id: Optional[str] = None) -> str:
        """Resolve the active chat identifier for chat-scoped execution helpers."""
        candidates = (
            chat_id,
            getattr(
                getattr(self.window, "state", None), "selected_conversation_id", None
            ),
            getattr(
                getattr(self.window, "conversation_handler", None),
                "current_conversation_id",
                None,
            ),
        )
        for candidate in candidates:
            if candidate not in {None, ""}:
                return str(candidate)
        raise ValueError("Select a conversation first.")

    async def list_chat_greetings(
        self, chat_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """List server chat greetings for the active CCP conversation."""
        service = getattr(self.app_instance, "character_persona_scope_service", None)
        if service is None or not hasattr(service, "list_chat_greetings"):
            self._notify(
                "Chat greeting execution support is not available in the current backend."
            )
            return {}

        try:
            return await service.list_chat_greetings(
                self._current_chat_id(chat_id),
                mode=self._current_mode(),
            )
        except ValueError as exc:
            logger.warning("Chat greetings unavailable: {}", exc)
            self._notify(str(exc))
            return {}
        except Exception:
            logger.opt(exception=True).error("Error loading chat greetings")
            self._notify("Failed to load chat greetings.", severity="error")
            return {}

    async def select_chat_greeting(
        self, index: int, chat_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Select a greeting for the active CCP conversation."""
        service = getattr(self.app_instance, "character_persona_scope_service", None)
        if service is None or not hasattr(service, "select_chat_greeting"):
            self._notify(
                "Chat greeting execution support is not available in the current backend."
            )
            return {}

        try:
            return await service.select_chat_greeting(
                self._current_chat_id(chat_id),
                index,
                mode=self._current_mode(),
            )
        except ValueError as exc:
            logger.warning("Chat greeting selection unavailable: {}", exc)
            self._notify(str(exc))
            return {}
        except Exception:
            logger.opt(exception=True).error("Error selecting chat greeting")
            self._notify("Failed to select chat greeting.", severity="error")
            return {}

    async def list_chat_presets(self) -> Dict[str, Any]:
        """List server chat prompt presets available to CCP execution."""
        service = getattr(self.app_instance, "character_persona_scope_service", None)
        if service is None or not hasattr(service, "list_chat_presets"):
            self._notify(
                "Chat preset execution support is not available in the current backend."
            )
            return {}

        try:
            return await service.list_chat_presets(mode=self._current_mode())
        except ValueError as exc:
            logger.warning("Chat presets unavailable: {}", exc)
            self._notify(str(exc))
            return {}
        except Exception:
            logger.opt(exception=True).error("Error loading chat presets")
            self._notify("Failed to load chat presets.", severity="error")
            return {}

    async def create_chat_preset(self, request_data: Any) -> Dict[str, Any]:
        """Create a server chat prompt preset through the shared scope service."""
        service = getattr(self.app_instance, "character_persona_scope_service", None)
        if service is None or not hasattr(service, "create_chat_preset"):
            self._notify(
                "Chat preset execution support is not available in the current backend."
            )
            return {}

        try:
            return await service.create_chat_preset(
                request_data, mode=self._current_mode()
            )
        except ValueError as exc:
            logger.warning("Chat preset creation unavailable: {}", exc)
            self._notify(str(exc))
            return {}
        except Exception:
            logger.opt(exception=True).error("Error creating chat preset")
            self._notify("Failed to create chat preset.", severity="error")
            return {}

    async def update_chat_preset(
        self, preset_id: str, request_data: Any
    ) -> Dict[str, Any]:
        """Update a server chat prompt preset through the shared scope service."""
        service = getattr(self.app_instance, "character_persona_scope_service", None)
        if service is None or not hasattr(service, "update_chat_preset"):
            self._notify(
                "Chat preset execution support is not available in the current backend."
            )
            return {}

        try:
            return await service.update_chat_preset(
                preset_id,
                request_data,
                mode=self._current_mode(),
            )
        except ValueError as exc:
            logger.warning("Chat preset update unavailable: {}", exc)
            self._notify(str(exc))
            return {}
        except Exception:
            logger.opt(exception=True).error("Error updating chat preset")
            self._notify("Failed to update chat preset.", severity="error")
            return {}

    async def delete_chat_preset(self, preset_id: str) -> Dict[str, Any]:
        """Delete a server chat prompt preset through the shared scope service."""
        service = getattr(self.app_instance, "character_persona_scope_service", None)
        if service is None or not hasattr(service, "delete_chat_preset"):
            self._notify(
                "Chat preset execution support is not available in the current backend."
            )
            return {}

        try:
            return await service.delete_chat_preset(
                preset_id, mode=self._current_mode()
            )
        except ValueError as exc:
            logger.warning("Chat preset delete unavailable: {}", exc)
            self._notify(str(exc))
            return {}
        except Exception:
            logger.opt(exception=True).error("Error deleting chat preset")
            self._notify("Failed to delete chat preset.", severity="error")
            return {}

    async def refresh_character_list(self) -> None:
        """Refresh the character select dropdown."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        try:
            # Off the loop (TASK-1320): `fetch_all_characters()` is a blocking
            # read of the entire character library. Awaited from a screen mount
            # it froze the whole app; every other caller of this method was
            # stalling the loop for the same read.
            self.character_list = await asyncio.to_thread(
                run_finite_local_worker,
                fetch_all_characters, self.window._character_db()
            )
            options = [
                (
                    Text(
                        sanitize_character_display_label(
                            char.get("name", "Unnamed"),
                            max_characters=_OPTION_LABEL_MAX_CHARACTERS,
                        )
                    ),
                    str(char.get("id")),
                )
                for char in self.character_list
            ]

            try:
                character_select = self.window.query_one(
                    "#conv-char-character-select", Select
                )
                character_select.set_options(options)
            except Exception:
                logger.debug(
                    "Legacy character Select not mounted; using destination-native list."
                )

            refresh_destination_list = getattr(
                self.window, "refresh_character_library_list", None
            )
            if callable(refresh_destination_list):
                await refresh_destination_list(self.character_list)

            logger.info(f"Refreshed character list with {len(options)} characters")

        except Exception as e:
            logger.opt(exception=True).error(f"Error refreshing character list: {e}")

    async def handle_load_character(self) -> None:
        """Load the selected character."""
        try:
            character_select = self.window.query_one(
                "#conv-char-character-select", Select
            )

            if character_select.value:
                character_id = str(character_select.value)
                await self.load_character(character_id)
            else:
                logger.warning("No character selected to load")

        except Exception as e:
            logger.opt(exception=True).error(f"Error loading selected character: {e}")

    async def load_character(self, character_id: CharacterId) -> None:
        """Load a character and display the card (async wrapper).

        Args:
            character_id: The ID of the character to load
        """
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        logger.info(f"Starting character load for {character_id}")

        self._character_load_generation += 1

        # Run the sync database operation in a worker thread
        self.window.run_worker(
            partial(
                run_finite_local_worker,
                self._load_character_sync,
                character_id,
                self._character_load_generation,
            ),
            thread=True,
            exclusive=True,
            group="ccp-load-character",
            name=f"load_character_{character_id}",
        )

    def _load_character_sync(
        self, character_id: CharacterId, generation: Optional[int] = None
    ) -> None:
        """Sync method to load character data in a worker thread.

        Args:
            character_id: The ID of the character to load
            generation: The dispatch generation this read belongs to; a
                superseded generation is discarded when it arrives.
        """
        logger.info(f"Loading character {character_id}")

        try:
            card_data = fetch_character_by_id(self.window._character_db(), character_id)

            if card_data:
                # Everything that mutates handler state or the UI happens on
                # the event loop, behind the generation check.
                self._call_from_thread(
                    self._apply_loaded_character, generation, character_id, card_data
                )
            else:
                logger.error(f"Failed to load character {character_id}")

        except Exception as e:
            logger.opt(exception=True).error(
                f"Error loading character {character_id}: {e}"
            )

    def _apply_loaded_character(
        self,
        generation: Optional[int],
        character_id: CharacterId,
        card_data: Dict[str, Any],
    ) -> None:
        """Display a loaded character only while it is still the current one.

        TASK-19563: selecting characters quickly dispatches one *thread* worker
        per selection, and `Worker.cancel()` does not stop a thread worker --
        its body finishes in the executor and its `call_from_thread` callbacks
        still land. Without this arrival-time check the slower of two reads can
        win and render a superseded character card. This is display corruption
        only; the modern save path carries its own generation guard, so stored
        data is not at risk.
        """
        if generation is not None and generation != self._character_load_generation:
            logger.debug(
                "Dropping superseded CCP character load "
                f"(generation {generation} != {self._character_load_generation})"
            )
            return

        self.current_character_id = character_id
        self.current_character_data = card_data

        self.window.post_message(CharacterMessage.Loaded(character_id, card_data))

        self._display_character_card()

        logger.info(f"Character {character_id} loaded successfully")

    def _display_character_card(self) -> None:
        """Display character card in the UI."""
        try:
            if not self.current_character_data:
                return

            data = self.current_character_data

            try:
                card_widget = self.window.query_one("#ccp-character-card-view")
                if hasattr(card_widget, "load_character"):
                    card_widget.load_character(data)
                    logger.debug("Displayed character card")
                    return
            except Exception as e:
                logger.warning(f"Could not use character card widget loader: {e}")

            # Update all the character card display fields
            self._update_field("#ccp-card-name-display", data.get("name", "N/A"))
            self._update_textarea(
                "#ccp-card-description-display", data.get("description", "")
            )
            self._update_textarea(
                "#ccp-card-personality-display", data.get("personality", "")
            )
            self._update_textarea(
                "#ccp-card-scenario-display", data.get("scenario", "")
            )
            self._update_textarea(
                "#ccp-card-first-message-display", data.get("first_message", "")
            )

            # V2 fields
            self._update_textarea(
                "#ccp-card-creator-notes-display", data.get("creator_notes", "")
            )
            self._update_textarea(
                "#ccp-card-system-prompt-display", data.get("system_prompt", "")
            )
            self._update_textarea(
                "#ccp-card-post-history-instructions-display",
                data.get("post_history_instructions", ""),
            )

            # Handle alternate greetings
            alternate_greetings = sanitize_character_display_items(
                data.get("alternate_greetings"),
                max_items=_COLLECTION_MAX_ITEMS,
                max_item_characters=_COLLECTION_ITEM_MAX_CHARACTERS,
                max_total_characters=_COLLECTION_TOTAL_MAX_CHARACTERS,
            )
            self._update_textarea(
                "#ccp-card-alternate-greetings-display",
                "\n".join(alternate_greetings),
            )

            # Handle tags
            tags = sanitize_character_display_items(
                data.get("tags"),
                max_items=_COLLECTION_MAX_ITEMS,
                max_item_characters=_COLLECTION_ITEM_MAX_CHARACTERS,
                max_total_characters=_STATIC_FIELD_MAX_CHARACTERS,
                single_line=True,
            )
            self._update_field(
                "#ccp-card-tags-display", ", ".join(tags) if tags else "None"
            )

            # Other metadata
            self._update_field("#ccp-card-creator-display", data.get("creator", "N/A"))
            self._update_field(
                "#ccp-card-version-display", data.get("character_version", "N/A")
            )

            # Keywords
            keywords = sanitize_character_display_items(
                data.get("keywords"),
                max_items=_COLLECTION_MAX_ITEMS,
                max_item_characters=_COLLECTION_ITEM_MAX_CHARACTERS,
                max_total_characters=_STATIC_FIELD_MAX_CHARACTERS,
                single_line=True,
            )
            self._update_field(
                "#ccp-card-keywords-display",
                ", ".join(keywords) if keywords else "None",
            )

            # Handle image display
            self._display_character_image(data)

            logger.debug("Displayed character card")

        except Exception as e:
            logger.opt(exception=True).error(f"Error displaying character card: {e}")

    def _update_field(self, selector: str, value: object) -> None:
        """Update a Static field."""
        try:
            widget = self.window.query_one(selector, Static)
            display_text = sanitize_character_display_text(
                value,
                max_characters=_STATIC_FIELD_MAX_CHARACTERS,
            )
            widget.update(Text(display_text))
        except Exception as e:
            logger.warning(f"Could not update field {selector}: {e}")

    def _update_textarea(self, selector: str, value: object) -> None:
        """Update a TextArea field."""
        try:
            widget = self.window.query_one(selector, TextArea)
            widget.text = sanitize_character_display_text(
                value,
                max_characters=_READ_ONLY_TEXT_MAX_CHARACTERS,
            )
        except Exception as e:
            logger.warning(f"Could not update textarea {selector}: {e}")

    def _display_character_image(self, data: Dict[str, Any]) -> None:
        """Display character image if available."""
        try:
            image_placeholder = self.window.query_one(
                "#ccp-card-image-placeholder", Static
            )

            # Check for base64 image data
            if data.get("image"):
                # In a real implementation, we'd render the image
                # For now, just indicate an image is present
                image_placeholder.update(Text("📷 Character Image"))
            elif data.get("avatar"):
                # URL to avatar
                avatar = sanitize_character_display_text(
                    data["avatar"], max_characters=50
                )
                image_placeholder.update(Text(f"🔗 Avatar: {avatar}..."))
            else:
                image_placeholder.update(Text("No image"))

        except Exception as e:
            logger.warning(f"Could not display character image: {e}")

    async def handle_edit_character(self) -> None:
        """Switch to character editor view."""
        if not self.current_character_data:
            logger.warning("No character loaded to edit")
            return

        try:
            # Populate editor fields
            self._populate_editor_fields()

        except Exception as e:
            logger.opt(exception=True).error(
                f"Error switching to character editor: {e}"
            )

    def _populate_editor_fields(self) -> None:
        """Populate the character editor fields with current data."""
        try:
            data = self.current_character_data

            try:
                editor_widget = self.window.query_one("#ccp-character-editor-view")
                if hasattr(editor_widget, "load_character"):
                    editor_widget.load_character(data)
                    return
            except Exception as e:
                logger.warning(f"Could not use character editor widget loader: {e}")

            # Basic fields
            self._set_input_value("#ccp-editor-char-name-input", data.get("name", ""))
            self._set_textarea_value(
                "#ccp-editor-char-description-textarea", data.get("description", "")
            )
            self._set_textarea_value(
                "#ccp-editor-char-personality-textarea", data.get("personality", "")
            )
            self._set_textarea_value(
                "#ccp-editor-char-scenario-textarea", data.get("scenario", "")
            )
            self._set_textarea_value(
                "#ccp-editor-char-first-message-textarea", data.get("first_message", "")
            )

            # Keywords
            keywords = data.get("keywords", [])
            self._set_textarea_value(
                "#ccp-editor-char-keywords-textarea", ", ".join(keywords)
            )

            # V2 fields
            self._set_textarea_value(
                "#ccp-editor-char-creator-notes-textarea", data.get("creator_notes", "")
            )
            self._set_textarea_value(
                "#ccp-editor-char-system-prompt-textarea", data.get("system_prompt", "")
            )
            self._set_textarea_value(
                "#ccp-editor-char-post-history-instructions-textarea",
                data.get("post_history_instructions", ""),
            )

            # Alternate greetings
            alternate_greetings = data.get("alternate_greetings", [])
            self._set_textarea_value(
                "#ccp-editor-char-alternate-greetings-textarea",
                "\n".join(alternate_greetings),
            )

            # Tags
            tags = data.get("tags", [])
            self._set_input_value("#ccp-editor-char-tags-input", ", ".join(tags))

            # Metadata
            self._set_input_value(
                "#ccp-editor-char-creator-input", data.get("creator", "")
            )
            self._set_input_value(
                "#ccp-editor-char-version-input", data.get("character_version", "")
            )

            # Avatar URL
            self._set_input_value(
                "#ccp-editor-char-avatar-input", data.get("avatar", "")
            )

        except Exception as e:
            logger.opt(exception=True).error(f"Error populating editor fields: {e}")

    def _set_input_value(self, selector: str, value: str) -> None:
        """Set an Input widget's value."""
        try:
            widget = self.window.query_one(selector, Input)
            widget.value = value
        except Exception as e:
            logger.warning(f"Could not set input {selector}: {e}")

    def _set_textarea_value(self, selector: str, value: str) -> None:
        """Set a TextArea widget's value."""
        try:
            widget = self.window.query_one(selector, TextArea)
            widget.text = value
        except Exception as e:
            logger.warning(f"Could not set textarea {selector}: {e}")

    async def handle_save_character(self) -> None:
        """Save the character from editor."""
        try:
            # Gather all field values
            character_data = self._gather_editor_data()
            await self.save_character_data(character_data)

        except Exception as e:
            logger.opt(exception=True).error(f"Error saving character: {e}")

    async def save_character_data(self, character_data: Dict[str, Any]) -> None:
        """Save character data from the current editor widget."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        try:
            if self.current_character_id:
                # Update existing character
                self.window.run_worker(
                    partial(
                        run_finite_local_worker,
                        self._update_character,
                        self.current_character_id,
                        character_data,
                    ),
                    thread=True,
                    exclusive=True,
                    group="ccp-update-character",
                    name=f"update_character_{self.current_character_id}",
                )
            else:
                # Create new character
                self.window.run_worker(
                    partial(
                        run_finite_local_worker, self._create_character, character_data
                    ),
                    thread=True,
                    exclusive=True,
                    group="ccp-create-character",
                    name="create_character",
                )

        except Exception as e:
            logger.opt(exception=True).error(f"Error saving character: {e}")

    def _gather_editor_data(self) -> Dict[str, Any]:
        """Gather all data from the editor fields."""
        data = {}

        try:
            try:
                editor_widget = self.window.query_one("#ccp-character-editor-view")
                if hasattr(editor_widget, "get_character_data"):
                    return editor_widget.get_character_data()
            except Exception as e:
                logger.warning(
                    f"Could not gather data from character editor widget: {e}"
                )

            # Basic fields
            data["name"] = self.window.query_one(
                "#ccp-editor-char-name-input", Input
            ).value
            data["description"] = self.window.query_one(
                "#ccp-editor-char-description-textarea", TextArea
            ).text
            data["personality"] = self.window.query_one(
                "#ccp-editor-char-personality-textarea", TextArea
            ).text
            data["scenario"] = self.window.query_one(
                "#ccp-editor-char-scenario-textarea", TextArea
            ).text
            data["first_message"] = self.window.query_one(
                "#ccp-editor-char-first-message-textarea", TextArea
            ).text

            # Keywords
            keywords_text = self.window.query_one(
                "#ccp-editor-char-keywords-textarea", TextArea
            ).text
            data["keywords"] = [
                k.strip() for k in keywords_text.split(",") if k.strip()
            ]

            # V2 fields
            data["creator_notes"] = self.window.query_one(
                "#ccp-editor-char-creator-notes-textarea", TextArea
            ).text
            data["system_prompt"] = self.window.query_one(
                "#ccp-editor-char-system-prompt-textarea", TextArea
            ).text
            data["post_history_instructions"] = self.window.query_one(
                "#ccp-editor-char-post-history-instructions-textarea", TextArea
            ).text

            # Alternate greetings
            greetings_text = self.window.query_one(
                "#ccp-editor-char-alternate-greetings-textarea", TextArea
            ).text
            data["alternate_greetings"] = [
                g.strip() for g in greetings_text.split("\n") if g.strip()
            ]

            # Tags
            tags_text = self.window.query_one(
                "#ccp-editor-char-tags-input", Input
            ).value
            data["tags"] = [t.strip() for t in tags_text.split(",") if t.strip()]

            # Metadata
            data["creator"] = self.window.query_one(
                "#ccp-editor-char-creator-input", Input
            ).value
            data["character_version"] = self.window.query_one(
                "#ccp-editor-char-version-input", Input
            ).value

            # Avatar URL
            data["avatar"] = self.window.query_one(
                "#ccp-editor-char-avatar-input", Input
            ).value

            # Include pending image data if available
            if self.pending_image_data:
                data["image"] = self.pending_image_data

        except Exception as e:
            logger.opt(exception=True).error(f"Error gathering editor data: {e}")

        return data

    def _update_character(
        self,
        character_id: Union[CharacterId, Dict[str, Any]],
        data: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Update an existing character (sync worker method)."""
        if data is None and isinstance(character_id, dict):
            data = character_id
            character_id = self.current_character_id

        if data is None or character_id is None:
            logger.error("Cannot update character without both ID and data")
            return

        try:
            success = update_character(self.window._character_db(), character_id, data)

            if success:
                logger.info(f"Updated character {character_id}")
                updated_data = dict(self.current_character_data)
                updated_data.update(data)
                self.current_character_data = updated_data

                # Post update message from worker thread
                self._call_from_thread(
                    self.window.post_message,
                    CharacterMessage.Updated(character_id, updated_data),
                )

                # Refresh the character list on main thread
                self._call_from_thread(self.refresh_character_list)
            else:
                logger.error(f"Failed to update character {character_id}")

        except Exception as e:
            from ...DB.ChaChaNotes_DB import ConflictError

            if isinstance(e, ConflictError):
                logger.warning("Version conflict updating character (category=conflict).")
                self._call_from_thread(
                    self._notify,
                    "Character was modified elsewhere. Reload and try again.",
                    "error",
                )
            else:
                logger.opt(exception=True).error(f"Error updating character: {e}")

    def _create_character(self, data: Dict[str, Any]) -> None:
        """Create a new character (sync worker method)."""
        try:
            character_id = create_character(self.window._character_db(), data)

            if character_id:
                logger.info(f"Created new character with ID {character_id}")

                # Post creation message from worker thread
                self._call_from_thread(
                    self.window.post_message,
                    CharacterMessage.Created(character_id, data.get("name", ""), data),
                )

                # Refresh the character list on main thread
                self._call_from_thread(self.refresh_character_list)

                # Set as current character
                self.current_character_id = character_id
                self.current_character_data = data
            else:
                logger.error("Failed to create new character")

        except Exception as e:
            logger.opt(exception=True).error(f"Error creating character: {e}")

    async def handle_delete_character(self) -> None:
        """Delete the current character."""
        if not self.current_character_id:
            logger.warning("No character selected to delete")
            return

        try:
            from ...Character_Chat.Character_Chat_Lib import delete_character_card

            success = delete_character_card(self.current_character_id)

            if success:
                logger.info(f"Deleted character {self.current_character_id}")

                # Post deletion message
                self.window.post_message(
                    CharacterMessage.Deleted(self.current_character_id)
                )

                # Clear current character
                self.current_character_id = None
                self.current_character_data = {}

                # Refresh the character list
                await self.refresh_character_list()
            else:
                logger.error(f"Failed to delete character {self.current_character_id}")

        except Exception as e:
            logger.opt(exception=True).error(f"Error deleting character: {e}")

    async def handle_import(self) -> None:
        """Handle import request - prompts for file selection."""
        from ...Widgets.enhanced_file_picker import EnhancedFileOpen, Filters

        try:
            # Create filters for character card files
            # Filters need callable testers; glob strings crash the picker.
            # import_and_save_character_from_file extracts embedded card JSON
            # from both .png and .webp images (task-431 AC#1) - keep this
            # route's "Character Cards" default in sync with that.
            filters = Filters(
                (
                    "Character Cards",
                    lambda p: (
                        p.suffix.lower() in (".json", ".png", ".webp", ".yaml", ".yml")
                    ),
                ),
                ("JSON Files", lambda p: p.suffix.lower() == ".json"),
                (
                    "PNG Files (with embedded data)",
                    lambda p: p.suffix.lower() == ".png",
                ),
                (
                    "WEBP Files (with embedded data)",
                    lambda p: p.suffix.lower() == ".webp",
                ),
                ("YAML Files", lambda p: p.suffix.lower() in (".yaml", ".yml")),
                ("All Files", lambda p: True),
            )

            # Create and show the file picker
            picker = EnhancedFileOpen(
                title="Import Character Card",
                filters=filters,
                context="character_import",
                select_button="Import",
            )

            # Push the file picker screen
            file_path = await self.window.app.push_screen_wait(picker)

            if file_path:
                await self.handle_import_character(str(file_path))
        except Exception as e:
            logger.error(f"Error showing file picker: {e}")

    async def handle_import_character(self, file_path: str) -> None:
        """Import a character card from file.

        Args:
            file_path: Path to the character card file
        """
        try:
            character_id = import_character_card(self.window._character_db(), file_path)

            if character_id:
                logger.info(f"Imported character from {file_path}")

                # Refresh the character list
                await self.refresh_character_list()

                # Load the imported character
                await self.load_character(character_id)
            else:
                logger.error(f"Failed to import character from {file_path}")

        except Exception as e:
            logger.opt(exception=True).error(f"Error importing character: {e}")

    async def handle_generate_field(self, field_name: str) -> None:
        """Generate a character field using AI.

        Args:
            field_name: Name of the field to generate
        """
        try:
            # Gather context for generation
            context = self._gather_editor_data()

            # Post message to trigger generation
            self.window.post_message(
                CharacterMessage.GenerateFieldRequested(field_name, context)
            )

            # The actual generation would be handled by the app or a dedicated AI handler
            logger.info(f"Requested AI generation for field: {field_name}")

        except Exception as e:
            logger.opt(exception=True).error(f"Error requesting field generation: {e}")
