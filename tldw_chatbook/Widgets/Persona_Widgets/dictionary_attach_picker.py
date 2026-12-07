"""A small modal for picking a conversation to attach a dictionary to (Roleplay P1e).

Distinct from ``ConversationSelectionDialog`` (a TTS dialog that int-casts ids);
this one delegates to ``ConversationAttachPicker`` so both share safe modal
dismissal, Enter-to-attach, empty states, and dialog button layout while
preserving the ``DictionaryAttachPicker`` export and DOM IDs.
"""

from __future__ import annotations

from .conversation_attach_picker import (
    SEARCH_DEBOUNCE_SECONDS as SEARCH_DEBOUNCE_SECONDS,
    ConversationAttachPicker,
)


class DictionaryAttachPicker(ConversationAttachPicker):
    """Pick one conversation (by string id) to attach the current dictionary to.

    Args:
        conversations: ``{"conversation_id": str, "title": str}`` rows to choose from.
    """

    SAFE_MODAL_CONTENT = "#dictionary-attach-dialog"

    _DIALOG_ID = "dictionary-attach-dialog"
    _BODY_CLASS = "dictionary-attach-body"
    _SEARCH_ID = "dict-attach-search"
    _LIST_ID = "dict-attach-list"
    _EMPTY_ID = "dict-attach-empty"
    _ACTIONS_ID = "dict-attach-actions"
    _CONFIRM_ID = "dict-attach-confirm"
    _CANCEL_ID = "dict-attach-cancel"

    DEFAULT_CSS = """
    $ds-grid-line: $tldw-boundary;
    DictionaryAttachPicker { align: center middle; }
    DictionaryAttachPicker > Vertical {
        width: 60%; max-width: 80; height: auto; max-height: 80%;
        padding: 1 2; border: round $ds-grid-line;
    }
    DictionaryAttachPicker #dict-attach-list { height: auto; max-height: 16; }
    DictionaryAttachPicker #dict-attach-empty { height: auto; padding: 1 0; color: $text-muted; }
    """


__all__ = ["DictionaryAttachPicker"]
