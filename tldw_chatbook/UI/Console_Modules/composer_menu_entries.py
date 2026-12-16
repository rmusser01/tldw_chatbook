"""Pure grouped entry builder and action constants for ConsoleCommandDrawer (ADR-376 Task 9)."""

from __future__ import annotations

from dataclasses import dataclass

from tldw_chatbook.Chat.console_ephemeral import (
    ACTION_SAVE_CHAT,
    SAVE_CHAT_ENABLES_CAPTURE_LABEL,
    SAVE_CHAT_LABEL,
    blocked_reason,
)
from tldw_chatbook.Widgets.glyph_fallback import resolve_chrome_glyphs, resolve_glyph

#: Action ids returned by the command drawer / legacy composer menu.
#: Stable strings, not indexes: screen dispatch and tests pin these.
ACTION_GENERATE_IMAGE = "generate-image"
ACTION_GENERATE_CAPTION = "generate-caption"
ACTION_GENERATE_VIDEO = "generate-video"
ACTION_IMPERSONATE = "impersonate"
ACTION_BUDDY = "buddy"
ACTION_ATTACH_CONTEXT = "attach-context"
ACTION_PASTE_IMAGE = "paste-image"
ACTION_SEARCH_LIBRARY = "search-library"
ACTION_LIBRARY_ACCESS = "library-access"
ACTION_SAVE_CHATBOOK = "save-chatbook"
ACTION_SIDE_QUESTION = "side-question"
ACTION_PROMPTS = "prompts"
ACTION_IMPROVE_CURRENT_DRAFT = "improve-current-draft"
ACTION_SAVE_PROMPT_DRAFT = "save-prompt-draft"
ACTION_UNDO_PROMPT_IMPROVEMENT = "undo-prompt-improvement"
ACTION_DICTATE = "dictate"
ACTION_TOGGLE_AUTO_SPEAK = "toggle-auto-speak"
ACTION_TOGGLE_HANDS_FREE = "toggle-hands-free"


@dataclass(frozen=True)
class ComposerMenuEntry:
    """One row in the composer command drawer / menu."""

    action_id: str
    label: str
    description: str
    enabled: bool = True
    group: str = "Actions"
    shortcut: str = ""
    search_aliases: tuple[str, ...] = ()


def build_composer_menu_entries(
    *,
    attachment_kind: str = "none",
    ephemeral: bool = False,
    can_save_chatbook: bool = False,
    draft_available: bool = False,
    improvement_undo_available: bool = False,
    save_enables_capture: bool | None = None,
    next_send_capture: bool | None = None,
    mixin_count: int | None = 0,
    voice_folded: bool = False,
    dictation_state: str = "idle",
    auto_speak_enabled: bool = False,
    auto_speak_paused: bool = False,
    hands_free_active: bool = False,
    hands_free_starting: bool = False,
) -> tuple[ComposerMenuEntry, ...]:
    """Build grouped drawer entries for the current Console composer state.

    Follows Spec §6 / ADR-210 Step 7 grouped information architecture:
    ``Add``, ``Draft``, ``Create``, ``Roleplay``, ``Chat & Authority``, and
    conditional ``Voice`` when voice controls are folded at narrow widths or
    in Raw CLI mode.

    Unavailable entries stay visible and disabled with an explicit reason
    (including ``Improve current draft…`` and ``Save draft to shelf…`` when
    the draft is empty). The single exception is ``Save chat``, which appears
    only in a temporary conversation.
    """
    caption_reason = {
        "image": "Caption the attached image",
        "other": "Attached file is not an image",
        "none": "Attach an image first",
    }.get(attachment_kind, "Attach an image first")
    image_blocked = blocked_reason(ACTION_GENERATE_IMAGE, ephemeral=ephemeral)
    video_blocked = blocked_reason(ACTION_GENERATE_VIDEO, ephemeral=ephemeral)
    chatbook_blocked = blocked_reason(ACTION_SAVE_CHATBOOK, ephemeral=ephemeral)
    chatbook_reason = chatbook_blocked or (
        "Open the available Chatbook artifact in Artifacts"
        if can_save_chatbook
        else "No Chatbook artifact is available to save yet"
    )
    dot = resolve_glyph("·")
    ellipsis = resolve_glyph("…")

    add_entries = (
        ComposerMenuEntry(
            ACTION_ATTACH_CONTEXT,
            f"Attach file{ellipsis}",
            "Attach a file to the draft",
            group="Add",
            search_aliases=("file", "upload", "attach", "image", "img", "pdf"),
        ),
        ComposerMenuEntry(
            ACTION_PASTE_IMAGE,
            "Paste image",
            "Paste an image from the clipboard into the draft",
            group="Add",
            shortcut="Alt+V",
            search_aliases=("clipboard", "img", "screenshot", "paste"),
        ),
        ComposerMenuEntry(
            ACTION_SEARCH_LIBRARY,
            f"Search Library{ellipsis}",
            "Search Library notes and media for one-shot context",
            group="Add",
            shortcut="/library",
            search_aliases=("library", "rag", "search", "notes", "evidence"),
        ),
    )

    draft_entries: tuple[ComposerMenuEntry, ...] = (
        ComposerMenuEntry(
            ACTION_IMPROVE_CURRENT_DRAFT,
            f"Improve current draft{ellipsis}",
            (
                "Improve the unsent message with the current provider and model"
                if draft_available
                else "Type a draft first"
            ),
            enabled=bool(draft_available),
            group="Draft",
            search_aliases=("improve", "rewrite", "polish", "draft"),
        ),
        ComposerMenuEntry(
            ACTION_PROMPTS,
            (
                f"Prompts {dot} {mixin_count} mix-ins{ellipsis}"
                if mixin_count is not None
                else f"Prompts {dot} choices unavailable{ellipsis}"
            ),
            "Browse saved Prompts and Recipes; manage enabled mix-ins for this chat",
            group="Draft",
            shortcut="/prompt",
            search_aliases=("prompt", "recipe", "mixin", "template"),
        ),
        ComposerMenuEntry(
            ACTION_SAVE_PROMPT_DRAFT,
            f"Save draft to shelf{ellipsis}",
            (
                "Save the unsent message without sending it"
                if draft_available
                else "Type a draft first"
            ),
            enabled=bool(draft_available),
            group="Draft",
            search_aliases=("save", "shelf", "draft", "prompt"),
        ),
        *(
            (
                ComposerMenuEntry(
                    ACTION_UNDO_PROMPT_IMPROVEMENT,
                    "Undo Prompt change",
                    "Restore the draft captured before the latest Prompt change.",
                    group="Draft",
                    search_aliases=("undo", "revert", "prompt", "improvement"),
                ),
            )
            if improvement_undo_available
            else ()
        ),
    )

    create_entries = (
        ComposerMenuEntry(
            ACTION_GENERATE_IMAGE,
            f"Generate Image{ellipsis}",
            resolve_chrome_glyphs(image_blocked)
            if image_blocked
            else "Build a /generate-image command",
            enabled=image_blocked is None,
            group="Create",
            shortcut="/generate-image",
            search_aliases=("img", "image", "draw", "picture"),
        ),
        ComposerMenuEntry(
            ACTION_GENERATE_CAPTION,
            f"Generate Caption{ellipsis}",
            caption_reason,
            enabled=attachment_kind == "image",
            group="Create",
            search_aliases=("img", "caption", "describe"),
        ),
        ComposerMenuEntry(
            ACTION_GENERATE_VIDEO,
            f"Generate Video{ellipsis}",
            resolve_chrome_glyphs(video_blocked)
            if video_blocked
            else "Prepare a /generate-video command",
            enabled=video_blocked is None,
            group="Create",
            shortcut="/generate-video",
            search_aliases=("video", "clip", "movie"),
        ),
    )

    roleplay_entries = (
        ComposerMenuEntry(
            ACTION_IMPERSONATE,
            "Impersonate",
            "Draft your next reply with the current model",
            group="Roleplay",
            search_aliases=("roleplay", "character", "reply"),
        ),
        ComposerMenuEntry(
            ACTION_BUDDY,
            f"Buddy{ellipsis}",
            "Manage Buddy artwork, follow target, and Persona",
            group="Roleplay",
            search_aliases=("persona", "avatar", "character"),
        ),
    )

    save_chat_entry = (
        (
            ComposerMenuEntry(
                ACTION_SAVE_CHAT,
                *_save_chat_copy(save_enables_capture, next_send_capture),
                group="Chat & Authority",
                search_aliases=("save", "temporary", "keep", "capture"),
            ),
        )
        if ephemeral
        else ()
    )

    authority_entries = (
        ComposerMenuEntry(
            ACTION_LIBRARY_ACCESS,
            f"Library access{ellipsis}",
            "View and edit this conversation's Library policy",
            group="Chat & Authority",
            search_aliases=("library", "policy", "permissions", "authority", "rag"),
        ),
        *save_chat_entry,
        ComposerMenuEntry(
            ACTION_SAVE_CHATBOOK,
            f"Save as Chatbook{ellipsis}",
            resolve_chrome_glyphs(chatbook_reason),
            enabled=chatbook_blocked is None and can_save_chatbook,
            group="Chat & Authority",
            search_aliases=("chatbook", "export", "artifact", "save"),
        ),
        ComposerMenuEntry(
            ACTION_SIDE_QUESTION,
            f"Ask a side question{ellipsis}",
            "Ask about this conversation while the main reply continues",
            group="Chat & Authority",
            search_aliases=("side", "question", "btw", "parallel", "chat"),
        ),
    )

    entries: tuple[ComposerMenuEntry, ...] = (
        *add_entries,
        *draft_entries,
        *create_entries,
        *roleplay_entries,
        *authority_entries,
    )

    if voice_folded:
        dictate_label = {
            "starting": "Cancel dictation",
            "recording": "Stop dictating",
            "transcribing": f"Transcribing{ellipsis}",
        }.get(dictation_state, "Start dictation")
        speak_word = (
            "Paused"
            if (auto_speak_enabled and auto_speak_paused)
            else ("On" if auto_speak_enabled else "Off")
        )
        hf_word = (
            f"Starting{ellipsis}"
            if hands_free_starting
            else ("On" if hands_free_active else "Off")
        )
        entries = (
            *entries,
            ComposerMenuEntry(
                ACTION_DICTATE,
                dictate_label,
                "Start or stop one-shot speech dictation into the draft.",
                enabled=dictation_state != "transcribing",
                group="Voice",
                search_aliases=("mic", "voice", "dictate", "speech"),
            ),
            ComposerMenuEntry(
                ACTION_TOGGLE_AUTO_SPEAK,
                f"Speak replies: {speak_word}",
                "Toggle automatic spoken replies for this conversation.",
                group="Voice",
                search_aliases=("tts", "voice", "speak", "audio"),
            ),
            ComposerMenuEntry(
                ACTION_TOGGLE_HANDS_FREE,
                f"Hands-free: {hf_word}",
                "Toggle hands-free voice conversation loop (Ctrl+Shift+H).",
                group="Voice",
                shortcut="Ctrl+Shift+H",
                search_aliases=("voice", "hands-free", "conversation"),
            ),
        )
    return entries


def _save_chat_copy(
    save_enables_capture: bool | None, next_send_capture: bool | None
) -> tuple[str, str]:
    """Return the Save chat row's label and hint: what saving will do."""
    if save_enables_capture is None:
        return SAVE_CHAT_LABEL, "Not saved locally"
    label = SAVE_CHAT_ENABLES_CAPTURE_LABEL if save_enables_capture else SAVE_CHAT_LABEL
    if next_send_capture is None or next_send_capture == save_enables_capture:
        hint = (
            "Not saved locally; records no traces until saved"
            if save_enables_capture
            else "Not saved locally; saving keeps traces off"
        )
    elif next_send_capture:
        hint = "Not saved locally; once saved, only your next send is traced"
    else:
        hint = "Not saved locally; once saved, traces start after your next send"
    return label, hint
