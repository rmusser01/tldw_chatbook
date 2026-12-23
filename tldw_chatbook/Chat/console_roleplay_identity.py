"""Pure identity and presentation contracts for Console roleplay chats."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
import re
from typing import TYPE_CHECKING
import unicodedata

from rich.cells import cell_len

from tldw_chatbook.Chat.console_chat_models import (
    ConsoleChatMessage,
    ConsoleMessageRole,
)
from tldw_chatbook.Chat.message_metadata import MessageMetadata
from tldw_chatbook.Utils.character_display_text import sanitize_character_display_label

if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatSession
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings

CHAT_DISPLAY_NAME_MAX_CELLS = 48
CHARACTER_SPEAKER_LABEL_MAX_CHARACTERS = 180


class ConsoleTranscriptStyle(str, Enum):
    """Closed vocabulary for Console transcript role coloring."""

    NEUTRAL = "neutral"
    ROLE_ACCENTS = "role_accents"
    IMMERSIVE_RP = "immersive_rp"


DEFAULT_CONSOLE_TRANSCRIPT_STYLE = ConsoleTranscriptStyle.ROLE_ACCENTS


def normalize_console_transcript_style(value: object) -> ConsoleTranscriptStyle:
    """Return a supported transcript style with the expressive safe default.

    Args:
        value: Candidate enum member or string-like transcript style value.

    Returns:
        The matching transcript style, or the default role-accent style when
        the candidate is unsupported or blank.
    """

    if isinstance(value, ConsoleTranscriptStyle):
        return value
    try:
        return ConsoleTranscriptStyle(str(value or "").strip().lower())
    except ValueError:
        return DEFAULT_CONSOLE_TRANSCRIPT_STYLE


class ChatDisplayNameError(ValueError):
    """A human chat display name is unsafe or too wide."""


def normalize_chat_display_name(value: object, *, blank_means_none: bool) -> str | None:
    """Validate and normalize a human-facing Console chat display name.

    Args:
        value: Candidate display name. Only text or ``None`` is accepted.
        blank_means_none: Return ``None`` for an empty value when true;
            otherwise return the neutral ``"User"`` fallback.

    Returns:
        The stripped, validated display name, ``None``, or ``"User"``.

    Raises:
        ChatDisplayNameError: If the value is not text, contains unsafe control
            characters, or exceeds the terminal-cell limit.
    """
    if value is None:
        text = ""
    elif not isinstance(value, str):
        raise ChatDisplayNameError("Display name must be text.")
    else:
        text = value.strip()
    if not text:
        return None if blank_means_none else "User"
    if any(
        unicodedata.category(char) in {"Cc", "Cs"}
        or char in {"\u2028", "\u2029"}
        or (unicodedata.category(char) == "Cf" and char not in {"\u200c", "\u200d"})
        for char in text
    ):
        raise ChatDisplayNameError("Display name cannot contain control characters.")
    if cell_len(text) > CHAT_DISPLAY_NAME_MAX_CELLS:
        raise ChatDisplayNameError("Display name must fit within 48 terminal cells.")
    return text


def effective_user_display_name(override: object, global_default: object) -> str:
    """Return the per-chat, global, or neutral human chat display name."""
    local = normalize_chat_display_name(override, blank_means_none=True)
    if local is not None:
        return local
    return normalize_chat_display_name(global_default, blank_means_none=False) or "User"


def session_assistant_display_name(session: object) -> str | None:
    """Return the session's kind-appropriate assistant display name.

    Character sessions read ``character_name``; persona sessions read
    ``assistant_name`` (ADR-346); anything else has no bound identity.
    Blank values are treated as absent.
    """
    kind = getattr(session, "assistant_kind", None)
    if kind == "character":
        value = getattr(session, "character_name", None)
    elif kind == "persona":
        value = getattr(session, "assistant_name", None)
    else:
        return None
    text = value.strip() if isinstance(value, str) else ""
    return text or None


_TEMPLATE_TOKEN_RE = re.compile(
    r"\{\{user\}\}|\{\{random_user\}\}|<USER>|"
    r"\{\{char\}\}|\{\{character\}\}|\{\{persona\}\}|<CHAR>"
)
_USER_TOKENS = frozenset({"{{user}}", "{{random_user}}", "<USER>"})


def expand_character_template(
    source: str, *, user_name: str, character_name: str
) -> str:
    """Expand trusted character template aliases in one non-recursive pass.

    This is the identity-template expander for both character and persona
    sessions (ADR-346); ``character_name`` carries the persona name for
    persona-kind content.
    """
    def replacement(match: re.Match[str]) -> str:
        return user_name if match.group(0) in _USER_TOKENS else character_name

    return _TEMPLATE_TOKEN_RE.sub(replacement, source)


def resolve_send_system_prompt(
    *,
    identity_name: object,
    identity_template: object,
    user_name_override: object,
    global_default: object,
    fallback: str | None,
) -> str | None:
    """Resolve the system prompt for one send of an identity-bound session.

    Single source of truth for per-send template re-expansion (task-32481,
    task-32484): the controller's bare-selection path and the production
    provider-selection path both route through here. A named identity session
    (persona or character) with a trusted non-blank template sends a FRESH
    expansion against the CURRENT effective display name rather than the
    settings snapshot, which can lag an identity change. Anything else --
    template-less sessions, name-unresolved resumes, generic sessions --
    keeps ``fallback`` (the settings-derived or base prompt). Callers pass
    the kind-appropriate name/template for the session's bound kind.
    """
    name = identity_name.strip() if isinstance(identity_name, str) else ""
    if (
        not name
        or not isinstance(identity_template, str)
        or not identity_template.strip()
    ):
        return fallback
    return expand_character_template(
        identity_template,
        user_name=effective_user_display_name(user_name_override, global_default),
        character_name=name,
    )


def session_send_system_prompt(
    session: object, *, fallback: str | None, global_user_name: Callable[[], object]
) -> str | None:
    """Resolve :func:`resolve_send_system_prompt` for one Console session.

    TASK-33004.2: the one place that picks a session's kind-appropriate name
    and template, for the selection builder and the controller alike.

    Args:
        session: A ``ConsoleChatSession`` (or None).
        fallback: Prompt kept unless a named persona/character template expands.
        global_user_name: Returns the global display name; a raise means "User".

    Returns:
        The fresh expansion, or ``fallback``.
    """
    kind = getattr(session, "assistant_kind", None)
    if kind not in {"persona", "character"}:
        return fallback
    try:
        global_default = global_user_name()
    except Exception:
        global_default = "User"
    return resolve_send_system_prompt(
        identity_name=session_assistant_display_name(session),
        identity_template=getattr(session, f"{kind}_system_template"),
        user_name_override=session.user_display_name_override,
        global_default=global_default,
        fallback=fallback,
    )


@dataclass(frozen=True, slots=True)
class ConsolePresentationContext:
    """Identity inputs used to project one Console transcript message."""

    user_name: str = "User"
    assistant_kind: str | None = "generic"
    character_name: str | None = None
    assistant_name: str | None = None
    revision: int = 0
    transcript_style: ConsoleTranscriptStyle = DEFAULT_CONSOLE_TRANSCRIPT_STYLE


@dataclass(frozen=True, slots=True)
class ConsoleMessagePresentation:
    """Resolved, render-safe values for one Console transcript message."""

    speaker_label: str
    content: str
    row_class: str | None
    speaker_tone: str | None
    transcript_style: ConsoleTranscriptStyle
    revision_token: tuple[object, ...]


def resolve_console_message_presentation(
    message: ConsoleChatMessage, context: ConsolePresentationContext
) -> ConsoleMessagePresentation:
    """Resolve the visible Console projection without parsing markup."""
    raw_character_name = (
        context.character_name.strip()
        if isinstance(context.character_name, str)
        else ""
    )
    raw_persona_name = (
        context.assistant_name.strip()
        if isinstance(context.assistant_name, str)
        else ""
    )
    is_character_session = (
        context.assistant_kind == "character" and bool(raw_character_name)
    )
    is_persona_session = (
        context.assistant_kind == "persona" and bool(raw_persona_name)
    )
    character_display_name = sanitize_character_display_label(
        raw_character_name,
        max_characters=CHARACTER_SPEAKER_LABEL_MAX_CHARACTERS,
    )
    persona_display_name = sanitize_character_display_label(
        raw_persona_name,
        max_characters=CHARACTER_SPEAKER_LABEL_MAX_CHARACTERS,
    )
    transcript_style = normalize_console_transcript_style(context.transcript_style)
    role_accents = transcript_style is not ConsoleTranscriptStyle.NEUTRAL
    content = message.variants.current.content if message.variants else message.content

    if message.role is ConsoleMessageRole.USER:
        speaker_label = sanitize_character_display_label(
            (
                "Agent handoff"
                if getattr(message.metadata, "origin", None) == "agent_chat_start"
                else "Unverified handoff"
                if getattr(message.metadata, "origin", None) == "untrusted"
                else context.user_name
            ),
            max_characters=CHAT_DISPLAY_NAME_MAX_CELLS,
        )
        speaker_tone = "user"
        row_class = None
        if role_accents:
            row_class = (
                "console-transcript-message-roleplay-user"
                if is_character_session
                else "console-transcript-message-role-user"
            )
    elif message.role is ConsoleMessageRole.ASSISTANT:
        if is_character_session:
            speaker_label = character_display_name
        elif is_persona_session:
            speaker_label = persona_display_name
        else:
            speaker_label = "Assistant"
        speaker_tone = "character" if is_character_session else "assistant"
        row_class = None
        if role_accents:
            row_class = (
                "console-transcript-message-roleplay-character"
                if is_character_session
                # Persona rows keep the standard assistant treatment:
                # personas are not roleplay characters (ADR-346).
                else "console-transcript-message-role-assistant"
            )
        metadata: MessageMetadata | None = message.metadata
        template_source = getattr(metadata, "template_source", "")
        if (
            is_character_session
            and getattr(metadata, "template_kind", "") == "character_greeting"
            and isinstance(template_source, str)
            and template_source.strip()
        ):
            content = expand_character_template(
                template_source,
                user_name=context.user_name,
                character_name=raw_character_name,
            )
    else:
        speaker_label = message.role.value.title()
        row_class = None
        speaker_tone = None

    revision_token = (
        speaker_label,
        content,
        row_class,
        speaker_tone,
        transcript_style.value,
        context.revision,
    )
    return ConsoleMessagePresentation(
        speaker_label=speaker_label,
        content=content,
        row_class=row_class,
        speaker_tone=speaker_tone,
        transcript_style=transcript_style,
        revision_token=revision_token,
    )


def configured_chat_display_name(config: dict, default: str = "User") -> str:
    """Resolve the typed Console default, retaining the neutral invalid-name fallback."""
    from tldw_chatbook.config import logger

    chat_defaults = config.get("chat_defaults")
    raw_value = (
        chat_defaults.get("user_display_name", default)
        if isinstance(chat_defaults, dict)
        else default
    )
    try:
        return normalize_chat_display_name(raw_value, blank_means_none=False) or "User"
    except ChatDisplayNameError:
        logger.warning(
            "Invalid chat display name in [chat_defaults]; using the neutral default."
        )
        return "User"


def session_identity_fields(
    sessions: Iterable[ConsoleChatSession],
    session_id: str,
    settings: ConsoleSessionSettings,
) -> dict[str, str]:
    """Name a chat and its AI for the conversation settings title.

    Args:
        sessions: The open Console sessions.
        session_id: The session being configured; it may have closed meanwhile.
        settings: Its settings; their character label takes precedence.

    Returns:
        The settings modal's ``chat_title`` and ``assistant_identity``.
    """
    from tldw_chatbook.Chat.console_display_state import (
        resolve_assistant_identity_label,
    )

    owner = next((item for item in sessions if item.id == session_id), None)
    return {
        "chat_title": owner.title if owner is not None else "",
        "assistant_identity": resolve_assistant_identity_label(
            character=settings.character_label,
            assistant_kind=getattr(owner, "assistant_kind", None),
            assistant_name=getattr(owner, "assistant_name", None),
            assistant_id=getattr(owner, "assistant_id", None),
        ),
    }
