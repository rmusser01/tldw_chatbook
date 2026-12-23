"""Stage a Roleplay summary as editable user text, outside Library citations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ...Chat.citation_evidence_models import EVIDENCE_SNIPPET_CHAR_LIMIT
from ...Utils.character_display_text import sanitize_character_display_label
from ...Utils.input_validation import sanitize_string

if TYPE_CHECKING:
    from ...Chat.chat_handoff_models import ChatHandoffPayload
    from ...Chat.console_chat_store import ConsoleChatSession
    from ..Screens.chat_screen import ChatScreen


@dataclass(frozen=True)
class RoleplayDraftReceipt:
    """Temporary acknowledgement for one session revision, without a body."""

    incarnation_id: str
    revision: int
    message: str

    def above(self, notice: str, session: ConsoleChatSession | None) -> str:
        """Put the receipt above ``notice`` while its draft is still current."""
        if (
            session is None
            or session.incarnation_id != self.incarnation_id
            or session.draft_revision != self.revision
        ):
            return notice
        return "\n".join(filter(None, (self.message, notice)))


def is_roleplay_card_draft(payload: ChatHandoffPayload) -> bool:
    """Accept an explicit card attachment, never a failed new-chat handoff."""
    return (
        payload.source == "personas"
        and payload.item_type in ("character-card", "persona-card")
        and (payload.metadata or {}).get("intent") == "attach"
    )


def take_roleplay_card_draft(screen: ChatScreen, payload: ChatHandoffPayload) -> bool:
    """Handle ``payload`` when it is an explicit Add to draft.

    A card is not a deliverable Library citation, so it takes the editable
    paste path and leaves any staged evidence alone. A New chat that could not
    be opened also lands here; it is staged as before, but said out loud.

    Returns:
        Whether the payload was one (and must not be staged as evidence).
    """
    if not is_roleplay_card_draft(payload):
        if payload.source == "personas" and (
            (payload.metadata or {}).get("intent") == "start_chat"
        ):
            screen.app.notify(
                "Could not open a new chat. The card was added to the current chat.",
                severity="warning",
            )
        return False
    screen._roleplay_draft_receipt = add_roleplay_card_to_draft(screen, payload)
    screen.run_worker(
        screen._sync_native_console_chat_ui, exclusive=True, group="console-sync"
    )
    return True


def add_roleplay_card_to_draft(
    screen: ChatScreen, payload: ChatHandoffPayload
) -> RoleplayDraftReceipt | None:
    """Append one reviewable card without changing assistant or staged sources."""
    summary = sanitize_string(
        payload.body, max_length=EVIDENCE_SNIPPET_CHAR_LIMIT
    ).strip()
    if not summary:
        screen.app.notify(
            "Card summary unavailable. Reopen the card and try again.",
            severity="warning",
        )
        return None
    partial = payload.body_truncated or len(payload.body) > EVIDENCE_SNIPPET_CHAR_LIMIT
    title = sanitize_character_display_label(payload.title, max_characters=32) or "Card"
    label = "Card summary (partial excerpt)" if partial else "Card summary"
    screen._session._sync_console_session_draft()
    store = screen._ensure_console_chat_store()
    session = store.ensure_session()
    previous = store.session_draft(session.id)
    if previous.lstrip().startswith(("!", "/")):
        screen.app.notify(
            "Card not added. Finish the Console command or open a plain draft first.",
            severity="warning",
        )
        return None
    prompt = sanitize_string(payload.suggested_prompt, max_length=500).strip()
    text = f"{label}\n{summary}"
    if not previous and prompt and not prompt.startswith(("!", "/")):
        text = f"{prompt}\n\n{text}"
    if not screen._insert_prompt_text_into_composer(text, replace=False):
        store.set_session_draft(session.id, f"{previous}\n{text}" if previous else text)
    else:
        screen._session._sync_console_session_draft()
    if store.session_draft(session.id) == previous:
        screen.app.notify(
            "Card not added. Check the current draft.", severity="warning"
        )
        return None
    screen.app.notify(
        f"{title} added to draft. AI unchanged. Nothing sent.",
        markup=False,
    )
    return RoleplayDraftReceipt(
        session.incarnation_id,
        session.draft_revision,
        f"{title} added to draft. Set up a provider to send.",
    )
