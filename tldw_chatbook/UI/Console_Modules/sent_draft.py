"""A sent Console draft leaves its chat's draft exactly once (TASK-33620.15.2).

Lead ruling (TASK-33620.15): what is sent is what was in the composer at the
press that sent it; keys typed afterwards stay as the next draft; nothing
typed is ever lost or silently sent. Keys flow while a send is admitted, so
by the time a send commits its capture the draft can have changed under it:

* A tab round-trip reloads the draft with a new generation, and the commit
  failed closed: the sent text stayed in the composer, and an Enter pressed
  on it sent it again. A reload with nothing typed since the capture still
  shows that capture, so the commit takes it out (``commit_capture``).
* A non-append edit (Home, then typing) leaves a draft the commit cannot
  take the sent text out of. The draft stays, as it must, and the user is
  now told that the message was sent; captures taken before that point are
  retired, so no held press can send the text again (``take_out_sent_draft``).
  A draft the user cleared or replaced no longer holds the sent text, so
  nothing is said about it.
* A tab left during admission: the commit used to touch only the visible
  composer, so the saved draft of the chat the message was sent from kept
  it, and it came back when the user returned. It now comes off that saved
  draft, with anything typed after it kept.
* An escaped ``\\! `` chat draft is dispatched without its backslash; it is
  taken out as typed (``as_typed``). On dev it never left the composer.

A capture is spent once a send took it: committed, or sent and retired
(``ConsoleComposerBar.captured_draft_spent``). A press holding a spent
capture is dropped instead of sending the same text twice. A clear or a new
draft spends nothing: a press made before it still sends what it captured.

Imported on the first send only, so it adds nothing to the ADR-097 boot
census.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from importlib import import_module
from typing import Any

from tldw_chatbook.Utils.character_display_text import sanitize_character_display_label
from tldw_chatbook.Utils.input_validation import escape_markup
from tldw_chatbook.Widgets.Console.console_composer_bar import (
    ConsoleDraftStash,
    classify_console_raw_draft,
    recall_without,
)

#: A dispatched draft the composer still shows after its commit.
SENT_DRAFT_KEPT = (
    "Your message was {verb}, but the composer still shows it because the "
    "draft changed while sending. Clear or edit it before you send again."
)
#: The same, for a chat that is not on screen.
SENT_DRAFT_KEPT_IN = (
    "Your message in “{chat}” was {verb}, but that chat's draft still shows "
    "it because the draft changed while sending. Clear or edit it before you "
    "send again."
)
#: A press refused because a message held in another tab is being sent.
REFUSED_FOR_OTHER_CHAT = (
    "Not sent: your message in “{chat}” is still being sent. This text stays "
    "in the composer; send it again in a moment."
)
#: Refused text kept in the draft of a chat that is not on screen.
REFUSED_TEXT_KEPT_IN = "{lead} Your {what} is in “{chat}”'s draft."
#: What a refusal says first: nothing more is known, the chat was switched while the
#: plugin check ran, or plugins are locked.
NOT_SENT = "Not sent."
CHAT_CHANGED = "Not sent: the chat changed first."
PLUGINS_REFUSED = "Not sent: plugins are not available yet."
#: How much of a chat's title a notice names.
_LABEL_CHARACTERS = 60


def chat_label(store: Any, session_id: str) -> str:
    """Return a chat's title as a notice can show it: one line, escaped.

    Args:
        store: The Console chat store.
        session_id: The chat to name.

    Returns:
        The sanitized, bounded, markup-escaped title, or "Untitled".
    """
    title = next(
        (session.title for session in store.sessions() if session.id == session_id),
        "",
    )
    label = sanitize_character_display_label(title, max_characters=_LABEL_CHARACTERS)
    return escape_markup(label or "Untitled")


@contextmanager
def text_on_hold(screen: Any, session_id: str | None) -> Iterator[None]:
    """Have the quit and close-tab warnings count text only the caller holds."""
    held = vars(screen).setdefault("_console_text_on_hold", [])
    held.append(session_id)
    try:
        yield
    finally:
        held.remove(session_id)


async def plugins_answered_for_text(
    screen: Any, session_id: str | None, unsent: str
) -> bool | None:
    """``plugin_lock_hold.plugins_answered`` for text only the caller holds."""
    from tldw_chatbook.Plugins.availability import plugins_settled

    if plugins_settled(getattr(screen, "app_instance", None) or screen.app):
        return True  # Nothing to ask: do not wait for a thread first.
    with text_on_hold(screen, session_id):  # The first check of a run loads it.
        hold = await asyncio.to_thread(import_module, ".plugin_lock_hold", __package__)
    return await hold.plugins_answered(screen, session_id, notice=None, unsent=unsent)


async def dispatch_feedback(screen: Any, text: str) -> None:
    """Dispatch review feedback; text a refusal did not send is kept (TASK-42655).

    Selection feedback is written in its own box and dispatched with no draft,
    so a refusal's "draft kept" named nothing and the text was lost. The queue
    refuses by raising when no composer draft was captured; that ended the app.

    Args:
        screen: The Console ``ChatScreen``.
        text: The composed feedback.
    """
    from .prompt_queue import _preparation_refusal_detail

    session_id = screen._ensure_console_chat_store().active_session_id
    try:  # TASK-49360
        may_send = await plugins_answered_for_text(screen, session_id, "feedback")
    except asyncio.CancelledError:  # Leaving Console before the question opened.
        keep_text(screen, text, session_id)
        raise
    if not may_send:
        await _keep_refused_text(screen, text, session_id, lead=PLUGINS_REFUSED)
        return
    if screen._ensure_console_chat_store().active_session_id != session_id:
        await _keep_refused_text(screen, text, session_id, lead=CHAT_CHANGED)
        return
    try:
        result = await screen._prompt_queue.dispatch(text)
    except (RuntimeError, ValueError) as error:
        screen.app_instance.notify(
            _preparation_refusal_detail(error), severity="warning", markup=False
        )
    else:
        if getattr(result, "accepted", True):
            return
        session_id = result.session_id or session_id
    await _keep_refused_text(screen, text, session_id)


def _refused_draft(screen: Any, session_id: str | None) -> tuple[Any, Any, str]:
    """The refused chat, its composer when it is the visible one, and its draft."""
    store = screen._ensure_console_chat_store()
    session = next((row for row in store.sessions() if row.id == session_id), None)
    if session is None:
        return None, None, ""
    visible = screen._console_visible_draft_session_id == session_id
    composer = screen._console_composer_or_none() if visible else None
    draft = (
        store.session_draft(session_id) if composer is None else composer.draft_text()
    )
    return session, composer, draft


async def _keep_refused_text(
    screen: Any,
    text: str,
    session_id: str | None,
    *,
    what: str = "feedback",
    lead: str = "",
) -> None:
    """Keep refused text where its chat's user finds it.

    It becomes the chat's draft when that is empty. A draft is never replaced
    or split: a saved chat's text goes to the Draft Shelf, and a temporary
    chat's, or one the shelf refuses, is added after the draft. A host command
    being typed and a closed chat take nothing; the text is copied instead.

    Args:
        screen: The Console ``ChatScreen``.
        text: What was not sent.
        session_id: The chat it was for.
        what: What to call it in the notice.
        lead: Why it was not sent, when nothing else has said so.
    """
    session, _composer, draft = _refused_draft(screen, session_id)
    if (
        session is not None
        and draft.strip()
        and not draft.startswith("! ")
        and not session.ephemeral
        and await _shelved(screen, text)
    ):
        screen.app_instance.notify(
            f"{lead or NOT_SENT} Your {what} is on the Draft Shelf (in Prompts).",
            severity="warning",
            markup=False,
        )
        return
    keep_text(screen, text, session_id, what=what, lead=lead)


def keep_text(
    screen: Any,
    text: str,
    session_id: str | None,
    *,
    what: str = "feedback",
    lead: str = "",
) -> None:
    """``_keep_refused_text`` without the shelf, for a task that was cancelled."""
    store = screen._ensure_console_chat_store()
    session, composer, draft = _refused_draft(screen, session_id)
    visible = screen._console_visible_draft_session_id == session_id
    said, lead = bool(lead), lead or NOT_SENT
    if session is None or draft.startswith("! "):
        screen.app.copy_to_clipboard(text)
        notice = f"{lead} Your {what} was copied to the clipboard."
    elif not draft.strip():
        if composer is not None:
            composer.load_draft(text)
        store.set_session_draft(session_id, text)
        if visible and not said:
            return
        notice = (
            f"{lead} Your {what} is in the message box."
            if visible
            else REFUSED_TEXT_KEPT_IN.format(
                lead=lead, what=what, chat=chat_label(store, session_id)
            )
        )
    else:
        if composer is not None:
            composer.move_cursor_end()  # also clears a selection
            composer.insert_text(f"\n\n{text}")
            draft = composer.draft_text()
        else:
            draft = f"{draft}\n\n{text}"
        store.set_session_draft(session_id, draft)
        notice = (
            f"{lead} Your {what} was added after this chat's draft."
            if visible
            else REFUSED_TEXT_KEPT_IN.format(
                lead=lead, what=what, chat=chat_label(store, session_id)
            )
        )
    screen.app_instance.notify(notice, severity="warning")


async def _shelved(screen: Any, text: str) -> bool:
    """Put ``text`` on the Draft Shelf; False when the shelf cannot take it."""
    try:
        pending = screen.app_instance.prompt_scope_service.create_prompt_draft(
            content=text
        )
        if inspect.isawaitable(pending):
            await pending
    except Exception:  # noqa: BLE001 - full, unavailable or missing: keep it elsewhere.
        return False
    return True


def as_typed(stash: ConsoleDraftStash | None) -> ConsoleDraftStash | None:
    """``stash`` as the composer shows it: an escaped chat send keeps its ``\\``."""
    if stash is None or not stash.escape_removed:
        return stash
    return replace(stash, text="\\" + stash.text, escape_removed=False)


def _reloaded(composer: Any, stash: ConsoleDraftStash) -> bool:
    """Whether the composer shows ``stash`` again after a reload.

    A tab round-trip reloads the chat's saved draft with a new generation.
    With nothing typed since the capture (anywhere: the edit serial is the
    widget's), the reloaded draft is the captured one, plus nothing.
    """
    live = composer.capture_draft_snapshot()
    return (
        live.generation != stash.generation
        and live.edit_serial == stash.edit_serial
        and composer.draft_text().startswith(stash.text)
    )


def commit_capture(composer: Any, stash: ConsoleDraftStash | None) -> bool:
    """Commit ``stash`` out of the composer, through a reload if need be.

    Args:
        composer: The Console composer, showing the capture's chat.
        stash: The dispatched capture.

    Returns:
        Whether the captured text left the composer.
    """
    if composer.commit_captured_draft(stash):
        return True
    if stash is None or not _reloaded(composer, stash):
        return False
    live = composer.capture_draft_snapshot()
    return composer.commit_captured_draft(replace(stash, generation=live.generation))


def superseded(screen: Any, stash: ConsoleDraftStash | None) -> bool:
    """Whether another send already took a press's capture.

    Generations are never reused, so this holds in any chat. A capture the
    user cleared or replaced after the press is not superseded: under the
    lead ruling it is still what that press sends.

    Args:
        screen: The Console ``ChatScreen``.
        stash: The press's capture; ``None`` (nothing typed) never is.

    Returns:
        True when sending ``stash`` would send text that already left.
    """
    composer = screen._console_composer_or_none()
    return composer is not None and composer.captured_draft_spent(stash)


def asked_again(screen: Any, stash: ConsoleDraftStash | None) -> bool:
    """Whether the last send asked for another Enter on exactly this draft.

    Only an unknown command does ("Press Enter again to send as text"). A
    bare repeat of a draft that was sent, refused or put under review is a
    second press on one message, not a second message.
    """
    armed = getattr(screen, "_console_unknown_send_armed", None)
    return stash is not None and armed == classify_console_raw_draft(stash).text


def refused_for(screen: Any, session_id: str) -> str:
    """The refusal copy naming the tab whose held message is being sent."""
    store = screen._ensure_console_chat_store()
    return REFUSED_FOR_OTHER_CHAT.format(chat=chat_label(store, session_id))


def take_out_sent_draft(
    session_id: str,
    stash: ConsoleDraftStash | None,
    *,
    composer: Any | None,
    visible_session_id: str | None,
    store: Any,
    undo_histories: dict[str, Any],
    notify: Callable[[str], None],
    verb: str = "sent",
    captured_inputs: Any = None,
) -> None:
    """Take a dispatched capture out of the draft of the chat it came from.

    The capture is spent either way. If the draft still holds the sent text
    and cannot lose it (a non-append edit), the user is told it was sent; if
    the user cleared or replaced it, the draft is simply kept.

    Args:
        session_id: The chat the capture was sent (or queued) from.
        stash: The dispatched capture; ``None`` for an image-only send.
        composer: The Console composer, or ``None``.
        visible_session_id: The chat the composer is showing.
        store: The Console chat store.
        undo_histories: Each hidden chat's banked composer undo history.
        notify: Shows a warning to the user.
        verb: "sent" or "queued", for the notice.
    """
    stash = as_typed(stash)
    # Exact request ownership is captured before this synchronous prefix move.
    claim_reader = getattr(store, "received_turn_for_session", None)
    snapshot_reader = getattr(store, "session_input_snapshot", None)
    claim = claim_reader(session_id) if callable(claim_reader) else None
    captured_revision = (
        snapshot_reader(session_id).draft_revision
        if claim is not None and callable(snapshot_reader)
        else None
    )

    def note_transfer() -> None:
        if claim is None or captured_revision is None or stash is None:
            return
        snapshot = snapshot_reader(session_id)
        if not snapshot.draft:
            store.note_received_draft_transfer(
                claim, captured_revision=captured_revision,
                transferred_revision=snapshot.draft_revision,
            )

    if composer is not None:
        composer.spend_captured_draft(stash)
    if composer is not None and visible_session_id == session_id:
        committed = commit_capture(composer, stash)
        if not committed and stash is not None:
            live = composer.capture_draft_snapshot()
            if stash.text in composer.draft_text():
                # The user's edit stays; the text in it already went. Retire
                # every capture of it, so no held press sends it again.
                composer.retire_captured_drafts()
                notify(SENT_DRAFT_KEPT.format(verb=verb))
            elif live.generation == stash.generation:
                # Edited in place: a later press on it is a new capture.
                composer.retire_captured_drafts()
        _save_draft(store, session_id, composer.draft_text())
        if committed:
            note_transfer()
        return
    if stash is None:
        return
    forget_sent_recall(
        session_id,
        stash.text,
        composer=composer,
        visible_session_id=visible_session_id,
        undo_histories=undo_histories,
    )
    try:
        draft = store.session_draft(session_id)
    except KeyError:
        return
    if captured_inputs is not None:
        session = captured_inputs._session_ref()
        token = getattr(session, "_draft_authored_token", None)
        current = store.session_input_snapshot(session_id)
        # A hidden prefix belongs to this capture only in its authored generation.
        if (
            captured_inputs._store_ref() is not store
            or current._session_ref() is not session
            or type(token) is not tuple
            or len(token) != 2
            or token[0] != stash.generation
            or (
                current.draft == captured_inputs.draft
                and current.draft_revision != captured_inputs.draft_revision
            )
        ):
            if stash.text in current.draft:
                notify(
                    SENT_DRAFT_KEPT_IN.format(
                        verb=verb, chat=chat_label(store, session_id)
                    )
                )
            return
    if draft.startswith(stash.text):
        undo_histories.pop(session_id, None)
        _save_draft(store, session_id, draft[len(stash.text) :])
        note_transfer()
    elif stash.text in draft:
        notify(SENT_DRAFT_KEPT_IN.format(verb=verb, chat=chat_label(store, session_id)))


def forget_sent_recall(
    session_id: str,
    sent: str,
    *,
    composer: Any,
    visible_session_id: str | None,
    undo_histories: dict[str, Any],
) -> None:
    """Stop a chat's prompt recall offering ``sent`` as unsent text.

    Args:
        session_id: The chat the text was sent from.
        sent: The accepted text.
        composer: The Console composer, or ``None``.
        visible_session_id: The chat the composer is showing.
        undo_histories: Each hidden chat's banked composer history.
    """
    if composer is not None and visible_session_id == session_id:
        composer.forget_sent_text(sent)
        return
    banked = undo_histories.get(session_id)
    if recall := getattr(banked[0] if banked else None, "recall", None):
        banked[0].recall = recall_without(recall, sent)


def _save_draft(store: Any, session_id: str, text: str) -> None:
    try:
        store.set_session_draft(session_id, text)
    except KeyError:
        pass
