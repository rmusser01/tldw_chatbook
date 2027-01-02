"""Temporary (non-persisted) Console conversations: shared vocabulary.

A temporary session never acquires a ``persisted_conversation_id`` (see
``ConsoleChatStore.persist_session_if_needed``), so every durable write in
the store no-ops on its own. What this module owns is the OTHER half of the
guarantee: the UI actions that would write a derived artifact to disk even
though no conversation row exists.

The registry below is the single place that list lives. Adding a new
artifact-producing Console action means adding a row here.

Honest scope of the automated coverage (final-review F3): the three tests
in ``Tests/Chat/test_console_ephemeral.py`` that reference this registry
(``test_blocked_reason_only_applies_to_temporary_sessions``,
``test_blocked_reasons_name_the_artifact_not_the_feature``,
``test_user_facing_copy_never_overstates_the_guarantee``) all iterate the
registry's OWN keys -- they check that every entry is well-formed, never
that some artifact-producing action is missing FROM it. They cannot catch
a new sink that forgets to add a row here. The one test that genuinely can
is ``Tests/UI/test_console_native_chat_flow_messages.py::
test_console_save_as_labels_are_all_registered_in_the_ephemeral_gate``: it
spies on ``blocked_reason`` while driving the real per-message Save-as call
path, which builds its action id as ``f"save-as-{label.lower()}"`` from a
label list independent of this registry -- the one dynamically-constructed
id family here, and the one most likely to drift silently (a missing key
just falls back to a generic "Not available" sentence instead of raising).
Every other row is reached through a static string literal at its own call
site (``grep -rn 'blocked_reason(' tldw_chatbook/`` to enumerate them
today); keeping those in sync with this dict is manual discipline this
docstring cannot enforce, and no test here claims otherwise. Agent
tool-call sinks are covered by a SECOND function in this module,
``tool_blocked_reason`` -- which does not depend on this dict being
complete, because its policy is source-based and its default is refuse
(see that function's own docstring).

The promise is LOCAL DURABILITY only: "not saved locally". Nothing here may
imply privacy or provider-side behavior.

Sink audit (task 1): searching ``tldw_chatbook/Chat/`` and
``tldw_chatbook/Widgets/Console/`` for write/export patterns, and tracing
every ``action_id`` reachable from the Console message-action row and
composer menu in ``tldw_chatbook/UI/Screens/chat_screen.py``, surfaced four
per-message "Save as..." destinations and a message-level "Save Image"
action that write to local storage independently of conversation
persistence, plus a context-snapshot exporter reachable from any Console
session. None of these were named in the design spec's known-sinks list.
A review follow-up also traced the message-action row's ``speak`` entry to
a real file write (TTS playback audio); it is deliberately NOT in this
registry because the file is a transient OS-temp playback buffer,
secure-deleted within seconds and never exposed to the user, not a durable
artifact -- see the spec's audit table for the full reasoning.
See ``Docs/superpowers/specs/2026-07-31-temporary-conversations-design.md``
(``## Sink audit (task 1)``) for the full table and reasoning.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager, nullcontext

#: Composer-menu action id for promoting a temporary chat.
ACTION_SAVE_CHAT = "save-chat"

#: The promote action's labels (composer menu). TASK-33621.17 (owner decision
#: 2026-10-27): a temporary chat records no traces; once saved it follows its
#: own Capture choice, else the global setting. TASK-37811 (owner decision
#: 2026-10-29): the row says "(enables capture)" only when that turns capture
#: on (``console_exchange_capture.saved_chat_capture``), else just "Save chat".
SAVE_CHAT_LABEL = "Save chat"
SAVE_CHAT_ENABLES_CAPTURE_LABEL = "Save chat (enables capture)"

#: Chip label shown in the Console status strip while a chat is temporary.
#: TASK-33621.17: "traces off" because a temporary chat resolves Capture Off
#: (``console_exchange_capture.temporary_chat_capture``); no trace is written
#: while it stays temporary, even after someone turns Capture on for it.
#: TASK-37840 (owner decision 2026-10-30): the always-visible segment says
#: both that the chat is not saved and what its next send does to capture;
#: "capture on" once Capture On is chosen for it (This conversation or Next
#: send), because that send pauses on Save chat to capture this send.
TEMPORARY_LABEL = "Temporary · not saved · traces off"
TEMPORARY_CAPTURE_ON_LABEL = "Temporary · not saved · capture on"


def temporary_label(*, capture_on: bool) -> str:
    """Return the Temporary segment label (also the tab's ◌ decode).

    Args:
        capture_on: Whether the temporary chat's next send is captured
            (``console_exchange_capture.temporary_chat_captures_next_send``).

    Returns:
        ``TEMPORARY_CAPTURE_ON_LABEL`` or ``TEMPORARY_LABEL``.
    """
    return TEMPORARY_CAPTURE_ON_LABEL if capture_on else TEMPORARY_LABEL

#: Chip tooltip. Says what survives and what does not, without implying more.
TEMPORARY_TOOLTIP = (
    "This chat is not saved locally and records no traces. It is lost when "
    "the tab closes or the app restarts. Activate to save it."
)

#: Action id -> why it is unavailable while the chat is temporary. Keyed by
#: the ids the Console workbench, composer menu, and message-action row
#: already use, so a lookup needs no translation layer. Also keyed, since
#: final-review F4, by the three write-shaped AGENT TOOL names
#: (``create_note``/``update_note``/``write_file`` -- see
#: ``Agents/tool_catalog.py``'s ``BuiltinToolProvider.invoke``) that an
#: ordinary Console reply can compose and dispatch independently of any
#: action_id above; ``blocked_reason`` is a plain string->string lookup, so
#: reusing the one dict keeps UI actions and these three built-in tool
#: names in one place instead of splitting them across two lists that
#: could drift apart. This is NOT a single registry for every
#: artifact-producing sink; in particular it is only ever consulted for
#: AUDITED (built-in) tools. MCP tools (``Agents/mcp_tool_provider.py``'s
#: ``MCPToolProvider``) and skill-provided tools (``Agents/
#: tool_catalog.py``'s ``SkillToolProvider``) are arbitrary third-party
#: code whose write behavior cannot be determined by name, so they are
#: never looked up here at all -- ``tool_blocked_reason`` refuses them
#: wholesale in a temporary session, and that refusal is enforced at the
#: shared choke point ``ToolCatalogRegistry.invoke_by_name``.
EPHEMERAL_BLOCKED_ACTIONS: dict[str, str] = {
    "generate-image": (
        "Generating an image writes a file to disk — not available in a temporary chat."
    ),
    "generate-video": (
        "Generating a video writes a file to disk — not available in a temporary chat."
    ),
    "save-chatbook": (
        "Saving a Chatbook exports a file to disk — not available in a temporary chat."
    ),
    "save-image": (
        "Saving the image writes a file to disk — not available in a temporary chat."
    ),
    "save-as-note": (
        "Saving as a Note writes it to the local Notes database — not "
        "available in a temporary chat."
    ),
    "capture-note": (
        "Saving the answer as a Note writes it to the local Notes database "
        "— not available in a temporary chat."
    ),
    "save-as-media": (
        "Saving as Media writes it to the local Media library — not "
        "available in a temporary chat."
    ),
    "save-as-prompt": (
        "Saving as a Prompt writes it to the local Prompts library — not "
        "available in a temporary chat."
    ),
    "save-as-chatbook": (
        "Saving as a Chatbook artifact exports a file to disk — not "
        "available in a temporary chat."
    ),
    "save-context": (
        "Saving the context snapshot writes a JSON file to disk — not "
        "available in a temporary chat."
    ),
    "create_note": (
        "The create_note tool writes to the local Notes database — not "
        "available in a temporary chat."
    ),
    "update_note": (
        "The update_note tool writes to the local Notes database — not "
        "available in a temporary chat."
    ),
    "write_file": (
        "The write_file tool writes a file to disk — not available in a temporary chat."
    ),
}


def blocked_reason(action_id: str, *, ephemeral: bool) -> str | None:
    """Return why ``action_id`` is unavailable, or ``None`` when it is available.

    Args:
        action_id: Console action id (workbench action, composer menu entry,
            or message-action row entry).
        ephemeral: Whether the active session is temporary.

    Returns:
        The reason sentence to show on the disabled control, or ``None`` when
        the action is available (which is always the case outside a temporary
        chat).
    """
    if not ephemeral:
        return None
    return EPHEMERAL_BLOCKED_ACTIONS.get(action_id)


#: Catalog ``source`` values whose tools are audited in-tree well enough to
#: be judged one name at a time against ``EPHEMERAL_BLOCKED_ACTIONS``. Only
#: the built-ins qualify: they are this repo's own code, enumerated in
#: ``Agents/tool_catalog.py``'s ``_GATEABLE_BUILTINS`` plus the two always-on
#: tools, so "does this write locally?" is answerable by reading them.
#: Deliberately a whitelist, never a blacklist -- see ``tool_blocked_reason``.
EPHEMERAL_AUDITED_TOOL_SOURCES: frozenset[str] = frozenset({"builtin"})

#: Human-readable phrases for the unaudited sources we know about today, used
#: only to make the refusal sentence specific. An unrecognised source is not
#: an error -- it just gets the generic phrase and is still refused.
_UNAUDITED_SOURCE_PHRASES: dict[str, str] = {
    "skill": "a skill",
    "mcp": "an MCP server",
}

_UNKNOWN_SOURCE_PHRASE = "an unaudited provider"

#: Refusal sentence for a non-built-in tool. Same convention as the rows
#: above: name what would be written (here: "may write to this device",
#: since that is genuinely all we know), never imply privacy.
EPHEMERAL_UNAUDITED_TOOL_REASON = (
    "The {name} tool is provided by {source} and may write to this device — "
    "not available in a temporary chat."
)


@contextmanager
def message_change_outside_save(store, message_id: str):
    """Refuse a user's change to a message while its temporary chat is saved.

    The save writes the rows it read at its start, on its own thread. A change made
    meanwhile would be on screen but not in the saved chat. A temporary chat's
    change holds the save's lock, so a save starts before or after it, never within.

    Args:
        store: The Console chat store.
        message_id: The message about to be changed.

    Yields:
        Nothing; make the change inside.

    Raises:
        ValueError: If a save of the message's chat is running.
    """
    with store._ephemeral_promotion_lock:
        session_id = store._message_session_index.get(message_id)
        if session_id in store._ephemeral_promotion_reservations:
            raise ValueError("This chat is being saved. Try again in a moment.")
        session = store._sessions.get(session_id)
        if session is not None and session.ephemeral:
            yield
            return
    yield  # a saved chat's change writes to the database: not under this lock


def refuse_edit_above_running_turn(store, session_id: str, message_id: str) -> None:
    """Refuse an edit in a temporary chat that would remove a turn still under way.

    An edit removes the messages below it. A saved chat refuses this through the
    turn's checkpoint row (``_dispatch_branch_mutation``); a temporary one has none.

    Args:
        store: The Console chat store.
        session_id: The message's session.
        message_id: The message about to be edited.

    Raises:
        ValueError: If a turn below is running, or waits for the user's choice, or
            an agent from the queue still works for this chat.
    """
    from .console_message_actions import is_pending_echo
    from .console_queued_delegation import TemporarySaveBlocked

    if not store._sessions[session_id].ephemeral:
        return
    nodes = store._nodes_by_session[session_id]
    subtree = [nodes[key] for key in store._subtree_ids(session_id, message_id)]
    if any(m.status in {"pending", "streaming"} or is_pending_echo(m) for m in subtree):
        raise ValueError("Wait for response to finish before editing this message.")
    if store.dispatch_recovery_for_session(session_id) is not None:
        raise ValueError("Resolve pending dispatch before editing this message.")
    if len(subtree) > 1:  # the edit removes the rest; an agent may answer one of them
        try:
            store.temporary_save_fence.require_unheld(store._sessions[session_id])
        except TemporarySaveBlocked:
            raise ValueError(
                "Wait for background agent activity to finish before editing this message."
            ) from None


def tool_blocked_reason(
    tool_name: str, *, source: str | None, ephemeral: bool
) -> str | None:
    """Return why an agent tool call is refused, or ``None`` to allow it.

    The policy for a temporary session, in one place:

    * A tool from an **audited** source (``EPHEMERAL_AUDITED_TOOL_SOURCES``,
      i.e. the in-tree built-ins) is judged per name against
      ``EPHEMERAL_BLOCKED_ACTIONS`` -- the write-shaped ones are refused and
      the read-only ones (``read_file``/``list_directory``/``glob_files``/
      ``grep_files``/``calculator``/``get_current_datetime``) keep working.
    * A tool from **any other** source -- skills, MCP servers, a provider
      added after this was written, or a caller that could not determine the
      source at all (``None``) -- is refused outright. That code is arbitrary
      and its write behavior cannot be established statically, so unknown
      capability must fail toward not-writing, exactly as the store's own
      persistence gate does.

    The default being *refuse* is the point: a provider added later is
    covered by this function on the day it is added, without anyone
    remembering to come back here.

    Args:
        tool_name: The LLM-facing tool name the model called.
        source: The tool's catalog ``source`` (``ToolCatalogEntry.source``),
            or ``None`` when the caller could not resolve one.
        ephemeral: Whether the running session is temporary.

    Returns:
        The refusal sentence to hand back to the model, or ``None`` when the
        call may proceed (which is always the case outside a temporary chat).
    """
    if not ephemeral:
        return None
    if source in EPHEMERAL_AUDITED_TOOL_SOURCES:
        return blocked_reason(tool_name, ephemeral=True)
    phrase = _UNAUDITED_SOURCE_PHRASES.get(source or "", _UNKNOWN_SOURCE_PHRASE)
    return EPHEMERAL_UNAUDITED_TOOL_REASON.format(name=tool_name, source=phrase)


def temporary_save_running(store, session_id: str) -> bool:
    """Whether a save of this temporary chat took its snapshot and has not ended."""
    lock = getattr(store, "_ephemeral_promotion_lock", None)
    with lock if lock is not None else nullcontext():
        return session_id in getattr(store, "_ephemeral_promotion_reservations", ())


async def wait_for_temporary_save(store, session_id: str) -> None:
    """Hold a turn that is about to start until a save of its temporary chat ends.

    The save writes on its own thread, from the rows it read before the write. A
    turn that starts meanwhile belongs to a temporary chat, which stores nothing:
    its question and reply would be in neither the save nor the saved chat. Once
    the save is over the turn runs in a saved chat, or still in a temporary one
    if the save failed.

    Call it as the last await before the turn adds its first row.

    Args:
        store: The Console chat store.
        session_id: The turn's session.
    """
    # ponytail: a save that takes its snapshot between this check and the turn's
    # first row (no await in between) still misses the turn; closing that needs
    # one lock around both.
    while temporary_save_running(store, session_id):
        await asyncio.sleep(0.02)
