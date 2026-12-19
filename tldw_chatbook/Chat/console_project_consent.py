"""Project-instruction consent, remembered per workspace (ADR-317 amendment).

TASK-47859: one Proceed covers a workspace, its bound folder set and one
provider destination, so a new chat there is not asked again until one of
those changes. The session's own notice key still short-circuits repeat
dispatches. Moved out of ``console_chat_controller`` (module size ratchet);
controller helpers are looked up at call time so tests that patch them on
``console_chat_controller`` keep reaching them.
"""

from __future__ import annotations

from typing import Any, Literal

from loguru import logger

from tldw_chatbook.Chat.console_project_instructions import (
    ProjectInstructionControlState,
    project_instruction_acknowledgement_key,
)


def workspace_acknowledgement_key(
    registry: Any, workspace_id: str, provider: str, endpoint: str | None
) -> str | None:
    """Key for the workspace's current folder set and this destination.

    Returns:
        The opaque key, or ``None`` when the folders cannot be read (ask).
    """
    try:
        bindings = registry.list_runtime_bindings(workspace_id)
        return project_instruction_acknowledgement_key(
            str(workspace_id),
            (f"{binding.binding_id}\0{binding.locator}" for binding in bindings),
            provider,
            endpoint,
        )
    except Exception:  # noqa: BLE001 - no key only means the user is asked
        return None


def acknowledgement_remembered(registry: Any, ack_key: str | None) -> bool:
    """Whether the workspace already acknowledged ``ack_key``; fails to asking."""
    db = getattr(registry, "db", None)
    if ack_key is None or db is None:
        return False
    try:
        return bool(db.has_project_instruction_acknowledgement(ack_key))
    except Exception:  # noqa: BLE001 - an unreadable store asks again
        return False


def workspace_consent_remembered(
    registry: Any, workspace_id: str, provider: str, endpoint: str | None
) -> bool:
    """Whether this workspace, folder set and destination were acknowledged."""
    return acknowledgement_remembered(
        registry,
        workspace_acknowledgement_key(registry, workspace_id, provider, endpoint),
    )


def _remember_acknowledgement(
    registry: Any, workspace_id: str, ack_key: str | None
) -> None:
    db = getattr(registry, "db", None)
    if ack_key is None or db is None:
        return
    try:
        db.record_project_instruction_acknowledgement(str(workspace_id), ack_key)
    except Exception:  # noqa: BLE001 - this chat proceeds; the next one asks
        logger.debug("project_instruction_acknowledgement_write_failed")


def commit_project_instruction_dispatch_decision(
    *,
    store: Any,
    session_id: str,
    registry: Any,
    expected_state: ProjectInstructionControlState,
    expected_selection: Any,
    notice_key: str,
    decision: Literal["proceed", "cancel", "disable"] | None,
    destination: tuple[str, str | None] | None = None,
) -> Literal["proceed", "cancel", "disable", "prompt"]:
    """Atomically validate authority and apply consent on the owning loop.

    ``destination`` (provider, endpoint) lets a workspace acknowledgement
    answer an unasked session and lets Proceed record one; without it only
    the session's own notice key counts.
    """
    from tldw_chatbook.Chat import console_chat_controller as host

    session = next((item for item in store.sessions() if item.id == session_id), None)
    if session is None or session.project_instruction_state != expected_state:
        return "cancel"
    if not host.project_instruction_authority_is_current(
        store=store,
        session_id=session_id,
        registry=registry,
        expected_selection=expected_selection,
    ):
        return "cancel"
    if expected_state.project_instruction_notice_key == notice_key:
        return "proceed"
    ack_key = (
        workspace_acknowledgement_key(registry, session.workspace_id, *destination)
        if destination is not None
        else None
    )
    if decision is None and acknowledgement_remembered(registry, ack_key):
        decision = "proceed"
    if decision is None:
        return "prompt"
    if decision == "cancel":
        return "cancel"
    enabled = decision == "proceed"
    store.set_session_project_instruction_state(
        session_id,
        ProjectInstructionControlState(
            project_instructions_enabled=enabled,
            working_folder_binding_id=expected_selection.binding.binding_id,
            working_folder_locator_fingerprint=expected_selection.locator_fingerprint,
            project_instruction_notice_key=notice_key if enabled else None,
        ),
    )
    if enabled:
        _remember_acknowledgement(registry, session.workspace_id, ack_key)
    return decision
