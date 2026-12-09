"""Focused persistence, hydration, and CAS store helpers for Console tool overrides.

Extracted from ``Chat/console_chat_store.py`` and loaded lazily so boot /
``_ui_ready`` does not import override helpers eagerly and ``console_chat_store.py``
stays within its pinned module-size ratchet.
"""

from __future__ import annotations

import asyncio
from typing import Any

from .console_chat_models import (
    MAX_DISABLED_TOOLS,
    ConsoleSessionToolOverrides,
    ToolOverrideConflictError,
    ToolOverrideReadStatus,
    is_valid_canonical_tool_id,
)


def validate_session_tool_overrides_argument(
    overrides: ConsoleSessionToolOverrides,
) -> ConsoleSessionToolOverrides:
    """Validate shape, canonical keys, and invariants before storing overrides."""
    if type(overrides) is not ConsoleSessionToolOverrides:
        raise TypeError("overrides must be ConsoleSessionToolOverrides")
    if type(overrides.disabled_tools) is not frozenset:
        raise TypeError("overrides.disabled_tools must be a frozenset")
    if (
        type(overrides.revision) is not int
        or isinstance(overrides.revision, bool)
        or overrides.revision < 0
    ):
        raise ValueError("overrides.revision must be a non-negative integer")
    if not isinstance(overrides.read_status, ToolOverrideReadStatus):
        raise TypeError("overrides.read_status must be ToolOverrideReadStatus")
    if len(overrides.disabled_tools) > MAX_DISABLED_TOOLS:
        raise ValueError(f"Too many disabled tools (max {MAX_DISABLED_TOOLS})")
    for tool_id in overrides.disabled_tools:
        if not is_valid_canonical_tool_id(tool_id):
            raise ValueError(f"Invalid or non-toggleable tool id: {tool_id!r}")
    if overrides.blocks_send and overrides.disabled_tools:
        raise ValueError("Unhydrated or corrupt tool overrides cannot disable tools.")
    if overrides.read_status is ToolOverrideReadStatus.ABSENT and overrides.disabled_tools:
        raise ValueError("ABSENT tool overrides must have empty disabled_tools.")
    return overrides


def check_expected_override_revision(
    current_revision: int, expected_revision: int | None
) -> None:
    """Raise ``ToolOverrideConflictError`` if ``expected_revision`` mismatches."""
    if expected_revision is None:
        return
    if isinstance(expected_revision, bool) or not isinstance(expected_revision, int):
        raise TypeError("expected_revision must be an int or None")
    if expected_revision < 0:
        raise ValueError("expected_revision must be non-negative")
    if current_revision != expected_revision:
        raise ToolOverrideConflictError("tool_override_session_revision_conflict")


def hydrate_session_tool_overrides_on_open(
    store: Any,
    session: Any,
    persisted_conversation_id: object,
    prepared_data: Any,
    *,
    defer: bool,
) -> None:
    """Populate a newly opened persisted session's ``tool_overrides`` state."""
    session.tool_overrides = ConsoleSessionToolOverrides(
        read_status=ToolOverrideReadStatus.UNHYDRATED
    )
    session.tool_overrides_durable_revision = 0
    session.tool_overrides_persisted_revision = 0
    override_reader = getattr(store.persistence, "get_conversation_tool_overrides", None)
    if prepared_data is not None and prepared_data.tool_overrides is not None:
        session.tool_overrides = prepared_data.tool_overrides
    elif not defer:
        if callable(override_reader):
            try:
                loaded_overrides = override_reader(str(persisted_conversation_id))
            except Exception as exc:  # noqa: BLE001 - fail closed on unreadable overrides.
                loaded_overrides = ConsoleSessionToolOverrides(
                    read_status=ToolOverrideReadStatus.CORRUPT,
                    error_detail=(
                        f"Failed to read stored tool overrides ({type(exc).__name__})."
                    ),
                )
            session.tool_overrides = (
                loaded_overrides
                if isinstance(loaded_overrides, ConsoleSessionToolOverrides)
                else ConsoleSessionToolOverrides(
                    read_status=ToolOverrideReadStatus.CORRUPT,
                    error_detail="Invalid tool overrides returned by persistence.",
                )
            )
        else:
            session.tool_overrides = ConsoleSessionToolOverrides()
    if not session.tool_overrides.blocks_send:
        session.tool_overrides_durable_revision = session.tool_overrides.revision
        session.tool_overrides_persisted_revision = session.tool_overrides.revision


def tool_overrides_fingerprint_dict(
    tool_overrides: ConsoleSessionToolOverrides | None,
) -> dict[str, Any]:
    """Return optional fingerprint plan fields for initial durable acceptance."""
    if tool_overrides is None:
        return {}
    return {
        "tool_overrides": {
            "disabled_tools": sorted(tool_overrides.disabled_tools),
            "revision": tool_overrides.revision,
            "read_status": tool_overrides.read_status.value,
        }
    }


def select_commit_tool_overrides(
    session: Any, *, first_persist: bool
) -> ConsoleSessionToolOverrides | None:
    """Validate and select staged overrides for initial turn commit."""
    if session.tool_overrides.blocks_send:
        raise ToolOverrideConflictError("cannot_commit_corrupt_tool_overrides")
    return (
        session.tool_overrides
        if first_persist and session.tool_overrides.disabled_tools
        else None
    )


def verify_commit_tool_overrides_persistence(
    store: Any,
    durable_commit: Any,
    tool_overrides: ConsoleSessionToolOverrides | None,
) -> None:
    """Fail closed when staged overrides cannot be accepted by the persistence adapter."""
    if tool_overrides is not None and not store._persistence_accepts_kwarg(
        durable_commit, "tool_overrides"
    ):
        raise RuntimeError("Durable Console persistence cannot store staged tool overrides.")


def validate_fork_source_tool_overrides(
    tool_overrides: ConsoleSessionToolOverrides,
) -> None:
    """Raise ``ValueError`` when fork source tool overrides are unhydrated or corrupt."""
    if tool_overrides.blocks_send:
        if tool_overrides.read_status is ToolOverrideReadStatus.UNHYDRATED:
            raise ValueError("Durable Console tool overrides are not loaded.")
        raise ValueError(
            "Stored Console tool overrides are corrupt; reset them before forking."
        )


def fork_tool_override_refusal(
    tool_overrides: ConsoleSessionToolOverrides,
) -> str | None:
    """Return fork-eligibility refusal copy if overrides block, else ``None``."""
    if not tool_overrides.blocks_send:
        return None
    if tool_overrides.read_status is ToolOverrideReadStatus.UNHYDRATED:
        return "Durable Console tool overrides are not loaded."
    return "Stored Console tool overrides are corrupt; reset them before forking."


def fork_session_tool_overrides_kwargs(
    configuration: Any, snapshot: Any
) -> dict[str, Any]:
    """Build session constructor kwargs carrying normalized overrides for a fork."""
    fork_disabled_tools = configuration.tool_overrides.disabled_tools
    fork_tool_overrides = (
        ConsoleSessionToolOverrides(
            disabled_tools=fork_disabled_tools,
            revision=1,
            read_status=ToolOverrideReadStatus.VALID,
        )
        if fork_disabled_tools
        else ConsoleSessionToolOverrides(read_status=ToolOverrideReadStatus.ABSENT)
    )
    durable_rev = 1 if snapshot.durable and fork_disabled_tools else 0
    return {
        "tool_overrides": fork_tool_overrides,
        "tool_overrides_durable_revision": durable_rev,
        "tool_overrides_persisted_revision": durable_rev,
    }


def check_promotion_tool_overrides(session: Any) -> None:
    """Refuse promoting an ephemeral session whose tool overrides block Send."""
    if session.tool_overrides.blocks_send:
        raise ToolOverrideConflictError("cannot_promote_corrupt_tool_overrides")


def staged_promotion_tool_overrides(
    store: Any, session: Any
) -> ConsoleSessionToolOverrides | None:
    """Validate persistence support and return overrides to include in promotion."""
    tool_overrides_to_promote = (
        session.tool_overrides if session.tool_overrides.disabled_tools else None
    )
    if tool_overrides_to_promote is not None and not store._persistence_accepts_kwarg(
        store.persistence.promote_console_conversation_bundle, "tool_overrides"
    ):
        raise RuntimeError("Persistence adapter cannot store staged tool overrides.")
    return tool_overrides_to_promote


def set_tool_overrides(
    store: Any,
    session_id: str,
    overrides: ConsoleSessionToolOverrides,
    *,
    expected_revision: int | None = None,
) -> ConsoleSessionToolOverrides:
    """Validate and store per-session tool overrides under caller-owned fences."""
    validated = validate_session_tool_overrides_argument(overrides)
    session = store._session_or_raise(session_id)
    check_expected_override_revision(
        session.tool_overrides.revision, expected_revision
    )
    session.tool_overrides = validated
    if not validated.blocks_send and (
        validated.disabled_tools or validated.revision > 0
    ):
        session.has_user_work = True
    store._bump_payload_revision(session_id)
    return session.tool_overrides


def reset_tool_overrides(
    store: Any,
    session_id: str,
    *,
    expected_revision: int | None = None,
) -> ConsoleSessionToolOverrides:
    """Explicit recovery action clearing disabled tools under caller-owned fences."""
    from .console_tool_overrides import reset_tool_overrides as build_reset_tool_overrides

    session = store._session_or_raise(session_id)
    check_expected_override_revision(
        session.tool_overrides.revision, expected_revision
    )
    session.tool_overrides = build_reset_tool_overrides(session.tool_overrides)
    session.has_user_work = True
    store._bump_payload_revision(session_id)
    return session.tool_overrides


async def prepare_hydrate_tool_overrides(
    store: Any, session_id: str
) -> tuple[bool, Any]:
    """Snapshot session identity and load persisted tool overrides off-loop."""
    with store._preparation_lock:
        session = store._session_or_raise(session_id)
        initial_overrides = session.tool_overrides
        initial_incarnation = session.incarnation_id
        initial_binding = session.conversation_binding_revision
        conversation_id = session.persisted_conversation_id
    if conversation_id is None:
        return False, (
            session,
            initial_overrides,
            initial_incarnation,
            initial_binding,
            None,
            None,
        )
    if initial_overrides.read_status is not ToolOverrideReadStatus.UNHYDRATED:
        return True, initial_overrides
    reader = getattr(store.persistence, "get_conversation_tool_overrides", None)
    if not callable(reader):
        loaded = ConsoleSessionToolOverrides()
    else:
        db = getattr(store.persistence, "db", None)
        is_memory_db = (
            getattr(db, "is_memory_db", None) is True
            or str(getattr(db, "db_path", "")) == ":memory:"
        )

        def _read() -> ConsoleSessionToolOverrides:
            if db is not None and not is_memory_db:
                from tldw_chatbook.DB.base_db import operation_owned_connection

                with operation_owned_connection(db):
                    raw_loaded = reader(str(conversation_id))
            else:
                raw_loaded = reader(str(conversation_id))
            if isinstance(raw_loaded, ConsoleSessionToolOverrides):
                return raw_loaded
            return ConsoleSessionToolOverrides(
                read_status=ToolOverrideReadStatus.CORRUPT,
                error_detail="Invalid tool overrides returned by persistence.",
            )

        try:
            loaded = _read() if is_memory_db else await asyncio.to_thread(_read)
        except Exception as exc:  # noqa: BLE001 - fail closed on unreadable overrides.
            loaded = ConsoleSessionToolOverrides(
                read_status=ToolOverrideReadStatus.CORRUPT,
                error_detail=(
                    f"Failed to read stored tool overrides ({type(exc).__name__})."
                ),
            )
    return False, (
        session,
        initial_overrides,
        initial_incarnation,
        initial_binding,
        conversation_id,
        loaded,
    )


def apply_hydrate_tool_overrides(
    store: Any, session_id: str, plan: tuple[Any, ...]
) -> ConsoleSessionToolOverrides:
    """Commit hydrated overrides under caller-owned fork/preparation fences."""
    (
        session,
        initial_overrides,
        initial_incarnation,
        initial_binding,
        conversation_id,
        loaded,
    ) = plan
    current = store._sessions.get(session_id)
    if conversation_id is None:
        if (
            current is session
            and current.incarnation_id == initial_incarnation
            and current.conversation_binding_revision == initial_binding
            and current.persisted_conversation_id is None
            and current.tool_overrides == initial_overrides
            and current.tool_overrides.read_status is ToolOverrideReadStatus.UNHYDRATED
        ):
            current.tool_overrides = ConsoleSessionToolOverrides()
            current.tool_overrides_durable_revision = 0
            current.tool_overrides_persisted_revision = 0
        return current.tool_overrides if current is not None else initial_overrides
    if (
        current is session
        and current.incarnation_id == initial_incarnation
        and current.conversation_binding_revision == initial_binding
        and current.persisted_conversation_id == conversation_id
        and current.tool_overrides == initial_overrides
    ):
        assert isinstance(loaded, ConsoleSessionToolOverrides)
        current.tool_overrides = loaded
        hydrated_rev = loaded.revision if not loaded.blocks_send else 0
        current.tool_overrides_durable_revision = hydrated_rev
        current.tool_overrides_persisted_revision = hydrated_rev
        return current.tool_overrides
    assert isinstance(loaded, ConsoleSessionToolOverrides)
    return current.tool_overrides if current is not None else loaded


async def hydrate_tool_overrides(
    store: Any, session_id: str
) -> ConsoleSessionToolOverrides:
    """Hydrate one restored session's tool overrides off-loop when persisted."""
    done, result = await prepare_hydrate_tool_overrides(store, session_id)
    if done:
        return result
    with store._fork_source_transition(session_id), store._preparation_lock:
        return apply_hydrate_tool_overrides(store, session_id, result)


def mark_tool_overrides_durable(
    store: Any,
    session_id: str,
    revision: int,
    *,
    expected_conversation_id: str | None = None,
    expected_incarnation_id: str | None = None,
    expected_binding_revision: int | None = None,
    persisted_revision: int | None = None,
) -> bool:
    """Record confirmed durable CAS revision (and optional persisted edit rev)."""
    if type(revision) is not int or isinstance(revision, bool) or revision < 0:
        raise ValueError("revision must be a non-negative integer")
    if persisted_revision is not None and (
        type(persisted_revision) is not int
        or isinstance(persisted_revision, bool)
        or persisted_revision < 0
    ):
        raise ValueError("persisted_revision must be a non-negative integer")
    with store._preparation_lock:
        session = store._sessions.get(session_id)
        if session is None:
            return False
        if (
            expected_conversation_id is not None
            and session.persisted_conversation_id != expected_conversation_id
        ):
            return False
        if (
            expected_incarnation_id is not None
            and session.incarnation_id != expected_incarnation_id
        ):
            return False
        if (
            expected_binding_revision is not None
            and session.conversation_binding_revision != expected_binding_revision
        ):
            return False
        session.tool_overrides_durable_revision = revision
        if persisted_revision is not None:
            session.tool_overrides_persisted_revision = persisted_revision
        return True
