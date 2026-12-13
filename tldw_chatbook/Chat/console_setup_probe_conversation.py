"""The saved conversation setup's test message goes to (TASK-34100.28 AC#6).

A probe is saved to a conversation titled "Setup test · <provider> · <model>",
and a later test of the same provider and model reuses it. The reuse key is a
local conversation mark, ``setup_probe:<digest>``, where the digest is a hash
of the provider and model. It is never the title (the user can rename it) and
never the conversation's saved provider or model (a later chat in it can
change them). Local marks are local-only and never synced.

The probe never activates the session it runs in, so Console's active tab,
and with it ``_receipt_is_on_screen``, never changes:

* an open Console tab already bound to the conversation is used as it is;
* otherwise the saved conversation is hydrated with ``activate=False`` (the
  Buddy ``_restore_saved`` precedent);
* otherwise a new session is created with ``activate=False``, in the global
  workspace, with a generic assistant and no workspace or persona defaults.

A session the probe opened is closed after the turn (:func:`close_probe_session`);
the conversation stays in History.

API (consumed by ``console_setup_probe.py`` and TASK-34100.29):
:func:`probe_conversation_title`, :func:`probe_mark_type`,
:func:`find_probe_conversation`, :func:`remember_probe_conversation`,
:func:`open_probe_session`, :func:`close_probe_session`.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from typing import Any

from loguru import logger

def _key(provider: str, model: str) -> tuple[str, str]:
    from tldw_chatbook.provider_registry import normalize_provider_config_key

    return normalize_provider_config_key(str(provider or "").strip()), str(
        model or ""
    ).strip()


def _shown_model(model: str) -> str:
    """A model file's name when the id is a path; any other id as it is.

    After setup, a llama.cpp model id is the GGUF's absolute path (review
    round r2, V2-5): the title keeps the file name, so it stays short and
    never carries the home folder. ``org/model`` ids are not paths.
    """
    from pathlib import PurePosixPath, PureWindowsPath

    text = str(model).strip()
    if text.startswith(("/", "~", "./", "../")):
        return PurePosixPath(text).name or text
    windows = PureWindowsPath(text)
    if windows.drive or text.startswith("\\\\"):
        return windows.name or text
    return text


def probe_conversation_title(provider: str, model: str) -> str:
    """The title a new probe conversation gets.

    Args:
        provider: The provider key.
        model: The model id; a path shows as its file name (the reuse mark
            still keys on the full id).

    Returns:
        "Setup test · <provider display name> · <model>".
    """
    from .provider_catalog import provider_display_name

    return f"Setup test · {provider_display_name(provider)} · {_shown_model(model)}"


def probe_mark_type(provider: str, model: str) -> str:
    """The durable local mark that finds a provider and model's conversation."""
    from .conversation_local_marks_service import ConversationLocalMarksService

    key, model_id = _key(provider, model)
    digest = hashlib.sha256(f"{key}\0{model_id}".encode()).hexdigest()[:32]
    return ConversationLocalMarksService.SETUP_PROBE_PREFIX + digest


def _marks(app: Any) -> Any | None:
    service = app.conversation_local_marks_service
    if service is None and app.console_runtime is not None:
        service = app.console_runtime._console_local_marks_service()
    return service


def _conversation_available(app: Any, conversation_id: str) -> bool:
    service = app.local_chat_conversation_service
    if service is None:
        return False
    try:
        record = service.get_conversation_metadata(conversation_id)
    except Exception:  # noqa: BLE001 -- an unreadable record is not reused
        return False
    return bool(
        record
        and not record.get("deleted")
        and record.get("runtime_backend", "local") == "local"
    )


def find_probe_conversation(app: Any, provider: str, model: str) -> str | None:
    """Return the newest saved probe conversation for this provider and model.

    Args:
        app: The application (its local marks and conversation services).
        provider: The provider key.
        model: The model id.

    Returns:
        The conversation id, or ``None`` when none exists or all were deleted.
    """
    service = _marks(app)
    if service is None:
        return None
    try:
        candidates = service.list_marked_conversation_ids(
            probe_mark_type(provider, model), limit=20
        )
    except Exception as exc:  # noqa: BLE001 -- no reuse is a safe answer
        logger.debug("setup probe mark read failed ({})", type(exc).__name__)
        return None
    return next(
        (cid for cid in candidates if _conversation_available(app, cid)), None
    )


def remember_probe_conversation(
    app: Any, conversation_id: str, provider: str, model: str
) -> None:
    """Mark ``conversation_id`` as this provider and model's probe conversation."""
    service = _marks(app)
    if service is None or not conversation_id:
        return
    service.set_mark(conversation_id, probe_mark_type(provider, model))


def _probe_settings(controller: Any, provider: str, model: str) -> Any:
    """The settings a new chat with this provider and model starts from."""
    from .console_session_settings import (
        ConsoleSessionSettings,
        default_console_session_settings,
    )

    config_provider = getattr(controller, "_provider_config", None)
    config = config_provider() if callable(config_provider) else None
    if not config:
        return ConsoleSessionSettings(provider=provider, model=model)
    settings = default_console_session_settings(config, provider, model)
    return replace(settings, provider=provider, model=model)


async def _hydrate(app: Any, store: Any, conversation_id: str) -> Any | None:
    from .console_conversation_hydration import (
        hydrate_console_generation_settings,
        hydrate_console_session,
        load_console_conversation_tree,
        prepare_console_session_data,
    )

    tree = await load_console_conversation_tree(app, conversation_id)
    conversation = (tree or {}).get("conversation", {})
    if conversation.get("id") != conversation_id:
        return None
    hydration = hydrate_console_generation_settings(
        app.app_config or {}, conversation
    )
    prepared = await prepare_console_session_data(
        app=app, store=store, conversation_id=conversation_id, tree=tree
    )
    return await hydrate_console_session(
        app=app,
        store=store,
        conversation_id=conversation_id,
        tree=tree,
        settings=hydration.settings,
        generation_durable_snapshot=hydration.durable_snapshot,
        generation_metadata_status=hydration.metadata_status,
        target_scope_type="global" if not conversation.get("workspace_id") else None,
        activate=False,
        prepared_data=prepared,
    )


async def open_probe_session(
    app: Any, controller: Any, provider: str, model: str
) -> tuple[Any, bool]:
    """Find or create the probe's session without activating it.

    Args:
        app: The application.
        controller: The runtime's ``ConsoleChatController``.
        provider: The provider key.
        model: The model id.

    Returns:
        ``(session, opened)``: ``opened`` is True when this call added the
        session to the store, so the caller closes it afterwards.
    """
    from .console_chat_models import CONSOLE_GLOBAL_WORKSPACE_ID

    store = controller.store
    conversation_id = find_probe_conversation(app, provider, model)
    if conversation_id is not None:
        open_tab = next(
            (
                row
                for row in store.sessions()
                if row.persisted_conversation_id == conversation_id
            ),
            None,
        )
        if open_tab is not None:
            return open_tab, False
        try:
            restored = await _hydrate(app, store, conversation_id)
        except Exception as exc:  # noqa: BLE001 -- a new conversation still tests
            restored = None
            logger.warning(
                "setup probe conversation could not be reopened ({})",
                type(exc).__name__,
            )
        if restored is not None:
            return restored, True
    session = store.create_session(
        title=probe_conversation_title(provider, model),
        workspace_id=CONSOLE_GLOBAL_WORKSPACE_ID,
        settings=_probe_settings(controller, provider, model),
        assistant_kind=None,
        activate=False,
    )
    return session, True


async def close_probe_session(app: Any, controller: Any, session_id: str) -> None:
    """Close a session the probe opened; the saved conversation is kept."""
    runtime = app.console_runtime
    if not any(row.id == session_id for row in controller.store.sessions()):
        return
    try:
        if runtime is not None and getattr(runtime, "chat_store", None) is controller.store:
            impact = controller.lifecycle_impact(session_id=session_id)
            await runtime.close_session(session_id, expected_revision=impact.revision)
        else:
            controller.store.close_session(session_id)
    except Exception as exc:  # noqa: BLE001 -- a leftover tab is not a failed test
        logger.warning(
            "setup probe session could not be closed ({})", type(exc).__name__
        )
