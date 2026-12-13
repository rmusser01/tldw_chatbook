"""Screen wiring between ConsoleToolsInspectorController, ConsoleInspectorRail, and ChatScreen.

Keeps ``UI/Console_Modules/tools_inspector.py`` free of Textual imports and
keeps ``ChatScreen`` within its module-size ratchet by housing all Tools
Inspector gather/save/invalidation/modal glue here.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
import copy
import dataclasses
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from loguru import logger
from textual.app import ScreenStackError
from textual.css.query import NoMatches, QueryError
from textual.dom import NoScreen

from ...Agents.agent_models import TERMINAL_RUN_STATUSES
from ...Chat.console_chat_models import (
    MAX_DISABLED_TOOLS,
    ConsoleSessionToolOverrides,
    ToolOverrideConflictError,
    ToolOverrideReadStatus,
    is_valid_canonical_tool_id,
)
from ...Chat.console_library_policy import ConsoleAssistantLibraryAccess
from ...Chat.console_rail_state import CONSOLE_TOOLS_DISCLOSURE_ID
from ...Chat.console_tool_inventory import (
    CORRUPT_OVERRIDES_WARNING,
    ConsoleToolInventorySnapshot,
    ConsoleToolItem,
    gather_console_tool_inventory,
)
from ...Chat.console_tool_overrides import (
    reset_tool_overrides as build_reset_tool_overrides,
    with_group_toggled,
    with_tool_toggled,
)
from ...Constants import TAB_SETTINGS
from ...Widgets.Console.console_tools_inspector_section import (
    ConsoleToolsInspectorSection,
)
from ..Navigation.main_navigation import NavigateToScreen
from .tools_inspector import ConsoleToolsInspectorController


ACTIVE_SUBAGENTS_WARNING = (
    "Active subagents keep their current tool list; changes take effect on the next run."
)
_STATE_ATTR = "_console_tools_state"


@dataclass(slots=True)
class _ScreenToolsState:
    """Per-screen runtime state for the Console Inspector Tools section."""

    controller: ConsoleToolsInspectorController
    corrupt_reset_pending: set[tuple[Any, ...]] = field(default_factory=set)
    failed_save_errors: dict[tuple[Any, ...], str] = field(default_factory=dict)
    active_save_workers: dict[tuple[Any, ...], Any] = field(default_factory=dict)
    pending_saves: dict[
        tuple[Any, ...], tuple[Any, Any, ConsoleSessionToolOverrides, int | None]
    ] = field(default_factory=dict)
    last_scope_key: tuple[Any, ...] | None = None
    last_invalidation_key: tuple[Any, ...] | None = None
    last_run_active: bool = False
    last_run_history_len: int = 0
    last_subagents_warning: str | None = None
    last_override_summary_sig: tuple[Any, ...] | None = None


def _app_instance(screen: Any) -> Any | None:
    try:
        return screen.app_instance
    except AttributeError:
        return None


def _read_app_config(app: Any | None) -> Mapping[str, Any]:
    if app is None:
        return {}
    try:
        cfg = app.app_config
    except AttributeError:
        cfg = None
    if isinstance(cfg, Mapping):
        return cfg
    return {}


def _read_workspace_registry(app: Any | None) -> Any | None:
    if app is None:
        return None
    try:
        return app.workspace_registry_service
    except AttributeError:
        return None


def _read_persona_service(app: Any | None) -> Any | None:
    if app is None:
        return None
    try:
        return app.local_character_persona_service
    except AttributeError:
        return None


def _read_consent_service(app: Any | None) -> Any | None:
    if app is None:
        return None
    try:
        return app.change_review_consent_service
    except AttributeError:
        return None


def _read_mcp_service(app: Any | None) -> Any | None:
    if app is None:
        return None
    try:
        return app.unified_mcp_service
    except AttributeError:
        return None


def _read_skills_service(app: Any | None) -> Any | None:
    if app is None:
        return None
    try:
        return app.skills_scope_service
    except AttributeError:
        return None


def _read_raw_cli_runtime(app: Any | None) -> Any | None:
    if app is None:
        return None
    try:
        return app.raw_cli_runtime
    except AttributeError:
        return None


def _read_mcp_counts(app: Any | None) -> tuple[Any, ...]:
    if app is None:
        return (None, None, None)
    try:
        tool_cnt = app.console_tool_count
    except AttributeError:
        tool_cnt = None
    try:
        mcp_cnt = app.console_mcp_tool_count
    except AttributeError:
        mcp_cnt = None
    try:
        not_conn = app.console_mcp_not_connected_count
    except AttributeError:
        not_conn = None
    return (tool_cnt, mcp_cnt, not_conn)


def _get_store(screen: Any, *, ensure: bool = False) -> Any | None:
    store = getattr(screen, "_console_chat_store", None)
    if store is None and ensure:
        ensurer = getattr(screen, "_ensure_console_chat_store", None)
        if callable(ensurer):
            try:
                store = ensurer()
            except Exception:  # noqa: BLE001 -- bare test shells may omit store
                store = None
    return store


def _active_session(store: Any | None) -> Any | None:
    if store is None:
        return None
    active_id = getattr(store, "active_session_id", None)
    if not active_id:
        return None
    try:
        sessions = store.sessions()
    except Exception:  # noqa: BLE001
        return None
    for session in sessions:
        if getattr(session, "id", None) == active_id:
            return session
    return None


def _session_identity(session: Any | None) -> tuple[Any, ...] | None:
    if session is None:
        return None
    return (
        getattr(session, "id", None),
        getattr(session, "incarnation_id", None),
        getattr(session, "persisted_conversation_id", None),
        getattr(session, "conversation_binding_revision", None),
    )


def _active_session_and_store(
    screen: Any, *, ensure_store: bool = False
) -> tuple[Any | None, Any | None]:
    store = _get_store(screen, ensure=ensure_store)
    return store, _active_session(store)


def handles_console_tools(screen: Any) -> bool:
    """Return True when ``screen`` hosts a Console chat store/rail."""
    if screen is None:
        return False
    return callable(getattr(screen, "_ensure_console_chat_store", None)) or (
        getattr(screen, "_console_chat_store", None) is not None
    )


def active_tool_overrides_corrupt(screen: Any) -> bool:
    """Return True iff the viewed session carries CORRUPT stored overrides."""
    _store, session = _active_session_and_store(screen, ensure_store=False)
    if session is None:
        return False
    overrides = getattr(session, "tool_overrides", None)
    return (
        isinstance(overrides, ConsoleSessionToolOverrides)
        and overrides.read_status is ToolOverrideReadStatus.CORRUPT
    )


def current_tools_snapshot(screen: Any) -> ConsoleToolInventorySnapshot | None:
    """Return existing Tools snapshot if initialized, without forcing boot creation."""
    state: _ScreenToolsState | None = (
        screen.__dict__.get(_STATE_ATTR) if hasattr(screen, "__dict__") else None
    )
    if state is None:
        return None
    return state.controller.snapshot


def _section_widget(screen: Any) -> ConsoleToolsInspectorSection | None:
    try:
        return screen.query_one("#console-tools-section", ConsoleToolsInspectorSection)
    except (NoMatches, QueryError):
        return None


def _is_active_console_screen(screen: Any) -> bool:
    checker = getattr(screen, "_is_active_console_screen", None)
    if callable(checker):
        try:
            return bool(checker())
        except Exception:  # noqa: BLE001
            return False
    try:
        app = screen.app
    except Exception:  # noqa: BLE001
        return False
    try:
        return app.screen is screen
    except ScreenStackError:
        return False


def is_tools_section_visible(screen: Any) -> bool:
    """Return True only when ``screen`` is active, Inspect rail is open, and Tools is expanded."""
    if not getattr(screen, "is_mounted", False) or not getattr(
        screen, "is_attached", False
    ):
        return False
    if not _is_active_console_screen(screen):
        return False
    rail_displayed_fn = getattr(screen, "_is_console_widget_displayed", None)
    if callable(rail_displayed_fn):
        if not rail_displayed_fn("console-right-rail"):
            return False
    else:
        try:
            rail = screen.query_one("#console-right-rail")
            if not (bool(rail.display) and rail.styles.display != "none"):
                return False
        except (NoMatches, QueryError):
            return False
    section = _section_widget(screen)
    return bool(section is not None and section.open)


def active_subagents_warning(screen: Any) -> str | None:
    """Return an advisory string when live non-terminal subagents exist for the chat."""
    store, session = _active_session_and_store(screen, ensure_store=False)
    if session is None:
        return None
    agent = getattr(screen, "_agent", None)
    bridge = None
    if agent is not None:
        ensure_bridge = getattr(agent, "_ensure_console_agent_bridge", None)
        if callable(ensure_bridge):
            try:
                bridge = ensure_bridge()
            except Exception:  # noqa: BLE001
                bridge = None
    if bridge is None:
        bridge = getattr(screen, "_console_agent_bridge", None)
    if bridge is None:
        return None
    fleet_snapshot = getattr(bridge, "fleet_snapshot", None)
    if not callable(fleet_snapshot):
        return None
    candidates: list[str] = []
    conv_id = getattr(session, "persisted_conversation_id", None)
    if conv_id:
        candidates.append(str(conv_id))
    session_id = getattr(session, "id", None)
    if session_id and str(session_id) not in candidates:
        candidates.append(str(session_id))
    for key in candidates:
        try:
            handles = fleet_snapshot(key) or ()
        except Exception:  # noqa: BLE001
            continue
        if any(
            getattr(handle, "status", None) not in TERMINAL_RUN_STATUSES
            for handle in handles
        ):
            return ACTIVE_SUBAGENTS_WARNING
    return None


def warm_tokenizer_fn(screen: Any) -> Callable[[str], int] | None:
    """Return an exact schema tokenizer only if the screen's tokenizer is already warm."""
    store, session = _active_session_and_store(screen, ensure_store=False)
    if store is None or session is None:
        return None
    try:
        settings = store.effective_session_settings(session.id)
    except Exception:  # noqa: BLE001
        return None
    provider = str(getattr(settings, "provider", "") or "").strip()
    model = str(getattr(settings, "model", "") or "").strip()
    if not model:
        return None

    from ...Chat.console_session_settings import _estimate_tokens_locally
    from . import console_spend_projection as spend

    try:
        ready = spend.console_tokenizer_display_ready(screen, model, provider)
    except Exception:  # noqa: BLE001
        return None
    if not ready:
        return None

    def _count(payload: str) -> int:
        return _estimate_tokens_locally(
            [{"role": "system", "content": payload}],
            model,
            provider,
        )

    return _count


def _scope_keys_and_run_active(
    screen: Any,
) -> tuple[tuple[Any, ...] | None, tuple[Any, ...] | None, bool, tuple[Any, ...]]:
    """Compute lightweight in-memory scope and invalidation fingerprints without DB I/O."""
    from tldw_chatbook import config
    from tldw_chatbook.Chat.console_chat_models import FEEDBACK_ACTIVE_RUN_STATUSES

    store, session = _active_session_and_store(screen, ensure_store=False)
    scope_key = (id(store), _session_identity(session)) if session is not None else None
    app = _app_instance(screen)
    registry = _read_workspace_registry(app)
    consent = _read_consent_service(app)
    raw_cli = _read_raw_cli_runtime(app)
    chat_ctrl = getattr(screen, "_console_chat_controller", None)
    session_id = getattr(session, "id", None) if session is not None else None
    run_active = False
    run_history: tuple[Any, ...] = ()
    if chat_ctrl is not None and session_id:
        try:
            run_status = chat_ctrl.run_state_for(session_id).status
            run_active = run_status in FEEDBACK_ACTIVE_RUN_STATUSES
        except Exception:  # noqa: BLE001
            run_active = False
        history_fn = getattr(chat_ctrl, "run_state_history_for", None)
        if callable(history_fn):
            try:
                run_history = tuple(history_fn(session_id) or ())
            except Exception:  # noqa: BLE001
                run_history = ()

    if session is None:
        return None, None, run_active, run_history

    one_shot = False
    if store is not None and session_id:
        try:
            one_shot = bool(store.session_one_shot_prefill(session_id))
        except Exception:  # noqa: BLE001
            one_shot = False

    policy_holder = getattr(session, "library_policy_holder", None)
    policy_snap = getattr(policy_holder, "snapshot", None)
    overrides = getattr(session, "tool_overrides", None)
    project_state = getattr(session, "project_instruction_state", None)
    raw_cli_sig = (
        (getattr(raw_cli, "permitted", False), getattr(raw_cli, "armed", False))
        if raw_cli is not None
        else None
    )
    invalidation_key = (
        getattr(session, "workspace_id", None),
        getattr(session, "ephemeral", False),
        getattr(session, "assistant_kind", None),
        getattr(session, "assistant_id", None),
        getattr(session, "identity_revision", None),
        getattr(session, "runtime_backend", None),
        project_state,
        one_shot,
        policy_snap,
        getattr(overrides, "read_status", None),
        getattr(overrides, "disabled_tools", None),
        getattr(registry, "mutation_generation", None),
        getattr(consent, "admission_revision", None),
        config.current_config_identity(),
        _read_mcp_counts(app),
        raw_cli_sig,
    )
    return scope_key, invalidation_key, run_active, run_history


def _refresh_context_and_authority_surfaces(screen: Any) -> None:
    """Propagate synchronous override changes into Summary, Authority, and Controls."""
    sync_summary = getattr(screen, "_sync_console_settings_summary", None)
    if callable(sync_summary):
        try:
            sync_summary()
        except Exception:  # noqa: BLE001
            pass
    sync_all = getattr(screen, "_sync_console_rail_and_controls", None)
    if callable(sync_all):
        try:
            sync_all()
            return
        except Exception:  # noqa: BLE001
            pass
    req_sync = getattr(screen, "_request_console_control_bar_sync", None)
    if callable(req_sync):
        try:
            req_sync()
        except Exception:  # noqa: BLE001
            pass


def _sync_section_from_controller(
    screen: Any,
    state: _ScreenToolsState,
    snapshot: ConsoleToolInventorySnapshot | None = None,
) -> None:
    target_snap = snapshot if snapshot is not None else state.controller.snapshot
    _store, session = _active_session_and_store(screen, ensure_store=False)
    overrides = getattr(session, "tool_overrides", None) if session is not None else None
    summary = state.controller.collapsed_header_summary(
        overrides if isinstance(overrides, ConsoleSessionToolOverrides) else None
    )
    warning = active_subagents_warning(screen)
    state.last_subagents_warning = warning
    state.last_override_summary_sig = (
        getattr(overrides, "read_status", None),
        getattr(overrides, "disabled_tools", None),
    )
    section = _section_widget(screen)
    try:
        rail = screen.query_one("#console-right-rail")
    except (NoMatches, QueryError):
        rail = None
    if rail is not None:
        rail._tools_snapshot = target_snap
        if section is not None:
            rail._tools_open = bool(section.open)
    if section is not None:
        section.sync_state(
            target_snap,
            summary=summary,
            active_subagents_warning=warning,
        )


def _find_tool_item(
    snapshot: ConsoleToolInventorySnapshot, canonical_id: str
) -> ConsoleToolItem | None:
    for group in snapshot.groups:
        for item in group.items:
            if item.canonical_id == canonical_id:
                return item
    return None


def _owned_plugin_profile_ids(skills_svc: Any | None, workspace_id: str | None) -> frozenset[str]:
    if skills_svc is None:
        return frozenset()
    local_svc = getattr(skills_svc, "local_service", None)
    plugins = getattr(local_svc, "plugin_service", None)
    if plugins is None or not callable(getattr(plugins, "capture_maximum", None)):
        return frozenset()
    try:
        maximum = plugins.capture_maximum(workspace_id)
    except Exception:  # noqa: BLE001 -- fail closed: unowned plugins stay excluded
        return frozenset()
    proof = maximum.get("_plugin_requirement_ceiling") if isinstance(maximum, Mapping) else None
    originals = getattr(proof, "originals", ()) if proof is not None else ()
    owned: set[str] = set()
    for _token, snap in originals:
        raw_mappings = getattr(snap, "mappings_json", None)
        selection = getattr(snap, "selection", None) or ()
        inspection = getattr(snap, "inspection", None)
        inventory = getattr(inspection, "inventory", None) or {}
        if not isinstance(raw_mappings, str):
            continue
        try:
            mappings = json.loads(raw_mappings)
        except Exception:  # noqa: BLE001
            continue
        for row in mappings:
            if not isinstance(row, Mapping):
                continue
            comp_id = row.get("component_id")
            comp = inventory.get(comp_id)
            if (
                row.get("kind") == "tool"
                and comp_id in selection
                and getattr(comp, "kind", None) == "mcp"
            ):
                target = str(row.get("target_reference") or "")
                profile = target.partition("::")[0].removeprefix("local:")
                if profile:
                    owned.add(profile)
    return frozenset(owned)


def _capture_canvas_available(screen: Any) -> bool:
    runtime = getattr(screen, "_console_runtime_ref", None)
    if runtime is not None:
        fn = getattr(runtime, "canvas_enabled", None)
        if callable(fn):
            try:
                return bool(fn())
            except Exception:  # noqa: BLE001
                return False
    # load_settings() does not carry [canvas] into app_config (TASK-34000.53),
    # so read the gate through Canvas's own reader, which also honours the
    # TLDW_CANVAS_ENABLED override.
    from ...Canvas.config_policy import get_canvas_execution_enabled

    try:
        return bool(get_canvas_execution_enabled())
    except Exception:  # noqa: BLE001
        return True


def _extract_admitted_workspace_roots(
    admitted: Sequence[Any],
) -> tuple[tuple[str, ...], bool, str | None]:
    """Unwrap ``LocalRoot``, ``RemoteRoot``, and path authorities for Tools display."""
    from ...Tools.remote_root_types import (
        LocalRoot,
        RemoteRoot,
        display_uri,
        local_root_path,
    )

    admitted_roots: list[str] = []
    local_labels: list[str] = []
    remote_labels: list[str] = []
    any_write = False
    for auth in admitted:
        if getattr(auth, "allow_write", False):
            any_write = True
        raw_root = getattr(auth, "root", None)
        if raw_root is None:
            continue
        if isinstance(raw_root, RemoteRoot):
            uri = display_uri(raw_root)
            alias = str(getattr(auth, "alias", "") or raw_root.alias or "").strip()
            admitted_roots.append(uri)
            remote_labels.append(alias or raw_root.root.name or str(raw_root.root))
            continue
        if isinstance(raw_root, (LocalRoot, Path)):
            local_path = local_root_path(
                raw_root, site="tools_inspector_wiring._resolve_service_inputs"
            )
        else:
            raw_text = str(raw_root).strip()
            if not raw_text:
                continue
            local_path = Path(raw_text)
        path_str = str(local_path)
        if path_str:
            admitted_roots.append(path_str)
            local_labels.append(local_path.name or path_str)

    workspace_banner: str | None = None
    if admitted_roots:
        mode = "rw" if any_write else "ro"
        if local_labels and remote_labels:
            workspace_banner = f"Local + SSH: {len(admitted_roots)} folders ({mode})"
        elif remote_labels:
            workspace_banner = (
                f"SSH: {remote_labels[0]} ({mode})"
                if len(remote_labels) == 1
                else f"SSH: {len(remote_labels)} folders ({mode})"
            )
        elif len(local_labels) == 1:
            workspace_banner = f"Local: {local_labels[0]} ({mode})"
        else:
            workspace_banner = f"Local: {len(local_labels)} folders ({mode})"
    return tuple(admitted_roots), any_write, workspace_banner


def _resolve_profile_provider_available(app: Any | None, ephemeral: bool) -> bool:
    """Resolve whether Personal Context tools are ready for this session."""
    if ephemeral or app is None:
        return False
    try:
        getter = app.get_personal_context_service
    except AttributeError:
        return False
    if not callable(getter):
        return False
    try:
        service = getter()
    except Exception:  # noqa: BLE001 -- fail closed when bootstrap fails
        return False
    if service is None:
        return False
    status_fn = getattr(service, "status", None)
    if callable(status_fn):
        try:
            st = status_fn()
        except Exception:  # noqa: BLE001 -- fail closed on unreadable status
            return False
        runtime_enabled = getattr(st, "runtime_enabled", None)
        if runtime_enabled is not None:
            return bool(runtime_enabled)
        return str(getattr(st, "state", "") or "").lower() == "ready"
    return True


def _capture_runtime_surface_hints(
    screen: Any, *, app: Any | None, chat_ctrl: Any | None
) -> dict[str, Any]:
    """Capture UI-owned confirm-surface availability on the UI loop."""
    skill_mod = getattr(screen, "_skill", None)
    if chat_ctrl is not None:
        return {
            "chat_ctrl": chat_ctrl,
            "bridge": getattr(chat_ctrl, "_agent_bridge", None),
            "worktree_surface_ok": bool(
                getattr(chat_ctrl, "worktree_confirmation_enabled", False) is True
            ),
            "chat_create_ok": bool(
                getattr(chat_ctrl, "set_pending_chat_create", None) is not None
                and getattr(chat_ctrl, "complete_agent_chat_create", None) is not None
            ),
            "skill_script_surface_ok": bool(
                app is not None
                and getattr(chat_ctrl, "set_pending_skill_script", None) is not None
            ),
            "skill_install_surface_ok": bool(
                app is not None
                and getattr(chat_ctrl, "set_pending_skill_install", None) is not None
            ),
            "library_factory_ok": (
                getattr(chat_ctrl, "_library_provider_factory", None) is not None
            ),
        }
    return {
        "chat_ctrl": None,
        "bridge": getattr(screen, "_console_agent_bridge", None),
        "worktree_surface_ok": bool(
            app is not None
            and callable(getattr(screen, "_set_console_pending_worktree_merge", None))
        ),
        "chat_create_ok": bool(
            callable(getattr(skill_mod, "_set_console_pending_chat_create", None))
            and callable(getattr(screen, "_complete_agent_chat_create", None))
        ),
        "skill_script_surface_ok": bool(
            app is not None
            and callable(getattr(skill_mod, "_set_console_pending_skill_script", None))
        ),
        "skill_install_surface_ok": bool(
            app is not None
            and callable(getattr(skill_mod, "_set_console_pending_skill_install", None))
        ),
        "library_factory_ok": True,
    }


def _resolve_runtime_flags(
    *,
    session_copy: Any,
    app: Any | None,
    skills_svc: Any | None,
    library_allowed: bool,
    direct_lib: bool,
    ephemeral: bool | None = None,
    chat_ctrl: Any | None = None,
    bridge: Any | None = None,
    worktree_surface_ok: bool = False,
    chat_create_ok: bool = False,
    skill_script_surface_ok: bool = False,
    skill_install_surface_ok: bool = False,
    library_factory_ok: bool = True,
) -> dict[str, bool]:
    """Resolve live session runtime feature flags keyed by runtime schema.name."""
    from ...Agents.agent_models import (
        CHECK_AGENTS_TOOL_NAME,
        DISCARD_AGENT_WORKTREE_TOOL_NAME,
        FORK_CHAT_TOOL_NAME,
        INSTALL_SKILL_TOOL_NAME,
        LIST_PEER_AGENTS_TOOL_NAME,
        MERGE_AGENT_WORKTREE_TOOL_NAME,
        NEW_CHAT_TOOL_NAME,
        PREPARE_MANAGED_SKILL_PROMOTION_TOOL_NAME,
        PROPOSE_NEW_SKILL_TOOL_NAME,
        READ_AGENT_MESSAGES_TOOL_NAME,
        REPORT_TO_SUPERVISOR_TOOL_NAME,
        RUN_LOG_SLICE_TOOL_NAME,
        RUN_LOG_STATS_TOOL_NAME,
        RUN_SKILL_SCRIPT_TOOL_NAME,
        SEARCH_RUN_LOG_TOOL_NAME,
        SEND_TO_AGENT_TOOL_NAME,
        SEND_TO_PEER_TOOL_NAME,
        SKILL_FILE_TOOL_NAME,
        SPAWN_TOOL_NAME,
        WAIT_AGENTS_TOOL_NAME,
    )
    from ...Agents import agent_service as agent_service_module
    from ...Chat import console_agent_bridge
    from ...Chat.console_agent_preparation import resolve_local_skills_service
    from ...Skills_Interop.skill_script_runner import sandbox_supported

    budget = console_agent_bridge.console_run_budget()
    spawn_enabled = budget.max_subagents > 0
    max_live = agent_service_module.coerce_max_live_subagents(
        agent_service_module.setting(
            agent_service_module.MAX_LIVE_SUBAGENTS_KEY,
            agent_service_module.DEFAULT_MAX_LIVE_SUBAGENTS,
        )
    )
    fleet_max_live = max_live if spawn_enabled else 1
    fleet_active = fleet_max_live > 1

    if chat_ctrl is not None:
        if bridge is None:
            bridge = getattr(chat_ctrl, "_agent_bridge", None)
        worktree_surface_ok = bool(
            getattr(chat_ctrl, "worktree_confirmation_enabled", False) is True
        )
        chat_create_ok = bool(
            getattr(chat_ctrl, "set_pending_chat_create", None) is not None
            and getattr(chat_ctrl, "complete_agent_chat_create", None) is not None
        )
        skill_script_surface_ok = bool(
            app is not None
            and getattr(chat_ctrl, "set_pending_skill_script", None) is not None
        )
        skill_install_surface_ok = bool(
            app is not None
            and getattr(chat_ctrl, "set_pending_skill_install", None) is not None
        )
        library_factory_ok = (
            getattr(chat_ctrl, "_library_provider_factory", None) is not None
        )

    progress_inbox_fn = getattr(bridge, "_session_progress_inbox", None)
    session_id = getattr(session_copy, "id", None)
    progress_inbox_exists = bool(
        callable(progress_inbox_fn)
        and session_id is not None
        and progress_inbox_fn(session_id) is not None
    )
    progress_available = bool(fleet_active or progress_inbox_exists)
    worktree_ok = bool(fleet_active and worktree_surface_ok)

    skills_present = skills_svc is not None
    is_ephemeral = (
        bool(getattr(session_copy, "ephemeral", False))
        if ephemeral is None
        else bool(ephemeral)
    )
    try:
        script_sandbox_ok = bool(sandbox_supported())
    except Exception:  # noqa: BLE001
        script_sandbox_ok = False
    try:
        run_log_active = bool(
            agent_service_module.build_run_log_request_plan().requested
        )
    except Exception:  # noqa: BLE001
        run_log_active = False

    managed_skill_promo_ok = bool(
        skills_present
        and not is_ephemeral
        and library_allowed
        and direct_lib
        and library_factory_ok
    )
    propose_new_skill_ok = bool(
        resolve_local_skills_service(skills_svc) is not None
        and not is_ephemeral
    )

    return {
        SPAWN_TOOL_NAME: spawn_enabled,
        WAIT_AGENTS_TOOL_NAME: fleet_active,
        CHECK_AGENTS_TOOL_NAME: fleet_active,
        SEND_TO_AGENT_TOOL_NAME: fleet_active,
        MERGE_AGENT_WORKTREE_TOOL_NAME: worktree_ok,
        DISCARD_AGENT_WORKTREE_TOOL_NAME: worktree_ok,
        READ_AGENT_MESSAGES_TOOL_NAME: progress_available,
        REPORT_TO_SUPERVISOR_TOOL_NAME: False,
        LIST_PEER_AGENTS_TOOL_NAME: False,
        SEND_TO_PEER_TOOL_NAME: False,
        SKILL_FILE_TOOL_NAME: skills_present,
        INSTALL_SKILL_TOOL_NAME: bool(skills_present and skill_install_surface_ok),
        PREPARE_MANAGED_SKILL_PROMOTION_TOOL_NAME: managed_skill_promo_ok,
        PROPOSE_NEW_SKILL_TOOL_NAME: propose_new_skill_ok,
        RUN_SKILL_SCRIPT_TOOL_NAME: bool(
            skills_present and script_sandbox_ok and skill_script_surface_ok
        ),
        FORK_CHAT_TOOL_NAME: chat_create_ok,
        NEW_CHAT_TOOL_NAME: chat_create_ok,
        SEARCH_RUN_LOG_TOOL_NAME: run_log_active,
        RUN_LOG_STATS_TOOL_NAME: run_log_active,
        RUN_LOG_SLICE_TOOL_NAME: run_log_active,
    }


def _resolve_service_inputs(
    *,
    app: Any | None,
    session_copy: Any,
    registry: Any | None,
    persona_svc: Any | None,
    skills_svc: Any | None,
    ephemeral: bool | None = None,
    library_allowed: bool = True,
    direct_lib: bool = True,
    chat_ctrl: Any | None = None,
    bridge: Any | None = None,
    worktree_surface_ok: bool = False,
    chat_create_ok: bool = False,
    skill_script_surface_ok: bool = False,
    skill_install_surface_ok: bool = False,
    library_factory_ok: bool = True,
) -> dict[str, Any]:
    """Resolve DB/service-backed tool inventory inputs cleanly off the UI loop."""
    from ...Chat.console_chat_controller import (
        ProjectInstructionBindingRecovery,
        _app_remote_binding_status_cache,
        capture_run_admitted_workspace_roots,
        resolve_project_instruction_binding,
    )
    from ...Chat.console_turn_context import (
        resolve_turn_persona_policy_rules,
        resolve_turn_tool_policy_profile_id,
    )
    from ...DB.base_db import operation_owned_connection

    workspace_id = getattr(session_copy, "workspace_id", None)
    reg_db = getattr(registry, "db", None)
    persona_db = getattr(persona_svc, "db", None)

    with (
        operation_owned_connection(reg_db) if reg_db is not None else _null_ctx(),
        operation_owned_connection(persona_db) if persona_db is not None else _null_ctx(),
    ):
        profile_id = resolve_turn_tool_policy_profile_id(app, workspace_id)
        persona_rules = resolve_turn_persona_policy_rules(app, session_copy)
        project_state = getattr(session_copy, "project_instruction_state", None)
        project_selection = None
        if (
            registry is not None
            and project_state is not None
            and getattr(project_state, "project_instructions_enabled", False)
        ):
            try:
                project_selection = resolve_project_instruction_binding(
                    session_copy,
                    registry,
                    status_cache=_app_remote_binding_status_cache(),
                )
            except ProjectInstructionBindingRecovery:
                project_selection = None

        admitted = capture_run_admitted_workspace_roots(
            session=session_copy,
            registry=registry,
            project_selection=project_selection,
        )

    admitted_roots, any_write, workspace_banner = _extract_admitted_workspace_roots(
        admitted
    )

    owned_plugins = _owned_plugin_profile_ids(skills_svc, workspace_id)
    effective_ephemeral = (
        bool(getattr(session_copy, "ephemeral", False))
        if ephemeral is None
        else bool(ephemeral)
    )
    runtime_flags = _resolve_runtime_flags(
        session_copy=session_copy,
        app=app,
        skills_svc=skills_svc,
        library_allowed=library_allowed,
        direct_lib=direct_lib,
        ephemeral=effective_ephemeral,
        chat_ctrl=chat_ctrl,
        bridge=bridge,
        worktree_surface_ok=worktree_surface_ok,
        chat_create_ok=chat_create_ok,
        skill_script_surface_ok=skill_script_surface_ok,
        skill_install_surface_ok=skill_install_surface_ok,
        library_factory_ok=library_factory_ok,
    )
    profile_provider_available = _resolve_profile_provider_available(
        app, effective_ephemeral
    )
    return {
        "profile_id": profile_id,
        "persona_policy_rules": persona_rules,
        "admitted_roots": admitted_roots,
        "any_write_binding": any_write,
        "workspace_banner": workspace_banner,
        "owned_plugin_profile_ids": owned_plugins,
        "runtime_flags": runtime_flags,
        "profile_provider_available": profile_provider_available,
    }


class _NullContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_args: Any) -> None:
        return None


def _null_ctx() -> _NullContext:
    return _NullContext()


def ensure_tools_controller(screen: Any) -> ConsoleToolsInspectorController:
    """Create or return the screen-scoped ``ConsoleToolsInspectorController``."""
    existing: _ScreenToolsState | None = (
        screen.__dict__.get(_STATE_ATTR) if hasattr(screen, "__dict__") else None
    )
    if existing is not None:
        return existing.controller

    state_holder: list[_ScreenToolsState] = []

    def _on_snapshot(snapshot: ConsoleToolInventorySnapshot) -> None:
        if state_holder:
            _sync_section_from_controller(screen, state_holder[0], snapshot)

    def _dispatch_gather(token: int) -> None:
        state = state_holder[0]
        app = _app_instance(screen)
        store, session = _active_session_and_store(screen, ensure_store=False)
        session_ident = _session_identity(session)
        scope_key_at_dispatch, _inv_key, _, _ = _scope_keys_and_run_active(screen)
        if session is None:
            state.controller.land_gather(
                token,
                ConsoleToolInventorySnapshot(
                    status="unavailable",
                    surface_banner="No active chat",
                ),
            )
            return

        session_copy = copy.copy(session)
        app_config = _read_app_config(app)
        if not app_config:
            from ...config import load_settings

            try:
                app_config = load_settings()
            except Exception:  # noqa: BLE001
                app_config = {}

        tools_cfg = app_config.get("tools")
        tools_config = dict(tools_cfg) if isinstance(tools_cfg, Mapping) else None
        console_cfg = app_config.get("console")
        console_config = dict(console_cfg) if isinstance(console_cfg, Mapping) else {}

        from ..Screens.settings_library_rag_defaults import load_direct_library_tools
        from .turn_admission import console_live_runtime_enabled

        agent_runtime_on = console_live_runtime_enabled(app_config, console_config)
        one_shot = False
        if store is not None:
            try:
                one_shot = bool(store.session_one_shot_prefill(session_copy.id))
            except Exception:  # noqa: BLE001
                one_shot = False
        agent_tools_enabled = bool(
            agent_runtime_on
            and not one_shot
            and getattr(session_copy, "assistant_kind", None) != "character"
        )
        ephemeral = bool(getattr(session_copy, "ephemeral", False))
        overrides = getattr(session_copy, "tool_overrides", None)
        if not isinstance(overrides, ConsoleSessionToolOverrides):
            overrides = ConsoleSessionToolOverrides()

        policy_holder = getattr(session_copy, "library_policy_holder", None)
        policy_snap = getattr(policy_holder, "snapshot", None)
        library_allowed = (
            getattr(policy_snap, "assistant_access", None)
            is ConsoleAssistantLibraryAccess.ALLOWED
            if policy_snap is not None
            else True
        )
        direct_lib = bool(load_direct_library_tools(app_config))
        canvas_avail = _capture_canvas_available(screen)
        runtime_backend = getattr(session_copy, "runtime_backend", "local")
        archive_avail = bool(not ephemeral and library_allowed and runtime_backend == "local")

        raw_cli = _read_raw_cli_runtime(app)
        registry = _read_workspace_registry(app)
        persona_svc = _read_persona_service(app)
        mcp_svc = _read_mcp_service(app)
        skills_svc = _read_skills_service(app)
        chat_ctrl = getattr(screen, "_console_chat_controller", None)
        prep_reads = getattr(chat_ctrl, "_preparation_reads", None)
        runtime_surface_hints = _capture_runtime_surface_hints(
            screen, app=app, chat_ctrl=chat_ctrl
        )

        def _require_current() -> None:
            if not _is_active_console_screen(screen):
                return
            now_scope, _now_inv, _, _ = _scope_keys_and_run_active(screen)
            if now_scope != scope_key_at_dispatch:
                from ...Backup_Recovery.bootstrap import RecoveryRequired

                raise RecoveryRequired("console_tools_scope_changed")

        async def _gather_worker() -> None:
            from ...Chat.console_preparation_reads import run_preparation_read

            reads_set = prep_reads if isinstance(prep_reads, set) else set()
            creator = chat_ctrl if chat_ctrl is not None else screen
            try:
                service_inputs = await run_preparation_read(
                    lambda: _resolve_service_inputs(
                        app=app,
                        session_copy=session_copy,
                        registry=registry,
                        persona_svc=persona_svc,
                        skills_svc=skills_svc,
                        ephemeral=ephemeral,
                        library_allowed=library_allowed,
                        direct_lib=direct_lib,
                        **runtime_surface_hints,
                    ),
                    creator=creator,
                    session_id=session_copy.id,
                    reads=reads_set,
                    require_current=_require_current,
                )
                snapshot = await gather_console_tool_inventory(
                    app=app,
                    session_id=session_copy.id,
                    unified_mcp_service=mcp_svc,
                    skills_scope_service=skills_svc,
                    preparation_reads=reads_set,
                    creator=creator,
                    require_current=_require_current,
                    overrides=overrides,
                    ephemeral=ephemeral,
                    agent_tools_enabled=agent_tools_enabled,
                    tools_config=tools_config,
                    console_config=console_config,
                    raw_cli_runtime=raw_cli,
                    library_assistant_allowed=library_allowed,
                    library_direct_tools_enabled=direct_lib,
                    canvas_available=canvas_avail,
                    archive_recovery_available=archive_avail,
                    **service_inputs,
                )
            except Exception as exc:  # noqa: BLE001 -- degrade visibly on gather error
                if type(exc).__name__ == "RecoveryRequired":
                    return
                logger.warning(
                    "Console Tools inventory gather failed (exception_type={})",
                    type(exc).__name__,
                )
                snapshot = ConsoleToolInventorySnapshot(
                    status="unavailable",
                    surface_banner="Tool inventory unavailable",
                    warnings=(f"Tool inventory refresh failed ({type(exc).__name__}).",),
                )

            now_store, now_session = _active_session_and_store(screen, ensure_store=False)
            if (now_store is store) and (_session_identity(now_session) == session_ident):
                state.controller.land_gather(token, snapshot)

        run_worker = getattr(screen, "run_worker", None)
        if callable(run_worker):
            run_worker(
                _gather_worker,
                group=ConsoleToolsInspectorController.GATHER_WORKER_GROUP,
                exclusive=True,
                exit_on_error=False,
            )

    def _find_matching_session(
        store: Any,
        *,
        session_id: str,
        incarnation_id: Any,
        conversation_id: Any,
        binding_revision: Any,
    ) -> Any | None:
        sessions_fn = getattr(store, "sessions", None)
        if not callable(sessions_fn):
            return None
        try:
            sessions = sessions_fn()
        except Exception:  # noqa: BLE001
            return None
        for cand in sessions:
            if (
                getattr(cand, "id", None) == session_id
                and getattr(cand, "incarnation_id", None) == incarnation_id
                and getattr(cand, "persisted_conversation_id", None) == conversation_id
                and getattr(cand, "conversation_binding_revision", None)
                == binding_revision
            ):
                return cand
        return None

    def _has_active_save(
        state: _ScreenToolsState, ident: tuple[Any, ...] | None
    ) -> bool:
        if ident is None:
            return False
        worker = state.active_save_workers.get(ident)
        if worker is None:
            return False
        if getattr(worker, "is_finished", False):
            state.active_save_workers.pop(ident, None)
            return False
        return True

    def _launch_save_worker(
        state: _ScreenToolsState,
        store: Any,
        session: Any,
        overrides: ConsoleSessionToolOverrides,
        save_token: int | None,
    ) -> None:
        ident = _session_identity(session)
        if ident is not None:
            state.failed_save_errors.pop(ident, None)
            if _has_active_save(state, ident):
                state.pending_saves[ident] = (store, session, overrides, save_token)
                return

        session_id = session.id
        incarnation_id = session.incarnation_id
        conversation_id = session.persisted_conversation_id
        binding_revision = session.conversation_binding_revision
        persistence = getattr(store, "persistence", None)
        save_fn = getattr(persistence, "save_conversation_tool_overrides", None)
        reset_fn = getattr(persistence, "reset_conversation_tool_overrides", None)
        get_fn = getattr(persistence, "get_conversation_tool_overrides", None)
        worker_marker: list[Any] = [None]

        def _release_slot() -> None:
            if ident is not None and worker_marker[0] is not None:
                if state.active_save_workers.get(ident) is worker_marker[0]:
                    state.active_save_workers.pop(ident, None)

        def _maybe_chain_next_save() -> bool:
            live = _find_matching_session(
                store,
                session_id=session_id,
                incarnation_id=incarnation_id,
                conversation_id=conversation_id,
                binding_revision=binding_revision,
            )
            pending = state.pending_saves.pop(ident, None) if ident is not None else None
            if pending is not None:
                p_store, p_session, p_ovr, p_token = pending
                next_session = live if live is not None else p_session
                live_ovr = getattr(live, "tool_overrides", None) if live is not None else None
                if (
                    isinstance(live_ovr, ConsoleSessionToolOverrides)
                    and not live_ovr.blocks_send
                    and live_ovr.revision > p_ovr.revision
                ):
                    next_ovr = live_ovr
                else:
                    next_ovr = p_ovr
                _launch_save_worker(state, p_store, next_session, next_ovr, save_token=p_token)
                return True
            if live is None:
                return False
            live_ovr = getattr(live, "tool_overrides", None)
            if (
                isinstance(live_ovr, ConsoleSessionToolOverrides)
                and not live_ovr.blocks_send
                and live_ovr.revision > overrides.revision
            ):
                _launch_save_worker(state, store, live, live_ovr, save_token=None)
                return True
            return False

        async def _save_worker() -> None:
            try:
                if ident is not None and _session_identity(session) != ident:
                    return
                if (
                    conversation_id is None
                    or persistence is None
                    or not callable(save_fn)
                ):
                    await asyncio.sleep(0)
                    if ident is not None:
                        state.corrupt_reset_pending.discard(ident)
                        state.failed_save_errors.pop(ident, None)
                    _release_slot()
                    if save_token is not None:
                        state.controller.land_save(
                            save_token, saved_overrides=overrides
                        )
                    if not _has_active_save(state, ident):
                        _maybe_chain_next_save()
                    return

                db = getattr(persistence, "db", None)
                is_memory_db = (
                    getattr(db, "is_memory_db", None) is True
                    or str(getattr(db, "db_path", "")) == ":memory:"
                )
                needs_reset = (
                    ident in state.corrupt_reset_pending and callable(reset_fn)
                )
                expected_rev = getattr(session, "tool_overrides_durable_revision", 0)

                def _do_persist() -> tuple[
                    ConsoleSessionToolOverrides | None,
                    bool,
                    int | None,
                    Exception | None,
                ]:
                    from ...Chat.console_chat_models import ToolOverrideConflictError
                    from ...Chat.console_tool_override_persistence import (
                        reset_and_save_conversation_tool_overrides,
                    )
                    from ...DB.base_db import operation_owned_connection

                    ctx = (
                        operation_owned_connection(db)
                        if db is not None and not is_memory_db
                        else _null_ctx()
                    )
                    with ctx:
                        if needs_reset:
                            if not overrides.disabled_tools:
                                reset_res = reset_fn(str(conversation_id))
                                return reset_res, True, None, None
                            if db is not None and callable(
                                getattr(db, "transaction", None)
                            ):
                                saved = reset_and_save_conversation_tool_overrides(
                                    db,
                                    conversation_id=str(conversation_id),
                                    value=overrides,
                                )
                                return saved, True, None, None
                            reset_fn(str(conversation_id))
                            saved = save_fn(
                                conversation_id=str(conversation_id),
                                expected_revision=0,
                                value=overrides,
                            )
                            return saved, True, None, None
                        try:
                            saved = save_fn(
                                conversation_id=str(conversation_id),
                                expected_revision=expected_rev,
                                value=overrides,
                            )
                        except ToolOverrideConflictError as conflict:
                            refreshed_rev: int | None = None
                            if callable(get_fn):
                                try:
                                    current_row = get_fn(str(conversation_id))
                                except Exception:  # noqa: BLE001 -- preserve original conflict
                                    current_row = None
                                if (
                                    isinstance(current_row, ConsoleSessionToolOverrides)
                                    and not current_row.blocks_send
                                ):
                                    refreshed_rev = current_row.revision
                            return None, False, refreshed_rev, conflict
                        return saved, False, None, None

                conflict_rev: int | None = None
                try:
                    if is_memory_db:
                        await asyncio.sleep(0)
                        saved, reset_done, conflict_rev, conflict_exc = _do_persist()
                    else:
                        (
                            saved,
                            reset_done,
                            conflict_rev,
                            conflict_exc,
                        ) = await asyncio.to_thread(_do_persist)
                    if conflict_exc is not None:
                        raise conflict_exc
                except Exception as exc:  # noqa: BLE001 -- preserve in-memory override & show retry
                    logger.warning(
                        "Console tool override persistence failed (exception_type={})",
                        type(exc).__name__,
                    )
                    mark_durable = getattr(store, "mark_tool_overrides_durable", None)
                    if conflict_rev is not None and callable(mark_durable):
                        mark_durable(
                            session_id,
                            conflict_rev,
                            expected_conversation_id=conversation_id,
                            expected_incarnation_id=incarnation_id,
                            expected_binding_revision=binding_revision,
                        )
                    err_msg = (
                        "Tool overrides changed elsewhere; click Retry save to apply your selection."
                        if conflict_rev is not None
                        else (str(exc) or type(exc).__name__)
                    )
                    if ident is not None:
                        state.failed_save_errors[ident] = err_msg
                    _release_slot()
                    _now_store, now_session = _active_session_and_store(
                        screen, ensure_store=False
                    )
                    if _session_identity(now_session) == ident:
                        settled = (
                            save_token is not None
                            and state.controller.land_save(save_token, error=err_msg)
                        )
                        if not _has_active_save(state, ident):
                            if not _maybe_chain_next_save() and not settled and state.controller.active_save_token is None:
                                live = _find_matching_session(
                                    store,
                                    session_id=session_id,
                                    incarnation_id=incarnation_id,
                                    conversation_id=conversation_id,
                                    binding_revision=binding_revision,
                                )
                                target_ovr = (
                                    live.tool_overrides
                                    if live is not None
                                    else overrides
                                )
                                state.controller.restore_unsaved_override(
                                    target_ovr,
                                    error=err_msg,
                                )
                                _sync_section_from_controller(screen, state)
                    else:
                        _maybe_chain_next_save()
                    return

                assert saved is not None
                if ident is not None:
                    state.failed_save_errors.pop(ident, None)
                if reset_done and ident is not None:
                    state.corrupt_reset_pending.discard(ident)
                mark_durable = getattr(store, "mark_tool_overrides_durable", None)
                if callable(mark_durable):
                    mark_durable(
                        session_id,
                        saved.revision,
                        expected_conversation_id=conversation_id,
                        expected_incarnation_id=incarnation_id,
                        expected_binding_revision=binding_revision,
                        persisted_revision=overrides.revision,
                    )
                _release_slot()
                _now_store, now_session = _active_session_and_store(
                    screen, ensure_store=False
                )
                if _session_identity(now_session) == ident:
                    settled = (
                        save_token is not None
                        and state.controller.land_save(
                            save_token, saved_overrides=saved
                        )
                    )
                    if not _has_active_save(state, ident):
                        if (
                            not _maybe_chain_next_save()
                            and not settled
                            and state.controller.active_save_token is None
                        ):
                            state.controller.clear_detached_save_error(saved)
                    _record_local_override_sync(screen, state)
                    _refresh_context_and_authority_surfaces(screen)
                else:
                    _maybe_chain_next_save()
            finally:
                _release_slot()

        run_worker = getattr(screen, "run_worker", None)
        if callable(run_worker):
            placeholder = object()
            worker_marker[0] = placeholder
            if ident is not None:
                state.active_save_workers[ident] = placeholder
            try:
                worker = run_worker(
                    _save_worker,
                    group=ConsoleToolsInspectorController.SAVE_WORKER_GROUP,
                    exclusive=False,
                    exit_on_error=False,
                )
            except Exception:
                _release_slot()
                raise
            if worker is not None:
                worker_marker[0] = worker
                if ident is not None and state.active_save_workers.get(ident) is placeholder:
                    if getattr(worker, "is_finished", False):
                        state.active_save_workers.pop(ident, None)
                    else:
                        state.active_save_workers[ident] = worker
        else:
            err_msg = "Tool override persistence worker unavailable."
            if ident is not None:
                state.failed_save_errors[ident] = err_msg
            if save_token is not None:
                state.controller.land_save(save_token, error=err_msg)

    def _dispatch_save(overrides: ConsoleSessionToolOverrides, save_token: int) -> None:
        state = state_holder[0]
        store, session = _active_session_and_store(screen, ensure_store=True)
        if store is None or session is None:
            state.controller.land_save(save_token, saved_overrides=overrides)
            return
        _launch_save_worker(state, store, session, overrides, save_token)

    controller = ConsoleToolsInspectorController(
        is_visible=lambda: is_tools_section_visible(screen),
        dispatch_gather=_dispatch_gather,
        on_snapshot=_on_snapshot,
        dispatch_save=_dispatch_save,
    )
    state = _ScreenToolsState(controller=controller)
    state_holder.append(state)
    scope_key, inv_key, run_active, run_history = _scope_keys_and_run_active(screen)
    state.last_scope_key = scope_key
    state.last_invalidation_key = inv_key
    state.last_run_active = run_active
    state.last_run_history_len = len(run_history)
    screen.__dict__[_STATE_ATTR] = state
    return controller


def _record_local_override_sync(screen: Any, state: _ScreenToolsState) -> None:
    """Record our own override write so screen sync does not dispatch a redundant gather."""
    scope_key, inv_key, _run_active, _run_history = _scope_keys_and_run_active(screen)
    if scope_key == state.last_scope_key:
        state.last_invalidation_key = inv_key


def _apply_updated_overrides(
    screen: Any,
    state: _ScreenToolsState,
    store: Any,
    session: Any,
    next_overrides: ConsoleSessionToolOverrides,
    *,
    expected_revision: int,
) -> bool:
    try:
        applied = store.set_tool_overrides(
            session.id,
            next_overrides,
            expected_revision=expected_revision,
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug(
            "Unable to store Console tool override update (exception_type={})",
            type(exc).__name__,
        )
        return False

    state.controller.apply_local_override(applied)
    _sync_section_from_controller(screen, state)
    _record_local_override_sync(screen, state)
    _refresh_context_and_authority_surfaces(screen)
    return True


def handle_section_toggled(screen: Any, *, open: bool) -> None:
    """Persist ``tools_open`` disclosure state and gather if newly opened."""
    set_pref = getattr(screen, "_set_console_rail_preference", None)
    if callable(set_pref):
        set_pref(
            section_updates={CONSOLE_TOOLS_DISCLOSURE_ID: bool(open)},
            notify_on_failure=False,
        )
    ctrl = ensure_tools_controller(screen)
    state: _ScreenToolsState = screen.__dict__[_STATE_ATTR]
    if open:
        ctrl.request_refresh(reason="section_opened")
    else:
        _sync_section_from_controller(screen, state)


def handle_tool_toggle_requested(screen: Any, canonical_id: str) -> None:
    """Toggle one tool's session override synchronously and save off-loop."""
    store, session = _active_session_and_store(screen, ensure_store=True)
    if store is None or session is None:
        return
    current = session.tool_overrides
    try:
        updated = with_tool_toggled(current, canonical_id)
    except ValueError:
        return
    if updated == current:
        return
    ensure_tools_controller(screen)
    state: _ScreenToolsState = screen.__dict__[_STATE_ATTR]
    _apply_updated_overrides(
        screen,
        state,
        store,
        session,
        updated,
        expected_revision=current.revision,
    )


def handle_clear_tool_override_requested(screen: Any, canonical_id: str) -> None:
    """Clear a single orthogonal override on an otherwise locked tool."""
    store, session = _active_session_and_store(screen, ensure_store=True)
    if store is None or session is None:
        return
    current = session.tool_overrides
    try:
        updated = with_tool_toggled(current, canonical_id, disabled=False)
    except ValueError:
        return
    if updated == current:
        return
    ensure_tools_controller(screen)
    state: _ScreenToolsState = screen.__dict__[_STATE_ATTR]
    _apply_updated_overrides(
        screen,
        state,
        store,
        session,
        updated,
        expected_revision=current.revision,
    )


def handle_group_toggle_requested(
    screen: Any,
    group_id: str,
    canonical_ids: tuple[str, ...],
    disabled: bool,
) -> None:
    """Bulk-toggle all unlocked tools in one group cleanly."""
    del group_id
    store, session = _active_session_and_store(screen, ensure_store=True)
    if store is None or session is None:
        return
    current = session.tool_overrides
    try:
        updated = with_group_toggled(current, canonical_ids, disabled=disabled)
    except ValueError:
        return
    if updated == current:
        return
    ensure_tools_controller(screen)
    state: _ScreenToolsState = screen.__dict__[_STATE_ATTR]
    _apply_updated_overrides(
        screen,
        state,
        store,
        session,
        updated,
        expected_revision=current.revision,
    )


def handle_reset_overrides_requested(screen: Any) -> None:
    """Reset all stored tool overrides (and recover CORRUPT state)."""
    store, session = _active_session_and_store(screen, ensure_store=True)
    if store is None or session is None:
        return
    current = session.tool_overrides
    ensure_tools_controller(screen)
    state: _ScreenToolsState = screen.__dict__[_STATE_ATTR]
    ident = _session_identity(session)

    reset_fn = getattr(store, "reset_tool_overrides", None)
    try:
        if callable(reset_fn):
            next_overrides = reset_fn(session.id, expected_revision=current.revision)
        else:
            next_overrides = build_reset_tool_overrides(current)
            store.set_tool_overrides(
                session.id, next_overrides, expected_revision=current.revision
            )
    except (ToolOverrideConflictError, ValueError, TypeError) as exc:
        logger.debug(
            "Skipped stale or invalid Console tool override reset (exception_type={})",
            type(exc).__name__,
        )
        return

    if ident is not None and current.read_status is ToolOverrideReadStatus.CORRUPT:
        state.corrupt_reset_pending.add(ident)

    if CORRUPT_OVERRIDES_WARNING in state.controller.snapshot.warnings:
        state.controller.snapshot = dataclasses.replace(
            state.controller.snapshot,
            warnings=tuple(
                w
                for w in state.controller.snapshot.warnings
                if w != CORRUPT_OVERRIDES_WARNING
            ),
        )
    state.controller.apply_local_override(next_overrides)
    _sync_section_from_controller(screen, state)
    _record_local_override_sync(screen, state)
    _refresh_context_and_authority_surfaces(screen)


def handle_retry_save_requested(screen: Any) -> None:
    """Retry the newest failed off-loop tool override write."""
    ctrl = ensure_tools_controller(screen)
    ctrl.retry_save()


def handle_refresh_requested(screen: Any) -> None:
    """Force an explicit user-triggered Tools inventory refresh."""
    ctrl = ensure_tools_controller(screen)
    ctrl.request_refresh(reason="explicit_refresh", force=True)


def handle_tool_details_requested(screen: Any, canonical_id: str) -> None:
    """Open ``ConsoleToolDetailsModal`` for ``canonical_id`` and handle dismiss actions."""
    ctrl = ensure_tools_controller(screen)
    item = _find_tool_item(ctrl.snapshot, canonical_id)
    if item is None:
        return
    if not _is_active_console_screen(screen):
        return
    try:
        push_screen = screen.app.push_screen
    except (AttributeError, NoScreen, ScreenStackError):
        return
    if not callable(push_screen):
        return

    _store, session = _active_session_and_store(screen, ensure_store=False)
    captured_ident = _session_identity(session)
    warning = active_subagents_warning(screen)
    tok_fn = warm_tokenizer_fn(screen)

    from ...Widgets.Console.console_tool_details_modal import (
        ConsoleToolDetailsModal,
        ToolDetailsModalResult,
    )

    modal = ConsoleToolDetailsModal(
        item,
        active_subagents_warning=warning,
        tokenizer_fn=tok_fn,
    )

    def _on_dismiss(result: ToolDetailsModalResult | None) -> None:
        if result is None or result.action is None:
            return
        if result.action == "open_settings":
            screen.post_message(
                NavigateToScreen(TAB_SETTINGS, screen_context={"category": "tools"})
            )
            return
        _now_store, now_session = _active_session_and_store(screen, ensure_store=False)
        if _session_identity(now_session) != captured_ident:
            return
        if result.action == "toggle":
            handle_tool_toggle_requested(screen, result.canonical_id)
        elif result.action == "clear_override":
            handle_clear_tool_override_requested(screen, result.canonical_id)

    push_screen(modal, callback=_on_dismiss)


def notify_rail_opened(screen: Any) -> None:
    """Trigger Tools gather when the Inspect rail opens while Tools is expanded."""
    ctrl = ensure_tools_controller(screen)
    state: _ScreenToolsState = screen.__dict__[_STATE_ATTR]
    _sync_section_from_controller(screen, state)
    ctrl.request_refresh(reason="rail_opened")


def sync_rail_visibility(
    screen: Any,
    *,
    rail_state: Any,
    previous: Any | None,
) -> None:
    """Sync ``#console-tools-section`` disclosure open state and gather when opened."""
    tools_open = bool(getattr(rail_state, "tools_open", False))
    right_open = bool(getattr(rail_state, "right_open", False))
    if right_open or tools_open:
        from .right_rail import ConsoleInspectorRail

        for rail in screen.query("#console-right-rail"):
            if isinstance(rail, ConsoleInspectorRail):
                rail.ensure_tools_section(tools_open=tools_open)
    section = _section_widget(screen)
    prev_open = section.open if section is not None else False
    if section is not None and prev_open != tools_open:
        section.set_open(tools_open, post_message=False)
    right_opened = right_open and not bool(
        getattr(previous, "right_open", False)
    )
    if right_opened or (tools_open and not prev_open):
        notify_rail_opened(screen)


def notify_scope_changed(screen: Any, *, reason: str = "scope_changed") -> None:
    """Invalidate and refresh Tools inventory after an explicit external scope edit."""
    ctrl = ensure_tools_controller(screen)
    state: _ScreenToolsState = screen.__dict__[_STATE_ATTR]
    scope_key, inv_key, run_active, run_history = _scope_keys_and_run_active(screen)
    state.last_scope_key = scope_key
    state.last_invalidation_key = inv_key
    state.last_run_active = run_active
    state.last_run_history_len = len(run_history)
    _sync_section_from_controller(screen, state)
    ctrl.request_refresh(reason=reason)


def on_screen_resume(screen: Any, *, mount_already_refreshed: bool = False) -> None:
    """Refresh Tools inventory when returning to ChatScreen from Settings/Skills/Personas."""
    if mount_already_refreshed:
        return
    state: _ScreenToolsState | None = (
        screen.__dict__.get(_STATE_ATTR) if hasattr(screen, "__dict__") else None
    )
    if state is None and not is_tools_section_visible(screen):
        return
    ctrl = ensure_tools_controller(screen)
    state = screen.__dict__[_STATE_ATTR]
    scope_key, inv_key, run_active, run_history = _scope_keys_and_run_active(screen)
    state.last_scope_key = scope_key
    state.last_invalidation_key = inv_key
    state.last_run_active = run_active
    state.last_run_history_len = len(run_history)
    _sync_section_from_controller(screen, state)
    ctrl.request_refresh(reason="screen_resume")


def sync_from_screen_state(screen: Any) -> None:
    """Detect session switches, workspace/persona/config/MCP edits, and turn completion."""
    from ...Chat.console_chat_models import FEEDBACK_ACTIVE_RUN_STATUSES

    ctrl = ensure_tools_controller(screen)
    state: _ScreenToolsState = screen.__dict__[_STATE_ATTR]
    scope_key, inv_key, run_active, run_history = _scope_keys_and_run_active(screen)
    warning = active_subagents_warning(screen)
    _store, session = _active_session_and_store(screen, ensure_store=False)
    overrides = getattr(session, "tool_overrides", None) if session is not None else None
    override_sig = (
        getattr(overrides, "read_status", None),
        getattr(overrides, "disabled_tools", None),
    )

    if scope_key != state.last_scope_key:
        state.last_scope_key = scope_key
        state.last_invalidation_key = inv_key
        state.last_run_active = run_active
        state.last_run_history_len = len(run_history)
        ctrl.reset_scope()
        ident = _session_identity(session)
        if (
            session is not None
            and session.persisted_conversation_id is not None
            and overrides is not None
            and not overrides.blocks_send
        ):
            saved_err = (
                state.failed_save_errors.get(ident) if ident is not None else None
            )
            persisted_rev = getattr(
                session,
                "tool_overrides_persisted_revision",
                getattr(session, "tool_overrides_durable_revision", 0),
            )
            active_worker = (
                state.active_save_workers.get(ident) if ident is not None else None
            )
            if active_worker is not None and getattr(active_worker, "is_finished", False):
                state.active_save_workers.pop(ident, None)
                active_worker = None
            in_flight = active_worker is not None
            diverged = overrides.revision != persisted_rev
            if not in_flight and (saved_err is not None or diverged):
                ctrl.restore_unsaved_override(
                    overrides,
                    error=saved_err or "Unsaved tool overrides pending retry.",
                )
        _sync_section_from_controller(screen, state)
        ctrl.request_refresh(reason="session_changed")
        return

    new_history = (
        run_history[state.last_run_history_len :]
        if len(run_history) >= state.last_run_history_len
        else run_history
    )
    state.last_run_history_len = len(run_history)
    had_active = state.last_run_active or any(
        status in FEEDBACK_ACTIVE_RUN_STATUSES for status in new_history
    )
    turn_completed = had_active and not run_active
    state.last_run_active = run_active
    if turn_completed:
        state.last_invalidation_key = inv_key
        _sync_section_from_controller(screen, state)
        ctrl.request_refresh(reason="turn_completed")
        return

    if inv_key != state.last_invalidation_key:
        state.last_invalidation_key = inv_key
        _sync_section_from_controller(screen, state)
        ctrl.request_refresh(reason="scope_changed")
        return

    if (
        warning != state.last_subagents_warning
        or override_sig != state.last_override_summary_sig
    ):
        _sync_section_from_controller(screen, state)
        return

    if is_tools_section_visible(screen) and not ctrl.has_landed and ctrl._gather_token == 0:
        _sync_section_from_controller(screen, state)
        ctrl.request_refresh(reason="section_visible")


def restore_tool_overrides_state(raw_overrides: object) -> ConsoleSessionToolOverrides:
    """Strictly deserialize serialized session tool overrides (fail closed)."""
    if raw_overrides is None:
        return ConsoleSessionToolOverrides()
    if not isinstance(raw_overrides, dict):
        return ConsoleSessionToolOverrides(
            read_status=ToolOverrideReadStatus.CORRUPT,
            error_detail="Serialized tool overrides must be a mapping.",
        )
    raw_status = raw_overrides.get("read_status")
    raw_revision = raw_overrides.get("revision", 0)
    raw_disabled = raw_overrides.get("disabled_tools", [])
    raw_error = raw_overrides.get("error_detail")
    if (
        type(raw_revision) is not int
        or raw_revision < 0
        or raw_error is not None
        and not isinstance(raw_error, str)
    ):
        return ConsoleSessionToolOverrides(
            read_status=ToolOverrideReadStatus.CORRUPT,
            error_detail="Serialized tool override revision is invalid.",
        )
    try:
        status = ToolOverrideReadStatus(raw_status)
    except ValueError:
        return ConsoleSessionToolOverrides(
            read_status=ToolOverrideReadStatus.CORRUPT,
            error_detail="Serialized tool override read_status is invalid.",
        )
    if status in {ToolOverrideReadStatus.UNHYDRATED, ToolOverrideReadStatus.CORRUPT}:
        return ConsoleSessionToolOverrides(
            read_status=status,
            revision=raw_revision,
            error_detail=raw_error,
        )
    if not isinstance(raw_disabled, list) or len(raw_disabled) > MAX_DISABLED_TOOLS:
        return ConsoleSessionToolOverrides(
            read_status=ToolOverrideReadStatus.CORRUPT,
            error_detail="Serialized disabled tool list is invalid.",
        )
    if status is ToolOverrideReadStatus.ABSENT and raw_disabled:
        return ConsoleSessionToolOverrides(
            read_status=ToolOverrideReadStatus.CORRUPT,
            error_detail="Absent serialized tool overrides cannot disable tools.",
        )
    seen: set[str] = set()
    for entry in raw_disabled:
        if not is_valid_canonical_tool_id(entry) or entry in seen:
            return ConsoleSessionToolOverrides(
                read_status=ToolOverrideReadStatus.CORRUPT,
                error_detail=f"Invalid serialized tool override entry: {entry!r}",
            )
        seen.add(entry)
    return ConsoleSessionToolOverrides(
        disabled_tools=frozenset(seen),
        revision=raw_revision,
        read_status=status,
        error_detail=raw_error,
    )


def serialize_tool_overrides_state(session: Any) -> dict[str, Any]:
    """Serialize session tool overrides and durable revision for screen state."""
    overrides = session.tool_overrides
    payload: dict[str, Any] = {
        "disabled_tools": sorted(overrides.disabled_tools),
        "revision": overrides.revision,
        "read_status": overrides.read_status.value,
    }
    if overrides.error_detail is not None:
        payload["error_detail"] = overrides.error_detail
    durable_rev = session.tool_overrides_durable_revision
    persisted_rev = getattr(
        session, "tool_overrides_persisted_revision", durable_rev
    )
    return {
        "tool_overrides": payload,
        "tool_overrides_durable_revision": durable_rev,
        "tool_overrides_persisted_revision": persisted_rev,
    }


def restore_tool_overrides_kwargs(raw_session: Mapping[str, Any]) -> dict[str, Any]:
    """Deserialize serialized tool override fields into ``ConsoleChatSession`` kwargs."""
    restored = restore_tool_overrides_state(raw_session.get("tool_overrides"))
    raw_durable = raw_session.get("tool_overrides_durable_revision", 0)
    durable_rev = (
        raw_durable
        if type(raw_durable) is int
        and raw_durable >= 0
        and not restored.blocks_send
        else 0
    )
    if "tool_overrides_persisted_revision" in raw_session:
        raw_persisted = raw_session.get("tool_overrides_persisted_revision")
        persisted_rev = (
            raw_persisted
            if type(raw_persisted) is int
            and raw_persisted >= 0
            and not restored.blocks_send
            else 0
        )
    else:
        persisted_rev = durable_rev
    return {
        "tool_overrides": restored,
        "tool_overrides_durable_revision": durable_rev,
        "tool_overrides_persisted_revision": persisted_rev,
    }
