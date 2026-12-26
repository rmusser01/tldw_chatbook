"""Whether a reply about to start would lose its workspace's plugins (TASK-49360).

Plugin authority starts locked in every app run. The Console asks the user about
it (``UI/Console_Modules/plugin_lock_hold.py``) and a phone send is refused
(``Chat/console_remote_commands.py``); both decide with this check.

Stored intent read here is unauthenticated: it only decides whether to ask, never
what may run. Plugin storage is never opened when no trusted plugin is enabled.
"""

from __future__ import annotations

import asyncio
from importlib import import_module
from pathlib import Path
from typing import Any, NamedTuple

from loguru import logger


class UnavailablePlugins(NamedTuple):
    """The plugins a reply would lose, and whether an unlock would help."""

    names: tuple[str, ...]
    can_unlock: bool
    service: Any  # ``None`` when it could not be built; never when ``can_unlock``.


def plugins_settled(app: Any) -> bool:
    """Whether replies may start in this app run without asking about plugins."""
    try:
        can_run = callable(app._build_plugin_service)
    except AttributeError:
        can_run = False
    return not can_run or vars(app).get("_console_plugin_hold_cleared", False)


def enabled_plugins(root: Path | None, workspace_id: str) -> tuple[str, ...] | None:
    """Names of the trusted plugins enabled here; ``None`` if unreadable."""
    try:
        if root is None:
            from tldw_chatbook.config import get_user_data_dir

            root = get_user_data_dir()
        path = Path(root) / "plugins" / "registry.sqlite3"
        if not path.is_file():
            return ()
        from tldw_chatbook.Plugins.registry import PluginRegistry

        registry = PluginRegistry(path)
        try:
            return registry.enabled_names(workspace_id)
        finally:
            registry.close()
    except Exception as error:  # noqa: BLE001 - e.g. an older schema: ask the owner
        logger.info("Plugin registry not readable yet ({})", type(error).__name__)
        return None


async def unavailable_plugins(app: Any, workspace_id: str) -> UnavailablePlugins | None:
    """Read what a reply in ``workspace_id`` would lose; ``None`` for nothing.

    Read again for every reply until ``plugins_settled``: another running Chatbook that
    owns the plugins can enable one at any time.

    Args:
        app: The app that owns the plugin service.
        workspace_id: The workspace the reply would run in.

    Returns:
        The enabled plugins that cannot run, or None when the reply may start.
    """
    if plugins_settled(app):
        return None
    root = getattr(vars(app).get("_plugin_service"), "profile_root", None)
    names = await asyncio.to_thread(enabled_plugins, root, workspace_id)
    if names == ():
        return None
    service, posture = None, "unavailable"
    try:
        # Heavy to import, so not on the UI loop, where the next line runs.
        await asyncio.to_thread(import_module, "tldw_chatbook.Plugins.service")
        service = app._build_plugin_service()
        posture = await service.authority_status()
    except Exception as error:  # noqa: BLE001 - unknown is not usable
        logger.warning("Plugin authority state unavailable ({})", type(error).__name__)
    if posture in {"ready", "ready_reduced"}:
        app._console_plugin_hold_cleared = True
        return None
    if names is None:  # The owner has now brought an older schema up to date.
        names = await asyncio.to_thread(enabled_plugins, root, workspace_id)
    if names == () or plugins_settled(app):  # Answered while this one was reading.
        return None
    return UnavailablePlugins(names or (), posture == "locked", service)


async def authority_locked(service: Any) -> bool:
    """Whether unlocking plugin authority is what ``service`` waits for."""
    try:
        return await service.authority_status() == "locked"
    except Exception:  # noqa: BLE001 - no service, or an unreadable one
        return False


__all__ = [
    "UnavailablePlugins",
    "authority_locked",
    "enabled_plugins",
    "plugins_settled",
    "unavailable_plugins",
]
