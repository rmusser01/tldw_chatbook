"""The one place tests reach a Console controller's host (TASK-36947.4.1/.3/.6).

``ConsoleChatController`` receives a frozen ``ConsoleControllerHost`` of
service members and narrow callables and holds no ``app`` attribute
(TASK-36947.4.6).

Test apps rarely publish ``app.services``, so ``host_for_app`` reads members
from the fake's alias attributes, and ``_LiveHost`` rebuilds from the fake on
every attribute access so tests that patch a fake app after binding keep
working. ``test_no_test_sets_or_reads_the_console_controllers_app`` enforces
that no test sets or reads ``controller.app``.
"""

from __future__ import annotations

import inspect
import weakref
from typing import Any

from tldw_chatbook.Chat.console_controller_host import (
    MEMBER_SOURCES,
    NO_HOST,
    ConsoleControllerHost,
    console_controller_host,
)

#: Members a test fake supplies through its alias attributes.
MEMBER_NAMES = (*MEMBER_SOURCES, "raw_cli_runtime")

_BOUND: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()
_UNBOUND = object()


def host_for_app(app: Any) -> ConsoleControllerHost | None:
    """Build the host production would build over ``app``; ``None`` for no app.

    Args:
        app: A fake app-like object (or ``None``).

    Returns:
        The host, with members read from ``app``'s alias attributes.
    """
    if app is None:
        return None
    return console_controller_host(
        app, **{name: getattr(app, name, None) for name in MEMBER_NAMES}
    )


class _LiveHost:
    """A host read through ``host_for_app(app)`` on every attribute access."""

    __slots__ = ("_fake_app",)

    def __init__(self, app: Any) -> None:
        self._fake_app = app

    @property
    def change_review_consent_service(self) -> Any:
        return inspect.getattr_static(
            self._fake_app, "change_review_consent_service", None
        )

    def read_console_runtime_static(self) -> Any:
        return inspect.getattr_static(self._fake_app, "console_runtime", None)

    def __getattr__(self, name: str) -> Any:
        return getattr(host_for_app(self._fake_app), name)


def bind_app(controller: Any, app: Any) -> None:
    """Give ``controller`` a live host over ``app`` (without setting ``.app``).

    Args:
        controller: A ``ConsoleChatController`` or a test double of one.
        app: The app, a fake app, or ``None`` for a controller with no host.
    """
    controller._host = _LiveHost(app) if app is not None else NO_HOST
    if not isinstance(getattr(type(controller), "host", None), property):
        controller.host = controller._host
    try:
        _BOUND[controller] = _UNBOUND if app is None else app
    except TypeError:
        try:
            controller._bound_app_unbound = app is None
        except (AttributeError, TypeError):
            pass


def bound_app(controller: Any) -> Any:
    """Return the app bound to ``controller`` via ``bind_app`` or its runtime.

    Args:
        controller: A ``ConsoleChatController`` or a test double of one.

    Returns:
        The app, or ``None`` when none is bound (or explicitly unbound).
    """
    try:
        bound = _BOUND.get(controller)
    except TypeError:
        bound = None
    if bound is _UNBOUND:
        return None
    if bound is not None:
        return bound
    host = getattr(controller, "_host", None)
    base = host._base if isinstance(host, _MarksHost) else host
    if isinstance(base, _LiveHost):
        return base._fake_app
    if getattr(controller, "_bound_app_unbound", False):
        return None
    runtime = getattr(controller, "_hooks_v2_runtime", None)
    return getattr(runtime, "_app", None)


def update_app(controller: Any, **attributes: Any) -> None:
    """Set attributes on the controller's app, as ``controller.app.<name> = value`` did.

    Re-binds a runtime-built frozen host to a ``_LiveHost`` over the same app
    so subsequent patches on ``app`` reach migrated host readers.

    Args:
        controller: A ``ConsoleChatController`` or a test double of one.
        **attributes: The app attributes to set, by name.

    Raises:
        AttributeError: The controller holds no app.
    """
    app = bound_app(controller)
    if app is None:
        raise AttributeError("controller holds no app")
    host = getattr(controller, "_host", None)
    if isinstance(host, _MarksHost):
        if not isinstance(host._base, _LiveHost):
            host._base = _LiveHost(app)
        try:
            _BOUND[controller] = app
        except TypeError:
            pass
    elif not isinstance(host, _LiveHost):
        bind_app(controller, app)
    for name, value in attributes.items():
        setattr(app, name, value)


def bind_runtime_app(controller: Any, runtime: Any) -> None:
    """Bind the runtime's app and host, as construction by ``runtime`` does.

    Called just before ``runtime.set_chat_controller(controller)`` for tests
    that build a controller themselves and hand it to a real ``ConsoleRuntime``.
    A runtime double, a runtime without an app, or no controller leaves it as
    it was.

    Args:
        controller: The controller about to be handed to ``runtime``, or ``None``.
        runtime: A ``ConsoleRuntime`` or a test double of one.
    """
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime

    if controller is None or not isinstance(runtime, ConsoleRuntime):
        return
    if runtime._app is not None:
        bind_app(controller, runtime._app)


_FLEET_MARK_ATTRS = frozenset(
    {
        "set_fleet_unseen_completion",
        "clear_fleet_unseen_completion",
        "conversation_local_marks_service",
    }
)


class _MarksHost:
    """Delegate a controller's host while supplying fleet marks from ``app``."""

    __slots__ = ("_base", "_marks_app")

    def __init__(self, base: Any, app: Any) -> None:
        self._base = base
        self._marks_app = app

    @property
    def change_review_consent_service(self) -> Any:
        return self._base.change_review_consent_service

    def read_console_runtime_static(self) -> Any:
        return self._base.read_console_runtime_static()

    def __getattr__(self, name: str) -> Any:
        if name in _FLEET_MARK_ATTRS:
            return getattr(host_for_app(self._marks_app), name)
        return getattr(self._base, name)


def bind_fleet_marks(controller: Any, app: Any) -> None:
    """Give the controller's host the app's durable marks for its fleet wake.

    Args:
        controller: A controller whose ``fleet_wake`` is the wake to wire.
        app: The app that owns the durable completion marks.
    """
    base = getattr(controller, "_host", NO_HOST)
    host = _MarksHost(base, app) if app is not None else base
    controller._host = host
    if not isinstance(getattr(type(controller), "host", None), property):
        controller.host = host
    controller.fleet_wake.wire()
