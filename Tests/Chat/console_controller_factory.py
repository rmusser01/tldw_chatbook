"""The one place tests reach a Console controller's app (TASK-36947.4.1).

``ConsoleChatController`` still holds the app as ``controller.app``.
TASK-36947.4 replaces it with a host of services and callables built at
construction. Tests set and read the app only through these helpers, so that
change edits this module instead of every test file;
``test_no_test_sets_or_reads_the_console_controllers_app`` keeps it that way.

Until then each helper does exactly what the statement it replaced did.
"""

from __future__ import annotations

from typing import Any


def bind_app(controller: Any, app: Any) -> None:
    """Give ``controller`` the app, as ``controller.app = app`` did.

    Args:
        controller: A ``ConsoleChatController`` or a test double of one.
        app: The app, a fake app, or ``None`` for a controller with no app.
    """
    controller.app = app


def bound_app(controller: Any) -> Any:
    """Return the app ``controller`` holds.

    Args:
        controller: A ``ConsoleChatController`` or a test double of one.

    Returns:
        The app, or ``None`` when the controller holds none.
    """
    return getattr(controller, "app", None)


def update_app(controller: Any, **attributes: Any) -> None:
    """Set attributes on the controller's app, as ``controller.app.<name> = value`` did.

    Use it also for a patch on the app the controller already holds, made
    after the controller exists: once the controller holds its services
    instead, this is what still reaches it.

    Args:
        controller: A ``ConsoleChatController`` or a test double of one.
        **attributes: The app attributes to set, by name.

    Raises:
        AttributeError: The controller holds no app.
    """
    app = controller.app
    for name, value in attributes.items():
        setattr(app, name, value)


def bind_runtime_app(controller: Any, runtime: Any) -> None:
    """Bind the runtime's app, as ``runtime.set_chat_controller(controller)`` does.

    Called just before that hand-off, which sets ``controller.app`` to the
    runtime's app when it has one; once the runtime builds the controller's
    services at construction, a controller the test built itself gets them
    here. A runtime double, a runtime without an app, or no controller
    leaves it as it was.

    Args:
        controller: The controller about to be handed to ``runtime``, or ``None``.
        runtime: A ``ConsoleRuntime`` or a test double of one.
    """
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime

    if controller is None or not isinstance(runtime, ConsoleRuntime):
        return
    if runtime._app is not None:
        controller.app = runtime._app


def bind_fleet_marks(controller: Any, app: Any) -> None:
    """Give the controller's fleet wake the app's durable marks, as ``wire(app=app)`` did.

    Args:
        controller: A controller whose ``fleet_wake`` is the wake to wire.
        app: The app that owns the durable completion marks.
    """
    controller.fleet_wake.wire(app=app)
