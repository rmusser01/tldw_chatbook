"""Cached handler lookup and O(1) callback arity for Textual's message pump.

Every message a widget processes goes through ``MessagePump._get_dispatch_methods``,
and so does the ``Idle`` event the pump dispatches whenever its queue empties
(two lookups for a message that arrives alone, N + 1 for a burst of N).
Upstream walks the widget's whole MRO each time and makes three
``cls.__dict__`` lookups per class, although the answer only changes when a
class is created or patched. A ``call_later`` callback
additionally runs ``inspect.signature`` on every invocation, because the
``functools.partial`` it is wrapped in is new each time and upstream's
``_param_count`` cache lives on that partial.

TASK-40608 measured this on the Console (558 mounted widgets, Windows 10,
2026-11-21): one ``Pilot._wait_for_screen`` pass, which posts one callback to
every widget, cost 34.5 ms of UI-thread CPU. In an isolated 553-widget app the
same pass costs 26.3 ms upstream and 22.0 ms with the cached lookup; the
arity cache removes one ``inspect.signature`` call per widget on top of that.
The same per-message cost is paid by every timer tick, refresh and app message
in normal use.

Every ``Idle`` event also runs ``Widget._check_refresh``, which walks up to the
screen before it looks at the widget's four refresh flags. With none of them
set it does nothing else, so the replacement reads the flags first and only
then calls upstream.

All replacements keep upstream as the definition of behaviour:

* ``count_parameters`` only changes the ``partial`` case, and only when the
  wrapped callable is a plain Python function object. Upstream's own
  ``inspect.signature`` count for that function is then kept on the function,
  as upstream already does for callables that are not partials, so the
  hundreds of partials one barrier pass makes around the same function share
  one count. Everything else calls upstream.
* ``_get_dispatch_methods`` replays, per (pump class, message class, handler
  name), the list of classes that upstream would yield from. Upstream reads
  the class dictionaries on every dispatch; the cached plan is kept in step
  with them like this, and no further:

  * every plan is dropped when a handler attribute, ``_decorated_handlers`` or
    ``__bases__`` is set or deleted on any message-pump class through its
    metaclass (plain assignment, ``monkeypatch.setattr``, ``mock.patch.object``),
    before the write and again after it;
  * for every class in the MRO that is not a message-pump class (a plain
    mixin) the three lookups are re-checked by identity on each dispatch.

  Not seen: a class's ``_decorated_handlers`` dictionary changed in place,
  ``type.__setattr__(cls, ...)`` called directly on a message-pump class,
  ``__bases__`` set on a plain mixin or on a message class, a function that
  gains ``_textual_on`` after it was planned, and a handler replaced while a
  dispatch of the same message is under way (that dispatch finishes with the
  plan it started with). Nothing in the app or its tests does any of these.

* ``Widget._check_refresh`` calls upstream whenever a refresh flag is set.

The plan table holds at most ``_PLANS_MAX`` plans and is emptied when full (a
plan refers to its classes, so a table without a limit would also keep every
class a test process ever dispatched on).

Nothing is installed on any Textual release but the one these replacements
were derived from (``DERIVED_FROM_TEXTUAL``, the exact pin in
``pyproject.toml``), nor where the release of the imported Textual cannot be
shown, nor where upstream's metaclass has attribute hooks of its own:
upstream then stays in place, which is slower and never wrong. ``Tests/Performance/test_textual_dispatch_fastpath.py`` pins the
upstream source and compares the replacements' results with upstream's, so a
deliberate upgrade fails there first.
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import partial
from types import FunctionType
from typing import Any

import textual._callback as _callback
from textual.message import Message
from textual.message_pump import MessagePump, _MessagePumpMeta
from textual.widget import Widget

from .textual_css_fastpath import _textual_release

__all__ = [
    "install_dispatch_fastpath",
    "is_installed",
    "uninstall_dispatch_fastpath",
    "upstream",
]

#: Marks the patched callables so installation is idempotent and detectable.
_MARKER = "_tldw_dispatch_fastpath"

#: Attribute holding upstream's ``inspect.signature`` parameter count on a
#: plain function used as a partial's target.
_TOTAL = "_tldw_signature_parameters"

#: The Textual release the replacements were derived from.
DERIVED_FROM_TEXTUAL = "8.2.8"

#: (pump class, message class, handler name) -> plan; see ``_build_plan``.
_plans: dict[tuple[type, type, str], tuple] = {}
#: Emptied when it reaches this many plans (the app dispatches a few thousand
#: distinct ones; refilling costs one MRO walk a plan).
_PLANS_MAX = 16384
#: Handler names that have been asked for, with and without the ``_`` prefix,
#: and the two attributes that change what every plan was built from.
_watched_names: set[str] = {"_decorated_handlers", "__bases__"}
#: The upstream callables this module replaced, for the fidelity tests.
_upstream: dict[str, Any] = {}


def _build_plan(pump_class: type, message_class: type, method_name: str) -> tuple:
    """Record what upstream's MRO walk finds for this dispatch.

    Returns:
        ``(entries, mixins)``. ``entries`` holds, in MRO order, one
        ``(cls, decorated handlers, convention handler)`` per class that can
        yield. ``mixins`` holds, for each class that is not a message-pump
        class, its namespace and the three objects the walk read from it, so a
        later call can tell whether one was patched.
    """
    message_mro = [
        _type for _type in message_class.__mro__ if issubclass(_type, Message)
    ]
    private_name = f"_{method_name}"
    entries = []
    mixins = []
    for cls in pump_class.__mro__:
        namespace = cls.__dict__
        decorated = namespace.get("_decorated_handlers")
        private = namespace.get(private_name)
        public = namespace.get(method_name)
        if cls is not object and not isinstance(cls, _MessagePumpMeta):
            mixins.append((namespace, private_name, decorated, private, public))
        handlers: list = []
        if decorated:
            for message_type in message_mro:
                handlers.extend(decorated.get(message_type, []))
        method = private or public
        if method is not None and getattr(method, "_textual_on", None):
            method = None
        if handlers or method is not None:
            entries.append((cls, tuple(handlers), method))
    return tuple(entries), tuple(mixins)


def _fast_get_dispatch_methods(
    self: MessagePump, method_name: str, message: Message
) -> Iterable[tuple[type, Any]]:
    """``MessagePump._get_dispatch_methods`` from a cached, validated plan."""
    key = (self.__class__, message.__class__, method_name)
    plan = _plans.get(key)
    if plan is not None:
        for namespace, private_name, decorated, private, public in plan[1]:
            if (
                namespace.get("_decorated_handlers") is not decorated
                or namespace.get(private_name) is not private
                or namespace.get(method_name) is not public
            ):
                plan = None
                break
    if plan is None:
        _watched_names.add(method_name)
        _watched_names.add(f"_{method_name}")
        if len(_plans) >= _PLANS_MAX:
            _plans.clear()
        plan = _plans[key] = _build_plan(*key)
    entries = plan[0]
    if not entries:
        return

    from textual._on import OnNoWidget
    from textual.css.match import match
    from textual.widget import Widget

    methods_dispatched: set = set()
    for cls, handlers, method in entries:
        if message._no_default_action:
            break
        for handler, selectors in handlers:
            if handler in methods_dispatched:
                continue
            if not selectors:
                yield cls, handler.__get__(self, cls)
                methods_dispatched.add(handler)
            else:
                if not message._sender:
                    continue
                for attribute, selector in selectors.items():
                    node = getattr(message, attribute)
                    if node is None:
                        break
                    if not isinstance(node, Widget):
                        raise OnNoWidget(
                            f"on decorator can't match against {attribute!r} as it is not a widget."
                        )
                    if not match(selector, node):
                        break
                else:
                    yield cls, handler.__get__(self, cls)
                    methods_dispatched.add(handler)
        if method is not None:
            yield cls, method.__get__(self, cls)


def _forgetting(original: Any) -> Any:
    """Wrap ``type.__setattr__``/``__delattr__`` to drop plans a patch may change."""

    def changed(cls: type, name: str, *value: Any) -> None:
        if name not in _watched_names:
            return original(cls, name, *value)
        _plans.clear()
        try:
            return original(cls, name, *value)
        finally:
            # Again after the write: a dispatch on another thread may have
            # planned from the old value in between.
            _plans.clear()

    setattr(changed, _MARKER, True)
    return changed


def install_dispatch_fastpath() -> bool:
    """Install the fast paths on the Textual release they were derived from. Idempotent.

    Returns:
        ``True`` if this call installed them; ``False`` if an earlier call
        did, or if the imported Textual is another release, lacks one of the
        internals replaced here, or has attribute hooks of its own on the
        message-pump metaclass. Upstream then stays in place untouched.
    """
    if _textual_release() != DERIVED_FROM_TEXTUAL:
        return False
    try:
        # Every upstream object is read before anything is replaced.
        upstream_dispatch = MessagePump._get_dispatch_methods
        upstream_count = _callback.count_parameters
        upstream_total = _callback._count_parameters
        upstream_check_refresh = Widget._check_refresh
    except AttributeError:
        return False
    if getattr(upstream_dispatch, _MARKER, False):
        return False
    # The two hooks set below are put on the metaclass and deleted from it
    # again on uninstall, which is right only while upstream defines neither.
    if "__setattr__" in vars(_MessagePumpMeta) or "__delattr__" in vars(_MessagePumpMeta):
        return False

    def count_parameters(func: Any) -> int:
        try:
            return func._param_count
        except AttributeError:
            pass
        if type(func) is partial and type(func.func) is FunctionType:
            target = func.func
            total = target.__dict__.get(_TOTAL)
            if total is None:
                total = upstream_total(target)
                target.__dict__[_TOTAL] = total
            param_count = total - (len(func.args) + len(func.keywords))
            try:
                func._param_count = param_count
            except TypeError:
                pass
            return param_count
        return upstream_count(func)

    setattr(count_parameters, _MARKER, True)
    _upstream["count_parameters"] = upstream_count
    _callback.count_parameters = count_parameters

    def _check_refresh(self: Widget) -> None:
        if (
            self._layout_required
            or self._repaint_required
            or self._scroll_required
            or self._refresh_styles_required
        ):
            upstream_check_refresh(self)

    _upstream["check_refresh"] = upstream_check_refresh
    Widget._check_refresh = _check_refresh  # type: ignore[method-assign]

    setattr(_fast_get_dispatch_methods, _MARKER, True)
    _upstream["get_dispatch_methods"] = upstream_dispatch
    MessagePump._get_dispatch_methods = _fast_get_dispatch_methods  # type: ignore[method-assign]
    _MessagePumpMeta.__setattr__ = _forgetting(type.__setattr__)  # type: ignore[method-assign]
    _MessagePumpMeta.__delattr__ = _forgetting(type.__delattr__)  # type: ignore[method-assign]
    return True


def upstream(name: str) -> Any:
    """The upstream callable a fast path replaced (``"count_parameters"``,
    ``"get_dispatch_methods"`` or ``"check_refresh"``), for tests that compare
    the two."""
    return _upstream[name]


def is_installed() -> bool:
    """Whether the fast paths are currently installed."""
    return bool(getattr(getattr(MessagePump, "_get_dispatch_methods", None), _MARKER, False))


def uninstall_dispatch_fastpath() -> bool:
    """Put upstream back (tests of the installation rule).

    Returns:
        ``True`` if the fast paths were installed and are now removed.
    """
    if not is_installed():
        return False
    _callback.count_parameters = _upstream.pop("count_parameters")
    Widget._check_refresh = _upstream.pop("check_refresh")  # type: ignore[method-assign]
    MessagePump._get_dispatch_methods = _upstream.pop("get_dispatch_methods")  # type: ignore[method-assign]
    for name in ("__setattr__", "__delattr__"):
        type.__delattr__(_MessagePumpMeta, name)
    _plans.clear()
    return True
