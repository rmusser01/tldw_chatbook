"""An extracted Console controller must define every ``self.<name>`` it reads.

TASK-33621.15. The wave-4 moves out of ``ChatScreen`` turned screen methods
into controllers in ``UI/Console_Modules`` that reach the screen through
injected accessors. One moved call kept the screen's spelling:
``ConsoleSessionController._close_console_session_tab`` called
``self._console_runtime()``, but the controller only has
``self._console_runtime_accessor``. The ``AttributeError`` was swallowed by
the close worker's ``exit_on_error=False``, so from b7dd8e53f2 (2026-09-08)
no Console tab could be closed, with no toast and no log line, for three
weeks. The routing tests that encoded the right outcome ran in no PR gate.

This check finds that shape without importing anything: in every class of
``UI/Console_Modules`` that has no base class and no ``__getattr__``, each
``self.<name>`` read must be defined by the class itself -- a method, a class
attribute, a ``self.<name> = ...`` assignment, or ``setattr(self, "<name>",
...)``. ``self.<name> += ...``, ``self.<name>[k] = ...`` and
``self.<name>.x = ...`` read ``<name>`` before storing, so they are reads,
not definitions. A class with a base inherits names this AST cannot see, so
it is out of scope rather than guessed at.

It is the ``self`` analogue of ``test_no_undefined_module_globals.py``.
"""

from __future__ import annotations

import ast
import re
import textwrap
import warnings
from collections.abc import Iterator
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONSOLE_MODULES = _REPO_ROOT / "tldw_chatbook" / "UI" / "Console_Modules"

#: ``module path::Class.attribute`` reads known to be unresolved, each with
#: its reason. Keep it empty: an entry here is a controller path that raises
#: ``AttributeError`` the moment it runs.
_EXEMPT: dict[str, str] = {}


def _self_attribute(node: ast.AST) -> str | None:
    """The ``<name>`` of a ``self.<name>`` expression, else ``None``."""

    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    ):
        return node.attr
    return None


def _bound_self_names(target: ast.AST) -> Iterator[str]:
    """The ``<name>`` of each ``self.<name>`` an assignment target binds.

    Only a bare ``self.<name>``, alone or unpacked from a tuple or list,
    binds ``<name>``. ``self.<name>[key] = ...`` and ``self.<name>.x = ...``
    read ``self.<name>`` to store into it, so they define nothing.
    """

    if (name := _self_attribute(target)) is not None:
        yield name
    elif isinstance(target, (ast.Tuple, ast.List)):
        for element in target.elts:
            yield from _bound_self_names(element)
    elif isinstance(target, ast.Starred):
        yield from _bound_self_names(target.value)


def _self_read(node: ast.AST) -> str | None:
    """The ``<name>`` a node reads from ``self``, else ``None``.

    ``self.<name> += ...`` is a read although its target is a ``Store``.
    """

    if isinstance(node, ast.AugAssign):
        return _self_attribute(node.target)
    name = _self_attribute(node)
    if name is not None and isinstance(node.ctx, ast.Load):
        return name
    return None


def _own_nodes(cls: ast.ClassDef):
    """Every node inside ``cls`` except those of classes nested in it.

    A nested class's ``self`` is a different object.
    """

    stack = list(cls.body)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.ClassDef):
            continue
        yield node
        stack.extend(ast.iter_child_nodes(node))


def _defined_names(cls: ast.ClassDef) -> set[str]:
    names: set[str] = set()
    for node in cls.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                names.update(
                    sub.id for sub in ast.walk(target) if isinstance(sub, ast.Name)
                )
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    for node in _own_nodes(cls):
        # Not ``AugAssign``: ``self.<name> += 1`` reads ``<name>`` first. Not
        # a bare ``self.<name>: T`` either: without a value nothing is bound.
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
        else:
            targets = []
        for target in targets:
            names.update(_bound_self_names(target))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "setattr"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == "self"
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            names.add(node.args[1].value)
    return names


def _in_scope(cls: ast.ClassDef) -> bool:
    """A base-less class that resolves attributes only through itself."""

    if any(
        not (isinstance(base, ast.Name) and base.id == "object") for base in cls.bases
    ):
        return False
    return not any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in {"__getattr__", "__getattribute__"}
        for node in cls.body
    )


def _unresolved_in(tree: ast.AST, relative: str) -> tuple[int, dict[str, int]]:
    """Count the in-scope classes of ``tree`` and map each unresolved read to its line."""

    scanned = 0
    unresolved: dict[str, int] = {}
    for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
        if not _in_scope(cls):
            continue
        scanned += 1
        defined = _defined_names(cls)
        for node in _own_nodes(cls):
            name = _self_read(node)
            if (
                name is None
                or name in defined
                or (name.startswith("__") and name.endswith("__"))
            ):
                continue
            unresolved.setdefault(f"{relative}::{cls.name}.{name}", node.lineno)
    return scanned, unresolved


def _unresolved_reads() -> tuple[int, dict[str, int]]:
    """Count the in-scope classes and map each unresolved read to its line."""

    scanned = 0
    unresolved: dict[str, int] = {}
    for path in sorted(_CONSOLE_MODULES.glob("*.py")):
        relative = path.relative_to(_REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=relative)
        count, reads = _unresolved_in(tree, relative)
        scanned += count
        unresolved.update(reads)
    return scanned, unresolved


def test_console_controllers_read_only_self_attributes_they_define() -> None:
    """Every ``self.<name>`` a base-less Console_Modules class reads is defined."""

    scanned, unresolved = _unresolved_reads()
    # A glob or scope bug that silently scans nothing must not pass as clean.
    assert scanned >= 50, f"only {scanned} Console_Modules classes were scanned"
    offenders = {key: line for key, line in unresolved.items() if key not in _EXEMPT}
    assert not offenders, (
        "Console_Modules classes read self attributes they never define "
        "(an AttributeError when that path runs -- see this module's docstring):\n"
        + "\n".join(f"  {key} (line {line})" for key, line in sorted(offenders.items()))
    )


@pytest.mark.parametrize("key", sorted(_EXEMPT))
def test_exempt_reads_are_still_unresolved(key: str) -> None:
    """An exemption whose read got fixed must be deleted with it."""

    assert key in _unresolved_reads()[1], f"{key} is resolved now; drop its exemption"


def _probe_reads(body: str) -> set[str]:
    """Unresolved reads of a base-less ``Probe`` class whose body is ``body``."""

    source = "class Probe:\n" + textwrap.indent(body, "    ")
    return set(_unresolved_in(ast.parse(source), "probe.py")[1])


@pytest.mark.parametrize(
    ("body", "missing"),
    [
        ("def bump(self):\n    self.count += 1\n", "count"),
        ("def bump(self, key):\n    self.counts[key] += 1\n", "counts"),
        ("def put(self, key):\n    self.cache[key] = 1\n", "cache"),
        ("def ready(self):\n    self.state.ready = True\n", "state"),
        (
            "def __init__(self):\n    self.ready: bool\n"
            "def read(self):\n    return self.ready\n",
            "ready",
        ),
    ],
    ids=[
        "augassign",
        "augassign-subscript",
        "subscript-store",
        "attr-store",
        "bare-annotation",
    ],
)
def test_a_store_that_reads_first_does_not_define_the_name(
    body: str, missing: str
) -> None:
    """``self.x += 1``, ``self.x[k] = v`` and ``self.x.y = v`` read ``self.x``.

    Each raises ``AttributeError`` when ``x`` was never bound, so none of
    them may count as the definition that clears ``x`` (Qodo, PR #2933).
    """

    assert _probe_reads(body) == {f"probe.py::Probe.{missing}"}


@pytest.mark.parametrize(
    "body",
    [
        "def __init__(self):\n    self.count = 0\n"
        "def bump(self):\n    self.count += 1\n",
        "def __init__(self):\n    self.counts = {}\n"
        "def bump(self, key):\n    self.counts[key] += 1\n",
        "count = 0\ndef bump(self):\n    self.count += 1\n",
        "def __init__(self):\n    self.a, (self.b, *self.c) = 1, (2, 3)\n"
        "def read(self):\n    return self.a, self.b, self.c\n",
        "def __init__(self):\n    self.ready: bool = False\n"
        "def read(self):\n    return self.ready\n",
        "def __init__(self):\n    setattr(self, 'late', 1)\n"
        "def read(self):\n    return self.late\n",
    ],
    ids=[
        "init-then-bump",
        "init-then-subscript-bump",
        "class-attr",
        "unpacking",
        "annotated",
        "setattr",
    ],
)
def test_a_real_binding_defines_the_name(body: str) -> None:
    """Negative control: every way a class really binds ``self.x`` still clears it."""

    assert _probe_reads(body) == set()


# --- TASK-36947.4.1: tests reach a Console controller's app through one helper ---
#
# TASK-36947.4 replaces ``controller.app`` with a host of services. Until it
# lands, tests set and read the app only through
# ``Tests/Chat/console_controller_factory.py``, so that change edits one module
# instead of every test file. This is #3476's test scan (f33962e576) plus:
# ``delattr``, method ``setattr`` (``monkeypatch.setattr``) and
# ``patch.object(controller, "app", ...)``; ``controller.__dict__["app"]`` and
# ``vars(controller)`` lookups; local names bound to a controller
# (``ctrl = ConsoleChatController(...)``, ``ctrl = object.__new__(
# ConsoleChatController)``); and an item of a rig a controller-named call or
# fixture returns (``rig[7].app``).
#
# Blind spots: a controller reached under a name that is neither
# controller-named nor bound to one in the same module (a function parameter
# ``ctrl``, ``rig.ctrl``); a name bound by tuple unpacking
# (``ctrl, store = _parked_controller()``) or as a ``for``/``with`` target; an
# item of a container whose origin the module does not show (``rigs[0][7].app``
# from another module's fixture); ``patch.multiple(controller, app=...)``; and
# a dotted-string patch target (``patch("pkg.mod.controller.app")``).

_TESTS = _REPO_ROOT / "Tests"
_APP_HELPER = "Tests/Chat/console_controller_factory.py"
#: Other names Chat/ code and tests give the Console chat controller.
_CONTROLLER_ALIASES = {"creator", "preparation_owner"}
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
#: Every site spells ``.app`` or the string ``"app"``.
_MENTIONS_APP = re.compile(r"""\.app\b|['"]app['"]""")


def _terminal_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _controller_named(node: ast.AST) -> bool:
    name = _terminal_name(node)
    return "controller" in name.lower() or name in _CONTROLLER_ALIASES


def _is_controller(node: ast.AST, aliases: set[str]) -> bool:
    """Whether ``node`` evaluates to a Console controller, as far as the AST says.

    A controller-named name or attribute, a local alias of one, a call to
    something whose name ends in controller or ``controller_rig``
    (``ConsoleChatController(...)``, ``runtime.ensure_chat_controller(...)``,
    ``_controller_rig(...)``), ``object.__new__(ConsoleChatController)``,
    ``copy``/``copy.copy`` of one, or an item of a local alias or such a call
    (``rig[7]``).
    """
    if isinstance(node, (ast.Await, ast.NamedExpr)):
        return _is_controller(node.value, aliases)
    if isinstance(node, ast.Subscript):
        container = node.value
        return (
            isinstance(container, ast.Name) and container.id in aliases
        ) or (isinstance(container, ast.Call) and _is_controller(container, aliases))
    if isinstance(node, ast.Name) and node.id in aliases:
        return True
    if isinstance(node, (ast.Name, ast.Attribute)):
        return _controller_named(node)
    if isinstance(node, ast.Call):
        callee = _terminal_name(node.func)
        if re.search(r"controller(_rig|_accessor)?$", callee.lower()):
            return True
        if callee == "__new__" and node.args and _controller_named(node.args[0]):
            return True
        return callee == "copy" and bool(node.args) and _is_controller(node.args[0], aliases)
    return False


def _instance_dict_owner(node: ast.AST) -> ast.AST | None:
    """``x`` of ``x.__dict__`` or ``vars(x)``, else ``None``."""
    if isinstance(node, ast.Attribute) and node.attr == "__dict__":
        return node.value
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "vars"
        and len(node.args) == 1
    ):
        return node.args[0]
    return None


def _is_app_key(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value == "app"


def _app_receiver(node: ast.AST) -> ast.AST | None:
    """The receiver of ``<x>.app``, of ``getattr``/``setattr``/``patch.object``/...
    ``(<x>, "app")``, or of ``<x>.__dict__["app"]``/``vars(<x>).get("app")``."""
    if isinstance(node, ast.Attribute) and node.attr == "app":
        return node.value
    if isinstance(node, ast.Subscript) and _is_app_key(node.slice):
        return _instance_dict_owner(node.value)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in {"get", "pop", "setdefault"}
        and node.args
        and _is_app_key(node.args[0])
    ):
        return _instance_dict_owner(node.func.value)
    if not (
        isinstance(node, ast.Call)
        and len(node.args) > 1
        and isinstance(node.args[1], ast.Constant)
        and node.args[1].value == "app"
    ):
        return None
    func = node.func
    if isinstance(func, ast.Name) and func.id in {
        "getattr",
        "getattr_static",
        "hasattr",
        "setattr",
        "delattr",
    }:
        return node.args[0]
    if isinstance(func, ast.Attribute) and func.attr in {
        "getattr_static",
        "setattr",
        "delattr",
        "__setattr__",
        "object",  # unittest.mock's patch.object
    }:
        return node.args[0]
    return None


def _scope_nodes(scope: ast.AST) -> list[ast.AST]:
    """The nodes of ``scope`` outside the functions and classes nested in it."""
    nodes, stack = [], list(ast.iter_child_nodes(scope))
    while stack:
        node = stack.pop()
        nodes.append(node)
        if not isinstance(node, _SCOPES):
            stack.extend(ast.iter_child_nodes(node))
    return nodes


def _scope_aliases(nodes: list[ast.AST], inherited: set[str]) -> set[str]:
    """``inherited`` plus the names this scope binds to a controller.

    A function defined here that returns or yields a controller (a fixture
    such as ``def rig(tmp_path): return _controller_rig(tmp_path)``) counts
    too: tests receive it under its name as a parameter.
    """
    aliases = set(inherited)
    for _ in range(3):  # an alias of an alias, in any statement order
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if any(
                    isinstance(inner, (ast.Return, ast.Yield))
                    and inner.value is not None
                    and _is_controller(inner.value, aliases)
                    for inner in _scope_nodes(node)
                ):
                    aliases.add(node.name)
                continue
            if isinstance(node, ast.Assign):
                pairs = [(target, node.value) for target in node.targets]
            elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value:
                pairs = [(node.target, node.value)]
            else:
                continue
            for target, value in pairs:
                if isinstance(target, ast.Name) and _is_controller(value, aliases):
                    aliases.add(target.id)
    return aliases


def controller_app_sites(source: str) -> list[ast.AST]:
    """Every node that sets, reads or deletes a Console controller's ``app``."""
    with warnings.catch_warnings():  # a module's invalid escapes are not ours
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(source)
    sites: list[ast.AST] = []

    def visit(scope: ast.AST, inherited: set[str]) -> None:
        nodes = _scope_nodes(scope)
        aliases = _scope_aliases(nodes, inherited)
        if (
            isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef))
            and scope.name.startswith("_controller_")
            and scope.args.args
            and scope.args.args[0].arg == "self"
        ):
            aliases = aliases | {"self"}
        for node in nodes:
            receiver = _app_receiver(node)
            if receiver is not None and _is_controller(receiver, aliases):
                sites.append(node)
            if isinstance(node, _SCOPES):
                visit(node, aliases)

    visit(tree, set())
    return sites


def _controller_app_lines(source: str) -> list[int]:
    return sorted(node.lineno for node in controller_app_sites(source))


def test_no_test_sets_or_reads_the_console_controllers_app() -> None:
    """No test file under ``Tests/`` sets or reads ``controller.app`` (TASK-36947.4.6 AC #1)."""

    offenders, scanned = [], 0
    for path in sorted(_TESTS.rglob("*.py")):
        rel = path.relative_to(_REPO_ROOT).as_posix()
        scanned += 1
        text = path.read_text(encoding="utf-8")
        if _MENTIONS_APP.search(text):  # parse only files that can hold a site
            offenders += [f"{rel}:{line}" for line in _controller_app_lines(text)]
    assert scanned > 1000, f"only {scanned} test modules were scanned"
    assert not offenders, (
        f"{offenders} set or read a Console controller's ``app``; use bind_app, "
        "bound_app or update_app from Tests/Chat/console_controller_factory.py "
        "(TASK-36947.4.6)"
    )


def test_no_module_reads_the_console_controllers_app() -> None:
    """No production module under ``tldw_chatbook/`` sets or reads a Console controller's ``app`` (TASK-36947.4.6 AC #1)."""

    package = _REPO_ROOT / "tldw_chatbook"
    offenders, scanned = [], 0
    for path in sorted(package.rglob("*.py")):
        rel = path.relative_to(_REPO_ROOT).as_posix()
        if rel in _NOT_THE_CONSOLE_CONTROLLER_PROD:
            continue
        scanned += 1
        text = path.read_text(encoding="utf-8")
        if _MENTIONS_APP.search(text):
            offenders += [f"{rel}:{line}" for line in _controller_app_lines(text)]
    assert scanned > 500, f"only {scanned} production modules were scanned"
    assert not offenders, (
        f"{offenders} set or read a Console controller's ``app``; "
        "read services/capabilities from controller.host or take the app from "
        "ConsoleRuntime for custody proofs (TASK-36947.4.6)"
    )


def test_console_chat_controller_has_no_app_attribute() -> None:
    """A constructed ``ConsoleChatController`` exposes no ``app`` attribute (TASK-36947.4.6 AC #1)."""

    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore

    controller = ConsoleChatController(store=ConsoleChatStore(), provider_gateway=None)
    assert "app" not in dir(controller), (
        "ConsoleChatController must not define or hold an ``app`` attribute"
    )


@pytest.mark.parametrize(
    "source",
    [
        "controller.app = fake",
        "x = case.rig.controller.app.notify",
        "del host.controller.app",
        "controller.app.unified_mcp_service = service",
        "setattr(controller, 'app', fake)",
        "monkeypatch.setattr(self._chat_controller, 'app', fake)",
        "x = getattr(preparation_owner, 'app', None)",
        "ctrl = ConsoleChatController(store=s)\nctrl.app = fake",
        "def f(c):\n    ctrl = copy.copy(c.controller)\n    return ctrl.app",
        "ctrl = await runtime.ensure_chat_controller()\ndef g():\n    ctrl.app = x",
        "with patch.object(controller, 'app', None):\n    pass",
        "rig = _controller_rig(tmp_path)\nrig[7].app = x",
        "def rig(tmp_path):\n    return _controller_rig(tmp_path)\n"
        "def test_x(rig):\n    rig[7].app = x",
        "controller.__dict__['app'] = x",
        "x = vars(rig.controller).get('app')",
        "ctrl = object.__new__(ConsoleChatController)\nctrl.app = None",
        "ctrl = ConsoleChatController.__new__(ConsoleChatController)\nctrl.app = x",
        "item = rig[7]\nitem.app = x\ndef rig(tmp_path):\n    return _controller_rig(tmp_path)",
        "def _controller_moved(self):\n    return self.app",
    ],
    ids=[
        "write",
        "read",
        "delete",
        "member-write",
        "setattr",
        "monkeypatch-setattr",
        "getattr-alias-name",
        "constructed-alias",
        "copied-alias",
        "alias-in-closure",
        "patch-object",
        "rig-item",
        "rig-fixture-item",
        "instance-dict",
        "vars-get",
        "object-new",
        "class-new",
        "rig-item-alias",
        "moved-method-self",
    ],
)
def test_controller_app_scan_flags_each_shape(source: str) -> None:
    """Negative control: each shape the guard exists for is caught."""

    assert len(_controller_app_lines(textwrap.dedent(source))) == 1


@pytest.mark.parametrize(
    "source",
    [
        "app = controller.store.app_config",
        "screen.app = fake",
        "app.unified_mcp_service = service",
        "bind_app(controller, fake)",
        "ctrl = controller.app_instance\nctrl.app = x",
        "x = pilot.app.screen_stack[0].app",
        "apps = make_apps()\napps[0].app = x",
        "vars(screen)['app'] = x",
        "with patch.object(screen, 'app', None):\n    pass",
        "scr = _ControllerScreen(pilot)\nx = scr.app",
        "harness = _ControllerCardsHarness()\nharness.app = x",
        "x = controller_events[0].app",
        "x = controller.store.sessions[0].app",
        "screen = object.__new__(ChatScreen)\nscreen.app = x",
    ],
)
def test_controller_app_scan_leaves_other_receivers(source: str) -> None:
    """Negative control: apps that are not a controller's are not flagged."""

    assert _controller_app_lines(source) == []


# --- TASK-36947.4.2: Console custody takes the app from the runtime ---

_CUSTODY_MODULES = (
    "tldw_chatbook/Agents/hooks_v2/native_commands.py",
    "tldw_chatbook/Agents/legacy_hook_ownership.py",
    "tldw_chatbook/Agents/native_source_storage.py",
    "tldw_chatbook/Agents/ordinary_tree.py",
    "tldw_chatbook/Agents/workflow_phase.py",
    "tldw_chatbook/Agents/workflow_run_service.py",
    "tldw_chatbook/Agents/workflow_task_scope.py",
    "tldw_chatbook/Chat/console_chat_start.py",
    "tldw_chatbook/Chat/console_configuration_preparation.py",
    "tldw_chatbook/Chat/console_hook_preparation.py",
    "tldw_chatbook/Chat/console_ordinary_tree.py",
    "tldw_chatbook/Chat/console_plugin_hook_preparation.py",
    "tldw_chatbook/Chat/console_plugin_tests.py",
    "tldw_chatbook/Chat/console_preparation_reads.py",
    "tldw_chatbook/Chat/console_project_index_preparation.py",
    "tldw_chatbook/Chat/console_prompt_mixin_service.py",
    "tldw_chatbook/Chat/console_raw_cli_custody.py",
    "tldw_chatbook/Chat/console_received_dispatch.py",
    "tldw_chatbook/Chat/console_reference_preparation.py",
    "tldw_chatbook/Chat/console_run_start_tools.py",
    "tldw_chatbook/Chat/console_runtime.py",
    "tldw_chatbook/Chat/console_ssh_custody.py",
    "tldw_chatbook/Chat/console_tool_surface_preview.py",
    "tldw_chatbook/Chat/console_workflow_preparation.py",
    "tldw_chatbook/Chat/console_workflow_runs.py",
)


def test_no_custody_module_reads_the_console_controllers_app() -> None:
    """No Console custody module sets or reads a controller's ``app`` (TASK-36947.4.2)."""

    offenders: list[str] = []
    for rel in _CUSTODY_MODULES:
        path = _REPO_ROOT / rel
        assert path.is_file(), f"missing custody module {rel}"
        text = path.read_text(encoding="utf-8")
        if _MENTIONS_APP.search(text):
            offenders += [f"{rel}:{line}" for line in _controller_app_lines(text)]
    assert not offenders, (
        f"{offenders} set or read a Console controller's ``app``; "
        "take the app from the controller's runtime instead (TASK-36947.4.2)"
    )


# --- TASK-36947.4.3: ConsoleChatController uses ConsoleControllerHost ---

#: Chat/ modules whose controller.app references are intentionally deferred to
#: TASK-36947.4.4 (interrupt rounds / fleet wake) or TASK-36947.4.6 (closeout).
_DEFERRED_CHAT_APP_MODULES = frozenset(
    {
        "tldw_chatbook/Chat/console_launch_wake.py",
        "tldw_chatbook/Chat/console_remote_commands.py",
        "tldw_chatbook/Chat/console_runtime.py",
        "tldw_chatbook/Chat/archive_recovery/runtime.py",
    }
)

#: No controller ``self.app`` lines remain after TASK-36947.4.6.
_DEFERRED_CONTROLLER_APP_LINES: frozenset[str] = frozenset()

_NOT_THE_CONSOLE_CONTROLLER_PROD = {
    "tldw_chatbook/UI/Library_Modules/library_file_export.py",
}

_HOST_ATTR_NAMES = frozenset({"_host", "host"})


def _is_host_key(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value in _HOST_ATTR_NAMES


def _iter_assign_targets(target: ast.AST):
    """Yield assignment/delete targets structurally without walking Load slices."""
    if isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            yield from _iter_assign_targets(elt)
    elif isinstance(target, ast.Starred):
        yield from _iter_assign_targets(target.value)
    else:
        yield target


def _function_param_names(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> set[str]:
    names = {
        a.arg
        for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
    }
    if node.args.vararg is not None:
        names.add(node.args.vararg.arg)
    if node.args.kwarg is not None:
        names.add(node.args.kwarg.arg)
    return names


def _host_write_receivers(node: ast.AST):
    """Yield every receiver when ``node`` writes or deletes ``_host`` or ``host``."""
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            for leaf in _iter_assign_targets(target):
                if isinstance(leaf, ast.Attribute) and leaf.attr in _HOST_ATTR_NAMES:
                    yield leaf.value
                elif isinstance(leaf, ast.Subscript) and _is_host_key(leaf.slice):
                    owner = _instance_dict_owner(leaf.value)
                    if owner is not None:
                        yield owner
        return
    if isinstance(node, ast.Delete):
        for target in node.targets:
            for leaf in _iter_assign_targets(target):
                if isinstance(leaf, ast.Attribute) and leaf.attr in _HOST_ATTR_NAMES:
                    yield leaf.value
                elif isinstance(leaf, ast.Subscript) and _is_host_key(leaf.slice):
                    owner = _instance_dict_owner(leaf.value)
                    if owner is not None:
                        yield owner
        return
    if not isinstance(node, ast.Call):
        return
    func = node.func
    if (
        isinstance(func, ast.Attribute)
        and func.attr in {"pop", "setdefault"}
        and node.args
        and _is_host_key(node.args[0])
    ):
        owner = _instance_dict_owner(func.value)
        if owner is not None:
            yield owner
        return
    if (
        isinstance(func, ast.Attribute)
        and func.attr == "update"
        and _instance_dict_owner(func.value) is not None
    ):
        if any(kw.arg in _HOST_ATTR_NAMES for kw in node.keywords):
            yield _instance_dict_owner(func.value)
            return
        if node.args and isinstance(node.args[0], ast.Dict):
            if any(k is not None and _is_host_key(k) for k in node.args[0].keys):
                yield _instance_dict_owner(func.value)
                return
    if (
        isinstance(func, ast.Attribute)
        and func.attr == "__setattr__"
        and node.args
        and _is_host_key(node.args[0])
    ):
        # controller.__setattr__("_host", h)
        yield func.value
        return
    if (
        len(node.args) > 1
        and _is_host_key(node.args[1])
    ):
        if isinstance(func, ast.Name) and func.id in {"setattr", "delattr"}:
            yield node.args[0]
            return
        if isinstance(func, ast.Attribute) and func.attr in {
            "setattr",
            "delattr",
            "__setattr__",
            "object",  # unittest.mock's patch.object
        }:
            yield node.args[0]
            return


def _controller_host_writes(
    source: str, *, controller_helpers: bool = False
) -> list[int]:
    """Lines rebinding or deleting a Console controller's ``_host`` or ``host``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(source)
    lines: list[int] = []

    def visit(
        scope: ast.AST,
        inherited: set[str],
        *,
        in_controller_class: bool = False,
        top_level: bool = False,
    ) -> None:
        nodes = _scope_nodes(scope)
        aliases = _scope_aliases(nodes, inherited)
        for node in nodes:
            if any(
                _is_controller(receiver, aliases)
                for receiver in _host_write_receivers(node)
            ):
                lines.append(node.lineno)
            if isinstance(node, ast.ClassDef):
                visit(
                    node,
                    aliases - {"self"},
                    in_controller_class=(node.name == "ConsoleChatController"),
                )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_aliases = set(aliases)
                params = _function_param_names(node)
                has_self = bool(node.args.args and node.args.args[0].arg == "self")
                if in_controller_class and has_self:
                    if node.name == "__init__":
                        fn_aliases.discard("self")
                    else:
                        fn_aliases.add("self")
                elif top_level and controller_helpers and has_self:
                    fn_aliases.add("self")
                elif "self" in params:
                    fn_aliases.discard("self")
                visit(node, fn_aliases)
            elif isinstance(node, _SCOPES):
                visit(node, aliases)

    visit(tree, set(), top_level=True)
    return sorted(set(lines))


def _chat_controller_app_sites(
    source: str, *, controller_helpers: bool = False
) -> tuple[list[tuple[int, bool]], int]:
    """Return ``((lineno, in_controller_init), init_count)`` for controller ``app`` sites."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(source)
    hits: list[tuple[int, bool]] = []
    init_count = 0

    def visit(
        scope: ast.AST,
        inherited: set[str],
        *,
        in_controller_class: bool = False,
        in_controller_init: bool = False,
        top_level: bool = False,
    ) -> None:
        nonlocal init_count
        nodes = _scope_nodes(scope)
        aliases = _scope_aliases(nodes, inherited)
        for node in nodes:
            receiver = _app_receiver(node)
            if receiver is not None and _is_controller(receiver, aliases):
                hits.append((node.lineno, in_controller_init))
            if isinstance(node, ast.ClassDef):
                visit(
                    node,
                    aliases - {"self"},
                    in_controller_class=(node.name == "ConsoleChatController"),
                )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_aliases = set(aliases)
                params = _function_param_names(node)
                has_self = bool(node.args.args and node.args.args[0].arg == "self")
                is_init = in_controller_class and node.name == "__init__"
                if is_init:
                    init_count += 1
                if (in_controller_class or (top_level and controller_helpers)) and has_self:
                    fn_aliases.add("self")
                elif "self" in params:
                    fn_aliases.discard("self")
                next_in_init = is_init or (in_controller_init and "self" not in params)
                visit(node, fn_aliases, in_controller_init=next_in_init)
            elif isinstance(node, _SCOPES):
                visit(node, aliases, in_controller_init=in_controller_init)

    visit(tree, set(), top_level=True)
    return hits, init_count


def test_controller_and_moved_methods_read_host_not_app() -> None:
    """Controller class and Chat/ moved-method modules read from ``_host`` (TASK-36947.4.3 AC #2)."""

    chat_dir = _REPO_ROOT / "tldw_chatbook" / "Chat"
    offenders: list[str] = []
    deferred_seen: dict[str, int] = {line: 0 for line in _DEFERRED_CONTROLLER_APP_LINES}
    for path in sorted(chat_dir.rglob("*.py")):
        rel = path.relative_to(_REPO_ROOT).as_posix()
        if rel in _DEFERRED_CHAT_APP_MODULES:
            continue
        source = path.read_text(encoding="utf-8")
        if not _MENTIONS_APP.search(source):
            continue
        source_lines = source.splitlines()
        hits, _ = _chat_controller_app_sites(source, controller_helpers=True)
        seen_lines: set[int] = set()
        for line, in_init in sorted(hits):
            if line in seen_lines:
                continue
            seen_lines.add(line)
            text = source_lines[line - 1].strip()
            if (
                rel == "tldw_chatbook/Chat/console_chat_controller.py"
                and in_init
                and text in _DEFERRED_CONTROLLER_APP_LINES
            ):
                deferred_seen[text] += 1
                continue
            offenders.append(f"{rel}:{line}: {text}")
    assert not offenders, (
        "ConsoleChatController and moved methods must read services and UI "
        "capabilities from self._host, not self.app (TASK-36947.4.3):\n"
        + "\n".join(offenders)
    )
    assert deferred_seen == {line: 1 for line in _DEFERRED_CONTROLLER_APP_LINES}, (
        f"Expected each deferred ConsoleChatController.__init__ line once, saw {deferred_seen}"
    )


@pytest.mark.parametrize(
    "source",
    [
        "class ConsoleChatController:\n    def m(self):\n        return self.app\n",
        "def moved(self):\n    return self.app.call_from_thread\n",
        "def helper(creator):\n    return creator.app\n",
        "def helper(controller):\n    return inspect.getattr_static(controller, 'app', None)\n",
        "def helper(controller):\n    return vars(controller).get('app')\n",
        "def helper(controller):\n    return controller.__dict__['app']\n",
        "def helper(runtime):\n    ctrl = runtime.ensure_chat_controller()\n    return ctrl.app\n",
        "class ConsoleChatController:\n    def outer(self):\n        def inner():\n            return self.app\n",
    ],
    ids=[
        "controller-self-attr",
        "moved-method-self-attr",
        "creator-alias",
        "getattr-static",
        "vars-get",
        "dunder-dict",
        "local-alias",
        "nested-closure",
    ],
)
def test_controller_host_app_scan_flags_each_shape(source: str) -> None:
    """Negative control (TASK-36947.4.3 AC #2): every controller.app shape is caught."""

    hits, _ = _chat_controller_app_sites(source, controller_helpers=True)
    assert len(hits) == 1


def test_nothing_rebinds_the_console_controllers_host() -> None:
    """The host is bound once, in ``ConsoleChatController.__init__`` (TASK-36947.4.3 AC #4)."""

    package = _REPO_ROOT / "tldw_chatbook"
    offenders: list[str] = []
    for path in sorted(package.rglob("*.py")):
        rel = path.relative_to(_REPO_ROOT).as_posix()
        if rel in _NOT_THE_CONSOLE_CONTROLLER_PROD:
            continue
        source = path.read_text(encoding="utf-8")
        if "_host" not in source and ".host" not in source and "'host'" not in source and '"host"' not in source:
            continue
        offenders += [
            f"{rel}:{line}"
            for line in _controller_host_writes(
                source,
                controller_helpers=rel.startswith("tldw_chatbook/Chat/"),
            )
        ]
    assert not offenders, (
        f"{offenders} rebind a Console controller's host; it is built once "
        "where the app is and passed to the constructor (TASK-36947.4.3)"
    )


@pytest.mark.parametrize(
    "source",
    [
        "controller._host = host",
        "controller.host = host",
        "self._chat_controller._host = host",
        "setattr(controller, '_host', host)",
        "setattr(controller, 'host', host)",
        "object.__setattr__(controller, '_host', host)",
        "controller.__setattr__('_host', host)",
        "controller.__dict__['_host'] = host",
        "vars(controller)['_host'] = host",
        "del controller._host",
        "delattr(controller, '_host')",
        "patch.object(controller, '_host', host)",
        "ctrl = runtime.ensure_chat_controller()\nctrl._host = host",
        "class ConsoleChatController:\n    def rebind(self):\n        self._host = h",
        "class ConsoleChatController:\n    def outer(self):\n        def inner():\n            self._host = h",
        "other.host, controller._host = 1, 2",
        "def moved(self):\n    self._host = h",
    ],
    ids=[
        "attr-private",
        "attr-public",
        "runtime-chat-controller",
        "setattr-private",
        "setattr-public",
        "object-setattr",
        "method-setattr",
        "dunder-dict",
        "vars-subscript",
        "del-attr",
        "delattr",
        "patch-object",
        "local-alias",
        "method-rebind",
        "nested-closure",
        "tuple-target-rebind",
        "moved-helper-rebind",
    ],
)
def test_controller_host_write_scan_flags_each_shape(source: str) -> None:
    """Negative control (TASK-36947.4.3 AC #4): each rebind shape is caught; ``__init__`` & subscript reads are not."""

    assert len(_controller_host_writes(source, controller_helpers=True)) == 1
    init = (
        "class ConsoleChatController:\n"
        "    def __init__(self):\n"
        "        self._host = h\n"
    )
    assert _controller_host_writes(init, controller_helpers=True) == []
    assert _controller_host_writes("cache[controller.host] = 1", controller_helpers=True) == []


def test_controller_host_for_app_takes_each_member_from_its_real_slice() -> None:
    """Each ``MEMBER_SOURCES`` entry names a real ``ApplicationServices`` slice field (AC #3)."""

    import dataclasses
    from types import SimpleNamespace

    from tldw_chatbook import app_services
    from tldw_chatbook.Chat.console_controller_host import (
        MEMBER_SOURCES,
        ConsoleControllerHost,
        controller_host_for_app,
    )

    callable_fields = {
        "notify",
        "has_notify",
        "call_from_thread",
        "post_message",
        "on_ui_thread",
        "is_headless",
        "app_cannot_answer",
        "has_served_relay_publisher",
        "set_console_attention",
        "bell",
        "read_current_screen",
        "push_screen",
        "set_fleet_unseen_completion",
        "clear_fleet_unseen_completion",
        "read_app_config",
        "read_skills_scope_service",
        "read_local_skills_service",
        "read_calendar_scope_service",
        "read_settings_durability_owner",
        "read_new_chat_default_generation",
        "read_watchlists_operation_coordinator",
        "read_watchlists_command_service",
        "read_personal_context_service",
        "read_console_runtime",
        "read_console_runtime_static",
        "send_refusal",
        "publish_cold_skill_trust",
        "capture_turn_configuration",
        "remember_pending_mcp_capture",
        "capture_run_tool_read",
        "preflight_tool_surface",
        "read_project_index_service",
        "read_project_index_key",
        "publish_mcp_inspector_counts",
        "publish_selected_tool_count",
    }
    host_fields = {f.name for f in dataclasses.fields(ConsoleControllerHost)}
    assert host_fields == set(MEMBER_SOURCES) | {"has_host", "raw_cli_runtime"} | callable_fields

    bundle_fields = {
        f.name: f.type for f in dataclasses.fields(app_services.ApplicationServices)
    }
    slice_classes: dict[str, type] = {}
    for slice_name, type_expr in bundle_fields.items():
        base_name = str(type_expr).split("[", 1)[0].strip()
        cls = getattr(app_services, base_name, None)
        if cls is not None and dataclasses.is_dataclass(cls):
            slice_classes[slice_name] = cls

    expected: dict[str, object] = {}
    slice_values: dict[str, dict[str, object]] = {}
    for member, (slice_name, field_name) in MEMBER_SOURCES.items():
        assert slice_name in bundle_fields, (
            f"MEMBER_SOURCES[{member!r}] references unknown ApplicationServices slice {slice_name!r}"
        )
        slice_cls = slice_classes[slice_name]
        real_fields = {f.name for f in dataclasses.fields(slice_cls)}
        assert field_name in real_fields, (
            f"MEMBER_SOURCES[{member!r}] references unknown field {field_name!r} "
            f"on real slice class {slice_cls.__name__} (fields: {sorted(real_fields)})"
        )
        sentinel = object()
        expected[member] = sentinel
        slice_values.setdefault(slice_name, {})[field_name] = sentinel

    # Instantiate each referenced real slice class (filling any other required
    # fields with None) and verify controller_host_for_app extracts every member.
    real_slices: dict[str, object] = {}
    for slice_name, values in slice_values.items():
        slice_cls = slice_classes[slice_name]
        kwargs = {
            f.name: values.get(f.name, None)
            for f in dataclasses.fields(slice_cls)
            if f.init
        }
        real_slices[slice_name] = slice_cls(**kwargs)

    services = SimpleNamespace(**real_slices)
    app = SimpleNamespace(services=services)
    host = controller_host_for_app(app)
    assert isinstance(host, ConsoleControllerHost)
    assert host.has_host is True
    assert host.raw_cli_runtime is None
    for member, sentinel in expected.items():
        assert getattr(host, member) is sentinel, (
            f"host.{member} did not come from real slice {MEMBER_SOURCES[member]}"
        )


# --- TASK-36947.4.4: Interrupt rounds, fleet wake, and UI readers use host ---


def test_interrupt_host_and_fleet_wake_hold_and_receive_no_app() -> None:
    """InterruptRoundHost and ConsoleFleetWake hold no app and receive none (TASK-36947.4.4 AC #1)."""

    import inspect

    from tldw_chatbook.Chat.console_fleet_wake import ConsoleFleetWakeCoordinator
    from tldw_chatbook.Chat.console_interrupt_rounds import InterruptRoundHost

    interrupt_params = inspect.signature(InterruptRoundHost.__init__).parameters
    assert "app" not in interrupt_params
    assert "read_controller_app" not in interrupt_params

    for method_name in ("__init__", "wire"):
        params = inspect.signature(
            getattr(ConsoleFleetWakeCoordinator, method_name)
        ).parameters
        assert "app" not in params, (
            f"ConsoleFleetWakeCoordinator.{method_name} must not accept an app parameter"
        )

    for rel in (
        "tldw_chatbook/Chat/console_interrupt_rounds.py",
        "tldw_chatbook/Chat/console_hook_review_host.py",
        "tldw_chatbook/Chat/console_audio_notifications.py",
        "tldw_chatbook/Chat/console_fleet_wake.py",
    ):
        source = (_REPO_ROOT / rel).read_text(encoding="utf-8")
        assert re.search(r"\bread_controller_app\b", source) is None, (
            f"{rel} still references read_controller_app (use read_controller_host)"
        )
        tree = ast.parse(source, rel)
        offenders: list[str] = []
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "_app"
                and isinstance(node.value, ast.Name)
                and node.value.id == "self"
            ):
                offenders.append(f"{rel}:{node.lineno} (self._app)")
        for line in _controller_app_lines(source):
            offenders.append(f"{rel}:{line} (controller.app)")
        assert not offenders, (
            f"{rel} must hold no app and read no controller.app: "
            + ", ".join(offenders)
        )


def _ui_controller_app_offenders(source: str, *, allow_wiring_write: bool = False) -> list[int]:
    """Lines in UI/Widgets touching controller.app via #3476's full AST scan."""
    lines: list[int] = []
    source_lines = source.splitlines()
    for node in controller_app_sites(source):
        if (
            allow_wiring_write
            and isinstance(node, ast.Attribute)
            and isinstance(node.ctx, ast.Store)
            and source_lines[node.lineno - 1].strip() == "controller.app = app"
        ):
            continue
        lines.append(node.lineno)
    return sorted(set(lines))


def test_no_ui_or_widgets_module_reads_the_console_controllers_app() -> None:
    """No module under UI/ or Widgets/ reads a Console controller's ``app`` (TASK-36947.4.4 AC #2)."""

    offenders: list[str] = []
    wiring_writes = 0
    for root_name in ("UI", "Widgets"):
        root = _REPO_ROOT / "tldw_chatbook" / root_name
        for path in sorted(root.rglob("*.py")):
            rel = path.relative_to(_REPO_ROOT).as_posix()
            if rel in _NOT_THE_CONSOLE_CONTROLLER_PROD:
                continue
            text = path.read_text(encoding="utf-8")
            if _MENTIONS_APP.search(text):
                is_wiring = rel == "tldw_chatbook/UI/Console_Modules/wiring.py"
                if is_wiring:
                    wiring_writes += sum(
                        1
                        for n in controller_app_sites(text)
                        if isinstance(n, ast.Attribute)
                        and isinstance(n.ctx, ast.Store)
                        and text.splitlines()[n.lineno - 1].strip()
                        == "controller.app = app"
                    )
                offenders += [
                    f"{rel}:{line}"
                    for line in _ui_controller_app_offenders(
                        text, allow_wiring_write=is_wiring
                    )
                ]
    assert not offenders, (
        f"{offenders} touch a Console controller's ``app`` under UI/ or Widgets/; "
        "read from controller.host or the runtime instead (TASK-36947.4.4)"
    )
    assert wiring_writes == 1, f"expected single deferred wiring.py write, saw {wiring_writes}"


@pytest.mark.parametrize(
    "source",
    [
        "x = controller.app",
        "x = getattr(controller, 'app', None)",
        "x = hasattr(controller, 'app')",
        "x = inspect.getattr_static(controller, 'app', None)",
        "x = vars(controller).get('app')",
        "x = coordinator.controller.app",
        "x = self._chat_controller_accessor().app",
        "ctrl = ConsoleChatController(store=s)\nx = ctrl.app",
    ],
    ids=[
        "attr",
        "getattr",
        "hasattr",
        "getattr-static",
        "vars-get",
        "nested-controller",
        "accessor-call",
        "local-alias",
    ],
)
def test_ui_controller_app_scan_negative_controls(source: str) -> None:
    """Negative control (TASK-36947.4.4 AC #2): each controller.app shape is flagged."""

    assert len(_ui_controller_app_offenders(source)) == 1


# --- TASK-36947.4.5: Idle collaborators reachable from controller hold no app ---


_NOT_WALKED_ROOT_MODULES: frozenset[str] = frozenset(
    {
        "asyncio",
        "threading",
        "concurrent",
        "logging",
        "loguru",
        "sqlite3",
        "weakref",
        "_weakrefset",
        "textual",
        "rich",
        "pathlib",
        "re",
    }
)


def _is_bare_cell_getter(fn: object, target: object) -> bool:
    """Whether ``fn`` is a bare closure getter (e.g. ``lambda: app``) returning ``target``."""
    import dis
    import types

    if not isinstance(fn, types.FunctionType) or not fn.__closure__:
        return False
    ops = [
        instr
        for instr in dis.get_instructions(fn.__code__)
        if instr.opname not in {"RESUME", "COPY_FREE_VARS", "CACHE"}
    ]
    if len(ops) != 2 or ops[0].opname != "LOAD_DEREF" or ops[1].opname != "RETURN_VALUE":
        return False
    freevars = fn.__code__.co_freevars
    if ops[0].argval not in freevars:
        return False
    idx = freevars.index(ops[0].argval)
    try:
        return fn.__closure__[idx].cell_contents is target
    except ValueError:
        return False


def _bounded_walk_app_holders(
    root: object,
    target: object,
    *,
    stop_at: tuple[object, ...] = (),
    max_depth: int = 10,
) -> list[str]:
    """Return ``module.QualName: path`` entries for objects holding ``target`` within ``max_depth``.

    Inspects instance ``__dict__``, ``__slots__`` across the MRO, containers
    (``dict`` keys & values, ``types.MappingProxyType`` keys & values, ``list``,
    ``tuple``, ``set``, ``frozenset``, ``collections.deque``), ``types.MethodType``
    (``__self__``), ``functools.partial`` (``func``, ``args``, ``keywords`` — except
    capability partials stored directly on ``ConsoleControllerHost``), and
    ``types.FunctionType`` closures (flagging bare ``lambda: app`` getters and
    walking non-target closure cells so holders hidden inside closures are caught).
    """
    import functools
    import types
    from collections import deque

    from tldw_chatbook.Chat.console_controller_host import ConsoleControllerHost

    def _owner_label(value: object) -> str:
        cls = type(value)
        return f"{cls.__module__}.{cls.__qualname__}"

    hits: list[str] = []
    seen = {id(obj) for obj in stop_at}
    seen.add(id(target))
    keepalive: list[object] = [root]
    queue: deque[tuple[object, str, int, str]] = deque(
        [(root, "controller", 0, _owner_label(root))]
    )
    while queue:
        obj, path, depth, owner_name = queue.popleft()
        if depth > max_depth or id(obj) in seen:
            continue
        if isinstance(
            obj, (str, bytes, int, float, bool, type(None), type, types.ModuleType)
        ):
            continue
        if obj is not root:
            root_mod = (type(obj).__module__ or "").split(".", 1)[0]
            if root_mod in _NOT_WALKED_ROOT_MODULES:
                continue
        seen.add(id(obj))
        keepalive.append(obj)
        if isinstance(obj, types.FunctionType) and _is_bare_cell_getter(obj, target):
            hits.append(f"{owner_name}: {path} (bare app getter)")
        children: list[tuple[str, object, str, str]] = []
        is_transparent = isinstance(
            obj,
            (
                dict,
                types.MappingProxyType,
                list,
                tuple,
                set,
                frozenset,
                deque,
                functools.partial,
                types.MethodType,
                types.FunctionType,
            ),
        )
        child_owner = owner_name if is_transparent else _owner_label(obj)
        is_host = isinstance(obj, ConsoleControllerHost)
        if hasattr(obj, "__dict__") and not isinstance(
            obj, (types.FunctionType, types.MethodType)
        ):
            try:
                for key, value in vars(obj).items():
                    children.append((f"{path}.{key}", value, child_owner, "attr"))
            except TypeError:
                pass
        for cls in type(obj).__mro__:
            slots = cls.__dict__.get("__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for slot in slots:
                if slot in ("__dict__", "__weakref__"):
                    continue
                try:
                    value = object.__getattribute__(obj, slot)
                except AttributeError:
                    continue
                if is_host and isinstance(value, functools.partial):
                    continue
                children.append((f"{path}.{slot}", value, child_owner, "attr"))
        if isinstance(obj, (dict, types.MappingProxyType)):
            for key, value in list(obj.items()):
                children.append((f"{path}.key({key!r})", key, child_owner, "attr"))
                children.append((f"{path}[{key!r}]", value, child_owner, "attr"))
        elif isinstance(obj, (list, tuple, set, frozenset, deque)):
            for idx, value in enumerate(obj):
                children.append((f"{path}[{idx}]", value, child_owner, "attr"))
        elif isinstance(obj, functools.partial):
            children.append((f"{path}.func", obj.func, child_owner, "attr"))
            for idx, value in enumerate(obj.args):
                children.append((f"{path}.args[{idx}]", value, child_owner, "attr"))
            for key, value in (obj.keywords or {}).items():
                children.append((f"{path}.keywords[{key!r}]", value, child_owner, "attr"))
        elif isinstance(obj, types.MethodType):
            children.append((f"{path}.__self__", obj.__self__, child_owner, "binding"))
        elif isinstance(obj, types.FunctionType) and obj.__closure__:
            for idx, cell in enumerate(obj.__closure__):
                try:
                    cell_val = cell.cell_contents
                except ValueError:
                    continue
                children.append(
                    (f"{path}.__closure__[{idx}]", cell_val, child_owner, "binding")
                )
        for child_path, child, holder_name, edge_kind in children:
            if child is target:
                if edge_kind == "attr":
                    hits.append(f"{holder_name}: {child_path}")
            elif id(child) not in seen:
                keepalive.append(child)
                queue.append((child, child_path, depth + 1, holder_name))
    return sorted(set(hits))


#: Pre-existing ``ConsoleRuntime`` ``functools.partial(_*_for_app, self._app)``
#: callbacks whose ``.func`` identity is inspected by production spend projection
#: (``console_spend_projection.py:1026``) and prompt-transform contracts. Exact
#: set pinned here so any new app-carrying ``partial`` fails loudly.
_PINNED_RUNTIME_APP_PARTIALS: frozenset[str] = frozenset(
    {
        "tldw_chatbook.Chat.console_agent_bridge.ConsoleAgentBridge: controller._agent_bridge._native_tools_enabled.args[0]",
        "tldw_chatbook.Chat.console_chat_controller.ConsoleChatController: controller._chat_dictionary_applier.args[0]",
        "tldw_chatbook.Chat.console_chat_controller.ConsoleChatController: controller._default_session_settings.args[0]",
        "tldw_chatbook.Chat.console_chat_controller.ConsoleChatController: controller._global_user_display_name.args[0]",
        "tldw_chatbook.Chat.console_chat_controller.ConsoleChatController: controller._provider_config.args[0]",
        "tldw_chatbook.Chat.console_chat_controller.ConsoleChatController: controller._world_info_applier.args[0]",
        "tldw_chatbook.Chat.console_provider_gateway.ConsoleProviderGateway: controller.provider_gateway._config_provider.args[0]",
    }
)


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_idle_runtime_built_controller_reaches_no_object_holding_the_app(
    tmp_path: Path,
) -> None:
    """Bounded object walk from an idle runtime-built controller finds no app holder (TASK-36947.4.5 AC #1)."""
    import dataclasses
    import functools
    import types
    from collections import deque
    from types import SimpleNamespace

    from Tests.UI.app_factory import _build_test_app, swap_app_aliases
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    app = _build_test_app()
    chacha = CharactersRAGDB(str(tmp_path / "chacha.sqlite"), client_id="walk-guard")
    runtime = app.console_runtime
    try:
        swap_app_aliases(app, chachanotes_db=chacha)
        store = runtime.ensure_chat_store()
        gateway = runtime.ensure_provider_gateway()
        bridge = runtime.ensure_agent_bridge(
            store_factory=lambda: store,
            provider_gateway_factory=lambda: gateway,
        )
        assert bridge is not None
        controller = runtime.ensure_chat_controller(
            store=store,
            provider_gateway=gateway,
            agent_bridge=bridge,
        )
        runtime.ensure_archive_recovery()
        holders = set(
            _bounded_walk_app_holders(
                controller, app, stop_at=(runtime,), max_depth=10
            )
        )
        unexpected = sorted(holders - _PINNED_RUNTIME_APP_PARTIALS)
        assert not unexpected, (
            "Idle objects reachable from a runtime-built ConsoleChatController "
            "must not hold the app outside ConsoleRuntime (TASK-36947.4.5):\n  "
            + "\n  ".join(unexpected)
        )
        assert holders == _PINNED_RUNTIME_APP_PARTIALS, (
            "Pinned runtime partials shrunk — lower _PINNED_RUNTIME_APP_PARTIALS: "
            f"{sorted(_PINNED_RUNTIME_APP_PARTIALS - holders)}"
        )

        # ADR-250 rule 5 anchors the skills stack on the app; pin its one
        # pre-existing partial so any other leak from library/host products fails.
        _allowed_product_partials = frozenset(
            {
                "tldw_chatbook.Skills_Interop.local_skills_service.LocalSkillsService: ._builtin_disabled_loader.args[0]",
            }
        )

        def _unexpected_product_hits(hits: list[str]) -> list[str]:
            out: list[str] = []
            for hit in hits:
                owner, _, path = hit.partition(": ")
                if any(
                    hit.startswith(f"{allowed.partition(': ')[0]}: ")
                    and path.endswith(allowed.partition(": ")[2])
                    for allowed in _allowed_product_partials
                ):
                    continue
                out.append(hit)
            return out

        # Exercise library provider factory products (direct=True/False) and zero-arg host readers.
        for direct in (False, True):
            turn_ctx = SimpleNamespace(
                library_authority=SimpleNamespace(direct_library_tools=direct)
            )
            product = controller._library_provider_factory(turn_ctx)
            assert product is not None
            product_hits = _unexpected_product_hits(
                _bounded_walk_app_holders(
                    product, app, stop_at=(runtime,), max_depth=8
                )
            )
            assert not product_hits, (
                f"_library_provider_factory(direct={direct}) product holds app: {product_hits}"
            )

        from textual.app import ScreenStackError

        for field_info in dataclasses.fields(type(controller.host)):
            if not field_info.name.startswith("read_"):
                continue
            reader = getattr(controller.host, field_info.name)
            if not callable(reader):
                continue
            try:
                value = reader()
            except (TypeError, ScreenStackError):
                continue
            if value is None or value is runtime:
                continue
            reader_hits = _unexpected_product_hits(
                _bounded_walk_app_holders(
                    value, app, stop_at=(runtime,), max_depth=6
                )
            )
            assert not reader_hits, (
                f"controller.host.{field_info.name}() returned object holding app: {reader_hits}"
            )

        # Negative controls: partial/deque, bound method __self__, bare lambda getter,
        # closure capturing an app holder, and MappingProxyType key are all caught.
        class _UnexpectedPartialHolder:
            def __init__(self, target: object) -> None:
                self.items = deque([functools.partial(lambda a: a, target)])

        assert any(
            "_UnexpectedPartialHolder" in hit
            for hit in _bounded_walk_app_holders(
                _UnexpectedPartialHolder(app), app, max_depth=5
            )
        )

        class _UnexpectedMethodHolder:
            def __init__(self, target: object) -> None:
                self._app = target

            def probe(self) -> None:
                pass

        method_box = SimpleNamespace(cb=_UnexpectedMethodHolder(app).probe)
        assert any(
            "_UnexpectedMethodHolder" in hit
            for hit in _bounded_walk_app_holders(method_box, app, max_depth=5)
        )

        getter_box = SimpleNamespace(get_app=lambda: app)
        assert any(
            "bare app getter" in hit
            for hit in _bounded_walk_app_holders(getter_box, app, max_depth=5)
        )

        hidden_holder = _UnexpectedMethodHolder(app)
        closure_box = SimpleNamespace(read=lambda: hidden_holder._app)
        assert any(
            "_UnexpectedMethodHolder" in hit
            for hit in _bounded_walk_app_holders(closure_box, app, max_depth=5)
        )

        proxy_box = SimpleNamespace(mapping=types.MappingProxyType({app: "v"}))
        assert any(
            "SimpleNamespace" in hit
            for hit in _bounded_walk_app_holders(proxy_box, app, max_depth=5)
        )
    finally:
        await runtime.dispose()
        chacha.close()


# --- TASK-36947.4.6: Held ordinary turn reaches only named custody holders ---

#: Exact fully-qualified class names of custody objects allowed to hold the app
#: while an ordinary turn is held (ADR-250 section 7 amendment, 2026-11-30 ruling).
_HELD_ORDINARY_TURN_CUSTODY_HOLDERS: frozenset[str] = frozenset(
    {
        "tldw_chatbook.Agents.ordinary_tree.OrdinaryTurn",
        "tldw_chatbook.Agents.native_source_storage._AgentSources",
        "tldw_chatbook.Agents.legacy_hook_ownership._NativeLegacyHookSource",
    }
)


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_held_ordinary_turn_reaches_only_named_custody_app_holders(
    tmp_path: Path,
) -> None:
    """With an ordinary turn held, only the named custody classes hold the app (TASK-36947.4.6 AC #2)."""
    import asyncio
    import threading

    from Tests.Chat.test_console_skill_substitution import _RecordingGateway
    from Tests.UI.app_factory import _build_test_app, attach_chachanotes_db
    from tldw_chatbook import config as config_module

    entered = threading.Event()
    release = threading.Event()

    class _HoldingGateway(_RecordingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            self.payloads.append(messages)
            entered.set()
            await asyncio.to_thread(release.wait, 30)
            yield "held reply"

    app = _build_test_app(user_data_dir=config_module.get_user_data_dir())
    attach_chachanotes_db(app, db_path=config_module.get_chachanotes_db_path())
    try:
        trust = await app.ensure_local_skill_trust_service()
        assert app.local_skills_service.trust_service is trust
        _ = app.skills_scope_service
        runtime = app.console_runtime
        store = runtime.ensure_chat_store()
        session = store.ensure_session()
        gateway = _HoldingGateway()
        bridge = runtime.ensure_agent_bridge(
            store_factory=lambda: store,
            provider_gateway_factory=lambda: gateway,
        )
        assert bridge is not None
        controller = runtime.ensure_chat_controller(
            store=store,
            provider_gateway=gateway,
            provider="openai",
            model="gpt-4o-mini",
            agent_bridge=bridge,
            agent_runtime_enabled=True,
        )
        runtime.ensure_archive_recovery()
        assert "app" not in dir(controller)
        task = asyncio.create_task(
            controller.submit_draft("hold ordinary turn", session_id=session.id)
        )
        try:
            async with asyncio.timeout(30):
                while not (entered.is_set() or task.done()):
                    await asyncio.sleep(0.01)
            assert entered.is_set(), (
                f"ordinary turn did not reach held provider stream: {task.result() if task.done() else 'pending'}"
            )
            holders = sorted(
                set(
                    _bounded_walk_app_holders(
                        controller, app, stop_at=(runtime,), max_depth=10
                    )
                )
                - _PINNED_RUNTIME_APP_PARTIALS
            )
            holder_classes = {entry.split(": ", 1)[0] for entry in holders}
            assert holder_classes == _HELD_ORDINARY_TURN_CUSTODY_HOLDERS, (
                "Held ordinary turn app holders must match the exact named custody list "
                f"(expected {sorted(_HELD_ORDINARY_TURN_CUSTODY_HOLDERS)}, "
                f"got {sorted(holder_classes)}):\n  " + "\n  ".join(holders)
            )
        finally:
            release.set()
            await asyncio.wait_for(task, timeout=30)
        after = sorted(
            set(
                _bounded_walk_app_holders(
                    controller, app, stop_at=(runtime,), max_depth=10
                )
            )
            - _PINNED_RUNTIME_APP_PARTIALS
        )
        assert not after, (
            "Settled ordinary turn must release all custody app holders:\n  "
            + "\n  ".join(after)
        )
        # Negative control: an unlisted object holding the app (even inside a
        # tuple) is attributed to its owning module.QualName and rejected.
        class _UnexpectedHolder:
            def __init__(self, hidden: object) -> None:
                self.bag = (hidden,)

        controller._unexpected_probe_holder = _UnexpectedHolder(app)
        try:
            extra = {
                entry.split(": ", 1)[0]
                for entry in (
                    set(
                        _bounded_walk_app_holders(
                            controller, app, stop_at=(runtime,), max_depth=10
                        )
                    )
                    - _PINNED_RUNTIME_APP_PARTIALS
                )
            }
            assert extra == {
                f"{_UnexpectedHolder.__module__}.{_UnexpectedHolder.__qualname__}"
            }, extra
            assert not (extra <= _HELD_ORDINARY_TURN_CUSTODY_HOLDERS), extra
        finally:
            del controller._unexpected_probe_holder
    finally:
        if getattr(app, "chachanotes_db", None) is not None:
            app.chachanotes_db.close()
