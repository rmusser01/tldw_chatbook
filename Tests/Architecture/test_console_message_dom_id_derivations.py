"""Every Console widget id or selector built from a message id uses one mapping.

TASK-33620.1.18.1.5. The transcript built widget ids straight from message
ids (``f"console-message-{message.id}"``). A Console message id that is not a
Textual identifier therefore raised BadIdentifier and crashed the app: the
durable hook row's old live ``hook:<preparation id>``, and on reopen any
thinking reply whose stored id (caller-supplied, e.g. by inbound Sync) is not
an identifier, because restore keeps that id as the Console id. The fix
routes every such id and ``#...`` selector through ``message_dom_token``, and
every read of a message id back out of a widget id through
``message_id_from_dom_token``, both in
``tldw_chatbook/Chat/console_chat_models.py``. This guard keeps it that way: it
parses the Console source with ``ast`` and fails on a new direct derivation.

**Where it runs.** Every PR that touches ``tldw_chatbook/Chat/``, ``UI/`` or
``Widgets/`` selects it through ``scripts/ci/tier_policy.py``'s
``SUBSYSTEM_TESTS`` (light tier); full-tier PRs run it in
``pr-fast-lane-arch`` (``derived-artifacts.yml``). One parse and one walk per
file. ``test_every_scanned_tree_selects_this_guard_on_light_tier_prs`` pins
that every scanned tree sits under a ``SUBSYSTEM_TESTS`` key listing it.

**Forward derivations.** A built string is an f-string, ``+``, ``%`` or
``.format`` (positional or named fields) over a literal, or
``sep.join([...])``. A leading name, ``self.X`` or ``Cls.X`` bound to a string
constant in the module, class or function counts as literal text
(``HEADER + message.id``); a name bound more than once counts as keyed if any
binding is. The string is a widget id or selector when it:

* holds ``#`` (a selector, typed or descendant forms included:
  ``ConsoleTranscript #console-message-{id}``); its text after the last ``#``
  decides whether it is message-keyed;
* leads with a message-keyed family (``_KEYED_FAMILIES``) and is not in an
  excluded context; or
* is an ``id=`` or ``**{"id": ...}`` value, a query argument, or is assigned
  to ``.id`` (unless the receiver is named like a record), or to a name ending
  in ``selector``, ``dom_id``, ``widget_id``, ``button_id`` or ``id_suffix``
  (or returned from a function so named).

Not widget ids, so never checked: ``classes=``, ``group=``, ``name=`` and
``tooltip=`` values; ``id=`` on data constructors (``_DATA_CONSTRUCTORS``);
the direct arguments of class-name methods, log, ``notify`` and ``print``
calls and of a raised exception's constructor; names like
``cls``/``classes``/``*_class``; dict keys; and an ``id=`` or ``.id`` value
whose literal text holds a character no widget id can (``:``, a space, ...).
These exclusions also apply through ``[...]``, ``(...)``, ``a if c else b``
and ``" ".join([...])``. Selectors (query arguments, ``*selector`` targets and
strings holding ``#``) never take the character exemption.

In a checked string, every interpolation that names a message id
(``message.id``, ``*message_id``, ``activity.id``, ...) must be a
``message_dom_token(...)`` call. Under a message-keyed family every
interpolation must be, except ``_KEYED_ALLOWED`` pieces, ``ALL_CAPS``
constants, positions (``index``, ``i``, ``*_index``, ...) and fresh
``uuid4()`` values. A comparison is checked like any other use: comparing a
widget id with an unmapped message id never matches an escaped one.

**Reverse reads.** A message id read back out of a widget id must be the
argument of ``message_id_from_dom_token``. Flagged when not: ``removeprefix``
of a message-keyed prefix (a literal, or a module/class/function constant,
or a loop variable over a table of them); ``split``/``rsplit``/
``partition``/``rpartition`` by one, keeping anything but the first part;
``replace`` of one with ``""``; a slice ``x[len(prefix):]``; a split or
``x[n:]`` slice of a value tested with ``startswith(<keyed prefix>)`` (or a
tuple of them); ``lstrip`` by one; an ``re`` call -- direct, or a method of a
pattern compiled from a keyed literal -- that captures a group (named groups
included) from a keyed pattern; and ``re.sub`` of a keyed pattern with ``""``.
Receivers named like a class string (``cls``) are CSS-class parsing, not ids.

**Known limits.**

* A widget id under a prefix outside ``_KEYED_FAMILIES`` is caught only when
  its interpolation is *named* like a message id: a new message-keyed widget
  family must add its prefix here.
* Only built strings are checked: a message id passed bare
  (``Static(id=message.id)``, ``widget.id = message_id``) or wrapped in a data
  constructor or ``dict(...)`` is not.
* Prefix constants resolve within the file only (an imported prefix is
  opaque); a name's constant value is its keyed binding if any, else its last.
* A reverse read whose prefix is out of reach -- a bare ``x[23:]`` with no
  ``startswith`` test, a slice by a variable holding ``len(prefix)``, or a
  prefix passed in as a parameter or held on another object -- is not seen.
"""

from __future__ import annotations

import ast
import re
import importlib.util
import string
from dataclasses import dataclass, field
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_PACKAGE = _REPO / "tldw_chatbook"
_SCANNED = (
    _PACKAGE / "Widgets" / "Console",
    _PACKAGE / "UI" / "Console_Modules",
    _PACKAGE / "UI" / "Screens" / "chat_screen.py",
    _PACKAGE / "Chat",
)
_FORWARD = "message_dom_token"
_INVERSE = "message_id_from_dom_token"

#: Widget-id families whose token is a message id, as ``prefix: exact``. An
#: exact family is keyed only when the message token follows the prefix
#: directly (``console-library-activity-{id}``), so a longer literal such as
#: ``console-library-activity-action-`` (the right rail's row index) is another
#: family. A non-exact family also covers longer literals
#: (``console-message-action-copy-{id}``, ``console-message-header-{id}``).
_KEYED_FAMILIES: dict[str, bool] = {
    "console-message-": False,
    "console-tool-diff-": True,
    "console-tool-preview-": True,
    "console-tool-approval-": True,
    "console-tool-detail-": True,
    "console-thinking-detail-": True,
    "console-activity-label-": True,
    "console-activity-status-": True,
    "console-activity-header-": True,
    "console-activity-actions-": True,
    "console-activity-detail-": True,
    "console-activity-disclosure-": True,
    "console-assistant-": True,  # console-assistant-{slot}-{id}
    "console-assistant-turn-": True,
    "console-turn-file-card-": True,
    "console-library-outcome-": True,
    "console-original-attempt-": True,
    "console-annotations-": True,
    "console-citation-sources-": True,
    "console-library-activity-": True,
    "console-image-": True,
    "console-canvas-card-": True,
    "canvas-open-revision-": True,
    "canvas-follow-latest-": True,
    "console-cleanup-release-": True,
    # The token is the session id: a reopened chat's conversation id.
    "console-session-tab-": True,
    "console-close-session-tab-": True,
    "console-video-card-": True,
    "console-video-card-status-": True,
    "console-video-card-details-": True,
    "console-generation-card-": True,
    "console-generation-card-image-": True,
    "console-generation-card-details-": True,
    "console-transcript-row-": False,
}
#: Families that share a keyed prefix but carry no message id, with why.
_EXEMPT_FAMILIES = {
    "console-message-more-": "More-menu entries, keyed by action id",
}
#: The non-message pieces a message-keyed id also carries, with why.
_KEYED_ALLOWED = {
    "action.action_id": "the action half of console-message-action-<action>-<id>",
    "action_id": "the same, as a local",
    "card_index": "canvas card position within one message",
    "slot": "assistant-turn stack slot name (activities/adjuncts)",
    "kind": "transcript row kind in console-transcript-row-<kind>-<id>",
    "self._id_suffix": "canvas card suffix, itself built with message_dom_token",
}
_POSITION_NAME = re.compile(r"(?:^|[._])(?:i|n|idx|index|position|ordinal|\w+_index)$")
_CONSTANT_NAME = re.compile(r"(?:^|\.)[A-Z][A-Z0-9_]*$")
_QUERY_METHODS = {
    "query",
    "query_one",
    "query_exactly_one",
    "query_children",
    "query_one_optional",
    "get_widget_by_id",
    "get_child_by_id",
}
_DATA_CONSTRUCTORS = {"ConsoleChatMessage", "replace", "dict", "DurableMessageSnapshot"}
_EXCLUDED_KEYWORDS = {"classes", "group", "name", "tooltip"}
_EXCLUDED_METHODS = {
    "add_class",
    "remove_class",
    "set_class",
    "toggle_class",
    "has_class",
    "log",
    "notify",
    "trace",
    "debug",
    "info",
    "success",
    "warning",
    "warn",
    "error",
    "exception",
    "critical",
}
_EXCLUDED_FUNCTIONS = {"print", "log", "notify"}
_CLASS_NAME = re.compile(r"(?:^|_)(?:cls|class|classes|class_name|css)$")
_TRANSPARENT = (ast.List, ast.Tuple, ast.Set, ast.IfExp, ast.Starred, ast.FormattedValue)
_SPLITTERS = {"split", "rsplit", "partition", "rpartition"}
_RE_CALLS = {"match", "fullmatch", "search", "sub", "subn", "findall", "finditer"}
_DOM_NAME = re.compile(r"(?:selector|dom_id|widget_id|button_id|id_suffix)$")
_ID_CHARS = re.compile(r"[A-Za-z0-9_-]*")
_CAPTURE = re.compile(r"(?<!\\)\((?!\?)|\(\?P<")
#: ``.id =`` on a receiver named like this is a data record, not a widget.
_RECORD_NAME = re.compile(
    r"(?:^|_)(?:record|row|snapshot|msg|message|entry|item|payload|data|model|copy|clone|state)s?$"
)
#: A message id by its name: ``*message_id``, ``msg_id``, ``activity_id`` or
#: ``.id`` on something named like a message.
_MESSAGE_ID_EXPR = re.compile(
    r"(?:^|[._])(?:\w*message_id|msg_id|activity_id)$"
    r"|(?:^|\.)_?(?:\w*message|msg|activity|assistant)\.id$"
)
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


@dataclass(frozen=True)
class Derivation:
    path: str
    line: int
    source: str
    why: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.why}: {self.source}"


def _keyed(text: str | None) -> bool:
    """Whether a literal lead (or prefix) belongs to a message-keyed family."""
    text = (text or "").removeprefix("#")
    if any(text.startswith(exempt) for exempt in _EXEMPT_FAMILIES):
        return False
    return any(
        text == family if exact else text.startswith(family)
        for family, exact in _KEYED_FAMILIES.items()
    )


def _keyed_pattern(text: str | None) -> bool:
    """Whether a regex pattern starts inside a message-keyed family."""
    text = (text or "").removeprefix("^").removeprefix("#")
    if any(text.startswith(exempt) for exempt in _EXEMPT_FAMILIES):
        return False
    return any(text.startswith(family) for family in _KEYED_FAMILIES)


def _keyed_capture(pattern: ast.AST | None) -> bool:
    """A regex literal that starts in a message-keyed family and captures."""
    text = _str_const(pattern)
    return _keyed_pattern(text) and bool(_CAPTURE.search(text or ""))


def _is_call_to(node: ast.AST | None, name: str) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    return (isinstance(func, ast.Name) and func.id == name) or (
        isinstance(func, ast.Attribute) and func.attr == name
    )


def _callee(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    return func.attr if isinstance(func, ast.Attribute) else ""


def _str_const(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


@dataclass
class _Scope:
    """String constants and keyed-table names bound in one module/class/function."""

    consts: dict[str, str] = field(default_factory=dict)
    keyed: set[str] = field(default_factory=set)
    patterns: set[str] = field(default_factory=set)


@dataclass
class _File:
    path: str
    parents: dict[ast.AST, ast.AST]
    module: _Scope
    classes: dict[ast.AST, _Scope]
    functions: dict[ast.AST, _Scope]
    builders: list[ast.AST]
    calls: list[ast.Call]
    slices: list[ast.Subscript]
    mapped: int
    class_names: dict[str, _Scope] = field(default_factory=dict)


_TABLES = (ast.Constant, ast.Tuple, ast.List, ast.Set, ast.Dict)


def _holds_keyed(node: ast.AST | None) -> bool:
    """Whether a literal or literal table holds a message-keyed prefix."""
    if not isinstance(node, _TABLES):
        return False
    return any(_keyed(_str_const(sub)) for sub in ast.walk(node))


def _enclosing(node: ast.AST, parents: dict[ast.AST, ast.AST], kinds) -> ast.AST | None:
    current = parents.get(node)
    while current is not None and not isinstance(current, kinds):
        current = parents.get(current)
    return current


def _index(tree: ast.AST, path: str) -> _File:
    """One walk: parents, scopes, and the nodes the rules look at."""
    parents: dict[ast.AST, ast.AST] = {}
    module, classes, functions = _Scope(), {}, {}
    builders: list[ast.AST] = []
    calls: list[ast.Call] = []
    slices: list[ast.Subscript] = []
    binds: list[ast.AST] = []
    mapped = 0
    stack = [tree]
    while stack:
        node = stack.pop()
        for child in ast.iter_child_nodes(node):
            parents[child] = node
            stack.append(child)
        if isinstance(node, ast.ClassDef):
            classes[node] = _Scope()
        elif isinstance(node, _FUNCTIONS):
            functions[node] = _Scope()
        elif isinstance(node, (ast.JoinedStr, ast.BinOp)):
            builders.append(node)
        elif isinstance(node, ast.Call):
            calls.append(node)
            if _is_call_to(node, _FORWARD) or _is_call_to(node, _INVERSE):
                mapped += 1
            if isinstance(node.func, ast.Attribute) and node.func.attr in {"format", "join"}:
                builders.append(node)
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
            slices.append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.For, ast.AsyncFor, ast.comprehension)):
            binds.append(node)
    # Assignments first, in source order, so a loop over a table name sees the
    # table as keyed and a rebound name keeps its keyed (else last) value.
    binds.sort(
        key=lambda bind: (
            not isinstance(bind, (ast.Assign, ast.AnnAssign)),
            getattr(bind, "lineno", 0),
        )
    )
    for node in binds:
        owner = _enclosing(node, parents, (*_FUNCTIONS, ast.ClassDef))
        if owner in functions:
            scope = functions[owner]
        elif owner in classes:
            scope = classes[owner]
        else:
            scope = module
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            if node.value is None:
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            text = _str_const(node.value)
            compiled = (
                _is_call_to(node.value, "compile")
                and isinstance(node.value.func, ast.Attribute)
                and isinstance(node.value.func.value, ast.Name)
                and node.value.func.value.id == "re"
                and _keyed_capture(node.value.args[0] if node.value.args else None)
            )
            for target in targets:
                if not isinstance(target, ast.Name):
                    continue
                held = scope.consts.get(target.id)
                if text is not None and not (_keyed(held) and not _keyed(text)):
                    scope.consts[target.id] = text
                if _holds_keyed(node.value):
                    scope.keyed.add(target.id)
                if compiled:
                    scope.patterns.add(target.id)
        else:
            source = node.iter
            if _holds_keyed(source) or (
                isinstance(source, ast.Name) and source.id in scope.keyed
            ):
                scope.keyed.update(
                    n.id for n in ast.walk(node.target) if isinstance(n, ast.Name)
                )
    class_names = {cls.name: scope for cls, scope in classes.items()}
    return _File(
        path, parents, module, classes, functions, builders, calls, slices, mapped, class_names
    )


def _scopes(node: ast.AST, index: _File) -> list[_Scope]:
    """The function, class and module scopes visible from ``node``, innermost first."""
    found = []
    current = index.parents.get(node)
    while current is not None:
        if current in index.functions:
            found.append(index.functions[current])
        elif current in index.classes:
            found.append(index.classes[current])
        current = index.parents.get(current)
    return [*found, index.module]


def _resolve(
    expr: ast.AST, scopes: list[_Scope], classes: dict[str, _Scope] | None = None
) -> str | None:
    """A string constant a name, ``self.X`` or ``Cls.X`` is bound to, if any."""
    text = _str_const(expr)
    if text is not None:
        return text
    if isinstance(expr, ast.Name):
        name = expr.id
    elif isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
        name = expr.attr
        owner = (classes or {}).get(expr.value.id)
        if owner is not None and name in owner.consts:
            return owner.consts[name]
    else:
        return None
    for scope in scopes:
        if name in scope.consts:
            return scope.consts[name]
    return None


def _is_keyed_ref(
    expr: ast.AST | None, scopes: list[_Scope], classes: dict[str, _Scope] | None = None
) -> bool:
    if expr is None:
        return False
    if isinstance(expr, ast.Tuple):  # startswith(("console-message-", ...))
        return any(_is_keyed_ref(e, scopes, classes) for e in expr.elts)
    if _keyed(_resolve(expr, scopes, classes)):
        return True
    return isinstance(expr, ast.Name) and any(expr.id in s.keyed for s in scopes)


def _flatten_add(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _flatten_add(node.left) + _flatten_add(node.right)
    return [node]


def _interleave(template: str, marker: str, args: list[ast.AST]) -> list[str | ast.AST] | None:
    chunks = template.split(marker)
    if len(chunks) != len(args) + 1:
        return None
    parts: list[str | ast.AST] = []
    for chunk, arg in zip(chunks, [*args, None], strict=True):
        parts.append(chunk)
        if arg is not None:
            parts.append(arg)
    return parts


def _format_parts(template: str, call: ast.Call) -> list[str | ast.AST] | None:
    """``template.format(...)`` as parts: positional and named fields alike."""
    named = {kw.arg: kw.value for kw in call.keywords if kw.arg is not None}
    parts: list[str | ast.AST] = []
    automatic = 0
    try:
        fields = list(string.Formatter().parse(template))
    except ValueError:
        return None
    for literal, name, _spec, _conversion in fields:
        parts.append(literal)
        if name is None:
            continue
        head = re.split(r"[.\[]", name, maxsplit=1)[0]
        if head == "":
            arg = call.args[automatic] if automatic < len(call.args) else None
            automatic += 1
        elif head.isdigit():
            arg = call.args[int(head)] if int(head) < len(call.args) else None
        else:
            arg = named.get(head)
        if arg is None:
            return None  # **kwargs or a missing argument: not readable
        parts.append(arg)
    return parts


def _parts(node: ast.AST) -> list[str | ast.AST] | None:
    """The literal and interpolated parts of a string-building node, in order."""
    if isinstance(node, ast.JoinedStr):
        return [
            v.value if isinstance(v, ast.Constant) else v.value for v in node.values
        ]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        parts: list[str | ast.AST] = []
        for part in _flatten_add(node):
            if isinstance(part, ast.JoinedStr):
                parts.extend(_parts(part))
            else:
                parts.append(_str_const(part) if _str_const(part) is not None else part)
        return parts
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        template = _str_const(node.left)
        if template is None:
            return None
        right = node.right
        args = list(right.elts) if isinstance(right, ast.Tuple) else [right]
        return _interleave(template, "%s", args) or [template, *args]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        receiver = _str_const(node.func.value)
        if receiver is None:
            return None
        if node.func.attr == "format":
            return _format_parts(receiver, node)
        if node.func.attr == "join" and node.args:
            items = node.args[0]
            if isinstance(items, (ast.List, ast.Tuple)) and items.elts:
                parts = []
                for position, element in enumerate(items.elts):
                    if position:
                        parts.append(receiver)
                    parts.append(_str_const(element) if _str_const(element) is not None else element)
                return parts
    return None


def _context(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> tuple[ast.AST, ast.AST | None]:
    """Climb through containers, conditionals, ``+`` chains and ``" ".join``."""
    current, parent = node, parents.get(node)
    while True:
        if isinstance(parent, _TRANSPARENT) or (
            isinstance(parent, ast.BinOp) and isinstance(parent.op, (ast.Add, ast.Mod))
        ):
            current, parent = parent, parents.get(parent)
        elif (
            isinstance(parent, ast.Call)
            and isinstance(parent.func, ast.Attribute)
            and parent.func.attr == "join"
            and current in parent.args
        ):
            current, parent = parent, parents.get(parent)
        else:
            return current, parent


def _excluded(node: ast.AST, index: _File) -> bool:
    """Class names, worker names, text and data ids are not widget ids."""
    current, parent = _context(node, index.parents)
    if isinstance(parent, ast.keyword):
        if parent.arg in _EXCLUDED_KEYWORDS:
            return True
        call = index.parents.get(parent)
        if parent.arg == "id" and isinstance(call, ast.Call):
            return _callee(call) in _DATA_CONSTRUCTORS
    if isinstance(parent, ast.Call) and current is not parent.func:
        callee = _callee(parent)
        if isinstance(parent.func, ast.Attribute) and callee in _EXCLUDED_METHODS:
            return True
        if isinstance(parent.func, ast.Name) and callee in _EXCLUDED_FUNCTIONS:
            return True
        if isinstance(index.parents.get(parent), ast.Raise):
            return True  # raise SomeError(<text>): the message, not an id
    if isinstance(parent, ast.Subscript) and current is parent.slice:
        return True  # a dict key, not a widget id
    if isinstance(parent, ast.Dict) and current in parent.keys:
        return True
    if isinstance(parent, (ast.Assign, ast.AnnAssign)):
        targets = parent.targets if isinstance(parent, ast.Assign) else [parent.target]
        names = [t.id if isinstance(t, ast.Name) else getattr(t, "attr", "") for t in targets]
        if names and all(_CLASS_NAME.search(n) for n in names):
            return True
    return False


def _id_context(node: ast.AST, index: _File) -> str | None:
    """``"query"``, ``"selector"`` (a ``*selector`` target), ``"id"`` or None."""
    current, parent = _context(node, index.parents)
    if isinstance(parent, ast.keyword) and parent.arg == "id":
        return "id"
    if isinstance(parent, ast.Dict):  # **{"id": ...} into a call
        grand = index.parents.get(parent)
        for key, value in zip(parent.keys, parent.values, strict=True):
            if value is current and _str_const(key) == "id":
                return "id" if isinstance(grand, ast.keyword) and grand.arg is None else None
        return None
    if (
        isinstance(parent, ast.Call)
        and parent.args
        and parent.args[0] is current
        and isinstance(parent.func, ast.Attribute)
        and parent.func.attr in _QUERY_METHODS
    ):
        return "query"
    if isinstance(parent, ast.Return):
        function = _enclosing(parent, index.parents, _FUNCTIONS)
        name = getattr(function, "name", "")
        if not _DOM_NAME.search(name):
            return None
        return "selector" if name.endswith("selector") else "id"
    if isinstance(parent, (ast.Assign, ast.AnnAssign)):
        targets = parent.targets if isinstance(parent, ast.Assign) else [parent.target]
        for target in targets:
            name = target.id if isinstance(target, ast.Name) else getattr(target, "attr", "")
            if (
                isinstance(target, ast.Attribute)
                and name == "id"
                and not _RECORD_NAME.search(ast.unparse(target.value).rsplit(".", 1)[-1])
            ):
                return "id"  # widget.id = ...; Textual's setter checks it
            if _DOM_NAME.search(name):
                return "selector" if name.endswith("selector") else "id"
    return None


def _allowed_piece(expr: ast.AST, text: str) -> bool:
    return (
        text in _KEYED_ALLOWED
        or bool(_CONSTANT_NAME.search(text))
        or bool(_POSITION_NAME.search(text))
        or "uuid4(" in text
    )


def _forward(node: ast.AST, index: _File) -> list[str]:
    parts = _parts(node)
    if parts is None:
        return []
    scopes = _scopes(node, index)
    resolved: list[str | ast.AST] = []
    for part in parts:
        text = part if isinstance(part, str) else _resolve(part, scopes, index.class_names)
        resolved.append(text if text is not None else part)
    lead = ""
    for part in resolved:
        if not isinstance(part, str):
            break
        lead += part
    literal = "".join(p for p in resolved if isinstance(p, str))
    # A selector's message-keyed part follows its last '#'
    # ("ConsoleTranscript #console-message-{id}", "Static#console-message-{id}").
    hash_tail = lead[lead.rindex("#") + 1 :] if "#" in lead else None
    keyed = _keyed(lead) or (hash_tail is not None and _keyed(hash_tail))
    context = _id_context(node, index)
    selector = (
        lead.startswith("#")
        or context == "query"
        or (context == "selector" and "#" in literal)
        or (hash_tail is not None and keyed)
    )
    if not (keyed or selector or context):
        return []
    if not selector and not _ID_CHARS.fullmatch(literal):
        return []  # ':' or a space: text or a data id, never a widget id
    if _excluded(node, index):
        return []
    problems = []
    for piece in resolved:
        if isinstance(piece, str) or _is_call_to(piece, _FORWARD):
            continue
        text = ast.unparse(piece)
        if _MESSAGE_ID_EXPR.search(text):
            problems.append(f"message id {text!r} not mapped")
        elif keyed and not _allowed_piece(piece, text):
            problems.append(f"{text!r} under a message-keyed family not mapped")
    return problems


def _wrapped_by_inverse(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    current, parent = node, parents.get(node)
    while isinstance(parent, (ast.Subscript, ast.Attribute)) or (
        isinstance(parent, ast.Call) and parent.func is current
    ):
        current, parent = parent, parents.get(parent)
    return _is_call_to(parent, _INVERSE)


def _keeps_first_part_only(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    parent = parents.get(node)
    return (
        isinstance(parent, ast.Subscript)
        and parent.value is node
        and isinstance(parent.slice, ast.Constant)
        and parent.slice.value == 0
    )


def _class_string(receiver: ast.AST) -> bool:
    name = receiver.id if isinstance(receiver, ast.Name) else getattr(receiver, "attr", "")
    return bool(_CLASS_NAME.search(name))


def _reverse(index: _File) -> list[tuple[ast.AST, str]]:
    found: list[tuple[ast.AST, str]] = []
    # Receivers tested with startswith(<keyed prefix>), per enclosing function.
    guards: dict[ast.AST | None, set[str]] = {}
    for call in index.calls:
        if (
            isinstance(call.func, ast.Attribute)
            and call.func.attr == "startswith"
            and call.args
            and _is_keyed_ref(call.args[0], _scopes(call, index), index.class_names)
        ):
            function = _enclosing(call, index.parents, _FUNCTIONS)
            guards.setdefault(function, set()).add(ast.unparse(call.func.value))

    def guarded(node: ast.AST, scopes: list[_Scope]) -> set[str]:
        return guards.get(_enclosing(node, index.parents, _FUNCTIONS), set())

    for call in index.calls:
        if not isinstance(call.func, ast.Attribute):
            continue
        attr = call.func.attr
        if attr not in {"removeprefix", "lstrip", "replace", *_SPLITTERS, *_RE_CALLS}:
            continue
        receiver = call.func.value
        if _class_string(receiver):
            continue
        scopes = _scopes(call, index)
        classes = index.class_names
        first = call.args[0] if call.args else None
        why = None
        if attr in {"removeprefix", "lstrip"} and _is_keyed_ref(first, scopes, classes):
            why = f"{attr} of a message-keyed prefix"
        elif attr == "replace" and _is_keyed_ref(first, scopes, classes):
            second = call.args[1] if len(call.args) > 1 else None
            if _str_const(second) == "":
                why = "replace of a message-keyed prefix with ''"
        elif attr in _SPLITTERS and not _keeps_first_part_only(call, index.parents):
            if _is_keyed_ref(first, scopes, classes):
                why = f"{attr} by a message-keyed prefix"
            elif ast.unparse(receiver) in guarded(call, scopes):
                why = f"{attr} of a value tested for a message-keyed prefix"
        elif attr in _RE_CALLS and isinstance(receiver, ast.Name) and receiver.id == "re":
            if _keyed_capture(first):
                why = "regex capturing from a message-keyed pattern"
            elif (
                attr == "sub"
                and _keyed_pattern(_str_const(first))
                and len(call.args) > 1
                and _str_const(call.args[1]) == ""
            ):
                why = "re.sub of a message-keyed prefix with ''"
        elif attr in _RE_CALLS and (
            (isinstance(receiver, ast.Name) and any(receiver.id in s.patterns for s in scopes))
            or (
                _is_call_to(receiver, "compile")
                and _keyed_capture(receiver.args[0] if receiver.args else None)
            )
        ):
            why = "match on a compiled message-keyed pattern"
        if why and not _wrapped_by_inverse(call, index.parents):
            found.append((call, f"message id read back without {_INVERSE}: {why}"))
    for node in index.slices:
        if node.slice.lower is None or _class_string(node.value):
            continue
        scopes = _scopes(node, index)
        lower = node.slice.lower
        why = None
        if (
            _is_call_to(lower, "len")
            and lower.args
            and _is_keyed_ref(lower.args[0], scopes, index.class_names)
        ):
            why = "slice past a message-keyed prefix"
        elif ast.unparse(node.value) in guarded(node, scopes):
            why = "slice of a value tested for a message-keyed prefix"
        if why and not _wrapped_by_inverse(node, index.parents):
            found.append((node, f"message id read back without {_INVERSE}: {why}"))
    return found


def _analyze(source: str, path: str) -> tuple[list[Derivation], int]:
    index = _index(ast.parse(source), path)
    found: list[Derivation] = []
    seen: set[tuple[int, str]] = set()

    def report(node: ast.AST, why: str) -> None:
        if (node.lineno, why) not in seen:
            seen.add((node.lineno, why))
            found.append(Derivation(path, node.lineno, ast.unparse(node), why))

    for node in index.builders:
        parent = index.parents.get(node)
        if isinstance(parent, ast.BinOp) and isinstance(parent.op, ast.Add):
            continue  # part of a ``+`` chain, checked as the whole chain
        if isinstance(node, ast.JoinedStr) and isinstance(parent, ast.JoinedStr):
            continue
        for why in _forward(node, index):
            report(node, why)
    for node, why in _reverse(index):
        report(node, why)
    found.sort(key=lambda d: d.line)
    return found, index.mapped


def find_direct_derivations(source: str, path: str) -> list[Derivation]:
    """Every widget id, selector or reverse read in ``source`` that skips the mapping."""
    return _analyze(source, path)[0]


def _scanned_files() -> list[Path]:
    files: list[Path] = []
    for root in _SCANNED:
        files.extend([root] if root.is_file() else sorted(root.rglob("*.py")))
    return files


def _scan() -> tuple[list[Derivation], int]:
    derivations: list[Derivation] = []
    mapped = 0
    for path in _scanned_files():
        found, count = _analyze(
            path.read_text(encoding="utf-8"), str(path.relative_to(_REPO))
        )
        derivations.extend(found)
        mapped += count
    return derivations, mapped


def test_no_console_widget_id_or_selector_derives_a_message_id_directly() -> None:
    derivations, mapped = _scan()

    assert derivations == [], (
        "Build these through message_dom_token / message_id_from_dom_token "
        "(tldw_chatbook/Chat/console_chat_models.py), TASK-33620.1.18.1.5:\n"
        + "\n".join(map(str, derivations))
    )
    # Vacuity floor: a scanner that reads nothing would pass the assertion
    # above. 57 mapped calls when this guard landed (53 forward, 4 inverse).
    assert mapped >= 57, (
        f"the scan saw only {mapped} message_dom_token/message_id_from_dom_token "
        "calls in the scanned trees (57 when this guard landed). Either the scan "
        "stopped reading files, or mapped sites were removed: lower the floor "
        "only together with the sites that went away."
    )


def test_the_scan_covers_the_trees_the_transcript_lives_in() -> None:
    names = {path.name for path in _scanned_files()}

    for expected in (
        "console_transcript.py",
        "console_message_more_menu.py",
        "console_assistant_turn.py",
        "send_acknowledgement.py",
        "message.py",
        "chat_screen.py",
        "console_chat_models.py",
    ):
        assert expected in names


def test_every_scanned_tree_selects_this_guard_on_light_tier_prs() -> None:
    """A scanned tree outside ``SUBSYSTEM_TESTS`` would skip the guard on light PRs.

    ``select_changes`` adds the first ``SUBSYSTEM_TESTS`` key a changed path
    starts with; every tree this guard scans must land on a key listing it.
    Loaded by path (stdlib only), as ``Tests/CI/test_tiered_ci.py`` does.
    """
    spec = importlib.util.spec_from_file_location(
        "tier_policy_for_dom_id_guard", _REPO / "scripts" / "ci" / "tier_policy.py"
    )
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    this_file = Path(__file__).resolve().relative_to(_REPO).as_posix()

    assert policy.CONSOLE_MESSAGE_DOM_ID_GUARD == this_file
    for root in _SCANNED:
        relative = root.relative_to(_REPO).as_posix() + ("/" if root.is_dir() else "")
        key = next((k for k in policy.SUBSYSTEM_TESTS if relative.startswith(k)), None)
        assert key is not None, f"{relative} is under no SUBSYSTEM_TESTS key"
        assert this_file in policy.SUBSYSTEM_TESTS[key], (
            f"SUBSYSTEM_TESTS[{key!r}] does not list {this_file}"
        )


#: One direct derivation per marked line; every marked line must be reported.
_NEGATIVE_CONTROLS = '''
HEADER = "console-message-header-"
PATTERN = re.compile(r"console-message-(.+)")

class Row:
    PREFIX = "console-message-action-copy-"

    def parse(self, button_id):
        return button_id.removeprefix(self.PREFIX)  # FLAG

def build(message, message_id, row, key, action, node, item, turn, widget, tok):
    Static(id=f"console-message-{message.id}")  # FLAG
    Static(id=f"console-tool-diff-{message_id}")  # FLAG
    screen.query_one(f"#console-message-{row.message_id}")  # FLAG
    selector = f"#anything-{self.selected_message_id}"  # FLAG
    Static(id="console-transcript-row-" + key.replace("x", "-"))  # FLAG
    Static(id="console-message-{}".format(message_id))  # FLAG
    Static(id=f"console-canvas-card-{key}-{action.action_id}")  # FLAG
    self._id_suffix = f"{message_id}-{index}"  # FLAG
    wid = f"console-cleanup-release-{message_id}"  # FLAG
    wid = f"console-message-{message.id}"  # FLAG
    row_id = f"console-message-header-{node.id}"  # FLAG
    note_id = f"console-annotations-{item.id}"  # FLAG
    widget.id = f"console-message-{node.id}"  # FLAG
    wid = "-".join(["console-message", turn.assistant_id])  # FLAG
    wid = "console-message-%s" % node.id  # FLAG
    Static(**{"id": f"plain-{message_id}"})  # FLAG
    Static(**{"id": f"console-assistant-turn-{turn.assistant_id}"})  # FLAG
    if widget.id == f"console-message-{message_id}":  # FLAG
        pass
    Static(id=HEADER + message.id)  # FLAG
    Static(id=HEADER + tok)  # FLAG
    Static(id=f"{HEADER}{tok}")  # FLAG
    Static(id="".join((HEADER, message.id)))  # FLAG
    Static(id="%s%s" % (HEADER, tok))  # FLAG
    self.query_one("#" + HEADER + tok)  # FLAG
    Static(id="{}{}".format(HEADER, tok))  # FLAG
    self.query_one(f"ConsoleMessageWidget#console-message-{message_id}")  # FLAG
    self.query_one(f"ConsoleTranscript #console-message-{message_id}")  # FLAG
    selector = f"ConsoleTranscript #console-message-{message_id}"  # FLAG
    widget.id = f"plain-{message.id}"  # FLAG
    widget.id = f"console-foo-{message_id}"  # FLAG
    Static(id=f"console-session-tab-{session.id}")  # FLAG
    self.query_one(f"#console-close-session-tab-{session_id}")  # FLAG
    Static(id="console-message-{mid}".format(mid=message.id))  # FLAG
    Static(id=Row.PREFIX + tok)  # FLAG
    raise LookupError(self.query_one(f"#console-message-{message_id}"))  # FLAG

def rebound(tok):
    p = "console-rail-row-"
    p = "console-message-"
    Static(id=p + tok)  # FLAG

def _row_widget_id(row):
    return "console-transcript-row-" + row.key.replace("x", "-")  # FLAG

def parse_prefix_var(button_id):
    prefix = "console-message-action-copy-"
    return button_id.removeprefix(prefix)  # FLAG

def parse_literal(button_id):
    if button_id.startswith("console-message-action-"):
        return button_id.removeprefix("console-message-")  # FLAG

def parse_table(button_id):
    for prefix, action in (("console-message-action-copy-", "copy"),):
        if button_id.startswith(prefix):
            return action, button_id[len(prefix):]  # FLAG

def parse_named_table(button_id):
    prefixes = (("console-message-action-copy-", "copy"), ("console-message-action-edit-", "edit"))
    for prefix, action in prefixes:
        if button_id.startswith(prefix):
            return action, button_id.removeprefix(prefix)  # FLAG

def parse_rsplit(button_id):
    if button_id.startswith("console-message-action-"):
        return button_id.rsplit("-", 1)[1]  # FLAG

def parse_partition(button_id):
    return button_id.partition("console-message-")[2]  # FLAG

def parse_regex(button_id):
    match = re.match(r"console-message-action-(\\w+)-(.+)", button_id)  # FLAG
    return match.group(2)

def parse_slice_after_startswith(widget):
    if widget.id.startswith("console-message-"):
        return widget.id[16:]  # FLAG

def parse_module_constant(b):
    return b.removeprefix(HEADER)  # FLAG

def parse_module_constant_slice(b):
    return b[len(HEADER):]  # FLAG

def parse_strip(b):
    return b.replace("console-message-", "")  # FLAG

def parse_named_group(b):
    return re.match(r"console-message-(?P<mid>.+)", b).group("mid")  # FLAG

def parse_compiled(b):
    return PATTERN.match(b).group(1)  # FLAG

def parse_compiled_inline(b):
    return re.compile(r"console-message-(.+)").match(b).group(1)  # FLAG

def parse_re_sub(b):
    return re.sub(r"^console-message-", "", b)  # FLAG

def parse_tuple_guard(b):
    if b.startswith(("console-message-", "console-tool-diff-")):
        return b.split("-")[-1]  # FLAG

def parse_lstrip(b):
    return b.lstrip("console-message-")  # FLAG
'''


def test_the_guard_reports_each_shape_of_direct_derivation() -> None:
    """Negative controls, so a checker that stops matching goes red here."""
    expected = sorted(
        number
        for number, line in enumerate(_NEGATIVE_CONTROLS.splitlines(), start=1)
        if line.endswith("# FLAG")
    )

    found = find_direct_derivations(_NEGATIVE_CONTROLS, "probe.py")

    assert sorted({item.line for item in found}) == expected


#: Shapes that are not widget ids built from a message id; none may be reported.
_ACCEPTED_SHAPES = '''
CLOSE_PREFIX = "console-rail-row-"
PICKER = "picker"
PATTERN = re.compile(r"console-message-(.+)")
VALIDATE = re.compile(r"console-message-[A-Za-z0-9_-]+")

def build(message, message_id, action, index, session, status, node, record, role, i, ok):
    Static(id=f"console-message-{message_dom_token(message.id)}")
    Button(id=f"console-message-action-{action.action_id}-{message_dom_token(message_id)}")
    screen.query_one(f"#console-message-{message_dom_token(message_id)}")
    wid = f"console-message-{message_dom_token(node.id)}"
    widget.id = f"console-message-{message_dom_token(node.id)}"
    Static(id=f"console-session-tab-{message_dom_token(session.id)}")
    Static(id=f"console-rewind-row-{index}")
    Static(id=f"console-message-more-{action.action_id}")
    Static(id=f"console-image-{uuid4().hex}")
    Static(id=f"console-image-{i}")
    Static(id=f"console-library-activity-row-{row_id}")
    Static(id=f"console-library-activity-action-{index}")
    Static(id=f"console-assistant-picker-{PICKER}")
    selector = f"#console-session-tab-{message_dom_token(session.id)}"
    screen.query_one(f"#console-rail-row-{row_id}")
    model_selector = f"{provider}:{message_id}"
    # Data ids, not widget ids.
    ConsoleChatMessage(role=role, content=c, id=f"{message_id}:tool-calls:{index}")
    ConsoleChatMessage(role=role, content=c, id=f"thinking-{assistant_message_id}")
    row = dict(id=f"{message_id}-retry", sender="assistant")
    record.id = f"{message.id}-copy"
    snapshot.id = f"{message.id}-copy"
    self._row.id = f"{message_id}-retry"
    node.id = f"{parent_message_id}:fork"
    Static(f"Saved message #{message.id}")
    Static("console-message-{}".format(message_dom_token(message.id)))
    id = f"{msg_id}-x"
    Model(**{"id": f"{message_id}:x"})
    payload = {"id": f"{message_id}:tool-calls:{index}"}
    self._rows[f"console-message-{message_id}"] = row
    lookup = {f"console-message-{message_id}": row}
    plugin_run_id = f"direct:{message_id}:{token}"
    # Class strings, worker names, tooltips, logs, errors.
    Static(classes=f"console-activity-status-{status}")
    widget.set_class(True, f"console-activity-status-{status}")
    cls = f"console-message-{role}"
    Static(classes=" ".join(["console-message", f"console-message-{role}"]))
    widget.add_class(f"console-activity-status-{status}" if ok else "x")
    worker(group=f"console-activity-ack:{message_id}")
    self.run_worker(fn, name=f"console-message-send-{message_id}")
    Button("x", tooltip=f"console-message-{message_id}")
    logger.info(f"dropped message {message_id}")
    logger.opt(exception=True).warning(f"console-message-{node.id} failed")
    self.log(f"console-message-{message_id} rendered")
    print(f"console-message-{message_id}")
    self.notify(f"console-message-{message_id}")
    msg = f"console-message-{message_id} failed"
    logger.info(msg)
    raise ValueError(f"console-message-{message_id}")

class Model:
    @property
    def id(self):
        return f"{self.message_id}:{self.index}"

def parse(button_id):
    prefix = "console-message-action-copy-"
    if button_id.startswith("console-rail-row-"):
        return button_id.removeprefix(CLOSE_PREFIX)
    if button_id.startswith(prefix):
        return message_id_from_dom_token(button_id.removeprefix(prefix))
    if button_id.startswith("console-message-action-"):
        return message_id_from_dom_token(button_id.rsplit("-", 1)[1])
    return None

def parse_right_rail(button_id):
    return int(button_id.removeprefix("console-library-activity-action-"))

def parse_more_menu(button_id):
    return button_id.removeprefix("console-message-more-")

def parse_worker_group(group):
    return group.partition("console-activity-ack:")[2]

def parse_class(cls):
    if cls.startswith("console-activity-status-"):
        return cls.split("-")[-1]

def parse_head(widget):
    if widget.id.startswith("console-message-"):
        return widget.id.split("-")[0]

def validate(s):
    return re.fullmatch(r"console-message-[A-Za-z0-9_-]+", s) is not None

def restyle(s):
    return s.replace("console-message-", "console-msg-")

def parse_mapped_compiled(b):
    return message_id_from_dom_token(PATTERN.match(b).group(1))

def validate_compiled(s):
    return VALIDATE.fullmatch(s) is not None

def starts(b):
    return b.startswith("console-message-action-copy-")
'''


def test_the_guard_accepts_the_mapped_shapes_and_unrelated_ids() -> None:
    assert find_direct_derivations(_ACCEPTED_SHAPES, "probe.py") == []
