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
It runs in the fast PR contract (``derived-artifacts.yml``), so a regression
fails the PR that writes it, not the next nightly.

**Forward derivations.** A built string (f-string, ``+``, ``%``, ``.format``
or ``sep.join([...])``) is a widget id or selector when it:

* starts with one of ``MESSAGE_KEYED_PREFIXES`` (after an optional ``#``), in
  any context except ``classes=``, ``group=``, a class-name method
  (``add_class``/``set_class``/...) or a log call;
* starts with ``#``, or is an ``id=`` value, a ``**{"id": ...}`` value, a
  query argument, or is assigned to ``.id``/``id`` or a name ending in
  ``selector``, ``dom_id``, ``widget_id``, ``button_id`` or ``id_suffix``, or
  is returned from a function so named.

In one, every interpolation that names a message id (``message.id``,
``*message_id``, ``activity.id``, ...) must be a ``message_dom_token(...)``
call. Under a message-keyed prefix every interpolation must be, except the
pieces in ``_KEYED_ALLOWED`` (action ids, positions, a stack slot).

**Reverse reads.** A message id read back out of a widget id must be the
argument of ``message_id_from_dom_token``. Flagged when not: ``removeprefix``,
``split``/``rsplit``/``partition``/``rpartition``/``replace`` with a
message-keyed prefix (a literal, or a name bound to one, including loop
variables over a table of them); a slice ``x[len(prefix):]`` of one; any
split, partition or slice of a value already tested with
``startswith(<message-keyed prefix>)``; and any ``re`` call whose pattern
holds a message-keyed prefix.

**Known limit.** A widget id under a prefix not in ``MESSAGE_KEYED_PREFIXES``
is caught only when its interpolation is *named* like a message id. A new
message-keyed widget family must add its prefix here.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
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

#: Widget-id prefixes whose suffix is a message id (or one made from it).
MESSAGE_KEYED_PREFIXES = (
    "console-message-",
    "console-tool-diff-",
    "console-tool-preview-",
    "console-tool-approval-",
    "console-tool-detail-",
    "console-thinking-detail-",
    "console-activity-",
    "console-assistant-",
    "console-turn-file-card-",
    "console-library-outcome-",
    "console-original-attempt-",
    "console-annotations-",
    "console-citation-sources-",
    "console-library-activity-",
    "console-image-",
    "console-canvas-card-",
    "canvas-open-revision-",
    "canvas-follow-latest-",
    "console-cleanup-release-",
    "console-video-card-",
    "console-generation-card-",
    "console-transcript-row-",
)
#: The non-message pieces a message-keyed id also carries, with why.
_KEYED_ALLOWED = {
    "action.action_id": "the action half of console-message-action-<action>-<id>",
    "action_id": "the same, as a local",
    "card_index": "canvas card position within one message",
    "index": "right-rail Library activity row position (console-library-activity-action-<n>)",
    "ref_index": "right-rail Library activity reference position",
    "slot": "assistant-turn stack slot name (activities/adjuncts)",
    "kind": "transcript row kind in console-transcript-row-<kind>-<id>",
    "self._id_suffix": "canvas card suffix, itself built with message_dom_token",
}
_QUERY_METHODS = {
    "query",
    "query_one",
    "query_exactly_one",
    "query_children",
    "query_one_optional",
    "get_widget_by_id",
    "get_child_by_id",
}
_CLASS_METHODS = {"add_class", "remove_class", "set_class", "toggle_class", "has_class"}
_LOG_METHODS = {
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
_EXCLUDED_KEYWORDS = {"classes", "group"}
_SPLITTERS = {"split", "rsplit", "partition", "rpartition", "replace"}
_RE_CALLS = {"match", "fullmatch", "search", "sub", "subn", "findall", "finditer", "compile"}
_DOM_NAME = re.compile(r"(?:^id|selector|dom_id|widget_id|button_id|id_suffix)$")
#: A message id by its name: ``*message_id``, ``msg_id``, ``activity_id`` or
#: ``.id`` on something named like a message.
_MESSAGE_ID_EXPR = re.compile(
    r"(?:^|[._])(?:\w*message_id|msg_id|activity_id)$"
    r"|(?:^|\.)_?(?:\w*message|msg|activity|assistant)\.id$"
)


@dataclass(frozen=True)
class Derivation:
    path: str
    line: int
    source: str
    why: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.why}: {self.source}"


def _is_call_to(node: ast.AST | None, name: str) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    return (isinstance(func, ast.Name) and func.id == name) or (
        isinstance(func, ast.Attribute) and func.attr == name
    )


def _str_const(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _keyed(text: str | None) -> bool:
    stripped = (text or "").lstrip("#")
    return any(stripped.startswith(prefix) for prefix in MESSAGE_KEYED_PREFIXES)


def _holds_keyed(node: ast.AST | None) -> bool:
    """Whether ``node``'s subtree holds a message-keyed literal anywhere."""
    if node is None:
        return False
    for sub in ast.walk(node):
        text = _str_const(sub)
        if text is not None and _keyed(text):
            return True
    return False


def _flatten_add(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _flatten_add(node.left) + _flatten_add(node.right)
    return [node]


def _builder(node: ast.AST) -> tuple[str, list[ast.AST]] | None:
    """(leading literal, interpolated pieces) of a string-building node."""
    if isinstance(node, ast.JoinedStr):
        first = node.values[0] if node.values else None
        lead = _str_const(first) or ""
        return lead, [v.value for v in node.values if isinstance(v, ast.FormattedValue)]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        lead = _str_const(node.left)
        if lead is None:
            return None
        right = node.right
        pieces = list(right.elts) if isinstance(right, ast.Tuple) else [right]
        return lead, [p for p in pieces if _str_const(p) is None]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        parts = _flatten_add(node)
        first = parts[0]
        if isinstance(first, ast.JoinedStr):
            lead = _builder(first)[0]
        else:
            lead = _str_const(first)
        if lead is None:
            return None
        pieces: list[ast.AST] = []
        for part in parts:
            if isinstance(part, ast.JoinedStr):
                pieces.extend(_builder(part)[1])
            elif _str_const(part) is None:
                pieces.append(part)
        return lead, pieces
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        receiver = _str_const(node.func.value)
        if receiver is None:
            return None
        if node.func.attr == "format":
            return receiver, [*node.args, *(kw.value for kw in node.keywords)]
        if node.func.attr == "join" and node.args:
            items = node.args[0]
            if isinstance(items, (ast.List, ast.Tuple)) and items.elts:
                lead = _str_const(items.elts[0])
                lead = (lead + receiver) if lead is not None else ""
                return lead, [e for e in items.elts if _str_const(e) is None]
    return None


def _enclosing_function(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> ast.AST | None:
    current = parents.get(node)
    while current is not None and not isinstance(
        current, (ast.FunctionDef, ast.AsyncFunctionDef)
    ):
        current = parents.get(current)
    return current


def _target_names(node: ast.AST | None) -> list[str]:
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
        targets = [node.target]
    else:
        return []
    return [
        t.id if isinstance(t, ast.Name) else t.attr
        for t in targets
        if isinstance(t, (ast.Name, ast.Attribute))
    ]


def _excluded(node: ast.AST, parent: ast.AST | None) -> bool:
    """Class names, worker groups and log text are not widget ids."""
    if isinstance(parent, ast.keyword) and parent.arg in _EXCLUDED_KEYWORDS:
        return True
    if isinstance(parent, ast.Call) and isinstance(parent.func, ast.Attribute):
        return parent.func.attr in _CLASS_METHODS | _LOG_METHODS
    return False


def _in_id_context(
    node: ast.AST, parent: ast.AST | None, parents: dict[ast.AST, ast.AST]
) -> bool:
    if isinstance(parent, ast.keyword) and parent.arg == "id":
        return True
    if isinstance(parent, ast.Dict):  # **{"id": ...} into a call
        grand = parents.get(parent)
        for key, value in zip(parent.keys, parent.values, strict=True):
            if value is node and _str_const(key) == "id":
                return isinstance(grand, ast.keyword) and grand.arg is None
        return False
    if (
        isinstance(parent, ast.Call)
        and parent.args
        and parent.args[0] is node
        and isinstance(parent.func, ast.Attribute)
        and parent.func.attr in _QUERY_METHODS
    ):
        return True
    if isinstance(parent, ast.Return):
        function = _enclosing_function(parent, parents)
        return function is not None and bool(_DOM_NAME.search(function.name))
    return any(_DOM_NAME.search(name) for name in _target_names(parent))


def _check_piece(expr: ast.AST, *, keyed: bool) -> str | None:
    if _is_call_to(expr, _FORWARD):
        return None
    text = ast.unparse(expr)
    if _MESSAGE_ID_EXPR.search(text):
        return f"message id {text!r} not mapped"
    if keyed and text not in _KEYED_ALLOWED:
        return f"{text!r} under a message-keyed prefix not mapped"
    return None


def _keyed_names(scope: ast.AST) -> set[str]:
    """Names bound to a message-keyed literal in ``scope`` (not nested defs)."""
    assigned: dict[str, ast.AST] = {}
    names: set[str] = set()
    for node in ast.walk(scope):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            for name in _target_names(node):
                assigned[name] = node.value
                if _holds_keyed(node.value):
                    names.add(name)
    for node in ast.walk(scope):
        if isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            source = node.iter
            if _holds_keyed(source) or (
                isinstance(source, ast.Name) and source.id in names
            ):
                names.update(
                    n.id for n in ast.walk(node.target) if isinstance(n, ast.Name)
                )
    return names


def _is_keyed_ref(node: ast.AST | None, names: set[str]) -> bool:
    if _keyed(_str_const(node)):
        return True
    return isinstance(node, ast.Name) and node.id in names


def _wrapped_by_inverse(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    current, parent = node, parents.get(node)
    while isinstance(parent, (ast.Subscript, ast.Attribute)) or (
        isinstance(parent, ast.Call) and parent.func is current
    ):
        current, parent = parent, parents.get(parent)
    return _is_call_to(parent, _INVERSE)


def _reverse_reads(
    tree: ast.AST, parents: dict[ast.AST, ast.AST], module_names: set[str]
) -> list[tuple[ast.AST, str]]:
    found: list[tuple[ast.AST, str]] = []
    functions = [
        f for f in ast.walk(tree) if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    for function in functions:
        names = module_names | _keyed_names(function)
        guarded = {
            ast.unparse(call.func.value)
            for call in ast.walk(function)
            if _is_call_to(call, "startswith")
            and isinstance(call.func, ast.Attribute)
            and call.args
            and _is_keyed_ref(call.args[0], names)
        }
        for node in ast.walk(function):
            if _enclosing_function(node, parents) is not function:
                continue
            why = None
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                receiver = ast.unparse(node.func.value)
                first = node.args[0] if node.args else None
                if attr in {"removeprefix", *_SPLITTERS} and _is_keyed_ref(first, names):
                    why = f"{attr} of a message-keyed prefix"
                elif attr in _SPLITTERS - {"replace"} and receiver in guarded:
                    why = f"{attr} of a value tested for a message-keyed prefix"
                elif (
                    attr in _RE_CALLS
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "re"
                    and _holds_keyed(first)
                ):
                    why = "regex over a message-keyed prefix"
            elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
                lower = node.slice.lower
                if (
                    _is_call_to(lower, "len")
                    and lower.args
                    and _is_keyed_ref(lower.args[0], names)
                ):
                    why = "slice past a message-keyed prefix"
                elif ast.unparse(node.value) in guarded:
                    why = "slice of a value tested for a message-keyed prefix"
            if why and not _wrapped_by_inverse(node, parents):
                found.append((node, f"message id read back without {_INVERSE}: {why}"))
    return found


def find_direct_derivations(source: str, path: str) -> list[Derivation]:
    """Every widget id, selector or reverse read in ``source`` that skips the mapping."""
    tree = ast.parse(source)
    parents: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    found: list[Derivation] = []
    seen: set[tuple[int, str]] = set()

    def report(node: ast.AST, why: str) -> None:
        key = (node.lineno, why)
        if key not in seen:
            seen.add(key)
            found.append(Derivation(path, node.lineno, ast.unparse(node), why))

    for node in ast.walk(tree):
        parent = parents.get(node)
        if (
            isinstance(node, (ast.BinOp, ast.JoinedStr))
            and isinstance(parent, ast.BinOp)
            and isinstance(parent.op, ast.Add)
        ):
            continue  # part of a ``+`` chain, checked as the whole chain
        built = _builder(node)
        if built is None:
            continue
        lead, pieces = built
        keyed = _keyed(lead)
        if not (keyed or lead.startswith("#") or _in_id_context(node, parent, parents)):
            continue
        if _excluded(node, parent):
            continue
        for piece in pieces:
            why = _check_piece(piece, keyed=keyed)
            if why is not None:
                report(node, why)
    module_scope = ast.Module(
        body=[n for n in getattr(tree, "body", []) if isinstance(n, (ast.Assign, ast.AnnAssign))],
        type_ignores=[],
    )
    for node, why in _reverse_reads(tree, parents, _keyed_names(module_scope)):
        report(node, why)
    return found


def _scanned_files() -> list[Path]:
    files: list[Path] = []
    for root in _SCANNED:
        files.extend([root] if root.is_file() else sorted(root.rglob("*.py")))
    return files


def _scan() -> tuple[list[Derivation], int]:
    derivations: list[Derivation] = []
    mapped = 0
    for path in _scanned_files():
        source = path.read_text(encoding="utf-8")
        mapped += sum(
            _is_call_to(node, _FORWARD) or _is_call_to(node, _INVERSE)
            for node in ast.walk(ast.parse(source))
        )
        derivations.extend(
            find_direct_derivations(source, str(path.relative_to(_REPO)))
        )
    return derivations, mapped


def test_no_console_widget_id_or_selector_derives_a_message_id_directly() -> None:
    derivations, mapped = _scan()

    assert derivations == [], (
        "Build these through message_dom_token / message_id_from_dom_token "
        "(tldw_chatbook/Chat/console_chat_models.py), TASK-33620.1.18.1.5:\n"
        + "\n".join(map(str, derivations))
    )
    # Vacuity floor: the scan must see the mapped calls it guards (57 when
    # this guard landed: 53 forward, 4 inverse); a scanner that reads nothing
    # would pass the assertion above. Lower it only with the sites removed.
    assert mapped >= 57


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


#: One direct derivation per line; the test asserts every marked line is found.
_NEGATIVE_CONTROLS = '''
def build(message, message_id, row, key, action, node, item, turn, widget):
    Static(id=f"console-message-{message.id}")  # FLAG
    Static(id=f"console-tool-diff-{message_id}")  # FLAG
    screen.query_one(f"#console-message-{row.message_id}")  # FLAG
    selector = f"#anything-{self.selected_message_id}"  # FLAG
    Static(id="console-transcript-row-" + key.replace(":", "-"))  # FLAG
    Static(id="console-message-{}".format(message_id))  # FLAG
    Static(id=f"console-canvas-card-{key}-{action.action_id}")  # FLAG
    self._id_suffix = f"{message_id}-{index}"  # FLAG
    wid = f"console-cleanup-release-{message_id}"  # FLAG
    wid = f"console-message-{message.id}"  # FLAG
    row_id = f"console-message-header-{node.id}"  # FLAG
    note_id = f"console-annotations-{item.id}"  # FLAG
    widget.id = f"console-message-{node.id}"  # FLAG
    widget.id = f"plain-{message.id}"  # FLAG
    wid = "-".join(["console-message", turn.assistant_id])  # FLAG
    wid = "console-message-%s" % node.id  # FLAG
    Static(**{"id": f"plain-{message_id}"})  # FLAG
    Static(**{"id": f"console-assistant-turn-{turn.assistant_id}"})  # FLAG

def _row_widget_id(row):
    return "console-transcript-row-" + row.key.replace(":", "-")  # FLAG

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


def test_the_guard_accepts_the_mapped_shapes_and_unrelated_ids() -> None:
    source = '''
CLOSE_PREFIX = "console-session-tab-"

def build(message, message_id, action, index, session, status, node):
    Static(id=f"console-message-{message_dom_token(message.id)}")
    Button(id=f"console-message-action-{action.action_id}-{message_dom_token(message_id)}")
    screen.query_one(f"#console-message-{message_dom_token(message_id)}")
    wid = f"console-message-{message_dom_token(node.id)}"
    widget.id = f"console-message-{message_dom_token(node.id)}"
    Static(id=f"console-session-tab-{session.id}")
    Static(id=f"console-rewind-row-{index}")
    Static(id=f"console-message-more-{action.action_id}")
    logger.info(f"dropped message {message_id}")
    logger.opt(exception=True).warning(f"console-message-{node.id} failed")
    Static(classes=f"console-activity-status-{status}")
    widget.set_class(True, f"console-activity-status-{status}")
    worker(group=f"console-activity-ack:{message_id}")
    plugin_run_id = f"direct:{message_id}:{token}"
    payload = {"id": f"{message_id}:tool-calls:{index}"}

def parse(button_id):
    prefix = "console-message-action-copy-"
    if button_id.startswith("console-session-tab-"):
        return button_id.removeprefix(CLOSE_PREFIX)
    if button_id.startswith(prefix):
        return message_id_from_dom_token(button_id.removeprefix(prefix))
    if button_id.startswith("console-message-action-"):
        return message_id_from_dom_token(button_id.rsplit("-", 1)[1])
    return None
'''
    assert find_direct_derivations(source, "probe.py") == []
