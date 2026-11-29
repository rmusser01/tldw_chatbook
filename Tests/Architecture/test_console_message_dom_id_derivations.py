"""Every Console widget id or selector built from a message id uses one mapping.

TASK-33620.1.18.1.5. The transcript built widget ids straight from message
ids (``f"console-message-{message.id}"``), so a persisted ``hook:<uuid>`` id
raised Textual's BadIdentifier and crashed the app when its conversation was
reopened. The fix routes every such id and ``#...`` selector through
``message_dom_token`` (and every read of a message id back out of a widget id
through ``message_id_from_dom_token``), both in
``tldw_chatbook/Chat/console_chat_models.py``. This guard keeps it that way:
it parses the Console source with ``ast`` and fails on a new direct
derivation, wherever it lands in the scanned trees.

What counts as a widget id or selector string (an f-string, ``+``, ``%`` or
``.format`` built string):

* the value of an ``id=`` keyword;
* a string that starts with ``#``;
* the first argument of ``query``/``query_one``/``query_exactly_one``/...;
* a string assigned to a name or attribute ending in ``selector``,
  ``dom_id``, ``widget_id``, ``button_id`` or ``id_suffix``, or returned from
  a function so named.

Inside one, an interpolation that names a message id (``message.id``,
``*message_id``, ``activity.id``, ...) must be a ``message_dom_token(...)``
call. When the string starts with one of the message-keyed prefixes below,
every interpolation must be, apart from the action id, positions and stack
slot those ids also carry. Class names, worker groups and log text are not
widget ids and are not checked. A function that knows a
``console-message-action-`` prefix must pass every ``removeprefix`` of that
prefix (or of a prefix held in a variable) through
``message_id_from_dom_token``.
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
#: The non-message pieces a message-keyed id also carries.
_KEYED_ALLOWED = {
    "action.action_id",
    "action_id",
    "card_index",
    "index",
    "ref_index",
    "slot",
    "kind",
    "self._id_suffix",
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
_DOM_NAME = re.compile(r"(?:selector|dom_id|widget_id|button_id|id_suffix)$")
_ACTION_PREFIX = "console-message-action-"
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


def _is_call_to(node: ast.AST, name: str) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    return (isinstance(func, ast.Name) and func.id == name) or (
        isinstance(func, ast.Attribute) and func.attr == name
    )


def _leading_text(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr) and node.values:
        first = node.values[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            return first.value
        return ""
    if isinstance(node, ast.BinOp):
        return _leading_text(node.left)
    if _is_call_to(node, "format") and isinstance(node.func, ast.Attribute):
        return _leading_text(node.func.value)
    return None


def _target_names(node: ast.AST | None) -> list[str]:
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
        targets = [node.target]
    else:
        return []
    names = []
    for target in targets:
        if isinstance(target, ast.Name):
            names.append(target.id)
        elif isinstance(target, ast.Attribute):
            names.append(target.attr)
    return names


def _keyed(text: str | None) -> bool:
    stripped = (text or "").lstrip("#")
    return any(stripped.startswith(prefix) for prefix in MESSAGE_KEYED_PREFIXES)


def _is_dom_string(
    node: ast.AST, parent: ast.AST | None, parents: dict[ast.AST, ast.AST]
) -> bool:
    text = _leading_text(node)
    if text is not None and text.startswith("#"):
        return True
    if isinstance(parent, ast.keyword) and parent.arg == "id":
        return True
    if (
        isinstance(parent, ast.Call)
        and parent.args
        and parent.args[0] is node
        and isinstance(parent.func, ast.Attribute)
        and parent.func.attr in _QUERY_METHODS
    ):
        return True
    if isinstance(parent, ast.Return):
        function = parents.get(parent)
        while function is not None and not isinstance(
            function, (ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            function = parents.get(function)
        return function is not None and bool(_DOM_NAME.search(function.name))
    return any(_DOM_NAME.search(name) for name in _target_names(parent))


def _check_piece(
    expr: ast.AST, *, keyed: bool, path: str, line: int, whole: str
) -> Derivation | None:
    if _is_call_to(expr, _FORWARD):
        return None
    text = ast.unparse(expr)
    if _MESSAGE_ID_EXPR.search(text):
        return Derivation(path, line, whole, f"message id {text!r} not mapped")
    if keyed and text not in _KEYED_ALLOWED:
        return Derivation(
            path, line, whole, f"{text!r} under a message-keyed prefix not mapped"
        )
    return None


def find_direct_derivations(source: str, path: str) -> list[Derivation]:
    """Every widget id or selector in ``source`` built from an unmapped id."""
    tree = ast.parse(source)
    parents: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    found: list[Derivation] = []
    for node in ast.walk(tree):
        parent = parents.get(node)
        if isinstance(node, ast.JoinedStr):
            if not _is_dom_string(node, parent, parents):
                continue
            keyed = _keyed(_leading_text(node))
            pieces = [v.value for v in node.values if isinstance(v, ast.FormattedValue)]
        elif (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, (ast.Add, ast.Mod))
            and _leading_text(node.left) is not None
            and _is_dom_string(node, parent, parents)
        ):
            keyed = _keyed(_leading_text(node.left))
            pieces = [node.right]
        elif (
            _is_call_to(node, "format")
            and isinstance(node.func, ast.Attribute)
            and _leading_text(node.func.value) is not None
            and _is_dom_string(node, parent, parents)
        ):
            keyed = _keyed(_leading_text(node.func.value))
            pieces = [*node.args, *(kw.value for kw in node.keywords)]
        else:
            continue
        whole = ast.unparse(node)
        for piece in pieces:
            problem = _check_piece(
                piece, keyed=keyed, path=path, line=node.lineno, whole=whole
            )
            if problem is not None:
                found.append(problem)
    for function in ast.walk(tree):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        knows_action_prefix = any(
            isinstance(n, ast.Constant)
            and isinstance(n.value, str)
            and n.value.startswith(_ACTION_PREFIX)
            for n in ast.walk(function)
        )
        if not knows_action_prefix:
            continue
        for call in ast.walk(function):
            if not _is_call_to(call, "removeprefix") or not call.args:
                continue
            prefix = _leading_text(call.args[0])
            reads_message_id = (
                prefix.startswith(_ACTION_PREFIX)
                if prefix is not None
                else isinstance(call.args[0], (ast.Name, ast.Attribute))
            )
            if reads_message_id and not _is_call_to(parents.get(call), _INVERSE):
                found.append(
                    Derivation(
                        path,
                        call.lineno,
                        ast.unparse(call),
                        "message id read back out of a widget id without "
                        f"{_INVERSE}",
                    )
                )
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


def test_the_guard_reports_each_shape_of_direct_derivation() -> None:
    """Negative controls, so a checker that stops matching goes red here."""
    source = '''
def build(message, message_id, row, key, action):
    Static(id=f"console-message-{message.id}")
    Static(id=f"console-tool-diff-{message_id}")
    screen.query_one(f"#console-message-{row.message_id}")
    selector = f"#anything-{self.selected_message_id}"
    Static(id="console-transcript-row-" + key.replace(":", "-"))
    Static(id="console-message-{}".format(message_id))
    Static(id=f"console-canvas-card-{key}-{action.action_id}")
    self._id_suffix = f"{message_id}-{index}"

def parse(button_id):
    prefix = "console-message-action-copy-"
    return button_id.removeprefix(prefix)

def _row_widget_id(row):
    return "console-transcript-row-" + row.key.replace(":", "-")

def other(button_id):
    if button_id.startswith("console-message-action-"):
        return button_id.removeprefix("console-message-action-copy-")
'''
    found = find_direct_derivations(source, "probe.py")

    assert sorted(item.line for item in found) == [
        3, 4, 5, 6, 7, 8, 9, 10, 14, 17, 21,
    ]


def test_the_guard_accepts_the_mapped_shapes_and_unrelated_ids() -> None:
    source = '''
def build(message, message_id, action, index, session):
    Static(id=f"console-message-{message_dom_token(message.id)}")
    Button(id=f"console-message-action-{action.action_id}-{message_dom_token(message_id)}")
    screen.query_one(f"#console-message-{message_dom_token(message_id)}")
    Static(id=f"console-session-tab-{session.id}")
    Static(id=f"console-rewind-row-{index}")
    Static(id=f"console-message-more-{action.action_id}")
    logger.info(f"dropped message {message_id}")
    Static(classes=f"console-activity-status-{status}")
    worker(group=f"console-activity-ack:{message_id}")
    plugin_run_id = f"direct:{message_id}:{token}"

def parse(button_id):
    prefix = "console-message-action-copy-"
    if button_id.startswith("console-session-tab-"):
        return button_id.removeprefix("console-session-tab-")
    return message_id_from_dom_token(button_id.removeprefix(prefix))
'''
    assert find_direct_derivations(source, "probe.py") == []
