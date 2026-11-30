"""No Sync v2 producer reaches a Console chat store until TASK-33628.4 decides.

TASK-33628.4 AC#3. ``ConsoleChatStore`` takes a ``sync_v2_chat_producer`` and
``Sync_Interop.ChatSyncV2OutboxProducer`` exists, but no production code hands
one to a store. That is what keeps Console Delete then Undo correct today:
both stay local. With a producer wired, every Undo reaches tldw_server as a
``delete_update_conflict``: a queued upsert never supersedes a queued
tombstone, and the server's ``chat.message`` accepts only append and
tombstone. Wiring one waits on that task's open design choice -- a versioned
server-side undelete, or holding a delete's tombstone until its Undo window
closes. Every production construction site says so, and this test makes the
rule loud.

The PR that settles TASK-33628.4 and wires the producer rewrites this test
in the same change. Stdlib and AST only: nothing here imports the package.

Known limits: names built at runtime (an f-string or concatenated key, a
computed ``setattr``/``getattr`` name), and ``**`` from a non-literal mapping
into an ALIAS of the class (``Store = ConsoleChatStore; Store(**options)``)
are invisible. ``**`` into ``ConsoleChatStore`` itself, a literal mapping
anywhere (its ``"sync_v2_chat_producer"`` key is a string constant) and a
``sync_v2_chat_producer=`` keyword on any call, ``dict(...)`` included, are
all seen.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_STORE = "tldw_chatbook/Chat/console_chat_store.py"
_PRODUCTION_SITES = {
    "tldw_chatbook/Chat/console_runtime.py",
    "tldw_chatbook/Web_Server/mobile_service.py",
}
_PRODUCER = "sync_v2_chat_producer"
_CLASS = "ConsoleChatStore"

pytestmark = pytest.mark.unit


def _callee(call: ast.Call) -> str:
    func = call.func
    return func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")


def _bindings(tree: ast.AST) -> list[tuple[int, str, ast.AST]]:
    """Every way ``tree`` can set the producer: (line, shape, node).

    A ``sync_v2_chat_producer=`` keyword on any call, a ``**`` into
    ``ConsoleChatStore(...)``, an assignment to ``<x>.sync_v2_chat_producer``
    or to a bare ``sync_v2_chat_producer`` name, and any string constant equal
    to the name (``setattr``, a literal mapping's key).
    """
    found: list[tuple[int, str, ast.AST]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for keyword in node.keywords:
                if keyword.arg == _PRODUCER:
                    found.append((node.lineno, f"{_PRODUCER}= keyword", node))
                elif keyword.arg is None and _callee(node) == _CLASS:
                    found.append((node.lineno, f"** into {_CLASS}", node))
        elif isinstance(node, ast.Constant) and node.value == _PRODUCER:
            found.append((node.lineno, f"the string {_PRODUCER!r}", node))
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for leaf in ast.walk(target):
                    if isinstance(leaf, ast.Attribute) and leaf.attr == _PRODUCER:
                        found.append((node.lineno, f".{_PRODUCER} assigned", node))
                    elif isinstance(leaf, ast.Name) and leaf.id == _PRODUCER:
                        found.append((node.lineno, f"{_PRODUCER} rebound", node))
    return sorted(found, key=lambda item: (item[0], item[1]))


def _producer_wirings(root: Path) -> list[str]:
    """Every place outside the store's own module that sets its producer."""
    found: list[str] = []
    for path in sorted((root / "tldw_chatbook").rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if rel == _STORE:
            continue
        source = path.read_text(encoding="utf-8")
        if _PRODUCER not in source and _CLASS not in source:
            continue
        for line, what, _node in _bindings(ast.parse(source)):
            found.append(f"{rel}:{line}: {what}")
    return found


def _store_init(tree: ast.Module) -> ast.FunctionDef:
    store = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == _CLASS
    )
    return next(
        node
        for node in store.body
        if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    )


def _store_module_problems(root: Path) -> list[str]:
    """Inside the store's module: the producer comes only from the caller.

    The one binding allowed is ``__init__``'s ``self.sync_v2_chat_producer =
    sync_v2_chat_producer``, from a keyword-only parameter whose default is
    ``None``. A default producer, a fallback, a class-level value or a later
    assignment would wire one without any caller passing it.
    """
    tree = ast.parse((root / _STORE).read_text(encoding="utf-8"))
    init = _store_init(tree)
    names = [arg.arg for arg in init.args.kwonlyargs]
    if _PRODUCER not in names:
        return [f"{_STORE}: __init__ has no keyword-only {_PRODUCER}"]
    problems: list[str] = []
    default = init.args.kw_defaults[names.index(_PRODUCER)]
    if not (isinstance(default, ast.Constant) and default.value is None):
        problems.append(f"{_STORE}:{init.lineno}: {_PRODUCER} defaults to non-None")
    in_init = {id(node) for node in ast.walk(init)}
    for line, what, node in _bindings(tree):
        allowed = (
            id(node) in in_init
            and isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Attribute)
            and isinstance(node.targets[0].value, ast.Name)
            and node.targets[0].value.id == "self"
            and isinstance(node.value, ast.Name)
            and node.value.id == _PRODUCER
        )
        if not allowed:
            problems.append(f"{_STORE}:{line}: {what}")
    return problems


def _store_construction_sites(root: Path) -> list[tuple[str, int]]:
    """Every ``ConsoleChatStore(...)`` call in the package, outside its module."""
    sites: list[tuple[str, int]] = []
    for path in sorted((root / "tldw_chatbook").rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        source = path.read_text(encoding="utf-8")
        if rel == _STORE or _CLASS not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Call) and _callee(node) == _CLASS:
                sites.append((rel, node.lineno))
    return sorted(sites)


def test_no_production_code_wires_a_sync_v2_producer_into_a_console_store() -> None:
    """TASK-33628.4: Delete then Undo would conflict on the server once wired."""
    assert _producer_wirings(_REPO) == [], (
        "A Sync v2 producer is wired to a Console chat store. That is blocked on "
        "TASK-33628.4: with a producer, every Console Delete then Undo becomes a "
        "server delete_update_conflict. Settle its design choice (a versioned "
        "chat-message undelete, or holding the tombstone until Undo expires) "
        "first, then rewrite this test in the same change."
    )


def test_the_store_takes_its_producer_only_from_a_none_default_parameter() -> None:
    """No default or fallback producer inside the store's own module either."""
    assert _store_module_problems(_REPO) == []


def test_every_production_construction_site_names_the_blocking_task() -> None:
    """AC#3's "documented at the wiring site": the comment above each call."""
    sites = _store_construction_sites(_REPO)
    assert _PRODUCTION_SITES <= {rel for rel, _line in sites}, (
        f"positive control: the known construction sites moved: {sites}"
    )
    for rel, lineno in sites:
        lines = (_REPO / rel).read_text(encoding="utf-8").splitlines()
        above = "\n".join(lines[max(0, lineno - 9) : lineno - 1])
        assert "TASK-33628.4" in above and _PRODUCER in above, (
            f"{rel}:{lineno} builds a {_CLASS} without the comment saying why no "
            "Sync v2 producer is wired (TASK-33628.4)"
        )


def test_the_scan_sees_a_wired_producer(tmp_path: Path) -> None:
    """Negative control: each wiring shape the scan claims to see, it sees."""
    package = tmp_path / "tldw_chatbook" / "Chat"
    package.mkdir(parents=True)
    (package / "wired.py").write_text(
        "Store = ConsoleChatStore\n"
        "def build(producer, extra):\n"
        "    store = ConsoleChatStore(sync_v2_chat_producer=producer)\n"
        "    other = ConsoleChatStore(**extra)\n"
        "    store.sync_v2_chat_producer = producer\n"
        "    setattr(other, 'sync_v2_chat_producer', producer)\n"
        "    return Store(**{'sync_v2_chat_producer': producer})\n",
        encoding="utf-8",
    )
    assert _producer_wirings(tmp_path) == [
        f"tldw_chatbook/Chat/wired.py:3: {_PRODUCER}= keyword",
        f"tldw_chatbook/Chat/wired.py:4: ** into {_CLASS}",
        f"tldw_chatbook/Chat/wired.py:5: .{_PRODUCER} assigned",
        f"tldw_chatbook/Chat/wired.py:6: the string {_PRODUCER!r}",
        f"tldw_chatbook/Chat/wired.py:7: the string {_PRODUCER!r}",
    ]


def test_the_store_check_sees_a_default_producer(tmp_path: Path) -> None:
    """Negative control for the store-module check: a default, a fallback and
    a class-level value are each reported; the plain assignment is not."""
    store = tmp_path / _STORE
    store.parent.mkdir(parents=True)
    store.write_text(
        "class ConsoleChatStore:\n"
        "    sync_v2_chat_producer = None\n"
        "    def __init__(self, *, sync_v2_chat_producer=DEFAULT):\n"
        "        self.sync_v2_chat_producer = sync_v2_chat_producer\n"
        "        self.sync_v2_chat_producer = sync_v2_chat_producer or FALLBACK\n",
        encoding="utf-8",
    )
    assert _store_module_problems(tmp_path) == [
        f"{_STORE}:3: {_PRODUCER} defaults to non-None",
        f"{_STORE}:2: {_PRODUCER} rebound",
        f"{_STORE}:5: .{_PRODUCER} assigned",
    ]
