"""No Sync v2 producer reaches a Console chat store until TASK-33628.4 decides.

TASK-33628.4 AC#3. ``ConsoleChatStore`` takes a ``sync_v2_chat_producer`` and
``Sync_Interop.ChatSyncV2OutboxProducer`` exists, but no production code hands
one to a store. That is what keeps Console Delete then Undo correct today:
both stay local. With a producer wired, every Undo reaches tldw_server as a
``delete_update_conflict``: a queued upsert never supersedes a queued
tombstone, and the server's ``chat.message`` accepts only append and
tombstone. Wiring one waits on that task's open design choice -- a versioned
server-side undelete, or holding a delete's tombstone until its Undo window
closes. The construction site in ``Chat/console_runtime.py`` says so, and
this test makes the rule loud.

The PR that settles TASK-33628.4 and wires the producer rewrites this test
in the same change. Stdlib and AST only: nothing here imports the package.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_PACKAGE = _REPO / "tldw_chatbook"
_STORE = "tldw_chatbook/Chat/console_chat_store.py"
_RUNTIME = "tldw_chatbook/Chat/console_runtime.py"
_PRODUCER = "sync_v2_chat_producer"

pytestmark = pytest.mark.unit


def _rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _producer_wirings(root: Path) -> list[str]:
    """Every place outside the store's own module that sets its producer.

    A ``sync_v2_chat_producer=`` keyword on any call, a ``**`` unpacking
    into ``ConsoleChatStore(...)`` (it could carry the keyword unseen), an
    assignment to ``<x>.sync_v2_chat_producer``, or a ``setattr`` naming it.
    """
    found: list[tuple[str, int, str]] = []
    for path in sorted((root / "tldw_chatbook").rglob("*.py")):
        rel = _rel(path, root)
        if rel == _STORE:
            continue
        source = path.read_text(encoding="utf-8")
        if _PRODUCER not in source and "ConsoleChatStore(" not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Call):
                func = node.func
                name = (
                    func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
                )
                for keyword in node.keywords:
                    if keyword.arg == _PRODUCER:
                        found.append((rel, node.lineno, f"{_PRODUCER}= keyword"))
                    elif keyword.arg is None and name == "ConsoleChatStore":
                        found.append((rel, node.lineno, "** into ConsoleChatStore"))
                if (
                    name == "setattr"
                    and len(node.args) >= 2
                    and isinstance(node.args[1], ast.Constant)
                    and node.args[1].value == _PRODUCER
                ):
                    found.append((rel, node.lineno, f"setattr {_PRODUCER}"))
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                for target in targets:
                    for leaf in ast.walk(target):
                        if isinstance(leaf, ast.Attribute) and leaf.attr == _PRODUCER:
                            found.append((rel, node.lineno, f".{_PRODUCER} assigned"))
    return [f"{rel}:{line}: {what}" for rel, line, what in sorted(found)]


def _store_construction_lines(root: Path, rel: str) -> list[int]:
    tree = ast.parse((root / rel).read_text(encoding="utf-8"))
    return [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (
            getattr(node.func, "id", None) == "ConsoleChatStore"
            or getattr(node.func, "attr", None) == "ConsoleChatStore"
        )
    ]


def test_no_production_code_wires_a_sync_v2_producer_into_a_console_store() -> None:
    """TASK-33628.4: Delete then Undo would conflict on the server once wired."""
    assert _producer_wirings(_REPO) == [], (
        "A Sync v2 producer is wired to a Console chat store. That is blocked on "
        "TASK-33628.4: with a producer, every Console Delete then Undo becomes a "
        "server delete_update_conflict. Settle its design choice (a versioned "
        "chat-message undelete, or holding the tombstone until Undo expires) "
        "first, then rewrite this test in the same change."
    )


def test_the_runtime_construction_site_names_the_blocking_task() -> None:
    """AC#3's "documented at the wiring site": the comment above the call."""
    lines = (_REPO / _RUNTIME).read_text(encoding="utf-8").splitlines()
    sites = _store_construction_lines(_REPO, _RUNTIME)
    assert sites, f"positive control: {_RUNTIME} no longer builds a ConsoleChatStore"
    for lineno in sites:
        above = "\n".join(lines[max(0, lineno - 9) : lineno - 1])
        assert "TASK-33628.4" in above and _PRODUCER in above, (
            f"{_RUNTIME}:{lineno} builds a ConsoleChatStore without the comment "
            "saying why no Sync v2 producer is wired (TASK-33628.4)"
        )


def test_the_store_still_takes_the_producer_this_test_guards() -> None:
    """Positive control: a renamed parameter would make the scan vacuous."""
    tree = ast.parse((_REPO / _STORE).read_text(encoding="utf-8"))
    store = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "ConsoleChatStore"
    )
    init = next(
        node
        for node in store.body
        if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    )
    assert _PRODUCER in {arg.arg for arg in init.args.kwonlyargs}


def test_the_scan_sees_a_wired_producer(tmp_path: Path) -> None:
    """Negative control: each wiring shape the scan claims to see, it sees."""
    package = tmp_path / "tldw_chatbook" / "Chat"
    package.mkdir(parents=True)
    (package / "wired.py").write_text(
        "def build(producer, extra):\n"
        "    store = ConsoleChatStore(sync_v2_chat_producer=producer)\n"
        "    other = ConsoleChatStore(**extra)\n"
        "    store.sync_v2_chat_producer = producer\n"
        "    setattr(other, 'sync_v2_chat_producer', producer)\n",
        encoding="utf-8",
    )
    assert _producer_wirings(tmp_path) == [
        f"tldw_chatbook/Chat/wired.py:2: {_PRODUCER}= keyword",
        "tldw_chatbook/Chat/wired.py:3: ** into ConsoleChatStore",
        f"tldw_chatbook/Chat/wired.py:4: .{_PRODUCER} assigned",
        f"tldw_chatbook/Chat/wired.py:5: setattr {_PRODUCER}",
    ]
