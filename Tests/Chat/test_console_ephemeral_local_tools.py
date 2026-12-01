"""TASK-43813 (ADR-367): local tools in a temporary chat follow an allowlist.

In a temporary chat a local tool runs only if it is on
``EPHEMERAL_ALLOWED_LOCAL_TOOLS``. Every other local tool, including one added
later, is refused with a reason, and a temporary run does not offer it.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import tldw_chatbook

import pytest

from tldw_chatbook.Agents import local_tool_provider as ltp
from tldw_chatbook.Agents.local_tool_provider import LocalApprovalEffect
from tldw_chatbook.Agents.session_todo_store import SessionTodoStore
from tldw_chatbook.Agents.tool_catalog import ToolCatalogRegistry
from tldw_chatbook.Chat import console_ordinary_tree
from tldw_chatbook.Chat.console_agent_bridge import _compose_run_registry_and_allowed
from tldw_chatbook.Chat.console_ephemeral import (
    EPHEMERAL_ALLOWED_LOCAL_TOOLS,
    EPHEMERAL_LOCAL_TOOL_REASON,
    EPHEMERAL_LOCAL_TOOL_REASONS,
    local_tool_blocked_reason,
    local_tools_view,
    tool_blocked_reason,
)
from tldw_chatbook.Tools.character_tool_service import (
    CharacterReadGuard,
    CharacterToolService,
)
from tldw_chatbook.Tools.kanban_tool_service import KanbanToolService

from Tests.Agents.test_local_tool_provider import ALLOW, make_provider

pytestmark = pytest.mark.bootstrap_profile

#: The only local tools that mutate something yet write nothing that outlives
#: the chat: this session's own in-memory todos.
IN_MEMORY_MUTATORS = frozenset({"todo_create", "todo_update"})


def _gates_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Turn every ``[tools]`` gate on without touching the real config."""
    monkeypatch.setattr(
        ltp,
        "get_cli_setting",
        lambda section, key, default=None: True if section == "tools" else default,
        raising=False,
    )


def _every_local_tool(tmp_path: Path) -> Any:
    """The real local provider with every optional service supplied."""
    return make_provider(
        root=tmp_path,
        state=ALLOW,
        todo_store=SessionTodoStore(),
        ask_user=lambda _questions: None,
        character_service=CharacterToolService(
            service_loader=lambda: None,
            runtime_source_loader=lambda: "local",
            read_guard=CharacterReadGuard(),
        ),
        kanban_service=KanbanToolService(lambda: None),
    )


#: The modules that construct ``LocalToolSpec`` objects. A spec declared in
#: either is a local tool, whatever services or gates it needs to be built.
SPEC_MODULES = ("Agents/local_tool_provider.py", "Agents/kanban_tool_specs.py")

#: The one local tool a plain provider never builds: it needs a project-index
#: scope per admitted root. The static scan covers it.
NEEDS_INDEX_SCOPES = frozenset({"fs_search_index"})


def _declared_local_tool_names() -> set[str]:
    """Every ``name=`` given to a ``LocalToolSpec(...)`` in the spec modules."""
    package = Path(tldw_chatbook.__file__).resolve().parent
    names: set[str] = set()
    for relative in SPEC_MODULES:
        source = (package / relative).read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.Call):
                continue
            if getattr(node.func, "id", "") != "LocalToolSpec":
                continue
            for keyword in node.keywords:
                if keyword.arg != "name":
                    continue
                if isinstance(keyword.value, ast.Constant):
                    names.add(keyword.value.value)
    return names


class _NeverStore:
    """A service factory that records any attempt to reach a store."""

    def __init__(self) -> None:
        self.reached: list[str] = []

    def __call__(self) -> Any:
        return self

    def __getattr__(self, name: str) -> Any:
        self.reached.append(name)
        raise RuntimeError(f"store reached: {name}")


class _OrdinarySpy:
    """Stands in for the light surface's ordinary tree and records bindings."""

    def __init__(self) -> None:
        self.bound_local: list[tuple[Any, tuple[str, ...]]] = []

    def check_local_sources(self) -> None:
        return None

    def bind_builtin_provider(self, provider: Any, names: tuple[str, ...]) -> None:
        return None

    def bind_local_provider(self, provider: Any, names: tuple[str, ...]) -> None:
        self.bound_local.append((provider, tuple(names)))


# -- the policy -----------------------------------------------------------------


def test_every_local_tool_is_either_allowed_or_refused_by_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The audit is total: every declared local tool, and what really gets built."""
    _gates_on(monkeypatch)
    catalog = {entry.name for entry in _every_local_tool(tmp_path).list_catalog()}
    allowed = set(EPHEMERAL_ALLOWED_LOCAL_TOOLS)
    refused = set(EPHEMERAL_LOCAL_TOOL_REASONS)
    declared = _declared_local_tool_names()

    assert not allowed & refused, "a local tool is both allowed and refused"
    # A spec declared in either module is classified, whatever it needs to be built.
    assert (allowed | refused) == declared, (
        f"unclassified local tools: {sorted(declared - allowed - refused)}",
        f"classified but not local tools: {sorted((allowed | refused) - declared)}",
    )
    # ... and the classification matches what a fully-loaded provider builds.
    assert declared - catalog == NEEDS_INDEX_SCOPES, sorted(declared - catalog)
    assert not catalog - declared
    for name, reason in EPHEMERAL_LOCAL_TOOL_REASONS.items():
        assert name in reason, (name, reason)
        assert "not available in a temporary chat" in reason, (name, reason)


def test_any_local_tool_that_mutates_is_refused_unless_it_is_a_todo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The audit's structural rule: a mutating tool is allowed only in memory."""
    _gates_on(monkeypatch)
    provider = _every_local_tool(tmp_path)
    mutating = {
        name
        for name, spec in provider._specs.items()
        if LocalApprovalEffect.MUTATES_LOCAL in spec.approval_effects
    }
    assert IN_MEMORY_MUTATORS <= mutating, "the audit's premise: todo tools mutate"
    assert not (mutating - IN_MEMORY_MUTATORS) & EPHEMERAL_ALLOWED_LOCAL_TOOLS
    assert (mutating - IN_MEMORY_MUTATORS) <= set(EPHEMERAL_LOCAL_TOOL_REASONS)
    assert IN_MEMORY_MUTATORS <= EPHEMERAL_ALLOWED_LOCAL_TOOLS


def test_an_unclassified_local_tool_is_refused_by_default() -> None:
    unknown = "a_local_tool_added_in_2027"
    assert unknown not in EPHEMERAL_ALLOWED_LOCAL_TOOLS
    assert unknown not in EPHEMERAL_LOCAL_TOOL_REASONS
    assert local_tool_blocked_reason(unknown, ephemeral=True) == (
        EPHEMERAL_LOCAL_TOOL_REASON.format(name=unknown)
    )
    refusal = EPHEMERAL_LOCAL_TOOL_REASON.format(name=unknown)
    assert "not available in a temporary chat" in refusal


def test_the_policy_applies_to_the_local_source_and_only_in_a_temporary_chat() -> None:
    for name in ("fs_read", "fs_write", "kanban_add_comment", "ask_user", "git_status"):
        assert tool_blocked_reason(name, source="local", ephemeral=False) is None, name
        assert local_tool_blocked_reason(name, ephemeral=False) is None, name

    assert tool_blocked_reason("fs_read", source="local", ephemeral=True) is None
    for name in ("fs_write", "git_status", "fs_search_index"):
        assert tool_blocked_reason(name, source="local", ephemeral=True) == (
            EPHEMERAL_LOCAL_TOOL_REASONS[name]
        ), name
    # Every other source keeps the default it had: refused wholesale.
    for source in ("skill", "mcp", None, "", "virtual_cli"):
        reason = tool_blocked_reason("fs_read", source=source, ephemeral=True)
        assert reason is not None, source


def test_each_refusal_names_what_the_tool_writes() -> None:
    expect = {
        "fs_write": "file",
        "fs_mkdir": "directory",
        "fs_edit": "file",
        "fs_patch": "file",
        "character_save": "character store",
        "kanban_add_comment": "Kanban board",
        "kanban_move_card": "Kanban board",
        "kanban_update_card": "Kanban board",
    }
    for name, phrase in expect.items():
        assert phrase in EPHEMERAL_LOCAL_TOOL_REASONS[name], (name, phrase)
    for name in EPHEMERAL_LOCAL_TOOL_REASONS:
        if name.startswith("watchlists_"):
            assert "Watchlists store" in EPHEMERAL_LOCAL_TOOL_REASONS[name], name


# -- enforcement ----------------------------------------------------------------


def test_a_temporary_registry_runs_allowed_local_tools_and_refuses_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _gates_on(monkeypatch)
    store = _NeverStore()
    provider = make_provider(
        root=tmp_path, state=ALLOW, kanban_service=KanbanToolService(store)
    )

    temporary = ToolCatalogRegistry(ephemeral=True)
    temporary.register_provider(provider)
    assert temporary.invoke_by_name("fs_list", {"path": "."}).ok is True
    # An allowed read reaches the store.
    read = temporary.invoke_by_name("kanban_get_card", {"card_id": 1})
    assert read.ok is False and "store reached: get_card" in read.error
    assert "get_card" in store.reached

    calls = {
        "kanban_add_comment": {"card_id": 1, "content": "x"},
        "fs_write": {"path": "x.txt", "content": "x"},
        "git_status": {"path": "."},
    }
    for name, args in calls.items():
        result = temporary.invoke_by_name(name, args)
        assert result.ok is False and result.outcome == "blocked", (name, result.error)
        assert result.error == EPHEMERAL_LOCAL_TOOL_REASONS[name]
    assert "create_comment" not in store.reached

    # The control: in a saved chat the same write reaches the store.
    saved = ToolCatalogRegistry(ephemeral=False)
    saved.register_provider(provider)
    control = saved.invoke_by_name("kanban_add_comment", {"card_id": 1, "content": "x"})
    assert control.ok is False and "store reached: create_comment" in control.error


def test_the_view_hides_refused_tools_only_for_a_temporary_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _gates_on(monkeypatch)
    provider = _every_local_tool(tmp_path)
    catalog = {entry.name for entry in provider.list_catalog()}

    view, names = local_tools_view(provider, ephemeral=False)
    assert view is provider and set(names) == catalog

    view, names = local_tools_view(provider, ephemeral=True)
    assert view is not provider
    assert set(names) == EPHEMERAL_ALLOWED_LOCAL_TOOLS & catalog
    assert {entry.name for entry in view.list_catalog()} == set(names)
    # The provider itself is untouched: a saved chat's composition is unchanged.
    assert {entry.name for entry in provider.list_catalog()} == catalog


def test_a_temporary_run_offers_only_the_local_tools_it_may_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _gates_on(monkeypatch)
    provider = _every_local_tool(tmp_path)
    catalog = {entry.name for entry in provider.list_catalog()}
    spy = _OrdinarySpy()
    monkeypatch.setattr(console_ordinary_tree, "current_ordinary_tree", lambda: spy)

    registry, allowed, _builtin, local_names = _compose_run_registry_and_allowed(
        {}, local_provider=provider, ephemeral=True
    )

    offered = set(local_names)
    assert offered == EPHEMERAL_ALLOWED_LOCAL_TOOLS & catalog
    assert {"fs_read", "ask_user", "kanban_get_card"} <= offered
    assert not offered & set(EPHEMERAL_LOCAL_TOOL_REASONS)
    assert not set(allowed) & set(EPHEMERAL_LOCAL_TOOL_REASONS)
    assert {e.name for e in registry.list_catalog() if e.source == "local"} == offered
    # The ordinary tree validates the real composition and rejects any view of
    # it, so it must be handed the provider itself, with the offered names.
    assert [(p is provider, n) for p, n in spy.bound_local] == [(True, local_names)]

    spy.bound_local.clear()
    _registry, _allowed, _builtin, local_names = _compose_run_registry_and_allowed(
        {}, local_provider=provider, ephemeral=False
    )
    assert set(local_names) == catalog
    assert [(p is provider, n) for p, n in spy.bound_local] == [(True, local_names)]
