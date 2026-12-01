"""TASK-43781: local Kanban agent tools -- gate, round-trip, approval, caps."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from tldw_chatbook.Agents import local_tool_provider as ltp
from tldw_chatbook.Agents.kanban_tool_specs import (
    KANBAN_READ_TOOL_COUNT,
    KANBAN_TOOL_NAMES,
    KANBAN_TOOLS_GATE_KEY,
)
from tldw_chatbook.Agents.local_tool_provider import LocalToolExposure
from tldw_chatbook.Agents.run_tool_policy import (
    PERSONA_POLICY_CALL_CAP_REFUSAL,
    RunToolPolicy,
)
from tldw_chatbook.Agents.tool_catalog import ToolCatalogRegistry
from tldw_chatbook.Chat.console_ephemeral import EPHEMERAL_LOCAL_TOOL_REASONS
from tldw_chatbook.Kanban_Interop.local_kanban_service import (
    LOCAL_KANBAN_OPERATION_ACTION_IDS,
    LocalKanbanService,
)
from tldw_chatbook.Tools.kanban_tool_service import KanbanToolService

from Tests.Agents.test_local_tool_provider import ALLOW, ASK, make_provider

READS = KANBAN_TOOL_NAMES[:KANBAN_READ_TOOL_COUNT]


def call(service: KanbanToolService, method: str, args: dict[str, Any]) -> Any:
    """Handlers return JSON text (the LocalToolSpec contract); decode it."""
    return json.loads(getattr(service, method)(args))

WRITES = KANBAN_TOOL_NAMES[KANBAN_READ_TOOL_COUNT:]


@pytest.fixture
def gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never touch the real config loader; only the Kanban gate is ever on."""
    monkeypatch.setattr(
        ltp, "get_cli_setting",
        lambda s, k, d=None: d if k != KANBAN_TOOLS_GATE_KEY else True,
        raising=False,
    )


def _store(tmp_path: Path) -> tuple[LocalKanbanService, dict[str, int]]:
    service = LocalKanbanService(db_path=tmp_path / "kanban.db")

    async def seed() -> dict[str, int]:
        board = await service.create_board({"name": "Sensei", "client_id": "b"})
        made = {}
        for name in ("To Do", "Doing", "Done"):
            row = await service.create_list(int(board["id"]), {"name": name, "client_id": name})
            made[name] = int(row["id"])
        card = await service.create_card(
            made["To Do"],
            {"title": "Fix parser", "description": "Edge case", "priority": "high",
             "client_id": "c", "metadata": {"owner_note": "keep me"}},
        )
        return {
            "board": int(board["id"]), "todo": made["To Do"], "doing": made["Doing"],
            "done": made["Done"], "card": int(card["id"]),
        }

    return service, asyncio.run(seed())


def test_gate_off_by_default_and_the_service_is_never_built(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ltp, "get_cli_setting", lambda s, k, d=None: d, raising=False)
    built = False

    def factory() -> Any:
        nonlocal built
        built = True
        return None

    names = {e.name for e in make_provider(root=tmp_path, kanban_service=KanbanToolService(factory)).list_catalog()}
    assert KANBAN_TOOL_NAMES and not (set(KANBAN_TOOL_NAMES) & names)
    assert built is False  # lazy: nothing is constructed until a Kanban tool is called


def test_registered_only_when_service_and_gate_are_present(tmp_path: Path, gate: None) -> None:
    service, _ = _store(tmp_path)
    alone = {e.name for e in make_provider(root=tmp_path).list_catalog()}
    assert not (set(KANBAN_TOOL_NAMES) & alone)
    names = {e.name for e in make_provider(root=tmp_path, kanban_service=KanbanToolService(lambda: service)).list_catalog()}
    assert set(KANBAN_TOOL_NAMES) <= names


def test_specs_follow_the_console_only_and_mutates_contract(tmp_path: Path, gate: None) -> None:
    service, _ = _store(tmp_path)
    provider = make_provider(root=tmp_path, kanban_service=KanbanToolService(lambda: service))
    for name in READS:
        spec = provider._specs[name]
        assert spec.exposure is LocalToolExposure.CONSOLE_ONLY and spec.tags == ()
    for name in WRITES:
        spec = provider._specs[name]
        assert spec.exposure is LocalToolExposure.CONSOLE_ONLY
        assert spec.tags == ("mutates",)
        assert provider.hub_tool_for(name).tags == ("mutates",)


def test_a_temporary_chat_runs_the_kanban_reads_and_refuses_the_writers(
    tmp_path: Path, gate: None
) -> None:
    """In a temporary chat the Kanban reads run and the three writers do not.

    ADR-367 judges local tools by name against an allowlist. The reads are on
    it; the writers are refused before the store is touched, each with a reason
    that names the board. A saved-chat control shows the writer does reach the
    store outside a temporary chat.
    """
    reached: list[str] = []

    class _Never:
        def __getattr__(self, name: str) -> Any:
            reached.append(name)
            raise RuntimeError(f"store reached: {name}")

    provider = make_provider(
        root=tmp_path, state=ALLOW, kanban_service=KanbanToolService(lambda: _Never())
    )
    reads = {
        "kanban_list_boards": {},
        "kanban_list_cards": {"board_id": 1},
        "kanban_get_card": {"card_id": 1},
    }
    writes = {
        "kanban_move_card": {"card_id": 1, "target_list_id": 1},
        "kanban_update_card": {"card_id": 1, "title": "x"},
        "kanban_add_comment": {"card_id": 1, "content": "x"},
    }
    temporary = ToolCatalogRegistry(ephemeral=True)
    temporary.register_provider(provider)
    for name, args in reads.items():
        result = temporary.invoke_by_name(name, args)
        assert "store reached" in result.error, (name, result.error)
        assert result.outcome is None, (name, result.error)
    for name, args in writes.items():
        result = temporary.invoke_by_name(name, args)
        assert result.ok is False and result.outcome == "blocked", (name, result.error)
        assert result.error == EPHEMERAL_LOCAL_TOOL_REASONS[name]
    assert not set(reached) & {"move_card", "update_card", "create_comment"}

    saved = ToolCatalogRegistry(ephemeral=False)
    saved.register_provider(provider)
    control = saved.invoke_by_name("kanban_add_comment", {"card_id": 1, "content": "x"})
    assert control.ok is False and "store reached: create_comment" in control.error


def test_round_trip_against_a_real_store(tmp_path: Path, gate: None) -> None:
    service, ids = _store(tmp_path)
    tools = KanbanToolService(lambda: service)

    assert [b["name"] for b in call(tools, "list_boards", {})["boards"]] == ["Sensei"]

    listed = call(tools, "list_cards", {"board_id": ids["board"]})
    assert [column["name"] for column in listed["lists"]] == ["To Do", "Doing", "Done"]
    assert [c["id"] for c in listed["cards"]] == [ids["card"]]

    card = call(tools, "get_card", {"card_id": ids["card"]})
    version = int(card["version"])

    updated = call(
        tools,
        "update_card",
        {
            "card_id": ids["card"],
            "description": "Plan added",
            "metadata": {**card["metadata"], "assigned_persona_id": "p1"},
            "expected_version": version,
        },
    )
    assert updated["description"] == "Plan added"
    # metadata replaces the whole dict, so an unrelated key must be carried by the caller
    assert updated["metadata"] == {"owner_note": "keep me", "assigned_persona_id": "p1"}

    with pytest.raises(Exception):  # noqa: B017 - the store's own conflict type is its business
        call(tools, "update_card", {"card_id": ids["card"], "title": "Stale", "expected_version": version})
    assert call(tools, "get_card", {"card_id": ids["card"]})["title"] == "Fix parser"

    for target in ("doing", "done"):
        moved = call(tools, "move_card", {"card_id": ids["card"], "target_list_id": ids[target]})
        assert int(moved["list_id"]) == ids[target]

    comment = call(tools, "add_comment", {"card_id": ids["card"], "content": "  Verified with pytest. "})
    assert comment["content"] == "Verified with pytest."


@pytest.mark.parametrize(
    ("method", "args"),
    [
        ("list_cards", {"board_id": 0}),
        ("list_cards", {"board_id": True}),
        ("get_card", {"card_id": "1"}),
        ("move_card", {"card_id": 1}),
        ("move_card", {"card_id": 1, "target_list_id": 2, "position": -1}),
        ("update_card", {"card_id": 1}),
        ("add_comment", {"card_id": 1, "content": "   "}),
    ],
)
def test_bad_arguments_are_refused_before_the_store_is_touched(tmp_path: Path, method: str, args: dict[str, Any]) -> None:
    calls: list[str] = []

    class _Never:
        def __getattr__(self, name: str) -> Any:
            calls.append(name)
            raise AssertionError(f"store reached: {name}")

    with pytest.raises(ValueError):
        getattr(KanbanToolService(lambda: _Never()), method)(args)
    assert calls == []


def test_runs_from_inside_a_running_event_loop(tmp_path: Path) -> None:
    service, _ = _store(tmp_path)
    tools = KanbanToolService(lambda: service)

    async def main() -> dict[str, Any]:
        return json.loads(tools.list_boards({}))  # a loop is running on this thread

    assert [b["name"] for b in asyncio.run(main())["boards"]] == ["Sensei"]


def test_writes_ask_by_default_and_a_refusal_leaves_the_card_alone(tmp_path: Path, gate: None) -> None:
    service, ids = _store(tmp_path)
    tools = KanbanToolService(lambda: service)
    asked: list[dict[str, Any]] = []

    def refuse(pending: Any) -> dict[str, str]:
        asked.append(pending)
        return {"kanban_move_card": "deny"}

    provider = make_provider(
        root=tmp_path, state=ASK, approval_callback=refuse,
        kanban_service=KanbanToolService(lambda: service),
    )
    result = provider.invoke("kanban_move_card", {"card_id": ids["card"], "target_list_id": ids["doing"]})
    assert result.ok is False and result.approval_decision == "denied"
    assert call(tools, "get_card", {"card_id": ids["card"]})["list_id"] == ids["todo"]

    def approve(_pending: Any) -> dict[str, str]:
        return {"kanban_move_card": "approve_once"}

    provider = make_provider(
        root=tmp_path, state=ASK, approval_callback=approve,
        kanban_service=KanbanToolService(lambda: service),
    )
    result = provider.invoke("kanban_move_card", {"card_id": ids["card"], "target_list_id": ids["doing"]})
    assert result.ok is True, result.error
    assert call(tools, "get_card", {"card_id": ids["card"]})["list_id"] == ids["doing"]


def test_reads_follow_the_same_permission_model_as_every_local_tool(
    tmp_path: Path, gate: None
) -> None:
    """Local tools have no read exemption: under ``ask`` a read asks too, and
    under ``allow`` it runs without an approval card (the default-config
    contract: "every call still uses MCP Ask/Allow/Off permissions")."""
    service, ids = _store(tmp_path)
    escalations: list[Any] = []

    def record(pending: Any) -> dict[str, str]:
        escalations.append(pending)
        return {}

    provider = make_provider(
        root=tmp_path, state=ASK, approval_callback=record,
        kanban_service=KanbanToolService(lambda: service),
    )
    assert provider.invoke("kanban_get_card", {"card_id": ids["card"]}).ok is False
    assert len(escalations) == 1

    provider = make_provider(
        root=tmp_path, state=ALLOW, approval_callback=record,
        kanban_service=KanbanToolService(lambda: service),
    )
    result = provider.invoke("kanban_get_card", {"card_id": ids["card"]})
    assert result.ok is True, result.error
    assert json.loads(result.content)["id"] == ids["card"]
    assert len(escalations) == 1  # nothing new was asked


def test_store_policy_denial_surfaces_as_a_failed_tool(tmp_path: Path, gate: None) -> None:
    """``kanban.*.local`` policy is the store's own gate; the tool must not bypass it."""
    from tldw_chatbook.runtime_policy.types import PolicyDeniedError

    denied = {LOCAL_KANBAN_OPERATION_ACTION_IDS["move_card"]}
    seen: list[str] = []

    class _Policy:
        def require_allowed(self, *, action_id: str) -> None:
            seen.append(action_id)
            if action_id in denied:
                raise PolicyDeniedError(
                    action_id=action_id,
                    reason_code="authority_denied",
                    user_message="Moving cards is disabled by policy",
                    effective_source="user",
                    authority_owner="test",
                )

    enforcer = _Policy()
    seeded = LocalKanbanService(db_path=tmp_path / "kanban.db", policy_enforcer=enforcer)
    ids = asyncio.run(_seed_ids(seeded))
    tools = KanbanToolService(lambda: seeded)
    with pytest.raises(PolicyDeniedError):
        tools.move_card({"card_id": ids["card"], "target_list_id": ids["doing"]})
    assert LOCAL_KANBAN_OPERATION_ACTION_IDS["move_card"] in seen
    # Reads still work under the same policy: only the move is denied.
    assert call(tools, "get_card", {"card_id": ids["card"]})["list_id"] == ids["todo"]


async def _seed_ids(service: LocalKanbanService) -> dict[str, int]:
    board = int((await service.create_board({"name": "Policy", "client_id": "b"}))["id"])
    lists = {
        name: int((await service.create_list(board, {"name": name, "client_id": name}))["id"])
        for name in ("To Do", "Doing")
    }
    card = int(
        (await service.create_card(lists["To Do"], {"title": "Gated", "client_id": "c"}))["id"]
    )
    return {"card": card, "todo": lists["To Do"], "doing": lists["Doing"]}


def test_persona_call_cap_applies_through_the_registry(tmp_path: Path, gate: None) -> None:
    """The per-run cap is enforced at the registry's one dispatch point, so it covers these tools too."""
    service, ids = _store(tmp_path)
    provider = make_provider(
        root=tmp_path, state=ALLOW, kanban_service=KanbanToolService(lambda: service),
    )
    registry = ToolCatalogRegistry()
    registry.register_provider(provider)
    registry.set_run_tool_policy(RunToolPolicy({"kanban_add_comment": 1}))

    first = registry.invoke_by_name("kanban_add_comment", {"card_id": ids["card"], "content": "one"})
    second = registry.invoke_by_name("kanban_add_comment", {"card_id": ids["card"], "content": "two"})
    assert first.ok is True, first.error
    assert json.loads(first.content)["content"] == "one"
    assert second.ok is False
    assert second.error == PERSONA_POLICY_CALL_CAP_REFUSAL.format(name="kanban_add_comment")
