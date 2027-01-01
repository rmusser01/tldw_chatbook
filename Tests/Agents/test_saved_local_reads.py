"""Exact local fs_read permission boundaries (TASK-45672)."""

import os
from dataclasses import replace

import pytest

from tldw_chatbook.Agents.local_tool_provider import (
    LocalToolProvider,
    RunAdmittedWorkspaceRoot,
)
from tldw_chatbook.Agents.run_context import use_run_id, use_tool_call_id
from tldw_chatbook.MCP.permission_store import EffectiveToolState

pytestmark = pytest.mark.bootstrap_profile


@pytest.fixture
def local_folder(tmp_path):
    root = tmp_path.resolve() / "project"
    root.mkdir()
    (root / "docs").mkdir()
    (root / "docs/setup.md").write_text("hello\n" * 55)
    info = root.stat()
    return RunAdmittedWorkspaceRoot(
        workspace_id="ws1",
        binding_id="folder1",
        alias="project",
        root=root,
        locator_fingerprint="locator",
        root_identity=((str(root), info.st_dev, info.st_ino, info.st_mode),),
        allow_write=False,
        guard=lambda write: not write,
    )


@pytest.fixture
def folder(local_folder):
    if not hasattr(os, "O_NOFOLLOW") or os.open not in os.supports_dir_fd:
        pytest.skip("This case requires direct reads through pinned directories")
    return local_folder


def provider(folder, tmp_path, *, profile="default", **kwargs):
    from tldw_chatbook.Agents.saved_local_reads import ReadApprovals

    kwargs.setdefault(
        "resolve_state",
        lambda _: EffectiveToolState(state="ask", origin="global_default"),
    )
    return LocalToolProvider(
        workspace_root=folder.root,
        admitted_roots=(folder,),
        read_approvals=ReadApprovals(tmp_path.resolve() / "reads.json", profile),
        **kwargs,
    )


def read(first=1, last=40, path="docs/setup.md"):
    return dict(
        path=path, offset=first, **({} if last is None else {"limit": last - first + 1})
    )


def gate(p, args):
    return p.pending_gate_for("fs_read", args, call_id="call", run_id="run")


def test_without_directory_pinning_uses_ordinary_approval(
    local_folder, tmp_path, monkeypatch
):
    from tldw_chatbook.Agents.run_context import use_read_destination

    p = provider(local_folder, tmp_path)
    with use_read_destination(("openai", "https://example.org/v1")):
        monkeypatch.setattr(os, "supports_dir_fd", os.supports_dir_fd - {os.open})
        row = gate(p, read())
        assert "approve_once" in row.options
        assert "remember_read" not in row.options
        assert row.read_request is None


def test_review_and_execute_saved_range(folder, tmp_path):
    p = provider(folder, tmp_path)
    from tldw_chatbook.Agents.run_context import use_read_destination

    with (
        use_run_id("run"),
        use_tool_call_id("call"),
        use_read_destination(("openai", "https://example.org/v1")),
    ):
        row = gate(p, read())
        assert "remember_read" in row.options
        p.apply_read_decisions("run", [row], {"call": "remember_read"})
        assert p.invoke("fs_read", read()).ok
        (folder.root / "docs/setup.md").unlink()
        (folder.root / "docs/setup.md").write_text("replacement\n" * 55)
        assert gate(p, read(12, 18, "./docs/setup.md")) is None
        result = p.invoke("fs_read", read(12, 18))
        assert result.ok and "replacement" in result.content
        assert "Saved approval used" in result.read_approval_details
        assert "Saved approval used" not in result.content
        assert gate(p, read(30, 50)) is not None
        assert gate(p, read(1, None)) is not None


def test_union_holes_expiry_and_revocation(folder, tmp_path):
    from tldw_chatbook.Agents.run_context import use_read_destination
    from tldw_chatbook.Agents.saved_local_reads import ReadApprovals

    p = provider(folder, tmp_path)
    store = p._read_approvals
    with use_read_destination(("openai", "https://example.org/v1")):
        first = gate(p, read(1, 20)).read_request
        second = gate(p, read(22, 40)).read_request
        store.remember(first)
        store.remember(second)
        assert gate(p, read(1, 40))
        gap = gate(p, read(21, 21)).read_request
        store.remember(gap)
        assert not gate(p, read(1, 40))
        assert gate(p, read(1, None))
        reopened = ReadApprovals(store.path, "default")
        grants = reopened.list_grants()
        assert len(grants) == 3
        assert not reopened.coverage(first, now=grants[0].expires)
        reopened.remove(grants[2].id)
        assert gate(p, read(1, 40))
        store.remember(gate(p, read(21, None)).read_request)
        assert not gate(p, read(1, None))
        assert gate(provider(folder, tmp_path, profile="strict"), read())
        assert gate(provider(replace(folder, workspace_id="other"), tmp_path), read())
        assert gate(provider(replace(folder, binding_id="other"), tmp_path), read())
        with use_read_destination(("openai", "https://example.org/v2")):
            assert gate(p, read())
        with use_read_destination(("other", "https://example.org/v1")):
            assert gate(p, read())


def test_symlinks_exclusions_and_mandatory_confirmation(folder, tmp_path):
    from tldw_chatbook.Agents.run_context import use_read_destination

    p = provider(folder, tmp_path)
    path = folder.root / "docs/setup.md"
    with use_read_destination(("openai", "https://example.org/v1")):
        p._read_approvals.remember(gate(p, read()).read_request)
        for state in (
            EffectiveToolState("ask", "persona_policy"),
            EffectiveToolState("ask", "global_default", risk_floored=True),
        ):
            guarded = provider(folder, tmp_path, resolve_state=lambda _, s=state: s)
            assert "remember_read" not in gate(guarded, read()).options
            assert not guarded.invoke("fs_read", read()).ok
        assert (
            not provider(folder, tmp_path, kill_switch=lambda: True)
            .invoke("fs_read", read())
            .ok
        )
        assert (
            not provider(
                folder,
                tmp_path,
                resolve_state=lambda _: EffectiveToolState("deny", "tool_override"),
            )
            .invoke("fs_read", read())
            .ok
        )
        excluded = provider(
            replace(folder, exclusions_provider=lambda: (path,)), tmp_path
        )
        assert "remember_read" not in gate(excluded, read()).options
        path.rename(path.with_name("other"))
        path.symlink_to("other")
        assert "remember_read" not in gate(p, read()).options
        assert not p.invoke("fs_read", read()).ok
        path.unlink()
        path.with_name("other").rename(path)
        path.parent.rename(folder.root / "renamed")
        path.parent.symlink_to("renamed")
        assert "remember_read" not in gate(p, read()).options


def test_card_is_individual_and_explains_scope(folder, tmp_path):
    from tldw_chatbook.Agents.run_context import use_read_destination
    from tldw_chatbook.Chat.approval_presentation import (
        capture_approval_view,
        profile_authority,
        scope_copy,
    )
    from tldw_chatbook.Widgets.Chat_Widgets.chat_approval_card import _options_for_row
    from tldw_chatbook.UI.Console_Modules.approval_controls import ApprovalDraft

    p = provider(
        folder,
        tmp_path,
        presentation_authority=profile_authority("local", "default", "folder1", "call"),
    )
    with use_read_destination(("openai", "https://example.org/v1")):
        call = gate(p, read(12, None))

        def view(*rows):
            return capture_approval_view(
                rows, round_id="1", session_id="s", run_id="run", revision=1
            )

        single = view(call)
        row = single.rows[0]
        assert ("Remember this read", "remember_read") in _options_for_row(
            {"_captured_options": row.legal_decisions}
        )
        notice = scope_copy(row, "remember_read")
        for value in (
            "ws1",
            "folder1",
            "docs/setup.md",
            "12 to end",
            "added later",
            "later edits",
            "regular files",
            "Helpers",
            "confirmation",
            "openai",
            "https://example.org/v1",
        ):
            assert value in notice
        assert "remember_read" not in view(call, call).rows[0].legal_decisions
        draft = ApprovalDraft(single)
        draft.stage("call", "remember_read", deliberate=True)
        assert "Remember this read" in draft.summary(compact=True)
        assert draft.submit_map() == {"call": "remember_read"}


def test_decline_overrides_saved_ranges_and_does_not_cross_runs(folder, tmp_path):
    from tldw_chatbook.Agents.run_context import use_read_destination

    p = provider(folder, tmp_path)
    with use_read_destination(("openai", "https://example.org/v1")), use_run_id("run"):
        p._read_approvals.remember(gate(p, read()).read_request)
        p.apply_read_decisions("run", [gate(p, read(30, 50))], {"call": "deny"})
        assert not p.invoke("fs_read", read(31, 33)).ok
        assert p.invoke("fs_read", read(10, 15)).ok
        with use_run_id("helper"):
            assert p.invoke("fs_read", read(31, 33)).ok
        with p.stamp_scope("run"):
            assert p.invoke("fs_read", read(31, 33)).ok
        assert not p.invoke("fs_read", read(31, 33)).ok


def test_real_batch_never_shares_a_read_decision(folder, tmp_path):
    from tldw_chatbook.Agents.agent_models import ToolCall
    from tldw_chatbook.Agents.run_context import use_read_destination
    from tldw_chatbook.Chat.console_chat_controller import build_local_review_hook
    from tldw_chatbook.Chat.approval_presentation import profile_authority

    p = provider(
        folder,
        tmp_path,
        presentation_authority=profile_authority("local", "default", "folder1", "call"),
    )
    answers = {"a": "remember_read", "b": "approve_once"}
    hook = build_local_review_hook(p, lambda rows: dict(answers))
    calls = [
        ToolCall(name="fs_read", args=read(1, 10), call_id="a"),
        ToolCall(name="fs_read", args=read(11, 20), call_id="b"),
    ]
    with use_run_id("run"), use_read_destination(("openai", "https://example.org/v1")):
        hook(calls, "run")
        for call in calls:
            with use_tool_call_id(call.call_id):
                assert p.invoke(call.name, call.args).ok
        assert gate(p, read(1, 10)) is None
        assert gate(p, read(11, 20))
        answers.update(b="deny")
        hook(calls, "run")
        with use_tool_call_id("a"):
            assert p.invoke("fs_read", read(1, 10)).ok
        with use_tool_call_id("b"):
            assert not p.invoke("fs_read", read(11, 20)).ok
        assert len(p._read_approvals.list_grants()) == 1


@pytest.mark.asyncio
async def test_saved_details_are_disclosed_on_the_tool_row_only():
    from textual.app import App
    from textual.widgets import Button
    from tldw_chatbook.Constants import TAB_SETTINGS
    from tldw_chatbook.Widgets.Console.console_transcript import ConsoleTranscript

    from tldw_chatbook.Agents.agent_models import AgentStep
    from tldw_chatbook.Chat.console_chat_models import ConsoleActivityPresentation
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_tool_activity import (
        ConsoleToolActivity,
        format_tool_activity_detail,
    )

    store = ConsoleChatStore()
    session = store.ensure_session()
    activity = ConsoleToolActivity(store, session.id)
    activity.observe(
        AgentStep(index=1, kind="tool_proposed", tool_name="fs_read", call_id="a"), 1
    )
    activity.complete(
        AgentStep(
            index=2,
            kind="tool_result",
            tool_name="fs_read",
            call_id="a",
            result="data",
            read_approval_details="Saved approval used · Requested lines 12–18",
        ),
        ConsoleActivityPresentation("tool", "fs_read", "done"),
        "⚙ fs_read → data",
        None,
        record_trajectory=True,
    )
    row = store.messages_for_session(session.id)[-1]
    assert "Requested lines 12–18" in format_tool_activity_detail(
        row, row.activity_presentation
    )
    assert "Requested lines" not in row.content

    transcript = ConsoleTranscript()
    transcript._expanded_tool_output_ids.add(row.id)
    disclosure = transcript._build_activity_disclosure(row, ())
    assert "Saved approval used" in str(disclosure.feedback_notice.render())
    destinations = []

    class TestApp(App):
        def compose(self):
            yield disclosure

        def on_navigate_to_screen(self, event):
            destinations.append((event.screen_name, event.screen_context))

    async with TestApp().run_test() as pilot:
        button = next(
            b for b in disclosure.query(Button) if b.name == "manage-read-approvals"
        )
        button.press()
        await pilot.pause()
        assert destinations == [
            (TAB_SETTINGS, {"category": "tools", "mode": "permissions"})
        ]


@pytest.mark.asyncio
async def test_settings_shows_paused_reads_and_removes_only_selected_grant(
    folder, tmp_path
):
    import asyncio
    from types import SimpleNamespace
    from textual.app import App
    from textual.widgets import Button, Static
    from tldw_chatbook.Agents.run_context import use_read_destination
    from tldw_chatbook.Agents.saved_local_reads import ReadApprovals
    from tldw_chatbook.UI.MCP_Modules.mcp_permissions_mode import MCPPermissionsMode
    from tldw_chatbook.UI.MCP_Modules.mcp_workbench import MCPWorkbench
    from tldw_chatbook.UI.MCP_Modules.read_approval_list import ReadApprovalList

    service = SimpleNamespace(
        permission_store=SimpleNamespace(path=tmp_path.resolve() / "permissions.json")
    )
    store = ReadApprovals.for_service(service)
    p = provider(folder, tmp_path)
    with use_read_destination(("openai", "https://example.org/v1")):
        store.remember(gate(p, read()).read_request)
        store.remember(gate(p, read(41, 44)).read_request)
    payload = {"profiles": {"default": {"global_default": "deny"}}}

    refreshed = asyncio.Event()

    class TestApp(App):
        _pruning = _closing = False

        def compose(self):
            yield MCPPermissionsMode()

        def _service(self):
            return service

        async def _sync_permissions_mode(self):
            await self.query_one(ReadApprovalList).show_read_approvals(
                store.settings_rows(payload, False)
            )
            refreshed.set()

        on_mcp_permissions_mode_read_approval_removal_requested = (
            MCPWorkbench.on_mcp_permissions_mode_read_approval_removal_requested
        )

    app = TestApp()
    async with app.run_test(size=(120, 55)) as pilot:
        await app._sync_permissions_mode()
        await pilot.pause()
        slot = app.query_one("#mcp-perm-read-approvals")
        text = " ".join(str(label.content) for label in slot.query(Static))
        for phrase in (
            "Paused",
            "Ask",
            "future reads",
            "1–40",
            "41–44",
            "https://example.org/v1",
        ):
            assert phrase in text
        refreshed.clear()
        slot.query(Button).first().press()
        await asyncio.wait_for(refreshed.wait(), timeout=10)
        assert [grant.request.first for grant in store.list_grants()] == [41]
        assert len(slot.query(Button)) == 1


def test_direct_worker_does_not_follow_parent_swapped_after_review(folder):
    from pathlib import Path
    from tldw_chatbook.Tools.local_tool_impls import LocalToolError, _read_relative_file

    path = folder.root / "docs"
    path.rename(folder.root / "other")
    path.symlink_to("other")
    with pytest.raises((OSError, LocalToolError)):
        _read_relative_file(
            Path("docs/setup.md"),
            workspace=folder.root,
            offset=1,
            limit=40,
            sensitive_exclusions=(),
            direct_read=True,
        )


def test_saved_read_uses_only_worker_bytes_for_write_guard(
    folder, tmp_path, monkeypatch
):
    from tldw_chatbook.Agents.run_context import use_read_destination
    from tldw_chatbook.Tools import local_tool_impls

    p = provider(folder, tmp_path)

    def forbid_parent_read(*args, **kwargs):
        pytest.fail("parent must not reopen the approved file")

    with (
        use_run_id("run"),
        use_tool_call_id("call"),
        use_read_destination(("openai", "https://example.org/v1")),
    ):
        p._read_approvals.remember(gate(p, read()).read_request)
        monkeypatch.setattr(local_tool_impls, "_read_bounded_bytes", forbid_parent_read)
        assert p.invoke("fs_read", read()).ok
        stamp = p._read_ledger.stamp_for("run", str(folder.root / "docs/setup.md"))
        assert stamp and stamp.size == 330


def test_agent_loop_reuses_saved_scope_without_forwarding_on_fallback(folder, tmp_path):
    from tldw_chatbook.Agents.agent_models import (
        AgentConfig,
        ModelTurn,
        ToolSchema,
        ToolCall,
    )
    from tldw_chatbook.Agents.agent_runtime import LoopDeps, run_agent_loop
    from tldw_chatbook.Agents.fallback_chain import FallbackCandidate, FallbackRuntime
    from tldw_chatbook.Agents.run_context import use_read_destination
    from tldw_chatbook.Chat.console_chat_controller import build_local_review_hook
    from tldw_chatbook.Provider_Contract import ChatProviderError

    p = provider(folder, tmp_path)
    with use_read_destination(("openai", "https://example.org/v1")):
        p._read_approvals.remember(gate(p, read()).read_request)
    config = AgentConfig(
        provider="openai",
        model="another",
        base_url="https://example.org/v1",
        system_prompt="s",
        allowed_tools=("fs_read",),
    )
    schema = ToolSchema(
        id="local:fs_read",
        name="fs_read",
        description="read",
        parameters={"type": "object"},
    )
    review = build_local_review_hook(p, lambda rows: pytest.fail("already covered"))
    requests = []

    def model(messages, schemas):
        requests.append(list(messages))
        if len(requests) == 1:
            return ModelTurn(
                text="",
                tool_calls=(ToolCall(name="fs_read", args=read(2, 3), call_id="test"),),
            )
        raise ChatProviderError("no credit", status_code=402)

    deps = LoopDeps(
        call_model=model,
        invoke_tool=lambda call: p.invoke(call.name, call.args),
        review_tool_calls=lambda calls: review(calls, "run"),
        spawn=lambda task: None,
        find_tools=lambda _: [],
        load_schemas=lambda *_: None,
        should_cancel=lambda: False,
        clock=lambda: 0.0,
        fallback=FallbackRuntime(
            (FallbackCandidate("other", False, True),),
            lambda _: pytest.fail("forwarded read"),
        ),
    )
    with use_run_id("run"):
        out = run_agent_loop(
            config, [{"role": "user", "content": "hi"}], [schema], deps
        )
    assert any("Stopped before provider fallback" in step.summary for step in out.steps)
    assert len(requests) == 2
    assert "hello" in str(requests[1])
    assert "Saved approval used" not in str(requests[1])
    assert any(
        "Saved approval used" in step.read_approval_details for step in out.steps
    )


def test_cannot_remember_when_destination_missing_or_carries_credentials(
    folder, tmp_path
):
    from tldw_chatbook.Agents.run_context import use_read_destination

    p = provider(folder, tmp_path)
    for destination in (
        None,
        ("openai", "https://user:password@example.org/v1"),
        ("openai", "https://example.org/v1?key=secret"),
    ):
        with use_read_destination(destination):
            assert "remember_read" not in gate(p, read()).options


@pytest.mark.asyncio
async def test_native_card_shows_scope_before_user_chooses_remember(folder, tmp_path):
    from Tests.UI.test_chat_approval_card import _task_surface_harness
    from tldw_chatbook.Agents.run_context import use_read_destination
    from tldw_chatbook.Chat.approval_presentation import (
        profile_authority,
        _build_approval_payload,
    )
    from tldw_chatbook.Chat.console_remote_rounds import _captured_approval_choices
    from tldw_chatbook.UI.Screens.chat_screen_state import TaskResumeState
    from tldw_chatbook.Widgets.Chat_Widgets.chat_approval_card import ChatApprovalCard
    from tldw_chatbook.Widgets.Chat_Widgets.chat_task_cards import ChatTaskCards
    from tldw_chatbook.Agents.tool_catalog import ToolExecutionPolicy

    p = provider(
        folder,
        tmp_path,
        presentation_authority=profile_authority("local", "default", "folder1", "call"),
    )
    with use_read_destination(("openai", "https://example.org/v1")):
        call = gate(p, read(12, None))
    payload = _build_approval_payload(
        "r",
        "s",
        "run",
        [call],
        90.0,
        None,
        read_global_ToolExecutionPolicy=lambda: ToolExecutionPolicy,
    )
    assert (
        "remember_read"
        not in _captured_approval_choices(payload, "r", "s", "run")["call"]
    )
    app = _task_surface_harness()
    async with app.run_test(size=(120, 46)) as pilot:
        app.query_one(ChatTaskCards).sync_state(
            TaskResumeState(pending_approval=payload)
        )
        await pilot.pause()
        card = app.query_one(ChatApprovalCard)
        scope = card.query_one(".approval-row-scope")
        assert scope.display and scope.size.height > 1
        assert "added later" in str(scope.content)
        assert "docs/setup.md" in str(scope.content)
        assert card._draft.submit_map() == {"call": "approve_once"}
        card._batch_selects[0].value = "remember_read"
        await pilot.pause()
        assert card._draft.submit_map() == {"call": "remember_read"}
        assert "Helpers" in str(scope.content)


def test_real_permission_store_and_helper_confirmation_floor(
    folder, tmp_path, monkeypatch
):
    from types import SimpleNamespace
    from Tests.Chat.test_console_local_review_hook import (
        _bare_controller,
        _compose_local_provider,
    )
    from Tests.MCP.test_control_plane_permissions import _service
    from tldw_chatbook.Agents.run_context import use_read_destination
    from tldw_chatbook.Agents.agent_models import ToolCall

    service, _ = _service(tmp_path.resolve())
    payload = service.permission_store.load()
    payload["profiles"]["default"]["global_default"] = "ask"
    service.permission_store.save(payload)
    controller = _bare_controller(SimpleNamespace(unified_mcp_service=service))
    controller.request_mcp_approvals = lambda rows, **kw: {
        rows[0].call_id: "remember_read"
    }
    p, hook = _compose_local_provider(controller, admitted_roots=(folder,))
    with (
        use_run_id("run"),
        use_tool_call_id("call"),
        use_read_destination(("openai", "https://example.org/v1")),
    ):
        row = gate(p, read())
        assert "remember_read" in row.options
        hook([ToolCall(name="fs_read", args=read(), call_id="call")], "run")
        assert p.invoke("fs_read", read()).ok
        assert service.gate_tool_test(p.hub_tool_for("fs_read")).state == "ask"
        helper, _ = _compose_local_provider(controller, admitted_roots=(folder,))
        assert gate(helper, read(12, 18)) is None

        def unavailable():
            raise OSError("switch unavailable")

        with monkeypatch.context() as patch:
            patch.setattr(service, "get_kill_switch", unavailable)
            assert "remember_read" not in gate(helper, read(12, 18)).options
        policy = (
            {
                "rule_kind": "mcp_tool",
                "rule_name": "fs_read",
                "allowed": True,
                "require_confirmation": True,
            },
        )
        context = controller._test_turn_context
        context = replace(
            context,
            configuration=replace(context.configuration, persona_policy_rules=policy),
        )
        guarded, _ = _compose_local_provider(
            controller, turn_context=context, admitted_roots=(folder,)
        )
        assert "remember_read" not in gate(guarded, read()).options
        scratch, _ = _compose_local_provider(controller)
        assert "remember_read" not in gate(scratch, read()).options
        service.approve_for_session("local:__local__", "fs_read")
        mandatory = gate(guarded, read())
        assert mandatory.options == ("approve_once", "deny")
        guarded.apply_read_decisions("run", [mandatory], {"call": "approve_once"})
        assert guarded.invoke("fs_read", read()).ok
        assert not guarded.invoke("fs_read", read()).ok


def test_recheck_before_dispatch_and_no_secondary_reader(folder, tmp_path):
    from tldw_chatbook.Agents.run_context import use_read_destination

    p = provider(folder, tmp_path)
    with (
        use_run_id("run"),
        use_tool_call_id("call"),
        use_read_destination(("openai", "https://example.org/v1")),
    ):
        row = gate(p, read())
        p.apply_read_decisions("run", [row], {"call": "remember_read"})
        assert not p.invoke("fs_read", read(1, 41)).ok
        assert not p._read_approvals.list_grants()
        p._read_approvals.remember(row.read_request)
        assert gate(p, read()) is None
        assert (
            p.authorize_review_source("fs_read", read(), expected_binding_id="folder1")
            is not None
        )
        p._read_approvals.remove(p._read_approvals.list_grants()[0].id)
        assert not p.invoke("fs_read", read()).ok


def test_pause_changed_definition_and_malformed_store_do_not_authorize(
    folder, tmp_path
):
    from tldw_chatbook.Agents.run_context import use_read_destination

    p = provider(folder, tmp_path)
    with use_read_destination(("openai", "https://example.org/v1")):
        row = gate(p, read())
        store = p._read_approvals
        store.remember(row.read_request)
        (grant,) = store.list_grants()
        scope = row.read_request.scope.model_copy(update={"definition": "different"})
        assert not store.coverage(row.read_request.model_copy(update={"scope": scope}))
        store.path.write_text(
            "[" + grant.model_copy(update={"paused": True}).model_dump_json() + "]"
        )
        assert gate(p, read()) is not None
        store.path.write_text("invalid")
        assert gate(p, read()) is not None
        assert not p.invoke("fs_read", read()).ok


def test_unanswered_or_changed_read_does_not_claim_user_denial(folder, tmp_path):
    from tldw_chatbook.Agents.run_context import use_read_destination
    from tldw_chatbook.Agents.local_tool_provider import LocalToolInvocationReason

    p = provider(folder, tmp_path)
    with (
        use_run_id("run"),
        use_tool_call_id("call"),
        use_read_destination(("openai", "https://example.org/v1")),
    ):
        row = gate(p, read())
        p.apply_read_decisions("run", [row], {})
        blocked = p.invoke_detailed("fs_read", read())
        assert blocked.reason_code == LocalToolInvocationReason.APPROVAL_TIMEOUT
        p.apply_read_decisions("run", [row], {"call": "remember_read"})
        changed = p.invoke_detailed("fs_read", read(10, 50))
        assert changed.reason_code == LocalToolInvocationReason.PERMISSION_UNRESOLVED
        assert not p._read_approvals.list_grants()


def test_decline_blocks_overlap_across_destination_and_permission_changes(
    folder, tmp_path
):
    from tldw_chatbook.Agents.run_context import use_read_destination

    state = EffectiveToolState("ask", "global_default")
    p = provider(folder, tmp_path, resolve_state=lambda _: state)
    with use_read_destination(("openai", "https://example.org/v1")), use_run_id("run"):
        p.apply_read_decisions("run", [gate(p, read(20, 40))], {"call": "deny"})
        state = EffectiveToolState("allow", "tool_override")
        assert not p.invoke("fs_read", read(1, 30)).ok
        assert p.invoke("fs_read", read(1, 19)).ok
        with use_run_id("other"):
            assert p.invoke("fs_read", read(1, 30)).ok
        state = EffectiveToolState("ask", "global_default")
        with use_read_destination(("other", "https://example.org/v2")):
            assert gate(p, read(20, 40, "./docs/setup.md")) is None


def test_call_id_matching_tool_name_does_not_approve_sibling(folder, tmp_path):
    from tldw_chatbook.Agents.run_context import use_read_destination

    p = provider(folder, tmp_path)
    with use_read_destination(("openai", "https://example.org/v1")), use_run_id("run"):
        rows = [
            p.pending_gate_for("fs_read", read(), call_id=key, run_id="run")
            for key in ("fs_read", "other")
        ]
        p.apply_read_decisions("run", rows, {"fs_read": "approve_once"})
        with use_tool_call_id("other"):
            assert not p.invoke("fs_read", read()).ok


@pytest.mark.asyncio
async def test_permissions_refresh_tolerates_unmount_during_saved_read_load(
    tmp_path, monkeypatch
):
    import asyncio
    import threading

    from Tests.UI.test_mcp_workbench import PermissionsApp
    from tldw_chatbook.Agents.saved_local_reads import ReadApprovals
    from tldw_chatbook.UI.MCP_Modules.mcp_workbench import MCPWorkbench
    from tldw_chatbook.UI.MCP_Modules.read_approval_list import ReadApprovalList

    app = PermissionsApp(tmp_path.resolve() / "mcp_permissions.json")
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        workbench = app.query_one(MCPWorkbench)
        slot = workbench.query_one(ReadApprovalList)
        loop = asyncio.get_running_loop()
        loading = asyncio.Event()
        resume = threading.Event()

        def delayed_rows(self, payload, kill_switch):
            loop.call_soon_threadsafe(loading.set)
            if not resume.wait(10):
                raise TimeoutError("saved read lookup did not resume")
            return ()

        monkeypatch.setattr(ReadApprovals, "settings_rows", delayed_rows)
        refresh = asyncio.create_task(workbench._sync_permissions_mode())
        try:
            await asyncio.wait_for(loading.wait(), timeout=10)
            await slot.remove()
        finally:
            resume.set()
            await asyncio.wait_for(refresh, timeout=10)
        assert not slot.is_attached
