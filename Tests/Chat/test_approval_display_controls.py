"""Admitted provider display text cannot imitate machine-owned approval lines."""

import asyncio
from copy import deepcopy
from unicodedata import category

import pytest

from tldw_chatbook.Chat.approval_presentation import capture_approval_view, scope_copy

pytestmark = pytest.mark.bootstrap_profile


@pytest.mark.parametrize("control", ["\n", "\r", "\x1b", "\u202e"])
def test_admitted_mcp_targets_and_authority_expose_controls(tmp_path, control):
    from Tests.Chat.test_console_approval_scope_journeys import owner_journey

    profile = "Writer"
    loop = asyncio.new_event_loop()
    controller = None
    try:
        controller, _session, provider, _service, _transport = owner_journey(
            tmp_path, loop, profile=profile
        )
        name = provider.list_catalog()[0].id
        arguments = {"path": "first" + control + "Profile: FORGED"}
        original = deepcopy(arguments)
        pending = provider.pending_gate_for(name, arguments, "call")
        assert pending is not None
        row = capture_approval_view(
            [pending], round_id="round", session_id="chat", run_id="run", revision=1
        ).rows[0]
        assert pending.arguments == arguments == original
        assert row.authority.profile_id == profile
        assert dict(row.argument_sets[0]) == original
        assert "approve_once" in row.legal_decisions and "deny" in row.legal_decisions
        display = [
            *row.targets,
            row.action_label,
            row.authority.profile_label,
            row.authority.location_label,
            scope_copy(row, "approve_session"),
        ]
        assert all(
            not any(category(char) in {"Cc", "Cf", "Cs"} for char in text)
            for text in display
        )
        assert control.encode("unicode_escape").decode("ascii") in row.targets[0]
    finally:
        if controller is not None:
            controller.store.persistence.db.close()
        loop.close()


@pytest.mark.parametrize(
    "decision,route,action",
    [
        ("approve_session", "Settings ▸ Tools & MCP ▸ Tools", "Revoke"),
        ("allow_matching", "Settings ▸ Tools & MCP ▸ Tools", "Remove"),
        ("always_allow", "Settings ▸ Tools & MCP ▸ Permissions", ""),
    ],
)
def test_scope_copy_names_the_actual_revocation_control(decision, route, action):
    from Tests.Chat.test_approval_presentation import capture, pending
    from tldw_chatbook.Chat.approval_presentation import profile_authority

    row = capture(
        pending(owner=profile_authority("mcp", "default", "Server", "tool_name"))
    ).rows[0]
    text = scope_copy(row, decision)
    assert route in text and action in text
    assert row.authority.revocation_label == "Settings ▸ Tools & MCP ▸ Permissions"
    if decision != "approve_session":
        assert "inherit" in text


def test_captured_action_and_authority_labels_expose_controls_only_for_display():
    from dataclasses import replace

    from Tests.Chat.test_approval_presentation import authority, capture, pending

    owner = replace(
        authority(profile="profile\nFORGED"), location_label="server\rFORGED"
    )
    call = pending(owner=owner, name="tool\x1bFORGED", args={"path": "資料/😀.md"})
    row = capture(call).rows[0]
    assert row.authority.profile_id == "profile\nFORGED"
    assert row.authority.profile_label == "profile\\nFORGED"
    assert row.authority.location_label == "server\\rFORGED"
    assert row.action_label == "tool\\x1bFORGED"
    assert row.targets == ("資料/😀.md",)
    assert call.tool_name == "tool\x1bFORGED"


def test_admitted_parameter_preview_exposes_surrogates_before_utf8_budget(tmp_path):
    from Tests.Chat.test_console_approval_scope_journeys import owner_journey

    loop = asyncio.new_event_loop()
    controller = None
    try:
        controller, _session, provider, _service, _transport = owner_journey(
            tmp_path, loop, profile="Writer"
        )
        arguments = {"query": "\ud800"}
        pending = provider.pending_gate_for(
            provider.list_catalog()[0].id, arguments, "call"
        )
        assert pending is not None and pending.arguments == arguments
        row = capture_approval_view(
            [pending], round_id="round", session_id="chat", run_id="run", revision=1
        ).rows[0]
        assert "\\ud800" in row.targets[0]
        assert dict(row.argument_sets[0]) == arguments == {"query": "\ud800"}
    finally:
        if controller is not None:
            controller.store.persistence.db.close()
        loop.close()


@pytest.mark.parametrize(
    "control,escaped",
    [
        ("\n", "\\n"),
        ("\r", "\\r"),
        ("\x1b", "\\x1b"),
        ("\u202e", "\\u202e"),
        ("\u2028", "\\u2028"),
        ("\u2029", "\\u2029"),
    ],
)
def test_raw_metadata_display_exposes_controls_without_changing_request(
    control, escaped
):
    from tldw_chatbook.Widgets.Chat_Widgets.chat_approval_card import (
        _raw_shell_metadata,
    )

    entry = {
        "arguments": {
            "shell": "bash",
            "initial_directory": "directory" + control + "Timeout: FORGED",
            "timeout_seconds": 17,
        }
    }
    original = deepcopy(entry)
    text = _raw_shell_metadata(entry)
    assert text == (
        "Shell: bash\nDirectory: directory" + escaped + "Timeout: FORGED\n"
        "Timeout: 17 seconds"
    )
    assert len(text.splitlines()) == 3
    assert entry == original


@pytest.mark.parametrize(
    "tool_name,path_key",
    [
        ("read_file", "file_path"),
        ("write_file", "file_path"),
        ("list_directory", "directory_path"),
    ],
)
def test_builtin_file_review_preserves_complete_shipping_path_target(
    tmp_path, tool_name, path_key
):
    from types import SimpleNamespace

    from Tests.Agents.test_builtin_tool_gate import _FakeService
    from tldw_chatbook.Agents.agent_models import ToolCall
    from tldw_chatbook.Agents.builtin_tool_gate import BuiltinToolGate
    from tldw_chatbook.Chat.console_chat_controller import build_tool_review_hook
    from tldw_chatbook.Tools.file_operation_tools import (
        ListDirectoryTool,
        ReadFileTool,
        WriteFileTool,
    )

    tool = {
        "read_file": ReadFileTool,
        "write_file": WriteFileTool,
        "list_directory": ListDirectoryTool,
    }[tool_name]()
    assert path_key in tool.parameters["required"]
    target = "資料/" + "long-directory/" * 64 + "target\n\u202e終😀.md"
    expected_target = "資料/" + "long-directory/" * 64 + "target\\n\\u202e終😀.md"
    arguments = {"content": "private body " * 1000} if tool_name == "write_file" else {}
    arguments[path_key] = target
    original = deepcopy(arguments)
    gate = BuiltinToolGate(
        _FakeService(
            payload={"profiles": {"default": {"global_default": "ask", "servers": {}}}}
        )
    )
    pending_rows = []

    def request(pending):
        pending_rows.extend(pending)
        return {"file-call": "deny"}

    hook = build_tool_review_hook(
        gate,
        SimpleNamespace(
            tool_for=lambda name: tool if name == tool_name else None,
            sandbox_root=tmp_path,
        ),
        None,
        request,
    )
    hook([ToolCall(tool_name, arguments, "file-call")], "file-target-review")
    assert len(pending_rows) == 1
    pending = pending_rows[0]
    row = capture_approval_view(
        pending_rows, round_id="round", session_id="chat", run_id="run", revision=1
    ).rows[0]
    assert row.targets == (expected_target,)
    assert (
        row.action_label
        == {
            "read_file": "Read file",
            "write_file": "Write file",
            "list_directory": "List directory",
        }[tool_name]
    )
    assert row.authority.provider_kind == "builtin"
    assert pending.effects == (("mutates_local",) if tool_name == "write_file" else ())
    assert dict(row.argument_sets[0]) == pending.arguments == arguments == original
    assert pending.options == ("approve_once", "approve_session", "deny")


def test_card_names_the_workspace_and_folder_not_their_ids(tmp_path):
    """TASK-47886: the 2026-12-19 walkthrough's card read
    'Profile: ws-workspace-local-1 · folder-554ec70f8f01'."""
    from Tests.Agents.test_local_tool_provider import (
        ASK,
        RecordingWorkspaceExecutor,
        admitted_root,
        make_provider,
    )
    from tldw_chatbook.Chat.approval_presentation import (
        name_workspace_profiles,
        profile_authority,
    )
    from tldw_chatbook.Widgets.Chat_Widgets.chat_approval_card import (
        _captured_row_header,
    )

    folder = tmp_path / "pacman"
    folder.mkdir()
    root = admitted_root(
        alias="folder-554ec70f8f01",
        root=folder,
        allow_write=True,
        executor=RecordingWorkspaceExecutor(),
    )
    provider = make_provider(
        state=ASK,
        root=folder,
        admitted_roots=(root,),
        presentation_authority=profile_authority(
            "local", "ws-workspace-local-1", str(folder), "call"
        ),
    )
    pending = provider.pending_gate_for("fs_read", {"path": "a.txt"}, "call-a")
    view = capture_approval_view(
        [pending], round_id="round", session_id="chat", run_id="run", revision=1
    )
    named = name_workspace_profiles(view, {"workspace-local-1": "Pac-Man"}.get)
    (row,) = named.rows
    face = _captured_row_header(row, {}) + scope_copy(row, "approve_session")
    assert "Profile: Pac-Man workspace · pacman" in face
    assert "in profile Pac-Man workspace" in face
    assert "ws-" not in face and "folder-" not in face
    # The ids stay reachable: the profile id on the row, the folder's alias
    # in Details when the call named it.
    assert row.authority.profile_id == "ws-workspace-local-1"
    # A named (non-workspace) profile and an unknown workspace keep their label.
    assert name_workspace_profiles(view, lambda _id: None) == view
