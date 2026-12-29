"""The one-time Full agent tools upgrade (TASK-34100.5.3.2).

Owner ruling 2026-10-29, "Keep them on if used": a profile that existed
before the light surface (TASK-34100.5.3) and already uses agent features
gets ``[tools] full_agent_tools_enabled = true`` written once; a fresh or
unused profile keeps the light set with nothing written to its config.

Everything here is real: the workspaces and runs databases are built by the
real ``WorkspaceDB``/``AgentRunsDB`` in ``tmp_path``, the config is a real
``config.toml`` selected through the same source seam the config suites use,
and the outcome is read back from the file bytes.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
from loguru import logger

from Tests.agent_runs_owner import owned_agent_runs_db
from Tests.Backup_Recovery.config_test_support import select_config_source
from tldw_chatbook.Agents.agent_models import AgentDefinition
from tldw_chatbook.Agents.full_agent_tools_upgrade import (
    FULL_AGENT_TOOLS_UPGRADE_MARKER,
    SIGNAL_AGENT_DEFINITION,
    SIGNAL_SUBAGENT_RUN,
    SIGNAL_TOOL_CALL,
    SIGNAL_WORKSPACE_BINDING,
    UpgradeOutcome,
    _write_full_agent_tools_on,
    run_for_profile,
    run_full_agent_tools_upgrade,
)
from tldw_chatbook.Agents.plain_chat_tool_surface import light_surface_configured
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Workspaces.models import (
    RuntimeBindingKind,
    RuntimeBindingStatus,
    WorkspaceRuntimeBinding,
)
from tldw_chatbook.Workspaces.registry_service import LocalWorkspaceRegistryService

pytestmark = pytest.mark.unit

#: A pre-upgrade profile's config: hand comments, a tool gate the user
#: switched on, and no ``full_agent_tools_enabled``. Any rewrite drops the
#: comments, so "nothing written" is checked on these exact bytes.
PRE_UPGRADE_CONFIG = """\
# My notes; a rewrite of this file would drop them.
[general]
default_tab = "chat"  # inline comment

[first_run]
setup_started = true
setup_completed = true

[tools]
read_file_enabled = true
"""


@pytest.fixture
def profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A real pre-upgrade profile: config.toml plus the two databases."""
    config_path = tmp_path / "config" / "config.toml"
    config_path.parent.mkdir(mode=0o700)
    config_path.write_text(PRE_UPGRADE_CONFIG, encoding="utf-8")
    config_path.chmod(0o600)
    select_config_source(monkeypatch, str(config_path), globals())
    data = tmp_path / "data"
    data.mkdir(mode=0o700)
    workspace_db = WorkspaceDB(data / "workspaces.db", client_id="upgrade-test")
    runs_path = data / "agent_runs.db"
    profile = SimpleNamespace(
        config_path=config_path,
        data=data,
        workspace_db=workspace_db,
        registry=LocalWorkspaceRegistryService(workspace_db),
        runs_path=runs_path,
        tmp_path=tmp_path,
    )
    try:
        yield profile
    finally:
        workspace_db.close()


def _runs_db(profile) -> AgentRunsDB:
    return owned_agent_runs_db(profile.runs_path, client_id="upgrade-test")


def _run(profile, **kwargs):
    return run_full_agent_tools_upgrade(
        workspace_db=profile.workspace_db,
        agent_runs_path=profile.runs_path,
        **kwargs,
    )


def _raw(profile) -> dict:
    return tomllib.loads(profile.config_path.read_text(encoding="utf-8"))


def _without_key(raw: dict) -> dict:
    tools = dict(raw.get("tools", {}))
    tools.pop("full_agent_tools_enabled", None)
    return {**raw, "tools": tools}


def _marker_recorded(profile) -> bool:
    return profile.workspace_db.is_agent_backfill_complete(
        FULL_AGENT_TOOLS_UPGRADE_MARKER
    )


def _bind_folder(profile) -> None:
    profile.registry.create_workspace(workspace_id="ws-project", name="Project")
    folder = profile.tmp_path / "project"
    folder.mkdir()
    profile.registry.add_folder_binding("ws-project", folder)


def _bind_ssh(profile) -> None:
    profile.registry.create_workspace(workspace_id="ws-remote", name="Remote")
    profile.registry.save_runtime_binding(
        WorkspaceRuntimeBinding(
            workspace_id="ws-remote",
            binding_id="ssh-abc123",
            binding_kind=RuntimeBindingKind.SSH_FILESYSTEM,
            label="repo",
            locator="ssh://me@devbox.example.com/home/me/repo",
            status=RuntimeBindingStatus.READY,
            metadata={"access": "ro", "python": "python3"},
        )
    )


def _define_subagent(profile, *, deleted: bool = False) -> None:
    runs = _runs_db(profile)
    try:
        definition_id = runs.create_agent_definition(
            AgentDefinition(
                name="researcher",
                description="Finds sources.",
                instructions="Search, then summarize.",
            )
        )
        if deleted:
            runs.soft_delete_agent_definition(definition_id)
    finally:
        runs.close()


def _record_run(profile, *steps: dict, agent_kind: str = "primary") -> str:
    runs = _runs_db(profile)
    try:
        run_id = runs.create_run(conversation_id="conv-1", agent_kind=agent_kind)
        if steps:
            runs.insert_steps_at_indices(
                run_id,
                [
                    (index, {"index": index, **step})
                    for index, step in enumerate(steps)
                ],
            )
        return run_id
    finally:
        runs.close()


def _tool_call(name: str) -> dict:
    return {"kind": "tool_call", "tool_name": name, "summary": "", "args": None}


# --------------------------------------------------------------------------
# AC#1: a profile that uses agent features keeps them
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("seed", "signal"),
    [
        (_bind_folder, SIGNAL_WORKSPACE_BINDING),
        (_bind_ssh, SIGNAL_WORKSPACE_BINDING),
        (_define_subagent, SIGNAL_AGENT_DEFINITION),
        (
            lambda profile: _record_run(
                profile, {"kind": "model", "summary": "hi"}, _tool_call("fs_list")
            ),
            SIGNAL_TOOL_CALL,
        ),
        (
            lambda profile: _record_run(
                profile,
                {"kind": "spawn", "tool_name": "spawn_subagent", "summary": "x"},
            ),
            SIGNAL_TOOL_CALL,
        ),
        (
            lambda profile: _record_run(profile, agent_kind="subagent"),
            SIGNAL_SUBAGENT_RUN,
        ),
    ],
    ids=[
        "folder-binding",
        "ssh-binding",
        "subagent-definition",
        "tool-call-run",
        "spawn-step",
        "subagent-run",
    ],
)
def test_a_profile_that_uses_agent_features_gets_full_agent_tools_written_once(
    profile, seed, signal
) -> None:
    seed(profile)
    before = _raw(profile)
    assert light_surface_configured() is True

    result = _run(profile)

    assert (result.outcome, result.signal) == (UpgradeOutcome.KEPT_ON, signal)
    after = _raw(profile)
    assert after["tools"]["full_agent_tools_enabled"] is True
    # The one key, nothing else: every other value is as it was.
    assert _without_key(after) == before
    assert _marker_recorded(profile)
    # Plain chat now gets the full surface on its next send.
    assert light_surface_configured() is False

    # Written once: the next launch reads the marker and stops there.
    written = profile.config_path.read_bytes()
    again = _run(profile)
    assert again.outcome is UpgradeOutcome.ALREADY_RECORDED
    assert profile.config_path.read_bytes() == written


#: A hand-kept config: comments everywhere, tables in the user's own order
#: (``[tools]`` before ``[general]``), odd spacing, a trailing comment on the
#: header, a multi-line string that mentions ``[tools]`` itself, and no final
#: newline. A whole-file re-serialisation would change nearly every line.
HAND_KEPT_CONFIG = (
    "# ~/.config/tldw_cli/config.toml -- edited by hand, keep my notes!\n"
    "\n"
    "[first_run]   # wizard state\n"
    "setup_started=true\n"
    "setup_completed   =   true\n"
    "\n"
    "[tools] # my tool switches\n"
    "\t# read_file is fine on this machine\n"
    "read_file_enabled    = true   # yes\n"
    "\n"
    "[general]\n"
    'notes = """\n'
    "[tools]\n"
    'this line is inside a string"""\n'
    "default_tab = 'chat'"
)


def _added_and_removed(before: str, after: str) -> tuple[list[str], list[str]]:
    import difflib

    diff = list(
        difflib.unified_diff(
            before.splitlines(keepends=True), after.splitlines(keepends=True), n=0
        )
    )
    added = [line[1:] for line in diff if line.startswith("+") and not line.startswith("+++")]
    removed = [line[1:] for line in diff if line.startswith("-") and not line.startswith("---")]
    return added, removed


def test_the_upgrade_write_adds_one_line_and_keeps_every_other_byte(profile) -> None:
    """Coordinator, review round 1 (F1-10/F6-7): an automatic first-launch
    write must never delete a user's comments, reorder tables or reformat
    config.toml -- it changes exactly that one key."""
    profile.config_path.write_text(HAND_KEPT_CONFIG, encoding="utf-8")
    before = profile.config_path.read_text(encoding="utf-8")
    _bind_folder(profile)

    result = _run(profile)

    assert result.outcome is UpgradeOutcome.KEPT_ON
    after = profile.config_path.read_text(encoding="utf-8")
    added, removed = _added_and_removed(before, after)
    assert removed == []
    assert added == ["full_agent_tools_enabled = true\n"]
    # Right under the real [tools] header, not the one inside the string.
    lines = after.splitlines()
    assert lines[lines.index("[tools] # my tool switches") + 1] == (
        "full_agent_tools_enabled = true"
    )
    assert tomllib.loads(after) == {
        **tomllib.loads(before),
        "tools": {"read_file_enabled": True, "full_agent_tools_enabled": True},
    }
    assert light_surface_configured() is False


def test_a_config_without_a_tools_table_gets_one_appended_after_its_own_bytes(
    profile,
) -> None:
    hand_kept = "# mine\n[general]\ndefault_tab = 'chat'   # inline\n"
    profile.config_path.write_text(hand_kept, encoding="utf-8")
    _bind_folder(profile)

    assert _run(profile).outcome is UpgradeOutcome.KEPT_ON

    after = profile.config_path.read_text(encoding="utf-8")
    assert after == hand_kept + "\n[tools]\nfull_agent_tools_enabled = true\n"


def test_a_crlf_config_keeps_its_line_endings(profile) -> None:
    hand_kept = b"# mine\r\n[tools]\r\nread_file_enabled = true\r\n"
    profile.config_path.write_bytes(hand_kept)
    _bind_folder(profile)

    assert _run(profile).outcome is UpgradeOutcome.KEPT_ON

    assert profile.config_path.read_bytes() == (
        b"# mine\r\n[tools]\r\nfull_agent_tools_enabled = true\r\n"
        b"read_file_enabled = true\r\n"
    )


@pytest.mark.parametrize(
    ("hand_kept", "expected"),
    [
        # Only a sub-table: TOML allows the super-table header after it.
        (
            "[tools.limits]\nmax = 3\n",
            "[tools.limits]\nmax = 3\n\n[tools]\nfull_agent_tools_enabled = true\n",
        ),
        # A quoted header, last line, no final newline.
        (
            "# mine\n[ \"tools\" ]",
            "# mine\n[ \"tools\" ]\nfull_agent_tools_enabled = true\n",
        ),
        # Review v5r1 (F2): a ``[tools]`` inside a multi-line string BEFORE
        # the real header. The first candidate (under the string's line)
        # still parses, so only the "parses to exactly the expected values"
        # check keeps the line out of the user's string.
        (
            '[general]\nnotes = """\n[tools]\nx"""\n\n[tools]\nread_file_enabled = true\n',
            '[general]\nnotes = """\n[tools]\nx"""\n\n[tools]\n'
            "full_agent_tools_enabled = true\nread_file_enabled = true\n",
        ),
        # ... and the only ``[tools]`` is inside a string: a new table is
        # appended, the string untouched.
        (
            '[general]\nnotes = """\n[tools]\nx"""\n',
            '[general]\nnotes = """\n[tools]\nx"""\n\n'
            "[tools]\nfull_agent_tools_enabled = true\n",
        ),
    ],
    ids=[
        "sub-table-only",
        "quoted-header-at-eof",
        "string-header-before-the-real-one",
        "string-header-only",
    ],
)
def test_the_one_line_writer_handles_other_table_shapes(
    profile, hand_kept, expected
) -> None:
    from tldw_chatbook.config import insert_absent_cli_config_bool

    profile.config_path.write_text(hand_kept, encoding="utf-8")

    assert insert_absent_cli_config_bool("tools", "full_agent_tools_enabled", True)

    assert profile.config_path.read_text(encoding="utf-8") == expected
    assert light_surface_configured() is False
    if "notes" in expected:
        assert tomllib.loads(expected)["general"]["notes"] == "[tools]\nx"


@pytest.mark.parametrize(
    ("hand_kept", "expected"),
    [
        # A header after the dotted keys: the line ends the root keys, and the
        # comment that introduces ``[general]`` stays with its header.
        (
            b"# mine\ntools.read_file_enabled = true   # yes\n\n"
            b"# General\n[general]\ndefault_tab = 'chat'\n",
            b"# mine\ntools.read_file_enabled = true   # yes\n"
            b"tools.full_agent_tools_enabled = true\n\n"
            b"# General\n[general]\ndefault_tab = 'chat'\n",
        ),
        (
            b"tools.read_file_enabled = true\r\n\r\n[general]\r\nx = 1\r\n",
            b"tools.read_file_enabled = true\r\n"
            b"tools.full_agent_tools_enabled = true\r\n\r\n[general]\r\nx = 1\r\n",
        ),
        # No table header and no final newline: the line goes at the end.
        (
            b"# mine\ntools.read_file_enabled = true",
            b"# mine\ntools.read_file_enabled = true\n"
            b"tools.full_agent_tools_enabled = true\n",
        ),
        (
            b"# mine\r\ntools.read_file_enabled = true",
            b"# mine\r\ntools.read_file_enabled = true\r\n"
            b"tools.full_agent_tools_enabled = true\r\n",
        ),
        # A header-looking line inside a root multi-line string is not the
        # first header: the line stays out of the user's string.
        (
            b'tools.read_file_enabled = true\nnotes = """\n[general]\n"""\n'
            b"[general]\nx = 1\n",
            b'tools.read_file_enabled = true\nnotes = """\n[general]\n"""\n'
            b"tools.full_agent_tools_enabled = true\n[general]\nx = 1\n",
        ),
        # TOML allows a sub-table header after the dotted keys.
        (
            b"tools.read_file_enabled = true\n[tools.limits]\nmax = 3\n",
            b"tools.read_file_enabled = true\n"
            b"tools.full_agent_tools_enabled = true\n[tools.limits]\nmax = 3\n",
        ),
    ],
    ids=[
        "header-after-a-comment",
        "crlf",
        "no-header-no-final-newline",
        "crlf-no-header-no-final-newline",
        "string-header-before-the-real-one",
        "sub-table-header",
    ],
)
def test_the_one_line_writer_takes_root_level_dotted_tools_keys(
    profile, hand_kept, expected
) -> None:
    """Pre-merge review 2026-11-12 (item 1): ``[tools]`` values written as
    root-level dotted keys (``tools.read_file_enabled = true``, no
    ``[tools]`` header). TOML forbids a ``[tools]`` header after them, so the
    appended table never parsed and the writer raised: such a profile failed
    closed at every launch. The line is now a root-level dotted key too."""
    from tldw_chatbook.config import insert_absent_cli_config_bool

    profile.config_path.write_bytes(hand_kept)

    assert insert_absent_cli_config_bool("tools", "full_agent_tools_enabled", True)

    assert profile.config_path.read_bytes() == expected
    assert light_surface_configured() is False


def test_a_profile_whose_tools_are_dotted_keys_is_upgraded_not_failed_closed(
    profile,
) -> None:
    hand_kept = (
        b"# mine\ntools.read_file_enabled = true\n\n[general]\ndefault_tab = 'chat'\n"
    )
    profile.config_path.write_bytes(hand_kept)
    _bind_folder(profile)

    result = _run(profile)

    assert (result.outcome, result.signal) == (
        UpgradeOutcome.KEPT_ON,
        SIGNAL_WORKSPACE_BINDING,
    )
    assert profile.config_path.read_bytes() == (
        b"# mine\ntools.read_file_enabled = true\n"
        b"tools.full_agent_tools_enabled = true\n\n[general]\ndefault_tab = 'chat'\n"
    )
    assert _marker_recorded(profile)
    assert light_surface_configured() is False


def test_the_one_line_writer_keeps_the_load_time_config_transforms(profile) -> None:
    """The write republishes the runtime config, and the session then runs on
    exactly what the next launch loads, load-time transforms included: an old
    profile's legacy ``[console] replay_thinking = false`` (no
    ``reasoning_history``) stays "off", on the first launch of exactly the old
    profiles that transform is for.

    Review v5r1 (R1-4) found a republish from the parsed text that skipped
    those transforms ("auto"), and the writer moved to a full reload. Since
    dev's TASK-42131 (b290f519ef) the parsed-text rebuild runs them too, so
    this pins the session's view after the write, not which publish path the
    writer takes: it fails if that view skips the load-time transforms or
    differs from a fresh load of the file."""
    import copy

    from tldw_chatbook.config import (
        insert_absent_cli_config_bool,
        load_cli_config_and_ensure_existence,
    )

    profile.config_path.write_text(
        "# mine\n[console]\nreplay_thinking = false\n\n[tools]\n", encoding="utf-8"
    )
    assert load_cli_config_and_ensure_existence(force_reload=True)["console"][
        "reasoning_history"
    ] == "off"

    assert insert_absent_cli_config_bool("tools", "full_agent_tools_enabled", True)

    published = copy.deepcopy(load_cli_config_and_ensure_existence())
    assert published["tools"]["full_agent_tools_enabled"] is True
    assert published["console"]["reasoning_history"] == "off"
    assert published == load_cli_config_and_ensure_existence(force_reload=True)
    assert profile.config_path.read_text(encoding="utf-8") == (
        "# mine\n[console]\nreplay_thinking = false\n\n[tools]\n"
        "full_agent_tools_enabled = true\n"
    )


def test_the_one_line_writer_runs_at_the_config_write_switch_interval(
    profile, monkeypatch
) -> None:
    """dev's TASK-38987: every config write runs its locked write at a short
    switch interval, because beside a thread running Python each of a write's
    ~10,000 GIL-releasing syscalls otherwise waits out that thread's 5 ms
    interval; the interval in force before is restored after. The upgrade
    writes from a worker thread beside the UI loop, so its one-line writer
    must too (TASK-34100.5.3.2 rebase onto dev)."""
    import sys

    import tldw_chatbook.config as config_module

    seen: list[float] = []
    commit = config_module._commit_serialized_cli_config_unlocked

    def recording_commit(*args, **kwargs):
        seen.append(sys.getswitchinterval())
        return commit(*args, **kwargs)

    monkeypatch.setattr(
        config_module, "_commit_serialized_cli_config_unlocked", recording_commit
    )
    profile.config_path.write_text("# mine\n[tools]\n", encoding="utf-8")
    previous = sys.getswitchinterval()
    sys.setswitchinterval(0.005)
    try:
        assert config_module.insert_absent_cli_config_bool(
            "tools", "full_agent_tools_enabled", True
        )
        assert seen and seen[0] < 0.001, seen
        assert sys.getswitchinterval() == 0.005
    finally:
        sys.setswitchinterval(previous)
    assert profile.config_path.read_text(encoding="utf-8") == (
        "# mine\n[tools]\nfull_agent_tools_enabled = true\n"
    )


def test_a_tools_table_that_cannot_take_a_line_fails_closed_untouched(
    profile,
) -> None:
    """An inline ``tools = {...}`` table cannot take a new line or a new
    header without rewriting the user's text, so nothing is written, no
    marker is recorded, and the next launch tries again."""
    profile.config_path.write_text(
        "# mine\ntools = { read_file_enabled = true }\n", encoding="utf-8"
    )
    before = profile.config_path.read_bytes()
    _bind_folder(profile)

    result = _run(profile)

    assert result.outcome is UpgradeOutcome.FAILED
    assert profile.config_path.read_bytes() == before
    assert not _marker_recorded(profile)
    assert light_surface_configured() is True


def test_a_pre_v13_run_whose_steps_live_in_the_json_blob_counts(profile) -> None:
    """Runs from before task-18601 kept every step in ``agent_runs.steps``."""
    run_id = _record_run(profile)
    runs = _runs_db(profile)
    try:
        with runs.transaction() as connection:
            connection.execute(
                "UPDATE agent_runs SET steps = ? WHERE id = ?",
                (json.dumps([{"index": 0, **_tool_call("web_search")}]), run_id),
            )
    finally:
        runs.close()

    result = _run(profile)

    assert (result.outcome, result.signal) == (
        UpgradeOutcome.KEPT_ON,
        SIGNAL_TOOL_CALL,
    )
    assert _raw(profile)["tools"]["full_agent_tools_enabled"] is True


# --------------------------------------------------------------------------
# AC#2: a fresh or unused profile stays light with nothing written
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "seed",
    [
        lambda profile: None,
        lambda profile: _define_subagent(profile, deleted=True),
        lambda profile: _record_run(
            profile,
            {"kind": "model", "summary": "hi"},
            _tool_call("calculator"),
            _tool_call("get_current_datetime"),
            _tool_call("ask_user"),
        ),
        # A local ``!command`` is the user's shell, not a model tool call.
        lambda profile: _record_run(
            profile, _tool_call("raw_cli"), agent_kind="local_command"
        ),
        # A run that only talked: model steps, no tool call.
        lambda profile: _record_run(profile, {"kind": "model", "summary": "x"}),
    ],
    ids=[
        "nothing",
        "deleted-definition",
        "light-tools-only",
        "local-command",
        "model-steps-only",
    ],
)
def test_a_profile_without_agent_use_stays_light_and_its_config_is_untouched(
    profile, seed
) -> None:
    seed(profile)
    before = profile.config_path.read_bytes()

    result = _run(profile)

    assert (result.outcome, result.signal) == (UpgradeOutcome.LIGHT, None)
    assert profile.config_path.read_bytes() == before
    assert _marker_recorded(profile)
    assert light_surface_configured() is True


def _blocked_result(name: str, call_id: str) -> dict:
    """What the agent loop records when it refuses a call (light surface:
    ``ERROR: Tool not permitted``), seen on a real light-surface send."""
    return {
        "kind": "tool_result",
        "tool_name": name,
        "call_id": call_id,
        "tool_outcome": "blocked",
        "result": f"ERROR: Tool not permitted: {name}",
    }


def test_a_refused_tool_call_is_not_agent_use(profile) -> None:
    """Review round 1 (F3-11): on the light surface a small model can name a
    tool it was never offered; the loop refuses it, but the step log still
    records the call. A refused call was never dispatched, so it is not use."""
    _record_run(
        profile,
        {"kind": "model", "summary": "hi"},
        {**_tool_call("web_search"), "call_id": "turn-1-call-0"},
        _blocked_result("web_search", "turn-1-call-0"),
        {**_tool_call("spawn_subagent"), "call_id": "turn-2-call-0"},
        _blocked_result("spawn_subagent", "turn-2-call-0"),
    )
    before = profile.config_path.read_bytes()

    result = _run(profile)

    assert (result.outcome, result.signal) == (UpgradeOutcome.LIGHT, None)
    assert profile.config_path.read_bytes() == before


def test_a_dispatched_call_beside_a_refused_one_still_counts(profile) -> None:
    """The refusal is matched to its own call, not to every call of the run
    (or of the same tool)."""
    _record_run(
        profile,
        {**_tool_call("web_search"), "call_id": "turn-1-call-0"},
        _blocked_result("web_search", "turn-1-call-0"),
        {**_tool_call("web_search"), "call_id": "turn-2-call-0"},
        {
            "kind": "tool_result",
            "tool_name": "web_search",
            "call_id": "turn-2-call-0",
            "tool_outcome": "failed",
            "result": "ERROR: timed out",
        },
    )

    result = _run(profile)

    assert (result.outcome, result.signal) == (UpgradeOutcome.KEPT_ON, SIGNAL_TOOL_CALL)


def _succeeded(name: str, call_id: str) -> dict:
    return {
        "kind": "tool_result",
        "tool_name": name,
        "call_id": call_id,
        "tool_outcome": "success",
        "result": "ok",
    }


#: Review v5r1 (R1-2a): an OpenAI-compatible server that omits tool-call ids
#: gets ``call_<position>`` synthesised afresh every turn
#: (``native_tools.ensure_tool_call_ids``), so ``call_0`` recurs within one
#: run. A refusal must be paired with its OWN call, not every call that
#: happens to share the id.
_REUSED_ID_RUNS = {
    "refused-then-dispatched": (
        {**_tool_call("web_search"), "call_id": "call_0"},
        _blocked_result("web_search", "call_0"),
        {**_tool_call("fs_list"), "call_id": "call_0"},
        _succeeded("fs_list", "call_0"),
    ),
    "dispatched-then-refused": (
        {**_tool_call("fs_list"), "call_id": "call_0"},
        _succeeded("fs_list", "call_0"),
        {**_tool_call("web_search"), "call_id": "call_0"},
        _blocked_result("web_search", "call_0"),
    ),
    # Same tool both turns: the second call's own result is not a refusal.
    "same-tool-refused-then-dispatched": (
        {**_tool_call("web_search"), "call_id": "call_0"},
        _blocked_result("web_search", "call_0"),
        {**_tool_call("web_search"), "call_id": "call_0"},
        _succeeded("web_search", "call_0"),
    ),
}


@pytest.mark.parametrize("steps", _REUSED_ID_RUNS.values(), ids=_REUSED_ID_RUNS)
def test_a_reused_call_id_does_not_let_a_refusal_hide_a_dispatched_call(
    profile, steps
) -> None:
    _record_run(profile, {"kind": "model", "summary": "hi"}, *steps)

    result = _run(profile)

    assert (result.outcome, result.signal) == (UpgradeOutcome.KEPT_ON, SIGNAL_TOOL_CALL)


@pytest.mark.parametrize("steps", _REUSED_ID_RUNS.values(), ids=_REUSED_ID_RUNS)
def test_a_reused_call_id_in_a_pre_v13_json_blob_is_paired_the_same_way(
    profile, steps
) -> None:
    run_id = _record_run(profile)
    runs = _runs_db(profile)
    try:
        with runs.transaction() as connection:
            connection.execute(
                "UPDATE agent_runs SET steps = ? WHERE id = ?",
                (
                    json.dumps(
                        [{"index": index, **step} for index, step in enumerate(steps)]
                    ),
                    run_id,
                ),
            )
    finally:
        runs.close()

    assert _run(profile).outcome is UpgradeOutcome.KEPT_ON


def test_refusals_that_reuse_one_call_id_every_turn_are_still_not_use(
    profile,
) -> None:
    """The converse: each call's own refusal still pairs when the id recurs."""
    _record_run(
        profile,
        {**_tool_call("web_search"), "call_id": "call_0"},
        _blocked_result("web_search", "call_0"),
        {**_tool_call("spawn_subagent"), "call_id": "call_0"},
        _blocked_result("spawn_subagent", "call_0"),
    )

    assert _run(profile).outcome is UpgradeOutcome.LIGHT


#: Review v5r1 (R1-2b): runtime refusals the loop records as ``failed``, not
#: ``blocked``, seen on the production bridge's persisted trace for a light
#: run whose model named the tool anyway (``send_to_agent`` with no fleet:
#: "Tool not permitted"; a fleet message tool with no fleet: the bounded
#: refusal code ``unavailable``). Neither ran anything.
_NOT_STARTED_REFUSALS = {
    "send-to-agent": {
        "kind": "tool_result",
        "tool_name": "send_to_agent",
        "call_id": "turn-1-call-0",
        "tool_outcome": "failed",
        "result": "ERROR: Tool not permitted: send_to_agent",
    },
    "report-to-supervisor": {
        "kind": "tool_result",
        "tool_name": "report_to_supervisor",
        "call_id": "turn-1-call-0",
        "tool_outcome": "failed",
        "result": "unavailable",
    },
}


@pytest.mark.parametrize(
    "refusal", _NOT_STARTED_REFUSALS.values(), ids=_NOT_STARTED_REFUSALS
)
def test_a_refusal_recorded_as_failed_is_not_agent_use(profile, refusal) -> None:
    _record_run(
        profile,
        {**_tool_call(refusal["tool_name"]), "call_id": "turn-1-call-0"},
        refusal,
    )

    assert _run(profile).outcome is UpgradeOutcome.LIGHT


def test_a_dispatched_call_that_failed_still_counts(profile) -> None:
    """A real dispatch that failed is still use: only refusals are not."""
    _record_run(
        profile,
        {**_tool_call("fs_read"), "call_id": "turn-1-call-0"},
        {
            "kind": "tool_result",
            "tool_name": "fs_read",
            "call_id": "turn-1-call-0",
            "tool_outcome": "failed",
            "result": "ERROR: file not found",
        },
    )

    assert _run(profile).outcome is UpgradeOutcome.KEPT_ON


def test_a_refused_call_in_a_pre_v13_json_blob_is_not_agent_use(profile) -> None:
    run_id = _record_run(profile)
    runs = _runs_db(profile)
    try:
        with runs.transaction() as connection:
            connection.execute(
                "UPDATE agent_runs SET steps = ? WHERE id = ?",
                (
                    json.dumps(
                        [
                            {"index": 0, **_tool_call("fs_list"), "call_id": "c-1"},
                            {"index": 1, **_blocked_result("fs_list", "c-1")},
                        ]
                    ),
                    run_id,
                ),
            )
    finally:
        runs.close()

    assert _run(profile).outcome is UpgradeOutcome.LIGHT


#: Review v5r2 (G532-R2-3, LV2-1): the agent runtime's own scaffolding --
#: tool discovery, the run's own log and its inbox reader. The full surface
#: offered these on every send before the light surface, and small models
#: call them reflexively: live round (a) of review v5r1, a 0.5B model called
#: find_tools and load_tools for "Reply with just: hi". Named literally here,
#: so a rename in the runtime fails this file instead of passing it.
_SCAFFOLDING_TOOLS = (
    "find_tools",
    "load_tools",
    "read_agent_messages",
    "search_run_log",
    "run_log_stats",
    "run_log_slice",
)


def _dispatched(name: str, call_id: str) -> tuple[dict, dict]:
    return {**_tool_call(name), "call_id": call_id}, _succeeded(name, call_id)


def _set_blob(profile, run_id: str, steps) -> None:
    runs = _runs_db(profile)
    try:
        with runs.transaction() as connection:
            connection.execute(
                "UPDATE agent_runs SET steps = ? WHERE id = ?",
                (
                    json.dumps(
                        [{"index": index, **step} for index, step in enumerate(steps)]
                    ),
                    run_id,
                ),
            )
    finally:
        runs.close()


@pytest.mark.parametrize("name", _SCAFFOLDING_TOOLS)
def test_a_profile_whose_only_calls_were_runtime_scaffolding_stays_light(
    profile, name
) -> None:
    """Calling the runtime's own discovery, run-log or inbox tool is not
    using an agent feature. Each call here ran (``success``), so only the
    exclusion keeps the profile light."""
    _record_run(profile, {"kind": "model", "summary": "hi"}, *_dispatched(name, "c-1"))
    before = profile.config_path.read_bytes()

    result = _run(profile)

    assert (result.outcome, result.signal) == (UpgradeOutcome.LIGHT, None)
    assert profile.config_path.read_bytes() == before
    assert _marker_recorded(profile)
    assert light_surface_configured() is True


def test_reflexive_discovery_for_a_plain_hi_stays_light(profile) -> None:
    """Live round (a)'s shape: find_tools, then load_tools, then the answer."""
    _record_run(
        profile,
        {"kind": "model", "summary": ""},
        *_dispatched("find_tools", "call_0"),
        {"kind": "model", "summary": ""},
        *_dispatched("load_tools", "call_0"),
        {"kind": "model", "summary": "hi"},
    )

    assert _run(profile).outcome is UpgradeOutcome.LIGHT


@pytest.mark.parametrize("storage", ["step-log", "pre-v13-blob"])
def test_a_real_tool_call_after_discovery_still_counts(profile, storage) -> None:
    """A tool that discovery loaded and the model then called records its own
    call, so excluding the scaffolding never loses real use."""
    steps = (
        *_dispatched("find_tools", "c-1"),
        *_dispatched("load_tools", "c-2"),
        *_dispatched("web_search", "c-3"),
    )
    if storage == "step-log":
        _record_run(profile, *steps)
    else:
        _set_blob(profile, _record_run(profile), steps)

    result = _run(profile)

    assert (result.outcome, result.signal) == (UpgradeOutcome.KEPT_ON, SIGNAL_TOOL_CALL)


def test_scaffolding_in_a_pre_v13_json_blob_stays_light(profile) -> None:
    run_id = _record_run(profile)
    _set_blob(
        profile,
        run_id,
        [step for name in _SCAFFOLDING_TOOLS for step in _dispatched(name, "c-1")],
    )

    assert _run(profile).outcome is UpgradeOutcome.LIGHT


def test_the_served_companions_runs_database_counts_too(profile) -> None:
    """Review round 1 (F5-6): phone sends run on their own runs database,
    ``<user_data>/mobile/runs.db``, and got the full agent surface before
    the light surface -- so a companion user's tool use lives only there."""
    companion = profile.data / "mobile" / "runs.db"
    companion.parent.mkdir(mode=0o700)
    runs = owned_agent_runs_db(companion, client_id="mobile-service")
    try:
        run_id = runs.create_run(conversation_id="phone-1", agent_kind="primary")
        runs.insert_steps_at_indices(run_id, [(0, {"index": 0, **_tool_call("web_fetch")})])
    finally:
        runs.close()
    assert not profile.runs_path.exists()

    result = run_full_agent_tools_upgrade(
        workspace_db=profile.workspace_db,
        agent_runs_path=profile.runs_path,
        companion_runs_path=companion,
    )

    assert (result.outcome, result.signal) == (UpgradeOutcome.KEPT_ON, SIGNAL_TOOL_CALL)
    # Neither database was created by the read.
    assert not profile.runs_path.exists()


def test_an_absent_companion_runs_database_is_no_signal(profile) -> None:
    result = run_full_agent_tools_upgrade(
        workspace_db=profile.workspace_db,
        agent_runs_path=profile.runs_path,
        companion_runs_path=profile.data / "mobile" / "runs.db",
    )

    assert result.outcome is UpgradeOutcome.LIGHT
    assert not (profile.data / "mobile").exists()


def test_a_fresh_profile_with_no_runs_database_is_not_given_one(profile) -> None:
    """The runs database is read only if it exists; never created."""
    assert not profile.runs_path.exists()

    result = _run(profile)

    assert result.outcome is UpgradeOutcome.LIGHT
    assert not profile.runs_path.exists()


def test_a_malformed_step_row_does_not_hide_a_later_tool_call(profile) -> None:
    run_id = _record_run(profile, _tool_call("fs_list"))
    runs = _runs_db(profile)
    try:
        with runs.transaction() as connection:
            connection.execute(
                "INSERT INTO agent_run_steps (run_id, seq, payload, created_at) "
                "VALUES (?, ?, ?, ?)",
                (run_id, 99, "{not json tool_call", "2026-11-05T00:00:00Z"),
            )
    finally:
        runs.close()

    result = _run(profile)

    assert result.outcome is UpgradeOutcome.KEPT_ON


# --------------------------------------------------------------------------
# AC#3: at most once; a later "off" is never switched back on
# --------------------------------------------------------------------------


def test_the_workspace_backfills_own_marker_does_not_stop_the_upgrade(
    profile,
) -> None:
    """Review v5r1 (F1): the marker shares ``workspace_agent_backfill`` with
    the workspace agent backfill's ``assistant_defaults`` row, which nearly
    every real pre-upgrade profile already has -- that backfill marks itself
    done at every launch where its wiring is available, even with nothing to
    backfill. Read as this upgrade's marker, it would stop the upgrade on
    every real profile before it looked, and AC#1 would never fire."""
    profile.workspace_db.mark_agent_backfill_complete()  # dev's own row
    _bind_folder(profile)

    result = _run(profile)

    assert (result.outcome, result.signal) == (
        UpgradeOutcome.KEPT_ON,
        SIGNAL_WORKSPACE_BINDING,
    )
    assert _raw(profile)["tools"]["full_agent_tools_enabled"] is True


def test_recording_the_upgrade_does_not_mark_the_workspace_backfill_done(
    profile,
) -> None:
    """The converse: this upgrade's marker must never stand in for the
    workspace assistant-defaults backfill, or that backfill would never run."""
    assert profile.workspace_db.is_agent_backfill_complete() is False

    assert _run(profile).outcome is UpgradeOutcome.LIGHT

    assert _marker_recorded(profile)
    assert profile.workspace_db.is_agent_backfill_complete() is False


def test_agent_use_that_starts_after_the_upgrade_ran_turns_nothing_on(
    profile,
) -> None:
    assert _run(profile).outcome is UpgradeOutcome.LIGHT
    before = profile.config_path.read_bytes()

    _bind_folder(profile)
    _define_subagent(profile)

    assert _run(profile).outcome is UpgradeOutcome.ALREADY_RECORDED
    assert profile.config_path.read_bytes() == before
    assert light_surface_configured() is True


def test_turning_full_agent_tools_off_after_the_upgrade_stays_off(profile) -> None:
    from tldw_chatbook.config import save_setting_to_cli_config

    _bind_folder(profile)
    assert _run(profile).outcome is UpgradeOutcome.KEPT_ON
    assert save_setting_to_cli_config("tools", "full_agent_tools_enabled", False)

    assert _run(profile).outcome is UpgradeOutcome.ALREADY_RECORDED
    assert _raw(profile)["tools"]["full_agent_tools_enabled"] is False

    # Even with the marker lost (a replaced workspaces database), the
    # explicit "off" is the user's and is left alone.
    fresh = WorkspaceDB(profile.data / "replaced.db", client_id="upgrade-test")
    try:
        result = run_full_agent_tools_upgrade(
            workspace_db=fresh, agent_runs_path=profile.runs_path
        )
    finally:
        fresh.close()
    assert result.outcome is UpgradeOutcome.EXPLICIT
    assert _raw(profile)["tools"]["full_agent_tools_enabled"] is False
    assert light_surface_configured() is True


def test_a_lost_marker_reruns_the_upgrade_on_todays_signals(profile) -> None:
    """The marker lives in the workspaces database, so replacing that
    database makes the next launch run the upgrade again. A rerun writes
    only when the raw config has no key at all and only ``true``, so an
    explicit ``false`` (the user turned it off) is never touched (the test
    above).

    Review v5r1 (R1-3) corrected round 1's F4-5 claim that this is "safe by
    construction": the rerun reads TODAY's signals, not only agent use from
    before the light surface. Here a profile the first run left light later
    gains a sub-agent definition (Settings > Agents works with Full agent
    tools off), the marker is lost, and the rerun turns Full agent tools on
    although the user never opted in. Review v5r2 (G532-R2-2) ruled this
    the scope, with no second marker: AC#3 says a profile whose workspaces
    database is replaced without the record is checked again, and the
    explicit "off" above is still never touched."""
    assert _run(profile).outcome is UpgradeOutcome.LIGHT
    _define_subagent(profile)

    replaced = WorkspaceDB(profile.data / "replaced.db", client_id="upgrade-test")
    try:
        result = run_full_agent_tools_upgrade(
            workspace_db=replaced, agent_runs_path=profile.runs_path
        )
        assert replaced.is_agent_backfill_complete(FULL_AGENT_TOOLS_UPGRADE_MARKER)
    finally:
        replaced.close()

    assert (result.outcome, result.signal) == (
        UpgradeOutcome.KEPT_ON,
        SIGNAL_AGENT_DEFINITION,
    )
    assert _raw(profile)["tools"]["full_agent_tools_enabled"] is True


# --------------------------------------------------------------------------
# AC#4: an explicit value is left exactly as it is
# --------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["true", "false"])
def test_an_explicit_value_is_left_exactly_as_it_is(profile, value) -> None:
    profile.config_path.write_text(
        PRE_UPGRADE_CONFIG + f"full_agent_tools_enabled = {value}  # mine\n",
        encoding="utf-8",
    )
    before = profile.config_path.read_bytes()
    _bind_folder(profile)

    result = _run(profile)

    assert result.outcome is UpgradeOutcome.EXPLICIT
    assert profile.config_path.read_bytes() == before
    assert _marker_recorded(profile)


def test_a_value_set_while_the_upgrade_ran_wins_under_the_write_lock(
    profile,
) -> None:
    """The write re-reads the raw file under the lock and never overwrites."""
    from tldw_chatbook.config import save_setting_to_cli_config

    assert save_setting_to_cli_config("tools", "full_agent_tools_enabled", False)
    before = profile.config_path.read_bytes()

    assert _write_full_agent_tools_on() is False
    assert profile.config_path.read_bytes() == before


# --------------------------------------------------------------------------
# AC#5: failures stay light, write nothing, retry, and log no user content
# --------------------------------------------------------------------------


@pytest.fixture
def captured_logs():
    """What the upgrade module itself logs (the DB and config layers log
    their own paths at INFO; those are theirs, not this module's)."""
    lines: list[str] = []
    handle = logger.add(
        lines.append,
        format="{level} {message}",
        level="DEBUG",
        filter="tldw_chatbook.Agents.full_agent_tools_upgrade",
    )
    try:
        yield lines
    finally:
        logger.remove(handle)


def test_an_unreadable_runs_database_fails_closed_and_retries(
    profile, captured_logs
) -> None:
    profile.runs_path.write_bytes(b"this is not an sqlite database " * 64)
    profile.runs_path.chmod(0o600)
    before = profile.config_path.read_bytes()

    result = _run(profile)

    assert result.outcome is UpgradeOutcome.FAILED
    assert result.error_type
    assert profile.config_path.read_bytes() == before
    assert not _marker_recorded(profile)
    assert light_surface_configured() is True
    logged = "\n".join(captured_logs)
    assert "upgrade check failed" in logged
    assert str(profile.tmp_path) not in logged

    # Nothing was recorded, so the next launch tries again.
    profile.runs_path.unlink()
    assert _run(profile).outcome is UpgradeOutcome.LIGHT


def test_detection_past_its_time_budget_fails_closed(profile) -> None:
    _record_run(profile, _tool_call("fs_list"))
    before = profile.config_path.read_bytes()

    result = _run(profile, budget_seconds=0.0)

    assert (result.outcome, result.error_type) == (
        UpgradeOutcome.FAILED,
        "_DetectionTimeout",
    )
    assert profile.config_path.read_bytes() == before
    assert not _marker_recorded(profile)


def test_a_read_interrupted_mid_query_fails_closed(profile, monkeypatch) -> None:
    """The progress handler that enforces the budget can stop any query."""
    from tldw_chatbook.Agents import full_agent_tools_upgrade as upgrade

    _record_run(profile, _tool_call("fs_list"))
    before = profile.config_path.read_bytes()
    monkeypatch.setattr(upgrade, "_deadline_handler", lambda deadline: lambda: 1)
    monkeypatch.setattr(upgrade, "_BUDGET_CHECK_STEPS", 1)

    result = _run(profile)

    assert (result.outcome, result.error_type) == (
        UpgradeOutcome.FAILED,
        "OperationalError",
    )
    assert profile.config_path.read_bytes() == before
    assert not _marker_recorded(profile)


def test_a_config_write_that_does_not_land_records_no_marker(
    profile, monkeypatch
) -> None:
    import tldw_chatbook.config as config_module

    _bind_folder(profile)
    before = profile.config_path.read_bytes()
    def refused(*_args):
        raise OSError("disk full")

    monkeypatch.setattr(config_module, "insert_absent_cli_config_bool", refused)

    result = _run(profile)

    assert result.outcome is UpgradeOutcome.FAILED
    assert profile.config_path.read_bytes() == before
    assert not _marker_recorded(profile)


def _boot_worker_run(profile, app_config: dict, calls: list[str]):
    return run_for_profile(
        workspace_db=profile.workspace_db,
        chachanotes_db=SimpleNamespace(db_path=profile.data / "ChaChaNotes.db"),
        app_config=app_config,
        call_from_thread=_mirroring_call_from_thread(calls),
    )


def _assert_saved_on_and_reported_on(profile, result, app_config, calls, logged):
    """The line landed, so the run says Full agent tools is on, and so do
    the running app's config (setup's Tools step and Summary) and the log."""
    assert (result.outcome, result.signal) == (
        UpgradeOutcome.KEPT_ON,
        SIGNAL_WORKSPACE_BINDING,
    )
    assert _raw(profile)["tools"]["full_agent_tools_enabled"] is True
    assert calls == ["_mirror_into_app_config"]
    assert app_config["tools"] == {
        "read_file_enabled": True,
        "full_agent_tools_enabled": True,
    }
    assert "outcome=kept_on signal=workspace_binding" in logged
    assert "light tool set" not in logged
    assert str(profile.tmp_path) not in logged


def test_a_refresh_that_fails_after_the_line_is_saved_reports_full_agent_tools_on(
    profile, monkeypatch, captured_logs
) -> None:
    """Pre-merge review 2026-11-12 (item 2): the runtime refresh after the
    write raised (``ConfigPostCommitError``) with the line already on disk.
    That was FAILED: the log said plain chat keeps the light set, and
    ``app_config`` was not mirrored, so setup showed Full agent tools off
    while sends, reading the saved file, planned the full surface.

    The failed write's in-memory config is rolled back (the config
    participants restore it); the file is not, so the session's next
    throttled stat (``_CONFIG_STAT_THROTTLE_SECONDS``) reloads it."""
    import tldw_chatbook.config as config_module

    _bind_folder(profile)
    publish = config_module._publish_runtime_config_unlocked

    def refresh_fails(*_args, **_kwargs):
        raise ValueError("Configuration runtime reload failed")

    monkeypatch.setattr(
        config_module, "_publish_runtime_config_unlocked", refresh_fails
    )
    app_config = {"tools": {"read_file_enabled": True}}
    calls: list[str] = []

    result = _boot_worker_run(profile, app_config, calls)

    _assert_saved_on_and_reported_on(
        profile, result, app_config, calls, "\n".join(captured_logs)
    )
    assert (result.unfinished_step, result.error_type) == (
        "runtime_refresh",
        "ConfigPostCommitError",
    )
    monkeypatch.setattr(config_module, "_publish_runtime_config_unlocked", publish)
    # This session's sends read the saved file at its next throttled stat.
    monkeypatch.setattr(config_module, "_CONFIG_STAT_THROTTLE_SECONDS", 0.0)
    assert light_surface_configured() is False
    # The next launch finishes it: the saved value is explicit, so it records
    # the marker and leaves the file alone.
    written = profile.config_path.read_bytes()
    assert _run(profile).outcome is UpgradeOutcome.EXPLICIT
    assert _marker_recorded(profile)
    assert profile.config_path.read_bytes() == written


def test_a_marker_write_that_fails_after_the_line_is_saved_reports_full_agent_tools_on(
    profile, monkeypatch, captured_logs
) -> None:
    """Pre-merge review 2026-11-12 (item 2): the marker write raised after a
    successful insert. That was FAILED, with the line on disk."""
    import sqlite3

    _bind_folder(profile)
    record = profile.workspace_db.mark_agent_backfill_complete
    failing = [True]

    def mark(key):
        if failing[0]:
            raise sqlite3.OperationalError("database is locked")
        return record(key)

    monkeypatch.setattr(profile.workspace_db, "mark_agent_backfill_complete", mark)
    app_config = {"tools": {"read_file_enabled": True}}
    calls: list[str] = []

    result = _boot_worker_run(profile, app_config, calls)

    logged = "\n".join(captured_logs)
    _assert_saved_on_and_reported_on(profile, result, app_config, calls, logged)
    assert (result.unfinished_step, result.error_type) == (
        "marker",
        "OperationalError",
    )
    assert "database is locked" not in logged
    assert light_surface_configured() is False
    assert not _marker_recorded(profile)
    # The next launch finishes it, as above.
    failing[0] = False
    written = profile.config_path.read_bytes()
    assert _run(profile).outcome is UpgradeOutcome.EXPLICIT
    assert _marker_recorded(profile)
    assert profile.config_path.read_bytes() == written


def test_a_marker_write_that_fails_with_nothing_written_still_fails_closed(
    profile, monkeypatch
) -> None:
    """Control for the two above: with no signal nothing is written, so a
    failed marker write is still a failure (retried next launch)."""
    import sqlite3

    before = profile.config_path.read_bytes()

    def mark(_key):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(profile.workspace_db, "mark_agent_backfill_complete", mark)

    result = _run(profile)

    assert (result.outcome, result.error_type) == (
        UpgradeOutcome.FAILED,
        "OperationalError",
    )
    assert profile.config_path.read_bytes() == before
    assert light_surface_configured() is True


def test_a_missing_workspaces_database_fails_closed(profile) -> None:
    result = run_full_agent_tools_upgrade(
        workspace_db=None, agent_runs_path=profile.runs_path
    )

    assert result.outcome is UpgradeOutcome.FAILED
    assert light_surface_configured() is True


def test_logs_name_the_outcome_and_signal_but_no_path_or_tool(
    profile, captured_logs
) -> None:
    _record_run(profile, _tool_call("mcp__my_private_server__lookup"))

    assert _run(profile).outcome is UpgradeOutcome.KEPT_ON

    logged = "\n".join(captured_logs)
    assert "outcome=kept_on signal=tool_call" in logged
    assert "my_private_server" not in logged
    assert str(profile.tmp_path) not in logged


# --------------------------------------------------------------------------
# The app's boot-worker body
# --------------------------------------------------------------------------


def _mirroring_call_from_thread(calls: list[str]):
    def call_from_thread(function, *args):
        calls.append(function.__name__)
        return function(*args)

    return call_from_thread


@pytest.mark.parametrize(
    ("seed", "signal"),
    [
        (_bind_folder, SIGNAL_WORKSPACE_BINDING),
        # Review round 1 (F2-2): the other three signals reach production only
        # through the runs database the app finds beside its ChaChaNotes file.
        (_define_subagent, SIGNAL_AGENT_DEFINITION),
        (lambda profile: _record_run(profile, _tool_call("fs_list")), SIGNAL_TOOL_CALL),
        (lambda profile: _record_run(profile, agent_kind="subagent"), SIGNAL_SUBAGENT_RUN),
    ],
    ids=["folder-binding", "subagent-definition", "tool-call-run", "subagent-run"],
)
def test_the_boot_worker_body_finds_the_runs_database_beside_chachanotes(
    profile, seed, signal
) -> None:
    seed(profile)
    calls: list[str] = []
    app_config = {"tools": {"read_file_enabled": True}}

    result = run_for_profile(
        workspace_db=profile.workspace_db,
        # Production's own derivation: agent_runs.db beside ChaChaNotes.
        chachanotes_db=SimpleNamespace(db_path=profile.data / "ChaChaNotes.db"),
        app_config=app_config,
        call_from_thread=_mirroring_call_from_thread(calls),
    )

    assert (result.outcome, result.signal) == (UpgradeOutcome.KEPT_ON, signal)
    assert calls == ["_mirror_into_app_config"]
    assert app_config["tools"] == {
        "read_file_enabled": True,
        "full_agent_tools_enabled": True,
    }


@pytest.mark.parametrize(
    "chachanotes_db",
    [None, SimpleNamespace(db_path=":memory:"), SimpleNamespace(db_path=None)],
    ids=["no-chachanotes", "in-memory", "no-path"],
)
def test_an_unknown_runs_database_location_fails_closed_and_retries(
    profile, chachanotes_db, captured_logs
) -> None:
    """Review round 1 (F3-4): with ChaChaNotes unavailable (the app sets it to
    None when it fails to open) the runs database cannot be found. That was
    read as "no signal" and the profile was marked done for good; a profile
    whose only signal is a sub-agent definition lost its tools for ever."""
    _define_subagent(profile)
    before = profile.config_path.read_bytes()

    result = run_for_profile(
        workspace_db=profile.workspace_db,
        chachanotes_db=chachanotes_db,
        app_config={},
        call_from_thread=_mirroring_call_from_thread([]),
    )

    assert result.outcome is UpgradeOutcome.FAILED
    assert profile.config_path.read_bytes() == before
    assert not _marker_recorded(profile)
    assert "upgrade check failed" in "\n".join(captured_logs)
    # The next launch, with ChaChaNotes back, finds the definition.
    retried = run_for_profile(
        workspace_db=profile.workspace_db,
        chachanotes_db=SimpleNamespace(db_path=profile.data / "ChaChaNotes.db"),
        app_config={},
        call_from_thread=_mirroring_call_from_thread([]),
    )
    assert (retried.outcome, retried.signal) == (
        UpgradeOutcome.KEPT_ON,
        SIGNAL_AGENT_DEFINITION,
    )


def test_an_unknown_runs_database_does_not_matter_once_recorded(profile) -> None:
    assert _run(profile).outcome is UpgradeOutcome.LIGHT

    result = run_for_profile(
        workspace_db=profile.workspace_db,
        chachanotes_db=None,
        app_config={},
        call_from_thread=_mirroring_call_from_thread([]),
    )

    assert result.outcome is UpgradeOutcome.ALREADY_RECORDED


def test_the_boot_worker_body_reads_the_companion_runs_database(profile) -> None:
    """The served companion keeps its runs in ``get_user_data_dir()/mobile``
    (``Web_Server/serve.py``); the boot worker looks there too. This
    profile's user data directory is the per-test sandbox's."""
    from tldw_chatbook.config import get_user_data_dir

    companion = Path(get_user_data_dir()) / "mobile" / "runs.db"
    assert profile.tmp_path in companion.parents  # never the real profile
    companion.parent.mkdir(mode=0o700)
    runs = owned_agent_runs_db(companion, client_id="mobile-service")
    try:
        runs.create_run(conversation_id="phone-1", agent_kind="subagent")
    finally:
        runs.close()

    result = run_for_profile(
        workspace_db=profile.workspace_db,
        chachanotes_db=SimpleNamespace(db_path=profile.data / "ChaChaNotes.db"),
        app_config={},
        call_from_thread=_mirroring_call_from_thread([]),
    )

    assert (result.outcome, result.signal) == (
        UpgradeOutcome.KEPT_ON,
        SIGNAL_SUBAGENT_RUN,
    )


# --------------------------------------------------------------------------
# tldw-serve runs the same check before it accepts a connection
# (review v5r2, G532-R2-1)
# --------------------------------------------------------------------------


@pytest.fixture
def served(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A profile as ``tldw-serve`` finds it: a real config.toml with one tool
    switched on by itself (``read_file``) and no ``full_agent_tools_enabled``,
    and the data paths the config getters resolve (the per-test sandbox's).
    No database exists yet: the profile is first used through the server."""
    config_path = tmp_path / "config" / "config.toml"
    config_path.parent.mkdir(mode=0o700)
    config_path.write_text(PRE_UPGRADE_CONFIG, encoding="utf-8")
    config_path.chmod(0o600)
    select_config_source(monkeypatch, str(config_path), globals())
    from tldw_chatbook.config import (
        get_chachanotes_db_path,
        get_user_data_dir,
        get_workspaces_db_path,
    )

    served = SimpleNamespace(
        config_path=config_path,
        workspaces=Path(get_workspaces_db_path()),
        agent_runs=Path(get_chachanotes_db_path()).parent / "agent_runs.db",
        companion=Path(get_user_data_dir()) / "mobile" / "runs.db",
    )
    for path in (served.workspaces, served.agent_runs, served.companion):
        assert tmp_path in path.parents  # never the real profile
        assert not path.exists()
    return served


def _serve(monkeypatch: pytest.MonkeyPatch, while_serving) -> None:
    """Run ``tldw-serve``'s real entry point, ``run_web_server``.

    Only the server object is a stand-in: its ``serve()`` is where the real
    one binds the port and accepts the phone's requests, so
    ``while_serving`` runs exactly when the first phone send could.
    """
    from tldw_chatbook.Web_Server import serve as serve_module

    class _Server:
        public_url = None

        def serve(self, debug: bool = False) -> None:
            while_serving()

    monkeypatch.setattr(serve_module, "check_web_server_available", lambda: True)
    monkeypatch.setattr(serve_module, "create_server", lambda **_kwargs: _Server())
    # Host, port, title and debug are passed, so the [web_server] table only
    # supplies defaults nobody reads.
    monkeypatch.setattr(
        serve_module,
        "get_cli_setting",
        lambda section, key=None, default=None: default,
    )
    serve_module.run_web_server(host="127.0.0.1", port=8000, title="t", debug=False)


def _served_marker_recorded(served) -> bool:
    if not served.workspaces.is_file():
        return False
    workspace_db = WorkspaceDB(served.workspaces, client_id="upgrade-test")
    try:
        return workspace_db.is_agent_backfill_complete(FULL_AGENT_TOOLS_UPGRADE_MARKER)
    finally:
        workspace_db.close()


def _record_phone_run(path: Path, *steps: dict) -> None:
    """Write the native runs and steps for a simulated phone send."""
    path.parent.mkdir(mode=0o700, exist_ok=True)
    runs = owned_agent_runs_db(path, client_id="mobile-service")
    try:
        run_id = runs.create_run(conversation_id="phone-1", agent_kind="primary")
        runs.insert_steps_at_indices(
            run_id,
            [(index, {"index": index, **step}) for index, step in enumerate(steps)],
        )
    finally:
        runs.close()


def test_a_fresh_profile_first_used_through_tldw_serve_stays_light(
    served, monkeypatch
) -> None:
    """The failure G532-R2-1 found: a fresh profile first used through
    ``tldw-serve``, with ``read_file`` switched on by itself. The light
    surface offers that tool, so one phone send that reads a file left a
    dispatched non-light call and the app's first launch afterwards read
    it as agent use and turned Full agent tools on for a profile that
    never opted in. A current phone send writes the shared Console store.
    The server records the check before it accepts a connection, while
    the profile has no signal."""
    before = served.config_path.read_bytes()
    recorded_when_serving: list[bool] = []

    def phone_send() -> None:
        recorded_when_serving.append(_served_marker_recorded(served))
        _record_phone_run(served.agent_runs, *_dispatched("read_file", "call_0"))

    _serve(monkeypatch, phone_send)

    assert recorded_when_serving == [True], (
        "the server accepted connections before the check recorded the profile"
    )
    assert served.config_path.read_bytes() == before

    # The app's first launch afterwards: the check is already recorded, so
    # the phone's light-era read_file is never read as agent use.
    result = run_for_profile(
        workspace_db=WorkspaceDB(served.workspaces, client_id="upgrade-test"),
        chachanotes_db=SimpleNamespace(db_path=served.agent_runs.parent / "ChaChaNotes.db"),
        app_config={},
        call_from_thread=_mirroring_call_from_thread([]),
    )

    assert result.outcome is UpgradeOutcome.ALREADY_RECORDED
    assert served.config_path.read_bytes() == before
    assert light_surface_configured() is True


def test_a_phone_only_profile_from_before_the_light_surface_is_upgraded_at_serve_start(
    served, monkeypatch
) -> None:
    """A profile used only from the phone before the light surface (its
    replies ran ``web_fetch`` on the full surface) keeps Full agent tools:
    the server adds the one line before it accepts a connection, so the
    next phone send already plans the full surface."""
    _record_phone_run(served.companion, *_dispatched("web_fetch", "call_0"))
    before = served.config_path.read_text(encoding="utf-8")
    when_serving: list[tuple[bool, str]] = []

    def phone_send() -> None:
        when_serving.append(
            (
                light_surface_configured(),
                served.config_path.read_text(encoding="utf-8"),
            )
        )

    _serve(monkeypatch, phone_send)

    assert len(when_serving) == 1
    light, text = when_serving[0]
    assert light is False, "the next phone send would still plan the light set"
    assert _added_and_removed(before, text) == (
        ["full_agent_tools_enabled = true\n"],
        [],
    )
    assert _served_marker_recorded(served)


def test_a_serve_start_check_that_fails_writes_nothing_and_still_serves(
    served, monkeypatch, captured_logs
) -> None:
    """Fail closed: an unreadable companion runs database fails the check;
    the server still starts, nothing is written, no marker is recorded (the
    next start or launch retries), and the log names only the error type."""
    served.companion.parent.mkdir(mode=0o700)
    served.companion.write_bytes(b"this is not an sqlite database " * 64)
    served.companion.chmod(0o600)
    before = served.config_path.read_bytes()
    served_once: list[bool] = []

    _serve(monkeypatch, lambda: served_once.append(light_surface_configured()))

    assert served_once == [True]
    assert served.config_path.read_bytes() == before
    assert not _served_marker_recorded(served)
    logged = "\n".join(captured_logs)
    assert "upgrade check failed" in logged
    assert str(served.companion.parent) not in logged


def test_a_workspaces_database_that_cannot_open_fails_closed_at_serve_start(
    served, monkeypatch, captured_logs
) -> None:
    served.workspaces.mkdir(mode=0o700)  # a directory where the file belongs
    before = served.config_path.read_bytes()
    served_once: list[bool] = []

    _serve(monkeypatch, lambda: served_once.append(light_surface_configured()))

    assert served_once == [True]
    assert served.config_path.read_bytes() == before
    assert "upgrade check failed" in "\n".join(captured_logs)


# TASK-43755 (owner decision 2026-12-03, "Hold until the check lands"): a
# Console send planned while the check is pending or running waits for it.
# The hold sits in the runtime's first-send source scope, which every Console
# send route enters before it captures the turn's configuration.

_CHECK = "full_agent_tools_upgrade"


def _scope_runtime(gate):
    """A runtime with only what the first-send source scope reads.

    It holds on the app's own predicate (``TldwCli`` wires it at
    construction), read over ``gate``.
    """
    import threading
    from functools import partial

    from tldw_chatbook.app import TldwCli
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime

    runtime = object.__new__(ConsoleRuntime)
    runtime._execution_capacity_lock = threading.RLock()
    runtime._first_send_sources = 0
    runtime._first_send_publishing = False
    runtime._first_send_task = None
    runtime._first_send_wakeup = None
    runtime._first_send_loop = None
    runtime._tools_check_pending = partial(
        TldwCli._full_agent_tools_check_pending, SimpleNamespace(_boot_worker_gate=gate)
    )
    return runtime


def _boot_gate(state: str):
    from tldw_chatbook.Utils.boot_worker_policy import StaggeredBootWorkerGate

    gate = StaggeredBootWorkerGate(("actor_pack_recovery", _CHECK, "later"), 1)
    gate.admit()  # recovery runs first; the check waits behind it
    if state in ("in_flight", "done", "closed"):
        gate.complete("actor_pack_recovery")
        gate.admit()
    if state == "done":
        gate.complete(_CHECK)
    if state == "closed":
        gate.close()  # shutdown while the check runs: nothing to wait for
    return gate


async def _enter(runtime, entered):
    async with runtime._first_send_source_scope_async():
        entered.append(True)


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["pending", "in_flight"])
async def test_a_console_send_waits_for_the_check_then_goes_on(state) -> None:
    import asyncio

    gate = _boot_gate(state)
    runtime = _scope_runtime(gate)
    entered: list[bool] = []
    task = asyncio.create_task(_enter(runtime, entered))
    await asyncio.sleep(0.3)
    assert not entered, "a send was planned while the check could still write config"
    if state == "pending":
        gate.complete("actor_pack_recovery")
        gate.admit()
        await asyncio.sleep(0.15)
        assert not entered, "a send was planned while the check was running"
    # Any outcome ends the check's worker: a written key, LIGHT, or a failure.
    gate.complete(_CHECK)
    await asyncio.wait_for(task, 5)
    assert entered == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["no_gate", "done", "closed"])
async def test_a_console_send_with_no_pending_check_is_not_delayed(state) -> None:
    import asyncio

    gate = None if state == "no_gate" else _boot_gate(state)
    entered: list[bool] = []
    task = asyncio.create_task(_enter(_scope_runtime(gate), entered))
    await asyncio.sleep(0)  # one step: the scope enters without suspending
    assert task.done() and entered == [True]


@pytest.mark.asyncio
async def test_a_check_that_does_not_land_in_time_refuses_the_send_by_name(
    monkeypatch,
) -> None:
    from tldw_chatbook.Agents import full_agent_tools_upgrade as upgrade

    monkeypatch.setattr(upgrade, "SEND_HOLD_SECONDS", 0.2, raising=False)
    runtime = _scope_runtime(_boot_gate("in_flight"))
    entered: list[bool] = []
    with pytest.raises(RuntimeError) as refused:
        await _enter(runtime, entered)
    assert str(refused.value) == (
        "Agent tools are still being set up. Your draft was kept; send again in a moment."
    )
    assert not entered and runtime._first_send_sources == 0


# Review round 2 (items 6 and 7): the routes that enter the scope without the
# composer's own handler (queue, mobile/fleet submit, queue dispatch, change
# revert) name the refusal too, with the draft / queue entry / changes kept.

_SEND_COPY = "Agent tools are still being set up. Your draft was kept; send again in a moment."


def _short_hold(monkeypatch):
    from tldw_chatbook.Agents import full_agent_tools_upgrade as upgrade

    monkeypatch.setattr(upgrade, "SEND_HOLD_SECONDS", 0.2)


@pytest.mark.asyncio
async def test_a_queued_prompt_waiting_on_the_check_is_refused_by_name(monkeypatch) -> None:
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
    from tldw_chatbook.Chat.console_prompt_queue import QueueMutationStatus

    from tldw_chatbook.Chat.console_prompt_queue import ConsolePromptQueueRegistry

    _short_hold(monkeypatch)
    registry = ConsolePromptQueueRegistry()
    registry.begin_chain("s", context_epoch=1, expected_revision=0)
    chained = registry.snapshot("s")
    first = registry.admit(
        "s", text="already queued", expected_revision=chained.revision
    )
    assert first.status is QueueMutationStatus.APPLIED
    before = registry.snapshot("s")
    controller = SimpleNamespace(
        _hooks_v2_runtime=_scope_runtime(_boot_gate("in_flight")),
        _maintenance_calls={},
        _maintenance_paused=False,
        prompt_queue_registry=registry,
    )
    result = await ConsoleChatController.queue_prompt(
        controller, "s", text="later", expected_revision=before.revision
    )
    assert result.status is QueueMutationStatus.INVALID
    assert result.detail == _SEND_COPY
    # The refusal kept the real queue as it was: same entry, same revision.
    after = registry.snapshot("s")
    assert after == before and after.total_count == 1


@pytest.mark.asyncio
async def test_a_submit_from_a_wake_or_mobile_route_is_refused_by_name(monkeypatch) -> None:
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController

    _short_hold(monkeypatch)
    controller = SimpleNamespace(
        _hooks_v2_runtime=_scope_runtime(_boot_gate("in_flight")),
        _maintenance_calls={},
        _maintenance_paused=False,
    )
    result = await ConsoleChatController.submit_draft(controller, "hello")
    assert (result.accepted, result.should_clear_draft) == (False, False)
    assert result.visible_copy == _SEND_COPY


@pytest.mark.asyncio
async def test_a_queue_dispatch_waiting_on_the_check_is_refused_by_name(monkeypatch) -> None:
    from tldw_chatbook.UI.Console_Modules.prompt_queue import (
        ConsolePromptDispatchStatus,
        ConsolePromptQueueUIController,
    )

    _short_hold(monkeypatch)
    notices: list[str] = []
    commits: list[str] = []
    runtime = _scope_runtime(_boot_gate("in_flight"))
    controller = SimpleNamespace(_hooks_v2_runtime=runtime)
    ui = SimpleNamespace(
        _launch_chain_async=None,
        _commit_captured_draft=lambda *a, **k: commits.append("captured"),
        _commit_queued_draft=lambda *a, **k: commits.append("queued"),
        _guardian_checker_getter=None,
        _blocked_reason_accessor=lambda: None,
        _setup_blocked_reason_accessor=lambda: "",
        _chat_controller_accessor=lambda: controller,
        _notify=lambda message, severity: notices.append(message),
    )
    result = await ConsolePromptQueueUIController.dispatch(ui, "hello", session_id="s")
    assert result.status is ConsolePromptDispatchStatus.REFUSED
    assert result.detail == _SEND_COPY and notices == [_SEND_COPY]
    # Nothing was committed, so the composer's draft is still the user's.
    assert commits == []


def _counting(runtime):
    """Count the hold's polls: the positive signal that a hold is waiting."""
    polls: list[int] = []
    inner = runtime._tools_check_pending

    def pending():
        polls.append(1)
        return inner()

    runtime._tools_check_pending = pending
    return polls


async def _until(condition) -> None:
    import asyncio

    for _ in range(600):  # 30 s hang guard
        if condition():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("condition never held")


def _undo_provider(runtime):
    return SimpleNamespace(_undo_native=SimpleNamespace(runtime=runtime))


@pytest.mark.asyncio
async def test_a_change_revert_waiting_on_the_check_says_the_changes_were_kept(
    monkeypatch,
) -> None:
    from tldw_chatbook.Workspaces import change_revert_ownership as owner
    from tldw_chatbook.Workspaces.change_tracking import RevertRefusedError

    _short_hold(monkeypatch)
    built: list[int] = []
    monkeypatch.setattr(owner, "_UndoConfirmation", lambda *a: built.append(1))
    runtime = _scope_runtime(_boot_gate("in_flight"))
    with pytest.raises(RevertRefusedError) as refused:
        await owner.capture_undo(_undo_provider(runtime))
    assert str(refused.value) == (
        "Agent tools are still being set up. Your changes were kept; undo again in a moment."
    )
    assert built == [] and runtime._first_send_sources == 0


@pytest.mark.asyncio
async def test_an_undo_held_for_the_check_captures_after_it_wrote_and_is_not_refused(
    monkeypatch,
) -> None:
    """The hold sits BEFORE the baseline: the check's write cannot refuse it."""
    import asyncio

    from tldw_chatbook import config
    from tldw_chatbook.Workspaces import change_revert_ownership as owner

    baselines: list[tuple[int, str]] = []

    class _Confirmation:
        def __init__(self, issuer, provider):
            self.config_identity = config.config_source_identity()
            baselines.append(self.config_identity)

        def still_current(self):  # what check_memory compares
            return config.config_source_identity() == self.config_identity

    monkeypatch.setattr(owner, "_UndoConfirmation", _Confirmation)
    gate = _boot_gate("in_flight")
    runtime = _scope_runtime(gate)
    polls = _counting(runtime)
    task = asyncio.create_task(owner.capture_undo(_undo_provider(runtime)))
    await _until(lambda: len(polls) >= 2)  # the hold is polling the check
    assert not task.done() and baselines == [], "captured while the check could write"
    monkeypatch.setattr(
        config, "_CONFIG_SOURCE_GENERATION", config._CONFIG_SOURCE_GENERATION + 1
    )
    gate.complete(_CHECK)  # the check wrote, then its worker ended
    undo = await asyncio.wait_for(task, 30)
    assert baselines == [config.config_source_identity()]
    assert undo.still_current()


# Item 2: a send pressed between the Console's first paint and ``_ui_ready``
# has no gate to find yet. Evidence (code trace): ``_push_initial_screen``
# sets ``_initial_screen_pushed`` and the Console composer is live from then;
# no send guard reads ``_ui_ready``; ``_post_mount_setup`` awaits before it
# sets ``_ui_ready``; the gate (and the check) is built synchronously after.
# So such a send can be in flight when the check writes; it holds instead.


def _app_view(*, pushed, ready, shutting=False, gate=None):
    from tldw_chatbook.app import TldwCli

    ns = SimpleNamespace(
        _boot_worker_gate=gate,
        _initial_screen_pushed=pushed,
        _ui_ready=ready,
        _shutting_down=shutting,
    )
    return TldwCli._full_agent_tools_check_pending(ns)


@pytest.mark.parametrize(
    ("kw", "expected"),
    [
        (dict(pushed=False, ready=False), False),  # no Console yet
        (dict(pushed=True, ready=False), True),  # first paint to ready
        (dict(pushed=True, ready=True), False),  # ready, gate not built (check skipped)
        (dict(pushed=True, ready=False, shutting=True), False),
    ],
)
def test_the_hold_covers_the_window_before_the_boot_gate_exists(kw, expected) -> None:
    assert _app_view(**kw) is expected


@pytest.mark.asyncio
async def test_a_send_pressed_before_ui_ready_waits_for_the_check() -> None:
    import asyncio

    from tldw_chatbook.app import TldwCli

    app = SimpleNamespace(
        _boot_worker_gate=None,
        _initial_screen_pushed=True,
        _ui_ready=False,
        _shutting_down=False,
    )
    runtime = _scope_runtime(None)
    runtime._tools_check_pending = lambda: TldwCli._full_agent_tools_check_pending(app)
    polls = _counting(runtime)
    entered: list[bool] = []
    task = asyncio.create_task(_enter(runtime, entered))
    await _until(lambda: len(polls) >= 2)  # held on the pre-gate predicate
    assert not entered
    app._ui_ready, app._boot_worker_gate = True, _boot_gate("in_flight")
    seen = len(polls)
    await _until(lambda: len(polls) >= seen + 2)  # still held on the real gate
    assert not entered, "went on while the check could still write"
    app._boot_worker_gate.complete(_CHECK)
    await asyncio.wait_for(task, 30)
    assert entered == [True]


def test_a_failed_post_mount_setup_ends_the_pre_ready_hold() -> None:
    import asyncio

    from tldw_chatbook.app import TldwCli

    async def boom():
        raise RuntimeError("setup failed")

    app = SimpleNamespace(
        _boot_worker_gate=None,
        _initial_screen_pushed=True,
        _ui_ready=False,
        _shutting_down=False,
        _post_mount_failed=False,
        _push_initial_screen=boom,
    )
    assert TldwCli._full_agent_tools_check_pending(app) is True
    asyncio.run(TldwCli._run_no_splash_post_mount_setup(app))
    assert TldwCli._full_agent_tools_check_pending(app) is False


def _workflow_decision():
    from tldw_chatbook.Agents.workflow_models import WorkflowDecision

    return WorkflowDecision(
        id="d1",
        workflow_id="w1",
        plan_revision=1,
        control_revision=1,
        phase_id="p1",
        action="resume",
        reason="remaining_ready",
    )


@pytest.mark.asyncio
async def test_a_remaining_workflow_phase_waits_for_the_check_then_proceeds(
    monkeypatch,
) -> None:
    import asyncio

    from tldw_chatbook.Chat import console_workflow_runs as runs

    monkeypatch.setattr(runs, "native_workflow_qualified", lambda: True)
    gate = _boot_gate("in_flight")
    runtime = _scope_runtime(gate)
    polls = _counting(runtime)
    monkeypatch.setattr(runs, "read_console_runtime", lambda _app: runtime)
    class _PastTheHold(Exception):
        """Raised by the first line after the hold: the stub's named stop."""

    reached: list[bool] = []

    stub_app = SimpleNamespace(console_runtime=runtime)
    runtime._app = stub_app

    class _Controller:
        app = stub_app
        _hooks_v2_runtime = runtime

        @property
        def _agent_bridge(self):
            reached.append(True)
            raise _PastTheHold

    controller = _Controller()
    task = asyncio.create_task(
        runs._accept_remaining_workflow_phase(
            controller, _workflow_decision(), command_id="c", session_id="s", binding=None
        )
    )
    await _until(lambda: len(polls) >= 2)
    assert not task.done() and reached == [], "proceeded while the check could write"
    gate.complete(_CHECK)
    with pytest.raises(_PastTheHold):
        await asyncio.wait_for(task, 30)
    assert reached == [True]


@pytest.mark.asyncio
async def test_a_remaining_workflow_phase_the_check_outlasts_is_refused_by_name(
    monkeypatch,
) -> None:
    from tldw_chatbook.Agents.automatic_work_budget import AutomaticWorkRefused
    from tldw_chatbook.Chat import console_workflow_runs as runs

    _short_hold(monkeypatch)
    monkeypatch.setattr(runs, "native_workflow_qualified", lambda: True)
    runtime = _scope_runtime(_boot_gate("in_flight"))
    app = SimpleNamespace(console_runtime=runtime)
    runtime._app = app
    monkeypatch.setattr(runs, "read_console_runtime", lambda _app: runtime)
    with pytest.raises(AutomaticWorkRefused) as refused:
        await runs._accept_remaining_workflow_phase(
            SimpleNamespace(app=app, _hooks_v2_runtime=runtime),
            _workflow_decision(),
            command_id="c",
            session_id="s",
            binding=None,
        )
    assert refused.value.reason == "tools_check_pending"
    assert runtime._first_send_sources == 0


@pytest.mark.asyncio
async def test_a_goal_iteration_the_check_outlasts_is_refused_before_it_captures(
    monkeypatch,
) -> None:
    from tldw_chatbook.Agents.automatic_work_budget import AutomaticWorkRefused
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime

    _short_hold(monkeypatch)
    runtime = _scope_runtime(_boot_gate("in_flight"))
    runtime._chat_controller = SimpleNamespace()  # touched after the hold only
    with pytest.raises(AutomaticWorkRefused) as refused:
        await ConsoleRuntime._submit_goal_iteration(
            runtime, "handoff", session_id="s", goal_authorization=None
        )
    assert refused.value.reason == "tools_check_pending"


# Chat start's skill-capture branch accepts its turn straight into the runtime
# (``accept_turn``), so it holds first. The other branch goes through
# ``submit_draft``, which holds.


class _SpyLedger:
    def __init__(self):
        self.aborted = []

    def abort_chat_start(self, attempt_id, *, owner_id):
        self.aborted.append(attempt_id)
        return True

    def _clear_chat_start_restriction(self, *a, **k):
        pass

    def _restrict_cleanup(self, *a, **k):  # pragma: no cover - not expected
        raise AssertionError("restriction retained")


def _chat_start_rig(monkeypatch, runtime):
    import asyncio
    import contextlib

    from tldw_chatbook.Chat import console_chat_start as start

    async def inline(_db, fn, *args, **kwargs):
        return fn(*args, **kwargs)

    monkeypatch.setattr(start, "run_owned_db_call", inline)
    accepted: list[str] = []
    runtime.accept_turn = lambda *a, **k: accepted.append("turn") or "turn-1"

    async def wait_for_turn(_turn):
        return None

    runtime.wait_for_turn = wait_for_turn
    ledger = _SpyLedger()
    app = SimpleNamespace(console_runtime=runtime)
    runtime._app = app
    controller = SimpleNamespace(
        _agent_wake_turn_sessions=set(),
        _hooks_v2_runtime=runtime,
        app=app,
        store=SimpleNamespace(preparation_for_session=lambda _s: None),
        _abandon_preparation=lambda _p: None,
        run_state_for=lambda _s: None,
    )
    runtime._chat_controller = controller
    request = SimpleNamespace(
        session_id="s",
        conversation_id="c",
        attempt_id="a1",
        opening_prompt="hi",
        configuration=SimpleNamespace(skill_capture_pending=True),
    )
    item = SimpleNamespace(
        request=request,
        withdrawn=False,
        running=False,
        accepted=False,
        receipted=False,
        context=SimpleNamespace(scope=contextlib.nullcontext, chain_id="chain"),
        ledger=ledger,
        database=object(),
        runtime_owner_id="o",
        commit_worker=None,
        provider_worker=None,
        withdrawal_reason=None,
        store=controller.store,
        preparation_id=None,
        validating_state=None,
        token=object(),
        capacity_owner=SimpleNamespace(
            drain_automatic_primary=lambda _c: _noop(),
            release_automatic_primary=lambda *_a: None,
        ),
    )
    item.outcome = asyncio.get_running_loop().create_future()
    coordinator = object.__new__(start.ConsoleChatStartCoordinator)
    coordinator._controller = controller
    coordinator._active = {}

    async def prepare(_item):
        return True

    outcomes: list[tuple] = []

    async def resolve(_item, status, reason=None):
        outcomes.append((status, reason))
        _item.outcome.set_result(None)

    coordinator._prepare = prepare
    coordinator._resolve = resolve
    return start, coordinator, item, accepted, ledger, outcomes


async def _noop():
    return None


@pytest.mark.asyncio
async def test_a_chat_start_with_skill_capture_waits_for_the_check_then_accepts(
    monkeypatch,
) -> None:
    import asyncio

    gate = _boot_gate("in_flight")
    runtime = _scope_runtime(gate)
    polls = _counting(runtime)
    start, coordinator, item, accepted, _ledger, _out = _chat_start_rig(
        monkeypatch, runtime
    )
    task = asyncio.create_task(coordinator._run(item))
    await _until(lambda: len(polls) >= 2)
    assert accepted == [], "accepted while the check could still write"
    gate.complete(_CHECK)
    await asyncio.wait_for(task, 30)
    assert accepted == ["turn"]


@pytest.mark.asyncio
async def test_a_chat_start_the_check_outlasts_settles_through_the_refund_path(
    monkeypatch,
) -> None:
    _short_hold(monkeypatch)
    runtime = _scope_runtime(_boot_gate("in_flight"))
    start, coordinator, item, accepted, ledger, outcomes = _chat_start_rig(
        monkeypatch, runtime
    )
    await coordinator._run(item)
    assert accepted == []
    assert ledger.aborted == ["a1"]  # the abort-and-refund branch
    assert outcomes == [(start.HANDOFF_LAUNCH_NOT_STARTED, "preparation_refused")]
