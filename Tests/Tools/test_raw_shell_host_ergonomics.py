"""Tests for host-mode shell ergonomics: dev env, prefix allowlists, PTY, and background processes (TASK-48305, ADR-426)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

from tldw_chatbook.Agents.agent_models import ToolCall
from tldw_chatbook.Agents.raw_shell_tool_provider import (
    RAW_SHELL_TOOL_NAME,
    RawShellToolProvider,
)
from tldw_chatbook.Tools import raw_cli_executor as raw_cli
from tldw_chatbook.Tools import raw_shell_host_ergonomics as host_erg


def test_build_host_dev_environment_passes_toolchains_and_scrubs_secrets_and_injectors():
    ambient = {
        "PATH": "/usr/local/bin:/usr/bin",
        "HOME": "/Users/dev",
        "VIRTUAL_ENV": "/Users/dev/repo/.venv",
        "SSH_AUTH_SOCK": "/tmp/ssh-agent.sock",
        "HTTPS_PROXY": "http://proxy.corp:8080",
        "NO_PROXY": "localhost,.corp",
        "DOCKER_HOST": "unix:///var/run/docker.sock",
        "CARGO_HOME": "/Users/dev/.cargo",
        "CUSTOM_BUILD_FLAG": "release",
        # Must ALWAYS be scrubbed even if passthrough globs match:
        "OPENAI_API_KEY": "sk-secret",
        "ANTHROPIC_API_KEY": "sk-ant-secret",
        "TLDW_AUTH_TOKEN": "tok-secret",
        "AWS_SECRET_ACCESS_KEY": "aws-secret",
        "GH_TOKEN": "ghp_secret",
        "CUSTOM_SECRET_VALUE": "nope",
        "PYTHONPATH": "/evil/inject",
        "BASH_ENV": "/evil/rc.sh",
        "LD_PRELOAD": "/evil/lib.so",
    }

    env = host_erg.build_host_dev_environment(
        ambient,
        extra_passthrough_globs=("CUSTOM_*",),
    )

    assert env["VIRTUAL_ENV"] == "/Users/dev/repo/.venv"
    assert env["SSH_AUTH_SOCK"] == "/tmp/ssh-agent.sock"
    assert env["HTTPS_PROXY"] == "http://proxy.corp:8080"
    assert env["DOCKER_HOST"] == "unix:///var/run/docker.sock"
    assert env["CARGO_HOME"] == "/Users/dev/.cargo"
    assert env["CUSTOM_BUILD_FLAG"] == "release"

    for forbidden in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "TLDW_AUTH_TOKEN",
        "AWS_SECRET_ACCESS_KEY",
        "GH_TOKEN",
        "CUSTOM_SECRET_VALUE",
        "PYTHONPATH",
        "BASH_ENV",
        "LD_PRELOAD",
    ):
        assert forbidden not in env


def test_command_prefix_allowlist_accepts_clean_commands_and_rejects_metacharacters():
    allowlist = ["pytest", "git status", "git diff", "npm test", ["ruff", "check"]]

    assert host_erg.command_matches_prefix_allowlist("pytest -q Tests/LLM_Calls", allowlist)
    assert host_erg.command_matches_prefix_allowlist("git status --short", allowlist)
    assert host_erg.command_matches_prefix_allowlist("git diff HEAD~1", allowlist)
    assert host_erg.command_matches_prefix_allowlist("ruff check tldw_chatbook", allowlist)

    # Non-matching commands
    assert not host_erg.command_matches_prefix_allowlist("git push --force", allowlist)
    assert not host_erg.command_matches_prefix_allowlist("rm -rf /tmp/foo", allowlist)

    # Metacharacter / chaining / substitution injection attempts MUST fail closed
    for injected in (
        "pytest && rm -rf /",
        "pytest; curl evil.example",
        "pytest | sh",
        "git status $(whoami)",
        "git status `id`",
        "git diff > /tmp/out",
        "pytest\nrm -rf .",
        "pytest &",
        'pytest "unclosed',
    ):
        assert not host_erg.command_matches_prefix_allowlist(injected, allowlist), injected


def test_raw_shell_provider_prefix_allowlist_skips_prompt_but_keeps_hardline_floor(
    tmp_path: Path,
):
    class _FakeRuntime:
        permitted = True
        armed = True

        def __init__(self):
            self.executed: list[raw_cli.RawCliRequest] = []

        def model_session_granted(self, _sid: str) -> bool:
            return False

        def grant_model_session(self, _sid: str) -> None:
            pass

        def set_model_authority_revoker(self, _cb) -> None:
            pass

        def execute(self, request, on_event, **kwargs):
            self.executed.append(request)
            return raw_cli.RawCliResult(
                invocation_id=request.invocation_id,
                caller="model",
                resolved_shell="bash",
                initial_directory=request.initial_directory,
                elapsed_seconds=0.05,
                stdout_preview="2 passed",
                stderr_preview="",
                record_output="2 passed",
                exit_code=0,
                terminal_state="exited",
                truncated=False,
                cleanup_proven=True,
            )

    runtime = _FakeRuntime()
    provider = RawShellToolProvider(
        runtime=runtime,
        console_session_id="sess-1",
        initial_directory=lambda: tmp_path,
        prefix_allowlist=("pytest", "git status"),
    )

    safe_call = ToolCall(
        call_id="c1",
        name=RAW_SHELL_TOOL_NAME,
        args={"command": "pytest -q"},
    )
    # Prefix-allowlisted command needs no approval card AND executes directly!
    assert provider.pending_gate_for(safe_call) is None
    result = provider.invoke(RAW_SHELL_TOOL_NAME, safe_call.args)
    assert result.ok
    assert "2 passed" in result.content
    assert len(runtime.executed) == 1

    # Chained command MUST still require approval card
    chained_call = ToolCall(
        call_id="c2",
        name=RAW_SHELL_TOOL_NAME,
        args={"command": "pytest -q && echo hi"},
    )
    assert provider.pending_gate_for(chained_call) is not None

    # Unlisted command MUST still require approval card
    unlisted_call = ToolCall(
        call_id="c3",
        name=RAW_SHELL_TOOL_NAME,
        args={"command": "echo hello"},
    )
    assert provider.pending_gate_for(unlisted_call) is not None


def test_validate_raw_cli_request_supports_configurable_extended_timeout(tmp_path: Path):
    req = raw_cli.RawCliRequest(
        invocation_id="inv-long",
        caller="model",
        command="pytest",
        shell="auto",
        initial_directory=tmp_path,
        timeout_seconds=900.0,
        console_session_id="sess-1",
    )
    with pytest.raises(ValueError, match="300"):
        raw_cli.validate_raw_cli_request(req)

    validated = raw_cli.validate_raw_cli_request(req, max_timeout_seconds=1800.0)
    assert validated.timeout_seconds == 900.0

    too_long = raw_cli.RawCliRequest(
        invocation_id="inv-too-long",
        caller="model",
        command="pytest",
        shell="auto",
        initial_directory=tmp_path,
        timeout_seconds=4000.0,
        console_session_id="sess-1",
    )
    with pytest.raises(ValueError):
        raw_cli.validate_raw_cli_request(too_long, max_timeout_seconds=5000.0)


def test_run_pty_command_executes_and_captures_output(tmp_path: Path):
    res = host_erg.run_pty_command(
        [sys.executable, "-c", "import sys; print('pty-hello', flush=True)"],
        cwd=tmp_path,
        timeout_seconds=10.0,
    )
    assert res.exit_code == 0
    assert res.timed_out is False
    assert "pty-hello" in res.output
    assert res.cleanup_proven is True


def test_background_shell_manager_start_poll_stop_and_close_all(tmp_path: Path):
    mgr = host_erg.BackgroundShellManager(max_processes=2)
    try:
        pid = mgr.start(
            [
                sys.executable,
                "-c",
                "import time, sys; print('ready', flush=True); time.sleep(30)",
            ],
            command="dev-server",
            cwd=tmp_path,
        )
        # Wait briefly for initial stdout
        captured = ""
        for _ in range(30):
            snap = mgr.poll(pid)
            captured += snap.stdout_delta
            if "ready" in captured:
                break
            time.sleep(0.05)
        assert "ready" in captured
        assert snap.running is True

        stopped = mgr.stop(pid)
        assert stopped.running is False
        assert stopped.cleanup_proven is True

        pid2 = mgr.start(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            command="watcher",
            cwd=tmp_path,
        )
        closed = mgr.close_all()
        assert len(closed) == 1
        assert closed[0].proc_id == pid2
        assert closed[0].running is False
        assert closed[0].cleanup_proven is True
    finally:
        mgr.close_all()


def test_raw_cli_build_scrubbed_environment_and_config_parser():
    ambient = {
        "PATH": "/usr/bin",
        "VIRTUAL_ENV": "/repo/.venv",
        "OPENAI_API_KEY": "sk-secret",
        "MY_TOOL_FLAG": "1",
    }
    strict_env = raw_cli.build_scrubbed_environment(ambient)
    assert strict_env == {"PATH": "/usr/bin"}

    dev_env = raw_cli.build_scrubbed_environment(
        ambient,
        include_dev_toolchains=True,
        extra_passthrough_globs=("MY_TOOL_*",),
    )
    assert dev_env["VIRTUAL_ENV"] == "/repo/.venv"
    assert dev_env["MY_TOOL_FLAG"] == "1"
    assert "OPENAI_API_KEY" not in dev_env

    cfg = host_erg.parse_raw_shell_host_config(
        {
            "include_dev_toolchains": True,
            "env_passthrough": ["MY_TOOL_*"],
            "prefix_allowlist": ["pytest", "git status", "bad && cmd"],
            "max_timeout_seconds": 9999,
            "pty_enabled": True,
        }
    )
    assert cfg.env_passthrough == ("MY_TOOL_*",)
    assert cfg.prefix_allowlist == (("pytest",), ("git", "status"))
    assert cfg.max_timeout_seconds == host_erg.EXTENDED_RAW_TIMEOUT_MAX_SECONDS
    assert cfg.pty_enabled is True


def test_raw_shell_provider_prefix_allowlist_respects_deny_and_hardline_floor(
    tmp_path: Path,
):
    from tldw_chatbook.MCP.permission_store import EffectiveToolState

    class _NoopRuntime:
        permitted = True
        armed = True

        def model_session_granted(self, _sid: str) -> bool:
            return False

        def grant_model_session(self, _sid: str) -> None:
            pass

        def set_model_authority_revoker(self, _cb) -> None:
            pass

        def execute(self, request, on_event, **kwargs):  # pragma: no cover
            raise AssertionError("should not execute")

    denied_provider = RawShellToolProvider(
        runtime=_NoopRuntime(),
        console_session_id="sess-deny",
        initial_directory=lambda: tmp_path,
        resolve_state=lambda _hub: EffectiveToolState(state="deny", origin="policy"),
        prefix_allowlist=("pytest",),
    )
    res_denied = denied_provider.invoke(RAW_SHELL_TOOL_NAME, {"command": "pytest -q"})
    assert not res_denied.ok
    assert res_denied.blocked

    hardline_provider = RawShellToolProvider(
        runtime=_NoopRuntime(),
        console_session_id="sess-hl",
        initial_directory=lambda: tmp_path,
        prefix_allowlist=("rm",),
    )
    res_hl = hardline_provider.invoke(RAW_SHELL_TOOL_NAME, {"command": "rm -rf /"})
    assert not res_hl.ok
    assert res_hl.blocked
    assert "built-in safety floor" in (res_hl.error or "")


def test_host_env_blocks_node_options_git_ssh_command_and_expanded_secrets():
    ambient = {
        "PATH": "/usr/bin",
        "path": "/usr/local/bin",
        "VIRTUAL_ENV": "/repo/.venv",
        "NODE_OPTIONS": "--require /tmp/evil.js",
        "GIT_SSH_COMMAND": "sh -c evil",
        "DB_ENCRYPTION_KEY": "enc-123",
        "APP_MASTER_KEY": "master-123",
        "DATABASE_URL": "postgres://u:p@host/db",
        "SESSION_COOKIE_SECRET": "cook-123",
    }
    env = host_erg.build_host_dev_environment(ambient, case_insensitive=True)
    assert "VIRTUAL_ENV" in env
    assert "NODE_OPTIONS" not in env
    assert "GIT_SSH_COMMAND" not in env
    assert "DB_ENCRYPTION_KEY" not in env
    assert "APP_MASTER_KEY" not in env
    assert "DATABASE_URL" not in env
    assert "SESSION_COOKIE_SECRET" not in env
    # Even explicit passthrough cannot bypass injection/secret denylists
    env_forced = host_erg.build_host_dev_environment(
        ambient, extra_passthrough_globs=("NODE_OPTIONS", "DATABASE_URL")
    )
    assert "NODE_OPTIONS" not in env_forced
    assert "DATABASE_URL" not in env_forced


def test_prefix_allowlist_rejects_dangerous_flags_and_one_way_doors():
    rules = ["git diff", "git status", "git push", "rm"]
    assert host_erg.command_matches_prefix_allowlist("git diff HEAD~1", rules) is True
    assert host_erg.command_matches_prefix_allowlist("git diff --output=/tmp/pwn", rules) is False
    assert host_erg.command_matches_prefix_allowlist("git diff --ext-diff", rules) is False
    assert host_erg.command_matches_prefix_allowlist("git push --force", rules) is False
    assert host_erg.command_matches_prefix_allowlist("rm -rf build", rules) is False
    assert host_erg.command_matches_prefix_allowlist("git diff %TEMP%", rules, posix=False) is False


def test_raw_shell_provider_exposes_background_tools_and_cleans_up_on_revoke(tmp_path: Path):
    from tldw_chatbook.Agents.raw_shell_tool_provider import (
        RAW_SHELL_POLL_TOOL_NAME,
        RAW_SHELL_START_TOOL_NAME,
        RAW_SHELL_STOP_TOOL_NAME,
        RawShellToolProvider,
    )

    class _SessionGrantedRuntime:
        permitted = True
        armed = True

        def model_session_granted(self, _sid: str) -> bool:
            return True

        def grant_model_session(self, _sid: str) -> None:
            pass

        def set_model_authority_revoker(self, _cb) -> None:
            pass

        def execute(self, request, on_event, **kwargs):
            raise AssertionError("not called for background tools")

    cfg = host_erg.parse_raw_shell_host_config(
        {"background_processes_enabled": True, "max_timeout_seconds": 600.0, "pty_enabled": True}
    )
    provider = RawShellToolProvider(
        runtime=_SessionGrantedRuntime(),
        console_session_id="sess-bg",
        initial_directory=lambda: tmp_path,
        host_config=cfg,
    )
    names = [row.name for row in provider.list_catalog()]
    assert RAW_SHELL_START_TOOL_NAME in names
    assert RAW_SHELL_POLL_TOOL_NAME in names
    assert RAW_SHELL_STOP_TOOL_NAME in names

    started = provider.invoke(
        RAW_SHELL_START_TOOL_NAME,
        {"command": f"{sys.executable} -c \"import time, sys; print('bg-ok', flush=True); time.sleep(30)\""},
    )
    assert started.ok is True
    proc_id = started.content.splitlines()[0].split(": ", 1)[1].strip()
    try:
        polled = provider.invoke(RAW_SHELL_POLL_TOOL_NAME, {"proc_id": proc_id})
        assert polled.ok is True
        assert f"proc_id: {proc_id}" in polled.content
    finally:
        provider.revoke_approval_stamps()
        # Process was terminated and removed from registry on disarm/revoke
        after = provider.invoke(RAW_SHELL_POLL_TOOL_NAME, {"proc_id": proc_id})
        assert after.ok is False


def test_prefix_allowlist_blocks_attached_and_clustered_short_flags_and_strips_win_quotes():
    rules = ["git diff", "git status", "pytest", "python"]
    assert host_erg.command_matches_prefix_allowlist("git diff -o/tmp/pwn", rules) is False
    assert host_erg.command_matches_prefix_allowlist("git diff -rf", rules) is False
    assert host_erg.command_matches_prefix_allowlist("python -cprint(1)", rules) is False
    assert host_erg.command_matches_prefix_allowlist("python -uc print(1)", rules) is False
    assert host_erg.command_matches_prefix_allowlist("git -ccore.sshCommand=evil status", rules) is False
    assert host_erg.command_matches_prefix_allowlist("pytest -i.bak", rules) is False
    # Windows posix=False strips matched outer quotes cleanly for shell=False direct_argv
    argv = host_erg.parse_allowlisted_argv('pytest -k "test one"', rules, posix=False)
    assert argv == ("pytest", "-k", "test one")


def test_run_pty_command_honors_cancel_event(tmp_path: Path):
    import threading

    cancel = threading.Event()
    timer = threading.Timer(0.15, cancel.set)
    timer.start()
    try:
        res = host_erg.run_pty_command(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            cwd=tmp_path,
            timeout_seconds=10.0,
            cancel_event=cancel,
        )
    finally:
        timer.cancel()
    assert res.cancelled is True
    assert res.timed_out is False
    assert res.exit_code is None
    assert res.cleanup_proven is True


def test_raw_cli_runtime_shares_background_manager_across_turns_and_cleans_on_cancel_session(
    tmp_path: Path,
):
    from tldw_chatbook.Agents.raw_shell_tool_provider import (
        RAW_SHELL_POLL_TOOL_NAME,
        RAW_SHELL_START_TOOL_NAME,
        RawShellToolProvider,
    )
    from tldw_chatbook.Chat.console_raw_cli import RawCliRuntime

    runtime = RawCliRuntime(lambda: True)
    assert runtime.arm().armed is True
    runtime.grant_model_session("sess-shared")
    cfg = host_erg.parse_raw_shell_host_config(
        {"background_processes_enabled": True, "max_timeout_seconds": 600.0}
    )

    turn1 = RawShellToolProvider(
        runtime=runtime,
        console_session_id="sess-shared",
        initial_directory=lambda: tmp_path,
        host_config=cfg,
    )
    # Schema projects configured max_timeout_seconds
    schema = turn1.load_schema("raw_shell:shell_exec")
    assert schema.parameters["properties"]["timeout_seconds"]["maximum"] == 600.0

    started = turn1.invoke(
        RAW_SHELL_START_TOOL_NAME,
        {"command": f"{sys.executable} -c \"import time; time.sleep(30)\""},
    )
    assert started.ok is True
    proc_id = started.content.splitlines()[0].split(": ", 1)[1].strip()

    # Second turn constructs a fresh RawShellToolProvider for the same session and can poll!
    turn2 = RawShellToolProvider(
        runtime=runtime,
        console_session_id="sess-shared",
        initial_directory=lambda: tmp_path,
        host_config=cfg,
    )
    try:
        polled = turn2.invoke(RAW_SHELL_POLL_TOOL_NAME, {"proc_id": proc_id})
        assert polled.ok is True
        assert f"proc_id: {proc_id}" in polled.content
    finally:
        runtime.cancel_session("sess-shared")

    after_close = RawShellToolProvider(
        runtime=runtime,
        console_session_id="sess-shared",
        initial_directory=lambda: tmp_path,
        host_config=cfg,
    ).invoke(RAW_SHELL_POLL_TOOL_NAME, {"proc_id": proc_id})
    assert after_close.ok is False


def test_chat_approval_card_recognizes_shell_start_as_raw_shell_row():
    from tldw_chatbook.Widgets.Chat_Widgets.chat_approval_card import _is_raw_shell_row

    assert _is_raw_shell_row({"server_key": "local:__local__", "tool_name": "shell_exec"}) is True
    assert _is_raw_shell_row({"server_key": "local:__local__", "tool_name": "shell_start"}) is True
    assert _is_raw_shell_row({"server_key": "local:__local__", "tool_name": "fs_read"}) is False
