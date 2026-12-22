"""Tests for TASK-48310: --cwd repo launch, viewless headless print/json/rpc CLI modes, and fail-closed approvals."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from tldw_chatbook.Chat import headless_cli as hc
from tldw_chatbook.Utils.launch_options import (
    build_launch_parser,
    is_headless_launch,
)


def test_launch_parser_accepts_cwd_workspace_and_headless_flags(tmp_path: Path):
    args = build_launch_parser().parse_args(
        [
            "--cwd",
            str(tmp_path),
            "--workspace",
            "my-repo",
            "-p",
            "summarize README",
            "--mode",
            "json",
            "--provider",
            "tldw_server",
            "--model",
            "claude-sonnet-4-6",
            "--approval-mode",
            "fail-closed",
        ]
    )
    assert Path(args.cwd) == tmp_path.resolve()
    assert args.workspace == "my-repo"
    assert args.print_prompt == "summarize README"
    assert args.mode == "json"
    assert args.approval_mode == "fail-closed"
    assert is_headless_launch(args) is True


def test_cwd_binding_tracks_first_time_repo_consent(tmp_path: Path):
    consent_file = tmp_path / "repo_consent.json"
    repo = tmp_path / "repo"
    repo.mkdir()

    # Before consent: admitted_roots is empty (fail-closed)
    b0 = hc.resolve_cwd_binding(repo, consent_store_path=consent_file, grant_consent=False)
    assert b0.consent_verified is False
    assert b0.admitted_roots == ()

    # Granting consent persists and admits root on subsequent launches
    b1 = hc.resolve_cwd_binding(repo, consent_store_path=consent_file, grant_consent=True)
    assert b1.consent_verified is True
    assert b1.admitted_roots == (repo.resolve(),)

    b2 = hc.resolve_cwd_binding(repo, consent_store_path=consent_file, grant_consent=False)
    assert b2.consent_verified is True
    assert b2.admitted_roots == (repo.resolve(),)


def test_headless_approval_policy_defaults_fail_closed_and_honors_sandbox_auto():
    fail_closed = hc.HeadlessApprovalPolicy("fail-closed")
    assert fail_closed.evaluate("fs_read", "allow").allowed is True
    assert fail_closed.evaluate("shell_exec", "deny").allowed is False
    ask_res = fail_closed.evaluate("shell_exec", "ask")
    assert ask_res.allowed is False
    assert "fail-closed" in ask_res.reason

    # sandbox-auto ONLY allows ask tools when sandbox preflight is verified:
    unverified_sb = hc.HeadlessApprovalPolicy("sandbox-auto", sandbox_verified=False)
    assert unverified_sb.evaluate("shell_exec", "ask").allowed is False
    verified_sb = hc.HeadlessApprovalPolicy("sandbox-auto", sandbox_verified=True)
    assert verified_sb.evaluate("shell_exec", "ask").allowed is True


def test_print_and_json_modes_emit_deterministic_output_and_exit_codes(tmp_path: Path):
    def fake_runner(req, policy, emit, cancel, drain_steering):
        emit(hc.HeadlessEvent("run_start", req.run_id, {"provider": req.provider}))
        emit(hc.HeadlessEvent("thinking_delta", req.run_id, {"delta": "checking"}))
        decision = policy.evaluate("shell_exec", "ask")
        if not decision.allowed and "need-shell" in req.prompt:
            emit(hc.HeadlessEvent("terminal", req.run_id, {"status": "denied", "exit_code": hc.EXIT_DENIED}))
            return hc.HeadlessTurnOutcome(req.run_id, "denied", error=decision.reason)
        emit(hc.HeadlessEvent("text_delta", req.run_id, {"delta": "All green."}))
        emit(hc.HeadlessEvent("usage", req.run_id, {"input_tokens": 12, "output_tokens": 4}))
        emit(hc.HeadlessEvent("terminal", req.run_id, {"status": "done", "exit_code": hc.EXIT_OK}))
        return hc.HeadlessTurnOutcome(req.run_id, "done", final_text="All green.")

    # Print mode success -> stdout gets final markdown, exit 0
    out_p, err_p = io.StringIO(), io.StringIO()
    code_p = hc.run_headless_cli(
        ["-p", "hello", "--cwd", str(tmp_path)],
        stdout=out_p,
        stderr=err_p,
        turn_runner=fake_runner,
    )
    assert code_p == hc.EXIT_OK
    assert out_p.getvalue().strip() == "All green."

    # JSON mode -> structured NDJSON event stream
    out_j, err_j = io.StringIO(), io.StringIO()
    code_j = hc.run_headless_cli(
        ["-p", "hello", "--mode", "json", "--provider", "tldw_server"],
        stdout=out_j,
        stderr=err_j,
        turn_runner=fake_runner,
    )
    assert code_j == hc.EXIT_OK
    events = [json.loads(line) for line in out_j.getvalue().strip().splitlines()]
    assert [e["type"] for e in events] == [
        "run_start",
        "thinking_delta",
        "text_delta",
        "usage",
        "terminal",
    ]

    # Fail-closed denied tool -> non-zero EXIT_DENIED (3)
    out_d, err_d = io.StringIO(), io.StringIO()
    code_d = hc.run_headless_cli(
        ["-p", "need-shell"],
        stdout=out_d,
        stderr=err_d,
        turn_runner=fake_runner,
    )
    assert code_d == hc.EXIT_DENIED
    assert "fail-closed" in err_d.getvalue()


def test_rpc_mode_handles_initialize_submit_approval_steering_cancel_and_shutdown():
    seen_steering: list[str] = []

    def rpc_runner(req, policy, emit, cancel, drain_steering):
        emit(hc.HeadlessEvent("run_start", req.run_id, {}))
        # Request interactive approval over RPC:
        approved = policy.evaluate("shell_exec", "ask", {"command": "pytest"}).allowed
        # Wait briefly for steering message
        for _ in range(20):
            msgs = drain_steering()
            if msgs:
                seen_steering.extend(msgs)
                break
            time.sleep(0.01)
        emit(hc.HeadlessEvent("text_delta", req.run_id, {"delta": f"approved={approved}"}))
        return hc.HeadlessTurnOutcome(req.run_id, "done", final_text=f"approved={approved}")

    # Pipe-based bidirectional JSON-RPC exchange
    in_r, in_w = os.pipe()
    out_r, out_w = os.pipe()
    stdin_file = os.fdopen(in_r, "r", encoding="utf-8")
    writer_file = os.fdopen(in_w, "w", encoding="utf-8")
    stdout_file = os.fdopen(out_w, "w", encoding="utf-8")
    reader_file = os.fdopen(out_r, "r", encoding="utf-8")

    server = hc.HeadlessRpcServer(
        stdin=stdin_file,
        stdout=stdout_file,
        turn_runner=rpc_runner,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        def send(obj):
            writer_file.write(json.dumps(obj) + "\n")
            writer_file.flush()

        send({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        init_resp = json.loads(reader_file.readline())
        assert init_resp["id"] == 1
        assert init_resp["result"]["capabilities"]["interactive_approvals"] is True

        send({"jsonrpc": "2.0", "id": 2, "method": "turn.submit", "params": {"prompt": "run tests"}})
        # Wait for approval.request notification
        approval_id = None
        for _ in range(10):
            msg = json.loads(reader_file.readline())
            if msg.get("method") == "approval.request":
                approval_id = msg["params"]["approval_id"]
                break
        assert approval_id is not None

        send({"jsonrpc": "2.0", "id": 3, "method": "turn.steer", "params": {"message": "focus on unit tests"}})
        send({"jsonrpc": "2.0", "id": 4, "method": "approval.respond", "params": {"approval_id": approval_id, "approved": True}})

        turn_result = None
        for _ in range(15):
            msg = json.loads(reader_file.readline())
            if msg.get("id") == 2:
                turn_result = msg["result"]
                break
        assert turn_result is not None
        assert turn_result["status"] == "done"
        assert turn_result["final_text"] == "approved=True"
        assert seen_steering == ["focus on unit tests"]

        send({"jsonrpc": "2.0", "id": 5, "method": "shutdown"})
        writer_file.close()
        thread.join(timeout=3.0)
        assert not thread.is_alive()
    finally:
        for f in (stdin_file, stdout_file, reader_file):
            try:
                f.close()
            except Exception:
                pass


def test_headless_cli_module_never_imports_textual():
    repo_root = str(Path(__file__).resolve().parents[2])
    env = os.environ.copy()
    env["PYTHONPATH"] = repo_root
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from tldw_chatbook.Chat import headless_cli; "
                "from tldw_chatbook.Utils import launch_options; "
                "assert not any(m == 'textual' or m.startswith('textual.') for m in sys.modules), "
                "[m for m in sys.modules if m.startswith('textual')]"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_default_headless_turn_runner_executes_real_fs_read_tool_loop_and_extracts_dict_text(
    tmp_path: Path, monkeypatch
):
    from tldw_chatbook.Chat import Chat_Functions

    (tmp_path / "hello.txt").write_text("from-workspace-file", encoding="utf-8")
    calls = []

    def fake_chat_api_call(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "fs_read",
                                        "arguments": '{"path": "hello.txt"}',
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            }
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "File contains from-workspace-file.",
                    }
                }
            ],
            "usage": {"prompt_tokens": 90, "completion_tokens": 12},
        }

    monkeypatch.setattr(Chat_Functions, "chat_api_call", fake_chat_api_call)
    monkeypatch.setattr(hc, "_resolve_headless_api_key", lambda _p: "sk-test")

    events: list[hc.HeadlessEvent] = []
    outcome = hc.default_headless_turn_runner(
        hc.HeadlessTurnRequest(
            prompt="Read hello.txt",
            provider="openai",
            model="gpt-5.6-sol",
            cwd=tmp_path,
            approval_mode="fail-closed",
        ),
        hc.HeadlessApprovalPolicy(mode="fail-closed"),
        events.append,
        threading.Event(),
        lambda: [],
    )
    assert outcome.status == "done"
    assert outcome.final_text == "File contains from-workspace-file."
    assert any(e.kind == "tool_call" and e.data["name"] == "fs_read" for e in events)
    assert any(
        e.kind == "tool_result" and e.data.get("ok") is True and "from-workspace-file" in e.data["result"]
        for e in events
    )
    assert outcome.usage["prompt_tokens"] == 140
    assert outcome.usage["completion_tokens"] == 22


def test_headless_rpc_rejects_notifications_reply_and_out_of_root_cwd(tmp_path: Path):
    allowed = tmp_path / "repo"
    allowed.mkdir()
    outside = tmp_path / "other"
    outside.mkdir()
    rpc_in = io.StringIO(
        "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "method": "turn.steer", "params": {"message": "note"}}),
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "turn.submit",
                        "params": {"prompt": "hi", "cwd": str(outside)},
                    }
                ),
                json.dumps({"jsonrpc": "2.0", "id": 3, "method": "shutdown"}),
            ]
        )
        + "\n"
    )
    rpc_out = io.StringIO()
    server = hc.HeadlessRpcServer(stdin=rpc_in, stdout=rpc_out, cwd=allowed)
    assert server.serve_forever() == hc.EXIT_OK
    frames = [json.loads(line) for line in rpc_out.getvalue().splitlines() if line.strip()]
    # Notification (no id) produced NO reply; id=2 returned -32602 outside root error
    ids = [f.get("id") for f in frames]
    assert None not in ids
    err_frame = next(f for f in frames if f.get("id") == 2)
    assert err_frame["error"]["code"] == -32602


def test_headless_rpc_without_cwd_rejects_arbitrary_per_turn_cwd_and_suppresses_notif_errors(
    tmp_path: Path,
):
    rpc_in = io.StringIO(
        "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "method": "unknown.notification"}),
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 10,
                        "method": "turn.submit",
                        "params": {"prompt": "hi", "cwd": str(tmp_path)},
                    }
                ),
                json.dumps({"jsonrpc": "2.0", "id": 11, "method": "shutdown"}),
            ]
        )
        + "\n"
    )
    rpc_out = io.StringIO()
    server = hc.HeadlessRpcServer(stdin=rpc_in, stdout=rpc_out, cwd=None)
    assert server.serve_forever() == hc.EXIT_OK
    frames = [json.loads(line) for line in rpc_out.getvalue().splitlines() if line.strip()]
    assert [f.get("id") for f in frames] == [10, 11]
    assert frames[0]["error"]["code"] == -32602
