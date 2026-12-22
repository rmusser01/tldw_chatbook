"""End-to-end tests for TASK-48312: MCP delegate_agent_turn and real ACP JSON-RPC stdio server."""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time

from tldw_chatbook.ACP_Interop.acp_server import AcpJsonRpcServer
from tldw_chatbook.Chat.headless_cli import (
    HeadlessEvent,
    HeadlessTurnOutcome,
)
from tldw_chatbook.MCP import agent_delegation as deleg


def test_mcp_delegate_agent_turn_enforces_opt_in_roots_fail_closed_and_returns_evidence(
    tmp_path: Path,
):
    repo = tmp_path / "repo"
    outside = tmp_path / "outside"
    repo.mkdir()
    outside.mkdir()

    # Disabled by default (fail-closed):
    disabled = deleg.execute_delegated_agent_turn(
        deleg.DelegationRequest(prompt="review auth.py", cwd=str(repo)),
        deleg.DelegationPolicy(enabled=False, admitted_roots=(repo,)),
    )
    assert disabled.status == "denied"
    assert "disabled" in (disabled.error or "")

    # Unadmitted cwd MUST be refused:
    bad_root = deleg.execute_delegated_agent_turn(
        deleg.DelegationRequest(prompt="review", cwd=str(outside)),
        deleg.DelegationPolicy(enabled=True, admitted_roots=(repo,)),
    )
    assert bad_root.status == "denied"
    assert "outside admitted" in (bad_root.error or "")

    # Sandboxed mode without verified sandbox preflight fails closed:
    unverified_sb = deleg.execute_delegated_agent_turn(
        deleg.DelegationRequest(prompt="fix tests", cwd=str(repo), mode="sandboxed"),
        deleg.DelegationPolicy(
            enabled=True, admitted_roots=(repo,), sandbox_verified=False
        ),
    )
    assert unverified_sb.status == "denied"

    # Enabled read_only delegation runs cleanly and returns structured evidence:
    def fake_runner(req, policy, emit, cancel, drain_steering):
        assert policy.evaluate("fs_read", "allow").allowed is True
        assert policy.evaluate("shell_exec", "ask").allowed is False
        emit(HeadlessEvent("tool_call", req.run_id, {"tool": "fs_read"}))
        emit(
            HeadlessEvent(
                "tool_result",
                req.run_id,
                {
                    "tool": "fs_read",
                    "ok": True,
                    "file_diff": {"path": "auth.py", "added": 0, "removed": 0},
                },
            )
        )
        emit(HeadlessEvent("usage", req.run_id, {"input_tokens": 120, "output_tokens": 45}))
        return HeadlessTurnOutcome(
            run_id=req.run_id,
            status="done",
            final_text="Found 1 token expiry edge case in auth.py.",
        )

    res = deleg.execute_delegated_agent_turn(
        deleg.DelegationRequest(
            prompt="review auth.py",
            provider="tldw_server",
            model="claude-sonnet-4-6",
            cwd=str(repo),
            mode="read_only",
        ),
        deleg.DelegationPolicy(enabled=True, admitted_roots=(repo,)),
        turn_runner=fake_runner,
    )
    payload = res.to_mcp_dict()
    assert payload["status"] == "done"
    assert "auth.py" in payload["answer"]
    assert payload["run_id"].startswith("mcp-del-")
    assert len(payload["tool_trace_summary"]) == 2
    assert payload["file_diff_summary"] == [{"path": "auth.py", "added": 0, "removed": 0}]
    assert payload["usage"]["input_tokens"] == 120


def test_acp_json_rpc_server_multi_turn_model_switch_permissions_and_cancellation(
    tmp_path: Path,
):
    observed_calls: list[tuple[str | None, str | None, str]] = []

    def fake_acp_runner(req, policy, emit, cancel, drain_steering):
        observed_calls.append((req.provider, req.model, req.prompt))
        if "slow-cancel" in req.prompt:
            emit(HeadlessEvent("thinking_delta", req.run_id, {"delta": "working..."}))
            for _ in range(100):
                if cancel.is_set():
                    return HeadlessTurnOutcome(
                        run_id=req.run_id, status="cancelled", error="cancelled by client"
                    )
                time.sleep(0.02)
            return HeadlessTurnOutcome(run_id=req.run_id, status="done", final_text="late")

        emit(HeadlessEvent("tool_call", req.run_id, {"tool": "shell_exec"}))
        approved = policy.evaluate("shell_exec", "ask", {"command": "pytest"}).allowed
        emit(HeadlessEvent("text_delta", req.run_id, {"delta": f"ran:{req.model}:{approved}"}))
        return HeadlessTurnOutcome(
            run_id=req.run_id,
            status="done",
            final_text=f"ran:{req.model}:{approved}",
        )

    in_r, in_w = os.pipe()
    out_r, out_w = os.pipe()
    stdin_f = os.fdopen(in_r, "r", encoding="utf-8")
    writer_f = os.fdopen(in_w, "w", encoding="utf-8")
    stdout_f = os.fdopen(out_w, "w", encoding="utf-8")
    reader_f = os.fdopen(out_r, "r", encoding="utf-8")

    server = AcpJsonRpcServer(
        stdin=stdin_f, stdout=stdout_f, turn_runner=fake_acp_runner
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        def send(obj):
            writer_f.write(json.dumps(obj) + "\n")
            writer_f.flush()

        def read_until_id(target_id):
            notifications = []
            for _ in range(30):
                msg = json.loads(reader_f.readline())
                if msg.get("id") == target_id:
                    return msg, notifications
                notifications.append(msg)
            raise AssertionError(f"Did not receive response id={target_id}")

        # 1. Initialize
        send({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        init_msg, _ = read_until_id(1)
        assert init_msg["result"]["agentCapabilities"]["modelSelection"] is True

        # 2. Create session (Claude via tldw_server)
        send(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "session/new",
                "params": {
                    "cwd": str(tmp_path),
                    "provider": "tldw_server",
                    "model": "claude-sonnet-4-6",
                },
            }
        )
        new_msg, _ = read_until_id(2)
        sid = new_msg["result"]["sessionId"]

        # 3. Multi-turn prompt with interactive permission elicitation
        send(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session/prompt",
                "params": {"sessionId": sid, "prompt": "run unit tests"},
            }
        )
        perm_id = None
        for _ in range(15):
            msg = json.loads(reader_f.readline())
            if msg.get("method") == "session/request_permission":
                perm_id = msg["params"]["permissionId"]
                break
        assert perm_id is not None

        send(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "session/permission_response",
                "params": {"permissionId": perm_id, "approved": True},
            }
        )
        prompt_res = None
        for _ in range(15):
            msg = json.loads(reader_f.readline())
            if msg.get("id") == 3:
                prompt_res = msg["result"]
                break
        assert prompt_res is not None
        assert prompt_res["stopReason"] == "end_turn"
        assert prompt_res["answer"] == "ran:claude-sonnet-4-6:True"

        # 4. Switch model mid-session to DeepSeek and resume/load session
        send(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "session/set_model",
                "params": {"sessionId": sid, "provider": "deepseek", "model": "deepseek-reasoner"},
            }
        )
        set_msg, _ = read_until_id(5)
        assert set_msg["result"]["model"] == "deepseek-reasoner"

        send({"jsonrpc": "2.0", "id": 6, "method": "session/load", "params": {"sessionId": sid}})
        load_msg, _ = read_until_id(6)
        assert load_msg["result"]["turnCount"] == 1

        # 5. Cancellation of an in-flight turn
        send(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "session/prompt",
                "params": {"sessionId": sid, "prompt": "slow-cancel task"},
            }
        )
        # Wait for thinking notification then cancel
        for _ in range(10):
            msg = json.loads(reader_f.readline())
            if msg.get("method") == "session/update":
                break
        send({"jsonrpc": "2.0", "id": 8, "method": "session/cancel", "params": {"sessionId": sid}})
        cancel_turn_res = None
        for _ in range(15):
            msg = json.loads(reader_f.readline())
            if msg.get("id") == 7:
                cancel_turn_res = msg["result"]
                break
        assert cancel_turn_res is not None
        assert cancel_turn_res["stopReason"] == "cancelled"

        # 6. Shutdown
        send({"jsonrpc": "2.0", "id": 9, "method": "shutdown"})
        writer_f.close()
        thread.join(timeout=3.0)
        assert not thread.is_alive()
    finally:
        for f in (stdin_f, stdout_f, reader_f):
            try:
                f.close()
            except Exception:
                pass


def test_delegation_refuses_empty_admitted_roots_even_when_cwd_omitted_and_acp_passes_history(
    tmp_path: Path,
):
    from tldw_chatbook.MCP import agent_delegation as ad
    from tldw_chatbook.ACP_Interop import acp_server as acp

    no_roots_policy = ad.DelegationPolicy(enabled=True, admitted_roots=())
    res = ad.execute_delegated_agent_turn(
        ad.DelegationRequest(prompt="Inspect repo", cwd=None),
        no_roots_policy,
    )
    assert res.status == "denied"
    assert "No admitted workspace roots" in (res.error or "")

    # Verify ACP passes multi-turn history into turn_runner and suppresses notification replies:
    seen_histories = []

    def recording_runner(req, _policy, _emit, _cancel, _drain):
        seen_histories.append(list(req.history))
        return HeadlessTurnOutcome(
            run_id=req.run_id, status="done", final_text=f"reply:{req.prompt}"
        )

    import io
    import json

    rpc_in = io.StringIO(
        "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "session/new", "params": {"cwd": str(tmp_path)}}),
                json.dumps({"jsonrpc": "2.0", "method": "initialize"}),  # notification (no id)
            ]
        )
        + "\n"
    )
    rpc_out = io.StringIO()
    srv = acp.AcpJsonRpcServer(stdin=rpc_in, stdout=rpc_out, turn_runner=recording_runner)
    assert srv.serve_forever() == 0
    frames = [json.loads(line) for line in rpc_out.getvalue().splitlines() if line.strip()]
    assert len(frames) == 1
    sid = frames[0]["result"]["sessionId"]

    # Run two sequential prompts against the session and prove turn 2 receives turn 1 history:
    rpc_in2 = io.StringIO(
        "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "session/prompt", "params": {"sessionId": sid, "prompt": "first"}}),
            ]
        )
        + "\n"
    )
    srv._stdin = rpc_in2
    srv.serve_forever()
    rpc_in3 = io.StringIO(
        "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "id": 3, "method": "session/prompt", "params": {"sessionId": sid, "prompt": "second"}}),
                json.dumps({"jsonrpc": "2.0", "id": 4, "method": "shutdown"}),
            ]
        )
        + "\n"
    )
    srv._stdin = rpc_in3
    srv.serve_forever()
    assert seen_histories[0] == []
    assert seen_histories[1] == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "reply:first"},
    ]
