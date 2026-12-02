"""Keep unrelated primary step logs out of Console's historical snapshot."""

import pytest

from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB


def test_historical_snapshot_reads_only_the_newest_eligible_primary(tmp_path):
    database = AgentRunsDB(tmp_path / "history.sqlite", client_id="history-test")
    try:
        for run_id in ("primary-a", "primary-b", "primary-c"):
            database.create_run(
                conversation_id="visible", agent_kind="primary", run_id=run_id
            )
            database.append_steps(run_id, [{"kind": "model", "summary": run_id}])
        database.set_status("primary-b", "done", result="finished")
        database.set_status("primary-c", "superseded")
        database.create_run(
            conversation_id="foreign", agent_kind="primary", run_id="primary-z"
        )
        database.create_run(
            conversation_id="visible",
            agent_kind="subagent",
            parent_run_id="primary-b",
            run_id="child",
            task="visible child",
        )
        with database.transaction() as conn:
            conn.execute(
                "UPDATE agent_runs SET created_at = ?", ("2026-01-01T00:00:00Z",)
            )

        bridge = ConsoleAgentBridge(
            agent_runs_db=database, store=None, provider_gateway=None
        )
        statements = []
        with database.connection() as conn:
            conn.set_trace_callback(statements.append)
            try:
                snapshot = bridge.historical_snapshot("visible")
            finally:
                conn.set_trace_callback(None)

        assert snapshot.status == "done"
        assert [step.text for step in snapshot.steps] == ["primary-b"]
        assert [child.run_id for child in snapshot.subagents] == ["child"]
        hydration = [sql for sql in statements if "FROM agent_run_steps" in sql]
        assert any("'primary-b'" in sql for sql in hydration)
        assert not any("'primary-a'" in sql for sql in hydration), hydration
        primaries = [
            sql
            for sql in statements
            if "FROM agent_runs " in sql and "'primary'" in sql
        ]
        assert len(primaries) == 1
        assert "LIMIT 1" in primaries[0].upper()
    finally:
        database.close()


@pytest.mark.parametrize("delegating", [False, True], ids=["function", "proxy"])
def test_historical_snapshot_preserves_the_list_runs_callback(
    tmp_path, monkeypatch, delegating
):
    database = AgentRunsDB(tmp_path / "override.sqlite", client_id="history-test")
    try:
        calls = []

        def read(conversation_id, *, include_superseded, agent_kind):
            calls.append((conversation_id, include_superseded, agent_kind))
            return []

        original = database.list_runs
        attribute_reads = []

        class DelegatingReader:
            __call__ = staticmethod(read)

            def __getattr__(self, name):
                attribute_reads.append(name)
                return getattr(original, name)

        monkeypatch.setattr(
            database, "list_runs", DelegatingReader() if delegating else read
        )
        bridge = ConsoleAgentBridge(
            agent_runs_db=database, store=None, provider_gateway=None
        )
        assert bridge.historical_snapshot("visible").status == "idle"
        assert calls == [("visible", False, "primary")]
        assert "__self__" not in attribute_reads and "__func__" not in attribute_reads
    finally:
        database.close()
