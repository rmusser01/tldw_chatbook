"""Orchestration upgrades preserve upstream step, spawn, and receipt records."""

import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from Tests.agent_runs_owner import owned_agent_runs_db
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB


def test_ordinary_run_storage_defers_automatic_execution_modules():
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
import sys
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
db = AgentRunsDB(':memory:')
run_id = db.create_run(conversation_id='c', agent_kind='primary')
db.set_status(run_id, 'done', budget_tokens=23)
assert db.get_run(run_id)['budget_tokens'] == 23
assert 'tldw_chatbook.DB.automatic_work' not in sys.modules
assert 'tldw_chatbook.Agents.automatic_work_budget' not in sys.modules
chain_id = db.automatic_work.create_chain('c', root_submission_id='root')
assert db.automatic_work.snapshot(chain_id).limits.generations == 3
db.close()
""",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def _drop_workflow_schema(conn):
    # Remove only empty v32/v33 additions before reconstructing older storage.
    for table in (
        "console_command_receipts",
        "mobile_consolidation_batches",
        "mobile_import_authority_holds",
    ):
        assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0
        conn.execute(f"DROP TABLE {table}")

    # A pre-workflow fixture must remove the later feature, not just its version.
    objects = conn.execute(
        "SELECT type,name FROM sqlite_schema WHERE name GLOB 'workflow_*' "
        "AND type IN ('trigger','table') ORDER BY type DESC"
    ).fetchall()
    for kind, name in objects:
        conn.execute('DROP ' + kind.upper() + ' "' + name.replace('"', '""') + '"')


def _upstream_v15_database(path):
    db = owned_agent_runs_db(path)
    run_id = db.create_run(
        conversation_id="conversation",
        agent_kind="subagent",
        spawn_event_id="spawn-event",
        run_id="stable-child",
    )
    db.append_steps(run_id, [{"index": 0, "kind": "note", "summary": "saved step"}])
    db.set_status(run_id, "done", "saved result")
    receipt_id, _ = db.publish_console_activity(
        origin="fleet_survivor",
        logical_outcome_id="outcome",
        status="done",
        session_id=None,
        conversation_id="conversation",
        run_id=run_id,
    )
    with db.transaction() as conn:
        _drop_workflow_schema(conn)
        # Remove later feature shape as well as version rows: this fixture
        # must actually enter the v19/v20 upgrade path when reopened.
        # v24 Goal triggers depend on wake tables that this v15 fixture removes.
        conn.execute("DROP TRIGGER goal_launch_immutable")
        for table in (
            "goal_payload_reservations",
            "goal_evidence",
            "goal_checkpoints",
            "goal_reports",
            "goal_iterations",
            "goal_waits",
            "goal_runs",
        ):
            conn.execute(f"DROP TABLE {table}")
        assert (
            conn.execute(
                "SELECT name FROM sqlite_master WHERE name GLOB 'goal_*'"
            ).fetchall()
            == []
        )
        conn.execute("DROP TABLE agent_worktrees")
        conn.execute("ALTER TABLE agent_definitions DROP COLUMN max_wall_seconds")
        names = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='trigger' "
            "AND name LIKE 'automatic_%'"
        ).fetchall()
        for (name,) in names:
            conn.execute('DROP TRIGGER "' + name.replace('"', '""') + '"')
        for table in (
            "automatic_chat_start_attempts",
            "automatic_wake_claims",
            "automatic_wake_attempts",
            "automatic_work_reservations",
            "automatic_work_runtime_owner",
        ):
            conn.execute(f"DROP TABLE {table}")
        conn.execute("ALTER TABLE agent_runs DROP COLUMN work_chain_id")
        conn.execute("ALTER TABLE agent_runs DROP COLUMN budget_tokens")
        # v21 (agent routing, ADR-344) columns -- dropped so the standalone
        # route can genuinely apply agent_runs_v20_to_v21_agent_routing.sql
        # (task-19565; the file is only runnable against tables lacking
        # these columns, per its header note).
        conn.execute("ALTER TABLE agent_definitions DROP COLUMN provider")
        conn.execute("ALTER TABLE agent_definitions DROP COLUMN params_json")
        conn.execute("ALTER TABLE agent_runs DROP COLUMN resolved_provider")
        conn.execute("ALTER TABLE agent_runs DROP COLUMN resolved_model")
        conn.execute("ALTER TABLE agent_runs DROP COLUMN resolved_base_url")
        conn.execute("ALTER TABLE agent_runs DROP COLUMN resolved_params_json")
        # v32 (queued delegation, ADR-137) columns.
        conn.execute("DROP INDEX idx_agent_runs_queued_entry")
        for column in (
            "launch_origin",
            "queued_entry_id",
            "queued_runtime_owner_id",
            "queued_definition_id",
            "queued_owner_message_id",
            "queued_source_parent_message_id",
            "queued_settled_at",
        ):
            conn.execute(f"ALTER TABLE agent_runs DROP COLUMN {column}")
        conn.execute("DROP TABLE automatic_work_chains")
        conn.execute("DELETE FROM schema_version WHERE version > 15")
    db.close()
    return run_id, receipt_id


@pytest.mark.parametrize("standalone", [False, True])
def test_v15_upgrade_preserves_upstream_records_and_authority(tmp_path, standalone):
    path = tmp_path / "runs.db"
    run_id, receipt_id = _upstream_v15_database(path)
    if standalone:
        # task-19565: the standalone path applies EVERY agent_runs migration
        # file -- they are the hand-applied upgrade route for databases the
        # app cannot open, so an unexercised file in the family is a file
        # that can silently rot. v18->v21 were previously app-path-only.
        for version, name in (
            (16, "agent_runs_v15_to_v16_budget_tokens.sql"),
            (17, "agent_runs_v16_to_v17_automatic_work.sql"),
            (18, "agent_runs_v17_to_v18_runtime_owner.sql"),
            (19, "agent_runs_v18_to_v19_definition_wall_seconds.sql"),
            (20, "agent_runs_v19_to_v20_worktree_recovery.sql"),
            (21, "agent_runs_v20_to_v21_agent_routing.sql"),
        ):
            with sqlite3.connect(path) as conn:
                conn.executescript(
                    (Path("tldw_chatbook/DB/migrations") / name).read_text()
                )
                assert (
                    conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[
                        0
                    ]
                    == version
                )
    for _ in range(2):
        db = owned_agent_runs_db(path)
        try:
            row = db.get_run(run_id)
            assert row["status"] == "done"
            assert row["result"] == "saved result"
            assert row["spawn_event_id"] == "spawn-event"
            assert row["steps"][0]["summary"] == "saved step"
            assert row["budget_tokens"] is None
            assert row["work_chain_id"] is None
            assert db.list_unseen_console_activity()[0]["activity_id"] == receipt_id
            with db.connection() as conn:
                assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
                assert (
                    conn.execute(
                        "SELECT COUNT(*) FROM automatic_work_chains"
                    ).fetchone()[0]
                    == 0
                )
                assert (
                    conn.execute(
                        "SELECT COUNT(*) FROM automatic_work_runtime_owner"
                    ).fetchone()[0]
                    == 0
                )
                assert (
                    conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[
                        0
                    ]
                    == AgentRunsDB._CURRENT_SCHEMA_VERSION
                )
                assert (
                    conn.execute("SELECT COUNT(*) FROM agent_worktrees").fetchone()[0]
                    == 0
                )
                assert (
                    conn.execute(
                        "SELECT COUNT(*) FROM agent_definitions WHERE max_wall_seconds IS NOT NULL"
                    ).fetchone()[0]
                    == 0
                )
        finally:
            db.close()


def test_terminal_budget_is_atomic_with_upstream_lifecycle_and_visible_in_metadata(
    tmp_path,
):
    db = owned_agent_runs_db(tmp_path / "runs.db")
    try:
        chain_id = db.automatic_work.create_chain("c", root_submission_id="root")
        run_id = db.create_run(
            conversation_id="c", agent_kind="subagent", work_chain_id=chain_id
        )
        step = {"index": 10_000_010, "kind": "agent_run_completed"}
        assert db.set_terminal_with_step(
            run_id, "done", "answer", step, budget_tokens=23
        )
        assert not db.set_terminal_with_step(
            run_id, "done", "late answer", step, budget_tokens=46
        )
        row = db.get_run_metadata(run_id)
        assert row["budget_tokens"] == 23
        assert row["work_chain_id"] == chain_id
        assert row["result"] == "answer"
        assert "steps" not in row
        assert db.get_run(run_id)["steps"] == [step]
    finally:
        db.close()
