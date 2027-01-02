"""Bounded agent step facts for bug reports, including legacy records."""

import sqlite3
import time

from tldw_chatbook.Provider_Contract import TOOL_FINISH_REASONS


def read_agent_report_event_tail(
    conn: sqlite3.Connection, conversation_id: str, limit: int
) -> tuple[dict, ...]:
    """Read a bounded tail without hydrating task, result or message bodies."""
    if type(limit) is not int or not 1 <= limit <= 500:
        raise ValueError("report agent event limit")
    previous_busy = int(conn.execute("PRAGMA busy_timeout").fetchone()[0])
    deadline = time.monotonic() + 5.0
    work = 0

    def stop_read():
        nonlocal work
        work += 1000
        return int(work >= 1_000_000 or time.monotonic() >= deadline)

    try:
        conn.set_progress_handler(stop_read, 1000)
        conn.execute("PRAGMA busy_timeout = 200")
        rows = conn.execute(
            """WITH scoped_steps AS (
                 SELECT runs.rowid AS run_order, runs.id AS run_id,
                        runs.parent_run_id, runs.status AS run_status,
                        runs.agent_kind, runs.resolved_provider AS provider,
                        runs.resolved_model AS model, steps.seq AS step_index,
                        steps.created_at AS stored_at,
                        CASE WHEN length(CAST(steps.payload AS BLOB)) <= 65536
                                  AND json_valid(steps.payload)
                             THEN steps.payload END AS bounded
                   FROM agent_run_steps AS steps
                   JOIN agent_runs AS runs ON runs.id = steps.run_id
                  WHERE runs.conversation_id = ?
             )
             SELECT run_id, parent_run_id, run_status, agent_kind, provider, model,
                    step_index,
                    CASE WHEN json_type(bounded, '$.owner_seq') = 'integer'
                              AND json_extract(bounded, '$.owner_seq') >= 0
                         THEN json_extract(bounded, '$.owner_seq')
                         ELSE step_index END AS seq,
                    NULLIF(substr(json_extract(bounded, '$.created_at'), 1, 64), '') AS created_at,
                    stored_at,
                    COALESCE(substr(json_extract(bounded, '$.kind'), 1, 128), 'unavailable') AS event_kind,
                    substr(json_extract(bounded, '$.tool_name'), 1, 128) AS tool_name,
                    COALESCE(substr(json_extract(bounded, '$.status'), 1, 128), 'unavailable') AS status,
                    COALESCE(substr(json_extract(bounded, '$.tool_outcome'), 1, 128), 'unavailable') AS tool_outcome,
                    substr(json_extract(bounded, '$.tool_protocol'), 1, 16) AS tool_protocol,
                    substr(json_extract(bounded, '$.finish_reason'), 1, 32) AS finish_reason,
                    CASE WHEN json_type(bounded, '$.tool_call_count') = 'integer'
                              AND json_extract(bounded, '$.tool_call_count') BETWEEN 0 AND 1000000
                         THEN json_extract(bounded, '$.tool_call_count') END AS tool_call_count,
                    CASE WHEN json_extract(bounded, '$.kind') = 'model_error'
                              AND json_extract(bounded, '$.sensitivity') = 'diagnostic'
                         THEN NULLIF(substr(json_extract(bounded, '$.summary'), 1, 200), '')
                         END AS diagnostic_error
               FROM scoped_steps
              ORDER BY run_order DESC, seq DESC, step_index DESC LIMIT ?""",
            (conversation_id, limit),
        ).fetchall()
    finally:
        conn.set_progress_handler(None, 0)
        conn.execute(f"PRAGMA busy_timeout = {previous_busy}")

    facts = []
    for row in reversed(rows):
        fact = dict(row)
        # Validate again at export. Old or foreign records need not have
        # been written by the live agent, and a missing count is not zero.
        if fact["event_kind"] not in {"model", "model_error"}:
            for name in ("tool_protocol", "finish_reason", "tool_call_count"):
                fact.pop(name)
        else:
            if fact["tool_protocol"] not in {"native", "fenced", "none"}:
                fact.pop("tool_protocol")
            if fact["finish_reason"] not in TOOL_FINISH_REASONS | {"parse_error"}:
                fact.pop("finish_reason")
            if fact["tool_call_count"] is None:
                fact.pop("tool_call_count")
        facts.append(fact)
    return tuple(facts)
