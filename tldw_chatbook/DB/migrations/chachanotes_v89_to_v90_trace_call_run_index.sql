-- TASK-42857: index provider-call chains by run_id. Every index on
-- console_trace_calls led with another column, so with no sqlite_stat1 the
-- chain lookups by run_id scanned every trace call of every conversation:
-- ConsoleTraceRepository.get_run_origin (once per chain the trace walks while
-- it validates a captured send) and read_next_call_sequence (once per
-- reservation). The table only grows.
CREATE INDEX idx_console_trace_calls_run_sequence
  ON console_trace_calls(run_id, call_sequence);
