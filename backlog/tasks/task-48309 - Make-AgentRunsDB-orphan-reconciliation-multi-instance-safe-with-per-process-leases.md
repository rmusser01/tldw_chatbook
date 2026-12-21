---
id: TASK-48309
title: 'Make AgentRunsDB orphan reconciliation multi-instance safe with per-process leases'
status: To Do
assignee: []
created_date: '2026-12-21 12:10'
labels:
  - harness-200dev
  - gate-1
  - agents
  - stability
dependencies: []
references:
  - backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md
  - backlog/decisions/244-served-mobile-native-console-projection-and-remote-control.md
  - tldw_chatbook/DB/AgentRuns_DB.py
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Allow developers to run multiple concurrent `tldw-cli` terminal tabs or headless sessions against the same profile data directory without startup orphan reconciliation marking a sibling process's live agent runs as failed/orphaned.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each Chatbook process acquires a unique `owner_instance_id` backed by a non-blocking OS advisory lock file (`<data_dir>/owners/<owner_instance_id>.lock`, cross-platform POSIX `fcntl` / Windows `msvcrt`) and records `(owner_instance_id, host_pid, process_start_time_ns)` on runs it owns.
- [ ] #2 `AgentRunsDB.reconcile_orphaned_runs` skips runs owned by any `owner_instance_id` whose advisory lock is currently held by a live sibling process, reconciling only runs whose owner lock is free and process is proven dead (plus legacy unowned rows when no other owner lock is held).
- [ ] #3 Graceful process exit releases and removes its own lock file; hard-crash (`SIGKILL` / `TerminateProcess`) automatically releases the OS lock so the next process safely reconciles crashed runs.
- [ ] #4 Multi-process integration tests verify two concurrent Chatbook instances running active agent turns against one SQLite profile never mark each other's runs as orphaned, while a killed process's run is reconciled cleanly.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md
Reason: Amends ADR-244 single-process profile ownership with per-process advisory lock leases.
<!-- SECTION:PLAN:END -->
