---
id: TASK-46690
title: A Raw CLI command waits on the UI thread for a config write's cold window
status: To Do
assignee: []
created_date: '2026-12-13 20:17'
labels:
  - console
  - raw-cli
  - performance
priority: low
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Starting a Raw CLI command runs `ConsoleRawCliController.start_user_command` on the UI thread, and its native capture calls `ExecutionCapacity.begin_execution`, whose `_refresh_limits` reads four `[agents]` settings through `run_log._setting` and `get_cli_setting`. On a warm config cache those reads take no lock. A whole-file config write holds the settings rebuild lock and then the config-file lock, and from `_commit_serialized_cli_config_unlocked`'s cache invalidation until it republishes the cache is cold; a read in that window waits for the rest of the write. The whole app stops responding for that time. Since TASK-44940 the custody warms the config cache before it observes its log root, which waits in the same window; skipping that warm-up saved no time, because `begin_execution` then waited anyway.

A write usually takes milliseconds; a slow disk, an encrypted config or a large file makes it longer. The wait predates TASK-44940. TASK-35645 covers Console refreshes that wait for a rebuild; this is the Raw CLI start, an action rather than a refresh.

Found in the TASK-44940 review (2026-12-13), measured with a probe holding both locks for 2 s: each capture waited about 2.04 s.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Starting a Raw CLI command never holds the UI thread while a config write is in progress, warm cache or cold
- [ ] #2 The command still runs with the settings and the log root of the active profile once the write finishes, and is not refused because of the write
- [ ] #3 A test holds the settings rebuild and config-file locks, with the cache invalidated, for the length of a write and shows the UI thread returns promptly and the command then runs
<!-- AC:END -->
