---
id: TASK-68377
title: >-
  Two copies started together on a new profile collide in config, scheduled
  tasks and start-up files
status: Done
assignee:
- '@claude'
created_date: '2026-12-30 18:15'
labels:
- bug
- config
- scheduling
- mcp
priority: high
dependencies:
- TASK-66273
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-66273 let two copies of Chatbook that start at the same moment on a new profile get past the recovery control folder. They still collide later in the same start: one copy exits with "File exists: config.toml", with "duplicate column name" from the scheduled tasks database, or with "raw_entry_identity_changed". A later single start always works, so nothing is damaged, but the person sees one of two windows die on the first start.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 When two copies find no config file, one writes it and the other takes that file; neither exits, and neither can read a half-written file
- [x] #2 Two copies that create or migrate the scheduled tasks database at once both finish, and the database holds exactly one version row, the newest
- [x] #3 Two copies that find no runtime policy file or no server target file at once both start
- [x] #4 A database file that another copy created a moment earlier is opened, not refused
- [x] #5 A start on a profile that has these files takes no new lock and does no new write
- [x] #6 It is recorded, with measurements, which other databases created at start-up check their version outside the write transaction
- [x] #7 Two copies that open the Watchlists store at once both start, on a new profile and on a finished one
- [x] #8 A start with nothing to write takes no lock, and a config folder that cannot hold the lock file does not stop a start that worked before
<!-- AC:END -->

## Implementation Plan

1. Reproduce each collision with real processes on new scratch profiles and find its cause before changing anything.
2. Measure the other start-up databases the same way.
3. Write tests that put a rival between the look and the write, and see them fail on the old code.
4. Fix each place at its look: take the lock first, then look.
5. Repeat the real-process trials on the fixed code.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All three collisions had the same shape: a start looked at the profile first and took its lock, or wrote without one, afterwards. Each place now takes the lock and then looks.

**Causes and fixes**

- `config.toml`: the look and the exclusive creation were two steps, and the file was filled in place, so another start could also read half of it. The first write now takes the config write lock, looks again and writes the whole file at once. A start that finds the file inside the lock loads it. The atomic write needs its folder pinned by the recovery layer, so `atomic_private_write_bytes` now pins a folder that the same operation created. The first write takes about 23 ms longer, once per profile, and leaves `config.toml.lock` behind; two recovery tests that need a start without that file remove it first.
- Scheduled tasks database: every migration read the schema before it held the write lock. All steps from v1 on begin with `BEGIN IMMEDIATE`. v3 to v4 runs its index statements one by one, because `executescript` would commit first; the stored text of each index stays the same, because a backup compares it. v0 to v1 adds its version row only to an empty table; it could leave a row for version 1 beside a later one.
- `raw_entry_identity_changed`: this did not come from `config.toml`. Two starts wrote `mcp_server_targets.json` at once, without a lock; `runtime_policy.json` had the same fault. Trying again would not have helped: after such a refusal the recovery code refuses every later attempt in that process. A start that finds one of these files missing, and has something to write, now takes the config write lock and reads again before it writes. Any other start takes no lock. When the lock file cannot be created (a read-only config folder) or not locked (a drive without file locks), the start goes on without the lock, as before. That refusal no longer marks the config as failed, which would keep a backup from pausing the session; on a drive without file locks the app's own settings save still does so, as before. The first write of `config.toml` also goes on without a lock on such a drive; every later save is still refused there.
- Watchlists store (`SubscriptionsDB`): found by the review and the measurements. It is the only other store built without a guard, so a collision there ended the start. Its schema work commits many times, so one transaction cannot hold it. A start that finds the store missing or unfinished now builds it under the config write lock; the version row is stamped last, which is how a start can tell. On a finished store, two starts could still collide while each replaced the same two search triggers; the create now accepts a trigger that is already there.
- Database files: a store refused a main file that another process had created since its look. It now opens that file, with the same checks as any other existing file. The code exists twice, for the helper process (POSIX) and for the app itself (Windows); both are changed. The Windows path was tested on macOS only.

**Real-process trials** (four processes on one new scratch profile, on `dev` plus the TASK-66273 branch)

| Trial | Failed before | Failed now |
|---|---|---|
| Whole `TldwCli()`, imports done before the gate | 5 of 24 (3 `config.toml`, 2 `raw_entry_identity_changed`) | 0 of 48 |
| Whole `TldwCli()`, imports after the gate | not run | 0 of 52 |
| Import of `tldw_chatbook.config`, its own imports done first | 4 of 48 | 0 of 80 |
| Import of `tldw_chatbook.app` | not run | 0 of 20 |
| Scheduled tasks database | 13 of 114 | 0 of 242 |
| Server target file | 167 of 344 | 0 of 704 |
| Runtime policy file | 238 of 344 | 0 of 704 |
| Watchlists store, new file | 11 of 135 | 0 of 242 |
| Watchlists store, finished file | 21 of 600 | 0 of 1427 |

One later single start after each round of the first four rows always worked. Real windows opened together on one new profile (three, then two on the final code) all reached the setup wizard, and all their databases passed the integrity check at the newest versions.

**Not changed here:** Media, Prompts, Evals, Workspace and Library ingest jobs check their version outside the write transaction in the same way (AC #6). The app catches these errors and starts without the store. The numbers are in the table below.

| Store, four processes on one new file | Failed before |
|---|---|
| Media | 185 of 231 |
| Prompts | 168 of 240 |
| Evals | 131 of 240 |
| Workspace | 105 of 240 |
| Library ingest jobs | 87 of 240 |
| Watchlists (fixed here) | 11 of 135 |
| Scheduled tasks (fixed here) | 13 of 114 |
| Collections, Guardian, Dreams, RAG index, ChaChaNotes: file creation only (fixed here) | 1 to 4 each |

Client notifications opens its file on first use, so its 0 of 240 says little. AgentRuns needs an execution owner and was not measured; by reading, it looks at its columns before it alters the table.

A second review found the two refused-lock cases, and a false checkpoint warning from the look at a Watchlists store in use; a read-only store no longer tries a checkpoint when it closes.

Still open, as before this change: on a finished profile, two starts can collide on `runtime_policy.json` or `mcp_server_targets.json` when the configured server was changed since the last start.

The check whether the Watchlists store is finished opens it read-only and adds about 27 ms to a start on a busy Mac, next to 98 ms for opening the store itself.
<!-- SECTION:NOTES:END -->
