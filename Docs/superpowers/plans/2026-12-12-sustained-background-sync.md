# TASK-1602.25 — Sustained automatic sync

ADR required: yes
ADR path: backlog/decisions/398-unchanged-prompt-pages.md
Reason: [ADR-398](../../../backlog/decisions/398-unchanged-prompt-pages.md) adds a bounded read-only owner check to the exchange. Preserve enrollment, native receipts and timer behavior from ADRs 381, 387, 393, 396 and 397.

1. Use a multi-page Prompt Library to exercise repeated scans while all seven families run on a single device. Measure callback time and profile reads separately from server startup and enrollment.
2. Run sustained edits initiated on both products, verify each through the receiving native store, then verify a quiet replay. Check other families before and after the large one.
3. Profile the recurring work, reproduce unnecessary work in a focused test, optimize the measured path and rerun the same workload. Document limits and targeted verification.

## Measurements

The [opt-in workload](../../Development/Sync-portable-content.md#sustained-editing-across-multiple-pages) uses one Chatbook installation and a disposable authenticated tldw_server at `6150f4bc86` on loopback. The first pass sends a local recipe and imports 201 server prompts. The three editing passes change different prompts on each product and also push a Chatbook Note and pull a server workspace description. The final interval checks for a quiet replay. The test compares sorted UUIDs including multiplicity, compares edited content through native readers and checks that both stores retain all 202 versions on replay.

### Local replay

A temporary SQLite trace around [the owner test](../../../Tests/Prompts_DB/test_prompt_sync_owner.py) counted enrollment guard calls and `BEGIN IMMEDIATE` statements for accepted recipes against an in-process paged inventory. For each size, use the same database with `sync.unchanged_page` disabled on that instance and then enabled. Count only the replay after initial materialization. The remaining write transaction checks for missing records. These counts exclude the application timer and network.

| Recipes | Pages | Guard calls before | Guard calls after | Write transactions before | Write transactions after |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 201 | 3 | 1,629 | 33 | 403 | 1 |
| 1,001 | 11 | 8,069 | 105 | 2,003 | 1 |

### Live timer

Both measurements used the same Chatbook working tree, macOS and POSIX shared helper. A temporary pytest fixture set `PromptSync.unchanged_page` to `None` for the per-record baseline. The comparison used the normal owner. Each run had separate databases and an authenticated server. The totals sum all eight callbacks, including the Note deletion check. They exclude startup, enrollment, assertions and the wait between ticks.

| Pass | All before (s) | All after (s) | Prompts before (s) | Prompts after (s) | Prompt profile reads before | Prompt profile reads after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First exchange | 14.178 | 12.431 | 6.196 | 5.381 | 1044 | 1047 |
| Edit 1 | 16.348 | 9.162 | 8.908 | 0.774 | 1655 | 59 |
| Edit 2 | 21.789 | 7.007 | 10.623 | 0.495 | 1655 | 59 |
| Edit 3 | 15.860 | 9.648 | 9.265 | 1.604 | 1655 | 59 |
| Quiet replay | 15.733 | 6.273 | 9.952 | 0.490 | 1649 | 45 |
| Four recurring passes | 69.730 | 32.090 | 38.748 | 3.363 | 6614 | 222 |
| All five passes | 83.908 | 44.521 | 44.944 | 8.744 | 7658 | 1269 |

Recurring callback time fell by 54% overall and 91% for prompts. The three edit intervals each required 59 prompt enrollment reads, down from 1,655. The quiet interval needed 45, down from 1,649. Profile opens stayed at 140 overall across the five passes in each run. First link still applies new records individually and incurred three extra enrollment reads. The timer remains at one minute.

This is one measured pair on a shared machine with staggered, overlapping test processes. Timings vary with scheduling and server load. The profile counts show the change in work directly. Only prompts exceeded one page. The scan still reads all records and checks native content. These measurements do not predict performance with large binary libraries, a slow connection or multiple concurrent devices.

## Verification

The initial baseline and optimized runs passed. Output capture hid their per-callback metrics. The profiler now reports through pytest's terminal summary, and both repeat runs produced 40 rows each. The combined offline and reopen scenario and the separate automatic prompt lifecycle test passed against the paired server. The latter used the ordinary one-shot preparation helpers. The targeted local suite passed 99 tests covering native prompt sync, the shared exchange and automatic controls. Ruff, format checks, Bandit on changed production files, whitespace checks and repository preflight passed. No dependency or license changes.
