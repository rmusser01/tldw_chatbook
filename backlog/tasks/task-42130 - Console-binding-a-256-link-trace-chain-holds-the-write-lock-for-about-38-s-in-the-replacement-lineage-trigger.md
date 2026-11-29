---
id: TASK-42130
title: >-
  Console: binding a 256-link trace chain holds the write lock for about 38 s in
  the replacement lineage trigger
status: Done
assignee:
  - '@claude'
created_date: '2026-11-20 17:20'
updated_date: '2026-11-29 06:11'
labels:
  - console
  - trace
  - performance
dependencies:
  - TASK-38298
  - TASK-40578
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A chained trace replacement (TASK-38298, ADR-337 amendment 2026-11-06) writes up to 257 replacement rows in the IMMEDIATE dispatch-binding transaction. Every insert into `console_trace_surface_replacements` fires the `console_trace_surface_replacements_lineage` trigger, whose recursive queries walk the predecessor and replacement node chains toward the segment root, so each row costs time in proportion to the segment's stored depth. A chain therefore costs links x depth.

TASK-40578 measured it on dev d85e90bc9e with TASK-40577's check (M4 Pro, load1 4 to 7, thread CPU of the bind call, warm service, the real planner and preparation):

- 1,999 rows, 8 links: 36.2 ms CPU at the median (n=9); 13.0 ms with the trigger dropped from a scratch copy of the database (n=5), so the trigger is about 23 ms.
- 65,536 stored rows, 256 links: 38.5 s CPU, 39.8 s wall (n=3); 0.29 s with the trigger dropped (n=2). cProfile put 37.8 s of 38.2 s in the 257 inserts, about 147 ms each, against about 2.7 ms each at 2,000 rows.

So a send after Compact now or Edit & resend at the chain cap holds the ChaChaNotes write lock for about 38 seconds. ChaChaNotes connections open with a 15 s busy timeout, so a writer that waits on that lock would give up first (not exercised). A 256-link chain needs at least 65,281 stored sequences in its range whatever its live row count, so the cost at the cap does not depend on how many rows were live. With the trigger cost gone, validating the links would be most of what remains (0.22 s of 0.29 s at the cap, two passes; see TASK-40578's notes).

**Realistic sizes.** The TASK-40577/40578 review measured bind CPU on the branch head in the Compact now shape:

| Rows | Links | Bind CPU | Bind wall | load1 |
| --- | --- | --- | --- | --- |
| 2,000 | 8 | 36 ms | 36 ms | 3.5 |
| 5,000 | 20 | 164 ms | 164 ms | 3.4 |
| 10,000 | 40 | 1.03 s | 7.0 s | 82 |

The cost grows about as links x stored depth. A captured request carries at most about 20,000 messages, which is about 80 links. That means several seconds of write lock on CPU alone, and several times that in wall time under load. The trigger's per-row cost also grows with depth for an ordinary single replacement: about 147 ms per row at a depth of 65,536.

**What the user hits.** After Compact now or Edit & resend in a long chat, the next send stalls before dispatch while binding holds the write lock. Other ChaChaNotes writers wait on that lock, and they can fail with "database is locked" once the 15 s busy timeout runs out.

`Tests/Benchmarks/test_console_trace_chain_binding.py` reruns these shapes for AC#1. It is opt-in, set with `TLDW_TRACE_CHAIN_BINDING_BENCH=1`; `TLDW_TRACE_CHAIN_BINDING_ROWS` sets the sizes, and `TLDW_TRACE_CHAIN_BINDING_DROP_TRIGGER=1` measures with the trigger dropped, for attribution.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Binding is measured before and after the change at about 20,000 rows (about 80 links, the most a captured request reaches) and at the 256-link cap (65,536 stored rows): wall, CPU, the share spent in replacement-row inserts, and load1 with every run
- [x] #2 Binding a chain no longer costs time in proportion to the number of links times the segment's stored depth
- [x] #3 Every replacement row the current lineage trigger rejects is still rejected, and a test pins each refusal
- [x] #4 Any change to the trigger ships with a schema migration, as CLAUDE.md requires
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Measure before on unchanged dev code with Tests/Benchmarks/test_console_trace_chain_binding.py (instrumented to also time the replacement-row inserts): about 20,000 rows (about 80 links) and the 65,536-row / 256-link cap; wall, thread CPU, insert share, load1 for every run.
2. Enumerate every refusal the current console_trace_surface_replacements_lineage trigger makes (segment, predecessor head, replacement node, child-segment lineage both ways, start, end, replacement-chain ancestry, replacement equal to predecessor head) and pin each one in a new DB-level test file that is green on dev.
3. Design a check that does not walk the node chain per row, keeping every refusal; stop and ask the owner if it needs a product or ADR decision (enforcement moved out of the trigger, a stored depth or root column).
4. Ship the trigger change as a ChaChaNotes migration with a _CURRENT_SCHEMA_VERSION bump: trigger census pin, recovery schema policy and catalog, any VALID_TABLES / index census / index-plan pin the change needs; migrate a real older-schema database end to end in a test.
5. Measure after at the same sizes; mutation-check the new enforcement against the refusal pins and restore byte-exact.
6. Compare the trace suites by test id against a detached origin/dev worktree; live check with a real model in an isolated profile.
7. Size rows, inventory, preflight; ADR-337 note; tick ACs, notes, Done; resync to READY.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Binding a chain no longer costs links x stored depth: ChaChaNotes schema v90 rewrites the replacement lineage trigger to decide lineage from stored sequences.** At the 256-link cap the bind drops from 37.7 s to 0.32 s; at 20,000 rows (79 links) from 2.90 s to 98 ms.

**Design.** The v56 trigger accepted a row only when all of nine conditions held: (1) the segment exists, (2) the predecessor head exists, (3) the replacement node exists, (4) the head lies in the segment's lineage, (5) the replacement node is the segment's own, (6) it is not the head, (7) the start node and (8) the end node are on the head's chain, (9) the head is on the replacement node's chain. It answered 'is X on Y's chain' by walking predecessor_node_id from Y to the root, once per row. v90 keeps the same nine conditions, in the same structure, and answers that question from X's stored (segment_id, sequence) and Y's segment lineage: X is on Y's chain exactly when, for some segment in Y's lineage, X is that segment's node at or below the sequence the lineage reaches it through. Each lineage step jumps to the segment's inherited head, so the cost is one step per fork level, not per node. The equivalence rests on invariants the schema already enforces at write time: UNIQUE(segment_id, sequence); console_trace_surface_nodes_contiguous (predecessor at sequence - 1 in the same segment or the fork's inherited head; only a root-less segment's sequence 0 has none); the *_no_update triggers on nodes and segments; deletes only through trace GC, which re-checks the foreign keys of every child table before committing; foreign keys on for every connection. This is also the lineage ConsoleTraceRepository.read_lineage_surface_nodes reads by. The owner guard is recreated unchanged after the lineage trigger, so it still fires first (SQLite fires the newest trigger first) and a row both refuse keeps its message. Each recursive step must reach a lower sequence, a no-op on every admitted state that guarantees termination on a damaged file. No table, column or index changes, so no VALID_TABLES, index census or plan-pin rows. Not an owner question: enforcement stays in the trigger and nothing new is stored. The one caveat: a file whose node rows were written with the node guards absent (only a hand-built file; restore checks the catalog, not each row's history) is where the two triggers can differ, and there v90 agrees with the reader.

**AC#1, measured** (Tests/Benchmarks/test_console_trace_chain_binding.py, now also timing the replacement-row inserts; M4 Pro, n=3 per shape, thread CPU and wall of the bind, warm service, real planner and preparation):

| Shape | Before (dev c1eb4691ab): wall / CPU / inserts (share) | After: wall / CPU / inserts (share) | load1 before / after |
| --- | --- | --- | --- |
| 1,999 rows, 8 links | 36.0 / 35.9 / 24.0 ms (67%) | 13.3 / 13.2 / 0.72 ms (5.5%) | 4.1 / 4.3 |
| 20,000 rows, 79 links | 2,898 / 2,837 / 2,738 ms (96%) | 98.1 / 97.3 / 4.6 ms (4.7%) | 4.1-4.3 / 6.1-6.3 |
| 65,536 rows, 256 links | 37,652 / 37,340 / 36,983 ms (99%) | 320 / 320 / 18.4 ms (5.8%) | 2.3-3.5 / 3.4-3.7 |

Per row: about 2.7 ms at 2,000 rows and 144 ms at 65,536 before; 57 to 80 us at every size after. What remains at the cap is the two link-validation passes (235 of 320 ms), TASK-40578's duplicate pass among them.

**AC#2.** test_a_replacement_row_costs_the_same_at_any_stored_depth counts SQLite VM instructions of one row (progress handler): v56 2,166 at depth 64 vs 119,071 at 4,096 (2,327 vs 124,608 across nested forks); v90 374 vs 329 (543 vs 498).

**AC#3.** New Tests/DB/test_console_trace_replacement_lineage_refusals.py (shared graph in Tests/DB/trace_lineage_graph.py: a root, a fork, a fork of a fork, a sibling, a fork through a surfaceless fork, another owner's root, a spawned segment) pins 38 refusals, each by the conditions it breaks (5-9 each have a case that breaks only that one; 4 is implied by 5 and 9, so its cases also break 9), checked through the real INSERT (message the caller sees) and with only the lineage trigger left on the table, plus 13 accepted neighbours and the FK refusal of a wrong stored sequence. 53 passed on dev c1eb4691ab (v89) and on the head. Tests/DB/test_chachanotes_v90_replacement_lineage_trigger.py compares the v56 predicate (from the shipped v56 .sql) with the live one on every segment x head x replacement x range node of that graph plus split ranges (144,000 rows: 360 accepted, 143,640 refused, no disagreement) and on 60 generated fork forests (Hypothesis, 300 rows each); pins the node invariants v90 relies on; asserts the installed text and that the owner guard still fires first.

**Mutation checks** (each red, then restored byte-exact with Edit; git diff clean, file sha256 unchanged): start sequence bound dropped (5 pins + both comparisons + migration test red); end bound dropped (4 + 3); check 9 dropped (3 + 3); check 5 dropped (3 + 3); check 6 dropped (2 + 3); no inherited step in the head's lineage (5 accepted pins + comparisons + depth[nested-forks]); start segment ignored (6 + 3); start bound > for >= (3 accepted + 3); inherited-chain branch of check 4 dropped (5 accepted + 3); owner guard not recreated (segment_missing pin, install test, migration test); a node walk added back (depth test both shapes, 1,899 vs 98,620 steps, and the install test; every refusal and comparison test stayed green, as an equivalent but slow trigger should). Sandbox gate: trigger/table pairing loosened (other-table DENY red); source and sqlite_master restrictions dropped (5 DENY cases red).

**AC#4, migration.** tldw_chatbook/DB/migrations/chachanotes_v89_to_v90_replacement_lineage_by_sequence.sql through run_sql_version_step; _CURRENT_SCHEMA_VERSION 90. test_a_v89_database_upgrades_with_its_trace_intact_and_chains_still_bind builds a real v89 file (historical bootstrap) holding the forked graph and a 3-link chain bound by the v56 trigger, upgrades it, and asserts: version 90, the new and owner-guard texts, every trace row unchanged, every refusal pin, the old chain and the head before it still reconstruct, and a new 2-link chain (602..857)(858..905) binds, reads back cold and through the native reader. Trigger census pin moved (owner guard digest unchanged). Recovery carries v90 like v89: CHACHANOTES_V90_SCHEMAS (each v89 member with the new trigger text), policy lineage and step, Subscriptions stamps, and the restore sandbox admitting only the drop and create of the two replacement triggers on their own table during v89->v90; Tests/Backup_Recovery/test_lineage_trigger_sandbox.py migrates a real v89 candidate with a trace graph and refuses an altered v89 catalog. Current-catalog pins moved to V90 in test_core_owners, test_chachanotes_native76_compatibility and the v77 migration test (all green on dev before the edit).

**By id against a detached origin/dev c1eb4691ab worktree**, one file per command, 35 files (trace service, continuation, chained replacement, slot drop, failed-call retry ownership, rewritten history/tail/planner, fork lineage, GC, repository, native reader, projection; trigger/index census, historical bootstrap, v56/v63/v72/v77/v87 migrations, bare open, plan pins, sql validation; nine Backup_Recovery files): dev 1,350 passed; branch 1,647 passed; 0 ids with a different outcome; the 298 branch-only ids all pass (the three new files, the module ratchet, the [90] parameters).

**Live check (2026-11-28, isolated profiles, claude-haiku-4-5 through the review proxy, branch and dev).** One captured send, 600 messages appended through the DB API with the active leaf moved to the last, a captured send recording 603 rows, Compact now ('Conversation memory updated'), then 'Say just done.': on both, the reply arrived, all three calls complete, no refusal in the log, and the same ledger: links (0..255) (256..511) (512..602) to three placeholders and a final link (603..605). The send stage interval trace_dispatch_commit -> provider_entry was 48 ms on the branch and 50 ms on dev, against 44/45 ms for the first send: at 600 rows the trigger cost is a few ms, inside the noise. A larger chain could not be built live: Compact now's summary call returns 400 at 2,000 messages on dev too (filed as TASK-42980), and the transcript's j/k selection stops at the loaded window (n1936 of 2,000), so Edit & resend cannot reach an early message. The timing evidence is the benchmark.

**Live-check traps (for the next live check of a long chat).** Messages appended through the DB API are invisible to the Console until the conversation's active leaf is moved to the newest one (set_conversation_active_leaf). A burst of tmux send-keys -N 500 k is mostly dropped; single presses move the selection, but only within the loaded window. The Edit modal shows the selected message's text, which is the only way to see where an off-screen selection is.

**Size rows.** ChaChaNotes_DB.py 22580 -> 22587 (+7, exact, dated). Preflight green. Follow-up: TASK-42980 (Compact now 400 on a long chat; a 118,875 ms UI-loop stall in build_compaction_messages seen at 4,002 messages).
<!-- SECTION:NOTES:END -->

## Identity

Filed 2026-11-20 from TASK-40578's measurements. The highest task id on any ref's task paths and in any worktree was 42112; this task leapfrogs to 42130, which no ref or worktree holds.
