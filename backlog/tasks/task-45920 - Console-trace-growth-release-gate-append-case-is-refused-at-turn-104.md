---
id: TASK-45920
title: Console trace growth release gate append case is refused at turn 104
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-11 12:27'
updated_date: '2026-12-11 13:23'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
dependencies:
  - TASK-45911
priority: medium
references:
  - Tests/Benchmarks/test_console_trace_growth.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-45911 (sweep of unlaned test directories, dev 2bb0e6277d, 2026-12-11). These files are on no pull-request lane, so nothing caught them; the config-redirect red (raw_source_selection_changed) hid some of them until TASK-45911 removed it. Each reproduces alone.
- test_console_trace_growth.py::test_console_trace_growth_release_gate[append]: TraceSurfaceChangeRefused, 'append dispatch failed at turn 104 with 104 active items'.
(The 18 test_character_qualification_fixture.py reds in the same sweep were the runner's basetemp outside the OS temp directory; they pass under pytest's default basetemp.)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each red node has a named cause, with the commit that changed the behaviour, and the task notes say whether the product or the test is wrong
- [x] #2 Every listed node passes; a product defect is fixed red first with a negative control, and a test re-pin keeps the property the test was written for
- [ ] #3 The files run on a pull-request lane, or the task notes say why not
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce `test_console_trace_growth_release_gate[append]` red alone at 969bf6e7ce and record the failing line.
2. Find what changed at turn 104: probe the surface refusal kind and the prepared request's message count, then name the commit from the code and confirm it by running the node at the commit and its parent in a detached base worktree (p4-base-ccndb).
3. Decide product vs test against ADR-337 decision 17, which defines the gate as an append-only 200-turn fixture. If the harness lets the request preparation drop history (so the fixture is no longer append-only), re-pin the harness so every turn's request carries the whole surface, without touching the checksummed fixture or its thresholds.
4. Negative control: show the re-pinned harness still fails when the request is windowed again; show the gate's growth assertions still bite.
5. Run the node alone, then Tests/Benchmarks at -n 4 twice; covering runs on base vs head for anything that imports changed code; preflight; ruff F; ruff_gate.
6. AC #3 (lane): no workflow edit; list the lane entry for the coordinator.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause: the test, not the product.** ADR-337 decision 17 defines the gate as an append-only fixture: every turn sends the whole surface. The harness in `_run_fixture` resolves a made-up model (`openai`/`gpt-growth`) and set no context window.

- 0077b872f1 (2026-09-16, merged in #2703, "preserve model settings and keep provider setup responsive") made request preparation budget against `resolution.context_window or resolve_context_window(...)`. Before it, the budget read only a configured `context_window` cap, which this harness never set.
- From that commit on, an unlisted model got the fallback window, whose safety window drops the oldest compactable message once the transcript outgrows it. The append case first went red at turn 9, under the 4,096-token openai fallback of the time.
- ee8d2b22f0 (2026-10-03, TASK-33940.5) gave unlisted OpenAI models ADR-052's 32,000 fallback, which moved the refusal to turn 104.
- At 969bf6e7ce the prepared request holds 103 messages for any input of 104 or more. The trace planner refuses that front drop plus append as `unsupported_surface_change` (`count_or_span`: prefix 0, 103 changed), which surfaces as `TraceSurfaceChangeRefused`.

**How the commit was found.** A first-parent bisect of 1e846feb25..9fcf153421 (513 commits) ran a direct `_run_fixture` probe; the full gate errors at some of those commits for an unrelated coverage node. It named merge 1c0327b3bb (#2703). Inside it, 0077b872f1 is the commit: its parent gives 200 calls, and 0077b872f1 fails at turn 9.

**Fix.** The harness's `ConsoleProviderResolution` now states `context_window=ContextWindowResolution(1_000_000, "fixture", True)`, with a comment citing decision 17, so the fixture is append-only again. The checksummed fixture, its thresholds and the gate's assertions are unchanged.

| Measure (one DB) | Value | Threshold |
|---|---|---|
| append: calls | 200 | |
| append: total | 333,562 bytes, 1,605 rows | |
| append: second-half / first-half bytes | 0.992 | 1.25 |
| append: second-half / first-half rows | 0.994 | 1.25 |
| replace: calls | 210 | |
| replace: total | 358,965 bytes | |
| replace: second-half / first-half bytes | 0.986 | 1.25 |
| replace: second-half / first-half rows | 0.993 | 1.25 |

The append total matches the last green commit, 1e846feb25 (09-05): 333,521 bytes, 1,605 rows.

**Negative control.** The same line set to `ContextWindowResolution(32_000, "application fallback", False)`, the value an unlisted model resolves to, fails again: "append dispatch failed at turn 104 with 104 active items". The line was then reverted.

**Verification (2026-12-11, base 969bf6e7ce).**
- Gate node (both params): 2 passed in 89 s at `-n 2`, about 70 s per param.
- `Tests/Benchmarks` at `-n 4`: base 1 failed (this node) / 101 passed / 1 skipped; head 102 passed / 1 skipped. The skip is the opt-in chain-binding bench. Head was run twice with the same result.
- `ruff check --select F` on the file passes, and so does `Tests/lint/ruff_gate.py`. `ruff format --check` is clean.
- `scripts/preflight.sh` passes.
- `Tests/Architecture`, run serially with `--timeout=2400`: 1609 passed / 5 skipped on both base and head.

**AC #3 (lane).** No workflow edit in this task, and the file is on no pull-request lane. Add `Tests/Benchmarks/test_console_trace_growth.py`, the whole file, to a lane. The two gate params cost about 130-150 s of a lane's time; the other tests in the file take about 2 s. Its `verified_scenario_evidence` fixture runs the fixture's coverage nodes in a pytest subprocess (nine files: seven `Tests/Chat/test_console_trace_*.py`, plus `test_console_request_provenance_routes.py` and `test_trajectory_capture.py`), so the gate also goes red when one of those nodes does.

**Possible product follow-up, not verified as user-visible.** A Console send with trace capture on, whose request preparation drops the oldest message (for example a long chat sent without compacting), is refused by the trace planner as `unsupported_surface_change` rather than recorded. Worth a check that the product reaches this state only through compaction.

Files: `Tests/Benchmarks/test_console_trace_growth.py`, `backlog/docs/lessons-testing-evidence.md` (new entry: a harness that leaves the context window unset tests the fallback window; plus the scratch-HOME traps met while replaying old commits).
<!-- SECTION:NOTES:END -->
