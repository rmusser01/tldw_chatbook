---
id: TASK-45801
title: >-
  Fix the 12-10 full-tier reds: boot CSS, Library shell, project-chat UAT and
  visual identity restore
status: Done
assignee:
  - '@claude'
created_date: '2026-12-10T19:10:00Z'
updated_date: '2026-12-11T06:39:35Z'
labels:
  - ci
  - nightly-reds
dependencies: []
references:
  - Tests/Performance/test_boot_css_byte_budget.py
  - Tests/UI/test_library_shell.py
  - Tests/QA/test_project_chat_uat.py
  - Tests/Backup_Recovery/test_visual_identity_restore.py
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The 12-10 Nightly regression (run 48514724422 on dev 498a527f00) was red in four places that every PR running the full tier inherits: the boot CSS byte ratchet, two Library shell nodes, the project-chat UAT job, and the native visual identity backup/restore roundtrip. Each red is either fixed at its cause or shown not to be a red, without raising a ratchet, skipping a test, or loosening an assertion.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The boot-parsed CSS census is within the ADR-097 limit with the limit unchanged, and every Library style that leaves the boot bundle still applies once Library opens
- [x] #2 The two Library shell nodes (compact surplus allocation and 60x20 editor-state allocation) pass as CI runs them, and the surplus test pins the layout the shipped Library actually has
- [x] #3 The project-chat UAT red is either fixed or shown to be attributed to the wrong node, with the job's real failures named
- [x] #4 The native visual identity backup/restore test passes reliably alone and under -n 4 load
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce each red on plain dev 2fc70869d4 before any edit; read each job log first.
2. Boot CSS: name the commits that grew the census (#4017, #4023). Keep the ratchet (ADR-097 forbids a raise without an owner ledger row): move #4023's Library-only input rules to the Library sheet as its own source comment intended, and drop the blank-line runs that comment stripping leaves in the generated sheets. Guard both with tests in a lane-run file.
3. Library shell: bisect the compact-surplus red; if a product change made the pin stale, re-pin to the measured geometry and assert the new shape explicitly. Reproduce the 60x20 teardown error with CI's shard and find which thread outlives the executor join.
4. Project-chat UAT: read which step failed and whether the FAILED line is the designed negative control.
5. Visual identity: reproduce the capture's scope_changed, diff preview vs capture inventory, fix the race where it is.
6. Run every red node and every touched test file twice (-n 4), preflight, ruff, Tests/Architecture if product code changes.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Two reds are fixed at their cause, one was attributed to the wrong node, and two could not be reproduced. No ratchet was raised and no test was skipped or loosened.

- **Boot CSS (fixed, limit unchanged at 608,090 B).** Dev measured 609,424 B.
  - #4017 (bc2e80aa78) added 4,183 B of Console CSS, which rides boot by design; that alone crossed the limit by 194 B.
  - #4023 (34d40417b5) added 1,140 B. Three of its LIB-03 Input rules (`features/_library.tcss:619-640`) say they belong to the lazy Library sheet, but the Library ScreenOwnedSplit claimed only `library`, so build_css kept them on boot (459 B).
  - Fix part 1 (`css/build_css.py`): the Library split claims `input--placeholder`, `input--selection` and `input--cursor` exactly. The Roleplay split's `input--placeholder` claim is the precedent.
  - Fix part 2 (`css/widget_css.py`): `without_source_comments` collapses the blank-line run a removed comment leaves to one blank line. Quoted strings are untouched. This removes 1,261 B.
  - Result: 607,704 B. The snapshot was refreshed with `update_boot_budget_snapshots.py --only css`.
  - Rejected: re-pinning upward, because ADR-097 needs an owner ledger row and most of the overage was waste. Also rejected: the research_workspace split the coordinator floated, because it is unrelated CSS and carries a first-paint risk on another screen.
  - Library computed Input component styles (rest and focused) are byte-identical to dev, checked with a temporary probe.
  - New guards in `Tests/UI/test_css_generated_comments.py`: a blank-line collapse test and a test that every claimed-class selector stays anchored to Library. Both were shown red first.
- **Library compact surplus (fixed).** Since #4023's LIB-02, with no note open the Notes list takes the whole stage at 80x24.
  - The browse-actions overflow row no longer exists at either size, and the list owner grows 8 -> 10 and 15 -> 16.
  - Re-pinned to the measured values, and the overflow row's absence is now asserted.
  - Bisect: passes at c4219f58c9, fails at 34d40417b5.
- **Library 60x20 teardown (not reproduced).** CI's executor join hit its 3 s limit at teardown. Locally there was no failure:
  - CI shard 14, in CI order and serial: 3 runs.
  - The six 60x20 nodes: 20 serial runs and 10 runs at -n 4.
  - Instrumented teardowns found no busy executor thread and no join over 0.2 s.
  - No code was changed for this one.
- **Project-chat UAT (misattributed).** The job's UAT step passed: "74 passed", and "all four cases passed with complete receipts".
  - The FAILED `[fenced]` line is the designed negative control. That step requires status 1, and its checker printed "missing README evidence correctly rejected".
  - The job exited 1 because of 2 failures in `Tests/UI/test_console_modal_dismissal.py`, which is out of scope (PR #4050).
  - Locally the UAT passes: 4 passed.
- **Visual identity restore (not reproduced).** CI hit `CaptureReviewRequired(scope_changed)`: the capture child's inventory changed between preview and capture.
  - Locally it passed every way it was run: alone 5/5; 8 concurrent copies at -n 4, 4 rounds (32/32); and the full CI Backup_Recovery lane at -n 4 on dev (1097 passed). A preview-vs-capture diff probe was armed throughout and never fired.
  - No code was changed for this one.
- **Lesson** added to `backlog/docs/lessons-testing-evidence.md`: a "lives in the lazy sheet" comment is not evidence that a rule left the boot bundle.
- **Verification:**
  - Red-node files plus touched files at -n 4, run twice: 1116 passed + 1 failed, then 1117 passed. The one failure was `test_library_shell_blank_note_autosaved_then_emptied_still_gcs_on_back`, and it also fails 5/5 alone on plain dev, so it was not introduced by this change.
  - Preflight and the ruff gate pass, and `ruff --select F` is clean.
  - Tests/Architecture, run serially on head: 2 failed (`test_code_identity_ratchet`, `__func__` 130 vs 128), and this diff adds no `__func__` reads. Plain dev 2fc70869d4 fails the same two (1607 passed on each), so no failure is head-only.

On dev ad87944714, #4058 and this patch both changed the generated CSS. Rebuilt the sheets from the merged sources and refreshed the ADR-097 CSS snapshot using its generator. Boot CSS measured 607,777 B, 313 B below the unchanged 608,090 B cap. The bundle sync check reproduced all the generated sheets, and the focused CSS and Library layout run passed 245 cases.

Local review found that the selector guard checked exact names while the splitter also claims hyphenated suffixes. The guard now checks both forms.
<!-- SECTION:NOTES:END -->
