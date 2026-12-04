---
id: TASK-41770
title: "The decomposition recipe has no record of the media body-move series' rulings and traps"
status: Done
assignee:
- '@claude'
created_date: 2026-11-18 16:14
updated_date: 2026-11-29 11:52
labels:
- follow-up
- architecture-review-2026-10-25
- library
- docs
priority: low
references:
- backlog/docs/library-decomposition-recipe.md
- backlog/docs/lessons-testing-evidence.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The earlier Library series each have an "as landed" section in `backlog/docs/library-decomposition-recipe.md` (§11-§15 and §18-§23; §26 records phase C's media graduation). §22, "The media series, as landed", is wave 7's media extraction, not this series. TASK-36952.3 is the eight-slice series that moved 142 media bodies from LibraryScreen into the media controller, and it merged on 2026-11-18. The recipe does not mention it: 0 hits for 36952.

Its binding rulings and the traps it found live in two places only. One is the coordinator's working ledger, outside the repository. The other is two entries in `lessons-testing-evidence.md`. The next Phase A2 series (Notes or Prompts without the screen) needs them:
- **R1, asserts:** only the receiver may change inside an assert. The proof undoes each substitution and compares the def's AST with the base.
- **R2, body tokens:** an enumerated list of body tokens may change. Each `self in <widget>.ancestors` check (Form D) gets a red-first test, because that shape fails silently.
- **Patch census:** it covers every name a moved body calls that now resolves on the controller, not only the moved names.
- **A/B sets:** they come from Pilot selectors and key presses as well as name references.
- **Path-keyed guards and log filters:** source guards (`__file__` reads, `getsource(<module>)`, frame-file attribution) and log-record name filters keyed to `library_screen` are widened to the controller, and each widening is shown red on a planted violation.
- **Patched module globals:** a test that patches a `library_screen` module global misses a moved body, which now reads the controller module's global.
- **Duck-typed seams:** binding a name on the controller can switch on a `getattr(host, name)` seam for code that did not move. In 3.3 this was `_focus_library_list_entry_if_current`.
- **Incoming dev tests:** after every rebase, census dev's incoming test lines for reaches of moved names. In rb4 this found a dev test that called a pruned delegator.
- **RecoveryRequired ids:** ids blocked by `RecoveryRequired` run under the private-profile marker on both sides.
- **Prune census:** count the lambdas and attribute reads inside the screen's other controller constructors too. In 3.3 the browse controller's `sync_view` lambda kept alive a delegator the plan had marked for pruning.
- **Tokens inside a broad `except`:** an R2 token that fails to resolve inside a body's own `except Exception` is swallowed and shown as an ordinary failure. In 3.4 only the real-database restore tests would have caught a broken token in the restore worker.
- **Varying probe rows:** teardown-probe rows that vary run to run are judged by modal tuple at n=6, extended to n=12 when a mode splits.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The recipe has a section for the TASK-36952.3 series as landed, titled so it cannot be confused with §22's wave-7 media series: its rulings, its measured totals and the traps above, each with the slice that found it
- [x] #2 The section says which of these steps a future Phase A2 series must repeat
<!-- AC:END -->

## Implementation Plan

1. Read the series' sources: the eight subtask files and their parent, and the coordinator's rulings, ledger and per-slice reports (outside the repository).
2. Add §27 to `backlog/docs/library-decomposition-recipe.md`, titled so it cannot be read as §22's wave-7 series: the rulings, the measured totals, and each trap with the slice or rebase that found it (AC#1).
3. Say which steps a future Phase A2 series must repeat (AC#2). Point the STATUS note at §27.
4. Quote the owner only where the ledger records the owner's own words; mark paraphrases. Check every figure against a source, and that no email address or absolute home path is copied in.
5. Fix round 1 (review FG-rev1): per-slice numbers re-derived from git (I3), and M11 to M14.

## Implementation Notes

Docs only. `backlog/docs/library-decomposition-recipe.md` gains §27, "Phase A2, the media BODY moves (TASK-36952.3), as landed — not §22's wave-7 media series", and the STATUS note at the top points at it.

- **AC#1.** §27 holds the rulings (R1 to R4, the retarget receiver, the controller-size rule and the AC #4 timing rule), the measured totals and a per-slice table, and 13 numbered traps: the 12 in this task's description and one more, a dev hunk inside a body a slice had already moved (the third rebase). Each trap names the slice, review or rebase that found it.
- **Per-slice numbers (fix round 1), re-derived from git.** Each slice is its merge on dev against that merge's first parent (the eight merges 46a35471d4 to 47a05413cb). A stdlib `ast` script compared the two trees:
  - bodies moved, delegators kept and pruned, and the 40 further delegators 3.8 removed: as the table had them;
  - constructor arguments removed: 7, 2, 7, 6, 2, 8, 11 and 4 (3.8's 4 are 1 media callback and the 3 collapsed Notes getters), so 44 media callbacks: as the table had them;
  - receiver-only edits, by walking each changed test def beside its base: 79 (12 in an assert), 97 (1), 66 (3), 44 (2), 68 (0), 43 (2), 43 (0), total 440 (20). **3.1 and 3.3 were wrong (77 and 62, the first records).** The walk counts 430 of them directly, as receiver swaps or `_media_controller` hops. The other 10 are the same edits in another shape: 1 source line (3.2), 2 dotted patch strings (3.4), 5 function-local imports (3.5) and 2 module-attribute receivers (3.6). 3.8 has 1 more, in a `Docs/` script, outside the 440. 3.7 also holds one arrangement edit the count leaves out (review M1's added branch in the resize-geometry test);
  - R2 tokens: 1, 0, 1, 4, 0, 0, 4, 0, each shown as its line pair, and no other moved body differs;
  - patch receivers moved with the bodies: 2 strings in 3.4, 17 names in 3.5; `_sync_library_canvas` calls on the controller before 3.3: 8; the screen-pump census's anchors: 21 to 10 on the screen;
  - rb3's hunks: 27 (`-U0`) in 14 units plus one new method, where the section said 15 hunks.

  Not in git, so taken from the slices' run records: the 2,409 and 419 ids and the "at least 50", the 11 of 13 timing rows and the 49 to 82.5 ms median, and the 30-name patch census.
- **AC#2.** "What a future Phase A2 series must repeat" lists the steps in order, by trap number, and says what is not worth repeating.
- **Sources.** The parent and the eight subtask files, plus the coordinator's rulings, ledger and per-slice reports, which are outside the repository. R1 to R4 are the coordinator's rulings and are labelled so. Owner decisions are quoted in the words the ledger records, except the 2026-11-22 protocols ruling, which is quoted from TASK-41757's notes because the ledger only paraphrases it; the choice of option (a) for the second timing record is there only as a paraphrase and is marked as one. No email address or absolute home path was copied.
- **Not in scope, linked:** §27 sends a row-open move to the probe rows §9 gained in TASK-41761.

**Files.** `backlog/docs/library-decomposition-recipe.md`.
