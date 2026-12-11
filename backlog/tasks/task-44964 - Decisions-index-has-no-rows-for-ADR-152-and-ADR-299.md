---
id: TASK-44964
title: 'Decisions index has no rows for ADR-152 and ADR-299'
status: Done
assignee: []
created_date: '2026-12-03 16:26'
updated_date: '2026-12-11 09:30'
labels:
  - docs
dependencies: []
references:
  - backlog/decisions/README.md
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
backlog/decisions/README.md has no row for ADR-152 (Roleplay mode keys: single letters, the nav layer reserved) or ADR-299 (TUI keybinding and footer hint conventions). It exists on dev today; Roleplay frame B3 amends both ADRs and does not fix the index. Found during Roleplay frame B3 (TASK-33910.5, plan Docs/superpowers/plans/2026-11-26-roleplay-b3-keyboard-foundations.md).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The index carries a row for ADR-152 and for ADR-299, in its own order and format
- [x] #2 Every other decision file the index omits is listed in the task notes, with a row added or the gap recorded
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Diff every file in backlog/decisions/ against README.md's links and list the omissions.
2. Derive the index's order: the main Index table is sorted by each ADR's original (pre-renumber) number (renumbered-adr-index.md), the number's keeper first, with a few rows hand-placed (for example next to the ADR they amend).
3. For each omitted decision, write one `| [ADR-NNN](file) | Status | Decision |` row from the file's own text.
4. Insert the rows into the main table in that order without changing any existing row; record why each non-decision file has no row.
5. Verify: re-sweep, check the order, check each row's status and ADR references against its file; preflight, `check_adr_numbers.py`, the ADR checker's tests.
6. Once the branch sits on Roleplay frame B3, which amends ADR-152 and ADR-299 (2026-11-26), make those two status cells say what the files now say.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Docs-only change to backlog/decisions/README.md: 157 rows added to the main Index table, no existing row removed or reworded except the two status cells below. The gap exists on dev today and this change fixes it. Evidence and helpers (kept out of the repo): `.worktrees/.b3-fu/d4/` (`extract.py`, `build_rows.py`, `verify_rows.py`, `omitted-before.txt`, `omitted-after.txt`, `verify-rows.txt`).

**AC#1.** ADR-299 (formerly 031) sits right after ADR-031, as 297, 298 and 300 follow 029, 030 and 032; ADR-152 sits between ADR-151 and ADR-153. Both use the table's format. Their status cells include Roleplay frame B3's 2026-11-26 amendment, since this branch sits on B3: ADR-152 "Accepted; amended 2026-11-26 (TASK-33910.5, the letters act only from rail, list, grip and view-strip focus)"; ADR-299 "Accepted; amended by ADR-152 and ADR-210, and 2026-10-03 (TASK-34000, `ctrl+s` editor Save), 2026-10-27 (TASK-33622.3, Console list-mode letters) and 2026-11-26 (TASK-33910.5, Roleplay `ctrl+s` focus-scoped, screen-level `ctrl+enter` retired)".

**AC#2.** Dev 2fc70869d4's index omitted 160 files; it now omits 3, none a decision: `000-template.md` (the template), `README.md` (the index itself) and `renumbered-adr-references.tsv` (already linked from the Numbering section). Every other omitted decision file gained a row: ADR-007, ADR-008, ADR-012, ADR-013, ADR-014, ADR-015, ADR-017, ADR-019, ADR-020, ADR-023, ADR-024, ADR-026, ADR-027, ADR-028, ADR-039, ADR-040, ADR-041, ADR-042, ADR-044, ADR-050, ADR-060, ADR-066, ADR-068, ADR-070, ADR-071, ADR-078, ADR-080, ADR-085, ADR-093, ADR-095, ADR-097, ADR-110, ADR-111, ADR-112, ADR-115, ADR-116, ADR-119, ADR-120, ADR-121, ADR-123, ADR-126, ADR-129, ADR-130, ADR-131, ADR-132, ADR-134, ADR-135, ADR-136, ADR-137, ADR-142, ADR-150, ADR-151, ADR-160, ADR-161, ADR-165, ADR-168, ADR-169, ADR-170, ADR-171, ADR-173, ADR-174, ADR-175, ADR-176, ADR-177, ADR-178, ADR-179, ADR-180, ADR-181, ADR-183, ADR-184, ADR-190, ADR-191, ADR-195, ADR-196, ADR-199, ADR-200, ADR-204, ADR-205, ADR-207, ADR-216, ADR-218, ADR-220, ADR-222, ADR-223, ADR-228, ADR-229, ADR-230, ADR-231, ADR-233, ADR-234, ADR-236, ADR-237, ADR-238, ADR-239, ADR-241, ADR-251, ADR-252, ADR-254, ADR-255, ADR-256, ADR-281, ADR-283, ADR-284, ADR-287, ADR-288, ADR-290, ADR-291, ADR-294, ADR-296, ADR-301, ADR-303, ADR-306, ADR-307, ADR-309, ADR-310, ADR-311, ADR-312, ADR-313, ADR-314, ADR-315, ADR-318, ADR-319, ADR-320, ADR-322, ADR-323, ADR-324, ADR-325, ADR-326, ADR-327, ADR-328, ADR-331, ADR-332, ADR-333, ADR-334, ADR-336, ADR-337, ADR-338, ADR-339, ADR-340, ADR-341, ADR-342, ADR-343, ADR-344, ADR-345, ADR-346, ADR-348, ADR-349, ADR-352, ADR-353, ADR-370, ADR-371, ADR-372, ADR-373, ADR-374, ADR-375. A re-sweep on B3 101509dc77 found no ADR file added since (only the template is unlinked).
- Order: by original number, keeper first. ADR-318 (formerly 073) follows ADR-073; ADR-345 (formerly 148) follows ADR-148, ahead of the hand-placed ADR-347. Nine existing rows were already out of that order on dev and were skipped when choosing positions: 367, 369, 021, 073, 105 and 347, plus 302 before 033, 317 before 069 and 330 before 329. They exist on dev; this change leaves them.
- Status cells come from each ADR's own text; `verify_rows.py` matches all 157. ADR-370, 371 and 372 have no Status field, so their cells say "Not stated in the file".
- Four decisions exist under two numbers on dev (files compared; the rows say so): 093 is an earlier copy of 094, 115 of 121, 331 of 092, and 332 is identical to 328 apart from its renumbering note. This change does not merge them.

**Gates.** Preflight passed; `check_adr_numbers.py` passed (333 files unique, next free 376); Tests/Architecture/test_derived_artifact_checkers.py 91 passed. No test reads the index content.

**Found, not fixed (exist on dev; filed as TASK-46104).** 47 existing index rows render as plain text (35 in blank-line groups after the main table, 12 under "## Naming"); two ADR-286 rows with different statuses; the ADR-208 row has no Status column; ADR-171, 322 and 349 carry a stale second "Proposed" status line; ADR-370, 371 and 372 have no Status field; the duplicate decisions above; and no checker requires every NNN-*.md to have an index row, which is how 158 drifted.
<!-- SECTION:NOTES:END -->
