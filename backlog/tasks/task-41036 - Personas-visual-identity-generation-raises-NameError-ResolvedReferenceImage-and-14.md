---
id: TASK-41036
title: "Personas visual-identity generation raises NameError ResolvedReferenceImage, and 14 expression-generate tests are red on dev"
status: Done
created_date: 2026-11-15 02:03
updated_date: 2026-11-29 10:24
assignee: ['@claude']
labels:
- follow-up
- architecture-review-2026-10-25
- bug
- personas
- tests
priority: medium
references:
- tldw_chatbook/UI/Screens/personas_screen.py
- Tests/UI/test_personas_expression_generate.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`PersonasScreen._visual_identity_reference` (`UI/Screens/personas_screen.py:12003`) builds a `ResolvedReferenceImage`, but the module imports that class only under `TYPE_CHECKING` (`:422`). The import moved there in aaa58f4c9f (2026-08-30, "perf(boot): defer optional Console payloads"). So the call raises NameError at runtime, and any visual-identity generation that resolves a pack reference fails, including "generate all", restoring a missing canonical asset, and the provider-failure path.

`Tests/UI/test_personas_expression_generate.py` fails 14 tests on dev ecad404bd4 (2026-11-15) (`-n 4`, bootstrap profile):
- 5 fail on this NameError;
- 2 fail on fakes that lack a newer `submitted_...` keyword argument;
- 7 fail on cancellation, draining or call-ceiling assertions in the same generation paths.

TASK-36948.3's notes also recorded the NameError as pre-existing. The file runs on no PR lane, so CI does not see it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Generating a visual identity from a pack reference works in the app; a test that drives the real `_visual_identity_reference` was red before the fix
- [x] #2 Every node of Tests/UI/test_personas_expression_generate.py passes on dev at `-n 4`; each red node first gets a named cause
- [x] #3 The file runs on a PR lane, or the task notes say why not
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Run `Tests/UI/test_personas_expression_generate.py` at the base at `-n 4` and name a cause for every red node.
2. Import `ResolvedReferenceImage` inside `_visual_identity_reference`, the only runtime use. Not at module level: aaa58f4c9f moved the import off boot and the boot-import ratchets must not move. Check that no other `TYPE_CHECKING` name in the module is used at runtime.
3. Fix the remaining reds where each cause points (the two stale save fakes look like test faults; the rest must be re-read after step 2).
4. Add one test that drives the real `_visual_identity_reference` against a real pack (no `resolve_visual_identity` stub) and is red before step 2, unless an existing red node already does that.
5. Add the file to `scripts/ui_pr_gate_census.txt` at the tail and set `MINIMUM_FILES` to the new count.
6. Run the file at `-n 4`, its sibling importers, the boot-import ratchets and the screen size ratchets; live check that Roleplay opens and a character's reactions list shows (Generate is not pressed, it would contact a provider).
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Generating a reaction from a visual identity pack works again, and `Tests/UI/test_personas_expression_generate.py` is green and on the UI PR lane.

**Two product defects, not one.**
1. The NameError the task names. aaa58f4c9f (2026-08-30) moved `ResolvedReferenceImage` under `TYPE_CHECKING` but `_visual_identity_reference` still builds one. It is now imported in that method, so boot loads nothing more (both boot-import ratchets pass). No other `TYPE_CHECKING` name in the module is used at runtime without its own local import.
2. Found by the live check, and needed for "works in the app": the reactions browser never appeared. `_handle_edit_requested` started the pack load with `run_worker` and showed the editor afterwards. The load skips a hidden editor. `App.run_async` installs the eager task factory, so in the app the load ran inside `run_worker`, saw the hidden editor and stopped; the editor stayed on "Loading visual identity…" and hid the legacy slots too. `run_test` does not install that factory, so no mounted test saw it. The editor is now shown first (the same lines, reordered). The order dates from 772dac67c8 (2026-08-15); 88720028dc (the same day) added the displayed-editor check, which made the order a defect.

**The 12 red nodes at the base (12 failed, 95 passed, `-n 4`; the task counted 14), each with its cause:**
- `NameError` directly (5): generate_all one_failure and three_threads, candidate_authority_mismatch, generate_all_restores_missing_canonical, provider_failure.
- The same NameError, seen as a wait for a provider call that never came (4): generate_all cancellation, duplicate_generation ceiling, mode_transition, character_save_refuses_inflight.
- A fake older than the keywords its callee takes (3). e41fc622e2 (2026-10-21) added `submitted_snapshot`; ea766112ab (2026-10-22) added `submitted_attachment_snapshot`, which the two reconciliation fakes also lacked: `test_character_save_dispatches_normally_without_reaction_authoring`, `test_cancelled_character_reconciliation_releases_save_guard` (TypeError), and `test_cancelled_character_save_drains_post_commit_reconciliation` (its fake's TypeError ended the save before the event the test waits for, so it timed out). The fakes now accept the keywords.

**Tests added (both red first):**
- `test_visual_identity_reference_is_the_packaged_packs_own_image` drives the real `_visual_identity_reference` over the real resolver and the packaged Samira pack. Red on the NameError without the import.
- `test_edit_under_the_apps_eager_tasks_mounts_the_pack_and_generates` opens Edit and presses Generate under the app's task factory, with only the provider call stubbed. Red without the reorder ("the editor never left 'Loading visual identity…'", 0 browsers). The three-threads node was also red on the NameError in the same run.

**Result:** 109 passed at `-n 4`. AC #3: one census entry per test function (102) at the tail of `scripts/ui_pr_gate_census.txt`, because the whole file runs far over the 30 s per-entry budget. The review's serial run took 220 s: the entries sum to 218.6 s and the slowest is 4.84 s. Its replay over one nightly run, with each entry at that time, moved no shard by more than 0.16 min. `personas_screen.py`'s size row rises by the change's own lines (owner rule).

**Live check** (real app, scratch profile): before the reorder, Roleplay > Samira > Edit stayed on "Loading visual identity…"; after it, the 31 reactions list and their previews show. Generate was not pressed, since it would contact a provider.

**Covering run:** nine persona test files that open the editor: 722 passed, 13 failed, 1 error. The failing ids were rerun with the product change reverted and with it: 10 failed and 1 error each time. Eight failures and the error are the same ids both ways; the other two are from `test_roleplay_quit_guard.py`'s five cases, a different pair each run with the same message ("timed out waiting for the character editor to load the saved card"), so that flake is dev's. The other full-run failure (`test_personas_apply_and_remove_handoff_to_mounted_console`) passed in both reruns.

**Files:** `tldw_chatbook/UI/Screens/personas_screen.py`, `Tests/UI/test_personas_expression_generate.py`, `scripts/ui_pr_gate_census.txt`, `scripts/check_ui_pr_gate_census.py`, `Tests/Architecture/test_module_size_ratchet.py`.
<!-- SECTION:NOTES:END -->
