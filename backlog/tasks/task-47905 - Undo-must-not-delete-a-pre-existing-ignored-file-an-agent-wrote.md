---
id: TASK-47905
title: Undo must not delete a pre-existing ignored file an agent wrote
status: Done
created_date: 2026-12-19 22:23
labels:
- console
- change-review
- data-loss
priority: high
updated_date: 2026-12-20 23:46
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 independent review of the folder-mode design (Docs/superpowers/specs/2026-12-19-console-folder-mode-design.md §4.4). Change review force-adds the paths a turn's write tools touched only at the end snapshot (Workspaces/change_turn_tracker.py:29, WRITE_TOOL_NAMES at :55). A file the folder's .gitignore ignores and that existed before the turn (.env is the canonical case) is therefore missing from the baseline. After an agent writes it, the turn diff shows it as Added, and Undo All's un-create path (Workspaces/change_revert.py) would delete the user's original file instead of restoring its earlier content. The module's own docstring gives the same reasoning for keeping read tools out of the force-add set. Reproduce with a failing test first: a pre-existing ignored file, a write_file to it in a turn, then Undo All. If it reproduces, fix it so Undo restores the pre-turn content or refuses with a clear reason, and never deletes a file that existed before the turn.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A regression test writes a pre-existing gitignored file during a turn, runs Undo All, and proves the original content survives (it fails on the current code if the bug is real)
- [x] #2 Undo All never deletes a file that existed before the turn; it restores the pre-turn content or refuses that path with a plain reason
- [x] #3 If the bug does not reproduce, Implementation Notes record the evidence and the task closes without code changes
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce: real temp root with .gitignore'd .env holding user content; tracked turn where write_file rewrites it (touched paths derived via ChangeTurnTracker.tool_touched_paths, as production does); run the real Console Undo All (prepare/apply_console_turn_undo over AgentRunsChangeReviewProvider). Confirm red.
2. Fix at the single delete site every Undo path shares: change_revert._guarded_uncreate. A B-absent path is deleted only when B would have captured it had it existed, judged by a record of what B's snapshot left out, written with B (round 3 replaced the first check-ignore approach; see notes). Otherwise the path is kept with a plain reason.
3. Keep non-ignored un-create unchanged (positive control in the same turn).
4. Negative control: revert the fix, confirm the regression test goes red.
5. Update Docs/User_Guide Change review page for the refusal; run touched/importing tests, size ratchets, ruff F, ruff_gate, markup check, preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The bug reproduced. Undo now never deletes a file it can't prove the turn created: it keeps the file and says why.

Reproduction (red on base 833ac8d952): a real temp root whose .gitignore lists .env, with user content in .env. A tracked turn rewrites the file; its touched paths come from ChangeTurnTracker.tool_touched_paths over a write_file step, as in production. The real Console Undo All (prepare/apply_console_turn_undo over AgentRunsChangeReviewProvider) deleted it: `AssertionError: Undo All deleted the user's .env`.

Root cause: a file absent from the turn's baseline (B) is not proof the turn created it; B holds only what its snapshot captured. change_revert._guarded_uncreate is the only delete in Change review, and every Undo route reaches it through revert_paths (Console Undo All, the Review screen's u/U, native confirmed Undo).

Fix (round 3 replaces round 2's check-ignore and ignore-rule byte compare, which an adversarial review broke):
- B's own record. Every snapshot writes git_dir/tldw-baseline-skips/<sha>: the existing paths it left out, taken right after the commit with the same env and excludes as `add -A`: `ls-files -o -i --exclude-standard --directory` (.gitignore files, global excludes, FORCED_EXCLUDES, the oversize/nested info/exclude lines) plus the oversize and nested-repo lists (newline names never reach info/exclude). `--directory` also lists a folder that merely holds only ignored files beside those files, so folder entries are kept only when `check-ignore --stdin` says the folder itself is ignored. One sha can be several windows' baseline, so the record is a union. Written with fsync, then rename, and an empty-token end marker: an empty or cut-short record reads as missing. Reuse refreshes its mtime.
- Un-create (_uncreate_refusal) deletes a B-absent path only when: every component is listed byte-for-byte by os.listdir of its folder, and no folder on the way is a symlink (realpath of the parent stays in the root); B's tree (ls-tree -r -t, read once per call) has no entry for the path or an ancestor that differs only by case or NFC (fold_name); a complete record exists; and neither the path nor an ancestor is in it. So each path is judged by B's rules, not today's: a self-ignored .gitignore or a global-excludes edit no longer changes the answer, autocrlf/symlinked .gitignore files no longer block every un-create, and an ignored file the turn created is removed again. A missing record refuses every un-create, which is why no check-ignore fallback remains: it could never allow a delete. Git failures fail closed (ls-tree is checked; a missing git raises).
- Force paths take the stored spelling (_exact_force_paths): each component as its folder lists it, then the index's spelling when that names the same file (samefile), so `config.json` written over `Config.json` stages no second entry and diffs as one M row.
- The .gitignore-first ordering in revert_paths is gone: with the record, order cannot change any answer.
- Retention prunes a live root's records unused for retention_days plus one day (prune_skip_records); before, they went only with the container.
- Notices: RevertOutcome.kept_reason marks a kept file. revert_notice (Console Undo All and the Review screen) gives one sentence per reason with up to five paths each, at warning severity when every other path reverted. A kept file is not a failure: the card ends "Undone, N kept" instead of offering a retry that would keep it again.

Round 4 (re-review of 2897b9ed6b):
- Unreadable folders. A folder nobody could open at B (mode 000) was in neither B nor the record, so once the turn opened it its files read as Added and Undo deleted them. scan_root now collects every folder os.walk could not open (onerror), and _record_skips also parses Git's "could not open directory" warning from its ls-files call; both are recorded as `dir/`, and KEPT_SKIPPED names the case. The walk is the main source: the Git environment does not pin the locale, so the warning is only matched in English. The warning covers a folder that turns unreadable after the scan. A test runs each source with the other switched off.
- Records by content hash. A record is stored once at tldw-baseline-skips/by-hash/<sha256> (synced, end marker kept); <sha> holds the hash. A read checks the hash, so a damaged record or pointer reads as missing and refuses. Retention drops pointers past the cutoff, then every record no remaining pointer names.
- Spelling checks ask the folder's volume, not Git's config. core.ignorecase and core.precomposeunicode describe the volume of the shadow repo (app data), which can differ from the root's (the reviewer's mixed-volume repro), so gating on them would delete through a twin: with ignorecase forced false, a case-only rename on APFS reads as a new A.txt that opens the user's a.txt (test_a_case_only_rename_never_costs_the_users_file goes red with the twin check off). Instead: a component listed only in another Unicode form is accepted when both names open the same entry (os.lstat + samestat), so a decomposed file or folder is un-created again; a B name differing in case or accents blocks the delete only when it opens the same entry as the path; the record check compares NFC forms. A case-only rename on a case-sensitive volume restores the old name, then deletes the new one, now a different entry: a clean undo. On a case-insensitive volume the restore writes B's bytes into the one file and the delete is refused (KEPT_SPELLING): the two names are one file. (Round 3's force-path mapping already keeps that second spelling out of snapshots there.) Verified on a case-sensitive APFS disk image: the reviewer's cs-new-twin and cs-distinct-ignored end clean, and the old twin check reddens both case-sensitive tests.
- Junctions. The folder walk checks os.path.isjunction beside is_symlink.
- Kept is persisted and settled. revert_paths records kept paths in the row's `reverted` list as KEPT_PREFIX ("\0kept\0") + path: paths never hold NUL, so readers that predate it match nothing, and native observe_reverted compares the same merged list. A new column was not used: AgentRuns_DB.py is at its size budget, and a v32 schema would ripple through the recovery catalog and its legacy bridges. settled_paths() splits the record. The card derives its end state from the rows (reload included): "Undone", "Undone, N kept", or "Kept N" when nothing was reverted. prepare_console_turn_undo skips settled paths, so a retry neither restores them again nor lists them as edited since, and the plan carries their counts into the label.
- Review-screen undos update the card. revert_paths bumps settled_revision() after recording; each card subscribes to App.screen_change_signal and, back on its own screen with Undo All still open and the revision moved, re-reads its turn's rows off-thread. No read happens unless some revert ran.
- chat_screen.py: the Undo All judgment moved to review_selection.console_turn_undo_report, so the screen is 18 lines shorter despite the new counts.

Round 5 (re-review of 6cd3f65299; supersedes round 4's "kept is persisted" and revision bullets, and round 3's retention bullet):
- Only KEPT_SKIPPED is recorded. It is a fact about the turn's start; the other reasons (no readable record, which a passing OSError also gives, a link, a spelling) are disk state that can change. RevertOutcome.kept_for_good decides it in one place: revert_paths records only those, and console_turn_undo_report ends the card only when every kept file is kept for good, counting only those in "Kept N"/"Undone, N kept". A file kept for another reason leaves Undo All open, as a reload shows, and the next try checks it again.
- Retention keeps every record a surviving row names. Row retention spares old rows a workflow still refers to, but their pointers went at 31 days by mtime, so every un-create there was refused. prune_change_history now reads the root's rows' baseline_sha/end_sha under the container lock it already holds and passes them as keep; a pointer goes only when no row names it and it is older than the cutoff plus a day (a turn in progress has a pointer but no row yet). No race: snapshots write or touch their pointer under the same lock, and the row comes later. A pointer that won't read now stops the record sweep for that pass instead of costing whatever record it named. The read is a query in change_retention because AgentRuns_DB.py is at its size budget.
- The card signal names the run. settled_revision(run_id) counts Undos per run; a card re-reads only when its own run's count moved.

Round 5 evidence and checks (2026-12-20, load average 40 to 68 from other sessions):
- New tests, each red on 6cd3f65299: a passing read error on the record, then a retry that deletes once it reads; a linked folder put back between two Undos; an exempt (workflow-window) row older than 31 days whose un-create still works after retention; a pointer that won't read keeps every record; the Console report leaves Undo All open for a file kept for a reason that can change; a card ignores another run's revert and re-reads for its own. Negative control: settled_revision ignoring the run id turns the card test red.
- 25 change-tracking, revert and Undo files (round 4's 24 plus test_finite_db_retirement), -n 3: 698 passed, 36 failed, 1 skipped, all timing waits at load ~50. Serially, 23 pass; 9 of the other 13 fail on base 1337708e6d too, and the last 4 pass on a later serial run here (root_identity_read passed 3 of 3 alternating with base).
- Both size ratchets: 246 passed. ruff --select F on tldw_chatbook and the touched tests: clean. ruff_gate: RATCHET OK. check_markup_interpolation: OK. preflight (PYTHON=.venv, scratch HOME): passed; no new diagnostics.

Trade-offs: Undo keeps genuinely new files for turns recorded before this change, and refuses a twin that is a hard link to the path. Every snapshot runs up to four more git commands: ls-files for the record, check-ignore when it lists folders, and ls-files --cached in each of the two force-path passes.

AC#3 does not apply, because the bug reproduced.

Evidence: Tests/Workspaces/test_change_revert.py.
- Round 3 tests, red on 7e6afecad1 unless noted, each turned from a reviewer repro where one existed: force-path spelling (case, NFD, NFD on disk); un-create of a case or NFD twin, one row and Undo All; a self-ignored .gitignore and a global-excludes edit; an ignored file the turn created, also in a folder holding only ignored files (record read once per call); autocrlf and symlinked .gitignore; a folder turned symlink (green before only because check-ignore exited 128); an empty and a truncated record; git failing or missing (green before too); grouped notice. Tests/Workspaces/test_change_bounds.py: record pruning. Tests/UI: card "Undone, 2 kept" and the mounted Console flow (warning, "Undone, 1 kept"), both red on the old UI.
- Negative controls, each red: spelling checks off (case one-row/Undo All); link checks off (symlink test); record check off (10 tests); no-record check off (3 tests); the index-spelling step off (NFD on disk).

- Round 4 tests, each red on 2897b9ed6b: an unreadable folder, once per source with the other off; a decomposed new file and folder; a new A.txt beside a.txt (case-sensitive volumes only, run on a case-sensitive APFS image); a junction (os.path.isjunction patched); kept paths recorded on the row and the revision bumped; one record stored for identical skip sets; a damaged pointer; retention dropping an orphaned record but keeping a shared one; Console: a retry skips settled files and counts them, the card gets kept and reverted counts; card: "Kept 2", reload ending "Undone, 1 kept" or "Kept 2", and a revert made on another screen updating the card on return. test_a_case_only_rename_never_costs_the_users_file passes on 2897b9ed6b too; it guards against gating the twin check on core.ignorecase.
- Round 4 negative controls, each red: the old unconditional twin check (both case-sensitive tests, on the image); the twin check skipped (case-only rename, APFS); NFC acceptance off (both decomposed tests); the junction check off; the walk's collection off (walk variant); the warning parse off (git-warning variant); kept recording off; orphan pruning off; the retry's settled-path skip off; the card's revision check off.

The reviewer's repro scripts (scenarios.py, scen2.py, scen3.py, scen4.py, copied, with a case-sensitive image mounted for scen3/scen4) all end safe on this head: unreadable-dir keeps priv/data.txt, cs-new-twin and cs-distinct-ignored remove only the new A.txt, and the mixed-volume root refuses to track (Git: "will not add file alias").

Checks (2026-12-20, on 2897b9ed6b plus this change; load average 55 to 75 from other sessions):
- 24 change-tracking, revert and Undo files (round 3's 20, plus test_change_turn_tracking, test_change_review_revert_retirement, test_console_read_retirement, test_console_review_selection_controller), -n 3: 641 passed, 20 failed, 1 skipped. Rerun serially, 12 pass. Of the other 8, 4 fail the same way on base 1337708e6d: the 2 test_console_turn_file_card_factory tests (RecoveryRequired: raw_source_selection_changed), test_real_native_git_pins_helpers_preserves_ignore_and_historical_bytes, and test_source_replacement_while_readiness_waits_for_publication_lock. 3 pass on a second serial run. test_admitted_callback_cannot_publish_ready_after_original_source_changes[registry] waits 3 s for the first snapshot: at load ~70 it failed 2 of 3 more runs here while base passed 3 of 3, then passed 4 of 4 on this head and 4 of 4 on 2897b9ed6b once load eased. The record's ls-files makes each snapshot one Git command longer than base (round 3's trade-off).
- Both size ratchets, serially: passed; chat_screen.py is 18 lines shorter than on 2897b9ed6b. Run beside them, test_console_review_selection_controller_boundary (screen ratchet row 24670 against its pinned 24690) and test_layer_direction (4 upward imports in LLM_Management) fail the same way on base.
- ruff --select F: clean. Tests/lint/ruff_gate.py: RATCHET OK. check_markup_interpolation: OK. ruff format: the files that were formatted on base still are.
- preflight (PYTHON=.venv, scratch HOME): the first run flagged the production diagnostic inventory, +1 call in the card: `logger.opt(exception=True).warning("Turn file card row re-read failed.")`, static text like the card's existing load-failure warning. Regenerated with --write after reading it; the rerun passed every derived-artifact check.
- The four touched test files, re-run on the final tree (-n 3): 144 passed, 1 skipped (the case-sensitive test, run on the image instead).

Files: tldw_chatbook/Workspaces/change_revert.py, change_tracking.py, change_bounds.py, change_retention.py; tldw_chatbook/UI/Console_Modules/review_selection.py; tldw_chatbook/UI/Screens/chat_screen.py, change_review_screen.py; tldw_chatbook/Widgets/Console/console_turn_file_card.py; Docs/security/production-diagnostic-inventory.json; Tests/Workspaces/test_change_revert.py, test_change_bounds.py; Tests/UI/test_console_turn_undo_all.py, test_console_turn_file_card.py; Docs/User_Guide/console/agent-runs-and-tools.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
