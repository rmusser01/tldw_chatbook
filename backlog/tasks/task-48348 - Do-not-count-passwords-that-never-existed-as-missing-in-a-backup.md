---
id: TASK-48348
title: Do not count passwords that never existed as missing in a backup
status: Done
assignee:
- '@claude'
created_date: 2026-12-23 04:35
updated_date: 2026-12-23 10:05
labels:
- backup
- recovery
- credentials
- bug
priority: medium
references:
- tldw_chatbook/Backup_Recovery/credentials.py
- tldw_chatbook/DB/citation_fingerprint_policy.py
- Docs/Backup-and-Recovery.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
An encrypted backup that includes saved credentials is marked Partial on practically every profile, and a Replace restore refuses a Partial backup. On a brand-new profile the backup reports 18 missing credentials that never existed: four slots for the server in the shipped config, counted once for the config and once for the server list; five image services from the shipped config; and the citation key, which the database names when it is created although the app only makes one, under a new name, at its first use (five owners share that database). Even a fully set-up server uses only one of its four slots. Users must also acknowledge these warnings one by one, both for the backup and for the safety copy that a Replace makes. ADR required: no. Reason: the rule that missing data makes a backup Partial stays; only slots with no data behind them stop counting, and no format, storage or dependency changes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An encrypted backup with saved credentials of a brand-new profile is complete, and a Replace restore accepts it
- [x] #2 With a keyring that can be read, a credential that never existed is not listed, neither for a backup nor for the safety copy of a Replace, so it needs no acknowledgement
- [x] #3 An empty slot that the stored data depends on still counts as missing, and slots that cannot be read still make the backup Partial
- [x] #4 A credential saved in a slot that the stored data does not name is still backed up
- [x] #5 An acknowledgement that is no longer needed, such as one in a script written for the old warnings, does not block a backup or a Replace
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Show the false warnings with the shipped config and with an unused citation key
2. Skip an empty slot that is only looked into, at the places that record slots
3. Skip the citation key while no stored row depends on it, by the rule the app itself uses before it makes a new key
4. Keep the cases of criteria 3 and 4 covered by tests
5. Run the backup, recovery, credential and citation tests, then check a real backup and a real Replace
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
An empty credential slot now counts as missing only if the stored data depends on it.

**Cause.** The capture looked into slots that only say where a credential would be (four per server, one per image or video service listed in the config) and recorded each empty one as `credential_missing`. The same happened for the citation key: the database names a key from the start, but the app only makes one, under a new name, at its first use. The first live check, with only the server and service slots fixed, still reported the citation key five times; that is how it was found.

**Change.**
- `credentials.py`, `_capture_owned`: a slot without a named `keyring:` entry is `optional`. An empty one leaves neither a record nor an issue; a filled one is saved as before; an unreadable one is still reported.
- Citation key: `optional` while no stored row depends on it. The query behind `CitationTraceRepository.fingerprint_bearing_rows_exist` moved to `DB/citation_fingerprint_policy.fingerprint_bearing_rows_exist` (placed there when PR 3345 landed the same extraction), which needs no app database class; the repository calls it, so there is still one rule. The size row of the repository module went down with it.
- `capture.py` and `replacement.py`: a backup and a safety copy are refused only for an issue that was not acknowledged, as the Replace already does for its archive. They asked for an exact match before, so a script that acknowledges the old lines by name would have started to fail. This was not in the plan; the first review found it. A list that leaves one issue out is still refused, and a test now says so.
- Guide: `Docs/Backup-and-Recovery.md` says what is not listed, and what a locked keyring means.

**Decisions.**
- The record of an empty slot goes away with the issue. Nothing needs it: planning and restoring accept a list without it, and an operation started before the update is only checked for the form of its recorded issues.
- A server or service credential that was saved once and later removed from the keyring is no longer listed, because the stored data does not say it ever existed. Named entries still are.
- Archives made before this change keep their Partial mark; a new backup is needed for a Replace.
- `credential_personal_context_link_keys_excluded` is unchanged. It is a deliberate notice and does not make a backup Partial.

**With PR 4078** (open, same capture code). No conflict between the two. Three of its test files run on both changes: 39 passed, 2 failed. Those two expect the four empty server slots to be reported (`len(found.settled) == 4` and `len(issues) == 4`), so whichever merges second changes that to none.

**Existing tests.** Four relied on the false lines. `test_manual_credential_readiness_is_separate_from_snapshot_consistency` now uses a keyring that cannot be read as its example of missing data. The service test and the later rollback test expect no lines (review found both). The pet-folder chain in `test_created_owner_rollback.py` gets its review from a locked keyring.

**The CI run found one more.** Both cases of `test_replacement_publication_scopes.py::test_complete_cli_replacement_admits_mapped_sources` ran into the fixed 90 s it gave two Replace attempts and the abort between them. No lane runs that file; it was picked here because it imports a script from `test_recovery_service.py`. Side by side at load 40 that step took 310 s on dev's code and 324 s here, with the same 21 lines to acknowledge and the same CPU time at the same point, so the limit was wrong and not the change. The step now waits with `_wait_while_busy`, like the backup step before it: it fails after 60 s without CPU, or at 600 s.

**Checked** (2026-12-22/23, base dev 3be33fae3c, macOS, scratch profiles, fake keyring, machine load 80-180).
- New tests: red on dev's code, green here. The case where one warning stays unacknowledged is green here and red with a deliberately wrong rule.
- `test_capture.py`, `test_credentials.py`, `test_rollback_credentials.py`, `test_credential_profile_scopes.py`, `test_replacement_abort.py` and the size rows: 402 passed. `test_replacement.py` and `test_credential_admission_recovery.py`: 31 passed. The six citation files: 206 passed, plus the race test with longer child limits; the one failure is listed under "Seen, not touched".
- Several tests hit fixed time limits at this load. They were repeated in a scratch copy whose only other difference is longer limits (in the tests, and in the product the 60 s and 30 s waits for the maintenance lock and the 30 s the app has to pause): the full-screen Replace in `test_default_service_replacement.py`, the pet-folder chain in `test_created_owner_rollback.py`, the citation race test, the three cases of `test_selected_owner_finish.py::test_fresh_finish_preserves_retired_history_namespace` and `test_personas_shows_the_interrupted_import_notice_after_recovery`. All pass there.
- Four tests in `test_backup_restore_screen.py` failed here, and three of the same four on dev's code. They read `service.current()` right after the click, but the screen starts the operation in a thread worker. With a wait at that point, nine of nine pass here, the seven cases of `test_replacement_omissions_require_explicit_review_after_untouched_abort` among them.
- Live, a brand-new profile: the backup went from 18 lines and Partial to no line and coherent. A Replace from it, an archive that includes credentials but holds none, ended with `restoration_validated`; its safety copy listed nothing, a note added after the backup was gone, and the app started. No automatic test covers that combination end to end.
- An operation that the old version had left at `prepared` was aborted with this version. A Replace whose caller went away before the final check was rolled back by the app, and the profile was as before.
- Live, a second new profile: the app was started and closed, then a server key saved. The backup asked only for the two manual-recovery lines of that key, was coherent, and `credential-recovery.json` in it holds the key.
- Live, the same profile, a Replace as recovery mode runs it (`keyring.backends.null`): the archive was accepted, the safety copy stopped with 21 `credential_unreadable` lines (every slot, as before this change), `abort` left the profile untouched, and the second attempt with those lines acknowledged ended with `restoration_validated`. This list is not solved here; PR 4078 moves it into the review.
- `test_f9_created_archive_restores_and_opens_through_actual_controls[encrypted_credentials]` fails with and without this change (next section). With that defect fixed in the scratch copy it passes with this change.

**Seen, not touched.** On `dev` without this change, these fail too:
- A backup from the running app can end in `admission_timeout`. `for_verified_library` (`Sync_Interop/notes_purge_sync.py`, PR 4140) runs `for_library_database` with a bare `asyncio.to_thread`, shortly after the start and then every 60 s. The connection it opens stays with the idle pool thread, and the app cannot pause while it is open. Found by recording the leases during the pause; `run_owned_db_call` at both places fixes it.
- `test_restore_plan.py::test_shipped76_archive_stages_installed_schema_without_changing_source` (two cases), since the merge of PR 4140 (d926f130a7) removed the re-export of `_assert_legacy_queue_quarantine` it imports.
- `test_citation_trace_repository.py::test_active_lookup_verifies_body_and_preserves_historical_summary_on_mismatch`: its raw `UPDATE messages` is refused by the message guard trigger.
<!-- SECTION:NOTES:END -->
