---
id: TASK-46516
title: TTS delegated backup pin uncertainty test targets the retired in-process pin
status: To Do
assignee: []
created_date: '2026-12-13 10:01'
labels:
  - tts
  - db
  - testing
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/TTS/test_profile_configured_source_maintenance.py::test_delegated_backup_pin_uncertainty_survives_repository_close` is red in all 4 nodes on dev with a clean log (`DID NOT RAISE ProfileRepositoryError`). It is on no CI lane. It injects its failure in the parent process (`_delegated_pin_child`, lines 21-72). A wrapped `private._open_artifact_fd` picks out the read-only `profiles.sqlite` descriptor (the final pin's when `final_pin`, a preflight one otherwise), and `private.os.close` then raises `OSError` on it, after really closing it when `after` is True. `_prepare_source_artifacts` is wrapped only to set the `prepared` flag. Both seams run only in the in-process pin path; since 61a49de2e0 POSIX pins go through a helper process, so the backup succeeds. This is the stale pattern TASK-45924 fixed in `Tests/DB/test_sqlite_source_pin_lifetime.py`, so the guarantee it names (a delegated backup pin's cleanup uncertainty survives the repository close) has not been proven on the shipped path.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The guarantee is proven against the helper-process pin path (as TASK-45924 does for the DB file), or retired with the reason recorded in the notes
- [ ] #2 Each rewritten node has a negative control, and the file passes alone and in a Tests/TTS run at -n 4
- [ ] #3 Lane entries for the file are proposed
<!-- AC:END -->
