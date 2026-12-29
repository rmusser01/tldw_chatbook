---
id: TASK-62387
title: CI checks that opening a store does not load the app settings
status: Done
assignee:
  - '@claude'
created_date: '2026-12-29 22:20'
labels:
  - backup-recovery
  - ci
  - tests
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Importing `tldw_chatbook.config` starts a storage admission for the process and creates the user's data folder. Opening a store must do neither, so PR 3345 made imports lazy for the media, subscriptions and file notes stores. It added a check for each, but these run only when their files are started as scripts, against the real home folder, and nothing starts them. Whoever makes one of those imports eager again sees no red test on a PR into dev or in the nightly run.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The three checks run as ordinary pytest tests, each in its own process and in a scratch home
- [x] #2 Each check fails when its import is made eager again
- [x] #3 A pull request into dev that changes one of the stores, or the recovery code they call, runs the checks, and so does the nightly run
- [x] #4 The two comments and the docstring that PR 3345 made untrue are correct
- [x] #5 The remaining tests in the files the checks came from pass
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm on current `origin/dev` that nothing starts the checks.
2. Replace the three script-only functions with one parametrised test that starts a child process per check.
3. List the new file in `SUBSYSTEM_TESTS` for the folders whose code can break the rule.
4. Correct the comments and the docstring.
5. Make each import eager again and see its check fail, then run the affected tests, preflight and the Ruff gate.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The three checks are now one pytest test, `Tests/Backup_Recovery/test_cold_owner_imports.py`, with a fresh child process per store in a scratch home. The child opens and uses the store. Then it checks that `config` is not loaded, that no start-up admission was started, that no storage lease is left, and that neither the real profile nor the network was touched. The script-only functions are gone, and so is `test_mobile_file_notes_import.py`, which held nothing else.

**When they run**
- on a PR into `dev` (not a draft) that changes Python in `Backup_Recovery/`, `Chunking/`, `DB/` or `Notes/`, in the job "Dev smoke and affected contracts"; since TASK-60143 also when it is labelled `ci:full`
- in the nightly run on `dev`, in the same job
- in the release run for PRs into `main`, as part of the whole suite

They do not run on a push to `dev`, or on a PR that changes other folders only. The stores also import from `Utils/`, `Metrics/`, `STT/` and `Model_Artifacts/`; an eager import added there shows up in the nightly run.

**Each check fails when its import is eager again.** PR 3345's change was undone in one file at a time, in scratch copies:
- `Chunking/__init__.py`: only the chunking check fails
- `DB/Subscriptions_DB.py`: only the subscriptions check fails
- `Backup_Recovery/raw_participants.py`: only the file notes check fails. File Notes never imported `config` itself; opening it did, through this file. That is why the lane covers `Backup_Recovery/`.
- an admission started without loading `config`: the file notes check fails on that assertion

**Found on the way.** The three other tests in `test_mobile_chunking_import.py` were red on `dev`. Nobody saw it, because no lane for PRs into `dev` and no nightly job runs the file. This PR changes it, so CI would have failed here. The cause is in `Tests/conftest.py`: it loads `Chunking` early so that `Chunk_Lib` reads a setting before a test redirects the config, but since PR 3345 the package loads that module only on first use. The shared setup now names the module itself, which costs about 0.1 s per test process.

The same error hits tests in other files that first load Settings, the Library or the summarizer inside a test, when their file runs alone, as the light job runs it. In longer runs another file loads the module first. Three examples, each with one red test on `dev` and none with the fix: `test_shipped_google_catalog.py`, `test_first_chat_readiness.py` and `test_audio_chunking_seam.py`.

Not fixed here: three tests in `Tests/Internal_Prompts/test_summarization_migration.py` are red on `dev` and on this branch alike, for another reason (`config_source_not_installed`).

**Comments.** The one in `test_recovery_entrypoints.py` now names only the first step from `lab_runner` to `config`, because the full chain is what went out of date. The one in `test_core_owners.py` explained an import that no longer did anything; both are removed.

**Cost.** Three processes of 2-4 s. Of the last 400 merges into `dev`, 69 touch one of the four folders, and 7 of those would have needed one more runner.

**Not carried over** from the old checks: exact table names and template count, the closed file handle and the unchanged config file. None of them shows whether `config` was loaded.

**Checks.** On the rebased commit, these pass: the whole of `Tests/CI`, every file the light job selects for this PR, `test_core_owners.py`, preflight and the Ruff gate.

Files: the new test, `scripts/ci/tier_policy.py`, `Tests/conftest.py`, `Tests/CI/test_tiered_ci.py`, `test_mobile_chunking_import.py`, `test_mobile_subscriptions_import.py`, `test_core_owners.py`, `test_recovery_entrypoints.py` and `test_chunking_import_closure.py`.
<!-- SECTION:NOTES:END -->
