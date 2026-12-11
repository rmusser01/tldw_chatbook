---
id: TASK-45916
title: Unlaned App tests red on ingest provider resolution, a moved uuid import and the construct import allowlist
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-11 12:27'
updated_date: '2026-12-11 16:59'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
dependencies:
  - TASK-45911
priority: medium
references:
  - Tests/App/test_submit_library_ingest_job.py
  - Tests/App/test_construct_runtime_imports.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-45911 (sweep of unlaned test directories, dev 2bb0e6277d, 2026-12-11). These files are on no pull-request lane, so nothing caught them; the config-redirect red (raw_source_selection_changed) hid some of them until TASK-45911 removed it. Each reproduces alone.
- test_submit_library_ingest_job.py::TestIngestJobOptionsWiring::test_undispatchable_provider_records_skip_reason: provider 'custom' now resolves to api_name='custom-openai-api' instead of a skip reason.
- test_submit_library_ingest_job.py::test_folder_refusal_occurs_before_any_admitted_child: module 'tldw_chatbook.app' has no attribute 'uuid'; the import moved to app_ingest_queue in ee257a709f.
- test_construct_runtime_imports.py::test_construct_time_runtime_imports_stay_within_the_allowlist: TldwCli.__init__ now imports Utils.path_programs, which is not on the allowlist.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each red node has a named cause, with the commit that changed the behaviour, and the task notes say whether the product or the test is wrong
- [x] #2 Every listed node passes; a product defect is fixed red first with a negative control, and a test re-pin keeps the property the test was written for
- [ ] #3 The files run on a pull-request lane, or the task notes say why not
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the three nodes red on 969bf6e7ce and name each cause with its commit.
2. Undispatchable provider: c8111cc8cb (TASK-41143) mapped `custom` to `custom-openai-api` on purpose and moved the sibling Library test to `local_onnx`; re-pin this node the same way, keeping the "ready but no handler records a skip reason" property.
3. uuid patch: ee257a709f moved the folder-batch `uuid.uuid4()` call and its import into `app_ingest_queue`; patch the uuid module through that module, keeping the original global-patch semantics.
4. Construct allowlist: 318d1bdc27 (TASK-43260) replaced `shutil.which` with `find_path_program` inside `FileNotesGitService.__init__`, which `TldwCli.__init__` builds. Decide from that commit whether the lookup belongs at construct; if deferring is not cheap and safe, add the reviewed row naming the owner.
5. Verify the nodes alone and Tests/App at -n 4 twice; lanes listed for the coordinator, no workflow edits.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Three test re-pins on branch `arch/bl-agents-app-reds` (base 969bf6e7ce, the #4089 head on dev 2bb0e6277d). No product change. All three nodes were red at 969bf6e7ce and are green on this branch, both alone (`-p no:xdist`) and in the directory runs.

**Per node: cause, commit, product or test:**
- `test_submit_library_ingest_job.py::TestIngestJobOptionsWiring::test_undispatchable_provider_records_skip_reason`. **Test.** c8111cc8cb (TASK-41143, #3606, landed 7c38e5c991 on 2026-11-17) maps the `custom` readiness key onto `custom-openai-api` on purpose, so `custom` is now dispatchable. The same commit's notes moved the sibling Library test to `local_onnx`. This node now uses `local_onnx`, which is keyless-ready and has no chat handler, so it keeps the property it exists for: a ready provider with no handler records a skip reason rather than failing at analysis time.
- `test_submit_library_ingest_job.py::test_folder_refusal_occurs_before_any_admitted_child`. **Test.** ee257a709f (TASK-33011, #2881, landed 48019b1914 on 2026-09-28) moved `LibraryIngestQueueMixin`, its folder-batch `uuid.uuid4()` call and its `import uuid` into `app_ingest_queue.py`. The test patched `app_module.uuid`, which no longer exists. It now patches `ingest_queue_module.uuid.uuid4`. That is the same global `uuid` module object, so the original patch semantics are unchanged, and the assertion that the refusal happens before any id is minted still holds.
- `test_construct_runtime_imports.py::test_construct_time_runtime_imports_stay_within_the_allowlist`. **Test.**
  - Cause: 318d1bdc27 (TASK-43260, #3834, landed a5d53f5798 on 2026-12-07) replaced `shutil.which("git")` with `find_path_program`, which never chooses the current directory, inside `FileNotesGitService.__init__`.
  - Path: `TldwCli.__init__` (app.py) reaches that constructor through `build_file_notes_session_owner`.
  - This is the same construct-time lookup as before; only its home module is new. That commit added `Utils.path_programs` to the UI-ready census (ADR-097) but missed this construct census. The module is standard-library only.
  - Deferring the lookup out of `__init__` is neither cheap nor safe. `_git_executable` appears 37 times in `file_notes_git_service.py`, and `Tests/Security/test_git_lookup_planting.py::test_file_notes_repository_discovery_never_starts_git_from_the_launch_folder` reads `service._git_executable` straight after construction.
  - So the module gets a reviewed allowlist row that names its owner and commit.

**Negative controls.** Each was a temporary mutation, run through run.sh, then restored from HEAD:
- `app_ingest_queue` mints a `uuid.uuid4()` before the folder refusal: the folder node goes red ("Expected 'mock' to not have been called").
- `ingest_analysis` treats an undispatchable provider as its own dispatch name: the skip-reason node goes red (`api_name` resolved).
- The new allowlist row removed: the construct node goes red, naming `tldw_chatbook.Utils.path_programs`.

**Verification.** Tests/App was run together with Tests/Agents (see TASK-45915's notes):
- head, two passes: 6299 passed, 9 skipped, 0 failed in both passes
- base: 32 failed, exactly the listed nodes (29 Agents + 3 App), 6267 passed
- preflight: all derived-artifact checks pass
- `ruff check --select F` on both files: clean
- `Tests/lint/ruff_gate.py`: unchanged from base

**AC #3 (lanes).** The lane entries are handed to the coordinator; this task makes no workflow edits.
- `Tests/App/test_construct_runtime_imports.py` runs on no PR lane.
- Of `Tests/App/test_submit_library_ingest_job.py`, only `::TestSubmitLibraryIngestJob::test_retry_can_persist_transcript_with_or_without_prior_stt_attempt` runs, in the fast lane in `.github/workflows/derived-artifacts.yml`.

Needed: whole-file entries for both files (or at least the two repaired nodes), each with its `FAST_LANE_TARGETS` row in `Tests/CI/test_ci_queue_pressure_contract.py`.

**Files:**
- `Tests/App/test_submit_library_ingest_job.py`
- `Tests/App/test_construct_runtime_imports.py`
<!-- SECTION:NOTES:END -->
