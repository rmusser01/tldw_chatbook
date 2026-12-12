---
id: TASK-45926
title: Unlaned small-directory tests fail on dev for reasons other than the config redirect
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-11 19:10'
updated_date: '2026-12-11 21:16'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - testing
dependencies: []
priority: high
references:
  - Tests/Security/test_exposure_paths.py
  - Tests/Media_DB/test_media_cleanup_cutoff_shape.py
  - Tests/LLM_Management/test_snapshot_admission.py
  - Tests/Model_Artifacts/test_service.py
  - tldw_chatbook/Model_Artifacts/maintenance.py
  - Tests/Persona_Visual/test_persona_visual_assets.py
  - Tests/Persona_Visual/test_persona_visual_publication.py
  - Tests/Persona_Visual/test_native_artwork_roundtrip.py
  - Tests/Plugins/test_surviving_process_recovery.py
  - Tests/Plugins/test_declared_variables.py
  - Tests/Plugins/test_native_components.py
  - Tests/Wizards/test_first_run_focus_walk.py
  - backlog/docs/lessons-testing-evidence.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the 2026-12-11 sweep of unlaned test directories (sweep2 of dev 4d35801ee9). It listed 27 red ids across eight small directories: Persona_Visual, Plugins, LLM_Management, Model_Artifacts, Media_DB, Security, Watchlists and Wizards. The six Watchlists ids were later taken out of this task: another session owns them under TASK-45540/45545/45546, so this task covers 21 ids in seven directories. None of these files is on a pull-request lane, so nothing caught them going red. TASK-45911 owns the reds whose signature is the per-test config redirect (`RecoveryRequired(... raw_source_selection_changed ...)`), and PR #4092 fixed the WindowsPath teardown errors. This task covers the rest: each red is either a test that a later commit moved the contract under, or a product change that broke an invariant the test pins. Every red needs its cause commit, a fix on the wrong side, and evidence that the fixed test still fails when the thing it pins breaks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each listed node passes alone and in a run of its directory
- [x] #2 Each fix names the commit that moved the contract and which side (test or product) was wrong
- [ ] #3 Each fix group has a negative control: a temporary edit that turns the fixed test red, then a revert
- [x] #4 Reds with a different cause, and product bugs, are filed or fixed and never hidden
- [x] #5 Lane entries for the fixed files are proposed
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Re-measure the eight directories at -n 4 on this branch's base (dev 4d58c6e4b7) and group the reds by error signature.
2. Bisect each group with a hand-written loop over first-parent commits, run through run.sh in a separate detached worktree (no git bisect run), descending into a merged branch when the first bad commit is a merge.
3. Re-pin a test to the shipped product when a later commit moved the contract on purpose; fix the product minimally when it broke an invariant the test rightly pins. Security, privacy and path-safety tests are treated as product-wrong until the bisect shows the contract moved on purpose.
4. Run one negative control per fix group: a temporary product or test edit, a red run, a byte-for-byte restore.
5. Verify: each node alone with -p no:xdist, each directory at -n 4 twice, Tests/Architecture serially against base, preflight, ruff F and the ruff gate, and an overlap check against open PRs.
6. Record reds that need their own task, and propose lane entries.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Scope: the 21 non-Watchlists ids of sweep2's list (`_arch-sdd/sweep2-logs/small-dirs-reds.txt`), re-measured on base dev 4d58c6e4b7. 18 are green on this branch. 17 are re-pinned to a contract that a later commit moved on purpose: 15 here, and the roundtrip and inode-swap nodes by PR #4060, which reached dev (d8e6e3b175) before this branch's current base 82280a724f. The other 1 is fixed in the product. 3 are not fixed: 1 is TASK-45911's config-redirect signature, and 2 Plugins nodes are blocked by a product bug that needs its own task (D below).

The six Watchlists ids are **owned by TASK-45546 (other session)**: `test_watchlists_artifacts_pane.py` x3, `test_watchlists_pane_filter_in_place.py` x1, `test_watchlists_runs_pane.py` x2. This branch does not touch Tests/Watchlists.

Each cause was confirmed by running the nodes at the named commit and at its parent, in a detached base worktree: green at the parent and red at the commit, unless the row says otherwise. When the first bad first-parent commit was a merge, the loop was re-run inside the merged branch.

| Node(s) | Cause (commit) | Wrong side | Fix |
|---|---|---|---|
| `Security/test_exposure_paths.py::test_prompt_export_uses_mkstemp_not_gettempdir` | b8826f8635 (2026-11-02) moved `export_prompts_formatted`, two of the three exports, into `DB/prompt_export.py`. The source-text test read only `Prompts_DB.py`, which now holds one `mkstemp`. ab43a0303b: pass; b8826f8635: fail. | test | Reads both modules. The assertions are unchanged: no `tempfile.gettempdir()` in either, and at least three `tempfile.mkstemp(` in total. |
| `Security/test_exposure_paths.py::test_agent_worktrees_are_not_under_shared_temp` | bf1886c95c (2026-10-28) moved the root's preparation behind storage admission, into `Backup_Recovery/agent_worktree_storage.py::prepare_agent_worktrees_base`; `_worktrees_base` delegates to it. The product still roots the worktrees under `get_user_data_dir()` through `secure_private_directory`. d999e7f4a9: pass; bf1886c95c: fail. | test | Asserts that the wrapper delegates and has no `gettempdir`, then checks the helper's body: no `gettempdir`, rooted at `get_user_data_dir()`, `secure_private_directory`. |
| `LLM_Management/test_snapshot_admission.py::test_key_file_path_uses_shared_policy_before_reading[argument]`, `[environment]`; `Model_Artifacts/test_service.py::test_install_rejects_source_paths_blocked_by_central_validation` | 94b6cf0713 (2026-11-06, TASK-38227, "validate_path_simple admits legal file names with shell metacharacters") made `;` legal on purpose. The tests used a `;` name as the rejected one. c0a999302f: 3 passed; 94b6cf0713: 3 failed. | test | The rejected name is now an `a/b/../../` traversal spelling of a real file or directory, which the central policy still refuses. Each test still asserts that no credential is read and nothing is installed. |
| `Model_Artifacts/test_service.py::test_service_rejects_invalid_or_symlinked_managed_paths` (NUL root) | b5251e9a6e (2026-09-16, TASK-32628) wraps every service call in storage admission through `maintenance.model_call`/`_Lifetime`, and `_Lifetime` resolves the root before `ModelArtifactService.__init__` can map the failure. A NUL root therefore raised a raw `ValueError` instead of the documented `ArtifactPathError`. 657f70ffe7: pass; b5251e9a6e: fail. | **product** | `_Lifetime.__init__` maps `OSError`/`RuntimeError`/`ValueError` from `resolve()` to `ArtifactPathError`, the same refusal `ModelArtifactService.__init__` raises. `_Lifetime` is also built by `lease_lifetime` (via `leases.py`) and `staged_read`. Both pass a root that is already resolved (`validate_path_simple(...).resolve()` in `leases.py`, and `ModelArtifactService._root`), so for them the mapping changes nothing: a symlink-loop `RuntimeError` is still a `RuntimeError`, because `ArtifactPathError` derives from it. The hunk is byte-identical to open PR #3636's, so the two do not conflict. |
| `Model_Artifacts/test_service.py::test_inventory_is_deterministic_visible_strict_and_hash_free` | b5251e9a6e: admission names its native locks with `sha256` of a namespace string (`admission._key`), so the test's global `hashlib.sha256` rejection fired on admission, not on payload hashing. Same pair as the row above. | test | The patched `sha256` passes through only when the caller is `tldw_chatbook.Backup_Recovery.admission`; every other caller still raises. |
| `Persona_Visual/test_persona_visual_publication.py`, 6 nodes (`..._publish_without_mutating_originals[profile]`, `[import_staging]`, `test_edit_republishes_profile_owned_active_version_without_mutation`, `test_profile_owned_source_substitution_cannot_activate[directory]`, `[file]`, `[symlink]`); `Persona_Visual/test_native_artwork_roundtrip.py::test_native_import_save_edit_offline_export_reimport_preserves_terms` | b5251e9a6e: publication from profile-owned sources needs a repository bound to the selected profile (`bind_repository`, which runs when the DB path is config's `chachanotes_db_path`). It also needs either an edit of the active graph or an issued `PersonaVisualAuthoringWorkspace` / `PersonaVisualImportReview` (`persona_visual_participants.validate_publication_sources`, "Permit overlap only for this core graph or one actual issued generation"). The tests published loose tmp files through an unbound repository. 657f70ffe7: 73 passed; b5251e9a6e: 7 failed. | test | The new `bound_environment` fixture builds the repository on the `configured_db` fixture (`Tests/Backup_Recovery/test_compound_chat_source_lifetimes.py`). `[profile]` and the substitution nodes publish an issued authoring workspace. `[import_staging]` publishes a real `import_persona_visual_pack` review. `[profile]` also asserts that a stray, unissued profile file is refused with `publication_denied`. The roundtrip node was fixed on dev by #4060, which selects a config whose `chachanotes_db_path` is the test DB. This branch has no hunk for it. |
| `Persona_Visual/test_persona_visual_assets.py::test_load_detects_final_name_to_inode_swap` | 8359b42c75 (2026-11-05, TASK-33620.15.47, merged with #3443) resolves admission paths with a `dir_fd`, no-follow `os.stat` of the leaf, which the test's global `os.stat` patch counted and swapped. c1e9d12c2d: pass; 8359b42c75: fail. A probe showed the node had been **vacuous since b5251e9a6e**: its one counted stat was admission's token stat, not the asset read's final-name check. | test | Fixed on dev by #4060, so this branch has no hunk for it. In that fix, `os` is replaced only inside `Persona_Visual/assets.py`, and the node skips where descriptor walks are unsupported. It still requires exactly one swapped stat and a `PersonaVisualAssetError`, and the negative control below shows that it now reaches the final-name check. |
| `Wizards/test_first_run_focus_walk.py::test_quick_track_keyboard_walk_never_loses_focus` | b109a068e6 (2026-11-23) routes the voice sample through the app's output owner, `app.audio_output`, which the test's bare host `App` lacked. e8b6f2596c: pass; b109a068e6: fail. | test (harness) | The host borrows `ServiceWiringMixin.audio_output`, as the real app does. |
| `Media_DB/test_media_cleanup_cutoff_shape.py::test_boundary_date_row_is_a_deletion_candidate` | Red since the day it landed (52ee56ba54, 2026-09-19). Its own admission-gate skip hid it locally until b10a022257 (2026-09-22, task-32908, merged with #2809) bound admission in the test session. 338a127501: skipped; b10a022257: fail. The seed's raw `UPDATE` does not bump `version`, and the `media_validate_sync_update` trigger refuses that. | test | The raw soft-delete also sets `version = version + 1`. |
| `Plugins/test_surviving_process_recovery.py::test_actual_native_fields_stable_in_separate_processes` | 41b61996cc (2026-10-31) replaced the `DIR_FLAGS` constant with `_directory_flags()`, so the child process died on `ImportError`. 7273ddcc96: pass; 41b61996cc: fail. | test | The child calls `_directory_flags()`. |
| `Plugins/test_declared_variables.py::test_bridge_validates_captured_requirements_without_availability_rows`, `Plugins/test_native_components.py::test_actual_console_dependency_failure_blocks_owned_skill_only` | Merge e10ce63fe8 (2026-11-11, #3480). 7775edb567: 2 passed; e10ce63fe8: failed (run with `-x`). Most of that branch's commits fail these nodes for other reasons (ImportError, a `config.py` NameError, an unexpected provider error), so no in-branch pair exists. Two layers: (1) 064d5cb014 added `runtime._agent_bridge is bridge` to `_check_original_bindings`, so a send whose controller bridge is not the runtime's raises `OriginalSourceChanged`; (2) see D. | test for (1), product for (2) | (1): `runtime.set_agent_bridge(bridge)` before `update_agent_runtime`, which is what the Console screen's `_console_agent_bridge` setter does. **Still red** because of (2), D below. |
| `LLM_Management/test_snapshot_live.py::test_live_profile_setup_uses_real_isolated_bulk_save_api` | `RecoveryRequired('raw_source_selection_changed')` from `_register_raw_participant` under `_config_write_lock` (shown by a probe). | n/a | Out of scope: TASK-45911's signature. Unchanged. |

**Negative controls.** Each was a temporary edit, then a run of the fixed nodes alone, then a byte-for-byte restore (sha256 checked per file).

| Group | Edit | Result |
|---|---|---|
| Security prompt export | `prompt_export.py` CSV `mkstemp` gains `dir=tempfile.gettempdir()` | red |
| Security worktrees | `prepare_agent_worktrees_base` roots at `tempfile.gettempdir()` | red |
| Media_DB | `get_deletion_candidates` cutoff back to `%Y-%m-%d %H:%M:%S` | red |
| LLM key file | `_read_key_file` drops `validate_path_simple` | both params red |
| Model_Artifacts install | `install` drops `validate_path_simple` | red |
| Model_Artifacts NUL root | the `_Lifetime` fix reverted | red |
| Model_Artifacts inventory | `list_installed` hashes a payload | red |
| Persona_Visual inode swap | the final-name identity comparison removed from `_read_profile_file_secure` | red |
| Persona_Visual publication | `validate_publication_sources` admits any bound overlap | `[profile]` red (stray-file denial); `[import_staging]` green |
| Persona_Visual publication, no-mutation checks | `publish_persona_visual` appends one byte to every source asset just before it returns its result | `[profile]`, `[import_staging]` and `test_edit_republishes_profile_owned_active_version_without_mutation` red, each on its no-mutation assertion |
| Persona_Visual substitution | `_all_source_entries_current` returns True | `[directory]`, `[file]`, `[symlink]` red |
| Wizards | the step-change `target.focus()` removed | red |
| Plugins surviving process | `physical_identity` synthesizes `birth_nanoseconds` from the clock | red |

The Plugins bridge nodes have no control, because they are still red (TASK-45929). **AC #3 stays open for them.**

**D. Product bug, filed as TASK-45929: plugin hook preparation refuses every send that runs under an agent admission.**
- `console_preparation_reads.NativePluginHookPreparation.capture` builds `_Preparation`, which records `captured_sources(None)` on the issuing task. At that point the task holds the agent turn's admission, so the capture returns that admission's sources: the bridge's `db.agent_runs` file, `db.chachanotes.primary`, and the run-log `agents.history` root.
- `_Preparation.admit` then runs `check()` in `asyncio.to_thread`. The copied context's admission has a different `execution_identity()`, so `RecoveryAdmissionGuard.captured_sources` observes afresh with no service. That fresh set has no `db.chachanotes.primary`, and its `db.agent_runs` is the config selector.
- The sets differ, so `RuntimeError("Plugin hook activation source changed.")` is raised, and the send is refused with "Required hook initialization failed."
- A probe printed both sets: the worker's had 4 entries (`config`, `db.agent_runs` = config path, `db.workspaces`, `agents.history` = `tool_sandbox`); the captured set also held the bridge's `db.agent_runs` file, `db.chachanotes.primary` and the run-log root. Once (1) is fixed, both Plugins nodes hit this check.
- It was reproduced through the real `ConsoleChatController.submit_draft` and `ConsoleRuntime`, not in the running app. The plugin-hook module and its worker-thread check arrived in 7b27e34b7e on #3480's branch.
- It is the same class of bug as TASK-33620.1.18.1, which fixed `_EventSource.check()` (lessons-testing-evidence.md, "An identity-bound admission check refused every run hook in the real app..."); `_Preparation.check()` still has it.
- Admission source checks are custody invariants, so this is left for a task that owns the design: transfer the issuing execution into the worker, or capture in the worker.

**Load-dependent reds outside the list (not fixed, not hidden).** Each red below appeared in one `-n 4` run and was then run alone 3 times: at dev for the base-run and head run 1 reds, and at head for the head run 2 Plugins reds. None is in a file this branch changes, except the two `test_native_components.py` nodes, whose tests it leaves untouched.
- Base run:
  - Plugins `test_owned_hook_acceptance.py::test_installed_post_child_checkpoint[success-fleet]`: 3/3 pass.
  - Plugins `test_recovery.py::test_backup_passphrase_adopts_restored_plugins_and_rebinds_replaced_folders[malformed-checkpoint]`: 3/3 pass.
  - Wizards `test_first_run_setup_wizard.py::test_stale_voice_completion_cannot_overwrite_newer_testing_state`: 3/3 pass.
  - Plugins `test_native_components.py::test_actual_console_registers_selected_managed_agent` (ERROR, `plugin_owned_work_not_drained`): 2/3 pass at dev, 3/3 at head.
- Head run 1:
  - Plugins `test_mcp_initialization.py::test_result_currentness_worker_retains_same_ticket_until_actual_completion[cancel]`: 3/3 pass.
  - Wizards `test_voice_playback_reports_failure_when_no_os_player_is_found`: 3/3 pass.
  - Wizards `test_down_space_selects_provider_with_no_tab_presses`: 3/3 pass.
  - Wizards `test_mounted_model_owner_timeout_fences_late_result_and_keeps_manual_retry`: **failed 2 of 3 alone at dev**.
- Head run 2:
  - Model_Artifacts `test_operation_leases.py::test_mid_contention_cancellation_stops_retries_and_closes_handle` (laned): 3/3 pass at dev.
  - Plugins, 3/3 pass at head:
    - `test_acquisition_limits.py::test_actual_git_tree_cancel_retains_slot_until_terminal[True]`
    - `test_continuation.py::test_actual_console_fleet_producer_resumes_exact_pin_and_refuses_changed_scope[True]`
    - `test_data_cleanup.py::test_retained_root_filter_precedes_pagination_and_preserves_attached_refs`
    - `test_owned_hook_acceptance.py::test_owned_mcp_currentness_uses_actual_worker_and_effect_lanes[current]`
    - `test_native_components.py::test_native_hook_shared_and_workspace_roots_are_exact_and_distinct`
    - `test_recovery.py::test_fresh_process_recovers_registry_loss_with_runtime_gate[missing-marker_advanced]`
    - `test_native_components.py::test_actual_console_registers_selected_managed_agent`
    - `test_git_acquisition.py::test_git_links_specials_and_dynamic_configuration_cannot_escape`
- Two of these fail even alone under this load: the Wizards `mounted_model_owner_timeout` node and `test_actual_console_registers_selected_managed_agent`. Re-measure both at normal load before filing them as flakes.

**Verification (2026-12-11, base dev 4d58c6e4b7, machine under heavy load from another agent).**
- Each of the 18 fixed nodes passes alone with `-p no:xdist`; the Wizards node passed 3/3.
- After the rebase onto 82280a724f (which carries #4060), the 18 nodes run together with `-p no:xdist`: 18 passed (load average ~30).
- Directory runs at `-n 4` (failed / passed / skipped / errors):

| Directory | base | head, run 1 | head, run 2 |
|---|---|---|---|
| Security | 2 / 39 / 12 / 0 | 0 / 41 / 12 / 0 | 0 / 41 / 12 / 0 |
| Media_DB | 1 / 102 / 0 / 0 | 0 / 103 / 0 / 0 | 0 / 103 / 0 / 0 |
| LLM_Management | 3 / 832 / 2 / 0 | 1 / 834 / 2 / 0 | 1 / 834 / 2 / 0 |
| Model_Artifacts | 3 / 933 / 0 / 0 | 0 / 936 / 0 / 0 | 1 / 935 / 0 / 0 |
| Persona_Visual | 8 / 594 / 1 / 0 | 0 / 602 / 1 / 0 | 0 / 602 / 1 / 0 |
| Plugins | 5 / 1294 / 4 / 1 | 3 / 1296 / 4 / 0 | 8 / 1290 / 4 / 2 |
| Wizards | 2 / 1997 / 6 / 0 | 3 / 1996 / 6 / 0 | 0 / 1999 / 6 / 0 |

  - None of the 18 fixed nodes failed in any head run.
  - LLM_Management's one red in every run is TASK-45911's node.
  - Plugins' two bridge nodes (D) failed in every run; the other Plugins, Wizards and Model_Artifacts reds differ from run to run and are listed under "load-dependent reds" below.
  - The head runs took up to twice as long as the base runs (Wizards 1186 s against 601 s), because the machine was shared with another agent's long runs.

- Tests/Architecture, serially with `-p no:xdist --timeout=2400`: base 1609 passed / 5 skipped / 0 failed (3437 s); head (76ce677161) 1609 passed / 5 skipped / 0 failed (3131 s). Identical. Dev's known `_open_beneath` inventory red is already fixed in this base, which contains #4092 (a97a8d5a5b).
- `ruff check --select F` on the 12 touched Python files passes. `Tests/lint/ruff_gate.py` exits 0. `ruff format --check`: the files that were format-clean on base stay clean. The seven files that were already unformatted on base show the same remaining format diffs as on base.
- `scripts/preflight.sh` (run.sh, python3.12): passes ("preflight: all derived-artifact checks passed").
- Overlap with open PRs, re-checked at 21:13 UTC against 67 open PRs (`gh` files API, which also lists diffs too large for `gh pr diff`):
  - #4060 merged into dev at 20:09 UTC (d8e6e3b175). Its hunks in `test_native_artwork_roundtrip.py` and `test_persona_visual_assets.py` are the ones this branch carries, and both files now match origin/dev byte for byte.
  - #3636 (open) touches `Model_Artifacts/maintenance.py` with the identical `_Lifetime` hunk.
  - #3345 (open, DIRTY against dev) edits `Tests/Plugins/test_native_components.py`. Its nearest hunk is a few lines above this branch's `set_agent_bridge` line, in the same test.
  - 17 open PRs append to `backlog/docs/lessons-testing-evidence.md`, as this branch does.
  - `git merge-tree` of this branch with origin/dev 82280a724f is clean.

**Dev smoke on this PR (2026-12-12).** The required check failed. The smoke samples importers of changed test files, and `Tests/UI/test_llamacpp_snapshot_manager.py` imports `Tests/LLM_Management/test_snapshot_admission.py`. That file had 18 setup errors with `raw_source_selection_changed`, both in CI and locally on dev 647f3e6484, because every test mounts the real app through `Tests.UI.app_factory`, whose `load_settings` goes through config-participant admission. Like the other mounted harnesses, the file now has `pytestmark = pytest.mark.bootstrap_profile`. Before: 1 passed and 18 errors, twice, on this branch. After: no redirect errors in four runs (two at -n 4, two serial). Under load (21-33), 1-6 different nodes still failed per run, and every one passed in another run. Filed as TASK-45972.

**Second dev smoke (run 48912282115).** The smoke also ran `Tests/Plugins/test_surviving_process_recovery.py`, which this task edits. Its three `test_unavailable_or_malformed_native_boot_value_refuses` cases failed on Linux with `root_platform_unqualified`: `boot_identity()` refuses off 64-bit Darwin before it reaches the probe the test replaces. The test now carries the `managed_runtime` skip (`Tests/Plugins/platform_support.py`), the same gate that skipped the file's other 22 cases in that run. On macOS all 25 pass.

**AC #1** and **AC #3** are open for the two Plugins bridge nodes (TASK-45929); AC #1 is also open for TASK-45911's node. **AC #4** holds: D is filed as TASK-45929, the product fix (`_Lifetime`) is in this branch, and the load-dependent reds above are reported. Review also found that `test_profile_owned_publication_rejects_symlink_escape`, in the same file, has probably passed without reaching its symlink check since b5251e9a6e. It is outside this task's list and filed as TASK-45971. **AC #5 (lanes).** This task edits no workflow file. Proposed lane entries:
- `Tests/Security/test_exposure_paths.py` and `Tests/Media_DB/test_media_cleanup_cutoff_shape.py`, in a fast lane;
- `Tests/LLM_Management/test_snapshot_admission.py` and the 3 fixed `Tests/Model_Artifacts/test_service.py` nodes, next to the task-2062 gguf lanes, which already run other `test_service.py` nodes;
- `Tests/Persona_Visual/` (bootstrap profile);
- `Tests/Plugins/test_surviving_process_recovery.py` in `plugin-qualification.yml`'s file list, and the two bridge nodes once TASK-45929 is fixed;
- `Tests/Wizards/test_first_run_focus_walk.py` in the UI PR-gate census.
<!-- SECTION:NOTES:END -->
