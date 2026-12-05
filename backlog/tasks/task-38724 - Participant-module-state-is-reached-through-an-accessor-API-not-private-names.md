---
id: TASK-38724
title: "Participant module state is reached through an accessor API, not private names"
status: Done
assignee:
- '@claude'
created_date: 2026-11-04 02:52
updated_date: 2026-12-04 20:34
labels:
- follow-up
- architecture-review-2026-10-25
- backup-recovery
priority: low
references:
- Tests/Architecture/test_participants_public_names.py
- tldw_chatbook/Backup_Recovery/raw_participants.py
dependencies:
- TASK-36948.2
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-36948.2 gave every participants helper read from outside Backup_Recovery a public name. It left module state private and listed it in the guard's STATE_ALLOWLIST: raw_participants `_states`, `_local`, `_unlink` and `_CONSOLE_PERMISSION_LOAD_GUARDS`, mcp_source `_BINDINGS`, persona_visual `_repositories`, and the rag_definition singleton's `participant._condition`. Production code outside Backup_Recovery still reads these by private name. Tests also read `participants._repository_types` and `_installed_repositories`, which the guard does not scan.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Production code outside Backup_Recovery reads participant module state only through public accessors, and STATE_ALLOWLIST is empty and removed
- [x] #2 Tests that read private participant state use the same accessors, or the task notes say why a test must reach in
- [x] #3 The participants guard and the Backup_Recovery suites show no new failures against dev
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Base: the TASK-38723 branch head (stacked). Re-measured there: with an empty STATE_ALLOWLIST the guard finds 38 production reads in 12 files, as the triage said.

1. Open-PR scan first (coordinator ruling): grep the added lines of every open PR for the seven state names, `_installed_repositories` and `_repository_types`. Keep every private name as the accessor's backing store, so an open PR that adds a read still runs. Rename only `raw_participants._unlink` (a function, not state) to `unlink`, and only if no open PR adds a reader of it.
2. Accessors, the smallest each set of production readers needs, typed and with a docstring, on the owning module, placed away from open PRs' hunks:
   - `raw_participants`: `operation_state(operation)` (`_states[operation]`, the record itself, KeyError when retired), `current_operation()` and `set_current_operation(operation)` (`_local.operation`), `unlink` (renamed `_unlink`), `console_permission_load_guards()`;
   - `mcp_source_participants.installed_binding(source)` (`_BINDINGS.get(source)`);
   - `persona_visual_participants.repository_bound(repository)`;
   - `rag_definition_participant.definition_condition()` (the singleton's `_condition`).
3. Move the 12 production readers; readers that hold `storage._lock` keep holding it. Update the owner-inventory row that names `_unlink`.
4. Guard: delete STATE_ALLOWLIST and `test_allowlist_entries_are_still_needed`; show it red with one planted production read, then green.
5. Tests: move every read whose form an accessor serves (`raw._states[op]`, `raw._local.operation` reads and writes, `getattr(raw._local, "operation", None)`, `_BINDINGS.get`, the `_unlink` patch), including subprocess script strings. Leave whole-table checks, fault injection and modules with no production reader, and give the reasons in the notes. Skip a line when moving it would conflict with an open PR (checked with `git merge-tree`).
6. No regression: A/B of failing ids, head against base (detached `p4-base-fu` worktree), over the Backup_Recovery suites, every changed test file and every test file that imports a changed module. Then Tests/Architecture serially, preflight, ruff gate, `ruff --select F`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Production code outside Backup_Recovery now reads participant module state only through public functions on the owning module, and the guard's STATE_ALLOWLIST is gone. At this base (the TASK-38723 head), the guard with an empty allowlist found 38 production reads in 12 files, the triage's count.

**Accessors** (typed, with a docstring; each returns the object its readers used to reach, never a copy):
- `raw_participants`:
  - `operation_state(operation)` returns `_states[operation]` and raises KeyError once the operation retired, as the subscript did. Readers that mark the record `uncertain` or add a descriptor mutate the record itself, as before.
  - `current_operation()` and `set_current_operation(operation)` read and write `_local.operation`. `private_sqlite` suspends and restores discovery with them.
  - `console_permission_load_guards()` returns the `scope`/`check` witness tuple. `permission_store` still looks it up with `getattr(raw, ..., None)`, so a module without it still answers False.
  - `_unlink` becomes `unlink`. It is a function, not state; nothing inside Backup_Recovery called it.
- `mcp_source_participants.installed_binding(source)` returns `_BINDINGS.get(source)`. The public `binding()` re-proves freshness and returns another shape, so it could not be reused. `unbound_console_sources` turns `store not in _BINDINGS` into `installed_binding(store) is None`; that `and` only runs once `type(store) is LocalMCPStore`, so the store is weak-referenceable and the two agree.
- `persona_visual_participants.repository_bound(repository)`.
- `rag_definition_participant.definition_condition()` returns the singleton's `_condition`; `config_profiles` holds it with `with` exactly as before.

Readers that held `storage._lock` around the private read (`console_spend_projection`, `permission_store._load_in_owned_scope`) still hold it around the accessor. The private names stay as the accessors' backing state.

**Open PRs** (coordinator ruling; all 145 open PRs, added lines from each PR's merge base with dev to its head, plus `git merge-tree` of every PR head onto base and onto head):
- No open PR adds a reader of `raw_participants._unlink`, the only name renamed.
- #3534 and #3345 add test reads of `raw._states` and `raw._local`, and #3534 adds `source in mcp_sources._BINDINGS` inside raw_participants. Those names are kept, so the PRs still run.
- #3534 also adds a production read, `getattr(raw._local, "operation", None)`, in `MCP/console_snapshot.py`, `_CapturedSources.read_permission_payload`, inner `read()`, at the `_load_in_owned_scope(...)` call (line 662 here, 641 in #3534). It is the line this task moves, so the merge conflicts there; its resolution is `raw.current_operation()` with #3534's extra keyword. Left as `_local`, the guard would fail on #3534 after the rebase.
- New conflicts against base: only those two. #3534 conflicts on `MCP/console_snapshot.py` (the line above). #3345 conflicts on `backlog/docs/backup-recovery-owner-inventory.md`, where it inserts RETIRED rows directly after the `_unlink` row this task renames to `unlink`. The census keys rows by function name, so the rename needs that row.
- One test line that would also conflict was left: `Tests/UI/test_console_full_config_preparation.py` reads `raw._states[frame.f_locals["active"]]` in a profiler hook #3345 rewrites. It moves with the follow-up recipe below.

**Follow-up recipe: test reads that open PRs add.** The guard scans production code only, so new private test reads land without a signal. Two open PRs add reads of a form these accessors serve:
- #3534: about 49 lines in 6 files, all `getattr(raw._local, "operation", None)` or `raw._states[op]`:
  - `Tests/Backup_Recovery/test_config_nested_join.py` (11), `test_mcp_nested_join.py` (14), `test_permission_member_admission.py` (13), `test_mcp_source_lifetimes.py` (1);
  - `Tests/Utils/test_sensitive_config_read_scope.py` (9);
  - `Tests/Chat/test_console_preview_permission_forwarding.py` (1).
- #3345: a second `raw._states[frame.f_locals["active"]]` read (`active_states.append(...)`) beside the held line in `Tests/UI/test_console_full_config_preparation.py`. Both move together.

After each PR lands:
1. Find its reads with `grep -rnE 'raw(_participants)?\._(states\[|local\b)|_BINDINGS\.get' Tests`.
2. Rewrite them as this task's codemod did: `raw._local.operation` and the `getattr` form become `raw.current_operation()`; a whole-line write becomes `raw.set_current_operation(value)`; `raw._states[op]` becomes `raw.operation_state(op)`, unless it is an assignment or `del` target.
3. Leave `.get`, membership, enumeration and fault-injection writes, for the reasons under **Tests** below.

**Tests** (criterion #2):
- An AST-checked text codemod moved every read whose form an accessor serves, subprocess script strings included: `raw._states[op]` (not as an assignment or `del` target), `raw._local.operation` reads and whole-line writes, `getattr(raw._local, "operation", None)` and `_BINDINGS.get(x)`. Plus one `_BINDINGS` membership assertion by hand, and the `_unlink` patch in `test_settings_file_participant_lifetimes.py`, which now patches `raw.unlink`. 123 lines in 34 files (`git diff --numstat`: +123/-123); every rewritten file parses.
- Tests still reach in where no accessor serves the read. No production reader outside Backup_Recovery needs these views, and a public table-wide view would hand the coordinator's internal tables to every caller only for tests:
  - **Whole-table checks** (144 reads in 48 files): `op in/not in raw._states` (retirement), `raw._states.values()/items()`, `len`/`set`/`not raw._states` (leak checks).
  - **Tolerant lookups** (23 reads in 14 files): `raw._states.get(op)` in probes that may run after the operation retired, where `operation_state` raises KeyError by contract.
  - **Fault injection that writes the state** (10 reads in 4 files): `raw_participants._states[token] = record` and `.pop` (`Tests/Chat/test_console_tool_surface_preparation.py`), `monkeypatch.setattr(raw._local, "operation", object())` (`test_gate_reads_look_now.py`, `test_config_participant_lifetimes.py`), and the binding swap in `Tests/Chat/test_console_async_mcp_snapshot.py`, which also reads `_BINDINGS[case.source]` to restore it.
  - **`participants._installed_repositories`** (9 reads in 5 files): leak diagnostics that list every installed repository participant, in subprocess scripts and `Tests/Backup_Recovery/thread_diagnostics.py`. Production reads it only inside participants.py. `participants._repository_types` has no test reader (the task text was stale).
  - **`persona_visual_participants` and `visual_identity_participants` `_local`/`_states`** (10 reads in 2 lifetime test files): white-box tests of those modules' own records. No production code outside Backup_Recovery reads them, so they have no accessor.
  - **`raw_participants._source_participants` and `_participants`** (14 reads in 6 files: `Tests/UI/test_console_checked_display_scope.py`, and in Tests/Backup_Recovery `test_raw_participant_lifetimes.py`, `test_raw_parent_preparation.py`, `test_raw_native_retirement.py`, `test_raw_source_coordinator_io.py`, `test_settings_file_participant_lifetimes.py`), and **`dictionary_file_participants._errors`** (1 read, `test_compound_chat_source_lifetimes.py`): lookups, deletions and swaps in the coordinator's participant tables, mostly to inject faults, and one membership check on the error table. No production code outside Backup_Recovery reads these tables, so they have no accessor.
  - The read held for #3345 above.

**Evidence** (macOS, through run.sh):
- Guard red/green: with one production read planted (`tamagotchi_storage.py:238` back to `raw._local.operation`), `test_no_private_participant_use_outside_backup_recovery` failed with `Left contains one more item: 'Widgets/Tamagotchi/tamagotchi_storage.py:238 raw_participants._local (attribute)'`. Restored, the file passed 33/33. `test_guard_detects_injected_private_uses` now also expects the injected `raw._states` (line 7), which the allowlist used to hide.
- Environment: CoreAudio on the test Mac was wedged on 2026-12-04, and `import sounddevice` (PortAudio `Pa_Initialize`) blocked every new process for about 25 minutes. Every run below therefore used a `sitecustomize` that makes `sounddevice` unimportable, on both sides. The app already treats that ImportError as "backend unavailable", as on CI's Linux runners.
- A/B (criterion #3): against the stacked base this branch builds on (the TASK-38723 head), not dev. The set is 743 test files: the Backup_Recovery suites, every changed test file and the test files an import scan listed as importing a changed `tldw_chatbook` module. That list was incomplete and missed three covering files: `Tests/Performance/test_compact_model_original_checked_read.py` and `test_compact_setup_ownership.py` (they import the changed helper `Tests/Performance/_compact_original_config_gate.py`, directly or through `_compact_setup_ownership_controls.py`) and `Tests/Plugins/test_owned_hook_acceptance.py` (it imports `MCP.console_snapshot` inside a function). Run at head they pass: 86 passed (review r1, and again in fix round 1).
  - Head over all 743 files (`-n 4`): 1124 failed, 186 errors, 19928 passed.
  - Those 1310 failing ids re-run at base: 1225 fail there too. Most share the local `RecoveryRequired: raw_source_selection_changed` trap that fails the same tests at both commits.
  - The other 85 re-run alone on each side: 78 pass at head. Four fail at both commits: three `test_core_participant_lifetimes` drain checks and one `test_console_live_work_handoffs` check. Three failed at head only, and one at base only.
  - Those four passed 3 of 3 serial rounds alone at both commits. They are load-timing flakes: the three raw ones fail at `pause.drain(time.monotonic() + 1)`, the fourth is a private-profile child timeout.
  - No head-only failure.
- Tests/Architecture (serial, head): 6 failed, 1592 passed. The six are the same at base:
  - five size-ratchet rows (`agent_service`, `AgentRuns_DB`, `ChaChaNotes_DB`, `notes_sync_runtime`, `Personal_Context/repository`; none touched here);
  - `test_backup_owner_inventory`, whose assertion lines are byte-identical at base and head (16 added, 12 gone, none in a participant module). So the renamed `unlink` row leaves the census exactly as at base.
- Preflight (Python 3.12) passed; ruff gate `RATCHET OK`; `ruff check tldw_chatbook --select F` clean.
- Fix round 1 (review r1), after the five Minor fixes (typed accessor parameters, a named type for the permission-load guards, Google-style docstrings, guard-file spacing, these notes):
  - the guard went red with one planted read (`Left contains one more item: 'Widgets/Tamagotchi/tamagotchi_storage.py:238 raw_participants._local (attribute)'`), then 33 passed;
  - ruff F was clean, and the ruff gate gave `RATCHET OK` with output identical to before;
  - ten covering files for the changed modules gave 51 failed and 271 passed:
    - 50 of the failures are in the base failure list;
    - the 51st is `test_settings_file_participant_lifetimes.py::test_runtime_pause_during_initial_pin_refuses_without_mutation`, a 1-second `pause.drain` check. It passed 3 of 3 runs alone, and its file passed alone apart from its two base failures;
  - the three files the A/B set missed gave 86 passed.

**Files:** `Backup_Recovery/{raw_participants,mcp_source_participants,persona_visual_participants,rag_definition_participant}.py`; readers `Character_Chat/local_character_persona_service.py`, `Chat/console_configuration_preparation.py`, `Chat/prompt_history.py`, `DB/private_sqlite.py`, `MCP/console_snapshot.py`, `MCP/permission_store.py`, `Persona_Visual/repository.py`, `RAG_Search/config_profiles.py`, `UI/Console_Modules/console_spend_projection.py`, `Utils/private_paths.py`, `Widgets/Tamagotchi/tamagotchi_storage.py`, `Widgets/settings_theme_editor.py`; `Tests/Architecture/test_participants_public_names.py`; `backlog/docs/backup-recovery-owner-inventory.md` (the `unlink` row); 34 test files.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
