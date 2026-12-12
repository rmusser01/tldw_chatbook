---
id: TASK-46190
title: Backup_Recovery suite is red on dev from test drift and two product defects
status: In Progress
assignee: []
created_date: '2026-12-12 09:07'
labels:
  - backup-recovery
  - dev-red
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
About 110 Tests/Backup_Recovery nodes fail on dev. Another session measured them on dev 3a9adfec6a: 119 failed and 15 errors in its 340 nodes at -n 4, 3 of them EPERM. The same ids on dev 87e7233194 gave 96 failed and 15 errors with no EPERM (2026-12-12). No PR lane runs most of these files, so their reds sit on dev unseen and hide any real Backup_Recovery regression.

Grouped by cause, the reds are a mix:
- test doubles that predate attributes the product now reads (a restore plan without `retained_configs`, a `run_worker` stub that returns nothing);
- tests that still call removed methods or count reads a newer feature also makes;
- product defects: the MCP restored-root review dialog renders its message as markup, and the change-review provider's database reads keep a worker handle open.

Each node needs its own cause. This task tracks the burn-down batch by batch.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Every Backup_Recovery node red on dev 87e7233194 is either green, or points to a filed task that names its product defect or owner decision
- [ ] #2 Each test-side change re-pins to a deliberate product change and cites the commit; no assertion is weakened
- [x] #3 Each product fix has a regression test that fails without it
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Status 2026-12-12 (branch arch/bl-br-reds, rebased onto dev 02768d14b8; the earlier private_sqlite_lock_preservation commit was dropped because dev's b71e21ba48 re-pinned the same line). Every node was measured at -n 4 on the rebased tree; EPERM / helper_unavailable bursts were re-run serially and are not counted.

**Product fixes (each with a red-then-green test):**
- MCP restored-root review dialog renders literally (06e812e2bf).
- Change-review reads retire the handle they open (9209fb16cf).
- MCPPermissionStore's raw display getters (get_global_default, get_server_entry, get_tool_entry) skipped recovery_activation.readable(), so an unbound fresh MCP root's foreign mcp_permissions.json reported "allow" while load() reported "ask". _load_for_raw_getter now applies the same gate (f2cff44958). Regression test: test_mcp_recovery_review::test_actual_unbound_fresh_root_never_selects_foreign_context, red before and green after.

**Test re-pins in this batch.** Each cites the product commit it follows. Each has a negative control, a product mutation that turns the re-pinned node red, except replacement_admission_recovery [unrelated] (see that bullet):
- credential_admission_recovery (7): e1af5779ef moved credentials into the profile namespace.
- mcp_recovery_review (3): fb57802acd serializes credential_reference, which the credential-exclude capture strips.
- mcp_recovery_review (2): 3a6f692a46's lazy Agents.mcp_tool_provider import admits startup again.
- admission_closed_gate (2) and replacement_admission_recovery [unrelated]: f177f84302's deleted-file-root rule. The removal now takes the root's folder, so the root stays strict. For [unrelated] the refusal is layered (_recovery_admission_aliases, then _recovery_staging_roots), so no single product mutation turns it green; the control is the pre-change file-only removal, which grants admission.
- character_scope_check_one_helper (2) and character_refresh_finite_batch (2): 95ca4bf47b's passive-check can_publish gate. The overtaken check yields, is not counted as checked, and the next check reloads.
- character_known_conversation_refresh [custom_db]: fd87db07f4's handle-less worker refusal.
- missing_config_publication (3): 060f99cdca names the config leaf by its logical id. This also restores the file's ten refusal cases to their own reasons.
- rag_profile_admission (3): 2a34af1f0b writes profiles through atomic_write_text.
- bootstrap (1): 6fdf5ecd8f's ancestry record flushes before the pending record.
- speech_delivery_maintenance [stop]: 9ec50c6143's Stop matches by playback lifecycle.
- skills_chatbooks_lifetimes (2): a harness parent was left at the process umask (the TASK-32560 lesson). It passed only under umask 077.

**Measurements:**
- created_owner_rollback [projects]: red at 87e7233194, now 5/5 green on the rebased tree.
- Under umask 077 (the backup-recovery-qualification workflow's umask) only the two skills nodes flip.

**Still red, with evidence.** The reserved id block TASK-46300..46319 was already used on origin refs, so no follow-up task was filed.
- directory_metadata_rollback (1): stays fenced (recover() is recovery_required), but with journal_evidence_invalid rather than directory_metadata_unproven. publication._directory_expected accepts move_observed directory states; the journal's _DirectoryIntent validator accepts only artifact_* records. All four pieces date from b5251e9a6e. Decide which rule is authoritative.
- restore_container_topology (1): stage_restore refuses rollback_dependency_selection_required ('root'). The plan preserves the existing parent and restores its note.txt. required_rollback_dependencies, the staging refusal and the test all date from b5251e9a6e. Decide: select 'root' in the test, or relax the rule.
- Roundtrips (5): workspace_shadow, note_import_receipts, selected_local_options, tts_retained_references, shared_chatbook_registry. preview_capture reports missing_required for research.local, an explicitly configured custom research_db_path the seed never creates. Research schema creation was deferred in 92f9dba52c, before these tests existed; the producing commit was not found.
- console_video_lifetime (2): settle_producers raises needs_user_save_discard. The unmounted ChatScreen(app) is the runtime view, and has_unsaved_editor_state raises "unknown mounted composer" (33ba296db7), so Console reports unknown-editor-state.
- merged_startup_worker_retirement [cancel-*] (2): after cancelling the awaiter, no live storage lease belongs to the worker thread (script line 120).
- projection_publication (2): admission_runtime's _check_execution_scopes returns False for the restored rag.projections path.
- Not re-probed in this batch; first errors as triaged earlier:
  - installed_validation_maintenance (4): publication_selector_mismatch / sqlite_validation_unavailable.
  - runtime_complete_capture (2): storage_scope_not_enrolled; nondeterministic.
  - settings_rag_definition_actions (4).
  - projection_enhanced_recovery (1): replacement_identity_unverified.
  - actor_pack_boot_physical_ownership (1): an error in close_project_index_service at shutdown.
- console_guidance_readiness (2): TASK-42241, left alone.
<!-- SECTION:NOTES:END -->
