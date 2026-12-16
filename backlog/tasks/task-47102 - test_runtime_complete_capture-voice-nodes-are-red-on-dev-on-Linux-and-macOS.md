---
id: TASK-47102
title: test_runtime_complete_capture voice nodes are red on dev on Linux and macOS
status: Done
assignee:
  - '@claude'
created_date: '2026-12-13 23:15'
updated_date: '2026-12-13 23:37'
labels:
  - dev-red
  - backup-recovery
  - testing
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two nodes of `Tests/Backup_Recovery/test_runtime_complete_capture.py` fail on dev:
- `test_known_constructor_selected_voice_root_requires_declaration`
- `test_actual_app_captures_voice_and_reference_bytes_before_packaging`

Both fail at an assertion inside their child script ("line 64, in main"):
- in GitHub CI (PR #4200's dev smoke, job 151278432665);
- in a CI-like Linux container with dev's product code;
- locally on macOS.

No PR lane runs the file, so the red is only seen when a PR's smoke selection samples it, as happened to #4200 (it changes `Tools/workspace_file_roots.py`). Those PRs then fail the required check for a cause they did not introduce. The file landed in b5251e9a6e (2026-09-16), the same commit as `Tests/DB/test_sqlite_source_pin_lifetime.py`, which TASK-45924 found red since landing.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The cause of each failure is named with evidence: the product changed on purpose (test drift) or a product defect
- [x] #2 Drift is re-pinned to the shipped behaviour with a negative control, or the defect is fixed with a test that fails before the change; no assertion is weakened
- [x] #3 Both nodes pass on macOS and in a CI-like Linux run, and lane entries for the file are proposed
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce both nodes on dev (macOS via run.sh, Linux container) and at the landing commit b5251e9a6e; print each child's failing line.
2. Node 1 fails before its own assertions, inside the shared `_SETUP` of `Tests/TTS/test_loose_voice_finite_operations.py` (its 21 tests fail the same way): trace the refusal and decide fixture error vs product defect. Repair `_SETUP` (one place, every importer) if the fixture models a state a bound profile cannot be in; run every importer of `_SETUP`/`_child`.
3. Node 2 fails at `assert not preview.complete`: check, independently of the inventory, whether every file the fixture wrote is covered by the preview. If the completeness claim is true, re-pin to the shipped behaviour (complete preview, complete manifest) without dropping any other assertion; rerun the whole child, since the next assertion may be the next failure.
4. Negative controls: a product mutation that silently omits a constructed voice root must turn node 1 red at its omission assertion; an undeclared live voice root must turn node 2 red at the re-pinned completeness assertion.
5. Run both nodes in the Linux container and on macOS, the file and its Backup_Recovery neighbours at -n 4, ruff F, ruff_gate, preflight; propose lane lines.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Both nodes were red from the commit that added them (b5251e9a6e, a 1,317-file squash). The CI-like Linux container fails them at that commit at the same child lines as on dev. Neither cause is a capture defect: once each fixture is valid, every capture assertion passes. Both are test errors that never matched the product they landed with. No product code changed.

**Node 1 (`test_known_constructor_selected_voice_root_requires_declaration`).** The filed "line 64, in main" belongs to node 2 only. Node 1 fails at child line 25 (`from ...chatterbox_voice_manager import ...`), before any of its own assertions, with `RecoveryRequired: storage_scope_not_enrolled`. The cause is the shared `_SETUP` in `Tests/TTS/test_loose_voice_finite_operations.py`:
- It binds a profile whose roots include the default base data dir, but not its `default_user` directory.
- The first `config` import resolves the user data dir. `config_participants.verified_user_data_directory` defers a missing user dir to the full `config_data` operation, by design ("Creation still belongs to the fully admitted config_data operation").
- For the default data root, that operation first takes the ADR-127 lock at `$HOME/.tldw_cli-data-root.lock` (route `config_data_lock`, admitted since b5251e9a6e). That path is outside every enrolled root, so admission refuses.

These 21 tests cover voice operations, not bootstrap, and none asserts anything about a missing user dir, so the fixture now starts with one. The state itself is reachable in the product. A bound profile loses its user dir when its `[general] users_name` (or `[paths] data_dir`) changes through an app-owned config write (Settings ▸ Advanced uses `replace_cli_config_snapshot`): the write commits, and every later start refuses with `config_directory_selection_changed`. That is a different refusal from this fixture's, and it is filed as TASK-47104. (An earlier version of this note called the state unreachable; the review showed it is not.)

Evidence:
- All 21 tests of `test_loose_voice_finite_operations.py` fail the same way, on dev and at b5251e9a6e.
- An instrumented child with `default_user` pre-created passes node 1 end to end.
- The `test_bound_config_companions.py` nodes that pin bound data-dir behaviour stay green.

Fix: `_SETUP` creates `data/'default_user'` (mode 0o700), with a comment saying why. That one line repairs every importer of `_SETUP`. Node 1's assertions are unchanged.

**Node 2 (`test_actual_app_captures_voice_and_reference_bytes_before_packaging`).** It fails at `assert not preview.complete`. The fixture populates a fresh profile through the real owners and expected "genuine missing/unavailable sources". The shipped inventory instead reports every absent optional store as `unused`, which is non-blocking (`inventory.BLOCKING`; status vocabulary from the 2026-09-07 inventory plan). So the preview is complete with no issues, and the capture manifest says `coherent`; its vocabulary is `partial`/`coherent` (`capture.py`, unchanged since b5251e9a6e).

I checked the completeness claim without trusting the inventory: I walked every file under the child's root after the preview. Only three files had no item:
- the harness's `restart-output.log`;
- the empty ADR-127 lock;
- the fixture's own input `home/reference.wav`, which is outside any app root (the app keeps its own copies).

Both voice roots (the declared `outside-profile-voices` and the shared `higgs_voices`), their catalogs and their reference audio are `included`.

Re-pin:
- `assert preview.complete and not preview.issues`, with a message that names any blocking item. This replaces `not preview.complete` plus "issues within the blocking set", and is strictly stronger.
- `manifest['consistency']=='coherent'` replaces `'partial'`.

Every other assertion is unchanged, and the whole child now runs to `retired and reopened`.

**Negative controls.** Product mutations were applied to the archived copy inside the container, never to the worktree.
- `observed_sources` returns `()` (a product that forgets every constructed voice root): node 1 goes red at its own assertion, "known selected persistent root was silently omitted".
- `TTS/recovery.py` ignores the declared `CHATTERBOX_VOICE_DIR`, in both places it is read: the re-pinned node 2 goes red at the preview assertion, naming `('tts.voices', 'unsupported', '.../outside-profile-voices')`. The original node 2 lets the same regression past lines 64-65 and the consistency check, and catches it only by accident, with a `KeyError` at child line 92.
- An earlier mutation that dropped only one of the two readers left node 2 green. It is not counted.

**Runs.**
- Linux container (`tldw-chatbook-dec10-ci:local`, ext4 volume, uid 1001, no network): the file passes 5/5 serially. With the recovered-suites step's own flags (`--storage-lease-guard --timeout=180`, serial, after `test_home_citation_retirement.py`), 29 passed in 62.6 s; this file's share is about 20 s, mostly node 2 at 11.6 s.
- Review: one Important (this note had claimed a bound profile always has its user dir; corrected above, product defect filed as TASK-47104) and 4 nits (the `_SETUP` comment wording, `preview.issues` added to node 2's failure message, a stale comment in node 2, the lane budget note), all fixed. The reviewer re-ran both controls and the base reds in the container.
- Linux, the same neighbour set at -n 4: 113 passed, 2 failed (the two out-of-scope sibling nodes below). Then the two nodes three more times serially: 2/2 passed each time.
- macOS via run.sh, the file plus neighbours at -n 4 (`test_loose_voice_finite_operations.py`, `test_home_citation_retirement.py`, `test_activation_agents.py`, `test_bound_config_companions.py`): 114 passed, 1 failed. The failure is the out-of-scope `[retention]` node below.
- macOS, the two nodes alone: 2 passed. The children import the worktree: tracebacks show `.worktrees/p4-bl-rtcapture/tldw_chatbook`, and `_child`/`_run_child` use `python -c` with run.sh's PYTHONPATH, not `-I`.

**Out of scope, exposed by the `_SETUP` repair.** 19 of the 21 sibling tests now pass in Linux. The other 2 reach their own assertions and fail; they are left for a follow-up:
- `test_installed_backend_exact_root_roundtrip[higgs]` needs PyTorch, which the CI image lacks. It passes on macOS.
- `test_deletion_traversal_close_uncertainty_blocks_drain[retention]` calls `_backup_before_save` outside a voice operation. The product refuses with `tts_voice_operation_missing`, which is logged and swallowed, so the injected close never happens.

**Proposed lane lines.** Not applied; no workflow edits. This file is not on conftest's bootstrap list, so it belongs in the sandboxed group:
- `.github/workflows/derived-artifacts.yml`, job `recovered-suites`, step "Run the recovered suites", after `Tests/Backup_Recovery/test_home_citation_retirement.py \`:
  `            Tests/Backup_Recovery/test_runtime_complete_capture.py \`
- `Tests/CI/test_ci_queue_pressure_contract.py`, in `RECOVERED_SUITES_TARGETS`, after `"Tests/Backup_Recovery/test_home_citation_retirement.py",`:
  `    "Tests/Backup_Recovery/test_runtime_complete_capture.py",`
- Review round 2 (Important): node 2's in-child capture watchdog was a fixed 20 s, and under load the capture alone took 15-18 s, so a busy CI run would cancel its own capture. It is now 150 s: a hang guard only, under the runner's TASK-41117 idle (45 s) and wall (180 s) guards.
- Budget: under the recovered-suites flags the file took 20 s (author) and 25 s (reviewer) serially, about 1.1 min at CI's 2.6x factor. The step stands at about 34.5 of its 40-minute cap.

Files changed:
- `Tests/TTS/test_loose_voice_finite_operations.py`
- `Tests/Backup_Recovery/test_runtime_complete_capture.py`
- `backlog/docs/lessons-testing-evidence.md` (new entry)
<!-- SECTION:NOTES:END -->
