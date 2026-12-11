---
id: TASK-45831
title: Console early MCP maximum admits custom factory identities as bounded
status: Done
assignee:
  - '@claude'
created_date: '2026-12-10 23:37'
updated_date: '2026-12-11 09:30'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - security
dependencies: []
priority: medium
references:
  - backlog/decisions/285-native-phased-agent-workflows.md
  - Tests/Chat/test_console_ssh_custody.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ADR-285 says unknown factory, spec, handler and service identities require OPAQUE, and that a caller-set effect field never proves boundedness. TASK-41060 built a closed stock-MCP test setup for the ssh custody tests (bound stock MCP stores with the built-in tools denied). Under that setup, three params that expect OPAQUE are admitted bounded instead:
- a replaced `_default_specs` factory runs once under the bounded tree;
- a custom `VirtualCliProvider` is built under the bounded tree, and its read returns the file body;
- the skills param is also admitted bounded, but for skills that is what the TASK-40715 owner decision requires (skill availability is bounded and widens on use), so that expectation is stale.

The early maximum reads `local.native_worktree_effects()` and does not check those factory identities. On the old test setup every turn stays OPAQUE, so these three params pass without testing anything.

Found by TASK-41060's round 2 (arch/bl-old-dev-reds).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A turn whose local tool source carries a replaced or unknown factory, spec, handler or service identity is admitted OPAQUE, as ADR-285 requires, and the custom factory does not run under a bounded claim
- [x] #2 The two custom-factory params and the skills param run on the closed stock-MCP setup; each fails before the fix if the identity check is removed
- [x] #3 The skills param expects the bounded admission TASK-40715 decided, citing it
- [x] #4 Stock local sources with no replaced identity keep their bounded admission (TASK-41060's bounded nodes stay green)
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Move all three local-source params of `test_stock_local_declarations_keep_private_effects_bounded` and both params of `test_original_local_virtual_source_and_roots_are_in_initial_maximum` onto the closed stock-MCP setup (`use_bound_stock_mcp`), with the skills param expecting bounded (TASK-40715). Show the two custom-factory params red before the fix.
2. Find what dropped the check: `git log -S` on the native local identity tables.
3. Restore an identity check in the early maximum (`console_ordinary_tree._capture_maximum`) for the local composition's factory, spec, handler and service sources and for the virtual CLI sources, using definition-time bindings only (ADR-356 rule 4: no code identity), and record them so `check_local_sources` refuses a later change.
4. Negative controls: remove each check (custom params go red); make the check over-broad (stock and skills params go red); restore the old skills expectation (red).
5. Run every test file that drives the early maximum or the local/virtual composers.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Restored the early maximum's local and virtual source identity check that TASK-39147 (06f8b0bf94, 2026-11-07) deleted with `_capture_native_local_sources`. Since then the early maximum read `local.native_worktree_effects()` and trusted any factory. The old ssh rig hid it: its custom MCP source kept every turn OPAQUE.

**Product.**
- New `Agents/ordinary_tree.capture_ordinary_local_sources(tree)`, called from `console_ordinary_tree._capture_maximum`'s local block: a source that is not the definition-time original makes the turn OPAQUE before any factory runs. It compares each source, with `getattr_static`, against its definition-time anchor:
  - `LocalToolProvider` (`_ORDINARY_NATIVE_PROVIDER`);
  - the spec factories `_default_specs`, `_filesystem_specs` and `_character_specs`;
  - the effect table, through the new `_ORDINARY_NATIVE_EFFECTS` alias of `_NATIVE_WORKTREE_EFFECTS`;
  - `WorkspaceToolExecutor`;
  - every `LocalToolProvider` and executor class method;
  - the web handlers, when `web_tool_impls` is loaded (it is not imported for this).

  It also checks the two app services the composition hands to reachable specs as they are: `watchlists_command_service` and `local_character_persona_service`, by exact type. Each counts only when a reachable `watchlists_*` or `character_*` tool reads it.
- Every value read is appended to `tree.local_source_values`, so `check_local_sources` refuses a change made after capture.
- `_capture_other_providers` records `virtual_source_records()` and turns OPAQUE when it is not native.
- `_compose_virtual_cli_provider` calls `check_local_sources()` before its factory, as `_compose_local_provider` already did. Without it, a factory swapped after admission ran under the bounded claim.
- No code identity is read (ADR-356 rule 4); only `getattr_static` and `__name__`.
- The helper lives on the Agents side because `test_agents_chat_boundary` forbids Chat reading Agents' underscore anchors. A first draft in Chat failed it with 7 reads. `local_tool_provider.py` only gains the alias on an existing line: still 5,558 lines, and its ratchet row is unchanged.

**Tests.**
- `test_stock_local_declarations_keep_private_effects_bounded` and `test_original_local_virtual_source_and_roots_are_in_initial_maximum` run every param on `use_bound_stock_mcp`:
  - the skills param expects bounded (TASK-40715);
  - the custom-factory params expect OPAQUE;
  - the param ids are now `stock|skills|custom-factory`.
- New `test_virtual_factory_replaced_after_capture_never_runs`: the swap happens after admission, and the custom factory never runs.
- New `Tests/Chat/test_console_ordinary_tree.py::test_local_source_identities_decide_ordinary_opaque` (9 params) calls `capture_ordinary_local_sources` directly and covers each identity kind directly: spec, provider, handler, executor, effect table, the watchlists and persona services, and an unread service that stays bounded.

- `test_changed_original_provider_callback_refuses_after_enqueue[provider]`: this param swaps `LocalToolProvider._invoke_detailed` after enqueue. The capture now retains the provider methods, so the ordinary tree refuses first with "ordinary local resource maximum changed", before the SSH executor's "original SSH". Its safety assertions are unchanged: nothing invoked, no SSH call, 0 tool workers. Only the copy is re-pinned. On base 17a63f1a5a the param gives "original SSH".

**Red before the fix:** the custom-factory and custom-virtual params, 2 failed and 3 passed.

**Negative controls** (each product hunk reverted temporarily, then restored):
- local check result ignored: `[custom-factory]` red;
- virtual check result ignored: `[True-ssh_console0]` red;
- check forced to non-native: `[stock]` and `[skills]` red;
- old skills expectation restored: `[skills]` red;
- check forced to native: the 7 non-native kinds red;
- service type check removed: both service params red;
- virtual composer re-check removed: `test_virtual_factory_replaced_after_capture_never_runs` red.

**Not covered.**
- Instance or class overrides of the controller's own composer methods. The deleted check pinned `_NATIVE_ORDINARY_COMPOSITION_METHODS`, which no longer exists on dev.
- The other app services the composer wraps in native closures: Watchlists coordinator, bundle and local services, and `subscriptions_db`.

**Verification (2026-12-11, load 5-15; a second long sweep shared the machine).**
- Touched files at -n 4: `test_console_snapshot_source_contracts`, `test_console_ssh_custody`, `test_console_shared_tool_preparation`, `test_console_ordinary_tree` and `_widening`, plus the boundary, size and identity ratchets. Result: 481 passed and 3 failed. The 3 are dev's own reds in test_console_shared_tool_preparation (TASK-42575) and fail on base 17a63f1a5a too.
- Covering set: 137 files that touch the changed functions (MCP provider construction, run-start reads, the ordinary tree, local/virtual composition, the two services), run on head at -n 4. Result: 5355 passed, 148 failed, 7 errors. Every failing node was rerun on base 17a63f1a5a:
  - 145 fail there too.
  - `[provider]` is the re-pin described above.
  - The rest pass on a head rerun or fail on base when run serially. The four that stayed red on head (the paste collapse/focus pair, `[generator-preparation]` and the Watchlists briefing pane) are flaky on base in the same way.
  - The 7 errors were the `-p no:logging` flag (no caplog); 5 pass without it, and 2 error the same on base.
- The covering set ran before the helper moved to the Agents side, which is a relocation only; the touched files and every negative control were rerun after the move.
- Preflight passed, ruff F is clean, ruff_gate rc 0, and Tests/CI gives 2445 passed (the one caplog error passes without `-p no:logging`).
- Tests/Architecture, serially (`-p no:xdist --timeout=2400`, load 7-10): 1609 passed, 5 skipped, 0 failed. This includes the boundary, size and code-identity ratchets.

**Open PR overlap.** #3860 conflicts with this branch only on the `local_tool_provider.py` size-ratchet row (it raises 5558 to 5576). It already conflicts with dev in `Tests/test_config_load_settings_table_guard.py`. #4079 merges cleanly. It adds `_external_file_specs`, a spec factory this identity check does not list.
<!-- SECTION:NOTES:END -->
