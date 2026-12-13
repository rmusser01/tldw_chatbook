---
id: TASK-42240
title: "Two nodes of test_console_fallback_pressed_draft.py are red at base because the custom-capture path is refused"
status: Done
assignee:
- '@claude'
created_date: 2026-11-22 00:17
updated_date: 2026-12-12 05:00
labels:
- follow-up
- tests
- console
priority: medium
references:
- Tests/UI/test_console_fallback_pressed_draft.py
- Tests/UI/test_console_send_acknowledgement.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the consolea stream (round 19). `Tests/UI/test_console_fallback_pressed_draft.py::test_custom_capture_keeps_identically_reauthored_pressed_draft[visible]` and `[hidden]` are red on dev e5626ea043. Re-run through the scratch wrapper at `-n 4` (load about 11): both fail at `Tests/UI/test_console_fallback_pressed_draft.py:75` with `AssertionError: timed out waiting for <bound method Event.is_set ...>` raised from `until()` in `Tests/UI/test_console_send_acknowledgement.py:278`, i.e. the event the test waits on is never set. The stream reported two causes: the HeldMcpRead custom-capture path has been refused since 11d71e5db5, and a second one that is not yet named. Neither cause is confirmed here; only the red result and the failure site are.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The cause of each red node is named and fixed (both causes the stream reported, or what the investigation finds instead)
- [x] #2 Both nodes pass through the scratch wrapper at `-n 4` on a branch carrying the fix
- [x] #3 The file runs on a PR lane (a whole-file census entry or a lane target), or its absence from every lane is recorded with the reason
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce both nodes on origin/dev through the private-profile wrapper, and probe the press: which MCP reads it makes, with the stale and the corrected caller name, and which notice the app shows.
2. Read what 11d71e5db5 (and the later 077e5bfa09 / 8f2c282544 changes to the shared helpers) did to the custom-capture route; decide whether the product or the test is wrong.
3. If the route is refused by design: re-pin the pressed-draft rule on the stock route the app takes (hold admission's MCP permission read with `HeldNativeMcpRead`, assertions kept), and pin the current rule for a custom-capture press (refused before any read, nothing sent, draft kept), citing 11d71e5db5. Retire the stale `HeldMcpRead` helper once nothing uses it.
4. Lane the file (whole-file UI census entry, floor +1) and time it with the UI lane's flags.
5. Run both nodes at `-n 4` through the wrapper, the importer/importee test files, the size ratchet, ruff and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Causes (both test faults; the product is right).** Base 87e7233194 (origin/dev, 2026-12-11). Both nodes red through the private-profile wrapper, serial: `2 failed in 272 s`, each a timeout on `hold.entered` (`until`, `test_console_send_acknowledgement.py:288`); the log shows `phase=ui_dispatch status=refused` 0.6-1.0 s after Enter. A throwaway probe (the test's press with every `get_kill_switch` caller recorded, the app's notices recorded, and `turn_admission.capture_authority` wrapped to tag where it raised) showed:
1. `HeldMcpRead` replaced `get_kill_switch` on the service instance, so `standard_console_sources(service)` was False (the test even asserted that). A non-stock source leaves the press for the custom-capture fallback, and since 11d71e5db5 `turn_admission.capture_authority` refuses any app with a managed Console runtime: `RuntimeError('Console preparation source unavailable; Send again.')` raised at `turn_admission.py:189`, shown as the notice, 0 provider calls, before any MCP read (`callers=[]`). The draft stays in the composer and the store.
2. The hold's caller name is stale: 11d71e5db5 also moved the `get_kill_switch` call from `capture_mcp_definition_maximum` into `_capture_mcp_definition_selection` (`console_configuration_capture.py:326`). With the corrected name the probe saw the same: no call, the same refusal. So cause 2 is real but dormant behind cause 1.
This is what TASK-42140 found for the off-pump tests; the refusal is deliberate (a replaced reader must not run). The rule the file pinned (077e5bfa09's pressed rule, owner decision 2026-11-03, TASK-38689) still holds on the stock route the app takes.

**Fix (test only).** `Tests/UI/test_console_fallback_pressed_draft.py`:
- `test_custom_capture_keeps_identically_reauthored_pressed_draft[visible|hidden]` is now `test_a_pressed_send_keeps_an_identically_reauthored_draft[visible|hidden]`: same arrangement and behaviour assertions, but the press holds admission's MCP permission read with `HeldNativeMcpRead` and waits with its naming `wait_entered()`. One assertion is inverted on purpose: the route check was `not standard_console_sources(service)` and is now `standard_console_sources(service)` (the hold is patched on the class, so the source stays stock).
- New `test_a_custom_capture_press_is_refused_and_keeps_its_draft` pins the current rule for the custom-capture route, citing 11d71e5db5: a press over an instance-replaced reader shows "Console preparation source unavailable; Send again.", the replaced reader is never called, nothing is sent or queued, and the draft stays in the composer and the store.
- Two waits changed while proving the file at `-n 4`: the provider-call wait after release is a 60 s hang guard (it measured 5.7-22.5 s in 12 runs at `-n 4`; the inherited 15 s default failed one `-n 4` run), and the explicit `await runtime.dispose()` is gone: it raised `SqliteRetirementIncomplete: sqlite_retirement_incomplete:AgentRuns` after a passing body in 3 of 24 runs. The runtime is still disposed, by the test teardown, not by `TldwCli`: the running app is `ConsoleHarness`, whose `_shutdown` (wrapped by `app_factory.run_on_host`) only drains the Console view workers, so `TldwCli._shutdown_console_runtime` never runs. Then conftest's `retire_test_app_owners` calls `app_factory.drain_created_runtimes()` -> `dispose_console_runtime(app)` -> `runtime.dispose()`, which applies because `_build_console_send_test_app` registers the app in `_created_apps`. So nothing leaks, as for the laned off-pump tests, and a retirement failure on that path would be a teardown error, not a warning. The explicit dispose ran before the view-worker drain.
- Deviation from plan step 3: `HeldMcpRead` (in `test_console_send_admission_off_pump.py`) is left in place, now unused: editing that file would grow the PR's light CI plan from 4 targets to 54 (its importers, several unlaned). Follow-up tasks are being filed by another agent: the stale `HeldMcpRead` docstring, and an audit of whether the explicit `runtime.dispose()` in about 19 other Tests/UI files runs before the view-worker drain.

**Negative controls (product mutated temporarily, reverted).** A text-only commit (composer `commit_captured_draft` keeping only `current.startswith(stash.text)`; `take_out_sent_draft` skipping its captured-inputs guard): both pressed cases red, `stored_a ''` (`2 failed`). Dropping only the composer's same-text edit-serial clause, or only the hidden branch's same-draft revision clause, left them green: ctrl+u advances the draft generation, and the generation fences catch the retype first. Refusal disabled in `capture_authority`: the refusal test red (no notice within 30 s).

**Lane (AC#3).** Whole-file entry at the tail of `scripts/ui_pr_gate_census.txt`; `MINIMUM_FILES` 3216 -> 3217 (`check_ui_pr_gate_census.py`: OK, 3217 entries). No lane ran the file before (no workflow, census or Tests/CI list named it); CI's light job ran it only when a PR edited a test file it imports. Serial with the UI lane's flags (`-p no:xdist --timeout=180 --durations=0 --durations-min=0 --tb=short`), final file: 3 passed in 239 s wall; calls 61.7 s / 49.0 s / 45.3 s plus 9.7 s setup and teardown (166 s), CPU about 35 % from other sessions (an earlier run at 54-85 % took 196 s).

**Runs.** All through the scratch wrapper (`run_private.py`), base 87e7233194.
- Base: `2 failed in 272 s` (serial), both timeouts on `hold.entered`.
- Final file: `-n 4` twice, `3 passed in 177 s` and `3 passed in 149 s`; the file passed four times in one `-n 4` session (`--keep-duplicates`), `12 passed in 325 s`; serial with the lane flags, `3 passed`.
- Before the last two wait/teardown changes: serial 3 passed twice; `-n 4` once 3 passed and once `[hidden]` red on the 15 s provider-call wait; twelve pressed runs at `-n 4`: 10 passed, 2 red on the explicit dispose only.
- Also: `check_ui_pr_gate_census.py` OK (3217); `Tests/CI/test_ui_pr_gate_census_checker.py`, `test_ui_lane_durations.py`, `test_ui_lane_shard_count_statements.py` and `Tests/Architecture/test_module_size_ratchet.py` at `-n 2`: 426 passed, 1 failed (the ratchet row for `UI/Screens/watchlists_collections_screen.py`, 14385 lines against 14311: a file this change does not touch, so red on dev too); the five test modules this file imports are unchanged, so they were not rerun (plan step 5); ruff 0.16.6 check and format clean, `ruff_gate.py` passes; preflight passes every check but "Canvas Mermaid generated assets" (the known local mismatch).

**Review pass 1 (PR #4156, "With fixes").** The comment above the pressed test's `finally` and this note named the wrong disposal path (`TldwCli._shutdown_console_runtime`); both now name the harness's view-worker drain and conftest's `retire_test_app_owners`. Right after `hold.wait_entered()` the pressed cases assert the pressed draft still shows (`HeldNativeMcpRead` holds the first `read_permission_payload` from any caller; `console_tool_inventory.py` reads it too). The 60 s provider-call wait and the 30 s refusal wait now fail naming the provider calls, the notices and the hold's state (or the replaced reader's calls) instead of "timed out waiting for <lambda>". The census comment reads "red, and on no lane, since 11d71e5db5". Runs (wrapper, base 87e7233194): the pressed cases five times over in one `-n 4` session (`--keep-duplicates`), `10 passed in 263 s`; the whole file at `-n 4`, `3 passed in 152 s`; census checker OK (3217); ruff check, format and `ruff_gate.py` pass.

**Review pass 2.** The draft check alone is weaker than pass 1 said: if another caller's worker-thread read lands before the Enter is handled, `wait_entered()` returns without yielding to the loop (`press()` only schedules the key), so the draft still shows and no provider call has happened by construction, and admission then runs unheld. It catches only a hold that arms after acceptance. So the pressed cases now also wrap the class-patched read (still in this file only) and record the first caller's `co_qualname` for this service; after `wait_entered()` they assert it is admission's, `_capture_console_definition_selection.<locals>.read_sources` (`MCP/console_snapshot.py`), confirmed at the head: the clean runs pass that assertion, and `standard_console_sources` stays True with both class patches. Temporary mutation (two throwaway copies of the file, deleted): a thread calling `_CapturedSources(service).read_permission_payload()` takes the hold before the Enter. With only the draft check (pass-1 head), both pressed cases stayed green; with the caller check, both failed naming `test_a_pressed_send_keeps_an_identically_reauthored_draft.<locals>.other_read` (`2 failed, 2 passed`, `-n 4`). Clean, the pressed cases three times over at `-n 4`: `6 passed in 198 s`; ruff check, format and `ruff_gate.py` pass.

No lesson added: the hold lesson TASK-42140 wrote covers this file's cause. Files: `Tests/UI/test_console_fallback_pressed_draft.py`, `scripts/ui_pr_gate_census.txt`, `scripts/check_ui_pr_gate_census.py`.
<!-- SECTION:NOTES:END -->
