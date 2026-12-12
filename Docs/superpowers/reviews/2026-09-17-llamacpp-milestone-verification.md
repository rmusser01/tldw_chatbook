# llama.cpp management milestone — verification

Implemented the first milestone accepted after the Catapult comparison: verified connections and destination handoffs, typed tuning profiles, and classified process diagnostics. Governance: ADR-025, ADR-114, ADR-119 and new [ADR-165](../../../backlog/decisions/165-llamacpp-tuning-profiles-and-startup-diagnostics.md). User instructions authorized targeted checks only; no full repository sweep was run. No commit was created and unrelated working-tree changes were preserved.

## Delivered behavior

- Local commands reserve `--alias chatbook-llamacpp`, default an absent port to 8080, retain explicit ports, reject competing source/alias/listener options, and refuse occupied listeners before spawn.
- Current health plus exact safe model identity enables Console or Settings handoff. Local evidence remains tied to the exact uncancelled process claim across remount. Stale checks, unsafe IDs, auth failures, malformed/oversized/deep/compressed model responses, and process death cannot authorize adoption.
- Console adoption uses its existing ephemeral session-endpoint transaction. Settings uses its existing unsaved-draft/Save transaction and exact compensation/recovery fence. Already-default targets acknowledge without requiring an artificial dirty draft.
- Tuning profiles persist only typed values, with strict bounded versioned JSON, atomic replacement, private-file checks, interprocess locking and revision conflicts. The mounted pane offers keyboard-operable profile actions; initial events preserve a retained draft.
- Both process pipes are drained in bounded nonblocking reads. Only fixed classified messages and exit codes enter the 128-entry buffer. Existing source leases, exact Stop ownership and manual snapshots remain intact.

Implementation is in the new `LLM_Management/llamacpp_{connection,profiles,diagnostics}.py`, `UI/LLM_Management/llamacpp_setup_view.py`, `UI/Navigation/llamacpp_handoff.py`, and narrow existing launcher/lifecycle, Models, Console, Settings and pending-store integration. See [user guide](../../User_Guide/lab.md).

## Evidence

All feature tests were first observed failing for missing behavior or a reproduced defect before the corresponding implementation/fix.

| Targeted check | Result |
| --- | --- |
| Source commands/leases, lifecycle resources, tuning profiles, diagnostics and mounted pane | 191 passed. After final navigation-failure and malformed-config tests, the complete pane file passed 8 tests. |
| Connection and launch-contract tests, including real loopback health/models and occupied port | 32 passed. Loopback listeners required the approved outside-sandbox test invocation. |
| Consumer, pending-store, intent and import/boot-closure selection | 119 passed; one unrelated environment-poll expectation fails, described below. |
| Additional Console/Settings handoff regression selection | 121 passed, 23 deselected, with one independently reproduced pre-existing vLLM assertion explicitly excluded. |
| Existing vLLM Lab navigation handoffs | 13 passed. |
| Source/lifecycle/profile/diagnostic/pane plus snapshot admission, mounted snapshot manager/Settings and CSS governance/bundle checks | 322 passed; one new pane fixture asserted before all lazy children mounted. The fixture now waits for all required controls and the complete pane file passes. Snapshot and CSS cases passed in that run. |
| Ruff | All new modules and tests pass lint and formatting. New changed lines in the existing launcher/lifecycle/Models/store files were checked and formatted without reformatting unrelated code. Consumer screens pass undefined-name checks; existing full-file lint debt remains. |
| Diff whitespace | `git diff --check` passes. |

The suites emit an existing requests/urllib3/chardet compatibility warning.

### Live runtime qualification

The opt-in `Tests/LLM_Management/test_llamacpp_live_smoke.py` passed on macOS arm64 using an already installed Bonsai-demo llama-server, build **9591 / 62061f910**, and the existing **Ternary-Bonsai-27B-Q2_0.gguf**. No runtime or model was downloaded.

The test used the production external-GGUF launch worker and lifecycle, a temporary loopback port, context 512, GPU layers 0, two CPU threads, one slot and batch size 64. It verified `/health` and `/v1/models` with the reserved alias, completed an OpenAI-compatible chat request limited to two output tokens, stopped its exact process, and confirmed the process handle and ready target were cleared. Result: **1 passed in 15.53 seconds**. This is one-build qualification, not a cross-platform or performance benchmark.

Re-run only with explicitly selected existing assets via `CHATBOOK_TEST_LLAMA_SERVER` and `CHATBOOK_TEST_LLAMA_MODEL`; the smoke test skips when those variables are absent.

## Review and repaired findings

Independent backend and integration reviews caught the short `-a` override, loss of process ownership on remount, initial selection events erasing drafts, rejected endpoint text retained globally, deeply nested JSON escaping the error boundary, and already-default Settings handoffs repeatedly requeued. Each has a focused regression and fix. Final scoped integration and consumer review verdicts are **pass**. Additional self-review regressions cover navigation dispatch failure, exact-endpoint credentials and compressed model responses.

## Existing failures and limits

- `Tests/UI/test_console_provider_apply_defaults_flow.py::test_vllm_console_handoff_restores_projections_when_rollback_sync_fails[_sync_console_chat_core_state]`: expects two sync calls but observes one. Restoring the original pre-change vLLM consumer method reproduces the same failure; the injected failure occurs before adoption begins. Left unchanged.
- `Tests/Packaging/test_console_interaction_boot_closure.py::test_console_defers_setup_and_environment_io_until_requested`: expects one queued job after the second environment poll, observes a different count. The same assertion fails when the changed ChatScreen import is removed from the isolated child program; the earlier deferred-import assertions pass. Environment scanning is outside this milestone and was not changed.
- Automatic local probing derives the HTTP root from launch host/port. Custom TLS and API-prefix expert options remain valid runtime inputs but their transport is not inferred automatically; configure the corresponding provider endpoint explicitly. External checks support HTTPS and prefixed URLs.
- Windows pipe behavior was not live-qualified here; the implementation uses Python 3.12 nonblocking pipe support. A live process whose monitor fails retains its exact process/lease authority until Stop rather than releasing a possibly used model.

## Follow-up tracking — 2026-09-17

The [delivery roadmap](../plans/2026-09-17-llamacpp-management-roadmap.md) tracks these existing limits without reclassifying them as newly fixed:

- Advanced local TLS/prefix readiness: [TASK-32726](../../../backlog/tasks/task-32726%20-%20Make-advanced-llama.cpp-launch-transport-readiness-explicit.md).
- Native runtime/pipe qualification, including the unqualified Windows lane: [TASK-32732](../../../backlog/tasks/task-32732%20-%20Qualify-llama.cpp-runtime-lifecycle-and-native-platform-support.md). Windows private snapshot storage remains separately owned by TASK-31740.
- Pre-existing vLLM rollback projection assertion: [TASK-32743](../../../backlog/tasks/task-32743%20-%20Resolve-the-vLLM-handoff-rollback-projection-regression-test.md).
- Pre-existing deferred environment-poll assertion: [TASK-32744](../../../backlog/tasks/task-32744%20-%20Resolve-the-deferred-environment-polling-boot-closure-regression-test.md).
