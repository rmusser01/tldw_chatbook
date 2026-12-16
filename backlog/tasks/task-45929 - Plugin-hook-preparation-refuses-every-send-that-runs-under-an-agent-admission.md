---
id: TASK-45929
title: Plugin hook preparation refuses every send that runs under an agent admission
status: Done
assignee:
  - '@claude'
created_date: '2026-12-11 21:40'
updated_date: '2026-12-14 04:27'
labels:
  - bug
  - follow-up
  - architecture-review-2026-10-25
  - plugins
dependencies: []
priority: high
references:
  - tldw_chatbook/Chat/console_plugin_hook_preparation.py
  - tldw_chatbook/Backup_Recovery/admission_runtime.py
  - tldw_chatbook/Chat/console_ordinary_tree.py
  - tldw_chatbook/Agents/ordinary_tree.py
  - Tests/Chat/test_native_plugin_hook_preparation.py
  - Tests/Chat/test_console_plugin_hook_agent_send_app.py
  - Tests/Plugins/test_native_components.py
  - Tests/Plugins/test_declared_variables.py
---

## Description

Found by TASK-45926 (dev 4d58c6e4b7, 2026-12-11). `console_plugin_hook_preparation._Preparation` captures `captured_sources(None)` on the issuing task, which holds the agent turn's admission. It then runs `check()` in an `asyncio.to_thread` worker. In the worker, `RecoveryAdmissionGuard.captured_sources` sees a different `execution_identity()` and observes the sources afresh, with no service. The fresh set lacks three sources:
- the bridge's agent-runs database;
- `db.chachanotes.primary`;
- the run-log root.

So `check()` raises `RuntimeError("Plugin hook activation source changed.")`, and the send is refused with "Required hook initialization failed."

It was reproduced through the real `submit_draft` and `ConsoleRuntime`, with a probe that printed both source sets. It has not yet been reproduced in the running app. This is the same class of defect TASK-33620.1.18.1 fixed for `_EventSource.check()`.

Two nodes stay red until this is fixed:
- `Tests/Plugins/test_declared_variables.py::test_bridge_validates_captured_requirements_without_availability_rows`;
- `Tests/Plugins/test_native_components.py::test_actual_console_dependency_failure_blocks_owned_skill_only`.

## Acceptance Criteria
- [x] Whether the defect reaches a user is established: a send in the running app (or a mounted-app test) with an owned plugin hook and an agent turn is either refused today or shown not to be
- [x] A send that runs under an agent admission with an owned plugin hook is no longer refused for a source change that did not happen, and a real source change is still refused
- [x] A test fails on dev and passes with the fix, with a negative control
- [x] The two Tests/Plugins nodes above pass

## Implementation Plan

ADR required: no. This corrects which sources the existing plugin hook preparation custody (ADR-163/ADR-285 Task 8D2B2a) observes; it adds no contract. TASK-41943 made the same correction for legacy hooks.

1. Probe on dev 5c38da67ab: confirm the refusing check and both source sets (done: `admit()`'s first `check()` on the `asyncio.to_thread` worker; the capture holds the agent admission's 8 sources, the worker's fresh observation 4).
2. Tests first (red on dev) through the real `submit_draft` + `ConsoleRuntime` with a `ConsoleAgentBridge` over a file AgentRunsDB and an owned plugin hook: the send is accepted and the plugin hook is prepared; a workspace database installed between capture and the worker's check is still refused.
3. AC1: a mounted-app test (real `TldwCli` in a private child, default agent runtime, scripted `chat_api_call`) with an installed owned plugin hook; record whether dev refuses the send.
4. Fix in `Chat/console_plugin_hook_preparation.py`, the one place every check routes through: capture `selected_sources(None)`, compare a fresh `selected_sources(None)` as sets in `check()`, and enter `admit()`/`invoke()`'s `execution(...)` under `_guard.worker_isolation()` (they run on a worker thread / new task that inherits the issuing task's admission).
5. Negative controls (revert each half, record the failure, restore), the two Tests/Plugins nodes, neighbouring suites compared with dev by test id, ruff, preflight.
6. Check the sibling capture/check sites (TASK-42604) and list or fix them.

## Implementation Notes

**Finding (AC #1): it reaches users.** On dev 5c38da67ab every Console send whose turn captures an enabled managed plugin (in the app, a globally enabled one; see below) is refused with "Required hook initialization failed." whenever the agent runtime is on, which is the app's default (`[console] agent_runtime`). The managed plugin runtime is qualified only on 64-bit Darwin, so that is where users meet it. Evidence:
- **Mounted real app** (`Tests/Chat/test_console_plugin_hook_agent_send_app.py`): a private child builds the real `TldwCli` over the stock config, mounts it headless and sends through the Console's own pre-send capture with a globally enabled plugin whose SessionStart command hook writes a marker; only `chat_api_call` and the plugin marker store are replaced. On dev the facts are `result: [false, "Required hook initialization failed."]`, `hook_ran: false`, `calls: 0`. With the fix the send is accepted and the hook runs.
- The mounted run also showed that the send still does not reach the provider: the agent run fails before its first model call with "Agent run failed: unexpected provider error (ordinary MCP maximum widened)". A plugin maximum makes `_compose_mcp_provider` wrap the MCP provider in an `MCPProviderGroup`, which the ordinary turn's MCP catalog check (`observe_controller_catalog_entry`) does not recognise. That is a fourth defect, in MCP catalog custody rather than source admission, so it is filed as **TASK-47116** instead of fixed here; the mounted provider-reach test xfails on exactly that outcome (an imperative `pytest.xfail`); any other failure fails it. Because a plugin send still fails in the app, no CHANGELOG line is added yet (TASK-47116 says to add one line for both).
- A workspace-scoped plugin enable did not reach the send at all: the Console's turn capture reads the plugin catalog with `skill_workspace_id=None`, so only a global enable produced plugin rows in the mounted app. Observed only; not filed.
- Through the real `submit_draft` + `ConsoleRuntime` + `ConsoleAgentBridge` over a file AgentRuns database: `test_agent_turn_send_prepares_its_owned_plugin_hook` fails on dev with `('Plugin hook activation source changed.')` raised on the admission worker thread.

**Three defects fixed here, stacked; a fourth is filed.** The refusal hid two more on the same send path (a fourth, TASK-47116, is above). TASK-45926 had recorded both Plugins nodes as red for the first one only; each stopped at a different later defect once it was fixed.

1. **Source check across identities** (`Chat/console_plugin_hook_preparation.py`). `_Preparation` captured `captured_sources(None)` on the issuing task, which holds the agent turn's admission (8 sources; beyond the service-less 4: the bridge's AgentRuns file, `db.chachanotes.primary`, the run-log root and the Console's workspaces database). `admit()`'s first `check()` ran on its `asyncio.to_thread` worker, whose `execution_identity()` differs, so it observed the 4 service-less sources afresh and raised "Plugin hook activation source changed." Past that check, the same worker, and the callback task `invoke()` runs on, inherit the issuing task's admission in their copied context, so `execution()` would refuse them too (`AgentActivationRequired`). Fix, as TASK-41943 did for legacy hooks: capture `selected_sources(None)`; `check()` compares a fresh `selected_sources(None)` as sets on whichever thread runs it (admission worker, callback task, plugin worker, issuing task); `admit()` and `invoke()` enter `execution(...)` under `worker_isolation()` (public in `Agents/activation.py` since the review round), as `worker_guard` does. Every caller of the check (`admit`, `invoke`, `PluginService._call`/`_invoke`, the host handoff in `prepare_hooks_v2` and `ensure_hooks_v2`, `resolve_compaction_mcp`) goes through `_Preparation.check()`, so this one change covers them. A check now re-observes the sources each time, where a check inside the preparation's own admission used to compare the admitted tuple with itself.
2. **Claim not OPAQUE for a requirement ceiling** (`Chat/console_ordinary_tree.py`). Preparation runs for a truthy `_plugin_requirement_ceiling` or owned rows (the predicate every preparation site uses) and borrows the ordinary turn's claim OPAQUE, but `_capture_maximum` made the claim OPAQUE only for owned rows. A maximum with a live ceiling and no owned rows refused with "ordinary maximum does not cover this effect". Preparation already handles that state (every preparation site's predicate checks the ceiling) and the node constructs it by narrowing the rows; I found no producer of it in today's shipped capture (local skills cannot take a plugin-owned name, so the capture's name filter cannot drop an owned row), so in the app this layer is latent. The footprint now uses the same predicate as preparation.
3. **Catalog check missed plugin tool names** (`Agents/ordinary_tree.py`). `PluginSkillProvider` registers an owned skill under its row's `tool_name` (`plugin_<hash>`); `OrdinaryTurn`'s catalog check looked only for `name` (`alias:skill`), so any agent reply that offered a model-invocable plugin skill failed at once: "Agent run failed: unexpected provider error (ordinary skill maximum widened)". The check now uses the name each row is registered under, exactly as the bridge's `_eligible_skill_entries` projects it (`tool_name` for an owned row, `name` otherwise), which admits exactly the captured rows.

ADR: none needed. These correct which sources the existing preparation custody observes (ADR-163 / ADR-285 Task 8D2B2a; TASK-41943's precedent) and align two predicates with the code that relies on them. The source gate is not weakened: mutation M1 below shows it is the gate that refuses a real change on this path.

**Tests** (`Tests/Chat/test_native_plugin_hook_preparation.py`, already in the Darwin "managed native hook and MCP event suites" lane):
- `test_agent_turn_send_prepares_its_owned_plugin_hook`: real `submit_draft` + `ConsoleRuntime`, `ConsoleAgentBridge` over a file AgentRuns DB, an installed owned plugin SessionStart command hook that writes a marker. The send is accepted, reaches the provider, the hook launches, and no preparation check raises.
- `test_agent_turn_send_refuses_a_source_changed_before_a_preparation_check[admit|invoke]`: the same send with another workspace database installed after capture, either on the admission worker (its check before its own admission) or in `invoke()` (its check inside its own admission). The first check raises "Plugin hook activation source changed.", the send is refused, the provider is not called and the hook does not run.
- `test_agent_turn_send_refuses_when_recovery_refuses_the_preparation` (review round): recovery admission refuses only the admission worker's scopes; the send is refused and no hook runs.
- `Tests/Chat/test_console_ordinary_tree.py::test_catalog_check_admits_owned_skills_under_their_registered_name_only`: the catalog check admits an owned skill under its `tool_name` and a local skill under its name, and still refuses a skill the capture never held and an owned row's display name offered as a tool name.
- `Tests/Chat/test_console_plugin_hook_agent_send_app.py` (new): the mounted real app, above.

**Evidence** (dev = 5c38da67ab; each mutation applied to the fixed tree, run, then restored and checked against the saved diff):

| Run | Result |
|---|---|
| Probe on dev | `admit()`'s first `check()`, thread `asyncio_1`, active admission identity does not match; captured 8 sources, fresh 4 |
| Dev: the two Plugins nodes | both refused, "Required hook initialization failed." |
| Dev: `test_agent_turn_send_prepares_its_owned_plugin_hook` | red: `Plugin hook activation source changed.` on the admission worker |
| Dev: the source-change test | `[admit]` passes (dev refuses every such send, so its refusal is pinned by M1); `[invoke]` red (dev refuses at admit, so `invoke` is never reached) |
| NC-A: layer 1 reverted, 2 and 3 kept | 3 red (the positive test and both Plugins nodes), source-change test passes |
| M1: `check()` ignores the source comparison | source-change test red: no source-changed refusal, and the send went on to the agent reply |
| M2: no `worker_isolation()` in `admit()` | positive test red: refused (`execution()` refuses the inherited admission; no check error recorded) |
| M3: no `worker_isolation()` in `invoke()` | positive test red, the same way |
| NC-B: layer 2 reverted | `test_bridge_validates_captured_requirements_without_availability_rows` red: "ordinary maximum does not cover this effect" |
| NC-C: layer 3 reverted | `test_actual_console_dependency_failure_blocks_owned_skill_only` red: "Agent run failed: unexpected provider error (ordinary skill maximum widened)" |
| Dev: mounted app | `test_app_agent_send_with_owned_plugin_hook_is_prepared` red (facts above); the provider-reach test is red on dev (refused, not the TASK-47116 outcome) and xfails on the head |
| Dev: catalog unit test | red: "ordinary skill maximum widened" at the first, captured catalog |
| M4: the catalog check accepts `name` and `tool_name` (union) | catalog unit test red: the owned display name is not refused |
| "hook: preparation refused" in `test_actual_console_dependency_failure_blocks_owned_skill_only` | a probe showed it is the intended `HookCheckpointError("required hook checkpoint failed")` from the failing guard hook, not a source check |

**Final runs on the branch head:**
- The two Plugins nodes, `test_native_plugin_hook_preparation.py` whole, the catalog unit test, the mounted-app file and `test_source_check_accepts_reordered_admission`: 40 passed, 1 xfailed (TASK-47116).
- Regression set, `-n 4 --timeout=180`: `Tests/Plugins` whole, `test_native_plugin_hook_preparation.py`, `test_console_ordinary_tree.py`, `test_console_ordinary_tree_widening.py`, `test_console_send_wrapped_skill_collaborators.py`, `test_console_composition_tool_ceiling.py`, `test_console_agent_storage_sources.py`, `test_legacy_prepared_notification_source.py`, `test_console_skill_substitution.py`, `test_hooks_v2_lifecycle.py`, `test_native_change_review_initialization.py`: 1651 passed, 7 failed, 4 skipped. Six are `test_original_console_mcp_context_reaches_child_model[...]`, red on dev by the same ids. The seventh, `test_acquisition_limits.py::test_actual_git_tree_cancel_retains_slot_until_terminal[False]` (a child's JSON read failed under load), passed on dev and passed twice alone on the head.
- `test_console_prompt_mixin_admission.py` + `test_console_turn_execution_context.py` (`--timeout=60`): 17 failed on the head and the same 17 ids on dev, all in `test_console_turn_execution_context.py`. An earlier `--timeout=900` run of those files left four workers idle in four tests for minutes and was stopped.
- `Tests/CI` whole: 2459 passed, 2 skipped. Size ratchets (module, screen, Library): 293 passed. `ruff check --select F` clean on `tldw_chatbook` and the touched tests; `Tests/lint/ruff_gate.py` exits 0; `./scripts/preflight.sh` passed (no duplicate task ids).

**Other sites with the capture/check shape** (checked; not changed here):
- `Agents/hooks_v2/native_commands.py` (captures `_guard.captured_sources(None)`, checks `sources_changed`) and `Chat/console_reference_preparation.py` (same shape; under an ordinary turn its callbacks run inside `worker_guard(bridge)`, which re-admits before checking) are TASK-42604's open sites; that task now records this fix. An owned plugin SessionStart command hook launched under an agent turn in this task's positive test, so `native_commands` did not refuse that event; its other events and the reference path are still unverified there.
- `Chat/console_workflow_runs.py` checks `sources_changed(sources, bridge)` only inside its own `execution(bridge, sources=...)`; that is a different shape (re-admit, then check). Not driven under an agent admission here.
- Nothing else in the plugin preparation path checks sources outside `_Preparation.check()`; `finish()` runs on a worker but checks nothing.

**Not done: PR lanes.** `Tests/Chat/test_native_plugin_hook_preparation.py` already runs in the Darwin "managed native hook and MCP event suites" step. `Tests/Chat/test_console_plugin_hook_agent_send_app.py` and the two Plugins nodes are in no PR lane (TASK-45926 proposed the nodes for `plugin-qualification.yml`'s file list); workflow edits are outside this session's permissions, so they run in full/nightly runs only.

Files: `tldw_chatbook/Chat/console_plugin_hook_preparation.py`, `tldw_chatbook/Chat/console_ordinary_tree.py`, `tldw_chatbook/Agents/ordinary_tree.py`, `Tests/Chat/test_native_plugin_hook_preparation.py`, `Tests/Chat/test_console_ordinary_tree.py`, `Tests/Chat/test_console_plugin_hook_agent_send_app.py` (new), `Docs/Architecture/console-run-hooks.md`, `backlog/docs/lessons-testing-evidence.md` (recurrence note under the TASK-33620.1.18.1 lesson), TASK-42604 (one update paragraph), TASK-47116 (new follow-up).

**AC #2 scope.** A send under an agent admission with an owned plugin hook is no longer refused at hook preparation, and its hook runs; a real source change is still refused there. In the app that send then fails in the agent run for an unrelated reason (TASK-47116), which AC #2 does not cover.

**Review round (2026-12-14, on head 173c6e68ad).** The reviewer's verdict was that the safety logic holds and the source gate is at least as strong as dev's. Each finding:
1. `console_plugin_hook_preparation` imported the private `_guard` from `Agents.activation`, which turned `Tests/Architecture/test_agents_chat_boundary.py::test_no_underscore_name_crosses_the_agents_chat_boundary` red (red at 173c6e68ad, green after). `Agents/activation.py` now has a public `worker_isolation()` beside `execution()`, and the preparation uses it.
2. Fix (2) had no test in a file a PR runs. `Tests/Chat/test_console_ordinary_tree.py::test_only_a_live_plugin_requirement_ceiling_makes_the_claim_opaque[absent|falsy|truthy]` injects a real `_CapturedRequirementCeiling` into the turn's capture, with no owned row. Truthy is red against dev's `console_ordinary_tree.py` (`[False] == [True]`). Falsy is red under a presence-only mutation, `"_plugin_requirement_ceiling" in skills` (`[True] == [False]`).
3. The mounted provider-reach test now xfails only when the facts are exactly `result: [true, "Agent run failed: unexpected provider error (ordinary MCP maximum widened)"]`, with `calls: 0` and `runs: []`. Any other outcome runs the real assertions, so it is red on dev, where the send is refused. TASK-47116's AC #1 now records today's `runs: []` (no run row).
4. `test_agent_turn_send_refuses_when_recovery_refuses_the_preparation`: `admission_runtime.execution_scope` refuses only on the admission worker while `admit()` runs, so the agent turn's own admission is untouched. The send is refused and no hook runs. With a module-level no-op `execution()` in the preparation it is red ("the preparation never asked recovery admission"). It is also red on dev, which refuses at the check before admitting.
5. **Accepted gap, documented (my call).** The preparation does not bind to the issuing turn's admitted observation: a service-less source that changed between the turn's admission and the preparation's capture is admitted afresh by the preparation's own admission, where it must still pass recovery admission. I did not add the subset check (`set(selected_sources(None)) <= set(captured_sources(None))` on the issuing task). Every admission holds the `("config", selector)` row (`Agents/activation.py:31`); only the `db.agent_runs` row depends on the service the admission was entered with (the bridge's AgentRuns file or the config selector), so a check would have to skip it. Such a narrowed check is unproven for admissions built with `resolve=` (`raw_cli_storage_execution`), and `db.agent_runs` names run storage the preparation never reads. (Reason made precise in review round 2.) Recorded in `Docs/Architecture/console-run-hooks.md`.
6. The catalog check now mirrors `_eligible_skill_entries` exactly: `row["tool_name"] if row.get("plugin_owned") else row.get("name")`. The both-ways test still passes.
7. `console-run-hooks.md` no longer says "no selected plugin rows means no native worker": a live ceiling with no rows acquires them too.
8. TASK-47116's `created_date` is now the filing commit's local time, `2026-12-14 03:05`.
9. The first commit's title now says that preparation takes its own admission instead of borrowing the turn's; the reword and its tree check are recorded at the end of these notes.
10. The source-change test now runs at two sites: `[admit]`, the admission worker's check before its own admission, and `[invoke]`, the callback task's check inside its own admission after the changed source was observed and admitted with the rest. `[invoke]` is red on dev, which refuses at admit and never reaches `invoke`. Under M1 (the check ignores the comparison), both cases are red.

**Review-round runs.** On the review head:
- Targeted (the two Plugins nodes, `test_native_plugin_hook_preparation.py` whole, both ordinary-tree tests, the mounted-app file, the reordered-admission test, `test_agents_chat_boundary.py`): 48 passed, 1 xfailed (TASK-47116's exact outcome). The mounted-app file on dev source: 2 failed, both on `result: [false, "Required hook initialization failed."]`.
- Regression set as before (Tests/Plugins whole and the ten related files): 1658 passed, 6 failed, 4 skipped. The 6 are `test_original_console_mcp_context_reaches_child_model[...]`, the same ids that fail on dev.
- `test_console_prompt_mixin_admission.py` + `test_console_turn_execution_context.py`: 17 failed, 102 passed; the same 17 ids fail on dev.
- `Tests/Architecture` whole, serially (`-p no:xdist --timeout=2400`): 1613 passed, 5 skipped, 1 failed. The failure is `test_app_string_lookup_census.py::test_app_string_lookups_match_their_pin[UI]` (1311 against a pin of 1310), which the coordinator reports red on dev; this branch changes no UI module. That run includes the three size ratchets and the boundary test.
- `ruff check --select F` is clean on `tldw_chatbook` and the touched tests, and `Tests/lint/ruff_gate.py` exits 0.

**Reword (finding 9) and final checks.** Git refuses `-m` with `--fixup=reword:`, so the `amend!` message came in through `GIT_EDITOR="cp <file>"` on `git commit --fixup=reword:a241cc4864`, followed by `GIT_SEQUENCE_EDITOR=: git rebase -i --autosquash origin/dev`. `HEAD^{tree}` is 33fc02315a both before and after the rebase. The reworded commit is 3cf3238b10, its diff against a241cc4864 is empty, and the later commits were replayed under new shas. `./scripts/preflight.sh` passed on the rebased head.

**Review round 2 (2026-12-14, on head 6df94db35c).** The reviewer confirmed the round-1 fixes and accepted the capture gap as an engineering call within the TASK-41943 precedent. This round:
- **R2-1.** `test_agent_turn_send_refuses_when_recovery_refuses_the_preparation` now runs at `[admit|invoke]`. A ContextVar set inside the wrapped site, not the thread, selects the refusing scopes: `invoke`'s callback task runs on the loop thread the issuing task also uses. Controls:
  - with `execution(sources=self.sources)` removed from `invoke()`, `[invoke]` is red ("invoke never asked recovery admission") and `[admit]` stays green;
  - with it removed from `admit()`, `[admit]` is red and `[invoke]` stays green.
- **R2-2.** The reason for skipping the subset check is now precise, in `console-run-hooks.md` and in finding 5 above. Every admission holds `("config", selector)`; only the `db.agent_runs` row depends on the service. A narrowed check is unproven for `resolve=` admissions (`raw_cli_storage_execution`), and `db.agent_runs` names run storage the preparation never reads.
- **R2-3.** `activation.worker_isolation()` has a Google-style docstring stating its contract: `execution()` must follow it in the same `with`, or the work runs with no admission and no leases.
- **R2-4.** `test_catalog_check_names_a_row_that_is_not_owned_by_its_name`: a row that is not owned but carries a `tool_name` is admitted under its `name`, and its `tool_name` is refused. Under round 1's `row.get("tool_name", row.get("name"))` it is red ("ordinary skill maximum widened"), while the both-ways test stays green. Both catalog tests now share `_catalog_tree()` / `_catalog_registry()`.
- **R2-5.** Each refused-admission case records what the wrapped site raised and asserts `[AgentActivationRequired]`.
- **Runs on the round-2 head:**
  - Targeted set: both Plugins nodes, `test_native_plugin_hook_preparation.py` whole, `test_console_ordinary_tree.py` whole, the mounted-app file and `test_agents_chat_boundary.py`: 132 passed, 1 xfailed (the TASK-47116 outcome).
  - Size ratchets: 293 passed.
  - `ruff check --select F` is clean, and `ruff_gate.py` exits 0. `./scripts/preflight.sh` was run on the final head (see the report).
