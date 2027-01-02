# Refactoring baseline and ownership inventory

[Return to the phased plan](../plans/2026-12-31-dev-refactoring-roadmap.md) · [Backlog index](#backlog-index) · [Upward imports](#upward-imports-by-source) · [Agents and provider imports](#agents-and-provider-imports) · [Reproduction](#reproduction)

This is a read-only snapshot of [dev at 8a51e84cb6](https://github.com/rmusser01/tldw_chatbook/commit/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7), checked on 2026-12-31. The reference links deliberately point to the reviewed commit. Recheck status and the recorded acceptance criteria before claiming work. The tables are evidence for prioritization, not another task board.

## Scope and interpretation

- The application census covers all 3,460 Python modules under `tldw_chatbook/`, including its compatibility and Third_Party code. It excludes tests, scripts, the separate profile package, native code and external vendor trees. Physical lines include blanks and comments. Class and function spans include nested definitions.
- The review found 8,395 task files, 1 draft and 8 archived records. There were 1,508 To Do, 388 In Progress, 6,469 Done and 30 Won't Do tasks. The search included task titles, descriptions, acceptance criteria, relevant notes, the October roadmap and later plans. The index below lists the records cited by the new plan. Some are stale, duplicates or prerequisites.
- The overlap check covered 153 open PRs targeting dev, including drafts. It used titles, branch names, task references, descriptions and changed paths. An open PR is evidence of activity, not evidence that its changes are on dev. File overlap alone does not establish duplicate scope.
- The earlier review ran 308 targeted checks at this SHA across the layer, Agents/Chat, module, screen and Library size files. Those passed. The larger command sets in the plan are future verification steps. The lint and mypy numbers below are sums of committed baseline allowances, not independently reproduced current finding counts.

| Measure | Starting value | How to read it |
|---|---:|---|
| Physical Python lines | 2,430,259 | Median module length 335. Files over 1,000 lines carry 61.7% of all physical lines. |
| Oversized files | 586 / 43 / 13 | Respectively over 1,000 / 5,000 / 10,000 lines |
| Classes | 11,200 | 124 over 2,000 lines |
| Functions and methods | 81,264 | Median span 13 lines. 87 over 500 lines and 13 over 1,000. |
| Public-name annotations | 34,901 of 39,320 | Non-underscore definitions with a return annotation and all non-self/cls parameters annotated. This does not measure type precision. |
| Top-level graph | 10,594 pairs | Two cyclic groups of 5 and 2 modules, excluding self edges |
| Top-level and function imports | 16,923 pairs | 26 cyclic groups. The largest covers 1,545 modules, 44.7%, versus 1,217 of 2,820 in October, 43.2%. |
| Upward rows | 148 from 80 sources | 66 DB to domain, 36 domain to presentation, 46 kernel to higher layers. The original test froze 191. |
| Agents and providers to Console | 29 pairs | Separate guard. Count once per importer and target, independent of the 148 rows. |
| App name lookups | 1,780 pinned | 1,305 UI, 164 Chat, 311 elsewhere. Includes compatibility and UI reads. Use the owning test's matching rules. |
| Broad handlers | 7,777 | `except Exception` only. Of these, 517 contain only `pass`. Classify before changing. |
| Static-analysis allowances | Ruff 1,099 and mypy 1,037 | 26 non-F rules and 129 files with type allowances respectively. mypy covers a subset of application modules. |
| Library | 33,922 lines, 1,322 methods | 353 constructor lambdas, 540 unbound screen calls/bindings in tests. Keep the media-controller count separate. |
| Settings | 34,901 lines, 1,218 methods | 194 category comparisons. Network and Providers & Models have explicit zero-comparison guards. |
| Console | 29,115 controller, 24,604 screen, 22,431 store lines | 563, 745 and 638 direct methods respectively |
| Recent churn | 22 of 100 first-parent changes | Controller 14, screen 14, both 6. Store 12 separately. 76 of the 100 touched application Python. |

## Functions over 1,000 lines

The phase number identifies where to look for the owner. Use names to find the current code. The links and line numbers refer to the snapshot.

| Function | Span | Phase |
|---|---:|---|
| [`console_agent_preparation._prepare_native_reply`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Chat/console_agent_preparation.py#L24-L2981) | 2,958 | 2C |
| [`console_chat_controller._submit_draft_body`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Chat/console_chat_controller.py#L10287-L12575) | 2,289 | 2B |
| [`agent_service._run_one`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Agents/agent_service.py#L5206-L7226) | 2,021 | 2C |
| [`wiring.build_console_controllers`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/UI/Console_Modules/wiring.py#L1448-L3422) | 1,975 | 2C |
| [`config._load_settings_uncached`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/config.py#L2198-L3887) | 1,690 | 5B |
| [`library_screen.__init__`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/UI/Screens/library_screen.py#L2398-L4073) | 1,676 | 4A |
| [`sqlite_validation.authorize`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Backup_Recovery/sqlite_validation.py#L375-L1787) | 1,413 | 6C |
| [`console_chat_controller.__init__`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Chat/console_chat_controller.py#L3593-L4939) | 1,347 | 1 and 2A |
| [`console_agent_reply._run_agent_reply`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Chat/console_agent_reply.py#L31-L1186) | 1,156 | 2A and 6C |
| [`console_streaming_request.chat_call_impl`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Chat/console_streaming_request.py#L22-L1077) | 1,056 | 6C |
| [`LLM_API_Calls.chat_with_anthropic`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/LLM_Calls/LLM_API_Calls.py#L1477-L2527) | 1,051 | 6C |
| [`console_chat_controller.resume_durable_postcommit`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Chat/console_chat_controller.py#L13270-L14317) | 1,048 | 2B |
| [`local_tool_provider._default_specs`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Agents/local_tool_provider.py#L4259-L5273) | 1,015 | 6C |

## Backlog index

Use the status to locate the record. It is not an instruction to reopen closed work. One To Do item, TASK-34829, says in its own description that it duplicates TASK-32013. Some In Progress records have checked criteria and need reconciliation with their existing owners.

### In progress (13)

| Record | Scope at the reviewed commit |
|---|---|
| [TASK-32199](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-32199%20-%20Library-test-health-after-the-critique-8-wave-retarget-stale-pins-left-by-the-notes-decomposition-and-friends.md) | Library test health after the critique-8 wave: retarget stale pins left by the notes decomposition and friends |
| [TASK-32807.6](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-32807.6%20-%20Delete-the-dead-shared-helpers-in-Utils-and-Widgets.md) | Delete the dead shared helpers in Utils and Widgets |
| [TASK-32809](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-32809%20-%20Work-stream-restore-size-governance-on-the-largest-files.md) | Work stream: restore size governance on the largest files |
| [TASK-34563.9](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-34563.9%20-%20Consolidate-screen-free-Console-turn-configuration-capture.md) | Consolidate screen-free Console turn configuration capture |
| [TASK-34563.16](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-34563.16%20-%20Consolidate-default-prompt-history-selection-within-its-owned-operation.md) | Consolidate default prompt history selection within its owned operation |
| [TASK-34663](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-34663%20-%20Restore-incoming-module-size-ratchets-without-behavior-changes.md) | Restore incoming module size ratchets without behavior changes |
| [TASK-36947.4](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36947.4%20-%20The-Console-chat-controller-receives-its-services-instead-of-the-app.md) | The Console chat controller receives its services instead of the app |
| [TASK-38723](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-38723%20-%20Delete-the-architecture-review-compatibility-shims-once-nothing-imports-them.md) | Delete the architecture-review compatibility shims once nothing imports them |
| [TASK-41039](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-41039%20-%20The-learning-repository-transaction-tests-cannot-join-the-hypothesis-free-PR-lane.md) | The learning-repository transaction tests cannot join the hypothesis-free PR lane |
| [TASK-41806](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-41806%20-%20Read-the-Library-Notes-page-and-count-on-one-worker-connection.md) | Read the Library Notes page and count on one worker connection |
| [TASK-45919](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-45919%20-%20Unlaned-ChaChaNotesDB-tests-red-on-semantic-mutation-authorization-legacy-migrations-and-checkpoints.md) | Unlaned ChaChaNotesDB tests red on semantic mutation authorization, legacy migrations and checkpoints |
| [TASK-45923](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-45923%20-%20Unlaned-Tests-DB-files-fail-on-dev-for-reasons-other-than-the-config-redirect.md) | Unlaned Tests/DB files fail on dev for reasons other than the config redirect |
| [TASK-46013](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-46013%20-%20Design-the-ratatui-terminal-client-boundary-and-the-terminal-handoff-with-Textual.md) | Design the ratatui terminal client boundary and the terminal handoff with Textual |

### To do (44)

| Record | Scope at the reviewed commit |
|---|---|
| [TASK-300](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-300%20-%20Address-pre-existing-mypy-baseline.md) | Address pre-existing mypy baseline |
| [TASK-1378](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-1378%20-%20Split-settings_screen.py-into-maintainable-modules.md) | Split settings_screen.py into maintainable modules |
| [TASK-23152](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-23152%20-%20Library%20prompts%20canvas%20sync%20swallows%20its%20exception%20so%20its%20failures%20cannot%20be%20diagnosed.md) | Library prompts canvas sync swallows its exception so its failures cannot be diagnosed |
| [TASK-31650](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-31650%20-%20Cross-controller-module-globals-patch-bypass-census-recipe-eighth-bypass-shape-across-all-six-Library-decomposition-controllers.md) | Cross-controller module-globals patch-bypass census (recipe eighth bypass shape) across all six Library decomposition controllers |
| [TASK-32013](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-32013%20-%20Library-Media-controller-exclusion-debt-89-fixture-shape-exclusions-and-7-named-move-candidates.md) | Library Media controller exclusion debt - 89 fixture-shape exclusions and 7 named move candidates |
| [TASK-32105](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-32105%20-%20Tests-%60Tests-UI-test_library_prompts_canvas.py%60-is-flaky-in-both-directions-under-host-load.md) | Tests: `Tests/UI/test_library_prompts_canvas.py` is flaky in both directions under host load |
| [TASK-32170](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-32170%20-%20Library-phase-C-media-extract-the-20-deferred-canvas-origin-handler-bodies-onto-LibraryMediaController-so-their-on-rows-can-graduate.md) | Library phase-C media: extract the 20 deferred canvas-origin handler bodies onto LibraryMediaController so their @on rows can graduate |
| [TASK-32463](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-32463%20-%20Screen-size-ratchet-is-over-budget-on-both-screens-decide-who-pays-it-back.md) | Screen-size ratchet: both budgeted screens are over — decide who pays it back |
| [TASK-32808.9](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-32808.9%20-%20Consolidate-the-remaining-verbatim-helper-copies.md) | Consolidate the remaining verbatim helper copies |
| [TASK-32808.11](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-32808.11%20-%20Consolidate-the-private-SQLite-artifact-validator-and-the-maintenance-drain-loop.md) | Consolidate the private-SQLite artifact validator and the maintenance drain loop |
| [TASK-33276](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-33276%20-%20PERF-17-Boot-import-diet-and-pre-import-ratchet-paydown.md) | PERF-17: Boot import diet and pre-import ratchet paydown |
| [TASK-33277](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-33277%20-%20PERF-18-Server-mode-TLDWAPIClient-build-off-the-event-loop.md) | PERF-18: Server-mode TLDWAPIClient build off the event loop |
| [TASK-33621.72](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-33621.72%20-%20Console-a-temporary-chats-trace-blocked-card-says-it-is-not-known-whether-the-provider-was-contacted.md) | Console: a temporary chat's trace-blocked card says it is not known whether the provider was contacted |
| [TASK-34100.5.3.3.1](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-34100.5.3.3.1%20-%20Workflow-runs-without-a-review-hook-may-still-dispatch-unoffered-runtime-tools.md) | Workflow runs without a review hook may still dispatch unoffered runtime tools |
| [TASK-34829](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-34829%20-%20Library-Media-controller-exclusion-debt-89-fixture-shape-exclusions-and-7-named-move-candidates.md) | Library Media controller exclusion debt - 89 fixture-shape exclusions and 7 named move candidates |
| [TASK-34896](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-34896%20-%20Consolidate-the-held-SQLite-connection-helper.md) | Consolidate the held-SQLite-connection helper |
| [TASK-34897](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-34897%20-%20Consolidate-maintenance-quiesce-onto-ProducerLifetime.md) | Consolidate maintenance quiesce onto ProducerLifetime |
| [TASK-34905](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-34905%20-%20Consolidate-transaction-context-managers.md) | Consolidate transaction context managers |
| [TASK-35309](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-35309%20-%20Bring-four-Library-controllers-back-within-their-size-ratchet-rows.md) | Bring four Library controllers back within their size ratchet rows |
| [TASK-36478.1](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36478.1%20-%20Console-internals-decomposition-tests-that-fail-without-any-order-dependence.md) | Console internals decomposition tests that fail without any order dependence |
| [TASK-36947](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36947%20-%20Work-stream-application-services-reach-consumers-explicitly.md) | Work stream: application services reach consumers explicitly |
| [TASK-36947.4.2](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36947.4.2%20-%20Console-custody-takes-the-app-from-the-runtime.md) | Console custody takes the app from the runtime |
| [TASK-36947.4.3](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36947.4.3%20-%20The-Console-controller-is-constructed-with-a-host-of-services-and-callables.md) | The Console controller is constructed with a host of services and callables |
| [TASK-36947.4.4](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36947.4.4%20-%20Console-interrupt-rounds-and-UI-readers-use-the-controller-s-host.md) | Console interrupt rounds and UI readers use the controller's host |
| [TASK-36947.4.5](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36947.4.5%20-%20The-objects-the-Console-controller-always-reaches-hold-no-app.md) | The objects the Console controller always reaches hold no app |
| [TASK-36947.4.6](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36947.4.6%20-%20The-Console-controller-holds-no-app-and-the-custody-exception-is-recorded.md) | The Console controller holds no app, and the custody exception is recorded |
| [TASK-36951](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36951%20-%20Work-stream-Console-controller-collaborators-own-their-state.md) | Work stream: Console controller collaborators own their state |
| [TASK-36951.1](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36951.1%20-%20The-interrupt-round-host-owns-the-state-it-reads-and-writes.md) | The interrupt-round host owns the state it reads and writes |
| [TASK-36951.2](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36951.2%20-%20The-compaction-preflight-imports-its-collaborators-directly.md) | The compaction preflight imports its collaborators directly |
| [TASK-36951.3](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36951.3%20-%20Agent-replies-are-requested-with-one-immutable-request-object.md) | Agent replies are requested with one immutable request object |
| [TASK-36960](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36960%20-%20Dev-chat_screen.py-is-one-line-over-its-screen-size-ratchet-row-since-9688ac373f.md) | Dev: chat_screen.py is one line over its screen-size ratchet row since 9688ac373f |
| [TASK-38414](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-38414%20-%20Restore-layer-direction-for-six-lazy-shutdown-imports.md) | Restore layer direction for six lazy shutdown imports |
| [TASK-38721](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-38721%20-%20Console-Chat-settings-return-path-tests-run-on-no-PR-lane.md) | Console Chat-settings return-path tests run on no PR lane |
| [TASK-38734](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-38734%20-%20The-layer-map-places-Provider-Contract-and-provider-registry-below-DB.md) | The layer map places Provider_Contract and provider_registry below DB |
| [TASK-41758](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-41758%20-%20Split-the-11-085-line-media-controller-by-cluster.md) | Split the 11,085-line media controller by cluster |
| [TASK-41759](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-41759%20-%20Media-tests-call-151-unbound-LibraryMediaController-methods-on-fakes-and-no-ratchet.md) | Media tests call 151 unbound LibraryMediaController methods on fakes, and no ratchet holds the count |
| [TASK-41760](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-41760%20-%20library_screen.py-keeps-12-imports-that-the-media-body-moves-left-unused.md) | library_screen.py keeps 12 imports that the media body moves left unused |
| [TASK-41960](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-41960%20-%20Console-internals-decomposition-six-remaining-reds-and-setup-state-that-varies-between-run.md) | Console internals decomposition: six remaining reds and setup state that varies between runs |
| [TASK-42254](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-42254%20-%20ConsoleChatController.shutdown-stops-early-when-_finish_begin_shutdown-raises-and-swallows-CancelledError-around-its-task-awaits.md) | ConsoleChatController.shutdown stops early when _finish_begin_shutdown raises and swallows CancelledError around its task awaits |
| [TASK-43109](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-43109%20-%20A-cancelled-TTS-stream-close-hides-a-later-cleanup-failure.md) | A cancelled TTS stream close hides a later cleanup failure |
| [TASK-43114](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-43114%20-%20A-backup-blocked-by-unsaved-work-does-not-say-what-to-save.md) | A backup blocked by unsaved work does not say what to save |
| [TASK-43115](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-43115%20-%20A-visited-screen-may-block-backups-for-the-rest-of-the-session.md) | A visited screen may block backups for the rest of the session |
| [TASK-43116](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-43116%20-%20The-backup-check-does-not-see-a-dialog-with-typed-text-over-Library-Personas-or-Speech.md) | The backup check does not see a dialog with typed text over Library, Personas or Speech |
| [TASK-43118](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-43118%20-%20Leaving-Settings-drops-some-edits-without-asking.md) | Leaving Settings drops some edits without asking |

### Completed work to preserve (30)

| Record | Scope at the reviewed commit |
|---|---|
| [TASK-1378.1](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-1378.1%20-%20Settings-categories-render-and-save-through-a-per-category-panel-registry-Network-first.md) | Settings categories render and save through a per-category panel registry, Network first |
| [TASK-1378.2](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-1378.2%20-%20Providers-Models-renders-and-saves-through-the-settings-panel-registry.md) | Providers & Models renders and saves through the settings panel registry |
| [TASK-22223](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-22223%20-%20Config-load-must-not-import-feature-packages-media-reader-normalizer-layering.md) | Config load must not import feature packages (media-reader normalizer layering) |
| [TASK-23144](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-23144%20-%20Bare%20ChatScreen%20shells%20miss%20the%20Library-activity%20controller%20and%2046%20tests%20die%20in%20setup.md) | Bare ChatScreen shells miss the Library-activity controller and 46 tests die in setup |
| [TASK-28029](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-28029%20-%20Fix-console_view_hooks-crash-on-pre-wiring-screens-13-red-tests.md) | Fix console_view_hooks crash on pre-wiring screens (13 red tests) |
| [TASK-36941](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36941%20-%20Work-stream-defects-surfaced-by-the-2026-10-25-architecture-review.md) | Work stream: defects surfaced by the 2026-10-25 architecture review |
| [TASK-36942](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36942%20-%20Work-stream-architecture-guardrails-that-stop-silent-structural-decay.md) | Work stream: architecture guardrails that stop silent structural decay |
| [TASK-36943](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36943%20-%20Work-stream-architecture-records-match-the-code.md) | Work stream: architecture records match the code |
| [TASK-36944](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36944%20-%20Work-stream-dependency-direction-between-Chat-Agents-LLM-Calls-and-the-UI.md) | Work stream: dependency direction between Chat, Agents, LLM_Calls and the UI |
| [TASK-36945](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36945%20-%20Work-stream-config.py-loads-merges-and-saves-settings-and-does-nothing-else.md) | Work stream: config.py loads, merges and saves settings and does nothing else |
| [TASK-36946](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36946%20-%20Work-stream-provider-wiring-derived-from-the-provider-registry.md) | Work stream: provider wiring derived from the provider registry |
| [TASK-36947.2](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36947.2%20-%20Application-services-are-built-once-into-a-typed-bundle.md) | Application services are built once into a typed bundle |
| [TASK-36947.3](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36947.3%20-%20RAG-scope-and-evidence-functions-live-in-RAG-Search-and-receive-their-services.md) | RAG scope and evidence functions live in RAG_Search and receive their services |
| [TASK-36947.4.1](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36947.4.1%20-%20Console-tests-reach-the-controller-s-app-through-one-shared-helper.md) | Console tests reach the controller's app through one shared helper |
| [TASK-36947.5](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36947.5%20-%20ConsoleRuntime-gets-hook-review-state-without-reading-screens-private-fields.md) | ConsoleRuntime gets hook-review state without reading screens' private fields |
| [TASK-36947.6](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36947.6%20-%20config.py-exposes-no-database-instances.md) | config.py exposes no database instances |
| [TASK-36947.7](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36947.7%20-%20The-MCP-server-mobile-service-and-RAG-backfill-open-profile-databases-through-the-shared-factory.md) | The MCP server, mobile service and RAG backfill open profile databases through the shared factory |
| [TASK-36948](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36948%20-%20Work-stream-backup-participants-are-declared-by-their-owners.md) | Work stream: backup participants are declared by their owners |
| [TASK-36948.3](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36948.3%20-%20Screens-report-their-own-unsaved-editor-state-ChatScreen-first.md) | Screens report their own unsaved-editor state, ChatScreen first |
| [TASK-36949](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36949%20-%20Work-stream-CharactersRAGDB-split-by-aggregate.md) | Work stream: CharactersRAGDB split by aggregate |
| [TASK-36950](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36950%20-%20Work-stream-agent-loop-decomposition.md) | Work stream: agent loop decomposition |
| [TASK-36952](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36952%20-%20Work-stream-Library-screen-Phase-A2-controllers-without-the-screen.md) | Work stream: Library screen Phase A2 — controllers without the screen |
| [TASK-36952.4](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36952.4%20-%20The-media-controller-is-built-on-a-stand-in-host-and-tested-directly.md) | The media controller is built on a stand-in host and tested directly |
| [TASK-36953](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36953%20-%20Work-stream-module-boundaries-for-the-server-client-and-misfiled-packages.md) | Work stream: module boundaries for the server client and misfiled packages |
| [TASK-36953.1](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-36953.1%20-%20Server-services-depend-on-narrow-client-protocols.md) | Server services depend on narrow client protocols |
| [TASK-38600](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-38600%20-%20Add-ruff-lint-gate-to-CI-and-clear-unused-import-debt.md) | Add ruff lint gate to CI and clear unused-import debt |
| [TASK-41757](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-41757%20-%20The-media-controller-still-takes-43-LibraryScreen-method-callbacks-for-shell-review-set.md) | The media controller still takes 43 LibraryScreen method callbacks for shell, review-set, Notes and workspace behaviour |
| [TASK-43107](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-43107%20-%20The-last-services-that-ADR-250-lists-as-holding-the-app-take-narrow-callables.md) | The last services that ADR-250 lists as holding the app take narrow callables |
| [TASK-44146](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-44146%20-%20Give-keyword-backed-RAG-answers-matched-text-from-media-and-conversations.md) | Give keyword-backed RAG answers matched text from media and conversations |
| [TASK-45706](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/tasks/task-45706%20-%20Add-ratcheted-static-type-checking-gate-to-CI.md) | Add ratcheted static type-checking gate to CI |

### Work on PR branches

- [#4343](https://github.com/rmusser01/tldw_chatbook/pull/4343) already implements the scope of TASK-36947.4.2 on a branch. The task on dev still says To Do. Assess that patch before starting the next host slice.
- [Draft #4208](https://github.com/rmusser01/tldw_chatbook/pull/4208) carries TASK-45705 for Ruff suppression and per-file checks. [#4357](https://github.com/rmusser01/tldw_chatbook/pull/4357) carries TASK-48349 for a Logs host service. Neither task file was on the reviewed dev tree. Do not allocate those IDs or assume those changes have landed.

### Decisions governing the work

| Decision | Source |
|---|---|
| [ADR-024](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/decisions/024-rag-citation-provenance-and-source-resolution.md) | RAG citation provenance and source resolution |
| [ADR-036](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/decisions/036-application-service-composition-lifecycle.md) | Application service composition lifecycle |
| [ADR-097](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/decisions/097-boot-budget-ratchets.md) | Boot budget ratchets |
| [ADR-126](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/decisions/126-complete-local-backup-and-recovery.md) | Complete local backup and recovery |
| [ADR-179](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/decisions/179-generic-hosted-provider-engine-and-preset-registry.md) | Generic hosted provider engine and preset registry |
| [ADR-230](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/decisions/230-console-send-preparation-and-io-ownership.md) | Console send preparation and I/O ownership |
| [ADR-250](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/decisions/250-application-services-bundle.md) | Application services bundle |
| [ADR-303](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/decisions/303-settings-commit-models-three-honestly-labeled.md) | Three commit models for Settings |
| [ADR-336](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/decisions/336-console-turn-lifetime-and-navigation-boundary.md) | Console turn lifetime and navigation boundary |
| [ADR-345](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/decisions/345-console-run-hooks.md) | Console run hooks |
| [ADR-355](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/decisions/355-ruff-lint-gate.md) | Ruff lint gate |
| [ADR-385](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md) | Ratatui terminal client, host process and terminal handoff |
| [ADR-429](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/backlog/decisions/429-static-typecheck-gate.md) | Static type checking with mypy |

## Upward imports by source

Source of truth is the [layer allowlist](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/Tests/Architecture/layer_direction_allowlist.tsv) and its [test](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/Tests/Architecture/test_layer_direction.py). Each row below groups all targets for one source. The labels top and lazy distinguish module-level and function-level imports. Count each source/target/kind combination once. Use the linked source to locate the actual symbol before assigning an owner.

### Domain (36 rows)

| Source module | Top-level targets | Lazy targets |
|---|---|---|
| [`Backup_Recovery.unsaved_editors`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Backup_Recovery/unsaved_editors.py) | — | `UI.Screens.library_screen`<br>`Widgets.Persona_Widgets.personas_state` |
| [`Chat.console_runtime`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Chat/console_runtime.py) | — | `Event_Handlers.Chat_Events.chat_rag_events`<br>`Widgets.Console.console_hooks_review_modal` |
| [`Petdex.review`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Petdex/review.py) | — | `Widgets.Persona_Widgets.petdex_import_review`<br>`Widgets.enhanced_file_picker` |
| [`Backup_Recovery.async_file_participants`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Backup_Recovery/async_file_participants.py) | — | `Event_Handlers.note_ingest_events` |
| [`Backup_Recovery.launcher`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Backup_Recovery/launcher.py) | — | `UI.Screens.backup_restore_screen` |
| [`Backup_Recovery.raw_participants`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Backup_Recovery/raw_participants.py) | — | `Widgets.emoji_picker` |
| [`Backup_Recovery.staging`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Backup_Recovery/staging.py) | — | `Widgets.Tamagotchi.recovery` |
| [`Backup_Recovery.visual_identity_participants`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Backup_Recovery/visual_identity_participants.py) | — | `UI.Screens.personas_screen` |
| [`Canvas.web_auth`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Canvas/web_auth.py) | `Web_Server.session_store` | — |
| [`Chat.attachment_core`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Chat/attachment_core.py) | — | `Event_Handlers.Chat_Events.chat_image_events` |
| [`Chat.console_chat_controller`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Chat/console_chat_controller.py) | `UI.Views.RAGSearch.search_handoff` | — |
| [`Chat.console_chat_fork`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Chat/console_chat_fork.py) | `Event_Handlers.Chat_Events.chat_image_events` | — |
| [`Chat.console_configuration_preparation`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Chat/console_configuration_preparation.py) | — | `UI.Console_Modules.turn_admission` |
| [`Chat.console_conversation_hydration`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Chat/console_conversation_hydration.py) | — | `UI.Console_Modules.message` |
| [`Chat.console_fleet_attention`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Chat/console_fleet_attention.py) | — | `UI.Navigation.pending_handoff_store` |
| [`Chat.console_interrupt_rounds`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Chat/console_interrupt_rounds.py) | — | `UI.Navigation.main_navigation` |
| [`Chat.console_library_preparation`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Chat/console_library_preparation.py) | `UI.Views.RAGSearch.search_handoff` | — |
| [`Chat.console_speculative_voice_session`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Chat/console_speculative_voice_session.py) | — | `Widgets.Console` |
| [`Chat.console_voice_process`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Chat/console_voice_process.py) | — | `Widgets.Console` |
| [`Home.dashboard_state`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Home/dashboard_state.py) | `UI.Navigation.shell_destinations` | — |
| [`LLM_Management.snapshot_admission`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/LLM_Management/snapshot_admission.py) | `Event_Handlers.LLM_Management_Events.server_lifecycle` | — |
| [`LLM_Management.snapshot_models`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/LLM_Management/snapshot_models.py) | `Event_Handlers.LLM_Management_Events.server_lifecycle` | — |
| [`LLM_Management.snapshot_service`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/LLM_Management/snapshot_service.py) | `Event_Handlers.LLM_Management_Events.server_lifecycle` | — |
| [`Library.library_browse_location`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Library/library_browse_location.py) | — | `Widgets.enhanced_file_picker` |
| [`Library.library_local_rag_search_service`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Library/library_local_rag_search_service.py) | `UI.destination_recovery` | — |
| [`Library.library_prompts_state`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Library/library_prompts_state.py) | `Widgets.Prompts.prompt_block_editor_state` | — |
| [`Library.library_rag_answer_service`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Library/library_rag_answer_service.py) | `UI.Views.RAGSearch.search_handoff` | — |
| [`Library.library_rag_service`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Library/library_rag_service.py) | `UI.destination_recovery` | — |
| [`Personal_Context.interview_launch`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Personal_Context/interview_launch.py) | — | `UI.Screens.profile_interview_screen` |
| [`Prompt_Management.prompt_improvement_models`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Prompt_Management/prompt_improvement_models.py) | `Widgets.Console.console_composer_bar` | — |
| [`Scheduling.events`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Scheduling/events.py) | `Widgets.detail_value_row` | — |
| [`Workspaces.conversation_browser_state`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Workspaces/conversation_browser_state.py) | — | `Widgets.glyph_fallback` |
| [`__main__`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/__main__.py) | `cli` | — |

### Database (66 rows)

| Source module | Top-level targets | Lazy targets |
|---|---|---|
| [`DB.private_sqlite`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/private_sqlite.py) | — | `Backup_Recovery.admission`<br>`Backup_Recovery.bootstrap`<br>`Backup_Recovery.participants`<br>`Backup_Recovery.sqlite_validation`<br>`Backup_Recovery.storage_admission`<br>`TTS.profile_errors`<br>`TTS.profile_migration_journal`<br>`TTS.profile_migration_namespace` |
| [`DB.ChaChaNotes_DB`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/ChaChaNotes_DB.py) | `Backup_Recovery.participants` | `Backup_Recovery.participants`<br>`Character_Chat.portrait_performance`<br>`Library.library_artifacts_state`<br>`Provider_Contract.provider_continuation`<br>`Provider_Contract.thinking_blocks`<br>`model_capabilities` |
| [`DB.Subscriptions_DB`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/Subscriptions_DB.py) | `Backup_Recovery.participants` | `Library.library_artifacts_state`<br>`Subscriptions.item_persist`<br>`Subscriptions.noise_defaults`<br>`Subscriptions.watchlist_item_page` |
| [`DB.Client_Media_DB_v2`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/Client_Media_DB_v2.py) | `Backup_Recovery.participants`<br>`STT.persistence` | `Backup_Recovery.participants`<br>`Chunking._template_conversion` |
| [`DB.Library_Ingest_Jobs_DB`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/Library_Ingest_Jobs_DB.py) | `Backup_Recovery.participants`<br>`Research_Workspace.source_operations`<br>`STT.persistence` | `Backup_Recovery.participants` |
| [`DB.Workspace_Project_Index_DB`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/Workspace_Project_Index_DB.py) | — | `Backup_Recovery.activation`<br>`Backup_Recovery.bootstrap`<br>`Backup_Recovery.participants`<br>`RAG_Search.chunking_service` |
| [`DB.portrait_region_settings`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/portrait_region_settings.py) | `Character_Chat.portrait_compositing`<br>`Character_Chat.portrait_performance` | `Character_Chat.portrait_performance`<br>`Character_Chat.portrait_performance_authoring` |
| [`DB.AgentRuns_DB`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/AgentRuns_DB.py) | `Agents.run_log`<br>`Backup_Recovery.participants`<br>`Provider_Contract.sampling_params` | — |
| [`DB.Chunking_Lab_DB`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/Chunking_Lab_DB.py) | `Chunking.lab_recovery`<br>`Chunking.lab_state` | — |
| [`DB.Evals_DB`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/Evals_DB.py) | `Backup_Recovery.participants`<br>`Backup_Recovery.profile_paths` | — |
| [`DB.Prompts_DB`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/Prompts_DB.py) | `Backup_Recovery.participants` | `Backup_Recovery.participants` |
| [`DB.automatic_work`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/automatic_work.py) | `Agents.automatic_work_budget` | `Agents.run_log` |
| [`DB.fleet_progress_repository`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/fleet_progress_repository.py) | `Agents.fleet_messages`<br>`Backup_Recovery.participants` | — |
| [`DB.private_sqlite_helper`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/private_sqlite_helper.py) | — | `TTS.profile_errors`<br>`TTS.profile_sqlite_proof` |
| [`DB.recovery_sqlite`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/recovery_sqlite.py) | — | `Backup_Recovery.admission`<br>`Backup_Recovery.sqlite_validation` |
| [`DB.Dreams_DB`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/Dreams_DB.py) | `Backup_Recovery.participants` | — |
| [`DB.Guardian_DB`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/Guardian_DB.py) | `Backup_Recovery.participants` | — |
| [`DB.Library_Collections_DB`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/Library_Collections_DB.py) | `Backup_Recovery.participants` | — |
| [`DB.VisualIdentity_DB`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/VisualIdentity_DB.py) | `Backup_Recovery.visual_identity_participants` | — |
| [`DB.base_db`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/base_db.py) | — | `Backup_Recovery.participants` |
| [`DB.character_conversation_search`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/character_conversation_search.py) | `Character_Chat.character_conversation_navigation` | — |
| [`DB.goal_runs`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/goal_runs.py) | — | `Agents.goal_iteration` |
| [`DB.mobile_preview_lineage`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/mobile_preview_lineage.py) | `Backup_Recovery.profile_paths` | — |
| [`DB.recovery_core`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/recovery_core.py) | `Backup_Recovery.core_adapters` | — |
| [`DB.recovery_goal_schema`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/recovery_goal_schema.py) | — | `Backup_Recovery.sqlite_validation` |
| [`DB.recovery_operations`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/recovery_operations.py) | — | `Backup_Recovery.sqlite_adapters` |
| [`DB.recovery_response_rules`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/recovery_response_rules.py) | — | `Backup_Recovery.sqlite_validation` |
| [`DB.store_kernel`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/DB/store_kernel.py) | `Backup_Recovery.participants` | — |

### Kernel (46 rows)

| Source module | Top-level targets | Lazy targets |
|---|---|---|
| [`config`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/config.py) | `Backup_Recovery.bootstrap`<br>`Backup_Recovery.config_participants`<br>`Backup_Recovery.isolated_restore`<br>`Backup_Recovery.profile_paths`<br>`Backup_Recovery.storage_admission`<br>`provider_registry` | `Backup_Recovery.config_binding`<br>`Backup_Recovery.profile_open`<br>`Backup_Recovery.raw_participants`<br>`Backup_Recovery.storage_admission`<br>`Character_Chat.builtin_pixel_migu`<br>`Character_Chat.visual_identity`<br>`Chat.console_roleplay_identity`<br>`DB.ChaChaNotes_DB`<br>`MCP.credential_bindings` |
| [`Third_Party.textual_fspicker.base_dialog`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Third_Party/textual_fspicker/base_dialog.py) | `Widgets.modal_dismissal` | `Library.library_browse_location`<br>`Widgets.enhanced_file_picker` |
| [`Utils.file_handlers`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Utils/file_handlers.py) | — | `Chat.attachment_core`<br>`Event_Handlers.Chat_Events.chat_image_events`<br>`Local_Ingestion.local_file_ingestion` |
| [`runtime_policy.server_parity_state`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/runtime_policy/server_parity_state.py) | `Notifications.client_notifications_db`<br>`Notifications.event_state_repository`<br>`Sync_Interop.sync_state_repository` | — |
| [`Utils.db_upgrade_notice`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Utils/db_upgrade_notice.py) | `DB.private_sqlite` | `DB.ChaChaNotes_DB` |
| [`Utils.sensitive_paths`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Utils/sensitive_paths.py) | — | `Skills_Interop.local_skills_service`<br>`Skills_Interop.skill_trust_store` |
| [`Utils.widget_helpers`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Utils/widget_helpers.py) | `TTS.omnivoice_artifact_catalog` | `Library.ingest_capabilities` |
| [`runtime_policy.bootstrap`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/runtime_policy/bootstrap.py) | — | `Chatbooks.server_chatbook_service`<br>`tldw_api` |
| [`runtime_policy.recovery`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/runtime_policy/recovery.py) | `Backup_Recovery.models`<br>`Backup_Recovery.recovery_files` | — |
| [`runtime_policy.server_context`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/runtime_policy/server_context.py) | `MCP.server_target_store`<br>`MCP.unified_control_models` | — |
| [`runtime_policy.source_state`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/runtime_policy/source_state.py) | `Backup_Recovery.config_participants`<br>`Backup_Recovery.raw_participants` | — |
| [`Third_Party.textual_fspicker.parts.progressive_directory_navigation`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Third_Party/textual_fspicker/parts/progressive_directory_navigation.py) | — | `Notes.note_import_discovery` |
| [`Utils.Splash_Screens`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Utils/Splash_Screens/__init__.py) | `UI.Splash_Screens` | — |
| [`Utils.custom_tokenizers`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Utils/custom_tokenizers.py) | `Chat.custom_tokenizers` | — |
| [`Utils.db_status_manager`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Utils/db_status_manager.py) | — | `Backup_Recovery.bootstrap` |
| [`Utils.launch_options`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Utils/launch_options.py) | `Backup_Recovery.profile_paths` | — |
| [`Utils.private_paths`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Utils/private_paths.py) | — | `Backup_Recovery.storage_admission` |
| [`Utils.token_counter`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Utils/token_counter.py) | — | `model_capabilities` |
| [`runtime_policy.enforcement`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/runtime_policy/enforcement.py) | — | `tldw_api.exceptions` |

## Agents and provider imports

The [peer dependency test](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/Tests/Architecture/test_agents_chat_boundary.py) freezes these pairs. It also checks private-name use. Remove a row only after the last dependency is gone. Build a current importer list for the specific symbol before each move.

| Importer | Target under Chat | Dependency |
|---|---|---|
| [`Agents.agent_models`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Agents/agent_models.py) | `console_provider_support` | readiness keys table |
| [`Agents.agent_request_execution`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Agents/agent_request_execution.py) | `console_prepared_request` | PreparedProviderRequest type |
| [`Agents.agent_request_execution`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Agents/agent_request_execution.py) | `console_thinking_capture` | CALL_THINKING_KEY constant |
| [`Agents.agent_routing`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Agents/agent_routing.py) | `console_provider_endpoints` | effective endpoint lookup |
| [`Agents.agent_routing`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Agents/agent_routing.py) | `console_provider_gateway` | custom endpoint engine swap |
| [`Agents.agent_routing`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Agents/agent_routing.py) | `console_provider_support` | provider identity resolution |
| [`Agents.agent_routing`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Agents/agent_routing.py) | `console_session_settings` | default settings and custom-endpoint key readiness |
| [`Agents.agent_service`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Agents/agent_service.py) | `console_history_budget` | history pruning and token counting |
| [`Agents.agent_service`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Agents/agent_service.py) | `console_project_instructions` | EPHEMERAL_ORIGIN_KEY re-export |
| [`Agents.agent_service`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Agents/agent_service.py) | `console_provider_support` | generation request keys |
| [`Agents.agent_service`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Agents/agent_service.py) | `console_trace_service` | TraceCallPersistenceError |
| [`Agents.automatic_work_runtime`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Agents/automatic_work_runtime.py) | `console_goal_runs` | GoalIterationAuthorization |
| [`Agents.code_review_history`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Agents/code_review_history.py) | `console_prepared_request` | resolve_request_capacity |
| [`Agents.code_review_store`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Agents/code_review_store.py) | `console_scratch_space` | scratch space manager |
| [`Agents.first_request_window`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Agents/first_request_window.py) | `console_prepared_request` | request_safety_margin_tokens |
| [`Agents.library_tool_provider`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Agents/library_tool_provider.py) | `console_library_policy` | ConsoleAssistantLibraryAccess |
| [`Agents.local_tool_provider`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Agents/local_tool_provider.py) | `console_project_instructions` | fingerprint_canonical_locator |
| [`Agents.run_log_eviction`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Agents/run_log_eviction.py) | `console_history_budget` | window bounding and token counting |
| [`Agents.tool_catalog`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Agents/tool_catalog.py) | `console_ephemeral` | tool blocked-reason helpers |
| [`Agents.tool_catalog`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/Agents/tool_catalog.py) | `console_library_policy` | ConsoleAssistantLibraryAccess |
| [`LLM_Calls.deepseek`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/LLM_Calls/deepseek.py) | `console_provider_endpoints` | builtin_provider_endpoint |
| [`LLM_Calls.groq`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/LLM_Calls/groq.py) | `console_provider_endpoints` | builtin_provider_endpoint |
| [`LLM_Calls.mistral`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/LLM_Calls/mistral.py) | `console_provider_endpoints` | builtin_provider_endpoint |
| [`LLM_Calls.openrouter`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/LLM_Calls/openrouter.py) | `console_provider_endpoints` | builtin_provider_endpoint |
| [`LLM_Calls.LLM_API_Calls`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/LLM_Calls/LLM_API_Calls.py) | `console_prepared_request` | ConsoleCacheBoundary |
| [`LLM_Calls.LLM_API_Calls`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/LLM_Calls/LLM_API_Calls.py) | `console_project_instructions` | EPHEMERAL_ORIGIN_KEY re-export |
| [`LLM_Calls.LLM_API_Calls`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/LLM_Calls/LLM_API_Calls.py) | `console_provider_endpoints` | builtin_provider_endpoint |
| [`LLM_Calls.LLM_API_Calls_Local`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/LLM_Calls/LLM_API_Calls_Local.py) | `console_provider_gateway` | normalize_llamacpp_base_url |
| [`LLM_Calls.LLM_API_Calls_Local`](https://github.com/rmusser01/tldw_chatbook/blob/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7/tldw_chatbook/LLM_Calls/LLM_API_Calls_Local.py) | `console_provider_support` | local thinking payload fields |

## Reproduction

Run these steps from a clean copy of the revision being assessed. Use Python 3.12 and the same environment for base and head. Capture any parse failures explicitly. Do not compare counts if the source sets differ unexpectedly.

```powershell
git rev-parse HEAD
git ls-remote origin refs/heads/dev
git log --first-parent -n 100 --format="@@%h %cs" --name-only --diff-merges=first-parent --no-renames
gh pr list --base dev --state open --limit 500 --json number,title,headRefName,files
$review = "Docs/QA/architecture-review-2026-10-25/scripts"
$graph = Join-Path ([IO.Path]::GetTempPath()) ("chatbook-graph-" + [guid]::NewGuid() + ".json")
python "$review/graph.py" . $graph
python "$review/analyze.py" $graph all
python "$review/classes.py" $graph funcs
python "$review/classes.py" $graph classes
python -m pytest -q Tests/Architecture/test_layer_direction.py Tests/Architecture/test_agents_chat_boundary.py Tests/Architecture/test_module_size_ratchet.py Tests/Architecture/test_screen_size_ratchet.py Tests/Architecture/test_library_modules_size_ratchet.py
```

For the dependency comparison, read the **executable (top+lazy)** line. The all-kinds graph also includes type-only imports. The AST graph follows ordinary imports and cannot infer all dynamic or conditional runtime paths. The layer test also detects certain literal import calls and treats `app_services.py` separately. Use that test's allowlist for layer totals. The historic `layers.py` counts imported names, which is a different measure.

For the physical size and handler census, use this standard-library snippet from the same root. It also prints every function over 500 lines so the next PR can be chosen from the current tree.

```python
import ast
from collections import Counter
from pathlib import Path

counts = Counter()
long_functions = []
for path in sorted(Path("tldw_chatbook").rglob("*.py")):
    if "__pycache__" in path.parts:
        continue
    source = path.read_text(encoding="utf-8")
    counts["files"] += 1
    counts["lines"] += len(source.splitlines())
    for node in ast.walk(ast.parse(source, filename=str(path))):
        if isinstance(node, ast.ClassDef):
            counts["classes"] += 1
            counts["classes_over_2000"] += node.end_lineno - node.lineno + 1 > 2000
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            counts["functions"] += 1
            span = node.end_lineno - node.lineno + 1
            if span > 500:
                long_functions.append((span, str(path), node.lineno, node.name))
            if not node.name.startswith("_"):
                a = node.args
                args = [*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg]
                counts["public"] += 1
                counts["annotated"] += node.returns is not None and all(
                    arg.annotation is not None for arg in args
                    if arg and arg.arg not in ("self", "cls")
                )
        if isinstance(node, ast.ExceptHandler) and isinstance(node.type, ast.Name):
            if node.type.id == "Exception":
                counts["broad"] += 1
                counts["pass_only"] += len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
print(counts, len(long_functions))
for row in sorted(long_functions, reverse=True):
    print(*row)
```

For each PR, preserve the old and new names in a small ownership record. Record the source and destination methods together, the before/after graph pairs, proof of which path executed, the failing negative control, the passing command, any retained consumer, and the rollback commit. An existing failed check needs a paired base result and an owner. Do not treat the absence of an import edge as proof that a callback stopped retaining the old object.
