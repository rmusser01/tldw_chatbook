---
id: TASK-38575
title: 'Per-model compaction thresholds'
status: Done
assignee: []
created_date: '2026-10-18 17:40'
updated_date: '2026-11-02 06:35'
labels:
  - console
  - context
  - parity
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Close the layer half of hermes-parity gap D1: trigger/target compaction ratios are
global today even though sensible values differ by model class (huge-window models
tolerate later triggers because compaction is lossy; tiny-window models want
earlier ones). Adds a `[console] compaction_model_thresholds` map resolving
conversation > global > per-model > app, with per-entry validation isolation so
one bad entry never reverts the config's other global overrides. Governing ADR-367.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 `[console] compaction_model_thresholds` parses with per-entry isolation: an invalid entry is dropped with a logged warning, and the remaining global overrides (budget mode, failure behavior, other ratios) stay effective
- [x] #2 Resolution order is conversation > global > per-model > app for trigger/target ratios only; the layer never disables compaction and never overrides conversation/global values
- [x] #3 Keys match the bare model id and the provider/model form, case-insensitively after whitespace strip; send-path resolve sites apply the layer, model-less preview surfaces skip it
- [x] #4 Existing preview surfaces (Settings Context & memory, Console context controls) render a "per-model thresholds may apply on send" note when the map is non-empty
- [x] #5 The map is global-scope only — never a `ConsoleContextPolicyOverrides` field, never persisted per-conversation; registered under `_FREEFORM_CONFIG_PREFIXES`
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/237-console-compaction-automatic-default.md
Reason: extends ADR-052's resolution chain with a new precedence layer (recorded in ADR-367 decision 6).

Executed from the plan: `Docs/superpowers/plans/2026-10-18-console-compaction-automatic-default.md`
(Task 2). Spec: `Docs/superpowers/specs/2026-10-18-console-compaction-automatic-default-design.md`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

- **Approach.** Added a leaf per-model ratio layer exactly as ADR-367 decision 3 rules: a standalone parser (`parse_compaction_model_thresholds`) with per-entry validation isolation (each entry passes `_validate_ratio` + `_validate_hysteresis`; an invalid entry is dropped with a `logger.warning`, never raised through the shared policy parse), a frozen `ModelCompactionThreshold(trigger_ratio, target_ratio)` dataclass, and one optional precedence layer in `merge_context_policy`/`resolve_context_policy` (`model_ratio_layer` sits after conversation/global and before app defaults, and only adjusts the two ratio fields). Keys normalize via strip+casefold and are tried in order over `model_keys` (send path passes the bare model id then `provider/model`).
- **Config.** Template key `compaction_model_thresholds = {}` (inline-table style, mirroring `reasoning_history_overrides`) directly after `compaction_mode`; registered as `("console", "compaction_model_thresholds")` under `_FREEFORM_CONFIG_PREFIXES` so user model keys never flag as unknown. The map is NOT a `ConsoleContextPolicyOverrides` field, NOT in the nine-key override reader, and NOT in the controller's policy keys tuple.
- **Send path.** Both `resolve_context_policy` call sites in `ConsoleCompactionPreflight` (stream preflight + `_assess_request_capacity_only`) now parse the map and pass `model_keys=(resolution.model, f"{resolution.provider}/{resolution.model}")`. The raw value is threaded from the controller constructor as a new injected accessor `read_controller__compaction_model_thresholds` (the brief's "thread it from its caller" — neither site had a `[console]` mapping in scope), wired to `get_cli_setting("console", "compaction_model_thresholds", None)` — the canonical per-key read, not a second read path. A read failure degrades to no layer, matching the surrounding global-overrides tolerance.
- **Honesty note (AC #4).** Both preview-surface contracts produce the note when the map parses non-empty: `SettingsContextMemoryValues.model_thresholds_note` (set by `load_context_memory_values`, deliberately outside `CONTEXT_MEMORY_CONFIG_KEYS` so it never stages as a form value) and `ConsoleContextControlState.model_thresholds_note` (from a new optional `console_config` param on `build_console_context_control_state`; `build_console_context_cost_state` appends it to the compaction tooltip line unless mode is OFF). Copy: `Per-model thresholds may apply on send.` — plain label text, no new CSS/tokens. **Last mile (controller ruling on the Task 2 report, same branch):** the note is wired through to live rendering — a conditional help row after the Settings trigger/target inputs (`settings_screen.py`, existing `settings-detail-row` class) and a conditional row in the quick-settings modal's Compaction section (`console_settings_modal.py`, existing `console-settings-modal-row` class); `context_spend.py` feeds both builder call sites the live `[console]` mapping via a display-only helper reading the screen's fresh-config seam; the modal's draft-override rebuild passes the note through and its instance rebuild re-derives it from the modal's app config, so the cost-chip tooltip and modal rows keep it across edits.
- **Files.** `tldw_chatbook/Chat/console_context_policy.py`, `tldw_chatbook/config.py`, `tldw_chatbook/Chat/console_context_compaction.py`, `tldw_chatbook/Chat/console_chat_controller.py` (send-path threading only), `tldw_chatbook/UI/Screens/settings_context_memory.py`, `tldw_chatbook/Widgets/Console/console_context_controls.py`, `Tests/Chat/test_console_context_policy_model_thresholds.py` (new), note tests in `Tests/UI/test_settings_context_memory_controls.py` and `Tests/UI/test_console_context_controls.py`.
- **Tests.** TDD: RED (ImportError on `ModelCompactionThreshold`) → GREEN 5/5 on the new policy tests; note-visibility tests added per Step 8. Targeted run green apart from failures verified identical at base HEAD `08c349d551` in throwaway worktrees: 2 in `test_console_light_surface_context_meter.py` (light-set AssertionErrors), 3 in the Step 8 UI suites (2 RecoveryRequired + 1 `_nodes` AttributeError). `test_console_context_controls.py` has a pre-existing module-order RecoveryRequired poisoning on this machine (base: 36 setup errors; branch error set identical except the new note test joining its already-erroring neighbors — it passes standalone and in the Step 8 suites' context).
- **ADR check.** ADR-367 already governs (decisions 3 and 4); no new ADR needed.
- **Task hygiene note.** The `backlog` CLI is not installed in this environment; the task file was edited directly (frontmatter status + these notes), the documented git-plumbing fallback.
