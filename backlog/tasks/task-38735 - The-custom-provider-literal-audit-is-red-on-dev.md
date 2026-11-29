---
id: TASK-38735
title: "The custom-provider literal audit is red on dev"
status: In Progress
assignee:
- '@claude'
created_date: 2026-11-04 03:08
updated_date: '2026-11-28 20:43'
labels:
- follow-up
- architecture-review-2026-10-25
- providers
priority: medium
references:
- Tests/Chat/test_custom_openai_execution_keys_constant.py
- tldw_chatbook/Chat/provider_catalog.py
dependencies:
- TASK-36946.1
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On dev d204ddce70 (2026-11-03), `Tests/Chat/test_custom_openai_execution_keys_constant.py::test_no_bare_custom_literals_outside_the_audited_allowlist` fails on four files:
- Chat/provider_catalog.py has 3/1 unexpected literals. TASK-36946.1 added these: the `custom`/`custom_2` display overrides and the `custom-openai-api` slot derivation.
- Chat/provider_readiness.py has counts 2/1 against a pin of 1/1.
- LLM_Calls/Summarization_General_Lib.py has counts 2/2 against a pin of 1/1.
- Library/library_rag_answer_service.py has 1/1 unexpected literals.

The test was already red before the architecture-review Phase 2 merge, which hid the provider_catalog additions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each listed file names custom providers through the shared custom-execution-key constants, or has an audited allowlist row with a one-line reason
- [x] #2 The audit test passes on dev
- [ ] #3 The test file runs on a PR lane, or the task notes say why not
<!-- AC:END -->

## Implementation Plan

The four files the description names were fixed on dev between 11-14 and 11-17: each has an audited row with a reason. The audit is red again for a different file: `Chat/Chat_Functions.py` counts 4/3 against its pin of 3/2, because ce67bd176f (2026-11-24) listed `"custom-openai-api"` and `"custom-openai-api-2"` in `NATIVE_RULE_TIMEOUT_ENDPOINTS`.

1. Show the audit red at base (`Chat_Functions.py: literal counts 4/3 != pinned 3/2`).
2. `NATIVE_RULE_TIMEOUT_ENDPOINTS` is a custom-family membership set, so it takes `CUSTOM_OPENAI_EXECUTION_KEYS` instead of the two literals. `custom-hosted`, the constant's third key, already joins through `ENGINE_RECORDS`, so the set's members do not change. Pin that the set covers the constant in `test_membership_sites_consume_the_constant`.
3. Check that importing `console_provider_support` from `Chat_Functions` makes no import cycle; both modules are already loaded at boot.
4. AC#3: agents may not edit workflows, so the coordinator's lane-entry batch adds the whole file `Tests/Chat/test_custom_openai_execution_keys_constant.py` to a PR lane.

## Implementation Notes

The audit passes again. AC#3, the lane, is the coordinator's to add, so this task stays In Progress until that lands.

- **AC#1.** The four files the description names were fixed on dev by test-file commits 4856c1da58..216e21b9e1 (2026-11-14..17). At base cf788f548e each has an audited row with a one-line reason: `provider_catalog.py` (3,1), `provider_readiness.py` (2,1), `Summarization_General_Lib.py` (2,2) and `library_rag_answer_service.py` (1,1).
- **The red at base.** The red was a different file: `Chat/Chat_Functions.py` counted 4/3 against its pin of 3/2. ce67bd176f (2026-11-24) had listed `"custom-openai-api"` and `"custom-openai-api-2"` in `NATIVE_RULE_TIMEOUT_ENDPOINTS`. That set is custom-family membership, which the audit routes through the shared constant.
- **The fix.** `NATIVE_RULE_TIMEOUT_ENDPOINTS` now unions `CUSTOM_OPENAI_EXECUTION_KEYS` in place of the two literals.
  - The set's members are unchanged. A probe through run.sh printed the same 64 sorted members at base and head; `custom-hosted` was already a member through `ENGINE_RECORDS`.
  - `Chat_Functions` now imports `console_provider_support`. Both modules were already loaded at boot. Fresh-interpreter imports of `Chat_Functions`, `console_provider_support`, `provider_readiness` and `provider_catalog`, each one first, all succeed, so the new import makes no cycle.
- **Red/green.**
  - Audit at base: 1 failed, 4 passed (`Chat_Functions.py: literal counts 4/3 != pinned 3/2`). At head: 5 passed.
  - New pin: `test_membership_sites_consume_the_constant` now also asserts `CUSTOM_OPENAI_EXECUTION_KEYS <= NATIVE_RULE_TIMEOUT_ENDPOINTS`. With the union temporarily removed from the source, it failed on that assertion. It passed once the source was restored.
- **Covering tests (run.sh, `-n 4`).** The audit, `test_response_rules_transport.py`, `test_response_rules_semantic.py`, `test_custom_endpoint_engine_swap.py` and `test_chat_functions.py` gave 325 passed and 7 failed. The 7 are all in `test_chat_functions.py`, 6 of them on `RecoveryRequired`, and the same 7 fail at base. I did not unmask them; the set's members are shown identical above.
- **AC#3, not met here.** The file is in no PR lane: it is in neither `scripts/ui_pr_gate_census.txt` nor `.github/workflows/derived-artifacts.yml`. That is why it went red again unnoticed. Implementers may not edit workflows, so the whole-file lane entry `Tests/Chat/test_custom_openai_execution_keys_constant.py` goes to the coordinator's lane-entry batch, for example the "PR Fast Lane (architecture-review tests)" target list. Tick AC#3 and set this task Done when that lands.
- **Files:** `tldw_chatbook/Chat/Chat_Functions.py`, `Tests/Chat/test_custom_openai_execution_keys_constant.py`.
