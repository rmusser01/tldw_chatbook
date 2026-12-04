---
id: TASK-44532
title: Skip human approval for ordinary tools the current Console run cannot use
status: Done
created_date: 2026-12-02 18:23
priority: medium
references:
- tldw_chatbook/Agents/agent_runtime.py
- tldw_chatbook/Agents/agent_service.py
- tldw_chatbook/Agents/agent_request_execution.py
- tldw_chatbook/Chat/console_local_review_hook.py
- Tests/UI/test_console_character_tools_mounted_uat.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:59
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding CX-04 on b2ecb269f0b01355e40ff65c99afedf8fa561491.

Without an active hooks-v2 run, an ordinary tool proposal names a registered approval-required tool outside the turn's allowed/disclosed set. In the mounted light-profile fixture, the provider proposed character_save after discovery rejected all three character tools. The Console asks the user to review an action the turn cannot perform and can wait indefinitely for a decision. This wastes a decision and delays the real refusal. No unauthorized execution was observed.

Reached through ConsoleAgentBridge supplies a local review hook to AgentService. AgentRuntime calls review_tool_calls before the ordinary provider invocation.. Affected code is _phase_review / prepare_hook_call / _make_invoke_tool / build_local_review_hook.

Evidence (measured). The supplied private-profile run shows three offered tools, failed character tool loading, blocked search, and a pending character_save approval carrying one decision (surf-recheck-11.log). console-mounted-followup-controls.py recorded one review callback for an eligible dummy catalog read and one identical callback for the same excluded dummy read. Both callbacks declined and the fake provider executed zero operations. agent_runtime.py:3360/3400 filters hook and scope refusals before review, agent_service.py:6740 installs the earlier availability check only when hook_run exists, and agent_request_execution.py:641 checks ordinary eligibility at invocation. console_local_review_hook.py:64-80 forms the user prompt from the provider's pending gate.

Smallest improvement. Apply the existing run allow-list, disclosure and registry eligibility decision before constructing an ordinary catalog approval batch, in both hooked and unhooked paths. Preserve the existing dispatch-time recheck. Small cross-layer change plus paired allow/exclude controls.

Related work. Searched active and completed tasks in backlog/tasks, archive, drafts, previous audit and current mappings by _phase_review, _tool_availability_refusal, unoffered/undisclosed tool approvals and review before availability. Open TASK-34100.5.3.3 covers dispatch of the runtime's unoffered discovery/run-log tools, not the ordinary catalog's spurious human approval. Done TASK-37146 / ADR-252 installs a pre-review refusal specifically for hooked calls. Done TASK-33620.1.12 covers emergency-stop-held calls. TASK-33082 concerns per-row authorization after review.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With hooks disabled, a proposal outside the run's allow-list produces the native blocked/not-started result, zero approval cards, zero approval-store mutations, and zero provider calls.
- [x] #2 For an allowed but unloaded tool, the existing reload guidance is returned without asking for human approval. A loaded, approval-required sibling still raises its normal single decision.
- [x] #3 Focused native and fenced cases preserve existing hooks-v2 and ordinary dispatch behavior.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace review and dispatch across ordinary and hooks-v2 paths; reproduce missed allow-list/disclosure admission before approval with native and fence controls.
2. Reuse registry and run ownership before building review cards and retain final dispatch checks.
3. Verify approved siblings, reload guidance, no decision side effects and actual dispatch counts.
ADR required: no
ADR path: N/A
Reason: restore existing catalog and disclosure eligibility for ordinary review under the current tool permission and hooks-v2 boundaries.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Ordinary review now uses the established registry, run allow-list and disclosed-schema checks before requesting a human decision. Hooks-v2 preparation and the final dispatch check retain their scope. In both native and fenced controls, excluded and unloaded tools returned blocked/not_started with the appropriate result, produced zero review decisions and zero invocations, and the loaded sibling received one real review callback and invocation. All 211 targeted AgentService and hooks-v2 pipeline tests passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
