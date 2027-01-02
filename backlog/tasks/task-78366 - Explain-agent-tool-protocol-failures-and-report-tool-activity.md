---
id: TASK-78366
title: Explain agent tool protocol failures and report tool activity
status: In Progress
assignee:
  - '@codex'
created_date: '2027-01-01T17:50:00Z'
labels:
  - console
  - agents
dependencies: []
documentation:
  - backlog/decisions/438-agent-tool-turn-diagnostics.md
references:
  - https://github.com/rmusser01/tldw_chatbook/issues/4711
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In #4711 a workspace inspection appears to finish after a progress message. Live local runs also hit parser and context limits. Make these outcomes distinguishable without guessing tool intent or exposing private data.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Offer actionable endpoint and model guidance for vLLM. Keep native tools opt-in and honor valid replies and approvals.
- [x] #2 Explicit parsing failures surface safely and avoid repeat attempts. No prose or malformed tool payload is executed.
- [x] #3 Retained bug reports distinguish tool protocol, finish reason and recognized call count without exporting provider bodies.
- [x] #4 Keep unverified window safeguards and use verified capacity when available. Explain context failures.
- [x] #5 Targeted regression tests and documentation cover the changed paths.
- [x] #6 The Console Behavior controls remain readable at 80×24 in both themes, as required by the Settings smoke test.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Pin the failure at provider, agent, report and context boundaries with targeted regressions.
2. Classify explicit parser failures, preserve the per-call terminal reason, and keep the existing native-tool and authorization gates.
3. Publish only bounded facts in existing diagnostic records. Distinguish a no-call workspace response from actual tool activity and explain context limits.
4. Verify against the neighboring suites and document endpoint setup and limitations.
5. Address the clipped speech notification label reported by the required Settings test. Retain its search terms and behavior.

ADR required: yes
ADR path: backlog/decisions/438-agent-tool-turn-diagnostics.md
Reason: The provider-to-agent and retained diagnostic contract adds closed metadata under ADR-358. ADR-253 still governs the input ceiling.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Implemented [ADR-438](../decisions/438-agent-tool-turn-diagnostics.md). The Console gateway and agent loop distinguish valid text, native and fenced calls, and explicitly unusable tool output. Malformed vLLM batches stop before dispatch. Normal text remains untouched. The active chat can explain a tool-free fenced reply when it offers access to a workspace folder.
- AgentRuns and the bug-report collector expose the protocol, a bounded finish reason and a recognized call count. Missing legacy values remain unknown. Moved provider call assembly and bounded report reads to focused modules and lowered size limits.
- Agent planning can use server metadata already available for the exact target. The conservative fallback and permission checks remain in force. Updated the Settings help and Console guide.
- Verified provider streams, Console bridge, real SQLite reports, context limits and workspace guidance. Across targeted runs 238 distinct cases passed, including 22 new cases. The mounted Settings test opens the override panel, verifies the help and checks Save before asserting both saved values. The cache timeout test uses a loopback IP to exclude DNS from its 20 ms deadline. Ruff reported no new findings. The regression inputs cover both the reported progress-only reply and the separate parser failure observed locally. A live check against the reporter's Linux vLLM deployment remains outside this run.
- During PR verification, narrowed the model-turn type before recording diagnostics and deferred provider tool decoding until use. The Linux startup gate passed. The Windows startup census on the branch matched the original dev checkout, which exceeds the Linux pin by two modules.
- The Settings smoke lane exposed an existing truncated speech checkbox. Shortened the label, preserved its search terms and confirmed both 80×24 theme cases in private profiles. Audio behavior is unchanged.
<!-- SECTION:NOTES:END -->
