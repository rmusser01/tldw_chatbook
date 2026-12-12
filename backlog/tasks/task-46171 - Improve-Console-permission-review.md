---
id: TASK-46171
title: Improve Console permission review
status: In Progress
assignee:
  - '@codex'
created_date: '2026-12-11T18:00:00Z'
updated_date: '2026-12-12T05:42:17Z'
labels:
  - console
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Make proposed actions, refusal instructions and permission boundaries understandable before consent.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Show attributed explanations, provider facts and safe proposed changes without reading files or broadening permissions.
- [x] #2 Explain available scopes, repeated requests and revocation and provide a settings route.
- [x] #3 Support deliberate keyboard review and optional denial instructions without intercepting composer or editor input.
- [x] #4 Summarize batches, navigate outstanding decisions and retain staged review without automatic grants.
- [x] #5 Document and verify mounted interactions across compact and wide terminals.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/401-console-permission-review.md
Reason: Backport Console review controls onto main while preserving its existing permission owners.
1. Derive display facts and proposed edits from existing worker snapshots.
2. Add scoped review controls, instructions, navigation and summaries.
3. Exercise mounted layouts, lint and document the workflow.
<!-- SECTION:PLAN:END -->

## Implementation Notes

Ported the permission card and review snapshot to main under [ADR-401](../decisions/401-console-permission-review.md). The Console and Buddy pass owner-captured rows. Single requests have immediate one-time decisions, optional refusal instructions, Details, keyboard review and MCP grant navigation. Mixed batches require deliberate individual review. File previews use only provider-supplied inputs. The original inline controls remain available to callers that supply no snapshot.

The focused Windows run passed 17 tests covering request replacement, keyboard and denial behavior, and the guide renderer. The broader initial run stopped after 15 failures, including profile bootstrap errors and CSS source assertions. The narrowed-option regression was corrected and rerun. Full integration qualification remains open.

## Usability validation

Compare the previous and updated Console with the same synthetic requests.
Alternate presentation order between participants. Use a disposable workspace
and simulated approvals. Record elapsed time, errors and keystrokes without
recording prompts, private paths or typed reasons.

| Scenario | What to observe |
| --- | --- |
| Read a file | Name the action and target before answering. Aim for three seconds. |
| Edit one occurrence versus every match | Describe the scope and distinguish proposed text from verified disk state. |
| Allow a tool until exit versus shell until exit | Predict which other chats can use it and when it expires. |
| Remember inputs versus a whole tool | Predict a changed-input request, explain profile inheritance and find revocation. Aim for 95% scope comprehension. |
| Refuse and redirect | Send a correction with the refusal, then repeat after discarding it. Verify the agent receives only the intended instruction. |
| Mixed batch | Reach each pending decision, check the counts and return after switching chats. |
| New prompt during typing | Keep the composer draft, then hold a decision key across replacement. Require zero unintended approvals. |

Check all tasks keyboard-only at 80×24, 100×30, 120×40 and 160×50.
These are participant study targets. Mounted tests establish interaction and layout behavior only.
