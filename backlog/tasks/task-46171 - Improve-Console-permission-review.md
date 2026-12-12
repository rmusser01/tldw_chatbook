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
- [x] #6 Pending prompts show `~~ Approval Required ~~` with literal paired tildes, preserving the Finishing status.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/401-console-permission-review.md
Reason: Extend the review interaction defined by ADR-235, ADR-299 and ADR-332.
1. Derive display facts and proposed edits from existing worker snapshots.
2. Add scoped review controls, instructions, navigation and summaries.
3. Mark the pending heading with paired tildes and refresh the guide capture.
4. Exercise mounted layouts, lint and document the workflow.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Implemented [ADR-401](../decisions/401-console-permission-review.md) in the Console card, presentation snapshot, draft and MCP provider. Added request-only edit previews, saved-input hints, expanded scope explanations, Grants navigation, explicit keyboard review, optional instructions with discard, and outstanding batch counts. Rebuilt the CSS bundle and updated the Console guide and architecture reference. Pending requests display `~~ Approval Required ~~` in bold while finishing requests keep the existing status. Verified the mounted title at four terminal sizes and refreshed the guide image using a sample edit. No grant or dispatch policy changes.

The initial implementation passed 324 distinct targeted tests across runs, including compact production Console focus, keyboard replacement, denial delivery, provider hints and token governance. Changed ranges pass formatting and introduce no lint findings. Baseline checks on dev show three B905 findings in the provider, three unused imports in the diagnostic probe and existing formatting drift. Participant timing and comprehension targets remain unmeasured.
<!-- SECTION:NOTES:END -->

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
