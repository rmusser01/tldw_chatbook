---
id: TASK-46171
title: Improve Console permission review
status: Done
assignee:
  - '@codex'
created_date: '2026-12-11T18:00:00Z'
updated_date: '2026-12-22T19:10:00Z'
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
ADR path: backlog/decisions/430-console-permission-review.md
Reason: Extend the review interaction defined by ADR-235, ADR-299 and ADR-332.
1. Derive display facts and proposed edits from existing worker snapshots.
2. Add scoped review controls, instructions, navigation and summaries.
3. Mark the pending heading with paired tildes and refresh the guide capture.
4. Exercise mounted layouts, lint and document the workflow.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Implemented [ADR-430](../decisions/430-console-permission-review.md) in the Console card, presentation snapshot, draft and MCP provider. Added request-only edit previews, saved-input hints, expanded scope explanations, Grants navigation, explicit keyboard review, optional instructions with discard, and outstanding batch counts. Rebuilt the CSS bundle and updated the Console guide and architecture reference. Pending requests display `~~ Approval Required ~~` in bold while finishing requests keep the existing status. Verified the mounted title at four terminal sizes and refreshed the guide image using a sample edit. No grant or dispatch policy changes.

The initial implementation passed 324 distinct targeted tests across runs, including compact production Console focus, keyboard replacement, denial delivery, provider hints and token governance. Changed ranges pass formatting and introduce no lint findings. Baseline checks on dev show three B905 findings in the provider, three unused imports in the diagnostic probe and existing formatting drift. Participant timing and comprehension targets remain unmeasured.

Rebased onto dev `3be33fae3c` on 2026-12-22 without conflicts and renumbered the ADR from 401 to 430. Two independent local reviews stood in for Qodo. Fixes made after the rebase:

- Request text and trusted facts no longer share a widget. The action and target, shell directory, stated reason, advisory summary and preview sit behind a bar on every painted line, so a word-wrapped path or reason cannot pose as the profile or scope line.
- `fs_patch` names the files its own parser would write. Its preview is hidden when a secret sits behind the `+`/`-` column.
- Replacing a request while its instructions panel opened crashed the card; it no longer does.
- Typed instructions survive a chat switch and never move to a changed request. Escape from options returns to Keys. The Keys hint and the Deny button both say "Deny and send" when text will be sent. Expanded choices fit on one line, and long profile names wrap.
- The saved-input hint no longer takes part in authority equality, which had removed the wider choices from grouped calls.

A third local review (2026-12-23) led to these fixes:

- "Dry run" was shown for the built-in `write_file`, which ignores that flag and writes. Only the `fs_*` tools carry the label now.
- A patch with an enormous hunk number or an invalid Unicode character made the capture raise, so no card appeared (nothing ran either). It now shows the card with "Patch files could not be identified".
- Patch previews show the removed and added lines the parser would apply instead of headers. An appending `write_file` says so, and a final newline no longer uses a preview line.
- The bar also stays on the action and arguments while a decision finishes.
- An email address, phone number, username or home folder path no longer hides a whole preview. The log scrubber gained `has_credential`, which skips those rules but still counts `user:password` pairs and card, passport and social security numbers. What logs mask is unchanged.
- A patch with several sections for its first file previews all of them, a cut line always adds "more in Details", and the secret check breaks patch lines where the parser does.

CI ran the first-open probe alone for the first time and it failed at start-up, as it does on dev. It now uses the shared test profile.

First-open deadline misses: the row and painted waits took up to 21 s on clean dev and 33 s here against a 5 s budget, and both pass with a longer wait. The cause is machine load, not a mount race, so only the test deadlines changed.

Two card tests that also fail on dev were corrected: the scope-line test asserted the order that TASK-45500.1 reversed, and the Escape test read Details before its worker finished. The diagnostic inventory gains one fixed-text debug line for an unavailable saved-input hint. The timer-path inventory follows the row updates into their new helpers.

Live check on a scratch profile with a scripted model, 160×50 and 80×24: composer typing stays in the composer, Keys, options, Details, Grants and Escape work, instructions survive a chat switch and reach the model as user text, and a denied write creates no file.

Not done: the participant usability study below, so its timing and comprehension targets are unmeasured. Details masks recognized keys and token formats only, so a `password = …` line inside file content stays readable there, as on dev.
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
