---
id: TASK-47903
title: Design the Build view and one-step folder setup
status: Done
created_date: 2026-12-19 21:30
labels:
- console
- workspaces
- ux
- design
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Owner decision (2026-12-19): design the Console build path for BOTH personas via a Build view. Today letting the AI write in a folder takes four settings on three screens (named workspace + Add folder, Allow write, Full agent tools under the MCP server detail, a new tab), and nothing in the Console offers them; the empty Console has no starting point for building. A focused Build view should turn 'build X and save it in my folder' into one setup card (folder, write access, tools) and hide most cockpit chrome for the non-technical builder, while power users keep the cockpit.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A spec under Docs/superpowers/specs/ describes the Build view, the one-step folder setup card, starter prompts, and how it coexists with the cockpit, and is approved by the owner
- [x] #2 The spec lists the implementation tasks to file after approval
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The spec is `Docs/superpowers/specs/2026-12-19-console-folder-mode-design.md`; its slice-1 plan is `Docs/superpowers/plans/2026-12-19-console-folder-mode-slice-1.md`.

- **Build view:** folder mode (spec §1-§5) together with the layout of §6 and the empty folder screen of §7, for both personas; the cockpit stays (owner decision 1).
- **One-step folder setup:** Open folder… finds or creates a one-folder workspace, and one trust prompt per folder and provider replaces the four settings on three screens (§1-§3).
- **Starter prompts:** the empty folder screen offers three, which fill the composer and never send by themselves (§7).
- **Implementation tasks:** listed in three slices under "Implementation tasks to file after approval".

Approved by the owner on 2026-12-19. In the same message the owner asked for a design review before work continued; the spec was revised after it and the owner said to continue. Revised again on 2026-12-26 after the merge-gate review of PR #4296: secret files are hidden by a read-time name rule; an instructions-off folder session is refused, not silently re-enabled; the trust prompt names later instruction files.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
