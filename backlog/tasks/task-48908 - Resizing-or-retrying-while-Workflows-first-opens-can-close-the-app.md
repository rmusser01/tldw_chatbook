---
id: TASK-48908
title: Resizing or retrying while Workflows first opens can close the app
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 03:45'
updated_date: '2026-12-25 03:45'
labels:
  - ui
  - workflows
  - bug
dependencies:
  - TASK-41501
priority: medium
references:
  - tldw_chatbook/UI/Screens/workflows_screen.py
  - Tests/UI/test_workflows_first_visit.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On the first visit, the Workflows screen opens the local store and then builds its panes. For a short time it is live but has no panes. Resizing the terminal or pressing F6 in that time raises `NoMatches: No nodes match '#workflow-panes'`, which closes the app.

If the store cannot be opened, the screen offers Retry. Pressing it does start the reload, but the screen also reports "Workflows operation failed", even when the reload succeeds. With unlucky timing that false report lands while the panes are being built and closes the app too.

Both were found by reading the code during the review of PR 4404.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A resize or F6 while the first visit is still building its panes raises nothing, and the finished panes are laid out for the terminal size
- [x] #2 Retry after a failed open loads the workflows and shows no error
- [x] #3 Retry leaves exactly one drafts subscription, also when it is pressed twice
- [x] #4 A test for each bug fails without the fix and passes with it
- [x] #5 Every failed open is reported again and leaves Retry usable, also when the screen cannot compose or mount its panes
- [x] #6 Pressing Retry shows that the reload has started
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. This is a guard inside one screen.

1. Reproduce both bugs with an app that supplies the authoring services on demand, holding the rebuild between removing the old content and mounting the new.
2. Make the screen's existing "are my controls live" check false while the panes are being built.
3. Make Retry only start the reload.
4. Run the Workflows, navigation and architecture tests and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Both bugs were reproduced before the fix.

- **Shared cause.** `_initialize_authoring` sets the controller before the panes exist, and several paths took "there is a controller" to mean "there are panes". `_controls_live()` now also returns False while the panes are being built. It already guarded the layout pass, the status update and the render, so one condition covers them; F6 now asks it too. The mount load always queues a layout pass afterwards, so a skipped one is not lost.
- **Retry.** `on_mount` stopped being async in TASK-34964, but the button handler still passed its result to `_start`, which awaited `None`. The handler now only calls `on_mount()`.
- **Subscriptions.** A second Retry press replaces the first reload, because the mount worker is exclusive. Once a controller exists, Retry takes the ordinary `_retry` path, which does not subscribe, so there is never a second subscription.
- **Why a flag and not a query for `#workflow-panes`.** Containers mount their own children after they are mounted themselves, so the panes container can exist before the panes and selector buttons in it.

- **After review.** If building the panes itself failed, the old content was already gone, so the screen stayed blank without Retry and the next resize could still close the app. The failure path now drops the controller and puts the Retry view back. Retry also shows "Loading local definitions…" at once, because a second failure writes the same text as the first and looked like a dead button.
- **Test trap.** Textual ignores clicks on a button for 0.2 s after a press, so two quick `pilot.click` calls send one press. The first version of the double-press test passed without testing anything; it now counts the opens.

F6 was not in the original report. It has the same cause and failed the same way in the test, so it is fixed here.

Files: `tldw_chatbook/UI/Screens/workflows_screen.py`, `Tests/UI/test_workflows_first_visit.py`.
<!-- SECTION:NOTES:END -->
