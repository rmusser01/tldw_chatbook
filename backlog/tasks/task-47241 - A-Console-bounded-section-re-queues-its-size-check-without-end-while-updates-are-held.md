---
id: TASK-47241
title: >-
  A Console bounded section re-queues its size check without end while updates
  are held
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-14T06:16:00Z'
labels:
  - console
  - performance
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The ADR-385 terminal-handoff spike (draft PR 4120) hides the application behind a held App.batch_update() while a Rust shell owns the terminal. A host hidden before its first show burned one whole core until it was shown: Console's Conversations rail section asked for a new height and queued its check again after refresh, but while updates are held Textual runs those callbacks at idle without any layout, so the check repeated 10 to 16 thousand times a second and starved the application's worker threads. The section already waits for its screen's layout when the screen is covered (TASK-40728); held updates on the active screen need the same wait. Whether today's product ever holds updates long enough for a user to notice was not measured; the measured harm is in the hidden host ADR-385 proposes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 With updates held on the active screen, a bounded section whose wanted height differs from its laid-out height runs one pass and no more until a layout; the pinning test fails with hundreds of passes on the unchanged code
- [ ] #2 After the hold ends, the section reconciles once after the next real layout and settles at its wanted height
- [ ] #3 A held retry keeps the covered-screen wait's semantics: the pass after the layout is a full pass, and requests made while it waits neither queue a pass nor narrow it to scoped
- [ ] #4 With updates not held, the active-screen retry is still queued at once after refresh, and the existing bounded-section and left-rail tests show no new failures against unchanged code
- [ ] #5 Textual's private hold counter is read in one helper, and a test fails if Textual renames it
- [ ] #6 The PR reports passes and CPU with updates held for a few seconds before and after the fix, and states what was and was not verified
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce in Tests/UI/test_console_bounded_section.py: a mounted section on the active screen, updates held with app.batch_update(), the wanted height changed, and the passes counted over ten 20 ms idle turns; confirm it fails on unchanged code.
2. In console_bounded_section.py, read Textual's private hold counter in one helper, and make _wait_for_reconcile_layout treat held updates like a covered screen: wait for the screen's layout-refresh signal instead of re-queuing at once.
3. Check whether that signal fires after batch_update() exits; pin the scoped-demotion and coalescing semantics, the unchanged no-hold path, and the helper.
4. Probe the real Console left rail behind a held batch on unchanged and fixed code: passes, CPU, and why the Conversations section wants 13 rows after being laid out at 14; probe other states where no layout can settle a pass.
5. Run the bounded-section, left-rail and Architecture tests under the private profile, comparing failures with unchanged code; run preflight.
<!-- SECTION:PLAN:END -->
