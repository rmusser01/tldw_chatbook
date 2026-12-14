---
id: TASK-47318
title: Shorten UI-thread work after the first screen mounts
status: In Progress
assignee: []
created_date: '2026-12-14T07:20:00Z'
labels:
  - performance
  - startup
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The ADR-385 terminal-client spike traced a slow first show to the app's own remaining start: the UI thread stayed busy for seconds after the first screen mounted, the first frame came 1.2-2.3 s after mount, and the screen pre-import thread held the interpreter for about 0.9 s at a stretch. Those numbers came from the spike's hidden host, not an ordinary start, and nobody had shown that moving any of that work off the UI thread brings the first frame sooner. This task measures an ordinary `python -m tldw_chatbook.app` start in a private profile, explains each long stretch of UI-thread work and what protects it, and moves only what the measurements support, without weakening any check.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A repeatable harness measures an ordinary start in a private profile: launch to first frame, launch to first settled frame, and key-echo latency for keys typed at 0.5 s steps through the first 10 s, with at least 5 alternating runs per condition
- [ ] #2 Each UI-thread stretch over about 100 ms after the first screen mounts is explained: what it does, why it runs on the UI thread, what waits on it, and what any check inside it protects
- [ ] #3 The recommendation (move to a worker, defer, or leave) for each stretch and for the screen pre-import is backed by measured numbers
- [ ] #4 Every product change keeps every protection it touches, and has a test pinning the behaviour it changes that fails before the change
- [ ] #5 Before and after numbers per action come from the same harness, and the findings open with them
- [ ] #6 What was not verified is listed plainly
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Read the testing-evidence and live-verification lessons, TASK-21113, TASK-22214, ADR-097 and ADR-198.
2. Build a private-profile harness: ConPTY launch, terminal replay for the first and settled frames and key echo, an in-process probe for UI callbacks, paint holds, interpreter holds and the DB-size thread.
3. Run 5 alternating ordinary starts per condition: dev, this branch, this branch without the pre-import.
4. Explain each UI-thread stretch over about 100 ms and what protects it.
5. Change only what the numbers support; pin each change with a test that is red on dev.
6. Re-measure with the same harness and write the findings, before and after per action first.
<!-- SECTION:PLAN:END -->
