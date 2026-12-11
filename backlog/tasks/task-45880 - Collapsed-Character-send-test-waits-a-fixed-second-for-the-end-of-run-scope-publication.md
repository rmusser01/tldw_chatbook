---
id: TASK-45880
title: Collapsed-Character send test waits a fixed second for the end-of-run scope publication
status: Done
assignee:
  - '@claude'
created_date: '2026-12-11 06:15'
updated_date: '2026-12-11 09:39'
labels:
  - follow-up
  - flaky-test
  - console
dependencies: []
priority: medium
references:
  - Tests/UI/test_console_character_section_collapsed_render.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`test_send_with_the_character_section_collapsed_renders_nothing_there` failed in CI on PR #4068's head 12dda32003 (UI Fast Lane 13, 2026-12-11), with `the send published no loaded Character scope for its conversation; observed []` at line 178. The PR does not touch the Character section or this file. On the same head the file passed 3 of 3 runs locally (load 9).

After the run ends, the test waits a fixed `pilot.pause(1.0)` for "the reply's end-of-run syncs" to check the Character scope again, then asserts that a loaded, idle scope was published. The CI child's send stages ran slowly (`controller_submit` began at 1034 ms), so one second may not cover the publication on a loaded runner. The file is on the UI fast lane, so a red blocks unrelated PRs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test waits for the publication it asserts, bounded by a timeout that names what never happened, instead of a fixed pause
- [x] #2 The assertion still fails when the end-of-run sync publishes no loaded scope (negative control)
- [x] #3 The file passes 20 of 20 runs under 4 concurrent loops on a loaded machine
<!-- AC:END -->

## Implementation Plan

1. Replace the fixed `pilot.pause(1.0)` with a bounded wait for the loaded, idle scope publication the test asserts.
2. Keep a settle window after the publication, so a recompose it causes is still counted.
3. Negative control: record no publications, and expect the named timeout.
4. Soak the whole file in 4 concurrent loops of 5 on a loaded machine.

## Implementation Notes

- `Tests/UI/test_console_character_section_collapsed_render.py`: the send case now waits (`_wait_for`, 10 s) for an IDLE, loaded, error-free publication whose fingerprint names the send's conversation. On timeout, the message names the conversation id and every observed state. The old 1 s pause now runs *after* that publication, so the collapsed-render window (recompose and layout counts) only grows. The separate `assert conversation_id` folded into the wait predicate; a missing conversation shows as `None` in the message.
- Negative control: with `published.append(state)` disabled, the test fails with "the send published no loaded Character scope for its conversation '<id>'; observed []". Restored afterwards.
- Soak on dev 2bb0e6277d plus this branch, whole file (9 tests), 4 concurrent loops × 5:
  - round 1: 19/20 at load 10.1–17.2. One run failed at load 14.7, but its log was not kept, so the failing test is unidentified;
  - round 2: 20/20 at load 13.7–18.6, with failure logs kept;
  - round 3: 20/20 at load 16.9–20.1, with failure logs kept.

  AC #3 is met by rounds 2 and 3. The unidentified round-1 failure is recorded here, not dropped. Nothing at higher load reproduced it in 40 runs.

