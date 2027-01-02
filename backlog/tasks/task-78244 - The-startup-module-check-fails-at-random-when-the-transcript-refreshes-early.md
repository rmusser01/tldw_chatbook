---
id: TASK-78244
title: >-
  The startup module check fails at random when the transcript refreshes early
status: Done
assignee: []
created_date: '2027-01-02 00:10'
labels:
  - console
  - performance
  - ci
priority: medium
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The required startup check `test_ui_ready_module_census_stays_at_the_pinned_size` failed on PR #4718 with 1044 modules against a limit of 1042, while `dev` passed at 1042 on the exact commit the PR was based on. The PR added no startup import. The limit has no headroom, so this can turn any PR red.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The startup count is the same whether or not the transcript refreshes before the app is ready
- [x] #2 A test fails when a refresh of an empty transcript loads the far-jump code
- [x] #3 An open More menu closes, or stays open, on refresh exactly as before
- [x] #4 The limit does not rise
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace the import in a real startup on unfixed `dev`.
2. Write a test that refreshes an empty transcript in a fresh process and fails on `dev`.
3. Keep the lazy modules off the refresh path, then repeat the startup count with and without a forced early refresh.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`ConsoleTranscript.refresh_messages` asked the lazy module `console_transcript_reveal` on every refresh whether an open More menu must close. Importing it also loads `console_transcript_fill`. On a slow machine a refresh runs before the app is ready, so both counted: 1044, not 1042. An import trace on unfixed `dev` showed this without any forcing. The check came with PR #4025.

The check is about the More menu, so it moved unchanged to `console_message_more_menu`, which the transcript already imports at startup. The limit stays at 1042, and both modules joined the list of modules that must not be loaded at ready, so a return of this names itself.

- A new test refreshes an empty transcript in a fresh process, so it needs no timing. It fails on the old code.
- Startup counts on macOS with the fix: 1042, and 1042 again with a refresh forced as the transcript mounts.
- Existing tests cover the menu: it closes on a selection change or a removed row, and stays open on a plain refresh and while text streams in.

Files: `Widgets/Console/console_transcript.py`, `Widgets/Console/console_transcript_reveal.py`, `Widgets/Console/console_message_more_menu.py`, `Tests/Performance/test_ui_ready_module_census.py`.
<!-- SECTION:NOTES:END -->
