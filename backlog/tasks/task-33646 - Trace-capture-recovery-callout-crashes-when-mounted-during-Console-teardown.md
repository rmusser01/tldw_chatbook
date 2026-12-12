---
id: TASK-33646
title: Trace-capture recovery callout crashes when mounted during Console teardown
status: To Do
assignee: []
created_date: '2026-10-02 01:03'
labels:
  - console
  - flaky-test
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TraceCallRecoveryCallout.on_mount calls sync_recovery, which query_one()s its fixed buttons (#console-trace-save-send first). Under CI load the callout can mount while its screen is being torn down, so the children are already gone: NoMatches is raised from on_mount and recorded as event=unhandled_exception component=app. Seen in Perf Guard (Tests/Performance/test_textual_css_fastpath.py::test_ancestor_scoped_bare_type_rule_count_is_a_ratchet) on #2903's runs 36946056592 and 36946671909 (2026-10-02); a re-run of the same head passed, so it is timing-dependent, not caused by that PR's change. An unhandled exception there is an app-level crash path, not only a test flake.

**Update 2026-12-12 (dev 87e7233194, from the PR #4112 / TASK-1214 review).** It now reproduces without load. Textual 8.2.8 puts a widget in the DOM at `mount()` and runs its Compose later; a widget removed in that gap skips mounting its children but still gets `on_mount`. Mounting `TraceCallRecoveryCallout(state=None, ...)` in a bare App and removing it before its Compose raised `NoMatches: No nodes match '#console-trace-title'` in 3 of 3 runs, and 2 of 2 when re-run against dev's source. The first lookup is now the title (`UI/Console_Modules/provider_continuation_recovery.py:459`, from `on_mount` at line 435-436), not `#console-trace-save-send`, and it runs even with no recovery state. A new callout is composed with every transcript region (line 957-970), and `ChatScreen._build_console_center` builds a new region each time it runs (`UI/Screens/chat_screen.py:14644`). The container's own `sync_recovery` already skips a pruning region (line 989-1003, TASK-33621.20), but the callout's `on_mount` has no such guard. PR #4112 fixes the same shape in `DestinationHeader`: resolve the children first, and on `NoMatches` return without recording the synced state, because Compose builds from the stored state.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Mounting or syncing the callout after its children are gone (screen teardown) neither raises nor logs an unhandled exception
- [ ] #2 A test drives the callout's sync after its children are removed and pins the no-raise behaviour
- [ ] #3 The CSS fast-path ratchet test no longer fails on this race
<!-- AC:END -->
