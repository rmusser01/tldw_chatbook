---
id: TASK-46307
title: Console voice preview, terminal workspace and continuation callout crash when removed before they compose
status: To Do
assignee: []
created_date: '2026-12-12 10:16'
labels:
  - console
  - crash
  - bug
  - follow-up
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Textual 8.2.8 puts a widget in the DOM at `mount()` and runs its Compose later. If the widget is removed in that gap, Textual skips mounting its children but still runs `on_mount`. On origin/dev 87e7233194 these widgets look up their children from `on_mount` with no guard, so a removal in that gap (a quit, a screen swap or a session switch) raises `NoMatches` into the app's exception handler:
- `ConsoleVoicePreview` (`Widgets/Console/console_voice_preview.py`: `on_mount` line 128-129 calls `_apply_projection`, whose lookups at line 150-152 run even with no projection);
- `ConsoleTerminalWorkspace` (`Widgets/Console/console_terminal_workspace.py`: `on_mount` line 458-459 calls `_apply_projection`, lookups at line 523-526);
- `ProviderContinuationRecoveryCallout` (`UI/Console_Modules/provider_continuation_recovery.py`: `on_mount` line 801-803 calls `sync_recovery`, which looks up `#console-continuation-title` at line 815 only when a recovery state exists at mount).

Probe, 2026-12-12, Textual 8.2.8, dev's source: mounting the widget in a bare App and removing it before its Compose raised `NoMatches` for `.console-voice-preview-status` in 2 of 2 runs and for `#console-terminal-danger` in 2 of 2. The continuation callout was not probed; the claim for it is from reading the code.

`TraceCallRecoveryCallout`, in the same file, has this shape too and is tracked by TASK-33646. PR #4112 (TASK-1214) fixes it in `DestinationHeader`: resolve the children first, and on `NoMatches` return without recording the synced state, because Compose builds the children from the stored state.

Possible tooling, not part of this task: an AST scan for `on_mount` methods that reach an unguarded `query_one` was written during the #4112 review (session scratchpad, `scan_onmount.py`). It could find further cases.

Source: local review of PR #4112 (TASK-1214), 2026-12-12.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each listed widget, mounted and then removed before its Compose runs, raises nothing and leaves the app running
- [ ] #2 The continuation callout survives this with a recovery state set at construction
- [ ] #3 A widget that does compose still shows the state it was given before mount (projection, view state or recovery state)
- [ ] #4 A regression test per widget fails on dev and passes with the fix
<!-- AC:END -->
