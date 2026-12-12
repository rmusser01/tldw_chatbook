---
id: TASK-46305
title: Research window shows user and model text through markup-enabled Statics
status: To Do
assignee: []
created_date: '2026-12-12 10:16'
labels:
  - research
  - ui
  - crash
  - bug
  - follow-up
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Several Research window panes render runtime text in plain `Static` widgets, which parse markup. On origin/dev 87e7233194, with Textual 8.2.8:
- **Follow-up answer** (`#research-followup-answer`, `UI/Research_Window.py:396-406`): the user's question, the model's answer, and the literal `[insufficient evidence]` prefix the window writes itself. Textual parses that prefix as a tag and drops it (`Content.from_markup` turned `"Q: why?\n[insufficient evidence] reason"` into `"Q: why?\n reason"`).
- **Run list rows**, `Static(title)` (line 766), where the title is the run's query (`_run_title`, line 983-986). A query containing `[/x]` raises `MarkupError` when the row renders; in a Textual 8.2.8 test app that ended the app with return code 1.
- **Run detail, bundle detail and artifact detail** (`_update_detail` line 775-791, `_render_bundle_detail` line 890-897 with `Query:` and artifact names, `_render_artifact_detail` line 899-906 with artifact content such as a report). `Static.update` parses at once, so `[/x]` raises inside `update`; the window's bare `except Exception: pass` swallows it and the pane keeps the previous run's text. A report holding `[b]` is shown bold.
- **Event log** (`#research-event-log`, line 908-919): event names and server progress messages.

`#research-status` is left out: PR #4121 is fixing it.

The repo's rule for runtime text (CLAUDE.md, "Markup in notify / tooltips / Button labels", TASK-1513) is to render it literally. For a `Static` that means `markup=False` or a `Text`/`Content` value, as the existing `Static(..., markup=False)` sites do.

Source: local review of PR #4121 (TASK-37330), 2026-12-12.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A run whose query contains `[/x]` appears as typed in the run list, run detail and bundle detail, with no crash and no stale pane
- [ ] #2 A follow-up answered with insufficient evidence shows the literal `[insufficient evidence]` prefix
- [ ] #3 Artifact content and event-log lines containing bracketed text are shown literally
- [ ] #4 A mounted-screen test with such a query and answer fails on dev and passes with the fix
<!-- AC:END -->
