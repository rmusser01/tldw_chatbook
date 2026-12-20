---
id: TASK-47866
title: Show a written file's path with open and reveal actions
status: Done
created_date: 2026-12-19 21:16
updated_date: '2026-12-19 22:30'
labels:
- console
- agents
- ux
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). After fs_write succeeded the transcript showed 'wrote 1760 characters', a sha256 and a size, but no folder path and no way to open the result; the model told the user to 'double-click it in your file manager'.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A successful file write shows the full path and actions to open it (browser for .html, default app otherwise) and to reveal it in the file manager
- [x] #2 Hashes and byte counts move behind a details toggle
- [x] #3 Regression tests cover the result card and the actions' commands
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Producer: when a primary run proposes fs_write, resolve its target once through the local provider's own `path_targets` seam (the same mapping approval/instruction discovery use) and keep the absolute path per call; on a successful result put it on the tool activity's session-only presentation (`ConsoleActivityPresentation.written_path`). Wire the seam where `ConsoleToolActivity` is built in console_agent_preparation.py.
2. Card: in the tool activity disclosure (console_assistant_turn.py), a successful write's collapsed preview reads "Wrote <full path>" (sha256/size stay in the existing expandable details, which show the full result), plus an action row: "Open in browser" for .html/.htm, "Open" for other non-runnable files, and the host's reveal label ("Show in Finder"/"Show in folder").
3. Launch: add `open_file` next to `reveal_in_file_manager` in Utils/file_manager_reveal.py: same path validation (validate_browsing_path via _validate_reveal_path), argv lists, no shell, DEVNULL stdio, bounded wait; webbrowser with a file:// URI for HTML; refuses runnable types (the OS would execute them). Presses re-check the file exists, run off the event loop, and toast failures with markup=False.
4. Tests (red first): tool activity path capture (success/failure/non-write/resolver error), the card (path shown, hashes not in the preview, buttons, stubbed launcher calls), and the launch commands per host with stubbed subprocess/webbrowser. Docs in agent-runs-and-tools.md.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The fs_write tool row now names the file it wrote and lets the user open or reveal it.

- Producer: `ConsoleToolActivity` takes the local provider's `path_targets` (wired in `console_agent_preparation.py`). On a proposed `fs_write` it maps the target once through that seam, the one approval and instruction discovery already use, so admitted roots and `root_alias` resolve the same way. On a successful result it sets the new session-only `ConsoleActivityPresentation.written_path`, but only for an `exact` target that is a regular local file afterwards. A remote root's lexical path, a failed write, a resolver error or another tool leaves it empty, and the row keeps its plain result.
- Card (`console_assistant_turn.py`): the collapsed preview reads "Wrote <full path>". The sha256 and size stay in the expandable **Result** details (`format_tool_activity_detail`, unchanged). The Open and Reveal buttons sit in a row under the preview. Their labels come from `open_label` ("Open in browser" for .html/.htm, "Open" otherwise) and the existing `file_manager_reveal_label`. A press runs on a thread worker with `exit_on_error=False`. The worker re-checks the file through `existing_regular_file` (path_validation) and toasts a missing file or a failed launch with `markup=False`.
- Launch (`Utils/file_manager_reveal.py`, the existing safe-launch helper): new `open_file` uses the same `_validate_reveal_path`, argv lists only, no shell, DEVNULL stdio and a 5 s reaped wait. HTML goes to `webbrowser.open(file URI)`. Windows uses `os.startfile`, macOS `/usr/bin/open`, Linux `xdg-open`.
- Deviation from AC #1's "default app otherwise", for safety: Open is an allowlist of document, image, media and plain-text data types. The default "app" for a script, program or `.command` file runs it, and these files are model-written. Other types get only the reveal action. This is documented in the User Guide.
- Tests (launchers stubbed; nothing is opened): Tests/Chat/test_console_tool_activity.py::test_a_successful_fs_write_carries_its_full_path_and_others_do_not, and Tests/UI/test_console_written_file_card.py (card text and buttons, stubbed button presses, the per-host argv, HTML to the browser, Windows startfile, refusals of runnable, relative and NUL paths, and the producer-to-transcript details chain). All 13 new tests failed first: missing `open_file`, `open_label` and `written_path`, and the unknown `path_targets` keyword.
- Files: Chat/console_chat_models.py, Chat/console_tool_activity.py, Chat/console_agent_preparation.py (+4 lines), Utils/file_manager_reveal.py, Widgets/Console/console_assistant_turn.py, Docs/User_Guide/console/agent-runs-and-tools.md.
Review fixes (2026-12-20):
- Major: HTML Open used `webbrowser.open`. On Linux it inherits the TUI's stdio, and over SSH it can run a text browser in the terminal (change_review_screen.py bans it for this reason). HTML now goes through the same argv-only `/usr/bin/open` / `xdg-open` / `os.startfile` launch with DEVNULL stdio. The webbrowser import is gone.
- Click-time checks: `open_file` resolves the path and applies the allowlist to the resolved file, then opens that file. The producer stores `os.path.realpath` of the written file, and the card refuses a file whose realpath has changed since ("That file changed since it was written"). That covers a symlink swapped in on the file or on a folder above it. Removed .doc, .xls and .ppt (and never offered .docm/.xlsm/.pptm); Reveal is still offered for them.
- Remote roots are detected from the selected authority's root type (`local_tool_authority.target_root_is_remote`, `is_remote`), passed in as `root_is_remote` from console_agent_preparation.py. This replaces `os.path.isfile(written)`, which a remote path could match by accident. Without that callable no path is shown (fail closed).
- Tests (red at 1a73363bf1): test_console_written_file_card.py (HTML via the opener, darwin and linux; legacy Office refused; link resolved before the allowlist; link swapped in after the write; click keeps no focus; remote root gives no path), test_console_tool_activity.py, Tests/Agents/test_local_tool_provider.py::test_target_root_is_remote_follows_the_selected_authority_type. Docs: agent-runs-and-tools.md.
Round 3 review fixes (2026-12-20):
- Major: over SSH with no display, xdg-open falls back to run-mailcap/w3m. w3m opens /dev/tty itself, and the 5 s timeout kills only the shell. Open now launches with `start_new_session=True` (no controlling terminal), and `open_label` hides Open off macOS/Windows unless DISPLAY or WAYLAND_DISPLAY is set (as Reveal is hidden without gdbus). The module docstring no longer claims DEVNULL alone keeps a launch off the terminal.
- `open_file` checks `S_ISREG` on the resolved path itself, rather than relying on its caller.
- The macro rule is uniform: macro-capable office formats (.doc/.xls/.ppt, the *m variants, .odt/.ods/.odp) are revealed, not opened.
- Tests (red first): test_console_written_file_card.py::test_open_is_hidden_on_linux_without_a_display, ::test_open_refuses_anything_but_a_regular_file, start_new_session asserted in the argv test, and the .odt/.ods/.odp cases. An autouse DISPLAY fixture keeps the widget tests meaningful on a headless runner. Docs: agent-runs-and-tools.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
