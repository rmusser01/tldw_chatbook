---
id: TASK-21311
title: >-
  restore_state resurrects anchor-None TOOL markers into a same-id restored
  session view
status: Done
assignee: []
created_date: '2026-08-24 00:12'
updated_date: '2026-12-12 01:46'
labels:
  - performance
  - console
  - bug
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Discovered while implementing TASK-21121. `ConsoleChatStore.restore_state` clears `_messages_by_session`, `_message_session_index` and ~25 other per-session caches, but never clears `_tool_markers_by_session`. The registry is keyed by session id (`_with_tool_markers` reads `self._tool_markers_by_session.get(session_id)`), so the leak is scoped to a restored session that REUSES the same session id -- not to unrelated sessions. For such a session, `_with_tool_markers` leads the rebuilt active-path view with every marker whose anchor is `None` (a marker appended while the session had no active leaf), so a display-only agent tool marker from the pre-restore state reappears at the head of the restored transcript -- including change-summary markers, which the rail's changed-files guard then reads as a live run. Anchored markers are dropped correctly (their anchor node is gone from the rebuilt path); only the anchor-None ones leak. Verified at base fb0a9601e with the pre-21121 reverse scan, so this is pre-existing and not a 21121 regression.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 restore_state leaves no TOOL marker from the replaced state reachable in any restored session view, whatever the marker's anchor
- [x] #2 A regression test covers the anchor-None marker case specifically (the anchored case already passes today)
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm on origin/dev that `_restore_state_with_fenced_trace_settlements` still clears every per-session cache except `_tool_markers_by_session`.
2. Add a regression test in `Tests/Chat/test_console_chat_store_tree.py`: one anchor-None and one anchored marker, then a restore of the same session id whose snapshot has no markers; it must fail on dev.
3. Clear the registry with the other tree caches, in one line, away from the lines open PRs #3839 and #4103 change in the same function.
4. Run the store, tree and fork tests, the size ratchet (row +1), ruff and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Still present on dev 647f3e6484: `restore_state` cleared ~40 caches but never `_tool_markers_by_session`, and no commit on dev ever added that clear.
- Fix: one line, `self._tool_markers_by_session.clear()`, next to `self._nodes_by_session.clear()` in `_restore_state_with_fenced_trace_settlements` (`tldw_chatbook/Chat/console_chat_store.py`). Restore inputs do not carry markers in practice (the `_ingest_linear_messages` docstring says so); the code tolerates a TOOL row, indexing it but never registering it as a tree node, and the recompute drops it either way. The clear only touches the registry, which the restore path never fills from the snapshot, so it drops nothing from the new snapshot. It also fixes an anchored marker coming back when the restored transcript reuses its anchor's message id, which the description assumed could not happen. Production no longer calls `ConsoleChatStore.restore_state` on tab switches (task-15860, `chat_screen._restore_native_console_state`), so live agent traces are not affected.
- Left alone: `_pending_trajectory_tool_rows` holds trajectory payloads captured from TOOL markers appended while their anchor was still streaming, keyed by the anchor's native id, plus an `__unanchored__` bucket whose entries carry their session id. `restore_state` does not clear it, as it does not clear the rest of the trajectory state (`_trajectory_timing`, `_trajectory_written_ids`, `_pending_trajectory_event_rows`); `close_session` drops a session's entries. It is persistence state, not a view, so AC#1 holds. Should restore drop it? Probably, for the same reason as the markers: a restored message that reused a pending anchor's native id and then persisted would flush the replaced state's payloads under its own id (the `__unanchored__` bucket is never flushed, only dropped). That changes what reaches the trajectory table, and no production caller of `ConsoleChatStore.restore_state` exists, so it is out of scope here.
- Placement: PR #4103 adds lines after `self._sessions.clear()` and PR #3839 adds lines at the end of the same function; this line is ~35 lines from either hunk. #3610, #3636, #3863 and #4071 do not touch the function.
- Size ratchet: `console_chat_store.py` was exactly at its row (22,418); the row moves to 22,419 with a comment, per the owner rule of raising by the change's own lines.
- Test: `Tests/Chat/test_console_chat_store_tree.py::test_restore_state_drops_replaced_tool_markers_for_a_reused_session_id` (real store, no mocks). On dev's store: fails, the restored view is the leading anchor-None marker, `q`, then the anchored marker. With the fix: passes.
- Regression (Windows, private-profile runner, base 647f3e6484, `-n 2`): `Tests/Chat/test_console_chat_store_tree.py`, `test_console_chat_store.py`, `test_console_chat_fork.py` and `Tests/Architecture/test_module_size_ratchet.py`: 895 passed, 2 failed; both fail the same way with dev's `console_chat_store.py` (`test_refresh_pristine_session_settings_preserves_live_object_identity`: two timestamps equal at Windows clock resolution; `test_hidden_db_legacy_cas_miss_with_unavailable_reader_marks_live_stale`: `raw_source_selection_changed`, the test-profile trap). Pinned ruff 0.16.6 gate passes. `scripts/preflight.sh` fails only the expected Canvas Mermaid check (Python 3.12.10 here).
<!-- SECTION:NOTES:END -->
