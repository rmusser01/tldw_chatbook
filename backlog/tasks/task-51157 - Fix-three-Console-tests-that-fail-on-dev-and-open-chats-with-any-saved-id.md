---
id: TASK-51157
title: Fix three Console tests that fail on dev and open chats with any saved id
status: Done
created_date: 2026-12-26 17:00
updated_date: 2026-12-26 17:30
assignee:
- '@claude'
labels:
- console
- tests
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Three Console tests fail on dev and nothing tracks them. One of them is a real defect: a saved chat whose id holds characters that a widget id may not hold (a synced chat keeps the id the server gave it) cannot be opened in Console at all. The other two describe behaviour the app no longer has, or read the screen before it can have changed, so they hide real regressions behind a standing red.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A saved chat opens in Console whatever characters its id holds, and its tab can be selected and closed.
- [x] #2 Two chats whose ids differ only in such characters keep separate tabs.
- [x] #3 Damaged saved tool restrictions block sends when the chat is opened from storage, and a chat that is already open keeps the restrictions it has.
- [x] #4 The setup card layout and focus test passes in at least 10 runs in a row without a longer limit.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Re-run the three tests on dev 183d6a5712 and trace each failure to its cause.
2. Tab strip: map a session id to its widget id with the existing `message_dom_token` pair, and back again in the handlers that read it.
3. Tool overrides test: check the open chat and the cold open separately.
4. Setup card test: wait for the card itself instead of one pause.
5. Add regression tests for the tab strip and for the two tab buttons.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All three failures reproduced on dev 183d6a5712 (2026-12-26). One was the app, two were the tests.

**`test_history_reuse_preserves_exact_saved_identity[native-prefix]`: the app was wrong.** Since the shared saved owner (ADR-244, commit 40dc6c053a) a reopened chat's session id is its conversation id. The tab strip put that id into widget ids as it was, so an id such as `native:<uuid>` raised `BadIdentifier`, the resume was rolled back and the chat could not be opened. Ids the app makes, imported chats included, are uuids and were never affected. The sync replica stores the server's id and `chat_replica.py` does not check its form, so that is where another id can come from; none was seen in real use. The identity rule is documented and stays. The strip now maps the id with the existing `message_dom_token`, and `ConsoleSessionSurface.tab_session_id` reads it back for the two tab buttons. Ids that were already valid keep the same widget ids. The guard in `test_console_message_dom_id_derivations.py` now covers both tab prefixes.

**`test_resume_hydration_and_lifecycle_preserve_overrides`: the test was out of date.** It damaged the stored row and then resumed a chat that was still open. That used to build a second session; since ADR-244 it joins the open one, whose own restrictions stay in force for every send. The damaged row is not a way round them: fork and save read it again and refuse. The test now checks the open chat, and then a cold open, with and without the bulk reads handed in. The cold open is `CORRUPT` and blocks sends.

**`test_console_setup_modal_retains_collapsed_layout_and_restores_expand_focus`: the wait proved nothing.** `_sync_console_transcript_guidance` looks synchronous, but after a config change it only starts an off-loop config read (`ConsoleReadinessConfigProjection.run`) and the card follows later. A trace of two failing runs (2 of 5) shows that the test's own call never reached the card before the assertion. It now waits for the card with the file's existing step limit. 10 of 10 runs pass.

New tests: tabs with ids that are not widget ids mount, update, highlight and close, and `native:a` stays apart from `native-a`; the two tab buttons of such a chat activate and close it in the real Console.
Verified on this branch over dev 183d6a5712 on 2026-12-26: a real app run on a scratch profile opened a chat with the id `native:synced/chat` from Library, switched away and back by its tab, and closed it. `scripts/preflight.sh` passes.
<!-- SECTION:NOTES:END -->
