---
id: TASK-46263
title: >-
  Console shows streamed reply text eleven characters late because the tool-call
  fence gate holds back text that cannot start a tag
status: Done
assignee:
  - '@claude'
created_date: '2026-12-12T06:42:00Z'
updated_date: '2026-12-28 19:17'
labels:
  - console
  - streaming
  - performance
  - agents
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Console keeps a tool-call tag out of the live transcript with a gate in front of the streamed reply (StreamGate, Agents/agent_stream.py). To do that the gate holds back the last 11 characters it has received, whatever they are: one fewer than the length of the tag's opening. So nothing of a reply is shown until its 12th character has arrived, and the live transcript stays 11 characters behind until the stream ends. Only text that is the start of the tag can turn into a tag split across chunks, so only such an ending needs holding.

Measured on 2026-12-11 by the terminal-handoff spike for ADR-385 (qa/ratatui-terminal-handoff-2026-12-11/README.md, section "Where the first word waits", on branch docs/ratatui-terminal-client-adr; the spike changed no product code). With a stand-in provider sending 20 words a second, the first word waited 195 to 202 ms inside the gate and every word a median of 102 to 104 ms, in every run and under any UI, because the gate sits below all of them.

The goal is that ordinary text leaves the gate with the chunk that brought it, with the protection unchanged: no part of a tool-call tag may reach the transcript, and what counts as a tool call stays the final parser's decision.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Ordinary reply text reaches the live transcript from the same stream chunk that delivered it; only trailing white space waits for the next visible character
- [x] #2 No part of a tool-call opening tag reaches the live transcript, wherever the tag is split across two or more chunks
- [x] #3 Text that only ends like the start of a tool-call tag is held for that ending alone, and is released as soon as the next chunk shows it is not a tag
- [x] #4 For every chunking, the text streamed live plus the end-of-stream tail equals the final parser's visible text; what counts as a tool call is unchanged
- [x] #5 The gate's scan and copy work per chunk stays bounded by the chunk plus the length of the tag
- [x] #6 The time a word of a 20-words-a-second reply waits in the gate is measured before and after the change and recorded in the notes
- [x] #7 The end-to-end test for a proprietary thinking block attached to a still-empty reply (TASK-34100.5.2.1) still reaches that state with the new gate, and still fails without that task's fix
- [x] #8 When a reply's stream fails part-way, the partial reply kept in the transcript holds all of the text that had arrived, and an end-to-end test fails if its last characters go missing
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Read the gate, the final parser (FENCE_OPEN, split_visible_text_and_tool_call), the caller in Chat/console_streaming_request.py and commit d1769c2aab, and look in git history, backlog tasks and tests for a reason the fixed 11-character holdback is needed. Stop and report if there is one.
2. Baseline on unchanged dev: Tests/Agents and the Console tests that drive the gate.
3. RED: new tests in Tests/Agents/test_agent_stream.py. Plain text is returned by the feed that received it; a tag cut at every position into two or more chunks is never partly returned; a tag start that turns out not to be a tag is held alone and released by the next chunk; the live text is at every step the start of the final visible text; work per chunk stays bounded on chunks that end in a tag start. Record which fail on the current code.
4. In StreamGate.feed, when the pending text holds no complete tag, hold the longest ending that is a proper start of FENCE_OPEN (nothing when there is none) in place of the last 11 characters. Change nothing else: white space, candidate, confirmation, flush_tail and result stay as they are, and Agents/agent_runtime.py is not touched.
5. Mutation checks on the new hold (hold nothing, never hold the longest start, hold the shortest match): the protection tests must fail under each.
6. Run Tests/Agents, the Console tests that drive the gate, the ruff gate and scripts/preflight.sh; compare with the baseline.
7. Measure the gate's hold per word at 20 words a second before and after.

ADR required: no
ADR path: N/A
Reason: a local change to when already-visible text is released, under the existing fenced-call protocol; the final parser stays the authority.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Summary.** `StreamGate.feed` now holds back only the longest ending of the pending text that is a proper start of the tool-call tag (`FENCE_OPEN`), and nothing when there is none. All other text leaves the gate with the chunk that brought it. The white-space rule, the candidate and confirmation steps, `flush_tail` and `result` are as they were, and `Agents/agent_runtime.py` (the final parser) is not touched.

**Why the protection is unchanged.** A tag split across chunks is, until its last character arrives, a proper start of `FENCE_OPEN` at the very end of the text received so far. The longest such ending contains every shorter one, so holding it holds every possible split tag; the text before it can no longer become part of a tag. Step 1 of the plan found no other reason for the fixed 11 characters: commit d1769c2aab (TASK-33274 CON-03) gives only "delimiter overlap", and no backlog task or test asks for more.

**What changes besides the delay.** Two side effects of the old holdback go away; neither was a protection, and replies longer than 11 characters already behaved this way:
- A reply shorter than 12 characters reaches the store while the stream is open. Before, it arrived only in `flush_tail`, after the stream ended.
- When a provider stream raises part-way, the partial reply left in the store ends where the stream did, less trailing white space or a possible tag start. Before, its last 11 characters were missing.

**One existing test depended on the first side effect** (the change was meant to leave every existing test passing unchanged; AC 7 was added for this). `test_the_real_stream_loop_attaches_the_block_before_the_answer_and_survives` in `Tests/Chat/test_console_live_reply_output_proprietary_thinking.py` (TASK-34100.5.2.1) scripted the answer "Hi." and needed the gate to keep it until the stream ended, so that the proprietary thinking block was attached to a reply that was still empty. Unchanged, it fails with the new gate: its first probe sees the answer. TASK-34100.5.2.1 names two ways into that state, an answer of up to 11 characters or a round that only calls tools. The test now uses the second: the scripted server plays a round with reasoning and a native tool call, then the "Hi." answer. Its two probe assertions are unchanged, and a new assertion pins the premise (the steps are model, tool call, tool result, model). Checked both ways: it passes with the old gate and with the new one, and fails on both with the store fix d3b048d85b reverted (`AttributeError: 'ProprietaryThinkingBlock' object has no attribute 'text'`). Swapping the expected order was rejected: `has_live_reply_output` answers from non-empty content before it reads thinking blocks, so the test would then pass without the fix. The owner chose on 2026-12-12 to keep the reworked test rather than leave the gate as it was.

**Tests** (`Tests/Agents/test_agent_stream.py`: the 24 existing tests unchanged, 64 new cases).
- On the unchanged gate 29 of the new cases fail: plain text returned by the feed that received it (AC 1), trailing white space waits alone (AC 1), text before a split tag is out at once (9 of 11 splits; at splits 10 and 11 the old hold happens to be the same), a tag start that is not a tag waits alone for one chunk (11, AC 3), only the part that can still become the tag is held (AC 3), and live text is behind the fed text only by white space and a tag start (6).
- The other new cases pass on both gates by design. They pin the protection: every cut of the tag into 2, 3 and 4 chunks after six kinds of preceding text lets none of it out of `feed` (AC 2); the live text is at every step the start of the final parser's visible text (AC 4); chunks that end in a tag start do bounded scan and copy work (AC 5).
- Eight mutants of the new hold are each caught: hold nothing (55 failures), never hold the longest start (29), never hold a single backtick (30), take the shortest matching start (36), hold a start only when it is the whole pending text (46), show the held text as well (72), forget the held text (66), and the old fixed holdback (29, the same cases as on the unchanged gate).

**Measurements** (AC 6; 2026-12-12, 400 words, one every 50 ms, as in the spike).
- Gate alone on a virtual clock: the first word waited 200 ms before and 0 ms after; every word a median of 100 ms (mean 113) before and 0 ms after. The space after a word still waits for the next word (150 ms before, 50 ms after). Characters behind after a chunk: 11 before, 1 after (that space).
- Real stream loop (paced fake provider, real gateway, loop and store), three alternating runs each: first word in the store after 234, 234 and 239 ms before, 100, 97 and 101 ms after; every word a median of 105 to 106 ms before, 0.7 to 0.8 ms after (95th percentile 159 to 165 ms before, 1.3 to 1.4 ms after).
- The time still left on the first chunk is spent before the gate sees it: in one staged run 81.1 ms from the provider's yield to the gate, 0.03 ms in the gate, 0.1 ms from the gate to the store. Later chunks take a median of 0.6 ms to reach the gate. That first-chunk delay is outside this task and was not looked into.

**Verification** (2026-12-12, Windows, private test profile, branch `perf/stream-gate-prefix-holdback`; dev at 3a9adfec6a, then rebased onto 87e7233194, which adds one docs file).
- `Tests/Agents/test_agent_stream.py`: 88 passed.
- `Tests/Agents` as a whole (`-n 6`): 185 failed, 4907 passed, 568 errors with the change; on unchanged dev 185 failed in `Tests/Agents` as well (4881 passed and 566 errors in a run that also held four Console files). The failures are this machine's known local families. Thirteen node ids differed between the two runs (11 failed only after, 2 errors only after; 11 failed only before); run alternately on both gates they failed in shifting subsets on both (5 failed and 2 errors, 5 and 2, 2 and 1, 3 and 1), so they are flakes here, not the change.
- `Tests/Chat/test_console_redirect_stream_cut.py`, `test_console_live_reply_output_proprietary_thinking.py`, `test_kimi_zai_native_tools.py` and `test_qwencloud_native_tools.py`: all pass except `test_qwencloud_partial_call_cancellation_never_executes[responses]` and `[chat_completions]`, which fail the same way on unchanged dev on this machine (`assert not server.stall_timed_out.is_set()`).
- The six targets CI's light tier selects for this change (`scripts/ci/tier_policy.py::select_changes`): 161 passed.
- Wider check, 66 test files chosen because they drive or observe the stream (they name the gate, write stream chunks through a real bridge or runtime, speak of first tokens or mid-stream state, or cover the failed-call rollback). With the change 4,869 cases passed and 561 failed or errored, on a machine other sessions were loading. Those 561 were then run on the unchanged gate and again on the changed one: 482 fail on both and 73 pass on both. The other 6 differed (4 failed only with the change, 2 only without); none of the 6 calls `StreamGate.feed` (counted by a scratch pytest plugin: 0 calls each, against 1 to 3 for tests that do stream), so the change cannot reach them. Over three runs on each gate their results kept changing: two failed every time on the unchanged gate, three changed on both, and one (a Personas screen focus assertion) passed every time on the unchanged gate and failed 2 of its 4 runs with the change. So no failure in this set comes from the change. Of the 482, 275 are `RecoveryRequired: raw_source_selection_changed`, 56 are test doubles that lack an attribute or argument the product now uses, and 20 are a `GoalBindingRef` validation error; each count is the same on both gates.
- Ruff gate (`python Tests/lint/ruff_gate.py`, ruff 0.16.6) exits 0; `ruff check tldw_chatbook --select F` and `ruff format --check` on the three changed Python files pass.
- `scripts/preflight.sh`: 12 of 13 checks pass. "Canvas Mermaid generated assets" fails here because it wants Python 3.12.11 and this machine has 3.12.10; it does not involve this change.

**Not verified.** No Linux run and no full suite: the rest of the suite is left to CI. The 482 tests that fail on both gates here could not show a difference either way. The app was not launched; the gate has no UI of its own and the real stream loop was driven in tests and in the timing probe.

**Comments brought up to date** (2026-12-12, at the owner's request; comments only, no test data or assertion changed). `Tests/Chat/test_kimi_zai_native_tools.py` and `Tests/Chat/test_qwencloud_native_tools.py` said the gate keeps a fence-sized suffix, which is why they pad their checkpoint text; `Tests/Chat/test_console_project_instruction_traces.py` said the gate holds back a short tail of a failed attempt's partial reply. Each now says what the gate does. Checked before rewording, with temporary edits that were reverted: with the padding removed, the two Kimi and Z.ai cancellation cases still pass; with `reply.content == _PARTIAL` in place of the prefix check, all four cases of the retry test pass. The Qwen cancellation cases fail on this machine on either gate, so that file's comment rests on the gate tests. The padding itself is left as it was.

**Kept partial pinned end to end** (AC 8, added 2026-12-12 at the owner's request). `test_a_retry_after_a_mid_stream_failure_replaces_the_partial_reply` in `Tests/Chat/test_console_project_instruction_traces.py` accepted any prefix of the failed attempt's text; it now requires all of it (`reply.content == _PARTIAL`). With the old gate its two cases where the retries run out fail (`'The ca' == 'The capital of Fr'`: the last 11 characters are missing); with the new gate all four cases pass. The two cases where the retry succeeds do not reach that assertion.

**Files.** `tldw_chatbook/Agents/agent_stream.py` (the only product file), `Tests/Agents/test_agent_stream.py`, `Tests/Chat/test_console_live_reply_output_proprietary_thinking.py`, two test files with a comment change only (`Tests/Chat/test_kimi_zai_native_tools.py`, `Tests/Chat/test_qwencloud_native_tools.py`), `Tests/Chat/test_console_project_instruction_traces.py` (a comment and the one assertion above), this task file. No User Guide page describes the holdback, so none changed. No ADR.

**Closed.** Closed on 2026-12-28 at the owner's request. The change landed in
PR #4163 (merged 2026-12-17).
<!-- SECTION:NOTES:END -->
