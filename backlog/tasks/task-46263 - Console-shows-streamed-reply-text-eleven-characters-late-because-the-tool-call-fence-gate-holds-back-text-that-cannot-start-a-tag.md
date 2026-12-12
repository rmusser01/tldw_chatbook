---
id: TASK-46263
title: >-
  Console shows streamed reply text eleven characters late because the tool-call
  fence gate holds back text that cannot start a tag
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-12T06:42:00Z'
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
- [ ] #1 Ordinary reply text reaches the live transcript from the same stream chunk that delivered it; only trailing white space waits for the next visible character
- [ ] #2 No part of a tool-call opening tag reaches the live transcript, wherever the tag is split across two or more chunks
- [ ] #3 Text that only ends like the start of a tool-call tag is held for that ending alone, and is released as soon as the next chunk shows it is not a tag
- [ ] #4 For every chunking, the text streamed live plus the end-of-stream tail equals the final parser's visible text; what counts as a tool call is unchanged
- [ ] #5 The gate's scan and copy work per chunk stays bounded by the chunk plus the length of the tag
- [ ] #6 The time a word of a 20-words-a-second reply waits in the gate is measured before and after the change and recorded in the notes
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
