---
id: TASK-48413
title: Split a fenced reply in linear time when its fences do not parse
status: Done
created_date: 2026-12-23 10:34
assignee:
- '@claude'
labels:
- agents
- console
priority: medium
updated_date: 2026-12-23 10:49
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Every fenced model reply is split into its visible text and its tool call (the stream gate's final result, the loop's turn classification, the Console bridge and request checks). For each tool-call tag that does not parse, the split parses the whole rest of the reply again, so a reply with thousands of unparsed fences (bad JSON repeated by a looping local model, look-alike tags, tags with no line end) takes time that grows fourfold per doubling: 16k bad fences take about 220 ms and 32k about a second. Found in the TASK-48402 review round 8. The split should take time in proportion to the reply's length and choose the same text and call as before.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A reply carrying tens of thousands of fences that do not parse is split in time linear in its length
- [x] #2 The visible text and the call chosen are unchanged for every reply: a differential check against the previous split over generated adversarial replies finds no difference
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Tests first in Tests/Agents/test_tool_protocol.py: a split of 64k bad-JSON and look-alike fences and 128k tags with no line end within a generous bound; show them red at 34ff613a74.
2. Share one bounded scan between split_visible_text_and_tool_call and text_beside_tool_fence: a tag's line is checked first with the parser's rule, and each tag is parsed from a slice that ends at its own closing backticks.
3. Differential check of the old split (and the old recursive fence cut) against the new over the TASK-48402 round-8 adversarial generator.
4. Mutation: the unbounded slice restored must turn the linear-time tests red.
5. Pin by the fix's own lines if it grows the file; notes; Done.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Implemented: splitting a fenced reply into its visible text and its call takes linear time, whatever its fences.

- split_visible_text_and_tool_call (Agents/agent_runtime.py) parsed every tag from text[idx:], the whole rest of the reply, so each tag that did not parse cost the reply's length again: 64k bad-JSON or look-alike fences, or 128k tags with no line end, took 4 s or more. It now shares one scan with text_beside_tool_fence, the new generator _parsed_fences, which yields each fence the parser takes as (start, end, call). That scan is TASK-48402 round 8's: a tag's line is checked first with the parser's own rule (whitespace, then LF), a close is searched only after a tag line the parser takes, and the tag is parsed from a slice ending at its own close. The split returns on the first fence; the cut joins the text between them.
- Equivalence: the parser reads a fence only up to its first close after the tag line, so the bounded slice parses exactly as the whole rest did, and a tag the line check refuses is one the parser refuses. A differential check against the previous split over the TASK-48402 round-8 reviewer's adversarial generator (60,044 cases, 27,025 of them with a call) found 0 mismatches, and the fence cut still matches the old recursive version on its 60,044 cases.
- Timing: 8k / 16k / 32k / 64k bad-JSON fences 28.3 / 52.2 / 95.3 / 178.0 ms (json errors dominate); look-alike tags 2.7 to 21.3 ms; tags with no line end 2.4 to 23.1 ms.
- Tests (red at 34ff613a74): Tests/Agents/test_tool_protocol.py::test_split_of_many_unparsed_fences_is_linear[bad-json|look-alike|no-line-end] (1 s bound; each also checks a real fence after them is still found). Mutation: the old unbounded text[idx:] parse restored turns all three red.
- Callers (StreamGate.result, the loop's turn classification, console_agent_bridge, console_prepared_request, agent_request_execution) are unchanged and see the same results.
- ID: origin/dev had reached TASK-48341, other worktrees TASK-48412 and every ref TASK-48411, so the task was created with --id TASK-48413.
- Plan: steps 1 and 2 were reworded once TASK-48402's round-8 commit was amended (its sha, and the tag-line check that replaced a stop at a tag with no newline and close); a first draft's 2 s bound at 64k each let the old split pass for tags with no line end (about 1.9 s), so the bound is 1 s and that shape uses 128k tags.
- Pin: agent_runtime.py 4,326 -> 4,332 (+6), dated.
- Files: tldw_chatbook/Agents/agent_runtime.py, Tests/Agents/test_tool_protocol.py, Tests/Architecture/test_module_size_ratchet.py.
**PR #4418 review fixes (2026-12-26).** The fence scan now decodes each fence's JSON before it seeks the close (see TASK-48402), so ``` inside a string argument no longer ends a fence. It stays linear. A strict JSON string holds no raw line end, and a backtick outside a string fails the decode, so each decode stops by the next tag line. RecursionError and the too-long-int ValueError still count as a bad body, never a failed run. Each decode reads only up to the next tag line (_NEXT_TAG), because a JSONDecodeError counts the lines before its position: decoding the whole reply from each fence made the existing 64k bad-JSON case quadratic (measured standalone: 4,545, 9,090 and 18,181 failing decodes took 144, 496 and 2,230 ms). Within that span the decode reads the same characters and stops at the same place, so the result is unchanged. The existing linear-time tests pass unchanged, and a new 'in-string' case, a code block in a string that the next tag line ends, is pinned beside them.
**PR #4418 review round 2, 2026-12-26.** (Nit) Residual case, recorded and not fixed: a cut-off fenced call is still not seen as cut off when a string argument holds a raw line break (a real newline, not \n) and a ``` comes after it. Strict JSON stops the decode at the raw line break ("Invalid control character"), so _close_fence seeks the close from there and takes the code block's ``` for the fence's close: a closed, malformed fence, so the turn counts as text and the run ends on the reply as written. Checked on the worktree: the escaped form is cut back to the text before the fence, the raw form is returned unchanged. The notes above (and TASK-48402's "Kept edge") recorded this edge only for complete fences. A lenient decode (strict=False) to find where the string ends would close it, but was not taken: it lets a string run across lines, so a finished but malformed call whose string holds a ```tool_call line would read as cut off, and it changes _close_fence, which the parser, the split and the cut share and TASK-48402's differential checks pinned. User Guide: "(even one whose arguments hold a code block)" now adds "as long as the model wrote the call correctly up to where it stopped", and the missed case is named in plain words.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
