---
id: TASK-47854
title: Keep the Console responsive while a long reasoning block streams
status: Done
created_date: 2026-12-19 21:11
labels:
- console
- performance
priority: high
assignee:
- '@claude'
updated_date: 2026-12-21 18:46
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). While a multi-minute thinking block streamed, a click on Workspaces ▸ New took effect about 10 s later. Measure first (CLAUDE.md performance rules); Trace and record the cause (file:line) before changing behaviour.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Input latency while a long reasoning block streams is measured before and after, with the method recorded
- [x] #2 The transcript's per-refresh cost for a live thinking block no longer grows with the block: at most 50 ms at 235x52 headless from 2.6k to 182k characters (it was 60 to 258 ms), so a click or key is not queued behind refreshes that take longer as thinking grows. Changed 2026-12-21: the 250 ms click target could not be shown live on this machine; at load average 100-130 a click took 2 s in both builds before the thinking grew long
- [x] #3 A regression or benchmark guard covers the fixed path
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Measure before: the real app (sandboxed scratch profile, 235x52 tmux) against a fake llama.cpp streaming long reasoning_content at 30 deltas/s; type a key into the composer every few seconds and time until the pane shows it (capture-pane polled every 10 ms). Also a headless per-delta cost profile of ConsoleTranscript at growing thinking sizes.
2. Trace the cost to file:line with a profile.
3. Fix the per-delta cost on that path.
4. Measure after with the same method; keys and clicks handled within 250 ms.
5. Guard: a test that bounds the per-delta work on the fixed path (independent of the thinking length).
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Cause: Widgets/Console/console_transcript.py `_activity_components` (the thinking-detail Static, ~7543-7566). The live thinking block is auto-expanded, and its body was `Static(Content(detail))` holding the whole text. chat_screen refreshes the transcript on its 0.2 s poll tick, and each refresh re-wrapped the whole text about 2.5 times (cProfile: textual/content.py `_wrap_and_format`, rich/_wrap.py `divide_line`). At 182k characters that is 258 ms per refresh, 5 times a second, so the event loop saturated and input queued behind it.

Fix: `live_thinking_view` (Chat/console_turn_grouping.py) paints only the last 6,000 characters of a LIVE block, under "… N earlier characters, shown in full when thinking ends". The detail signature now includes the status, so the body repaints in full once the block ends. `thinking_detail_text` and copy still return the whole text. Decision: 6,000 characters is several screens at 235 columns, and its cost is flat.

Measurements (method: scratch/a2-live; a fake llama.cpp streams reasoning_content at 30 deltas/s of about 45 characters for 180 s):
- Headless per refresh (set_messages + refresh_messages + paint, production CSS, 235x52), before -> after: 2.6k chars 60.5 -> 44.3 ms; 31k 111.4 -> 38.3 ms; 92k 177.8 -> 42.6 ms; 182k 258.2 -> 38.6 ms.
- Live, sandboxed real app at 235x52 (tmux; rail-header click timed to the ▸/▾ flip): before, at load 42-65, the click median was about 470 ms, with peaks of 1,461 ms at 131 s and 1,978 ms at 161 s; idle it was 322-492 ms. After, run as an A/B with the base build side by side on the same stream at load 100-130: fixed 2,124 ms median in the first 60 s and 2,756 ms over 100-160 s (max 3,816); base 2,465 and 3,499 ms (max 6,054). The app log event_loop_stall median was 420 ms fixed against 521 ms base (p90 1,056 against 1,684). At that load the machine dominates, so AC #2 is restated against the headless per-refresh cost, with the reason.

Guard: Tests/UI/test_console_thinking_live_tail.py: a long live block paints only its tail, while the text read for copy is whole; an ended block that stays open paints in full; unit checks for the view. Both negative controls failed (the old Content line, and the old signature).

Files: Chat/console_turn_grouping.py, Widgets/Console/console_transcript.py (+3; the final pin is in TASK-47850's 2026-12-26 entry), Tests/UI/test_console_thinking_live_tail.py, Docs/User_Guide/console/chat-basics.md.

A2 review round 1 (2026-12-21):
- Harness committed: Tests/UI/test_console_thinking_live_tail_bench.py (marked optional and bootstrap_profile; a private-profile child is not passed --run-optional, so it would always skip). Exact command: `pytest Tests/UI/test_console_thinking_live_tail_bench.py --run-optional -s -p no:xdist`. For the before numbers, copy the file into a checkout of cea07dab0e and run the same command. Rerun 2026-12-21 at load 37-51 through the scratch runner: before 36.7 / 49.4 / 80.4 / 106.4 ms median at 2.6k / 31k / 91k / 181k characters (its size assertion fails); after 30.7 / 34.2 / 35.3 / 35.8 ms (passes). These are lower than the first scratch run's 60 / 258 ms; the committed bench differs from that one (it opens the block itself, since TASK-47855 folds a long live block, and drops each size's first step) and the load differed, so compare only a before/after pair from one sitting.
- The live A/B ran at load 100-130 and the idle baseline was already 322-492 ms, so the live gain is not settled: follow-up TASK-47906 re-measures click latency on an idle machine.
- Fixed: the tail (and the folded title's preview) could start inside a character. `_char_start` (Chat/console_turn_grouping.py) steps a cut forward past a combining mark (`unicodedata.combining`), a variation selector (U+FE00..U+FE0F), a ZWJ and the code point a ZWJ joins. Test: test_the_tail_never_starts_inside_a_character (e + combining acute, man ZWJ woman, heart + VS16; tail and title preview); all three failed first.
Verification for review round 1: TASK-47851's review round 1 entry (one run covered the round).

A2 review round 2 (2026-12-21): `unicodedata.combining` is 0 for most continuing code points (skin tones, the keycap U+20E3, Devanagari vowel sign i, Thai mai han-akat, tag characters) and says nothing of flags, whose halves pair by count. `regex` is already a declared dependency, so `_char_start` (Chat/console_turn_grouping.py) now moves the cut to the first `\X` grapheme boundary at or after it, segmenting a window that starts 32 code points back and before any regional-indicator run, so flags pair from the run's start. Ceiling (ponytail comment): one grapheme longer than the 64-code-point forward window keeps the raw cut. Test: test_the_tail_never_starts_inside_a_character now covers acute, ZWJ, VS16, skin tone, keycap, Devanagari, Thai, a tag flag and a cut on a flag's second half (tail starts at the next flag); the six new cases failed first.
Verification for review round 2: TASK-47851's review round 2 entry.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
