---
id: TASK-42900
title: >-
  Console: rule learning and judging with claude-haiku-4-5 never yield a usable
  result, and invalid_candidate shows the generic copy
status: To Do
assignee: []
created_date: '2026-11-28 19:25'
labels:
  - console
  - response-rules
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On claude-haiku-4-5, response rules cannot be learned and semantic checks never reach a verdict. Seen live on 2026-11-28 (real app, isolated profiles, haiku through the review proxy) while checking TASK-33620.1.1:
- `/omfg` with two different complaints made six helper requests (three per complaint), and every draft was refused as `invalid_candidate`. The status read "Couldn't verify. Your draft is retained; review it and try again.", because `REASON_COPY` has no entry for `invalid_candidate` and the generic fallback is shown. That copy gives the user nothing to act on, and the rules manager cannot Test the retained draft, which has no rule.
- With a semantic rule active (seeded for the check), every judge call reached the provider and came back `judge_result_unavailable`, so each answer read "Couldn't verify".
- On gpt-4.1-mini, `/omfg` drafted a rule but stopped at `feedback_out_of_scope`. Testing the edited draft then returned `helper_unavailable`.

The drafting parse and the judge parse both feed the model's text straight to `json.loads`, with no response-format request and no tolerance for fenced or prefaced JSON. That is the likely cause, but it is unconfirmed: the responses were not captured.

Evidence:
- `tools/evidence/bd5/ES/90-91*`: the haiku `/omfg` runs.
- `92-94*`: the gpt-4.1-mini draft and Test.
- `95-99*`: the judged replies and the proxy request log.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The real helper outputs from claude-haiku-4-5 for `/omfg` drafting and for a semantic judge call are captured, and the reason they are refused is recorded.
- [ ] #2 With claude-haiku-4-5, `/omfg` can learn a rule from a clear complaint about a completed answer, and a semantic rule can reach a pass or violation verdict, or the limitation is stated where the user sees it.
- [ ] #3 Every learning reason the user can see, including `invalid_candidate`, has specific copy saying what happened and what to do next.
- [ ] #4 Tests pin the parsing behavior and the copy.
<!-- AC:END -->
