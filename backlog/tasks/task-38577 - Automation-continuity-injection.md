---
id: TASK-38577
title: 'Automation continuity injection via Library answer prior_context'
status: Done
assignee: []
created_date: '2026-10-18 17:40'
updated_date: '2026-11-02 09:55'
labels:
  - scheduling
  - parity
dependencies:
  - TASK-38576
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Close hermes-parity gap F2: chatbook automations are stateless per run, so a
recurring question re-answers from scratch and repeats what it already reported.
Injects a bounded continuity block — the definition's last 3 results (with an
`evidence_only` fallback) plus scratch run-state — into the Library answer request
through a new optional `prior_context` parameter on `generate_library_rag_answer` /
`build_library_rag_answer_prompt`, carrying an avoid-repeating instruction. The
pinned system prompt is untouched; the executor module has no prompt seam of its
own (verified). First-run behavior with no history is byte-identical.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 `generate_library_rag_answer` and `build_library_rag_answer_prompt` accept an optional `prior_context` rendered as a labeled block outside the evidence/question fences; the pinned `LIBRARY_RAG_ANSWER_SYSTEM_PROMPT` is unchanged (its pin test still passes)
- [x] #2 The executor passes the last 3 results for the definition, newest first, each truncated to 2,000 chars with a 6,000-char block cap, followed by scratch run-state keys
- [x] #3 `evidence_only` results (answer NULL, summary empty) fall back to title + compact source_refs — the block never contains empty-string entries
- [x] #4 A definition with no prior results and no scratch state passes `prior_context=None` and the request is byte-identical to today's
- [x] #5 Continuity reads results across owner scopes (server-mirrored results included read-only); the stored scope/rag snapshots are never altered
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/238-automation-run-intelligence-local-execution-state.md
Reason: exercises ADR-368's cross-owner continuity-read ruling (decision 3).

Executed from the plan: `Docs/superpowers/plans/2026-10-18-scheduling-run-intelligence.md`
(Task 2). Spec: `Docs/superpowers/specs/2026-10-18-scheduling-run-intelligence-design.md`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

Approach: TDD per the plan brief — failing prompt-rendering tests first (RED:
`TypeError: ... unexpected keyword argument 'prior_context'` on both answer-service
functions) and a failing new continuity module (RED: `ImportError: build_
continuity_block`), then the parameter, the block builder, and the executor
pass-through (GREEN). The pinned system prompt was never edited;
`test_the_system_prompt_pins_the_honesty_contract` passes untouched.

- `Library/library_rag_answer_service.py`: `build_library_rag_answer_prompt`
  and `generate_library_rag_answer` gain keyword-only `prior_context:
  str | None = None`. The block renders as `## Earlier runs — already
  reported (do not repeat)` + the context + the avoid-repeating sentence,
  BEFORE the evidence fence and outside both fences (spec B2: the app's own
  statement about history, the coverage-note rule, never a second evidence
  source). Blank/None context renders nothing — byte-identical output
  (pinned by `test_no_prior_context_is_byte_identical`); `prior_context`
  never reaches the no-evidence early return, which makes no call at all.
  `LIBRARY_RAG_ANSWER_SYSTEM_PROMPT` untouched.
- `Scheduling/automation_execution.py`: `build_continuity_block(db,
  definition_id) -> str | None` — the definition's newest 3
  `automation_results` (`list_automation_results(None, definition_id=...,
  limit=3)`; `owner_id=None` passed explicitly because the parameter has no
  default — and None IS the cross-owner read, ADR-368 decision 3: a
  definition's history is its history whichever side executed it, read-only,
  snapshots never altered), each rendered as one `- ` line truncated to
  2,000 chars; `evidence_only` rows (no answer, empty summary) fall back to
  `title — compact source_refs` (400-char bound) so no entry is ever an
  empty string; then scratch run-state keys (sorted, `note[key]: json`,
  500-char bound), reserved keys excluded by `RunStateService.scratch`;
  whole block capped at 6,000 chars; `None` when nothing exists; the whole
  body is fail-soft (`logger.warning`, `None`) — continuity is best-effort
  and never raises into a run. Bounds live in named `_CONTINUITY_*`
  constants. The executor reaches the DB off the app instance the way
  `run_library_rag_search` reaches `library_rag_search_service`
  (`_prior_context_for`: `app.scheduling_service.db`, the exact object the
  handler is wired with in `app_feature_glue.py`), and the read runs
  through `asyncio.to_thread` (the loop's DB-from-async convention). No
  app-carried DB or no definition id → `prior_context=None`.
- Brief adaptations against real signatures (orientation-comment cases):
  the prompt tests call the shipping builder over the shipping bundle
  builder (`build_library_rag_evidence_bundle`) rather than a `results=`
  kwarg the builder does not take; the brief's `prompt.count("<evidence>")
  == 1` assertion (no angle-bracket tags exist in this prompt) became the
  equivalent `prompt.count("UNTRUSTED EVIDENCE BEGIN") == 1`;
  `ScheduledTasksDB` is constructed with the Task-1 test idiom
  (`str(path), client_id="t"`) — the real constructor's first parameter is
  `db_path`, not `path`; `create_automation_result`'s keyword form matched
  the real signature as-is.
- Test-side rider: the two signature-strict
  `_fake_generate_library_rag_answer` seams in
  `Tests/Scheduling/test_automation_end_to_end.py` and
  `test_authoring_end_to_end.py` gained `prior_context=None` (no `**kwargs`,
  so the new keyword would have raised `TypeError` inside the contained run
  on a clean env — both tests fail in this local env at base for unrelated
  config-participant reasons, verified identical on a pristine base
  worktree).
- Tests: `Tests/Scheduling/test_automation_continuity.py` (new) — the
  brief's two tests plus cross-owner blending, scratch-after-results with
  reserved-key exclusion, scratch-only block, fail-soft on a broken DB, and
  two executor pass-through pins (block reaches the generate seam;
  first-run passes `None`). `Tests/Library/test_library_rag_answer_
  service.py` — the brief's two prompt tests (adapted to the real builder
  shape, assertions otherwise verbatim) plus a generate→user-message
  pass-through pin in the module's Contract-3 style.

Modified/added files: `tldw_chatbook/Library/library_rag_answer_service.py`,
`tldw_chatbook/Scheduling/automation_execution.py`,
`Tests/Scheduling/test_automation_continuity.py` (new),
`Tests/Library/test_library_rag_answer_service.py`,
`Tests/Scheduling/test_automation_end_to_end.py`,
`Tests/Scheduling/test_authoring_end_to_end.py` (fake-signature riders).

Verification (worktree `.worktrees/feat-38576-run-intel`):
`Tests/Scheduling/test_automation_continuity.py` +
`Tests/Library/test_library_rag_answer_service.py` 77 passed (incl. the
untouched system-prompt pin); `Tests/Scheduling/test_automation_run_state.py`
+ `test_automation_handler.py` +
`Tests/Library/test_library_rag_answer_provider_resolution.py` 40 passed;
`Tests/Scheduling/test_automation_execution.py` 21 passed / 8 failed and the
two e2e modules' failures — all byte-identical on a pristine base-commit
worktree (pre-existing local-env config-participant
`raw_source_selection_changed` noise, ledger-documented; not chased).
