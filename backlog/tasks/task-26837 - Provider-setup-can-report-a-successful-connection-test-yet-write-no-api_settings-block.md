---
id: TASK-26837
title: >-
  Provider setup can report a successful connection test yet write no
  api_settings block
status: Done
assignee:
  - '@claude'
created_date: '2026-08-31 20:05'
labels:
  - console
  - ux-review
  - follow-up
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
During the 2026-08-30 Console review a first-run setup completed for a local provider whose connection test had just reported success, and the finished config contained no api_settings entry for it at all -- the summary screen reported 'no credentials or saved endpoint' for the provider it had just verified. TASK-25817 originally attributed this to the resume checkpoint dropping the endpoint; that was traced to code and disproved (the checkpoint is not the applied configuration, and the endpoint is deliberately scrubbed from step memory). The commit path itself was never examined, so the behaviour that produced an unusable configuration is still unexplained.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Completing the provider step for a local provider writes an api_settings entry that can reach that provider (amended 2026-11-28, TASK-34100.7 review r1-07: the entry is written when the user leaves the Model step, by picking a model or by skipping it; leaving setup between Provider and Model still writes nothing, by design, and the finish-later message says so)
- [x] #2 A successful connection test cannot be followed by a summary reporting the same provider as unconfigured
- [x] #3 The conditions under which provider commit is skipped are covered by a test
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Closed by TASK-34100.7 AC#1's credential-only save (group g01, 2026-11-28). The commit path was examined: the Provider step only stages, and the Model step's no-model commit returned skip-safe with nothing written, so a passed connection test could end with no `api_settings` block.
1. RED: a mounted test drives a local provider (llama.cpp) through a passed Test connection, skips Model and asserts an `api_settings` entry with the tested endpoint, and a Summary that names the provider as saved.
2. Fix: the shared credential-only save (see TASK-34100.7's plan).
3. AC#3: one test pins each condition of the Model commit: no staged provider writes nothing; a staged provider with no model writes the connection only; a staged provider with a model writes the connection and the default.
<!-- SECTION:PLAN:END -->

## Renumbering

Filed as TASK-25887 on 2026-08-31 20:05. `dev` merged its own TASK-25887 on
2026-09-01 05:15, and the backlog guard flagged the duplicate.

Deviation from the 2026-08-21 owner rule (TASK-19601), stated so it is not read
as an oversight: by that rule the OLDER arrival keeps the id, which would be
this task. It moves the other way because dev's task is already MERGED and may
carry references an unmerged PR cannot see, while this one has no blast radius.
Renumbered to 26837 (next free after sweeping all refs; max was 26836).

This is the fourth such collision for this review's tasks in two days -- the
backlog CLI mints against the local checkout only, so a branch that sits open
across other merges will keep losing the race.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Closed by TASK-34100.7 AC#1 (group g01, 2026-11-28, branch `fix/task-34100.7-model-skip-keeps-key`).

**Root cause (the commit path, examined).** The Provider step only stages the connection in memory. The first write happened in `ModelStep.commit`, whose skip-safe branch returned `(True, "")` with nothing saved when no model was chosen. A passed connection test followed by Next on Model therefore wrote no `api_settings` block. The Summary then read the template's `chat_defaults` provider and blamed the user ('✗ Provider — no credentials or saved endpoint').

**Fix.** That branch now saves the staged connection on its own: a credential-only `ProviderSetupMutation` (endpoint, credential, `provider_setup.confirmed`; no `chat_defaults` and no model key), behind a confirm. The details are in TASK-34100.7's notes.

**Evidence.**
- AC#1/#2: `Tests/UI/test_first_run_model_skip_keeps_key.py::test_a_skip_after_a_passed_test_saves_the_server_and_names_the_model` runs a passed Test connection, a skip, `api_settings.llama_cpp.api_url` set to the tested endpoint, `chat_defaults` unchanged, and a Summary reading "✓ Provider — llama.cpp (connection saved)". It is red on base 2df861ec7d.
- Live against a real llama-server on 127.0.0.1:8182: Test connection passed ("✓ Connected — llama.cpp returned 2 models"), the skip saved `api_url = http://127.0.0.1:8182`, and the Summary showed the provider as saved (`setup-wizard-ux-qa/evidence/g01v6-repick-llama/03`, `10`, `12`).
- AC#3: `test_the_model_commit_writes_nothing_the_connection_or_both` pins each condition on real config. Nothing is staged: nothing is written. A connection and no model: the connection alone. A connection and a model: the connection and the default. It is red on base.
- One state still writes nothing, on purpose: leaving setup after Provider and before Model (finish later, Esc, quit). The finish-later message says the connection "is staged only in this wizard and has not been saved", and the checkpoint never keeps secrets.

**Review round r1 (2026-11-28).** r1-07 (nit) taken: AC#1 now says, with a dated amendment, that the entry is written when the user leaves Model (a pick or a skip), and that leaving setup between Provider and Model still writes nothing, by design. AC#2 was not fully true before this round: after a skip for a provider other than the default's, the Summary read "✓ Provider — OpenAI" (F1), and after a failed check plus a skip it read "✗ Provider — no credentials or saved endpoint" over the saved address (found live, `setup-wizard-ux-qa/evidence/g01v6-r1-skip-server-down/07-summary.txt`). Both now name the saved connection: "✓ Provider — Anthropic (connection saved)", "✗ Provider — llama.cpp — saved, but the server couldn't be reached when models were checked" (`…/g01v6-r1-skip-anthropic/07`, `…/g01v6-r1-skip-server-down/13`), and so does a Summary resumed after quitting (`…/g01v6-r1-skip-anthropic/09`). Details in TASK-34100.7's "Review round r1".

**Review round r2 fixes (2026-11-28).** g01-r2-01 (Major) reopened AC#2's second half. r1 kept the Summary's config rows only when the default's provider was the one skipped, so after an Anthropic skip beside a saved, keyed OpenAI default, the Summary read "✗ Default model — not chosen" over a default Console could chat on. The Summary now decides by whether the default can chat (provider readiness): "✓ Default model — OpenAI · gpt-5.6-terra (unchanged; Anthropic saved with no model)", with Start chatting. It still names the saved connection when the default cannot chat. The test, `Tests/UI/test_first_run_model_skip_summary.py::test_a_skip_beside_a_default_that_can_chat_keeps_that_default`, is red on 8ba2baefd1. Live: `setup-wizard-ux-qa/evidence/g01v6-r2-live/07`. The branch's mounted skip tests moved from Tests/Wizards to Tests/UI and are censused in the UI PR gate; the paths above are updated. Details are in TASK-34100.7's "Review round r2 fixes".

**Rebase onto dev 267318a175 (2026-11-28).** No change to this task's code; see TASK-34100.7.
<!-- SECTION:NOTES:END -->
