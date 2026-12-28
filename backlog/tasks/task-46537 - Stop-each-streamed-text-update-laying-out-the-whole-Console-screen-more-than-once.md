---
id: TASK-46537
title: Stop each streamed text update laying out the whole Console screen more than once
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-12 10:05'
labels:
  - console
  - performance
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
While a reply streams, every text update of the Console transcript lays out the whole screen, and the cost of one layout grows with the number of mounted turns. Three things make it worse than it has to be, all measured on 2026-12-11/12 (dev 3a9adfec6a, Windows, real app on screen, 400 words streamed in 20.4 s; study in the shared notes file `console-stream-layout-findings.md`):

1. The streamed paragraph asks for a layout on every update, though only 47 of 100 updates per reply changed its height.
2. Every update that does change the height is followed by a second whole-screen layout, asked for when the paragraph, its Markdown widget and the transcript record their new size. The other transcript rows have not asked for that second layout since 2026-11-14 (b5116d4690); these three were not covered.
3. The Chat settings summary sits in the Inspector rail, which is collapsed by default. Each context-estimate change (about 0.8 a second during a reply) re-shows its rows inside the hidden rail and repaints one, and Textual answers a repaint of a widget it is not showing by rebuilding its whole widget map (37 to 40 rebuilds per 60 s reply).

Together: 154 whole-screen layout passes per reply where 47 change anything, and about +0.17 UI-thread CPU-seconds per reply for every turn added to a live conversation (3.44 CPU-s per reply at 3 to 8 turns, 8.0 to 8.2 at about 32, quiet machine). The owner chose to fix these three (options A, B and F of the study) on 2026-12-12. Bounding the number of mounted turns (option C) is a separate product decision and is not part of this task.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A streamed text update that leaves the paragraph's wrapped height unchanged repaints the paragraph without asking for a layout, and the new text is what the screen shows
- [x] #2 A streamed text update that changes the paragraph's wrapped height still lays out, the row grows, and a reader following the tail still sees the last line
- [x] #3 Recording a new size on the streamed paragraph, its Markdown widget and the transcript asks for no second layout; the transcript's scrollbar still appears when a conversation first overflows and still tracks the content
- [x] #4 While the Inspector rail is collapsed, a settings-summary change shows no row and asks the screen for no layout and no repaint, and a reader of a hidden row still finds the current text; when the rail opens, its first paint shows every row with the current text and the current shown or hidden state
- [x] #5 With the Inspector rail open the settings summary behaves as before
- [x] #6 A Textual version whose private size hook has another shape leaves the app running on Textual's own behaviour, and a test fails naming the hook
- [x] #7 Tests cover criteria 1 to 6; those for behaviour that changes fail without the change
- [x] #8 CPU and wall-clock time per action are measured on screen before and after at more than one conversation length, with alternated arms and machine load recorded
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. A (height check): the Console's own Markdown paragraph block (`ConsoleRoleplayMarkdownParagraph`, built in `Widgets/Console/console_transcript.py`) overrides the public `Static.update`. When the block is attached, laid out, not auto-width, and the new content wraps to the laid-out number of lines at the laid-out width, it passes `layout=False`. Anything it cannot establish takes Textual's ordinary path.
2. B (no second pass): move the existing `_size_updated` override out of `TranscriptCompositionMixin` into a shared mixin with the same hidden-overflow rule, guarded by a check of the private hook's signature, and add it to the paragraph block and `ConsoleRoleplayMarkdown` (both hidden overflow). `ConsoleTranscript` scrolls, so the hidden-overflow rule does not cover it; it opts in explicitly, on the ground that a scrollbar appearing or disappearing asks for its own layout (`show_vertical_scrollbar` is `layout=True`, and the scrollbar's `display` changes).
3. F (hidden settings rows): `ConsoleSettingsSummary.sync_state` follows the collapsed-rail pattern of TASK-37000 (`hidden_by_console_rail`, `set_display_under_console_rail`, `rebuild_if_deferred`): while the rail hides it, state updates at once, no row is written or shown, and the rail's opening cascade applies the held rows before its layout.
4. Tests: paragraph update with and without a height change in the real transcript; size echo on the three widgets and the ancestor chain of a streamed paragraph; the hook's signature and `layout=False` behaviour; settings summary hidden, opened and open throughout. Run the Console transcript, inspector and layout-request test files.
5. Measure on screen with the study's probe (product parts switched off by the probe on the same build, arms alternated), then lint, preflight and a draft PR to `dev`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Two changes, options A and B of the study; F is dev's own fix since 2026-12-26 (see F below). Option C (bounding the mounted turns) is not part of this.

**Per action, before and after.** These figures were measured on 2026-12-12 on dev `02768d14b8`, which did not have dev's own fix for the hidden settings rows (2026-12-26). "Before" therefore includes that cost, which dev no longer has: against today's dev the gain is smaller. Not re-measured yet. Real app on screen, 2026-12-12, machine 12 to 18% busy, normal speed and priority. One 400-word reply streamed over 20.2 s with 40 keys typed during it. Before and after alternate turn by turn inside one launch; "before" is this build with the three parts switched off at runtime.

| Conversation (messages in the request) | UI-thread CPU per reply | Last line on screen after the stream ends | Key to echo: median / p95 / keys over 100 ms |
| --- | --- | --- | --- |
| 5 to 15 turns (10 to 30) | 3.69 → 2.79 CPU-s (3.45-4.14 → 2.72-2.91) | 601 → 462 ms | 10 ms / 48 ms / 0 of 120 → 10 ms / 46 ms / 0 of 120 |
| 32 to 42 turns (64 to 84) | 5.74 → 4.07 CPU-s (5.42-5.98 → 3.84-4.52) | 658 → 474 ms | 26 ms / 74 ms / 3 of 120 → 18 ms / 63 ms / 1 of 120 |
| 64 to 70 turns (128 to 140) | 8.46 → 5.10 CPU-s (8.30-8.62 → 5.03-5.17) | 641 → 473 ms | 37 ms / 121 ms / 5 of 80 → 24 ms / 79 ms / 0 of 80 |

- Not changed: a streamed word reaches the screen 0.34 to 0.38 s after the provider writes it in both arms (the 0.2 s run poll sets that), and Enter to the provider receiving the request takes 0.4 s in a short conversation and 0.75 s at 64 turns in both.
- Noise: four "after" turns in a launch of their own, at 32 to 38 turns, read 3.81 to 4.19 CPU-s.
- Whole-screen layout passes per reply at 32 to 35 turns (probed launch): 151 and 149 before, 53 and 53 after; 47 or 48 of them change the transcript's height. Repaints asked by hidden settings rows, each of which made Textual rebuild its whole widget map: 19 a reply before, none after.
- The final screen of a "before" turn and of an "after" turn differ in the lines that differ between two turns of one arm (the reply's turn tag, the scrollbar thumb, the tok/s figure, the typed text) and in no other line.
- The "before" at 32 to 42 turns reads lower than the 8.0 to 8.2 CPU-s the study recorded on dev at that length on 2026-12-11. That machine was 28% busy and today's 13%, and CPU-seconds here rise with other programs' load; I did not establish that this is the whole reason. The "before" arm does reproduce the study's pass count on dev (154). Compare the arms inside one launch.
- Earlier the same day, time-scaled (stream and poll 3 times slower) with the first version of F: 16.51 → 11.12 CPU-s at 32 to 42 turns on a machine 50 to 71% busy, and 5.15 → 4.01 at 5 to 15 turns at 18 to 22%.

**A. The streamed paragraph lays out only when its height changes.** `ConsoleStreamedParagraphMixin.update` (new module `Widgets/Console/transcript_layout.py`) is mixed into the Console's Markdown paragraph block only (`block_bases`): Textual re-writes the last paragraph in place on an append and replaces every other block. Before updating it asks the layout's own question, `Visual.get_height(styles, width)` at the content width of the last layout (`outer_size` minus `styles.gutter`, which does not read the compositor's map), and passes `layout=False` when the answer equals the content height of the last layout. Not attached, never laid out, an `auto` width, or content without `get_height`: each answers "lay out", which is Textual's ordinary path. Public Textual API only.

**B. Recording a size asks for no second pass on the paragraph, its Markdown widget and the transcript.** The `_size_updated` override that `TranscriptCompositionMixin` has carried since b5116d4690 moved to `TranscriptSettledSizeMixin`, with the same rule (both overflows hidden). The paragraph block and `ConsoleRoleplayMarkdown` now use it. `ConsoleTranscript` scrolls, so that rule does not cover it; it opts in through `SettledScrollSizeMixin`, on the ground that Textual updates the scrollbar in the same call and a scrollbar that appears or goes asks for a layout itself. The hook is private: `textual_size_hook_is_compatible()` checks its parameters at import, and with another shape the override is not defined at all (one warning is logged and every widget keeps Textual's own behaviour).

**F. Hidden settings rows: now dev's own fix.** This task first had its own version of F. On 2026-12-26 dev fixed the same thing in a simpler way (d002d79459, 3868ad303e, 8c5a56eed6: the rows' display goes through `set_display_under_console_rail`, their text is still written, the button is sized at the rail's opening). At the rebase of 2026-12-28 this task's code for F was dropped for dev's. Dev's code passes this task's tests for F, except one that changed the set of rows while hidden. The app cannot do that: the one product builder of the summary's state always supplies a readiness. Two of the five tests stay because dev's own do not check them: a hidden row asks for no repaint, and the opening's first frame has the current rows.

**Decisions.**
- The mixins live in their own module because `console_transcript.py` is at its size budget (`test_module_size_ratchet.py`); it grew by one line.
- A class that uses `TranscriptSettledSizeMixin` must not watch its own `virtual_size` (with `layout=False` Textual stores it without running watchers). None of the classes does; `library_ingest_canvas.py` and `library_rail.py` hold the only such watchers in the repo and are not touched.
- The new module logs one constant warning; its row in `Docs/security/production-diagnostic-inventory.json` was added after reading the statement (`--statements`). The new test file is in the UI lane census (`scripts/ui_pr_gate_census.txt`).

**Files.** `tldw_chatbook/Widgets/Console/transcript_layout.py` (new), `console_transcript.py`, `console_assistant_turn.py`; tests `Tests/UI/test_console_stream_layout_requests.py` (new, 11 tests) and two added to `Tests/UI/test_console_inspector_rail_deferral.py`; `backlog/docs/lessons-textual.md` and `lessons-testing-evidence.md` (one rule each); the diagnostic inventory and the UI lane census.

**Verified** (branch `perf/console-stream-repaint-layout`, rebased on dev `02768d14b8`, 2026-12-12, Windows 10, Python 3.12.10, Textual 8.2.8):
- New tests: `Tests/UI/test_console_stream_layout_requests.py` (11) and `Tests/UI/test_console_inspector_rail_deferral.py` (16, five of them new) pass. With one part switched off, the tests of that part's changed behaviour fail: A 3, B 2, F 4. Two mutations of A ("always skip the layout", "skip when the text is one line taller") were caught on the first build.
- The 57 test files that name the changed classes (2,188 tests), run whole with the change and with it switched off, before the rebase (dev `cc43a46197`): 137 failed with it and 144 without, 124 in both. `test_roleplay_writer_startup_failure_releases_fork_transition` was deselected; its teardown kills the xdist session with or without the change.
  - 75 of those failures are `RecoveryRequired: raw_source_selection_changed` at setup: transcript test files that carry no profile marker and are in no lane. (Five more of the same kind were counted among the other failures and not rerun this way; they fail alike in both arms.) With the marker applied for the run, 72 of the 75 pass and the same 3 fail in both arms. These are the tail-follow, jump-pill, pruning, windowing and selection tests.
  - 13 tests failed only with the change in that pair of runs and, the nine new behaviour tests aside, 11 only without it. Six more runs of the 68 other failures (three with, three without) and four alternated runs of five candidates alone found none that fails only with the change. Five failed with it once in four runs (the last of them twice in eight) and never without it: `test_console_native_transcript_is_visible_transcript_surface`, `test_console_provider_blocker_exposes_open_settings_action`, `test_console_settings_modal_provider_round_trip_ignores_none_model_sentinel`, `test_real_journey_settings_save_unblocks_console_without_restart`, `test_llamacpp_console_adoption_failure_restores_session_and_requeues`. Their messages are about the setup modal, readiness copy, a config value and a credential-poll tick landing inside a test's injected failure; none is about layout or the settings rows.
  - The "switched off" arm is a scratch pytest plugin loaded through `PYTEST_PLUGINS`, which reaches the child process of a `private_profile_test` (`-p` does not; lessons entry).
- `Tests/UI/test_console_collapsed_inspector_send_layout.py` (TASK-37000's contract on the real Console): 3 passed on a free machine. `test_an_inspector_opened_after_chat_switches_matches_one_open_throughout` failed once while another suite was running; under 18 busy loops it failed 3 of 3 with the change and 3 of 3 without, on the same staged-context-tray rows.
- After the rebase: the new tests and the part-off counts again; the CI light-job plan for this diff (8 files, 101 passed); `Tests/Architecture` (1,608 tests, 74 failed, none naming a file of this change; both ratchet rows of `console_transcript.py` pass); `./scripts/preflight.sh` (12 of 13 checks pass; "Canvas Mermaid generated assets" is a failure of this Windows machine recorded before this task); `ruff check tldw_chatbook --select F` and `Tests/lint/ruff_gate.py` pass (ruff 0.16.6).
- 2026-12-13, rebased again onto dev `1d6794e3f4`: dev (TASK-42240) had registered a UI test file at the same place in the PR-gate census, so both entries are kept and the floor is 3218. On the rebased tree: `./scripts/preflight.sh` (the same one local failure) and the CI light-job plan (8 files, 101 passed). With the identical change on dev `d2663f1e43`, 41 commits earlier (those commits touch Watchlists and Chatbooks import only): the light plan again, `Tests/UI/test_console_collapsed_inspector_send_layout.py`, `Tests/UI/test_console_credential_poll_config.py` and the size-ratchet, diagnostic-inventory and static-update architecture files, 419 passed and 2 failed. The two: `test_sidebar_failure_receipts_expose_only_exception_types` (a text-decoding error of this Windows machine, red before this task) and `test_an_inspector_opened_after_chat_switches_matches_one_open_throughout` inside the parallel run (its file passed alone afterwards, 3 passed).
- 2026-12-13, rebased once more onto dev `c50ae18361`: dev (TASK-34000.34) had laned four more UI files at the same census place, so the floor is 3222; the change is otherwise identical. On that tree: `./scripts/preflight.sh` (the same one local failure), the CI light-job plan with `Tests/Architecture/test_module_size_ratchet.py` and `Tests/UI/test_console_credential_poll_config.py` (319 passed), and `Tests/UI/test_console_collapsed_inspector_send_layout.py` alone (3 passed).
- 2026-12-13, rebased onto dev `b11544bd2a`: dev had appended a section at the end of `lessons-testing-evidence.md`, where this task's entry also sat. Dev's stays at the end; this task's entry now stands in front of the TASK-36947.4.1 entry on the same blind spot, away from the end of the file. On that tree: `./scripts/preflight.sh` (the same one local failure) and the CI light-job plan with the size ratchet and the credential-poll file (319 passed). `test_an_inspector_opened_after_chat_switches_matches_one_open_throughout`, run alone and alternated with the machine at 12 to 42%: failed 2 of 4 with the change and 1 of 3 without, each time the same 'temporary tab' mismatch on `console-send-authority-where`, and each failing run was the slower one (78 to 92 s against 61 to 71 s). The other two tests of that file passed.
- 2026-12-28, rebased onto dev `fa318394fb` (2,704 commits later), as two commits. Conflicts: the settings summary (dev's version taken, see F), `console_assistant_turn.py` (dev's new `recompose` guard kept beside this task's mixin), the lessons files (dev rewrote them as short rules; this task's two long entries became one rule each), and the PR-gate census (the entry now sits beside its related file instead of at the end; floor 3490). On that tree: `./scripts/preflight.sh` (the same one local failure), the ruff gate, and the CI light-job plan with the send-transition, credential-poll, size-ratchet, lessons-hygiene, diagnostic-inventory, static-update and census-checker files: 552 passed, 4 failed. One was the census floor, since raised. Two fail on plain dev too (`test_sidebar_failure_receipts_expose_only_exception_types`, `test_no_timer_path_update_defaults_to_layout_true`, the latter naming `chat_approval_card.py`). `test_task_15103_review_ledger_canonical_schema_and_arithmetic` hit pytest's 300 s limit on a loaded machine and passed alone (232 s). The 57-file comparison above was not repeated on this dev.
- The harness's key-echo reader took the previous prompt in the transcript for the composer in slowed-down launches and reported keys 7 to 10 s late that had echoed at once. It now reads the screen from the bottom; the figures above use the fixed reader. The study's key-echo outliers of 2026-12-11 were read with the old one.

**Not verified.** Linux (no Linux run but the pull request's own CI). An open Inspector rail with the settings summary scrolled out of view (it still repaints; not measured). Streams that are mostly lists, tables or code fences (Textual replaces those blocks, so A does not apply to them; B does). A real provider: every measurement used the stub provider of the harness.
<!-- SECTION:NOTES:END -->
