---
id: TASK-47241
title: >-
  A Console bounded section re-queues its size check without end while updates
  are held
status: Done
updated_date: '2026-12-22T23:40:00Z'
assignee:
  - '@claude'
created_date: '2026-12-14T06:16:00Z'
labels:
  - console
  - performance
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The ADR-385 terminal-handoff spike (draft PR 4120) hides the application behind a held App.batch_update() while a Rust shell owns the terminal. A host hidden before its first show burned one whole core until it was shown: Console's Conversations rail section asked for a new height and queued its check again after refresh, but while updates are held Textual runs those callbacks at idle without any layout, so the check repeated 10 to 16 thousand times a second and starved the application's worker threads. The section already waits for its screen's layout when the screen is covered (TASK-40728); held updates on the active screen need the same wait. Whether today's product ever holds updates long enough for a user to notice was not measured; the measured harm is in the hidden host ADR-385 proposes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With updates held on the active screen, a bounded section whose wanted height differs from its laid-out height runs one pass and no more until a layout; the pinning test fails with hundreds of passes on the unchanged code
- [x] #2 After the hold ends, the section reconciles once after the next real layout and settles at its wanted height
- [x] #3 A held retry keeps the covered-screen wait's semantics: the pass after the layout is a full pass, and requests made while it waits neither queue a pass nor narrow it to scoped
- [x] #4 With updates not held, the active-screen retry is still queued at once after refresh, and the existing bounded-section and left-rail tests show no new failures against unchanged code
- [x] #5 Textual's private hold counter is read in one helper, and a test fails if Textual renames it
- [x] #6 The PR reports passes and CPU with updates held for a few seconds before and after the fix, and states what was and was not verified
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce in Tests/UI/test_console_bounded_section.py: a mounted section on the active screen, updates held with app.batch_update(), the wanted height changed, and the passes counted over ten 20 ms idle turns; confirm it fails on unchanged code.
2. In console_bounded_section.py, read Textual's private hold counter in one helper, and make _wait_for_reconcile_layout treat held updates like a covered screen: wait for the screen's layout-refresh signal instead of re-queuing at once.
3. Check whether that signal fires after batch_update() exits; pin the scoped-demotion and coalescing semantics, the unchanged no-hold path, and the helper.
4. Probe the real Console left rail behind a held batch on unchanged and fixed code: passes, CPU, and why the Conversations section wants 13 rows after being laid out at 14; probe other states where no layout can settle a pass.
5. Run the bounded-section, left-rail and Architecture tests under the private profile, comparing failures with unchanged code; run preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`ConsoleBoundedSection._wait_for_reconcile_layout` now treats held updates (`App.batch_update`) on the top screen like a covered screen: it demotes a scoped request, marks the retry scheduled and waits for the screen's layout-refresh signal instead of re-queuing with `call_after_refresh`, which Textual runs at idle without any layout while updates are held. With updates flowing the retry is queued at once as before. The hold is read in one helper, `_updates_held(app)` (`app._batch_count > 0`, read directly, as `UI/Console_Modules/agent.py::_paints_held` does; a literal `getattr` would fail the frozen private-name list in `Tests/Architecture/test_app_string_lookup_census.py`).

Evidence (Windows, Textual 8.2.8, 2026-12-13, machine loaded by other sessions):
- Real Console left rail behind a 3 s hold: dev 27,820 / 25,643 passes and 3.09 / 3.19 CPU-s; fix 5 / 4 passes and 0.98 / 0.89 CPU-s (the Console's own start-up).
- Bare harness, 0.5 s hold: dev 4,011 to 4,956 passes, 0.50 CPU-s; fix 1 pass, 0.000 CPU-s.
- The new test fails on dev with 1,631 / 1,632 passes in ten 20 ms idle turns.
- Textual lays nothing out when a hold ends by itself; the wait ends at the screen's next layout. In the real Console a plain release was followed by a layout 0.24 / 0.41 s later and the section settled at 14 rows 0.37 / 0.53 s after the release (dev, whose spin woke the screen: 0.12 s and 0.20 s, one round); `delay_update` and the ADR-385 spike's host refresh at release.
- 13 vs 14 after mount: a stale measurement (`_measure_content_lines` reads last-placed child regions; a tray button shown after the last arrangement still sat at 0+0), not the rail budget; a layout corrects it, a hold never does.
- Latent, not fixed: a viewport with vertical padding, border or max-height would repeat the same retry with updates flowing (2,657 to 3,333 passes in 0.4 s in a probe); product CSS has none today.
- Not measured: any user-visible effect in today's product. `test_opening_after_a_collapsed_refresh_shows_its_chats_without_refreshing` shows the product's own `hold_paints` reaching the held path (56 to 61 held retries per run on dev, 6 with the fix).

Tests: the bounded-section file, its two importers and an 18-file rail covering run show no new failures against dev in alternating reruns (failures there are the private-profile `raw_source_selection_changed` trap and flakes measured on dev). `Tests/Architecture`: the same 60 nodes fail with dev's product file and with the fix (the private profile's clean-dev failures plus the UI string-lookup pin, red on dev). Preflight passes except the Mermaid check, which needs Python 3.12.11. The probes were scratch tests and are not committed.

Rebased onto `dev` `106ae994d5` on 2026-12-22 (macOS, Python 3.12.11): `Tests/UI/test_console_bounded_section.py` 53/53 passed, `Tests/UI/test_console_shutdown_recompose.py` 3/3 passed, `Tests/Architecture/test_layer_direction.py` passed, `Tests/Architecture/test_console_controllers_define_their_self_attributes.py` passed, `ruff check` clean, and full `./scripts/preflight.sh` (including Canvas Mermaid and mypy ratchet) passed.

Files: `tldw_chatbook/Widgets/Console/console_bounded_section.py`, `Tests/UI/test_console_bounded_section.py`, `Docs/Architecture/console.md`, `backlog/docs/lessons-textual.md`.
<!-- SECTION:NOTES:END -->
