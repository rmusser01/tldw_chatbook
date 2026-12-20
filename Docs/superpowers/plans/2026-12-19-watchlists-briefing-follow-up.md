# Watchlists first briefing follow-up implementation plan

> **For agentic workers** — Use `superpowers:executing-plans` task by task. Use `superpowers:subagent-driven-development` only with explicit delegation. Steps use checkbox syntax. Keep changes isolated from the shared checkout.

**Goal** — Make it possible to create, schedule, understand, reopen and stop a briefing without guessing about paid work, lost results or silent feeds, even at 80×24.

**Architecture** — Compose the existing local Read, Sources and Briefings workbench and its schedule dialog using current readiness, outcome and scheduler projections. Keep a single writer for schedules. Display the schedule independently from polling, the result of a write independently from remaining input, and a missing selection independently from an empty list.

**Tech stack** — Python ≥3.12, Textual ≥8.0.0,<9, SQLite, zoneinfo, pytest and Textual Pilot.

**Spec** — [Design and interaction rules](../specs/2026-12-19-watchlists-briefing-follow-up-design.md) · [TASK-47950](../../../backlog/tasks/task-47950%20-%20Make-Watchlists-first-briefings-trustworthy-and-usable-at-compact-sizes.md) · [December 19 review](../../../.impeccable/critique/2026-12-19T22-38-53Z__screens-watchlists-collections-screen-py-46bbea42.md) · [Reproduction captures](../../../Docs/UAT/2026-12-19-watchlists-review.html)

## Global constraints

```text
ADR required: no
ADR path: backlog/decisions/407-watchlist-briefing-clocks-and-activation.md
Reason: Apply the existing two-clock, activation, consent and reader rules within the current UI. No new storage, service contract, navigation destination or scheduler semantics.
```

- Read [ADR-407](../../../backlog/decisions/407-watchlist-briefing-clocks-and-activation.md), [ADR-042](../../../backlog/decisions/042-watchlists-reader-first-ia.md), [ADR-323](../../../backlog/decisions/323-daily-reports-surface-and-demo-seeding.md), [design language](../../../backlog/docs/design-language.md) and [component patterns](../../../backlog/docs/component-patterns.md). Use token-backed classes. Keep global shortcuts, tab order, persisted rail preferences and reader ownership under ADR-299, ADR-150 and ADR-161.
- Display-only changes must preserve the current provider, preset, local-only, membership, shared-feed, partial-coverage and stale-consent gates. Keep checking, generating, confirming recurrence, pausing sources and starting live examples independent. Never use a real personal feed or a billed provider for the automated proof.
- Preserve exact custom interval seconds and the confirmed IANA zone. No background daemon or extra reminder. Keep Off available when the provider, clock or scheduler is unhealthy. Show a blocking condition even if the selected schedule was stored.
- Follow the repository worker and off-loop database patterns. Avoid I/O during compose, an extra query per rail row or permanent changes to rail preferences. Ignore stale callbacks after scope, form, backend or screen changes. Render labels as literal text.
- Read the card and its listed predecessors before starting. Update only that card to In Progress through Backlog.md and add its implementation plan and ADR check then. Attach completion notes, changed paths and evidence before checking criteria or marking Done. Keep TASK-47560 closed.
- Coordinate with TASK-34000.61, TASK-34000.62 and TASK-34000.64 on example consent, model readiness and reused demo routing. Check TASK-45970 for test environment overlap. These are context, not new prerequisites. Do not edit their records or duplicate work. Recheck overlapping code on the implementation base.

## Delivery order

Use the four phase boundaries for review. Dependency edges below are minimum prerequisites. Independent tasks may proceed early in separate worktrees. Serialize edits to the same pane or dialog. Each phase must leave both clocks usable.

| Phase | Cards | What should be demonstrable at exit |
|---|---|---|
| 1 · Trust the result | .1–.4 | After generating, finishing and reopening, the notification and stored row agree. The chosen destination survives a backend switch. Disabled polling is visible beside the active job. |
| 2 · Reach every control | .5–.8 | Every field and commitment paints when focused at the five sizes. The primary handoffs take at most one forward Tab and deliberate reading is undisturbed. |
| 3 · Choose and return | .9–.14 | A reader can choose to write once or schedule first, understand the clocks, return from either entry point and avoid incidental paid work. Example start remains safe under contention. |
| 4 · Prove the journey | .15–.16 | The direct guides match what is painted. A dated evidence matrix covers the original 26 and all follow-up observations. |

Start with **TASK-47950.1**. **.4** has an independent reproduction and can start alongside it. Phase 2 begins with **.5**, phase 3 with **.9**, phase 4 with **.15**. The parent is a tracking card. Do not depend on the parent to start its children.


### Task index

| Task | Deliverable | Prerequisites |
|---|---|---|
| [TASK-47950.1](../../../backlog/tasks/task-47950.1%20-%20Confirm-saved-briefings-independently-of-remaining-stories.md) | Confirm saved briefings independently of remaining stories | Ready |
| [TASK-47950.2](../../../backlog/tasks/task-47950.2%20-%20Show-a-Watchlist-chooser-when-no-briefing-scope-is-selected.md) | Show a Watchlist chooser when no briefing scope is selected | .1 |
| [TASK-47950.3](../../../backlog/tasks/task-47950.3%20-%20Pair-the-next-briefing-attempt-with-actual-feed-freshness.md) | Pair the next briefing attempt with actual feed freshness | .1 |
| [TASK-47950.4](../../../backlog/tasks/task-47950.4%20-%20Keep-feed-destination-stable-through-conflicts-and-backend-switches.md) | Keep feed destination stable through conflicts and backend switches | Ready |
| [TASK-47950.5](../../../backlog/tasks/task-47950.5%20-%20Keep-every-feed-editor-control-visible-during-keyboard-entry.md) | Keep every feed editor control visible during keyboard entry | .4 |
| [TASK-47950.6](../../../backlog/tasks/task-47950.6%20-%20Keep-provider-disclosure-and-repair-beside-Generate.md) | Keep provider disclosure and repair beside Generate | .1, .5 |
| [TASK-47950.7](../../../backlog/tasks/task-47950.7%20-%20Keep-scheduling-consequences-visible-at-confirmation.md) | Keep scheduling consequences visible at confirmation | .3, .5 |
| [TASK-47950.8](../../../backlog/tasks/task-47950.8%20-%20Move-keyboard-focus-to-the-next-guided-action.md) | Move keyboard focus to the next guided action | .2, .5, .6, .7 |
| [TASK-47950.9](../../../backlog/tasks/task-47950.9%20-%20Present-one-first-use-invitation-and-separate-live-examples.md) | Present one first-use invitation and separate live examples | .2, .8 |
| [TASK-47950.10](../../../backlog/tasks/task-47950.10%20-%20Offer-scheduling-from-a-ready-preview-without-a-manual-write.md) | Offer scheduling from a ready preview without a manual write | .3, .6, .7, .8 |
| [TASK-47950.11](../../../backlog/tasks/task-47950.11%20-%20Clarify-Off-and-custom-intervals-without-changing-either-clock.md) | Clarify Off and custom intervals without changing either clock | .7, .10 |
| [TASK-47950.12](../../../backlog/tasks/task-47950.12%20-%20Make-scheduled-briefings-easy-to-find-from-Read-and-Schedules.md) | Make scheduled briefings easy to find from Read and Schedules | .2, .3, .8 |
| [TASK-47950.13](../../../backlog/tasks/task-47950.13%20-%20Simplify-selection-local-storage-and-optional-audio-language.md) | Simplify selection, local storage and optional audio language | .1, .6, .10 |
| [TASK-47950.14](../../../backlog/tasks/task-47950.14%20-%20Make-example-consent-and-startup-recovery-deterministic.md) | Make example consent and startup recovery deterministic | .9 |
| [TASK-47950.15](../../../backlog/tasks/task-47950.15%20-%20Publish-accurate-Watchlists-and-Schedules-guidance-for-both-paths.md) | Publish accurate Watchlists and Schedules guidance for both paths | .9, .11, .12, .13, .14 |
| [TASK-47950.16](../../../backlog/tasks/task-47950.16%20-%20Verify-the-full-briefing-journey-and-publish-the-findings-crosswalk.md) | Verify the full briefing journey and publish the findings crosswalk | .15 |

## Coverage of the original 26

The December 19 classification is a baseline, not a new pass result. All IDs also go through .16. The 17 addressed rows protect working behavior. The eight partial and one open rows require follow-up evidence.

| ID | Baseline | Observable obligation | Tasks |
|---|---|---|---|
| 01 | Addressed | First action visible and directly reachable | .8, .9 |
| 02 | Addressed | Example and dismiss labels paint and focus | .9, .14 |
| 03 | Addressed | Informed example consent, safe refusal and stale handling | .9, .14 |
| 04 | Partial | True zero-source state, F1 and Overview at every width | .2, .9, .15 |
| 05 | Addressed | One action opens the editor and cancel restores focus | .5, .8 |
| 06 | Partial | Correct destination after conflict or backend change | .4, .5 |
| 07 | Partial | Field labels, validation and visible submission on short screens | .5 |
| 08 | Partial | Natural frequency units and independent polling state | .3, .5, .15 |
| 09 | Addressed | Checkbox and Space agree, Enter inspects | .5, .8 |
| 10 | Addressed | Bulk selection, tags and action labels remain visible | .5 |
| 11 | Addressed | Partial imports preserve selection and hidden counts | .5 |
| 12 | Addressed | Eligible, checked and unread remain distinct | .3, .13 |
| 13 | Open | Aggregate scope never claims absent history or recommends disabled generation | .1, .2, .12 |
| 14 | Addressed | Queued choices, preview limits and first window explained | .10, .13 |
| 15 | Addressed | No paid work or activation on empty or unchecked inputs | .1, .10 |
| 16 | Partial | Provider, quota, remedy and safe return visible together | .6, .7, .10 |
| 17 | Addressed | Prior result, diagnosis and explicit regenerate remain distinct | .1, .13, .14 |
| 18 | Addressed | Text and citations precede optional audio | .13 |
| 19 | Addressed | Readable times and exact details on demand | .3, .13 |
| 20 | Addressed | Explicit review, both clock modes and immediate-work warning | .7, .10, .11 |
| 21 | Partial | Visible timing, full units and conditions adjacent to confirmation | .3, .7, .11 |
| 22 | Addressed | General queue cannot obscure a saved briefing | .12 |
| 23 | Partial | Ctrl+5 and Ctrl+7 return to existing work with timing and a reading route | .2, .8, .12 |
| 24 | Partial | A quiet window never erases or misreports a completed write | .1, .3 |
| 25 | Addressed | Stop, retained history and separate shared-feed pause | .3, .7, .12, .15 |
| 26 | Addressed | Direct guide first with optional Console | .15 |

## Follow-up observations

| Review evidence | Owner and expected proof |
|---|---|
| P1 false Finish notice, E28–29 | .1 records the real notification and the row together. .13 simplifies the successful reading state. |
| P1 invisible Create and hidden conditions, E05–06, E19–22 | .5–.7 verify the painted active control, model disclosure and schedule confirmation separately. |
| P1 unselected scope, E04 and E25–26 | .2 chooses explicitly. .12 verifies the two return routes. |
| P1 automatic checks off, E11, E13 and E27 | .3 keeps blocked freshness visible through save and restart, including mixed sources. |
| P2 26, 20, 22 and 47 forward Tabs | .8 measures actual handoffs and citation return. .16 records the new counts. |
| Smaller corrections | .5 repeated frequency wording. .9 competing examples and spurious empty search. .10 schedule without a paid sample. .11 initial Off and custom units. .12 queue and next briefing. .13 selection copy, device wording, diagnostics and optional audio. |
| Initially intermittent tests | .4 owns destination ID 1 → 3. .14 owns banner invalidation, detached timeout and error-start count. No wrong save or unauthorized billing was established. |

## Working method

Each card below lists the primary files, a failing case and the first verification command. The linked Backlog acceptance criteria are the contract. Add a small test to the named existing module before changing the behavior. Run its test first, then the listed command. For a currently passing case, preserve it and force the missing event order or scope before diagnosing. Do not weaken existing assertions, increase timeout values as a fix or require a red test for a pure documentation change.

For CSS edits rebuild with `python tldw_chatbook/css/build_css.py`. Never hand-edit the generated bundle. The assertion fragments use their named fixture context. Read `frame` from painted terminal cells, including overlays. Check label visibility as well as widget existence. After each card, review the scoped diff, capture the failing and passing evidence, update the card and prepare one independently reviewable change. Keep commits limited to that work when authorized.

## Phase 1 · Trust the result

### [TASK-47950.1](../../../backlog/tasks/task-47950.1%20-%20Confirm-saved-briefings-independently-of-remaining-stories.md) · Confirm saved briefings independently of remaining stories

**High priority** · No predecessors.

E04, E07, E28–29 · 13, 15, 17, 24. Finishing after a successful write currently denies the saved result. A reader could retry and spend quota twice.

**Primary files**

- `tldw_chatbook/UI/Watchlists_Modules/briefing_setup.py`
- `tldw_chatbook/UI/Watchlists_Modules/artifacts_pane.py`
- `tldw_chatbook/UI/Screens/watchlists_collections_screen.py`

- [x] **Reproduction scope.** In the two-story guided fixture, write once, record the actual notice on exit, then perform a quiet check with history and a failed attempt. Compare the heading, selected row and number of calls after each transition.
- [x] **Pin the behavior.** After Done in the one-write fixture, capture the final message argument as `notice` using a pass-through spy on `_notify_watchlists`. Assert it names the saved result and also check the negative case below.

```python
assert [row["status"] for row in db.list_briefings(wid)] == ["complete"]
assert len(chat.calls) == 1 and not db.list_briefing_schedules()
assert "No briefing or schedule was created" not in notice
```

- [x] **Run focused regressions and affected cases.**

```bash
python -m pytest -q Tests/Watchlists/test_first_briefing_setup.py \
  Tests/Watchlists/test_watchlists_artifacts_refresh_states.py
```

- [x] **Deliver.** In guide_controls and finish_setup distinguish a newly completed operation in the current scope from inputs.state. Preserve selected readable text on a later failure. Gate _inputs_summary and empty-history hints by action availability. Reuse the existing completion identity, clear it when the user leaves and never infer a new result from prior history.
- [x] **Verify and record.** With a schedule active, the guide offers management and reading rather than first-time setup or Schedule anyway, including after refresh. Attach evidence for every criterion on the linked card.

### [TASK-47950.2](../../../backlog/tasks/task-47950.2%20-%20Show-a-Watchlist-chooser-when-no-briefing-scope-is-selected.md) · Show a Watchlist chooser when no briefing scope is selected

**High priority** · Depends on TASK-47950.1.

E04, E25–26 · 04, 13, 23. An aggregate selection can claim that all history is empty. Readers must be able to choose the right saved list safely.

**Primary files**

- `tldw_chatbook/UI/Watchlists_Modules/briefing_setup.py`
- `tldw_chatbook/UI/Watchlists_Modules/artifacts_pane.py`
- `tldw_chatbook/UI/Watchlists_Modules/briefing_reader.py`
- `tldw_chatbook/UI/Screens/watchlists_collections_screen.py`

- [x] **Reproduction scope.** Restart with a written Morning Brief. Enter Ctrl+5 then 6, exercise zero, one and many lists, remove a list during selection and simulate read failure. Assert no unscoped instructions to generate.
- [x] **Pin the behavior.** Paint the aggregate pane after restart, without selecting Morning Brief.

```python
assert "Choose a Watchlist" in frame and "Morning Brief" in frame
assert "No briefings yet" not in frame and "Press Generate" not in frame
```

- [x] **Run focused regressions and affected cases.**

```bash
python -m pytest -q Tests/Watchlists/test_first_briefing_setup.py \
  Tests/Watchlists/test_watchlists_artifacts_pane.py
```

- [x] **Deliver.** Branch on _briefing_watchlist_id before choosing empty history. Reuse BriefingDestination and the rail selection path with bounded reads. Present each last text and timing from existing projections. Escape returns to the original scope. Resolve stable IDs again before navigation.
- [x] **Verify and record.** Choosing a list opens only its own history and schedule without mutation. Cancel restores scope and focus. A deleted choice cannot open a different list and user labels render literally. Attach evidence for every criterion on the linked card.

### [TASK-47950.3](../../../backlog/tasks/task-47950.3%20-%20Pair-the-next-briefing-attempt-with-actual-feed-freshness.md) · Pair the next briefing attempt with actual feed freshness

**High priority** · Depends on TASK-47950.1.

E05, E11, E13, E27 · 08, 12, 21, 24, 25. An active writing job can have no route to new material. Keep polling choices independent and actionable.

**Primary files**

- `tldw_chatbook/UI/Watchlists_Modules/briefing_receipts.py`
- `tldw_chatbook/UI/Watchlists_Modules/briefing_schedule_dialog.py`
- `tldw_chatbook/UI/Watchlists_Modules/artifacts_pane.py`
- `tldw_chatbook/UI/Screens/watchlists_collections_screen.py`
- `tldw_chatbook/UI/Watchlists_Modules/briefing_reader.py`

- [x] **Reproduction scope.** Compare review, saved and reopened text for checks on, global off, some or all paused, stale, failed, and an acknowledged but inactive schedule. Count fetches through editing and Off.
- [x] **Pin the behavior.** Read the reopened active, future-due list with polling disabled.

```python
assert "Feed checks" in frame and "Check manually" in frame
assert "Next attempt" in frame and "schedule anyway" not in frame.lower()
```

- [x] **Run focused regressions and affected cases.**

```bash
python -m pytest -q Tests/Watchlists/test_briefing_readiness.py \
  Tests/Watchlists/test_briefing_schedule_dialog.py \
  Tests/UI/test_watchlists_feed_pause.py
```

- [x] **Deliver.** Compose briefing_schedule_receipt and _review_copy from the existing projection, polling flag and BriefingInputs. Last checked is an attempt. Use verified successful timestamps only where available. Show counts, failure, next attempt, manual route and persistent blockers before optional diagnostics. Preserve the separate pause action.
- [x] **Verify and record.** Blocked scheduling and failed reloads remain visible. Healthy receipts lead with the next local attempt and move technical reload details to disclosure. Attach evidence for every criterion on the linked card.

### [TASK-47950.4](../../../backlog/tasks/task-47950.4%20-%20Keep-feed-destination-stable-through-conflicts-and-backend-switches.md) · Keep feed destination stable through conflicts and backend switches

**High priority** · No predecessors.

E05 · 06. In one automated local to server to local switch, the selected destination ID changed from 1 to 3. The retry passed and no incorrect save was observed.

**Primary files**

- `tldw_chatbook/UI/Watchlists_Modules/source_creation.py`
- `tldw_chatbook/UI/Watchlists_Modules/sources_pane.py`
- `tldw_chatbook/UI/Screens/watchlists_collections_screen.py`

- [x] **Reproduction scope.** Control the await points in name_destination around the prompt, insert and repaint. Reproduce duplicate name and local → server → local before submit, after submit and after closing the form. Compare the visible Select and actual memberships.
- [x] **Pin the behavior.** Resume the delayed dialog once the original backend is restored. Use the existing conflict-fixture variables.

```python
assert destination.value == original
assert url.value == "https://example.org/feed"
assert not bundle.list_sources(conflict)
```

- [x] **Run focused regressions and affected cases.**

```bash
python -m pytest -q Tests/UI/test_watchlists_first_source.py \
  Tests/UI/test_watchlists_create_form_destination.py
```

- [x] **Deliver.** Trace _source_form_generation, draft destination, backend, service and database identity. Invalidate stale results even if the final backend string matches. Restore a valid original choice, otherwise require another explicit selection. Revalidate on file_source. Preserve a separately committed list if creation already finished.
- [x] **Verify and record.** Controlled tests cover both event orders plus an ordinary successful inline creation. They verify the displayed choice and stored membership, never attaching to the conflicting list. Attach evidence for every criterion on the linked card.

### Phase 1 implementation and verification

Worktree base `b2b8d24ce4`. The four cards apply ADR-042 and ADR-407. No schema, clock or polling policy changed.

| Card | What changed | Evidence and limits |
|---|---|---|
| .1 | The guide matches a completed attempt by store, list and ID. Done reports the saved count even with zero remaining. | The one-story regression recorded the actual exit notification, one provider call, one completed row and no schedule. The first setup and refresh-state runs covered quiet, pending, failure and retained text. |
| .2 | All sources offers explicit local choices, five at a time. Picking a list revalidates its ID and reads the latest completed text. | The mounted pane exercised cancel and focus, a literal bracketed name, a deleted choice, one remaining list, retry and an empty store. A SQLite page test compares the schedule projection and checks for writes. |
| .3 | Feed freshness, polling, attempts and written text are separate. Saving scrolls to the new receipt. The reader keeps blocked schedules manageable. | Both controlled QA journeys saved, restarted, read the second edition, stopped and retained membership. Fixed local time used America/Los_Angeles. The rolling clock used 24 hours. Checks were off, with simulated feed and model responses. The schedule tests also exercised partial coverage, failed checks, paused feeds, a custom interval and last-feed removal. |
| .4 | The feed form keeps the selected destination and type through backend changes. A missing destination requires an explicit choice. | Controlled tests held a naming request before the prompt and a committed insert before publication. The conflict test submitted the preserved draft and queried the stored membership. Invalid URL feedback stayed immediate. |

The commands above describe the coverage areas. Validation used targeted tests and reran affected cases after fixes, including the reader layout at 160×42 and 180×50. The full artifacts module was filtered to the affected reader, scheduling and navigation cases. The full repository suite, five-size matrix and live automatic polling proof remain outside this phase.

## Phase 2 · Reach every control

### [TASK-47950.5](../../../backlog/tasks/task-47950.5%20-%20Keep-every-feed-editor-control-visible-during-keyboard-entry.md) · Keep every feed editor control visible during keyboard entry

**High priority** · Depends on TASK-47950.4.

E02, E05–06, E19 · 02, 06, 07, 08. At 80×24 the seven controls after URL could all take focus outside the screen. A user could confirm an unseen destination.

**Primary files**

- `tldw_chatbook/UI/Watchlists_Modules/sources_pane.py`
- `tldw_chatbook/UI/Watchlists_Modules/region_layout.py`
- `tldw_chatbook/css/features/_watchlists.tcss`

- [x] **Reproduction scope.** Start cold at 80×24. From URL walk all seven controls to Create, then walk backward. Inspect painted cells and the focused region after each key and after resizing with a malformed URL.
- [x] **Pin the behavior.** After the last forward Tab at 80×24, before pressing Enter, check Create, then repeat the region assertions on every preceding target.

```python
assert screen.region.contains_region(screen.focused.region)
assert screen.focused in screen._compositor.visible_widgets
assert "Create" in frame and "Cancel" in frame
```

- [x] **Run focused regressions and affected cases.**

```bash
python -m pytest -q Tests/UI/test_watchlists_first_source.py \
  Tests/UI/test_watchlists_source_create_form.py \
  Tests/Watchlists/test_watchlists_responsive_layout.py \
  Tests/Watchlists/test_watchlists_bulk_source_authoring.py::test_bulk_options_paint_values_and_accept_keyboard_edits \
  Tests/Watchlists/test_watchlists_bulk_source_authoring.py::test_partial_import_counts_match_checked_rows_on_continue_and_revisit \
  Tests/UI/test_watchlists_source_row_click_selects.py
```

- [x] **Deliver.** Compose the source editor as a vertically scrolling sequence with stacked fields when constrained. Reuse resolve_effective_layout for temporary rail reduction, keep action rows reachable and scroll the focus target after layout. Correct the label beside frequency. Rebuild CSS.
- [x] **Verify and record.** Feed interval labels read naturally with units once, explicitly separate from writing. Standalone source creation, existing-feed linking, bulk entry and pointer submission still work. Attach evidence for every criterion on the linked card.

### [TASK-47950.6](../../../backlog/tasks/task-47950.6%20-%20Keep-provider-disclosure-and-repair-beside-Generate.md) · Keep provider disclosure and repair beside Generate

**High priority** · Depends on TASK-47950.1, TASK-47950.5.

E08–09, E20, E22 · 14, 16. A person at a short terminal can see Generate while the provider, quota or repair explanation is out of view.

**Primary files**

- `tldw_chatbook/UI/Watchlists_Modules/artifacts_pane.py`
- `tldw_chatbook/UI/Watchlists_Modules/briefing_setup.py`
- `tldw_chatbook/UI/Screens/watchlists_collections_screen.py`
- `tldw_chatbook/css/features/_watchlists.tcss`

- [x] **Reproduction scope.** Capture Generate and the missing-provider route at 80×24 and 100×30. Verify a preset override, an untested configured pair, missing credentials, cancellation and a return after the original scope disappears.
- [x] **Pin the behavior.** With the provider unset, focus Open Settings in the guided fixture. Also check the exact missing requirement and provider name in the configured branch.

```python
assert screen.query_one("#artifacts-generate-button").disabled
assert "Open Settings" in frame and "Ctrl+5" in frame
assert not chat.calls
```

- [x] **Run focused regressions and affected cases.**

```bash
python -m pytest -q Tests/Watchlists/test_first_briefing_setup.py \
  Tests/Watchlists/test_briefing_readiness.py \
  Tests/Tools/test_watchlists_command_service.py
```

- [x] **Deliver.** Render the provider, content categories and cost beside the action using the existing readiness inspection. Keep the reason with Open Settings. Follow handle_briefing_settings_requested, restore valid scope on Ctrl+5 and wait for revalidation before enabling paid actions.
- [x] **Verify and record.** Returning to the same valid Watchlist preserves selection and rechecks readiness. Cancel, backend or scope changes never submit, leak credentials or silently redirect the original request. Attach evidence for every criterion on the linked card.

### [TASK-47950.7](../../../backlog/tasks/task-47950.7%20-%20Keep-scheduling-consequences-visible-at-confirmation.md) · Keep scheduling consequences visible at confirmation

**High priority** · Depends on TASK-47950.3, TASK-47950.5.

E11–12, E14, E18, E21, E23 · 20, 21. A short terminal hid the conditions attached to the focused commitment.

**Primary files**

- `tldw_chatbook/UI/Watchlists_Modules/briefing_schedule_dialog.py`
- `tldw_chatbook/css/features/_watchlists.tcss`

- [x] **Reproduction scope.** Examine the focused Save row in both modes at 80×24 with long names, no new stories, missing zones, a changed draft and a resize. Read the same data back after cancelling.
- [x] **Pin the behavior.** With no new stories, focus confirmation in the short dialog. Inspect the rendered dialog, including the fixed status and action row.

```python
assert dialog.focused.id == "briefing-schedule-save"
assert "Chatbook" in frame and "open" in frame.lower()
assert "no new" in frame.lower() and "quota" in frame.lower()
```

- [x] **Run focused regressions and affected cases.**

```bash
python -m pytest -q Tests/Watchlists/test_briefing_schedule_dialog.py \
  Tests/Scheduling/test_briefing_clock.py
```

- [x] **Deliver.** In BriefingScheduleDialog.compose and _render_review keep a compact consequence block with the confirmation. Leave secondary timings scrollable. Derive it from _attempts and _review_copy. Keep the write-time guard in _save and allow Off through broken prerequisites.
- [x] **Verify and record.** Turning off remains reachable with invalid settings or unavailable models. Confirmation states what stops and what stays, including an already running attempt. Attach evidence for every criterion on the linked card.

### [TASK-47950.8](../../../backlog/tasks/task-47950.8%20-%20Move-keyboard-focus-to-the-next-guided-action.md) · Move keyboard focus to the next guided action

**Medium priority** · Depends on TASK-47950.2, TASK-47950.5, TASK-47950.6, TASK-47950.7.

Forward Tab trace · 01, 05, 09, 23. Observed transitions required 26, 20, 22 and 47 forward Tabs in a compact profile. These counts describe the tested path.

**Primary files**

- `tldw_chatbook/UI/Watchlists_Modules/briefing_setup.py`
- `tldw_chatbook/UI/Watchlists_Modules/sources_pane.py`
- `tldw_chatbook/UI/Watchlists_Modules/artifacts_pane.py`
- `tldw_chatbook/UI/Screens/watchlists_collections_screen.py`

- [x] **Reproduction scope.** Instrument genuine Tab sequences starting before Ctrl+5. Repeat after delayed mounting, cancel, a refresh during reading, citation return, failure and save. Count keys without calling focus or scroll_visible.
- [x] **Pin the behavior.** After the new-list pane has mounted, test the handoff without the existing `_activate` helper, which can advance 65 times.

```python
if screen.focused.id != "artifacts-input-add":
    await pilot.press("tab")
assert screen.focused.id == "artifacts-input-add"
```

- [x] **Run focused regressions and affected cases.**

```bash
python -m pytest -q Tests/Watchlists/test_first_briefing_setup.py \
  Tests/Watchlists/test_briefing_reading.py \
  Tests/QA/test_watchlists_first_briefing_journey.py
```

- [x] **Deliver.** Set focus once after the relevant mount or deliberate transition. Check active screen and operation identity before handoff. Return to the caller when cancelling. Keep a direct route from citation return to Schedule and avoid focusing an unsafe action while a key is pending.
- [x] **Verify and record.** Tab, Shift+Tab, F1, F6, Escape, pointer navigation and existing shortcuts remain usable without a trap. Count and record actual forward Tabs across cold starts and resizes without injected focus. Attach evidence for every criterion on the linked card.

### Phase 2 implementation and verification

The four cards apply ADR-042 and ADR-407. The changes use the existing local Watchlist, provider inspection, feed checks and schedule review. Both clocks retain their saved semantics.

| Card | Before | Verified behavior |
|---|---|---|
| .5 | At 80×24 the Type control accepted focus below the last row. | The scrollable editor kept each of ten controls visible in both directions. A long destination wrapped in full. Invalid address feedback, the draft, focus and saved pane preference survived 80×24 → 100×30 → 160×42 → 80×24. Feed checks and writing have separate labels. |
| .6 | Generate could be in view after the provider and quota text scrolled away. | The action and the disclosure painted together at 80×24, 100×30, 120×36, 160×42 and 235×52. Missing credentials disabled writing. The application opened the API key field and Ctrl+5 returned to the same list with refreshed readiness, no model call and no key in the rendered briefing. |
| .7 | At 80×24 confirmation hid the reason for scheduling a quiet Watchlist. Switching to Off could truncate the button. | The pinned review names the list, clock, next attempt, open-app condition, quota risk and quiet outcome. The following attempt and rules remain in the scroll area. The long-name Off case retained history and in-flight guidance with an invalid time and unavailable provider. Back preserved the old interval. |
| .8 | Four transitions previously took 26, 20, 22 and 47 forward Tabs in the compact review. F6 had no Watchlists handler. | Mount and refresh now distinguish entry from a deliberate reading position. F6 cycles visible bodies and grips. F1 and Escape preserve an editor draft. A reader refresh keeps the scroll position. Returning from a citation restores its row and **t** focuses scheduling without opening it. |

The production-shell keyboard test starts before Ctrl+5 and resizes through 100×30 after filing a feed. No test focus or scroll calls drive the measured path. The numbers exclude ordinary form entry and count forward Tabs from the preceding transition to the named action.

| Cold terminal | Set up | Add feed | Check now | Generate | Open latest |
|---|---:|---:|---:|---:|---:|
| 80×24 | 0 | 0 | 0 | 1 | 0 |
| 160×42 | 0 | 0 | 0 | 1 | 0 |

Generate follows the preview so that checking feeds cannot accidentally send content. The test observes one check, one explicit model call, a saved reader and no automatic schedule.

The compact regression file is `Tests/Watchlists/test_briefing_compact.py`. Other targeted runs cover first-source entry, responsive layout, bulk import, pointer controls, provider recovery, command and clock validation, changed reviews and citations. The daily and interval QA journeys use controlled feed and model responses, disabled automatic polling and a restart. Live provider billing, background polling and the full repository suite were outside this phase.

## Phase 3 · Choose and return

### [TASK-47950.9](../../../backlog/tasks/task-47950.9%20-%20Present-one-first-use-invitation-and-separate-live-examples.md) · Present one first-use invitation and separate live examples

**Medium priority** · Depends on TASK-47950.2, TASK-47950.8.

E01–04, E06, E10 · 01–04. Start from personal feeds. Offer the real recurring example as a secondary route without competing during setup.

**Primary files**

- `tldw_chatbook/UI/Watchlists_Modules/daily_brief_banner.py`
- `tldw_chatbook/UI/Watchlists_Modules/briefing_setup.py`
- `tldw_chatbook/UI/Watchlists_Modules/article_list.py`
- `tldw_chatbook/UI/Watchlists_Modules/content_pane.py`
- `tldw_chatbook/UI/Screens/watchlists_collections_screen.py`

- [x] **Reproduction scope.** Compare zero sources at every size against an empty filtered search, a loading failure, server mode and a returning profile. Dismiss, begin personal setup and inspect the source and result screens.
- [x] **Pin the behavior.** Paint the genuinely empty local view with no query. Then type a real, unmatched search against a populated list and check the reverse condition.

```python
assert "Set up a daily briefing" in frame
assert "No matching items" not in frame and "Page 1" not in frame
```

- [x] **Run focused regressions and affected cases.**

```bash
python -m pytest -q Tests/Watchlists/test_first_briefing_setup.py \
  Tests/Watchlists/test_watchlists_demo_banner.py \
  Tests/Watchlists/test_watchlists_article_list.py
```

- [x] **Deliver.** Use empty_source_actions as the primary entry. Gate the zero-source message and suppress irrelevant controls only on a verified empty local profile. Make DailyBriefBanner secondary and context-aware. Preserve durable dismissal and review before live examples.
- [x] **Verify and record.** Genuine zero-match searches, failed loads, existing lists, server-only context, F1 and Overview give distinct guidance. Activating or cancelling the example preserves existing consent safeguards. Attach evidence for every criterion on the linked card.

### [TASK-47950.10](../../../backlog/tasks/task-47950.10%20-%20Offer-scheduling-from-a-ready-preview-without-a-manual-write.md) · Offer scheduling from a ready preview without a manual write

**High priority** · Depends on TASK-47950.3, TASK-47950.6, TASK-47950.7, TASK-47950.8.

E07–10, E14, E27 · 12, 14–16, 20. Allow a reader to schedule tomorrow without spending on a manual first generation today.

**Primary files**

- `tldw_chatbook/UI/Watchlists_Modules/briefing_setup.py`
- `tldw_chatbook/UI/Watchlists_Modules/briefing_schedule_dialog.py`
- `tldw_chatbook/UI/Watchlists_Modules/artifacts_pane.py`

- [x] **Reproduction scope.** Change the existing test_guided_review_does_not_activate_recurrence assumption that only zero items expose Schedule. Open review with two stories before writing, cancel, then separately confirm daily and rolling without an anchor.
- [x] **Pin the behavior.** Extend the ready two-story guide case. Wait for the dialog to mount before Escape and the guide to resume before asserting.

```python
assert screen.query("#artifacts-edit-schedule")
await _activate(pilot, screen, "#artifacts-edit-schedule")
await pilot.press("escape")
assert not chat.calls and not db.list_briefings(wid)
assert not db.list_briefing_schedules()
```

- [x] **Run focused regressions and affected cases.**

```bash
python -m pytest -q Tests/Watchlists/test_first_briefing_setup.py \
  Tests/Watchlists/test_briefing_schedule_dialog.py \
  Tests/Watchlists/test_briefing_readiness.py \
  Tests/Scheduling/test_briefing_occurrence_claim.py
```

- [x] **Deliver.** Offer the existing open_schedule path via schedule_controls after a successful eligible review or an allowed quiet check. Reuse the provider, source and stale-consent guards. Require an explicit immediate-use warning for the first unanchored interval. Do not trigger Generate on entry or preview.
- [x] **Verify and record.** A manual first write still leaves an unscheduled list Off. An existing schedule offers Edit and Turn off without duplicate activation. Attach evidence for every criterion on the linked card.

### [TASK-47950.11](../../../backlog/tasks/task-47950.11%20-%20Clarify-Off-and-custom-intervals-without-changing-either-clock.md) · Clarify Off and custom intervals without changing either clock

**Medium priority** · Depends on TASK-47950.7, TASK-47950.10.

E11–15, E21, E23, E27 · 20–21. Explain wall-clock versus elapsed time before choosing. Remove the disabled stop action from a new draft.

**Primary files**

- `tldw_chatbook/UI/Watchlists_Modules/briefing_schedule_dialog.py`
- `tldw_chatbook/UI/Watchlists_Modules/briefing_receipts.py`

- [x] **Reproduction scope.** Exercise Off, daily, interval, custom 125 seconds, one hour, one day, invalid, negative and excessive values. Verify exact round trips, cancel, switching modes and clock-change preview.
- [x] **Pin the behavior.** After cancel on a legacy schedule, compare its stored duration. In the separate never-scheduled fixture read the painted buttons as `new_off_action_row`.

```python
assert db.get_briefing_schedule(wid)["briefing_cadence_seconds"] == 125
assert "Turn off briefing" not in new_off_action_row
```

- [x] **Run focused regressions and affected cases.**

```bash
python -m pytest -q Tests/Watchlists/test_briefing_schedule_dialog.py \
  Tests/Scheduling/test_briefing_clock.py \
  Tests/DB/test_subscriptions_briefing_clock_migration.py
```

- [x] **Deliver.** Give new Off drafts a choice prompt. Expose stop only for existing schedules. In _draft normalize integral units to seconds using existing bounds. Retain raw seconds for lossless custom editing. Use interval_label and the same projection for both displayed attempts.
- [x] **Verify and record.** Both clock modes keep compact confirmation disclosures, including editing an existing schedule and changing modes. Attach evidence for every criterion on the linked card.

### [TASK-47950.12](../../../backlog/tasks/task-47950.12%20-%20Make-scheduled-briefings-easy-to-find-from-Read-and-Schedules.md) · Make scheduled briefings easy to find from Read and Schedules

**Medium priority** · Depends on TASK-47950.2, TASK-47950.3, TASK-47950.8.

E13, E16–18, E24–26 · 22, 23, 25. Make returning to a saved list predictable without creating duplicate reminders.

**Primary files**

- `tldw_chatbook/UI/Watchlists_Modules/watchlist_tree.py`
- `tldw_chatbook/UI/Watchlists_Modules/briefing_receipts.py`
- `tldw_chatbook/UI/Screens/watchlists_collections_screen.py`
- `tldw_chatbook/UI/Screens/scheduling/briefing_summary.py`
- `tldw_chatbook/UI/Screens/scheduling/task_detail.py`

- [x] **Reproduction scope.** Restart before and after the first scheduled text. Test Ctrl+5 and Ctrl+7 with zero, one and multiple lists, empty and populated general queues, disabled scheduling and a deleted selection.
- [x] **Pin the behavior.** Paint Ctrl+7 for a single saved list before a first write. Also assert the management target and empty queue behavior.

```python
assert "Manage briefings" in frame and "1 saved" in frame
assert not db.list_briefings(wid)
```

- [x] **Run focused regressions and affected cases.**

```bash
python -m pytest -q Tests/UI/test_scheduled_briefing_summary.py \
  Tests/Watchlists/test_first_briefing_setup.py \
  Tests/QA/test_watchlists_first_briefing_journey.py
```

- [x] **Deliver.** Use the existing read-only Watchlists summary and rail rows. Show next attempt or blocker and Open latest or View schedule. Adapt the queue prompt only when a saved briefing exists. Reuse BriefingSummary navigation and the Watchlists editor. Keep the saved receipt linked to both reading routes.
- [x] **Verify and record.** Editing or stopping from either route reflects the same owner on return. No reminder, extra run or feed mutation is introduced. Attach evidence for every criterion on the linked card.

### [TASK-47950.13](../../../backlog/tasks/task-47950.13%20-%20Simplify-selection-local-storage-and-optional-audio-language.md) · Simplify selection, local storage and optional audio language

**Medium priority** · Depends on TASK-47950.1, TASK-47950.6, TASK-47950.10.

E07–10, E13 · 14, 17–19. Clarify what is included, where text is saved and which actions can use paid services.

**Primary files**

- `tldw_chatbook/UI/Watchlists_Modules/artifacts_pane.py`
- `tldw_chatbook/UI/Watchlists_Modules/briefing_evidence.py`
- `tldw_chatbook/UI/Watchlists_Modules/briefing_setup.py`

- [x] **Reproduction scope.** Check expanded and collapsed previews with queued items, overflow, a remote model and long text. Open citations, details and optional audio for complete, quiet and failed rows.
- [x] **Pin the behavior.** Use the guide-model remote fixture in an expanded preview. Capture an empty attempt separately as `quiet_frame`.

```python
assert "Saved on this device" in frame and "guide-model" in frame
assert "Preview inputs before generating" not in frame
assert "Create audio script" not in quiet_frame
```

- [x] **Run focused regressions and affected cases.**

```bash
python -m pytest -q Tests/Watchlists/test_briefing_reading.py \
  Tests/Watchlists/test_briefing_readiness.py \
  Tests/Watchlists/test_watchlists_artifacts_refresh_states.py
```

- [x] **Deliver.** Separate local storage from inference. Render the counts and window before generation and replace redundant preview copy. Collapse optional script dependencies into the dedicated audio action. Preserve selection mode values, timestamp details and keyboard citation recovery.
- [x] **Verify and record.** Completed text and citations take priority. Script, voice and dependency instructions appear only on request for completed text. Quiet and failed results do not invite audio. Local times, details, export, Keep and recovery remain accessible. Attach evidence for every criterion on the linked card.

### [TASK-47950.14](../../../backlog/tasks/task-47950.14%20-%20Make-example-consent-and-startup-recovery-deterministic.md) · Make example consent and startup recovery deterministic

**High priority** · Depends on TASK-47950.9.

December 19 targeted reruns · 02–03, 17, 25. Three example checks failed initially. Distinguish product races from timing assumptions while preserving paid-action boundaries.

**Primary files**

- `tldw_chatbook/UI/Watchlists_Modules/daily_brief_banner.py`
- `tldw_chatbook/Subscriptions/daily_report_demo.py`

- [x] **Reproduction scope.** Control consent invalidation, a second activation while the first fetch is blocked and delayed error callbacks. Record the exact sequence of banner, confirmation, durable rows and effects before attributing a product race.
- [x] **Pin the behavior.** After the stale-review handler and subsequent refresh complete, assert both sides of the original banner failure. Test overlap and retry in separate service fixtures.

```python
assert app.daily_report_demo_service.started == 0
assert not screen.query("#watchlists-daily-report-banner")
```

- [x] **Run focused regressions and affected cases.**

```bash
python -m pytest -q Tests/Watchlists/test_watchlists_demo_banner.py \
  Tests/Subscriptions/test_daily_report_demo.py
```

- [x] **Deliver.** Synchronize tests on observed completion events. For a reproduced runtime defect, correct only the responsible _review_consent or detached-service transition. Keep at-most-one admission and cancellation. If the defect is confined to the harness, change tests only.
- [x] **Verify and record.** Focused and grouped reruns verify the banner and service outcomes against completion signals, without arbitrary waits, disabled assertions or relying on larger timeouts. Coordinate overlapping demo work without changing unrelated tasks. Attach evidence for every criterion on the linked card.

### Phase 3 implementation and verification

The six cards apply ADR-042, ADR-323 and ADR-407. The existing schedule writer, coverage rules and consent checks remain authoritative. The UI does not create a separate reminder.

| Card | Finding and change | Verification |
|---|---|---|
| .9 | Empty Read mixed setup with search controls and an example offer. One primary invitation now explains both decisions and keeps direct feed and OPML entry. The secondary action identifies live feeds and recurring cost. | `test_briefing_entry.py` checks 80×24, 100×30, 120×36, 160×42 and 235×52 and the return to 80×24, an actual unsuccessful search, and Overview on Local and Server. Failed activity reads offer a read-only retry. Disconnected profiles get connection guidance. Banner tests cover cancellation and durable dismissal. |
| .10 | A ready guide previously required writing first. Generate once and Choose a schedule now share a ready preview. | From the preview, one Tab reaches writing and two reach scheduling. `test_briefing_schedule_dialog.py` opens both clocks by keyboard with zero initial history or provider calls, then confirms a single schedule. Readiness and guide tests exercise cancellation, quiet and failed checks, changed inputs and a changed model. Manual generation leaves an unscheduled list Off. |
| .11 | A disabled stop action and a seconds-only field obscured the choices. The Off state introduces the two clocks. Each custom unit keeps an independent draft. | Schedule dialog and compact tests cover a 125-second legacy value, exact hours and days, bounds, mode changes, travel, daylight saving, immediate quota exposure, editing and stopping. The clock, occurrence claim and migration group passed 47 cases. |
| .12 | A saved schedule could disappear behind an empty general queue. Read shows its next attempt or a blocker and a direct route to its list. Schedules prioritizes management when appropriate. | Summary, return, rail and readiness tests cover zero, one and multiple lists, a populated queue, disabled scheduling, removed selections and retained history. One extra filtered-queue test needed the repository bootstrap profile in a temporary runner after its default profile failed in the footer. No production config or unrelated test enrollment changed. |
| .13 | Preview language, storage and model use were unclear. Selection names now match across the picker, preview and schedule. Completed text precedes optional Audio options. | Preview tests check counts for each mode, sample titles and the automatic window. Compact tests keep the model and quota in view at the action. A scheduled local Watchlist reached from Server retains its schedule and identity through the switch to Local for provider repair. Reading, refresh, cast and selection tests cover quiet and failed attempts, details, citation return, export, Keep and script navigation. The scroll test uses production CSS so the table is actually scrolled. |
| .14 | Under load, a deadline could cancel the fixture before the first example fetch. A delayed start failure also moved focus onto Dismiss. | The service group passed 24 cases. Both demo files passed together (41), followed by focused (3) and grouped (17) reruns with controlled input and completion events. Changed consent caused no start or data changes. Overlap admitted one seed, one generation and one schedule. After failure Enter reopened review, and cancellation did not start again. |

The full application driver used disposable profiles, controlled feed responses and a fake model. The keyboard journey saved a fixed local time and the pointer journey saved an elapsed interval. Both compared the review with the saved next attempt, restarted, ran the next edition, reopened the intended text and citations through Ctrl+7, then stopped automation while preserving the feed and both texts. The pointer driver scrolls targets into view. These runs do not establish unassisted usability or live provider performance.

The initial daily run used the local snapshot retry. A later keyboard run checked the URL after a single pause and failed at paste. The QA driver now waits for the intended input to have focus and contain the pasted value, with no focus injection. Both journeys then passed again. Tests now distinguish an incomplete modal mount from a rejected schedule, and a removed chooser page from the mounted replacement. See the [testing lesson](../../../backlog/docs/lessons-testing-evidence.md). A repository-wide Python style scan exceeded the pytest child deadline under load. The same complete inventory passed directly in an isolated profile. Targeted token, stylesheet, module size, lint, formatting, diff and Backlog checks were also run.

## Phase 4 · Prove the journey

### [TASK-47950.15](../../../backlog/tasks/task-47950.15%20-%20Publish-accurate-Watchlists-and-Schedules-guidance-for-both-paths.md) · Publish accurate Watchlists and Schedules guidance for both paths

**Medium priority** · Depends on TASK-47950.9, TASK-47950.11, TASK-47950.12, TASK-47950.13, TASK-47950.14.

E03, E16–18, E24–27 · 04, 23, 25, 26. A reader should be able to reconcile Help, Overview, the direct guide and the application.

**Primary files**

- `tldw_chatbook/UI/Watchlists_Modules/watchlists_help.py`
- `tldw_chatbook/UI/Watchlists_Modules/overview_pane.py`
- `Docs/User_Guide/watchlists-quickstart.md`
- `Docs/User_Guide/watchlists.md`
- `Docs/User_Guide/schedules.md`

- [x] **Reproduction scope.** Walk the documented personal-feed route, schedule-first route and manual route word for word. Compare each button name, F1 section, timing example, return and Off step against painted cells.
- [x] **Pin the behavior.** Read the current quickstart and Schedules guide as `quickstart` and `schedules` and verify the named controls in live help as well.

```python
assert "Ctrl+5" in quickstart and "Ctrl+7" in quickstart
assert "Manage briefings" in schedules and "Next check" in schedules
```

- [x] **Run baseline and final targeted checks.**

```bash
python -m pytest -q Tests/Watchlists/test_watchlists_collections_screen.py::test_briefings_help_separates_feed_checks_from_scheduled_text \
  Tests/Watchlists/test_first_briefing_setup.py
```

- [x] **Deliver.** Align contextual help, Overview and the three guides. Include the polling-off route, quiet attempt and shared-feed pause. Keep the optional Console section and distinct polling and writing terms. Refresh affected images using the repository guide capture process.
- [x] **Verify and record.** Return, editing, reading, stopping and shared-feed pause instructions work by keyboard and pointer. Check internal links and refresh affected walkthrough illustrations using disposable data. Attach evidence for every criterion on the linked card.

### [TASK-47950.16](../../../backlog/tasks/task-47950.16%20-%20Verify-the-full-briefing-journey-and-publish-the-findings-crosswalk.md) · Verify the full briefing journey and publish the findings crosswalk

**High priority** · Depends on TASK-47950.15.

All original IDs 01–26 and the December 19 review. Verify fresh use and return behavior with reproducible evidence and communicate remaining risks.

**Extend the driver and create the evidence record**

- `Tests/QA/test_watchlists_first_briefing_journey.py`
- `Docs/UAT/watchlists-briefing-follow-up.md`

- [x] **Reproduction scope.** Extend the production journey with actual keyboard focus measurements, real pointer hit targets and the completion notification. Cover both scheduling choices and both first actions. Reproduce the original contradictions before accepting new evidence.
- [x] **Pin the behavior.** On the write-first, one-story-per-edition fixture after restart, stop and the second clock advance. Check the schedule-first variant against its own expected counts.

```python
assert [row["covers_through_item_id"] for row in db.list_briefings(wid)] == [2, 1]
assert len(calls) == 2 and not db.list_briefing_schedules()
assert db.get_subscription(sources[0])["is_active"]
```

- [x] **Run baseline and final targeted checks.**

```bash
python -m pytest -q Tests/QA/test_watchlists_first_briefing_journey.py \
  Tests/Watchlists/test_first_briefing_setup.py \
  Tests/UI/test_scheduled_briefing_summary.py
```

- [x] **Deliver.** Use isolated profiles, deterministic RSS and provider doubles, a scheduler clock and independent checks-on and checks-off scenarios. Verify the actual rows before and after restart, two ticks, stop and another two days. Publish the matrix and measured Tab paths with revision and reproduction commands.
- [x] **Verify and record.** Changed-file lint, format, generated CSS, token, size, documentation and backlog checks are recorded. The parent stays open until every acceptance criterion is met. Attach evidence for every criterion on the linked card.

### Phase 4 implementation and verification

[Walkthrough, 26 findings and release checks](../../UAT/watchlists-briefing-follow-up.md) · ADR-042, ADR-323 and ADR-407 apply. The presentation and verification changes preserve the existing scheduling, consent and persistence contracts.

| Card | Delivered | Verification |
|---|---|---|
| .15 | Aligned F1, Overview, Watchlists quickstart and reference, Schedules and both illustrations. Documented both first decisions, time rules, quota, provider recovery and the separate stop and pause paths. | Checked all 18 guide links and inspected the disposable-profile illustrations. Keyboard and pointer tests cover schedule editing without zone data and shared-feed pause with changed memberships. If the Inspector is hidden, the guides describe the verified 100×42 route. |
| .16 | Extended the production journey driver and added a five-size terminal driver. Fixed obscured field values and Active state, restored the saved action and corrected stale navigation after a write. Retry loading now receives initial focus and restores setup on recovery. | Eight clock, decision and input combinations, an independent polling control, five cold starts with live resizing and a provider repair run. The walkthrough records the initial failures, observed Tab costs, scoped quality checks and synthetic boundaries. It makes no claim about live provider delivery. |

## Release verification for .16

Run in the implementation checkout with project dependencies installed. Record revision, profile, dimensions and command exit status. Reproduce failures with the exact node ID, diagnose and repeat the group. Preserve both results. The review observed 149 passes across the initial groups and four passes on smaller retries. This is historical context only.

| Case from the review | Deterministic observation |
|---|---|
| `Tests/UI/test_watchlists_first_source.py::test_inline_name_conflict_and_backend_roundtrip_keep_the_original_choice` | Hold the naming operation across the backend switch. Check selected ID, pending list creation and membership before and after release. |
| `Tests/Watchlists/test_watchlists_demo_banner.py::test_changed_schedule_cannot_redirect_banner_consent` | Change scope while the consent screen is open. Wait for the current projection. Verify no start, no redirected write and correct banner state. |
| `Tests/Subscriptions/test_daily_report_demo.py::test_run_demo_detached_rejects_a_second_start_and_seeds_once` | Block the first request on an event. Refuse a second start, release the first and count durable seeds. |
| `Tests/Watchlists/test_watchlists_demo_banner.py::test_demo_start_and_recovery[error]` | Observe admission, controlled failure and visible retry in order. Verify exactly one start for the first consent. |

### Scenario matrix

1. **At all five sizes**, cold-start the empty profile and repeat after shrinking and expanding the same session. Traverse focus and conditions for entry, feed creation, review, activation and stop. Include long labels, an address error, provider repair, F1, Back and Escape. Capture the actual painted cells and focus target on the decisive frame. Never substitute widget presence alone.
2. **Run both clocks by both first choices** at 160×42, covering keyboard and pointer for each. Read and cite the first text, compare preview with the stored row and projected due time, restart, collect fresh data and advance to a due attempt. Check a repeated tick, return through Ctrl+5 and Ctrl+7, stop at 100×30 and verify two further days leave retained history intact. For schedule-first with no previous anchor, check the immediate rolling occurrence separately and a future fixed occurrence. Do not require a manual first result.
3. **Prove freshness separately** with polling enabled, disabled, paused, mixed and failed feeds. With automatic checks enabled let the actual polling coordinator collect a synthetic second item. With checks off, prove that an attempt without new input is quiet, then explicitly check for another item. A manually injected check is evidence only for the manual path.
4. **Protect existing behavior** across direct source creation, checkbox/Space/Enter semantics, bulk import and partial counts, queued selection, stale confirmation, presets, long text and citation return, exact details, audio unavailability, queue management and shared-feed pause. Include one missing time-zone case and both daylight-saving boundaries.
5. **Publish** `Docs/UAT/watchlists-briefing-follow-up.md` with one row per ID, evidence links, phase owner, actual status, any remaining defect and exact limits. Include before/after Tab counts and failure history. Use sanitized synthetic data. Keep parent open for failed outcomes and open follow-up decisions.

### Targeted commands

Run each card's checks first. Finish with the existing named selectors and supplemental regression modules. Split heavy UI groups when needed and keep their individual results.

```bash
python -m pytest -q $(cat Docs/UAT/2026-12-16-watchlists-first-briefing/cases.txt)
python -m pytest -q Tests/Watchlists/test_briefing_reading.py Tests/Watchlists/test_humane_time.py Tests/Watchlists/test_watchlists_collections_screen.py::test_briefings_help_separates_feed_checks_from_scheduled_text
python -m pytest -q Tests/Subscriptions/test_daily_report_demo.py Tests/Scheduling/test_briefing_handler.py::test_scheduled_notice_distinguishes_non_text_outcomes Tests/Watchlists/test_watchlists_demo_banner.py
python -m pytest -q Tests/QA/test_watchlists_first_briefing_journey.py
python tldw_chatbook/css/build_css.py
python -m pytest -q Tests/UI/test_css_build_integrity.py Tests/UI/test_design_token_governance.py Tests/UI/test_component_pattern_governance.py
python -m pytest -q Tests/Architecture/test_module_size_ratchet.py Tests/Architecture/test_screen_size_ratchet.py
python scripts/check_backlog_task_ids.py
python scripts/check_backlog_task_files.py
git diff --check
git diff --cached --check
```

Lint and format-check only the scoped Python changes, including new tests. In a dedicated implementation branch, after staging only the intended changes, derive the list from the merge base and include staged work.

```bash
git diff --name-only --diff-filter=ACMR -z "$(git merge-base HEAD origin/dev)" -- '*.py' | xargs -0 python -m ruff check
git diff --name-only --diff-filter=ACMR -z "$(git merge-base HEAD origin/dev)" -- '*.py' | xargs -0 python -m ruff format --check
```

Only run the last two commands when the scoped diff includes Python. Verify local links in edited guides, check the generated bundle is reproducible and inspect the final diff for unrelated files. The full test suite and production provider calls are outside this plan's automated checks.

**Rollback.** Keep the prior editor, storage and scheduler APIs compatible. If a phase fails its acceptance checks, isolate the UI change that introduced the failure and restore its preceding presentation in a scoped revert. Preserve all user-created schedules, evidence and shared memberships. Never deactivate or delete user data as a rollback shortcut.
