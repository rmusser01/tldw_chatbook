# Watchlists implementation and agent usability validation

11 December 2026 · TASK-46172 · [Review](../UX/2026-12-11-watchlists-ux-review.md) · [ADR-402](../../backlog/decisions/402-watchlists-goal-navigation-and-safety.md)

> These results predate the 2026-12-22 rebase onto dev, which replaced some of the parts tested here (next-briefing preview, Turn off and Settings buttons, summary retry, pause in the source dialog). See the Implementation Notes in TASK-46172.

## Method

Three LLM agents evaluated paths outside their own implementation assignments, with access to the review and source. They were neither blind nor representative participants. Their judgments below are qualitative cognitive walkthroughs. Pilot observations and targeted assertions are identified separately. No human completion rates, satisfaction ratings or time estimates were inferred. The release targets in section I of the review remain human-study targets.

The Windows destination probe uses Textual 8.2.8, DestinationHarness with APP_STYLESHEETS, temporary config/home/data, null keyring and loopback-only outbound connections. Seed 10 synthetic local RSS addresses and 60 unread stories, 40 containing “ice”, long bodies and mixed-width titles. Enter, Escape, Down, Enter, Escape at 80×24. Visit Runs, Notifications and Briefings, return to Read, resize through 100×30, 120×40, 160×50 and 200×60. Type / ice Tab a u. Inspect the screen batch, not just the toast. No live model, external feed or unattended job was used.

## Agent walkthroughs

| Role and neutral task | Evidence and outcome | Residual risk |
|---|---|---|
| Daily reader and occasional visitor. Find another unread story, clear only ice reports, reverse it, recover an ignored story, resume after four weeks | Agent inspected actual Pilot text and code. Two articles opened and returned at 80 columns. The second used Down then Enter. Filtered batch contained 38 IDs, consistent with two matching articles opened, then cleared on undo. Code walkthrough found the Ignored filter and restore action, page continuation and earlier unread notice. | Initial capture had no focused widget after opening, a confusing summary failure and an unlabeled filter. Follow-up changes address those defects. The agent saw the original 30-day preset. A later revision accepts an explicit UTC receipt date and displays the applied cutoff. Further empty pages can require repeated continuation. |
| Keyboard-only subscriber and curator. Find tomorrow's stories, account for a partial import and stop monitoring without losing research | Agent traced n → source form → Add and check → Runs → Read. Independent Pilot verification exercised form focus and cancellation. Curator distinguished ordered Created, Existing and Invalid rows from group membership, and identified Keep before group deletion. | A group is not an executor. Pausing one shared source affects other groups. An address change needs a new identity. Group deletion does not stop the source. |
| Investigator and automation owner. Explain missing updates, verify a claim, predict closed-app behavior and stop a recurrence | Agent traced Notifications → Open evidence, Runs → counts, Briefings → Inputs and Turn off. Targeted checks cover record identity, retained counts, overlapping inputs and disabled-gate opt-out. | Silence without an alert still requires inspecting rule and source history. Legacy notifications without trustworthy ownership cannot open a guessed target. Real provider/scheduler state transitions need separate verification. |

## Evidence by finding

| Findings | Implemented direction | What to verify before release |
|---|---|---|
| WL01, WL05, WL09, WL11 | Dependent loss disclosure, mounted form focus, optional check, source settings, named selection actions and partial-result totals | Confirm keyboard cancellation and exact surviving records with shared membership and kept copies. Verify slow saves and a change of address in a disposable account. |
| WL02, WL04, WL06, WL13 | Use committed query and high-water boundary, queue early undo, page-aware feedback, ignored recovery, arrival preset | Repeat with live concurrent arrival traffic. Verify ignored recovery after leaving the destination, rollover and exact last-success interpretation. |
| WL03, WL08, WL16, WL17 | List-first compact reader, four destinations, named pane actions, shorter previews, distinct summary error, persistent help | Check native terminal focus and glyph widths. Verify fresh, empty, filtered, server and error states at each width. |
| WL07 | Status-only labeling, no inert Inspector staging button, explicit bounded article excerpt for Notes or Console | Check the final Console composer after navigation, failed route recovery and unusual source encodings. The Library editor and pending Console payload are covered below. |
| WL10, WL12, WL14, WL15 | Run arithmetic, identity-bound evidence, selection preview and cadence readiness | Verify missing and stale targets, actual generation drift, retry behavior and deferred scheduler reload. |
| WL18 | Keyboard interaction probes, textual state labels and design-token checks | Native screen-reader output, low-color contrast, zoom, multiplexers and motor accessibility remain untested. |

## Follow-up verification

With the updated compact layout, Enter focused the article scroll container, PageDown kept that focus and Escape returned to the original article list. The question key focused the scrollable help panel and Escape restored list focus. The visible filter now reads “Filter All”. The source summary timeout message identifies only the failed summary. Save note opened a confirmation with Cancel focused. Clicking Activity and then Overview focused their respective tabs.

A separate SQLite run seeded 20,000 unread articles across 10 local sources. Searching ice yielded 13,333 matches. Pilot sent a and u consecutively. The captured batch held 13,333 IDs while undo was in progress. The final receipt reported 13,333 restored and zero skipped. A direct SQL count confirmed 20,000 unread. The first probe used fewer sources than the original workload.

Two further offline probes used **1,000 sources and 20,000 unread articles** each. At 120×40, the first exposed wrapping and displaced header buttons. After limiting list headlines to 40 terminal cells and sizing the backend label to its text, [the second capture](watchlists-2026-12-11/scale.svg) shows five different titles and all three header actions. The article body uses the full headline. Both runs returned 13,333 matches, acknowledged queued undo and reported 13,333 restored with zero skipped. SQLite returned 20,000 unread. The [final text trace](watchlists-2026-12-11/scale.txt) includes focus, counts and the result of the independent query. These probes test the reader at high volume. They do not establish 1,000-source editing performance.

## Regression checks

Targeted suites exercised the delayed-write path, source creation, rule draft return, article transfer boundaries, page continuation, explicit receipt dates and token governance. A pagination fixture previously installed its fake during the startup read. A trace showed zero fake calls. Waiting for startup workers fixed this test and the page-two assertion passed. Both New and Edit rule-draft tests passed after the transient unresolved shared CSS variable cleared. The status-only check uses a real ingest gesture and replays a stale view to check that an older action cannot overwrite the saved status.

One repeated cancellation test timed out waiting for Read focus after the source form closed. The screen now restores the caller after layout and preserves the focused creation button across summary replacement. An isolated rerun checked the initial caller, the actual Cancel click and focus after return and passed. This is a single successful retest under variable load.

Separate post-change runs passed 11 cases for row states, compact navigation, transfers and activity, then three cases for the mixed-width headline, unread wording and compact journey. There is overlap between runs. No full-suite or human research result is implied.

## Pilot captures

These are intermediate snapshots of the agent walkthrough fixture. The [compact list](watchlists-2026-12-11/start.svg), [open story](watchlists-2026-12-11/enter.svg), [keyboard help](watchlists-2026-12-11/question.svg), [transfer confirmation](watchlists-2026-12-11/preview.svg) and [Activity](watchlists-2026-12-11/activity.svg) illustrate the interaction sequence. The later Retry summary button, arrival date field and revised unread counts postdate these frames. The original baseline is in the [review](../UX/2026-12-11-watchlists-ux-review.md).

## Changes after the agent walkthrough

- The compact layout stays list-first through the width range where automatic collapse would otherwise hide the list. Empty pages identify their filter or invite a source check. A summary timeout has a local retry action.
- Cancel from the Read entry point returns to its invoking control when available. Creation within Sources keeps the in-section fallback. The source Inspector distinguishes last success from last attempt.
- Arrivals supports a UTC date chosen by the reader. No visit time is stored. The Console transfer still requires a separate send, and a pending Library save blocks a duplicate activation.
- The command palette can find all seven numeric paths, including Briefings under its former Artifacts label.

## Follow-up on the dev-based branch

Across nine isolated runs, 101 distinct pytest cases passed after reruns. Counts were deduplicated by pytest node ID, including parameter values. The first run passed 30 checks across the screen, data layer, help and token governance. These checks used temporary profiles. No feed fetch, model request or production schedule was required.

| Review | What ran | Observed outcome |
|---|---|---|
| WL01, WL09, WL11 | On a real shared source, inspect deletion counts and cancel with Escape. Change the interval to 900 seconds, pause, then resume. Independently test the scheduler gate, filtered source selection and group creation. | The initial focus was Cancel. The original row, article and both memberships survived. The paused task was disabled and resumed as waiting. Inactive and auto-paused sources produced no scheduled run. Four source checks and five scheduler checks passed. |
| WL01, WL12, WL14 | A real scheduler handler generated a local briefing from one article using a simulated model response. The same source belonged to two groups. The test looked up the notification, matched the recorded inputs, then deleted one group. | The event identified the exact local briefing. Deleting the group removed its working copy. The link reported a missing record. The kept record was unchanged, and membership fell from two to one. |
| WL02, WL04, WL06 | On a 51-story database, Space continued from the last row of page one to the last unread story and then directed the reader to earlier pages. A second journey performed bulk read, opened and ignored a story, left for Activity, came back, restored it and attempted undo after an ingest. | The first attempt exposed a missing cursor after batch refresh. Restoring the highlighted identity fixed Enter. The restored story was unread, the batch was retained, and undo reported one protected skip. |
| WL05, WL08 | Cancel from Read, failed source summary followed by an in-place Retry, and timeout recovery. | Cancel returned to the original creation control. Retry removed the failure and returned to the empty-state action. |
| WL07 | With real Notes storage and Library editor, cancel then confirm the same article. Verify the saved ID, editor body, copy count, denied write and worker connections. Confirm and cancel separately at the pending Console handoff boundary. | Cancel created no copy. The confirmed save created one note, opened its exact ID and did not change the article to ingested. A denied write left no extra worker connection. Console received a staged payload and one navigation event. The test stopped before a live model call. |
| WL10, WL15 | Scheduler projection, simulated failure, dispatch, global gate and turning off stored cadence. | The 25 scheduling checks passed. Seven further checks verified provider visibility and scheduler-stopped, gate-disabled and reload-pending receipts painted at 100×30 and 180×50. The gate kept an inactive cadence visible and the separate Off path cleared it. Live provider authentication, background timing and human comprehension remain untested. |
| WL16, WL17 | The dev header now retains both rows during refresh. Tests navigated to Activity, switched between Runs and Rules with a draft, and returned from Help. The mixed-width test checks bounded title width and the unchanged source string. | Both New and Edit drafts survived. The user can return to the source table after help. The large capture contains five distinguishable titles. |

The main reproduction files are [reader and transfer journeys](../../Tests/UI/test_watchlists_compact_journey.py), [reader snapshot tests](../../Tests/DB/test_subscriptions_db_watchlists_reader_snapshot.py), [activity evidence](../../Tests/Watchlists/test_activity_evidence.py) and [scheduled briefing tests](../../Tests/Scheduling/test_briefing_handler.py).

The cursor fix passed the 21-case reader and filtering run. The final transfer, help and draft run passed eight checks. Counts overlap earlier runs.

## December 12 follow-up

Three LLM agents exercised the following paths in a separate checkout based on dev. They could inspect and change the implementation. This round measures deterministic behavior with synthetic data. It provides no human completion rates.

| Finding | Exercise and evidence |
|---|---|
| WL03, WL13 | [Return journeys](../../Tests/UI/test_watchlists_return_journeys.py) open a real SQLite article, return by keyboard and pointer at 100 and 80 columns, and resize repeatedly across the split threshold. The receipt-date fixture includes a late old article exactly at midnight UTC and excludes one a second earlier. A missing anchor leaves the next article unread. Switching to server recovery and back clears local selection and the old cutoff. |
| WL05, WL11 | [Source intent](../../Tests/UI/test_watchlists_source_intent.py) delays creation by 120 ms. Cold and warm **n** and the empty-state button preserve focus and cancellation. Preview, Check and Edit target the third row. Group targets two checked identities, including a hidden one. Clearing works with zero visible rows. The test observes dispatched identities without starting a remote check. |
| WL10, WL14 | [Activity evidence](../../Tests/Watchlists/test_activity_evidence.py) compares seven retained out of ten found against a 25% threshold. Disabled and foreign rules cannot produce a match. The first briefing preview changes after an arrival. A simulated failure leaves both inputs eligible. The retry selects two and cites one. An overlapping 41-item queue exercises the cap and group boundaries. |
| WL15 | The same tests check a failed attempt with no prior success, missing defaults, a stopped scheduler and the Settings route. [Cadence tests](../../Tests/Watchlists/test_watchlists_artifacts_pane.py) cover the disabled gate, clearing stored cadence and an unacknowledged reload at 100×30 and 180×50. No external model or unattended schedule was started. |
| WL08, WL16, WL18 | At 80×24 the compositor text retained **>**, **Unread** and the list hint in both light and dark themes after stripping style. A real **?** opened help and Escape returned focus. Typing **nds?** in search stayed literal. Clear search restored the list. A forced empty summary alongside loaded articles offered Retry and recovered without a false no-sources message. |

The mapper and tests keep backend ownership intact. Server Read presents recovery only. Pilot cannot establish native speech output, screen magnification behavior, actual low-color terminal behavior, multiplexer compatibility or human performance. WL18 remains open for those trials.

## Interpretation

These results support continued iteration. They do not establish release readiness. Prioritize observed interaction failures over agent preferences. For a human round use the original neutral instructions, time limits and separate measures for user actions and system wait. Record irreversible errors independently of task success.
