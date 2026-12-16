# Watchlists Daily Briefing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable local Watchlists users to create, preview, schedule, find and stop text briefings with either a fixed named-zone time or a rolling interval.

**Architecture:** SubscriptionsDB stores one choice per Watchlist. The existing scheduler projects it and claims due work through the briefing service. The reader, editor, command receipts and Schedules summary use the same projections, with Settings owning the global gate.

**Tech Stack:** Python ≥3.12, Textual ≥8.0.0,<9, SQLite, zoneinfo, Pydantic, pytest, Hypothesis.

**Spec:** [First daily briefing](../specs/2026-12-16-watchlists-daily-briefing-design.md) · [Original 26 findings](../../../.impeccable/critique/2026-12-16T18-45-39Z__screens-watchlists-collections-screen-py-46bbea42.md) · [TASK-47560](../../../backlog/tasks/task-47560%20-%20Guide-the-first-Watchlists-briefing-and-support-fixed-local-times-and-rolling-intervals.md)

## Four-phase verification

**PR #4251 integration.** After rebasing onto `dev` at `b492c2dfdb`, both schedule journeys passed with the repository's guide capture helpers and a test-local app driver. The walkthrough includes the refreshed frames and source manifest. All six Console workflow tests passed. The original phase results below describe the earlier checkout.

**December 16, 2026.** This record supersedes the open checks in the earlier phase notes. The [walkthrough](../../UAT/2026-12-16-watchlists-first-briefing.md) maps all 26 findings to evidence. The [Python file list](../../UAT/2026-12-16-watchlists-first-briefing/python-files.txt) defines the four-phase lint scope. This work follows [ADR-407](../../../backlog/decisions/407-watchlist-briefing-clocks-and-activation.md).

| Check | Result |
|---|---|
| Static analysis | All 119 listed files passed Ruff lint and formatting. Git found no whitespace errors. |
| Remaining plan commands | Ran the modules in groups, then reran failing cases after fixes. All 122 screen cases, 240 pane, inspector, dialog, demo and time cases, 184 Schedules and return cases and six Console cases passed across runs. The new interrupted-load regression also passed. Four feed tests and the Console round trip used temporary loopback listeners. |
| Scheduled delivery | Both real app journeys passed again with local fixtures, including restart, a late tick, duplicate prevention, return to text and Off. The 455-case regression run covered the clocks, projection, storage, services and command surface. Counts overlap across runs. |
| Startup | Deferred preview, OPML, filter and alert imports until first use. Measured 683 app imports against 688 and 1,039–1,040 modules at UI readiness against 1,040. After an earlier timing failure under concurrent load, all 20 performance checks passed together. The final warm start had one module of headroom. |
| Diagnostics | Reviewed changed calls, regenerated the inventory and verified 748 diagnostic owners and 16 sink files. The metadata test now follows two existing calls into their current modules. Watchlists tool failures still withhold backend details. |
| Repository checks | All 98 CSS bundle, token, worker, terminology and scheduler cases passed. The worker scan emitted two invalid escape warnings. The isolated size run emitted marker warnings because it ran without the application test fixtures. |
| Data boundaries | All 35 selected subscription ownership, read-only access and migration checks passed. |
| Size | The Watchlists, Schedules and Settings screens pass in the shared checkout. All 282 module, screen and Library size checks passed in a temporary export of the Python sources and tests at `dda42ce88f` with the listed files overlaid. No size limit was raised. |

The Schedules results refresh can supersede the initial queue load. The replacement now fetches definitions until the first successful publication. The scheduler shutdown test waits for a completed tick before measuring stop latency. Mounted tests use the private bootstrap profile, wait for the reader to commit navigation and activate the first feed through Enter.

**Shared checkout.** The unfiltered module check still reports five files changed outside this work, `Chat/console_agent_bridge.py`, `Chat/console_agent_reply.py`, `Chat/console_chat_controller.py`, `MCP/unified_control_plane_service.py` and `config.py` under `tldw_chatbook/`. The isolated size run separates those edits from the briefing changes. No full repository test sweep, paid live-provider check or participant study was performed. TASK-34000.61 tracks the separate live-key check. The four phases share files and were verified together. One scoped commit covers the parent and all twenty cards, replacing the original per-card commit steps.

## Global Constraints

```text
ADR required: yes
ADR path: backlog/decisions/407-watchlist-briefing-clocks-and-activation.md
Reason: Versioned storage, activation, named-zone recurrence, occurrence ownership and cross-surface contracts change.
```

[ADR-407](../../../backlog/decisions/407-watchlist-briefing-clocks-and-activation.md) is proposed. Review these defaults before implementation. Preserve ADR-019 scheduling, ADR-042 reader, ADR-172 Library, ADR-208 migrations, ADR-299 keyboard and ADR-323 report boundaries.

- Local only. One optional schedule per named Watchlist. No provider call from a read-only preview. No implicit monitoring changes on Off. No new external MCP mutation, credentials in receipts or changes to the current conversation.
- Test 100×30, 160×42 and 235×52. Read [design language](../../../backlog/docs/design-language.md) and [component patterns](../../../backlog/docs/component-patterns.md) before UI work. Use token classes, stable focus and source stylesheets. Rebuild generated CSS with `.venv/bin/python tldw_chatbook/css/build_css.py`. Run `.venv/bin/python -m pytest -q Tests/UI/test_design_token_governance.py` for style changes.
- Use validated inputs, parameterized SQL, existing DB transaction helpers and bounded off-loop reads. Keep widget predicates pure. Use identity and generation checks on asynchronous results. No real accounts, paid calls or private profiles in automated tests.
- Unstarted tasks remain **To Do**. When starting one, read its Markdown, relevant lessons and ADRs, move it to In Progress, then record its task-specific plan and ADR check before edits. On completion record evidence, affected docs and ADR references, check criteria and close through the CLI only after the repository DoD. Run targeted tests only. Keep unrelated changes out of commits.

## Sequence and overlap

The ordering below is for delivery. Direct dependencies are in each card. Clock computation and storage can start alongside UX work. No new activation path ships ahead of safe dispatch, compatible readers and confirmation. The phase 3 scheduling work can be developed concurrently with .6–.10 after the listed prerequisites. Release .14 and .15 together so the previous interval-only editor cannot silently overwrite a fixed choice.

| Phase | Deliverables | Release check |
|---|---|---|
| 1 | .1–.5 and the three existing tasks below | No surprise demo, misleading readiness or paid retry |
| 2 | .6–.10 | A new user gets a first result or understands a quiet feed |
| 3 | .11–.17 | Fixed and rolling previews match actual jobs, restart, return and Off |
| 4 | .18–.20 | Reading, guides and evidence reconciled across all 26 findings |

**Reuse work already owned elsewhere.** [TASK-34000.61](../../../backlog/tasks/task-34000.61%20-%20Watchlists-Try-the-demo-banner-asks-for-the-same-paid-demo-consent-before-seeding.md) owns Watchlists demo consent. [TASK-34000.62](../../../backlog/tasks/task-34000.62%20-%20Briefings-and-the-Reports-demo-consent-call-chat_api_call-with-a-readiness-key-for-custom-custom_2-local_llm-providers.md) owns provider key mapping. [TASK-34000.64](../../../backlog/tasks/task-34000.64%20-%20Reports-demo-reuse-run-toasts-name-the-reused-watchlist-and-Watchlists-stays-reachable-with-Items-collapsed.md) owns reuse notifications and Library access. Their current criteria remain in force. Verify them on the integration base and coordinate existing owners. Do not recreate these tasks.

**Integration check.** The audit captured `dda42ce88f`. The separate [Watchlists release branch at 86d1f9e2ba](https://github.com/rmusser01/tldw_chatbook/commit/86d1f9e2ba) carries TASK-46172 and ADR-402 outside this checkout. It already tackles section labels, Add and check, keyboard help, selection, input previews and Off. Before .1–.10 and .15–.17 compare the actual target branch against that work. Adopt any landed behavior and prove its criteria with the tests below. Where an item already passes, record evidence and implement only the remaining gap. Keep its goal-based navigation if present. Do not require an unrelated branch merge or duplicate the tab strip.

## Finding ownership

The first card owns the finding. Additional cards provide prerequisites or integration. [TASK-47560.20](../../../backlog/tasks/task-47560.20%20-%20Verify-the-complete-first-briefing-journey-and-all-26-review-findings.md) verifies every row. These IDs refer to the December 16 review, independently of the December 11 WL identifiers.

| Finding | Scope | Backlog |
|---|---|---|
| 01 | Find daily setup | [TASK-47560.10](../../../backlog/tasks/task-47560.10%20-%20Guide-first-time-users-from-the-empty-reader-to-a-verified-text-briefing.md) |
| 02 | Visible demo controls | [TASK-47560.1](../../../backlog/tasks/task-47560.1%20-%20Confirm-the-scope-and-cost-of-example-feeds-before-exposing-the-banner.md) |
| 03 | Consent before example activity | [TASK-47560.1](../../../backlog/tasks/task-47560.1%20-%20Confirm-the-scope-and-cost-of-example-feeds-before-exposing-the-banner.md) · [TASK-34000.61](../../../backlog/tasks/task-34000.61%20-%20Watchlists-Try-the-demo-banner-asks-for-the-same-paid-demo-consent-before-seeding.md) |
| 04 | Meaningful empty state and help | [TASK-47560.10](../../../backlog/tasks/task-47560.10%20-%20Guide-first-time-users-from-the-empty-reader-to-a-verified-text-briefing.md) · [TASK-47560.19](../../../backlog/tasks/task-47560.19%20-%20Document-the-direct-Watchlists-journey-and-both-schedule-modes.md) |
| 05 | One action to a focused form | [TASK-47560.6](../../../backlog/tasks/task-47560.6%20-%20Open-the-source-form-in-one-action-and-retain-a-named-Watchlist-destination.md) |
| 06 | Named destination on either path | [TASK-47560.6](../../../backlog/tasks/task-47560.6%20-%20Open-the-source-form-in-one-action-and-retain-a-named-Watchlist-destination.md) · [TASK-47560.10](../../../backlog/tasks/task-47560.10%20-%20Guide-first-time-users-from-the-empty-reader-to-a-verified-text-briefing.md) |
| 07 | Persistent fields and validation | [TASK-47560.7](../../../backlog/tasks/task-47560.7%20-%20Label-feed-fields-and-separate-source-polling-from-briefing-frequency.md) |
| 08 | Checks vs generation | [TASK-47560.7](../../../backlog/tasks/task-47560.7%20-%20Label-feed-fields-and-separate-source-polling-from-briefing-frequency.md) · [TASK-47560.15](../../../backlog/tasks/task-47560.15%20-%20Preview-and-confirm-daily-local-or-rolling-briefing-schedules.md) |
| 09 | Membership vs row focus | [TASK-47560.8](../../../backlog/tasks/task-47560.8%20-%20Make-source-membership-selection-discoverable-by-keyboard-and-pointer.md) |
| 10 | Visible bulk options | [TASK-47560.9](../../../backlog/tasks/task-47560.9%20-%20Expose-bulk-feed-options-and-reconcile-partial-import-counts.md) |
| 11 | Accurate partial batch totals | [TASK-47560.9](../../../backlog/tasks/task-47560.9%20-%20Expose-bulk-feed-options-and-reconcile-partial-import-counts.md) |
| 12 | Checked and eligible counts | [TASK-47560.2](../../../backlog/tasks/task-47560.2%20-%20Separate-missing-briefing-inputs-from-quiet-feeds-and-valid-previews.md) · [TASK-47560.10](../../../backlog/tasks/task-47560.10%20-%20Guide-first-time-users-from-the-empty-reader-to-a-verified-text-briefing.md) |
| 13 | Valid next action without scope | [TASK-47560.2](../../../backlog/tasks/task-47560.2%20-%20Separate-missing-briefing-inputs-from-quiet-feeds-and-valid-previews.md) · [TASK-47560.10](../../../backlog/tasks/task-47560.10%20-%20Guide-first-time-users-from-the-empty-reader-to-a-verified-text-briefing.md) |
| 14 | Explain inclusion and preview | [TASK-47560.2](../../../backlog/tasks/task-47560.2%20-%20Separate-missing-briefing-inputs-from-quiet-feeds-and-valid-previews.md) · [TASK-47560.10](../../../backlog/tasks/task-47560.10%20-%20Guide-first-time-users-from-the-empty-reader-to-a-verified-text-briefing.md) |
| 15 | No empty-list false success | [TASK-47560.2](../../../backlog/tasks/task-47560.2%20-%20Separate-missing-briefing-inputs-from-quiet-feeds-and-valid-previews.md) · [TASK-47560.13](../../../backlog/tasks/task-47560.13%20-%20Claim-each-scheduled-local-date-once-through-the-existing-briefing-handler.md) |
| 16 | Readiness and provider recovery | [TASK-47560.3](../../../backlog/tasks/task-47560.3%20-%20Show-the-actual-briefing-model-and-recover-from-missing-provider-setup.md) · [TASK-34000.62](../../../backlog/tasks/task-34000.62%20-%20Briefings-and-the-Reports-demo-consent-call-chat_api_call-with-a-readiness-key-for-custom-custom_2-local_llm-providers.md) · [TASK-47560.14](../../../backlog/tasks/task-47560.14%20-%20Round-trip-both-briefing-clocks-through-commands-and-status-receipts.md) · [TASK-47560.15](../../../backlog/tasks/task-47560.15%20-%20Preview-and-confirm-daily-local-or-rolling-briefing-schedules.md) |
| 17 | Reload vs paid retry | [TASK-47560.4](../../../backlog/tasks/task-47560.4%20-%20Separate-briefing-recovery-from-history-reload-and-preserve-the-last-good-result.md) |
| 18 | Readable text and optional audio | [TASK-47560.18](../../../backlog/tasks/task-47560.18%20-%20Prioritize-readable-briefing-text-and-offer-audio-only-when-usable.md) |
| 19 | Humane time and detail | [TASK-47560.18](../../../backlog/tasks/task-47560.18%20-%20Prioritize-readable-briefing-text-and-offer-audio-only-when-usable.md) |
| 20 | Both clocks and deliberate activation | [TASK-47560.11](../../../backlog/tasks/task-47560.11%20-%20Define-fixed-local-and-elapsed-briefing-occurrence-calculations.md) · [TASK-47560.12](../../../backlog/tasks/task-47560.12%20-%20Persist-one-briefing-schedule-per-Watchlist-and-migrate-existing-clocks.md) · [TASK-47560.13](../../../backlog/tasks/task-47560.13%20-%20Claim-each-scheduled-local-date-once-through-the-existing-briefing-handler.md) · [TASK-47560.14](../../../backlog/tasks/task-47560.14%20-%20Round-trip-both-briefing-clocks-through-commands-and-status-receipts.md) · [TASK-47560.15](../../../backlog/tasks/task-47560.15%20-%20Preview-and-confirm-daily-local-or-rolling-briefing-schedules.md) |
| 21 | Full units and next time | [TASK-47560.15](../../../backlog/tasks/task-47560.15%20-%20Preview-and-confirm-daily-local-or-rolling-briefing-schedules.md) · [TASK-47560.14](../../../backlog/tasks/task-47560.14%20-%20Round-trip-both-briefing-clocks-through-commands-and-status-receipts.md) |
| 22 | Find schedules across destinations | [TASK-47560.16](../../../backlog/tasks/task-47560.16%20-%20Locate-a-scheduled-briefing-from-Schedules-and-reopen-its-latest-result.md) |
| 23 | Return to the right result | [TASK-47560.16](../../../backlog/tasks/task-47560.16%20-%20Locate-a-scheduled-briefing-from-Schedules-and-reopen-its-latest-result.md) |
| 24 | Consistent outcomes and freshness | [TASK-47560.5](../../../backlog/tasks/task-47560.5%20-%20Align-scheduled-and-demo-outcomes-with-the-last-written-briefing.md) · [TASK-47560.13](../../../backlog/tasks/task-47560.13%20-%20Claim-each-scheduled-local-date-once-through-the-existing-briefing-handler.md) |
| 25 | Stop independently of polling | [TASK-47560.17](../../../backlog/tasks/task-47560.17%20-%20Stop-recurring-briefings-independently-of-feed-monitoring-and-history.md) · [TASK-34000.64](../../../backlog/tasks/task-34000.64%20-%20Reports-demo-reuse-run-toasts-name-the-reused-watchlist-and-Watchlists-stays-reachable-with-Items-collapsed.md) |
| 26 | Direct and Console guides | [TASK-47560.19](../../../backlog/tasks/task-47560.19%20-%20Document-the-direct-Watchlists-journey-and-both-schedule-modes.md) |

## Shared contracts and file ownership

Paths below refer to the reviewed branch. The task cards identify exact edit and test files. Recheck schema number and module ownership at pickup. Keep new state in the indicated focused modules and leave the large Watchlists screen as coordinator.

**.2 and .3 → .10, .13–.15.** Add a read-only `inspect_inputs(db: SubscriptionsDB, watchlist_id: int, *, now: datetime) -> BriefingInputs` in `Subscriptions/briefing_readiness.py`. The frozen snapshot carries watchlist_id, state, member_count, checked_count, failed_count, eligible_count, featured_count, overflow_count, at most five titles and the reviewed selection identity. Derive eligible_count from the selected item count and report overflow separately. Use states no_scope, no_sources, unchecked, checks_failed, partial, quiet, needs_picks and ready. Block empty membership at admission even if it changed since preview. Use `select_briefing_items(db, watchlist_id, mode=mode, now=now)`. Pair with persisted preset/default resolution and existing readiness checks. Keep readiness, tested evidence and last outcome distinct. Derive display state from these inputs. Never persist a setup draft. Explicitly revalidate the saved identity on every return from Settings.

**.11 → .12–.15.** In `Scheduling/services/briefing_clock.py` expose pure functions `daily_slot(day: date, hhmm: str, timezone: str) -> datetime | None` and `next_daily_slot(*, now: datetime, activated_at: datetime, last_claimed: date | None, hhmm: str, timezone: str) -> datetime`. Return aware UTC instants. Reject naive inputs, malformed clocks and unknown zones. A missing local date yields no daily_slot. Use the chosen ZoneInfo zone and both folds, verify by UTC round trip, minimize UTC among matches and advance by whole minutes only within the date for a gap. Check time zone data on every supported packaging platform. Offer repair if missing. Do not change generic reminder behavior.

```python
# Executable test example for .11
from datetime import UTC, date, datetime

from tldw_chatbook.Scheduling.services.briefing_clock import daily_slot

def test_gap_and_fold_have_one_chosen_instant():
    zone = "America/Los_Angeles"
    assert daily_slot(date(2027, 3, 14), "02:30", zone) == datetime(2027, 3, 14, 10, tzinfo=UTC)
    assert daily_slot(date(2027, 11, 7), "01:30", zone) == datetime(2027, 11, 7, 8, 30, tzinfo=UTC)
```

For a fixed slot start at the later of today's schedule-zone date and the day after last_claimed, if present. Skip missing dates and instants at or before activation. A remaining slot earlier today stays due. Resolve relative to dispatch time again before charging. For intervals retain `next_briefing_eligibility` based on max(latest attempt, latest completion) plus seconds, or now when neither exists. Any stale rolling job must respect intervening manual history.

**.12 → .13–.17.** Extend `watchlists` in SubscriptionsDB v3→v4, preserving `briefing_cadence_seconds`. Add nullable `briefing_local_time` (HH:MM), `briefing_timezone` (IANA), `briefing_activated_at` (UTC ISO), `briefing_last_claimed_date` (ISO local date), plus nonnegative integer `briefing_schedule_revision` default 0. Off has no timing fields. Interval has seconds alone. Daily has time, zone and activation with nullable claimed date. Validate the complete tuple in the writer and SQLite constraints or paired insert/update triggers. Never silently coerce invalid rows. Move older recognized schemas through the existing chain and preserve future-version refusal. Update fresh creation, version normalization, strict schema expectations, shipped SQL and recovery fixtures. The architecture prose still mentions v2. Trust the checked-out DB constant.

Preserve omitted-versus-null behavior of `set_watchlist_briefing_settings`. A change to timing increments revision and resets the daily cursor. Unchanged timing preserves it. A real Off invalidates queued work. Edit conflicts return the current state. Do not let a stale draft overwrite a more recent change. Extend `list_briefing_schedules`, command/agent read rows and the screen's settings query so fixed rows with NULL seconds still count. Keep separate `last_written_at` for complete text and historical success anchors used in interval arithmetic.

**.13 → .14.** Keep `briefing:<id>` and `briefing_job`. Add a briefing-specific projection subtype of `ScheduledTask` carrying revision and due local date so JSON serialization retains them without extra fields on unrelated tasks. Pass this evidence into the existing handler and an optional scheduled-claim argument on the briefing service and DB admission path. Never use the detached dispatcher ledger as proof of generated text.

```text
BEGIN IMMEDIATE on the existing SubscriptionsDB writer
  Re-read list, schedule revision, members and latest activity
  Reject stale, disabled, invalid, wrong-date or no-longer-due jobs
  Insert the normal generating row under its existing unique claim
  If another writer won, leave the slot unconsumed and return without side effects
  On a daily win, advance last_claimed_date conditionally for this revision
  Roll back both writes if the conditional update failed
COMMIT before any provider work
Execute only the winning receipt, publish outcome and refresh the queue
```

Check app gate, maintenance and emergency stop before admission. Re-resolve current preset and provider. Reject a zero-member schedule write through both local entry points. Keep an existing schedule with no remaining members visible as blocked. A blocked job has a visible reason and waits for a relevant change or bounded scheduler recheck. Do not spin, charge or create false history. On manual overlap defer the fixed slot until the claim clears that day. A terminal failure, quiet run or interrupted admitted job consumes its occurrence. Reconciliation and explicit manual recovery remain available. Test file-backed concurrency with two connections, real in-memory SQLite for single-connection cases, and a fixed injected clock.

**.14 → .15–.17.** Extend the shared `WatchlistsCommandService.set_briefing_schedule(arguments: object) -> str` JSON request, retaining the existing property names. These examples are mutually exclusive.

```json
[
  {"collection_id":"local:watchlist:7","cadence":"daily_local","time_of_day":"08:00","timezone":"America/Los_Angeles"},
  {"collection_id":"local:watchlist:7","cadence":"every_24_hours"},
  {"collection_id":"local:watchlist:7","cadence":9000},
  {"collection_id":"local:watchlist:7","cadence":"off"}
]
```

Require both daily fields only with daily_local. Preserve every_12_hours, every_7_days, custom 3,600–2,678,400 integer seconds, optional preset_id and selection_mode. Reject booleans and unknown keys. Pass an optional expected_revision for edits. Return schedule_kind (off, interval, daily_local), schedule_revision, applicable fields, next_eligible_at, last_attempt_at, last_written_at, readiness, gate, loop, reload request/acknowledgement and recovery. Scope provider details to authorized local clients. Retain existing bounded external metadata and avoid exposing a named time zone through external MCP. Use safe state and existing next instant where allowed. Keep the approved Console argument review. Release writer support only with compatible readers and activation review.

## Implementation cards

All product paths below start at the repository root. Each test block gives a concrete assertion for the scenario above it, using local variables from that scenario. Use existing harnesses in the named tests. Add the marked files as needed. Run the named command before and after edits. First demonstrate the exact gap or record evidence that it is already resolved. Never count an import failure, refused profile or timing race as UX evidence.

## Phase 1 — Trust and recovery

### Implementation record · December 16, 2026

The working tree implements .1 through .5 and the three dependency changes. It keeps rolling intervals and the existing storage format. Fixed local times and named time zones remain in Phase 3. See [the user guide](../../User_Guide/watchlists.md#review-a-first-briefing) and [runtime behavior](../../Architecture/subscriptions-watchlists.md#briefing-readiness-and-recovery).

- **Consent** — Keyboard and pointer tests check the painted labels, initial Cancel focus and zero side effects at all three target sizes. In an isolated 160×42 TldwCli run using a configured local model, Cancel left Watchlists, memberships, sources, items, runs, briefings and presets at zero. Dismiss survived leaving and returning. The profile was deleted. No external provider was called. TASK-34000.61 criterion 5 still needs a real provider key.
- **Input and route review** — A schedule saved by automation before a check stays pending. The scheduler waits for at least one successful latest check. The UI revalidates the reviewed selection and provider before retry or activation. Settings returns to the saved local Watchlist. An existing unscheduled Daily Brief must be renamed or configured directly to avoid altering its feeds.
- **Recovery** — A combined run passed 311 tests and exposed one case where a failed history read obscured a generation failure. The reader now reports both. The history and selection rerun passed 31 tests. Six focused checks passed for the combined error, read recovery and pending schedules. These runs overlap.
- **Final rerun** — 206 tests passed in the focused run below. Pytest warned that open file descriptors increased by 261 over the session against a limit of 200. The cause is unconfirmed.

  ```bash
  .venv/bin/python -m pytest -q --tb=short \
    Tests/Watchlists/test_watchlists_artifacts_refresh_states.py::test_generation_failure_preserves_last_good_content_and_has_own_state \
    Tests/Watchlists/test_briefing_readiness.py Tests/Tools/test_watchlists_command_service.py \
    Tests/Watchlists/test_watchlists_demo_banner.py Tests/Subscriptions/test_briefing_service.py \
    Tests/Scheduling/test_briefing_projection.py Tests/Scheduling/test_briefing_handler.py
  ```

- **Qualification** — The scoped module-size checks passed. Ruff found no new diagnostics on changed lines or new modules. Whole-file checks still report 124 existing diagnostics and six files with prior formatting differences. The app import count held at 687. The UI-ready module count was 1,042 with and without this work, above the 1,040 limit. No budget was increased.
- **Tracking** — The eight cards retain In Progress status pending repository completion checks. All criteria except the live-key check have recorded evidence. The changes remain uncommitted in the shared checkout.

### 1. Confirm the scope and cost of example feeds before exposing the banner

[TASK-47560.1](../../../backlog/tasks/task-47560.1%20-%20Confirm-the-scope-and-cost-of-example-feeds-before-exposing-the-banner.md) · Findings 02, 03 · Requires [TASK-34000.61](../../../backlog/tasks/task-34000.61%20-%20Watchlists-Try-the-demo-banner-asks-for-the-same-paid-demo-consent-before-seeding.md)

Hidden focus can start a persistent paid demo. Integrate the existing consent work with the rendered Watchlists banner.

- **Work in** `tldw_chatbook/UI/Screens/watchlists_collections_screen.py`, `tldw_chatbook/UI/Library_Modules/library_artifacts_controller.py`, `tldw_chatbook/Subscriptions/daily_report_demo.py`, `tldw_chatbook/css/features/_watchlists.tcss`
- **Verify with** `Tests/Watchlists/test_watchlists_demo_banner.py`

- [x] Reproduce — Cancel before confirming twice with a counted fake runner, then return an unavailable result.
- [x] Run `.venv/bin/python -m pytest -q Tests/Watchlists/test_watchlists_demo_banner.py` and check the failing assertion against the intended behavior.

```python
assert (writes, fetches, starts) == (0, 0, 0)  # on Cancel
```

- [x] Fit both controls in a compact, token-sized action row. Invoke the shared consent path from TASK-34000.61. Guard the mounted banner and surface detached task failure even when the screen changes.
- [x] Rerun the targeted command. Use example feeds and Dismiss paint fully with visible focus at 160×42 and 235×52 and remain reachable at 100×30. Re-entering after dismissal respects that preference.
- [x] Check the remaining boundaries. Keyboard and pointer reach the same Cancel-first consent as Library. The user sees named feeds, hourly polling, recurrence, model, optional speech costs and stop instructions before any write or request. Cancel and Escape leave no writes or calls. One confirmation starts at most one job. Unavailable setup and failed starts retain an actionable message on the correct screen.
- [x] Review the scoped diff, run the applicable checks below and record the result on TASK-47560.1.

### 2. Separate missing briefing inputs from quiet feeds and valid previews

[TASK-47560.2](../../../backlog/tasks/task-47560.2%20-%20Separate-missing-briefing-inputs-from-quiet-feeds-and-valid-previews.md) · Findings 12, 13, 14, 15 · No prerequisite card

A named list with zero feeds can record a successful empty attempt. Give every setup state a useful action.

- **Work in** `tldw_chatbook/Subscriptions/briefing_selection.py`, create `tldw_chatbook/Subscriptions/briefing_readiness.py`, `tldw_chatbook/UI/Watchlists_Modules/artifacts_pane.py`, `tldw_chatbook/Tools/watchlists_command_service.py`
- **Verify with** `Tests/Subscriptions/test_briefing_selection.py`, create `Tests/Watchlists/test_briefing_readiness.py`

- [x] Reproduce — Seed zero members, then one checked quiet feed, then an unread item outside the window and one queued pick.
- [x] Run `.venv/bin/python -m pytest -q Tests/Subscriptions/test_briefing_selection.py Tests/Watchlists/test_briefing_readiness.py` and check the failing assertion against the intended behavior.

```python
assert (snapshot.state, snapshot.eligible_count) == ('no_sources', 0)
```

- [x] Add inspect_inputs(db, watchlist_id, *, now) returning a bounded input snapshot. Join member health to the existing selection and recheck membership at write time. Preserve existing automation clients that save before a first fetch as visibly pending.
- [x] Rerun the targeted command. No scope, no members, never checked, all checks failed, partial success, healthy quiet, queue-only without picks and ready each lead to a distinct next action. Off and history remain available.
- [x] Check the remaining boundaries. Preview uses the same selection rules as generation, with eligible counts, bounded titles, mode, overflow and the first seven-day rule. No model, fetch, status change or watermark write occurs on preview. Direct activation and Generate refuse zero sources without creating an attempt. The UI offers Check now for untested feeds and explicit waiting for verified quiet ones. Removing the last member preserves history and flags the schedule.
- [x] Review the scoped diff, run the applicable checks below and record the result on TASK-47560.2.

### 3. Show the actual briefing model and recover from missing provider setup

[TASK-47560.3](../../../backlog/tasks/task-47560.3%20-%20Show-the-actual-briefing-model-and-recover-from-missing-provider-setup.md) · Findings 16 · Requires [TASK-34000.62](../../../backlog/tasks/task-34000.62%20-%20Briefings-and-the-Reports-demo-consent-call-chat_api_call-with-a-readiness-key-for-custom-custom_2-local_llm-providers.md)

A scheduler reload can succeed even if the provider cannot generate a briefing.

- **Work in** `tldw_chatbook/Subscriptions/briefing_service.py`, `tldw_chatbook/Tools/watchlists_command_service.py`, `tldw_chatbook/UI/Screens/watchlists_collections_screen.py`, `tldw_chatbook/UI/Watchlists_Modules/artifacts_pane.py`
- **Verify with** `Tests/Subscriptions/test_briefing_service.py`, `Tests/Tools/test_watchlists_command_service.py`

- [x] Reproduce — Compare no-key, preset, custom and changed chat routes using a call recorder. Return from Settings after switching backend.
- [x] Run `.venv/bin/python -m pytest -q Tests/Subscriptions/test_briefing_service.py Tests/Tools/test_watchlists_command_service.py` and check the failing assertion against the intended behavior.

```python
assert not ready and model_calls == []
```

- [x] Use resolve_persisted_briefing_defaults and preset resolution with provider readiness. Keep configured names separate from credential state and latest generation evidence. Preserve the Watchlist ID through provider setup.
- [x] Rerun the targeted command. Preset overrides and saved defaults identify the same provider and model that execute, including custom routes. The active chat never silently redirects the call.
- [x] Check the remaining boundaries. Setup distinguishes unavailable, configured but untested, and last working pair. It explains data sent and potential cost. Missing setup links to Settings and restores the same list and draft on return. Blocked generation makes zero model calls. A saved but unusable schedule reads as inactive or needs attention even after reload acknowledgement, with no raw credentials or provider payload displayed.
- [x] Review the scoped diff, run the applicable checks below and record the result on TASK-47560.3.

### 4. Separate briefing recovery from history reload and preserve the last good result

[TASK-47560.4](../../../backlog/tasks/task-47560.4%20-%20Separate-briefing-recovery-from-history-reload-and-preserve-the-last-good-result.md) · Findings 17 · No prerequisite card

A previous result can conceal a failed attempt. Reloading history must never be mistaken for a new paid generation.

- **Work in** `tldw_chatbook/UI/Watchlists_Modules/artifacts_pane.py`, `tldw_chatbook/UI/Screens/watchlists_collections_screen.py`
- **Verify with** `Tests/Watchlists/test_watchlists_artifacts_refresh_states.py`, `Tests/Watchlists/test_watchlists_artifacts_selection_in_place.py`

- [x] Reproduce — Complete one row, fail a second, reload history, switch scope mid-read and return.
- [x] Run `.venv/bin/python -m pytest -q Tests/Watchlists/test_watchlists_artifacts_refresh_states.py Tests/Watchlists/test_watchlists_artifacts_selection_in_place.py` and check the failing assertion against the intended behavior.

```python
assert model_call_count_after_reload == model_call_count_before_reload
```

- [x] Apply _update_view_state_ui after each recompose and bind the latest attempted ID separately from selected history. Keep RefreshBriefingsRequested read-only and use GenerateBriefingRequested for explicit regeneration.
- [x] Rerun the targeted command. A failed attempt shows a durable safe diagnosis, timestamp and appropriate action while any retained body is explicitly labeled with its older date.
- [x] Check the remaining boundaries. Reload history performs only a read. Generate again makes at most one newly confirmed request. A saved result that cannot be read offers recovery by its original ID. Healthy, empty and loading views have no unrelated Retry or Inspect Runs buttons after remount, resizing, selection and schedule changes.
- [x] Review the scoped diff, run the applicable checks below and record the result on TASK-47560.4.

### 5. Align scheduled and demo outcomes with the last written briefing

[TASK-47560.5](../../../backlog/tasks/task-47560.5%20-%20Align-scheduled-and-demo-outcomes-with-the-last-written-briefing.md) · Findings 24 · Requires [TASK-34000.64](../../../backlog/tasks/task-34000.64%20-%20Reports-demo-reuse-run-toasts-name-the-reused-watchlist-and-Watchlists-stays-reachable-with-Items-collapsed.md)

A quiet run is currently described as success, failure or ready depending on the surface.

- **Work in** `tldw_chatbook/DB/Subscriptions_DB.py`, `tldw_chatbook/Scheduling/scheduler/handlers/briefing_handler.py`, `tldw_chatbook/Subscriptions/daily_report_demo.py`, `tldw_chatbook/UI/Screens/watchlists_collections_screen.py`
- **Verify with** `Tests/Scheduling/test_briefing_handler.py`, `Tests/Subscriptions/test_daily_report_demo.py`, `Tests/Watchlists/test_watchlists_artifacts_refresh_states.py`

- [x] Reproduce — Drive complete, empty and failed rows through both notification paths with notifications suppressed and enabled.
- [x] Run `.venv/bin/python -m pytest -q Tests/Scheduling/test_briefing_handler.py Tests/Subscriptions/test_daily_report_demo.py Tests/Watchlists/test_watchlists_artifacts_refresh_states.py` and check the failing assertion against the intended behavior.

```python
assert last_written_at == complete_at and last_attempt_at == failed_at
```

- [x] Add a complete-only last_written_at projection alongside the existing scheduling anchor. Share outcome copy and invalidate visible history by stable list ID on terminal events, independently of notification preferences.
- [x] Rerun the targeted command. Completed text, quiet, failed, interrupted and in-progress attempts are distinguishable in history, demo and scheduled notices. Quiet produces no warning or ready claim and no cast.
- [x] Check the remaining boundaries. Last feed check, last attempt, last text written and next attempt are separate. Empty advances rolling eligibility without moving the last text date or overwriting a prior failure diagnosis. An open pane updates after a scheduled completion without manual Refresh. A late event cannot retarget a different list or erase a selected earlier result.
- [x] Review the scoped diff, run the applicable checks below and record the result on TASK-47560.5.

## Phase 2 — First result

### Phase 2 implementation record

- **First result.** The local guide retains a named Watchlist through source entry, Read, Runs and provider setup. It offers a saved briefing or a quiet result after a successful check. It leaves recurrence unchanged under [ADR-407](../../../backlog/decisions/407-watchlist-briefing-clocks-and-activation.md).
- **Source entry.** The form and frequency run passed 66 tests. The eight first-source cases include delayed mount, cancellation, inline naming, conflict and correction. The selection run passed 29 tests. The bulk suite passed 48 tests before review and a focused follow-up passed 14, including new paging and recovery cases. These runs overlap.
- **Verification.** The 71-test integration run covered first setup, cold open, destination and vocabulary checks, readiness, selection and design tokens. The keyboard path used the mounted app, real SQLite and scripted feed and model responses. It recorded one explicit model call, one complete briefing and zero schedules. A separate isolated app run at 100×30 showed the entry and the saved Watchlist with Add feed and Link existing in view. No live provider charge was incurred.
- **Review.** The guide now checks freshness against each source's interval, explains paused checks, exposes selection mode for an empty queue and preserves local identity across detours. Bulk selection reconciles pages beyond the first 100 sources. A failed refresh retries the read alone.
- **Qualification.** Both screen size checks passed. Ruff passed on the six new or newly shared Python files. Across 19 tracked Python files the diagnostics fell from 120 to 116, with no added diagnostics and the same three files needing whole-file formatting. A final pass of 25 source entry, pointer, provider recovery and saved-text tests succeeded. Both import checks passed at 687 app modules. The UI-ready census failed at 1,044 against 1,040. Its additional entries since the Phase 1 run were console_run_start_tools and character_conversation_search. No Watchlists module appeared in the reported additions. The five cards remain In Progress pending repository checks. Changes remain uncommitted in the shared checkout.

### 6. Open the source form in one action and retain a named Watchlist destination

[TASK-47560.6](../../../backlog/tasks/task-47560.6%20-%20Open-the-source-form-in-one-action-and-retain-a-named-Watchlist-destination.md) · Findings 05, 06 · No prerequisite card

The promoted path can strand a first feed in Unassigned or require pressing New source twice.

- **Work in** `tldw_chatbook/UI/Screens/watchlists_collections_screen.py`, `tldw_chatbook/UI/Watchlists_Modules/sources_pane.py`, `tldw_chatbook/Subscriptions/watchlist_bundle_service.py`
- **Verify with** `Tests/UI/test_watchlists_create_form_destination.py`, `Tests/UI/test_watchlists_source_create_form.py`

- [x] Reproduce — Delay the pane mount, send n once, type a URL, create Daily and verify the membership after reload.
- [x] Run `.venv/bin/python -m pytest -q Tests/UI/test_watchlists_create_form_destination.py Tests/UI/test_watchlists_source_create_form.py` and check the failing assertion against the intended behavior.

```python
assert app.focused.id == 'sources-create-name'
```

- [x] Replace the timer-dependent open with a one-shot intent consumed by the mounted Sources pane. Restore its draft after the name dialog and bind membership through WatchlistBundleService.
- [x] Rerun the targeted command. New source and n from Read both open a mounted form focused on Name in one activation under delayed section loads. Cancel restores the caller.
- [x] Check the remaining boundaries. A first-time user can create a named Watchlist inline, keep the typed feed and see that destination selected before save. Existing lists preselect by identity. An already unassigned source can join the chosen list without duplication. Cancel, conflicts and backend changes never silently attach a feed to another list.
- [x] Review the scoped diff, run the applicable checks below and record the result on TASK-47560.6.

### 7. Label feed fields and separate source polling from briefing frequency

[TASK-47560.7](../../../backlog/tasks/task-47560.7%20-%20Label-feed-fields-and-separate-source-polling-from-briefing-frequency.md) · Findings 07, 08 · No prerequisite card

People can set a 24-hour feed check believing they have scheduled a briefing.

- **Work in** `tldw_chatbook/UI/Watchlists_Modules/sources_pane.py`, `tldw_chatbook/css/features/_watchlists.tcss`
- **Verify with** `Tests/UI/test_watchlists_source_frequency_control.py`, `Tests/UI/test_watchlists_source_create_form.py`

- [x] Reproduce — Submit an invalid address, correct it and choose Every 24h with a baseline schedule already saved.
- [x] Run `.venv/bin/python -m pytest -q Tests/UI/test_watchlists_source_frequency_control.py Tests/UI/test_watchlists_source_create_form.py` and check the failing assertion against the intended behavior.

```python
assert source['check_frequency'] == 86400 and schedule_after == schedule_before
```

- [x] Keep the existing URL validator. Bind persistent labels to controls, show correction beside the field and isolate the submitted check_frequency from all briefing settings.
- [x] Rerun the targeted command. Name, URL, Type, destination and Check this feed every stay labeled after typing. Feed and web page examples distinguish accepted addresses.
- [x] Check the remaining boundaries. Invalid URLs retain all inputs, show a persistent inline error and focus the affected field. Correcting the value clears its error. Changing the check interval updates only the source. A 24-hour check never enables a briefing or changes an existing fixed or rolling schedule.
- [x] Review the scoped diff, run the applicable checks below and record the result on TASK-47560.7.

### 8. Make source membership selection discoverable by keyboard and pointer

[TASK-47560.8](../../../backlog/tasks/task-47560.8%20-%20Make-source-membership-selection-discoverable-by-keyboard-and-pointer.md) · Findings 09 · No prerequisite card

Row focus, inspection and selection currently look interchangeable.

- **Work in** `tldw_chatbook/UI/Watchlists_Modules/sources_pane.py`, `tldw_chatbook/UI/Screens/watchlists_collections_screen.py`
- **Verify with** `Tests/UI/test_watchlists_source_row_click_selects.py`, `Tests/UI/test_watchlists_sources_phantom_highlight.py`, `Tests/Watchlists/test_watchlists_bulk_source_authoring.py`

- [x] Reproduce — Compare an actual hit on the checkbox with Space, then filter, sort and clear.
- [x] Run `.venv/bin/python -m pytest -q Tests/UI/test_watchlists_source_row_click_selects.py Tests/UI/test_watchlists_sources_phantom_highlight.py Tests/Watchlists/test_watchlists_bulk_source_authoring.py` and check the failing assertion against the intended behavior.

```python
assert clicked_ids == keyboard_ids == {source_id}
```

- [x] Give the checkbox a distinct hit area routed to apply_selection_command. Derive the footer, F1 and contextual help from the focused actions without changing the reader keymap.
- [x] Rerun the targeted command. Clicking the checkbox or pressing Space toggles the same source exactly once. A row click focuses and Enter inspects without toggling membership.
- [x] Check the remaining boundaries. Visible hints and F1 describe selection when the table owns focus. Read retains Space for next unread. Filter changes never retarget a destructive action. Range, visible-only selection and clear preserve canonical IDs through filtering and sorting, with focus visible throughout.
- [x] Review the scoped diff, run the applicable checks below and record the result on TASK-47560.8.

### 9. Expose bulk feed options and reconcile partial import counts

[TASK-47560.9](../../../backlog/tasks/task-47560.9%20-%20Expose-bulk-feed-options-and-reconcile-partial-import-counts.md) · Findings 10, 11 · No prerequisite card

Hidden batch controls and conflicting totals make it hard to know which feeds will be included.

- **Work in** `tldw_chatbook/UI/Watchlists_Modules/bulk_sources_modal.py`, `tldw_chatbook/UI/Watchlists_Modules/sources_pane.py`, `tldw_chatbook/UI/Screens/watchlists_collections_screen.py`, `tldw_chatbook/css/features/_watchlists.tcss`
- **Verify with** `Tests/Watchlists/test_watchlists_bulk_source_authoring.py`

- [x] Reproduce — Import one good URL and one invalid line beside an existing source, continue and revisit the section.
- [x] Run `.venv/bin/python -m pytest -q Tests/Watchlists/test_watchlists_bulk_source_authoring.py` and check the failing assertion against the intended behavior.

```python
assert (total, selected, hidden) == (2, 1, 0)
```

- [x] Constrain label and control widths, stack on overflow and scroll actions into view. Publish the returned IDs against the refreshed All sources snapshot before deriving counts or moving focus.
- [x] Rerun the targeted command. Type value, Tags and Next including Create Watchlist next are visible and operable in the production modal at both primary widths and accessible in a scrolling narrow layout.
- [x] Check the remaining boundaries. For a mix of created, existing and invalid rows, original order, draft and partial-result choices survive. Cancel after creation explains what was already saved. After Continue, header, rows, checked IDs and hidden count agree immediately and after revisiting. With one existing and one new visible row the counts are 2 total, 1 selected, 0 hidden.
- [x] Review the scoped diff, run the applicable checks below and record the result on TASK-47560.9.

### 10. Guide first-time users from the empty reader to a verified text briefing

[TASK-47560.10](../../../backlog/tasks/task-47560.10%20-%20Guide-first-time-users-from-the-empty-reader-to-a-verified-text-briefing.md) · Findings 01, 04, 06, 12, 13, 14 · Requires [TASK-47560.1](../../../backlog/tasks/task-47560.1%20-%20Confirm-the-scope-and-cost-of-example-feeds-before-exposing-the-banner.md), [TASK-47560.2](../../../backlog/tasks/task-47560.2%20-%20Separate-missing-briefing-inputs-from-quiet-feeds-and-valid-previews.md), [TASK-47560.3](../../../backlog/tasks/task-47560.3%20-%20Show-the-actual-briefing-model-and-recover-from-missing-provider-setup.md), [TASK-47560.4](../../../backlog/tasks/task-47560.4%20-%20Separate-briefing-recovery-from-history-reload-and-preserve-the-last-good-result.md), [TASK-47560.6](../../../backlog/tasks/task-47560.6%20-%20Open-the-source-form-in-one-action-and-retain-a-named-Watchlist-destination.md), [TASK-47560.7](../../../backlog/tasks/task-47560.7%20-%20Label-feed-fields-and-separate-source-polling-from-briefing-frequency.md), [TASK-47560.8](../../../backlog/tasks/task-47560.8%20-%20Make-source-membership-selection-discoverable-by-keyboard-and-pointer.md), [TASK-47560.9](../../../backlog/tasks/task-47560.9%20-%20Expose-bulk-feed-options-and-reconcile-partial-import-counts.md)

Users need one continuous path from their own feeds to a readable example while experienced readers keep direct access.

- **Work in** · create `tldw_chatbook/UI/Watchlists_Modules/briefing_setup.py`, `tldw_chatbook/UI/Screens/watchlists_collections_screen.py`, `tldw_chatbook/UI/Watchlists_Modules/watchlists_tab_strip.py`, `tldw_chatbook/UI/Watchlists_Modules/overview_pane.py`, `tldw_chatbook/css/features/_watchlists.tcss`
- **Verify with** · create `Tests/Watchlists/test_first_briefing_setup.py`, `Tests/Watchlists/test_watchlists_cold_open_layout.py`

- [x] Reproduce — Start with Ctrl+5, cancel once, then complete one keyboard path with a scripted response and inspect durable rows.
- [x] Run `.venv/bin/python -m pytest -q Tests/Watchlists/test_first_briefing_setup.py Tests/Watchlists/test_watchlists_cold_open_layout.py` and check the failing assertion against the intended behavior.

```python
assert (len(briefings), len(schedules), calls) == (1, 0, 1)
```

- [x] Use a screen-local setup state bound to list identity and backend. Disable new recurrence in this guided path until .15 supplies a confirmation action. Compose existing actions and results in the empty Reader. For one-off use, end on the saved result with an Open latest action.
- [x] Rerun the targeted command. Set up a daily briefing starts on Read with no prior feeds. Pick or name a Watchlist, add or reuse feeds, check now, review actual inputs and provider, then explicitly generate one real example or acknowledge a verified quiet feed.
- [x] Check the remaining boundaries. Briefings is discoverable through section 6 and the Artifacts alias. Overview and Help describe the same path with plain titles, valid next actions and clear distinction between checking and writing. Back, Escape and Settings preserve committed work and name unsaved changes. No automatic paid preview or recurrence occurs. Populated Read and expert paths remain available.
- [x] Review the scoped diff, run the applicable checks below and record the result on TASK-47560.10.

## Phase 3 — Recurrence and return

### Phase 3 implementation record

- **Recurrence.** [ADR-407](../../../backlog/decisions/407-watchlist-briefing-clocks-and-activation.md) governs both clocks. Subscriptions v4 preserves existing intervals and Off. A fixed schedule pins its zone, catches up only on the current local date and uses the first occurrence during a fold. The existing queue serializes the revision and due date. The service records a winning generation and consumes its date in one transaction. Keep a restorable v3 backup before upgrading.
- **Review.** The schedule editor rechecks membership, preview timing and readiness inside the write lock. Fixed jobs defer manual overlap, reproject after a date change and remain available after the app-wide switch is re-enabled. Missing presets, changed consent for shared feeds and stale return links have dedicated tests. Console approval uses the same clock. Editing the preview makes no provider request.
- **Verification.** The 101 scheduling checks covered clocks, projection, duplicate dispatch, date changes, shutdown and configuration. All 56 loop tests passed after isolating emergency-stop paths and separating fixture startup and reload waits from the one-second shutdown limit. All 61 storage, migration and recovery tests passed, along with both distribution checks for packaged SQL. The Console and tool run passed 525 cases in the sandbox. Its remaining case passed when allowed to bind a temporary feed server to 127.0.0.1 with scripted model output. No paid request or live profile upgrade was used for proof.
- **Interaction.** The 120-test integration run included the guide and schedule dialog, summary, full-app return, shared feed monitoring, receipts, migration and token governance. At 100×30, 160×42 and 235×52 the editor exposed both modes. Ctrl+7 returned to written text after a newer quiet attempt. The demo and notification run passed 36 tests. Three additional regressions passed. A failed write during resize retained the draft and both clock modes stayed off after reopening with shared memberships intact. Runs overlap. The large existing pane, workbench and inspector modules were sampled for affected behaviors, including 28 pane cases and five resume cases. The complete commands for .15–.17 remain unchecked.
- **Qualification.** The ten affected size checks passed with a lower Watchlists screen ceiling. Ruff lint and formatting passed for 13 new Python files. Across 36 tracked files Ruff diagnostics fell from 204 to 194 against HEAD with no new diagnostics per file and 11 files still needing whole-file formatting. App imports passed at 687. The UI-ready census recorded 1,042 modules against 1,040, with Console access and provider setup modules in the added set. The existing bare-reminder wording check in Schedules also failed. The seven cards remain In Progress pending repository checks. Changes are uncommitted in the shared checkout.

### 11. Define fixed local and elapsed briefing occurrence calculations

[TASK-47560.11](../../../backlog/tasks/task-47560.11%20-%20Define-fixed-local-and-elapsed-briefing-occurrence-calculations.md) · Findings 20 · No prerequisite card

A desired local time and a duration measure different promises. Both need deterministic previews and dispatch behavior.

- **Work in** · create `tldw_chatbook/Scheduling/services/briefing_clock.py`, `tldw_chatbook/Scheduling/services/briefing_projection.py`
- **Verify with** · create `Tests/Scheduling/test_briefing_clock.py`, `Tests/Scheduling/test_briefing_projection.py`

- [x] Reproduce — Freeze Los Angeles time across both 2027 transitions and test an invalid zone, a half-hour zone, an entirely skipped date and a manual run.
- [x] Run `.venv/bin/python -m pytest -q Tests/Scheduling/test_briefing_clock.py Tests/Scheduling/test_briefing_projection.py` and check the failing assertion against the intended behavior.

```python
assert daily_slot(date(2027, 3, 14), '02:30', 'America/Los_Angeles') == datetime(2027, 3, 14, 10, tzinfo=UTC)
```

- [x] Introduce the pure daily_slot and next_daily_slot functions from the design. Compare UTC instants, round-trip both folds and validate the date. Keep next_briefing_eligibility for elapsed schedules. No change to reminder behavior.
- [x] Rerun the targeted command. Daily HH:MM uses a validated IANA zone pinned to the schedule. The next slot after activation is strictly future. Travel preserves the chosen zone. Invalid times and unknown zones never become UTC silently.
- [x] Check the remaining boundaries. An ambiguous time uses its first occurrence once. A nonexistent minute moves to the first valid minute that date. A skipped date has no slot. Same-date overdue work is eligible once, previous dates are skipped. Legacy 12-hour, 24-hour, seven-day and custom intervals retain exact elapsed seconds, immediate first eligibility and latest-attempt anchoring including manual and failed runs. Fixed slots are independent of manual generation.
- [x] Review the scoped diff, run the applicable checks below and record the result on TASK-47560.11.

### 12. Persist one briefing schedule per Watchlist and migrate existing clocks

[TASK-47560.12](../../../backlog/tasks/task-47560.12%20-%20Persist-one-briefing-schedule-per-Watchlist-and-migrate-existing-clocks.md) · Findings 20 · Requires [TASK-47560.11](../../../backlog/tasks/task-47560.11%20-%20Define-fixed-local-and-elapsed-briefing-occurrence-calculations.md)

A saved schedule must survive upgrades, restart and recovery without changing any existing interval or enabling a disabled Watchlist.

- **Work in** `tldw_chatbook/DB/Subscriptions_DB.py`, create `tldw_chatbook/DB/migrations/subscriptions_v3_to_v4_briefing_clock.sql`, `tldw_chatbook/DB/recovery_operations.py`
- **Verify with** `Tests/Subscriptions/test_briefing_cadence_db.py`, create `Tests/DB/test_subscriptions_briefing_clock_migration.py`, `Tests/DB/test_migration_file_sources.py`, `Tests/Backup_Recovery/test_scheduler_maintenance.py`, `Tests/DB/test_subscriptions_db_briefing_provenance_migration.py`, `Tests/Subscriptions/test_source_authority_boundary.py`

- [x] Reproduce — Open v3 fixtures with NULL, 86400 and a custom duration. Reopen twice, inject a failed migration and restore a fixed schedule.
- [x] Run `.venv/bin/python -m pytest -q Tests/Subscriptions/test_briefing_cadence_db.py Tests/DB/test_subscriptions_briefing_clock_migration.py Tests/DB/test_migration_file_sources.py Tests/Backup_Recovery/test_scheduler_maintenance.py Tests/DB/test_subscriptions_db_briefing_provenance_migration.py Tests/Subscriptions/test_source_authority_boundary.py` and check the failing assertion against the intended behavior.

```python
assert [row['briefing_cadence_seconds'] for row in rows] == [None, 86400, 9000]
```

- [x] Extend the existing watchlists record and its read projections. Execute the file-backed migration inside the existing version transaction. Update fresh creation, packaging and the recovery catalog together. Keep fixed writes internal until readers and the handler are ready.
- [x] Rerun the targeted command. The next versioned Subscriptions migration preserves Off, arbitrary valid intervals, selections, presets, source polling, existing rows and prior eligibility. Fresh and upgraded schemas agree.
- [x] Check the remaining boundaries. Fixed local time, zone, activation instant, schedule revision and consumed local date round-trip atomically. Mixed mode writes and stale revisions fail without partial changes. Off clears timing only. Real SQLite migration failure rolls back. Packaging includes the executed SQL, recovery accepts supported historical and current versions, and backup/restore retains fixed slots and history.
- [x] Review the scoped diff, run the applicable checks below and record the result on TASK-47560.12.

### 13. Claim each scheduled local date once through the existing briefing handler

[TASK-47560.13](../../../backlog/tasks/task-47560.13%20-%20Claim-each-scheduled-local-date-once-through-the-existing-briefing-handler.md) · Findings 15, 20, 24 · Requires [TASK-47560.2](../../../backlog/tasks/task-47560.2%20-%20Separate-missing-briefing-inputs-from-quiet-feeds-and-valid-previews.md), [TASK-47560.5](../../../backlog/tasks/task-47560.5%20-%20Align-scheduled-and-demo-outcomes-with-the-last-written-briefing.md), [TASK-47560.11](../../../backlog/tasks/task-47560.11%20-%20Define-fixed-local-and-elapsed-briefing-occurrence-calculations.md), [TASK-47560.12](../../../backlog/tasks/task-47560.12%20-%20Persist-one-briefing-schedule-per-Watchlist-and-migrate-existing-clocks.md)

Reloads, restarts and concurrent generation must not duplicate a paid daily briefing or silently shift its fixed time.

- **Work in** `tldw_chatbook/Scheduling/services/briefing_projection.py`, `tldw_chatbook/Scheduling/scheduler/handlers/briefing_handler.py`, `tldw_chatbook/Scheduling/scheduler/queue.py`, `tldw_chatbook/Subscriptions/briefing_service.py`, `tldw_chatbook/DB/Subscriptions_DB.py`, `tldw_chatbook/Scheduling/models.py`, `tldw_chatbook/Scheduling/scheduler/loop.py`
- **Verify with** `Tests/Scheduling/test_briefing_handler.py`, `Tests/Scheduling/test_briefing_handler_shutdown.py`, `Tests/Scheduling/test_scheduler_loop.py`, create `Tests/Scheduling/test_briefing_occurrence_claim.py`

- [x] Reproduce — Race two SQLite connections on the same due date, change to Off after projection, restart between claim and completion and interleave a manual generation.
- [x] Run `.venv/bin/python -m pytest -q Tests/Scheduling/test_briefing_handler.py Tests/Scheduling/test_briefing_handler_shutdown.py Tests/Scheduling/test_scheduler_loop.py Tests/Scheduling/test_briefing_occurrence_claim.py` and check the failing assertion against the intended behavior.

```python
assert (won_claims, scheduled_model_calls, completion_notices) == (1, 1, 1)  # two eligible dispatches
```

- [x] Carry expected revision and due evidence through queue serialization. In accept_briefing use one immediate transaction to guard and insert before consuming the date. Only the winner executes, keeps and dispatches. Reload after terminal state and defer an unclaimed overlap.
- [x] Rerun the targeted command. Both clocks project the existing briefing job ID. The handler validates current gate, identity, revision and eligibility on dispatch. Off, deleted and stale jobs never start new work.
- [x] Check the remaining boundaries. A fixed occurrence is consumed atomically with the winning durable generating row. Concurrent workers, manual overlap, duplicate ticks, both folds, restart and interruption cannot charge twice for that occurrence. Today’s missed slot runs at most once on resume, with no prior-day replay. Empty and failed attempts wait for the next scheduled date. Manual runs never shift fixed time. Rolling, existing notifications, keep and shutdown semantics remain intact.
- [x] Review the scoped diff, run the applicable checks below and record the result on TASK-47560.13.

### 14. Round-trip both briefing clocks through commands and status receipts

[TASK-47560.14](../../../backlog/tasks/task-47560.14%20-%20Round-trip-both-briefing-clocks-through-commands-and-status-receipts.md) · Findings 16, 20, 21 · Requires [TASK-47560.3](../../../backlog/tasks/task-47560.3%20-%20Show-the-actual-briefing-model-and-recover-from-missing-provider-setup.md), [TASK-47560.13](../../../backlog/tasks/task-47560.13%20-%20Claim-each-scheduled-local-date-once-through-the-existing-briefing-handler.md)

Scheduling and reading the same Watchlist through different surfaces must return the same choice, eligibility and readiness.

- **Work in** `tldw_chatbook/Tools/watchlists_command_service.py`, `tldw_chatbook/Tools/watchlists_tool_service.py`, `tldw_chatbook/Agents/local_tool_provider.py`, `tldw_chatbook/app_service_wiring.py`, `tldw_chatbook/DB/Subscriptions_DB.py`, `tldw_chatbook/UI/Screens/watchlists_collections_screen.py`
- **Verify with** `Tests/Tools/test_watchlists_command_service.py`, `Tests/Tools/test_watchlists_tool_service.py`, `Tests/Agents/test_local_tool_provider.py`, `Tests/QA/test_console_watchlists_workflow_uat.py`

- [x] Reproduce — Round-trip legacy inputs and a Kathmandu fixed schedule with a stopped loop, a disabled gate and a reload timeout. Compare the receipt with a fresh projection.
- [x] Run `.venv/bin/python -m pytest -q Tests/Tools/test_watchlists_command_service.py Tests/Tools/test_watchlists_tool_service.py Tests/Agents/test_local_tool_provider.py Tests/QA/test_console_watchlists_workflow_uat.py` and check the failing assertion against the intended behavior.

```python
assert receipt['schedule_kind'] == 'daily_local' and receipt['cadence_seconds'] is None
```

- [x] Extend _SCHEDULE_KEYS and descriptor validation together. Resolve stored kind through the shared projection and remove the parallel elapsed calculation in _schedule_state. Keep the approved Console action explicit and ensure existing readers can display a fixed schedule before enabling the writer.
- [x] Rerun the targeted command. The existing schedule command accepts validated daily_local with HH:MM and timezone, all legacy intervals and Off. Mixed or malformed inputs fail before mutation. Omitted preset and mode remain unchanged.
- [x] Check the remaining boundaries. Save, reload and metadata show the same clock kind, time, zone, next eligible UTC instant, human display, last attempt, last written, effective readiness and safe recovery under active, gated, stopped and unacknowledged states. Console approval and local-only mutation boundaries remain intact. External MCP gains no mutation, provider details or new content. Fixed lists are never classified as off solely because interval seconds are null.
- [x] Review the scoped diff, run the applicable checks below and record the result on TASK-47560.14.

### 15. Preview and confirm daily local or rolling briefing schedules

[TASK-47560.15](../../../backlog/tasks/task-47560.15%20-%20Preview-and-confirm-daily-local-or-rolling-briefing-schedules.md) · Findings 08, 16, 20, 21 · Requires [TASK-47560.10](../../../backlog/tasks/task-47560.10%20-%20Guide-first-time-users-from-the-empty-reader-to-a-verified-text-briefing.md), [TASK-47560.14](../../../backlog/tasks/task-47560.14%20-%20Round-trip-both-briefing-clocks-through-commands-and-status-receipts.md)

Users need to know what will run, when and with which provider before they commit.

- **Work in** · create `tldw_chatbook/UI/Watchlists_Modules/briefing_schedule_dialog.py`, `tldw_chatbook/UI/Watchlists_Modules/artifacts_pane.py`, `tldw_chatbook/UI/Watchlists_Modules/briefing_setup.py`, `tldw_chatbook/UI/Screens/watchlists_collections_screen.py`, `tldw_chatbook/css/features/_watchlists.tcss`
- **Verify with** · create `Tests/Watchlists/test_briefing_schedule_dialog.py`, `Tests/Watchlists/test_watchlists_artifacts_pane.py`

- [x] Reproduce — Switch modes twice then cancel. Reopen, confirm a single choice, and inject a failed write while resizing.
- [x] Run `.venv/bin/python -m pytest -q Tests/Watchlists/test_briefing_schedule_dialog.py Tests/Watchlists/test_watchlists_artifacts_pane.py` and check the failing assertion against the intended behavior.

```python
assert schedule_writes == []  # after changing draft and Escape
```

- [x] Replace autosaving Select.Changed with a draft and explicit submit. Render both candidate previews using the same clock and recheck scope, revision and readiness before committing. Reopen the affected schedule by identity.
- [x] Rerun the focused cases recorded above. Setup and Briefings share an editor offering Off, daily local time with explicit zone, and elapsed intervals with readable units. Existing custom values survive opening and cancellation.
- [x] Check the remaining boundaries. Before Start or Save, users see scope, last check, separate feed interval, expected provider/model and costs, text destination, first and next attempts, closed-app behavior and readiness. Selection, Back and Escape never write. One confirmation makes one write. At 100×30, 160×42 and 235×52 all choices and units are visible or scroll into focus. A stale preview or invalid input preserves the draft. Save reports stored versus active and previews agree with reloaded projections.
- [x] Review the scoped diff, run the applicable checks below and record the result on TASK-47560.15.

### 16. Locate a scheduled briefing from Schedules and reopen its latest result

[TASK-47560.16](../../../backlog/tasks/task-47560.16%20-%20Locate-a-scheduled-briefing-from-Schedules-and-reopen-its-latest-result.md) · Findings 22, 23 · Requires [TASK-47560.14](../../../backlog/tasks/task-47560.14%20-%20Round-trip-both-briefing-clocks-through-commands-and-status-receipts.md), [TASK-47560.15](../../../backlog/tasks/task-47560.15%20-%20Preview-and-confirm-daily-local-or-rolling-briefing-schedules.md)

An empty reminder queue and a reset Watchlists selection make a saved briefing appear to have vanished.

- **Work in** `tldw_chatbook/UI/Screens/scheduling/schedules_workbench.py`, `tldw_chatbook/UI/Screens/watchlists_collections_screen.py`, `tldw_chatbook/UI/Watchlists_Modules/watchlist_tree.py`, `tldw_chatbook/UI/Screens/settings_screen.py`, `tldw_chatbook/UI/Library_Modules/library_artifacts_controller.py`
- **Verify with** `Tests/UI/test_schedules_workbench.py`, `Tests/UI/test_watchlists_revisit_gate.py`, create `Tests/UI/test_scheduled_briefing_return.py`

- [x] Reproduce — Save Morning, press Ctrl+7, return through the summary, then delete the target during the next navigation.
- [x] Run `.venv/bin/python -m pytest -q Tests/UI/test_schedules_workbench.py Tests/UI/test_watchlists_revisit_gate.py Tests/UI/test_scheduled_briefing_return.py` and check the failing assertion against the intended behavior.

```python
assert (selected_watchlist_id, latest_briefing_id) == (morning_id, completed_id)
```

- [x] Add a separate bounded summary to the queue using the existing subscriptions projection. Pass a validated local navigation context and commit it only with a matching loaded scope. Scope the empty copy to queue-owned tasks.
- [x] Rerun the focused cases recorded above. Schedules reports Watchlist briefing counts and a working management link even when the reminder queue is empty. Multiple lists require an explicit selection. Disabled or stopped scheduling is labeled.
- [x] Check the remaining boundaries. The named rail entry and completion receipt offer Open latest. A round trip through Schedules or Settings restores the intended Watchlist and section, with current local history and a link to Library Reports. Deleted, missing, stale and server-scoped targets offer safe recovery. No extra reminder, second scheduler or automatic generation is created and numeric navigation remains compatible.
- [x] Review the scoped diff, run the applicable checks below and record the result on TASK-47560.16.

### 17. Stop recurring briefings independently of feed monitoring and history

[TASK-47560.17](../../../backlog/tasks/task-47560.17%20-%20Stop-recurring-briefings-independently-of-feed-monitoring-and-history.md) · Findings 25 · Requires [TASK-34000.64](../../../backlog/tasks/task-34000.64%20-%20Reports-demo-reuse-run-toasts-name-the-reused-watchlist-and-Watchlists-stays-reachable-with-Items-collapsed.md), [TASK-47560.15](../../../backlog/tasks/task-47560.15%20-%20Preview-and-confirm-daily-local-or-rolling-briefing-schedules.md)

Removing a Watchlist to stop its briefing can discard useful work and still leave shared sources polling.

- **Work in** `tldw_chatbook/UI/Watchlists_Modules/artifacts_pane.py`, `tldw_chatbook/UI/Watchlists_Modules/inspector_pane.py`, `tldw_chatbook/UI/Screens/watchlists_collections_screen.py`, `tldw_chatbook/Subscriptions/daily_report_demo.py`, `tldw_chatbook/Subscriptions/local_watchlists_service.py`, `tldw_chatbook/Subscriptions/watchlist_bundle_service.py`
- **Verify with** `Tests/Watchlists/test_watchlists_artifacts_pane.py`, `Tests/Subscriptions/test_daily_report_demo.py`, `Tests/UI/test_watchlists_inspector.py`

- [x] Reproduce — Share one source between two lists. Turn one schedule off while globally disabled and compare both memberships after reopening.
- [x] Run `.venv/bin/python -m pytest -q Tests/Watchlists/test_watchlists_artifacts_pane.py Tests/Subscriptions/test_daily_report_demo.py Tests/UI/test_watchlists_inspector.py` and check the failing assertion against the intended behavior.

```python
assert not schedules_for_first and feed_active and kept_history == original_history
```

- [x] Send Off through the same schedule command. Route separate source deactivation to LocalWatchlistsService.update_source(source_id, {"active": False}) only after the shared-membership impact review. Use list_sources and list_watchlists_for_source for impact. Never combine this action with delete.
- [x] Rerun the focused cases recorded above. Turn off briefing works for either clock, including while the global gate is disabled. It preserves membership, presets, history and source checks and explains any work already in flight.
- [x] Check the remaining boundaries. Both demo and normal completion messaging name the correct list, lead to a real result and explain where to stop recurrence without deletion. Pause feed checks is a separate deliberate action that names affected Watchlists for shared feeds. Cancelling it preserves every source and turning off does not silently re-enable after restart.
- [x] Review the scoped diff, run the applicable checks below and record the result on TASK-47560.17.

## Phase 4 — Reading and qualification

### Phase 4 implementation record

- **Reading and return** — The reader puts local coverage, provider, body and citations above audio. Briefing details preserves the UTC coverage start and attempt time, the upper item ID and the cited IDs. Five rendered reader tests passed, including citation return at 100×30, 160×42 and 235×52. Twenty timestamp checks, six script-selection checks, eleven affected pane checks and thirteen CSS checks passed. The final generated CSS also passed the bundle sync check.
- **Guidance** — The [quickstart](../../User_Guide/watchlists-quickstart.md) starts with direct local setup. It covers first text, quiet checks, both clocks, return and Off. Console remains optional. Six help and Settings checks and all six Console workflow cases passed. The Console round trip used a temporary loopback server. The large existing pane and screen modules were sampled, so the full commands for .18 and .19 remain unchecked.
- **Qualification** — The [walkthrough](../../UAT/2026-12-16-watchlists-first-briefing.md) maps all 26 findings to assertions, includes ten rendered captures and records the tested source versions. Two isolated real app journeys used scripted feeds and model responses. Both preserved the confirmed next attempt across restart and produced one manual and one scheduled text. A repeat tick and Off produced no extra calls. The 88 focused cases passed across the initial run and reruns, including two cases added after a cold local read timed out. **Retry loading** restores setup without writing, and policy denial retains its own recovery. A preloaded first source now reaches the inspector when explicitly activated, even when the selected row was unchanged. No participant study was performed.
- **Open checks** — Across 21 Python files Ruff reports 193 diagnostics in seven shared files, down from 196 at HEAD with no increase by rule per file. Four files still need formatting. The Watchlists screen passes the size check. The shared Settings screen measured 35,144 lines against 34,993 during verification. The Watchlists copy changes there reduce the line count. The Phase 3 startup census and bare-reminder check remain open. The three cards remain In Progress and the shared checkout is uncommitted. The work follows [ADR-407](../../../backlog/decisions/407-watchlist-briefing-clocks-and-activation.md) and ADR-042 without a new decision.

### 18. Prioritize readable briefing text and offer audio only when usable

[TASK-47560.18](../../../backlog/tasks/task-47560.18%20-%20Prioritize-readable-briefing-text-and-offer-audio-only-when-usable.md) · Findings 18, 19 · Requires [TASK-47560.4](../../../backlog/tasks/task-47560.4%20-%20Separate-briefing-recovery-from-history-reload-and-preserve-the-last-good-result.md), [TASK-47560.5](../../../backlog/tasks/task-47560.5%20-%20Align-scheduled-and-demo-outcomes-with-the-last-written-briefing.md)

Raw timing data and script controls crowd out the first text result and imply that audio is already scheduled.

- **Work in** `tldw_chatbook/UI/Watchlists_Modules/artifacts_pane.py`, `tldw_chatbook/UI/Watchlists_Modules/humane_time.py`, `tldw_chatbook/css/features/_watchlists.tcss`
- **Verify with** `Tests/Watchlists/test_watchlists_artifacts_pane.py`, `Tests/Watchlists/test_watchlists_artifacts_script_selection_in_place.py`, `Tests/Watchlists/test_humane_time.py`

- [x] Reproduce — Render each terminal status and a long body with present and missing citations, then navigate with keyboard only.
- [x] Run `.venv/bin/python -m pytest -q Tests/Watchlists/test_watchlists_artifacts_pane.py Tests/Watchlists/test_watchlists_artifacts_script_selection_in_place.py Tests/Watchlists/test_humane_time.py` and check the failing assertion against the intended behavior.

```python
assert not cast_prompt_visible and not cast_enabled  # empty or failed
```

- [x] Render local range labels with humane_timestamp and disclose technical detail separately. Gate script controls on complete status and preserve citation focus across reflows.
- [x] Verify the affected cases. The reader prioritizes the body and citations with a readable local window and provider label. Exact UTC boundaries and item IDs remain inspectable in details.
- [x] Check the remaining boundaries. Empty, failed and pending attempts never suggest casting. A completed text exposes optional script creation, preset, voice and cost requirements. UI distinguishes scheduled text from optional audio. Keyboard reading, citation activation and return preserve the selected result at all three terminal sizes. Long titles, unavailable citations and missing audio dependencies remain readable.
- [x] Review the scoped diff, run the applicable checks below and record the result on TASK-47560.18.

### 19. Document the direct Watchlists journey and both schedule modes

[TASK-47560.19](../../../backlog/tasks/task-47560.19%20-%20Document-the-direct-Watchlists-journey-and-both-schedule-modes.md) · Findings 04, 08, 20, 22, 23, 25, 26 · Requires [TASK-47560.16](../../../backlog/tasks/task-47560.16%20-%20Locate-a-scheduled-briefing-from-Schedules-and-reopen-its-latest-result.md), [TASK-47560.17](../../../backlog/tasks/task-47560.17%20-%20Stop-recurring-briefings-independently-of-feed-monitoring-and-history.md), [TASK-47560.18](../../../backlog/tasks/task-47560.18%20-%20Prioritize-readable-briefing-text-and-offer-audio-only-when-usable.md)

The direct route needs an accurate guide without Console tool prerequisites or confusion between polling and briefing times.

- **Work in** `Docs/User_Guide/watchlists-quickstart.md`, `Docs/User_Guide/watchlists.md`, `Docs/User_Guide/schedules.md`, `Docs/User_Guide/index.md`, `Docs/Architecture/subscriptions-watchlists.md`, `Docs/Architecture/scheduling-workflows.md`, `Docs/Architecture/artifacts.md`, `tldw_chatbook/UI/Screens/watchlists_collections_screen.py`
- **Verify with** `Tests/QA/test_console_watchlists_workflow_uat.py`, `Tests/Watchlists/test_watchlists_collections_screen.py`

- [x] Reproduce — Trace both written paths and compare navigation labels, named scope and clock wording to rendered text.
- [x] Run `.venv/bin/python -m pytest -q Tests/QA/test_console_watchlists_workflow_uat.py Tests/Watchlists/test_watchlists_collections_screen.py` and check the failing assertion against the intended behavior.

```python
assert 'Next check' in guide and 'Every 24 hours' in guide and 'Briefings' in guide
```

- [x] Write the direct path with actual labels. Update the Console alternative, Settings and queue guidance. Capture one local time and one elapsed receipt using the repository guide driver in disposable profiles.
- [x] Verify the affected cases. Watchlists quickstart starts with direct setup, first result, both clocks, timezone, missed time, local runtime, troubleshooting, return and stop. Console remains an optional separate route with approvals.
- [x] Check the remaining boundaries. Schedules, guide index, contextual help and architecture docs distinguish feed checks and briefing attempts, explain Library Reports and reflect actual labels, gates and schema. Follow the written routes in clean profiles for both modes and capture matching examples without private data. Verify all changed links and references.
- [x] Review the scoped diff, run the applicable checks below and record the result on TASK-47560.19.

### 20. Verify the complete first briefing journey and all 26 review findings

[TASK-47560.20](../../../backlog/tasks/task-47560.20%20-%20Verify-the-complete-first-briefing-journey-and-all-26-review-findings.md) · Findings 01–26 · Requires [TASK-47560.19](../../../backlog/tasks/task-47560.19%20-%20Document-the-direct-Watchlists-journey-and-both-schedule-modes.md)

Confirm real task completion and safe recovery across all changes before closing the review.

- **Work in** · create `Docs/UAT/2026-12-16-watchlists-first-briefing.md`, `Tests/QA/test_watchlists_first_briefing_journey.py`
- **Verify with** · create `Tests/QA/test_watchlists_first_briefing_journey.py`, `Tests/QA/test_console_watchlists_workflow_uat.py`

- [x] Reproduce — Cross-check each evidence row against the focused tests and rendered captures. No real keys, live subscriptions or overnight sleep.
- [x] Run both modules in separate invocations, isolating the loopback test as needed. Equivalent selection is `.venv/bin/python -m pytest -q Tests/QA/test_watchlists_first_briefing_journey.py Tests/QA/test_console_watchlists_workflow_uat.py` and check the failing assertion against the intended behavior.

```python
assert set(evidence_by_finding) == set(range(1, 27))
```

- [x] Use boot_real_app, isolate_profile and rendered frames with scripted feeds and provider. Retain the real subscription and scheduler paths. Use a test clock to cross due times and compare persisted rows after reopening.
- [x] Rerun the targeted command. An isolated TldwCli journey verifies both schedules by keyboard and pointer, first generation, restart, due execution with an injected clock, resuming, finding results and stopping with no duplicate provider requests.
- [x] Check the remaining boundaries. Missing credentials, quiet feeds, no members, invalid and partial imports, disabled scheduling and failed reloads have durable explanations and safe recovery. Captures include focus at 100×30, 160×42 and 235×52. A finding-by-finding record links each of 01–26 to code revision, assertion or capture and outcome. Record unresolved issues, distinguish automation from participant research and never mark unverified findings resolved.
- [x] Reproduce Enter on a preloaded first feed and verify inspector targeting without changing membership.
- [x] Reproduce the cold initial read timeout and verify local retry, unchanged subscriptions and policy denial.
- [x] Review the scoped diff, run the applicable checks below and record the result on TASK-47560.20.

## Qualification and rollback

Use `.venv/bin/ruff check` and `.venv/bin/ruff format --check` on the card's Python files, then `git diff --check` on its scope. For a new store version run the recovery and packaging checks from .12 before exposing writes. No full sweep without explicit approval. Do not claim human confirmation from scripted runs.

| Scenario | Required evidence |
|---|---|
| Fresh, keyboard-only and pointer paths | Actual focused controls, visible labels, rendered first text and citations, confirmed next time and return via Ctrl+7 |
| Empty, malformed, mixed and quiet inputs | Per-row counts, saved memberships, no spurious generation, repeatable correction and intentionally scheduled quiet result |
| Provider unavailable, Settings return, failed reload | Correct target, preserved draft and history, counted model requests, no paid read retry |
| Fixed, rolling, edits, Off and gates | Compare preview, durable record, projection, readback and post-restart next time. Verify every timing example in the design. |
| Concurrency, interruption and stale queue | One winning row per occurrence, no repeat call after crash, manual overlap handled, no new call after Off |
| Discovery and stopping | Empty and populated queues, one and multiple lists, stale target, shared source still active, kept text and prior history intact |

For each finding record the commit, scenario, command, observed result, capture or assertion and remaining limitation. Mark a failed or missing check open. Follow the participant prompt in the design separately if a human study is authorized. An isolated scheduled-job fixture can exercise both modes without waiting overnight.

Before upgrading preserve a restorable v3 copy and test recovery in isolation. Disable scheduled briefings through the existing app gate to halt new dispatch if qualification fails. Keep Off and manual reads available. Revert UI and writer exposure together while retaining a schema-compatible reader. A binary downgrade requires an explicit restore from the pre-upgrade copy with disclosure of post-backup data loss. Never reinterpret daily rows as intervals or silently discard schedules.
