# A first daily briefing from Watchlists

16 December 2026 · Design proposal · [TASK-47560](../../../backlog/tasks/task-47560%20-%20Guide-the-first-Watchlists-briefing-and-support-fixed-local-times-and-rolling-intervals.md) · [Review](../../../.impeccable/critique/2026-12-16T18-45-39Z__screens-watchlists-collections-screen-py-46bbea42.md) · [ADR-407](../../../backlog/decisions/407-watchlist-briefing-clocks-and-activation.md) · [Implementation plan](../plans/2026-12-16-watchlists-daily-briefing.md)

## Outcome and boundaries

A local user with one or more feed addresses can produce a cited text briefing, choose **Daily at a local time** or **Rolling interval**, predict the next attempt and reopen or stop it. The user chose both timing modes. The detailed defaults below are proposals. Success means a readable result or an explicitly understood quiet feed, plus an informed recurrence decision. A stored schedule alone is insufficient.

Use the existing local Watchlists destination and services. Preserve standalone reading, source checks, on-demand generation, OPML, presets, export and Keep. No new shell tab, server scheduler, email sender, background agent, recurring audio or forced tutorial. Server context must identify the local-only requirement and offer an explicit switch without transferring data.

## Four delivery phases

| Phase | What changes for the user | Exit condition |
|---|---|---|
| 1. Trust | Visible, safe example actions, input and provider checks, distinct outcomes and recovery | Cancel costs nothing. A broken setup cannot look ready. |
| 2. First result | A named path from Read to a checked feed, a preview and a real result | A keyboard-only newcomer can produce a first brief without Console or documentation. |
| 3. Recurrence and return | Fixed time or elapsed interval, activation preview, shared schedule status and a direct return | Both modes survive restart. The user can find the result and stop either mode. |
| 4. Reading and qualification | Readable body, optional audio, accurate guides and repeatable walkthroughs | All 26 findings have dated evidence or remain explicitly open. |

## First visit

Keep Read as the entry point. In a genuinely empty local profile replace the competing empty panels with the following content. Loading, failed reads, search with no results and an empty named list have distinct views. Existing users can enter the same flow from Briefings.

```text
Daily briefing
Choose feeds, check what is new, then decide when to write a summary.

[ Set up a daily briefing ]    Add a feed    Import OPML
  Use example feeds…           Dismiss
```

The primary action starts with user-owned feeds. The example route uses the Library consent component. Show actual named feeds and hourly polling or the existing target name, provider and model, recurring 24-hour timing, first run, optional second model call and speech charges, and how to stop. Focus Cancel. Nothing is created, fetched or billed before confirmation. Verify the chosen target again before starting a detached operation. If the target changed, renew consent. Make an accepted job findable even after leaving the screen.

### 1. Choose a Watchlist and feeds

Explain once that a Watchlist groups feeds for a briefing. Pick an existing list or name one. Preserve the selected ID across panes. A source-first user can create a list inline without retyping or adopt unassigned feeds. Saving a list or feed is explicit and durable. Escaping later steps leaves those records in place and explains what was saved.

Keep persistent Name, URL, Type, Watchlist, optional Tags and **Check this feed every** labels. Explain RSS, Atom and web page differences. Preserve source validation, provenance, backend boundaries and existing safe fetching. A page baseline can legitimately produce no changes. Never imply that a 24-hour source check schedules text.

Bulk entry keeps Type, Tags and Next in view. Show per-line outcomes in input order, including duplicates and failures. Returning to draft preserves text and names committed rows. Continue lists the actual selected IDs and their destination. Focus and checked membership remain independent. Click the checkbox or use Space to select, Enter to inspect. Keep the selection count and hidden count beside the action.

### 2. Check and preview

Check now requests network access to the displayed sources through existing checks. Track run IDs through terminal results. A pending receipt is progress. Provide an explicit route to Runs for failed sources. No silent retries of non-retryable errors. Check freshness visibly, independently of unread counts. Display if global polling is paused, all sources are inactive or data may be stale. A briefing uses already collected items. It does not force a simultaneous source refresh.

| Evidence | Message or next action |
|---|---|
| No named scope | Create or choose a Watchlist. Keep recent results reachable. |
| Zero sources | Add a source. Do not run, advance the clock or claim success. |
| No successful check | Check now or inspect failures. Never call an all-failed check quiet. |
| Some checks failed | Name coverage and failed sources. Offer retry or explicit continuation with healthy results. |
| Verified healthy, no new items | No new items. Show check time. Allow **Schedule anyway** with an explicit quiet-day explanation. |
| Queued only, no picks | Queue items or switch to automatic selection. Explain that waiting requires future picks. |
| Eligible items | Show total, featured and overflow counts with up to five titles. Offer **Generate first briefing**. |
| Missing setup | Explain provider/model or credential problem, show **Open Settings** and restore draft and focus on return. |
| Generation failed | Keep any previous text labeled by date. Show the latest failure and specific correction. |
| History read failed after acceptance | Offer **Reload history** by ID. No new provider call. |

Use the actual read-only selector. Automatic includes new arrivals after the last covered item, initially items added within seven days. Featured adds eligible queued picks. Curated includes only queued picks not already covered for this Watchlist. Explain truncation. Revalidate the current list, preset, provider and item set before requesting paid work. A changed snapshot needs a new preview if it changes the reviewed scope.

### 3. Generate once, then decide

Display provider, model, data being sent, potential quota use and readiness before spending. Configured, tested, unavailable and previous success are separate states. Resolve saved defaults or the Watchlist preset, independently of transient Console choices. No secret or raw provider payload appears in diagnostics. The first real generation consumes normal selection history. Explain that a second immediate generation may find no news. An example generated for the user's feeds is real and saved. A read-only preview never calls a model.

Show the newest attempt and last written text separately. Preserve the body and citations while refreshing, distinguish scheduled copy retention from manual Keep, and put exact identifiers and UTC boundaries in details. Offer **Create audio script** only after completed text, with preset, voice and cost information. Routine schedules produce text.

### 4. Schedule deliberately

```text
Morning news                                  Step 3 of 3 · Schedule
2 feeds checked hourly · Last checked today at 07:42

( ) On request only
(●) Daily at a local time    08:00     America/Los_Angeles
( ) Rolling interval         Every 24 hours

Next attempt    Thu 17 Dec at 08:00 PST
While Chatbook is open. Reopen later that day to catch up once.
Text in Watchlists → Morning news → Briefings and Library → Reports
Provider and model    llama.cpp / local-model

[ Start daily briefing ]   Back   Cancel
```

This illustration shows a chosen value. New schedules start Off. Suggest 08:00 and a confirmed device IANA zone after Daily is selected. If the zone cannot be determined, request a zone from a searchable list. Never assume an offset or location. Always display the full interval unit. Include 12 hours, 24 hours, seven days and custom whole seconds in the existing command range. Preserve an existing stored duration even if it falls outside current creation limits.

Show the clock, zone, local calendar date, next eligible time, timed execution conditions, provider and stop location before Start or Save. In interval mode say **First attempt now** when applicable. Show an overdue attempt as due now, keeping the original due timestamp inspectable. Any change to a control edits the draft only. Recompute on confirmation. If an elapsed time boundary, scope, readiness or revision materially changes the preview, ask for review again. Esc discards timing edits, preserving committed sources and history. Off stays accessible even when setup is broken.

## Timing examples and verification contract

| Scenario | Expected result |
|---|---|
| Confirm 08:00 at 07:59 local | Today at 08:00. A confirmation at or after 08:00 starts tomorrow. |
| Closed at 08:00, reopened at 11:00 | Attempt today's missed slot once. Tomorrow is still 08:00. |
| Closed for three days, reopened at 07:00 | Skip all prior days. Today at 08:00 is next. |
| Manual generation at 07:30 | Fixed stays at 08:00. A rolling 24-hour job next qualifies after 07:30 tomorrow in elapsed time. |
| Los Angeles, 14 March 2027, 02:30 missing | 03:00 PDT, 10:00 UTC. Resume 02:30 on the next normal day. |
| Los Angeles, 7 November 2027, 01:30 repeated | 01:30 PDT, 08:30 UTC, once. A first activation between folds waits until tomorrow. |
| 08:00 across spring transition | Daily stays 08:00. A 24-hour interval from 08:00 PST lands at 09:00 PDT. |
| Device moves to another zone | Preserve the named zone. Show the device-local equivalent. No unconfirmed timing change. |
| Zone data unavailable or corrupted | Explain the problem, suppress fixed dispatch and allow repair, Off or intentional switch to interval. |
| Failed or empty scheduled occurrence | Keep the outcome visible. The next fixed slot is the next local date. Rolling uses existing attempt anchors. |
| Switch, cancel or stop | A changed fixed schedule starts strictly after commit. A rolling one uses actual history. Cancel changes nothing. Off invalidates queued work and preserves admitted work and history. |

## Return, recovery and accessibility

Use **Briefings** consistently, retaining section ID `artifacts`, numeric shortcut 6 and the old palette alias. Do not rearrange unrelated destinations. A successful receipt names the Watchlist, next attempt, last written text, and **Open latest**, **Edit schedule** and **Turn off briefing**. Separate storage, gate, scheduler acknowledgement and provider readiness. Never infer successful execution from queue reload. The Schedules screen shows a bounded summary outside its editable queue with a chooser for multiple lists, and the correct empty wording for its own tasks. Settings owns the global gate. Each deep link verifies backend, list identity and result ownership. Use a session-only return target. An explicit navigation context takes priority. A missing target offers the chooser.

Stopping a briefing leaves polling unchanged. Offer **Manage feed checks** separately with the names of all lists affected by deactivation. No deletion is required. If there is a generation in progress, say what will finish.

Follow the [design language](../../../backlog/docs/design-language.md) and [component patterns](../../../backlog/docs/component-patterns.md). Use token-backed field rows, a scrollable dialog, visible focus, concise statuses and text plus color. At 100×30 stack options and scroll focused actions into view. Verify 160×42 and 235×52 including wide glyphs and long time zones. Maintain F1, F6, Ctrl+P, Ctrl+Q and terminal conventions. Show only implemented, focus-appropriate hints. Test focus after cancel, failure and restored navigation. No approval, error or action depends solely on hover, color or a transient notification.

## Validation prompt

Give a new participant two feeds and ask for a news summary every day at 08:00. Ask where the next result will appear, what happens if the app is closed, how to change to every 24 hours and how to stop writing while keeping feeds. Repeat with mixed valid and invalid inputs, no provider, and a quiet source. Record first wrong turn, time to first useful result, help lookups, predictions and accidental actions. Report participant evidence separately from automated checks. No participant study is implied by this proposal.
