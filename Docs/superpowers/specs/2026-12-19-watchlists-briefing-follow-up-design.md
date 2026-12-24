# A reliable first Watchlists briefing

19 December 2026 · Design proposal · [TASK-47950](../../../backlog/tasks/task-47950%20-%20Make-Watchlists-first-briefings-trustworthy-and-usable-at-compact-sizes.md) · [Implementation plan](../plans/2026-12-19-watchlists-briefing-follow-up.md) · [Full review](../../../.impeccable/critique/2026-12-19T22-38-53Z__screens-watchlists-collections-screen-py-46bbea42.md) · [29 captures and keyboard trace](../../../Docs/UAT/2026-12-19-watchlists-review.html)

## Decision and boundaries

Keep Read as the home of Watchlists. Make the next decision depend on the selected list, the last result, the available material and the writing schedule. All four may change independently. A user should be able to answer **What did I save? What will happen next? Where will new stories come from?** without opening diagnostics.

This follow-up to TASK-47560 and merged PR #4251 uses the December 19 review of `dev` at `b2b8d24ce4`. It covers all five priority issues, the eight partial findings, the open scope finding, smaller recommendations and four initially intermittent checks. The 17 addressed findings remain regression obligations. The previous expert rating rose from 17/40 to 24/40. Use observable behavior as the release criterion.

**Approach.** Adapt the existing guide, pane and schedule dialog in place. A copy-only pass would leave invisible focus and invalid destinations. A separate wizard would duplicate the live Read, Sources and Briefings state and their paid-action gates. In-place changes preserve ordinary reading, saved presets and the expert route. They require careful focus handling when panes recompose.

**Governance.** Apply [ADR-042](../../../backlog/decisions/042-watchlists-reader-first-ia.md), [ADR-323](../../../backlog/decisions/323-daily-reports-surface-and-demo-seeding.md) and [ADR-407](../../../backlog/decisions/407-watchlist-briefing-clocks-and-activation.md). Treat the guide as another entry to the existing schedule review. Keep the scheduler, clock rules, storage, provider and consent owners unchanged. No new destination, daemon, delivery channel, recurring audio, schema, persisted wizard state or server data transfer. Any need to change those boundaries requires a separate ADR review before implementation.

## 1 · Make state legible

Read the rows below as display rules. Actual saved state wins over draft state. A notification is supplementary. The main pane must remain understandable after it expires.

| Observed state | Lead message or action | Proof and limits |
|---|---|---|
| Loading, access denied, unavailable or server backend | Show the actual condition and a retry or explicit switch where allowed | Never project zero records from a failed read. Switching to Local copies nothing. |
| Empty local Read | **Set up a daily briefing** · Use my feeds | Offer **Use live example feeds…** second with real recurrence and cost warning. Keep New source and OPML available. Hide search results, legend and paging until meaningful. |
| All sources or no selected list | **Choose a Watchlist to see its briefings** | Show named options with last text and next attempt or Off. With no lists, offer Create. Require deliberate selection, even with one option here. Do not claim empty history. |
| Named list with no feeds or no successful check | **Add feed** or **Check now** | Keep Link existing, identify contacted feeds and let failed checks lead to recovery. No disabled Generate instructions. |
| Checked list with available material | **1 story ready** · Generate once / Choose a schedule | Show sampled titles, selection mode, counts, model and cost. Either decision is independent. Keep prior scope checks and readiness guards. |
| Healthy check with no new material | **Checked City desk · No new stories** | Finish or explicitly schedule a future attempt. No claim of a new text. A previous text remains readable with its date. |
| Work in progress, partial coverage or error | State pending work, incomplete coverage or cause and remedy | Keep prior text labeled. Retry, Reload history and Generate again keep their distinct effects. Do not silently convert a bad check into a quiet one. |
| A successful write just covered all available items | **Saved Morning Brief · 1 story covered** | Read briefing, Schedule if Off, Done. Show “0 remaining” second. Exit confirms the actual saved result. No second write. |
| Active or blocked recurring schedule | **Next attempt** with the saved clock, or a visible blocker | Edit schedule, Turn off and Open latest when a text exists. Never invite another setup for this list. A blocked job is still editable or stoppable. |

Tie any just-written acknowledgement to the completed attempt and initiating list. Clear it on scope change or a later relevant attempt. Neither an old complete row nor an empty input snapshot proves what this action did. Filter late responses by local database, Watchlist, draft and operation identity. Treat typed names as literal text. Restore a still-valid destination after conflicts. Where it is no longer available, show a visible request to choose again and keep the rest of the draft.

## 2 · Make the decision fit the terminal

Use the existing [design language](../../../backlog/docs/design-language.md), [component patterns](../../../backlog/docs/component-patterns.md), ADR-150, ADR-161 and ADR-299. Keep F1, F6 and global bindings intact. Compose token-backed controls. Preserve the permanent center and temporarily collapse optional panes only when space is insufficient. Keep the grip reachable and never write transient layout to preferences.

At 80×24, use a single-column, scrollable form with Name and URL stacked. A focused row must actually paint its label, value or editable viewport and any blocking reason. Keep the chosen list inspectable, the action row visible and the context adjacent to the commitment. Show the action consequence first and put long details in a reachable disclosure. An example fixed review with checks off follows.

```text
Morning Brief                         Daily · 08:00 America/Los_Angeles
Next attempt   Sun 20 Dec · 08:00 America/Los_Angeles
Feed checks    Off · Check manually to collect new stories
Delivery       Local text · Chatbook must be open
Provider       guide-model · Titles, links and excerpts may use quota
No new stories yet. A quiet attempt writes no text.
[Back]  [Schedule anyway]  [Timing details]
```

The confirmation must still explain any immediate charge, actual time basis and applicable warning after scrolling or resizing. Never shorten a zone, frequency unit or Watchlist name ambiguously. Support inspection of long values. In the source form say **Feed checks** beside **Every 1h**. During generation show the actual provider and model together with the send and quota warning. Say **Saved on this device** even if a remote provider wrote it. Missing configuration keeps the specific remedy and Ctrl+5 return instruction beside Open Settings. Restore valid scope and recheck readiness after return.

| Transition | Intended landing | Historical forward Tabs at 80×24 |
|---|---|---:|
| Ctrl+5 into genuinely empty Read | Main setup action | 26 |
| Save new list | Add feed | 20 |
| Save first feed | Check now, or review if already checked | 22 |
| Check finishes | Review and first eligible action, or the recovery control | 5 to Generate |
| First write finishes | Read briefing with Schedule nearby | 2 to Open latest |
| Return from citation | Same cited item, with a short route to the schedule | 47 to Schedule |

These are measured forward-Tab paths. They are not shortest-path estimates. Target zero or one forward Tab for guided handoffs and no more than two explicit navigation actions to schedule from the returned citation. Never move focus on an unrelated refresh, or to a model-spending button under a pending keystroke. Restore the caller on cancel and show receipt or Edit after save. Test Tab, Shift+Tab, Escape, pointer, help, resize, repeated visits and delayed mounts.

## 3 · Let people choose whether to spend now

Use the same checked, named local list and ready provider for the two guided choices. Review is read-only. Keep direct scheduling available in the ordinary pane. A valid quiet check may schedule with an explicit explanation. Preserve rules for failed, partial, paused, curated and unchecked inputs. A schedule-only path with ready material must never require a paid sample.

| Choice | Before confirming | After confirming |
|---|---|---|
| Generate once | Sample titles, queued picks, first seven-day window, omitted count, provider and quota | One cited result or distinct recovery. A previously Off schedule stays Off. |
| Daily at a local time | Name the IANA zone, next two occurrences, fixed travel behavior and app-open requirement | First slot strictly after activation. Same-date catch-up once, older dates skipped. Earlier repeated minute or first valid minute after a gap that day. Manual generation leaves the slot fixed. |
| Rolling interval | Show Every 24 hours or an exact custom duration. With no previous anchor show **First attempt now · May use quota immediately** | Eligibility follows the latest attempt or completion, including manual, failed and quiet runs. Local display time can change across daylight saving. |
| Off | New draft shows saved Off and the two choices. Show Turn off only for an existing schedule | Cancel leaves the saved choice intact. Stopping preserves membership, feeds and results. An admitted run may finish. |

Always revalidate the exact reviewed scope, provider, cost-sensitive inputs and next attempt when saving. If they changed, require a fresh confirmation. Do not create a reminder or infer a polling change. Preserve seconds exactly for legacy and custom values, including 125 seconds. Offer hours and days only with lossless conversion. Make information about missed attempts and time-zone recovery available without hiding immediate consequences.

### Return and ongoing confidence

- Pair the writing projection and feed status on the review, saved receipt and reopened detail. Show last check, coverage, last attempt and last written time without conflating them. A failed check is not a successful refresh. Use unknown when no trustworthy time exists.
- With checks disabled, paused or overdue, show whether a manual check is needed and provide a working route. With mixed feeds, give counts and name affected feeds on inspection. The default is automatic checks enabled. Keep pausing a shared feed a separate, confirmed decision.
- Keep Ctrl+5 on Read. In the rail show the named list, next attempt or blocker and Open latest or View schedule. Ctrl+7 shows saved briefings separately from the queue. Prioritize Manage over creating a task when the queue is empty. A single saved schedule opens directly there. Multiple schedules require a choice.
- Display **New stories plus queued picks** and **Queued picks only** where applicable. Replace a redundant preview invitation with counts while expanded. Keep technical reload details and audio requirements behind disclosure. Preserve text, citations, Keep, export, exact timestamps in details and the existing Library Reports path.
- Hide the example invitation while adding personal feeds and reading personal results. Declining, stale scope and duplicate activation cannot create unintended subscriptions or model calls. Retry should return to a usable action with safe diagnostics.

## 4 · Verify in use

Use fresh local profiles with general onboarding complete. Include missing and configured providers, default polling and deliberately disabled checks, no sources, one and multiple lists, quiet and failed checks and actual restart. Measure cold starts and resize at 80×24, 100×30, 120×36, 160×42 and 235×52. Preserve one deterministic run with controlled feed responses and scheduler time and another with the real automatic polling path enabled. Label every injected step. Never infer overnight reliability from a simulated tick.

A reviewer should be able to say what was saved, what will run and how it will obtain new material from the final screen in five seconds. Verify that each answer is visible and agrees with stored data. A claim about participant comprehension would require an observed usability study. See the [task sequence and evidence requirements](../plans/2026-12-19-watchlists-briefing-follow-up.md).
