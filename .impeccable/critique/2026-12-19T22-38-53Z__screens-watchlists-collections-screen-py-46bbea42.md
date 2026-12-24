---
target: First-time daily briefing setup via Watchlists
total_score: 24
max_score: 40
na_heuristics:
p0_count: 0
p1_count: 4
target_identity: "file:tldw_chatbook/UI/Screens/watchlists_collections_screen.py"
target_fingerprint: "sha256:02d56fec4e139e458f6f68906961d0c13d56939f30ea64050a26256239847ec2"
target_path: tldw_chatbook/UI/Screens/watchlists_collections_screen.py
timestamp: 2026-12-19T22-38-53Z
slug: screens-watchlists-collections-screen-py-46bbea42
---
Method: dual-agent (A: /root/freshdesign · B: /root/freshchecks)

# Can I trust tomorrow’s Watchlists briefing?

**19 December 2026 · dev b2b8d24ce4 · PR #4251 merged · 24/40**

**Yes, if I can tell the difference between a saved briefing, unused stories and an active schedule.** The scheduler demonstrated both clocks, restart, a second cited edition and a reversible stop. The interface confused those three states at the moments a first-time reader most needs confirmation.

**17 addressed · 8 partial · 1 open** against the [original 26 findings](2026-12-16T18-45-39Z__screens-watchlists-collections-screen-py-46bbea42.md). These are expert judgments on the original user problems. They are separate from task status and test counts. A partial means the original barrier was reduced but a related part of that task still failed or lost essential context. The open finding reproduced the original contradictory instructions.

[Browse the 29 terminal captures and keyboard trace](../../Docs/UAT/2026-12-19-watchlists-review.html) · [Direct guide](../../Docs/User_Guide/watchlists-quickstart.md) · [Production application journey](../../Tests/QA/test_watchlists_first_briefing_journey.py)

## What feels specific to Chatbook

A headline before the first model call, a citation after it and two future times before committing make this feel like an inspectable local reading tool. The most reassuring moment is being able to trace an item from the feed into the text. The most disorienting is a successful first run that immediately says there is nothing new. History, setup, diagnosis and audio controls all compete with the next decision. The single most useful improvement is to make the latest outcome the heading and give it one clear next action.

## What worked

- **Try once safely.** One manual check retrieved City update 1 with zero model calls. Generating made one call and produced cited text with no schedule. Draft changes also left the schedule store untouched.
- **Understand the two clocks.** In separate profiles, the fixed preview and receipt agreed on 20 December at 08:00 America/Los_Angeles. The rolling example agreed on 20 December at 14:23 PST, 24 hours after the prior attempt. In both, the next scheduled time survived restart. Scheduled output is local text, contingent on Chatbook running and having eligible material.
- **Find and stop it.** After a new item and a controlled clock advance, two scheduler ticks left exactly two complete, cited editions in each profile. Ctrl+7 → Manage briefings opened the second in the right list. Turning off at 100×30 retained both results, the active feed and its membership. Advancing another two days made no additional call.

## Highest-priority changes

These five issues overlap several original IDs. Four are major and one is a significant efficiency improvement. None blocked the whole journey at every tested size.

### P1 · Show what was saved before describing remaining items

[E28](../../Docs/UAT/2026-12-19-watchlists-review.html#e28) and [E29](../../Docs/UAT/2026-12-19-watchlists-review.html#e29). With polling enabled, write one item and choose **Finish for now**. The app sent “No new items. Check again later. No briefing or schedule was created.” to its notification handler. The observer forwarded the call unchanged. One complete row and one model call were recorded. The notice was captured at dispatch, separate from the painted frame. This can make a person doubt a real result or repeat a paid action.

Lead with **Saved Morning Brief · 1 story covered** and offer Read, Schedule and Done. Show zero remaining as secondary information. A true no-news check should say **Checked City desk · No new stories**. After activation remove the suggestions to set up and schedule anyway. Accept when completion, quiet check, failed generation, no selection and active schedule each produce distinct copy and the exit message agrees with persisted history. See [guide state](../../tldw_chatbook/UI/Watchlists_Modules/briefing_setup.py#L155) and [input summary](../../tldw_chatbook/UI/Watchlists_Modules/artifacts_pane.py#L676). Suggested design pass `$impeccable clarify`.

### P1 · Never put keyboard focus outside the visible form

[E19–E22](../../Docs/UAT/2026-12-19-watchlists-review.html#e19). At 80×24, after URL, seven forward Tabs put focus on controls at rows 24–29, below the last visible row 23. Enter submitted **Create** at row 29. This reproduced with automatic checks both enabled and disabled. At 100×30 and 120×36 Create was visible. At 80×24 Generate could be focused without model and quota guidance in view. Schedule anyway could be focused without the app-open and quiet-attempt caveats. Those disclosures were scrollable, unlike the invisible focus problem.

Hide the rail during compact setup, stack Name and URL, scroll each focused row into view and reserve room next to the final action for its effect. Accept when every focus target paints at 80×24 and both clock modes show the app-open condition beside confirmation. Test initial and resized terminals. See [source form](../../tldw_chatbook/UI/Watchlists_Modules/sources_pane.py#L783) and [schedule dialog](../../tldw_chatbook/UI/Watchlists_Modules/briefing_schedule_dialog.py#L264). Suggested design pass `$impeccable adapt`.

### P1 · Make an unselected Watchlist distinct from missing history

[E25–E26](../../Docs/UAT/2026-12-19-watchlists-review.html#e25). Restart with a saved rolling schedule, press Ctrl+5 and then 6. All sources is selected. The rail offers Open latest. The pane asks for a collection, then a watchlist, then says “No briefings yet. Press Generate to write one.” Generate is disabled. A returning reader could reasonably assume their earlier work disappeared.

Show **Choose a Watchlist to see its briefings**, with a named row for Morning Brief, its last text and next attempt. Reserve empty history for a selected list with zero results. Accept when zero, one and multiple lists each have a usable next action and no unavailable command is recommended. See [pane](../../tldw_chatbook/UI/Watchlists_Modules/artifacts_pane.py#L1297) and [empty history](../../tldw_chatbook/UI/Watchlists_Modules/artifacts_pane.py#L1744). Suggested design pass `$impeccable onboard`.

### P1 · Show whether fresh stories can arrive automatically

[E11](../../Docs/UAT/2026-12-19-watchlists-review.html#e11), [E13](../../Docs/UAT/2026-12-19-watchlists-review.html#e13) and [E27](../../Docs/UAT/2026-12-19-watchlists-review.html#e27). Automatic checks are on by default. With checks deliberately off, the preview disclosed Off. The saved receipt still said active and recommended waiting for arrivals. The writing job really was active, but it could only use already collected material. The restart tests supplied the next check explicitly.

Keep two independent lines visible. For example, **Next briefing attempt · Tomorrow 08:00 Pacific · Chatbook must be open** and **Automatic feed checks off · Check feeds manually for new stories**. Offer Check now or a precise route to it. Preserve the user's polling choice. Accept when active, paused, globally disabled and overdue feeds each explain how the next attempt can get material. See [receipt](../../tldw_chatbook/UI/Watchlists_Modules/briefing_receipts.py#L38). Suggested design pass `$impeccable harden`.

### P2 · Move focus with the guide

[Forward Tab trace](../../Docs/UAT/2026-12-19-watchlists-review.html#index). In a fresh 80×24 run, Ctrl+5 landed on Home in global navigation. It took 26 forward Tabs to setup, 20 more from naming to Add feed, 22 from saving the feed to Check now and 47 from a deliberate citation visit to Schedule briefing. Counts vary with focus and layout. These are observed forward Tab sequences, not minimum keystrokes. In one 160-column run, Add feed took 17.

Focus the next meaningful action once its pane mounts. Preserve Back, Escape, deliberate reader focus and alternate navigation. Accept when the first action after a transition is focused or one Tab away, without traversing Rename and Delete. Suggested design pass `$impeccable optimize`.

## Original findings, in journey order

E numbers identify [fresh terminal captures](../../Docs/UAT/2026-12-19-watchlists-review.html). Test names below refer to targeted tests rerun at this revision. The [original case list](../../Docs/UAT/2026-12-16-watchlists-first-briefing/cases.txt) provides selectors. The previous run's results were not reused.

| ID | Original problem | Verdict | Fresh evidence and remaining work |
|---|---|---|---|
| 01 | Goal hidden in Artifacts | Addressed | E01–03. Read exposes Set up a daily briefing, the tab says Briefings and F1 names the route. Examples still compete with personal setup. |
| 02 | Invisible example and dismiss buttons | Addressed | E01–02 and banner paint tests at 100, 160 and 235 columns. Both labels appeared and accepted focus. The invisible Create control is a separate defect. |
| 03 | Example feeds could start paid recurrence without consent | Addressed | Consent names feeds, frequency, model, quota, optional audio and stop. It defaults to Cancel. Cancel caused no fetch or write. Changed-scope protection passed on retry. Keep examples secondary. |
| 04 | Empty reader looks like a failed search, technical help | Partial | E01–03. F1 and the three-step recipe are useful. At 160 columns an empty profile still shows No matching items, filters and pagination. At 80 the third instruction is below the fold. |
| 05 | New source required two actions | Addressed | Delayed mount tests passed for click and shortcut, including focus restoration on cancel. Add feed opened Name in the walkthrough. |
| 06 | Source-first path stranded unassigned feeds | Partial | E05. A named list was preselected and inline creation retained drafts. A backend-switch test once changed the selected destination ID from 1 to 3. No wrong-list save was observed. Recheck the destination before saving after a switch. |
| 07 | Placeholder labels and transient URL errors | Partial | E05–06 and E19. Persistent labels, examples, invalid-field focus and draft retention passed at 100–235 columns. At 80 the address showed only https:// and the lower form took invisible focus. |
| 08 | Feed checks confused with writing | Partial | E05, E11, E13, E27. Setting a feed to 24 hours left writing unchanged. The saved receipt loses the disabled polling consequence. The feed editor repeats “every Every 1h”. |
| 09 | Clicking a checkbox differed from Space | Addressed | Source-row tests confirmed click and Space toggle membership, Enter inspects. Contextual source help names the distinction. |
| 10 | Bulk values, tags and next step clipped | Addressed | Painted bulk controls at 100, 160 and 235 columns showed values and accepted keyboard edits including Create Watchlist next. |
| 11 | Partial import and hidden selection counts diverged | Addressed | Mixed imports with 1 and 100 earlier sources reconciled visible and selected counts after Continue and revisit. |
| 12 | Unread counts looked like eligible stories | Addressed | E07–08, E10. Feed health, eligibility, title and unread count are separate. The driver verified zero model calls before generation. |
| 13 | No selection presented as no history | **Open** | E26. The original collection/watchlist mismatch and disabled Generate instruction are reproducible even with an existing result. E04 shows a related premature instruction before adding a feed. |
| 14 | Selection rules and seven-day window opaque | Addressed | E08. Preview explains queued picks, the first seven days, item limit and independence from read and star state. Shorten Auto + featured to a plain-language choice outside setup. |
| 15 | Empty list allowed activation or generation | Addressed | E04 and readiness tests. Zero members cannot enable a schedule or create an attempt. A checked quiet feed can be scheduled with confirmation. The history prompt still needs the fix in 13. |
| 16 | A provider name implied readiness | Partial | E08 and E22. Missing setup gated Generate and opened Providers & Models. A missing key remained actionable after scheduler acknowledgement. At 100×30 the explanation scrolled away from Open Settings. Keep the reason and return path together. |
| 17 | Stale detail and ambiguous retry | Addressed | Failure/reload tests kept the diagnosis and prior text distinct and required confirmation to regenerate. Reload history is explicit, though still always visible. |
| 18 | Text crowded by audio, scripts offered on failure | Addressed | E10 and long-reader tests at three widths. Keyboard reached the end and followed a citation back. Only written text offered scripts. Defer the audio dependency explanation until requested. |
| 19 | Raw timestamps and internals | Addressed | E10. Local ranges and provider are readable. Exact UTC precision and identifiers remain inspectable in details. |
| 20 | Immediate recurrence and no fixed clock | Addressed | E11, E13–17, E27. Both drafts stayed unsaved until confirmation. Next times agreed across preview, storage, receipt and restarted scheduler. |
| 21 | Truncated interval units and unclear receipt | Partial | E11–15, E21, E23. Every 24 hours and named zones fit the tested standard widths. The receipt still leads with scheduler diagnostics. The short viewport hides why confirmation says anyway. |
| 22 | Empty Schedules queue implied nothing was saved | Addressed | E24. A separate one-saved count, Manage briefings and Library Reports are visible. The queue explicitly limits its empty state to that queue. De-emphasize its create shortcut when briefings exist. |
| 23 | Returning lost context and the reading route | Partial | E16–17, E25–26. Ctrl+7 reopens the right list and Ctrl+5 offers Open latest, but the latter lands on All sources without visible next timing. The confirmation explains where to read more clearly than the saved receipt. |
| 24 | Empty versus written status, stale history | Partial | Scheduled quiet/failed notices and refresh tests passed, and the last written time is separate. E28–29 show the reverse confusion on the manual path. A written result is reported as if none was created. |
| 25 | Stopping confused with deleting and pausing feeds | Addressed | E18. Both stop runs kept text, membership and an active source. The shared-feed pause tests required separate consent and demo output names the turn-off action. |
| 26 | Indirect or inaccurate guides | Addressed | The quickstart leads with Ctrl+5. Console is optional. The [Schedules guide](../../Docs/User_Guide/schedules.md) separates polling from writing and describes Ctrl+7. Both routes were exercised. |

## Who feels the remaining friction

- **Jordan, first visit.** The clear naming dialog gives way to an entire Sources workbench. After a good preview, “No new items” can make the first successful write feel like a failure.
- **Sam, small terminal.** Focus disappears while choosing where the feed belongs. Later, the commitment can be visible without the conditions. Keeping each decision and consequence together matters more than fitting more controls.
- **Alex, keyboard operator.** Command shortcuts exist, but focus often returns to navigation. With fresh eligible items, the guide withholds Schedule briefing until a write, while the regular pane allows scheduling. Offer **Generate once** and **Choose a schedule** after review, with explicit warning when a rolling first attempt would run immediately.

## Smaller changes worth keeping

- Combine the two invitations into one setup area with **Use my feeds** first and **Use live example feeds…** secondary. Suppress examples during feed entry and after opening a personal result.
- Replace the initial disabled Turn off briefing button with **Choose daily time or rolling interval**. Keep the saved Off state explicit. Offer hours or days before custom seconds.
- Say **Saved on this device** alongside the actual provider. “Written on this device” can imply local inference. Use **Feed checks** beside **Every 1h**.
- When the preview is expanded, replace “Preview inputs before generating” with a count and the next decision. Move technical audio setup and scheduler reload details behind disclosure.

## Design health

| Nielsen heuristic | Score / 4 | Main reason |
|---|---:|---|
| Visibility of system status | 2 | Saved receipts conflict with empty prompts. |
| Match to the real world | 3 | Familiar clocks with some remaining collection and eligibility jargon. |
| User control and freedom | 3 | Explicit review, cancellation, scoped stop and retained history. |
| Consistency and standards | 2 | Setup, schedule and edit appear together after activation. |
| Error prevention | 3 | Consent and gating help, compact layouts hide some decisions. |
| Recognition over recall | 2 | Guidance and active controls can separate. |
| Flexibility and efficiency | 1 | Costly keyboard transitions during the primary task. |
| Aesthetic and minimalist design | 2 | Secondary management tools compete with a guided step. |
| Error recognition and recovery | 3 | Actionable causes, provider setup, preserved drafts and distinct retries. |
| Help and documentation | 3 | Contextual F1, direct quickstart and useful timing examples. |
| **Total** | **24/40** | **Acceptable, with significant friction. Original score 17/40.** |

## Evidence boundaries

Two independent assessments preceded reconciliation with the first critique. The lead reviewer separately exercised the merged production Textual app using headless Pilot, disposable profiles and painted cell captures at 80×24, 100×30, 120×36, 160×42 and 235×52 across the combined review. These included direct launches and resizes. The guided test uses known control IDs, forward Tab for the fixed route and assisted scrolling before pointer clicks for the interval route. Scripted completion is evidence of behavior, not a measure of unassisted discovery.

The first visit started after general app onboarding. RSS and provider responses were simulated. The standard restart scenarios deliberately disabled automatic feed checks, supplied another check and advanced the scheduler clock. Additional polling-enabled profiles verified the default presentation, return state and Finish outcome. We did not wait overnight, measure network reliability, use a paid model, assess screen readers or color contrast, or study real participants. The automated design scan returned zero findings on the Python screen file and cannot assess rendered terminal focus.

**Targeted verification.** Two test groups recorded 116/118 and 33/35 on their first runs. All four exceptions passed on smaller reruns without product changes. They concerned a banner still present after the schedule changed, a demo startup count of zero during error recovery, a ten-second detached demo timeout and a changed destination after a local/server/local switch. The destination case passed again in a separate run. The original mismatch occurred in an automated state change, with no evidence of a misfiled feed. Preserve this test and check for timing sensitivity. The four causes remain unproven. These are 153 distinct test cases, in addition to the two production app journeys.

## Follow-up validation

1. After the first generation, can a new reader tell in five seconds what was saved, where to read it and whether another run is scheduled?
2. Before confirming at 80×24, can the reader name the provider, whether new items will arrive automatically and what happens if Chatbook is closed?
3. After reopening with one or several saved lists, can they reach the existing schedule without creating another one?
