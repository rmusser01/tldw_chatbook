---
target: First-time daily briefing setup via Watchlists
total_score: 17
max_score: 40
na_heuristics:
p0_count: 0
p1_count: 15
target_identity: "file:tldw_chatbook/UI/Screens/watchlists_collections_screen.py"
target_fingerprint: "sha256:ca5a97cae5fa44dc907976f04527e76c9503d6f1d194385f87d4beae8b657e07"
target_path: tldw_chatbook/UI/Screens/watchlists_collections_screen.py
timestamp: 2026-12-16T18-45-39Z
slug: screens-watchlists-collections-screen-py-46bbea42
---
# First daily briefing in Watchlists

**Method** · Independent design review by `/root/design` and implementation review by `/root/evidence`, with a separate hands-on walkthrough by the lead reviewer.

**Expert walkthrough · 16 December 2026 · tldw_chatbook @ dda42ce88f · 17/40**

**A first-time user can save a recurring schedule without ever producing a readable briefing.** I would treat the first readable result and an informed decision about tomorrow as the two completion criteria. Today they can come apart.

The workbench fits a terminal operator well once there is material to read. The evidence trail from a source to a run to a cited item is unusually valuable. At first use, that same screen asks the user to infer how seven sections, five rail actions and two different clocks fit together. The best moment was seeing a cited result. Confidence fell again when Schedules said the queue was empty.

## What I evaluated

The task was to turn a feed into a daily text briefing, know when the next one will run, find it again and stop it. I also checked the expectation of a morning delivery at a chosen time. Audio was a secondary expectation raised by the banner.

I drove the real Textual app headlessly with Pilot and inspected rendered terminal frames at 160×42 and 235×52, plus a 100×30 stress check. Two disposable local profiles started after the general setup wizard, one with no configured key and one with the guide’s scripted provider. Feed responses and the successful model response were fixtures. The Watchlists actions, database, scheduler and navigation were real. Neither the live demo nor paid services were used. I observed an immediate empty scheduled run. I did not wait overnight, measure model quality, test external notifications or use a screen reader. No fixture-only citation mismatches were counted.

Two independent reviews covered design and implementation evidence. The automated web detector returned zero findings on the Python screen. It cannot judge Textual layout. The findings below use rendered frames and, where marked **Source** or **Guide**, code or documentation inspection. Numbers refer to the companion screen gallery. Severity reflects likely task impact, not measured user failure rates.

## Five priorities

1. **P1 · Put informed consent before the demo.** Invisible keyboard focus can lead to real recurring work. Reuse Library’s confirmation before making the banner actions visible. Suggested pass `$impeccable harden`.
2. **P1 · Give the goal a starting point.** Start with a named Watchlist and preselect it throughout. Preserve the fast reader and source-first routes. Suggested pass `$impeccable onboard`.
3. **P1 · Make a usable briefing the setup milestone.** Explain missing inputs, test a source and show a first result before offering recurring use. Permit an explicit waiting state for a healthy feed with no news. Suggested pass `$impeccable clarify`.
4. **P1 · Make feed checks and briefing generation unmistakable.** Explain the interval, provider, first run, cost and app-open requirement before applying it. Suggested pass `$impeccable shape`.
5. **P1 · Make the schedule easy to verify and recover.** Link the queue to the saved Watchlist and distinguish provider failures, empty results and history reloads. Suggested pass `$impeccable harden`.

## Findings in journey order

P1 means serious risk of abandonment, unintended commitment or false confidence. P2 means friction with a workaround. P3 means polish. No universal P0 blocker was established.

### Finding the task

| ID | Evidence and impact | Recommended change |
|---|---|---|
| 01 · P1 | **01, 13.** The headline promises a daily brief. The visible entry points are New source, Import OPML and a separate New. Nothing indicates that Artifacts owns the schedule. | Add **Set up a daily briefing** to the empty reader. Add **Briefings** to the Artifacts label and show a short path from feeds to a first result. |
| 02 · P1 | **01–02.** Try the demo and Dismiss did not paint. At 160 columns their left edges were 159 and 175. At 235 columns Shift+Tab reached both invisible buttons. A keyboard user may act without seeing the target. | Reserve room for the two controls, wrap them when necessary and verify each focused label at both sizes. Ship together with 03. |
| 03 · P1 | **Source.** The Watchlists sample action directly starts a detached job. On a fresh configured profile it can create three real hourly feeds, a preset and a recurring 24-hour brief, use model quota and optionally spend on a script and speech. Library already has a confirmation. | Separate **Use example feeds…** from **Use my feeds**. Reuse the Library confirmation with named feeds, provider/model, recurrence, optional costs and stop instructions. Default to Cancel. Keep an error and retry path visible if startup fails. Tracked by TASK-34000.61. |
| 04 · P2 | **01, 09.** The reader says no matches and asks for a feed before one exists. F1 lists commands under WatchlistsCollectionsScreen. Overview explains the folder model, but its starter text ends at adding sources. | Replace the empty center with the next useful action. Put the two-sentence folder explanation there. Give Help a human title and include a direct briefing recipe. |

### Adding and organizing feeds

| ID | Evidence and impact | Recommended change |
|---|---|---|
| 05 · P2 | **03.** New source from the empty header switched to Sources without opening the form in the observed runs. Pressing n from Read did the same. The next press opened the form. | Open the editor and focus Name in one action after the destination mounts. Verify this with both pointer and keyboard. |
| 06 · P1 | **04–05.** The promoted source-first path offered only Unassigned. A feed saved that way cannot be briefed alone. Creating Daily first correctly preselected it. | Offer **Create Watchlist…** inside the destination picker. For briefing setup ask for the name first and keep the selection. Offer to include any already saved feed. |
| 07 · P2 | **04–06.** Name and URL rely on placeholders. A malformed URL retained its draft but the reason was transient. A newcomer must also choose the right feed type. | Keep labels and field-level guidance visible. Give an example feed address, distinguish a web page from a feed and focus the invalid field. |
| 08 · P1 | **05.** The unlabeled Every 1h beside Tags offers Every 24h. It controls fetching, while a different Every 24 hours control writes briefings. Either can look like completion. | Label the first **Check this feed** and the second **Write a briefing**. Show both in the final summary. |
| 09 · P1 | **07–09.** Clicking [ ] focused the row and left 0 selected. Space changed it to [x]. Neither the footer nor the tested F1 view explained this. The contextual ? help requires the right focus. | Make the checkbox clickable, separate row focus from checked membership and show **Space selects · Enter inspects** beside the selection count. |
| 10 · P1 | **10–11.** Add several showed Type with no visible value. Tags and Next were missing at both widths. At 160 columns the selectors had zero height and started at columns 160 and 641, hiding Create Watchlist next. | Stack the options at constrained widths. Verify the actual values and labels are visible and keyboard editable. Keep the useful per-URL outcome table. |
| 11 · P2 | **10–12.** After one valid and one invalid URL, Continue showed two rows yet the header counted one source. The visibly checked new row counted as hidden. This persisted after switching sections. | Compute header, selection and hidden counts from the same visible rows. Show which Watchlist, if any, received the new feed. |
| 12 · P2 | **07, 14–15.** An active row with a next check can still have no results. The rail counts unread items. Neither value answers how many items can go into the first brief. | Offer **Check now** after saving and show a clear transition such as **1 feed checked · 1 eligible item · Generate first briefing**. |

### Producing a useful first result

| ID | Evidence and impact | Recommended change |
|---|---|---|
| 13 · P1 | **13, 25.** Without a named selection the pane requests a collection, then a watchlist, then says to press disabled Generate. On return this also implies existing history is gone. | Use **Watchlist** consistently. Separate **Create a Watchlist**, **Choose a Watchlist** and **No briefings for Morning yet**. Offer a direct action in each state. |
| 14 · P2 | **15, Source.** Auto + featured, App default and Cadence require product knowledge. A first automatic brief looks back seven days by item creation time and includes eligible queued items in featured mode. Unread is a separate concept. | Explain what will be included beside the count. Preview titles. Offer plain choices such as **New items plus queued picks** and **Queued only**. |
| 15 · P1 | **16, 28–29.** A zero-source list allowed both Generate and scheduling. The first scheduled run became eligible immediately, returned empty and advanced the clock a whole day. The first manual result referred to a previous briefing. | For zero sources offer **Add source**. For unchecked sources offer **Check now**. For a healthy quiet feed say **Checked, no new items** and allow scheduling with that expectation. |
| 16 · P1 | **17–19.** Console had reported no OpenAI key. Artifacts named OpenAI and offered generation. After generation failed, the schedule still saved with a reload acknowledgement. A provider name is weak evidence of readiness. | Show the persisted provider and model, whether credentials are available, what content goes to the provider and potential usage charges. Offer **Set up provider** with return to this list. Distinguish saved, ready and tested. |
| 17 · P1 | **17–19, 21.** A failed row appeared over the previous empty detail. Selecting it showed “Watchlists briefing generation failed. Try again.” Settings guidance is transient in code. Retry and Inspect Runs also appeared after success. Retry only refreshes history. | Pin a safe cause and recovery action, label any retained earlier result and distinguish **Reload history** from **Generate again**. Hide recovery actions in a healthy state. |
| 18 · P2 | **16, 18, 20–21.** At 160×42 a result showed the heading before the citations and Cast with little space for text. Even empty and failed rows prompted a script. The banner implies audio is routine. | Give the text a reading view. Show **Create audio script** only for completed text and explain preset and voice requirements. Describe scheduled output as text. |
| 19 · P3 | **16, 21.** Raw UTC microseconds and “through item 1” sit beside friendly local times. “on request Generate will use” joins two sentences without punctuation. | Use a local date range, give the provider its own label and move exact identifiers and timestamps into details. |

### Scheduling, finding and stopping the briefing

| ID | Evidence and impact | Recommended change |
|---|---|---|
| 20 · P1 | **20–21, 28–29, Source.** Choosing an interval saves immediately. The first attempt can run now. Later eligibility follows the latest attempt or completion, including manual and failed runs. A fixed 08:00 every morning is unavailable. | Show **First attempt now** or the actual next local time before activation. Confirm recurring use with **Start daily briefing**. Keep Every 24 hours literal. Treat fixed local time and missed-run policy as a separate product decision. |
| 21 · P2 | **21–22.** The closed selector reads Every 24 at both main widths. At 100×30 Cadence and Presets leave the visible row. The receipt repeats the app-open caveat and uses “Next eligibility locally.” | Keep units visible and wrap the row. Lead with **Next attempt after [local time] while Chatbook is open**. Put reload diagnostics in details. |
| 22 · P1 | **21, 23.** Immediately after scheduler confirmation, Ctrl+7 said “No scheduled tasks yet” and suggested creating one. The queue intentionally excludes Watchlists. A user could create a duplicate workaround. | Scope the empty message to the queue. Add **1 Watchlist briefing · Manage in Watchlists** linking to Morning. Keep editing in one place. |
| 23 · P1 | **24–27.** Ctrl+5 returned to Read and All sources. The schedule and result appeared only after reselecting Morning in Artifacts. The receipt never says where to read the next one. | Link directly to the next result, show scheduled status in the rail and offer **Open latest**. Explain Watchlists → Morning → Artifacts and Library’s Reports view. |
| 24 · P1 | **16, 28–29, Source.** An empty run counts as Last success. The scheduler can warn “Daily brief needs attention” for empty while the demo can announce “Daily brief ready.” The open pane still showed Never until the observed refresh. | Distinguish **Last check**, **Last brief written** and **Next attempt**. Use a neutral no-news outcome across views. Refresh after scheduled completion. Reserve warnings for a problem someone can fix. |
| 25 · P2 | **27, Source.** Off preserved history. The demo completion copy instead directs users to remove a list and points to Artifacts → Reports. Removing a list leaves sources. Users may delete history or keep polling unintentionally. | Offer **Turn off briefing** first, explain which feeds continue checking, and link to pause them separately. Link directly to the result in Watchlists or Library. |
| 26 · P2 | **Guide.** The prominent quickstart takes a Console route with full agent tools and approvals. The Schedules guide directs briefing users toward the source Next check column. Neither is the shortest direct path. | Lead with the direct route below. Keep Console as a clearly labeled alternative. Clarify that Next check refers to feed polling. |

## What to keep and what to test

Preserve the list-first preselection, per-source Runs table, partial-import correction, citations, local timestamp, explicit app-open limitation and reversible Off setting. Keep the familiar reader for returning users.

**Shortest reliable route today** — Ctrl+5 → New in the left rail → name the Watchlist → Sources → New source → confirm its destination → Create → focus the source → Check now → verify items in Runs → select the named Watchlist → Artifacts → Generate briefing → verify text → Cadence → Every 24 hours. Return to that Watchlist’s Artifacts to read the next briefing or set Cadence to Off.

**Suggested first-use sequence** — Name the briefing → add or choose feeds → check them → review eligible items and provider → generate one example → review and activate recurrence. Preserve progress through Settings and let experts skip directly to existing controls.

**Example before activation**

> Morning · 1 feed checked hourly · 1 item in your first brief\
> Write a text briefing every 24 hours using llama.cpp / local-model.\
> Next attempt after Thu 17 Dec, 10:38 AM PST, while Chatbook is open.\
> Read it in Watchlists → Morning → Artifacts. Turn off briefings here at any time.\
> **Start daily briefing**  ·  **Back**

**Usability validation** — Give a newcomer two feed links without naming the controls. Ask a keyboard-only participant to recover from a missing provider and an experienced operator to import a mixed batch. Have each person predict the next run, leave, reopen the brief and stop recurrence while preserving the feeds. Record first wrong turn, help lookups, time to first readable output, whether they correctly distinguish both clocks and whether any paid action starts without intent. Specifically test Cancel, no feeds, no news and provider failure. No user success rate is implied by this walkthrough.

## Heuristic assessment

| Nielsen heuristic | /4 | Rationale |
|---|---:|---|
| Visibility of status | 2 | A detailed receipt competes with empty, stale or contradictory states. |
| Match with the real world | 1 | Daily delivery must be translated into an interval on a collection. |
| User control and freedom | 2 | Off preserves history. The demo can create lasting work. |
| Consistency | 1 | Library consent, queue wording and empty outcomes disagree. |
| Error prevention | 1 | Empty and unready states can be scheduled. |
| Recognition over recall | 1 | The correct scope, Space and Artifacts must be discovered. |
| Flexibility and efficiency | 3 | Number keys, batch entry, OPML and presets reward experience. |
| Minimalist design | 2 | Useful density after setup, competing empty panels before it. |
| Error recovery | 1 | The durable failure message and Retry do not fix provider setup. |
| Help and documentation | 3 | Overview and the guide offer useful help, with gaps in the direct path. |
| **Total** | **17/40** | **Poor for this first-use task. Expert judgment, not a usability benchmark.** |

## Implementation evidence

Paths below are relative to the repository at the reviewed revision.

- Entry, scope and recovery — `tldw_chatbook/UI/Screens/watchlists_collections_screen.py` lines 1647–1690, 5389–5392, 5726–5800, 8084–8127, 8162–8199, 8850–8854, 10084–10256, 13637–13699.
- Form and results — `tldw_chatbook/UI/Watchlists_Modules/` in `sources_pane.py` lines 311–316, 798–811, 1662–1687 and 1938–1966, `bulk_sources_modal.py` lines 88–140, `artifacts_pane.py` lines 981–1000, 1245–1378 and 2281–2294, and `tldw_chatbook/css/features/_watchlists.tcss` lines 1318–1349.
- Demo — `tldw_chatbook/Subscriptions/daily_report_demo.py` lines 123–159, 315–375 and 415–474. Compare `tldw_chatbook/UI/Library_Modules/library_artifacts_controller.py` lines 776–863. See ADR-323 and TASK-34000.61.
- Scheduling — `tldw_chatbook/Scheduling/services/briefing_projection.py` lines 96–127, `tldw_chatbook/Scheduling/scheduler/handlers/briefing_handler.py` lines 364–410 and 453–496, `tldw_chatbook/Tools/watchlists_command_service.py` lines 793–801 and 882–894, `tldw_chatbook/UI/Screens/scheduling/schedules_workbench.py` near 1300.
- Selection and help — `tldw_chatbook/Subscriptions/briefing_selection.py` lines 14–60, `Docs/User_Guide/watchlists-quickstart.md`, `Docs/User_Guide/schedules.md` lines 66–69 and `Docs/Architecture/artifacts.md`.

## Product decisions

Should the default promise remain a rolling 24-hour interval or support a chosen local delivery time? Should the first prominent action use the user’s feeds or open a clearly explained example? I recommend leading with the user's own feeds and retaining the precise interval wording until fixed-time delivery exists.
