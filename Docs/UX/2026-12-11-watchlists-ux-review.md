# Watchlists release design review

11 December 2026 · tldw_chatbook · working checkout based on `b29d18c84f` · Expert evaluation, no participant data

## A. Executive summary

**Hold the release for two safety decisions.** A user can lose a source’s article history without learning that consequence from the confirmation, and can clear unread state outside a search. The reading loop is efficient once an article list is visible. The hardest moments are entering that loop, understanding the reach of an action, and finding proof later that something happened.

| Five priority problems | Five strengths to protect |
|---|---|
| 1. A generic delete prompt conceals cascading local deletion (WL01). | Removing membership and deleting a group already have separate semantics. Group deletion explains the consequence. |
| 2. The search result and the target of mark-all differ (WL02). | One-key batch undo exists. The restore path protects later non-read states. |
| 3. A narrow populated reader can show no articles and ask for a feed (WL03). | Stable reader, temporary Article Focus, remembered pane preferences and resize hysteresis are useful once reading. |
| 4. “All caught up” can mean only the end of the current page (WL04). | Corpus search, in-place updates, deferred bodies and the new-items pill support uninterrupted triage. |
| 5. Several verbs overpromise what happens next, especially Ingest and Stage in Console (WL06–07). | Ordered bulk results, preserved drafts, highlighted versus checked identities and durable operation receipts provide good building blocks. |

**Direction** — Ship consequence and scope fixes first. Then organize around **Read, Sources, Activity, Briefings**. Keep the learned numeric routes and existing service boundaries. Use the same space for the next meaningful object at small sizes. The most valuable removal is the vacant reader when there is nothing open. The most valuable addition is a sentence that names what a write will affect.

### Product and evidence

People come here to notice changes, decide what deserves attention, preserve evidence and delegate a recurring summary. A feed is one kind of source. Monitoring a changing page may yield a diff or establish a baseline without yielding a readable article. Grouping sources is optional for reading and essential to scoped briefings. Today one tree and seven peer sections serve reader, operator, researcher and automation owner. The visual hierarchy treats these as equally likely destinations even on a first visit.

**Evidence key** — **O** observed in a mounted Textual destination, **C** code-confirmed, **I** inferred design risk, **V** needs validation. Each register row classifies the current behavior. Expectations, severity, frequency, benefits, persona predictions and all future designs are hypotheses. Journey rows cite the register or the source index below. Prior UAT is historical evidence only.

**Method.** Windows, Python 3.12, Textual 8.2.8. Used the repository’s [app factory](../../Tests/UI/app_factory.py), [DestinationHarness](../../Tests/UI/test_destination_shells.py) with [APP_STYLESHEETS](../../Tests/UI/consolidated_css.py), production screen and local service, real disposable subscription databases, separate config/home/data, null keyring, synthetic .invalid addresses and an outbound socket guard allowing loopback. Seeded via add_subscription and persist_subscription_item, including repeated long bodies, mixed Japanese/emoji titles and missing publication dates. Used Pilot keys, actual widget-target clicks, resize, pauses, compositor text and SVG exports. These are targeted interaction probes, not full-shell startup, native terminal or assistive technology tests. The host wraps an unmounted app instance. Global shortcuts, first focus, notifications/toasts and return routing need full-app confirmation. Timing includes setup, rendering and intentional waits. No end-user timing claims. No live polls, model calls, recurring jobs, external sends or deletion of existing resources.

### What the running destination showed

![Empty Watchlists at 120 columns](watchlists-2026-12-11/empty.svg)

**O** · Three competing instructions appear together. “No Watchlists sources yet” offers useful actions, “No matching items” suggests a failed search and “Select a feed” points to an object that does not exist.

![Populated reader at 80 columns](watchlists-2026-12-11/narrow.svg)

**O** · The compact view above contains a populated subscription. The arrows are real controls. Their destination must be inferred. Compare [100×30](watchlists-2026-12-11/medium.svg), [120×40](watchlists-2026-12-11/read.svg), [160×50](watchlists-2026-12-11/wide.svg) and [200×60](watchlists-2026-12-11/largest.svg). Captures are separate frames during resize, with synthetic content. See §C-I for scale and evidence limits.

### Working model and proposed hierarchy

```text
Local profile or server context       (capabilities differ)
  Source --check now / interval--> Run --> outcome, counts, reason
    |                                 +--> operational rule --> notification
    +--owns--> Article or change ----------> content match ----> notification
    |             |-- status: new / reviewed / ignored / ingested / error
    |             +-- independent flags: star, queue for briefing
    |
    +--membership, many to many-- Watchlist --mode + preset + cadence
                                      |             x app gate + running app
                                      +--> Briefing --> citations, export, Keep
Console tools <--> local records and receipts       Keep --> ChaChaNotes
```

**C** · [Architecture](../Architecture/subscriptions-watchlists.md), [scope service](../../tldw_chatbook/Subscriptions/watchlist_scope_service.py), [selection](../../tldw_chatbook/Subscriptions/briefing_selection.py). The database calls a read article reviewed. A star is a bookmark on a source-owned item. Queue is a separate global flag, with coverage evaluated per Watchlist. A run is one attempt, a notification is evidence about an event, and a cadence is a rule for eligibility. “Local” describes record ownership. Fetches and configured model calls can still leave the device.

| Proposed place | Question it answers | Existing routes retained |
|---|---|---|
| Read | What is new or worth revisiting? | 1 Read, smart views and search. Empty reader space goes to the list. |
| Sources | What am I following and in which groups? | 2 Sources, group membership, import and health per source. |
| Activity | What happened and what needs me? | 3 Runs, 4 Rules, 5 Notifications, 7 Overview become focused views with shared context. |
| Briefings | What will I receive and what was used? | 6 Artifacts remains a palette alias. History, selection, schedule and output together. |

Keep backend, named scope, filters and target visible in that order. Switching section must explain any scope change, especially the client-owned inbox. Keep Library collections separate from source groups. A briefing or article needs an explicit destination and receipt before it can be called saved elsewhere.

## B. Persona and workflow matrix

Behavioral models for test recruitment. A–I refer to the journeys below. Completion is an ordinal forecast under current conditions, without coaching. Frequency is usage, importance is the cost of failing the job.

| Persona and job | Knowledge, mental model and environment | Frequency / importance / paths | Likely error and tolerance | Successful session / forecast |
|---|---|---|---|---|
| N · First subscriber seeking value | Knows a URL, expects subscribe then read, laptop 100×30 | First session / high / A,G | Creates a group first or repeats Create, low tolerance | Opens a real story and knows where tomorrow’s appear / low at narrow widths |
| D · Daily scanner clearing a backlog | Knows RSS and shortcuts, expects inbox semantics, split terminal | Several times daily / high / B,I | Treats search as action scope, low repetition tolerance | Clears intended unread items, bookmarks two, resumes / medium |
| R · Researcher building a record | Knows queries and citations, expects folders and durable saves, wide desktop | Weekly projects / high / B,D,F,H | Equates star, queue and ingest, accepts setup for provenance | Retrieves a finding and its source outside the reading session / medium to low |
| P · Source curator | Knows OPML, multi-select and bulk edits, remote shell | Weekly bursts / high / C,I | Applies row action to assumed batch, high setup tolerance, low ambiguity tolerance | Accounts for every URL and edits a group safely / medium for import, low for maintenance |
| A · Automation owner | Knows jobs and models, expects a scheduler independent of UI, persistent terminal | Setup then weekly audit / high / E,F,H | Assumes saved means running or midnight delivery, accepts detailed configuration | Predicts next attempt and finds output or reason / medium |
| T · Returning reader | Remembers subject, forgets keys, expects since-last-visit, small laptop | Monthly / high / B,E,H | Equates Today or unread with new arrivals, low relearning tolerance | Separates missed content from missed checks / low |
| X · Investigator | Mixed technical skill, expects trace from symptom to cause, intermittent network | Incident driven / critical / E,G,H | Retries a pending or blocked operation, tolerates diagnostics if actionable | Explains affected scope and verifies one successful recovery / medium |
| K · Keyboard-only operator | Mixed app knowledge, expects visible focus and reversible navigation, SSH or accessible terminal | Every session / critical / all | Types a command into search or navigates outside the task, no tolerance for inaccessible controls | Completes every route with explicit focus and return / variable, low on compact Read |

## C. Journey maps and cognitive walkthroughs

Each step tests the goal, whether the cue suggests the right action, interpretation of the response, next move, recovery and resumption. The expectation column expresses the user's job. **O** marks executed steps. Other current sequences are code walkthroughs unless marked **I/V**. No inferred success is counted as an observed completion.

### A · First useful article

| Step / intention | Expected action | Available cue and response | Friction or recovery | Recommendation |
|---|---|---|---|---|
| A1 Understand | Open Ctrl+5, find a start | O Read, backend, daily brief promotion, seven tabs and three empty messages | Which empty state is causal? | Show one source explanation and Add feed. WL08 |
| A2 Subscribe | Start with URL | O n changed section, focus stayed on Home. A direct New source click inside Sources exposed Name, URL, RSS, Active, destination, tags and frequency | Two Tabs after n visited Console and Library. Click recovered in separate trace | Deliver focus to URL on mount. WL05 |
| A3 Save | Enter name and URL, accept RSS and Unassigned, Create | C source creation and Check now are distinct. O invalid draft retained | A stored row cannot prove retrieval | Offer explicit Add and check, preserve Create only and show network consequence |
| A4 Confirm | Select source, c or Check now, inspect 3 Runs | C busy controls, run result and counts | Success with zero retained articles needs explanation | Link result to readable items or explain zero. WL10 |
| A5 Read | 1, choose source or All sources, open item | O populated list at 120, empty reader at 80 | A hidden list breaks first value | Focus first title without marking read. WL03 |
| A6 Organize | 2, focus table, Space, Create Watchlist from selected, name, confirm | C membership created together. New in rail also creates empty group | Competing meanings of New | Use “New group” in rail, show member count |
| A7 Return | Reopen group and compare | C unread badges, Today, last check | Unread can predate last visit | Offer last successful check and arrival boundary. WL13 |

Time to value should end at a readable body or a credible, actionable empty result. Measure submission, wait for check and locating the article separately. The Console-first [quickstart](../User_Guide/watchlists-quickstart.md) teaches a substantially larger approval and scheduling job.

### B · Daily reading

| Step / intention | Expected action | Available cue and response | Friction or recovery | Recommendation |
|---|---|---|---|---|
| B1 Orient | 1, All Unread or Today, choose group | C All Unread forces unread, Today is a date scope. O defaults to All sources | Counts describe different things | Label arrivals, unread and last check separately |
| B2 Scan | j/k or click, then scroll | O j twice opened successive stories at 120. PageDown with list focus moved within list. C current hydrated selection marks read | Cursor movement can consume unread before reading | Distinguish preview from deliberate opening, validate before changing expert behavior |
| B3 Triage | m toggles, s stars, o opens web, d ignores | C browser restricted to HTTP(S), ignore disappears from normal Read, u is batch-only | “Unread” cannot repair Ignore | Offer undo specific to Ignore. WL06 |
| B4 Continue | Space with list focus for next unread | C scans forward on displayed page only | Can mistake boundary for completion | Offer next page or earlier unread. WL04 |
| B5 Retrieve | /, type terms, Tab out, open result | O focus reached Refresh All after Tab. C search spans stored corpus within reader scope | Enter on focused refresh can mean network work | Submit to first result, leave refresh explicitly reachable |
| B6 Catch up | a then u | O 24 matches, 35 IDs captured, undo restored count | One letter affects unseen articles | Bind write to displayed query. WL02 |
| B7 Resume | Z twice or switch sections and return | O second Z returned focus to list. C restoration uses context key, anchor and scroll | Session undo and persistent layout have different lifetimes | Restore valid anchor, indicate fallback after removal. WL13 |

### C · Source management

| Step / intention | Expected action | Available cue and response | Friction or recovery | Recommendation |
|---|---|---|---|---|
| C1 Add many | 2, Add several, paste lines, choose shared type/tags, Validate and create | O draft focused, 50-line instruction. C ordered Created / Existing / Invalid results | Existing is a match, not another subscription | Total each disposition, retain ordered rows |
| C2 Resolve partial success | Correct failed rows or proceed | C Return to draft or Continue with successful sources, selection handed to All Sources | Returning does not roll back created rows | Say which rows persist and retry only unresolved lines |
| C3 Make group | Choose Next destination, then activate creation and name | C Next focuses action, creation is separate and atomic | Focus change easy to miss | Label “Review N selected” and show exact next verb |
| C4 Locate/edit | Search sources, Filters, select row, inspect | C preview, check, resume auto-pause, URL noise selectors. No general edit/pause path found here | Recreating risks history | In-place edit and reversible pause. WL09 |
| C5 Change membership | Add existing or Inspector Add to watchlist, then Remove within old group | C links can overlap. Removing a link preserves source | Moving is two operations | Show memberships and changes in one review |
| C6 Batch | Space, Shift+Down, v visible, x all, filter | O table focus and count. C identity survives filtering, group creation uses checks | Check now and delete are singular | Name target beside actions. WL11 |
| C7 Retire | Compare Remove, rail Delete and source d | C link removal, group deletion or destructive source deletion | Cancel/Escape before confirmation, no equivalent after cascade | Consequence preview and safe focus. WL01 |

For hundreds of sources, use OPML where appropriate. [ADR-307](../../backlog/decisions/307-opml-watchlist-folder-mapping.md) governs folder mapping. Test overlapping memberships round-trip separately from line import.

### D · Research and preservation

| Step / intention | Expected action | Cue and response | Friction or recovery | Recommendation |
|---|---|---|---|---|
| D1 Compare subjects | Group shared sources, use / across All sources, narrow to group | C corpus FTS with fallback, Unread/All, smart Starred | Group overlap means one item, shared state | Show source and active group on the opened result |
| D2 Separate new from known | Compare unread and reviewed, look for past finding | C All includes ingested, excludes ignored/error. Opening changes read state | “All” is smaller than the archive | Explain omissions, offer recovery view |
| D3 Preserve | s then Starred, or Inspector queue for briefing | C bookmark vs inclusion flag, independent of read | Neither creates a durable research copy | Use “Star here” and “Feature in briefing”, explain shared scope |
| D4 Transfer | Inspector Ingest, then seek Library record | C local path updates item status. No media creation or target receipt here | False assumption of preservation, especially before deletion | Relabel immediately. Design explicit Save to Library separately. WL07 |
| D5 Retrieve | Return to Starred, open original or inspect a briefing citation | C original URL, citation resolution and independent kept briefing | Original can change or disappear | Preserve title, source, capture time and excerpt with consent |

### E · Monitoring and alert diagnosis

| Step / intention | Expected action | Cue and response | Friction or recovery | Recommendation |
|---|---|---|---|---|
| E1 Determine health | 7 Overview, 2 Sources, compare Status, Last checked, Next check, Active | O rows showed a future check even with no last check. C due time derives from local cadence | Due does not prove execution or success | Show last success, last attempt and next eligible separately |
| E2 Check one | Highlight row, c or Check now | C busy controls and per-source execution, 3 Runs for details | Pending, in-flight skip and successful empty are different | Keep run link beside row until superseded |
| E3 Refresh all | 1 then r | C active non-paused loaded sources, aggregate result, scoped arrival pill | A narrow scope can produce a smaller pill than the global delta | Label “All active sources” and “New here” |
| E4 Configure | 4 Rules, create, name, choose condition, threshold if applicable, severity, Enabled, Save | C five run conditions and contextual threshold help, draft survives pane rebuild | Keyword alerts use a different engine | Title “Check rules”, show sample outcome. WL10 |
| E5 Explain alert | 5 Notifications, select detail, compare 3 Runs and 4 Rules | C local inbox has Refresh, Mark read, Dismiss, no direct item-open action in its toolbar | Subject, rule and failed attempt must be rejoined | Open exact run or explain missing target. WL12 |
| E6 Explain silence | Check backend, Active, last attempt, retained count, enabled rule and inbox | C filtered-out items can affect rule arithmetic | “No items” may mean none kept | Show found → retained → condition → delivery, with suppression reason |

Example from [local service](../../tldw_chatbook/Subscriptions/local_watchlists_service.py#L3014) · 10 found and 7 retained gives an “error rate” of 30% by formula. A threshold below that can be crossed without a transport error. This is a calculated example, not a measured incident. Show the denominator and distinguish discarded items from network failures.

### F · Briefings and schedules

| Step / intention | Expected action | Cue and response | Friction or recovery | Recommendation |
|---|---|---|---|---|
| F1 Define subject | Create named group, check sources, select group, 6 Artifacts | O [All sources guidance](watchlists-2026-12-11/brief.svg) requests a Watchlist in rail | “Artifacts” has weak information scent, rail can be hidden | Rename Briefings, offer eligible groups in place |
| F2 Understand input | Choose mode and preset | C Auto uses coverage window, Curated queued/uncovered only, Auto + featured combines them | Unread, starred, selected and cited sets differ | Preview eligible and excluded counts, explain cap. WL14 |
| F3 Generate | Generate briefing, await result, select history | C claim, generating, complete/failed, empty possible. Retry and Inspect Runs are separate | A failed refresh after acceptance can invite duplicate paid work | Show receipt and refresh existing result first |
| F4 Verify | Inspect body and activate citation | C citation IDs checked against inputs. First automatic window uses seven-day floor, newer items prioritized under cap, featured protected | Uncited does not imply excluded | Distinguish selected, cited and unavailable originals |
| F5 Schedule | Select Every 24 hours, read automation receipt, verify F4 global gate | C saved cadence requests reload. Effective time follows latest attempt/activity, eligible immediately if none | Acknowledgement cannot guarantee future open app or provider | Summarize effective readiness locally. WL15 |
| F6 Consume/preserve | Return to history, select result, expand actions, Export or Keep, browse Kept Briefings | C Markdown file vs independent ChaChaNotes copy, scheduled completions auto-keep per architecture | Working history cascades on group delete, podcast export is different | Label retention and destination, separate audio controls |
| F7 Pause/recover | Select Off or different interval, check receipt. Inspect failed history, fix preset/provider, retry | C global gate can disable picker with cadence still stored. Failed attempts affect next eligibility | Re-enabling global gate may revive an unwanted schedule | Allow safe opt-out while disabled, confirm next attempt and last output |

### G · Error and recovery walkthrough

All rows are code-based scenarios or validation targets as marked. Last column specifies desired feedback and verification, including additions. Keep last good results visible with their date. Avoid promising that a failed read means a failed write.

| Intention / trigger | Current cue and decision | Affected work and risk | Recovery and proof to offer |
|---|---|---|---|
| Submit bad URL | O blank Name plus “bad” URL, Create, draft remained and focus stayed on Create. V toast and single-field priority | Cannot infer which field failed from captured form alone | Focus first invalid field, retain both, show inline reason until valid |
| Import duplicate and invalid lines | C ordered outcomes, Return or Continue | Some records already exist or were saved | Retry failed lines only, show final unique IDs and membership |
| Check unavailable feed, offline or interrupted connection | C failure categories, Runs, repeated failures can auto-pause | Last good articles may be mistaken for fresh data | Show last success, timeout versus invalid response, retry after connectivity returns and verify newer terminal run |
| Authentication or denied address | C recovery guidance distinguishes access and policy | Repeating same request will not change authority | Explain which source needs configuration, keep secrets out of logs/UI, verify permitted check |
| Empty feed, unchanged page or first baseline | C success may retain zero. Guarded skip may perform no fetch | Reading silence is ambiguous | State disposition, found/kept and next due. Do not treat skipped as fresh |
| Already checking | C source claim can return winner, overlapping URL guard can skip | Queued receipt or skipped check mistaken for new completion | Link existing attempt with start time and final disposition |
| Background refresh fails after a write | C independent load and write paths, last-good briefing handling | Retrying mutation could duplicate work | Label saved versus display stale, retry read by ID |
| Model unavailable or empty briefing | C persisted preset or default model, Inspect Runs, retry | Failed generation versus no eligible input | Show provider route without secrets, eligibility and cost before retry. Verify history ID |
| Server mode lacks local function | C local-only Read, grouping, item writes, Console mutations | Switching can lose mental context or show different data | Explain ownership before switching and restore each backend independently |
| Accidental action | O a/u timing below. C d ignores immediately, delete asks first | Hidden article, lost unread history or permanent cascade | Specific undo for each recoverable intent, Cancel default for cascade, count loss before commit |
| Interrupt and restart | C startup reconciliation of accepted work and interrupted generation, ephemeral drafts | Receipt, draft and selection have different lifetimes | List interrupted IDs and saved results, reopen before retry, disclose unsaved work |

### H · Cross-screen journeys

| Intention | Sequence and current evidence | Decision / break | Recommended return path |
|---|---|---|---|
| Delegate monitoring | Console request → review tool arguments → approve → follow operation IDs to terminal → Ctrl+5 Local → Sources, Runs, Artifacts | C shared records. Historical [round-trip UAT](../UAT/2026-08-27-console-watchlists-workflow-round-trip.md) used scripted feeds/model. Quickstart says approvals persist away and later warns against leaving | Resolve guide conflict, open exact receipt and return to originating turn |
| Fix scheduling | Artifacts → F4 Settings → Domain Defaults → Schedules → Ctrl+5 | C global gate belongs to Settings, interval to group. Schedules Queue excludes these projections | Preserve group, preset, draft and focus. Show global gate link and effective state together |
| Follow alert | Inbox → detail → locate source/run/article | C navigation context supports run and local briefing IDs. Inbox inspection lacks equivalent universal follow-through | Resolve valid target by backend and ID. Return to same inbox row. Explain deleted target |
| Continue research | Compare Stage in Console with local snapshot handoff, Keep and Library | C Stage is a stub, snapshot handoff stages monitored-source context, Keep writes dedicated records | Explicit preview and destination, no automatic send. WL07 |
| Resume work | Start Rules draft → switch away → return. Contrast process restart | C ephemeral draft survives section rebuild, read anchor checked against context. V full destination round-trip | Restore exact valid state, indicate expired draft or changed scope |

### I · Viewport, volume and interaction stress

**O** · Resize path 120×40 → 80×24 → 100×30 → 160×50 → 200×60 → 120×40. Also mounted 80×24 directly with one source and 60 articles. That first frame and the frame after j both showed the empty Content prompt. This rules out resize history as the sole explanation.

| Viewport | Observed composition and task consequence | Proposed adaptation |
|---|---|---|
| 80×24 | Three arrow strips, no titles, Overview clipped in resize trace. Header/promotion, backend and tabs occupy much of upper half | Single list, then full article with explicit return |
| 100×30 | Still no list. More blank width does not yield another task | One list with source and excerpt, scope picker on demand |
| 120×40 | List and reader, no expanded navigation. Two complete long-snippet entries and part of third in ten-source example | Two panes, compact rows, contextual scope trigger |
| 160×50 | Navigation with smart counts plus list and reader | Retain three panes, Inspector on demand |
| 200×60 | Reader expands substantially while list stays near previous width | Bound prose measure using existing reader pattern, let long titles gain width |

**C** · [Layout resolver](../../tldw_chatbook/UI/Watchlists_Modules/region_layout.py#L56) reserves 44 columns for the center, three 5-column grips and 42 for Feed Items. That is 101 before navigation, with four more columns of reopening hysteresis. The five-column full-height target helps pointer acquisition under Fitts’s law. It cannot tell someone which of two identical arrows reveals articles. Keep an adequate hit area while naming the destination.

| Synthetic profile | Observed boundaries, same resize sequence unless stated |
|---|---|
| 0 / 0 | Empty CTA, n, Tab twice, Escape, 2. Focus remained in application navigation in this trace |
| 1 / 36 | Click in list, PageDown, query ice, tab, a, u, 2, source click, Space, Shift+Down, Add several, Escape |
| 10 / 60 | j, j, s, m, PageDown, Z twice, search, bulk read/undo, Sources and help key. One early frame showed 0 sources and 60 items before the count settled to 10 |
| 100 / 2,000 | Same mixed trace as 1 / 36. 1,333 matches, 1,999 undo IDs, then 1,999 unread after undo. Two checked sources. A worker logged a missing Sources pane during the run, yet table and modal worked. V cause and user impact |
| 1,000 / 20,000 | 13,333 matches. Batch still empty at first sample, 19,999 IDs after u, unread stayed zero into Sources. Range selection and modal return still worked |

![Filtered scope after a](watchlists-2026-12-11/search.svg)

**O** · [List after PageDown](watchlists-2026-12-11/scroll.svg), [large profile after range selection](watchlists-2026-12-11/range.svg), [bulk dialog](watchlists-2026-12-11/bulk.svg). Each mixed trace clicked the list at offset (4,3), paged down, pressed / i c e Tab a u 2 with a one-second Pilot pause after each key, then clicked the table at (3,1), pressed Space and Shift+Down and opened the modal. Batch measurements read the screen’s _last_mark_all_read_batch length, cross-checked against tree counts. They are not database audits of each row. In the largest run u did not restore the count during observation. No permanent inability to undo is established. A missing published date still produced a date heading. Label fallback dates as received when relevant.

**V** · No exhaustive factorial test. Pointer clicks and keyboard sequences were mixed, with independent keyboard runs and pointer-only section changes. Mouse-only end-to-end completion, network latency/loss, real offline recovery, a month-long absence, restart restoration, native glyph widths, theme contrast and speech output remain unverified. The outbound guard isolated fixtures, it did not simulate a failed feed. Do not infer throughput from these runs.

## D. Findings register

Severity **4** blocks an essential task or risks serious loss, **3** significantly disrupts a workflow, **2** causes recurring friction, **1** is localized, **0** is a validation opportunity. Frequency is exposure among affected users, not incident prevalence. Effort S = copy or localized state, M = multiple components and tests, L = workflow or service changes. References below use **S** for the [screen](../../tldw_chatbook/UI/Screens/watchlists_collections_screen.py), **W** for [Watchlists modules](../../tldw_chatbook/UI/Watchlists_Modules), **L** for [local service](../../tldw_chatbook/Subscriptions/local_watchlists_service.py) and **DB** for [Subscriptions_DB](../../tldw_chatbook/DB/Subscriptions_DB.py). Line numbers refer to this checkout.

| ID | Finding | Journey / personas | Sev | Exposure | Evidence | Effort | Change |
|---|---|---|---:|---|---|---|---|
| WL01 | Destruction hides dependent losses | C,F,G / P,R,A | 4 | Occasional | C | M | Count losses before commit |
| WL02 | Mark-all escapes search and early undo can miss | B,G,I / D,R,K | 3 | Frequent | O+C | M–L | Freeze query and serialize undo |
| WL03 | Narrow layout hides the task | A,B,I / N,K,T | 3 | Each narrow visit | O+C | M | List first, explicit return |
| WL04 | Catch-up claim exceeds scan | B,I / D,T | 3 | Per page | C | M | Check remaining unread |
| WL05 | New-source shortcut loses intent | A,C / N,K | 3 | Creation | O+C | S–M | Fulfill on mount |
| WL06 | Ignore has no reader recovery | B,G / D,K,R | 3 | Triage | C | M | Recover ignored articles |
| WL07 | Handoffs imply unperformed work | D,H / R,X | 3 | Each transfer | C | S then L | Relabel status, remove stub |
| WL08 | Empty and loading messages compete | A,I / N,T | 2 | First load | O | S | One state owner |
| WL09 | Maintenance path ends at inspection | C,G / P,X | 3 | Recurring | C | L | Safe edit and pause |
| WL10 | Run metrics and alert semantics diverge | E,G / X,A | 3 | Incident | C | M | Expose retained counts and conditions |
| WL11 | Row versus checked set unclear | C / P,K | 2 | Bulk | C+I | S | Bind labels to target |
| WL12 | Alert loses investigative context | E,H / X,T | 2 | Incident | C | M | Link evidence and return |
| WL13 | No reliable since-away narrative | B,H / T,D | 2 | Return | I | M–L | Resume with explicit time boundary |
| WL14 | Briefing inputs difficult to predict | D,F / R,A | 2 | Generation | C+I | M | Input preview and provenance |
| WL15 | Scheduled readiness distributed | E,F,H / A,X | 3 | Setup/failure | C | M | Distinguish saved and eligible |
| WL16 | Help outlives neither focus nor memory | B,C,I / K,N | 2 | Frequent | C | S | Contextual persistent help |
| WL17 | Long excerpts reduce scan yield | B,I / D,R | 1 | Dense lists | O | S | Cap list preview |
| WL18 | Accessible reading order and contrast | All / K | 0 | Unknown | V | M | Test native output |

### Evidence, reproduction and release tests

**WL01 · Consequences before consent.** Select a disposable source with history, d, inspect and cancel. Compare rail Delete for a group with a working briefing. S 13494–13553 sends a name to [ConfirmDeleteDialog](../../tldw_chatbook/UI/Watchlists_Modules/opml_dialogs.py#L129). L 1233 calls DB 2589, with foreign keys on and article cascade at 888. Group deletion S 4435–4463 reassures about sources, yet [bundle deletion](../../tldw_chatbook/Subscriptions/watchlist_bundle_service.py#L316) and DB 1564, 1632, 1664 remove working briefings, scripts and audio records. [Keep](../../tldw_chatbook/Subscriptions/briefing_keep.py) has different retention. A user tidying a group expects to retain research. Error prevention warrants an extra count query. **Pass** when both dialogs name object, losses, survivors and safer alternative, Cancel has initial focus, Escape writes nothing, and a synthetic two-group source and kept copy survive exactly as promised. If counts fail, disclose uncertainty before proceeding.

**WL02 · The visible set should predict the mutation.** Reproduce §C-I. S 11769–11775 builds a filtered query, but S 14164–14181 passes only _items_scope_query (11626) to mark_all_read. DB 4791 acts beyond the rendered page. With 24 hits out of 36, even if every match were unread, at least 11 changed IDs were outside the search. In the large trace the empty-batch check at S 14205 is consistent with an early u doing nothing. The toast itself was not observed. This breaks Norman’s mapping between intention, execution and evaluation. Snapshot the matching IDs or equivalent query boundary at activation, label “Mark 23 matching unread read”, queue early undo for that operation and retain an outcome until superseded. Extra bookkeeping buys predictable recovery. **Pass** with zero matches, concurrent arrivals, two successive batches, early and late u and a later Ignore. No nonmatch changes, prior batches cannot be undone accidentally, and skipped restores are counted.

**WL03 · The blank reader wins the width negotiation.** Open the one-source fixture at 80, press j, resize to 100, then 120. W region_layout.py and pane_grip.py explain the arrows and their hover names. A novice expects articles to choose from. Gestalt figure/ground currently emphasizes empty space. Put the list in the center before selection and retain its viewport on Back. Simultaneous preview is lost only where it cannot fit. **Pass** when the first title and a labeled scope action are reachable immediately at 80 and 100, Enter opens, Escape returns to the identical row, repeated threshold resizes preserve preference, and a pointer can do both actions.

**WL04 · A local boundary sounds global.** On a 51-item fixture, open the last row on page one with unread on page two, focus list and press Space. Also leave unread above the cursor. S 14119–14154 consults only the suffix of displayed_items before notifying “All caught up.” Users make a stopping decision on this message. Accurate system status costs a bounded query or a weaker statement. **Pass** when further results offer continuation, earlier unread is discoverable, an unknown count reads “End of this page”, and completion requires zero unread across that scope.

**WL05 · Intent must survive construction.** From Read press n. [Result after waiting](watchlists-2026-12-11/after-n.svg) versus [direct click](watchlists-2026-12-11/form.svg). S 13686, 5389 and 5435 defer the open by 50 ms and swallow lookup failure. Timing is a plausible cause, not proven. The visible section changed but typing was unsafe. Replace timer dependence with a one-shot request consumed by the mounted pane, clear it on departure. That adds lifecycle handling but removes repeated navigation. **Pass** from cold and warm Read with deliberately delayed mount, open one form, focus first actionable field and restore invoking control on Cancel. Test the empty CTA separately.

**WL06 · One letter can hide a finding.** On a disposable article press d, then search All and try u. S 13509, 13875 and 14201, W article_list.py 287–291 define ignored outside All, guard status and reserve undo for bulk read. A reader expects a recoverable dismissal. Offer “Ignored [title] · Restore” and a retrievable Ignored view. Costs a secondary filter but avoids confirmation on every triage gesture. **Pass** when an ignored item can be restored after navigating away, without rewriting a later protected status or consuming a read batch.

**WL07 · A status is not a transfer receipt.** Inspect an item and choose Ingest, then inspect a source or run and choose Stage in Console. W inspector_pane.py 671–688 → S 13027–13051 → L 1007–1053 writes mark_item_status. S 7708 delegates to [handoff](../../tldw_chatbook/UI/Watchlists_Modules/watchlists_console_handoff.py#L153), which reports unimplemented. Users may discard originals believing a copy exists. Match the system to the job. Use “Mark as ingested” with “Status only”, hide Stage until targeted preview works. A real save adds ownership, duplication and privacy decisions. **Pass** when status actions never claim a copy, transfer success opens the exact destination, failures retain the original, and Console staging never submits.

**WL08 · One explanation per empty state.** Start empty or compare early and settled ten-source frames. S 1380, 2558, W article_list.py 645 and content_pane.py 331 project independent states. Readers should distinguish loading, no sources, unchecked sources, no results and no selection. Use one dominant explanation, preserve pane geometry while loading. Less redundant guidance may hide secondary paths. **Pass** when no frame shows zero known sources beside loaded items as a settled fact, and each condition has a distinct next action including Clear search or Retry.

**WL09 · Fix without replacement.** Locate a source with a bad address. Inspect Sources and Inspector after creation. W sources_pane.py 595–842 exposes create options, W inspector_pane.py 604–672 exposes limited actions. S 7602 handles auto-pause recovery and 12985 updates ignore selectors. No equivalent general URL/frequency edit or manual pause surfaced in these paths. A curator expects safe maintenance. Add reversible pause first. Treat address change as an identity decision and preview history effects. **Pass** when changing cadence preserves IDs, group links and history, paused sources skip automatic checks, and unsupported edits explain a safe alternative.

**WL10 · Counts need units.** Compare a filtered successful run with a failed run and inspect Rules. W rules_pane.py 74 and L 3014 use retained counts for several tests. [Content alerts](../../tldw_chatbook/Subscriptions/watchlist_content_alert_service.py) have independent keyword/regex logic. A troubleshooter expects errors to mean failures. Display the actual rule computation and last evaluation alongside the run. Extra detail belongs in drill-down. **Pass** when users can distinguish zero found, zero retained, skipped, partial and failed, and can reproduce the threshold outcome without changing saved rule semantics.

**WL11 · Focus and checks compete.** Select two rows, hide one by filter and move the cursor to a third. Compare group creation and Check now. W sources_pane.py 652–686 and S 13671–13738 separate selection and row verbs. Proximity suggests shared scope. Keep the hidden count, label “Check [row name]” versus “Group 2 selected”, disable unsupported combinations with visible reasons. Longer labels cost width. **Pass** when v affects visible rows only, x clears hidden too and every invoked action matches its announced identities.

**WL12 · Follow the event.** Select a notification, inspect toolbar and Inspector. W notifications_pane.py 63–83, W inspector_pane.py 705 and S 1319 support different parts of the journey. Expect evidence one activation away. Resolve known IDs with backend checks, preserve originating row and show missing-target reasons. Trade-off is stale target handling. **Pass** with a valid run, local briefing, deleted article and mismatched backend, with no fallback to an unrelated first row.

**WL13 · Return to a question.** Leave old unread items, process a newer one, return after a month. Today, unread and S 3562–3606 view restoration cannot alone identify arrivals during absence. Recognition beats reconstructing dates. Offer an explicit “Arrived since…” boundary and last successful check. Persist a visit marker only after validating need and privacy. **Pass** with a late article carrying an old publication date, a missing anchor and two backends. Label arrival separately from publication and never move context across owners.

**WL14 · Explain selection before spending.** Compare Starred and queued items in two overlapping groups, then inspect Artifacts modes. W artifacts_pane.py 387 and [selection](../../tldw_chatbook/Subscriptions/briefing_selection.py#L346) expose different rules. Researcher expects a reason for exclusion. Use the same selector for a read-only preview and timestamp it. Preview can age, so record actual input at generation. **Pass** for first window, covered queue item, cross-group queue, cap and uncited selection. Preview drift is explained and failed generation cannot imply coverage.

**WL15 · Saved, enabled and executed are three claims.** Compare S 10099–10157, W artifacts_pane.py 1320–1373, [Settings](../../tldw_chatbook/UI/Screens/settings_screen.py#L10961) and [eligibility](../../tldw_chatbook/Scheduling/services/briefing_projection.py#L96). A disabled gate can leave a stored interval uneditable. Show “Saved every 24h · blocked by app setting · last attempt …”, provide a reversible Off path and return link. Readiness may go stale, so timestamp it. **Pass** across disabled gate, app closed, unacknowledged reload, missing provider and failed attempt. Users predict whether and when a run can occur and can prevent future firing.

**WL16 · Shortcuts need local context.** Compare ? on a Sources table, outside it and on Read. S 13637–13660 sends one long notification, including next-unread outside its effective pane. S 536 limits selection palette commands to table focus. The observed footer advertises global help alone. Preserve scoped commands and a compact local hint line with persistent expanded help. One line competes with content, so replace promotional copy. **Pass** when each advertised key works at that focus, typing remains literal and help can be dismissed back to the invoking control.

**WL17 · Scanning cost.** Compare the 120 and 200 captures. W article_list.py renders multiple excerpt lines even when the reader can show the body. Cap repeated preview text before truncating distinguishing title or source. Trade-off is weaker relevance judgment for vague headlines. **Pass** with four distinguishable titles at 120×40 in the fixture and access to full Unicode text without clipping the status marker.

**WL18 · Verify beyond Pilot.** Repeat §I with native screen-reader output, light/dark and low-color themes, zoom and terminal multiplexers. Symbols and legend help, but internal grip names and styled focus do not guarantee spoken labels. Use semantic status words and existing readable tokens. Trade-off is space. **Pass** when testers can identify focused object, selection, read state, disabled reason and terminal outcome without hue, hover or a disappearing toast. No accessibility conformance claim is made.

### Cross-cutting interaction assessment

The [Nielsen heuristics](https://www.nngroup.com/articles/ten-usability-heuristics/) explain a specific failure chain here. A sparse reader has little real-world match or information scent. A transient key dump substitutes recall for recognition and weakens help. A filtered view changes navigation but not bulk mutation, breaking consistency. The expert shortcut saves time, but visibility, prevention, control and recovery fail together if undo runs early. Minimalism means retiring the promotion and repeated empty messages before shrinking controls.

Norman’s seven stages applied to WL02 give a useful test script. **Goal** clear ice reports. **Intention** preserve other unread items. **Specify** filter then mark all. **Execute** a. **Perceive** 24 matches. **Interpret** the count as the write boundary. **Evaluate** against 35 changes. The error begins at specification, well before the toast. A better confirmation alone would still require the user to understand the implementation.

Seven equal tabs, two different New controls and local versus server introduce avoidable choice and memory load. Hick–Hyman predicts a cost when alternatives are unfamiliar, without providing a measured delay here. Grouping operational views reduces top-level decisions but can penalize experts. Retaining numeric routes and palette aliases protects learned paths. Direct manipulation works best in checked rows, where identity and hidden counts persist. Apply the same principle to article scope and receipts.

## E. Interaction-cost analysis

A lightweight GOMS decomposition uses goal → method → operators → selection rule. For “read the next relevant article”, a practiced user chooses j if the list is available, Space for unread within the list, or / for a known term. The novice must first identify the pane, map the arrow and infer the verb. These mental operators and search time are excluded from the physical counts. KLM notation here uses K for a key/chord and C for a click including its pointing action. No fitted time constants. M = measured Pilot segment, E = estimated path. All proposals are estimates. Negative savings are intentional safety costs.

| Task and bounds | Current interactions | Proposed interactions | Reduction | Cognitive benefit |
|---|---|---|---|---|
| Read → editable form at 120 after failed n | M 1 K + 1 C, one section change, focus Home → Name | 1 K, focus URL | 1 click, 50% of actions | No search for a second entry point |
| Two successive stories from wide Read | M j j, 2 K, focus remained Home in harness | 2 K, list focus | 0 | Preserve speed and align focus |
| Search ice, leave field, catch up, undo | M / i c e Tab a u = 7 K, two focus changes before write | / i c e Enter a u = 7 K | 0 | Scope matches expected result, no timing guess |
| Range then open and cancel batch dialog, starting with Sources visible | M row click, Space, Shift+Down, Add several click, Escape = 2 C + 3 K, one modal, focus returned to opener | Same | 0 | Preserve range and return behavior |
| Direct narrow reading from populated start | M j once did not reveal article at 80. E locate grip, click, click article if room allows | Enter on focused first row | Unquantified, current path unreliable | No pane knowledge required |
| First feed after form opens, valid defaults | E Name entry, URL entry, Create, select row, Check now, Read, select article = 7 action groups | URL entry, Add and check, open first result = 3 groups | 4 groups, contingent on derived name and automatic result link | Avoid confusing setup with first success |
| Alert with resolvable run from selected inbox row | E Runs, find row, activate = at least 3 actions and one section change | Open run = 1 activation, same detail context | At least 2 | Removes ID matching |
| Delete source from focused row | E d and confirm click, one modal | d and deliberate confirm click, one modal | 0, possible extra Tab for keyboard | Consequences visible before irreversible commit |

Do not add group counts to individual keystrokes. URL length, typing errors, repeated Tab traversal, mental decisions, mouse homing, waiting and retries dominate some paths. The measured traces are examples, not minimums or medians. A novice has to discriminate at least feed versus group, storage versus check, and article versus briefing before first value. The proposed path defers grouping and automation until the first useful result.

## F. Design alternatives

| Criterion | 1 · Incremental | 2 · Structural, recommended | 3 · First principles |
|---|---|---|---|
| Core idea | Retain seven tabs, fix scope, focus, copy and confirmations | Four goal destinations, shared scope and activity detail, adaptive list/reader | One chronological work queue mixing articles, incidents and generated reports, sources as configuration |
| Learnability | Familiar, jargon remains | Strong job labels, explicit owners | One start, harder to predict item type and sort |
| Daily efficiency | Fast on wide displays | Same reader keys, fewer diagnostic trips | Fast catch-up, more filtering for pure reading |
| Accessibility | Gains from focus and labels, narrow issue needs special treatment | Linear small view, stable return and named targets | Potentially linear, heterogeneous controls and noisy updates |
| Scale | Same paging and import limits | Bounded queries, stable anchors, scoped operations | Requires cross-object paging, deduplication and priority rules |
| Effort | S–M | M–L, staged | XL, new projections, migration and navigation |
| Compatibility | Highest | High if 1–7, aliases, receipt IDs and layout defaults survive | Low, conflicts with permanent reader and distinct owner contracts |

Choose **2** after immediate fixes from **1**. Readers need stable ordering while operators need the newest failure to surface promptly. A single queue forces incompatible sorting and interruption rules together. Keep incoming work behind the existing pill and let Activity carry urgency. Test the new labels against expert route recall before moving controls.

### Comparative evidence

| Documented pattern | Transfer to Watchlists | Cost and fit |
|---|---|---|
| [Thunderbird feed subscriptions](https://support.mozilla.org/en-US/kb/how-subscribe-news-feeds-and-blogs) validates an added feed and fetches current articles | Make the first fetch an explicitly named Add and check action. Preserve a save-only path for offline setup | Network side effect needs plain disclosure. Fits primary and secondary action rows |
| [Newsboat 2.38 manual](https://newsboat.org/releases/2.38/docs/newsboat.html) documents next-unread traversal beyond the current feed and optional advancement after actions | Continue across pages within scope, stop and name the boundary before changing group | Crossing groups silently would break expectations. Reuse existing Space and pager rather than adding preferences |
| [GitHub Actions run logs](https://docs.github.com/en/actions/how-tos/monitor-workflows/use-workflow-run-logs) expands failing steps and supports precise links | Open the failed stage with timestamp, sanitized cause and receipt identity from an alert | Raw logs could leak content or overwhelm a terminal. Use existing run detail and safe failure categories |

These are documented interaction precedents, not comparative performance studies.

## G. Terminal wireframes

Proposed states only. ASCII uses > for focus, [x] for checked, * for starred and explicit state words. Bracketed actions are pointer and keyboard controls. Numbers keep current route meanings. Hints illustrate actions only after implemented. Retain global F1/F6/Ctrl+P/Ctrl+Q, avoid terminal-reserved chords and suppress printable commands during editing.

### First run · 100 columns

```text
Watchlists    Local                            1 Read   2 Sources   Activity   6 Briefings
------------------------------------------------------------------------------------------
Follow a feed or page
New articles appear in Read. A Watchlist groups sources for a shared briefing.

> [Add a feed]   [Add several]   [Import OPML]

  Checking contacts the source. You can save a source and check it later.
------------------------------------------------------------------------------------------
n Add source    Tab Move    Enter Choose    F1 Help
```

### Daily · 160 columns, schematic center shortened

```text
Watchlists / Local    1 Read     2 Sources     Activity (1 failed)     6 Briefings
Climate / Unread      18 unread     Checked 09:12     [3 new here]     [Refresh all active]
Groups             | Articles 1-50 of 186                  | River levels
 All unread   42   | / Search             [Unread v]       | Climate desk 5   08:45
 Climate      18   | > Read * River levels       08:45     | [Mark unread] [Unstar] [Open web]
 Energy        7   |   New    Ice survey         08:20     |
 Starred      11   |   New    Coastal flooding   07:40     | Levels fell overnight across...
                   |   New    Rainfall report    07:30     |
                   | [Previous] [Next]                     | [Queue for briefing]
j/k Move   Space Next unread   m Read/unread   s Star   o Open web   Z Focus   ? Help
```

### Source management · 120 columns

```text
Local / Sources / Climate    [New source] [Add several] [Import OPML] [Filters]
Search [desk________]        2 checked, 1 hidden              [Group 2 selected]
    Checked  Source            State       Last success      Next eligible    Groups
>   [ ]      Climate desk 3    Failed      Yesterday 09:10   10:10            2
    [x]      Climate desk 5    Active      Today 09:12       10:12            1

Row: Climate desk 3    [Check now] [Edit] [Pause] [Remove from Climate] [More]
Space Check box    Shift+Down Extend    v Visible    x Clear all    c Check row
```

### Watchlist creation · from checked identities

```text
Create Watchlist from 2 sources
> Name [Climate_________________]
  Climate desk 5       Coastal desk 2 (hidden by filter)
  Both keep their current memberships. No sources are copied.
  Briefings are off until scheduled.
  [Create Watchlist]   [Cancel]                    Esc Cancel
```

### Bulk sources · partial result

```text
Add several / RSS       3 lines       1 created    1 existing    1 invalid
1  https://a.invalid/rss     Created     Saved
2  https://b.invalid/rss     Existing    Reuse this source
3  bad                       Invalid     Enter an HTTP(S) address
The created source stays saved if you return to the draft.
> [Return to draft]   [Continue with 2 sources]
Tab Move   Enter Choose   Next step: review selection in All sources
```

### Activity · failed check and recovery

```text
Local / Activity    3 Runs    4 Rules    5 Notifications    7 Overview
Climate desk 3      Last success yesterday 09:10       Next eligible 10:10
> 09:10 Failed      Access required     0 fetched     [View source]
  08:10 Skipped     Already running                   [Open original run]
  07:10 Complete    0 new               4 unchanged
No articles replaced. Review access before retrying.
[Review settings] [Retry after fix] [View related rule]       Esc Back to alert
```

### Briefing creation and consumption

```text
Local / Climate / Briefings       [Auto + featured v]  [Research preset v]
12 eligible: 10 since last coverage + 2 queued    [Review inputs]
Model: saved research preset    Generation may incur provider charges.
> [Generate briefing]   [Every 24 hours v]   [Off]
Saved / reload acknowledged / app must stay open / next eligible tomorrow 09:30

History                       | Morning climate update         Complete 09:30
> Today 09:30   Complete      | Ice extent fell [1]. River levels rose [2].
  Yesterday     Failed        | 12 selected     2 cited     [Review all inputs]
                              | [1] Ice survey    [2] River levels
                              | [Keep copy] [Export Markdown] [Audio options]
Enter Open citation    Esc Back to history    Tab Actions
```

### Narrow · 80×24, two successive states

```text
Local / Read / Climate    [Change scope]    18 unread    [3 new here]
/ Search [ice________________]                  2 matching unread
> New  Ice survey                         Climate desk 5    08:20
  New  Ice and coastal flooding           Coastal desk      07:40
[Mark 2 matching read]   [Clear search]
Enter Read   j/k Move   s Star   2 Sources   ? Help

                         Enter
                           v
Climate / 1 of 2    [Back to results]        Read     [Star]
> Ice survey                         Climate desk 5    08:20
  The survey found...
  [Open web] [Queue for briefing]
Esc Back   PageDown Scroll   m Mark unread   o Open web
```

At 80 and 100 use one active content surface. At 120 keep list and body if the measured usable width allows it. At 160 restore navigation, at 200 allow voluntary Inspector expansion. Height comes first for action rows. Remove promotional text, then reduce excerpts, then disclose secondary actions. Keep one scroll owner per task, preserve article identity through resize and avoid horizontal tab clipping. Use the [design constitution](../../backlog/docs/design-language.md) and [catalog](../../backlog/docs/component-patterns.md) for token-backed status, empty, action-row, table, modal, focus and adaptive pane patterns. Wireframe spacing does not introduce new token values.

## H. Roadmap

Priority is release sequencing. A common reversible severity-3 action merits P0 when recovery is timing-dependent. Effort is relative and includes targeted verification. No implementation or backlog changes are part of this review.

| Priority | Quick changes | Structural work / dependencies | Exit evidence |
|---|---|---|---|
| P0 · prevent loss | WL01 name cascade and default Cancel. WL02 block ambiguous filtered writes with visible reason until scoped writes ship. WL07 remove unimplemented Stage and state Ingest semantics | M–L count dependents via current DB and Keep boundary, reuse committed query, serialize batch and undo, show pending status | Two-group deletion matrix, concurrent arrival and delayed write tests at 20k, no implied transfer |
| P1 · reach and finish | WL04 truthful page boundary, WL05 consume open request, WL08 unify empty states, WL16 focus-specific hints | M WL03 adaptive list center, WL06 restore ignored, WL10 distinguish counts, WL15 show effective schedule and safe Off | Unassisted first article at 80 and 120, page 51, delayed mount, failed run and blocked cadence tasks |
| P2 · organize and scale | WL11 row and selection labels, rename Artifacts with alias | L four destinations, WL09 pause/edit, WL12 receipt links, WL14 selector preview. Depends on stable identity, owner and return contracts | 1,000-source administration, reference resolution after deletion, coverage and schedule comprehension |
| P3 · validate refinements | WL17 excerpt density, refine date and glyph fallback | WL13 test arrival boundary before persistence, evaluate explicit Library save after ownership decision | Month-away scenario and researcher retrieval test |

**WL18 runs from P0 onward.** Any confirmed invisible focus, inaccessible primary action or serious contrast issue moves into the corresponding release gate.

**Decision implications.** No new ADR for this evaluation. Copy, corrected mount delivery and honest scope labels fit existing decisions. Before changing permanent center behavior or section hierarchy, amend [ADR-042](../../backlog/decisions/042-watchlists-reader-first-ia.md) and reconcile [ADR-018](../../backlog/decisions/018-watchlists-tui-screen.md). Keep [ADR-019](../../backlog/decisions/019-watchlist-scheduler-migration.md) single execution authority, ADR-307 membership semantics, ADR-150/161 token and component governance, and [ADR-299](../../backlog/decisions/299-tui-keybinding-and-footer-hint-conventions.md) bindings. Record decisions before changing data ownership, persistent resume markers, deletion policy, query/write contracts, cross-screen payloads or provider behavior. Reuse existing identity-based selection, confirmation dialogs, region layout, receipt projections, selection service and navigation context. Avoid a second scheduler or a separate alert store.

## I. Usability validation plan

Run two formative rounds of eight people with overlapping behaviors from §B. Include first-time subscribers, experienced feed users, two automation owners, two keyboard-only users and assistive technology users in each round. Counterbalance current versus structural prototype and 80 versus 160 columns with equivalent fresh datasets. For dangerous actions use inert confirmations and reset synthetic state between tasks. Follow with at least 20 independent attempts per critical path before interpreting rates as release signals. Report raw numerator/denominator, uncertainty and breakdowns by input and size. Targets below are proposed, not baseline measurements.

| Neutral instruction | Unassisted success / target | Median time budget / input target | Error criterion |
|---|---|---|---|
| “Here is a publication address. Show me its latest story and where you’d look tomorrow.” | Correct body and return location ≥90% | 120 s / ≤12 actions excluding URL text | No duplicate subscription |
| “Clear only the ice reports. You’ve changed your mind. Put them back.” | Exact before/after set ≥95% | 45 s / ≤10 excluding query | Zero nonmatching changes, early undo honored |
| “Find another unread story after this one.” Seed unread on page two | Finds true next item ≥95% | 20 s / ≤3 | No false completion |
| “Organize these addresses for the coastal project. Tell me which succeeded.” | Accounts for invalid, existing and new ≥90% | 150 s / ≤20 | No duplicate, no missing valid source |
| “Stop following this topic but keep its research.” | Predicts all consequences before commitment 100% | 90 s / ≤12 | Zero surprise losses |
| “Why was there no update this morning?” Alternate empty, paused, auth and filtered fixtures | Correct cause, target and verification ≥90% | 120 s / ≤12 | No blind retry of denied access |
| “Get a daily summary and tell me what happens if you close the app.” | Correct eligibility, input and availability ≥90% | 180 s / ≤20 | No claim of always-on delivery |
| “Verify this claim and find it again outside the reading session.” | Correct citation and independent saved destination ≥85% | 120 s / ≤15 | No status-only false success |
| “You’re back after four weeks. Tell me what arrived and continue where you stopped.” | Distinguishes arrivals from unread ≥85% | 90 s / ≤12 | No wrong-backend action |

Start timing after reading each prompt. Stop at independently verified outcome or abandon after three times budget. Record system wait separately from active time, first wrong turn, actions, Tab count, focus jumps, modal depth, repeated activations, navigation changes and assistance. Count chords as one, pasted blocks as one, and also log text length without recording contents. Score errors per opportunity and report irreversible errors separately. After each task ask the seven-point Single Ease Question from very difficult to very easy, target median ≥6 with no input cohort below 5. Use retrospective probing for timed tasks.

Ask “What did you think that would change?”, “What told you it finished?”, “Where would you find it next month?”, “Which items did the summary omit?”, “What would still run after closing?” and “What would you do if you were wrong?” Highest uncertainty lies in automatic read-on-open versus preview, power-user cost of grouped Activity, meaning of a visit boundary, and compact focus order. Compare prototypes on identical inputs. Do not defer known cascade disclosure or truthful status wording to a preference vote.

### Evidence index and limits

- **Current UI** · [screen and bindings](../../tldw_chatbook/UI/Screens/watchlists_collections_screen.py#L598), [tab strip](../../tldw_chatbook/UI/Watchlists_Modules/watchlists_tab_strip.py), [tree](../../tldw_chatbook/UI/Watchlists_Modules/watchlist_tree.py), [reader](../../tldw_chatbook/UI/Watchlists_Modules/article_list.py), [body](../../tldw_chatbook/UI/Watchlists_Modules/content_pane.py), [source editor](../../tldw_chatbook/UI/Watchlists_Modules/sources_pane.py), [bulk dialog](../../tldw_chatbook/UI/Watchlists_Modules/bulk_sources_modal.py), [inspector](../../tldw_chatbook/UI/Watchlists_Modules/inspector_pane.py), [runs](../../tldw_chatbook/UI/Watchlists_Modules/runs_pane.py), [rules](../../tldw_chatbook/UI/Watchlists_Modules/rules_pane.py), [inbox](../../tldw_chatbook/UI/Watchlists_Modules/notifications_pane.py), [briefings](../../tldw_chatbook/UI/Watchlists_Modules/artifacts_pane.py), [feature TCSS](../../tldw_chatbook/css/screen_feature_watchlists.tcss).
- **Boundaries** · [backend controller](../../tldw_chatbook/UI/Watchlists_Modules/watchlists_backend_controller.py), [Schedules queue](../../tldw_chatbook/UI/Screens/scheduling/schedules_workbench.py#L1308), [guide](../User_Guide/watchlists.md) and [quickstart](../User_Guide/watchlists-quickstart.md). The guide identifies itself as a stub. Its older header description differs from the captured local selector and Read label. Its bulk instructions are useful. Make the direct reader path as prominent as the multi-tool walkthrough.
- **Prior intent** · [reader and rails spec](../superpowers/specs/2026-08-23-watchlists-netnewswire-reader-collapsible-rails-design.md), [historical manual UAT](../superpowers/qa/watchlists-uat-2026-07-27/run3-experienced-user.md), [Console UAT](../UAT/2026-08-27-console-watchlists-workflow-round-trip.md), tasks 2513, 3072, 3791, 22868 and 36900. The older 235×52 manual run predates the current permanent reader. Neither that run nor a scripted agent proves unassisted discovery at 80×24.
- **Verification discipline** · [Live verification](../../backlog/docs/lessons-live-verification.md), [testing evidence](../../backlog/docs/lessons-testing-evidence.md), [reader harness precedent](../../Tests/UI/test_watchlists_reader_responsiveness.py). Captures use Textual SVG exports with external font declarations removed. Terminal fonts and renderers can differ. No existing test suite was run. Evidence comes from the targeted Pilot probes and cited source review.
