# Watchlists — Monitored sources, runs, alerts, and recovery

> **New to Watchlists?** Follow the
> [feed-to-scheduled-briefing quickstart](watchlists-quickstart.md) to check a feed,
> write once or schedule a daily time or rolling interval.

## Write your first briefing in Watchlists

1. Open **Watchlists** (**Ctrl+5**). In an empty **Read** view choose
   **Set up a daily briefing**. With existing feeds, select **All sources**
   and start setup in **Briefings** (**6**, formerly **Artifacts**).
   To change a saved schedule, select its Watchlist and use **Edit schedule**. In server mode,
   **Switch to Local for setup** leaves server feeds on the server.
2. If **Choose a Watchlist** appears, pick a saved name or **New Watchlist**.
   Name a new list when prompted. Use **Add feed** to save a source
   or **Link existing** to include one you already follow.
3. If **Check now** appears, use it to fetch stories. Recently checked
   feeds can go straight to review. Review the stories and model without
   making a model request. **Open Settings → Providers & Models** lets
   you configure a missing model. Return with **Ctrl+5**.
4. **Generate once** writes a summary and marks the selected stories
   covered. Choose **Open latest** to read it or **Done** to leave setup.
   For your first scheduled summary, use **Choose a schedule** on the
   ready preview. Manual and scheduled writing can use paid quota.

After a successful check with **No new items**, choose **Finish for now**
or open **Schedule briefing**. Review the timing and choose **Schedule
anyway** for future arrivals.
An empty selection makes no model call. **Back** or **Escape** keeps
saved feeds and Watchlists. Writing once leaves an unscheduled list **Off**.
See [Scheduled briefings](#scheduled-briefings) for the effects of manual
runs on an existing schedule.

## What this screen is for

Watchlists tracks monitored sources, their runs, alerts, and recovery. The
header shows "Watchlists | Monitored sources, runs, alerts, recovery". This screen was previously called "Subscriptions."

## Getting there

- Press **Ctrl+5**, click **⌃5 Watchlists** in the nav bar, or press
  **Ctrl+P** → "Tab Navigation: Switch to Watchlists".

## Adding sources and making a Watchlist

Press **n** from Read or choose **New source**. You can use **New Watchlist…**
and **Save Watchlist** without losing your draft. Check the destination
before choosing **Create**. If the list disappeared, select a different
one or explicitly choose **Unassigned**. A feed can belong to several
Watchlists. **Feed checks** sets how often Chatbook checks that feed.
**Every 24h** here leaves the briefing schedule unchanged.

In **Sources**, use **Add several…** for a
repeatable bulk pass. Bulk entry accepts one HTTP(S) URL per line, up to 50
nonblank lines, with one shared Type and optional Tags. **Validate and create**
keeps the draft visible and reports each URL in its original order as Created,
Existing, or Invalid. A validation or save failure never clears the draft.

When only part of a batch succeeds, the app pauses with exactly two choices:
**Continue with successful sources** or **Return to draft**. Continuing opens
**All Sources** with the successful source IDs selected; it does not silently
add them to a Watchlist. The **Next** choice either focuses the All Sources
table or focuses the enabled **Create Watchlist from selected…** action; it
never presses that action for you. Pressing the action creates the Watchlist
and its memberships atomically, after one name prompt. While an admitted batch
is being saved, Create, Cancel, and Escape wait for its result so a successful
write cannot be hidden behind a dismissed dialog.

If the list fails to refresh after saving, use **Retry refresh and continue**
to reload the saved sources without submitting them again.

Click a row to focus it and press **Enter** to inspect it. Click its checkbox
to select it. With focus in the Sources table, press **F1** for shortcuts.

- **Space** toggles the highlighted source and starts a range. In Read,
  **Space** still moves to the next unread item.
- **Shift+Up/Down** extends or contracts that range in the current visible
  order.
- **v** selects all currently visible filtered rows; press it again to clear
  only those visible rows.
- **x** clears every selection, including rows hidden by filters.

Selections follow source identities, not row positions, so sorting and
filtering do not move the selection to a different source. The status line
reports both the total selected count and how many are hidden by filters.
These shortcuts appear in Help and the command palette only while the Sources
table owns focus.

**Sources → Next check** shows when a local feed is due. Chatbook adds
the feed's interval to its last check, or to its creation time for an
unchecked feed. Server feeds show a dash. To see how fresh the stories
are, compare **Last successful check** in the briefing review with
**Next attempt**. An overdue or failed check can leave a briefing with
old items. Select the feed and use **Check now** to fetch it manually.
[See how to restart automatic checks](#stop-or-pause).

## Follow papers with Research Radar

1. Open **Ctrl+5 → Sources → New radar** with Local selected. From a local
   Research session, **Watch question** copies the current question into the
   same form. Server questions stay on the server.
2. Edit the query, choose any combination of arXiv, OpenAlex and Crossref, and set an initial lookback
   (1–3650 days), overlap (0–30 days, default 7), records per page (1–100, default 50) and check interval. Required terms must
   all appear in the title or abstract. Any excluded term removes the match.
   These comma-separated filters run locally and ignore case.
3. Pick a source label that can appear in schedules. Choose a Watchlist or
   name a new one. **Preview** sends the query and dates to each selected
   provider. Compare the provider query and date basis with the local reasons
   for including or excluding examples. A ranked snapshot has unknown completeness. Editing the form requires
   another preview. **Escape** cancels without creating a subscription.
4. **Save watch** enables repeated requests while the app and Watchlist
   scheduler are running. Use **Sources → Check now** to collect immediately.
   In **Sources**, select the watch and choose **Edit radar** to change the
   query, **Pause** or **Resume**. Pausing keeps history. Changes affect all
   lists that share the source. A changed search or overlap restarts the lookback.
   Changing just the interval or the records per page preserves progress.
5. To try a different search on a shared watch, choose **Create independent copy**.
   Select or name a destination list, preview the impact, then choose **Save copy**.
   The original stays in every linked list. The copy starts with no papers, progress,
   or feedback. Analysis stays off until you enable it for that copy.

Removing a Radar source from its last list pauses collection and turns off
analysis. Reattaching it keeps the earlier papers and decisions. Use **Resume**
to collect again, then enable analysis separately if you want model requests.
Removing one membership from a shared watch leaves the other lists running.

**Read** distinguishes a quiet check from incomplete coverage. Check **Runs**
for counts, provider errors, last completed date and next check. Each check
reads up to 10 pages per provider, pausing three seconds between pages.
**Check now** continues unfinished pages or missed windows. Runs shows the earliest retry time when
a provider asks for a delay. Without a usable hint, the first delay is 15
minutes for rate limits and one minute for temporary failures. Repeated
failures increase that delay up to one hour. Other providers can still
collect new dates. A rejected continuation gets one replay from page one.
At a permanent page limit, narrow the search or shorten the lookback.

If **Runs** reports unreadable progress, Radar sets aside only that provider's
saved position. Other providers can still collect new dates. Use **Check now**
or wait for the next scheduled check to replay the displayed lookback from
page one. Coverage stays incomplete until the replay succeeds. Earlier dates
outside that window remain unverified. The recovery day counts as a backfill
for trends, and existing reader items keep their history.

If your clock moves back across UTC midnight, Radar preserves the saved
position and waits for that date before checking the provider again. The
watch shows incomplete coverage while it waits. Radar treats progress as
unreadable if the window ends after its own check date, extends more than
one UTC day ahead, or cannot support the configured overlap and lookback.

**Checked** is when Radar checked the provider. **First seen** marks new
items collected in that check. Provider dates refer to arXiv submissions,
OpenAlex publication dates or Crossref deposits and revisions. Increasing
overlap revisits more days before the last completed date and can catch
late indexing. The default of 7 covers arXiv papers submitted before a weekend
and announced after it. Older arXiv and OpenAlex revisions can still be missed.

Each check reads up to 10 pages per provider and reads the overlap again. If
**Runs** keeps reporting that more pages remain, raise the records per page or
narrow the search.

Preview and collection check dates against both ends of the requested window.
Timestamps count on their UTC day. A year or month alone is eligible if it
overlaps the window. When the date is missing, Radar relies on the provider's
date filter. Neither case supplies an exact day for Runs. Malformed dates and
dates entirely outside the window leave that provider incomplete. Review
**Runs** and use **Check now** to retry. An old paper can qualify when its
Crossref deposit falls inside the window. Radar uses the deposit date and
time when available, then the deposit timestamp or supplied date parts.

Preview and collection check the same paper links and identifiers. A malformed
DOI or unsafe link leaves the whole provider page pending with
no examples. Other providers can finish. If the record is still malformed
after three checks, Radar skips it, collects the rest of the page and reports
incomplete coverage with the number skipped. While the overlap still includes
that record, later checks skip any malformed record at once. A page where every record is
malformed stays pending. An unreadable journal DOI on an arXiv paper is ignored. Resolver tracking parameters and
fragments do not change a DOI. A punctuation mark can belong to the DOI
itself, so check a trailing period if two papers look alike.

A short OpenAlex work ID and its full OpenAlex URL identify the same paper,
even without a DOI. If older records already point to different works, Radar
flags a conflict and keeps both reading histories. Dated arXiv results need
a versioned record link without a query or fragment.
Two versions of one arXiv paper count as a repeated work within one search
window. A later check can still collect a new version. Inconsistent totals or repeated records restart the affected
date window at page one. If that happens past the first page, the next check
covers half as many days, and later checks collect the rest. The last complete date stays unchanged until a
consistent replay finishes. Previously collected papers remain available.

For an identifier conflict, select the source's run and open **Radar analysis**.
Compare the stored and candidate DOIs, provider ID and version. This includes
older arXiv IDs that were shortened to the archive name. Verify the original
paper before relying on it. Review is read-only. Radar keeps the original
reader decisions and flags incomplete coverage while the conflict remains.

Collection uses no model. Optional **Briefings** use stored items on their
own schedule and can send source labels, queries, titles, links and abstracts
to the configured model. The research evidence section links each search
match to its items and flags incomplete coverage. A citation identifies
a selected item. Check the paper itself before relying on a claim.

When two watches find the same revision of the same work and version,
the briefing sends one excerpt of the revised abstract. A queued item leads
the group. The report keeps the individual item references and provider
links. Different revisions and notices remain separate. Each list keeps
its own briefing history.

When several numbered versions appear together, a paper without a version
number joins one of them only if its abstract matches that version alone.
Distinct abstracts keep their own excerpts. A title-only item can still
lead a group when the supplier of the abstract is unambiguous.

An empty briefing still records coverage in **Reports**. Look for the run
number beside an unchecked, late, failed or truncated provider. A quiet
check found no records. An empty curated queue can also mean that papers
are available but none were selected. Empty briefings use no model and
leave the previous selection watermark in place. Read and both kinds of
report check every provider in the saved watch. A missing provider receipt
counts as unchecked, even if the other providers finished. A missing check
time counts as late. Look in **Runs** for the last check and any gaps.

### Resume after recovery

Restoring a profile keeps its papers, watches and pending analysis jobs. Automatic
Radar checks, paper analysis and Radar briefings wait for local review. A normal
restart of an authorized installation needs no extra approval.

Both approvals apply even when the only new item is a revision or an editorial
notice. A mixed briefing waits as a whole. Your selection stays pending. You can
still generate a briefing from a selection containing only ordinary feeds.

1. In **Watchlists → Sources**, inspect each academic watch and its provider
   queries. Pause any watch you want to keep offline. **Edit radar → Preview** is a
   separate, explicit network request.
2. In **Runs → Radar analysis**, check the provider, model, daily limits and
   outstanding jobs. Disable analysis if you do not want paid calls. Review each
   list's briefing schedule and model separately.
3. In **Backup and restore → Restored profiles**, review the displayed recovery
   generation. Use **Approve settings** and **Approve subscriptions** only when
   ready. Each applies across the profiles in that recovery. Neither approves
   server sync. A changed analysis route still needs review in Radar analysis.
4. Use **Check now** or wait for a scheduled check. If the recovery generation
   changes, reopen Restored profiles and review it again.

### Follow an author, journal or institution

Choose **OpenAlex** alone, enter a topic, then type a name and use **Find author**,
**Find journal** or **Find institution**. Find sends the name to OpenAlex. Check
the returned ID against available affiliations, ORCID, ISSN, publisher or country.
Select the intended ID even if there is only one candidate. Clear the name and
selection to remove a restriction. You can also choose a publication type.

Preview checks the candidate IDs against each work. With both an author and an
institution selected, the affiliation must belong to that author. Leave the
institution empty to keep following a researcher who changes employers. Other
providers cannot apply those restrictions. The dialog explains which searches
are available only interactively and blocks incompatible combinations.

### Inspect versions and notices

Open a paper in **Read** and press **v** to see the discovery run and
its coverage. Read and Reports preserve the original match reasons and
evidence scope when you edit a watch. Older items can show unknown criteria.
**Escape** returns to the selected paper. Choose a record and **Open original**
to visit its URL. The history shows provider records, arXiv versions and explicit
links such as Crossref preprints, corrections and retractions. Reported
retractions stay visible above saved analysis. Each opening checks the
warning and the current card together. Reopen History to see later notices.
A correction or retraction hides the current card. Any earlier model output
is labeled unverified. Similar titles alone never link
papers. Radar can only report changes returned by the selected searches.
Older papers outside the date window may have newer notices that a query misses.

If a returned record no longer matches the watch, an explicit correction or
retraction can still warn about a known paper. A notice found by one watch
applies to the same paper in all your watches. Radar skips
ambiguous links and keeps excluded paper text out of the reading list.
**Current input** identifies the record supplying the title and abstract.
It can differ from the discovery record when another provider fills in an
abstract. Review the changed input before authorizing fresh analysis.

**Abstract unavailable** means a provider omitted the text. History keeps
the last observed abstract and its original source. When the supplying
record loses its abstract, Radar withholds its findings and pauses analysis
of that input. The gap and the return of unchanged text create no revision
alert. An unchanged completed analysis becomes available again without a
new charge. A different abstract produces a revision, and explicit
corrections and retractions still apply.

### Enable optional analysis

Select a local academic run in **Runs → Radar analysis**. Review the configured
model and daily limits. **Enable / update** authorizes sending stored and future
paper titles and available abstracts from that source to this model. The choice
applies across Watchlists sharing the source. Review a changed model before
enabling it. Collection and scheduled briefings have independent controls.

While Chatbook runs, the worker checks for work once a minute, one request at
a time. It reserves a conservative token estimate and projected USD cost before
each attempt. Unknown pricing blocks the call. The daily allowance resets at
midnight UTC. These limits use catalog estimates and cannot guarantee a provider's
final invoice.

Radar checks your current limits and today's usage again just before sending.
Lowering a limit can stop a queued request even if you keep the same model.
Disabling analysis or failing the final restore check before sending uses
no budget or retry attempt. `/emergency-stop` in Console holds paper analysis
the same way: nothing is sent or charged, the summary shows **blocked by
emergency stop**, and work resumes within a minute of
`/emergency-stop clear`. Once the model call starts, the estimate counts
even if the call fails or you cancel it. After three transport failures,
**Retry** authorizes a new attempt cycle within the remaining allowance.
Each attempt sends one request, without automatic resends. For a model that
always reasons, Radar asks for the least reasoning and reserves a larger
reply, so fewer papers fit in the same allowance.

Automatic analysis skips papers with blocking notices, including corrections,
retractions and superseded versions. A notice found before dispatch releases
the unused reservation. If it arrives while the model is running, the request
still counts against the allowance and Radar discards its result. Earlier
completed analysis remains in history. The usual approval rules still apply
to changed inputs.

**Unusable** means the model returned malformed output. It produces no card
and does not count as a completion. Choose **Retry** for another paid attempt
on the same input, up to three attempts in total. The queue shows how many
are eligible and how many reached that limit. After three different papers in
a row return malformed output, Radar turns analysis off for that watch. Change
the model, or choose **Enable / update** to try again. A valid answer with missing
fields still shows **Unknown**. If only some quotations match, only those
passages appear. Discovery and briefings can continue without a card.

If the title, abstract or analysis prompt changes, the previous result can
become **stale**. In **Runs → Radar analysis**, check the route, daily limits
and stale count. **Approve revisions** enables that route and admits up to 50
new or revised inputs. A new revision can incur a charge. **Retry** retries
unsuccessful jobs. Removing and reattaching the last list leaves an unusable
response blocked until you choose **Retry**. Earlier attempts still count
toward the limit and daily budget. An unchanged completed input keeps its
original result.

**Pending** includes eligible papers beyond the 50-job admission batch.
**Unadmitted** counts papers still waiting for a slot in the queue. The oldest
age covers admitted jobs. Arrivals and completions cover the last 60 minutes.
Retries keep their original arrival time. For example, with six completions,
two arrivals and eight remaining jobs, the estimate is two hours. Drain time
stays unknown without an hour of history, when the queue is blocked, or when
arrivals equal or exceed completions. **Disable** cancels pending work and discards
late responses. A request already sent may still be billed. Previous results
remain available under **Read → v**. Verify model output against the original.

### Read an evidence card

Select a paper in **Read** and press **v**. A finished card shows the input
scope, then passages for the question, method, sample, findings and limitations.
The numbers in brackets give the start and end character positions in the
named section, counting from zero and excluding the end. **Open cited paper**
opens the selected record, even when its history also lists another version
or a retraction. Check any warning before using the paper.

The model sees up to 500 title characters and 5,000 abstract characters.
A finding needs a complete sentence that can be located only once in the
available body text. Radar withholds title matches, cropped quotations,
repeated passages and findings that touch the cutoff of a longer abstract.
Other verified fields remain available. The same check applies when you
reopen or export a report and when you draft a note. Previously accepted
notes stay unchanged.

A matching quotation establishes where the text occurs. The model can still
misclassify it. Missing or unverifiable fields show **Unknown**. Inference and
opportunity are model suggestions. Older unstructured results are labeled
unverified. Briefings can include ready passages with their item references.
They skip missing cards and never start analysis.

In **Reports**, read model interpretation separately from **Exact quotations**.
Each quotation shows the item, provider version when known, input fingerprint
prefix, section and character range. Match the item in **Read** and press **v**
to inspect its history. An item reference alone does not verify a sentence.
Changing models leaves earlier quotations linked to their original analysis
while the input and access remain valid. If a paper changes, is removed,
or leaves the list, the original reference can
show **Verification unavailable**. Older reports have no retroactive bindings.

Lines marked **Model |** are literal text. A heading or link on those lines
is part of the model response. Older reports with mixed prose and evidence
show the original body as unverified text. Radar checks passage access again
when you save a Markdown export.

At 80 columns, use **Tab** to reach **New radar** in Sources. In Read,
if the list is collapsed, focus the Feed Items grip and press **Enter** to
open it. Select the paper and press **v** for discovery coverage and evidence.
**Escape** returns to the selected row.

**Read → v** also shows provider retrieval times, links and fingerprints.
Records predating the upgrade can have unknown fingerprints. A revised
abstract generates one reader event per watch even when two providers
report the same change under different titles. Both records remain in history.
Whitespace, link and title cleanup leave
your reading decision intact. Check the earlier and later text in history.

A correction, retraction or newer numbered version can disqualify a finding
even if the notice falls outside the briefing window. If evidence changes
during generation, Radar withholds the generated conclusions. Opening an
older report shows current warnings above its original text.
This includes changes to any source behind a shared revision excerpt.
Reopening or exporting a report identifies the affected item even if the
provider changed its abstract without changing the version number.

### Explore and rank a watch

1. Choose a local academic run in **Runs → Radar analysis → Explore papers
   and trends**. This works with analysis disabled. The question starts with
   your saved query. Edit it and choose **Rank by terms** to try another
   question locally. **Previous** from the first result jumps to the bottom.
2. Use **Toggle seed** on an example paper. Scores explain matching terms and
   the closest selected example. **Use local semantics** optionally fits a
   local text model for this view. If scikit-learn or enough usable text is
   unavailable, term ranking stays active. No hosted embedding service is used.
3. Choose **Relevant**, **Irrelevant** or **Already known**. The paper stays
   selected as its position changes. Relevant and irrelevant votes also
   influence unrated papers with shared terms. **Undo vote** removes the
   current judgment. Confirm **Clear all votes for this source** to reset
   feedback while keeping seeds. Toggle seeds off for a pure keyword baseline.
   Choices persist locally across lists sharing this watch. They leave read
   status, briefing selection and other watches alone.
4. Review suggested terms or choose an available OpenAlex reference and use
   **Open citation**. Only references collected with the updated watch are
   available, up to 25 per record. To change collection, open **Sources →
   Edit radar**, preview the revised search and save it. Exclusions apply
   before scoring. All remaining discoveries are available regardless of score.

### Compare topics

Enter up to five comma-separated words or phrases and choose **Compare weeks**.
The report compares three seven-day periods through yesterday UTC. Each
fraction counts distinct papers first discovered by this watch that match the
topic in the original title or abstract, over all distinct discoveries in that
period. Later revisions leave those matches and examples unchanged. Papers
without a discovery receipt still count toward the total. The report labels
the topic counts as partial and withholds comparisons when evidence is missing.
The dates describe when this watch discovered each work. Select a matching paper by topic and day to open it.

The report shows the latest change in paper count and each period's share.
It withholds comparisons for missing checks, backfills, scope changes or fewer
than five works in any period. Relative change requires at least three hits in
the previous period. A topic emerging from zero can still show raw counts and
corpus shares. Convergence requires both rising joint share and a rising
fraction of either topic's papers that contain both. The app records daily
coverage from the upgrade onward. A new watch may need three full weeks after
its initial backfill before comparisons are available.

### Review papers with Library

Radar reads the quoted findings, abstract, source version and notices together.
If the evidence changes during retrieval, Radar withholds the comparison.
Reopen it to review the latest evidence before accepting a note addition.

Select an academic run in **Runs → Radar analysis → Review papers with Library**.
Use **Space** to select up to 12 papers. You can compare stored titles and
abstracts even when automatic analysis is disabled.

1. Choose a named **Local** Research workspace. The list includes attached
   notes and media allowed by local policy and the workspace's retrieval
   scope. An explicitly empty scope gives no results. If the list is empty,
   check membership and retrieval selection in Research.
2. Select up to 12 Library items, review the displayed processing destination
   and choose **Allow and compare locally**. Closing the dialog without that
   action leaves the Library bodies unread. This comparison uses on-device
   term matching (TF-IDF) over the first 12,000 characters of each selection.
   It makes no cloud or chat request.
3. Check the cited excerpts. **Overlap** means shared wording. **Possible
   novelty** identifies abstract sentences without matching terms in the
   selected excerpts. **Missing evidence** describes the limits. A missing
   match cannot establish that a finding is new. If local retrieval fails,
   the dialog reports that novelty is unknown.

Radar searches the whole authorized chunk before choosing the text to
show. Each excerpt gives character offsets in the selected source. Long
paper sentences retain their qualifiers. If the 5,000-character abstract
limit cuts off the last statement, Radar withholds it. Open the original
from **Read** to check the missing context.

Changing selections clears the comparison. While it is visible, the dialog
rechecks access and evidence every five seconds and before reuse. Reopen
review after a workspace, account or permission change. Library excerpts
stay out of paper judgments, briefing prompts and proposed additions.

#### Review a candidate contradiction or replication

Choose exactly two distinct papers in the same watch and select **Review
pair**. This step needs no Library selection. Read the cited method, sample
and outcome on each card. Compare the intervention in the quoted questions.
A sample of 40 adults can be comparable to 80 adults. Two samples of 40
without a population description are insufficient. Radar requires matching
methods, population descriptions, intervention context and endpoint before
it compares directions such as “Recall improved” and “Recall declined”.
The automatic check recognizes a limited set of English question and outcome
forms. Ambiguous or negated results stay uncertain. Different endpoints or
missing intervention context make a pair incomparable.

Check the full descriptions of the method, population and intervention.
For example, “adults” alone could hide a difference between young and older
adults, and “randomized trial” could be part of “nonrandomized trial”.
Incomplete or ambiguous labels prevent a comparison suggestion.

A finding must identify a single complete sentence in the abstract. If the
model omitted a qualification or the sentence occurs more than once, inspect
the source context in **Review pair**. Earlier decisions require fresh review
under the updated comparison rules.

Choose **Confirm** or **Dismiss** after inspecting the evidence. Select the
same two papers in either order to revisit your decision. A new briefing
that includes both papers labels the candidate or reviewed judgment. An
editorial correction, changed evidence or revised comparison rule invalidates the earlier judgment.
Published briefings remain historical snapshots.

#### Update a synthesis note

After a local comparison, choose an existing destination note in the same
workspace and select **Preview additions**. Review the additions grouped by
question, original links and hypotheses. A correction proposes a warning
instead of repeating the earlier finding. Gap prompts count readable selected
excerpts sharing words with the finding. Shared wording does not imply
agreement, and a missing match cannot establish novelty. Human-confirmed
comparisons appear as separate selectable judgments when both papers are
current and selected. The preview omits private excerpts. Only approved
additions, including any overlap counts they show, enter the destination note.

Use **Space** to choose individual additions and **Append selected** to save
them. **Discard draft** leaves the note unchanged. If another edit intervenes,
compare again and review the new draft. Existing note text stays in place.
Keep the short Radar reference on each addition so subsequent drafts can
skip it. Removing a watched paper leaves previously accepted note text intact.

## Checking a source while a check is already running

One check of a given page runs at a time. If you press **Check now** for a
source whose page is already being checked — usually because a scheduled
check of it is mid-flight — the app does not run a second, duplicate check
of the same page: your run completes immediately without touching the
network, the toast says the check was skipped because one is already
running, and the running check's result appears in the Runs section the
next time the screen refreshes.
The skipped run stays honest in the Runs section too: its detail line
counts the page under "skipped (check already running)" rather than
reading like a clean check that found nothing. Different sources are
unaffected — they check concurrently, exactly as before.

## Recovering a failed source check

Select a failed run to see a short failure reason and its **Next** action. The
app keeps request addresses, response bodies, credentials, and internal error
details out of this view. Older run records that predate classified failures
show a generic failure and ask you to review the source configuration.

| Failure | What to do | Re-run unchanged? |
|---|---|---|
| Access denied | Check whether the source permits automated access. | No |
| Authentication required | Check the source credentials and authentication settings. | No |
| Rate limited | Wait for the source's stated delay, when one is available. | Yes |
| Invalid feed | Check the source address and feed format. | No |
| Connection failure | Re-run when the network or source is available. | Yes |
| Temporary server error | Re-run later. | Yes |
| Blocked by network safety policy | Choose a public HTTP(S) source allowed by the network safety policy. | No |

The **Re-run source** action is available for a failed run only when the
recorded outcome says the same input can be retried. For authentication,
access, invalid-feed, and policy failures, make the stated configuration or
content change first and then use **Check now**.

## Feeds at a private address

The network safety policy fetches a source at a private address — a NAS,
an intranet server, `localhost` — only when you typed that address into
this screen yourself, with **New source** or **Add several…**. Such a
source needs no further setup. Every other source must resolve to a public
address, and so must anything a feed links to.

A source made by an earlier version of the app, or brought in by an OPML or
bundle import, does not count as typed in. If its address is private, its
checks now fail, and the failed run shows "Failure: The source was blocked
by the network safety policy." and "Next: Choose a public HTTP(S) source
allowed by the network safety policy." For a feed you trust, do this instead:
Watchlists cannot change a source's address, so list its host in
`config.toml`, then restart the app (an edit made while the app is running
may not be noticed until it restarts):

```toml
[web_security]
allowed_hosts = ["nas.home.arpa", "192.168.1.20"]
```

Write each host as it appears in the source's address, without the scheme,
port or path. An IPv6 address goes in without its square brackets:
`fd00::5`, not `[fd00::5]`. There are no wildcards, and a listed name does
not cover its subdomains.

A listed host is never checked at all. Whatever address a network gives
that name is fetched, for every fetch the app makes — that source's checks,
and also a link in any feed, a redirect, or a Dreams story that points at
it — and a cloud-metadata address is no longer refused for it. On a hotel,
airport or VPN network, a bare name such as `nas`, a `.local` name or a
private address such as `192.168.1.20` can belong to someone else's
machine, which is exactly the risky case. List only hosts you trust.

## Review a first briefing

Select a local Watchlist and open **Briefings**. If the list has no sources,
choose **Add feed** or **Link existing**. For an unchecked feed, **Check now**
contacts the named sources. For failed checks, **Inspect Runs** shows the
source history. If only some checks succeeded, review the partial coverage
before generating.

**Preview inputs** shows sample titles and how many stories fit, without
fetching or calling a model. **New arrivals** starts with the past seven
days. **Queued first** gives your picks priority before filling the remaining
space with new arrivals. **Queued only** uses uncovered picks from **Read**
regardless of age and leaves your automatic coverage unchanged.
A successful check can find nothing new. You can wait for new items or
confirm a schedule for future arrivals.

Review the provider and model before pressing **Generate briefing**. A preset
can override the saved default. The active chat does not select this model.
Titles, links, excerpts and changes may leave your device and use paid quota.
**Open Settings** lets you repair missing setup. Return with **Ctrl+5**.

**Use live example feeds…** in empty **Read** offers a recurring Daily
Brief. **Set up and run** checks Hacker News, BBC World News and Ars
Technica now, sets hourly checks and schedules writing every 24 hours.
Review the model and recurring charges before confirming. With voice
profiles, the first run can also use a second model call and speech
synthesis. **Cancel** or **Escape** leaves setup unchanged. **Dismiss**
hides the invitation on future visits.
If you already have an unscheduled list called Daily Brief, use its
**Schedule briefing** control or rename it before setting up example feeds.

## Read and recover a briefing

**Reload history** reads saved attempts without contacting a provider.
If a saved result cannot be loaded, reload to look up that same result.
After a failure, check the diagnosis and date above the last readable
briefing. **Generate again** asks for confirmation before another attempt
that could use quota. A quiet attempt leaves the last written text intact.

Select a completed row. Press **Tab** to reach the scrollable text, then
**Tab** to reach its citations. Press **Enter** on an available citation
to open the item in **Read**. Choose **Briefings** or press **6** to
return to that citation. Press **t** to focus the schedule button and
**Enter** to open the editor, or click the button directly.
**Briefing details** shows exact UTC times and item IDs.

The schedule writes text. For optional audio, select a completed briefing,
choose a speaker **Preset** or create one in **Presets…**, then expand
**Audio options**.
**Create audio script** can use model quota. Speech synthesis requires
a voice profile per speaker and may cost extra.

## Exporting briefings and podcast feeds

The **Briefings** section holds saved text, cast scripts and audio.
Open **More briefing actions** for export, Keep and feed controls.

- **Export** saves the selected briefing as a Markdown file. It is enabled
  once you have selected a briefing that has finished generating — a
  finished briefing that isn't selected, or nothing selected at all, leaves
  the button disabled.
- **Export Feed** writes a **podcast feed directory**: a `feed.xml` plus a
  copy of every finished audio episode in the watchlist. It is enabled once
  at least one episode exists.

If some episodes cannot be exported — a file has been moved or deleted
since it was synthesized — the rest are still written and the app tells you
how many of how many succeeded, and why the others were skipped.

### Listening to an exported feed

The exported folder is self-contained: `feed.xml` refers to the audio files
beside it by name, never by absolute path, so you can copy, sync, or zip the
whole directory and it keeps working on another machine.

Some podcast clients accept a local folder or a `file://` URL directly. For
clients that require HTTP, the Briefings toolbar has two more buttons next
to Export Feed:

- **Serve Feed** starts a small, built-in server for the directory you most
  recently exported, and shows a toast with the URL to point your podcast
  client at (e.g. `http://127.0.0.1:54231/feed.xml`). It is disabled until
  you have exported a feed, and disabled again while a feed is already
  being served.
- **Stop Serving** stops it. Switching away from Watchlists, or closing the
  app, also stops it — serving never outlives the screen it started on.

This is unrelated to the app's `[web_server]` setting: that runs the whole
chatbook UI in a browser instead of your terminal, and it has no way to
serve a directory you choose at all. If you would rather not use the
built-in server, serving the folder yourself works exactly as before — from
a terminal, in the exported directory:

```bash
python3 -m http.server 8000
```

Then point the client at `http://localhost:8000/feed.xml` (or your machine's
LAN address, if the client runs on another device). Stop the server with
Ctrl+C when you are done.

#### Security posture

The built-in Serve Feed server is opt-in and session-only: nothing is ever
served until you press **Serve Feed**, and it stops the moment you press
**Stop Serving**, switch away from Watchlists, or close the app — it never
starts on its own, and no setting can make it start on its own.

- **No authentication.** Anyone who can reach the served address can read
  every file in the exported directory **and every subdirectory beneath
  it** — serving is recursive, not limited to `feed.xml` and the episodes
  next to it — for as long as it is running. The toast that appears when
  you press Serve Feed states this every time, not just here. Point Serve
  Feed at a dedicated export folder, not a general-purpose directory like
  your home folder, for exactly this reason: everything under whatever
  folder you export into becomes reachable while serving is on.
- **No directory browsing.** The server refuses to render a listing of the
  served folder (or any subfolder) — only a file whose exact name a client
  already knows (from `feed.xml`, or a URL you typed yourself) is
  fetchable. This narrows the exposure above; it does not remove it, since
  every filename in the tree is still fetchable if it is known.
- **Loopback by default.** The server binds `127.0.0.1` (this machine
  only) unless you change `bind` under `[briefings_feed_server]` in
  `config.toml` to something wider (e.g. `0.0.0.0`, to reach it from
  another device on your network). A blank or otherwise invalid `bind`
  value can never silently widen this — it falls back to `127.0.0.1`
  instead — and whenever the server does end up bound to a non-loopback
  address, a warning is logged and the Serve Feed toast says so plainly.
  Only widen this if you understand that doing so removes the one thing
  standing between "only this machine" and "anyone who can reach it" —
  there is still no authentication either way. Note that a wildcard IPv6
  bind (`::`) is usually dual-stack: it accepts plain IPv4 connections as
  well, so the reachable surface can be wider than the address suggests.
- **Confined to the exported directory.** The server refuses (with a plain
  404) any request that would read a file outside the directory you
  exported to, including through a symlink planted inside it that points
  elsewhere on disk.
- **One directory at a time.** Serve Feed refuses (naming the URL already
  in use) rather than switching directories out from under a client that
  might still be connected. Press Stop Serving first to serve a different
  export.

## Scheduled briefings

Press **Ctrl+5**, select a local Watchlist and open **6 Briefings**.
Choose **Schedule briefing** or **Edit schedule**. In guided setup,
**Choose a schedule** opens the same editor. New lists start with
**Off · On request only**. Open **Briefing schedule** to choose a time.

- **Daily at a local time** uses a 24-hour time such as **08:00**. Open
  the time zone picker and type to find a name such as **America/Los_Angeles**.
  That zone stays fixed when you travel. The first attempt is the next
  future slot. Generating a briefing manually leaves that time in place.
- **Rolling interval → Every 24 hours** counts elapsed time from the
  latest attempt or completion. Manual, empty and failed attempts count.
  With no previous attempt, confirming can start paid work immediately.
  You can also choose **Every 12 hours**, **Every 7 days**, **Custom hours**,
  **Custom days** or **Custom seconds**. Use whole units from one hour
  to 31 days. Check the value when switching units.

For example, after an 08:00 Saturday attempt in Los Angeles, the spring
clock change puts the next daily attempt at 08:00 Sunday and the next
24-hour attempt at 09:00. A missing local minute moves to the first
available minute that day. A repeated time runs once at its first
occurrence. An entirely skipped date has no attempt.

Review the feeds, last check, model, possible provider charges, text
destination and upcoming attempts. Check at least one feed successfully
and configure a working model first. Choose **Start briefing schedule**
or **Save schedule** to confirm. If the preview warns about partial
coverage, a quiet feed or missing picks, review it before choosing
**Schedule anyway**. **Back** and **Escape** discard draft changes. While a
save runs they wait, and **Ctrl+Q** says the schedule is still saving; press
it again once the save finishes to quit. Pressed again before that, it asks
**Quit while still working?** (**Wait** keeps the dialog; if the schedule
saved in the meantime, the dialog then closes as usual). Each save starts
over: its first **Ctrl+Q** says the schedule is still saving again.

### When to expect a result

Chatbook must be open and scheduling enabled. On reopening, a missed
daily attempt can still run once that same local day. Earlier dates are
skipped. An empty or failed daily attempt uses that day's slot. A rolling
schedule can run once on reopening if overdue, then counts from that
attempt or completion. Feed checks run separately. If every feed is
unchecked or failing, check the feeds before expecting a briefing.

The save receipt shows whether the schedule is active. Open **More
briefing actions** for the scheduler acknowledgement.
If it stopped or reload is unconfirmed, the choice remains saved. Check
**F4 Settings → Domain Defaults → Schedules** for the app-wide switch
(`[scheduling] briefing_schedules_enabled`, enabled by default).

Open **Schedules** (**Ctrl+7**) and choose **Manage briefings**. Pick a
Watchlist if several have schedules. In **Watchlists → Read**, the list
shows **View schedule** until a summary exists. **Open latest** shows
the most recent written text even when a later attempt was empty or
failed. If the navigation pane is hidden, press **6** and choose the list
from **All sources**. Look for **Last text written** and **Next attempt**.

**Library Reports** in Schedules shows reports across Watchlists. A live
report shows the same briefing. Scheduled completions also try to save a
**Kept** copy that survives Watchlist deletion. For a manual result, use
**More briefing actions → Keep** to make that copy.

### Stop or pause

To stop writing for one Watchlist, open **Briefings** and choose
**Turn off briefing**. Confirm **Turn off briefing** and check for **Off**.
This works even with scheduled briefings disabled in Settings. A run
already in progress may finish. Saved text, presets, sources and
automatic feed checks stay in place.

Pausing automatic checks for a local feed affects **all** its Watchlists.

1. Open **Sources** (**2**). Tab to the table, highlight the feed with
   the arrow keys and press **Enter**. Or click the feed name and open
   the **Inspector** with the right-edge arrow if it's collapsed.
2. Click **Pause feed checks** or tab to it and press **Enter**. If the
   Inspector or button is hidden, try a 100×42 terminal and reopen the Inspector.
3. Review **Affected Watchlists**. The dialog starts on **Cancel**.
   Tab to **Pause** and press **Enter**, or click **Pause**. A check in
   progress may finish. Saved items and briefing schedules stay in place.

Use **Resume feed checks → Resume** to reverse a manual pause. If repeated
failures caused an automatic pause, fix the problem first, then use **Resume**.
If automatic checks are off for the whole app, use **Check now** for each
feed you want to refresh. To restore automatic checks app-wide, set
`watchlist_checks_enabled = true` under `[scheduling]` in `config.toml`
and restart Chatbook.

## Console-driven feed-to-briefing workflow

The [optional Console workflow](watchlists-quickstart.md#optional-console-workflow)
requires **Full agent tools**. Check each approval card for the intended
Watchlist and schedule. You can request a daily time with a named time zone
or a rolling interval. **Accepted** means work is pending. Ask for the
final status of each receipt before deciding whether to retry.

## Console agents and external MCP

The Console can drive the same local Watchlists workflow through approved
tool calls: create sources and collections, start source checks or briefing
generation, follow durable operation receipts, and read a completed briefing
with its ordered source/item provenance on the user's behalf. These tools use
domain services rather than driving the Textual controls, so the Watchlists
screen does not need to be mounted.

External MCP is deliberately narrower. With an operator-recorded permission it
may read bounded source, collection, operation, and briefing-receipt metadata;
it cannot receive item evidence or full briefing Markdown and cannot invoke
Watchlists mutations or network/model work. Settings remains the owner of
global permission and scheduling gates.
