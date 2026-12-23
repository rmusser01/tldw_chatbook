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

## Read, triage and keep articles

Open **1 Read** and press **Enter** on a story. Opening it marks it read. The
**>** marker shows which article has keyboard focus. If a refresh removes the
open article, the reader clears. It never opens a neighboring article for you.

On a narrow terminal, Read shows one thing at a time. **Esc** or **Back**
returns to the same row in the list. **Scope** shows feeds and Watchlists.
**Details** shows the Inspector. On a wide terminal both buttons show or hide
their pane.

- **a** marks the unread articles that match the current search, filter and
  scope, on every page. Articles that arrived after the list loaded are left
  alone. **u** undoes the latest batch in this session. Articles you have since
  ignored or marked as ingested are skipped, and the receipt counts them.
- **Space** opens the next unread article and continues onto the next page.
- **/** searches. If nothing matches, **Clear search** keeps the filter.
- **d** ignores an article. To get it back, choose the **Ignored** filter, open
  the article and choose **Restore open item to unread**.
- The **Arrivals** filter lists articles by when they reached you, starting
  with the last 30 days, so an old story that arrived late still appears. Enter
  a **YYYY-MM-DD** date to start at midnight UTC on that day, or submit a blank
  date to return to 30 days. Stories stay in publication order.

A star bookmarks an article inside its source. **Mark as ingested** changes its
status only. Neither makes a copy. **Save note** previews an excerpt and saves
it as a new local Library note. **Console** previews an excerpt and stages it
for your next message without sending anything. If either fails, the article is
unchanged.

**Activity** groups **3 Runs**, **4 Rules**, **5 Notifications** and
**7 Overview**. The number keys still open each one directly. A run lists its
saved counts against your current local rules. That comparison is not a record
of past alerts, which are in **Notifications**. The error rate counts articles
your filters removed as well as failures. **Open evidence** shows the run or
briefing behind a local notification.

Press **?** outside a text field for a quick reminder of the keys. **? Help** in
the header, or **F1**, opens the full list.

## Getting there

- Press **Ctrl+5**, click **⌃5 Watchlists** in the nav bar, or press
  **Ctrl+P** → "Tab Navigation: Switch to Watchlists".

## Adding sources and making a Watchlist

Press **n** from Read or choose **New source**. You can use **New Watchlist…**
and **Save Watchlist** without losing your draft. Check the destination
before saving. If the list disappeared, select a different one or explicitly
choose **Unassigned**. A feed can belong to several Watchlists.
**Feed checks** sets how often Chatbook checks that feed.
**Every 24h** here leaves the briefing schedule unchanged.
**Create** saves without contacting the feed. **Add and check** saves a local
source and starts its first check. Follow it in **3 Runs**.

**Edit row** changes a local source's name or check interval and keeps its
history. For a different address, add a new source. To stop checks, use
**Pause feed checks** in the Inspector.

Deleting a source removes it from every Watchlist, along with its articles,
runs and alert rules. The confirmation counts them first. To keep the history,
use **Remove** in the rail instead. Deleting a Watchlist keeps its sources but
deletes its schedule, briefings, scripts and audio. **Keep** or export anything
you need first.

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
**Briefing details** shows exact UTC times and item IDs. **Inputs used** there
lists the articles that briefing selected and which of them it cited.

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
