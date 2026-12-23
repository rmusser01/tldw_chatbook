# Turn feeds into a scheduled Watchlist briefing

Press **Ctrl+5** to open **Watchlists**. Start with one public RSS or Atom
feed. You'll write a first summary, then choose whether to repeat it.
The direct route works with agent tools off. If you prefer to ask an agent,
[use Console](#optional-console-workflow).

## 1. Group your feeds

1. In an empty **Read** view choose **Set up a daily briefing**. If you
   already follow feeds, press **6** for **Briefings** and start there.
   Setup uses **Local**. In server mode, choose **Switch to Local** in
   **Read** or **Switch to Local for setup** in **Briefings**. Server
   feeds stay on the server.
2. Enter `Morning Brief` and choose **Create Watchlist**, or choose an
   existing Watchlist. A Watchlist groups the feeds for one summary.
3. Choose **Add feed**. Enter a **Name** such as `City desk` and the feed
   **URL**. Choose the feed **Type** and check that **Watchlist** says
   **Morning Brief**. Use an address without passwords or keys. Choose
   **Create**. Repeat for another feed, or use **Link existing** for one
   you already follow.

**Check this feed every** controls how often Chatbook contacts that source.
**Sources → Next check** shows when it's due. Even if you choose 24 hours
here, the new Watchlist's briefing schedule stays **Off**.

## 2. Check the feeds and write once

If **Check now** appears, choose it to contact the listed feeds and wait
for the results. Recently checked feeds can go straight to review.
Use **Inspect Runs** if a check fails. The guide shows eligible items and
sample titles. Outside the guide, choose **Preview inputs** to see them.
Previewing uses the items already collected and makes no model request.

- **Headlines available** — Review the provider and model. Choose
  **Generate first briefing** (**Generate briefing** on a list with history)
  to send selected titles, links and excerpts to that provider. This can
  use paid quota. When the summary finishes, choose **Open latest** to
  read the saved text and citations.
  The items are now covered, so generating again may find nothing new.
- **No new items after a successful check** — Choose **Finish for now**,
  or schedule future attempts below. A quiet attempt writes no text.
- **Model unavailable** — Choose **Open Settings**, configure
  **Providers & Models** and press **Ctrl+5** to return. A saved briefing
  preset can override your saved chat defaults. Switching the model in an
  open conversation leaves these settings alone.

You can stop here. **Back** or **Escape** leaves saved feeds and the
Watchlist in place. Generating once leaves recurrence unchanged.

## 3. Choose when to try again

In **Morning Brief → Briefings**, choose **Schedule briefing**. For an
existing schedule use **Edit schedule**. A briefing uses collected items.
It doesn't trigger an extra feed check.

| Choose | What to expect |
|---|---|
| **Daily at a local time** | Enter **08:00**, open **Time zone** and type `America/Los_Angeles`. Choose the matching zone. Confirm before 08:00 to start today, or at or after 08:00 to start tomorrow. The time stays tied to that zone when you travel or generate manually. |
| **Rolling interval → Every 24 hours** | The next attempt is due 24 elapsed hours after the latest attempt or completion. Manual, empty and failed attempts count. With no previous attempt, the review shows **First attempt now**. The local hour can change with daylight saving. |

Check the Watchlist, feed coverage, model and **Next attempt**. If your
first summary covered all available items, you'll see **No new items**.
Choose **Schedule anyway** to write about future arrivals. With eligible
items, choose **Start briefing schedule** or **Save schedule**.
**Back** or **Escape** discards the draft. If asked to review a change,
check the updated timing before confirming again.

The receipt shows the saved choice and whether the scheduler reloaded.
Compare the [two example receipts](../UAT/2026-12-16-watchlists-first-briefing.md).
A reload confirms the scheduler saw the change. **Last attempt** and
**Last text written** tell you what actually ran and produced text.

**Keep Chatbook open.** Both schedules run locally. Reopening at 11:00
after missing 08:00 allows one late attempt that day in the chosen zone.
Earlier days are skipped. A quiet or failed attempt uses that day's slot.
An overdue rolling schedule can run once on reopening and then counts
from that attempt. See [Scheduled briefings](watchlists.md#scheduled-briefings)
for clock changes and custom intervals.

## 4. Find, change or stop a briefing

- Press **Ctrl+7** and choose **Manage briefings**, even if the task queue
  is empty. Pick **Morning Brief** if prompted. In **Briefings**, choose
  **Open latest** for the last written text or **Edit schedule** to change
  the timing.
- Choose **Library Reports** in Schedules to browse briefings across
  Watchlists. Scheduled runs produce text. Creating audio is a separate
  step with possible model and speech charges.
- In **Briefings**, choose **Turn off briefing** and confirm. A run already
  in progress may finish. History and feed checks stay in place. To pause
  a feed too, choose **Pause feed checks** in its inspector and review
  every Watchlist that shares it.

## Troubleshooting

| What you see | What to do |
|---|---|
| Watchlists timed out before setup | Choose **Retry loading**. This reads your local lists again without checking feeds or calling a model. |
| No successful checks | Open **Runs** and [follow the recovery action](watchlists.md#recovering-a-failed-source-check). After fixing a problem, use **Check now**. |
| Some feeds failed | Retry after fixing them. To schedule with partial coverage, choose **Back**, select the Watchlist, press **6** and choose **Schedule briefing**. Review the coverage before choosing **Schedule anyway**. |
| Queued picks only | Queue items in **Read**, or choose automatic selection. |
| Saved text won't load | **Reload history** reads saved results without another model call. After a generation failure, correct the cause before confirming **Generate again**. |
| Schedule saved but inactive | Check **F4 Settings → Domain Defaults → Schedules**. **Enable scheduled briefings** applies to all stored schedules. If the scheduler stopped, restart Chatbook. Check the model and the latest successful feed check. |
| Time zone unavailable | Repair the time zone data or choose a rolling interval. You can still turn the briefing off. |

## Optional Console workflow

Use this route for a new list, or ask about your existing **Morning Brief**
by name to avoid creating it twice. Use **Local** Watchlists and a
[configured model](First_Run_Setup.md). Enable **Full agent tools** under
**Settings → Tools & MCP → Servers → built-in row → Tool gates**
(`[tools] full_agent_tools_enabled = true`). The
[light tool surface](console/agent-runs-and-tools.md#what-plain-chat-offers--the-light-tool-surface)
omits the Watchlists tools.

Open **Console** with **Ctrl+2**. Replace the example URLs before sending.

```text
Create a local Watchlist named "Morning Brief" from these feeds:
https://example.com/news.xml
https://example.org/updates.atom

Check every source. Follow every operation receipt to a terminal status.
If checks succeed, generate a briefing and follow its receipt to completion.
Schedule the briefing every 24 hours. Show me the saved schedule, then list,
open and summarize the completed briefing.
```

For a fixed schedule, replace “every 24 hours” with “daily at 08:00 in
America/Los_Angeles”. Review each `~~ Approval Required ~~` card and allow
only the intended operation. Check the target, addresses and timing.
Source checks access the network. Generating and summarizing can use
paid model quota.

1. `watchlists_create_sources` and `watchlists_create_collection` save the
   feeds and Watchlist.
2. `watchlists_check_sources` and `watchlists_generate_briefing` can return
   **Accepted** while work is pending. Ask the agent to follow each ID with
   `watchlists_get_operation_status` until it finishes. Avoid repeating
   a pending operation.
3. For `watchlists_set_briefing_schedule`, check for `every_24_hours` or
   `daily_local` with `time_of_day` and `timezone`. Verify the receipt in
   **Ctrl+5 → Morning Brief → Briefings**.
4. `watchlists_list_briefings` and `watchlists_get_briefing` return a
   bounded view. If truncated, ask for the remaining citation pages or
   open **Briefings** to read or export the full text.

![Console showing completed check receipts and a briefing summary on a disposable profile](images/watchlists/console-workflow-complete.svg)

This Console example uses scripted replies. External MCP clients have
[more limited access](mcp.md#watchlists-privacy-boundary).
