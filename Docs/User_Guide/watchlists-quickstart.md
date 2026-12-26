# Turn feeds into a scheduled Watchlist briefing

Press **Ctrl+5** to open **Watchlists**. Start with one public RSS or Atom
feed. Choose whether to write a summary now or schedule the first one.
The direct route works with agent tools off. If you prefer to ask an agent,
[use Console](#optional-console-workflow).

Click a button or use **Tab** and **Enter**. **Shift+Tab** moves back.
Open a list with **Enter**, use the arrow keys and press **Enter** to
choose. **F6** moves between panes. **F1** in **Briefings** explains timing.

## 1. Group your feeds

1. In an empty **Read** view choose **Set up a daily briefing**. If you
   already follow feeds, select **All sources**, open **Briefings** (**6**)
   and choose **Set up a daily briefing**. For a Watchlist that already
   has a schedule, select it and use **Edit schedule**. Setup uses **Local**. In server mode,
   choose **Switch to Local** in **Read** or **Switch to Local for setup**
   in **Briefings**. Server feeds stay on the server.
2. A Watchlist groups the feeds for one summary. If **Choose a Watchlist**
   appears, pick a saved name or **New Watchlist**. To create a new list,
   enter `Morning Brief` and choose **Create Watchlist**.
3. Choose **Add feed**. Enter a **Name** such as `City desk` and the feed
   **URL**. Choose the feed **Type** and check that **Watchlist** says
   **Morning Brief**. Use an address without passwords or keys. Choose
   **Create**. Repeat for another feed, or use **Link existing** for one
   you already follow.

On a short terminal, tab through the form to scroll. Focus **Watchlist**
to see the full name. If the destination disappears, choose another list
or explicitly choose **Unassigned**. An unassigned feed needs linking
before it can contribute to your briefing.

**Feed checks** sets how often Chatbook contacts the source. **Every 1h**
means hourly checks. **Sources → Next check** shows when it's due.
Your new briefing schedule stays **Off**.

**Use live example feeds…** is a separate option. **Set up and run**
checks real feeds now and starts a recurring Daily Brief that can use
paid quota. Choose **Cancel** to keep using your own feeds.

## 2. Check the feeds and review your options

If **Check now** appears, choose it to contact the listed feeds and wait
for the results. Recently checked feeds can go straight to review.
Use **Inspect Runs** if a check fails. The guide shows eligible items and
sample titles. Outside the guide, choose **Preview inputs** to see them.
Previewing uses the items already collected and makes no model request.

- **Stories available** — Check the titles and model. Writing saves text on
  this device. The provider may receive titles, links and excerpts and
  charge for processing them. Choose one of two paths.
  - **Choose a schedule** opens the timing review. Skip to step 3 to
    schedule your first summary without generating a sample.
  - **Generate once** writes now. **Saved** confirms how many stories
    the summary covers. Choose **Open latest** to read it and follow
    citations, or **Done** to leave setup. Writing once leaves a new
    list **Off**.
- **No new items** after a successful check — Choose **Finish for now**
  or **Schedule briefing** for future arrivals. A quiet attempt makes no
  model call and leaves earlier text intact.
- **Model unavailable** — Choose **Open Settings**, configure
  **Providers & Models** and press **Ctrl+5** to return. A saved briefing
  preset can override your saved chat defaults. Switching the model in an
  open conversation leaves these settings alone.

**Back** or **Escape** leaves saved feeds and the Watchlist in place.

## 3. Choose when to try again

**Choose a schedule** opens the editor directly. In **Briefings** for
**Morning Brief**, use **Schedule briefing** or **Edit schedule**. From
the citation table, **t** focuses that button and **Enter** opens it.
A briefing uses collected items. It doesn't trigger an extra feed check.

Open **Briefing schedule** and change **Off · On request only** to one
of the following options.

| Choose | What to expect |
|---|---|
| **Daily at a local time** | Enter **08:00**, open **Time zone** and type `los_angeles`. Choose `America/Los_Angeles`. Confirm before 08:00 to start today, or at or after 08:00 to start tomorrow. The time stays tied to that zone when you travel or generate manually. |
| **Rolling interval → Every 24 hours** | The next attempt is due 24 elapsed hours after the latest attempt or completion. Manual, empty and failed attempts count. With no previous attempt, confirming can start paid work immediately. The local hour can change with daylight saving. |

Check the Watchlist, feed coverage, model and **Next attempt**.
The next attempt stays above the buttons. Scroll the review for the
following attempt and the rules for late or missed attempts. If your
first summary covered all available items, you'll see **No new items**.
Choose **Schedule anyway** to write about future arrivals. With eligible
items, choose **Start briefing schedule** or **Save schedule**.
**Back** or **Escape** discards the draft. If asked to review a change,
check the updated timing before confirming again.

In this example, one summary already covered the available stories.
Automatic feed checks are off. **Sources → select feed → Check now**
collects new arrivals for the next 08:00 attempt.

![Morning Brief confirmation for 08:00 America/Los_Angeles after a one-story summary, with Schedule anyway for future arrivals](images/watchlists/briefing-preview.svg)

The receipt shows your saved choice and flags an unconfirmed reload.
Open **More briefing actions** for the scheduler acknowledgement.
Compare the saved receipts for [08:00 in Los Angeles](../UAT/2026-12-19-watchlists-follow-up/journeys/daily-manual-keys.md#saved-schedule)
and [every 24 hours](../UAT/2026-12-19-watchlists-follow-up/journeys/interval-manual-keys.md#saved-schedule).
A reload confirms the scheduler saw the change. **Last attempt** and
**Last text written** tell you what actually ran and produced text.

**Keep Chatbook open.** Both schedules run locally. Reopening at 11:00
after missing 08:00 allows one late attempt that day in the chosen zone.
Earlier days are skipped. A quiet or failed attempt uses that day's slot.
An overdue rolling schedule can run once on reopening and then counts
from that attempt. See [Scheduled briefings](watchlists.md#scheduled-briefings)
for clock changes and custom intervals.

## 4. Find, change or stop a briefing

- In **Watchlists** (**Ctrl+5**), look under **Morning Brief** in the
  **Read** navigation pane. **View schedule** appears before the first
  text arrives. **Open latest** appears once there's text to read. With
  navigation hidden, open **Briefings** (**6**). From **All sources**,
  choose a Watchlist by name. Use **More Watchlists** for the next page.
- In **Schedules** (**Ctrl+7**), choose **Manage briefings**, even if the
  task queue is empty. Choose **Morning Brief** if prompted. Use
  **Edit schedule** to review a new time and confirm the change.
  **Library Reports** in Schedules opens saved reports across Watchlists.
  Schedules write text. Optional audio can incur model and speech charges.
- In **Briefings**, choose **Turn off briefing** and confirm with the same
  button in the dialog. Look for **Off**. A run in progress may finish.
  History and feed checks stay in place.
- To pause a feed too, open **Sources** (**2**). Highlight the feed and
  press **Enter**, or click its name and expand the **Inspector** if
  it's closed. Choose **Pause feed checks**, review every Watchlist sharing the
  feed and confirm **Pause**. If the Inspector or button is hidden, try a 100×42 terminal
  and reopen the Inspector. [How to resume checks](watchlists.md#stop-or-pause).

## Troubleshooting

| What you see | What to do |
|---|---|
| Watchlists timed out before setup | Choose **Retry loading**. This reads your local lists again without checking feeds or calling a model. |
| Feed checks off | In **Sources** select a feed and choose **Check now**. **Last checked** shows the attempt. Select the Watchlist and return to **Briefings** (**6**) for **Last successful check**. To restore automatic checks, see [feed monitoring](watchlists.md#stop-or-pause). |
| No successful checks | Open **Activity**, then **Runs** (or press **3**), and [follow the recovery action](watchlists.md#recovering-a-failed-source-check). After fixing a problem, use **Check now**. |
| Some feeds failed | Retry after fixing them. To schedule with partial coverage, choose **Back**, select the Watchlist, press **6** and choose **Schedule briefing**. Review the coverage before choosing **Schedule anyway**. |
| Queued only | Queue items in **Read**, or choose **New arrivals**. |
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
