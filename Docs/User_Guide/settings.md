# Settings — Saved defaults for providers, appearance, storage, and app behavior.

To connect a model, press **F4** to open Settings and choose **Providers & Models**. To walk through setup again, choose **Diagnostics** ▸ **Run Setup Wizard**. [First-run setup](First_Run_Setup.md) · [Provider settings](#core--providers--models)

## What this screen is for

Settings edits **saved defaults**. It is not a control room: nothing here starts
a run, drives a chat, or manages a live agent — those stay on
[Console](console.md) and ACP. MCP servers, tools, and permissions are the one
exception: they are managed in place in the **[Tools & MCP](mcp.md)** category
(**Ctrl+9** opens it). Reach for it to point the app at a provider
and model, pick its default voice, change how it looks, move where your
databases live, create workspaces, or repair a broken configuration.

Learn this before anything else: **five save models coexist here**, and every
category tells you which one it is using. The **State banner** pinned to the top
of the middle pane leads with a badge naming the model, so read the badge before
you change anything. Some pages need you to press **s**; some save the moment
you touch them; some are read-only and point you elsewhere.

## Getting there

- **Press F4 from anywhere** — it works even while a text field has focus.
  Settings is the eleventh of the seventeen nav bar destinations: the first
  eight carry **Ctrl+digit** keys (Ctrl+6 and Ctrl+9 stay bound to Library ▸
  Artifacts and Settings ▸ Tools & MCP, which have no nav label), and the
  remaining nine continue onto the function-key row from its left end —
  **F2**, **F3**, **F4**, **F5**, **F7**, **F8**, **F9**, **F10**, **F11** (F6 is
  reserved for pane cycling) — the nav bar labels say so ("F2 Lab", "F3 Logs",
  "F4 Settings", "F5 Research", "F7 Meetings", "F8 Plugins", "F9 Kanban",
  "F10 Writing", "F11 Calendar").
- **Click "F4 Settings" in the nav bar.** On a narrow window a "More ▾"
  button appears at the right edge and opens a menu listing every
  destination — pick "F4 Settings" there; when everything fits, no button
  shows. Once Settings opens, the strip scrolls so the highlighted
  "F4 Settings" tab stays visible (task-4024).
- **Ctrl+P** → "Tab Navigation: Switch to Settings", or "Settings &
  Preferences: Open Settings Tab". Typing **stats** also surfaces the Settings
  entry, because "stats" is one of this screen's legacy route names — but the
  similarly-named "Settings & Preferences: Show Database Stats" opens the
  separate Statistics screen, not Settings.
- Other screens deep-link in with a category preselected — e.g. the app's own
  pointer, "Settings ▸ Diagnostics ▸ Run setup wizard."

## Layout tour

![Settings overview](images/settings/overview.svg)

| Region | What it shows |
|---|---|
| **Header line** | "Settings \| Global preferences, appearance, storage, and app behavior \| Local". |
| **Plugins button** | "Plugins — installation and marketplaces", under the header line. It opens the Plugins screen (**F8**). |
| **Mode strip** | "Mode: \<category\>" — on Overview only, it adds "\| Runtime controls are in Tools & MCP and ACP". |
| **‹ Categories** (70 columns or fewer) | On a window 70 columns wide or narrower, Settings shows one pane at a time: the open category, with **‹ Categories** above it (**< Categories** in ASCII glyph mode), or the category rail at the full width. **‹ Categories** shows the rail with the open category's row focused; choosing a row (**Enter** or a click) opens that category and puts focus on **‹ Categories** (on **Theme**, on its theme list, as at any width). While the open category is shown, Tab from the navigation bar lands on **‹ Categories**, and **/** shows the rail with its filter focused. The Scope Inspector is hidden at these widths, as at every width below 127 columns. |
| **Category rail** (left, untitled) | A filter box ("Filter categories (/)"), a status line, then group headings — **Core**, **Interface**, **Data & Privacy**, **Troubleshooting**, **Expert** — with one row per category. The sixth heading is a button, "Domain Defaults ▸ (12)": that group is **collapsed by default** — click it (▸ becomes ▾) to show its twelve rows; it opens itself while you are on one of them or while the filter has text. A row is marked **>** when it is the one you are on, **(view)** when the page is read-only, and **\*** when it holds unsaved changes. The row with keyboard focus also shows a thick bar at its left edge, in the theme's primary text colour. |
| **Detail pane** (middle, untitled) | The category's page, with the **State banner** pinned above it; everything below the banner scrolls. |
| **Scope Inspector** (right) | Who owns this setting and what saving it touches. Pinned at the top: "Selected category: \<title\>", "Unsaved changes" or "No unsaved changes", a one-line guided-action hint, the **Save (s)** and **Revert (r)** buttons (only on the **Draft — save with s** categories and Network — Overview shows **Open Theme picker** instead), and the note "Local-only: saves write your config file." Below: field guides, then the "Boundary" note (where this page's responsibility ends) ahead of the ownership rows: "Runtime owner", "Writes allowed", "Owns", and "Recovery", one after another with no blank line between them (Providers & Models has no "Owns" row: each field's config key is in its **config key** disclosure). "▼ more — scroll the inspector" appears when there is more below, "▲ more above — scroll the inspector" when the rest is above, and "▲ more above · ▼ more below" for both. Focusing a field scrolls the inspector no further than it takes to show that field's whole Focused field guide, heading included, so the sections above it (on Providers & Models, **Applies to** and **Next new chat will use**) stay in view when they fit; resizing the window or a **Revert** does the same, so the inspector starts at its top or at a heading, never in the middle of a section. Widening the window never narrows the detail pane. Up to 100 columns the detail pane takes all the room beside the category rail; from there it keeps 64 columns while the inspector waits for room: the inspector is hidden below 127 columns (the extra columns stay empty), appears at 127 at its 21-column minimum, and takes each further column until it is 36 columns wide at 142. From 142 columns the inspector is at least 36 columns (below about 186 columns the detail pane gives up the width) and the detail pane grows again. Below 127 columns Settings uses its compact layout, as it does at 100 columns: besides hiding the inspector it hides the category filter's help and status lines, stacks field labels above their controls (Providers & Models, Network, Console Behavior, Storage, Appearance and Splash Screen), cuts the Theme picker's preview card to its two anchor rows, and shows Web Search's in-pane **Save all search settings** and **Revert search changes** buttons. |
| **Footer** | This category's live shortcut hints (see [Keyboard & commands](#keyboard--commands)). |

Moving around: **click** a rail row, or **Tab** from the nav bar to drop focus
into the rail at **Overview**, then **j**/**k** or **↑**/**↓** to move and
**Enter** to open; Tab again walks into the detail pane's fields. **/** focuses
the filter from anywhere; its status line reads "No filter | / focus category
search", "Filter: \<text\> | N matches | Enter opens \<Category\> (\<Group\>)"
(singular "1 match" for a lone hit; when your text named a **setting**, the
target becomes "\<Category\> › \<Field\> (\<Group\>)" — e.g. "reduce motion"
promises "Appearance › Reduce motion (Interface)" — and with more than one
match a "| Next: \<second match with its scope\>" segment disambiguates, so
"theme" shows both the Theme category and Appearance's Theme setting), or
"Filter: \<text\> | 0 matches | Esc clears". **Enter** jumps to the top match
and clears the filter — landing focus **on the matched setting** when your text
named one (typing a category's own name just opens the category); **Esc** just
clears it. The filter knows every rendered setting's visible label, on every
category. Console Behavior's **Global fallback defaults** rows share their
labels with Providers & Models' **Model defaults**, which a bare label such as
"temperature" lands on; add "fallback", as in "fallback temperature", to land
on the Console Behavior row. Some pages also
carry jump buttons: **Open Providers & Models** and **Open Advanced Config** on
Privacy & Security, five guided-path chips on Advanced Config, **Open Theme
editor** on Overview, and **Open Theme** (which lands on the Theme picker) on
Appearance.

A category's pane can take a moment to build, and keys and clicks still work
meanwhile. Opening a category puts focus on its rail row once the pane is
ready, and a pane that rebuilds in place (Workspaces' **Show archived**, or a
click on a workspace row) puts focus back on the control you were using, or
on the category's rail row when that control is gone; in both cases, if you
moved focus yourself in the meantime (**/**, or a click), it stays where you
put it.

## Features & controls

### How saving works — five models, eight badges

![A draft category with unsaved changes](images/settings/console-draft.svg)

The State banner reads "State: \<badge\> | \<what saving affects\>". Unsaved
edits keep the badge and add a count. A **Draft — save with s** category with
nothing unsaved reads "State: No changes · edits save with s | …" instead, as
the Scope Inspector's "No unsaved changes" does. Above, Console Behavior has one edited
field, so it reads "State: Draft — save with s · 1 unsaved · revert with r |
Changes affect global Console fallbacks after save." and the Scope
Inspector's buttons lose their "— no changes" suffix. The count is the number
of fields that differ from their saved values: it goes up as you edit and down
when you set a field back by hand.

| Badge | What it means | Categories |
|---|---|---|
| **Draft — save with s** | Edits are held as a draft; press **s** (or **Save (s)**) to write them. | Providers & Models, Web Search, Speech & TTS, Appearance, Console Behavior, Hooks, Storage, Privacy & Security, [RAG](settings/rag.md) |
| **Pending — save with s** | The TLS trust edit waits for **s**; **r** discards it after asking. As with a draft, the rail marks it with **\***, the banner counts it ("State: Pending — save with s · 1 unsaved · revert with r \| …"), switching categories or leaving Settings keeps it, and quitting asks about it. The page opens on the saved mode. When the saved value is not a usable one (a CA file that moved or cannot be read), a line above names it and **Certificate verification** reads "Choose a mode"; picking any mode is an edit. | Network |
| **Draft — save/revert below** | Drafted, but the panel has its own **Save** and **Revert**. | Image Gen |
| **Auto-saved** | Written as you make each change; nothing to save. | Splash Screen |
| **Applies immediately** | Each action takes effect at once; no draft to save or revert. On Theme, **Use** / **Try** / **Revert** and, for your own themes, **Rename** / **Delete** / **Export** act at once from the picker, and **Save** / **Save as…** in the editor (behind **Clone** / **New** / **Edit**) store a theme file. | [My Profile](settings/personal-context-profile.md), Theme, Agents, Schedules |
| **Immediate actions** | Each action saves as you take it, with no category draft. On Tools & MCP, tool gates and permissions save as you change them; adding or editing a server opens a form that keeps your edits until its **Save** (or **Save and connect**), and **Cancel** discards them. An edit form's credential actions (add slot, set or clear a secret, delete a slot) apply as you press them, so **Cancel** does not undo them. The category list names the same save model. | Workspaces, Tool Profiles, Tools & MCP, Dreams, Guardian |
| **Per-item Save/Reset** | Each item saves and resets on its own, inside its editor. | Internal Prompts |
| **Validate, then Save** | Save stays blocked until the current text validates. | Advanced Config |
| **Read-only** | Nothing on the page changes anything; a view-only Domain Defaults page names the destination that owns it, and its category list status names the same save model. | Overview, Diagnostics, About, and the six view-only Domain Defaults pages |

On the **Draft — save with s** categories an edit turns the banner into
"State: Draft — save with s · 2 unsaved · revert with r | \<what saving
affects\>". Providers & Models leaves out "revert with r", because its scope
fills the row; Speech & TTS shows its leave rule in place of the scope;
Image Gen and Video Gen keep "Draft — save/revert below"; Advanced Config
reads "State: Validate, then Save · 1 unsaved | Draft kept when you leave; use
raw editor controls.". Switching categories keeps the draft: no dialog warns
you when you leave a category or the screen with unsaved edits — the **\*** in
the rail is how you find it again, and **F1** help on the **Draft — save with
s** categories (but Speech & TTS) and on Network, Image Gen and Video Gen says so;
on Advanced Config its State line does. The count is of fields, not stored keys: on Image Gen, **Clear** on
SwarmUI's token also removes its older `api_key` spelling and counts once. (Exceptions: switching the
active RAG profile prompts — see [RAG defaults](settings/rag.md); leaving
Speech & TTS with edits raises its own save/discard dialog instead of keeping
the draft — see that section and Quirks; and the Theme editor asks **Stay**,
**Discard**, or **Save** when you switch category or leave Settings with
unsaved edits — see [Interface — Theme](#interface--theme).) Quitting is different: **Ctrl+Q**
on Settings with unsaved changes asks "Quit and discard unsaved Settings
changes?" and names the categories that hold them; **Keep editing** stays,
**Discard and quit** quits (with unsaved theme edits too, the theme's own
Save / Discard / Stay prompt asks after it). Quitting from another screen
asks the same question about a draft you left in Settings; there **Keep
editing** takes you back to Settings, draft and all, or, when you quit from
an open dialog, leaves you in that dialog. A draft that fails
validation keeps its badge and count and names the problem — "State: Draft —
save with s · 1 unsaved | Needs correction: \<the problem\>" — and Save stays
blocked; with nothing pending, the buttons read **Save (s) — no changes** and
**Revert (r) — no changes**. Saving is always local: nothing leaves your machine
unless you explicitly run a network action, such as Manual sync from Overview
or **Test saved settings** in Web Search.

A backup of this installation fails while any Settings category holds an unsaved
edit, not only the one you are on. That includes text in a field that saves on
**Enter** or by its own button (a Dreams model, a workspace name, an agent
definition), a Custom ID typed in the model picker, models ticked but not added
to the model list, and a theme colour that is not valid yet. It also fails while
a Settings save is still running, or while a dialog with fields or a My Profile
record editor is open. The backup screen then says **Failed: capturing** and
names the work ("Unsaved work: Settings."): nothing waits, and the backup is not
tried again. Save or discard the edit, or close the dialog, and start a new
backup. In the same cases **Continue in recovery mode** does not start either;
it names the unsaved work and asks you to save or discard it first. Search and
filter boxes never count.

### Web Search: first setup and additional backends

Open **F4 → Web Search** under **Core**, or filter categories by a provider
name such as Brave, Serper, or SearXNG.

1. Choose **Default search backend**. Basic and deep search use this saved
   preference; a per-search override remains temporary. Selecting a default
   also opens that backend's fields.
2. Enter the required API key, IDs, or SearX instance URL. Saved secrets stay
   hidden: an empty replacement field keeps the saved key. **Clear local…**
   stages removal. The source line identifies environment variables, which
   take precedence over local values and are not removed by Clear.
3. **Save (s)** writes all staged Web Search changes together. At compact
   terminal sizes (below 127 columns), scroll to **Save all search settings**. While typing in an
   input, Tab out before using the single-letter shortcut. **Revert (r)** asks
   before discarding the category's draft. Provider and category switching keep
   drafts, including masked replacements. Leaving and reopening Settings also
   preserves **Configure backend** and an in-progress save. Reopen Web Search
   to see its saved or failed result; a failed write keeps the draft. If the
   result says **Saved to disk**, restart the app before searching: the file was
   written, but runtime refresh failed.
4. Read the local setup status, then choose **Test saved settings**. The test
   sends **tldw chatbook** to the configured backend and may use API quota. It
   does not generate an AI answer. Save or revert all Web Search edits before
   testing. A successful test applies only to that saved setup; edits or
   navigation invalidate the displayed result. Request retries can extend the
   test duration. If you leave while a test is running, it finishes in the
   background and its result is discarded. A second test remains unavailable
   until the earlier request finishes.

For experienced users, **Configure backend** prepares any of the ten
integrations without changing the default. Incomplete setups can be saved;
the page continues to identify missing requirements. No automatic provider
fallback occurs. A successful save does not prove authentication or quota.

A saved key that is still encrypted (encryption was turned off with the key
left encrypted, or the config was copied from a profile that uses encryption)
is never sent. Its source line reads "Saved API key is still encrypted —
re-enter or clear it." (once a replacement or clear is staged, just "Saved API
key is still encrypted."), the setup status reads "Setup incomplete: Saved API
key for Serper is still encrypted — re-enter or clear it." (with that
backend's name), **Test saved settings** stays unavailable, and the default
backend line warns the same way. Enter the key again, or use **Clear local…**
and save. An environment variable for that backend still takes precedence.

DuckDuckGo needs the `websearch` optional dependencies and no API key.
SearX/SearXNG needs an instance that permits JSON searches; local and LAN
endpoints are supported. Bing is retained for legacy configuration but its
retired API cannot pass setup. Google Custom Search is restricted to existing
customers, and the current Kagi integration uses its deprecated v0 API. The
page links to each backend's setup guide and displays these restrictions.

### The category map

| Group | Category | What it configures | Save model |
|---|---|---|---|
| Core | **Overview** (view) | Readiness, storage, privacy, Console behavior, diagnostics. | Read-only |
| Core | **Providers & Models** | Default provider, model, and readiness shared with Console. | Draft — save with s |
| Core | **Web Search** | Shared basic/deep search default, backend credentials, local setup checks, and explicit saved-settings test. | Draft — save with s |
| Core | **Speech & TTS** | Application-wide TTS provider, model, voice, format, speed, and per-provider setup. | Draft — save with s (leave prompts) |
| Interface | **Appearance** | Density and visual defaults shared with the app shell, plus a read-only theme row that links to the Theme picker. | Draft — save with s |
| Interface | **Theme** | A filterable picker of every theme (yours, shipped, built-in) with live preview, Use/Try/Revert, Edit/Rename/Delete/Export for your own, and an editor behind Clone/New/Edit. | Applies immediately |
| Interface | **Splash Screen** | Startup splash card selection, defaults, and preview gallery. | Auto-saved |
| Interface | **Console Behavior** | Rail presentation, composer behavior, and chat-flow defaults. | Draft — save with s |
| Data & Privacy | **Storage** | Config path, local databases, and file locations. | Draft — save with s |
| Data & Privacy | **Workspaces** | Create, rename, archive, and bind folders for agent file tools. | Immediate actions |
| Data & Privacy | **Tool Profiles** | Import, export, review, bind, and remove portable tool permission profiles (Tool Packs). | Immediate actions |
| Data & Privacy | **My Profile** → [own page](settings/personal-context-profile.md) | Personal and workspace context, interviews, agent proposals, authority, export, and removal. | Applies immediately |
| Data & Privacy | **Privacy & Security** | Secrets, encryption, redaction, local privacy boundaries, and the raw CLI host-access gate. | Draft — save with s |
| Data & Privacy | **Network** | TLS trust for outbound API traffic (corporate DPI networks). | Pending — save with s |
| Troubleshooting | **Diagnostics** (view) | Config validation, logs, and troubleshooting signals. | Read-only |
| Troubleshooting | **About** (view) | Version, license, and project links. | Read-only |
| Troubleshooting | **Agents** | Named sub-agent definitions the Console supervisor can spawn. | Applies immediately |
| Expert | **Hooks** | Console lifecycle commands and one-time permission review. | Draft — save with s |
| Expert | **Internal Prompts** | The system prompts the app uses internally (RAG, web search, agents, summarization, more). | Per-item Save/Reset |
| Expert | **Advanced Config** | Raw TOML view and expert configuration editing. | Validate, then Save |
| Domain Defaults | **RAG** → [own page](settings/rag.md) | Source search, retrieval, citations, snippets, and Console evidence defaults. | Draft — save with s |
| Domain Defaults | **Image Gen** | Image generation backend defaults for SwarmUI, OpenRouter, and other backend models. | Draft — save/revert below |
| Domain Defaults | six **(view)** pages | Defaults owned by another destination — [table below](#domain-defaults--the-six-view-only-pages). | Read-only |

### Core — Overview

Overview leads with configuration readiness, the last connection test (its
leading row, then its Endpoint row, so it says whether the endpoint was
reached), storage/privacy, and sync status. Its Configuration row names the
saved provider and model a new Console chat opens on (your default model, or,
when that is blank, the provider's own model), and its "Status:" is the same
readiness word that chat shows, test results included: after a refused test
it reads "Not ready · refused :9199", never "Ready". A test run elsewhere
(the Console, Switch model, Chat settings) updates it while Overview is on
screen. Unsaved Providers & Models edits never stand in for the saved pair:
the row names them after it, for example "OpenAI / gpt-4.1; Status: Ready ·
not tested; Unsaved draft: OpenAI / gpt-4.1-mini", or, when the edits leave
the provider and model as saved (a Temperature change), "…; Unsaved
Providers & Models edits". **Open Providers & Models**, **Open Storage**,
and **Open Privacy & Security** take you to the corresponding settings. Use
**Tab** to reach each action; the detail pane scrolls to the focused control,
and paired actions stack at compact widths.

**Advanced / Diagnostics** holds server, workspace, handoff and manual-sync
details. **Where changes happen** explains which destination owns each change.
**Backup & Restore** opens the separate backup workflow.

| Button | What it does |
|---|---|
| **Switch Source / Server** | Opens **Switch Runtime Source** with the server URL, masked API token, and connection and activation controls. **Set up manual sync (server can read synced data)** starts unchecked. Check it in the Default workspace to enroll with a compatible server when you choose **Activate Server**. Setup sends no Notes or Chat content. A saved token that is still encrypted is never filled in or sent: the token field starts empty with "Saved API key is still encrypted — enter a new one to replace it, or leave this empty to keep it." under it. Type a token to replace the saved one. If you leave the field empty, **Activate Server** keeps the saved token exactly as it is and changes only the server URL, so a token that a later unlock can read is not lost. |
| **Review and recover sync…** | Compare competing changes or retry one enrolled library. Research components and Reading List bookmarks have separate retry controls. |
| **Preview manual sync** | Shows how many Database Notes are on this device, how many are in Trash and how many changes are waiting. The preview works from local storage. |
| **Enable Notes sync** | Checks the selected home and links this device’s Database Notes to the account’s personal library. Choose it on each device you want to sync. |
| **Start automatic Notes sync** | On this device, send and receive Database Notes after startup and every minute while Chatbook is open in Server mode in the Default workspace. Check the last automatic result in sync details. |
| **Stop automatic Notes sync** | Stop future background runs on this device. An active run may finish. Manual sync and confirmed permanent deletions remain enabled. |
| **Sync Notes now** | Sends pending Database Notes and receives new server changes after confirmation. Run it again if Settings reports more work. |
| **Enable Chat sync** | Link saved personal conversations and messages to the selected home. You can do this without enabling Notes. |
| **Sync Chat now** | Send and receive saved Chat history once after confirmation. |
| **Start automatic Chat sync** | On this device, check for changes after startup and every minute while Chatbook is open in Server mode in the Default workspace. The confirmation names attached files if you included them. |
| **Stop automatic Chat sync** | Stop future automatic Chat transfers. A running transfer may finish. You can still use **Sync Chat now**. |
| **Include Chat attachments** | Add saved images and files to Chat sync. If automatic Chat sync was on, start it again to approve the expanded selection. |
| **Enable Media file sync** | Select this device’s Library Media records and managed original files separately from Chat. |
| **Sync Media files now** | Send and receive verified Media records and files once. |
| **Start automatic Media sync** | Check for changes after startup and every minute while Chatbook is open in Server mode in the Default workspace. This includes existing files and future imports. |
| **Stop automatic Media sync** | Stop future Media runs on this device. An active transfer may finish. Chat and manual Media transfers remain available. |
| **Prepare Notes organization** | Sets up the separate folder and keyword sync workflow on compatible homes and opens adoption review when needed. |
| **Run manual sync** | Applies the enrolled changes on other supported profiles after confirmation. |
| **Automatic Reading List sync…** | Check the selected data and start or stop [automatic Reading List sync](../Development/Reading-List-sync.md#automatic-reading-list-sync) on this device. Reopen for the last result. If you add Reading List content later, stop and start again to approve the change. |
| **Automatic personal collection sync…** | After enabling **Personal collections…**, start or stop [recurring exchange](../Development/Personal-collections-sync.md#automatic-personal-collection-sync) on this device or check its latest result. Linked items have separate controls. |
| **Automatic prompt sync…** | After enabling **Prompts and recipes…**, start or stop [automatic exchange](../Development/Prompt-Library-sync.md#automatic-prompt-sync) for saved prompts and recipes, including Trash. Reopen to check the latest result. |
| **Automatic Research sync…** | Review your [selected Research categories](../Development/Owned-workspace-sync.md#automatic-research-sync), start or stop recurring exchange on this device, or see the last check. Adding a category requires fresh approval. |
| **Owned workspaces…** | Enable or sync names, descriptions and archive state for workspaces you own on the selected home, including those you share. [Workspace sync](../Development/Owned-workspace-sync.md) |
| **Review workspace changes…** | Compare independent edits or inspect a workspace held after a name collision or server deletion. |

Open **Switch Source / Server** in the Default workspace and enroll with your personal home using **Set up manual sync**. For recurring personal Chat transfers, choose **Enable Chat sync** and then **Start automatic Chat sync** on each device. The server can read synced history. While you work in Local mode, saved changes wait until you switch back to the enrolled server. A deleted message stays on the other side until its Undo window closes. Undo cancels that deletion. Check **Last automatic Chat run** in sync details for results and review requests. Research workspace Chat has its own controls.

For files, first enable blob transfer and managed storage on the home. On each device, choose **Include Chat attachments** and **Start automatic Chat sync** to exchange saved images and attached files. Choose **Enable Media file sync** and **Start automatic Media sync** for Library originals. Chatbook uses managed copies acquired at import. A saved path or URL alone cannot supply the file. Check **Last automatic Media run** for missing originals or items awaiting review.

Use **Local → Library → Notes** to create or edit Database Notes on this device. Switch back to the enrolled Server to let automatic sync pick up your changes or run **Sync Notes now**. If Settings reports that the home’s deletion ledger is unavailable, its operator must recover that ledger before sync can resume. [Database Notes on a home server](library/notes.md#sync-database-notes-with-a-home-server)

#### If Start automatic Media sync is missing

Choose **Preview manual sync** on the selected home in the Default workspace. Look for **Media file sync** and its details. If a connection failed or a reply was lost, check that the intended account and library are still selected. Choose **Enable Media file sync** again if offered. If the library or account has changed, verify which one you want before granting access.

Once Media file sync shows **Enabled**, **Automatic Media sync** stays **Off** until you choose **Start automatic Media sync** and confirm. Each device needs its own approvals. Chat attachments have separate controls.

#### Resolve a sync conflict

In **Settings → Overview**, choose **Review and recover sync…** under Sync. Choose Notes, Chat, Media, Reading List, personal collections, prompts and recipes, or Research workspaces. For Research, choose the affected component. Changes to an owned shared workspace can reach its collaborators.

1. Choose **Compare pending changes…**. This can contact your home. Notes checks for confirmed permanent deletions first. Press **Esc** to leave a comparison unresolved.
2. Read both copies. Keeping the device version can publish it to other devices. Choosing the home version can replace the local record and its managed file. For unrelated Notes with a matching ID, keep both when offered. Identical Notes can be linked.
3. Reopen the same library and choose **Retry sync…** to confirm an exchange, or wait for its next automatic run. Repeat for remaining conflicts. Retry keeps the existing enrollment and attachment permissions.

If a version changed during review, compare again. If a request may already have reached the home, retry it before deciding. Missing history, unsupported changes to individual Chat messages and some linked or deleted records can keep sync paused. After a server rollback, recover the current home history and the independent Notes deletion ledger before retrying. Do not re-enroll to bypass a hold.

### Core — Providers & Models

The biggest page, and where to start.

| Group | What's in it |
|---|---|
| **Connect** | One row per fact, each with a **Source** word and a one-line help. **Provider** is one row and one Tab stop: it shows the chosen provider (Source word **new-chat default** for the saved one, **edited \*** until you save another, **not set** when none is saved; when a link from another screen opens this form on a provider that is not your saved default, the row reads **not the default** — Save does not write it yet — and **edited \*** once you change the model, API key, Env var or Endpoint, because Save then makes that provider the default; an edit such as **Sign in with**, **API mode** or a model default is saved for that provider and leaves your default alone), and typing in it filters the list that opens under it by display name or ID (Up/Down move, **Enter** chooses or a click on a row does, and a name or ID typed in full is highlighted first, so **OpenAI** then **Enter** is OpenAI, not Azure OpenAI; a legacy alias is highlighted first only by its full name, so **mistral** then **Enter** is Mistral AI even while you are on the alias; short of a full name, a provider whose name or ID *starts* with what you typed is highlighted ahead of one that only contains it, so **llama** then **Enter** is llama.cpp, not Ollama Cloud listed above it, and the provider you are on is preferred when it starts that way too; the chosen name is then selected, so the next key filters afresh; **Esc** keeps the current provider and leaves the field, so **s**, **r** and **t** work next). The list leads with **Configured** providers (a key saved in config or set in your shell, or an endpoint you changed), then Cloud and Local, with Custom & legacy aliases last; at rest the row's help counts them, as in "3 of 60 configured · listed first" (or "none of 60 configured yet"). It uses the display names Console shows — **Google Gemini**, **Mistral AI**, **Custom OpenAI-compatible**; legacy aliases say so, as in **llama.cpp (legacy alias)**, and stay selectable — and ends with **Enter provider ID**, which opens **Manual** for a custom key. For **Anthropic** a **Sign in with** row comes just above it: **API key** or **Claude subscription**. Like the other rows it has a Source word (**built-in**, **saved in config** once saved, **edited \*** until you save) and a one-line help that says what the choice bills: "bills API credits through your key" or "bills your Claude plan, not API credits"; the Inspector's guide gives the rest while the row has focus. The subscription uses the credential Claude Code already holds (the macOS Keychain, or `~/.claude/.credentials.json`; the Keychain is read only while `HOME` is your account's own home folder, so a profile with a moved `HOME` reads it only if you add `allow_keychain_with_moved_home = true` to `[api_settings.anthropic]` in `config.toml`, which is off by default, has no switch here, and counts only while the saved **Sign in with** is **Claude subscription**, so an unsaved switch to it reads the credential as missing until you save; any other value leaves it off, and a non-boolean one (such as `"true"`) also logs a warning under a moved `HOME`); Chatbook reads it, never stores or refreshes it, and requests bill your Claude plan rather than API credits. While it is chosen, **API key** and **Env var** stay visible but disabled, so switching back loses nothing: Env var's Source word reads **not used**, and the API key row's reads **subscription** beside "checking the Claude Code login…" and then "Claude Code login · not verified", or "expired · log in with Claude Code" or "missing · log in with Claude Code". It follows the choice as soon as you make it, before Save; like any field here it is an unsaved edit until **Save**. **API key** is masked and says where the key comes from: **saved in config**, **from env var**, or **missing** (**edited \*** or **cleared \*** until you save); it reads **not required** for a provider that needs no key ("this provider needs no key"), **invalid** when the provider's saved settings are not valid ("repair it in Advanced Config") or when what you are typing in **Env var** is not a variable's name ("Env var is not a variable's name" — letters, digits and underscores, not starting with a digit; a name being typed decides, so correcting a saved one clears the word at once), and **this endpoint** for a custom endpoint; the empty field reads "Paste to replace" over a saved key and "Paste API key" without one; for Azure, Cloudflare and Databricks it says so even before their base URL is set, and such a provider is already **Configured**. Emptying the field is not an edit: it keeps the saved key, and only **Clear** removes one. **Clear** removes a saved key and shows only while there is a key to clear (a saved one, or one you are typing): click it, or press **Ctrl+L** in the API key field (if tmux or your terminal keeps Ctrl+L for itself the key never arrives, so click). While a key is saved the row's help names the key that clears it, "hidden · ctrl+l clears the saved key": **Ctrl+L** works only with the cursor in the API key field. **t** belongs to the Key check row (**Test (t)**) and, like **s** and **r**, works only once **Esc** has released the field. Clearing is an unsaved edit like any other: the row reads **cleared \*** and "s removes the saved key" until **s** saves it, and **r** (after its confirmation) puts the key back. When a key is saved and the env var is set too, the saved key is the one used; the Inspector's guide says so while the API key field has focus. **Env var** holds the variable's *name*, never the key ("safer: a variable's name, never the key", or "optional · a variable's name, not a key" for a provider that needs no key; the field is not masked, so other rows repeat only a name written in upper case, like `OPENAI_API_KEY`, and call anything else — a pasted key included — "that variable"), and says whether that variable is **set in shell** — it holds a usable key — or **not set** (**not used** for a provider that reads no variable, **edited \*** until you save). Typing a name there over a saved key means Save will drop the saved key for the variable: the API key row then reads **cleared \*** with "s removes the saved key · Env var used". A keyless local provider (llama.cpp, oobabooga, vLLM, …) ships with an env var *name* ("if you set one on the server"); saving it with that variable unset records "no credential", so the credential check ignores the name even if you export the variable later (type the name into **Env var** to use it). The name is the shipped default, so **Env var** shows it again after the next restart, though the file keeps it out, and it is still ignored. The Models screen's vLLM connection check still sends `VLLM_API_KEY` whenever you export it. A variable that holds a key, a name you typed, or an explicit env-var choice you saved before is kept. **Endpoint** (**saved in config**, **built-in**, or **not set** where a URL is required) is checked when you leave the box: "Enter a full http:// or https:// URL, e.g. http://127.0.0.1:9099/v1." A local server needs its base URL ("required: the server's base URL"; KoboldCpp's reads "required: the server's /api/v1/generate address", the only address it saves), and Azure, Cloudflare and Databricks ship no default either, so their row says "required: your resource host", "required: your account URL" or "required: your workspace host"; once the field holds an address the help says only what it is ("the server's base URL", "your resource host") — without it the **Key check** reads "Not ready · no endpoint". While Endpoint has focus the Inspector's guide says the same, as in "Validation: an http:// or https:// address; required: your resource host" (a provider with a default URL reads "… address when set"). Connect ends in one **Key check** row: this provider's readiness word, in the Console's words ("Ready · not tested", "Key verified 14:01", "Not ready · no key"), and **Test (t)**. **Tab** walks Provider, API key, Env var, Endpoint and then Model. **Clear** and **Test (t)** are actions that Tab skips, because a key runs each (**Ctrl+L** in the API key field, and **t**). For a cloud provider chosen from the list, Model is at most five presses from Provider — including the one extra stop Anthropic (**Sign in with**, before API key) and QwenCloud (**API mode**, after Endpoint) each add. OpenAI adds one only while a connection restored from a backup awaits review: a **Connection** row after Endpoint (Source word **restored**, "requests wait until you review it") whose **Review** button opens the review, which the Inspector's guide explains while it has focus. Once a review is recorded the row goes; a profile that restored nothing never shows it. The budget of five is for the card at rest: once **Enter provider ID** has opened **Manual**'s provider ID box (after Provider), that box is a stop of its own, so with it open Anthropic's chain to Model is six presses. When Settings was opened to fix a provider, it remembers the way back and adds return buttons for it: see [Coming back from a provider fix](#coming-back-from-a-provider-fix). These buttons come after the **Applies to** row, so they are never stops between Provider and Model. |
| **Default model for new chats** | **Model** is a searchable list of this provider's models, with its Source word (**new-chat default**, **edited \*** until you save a change, **not set** when no model is saved, **not the default** when a link opens the form on a model that is not your saved default). Focus it (or type) and the list opens under it, grouped by where each ID came from — **Served now** (what **Discover models** just listed, also an ID the catalog or your saved list holds too), **Current catalog**, **Saved fallback** — with the saved default marked **● CURRENT** and highlighted. Focusing the field (Tab, a click, or coming back to the terminal window) selects the whole ID, so typing replaces it (back from another window, a Custom ID you were typing keeps its cursor); like **Provider**, a long ID reads from its first character. Typing narrows the list, and its status line counts the matches ("2 found · Enter picks · Esc cancels"); the first match is highlighted (or the ID typed in full, when one matches), so **Enter** chooses it, and **Down** moves into the list to choose another. The chosen ID is then selected, so the next key searches afresh. Choosing a model stages it as the default for new chats even when one is already set (save with **s**). A model that **Discover models** just listed and the provider's saved list does not hold yet also joins that list when **s** saves it, in the same write; until then nothing is written, and **Saved model list**'s title ends "· 1 joins on save". Any other choice — an ID already saved, a catalog ID the server did not list, a Custom ID, or one of the old sample IDs (below), which no saved list keeps — is saved as the default only. If the saved list changed on disk while **s** was saving, nothing is written and the result line asks you to press **s** again; if the provider no longer has exactly one saved list, the file cannot be read, or the list holds an ID Settings cannot write (empty, over 120 characters, or not plain text) or sits under a key it cannot write, **s** saves the default alone and its toast says why the model was not added, for example "qwen2.5-coder-32b-instruct was not added to llama.cpp's model list: [providers] has no list for llama.cpp." For an ID no list holds, press **Custom ID** (shown while the field has focus) and type it; it must be what **s** can save: one line of at most 120 characters, with no invisible or control characters. Anything else is refused as you type: the status line reads "Invalid model ID. Use a single-line value of at most 120 characters, with no invisible or control characters." and the model is not staged. If such an ID reaches **s** another way (one hand-edited into `config.toml`, say), nothing is written and the result line reads "Provider settings not saved: the model ID is invalid. Use a single-line value of at most 120 characters, with no invisible or control characters. Draft retained." **Esc** drops an unfinished search, keeps a typed Custom ID, and leaves the field. An ID that is not valid is never kept: leaving the field puts the previous model back and says so. Changing the provider switches the list to that provider and stages its own default model. Under Model, **Applies to** says in one row who the choice reaches: "new chats;", then the open Console chat by name and the provider · model it will use — "open chat “Chat 1” is unused and will use OpenAI · gpt-4.1." when it has no messages and no edited settings, "open chat “Refactor plan” keeps Ollama · qwen3:32b." when it holds work, or "no Console chat is open." (which new chats — Ctrl+T, temporary and workspace chats — is in the Inspector). While no model is chosen the pair says so, as in "llama.cpp · no model", here and in the Model defaults title. A row too long for one line breaks before the provider · model, never inside it. |
| **Model defaults · \<provider\> · \<model\>** (open) | The per-model overrides for the default model above, saved under that provider + model only; changing the default model re-titles the section and shows that model's values. Each field is one row: its label, a one-row control, a **Source** word and one help line. Core rows come first — **Temperature**, **Max tokens**, **Streaming** (**Inherit** / **On** / **Off**), then **Reasoning effort**, **Reasoning summary**, **Verbosity**, **Thinking** and **Thinking budget** only when the provider accepts them. A set field reads **model default** (**edited \*** until you save) beside what the field does, in a line short enough to show whole at full screen ("Lower stays focused; higher is more varied."); a blank one names the layer it inherits from as its Source word and the value in its help, such as **Console Behavior** "inherits 1.0", **built-in** "inherits 0.95", or "the provider decides" when nothing below sets it, so nothing is sent. A placeholder only states a range or unit ("0.0 - 2.0", "tokens"); Temperature's is the provider's own, so Anthropic's reads "0.0 - 1.0", and Save refuses a value outside it. **Top P**, **Min P**, **Top K**, **Seed**, **Presence penalty** and **Frequency penalty** sit in one closed **Sampling** row whose title says their state — "Sampling · Top P 0.9", "Sampling · all inherit" — and the fields the provider does not accept, the same line Chat settings prints: named when they fit in one row, otherwise counted ("Anthropic does not accept 7 fields (open to list them)") and listed when you open it ("Anthropic does not accept: Min P, Seed, Presence penalty, Frequency penalty, Reasoning effort, Reasoning summary, Verbosity."). Those fields are hidden, not greyed. For llama.cpp and other strict local templates the **Reasoning effort** list leaves out levels the request would drop, such as "minimal"; a value saved before stays selected as "minimal (not supported here)" until you change it. Once the Console has read a llama.cpp server's `/props` (when you open a chat on it, and on each send), and the server lists the levels its chat template accepts, the list (here and in Chat settings) offers only those, plus **Inherit** and **None** (thinking off); a saved level the server rejects shows "(not supported here)" and is not sent. A server that lists **xhigh** but not **high** still offers High, labelled "High (sent as xhigh)" ("high (sent as xhigh)" here), and sends xhigh: llama.cpp's Qwen3.8 template treats the two alike. Each model on a llama.cpp router is read on its own. A server that lists no levels keeps the list above. Values are read the way a new chat reads them: a hand-edited `streaming = "0"` shows **Off**, and a value a new chat ignores (such as `top_k = 2.5` or `min_p = "abc"`) shows blank with what the row inherits instead. A saved choice the list has no option for (a hand-edited `reasoning_effort = "High"`) shows blank but reads **model default** with "saved 'High' is not a choice", because a new chat still reads it. Picking an option replaces it; to stop overriding it, pick an option, then the blank **Inherit**, and save. A hand-edited value its field refuses, such as `seed = -1` or `temperature = 3.0`, shows as saved and reads **model default**. Save changes only the rows you edit: every other row, including one that shows blank or a value its field refuses, stays exactly as saved, and Save refuses only a value you type that its field does not accept, such as one out of range or not a number. A negative whole number can be deleted with Backspace. Global fallbacks live under Console Behavior. |
| **Advanced** | Six closed one-row disclosures, each titled with its state; **Enter** or a click opens one in place, and **/** search opens the one it lands in. **Context window** — "200,000 tokens · detected, no override", "… · override set", or "… · edited \*" before you save: the model's total token capacity. Opened, it is one row like Model defaults' rows: the field, a Source word — **detected**, **saved in config** for an override, **edited \*** until you save, or **not set** while nothing is known — and one help line; an unknown window's help names the size the Console assumes, as in "unknown, 32,000 assumed · budgets use it until set", and a field you empty reads "required for Automatic conversation budgets". **Reset to detected** sits in that row and is hidden while the window is unknown; pressed over an override with nothing detected it empties the field, and the row and the title ("unknown · edited \*") both mark the edit until you save. With no model chosen the title reads "Context window · choose a model first". For a model no catalog knows the title reads "unknown, 32,000 assumed · enter the model's documented limit": the Console's fallback, which Chat settings names the same way, and which is never saved for you. A server that reports its own window (llama.cpp, Ollama, vLLM, the other local servers and Custom OpenAI-compatible, or a named custom endpoint of one of those kinds) gets no assumed size here: its row and title read "unknown here · the Console reads it from the server". An override is saved for the model, not the endpoint: changing **Endpoint** keeps it for the same model, and when the new server's model has none its row adds "the 262,144 override is saved for qwen-27b, not this model", naming the size and the model it belongs to, until the Endpoint edit is reverted, saved or left for another provider. **Saved model list** — "12 saved in config · 41 discovered, 29 not saved · 2 selected", ending "· 1 joins on save" while a discovered model chosen in Model waits for **s**: **Discover models** queries the endpoint; under it, the list it fills; then **Add to model list**, which **applies immediately** and adds every model you check at once, and **Clear**, which drops the discovered list — **Tab** takes them in that order. Each discovered row starts with **selected** or **not selected** and says **saved** or **not saved**. With one of these focused, the Inspector names it, says what it does, and says whether it writes anything (only **Add to model list** does). Under the list a line names the saved models it does not show: all of them before a discovery ("Saved: …"), then those the server does not serve ("Saved, not served now: mistral-7b-instruct-q5"). A discovery reports once: a successful one in a toast such as "Discovered 3 models from llama.cpp." (the title counts what it found), a failed one on the line above **Discover models**, with the reason. **Catalog refresh** — "applies immediately · startup refresh On · every 24 h · 29 of 30 providers": **Refresh on startup**, **Refresh after (hours)**, and one row per provider whose **refresh** and **save to config** boxes end in **On** or **Off**. These **write immediately** (not part of the draft) and govern a *startup* refresh, so a change shows up on the next launch; while **Refresh on startup** is **Off** the title and a line under it say the per-provider choices are not in effect. **Session summary on quit** — "applies immediately · Off" or "… · On · 3 s": **Show session usage summary when quitting** and **Duration (seconds)** (1–30, default 3). Neither is part of the draft: the checkbox **writes immediately**, and the duration is saved when you press **Enter** in it or leave the field, which then shows the value that was saved (99 becomes 30); when on, confirming a quit (Ctrl+Q) briefly shows the session's total tokens and elapsed time before the app exits, and any key skips it. **Custom endpoints** — "no named endpoints · applies immediately" or "2 named endpoints · …" (see [Custom endpoints](#custom-endpoints)). **Prompt-cache snapshots** — "llama.cpp only · Off" or "… · On · keep 20": enable and keep count, saved with the category's **s** / **r**; enable/disable applies on the next launch. Each disclosure stays open or closed as you left it while you move between Settings categories. |

The **API key** row also reads **saved in config** for nine keys of the legacy
`[API]` section, while the provider's own table holds no key and, unless a
save recorded the key as stored, the env var is unset: `openai_api_key`, `anthropic_api_key`, `cohere_api_key`,
`groq_api_key`, `huggingface_api_key`, `openrouter_api_key`,
`deepseek_api_key`, `google_api_key` and `mistral_api_key` (the last on
**Mistral AI (legacy alias)**, not on **Mistral AI**). Custom 2's
`custom_openai2_api_key` is the tenth, on its own rule (below). Saving a change of
provider, model or endpoint with that provider chosen copies the key into its
own `[api_settings.<provider>]` table, so it stays the key in use if you set
the env var later; a save of other rows alone copies nothing. A key of the
provider's own that is still encrypted keeps the older key out, as for
Custom 2: the provider is not ready, because its saved key is still
encrypted, and nothing sends the older key. A Hugging Face send is not
refused, by design: while its saved key is still encrypted the provider reads
as not ready, but a send made anyway goes out with no key, as it does when no
key is saved (for the public Inference API or an unsecured TGI endpoint). No other `[API]`
key is shown in that row or copied. Once a save records "no credential"
(**Clear**) or an **Env var** for the provider, its `[API]` key is no longer
shown or copied, and chats and summaries no longer send it. The MCP server's
chat tools, Console realtime, OpenAI text to speech, RAG's OpenAI embeddings
and Hugging Face model downloads (Parakeet speech to text, OmniVoice, the
Models screen's remote installs) still read the `[API]` line itself; delete
it from `config.toml` to stop them using it.

Hugging Face model downloads use the installed client's transport defaults
and your `HF_HUB_DISABLE_XET` environment choice. The app does not override
that choice. Console's current speech adapters do not expose exact download
artifacts, so preparation shows Loading without a byte count or automatic
inactivity timeout. Cancel stays available; see Console dictation for its
background-work and retry behavior.

Summaries (Library analysis, web search) send the key the **API key** row
resolves for their provider, so "no credential", **Clear** and an **Env var**
choice decide for them as they do for the **Key check**. A summary for
**Llamafile** goes to the **llama.cpp** server, and one for llama.cpp, Ollama or
vLLM **(legacy alias)** to the server it aliases; that provider's row decides.

Open **Saved model list**, then use **Tab** to reach the discovered-model
list, arrow keys to move, and **Space** to select a model; its row then starts
with **selected** and its box shows an **X**. An unchecked row's box stays
empty, under the cursor too. Checked rows, and the **Served now** rows in Model,
survive leaving this category and returning within Settings. **Add to model list** (once **Save selected**) immediately appends those exact
model IDs to that provider’s saved list as the config file holds it at that
moment; to make one of them the default, choose it in Model. A model added to the file or removed from it since the app started, in
**Advanced Config** or by another program, is kept or stays removed — also when
**s** adds a model you chose in Model. After **Add to model list**, an **s** that
adds one, an **Advanced Config** save or a **Config reload**, Model, the **Saved
model list** and Switch model show the file's lists without a restart. If a
**Config reload** reads the file but cannot refresh what the lists are read
from, its line says "Config reload: loaded, but the saved model lists may not have
been refreshed; reload again." and the lists may still be the old ones.
**Add to model list** reports once, on the line above **Discover models**: "Added gpt-4.1 and o3-mini to OpenAI's model list.",
"The selected models are already in OpenAI's model list. To make one the default, choose it in Default model." when none was new, or why nothing was
added ("Select discovered models to add." with none checked). If Model is empty, the first newly
added ID fills it as an unsaved draft, and the receipt says so: "… Default model is now o3-mini; press s to save it."; an existing Model value is kept.
A model you chose in Model and have not saved yet still joins the list on **s**
after you leave Settings and come back, including through the quit prompt's
**Keep editing**; **r** (Revert) or quitting with **Discard** drops it with the
draft, and the file is left as it was.
**Clear** removes discovered results (and their **Served now** rows in Model),
while keeping the saved list. A failed save or clear keeps the checked rows for retry.
An **Add to model list** that has started always finishes: pressing **Discover models**
or **Clear**, or changing provider, meanwhile does not cancel it, and as that
line is then theirs, its report is a toast that names the provider the save
was for, such as "OpenAI: Could not save discovered models to the providers list."
Changing provider, endpoint or credentials clears the old results, and a model
chosen from them no longer joins the list on **s**; a delayed operation cannot
replace the new form’s results or Model value.
**Discover models** reads the endpoint's host as **s** does, for every
provider: a host such as `-kobold`, `kob*old` or `1.2.3`, an IPv6 address with
a zone ID such as `http://[fe80::1%25en0]:5001/v1`, or a remote address typed
without `http://` or `https://`, is refused by both; a Docker Compose service
name such as `http://kobold_cpp:5001` is accepted by both; and `localhost`,
`127.0.0.1` or `[::1]` typed without a scheme, such as `localhost:5001/v1`, is
read as `http://` by both. When the address is one **s** would refuse, the line
beside **Discover models** gives the reason **s** gives, such as "Endpoint URL
must include a valid host and port."
For koboldcpp at its shipped endpoint, KoboldAI's native
`http://localhost:5001/api/v1/generate`, **Discover models** lists what the
server serves at `http://localhost:5001/v1/models`, the list Switch model
shows; the endpoint you send to stays the native one. For other koboldcpp
endpoints that pass discovery's URL checks, **Discover models** lists from the
URL Switch model checks: a bare root such as `http://localhost:5001` lists at
`http://localhost:5001/v1/models`, and a root under a path such as
`http://localhost:5001/kobold` lists at `http://localhost:5001/kobold/v1/models`.
Discovery's URL checks still refuse a few paths Switch model checks, such as one
over 2,000 characters or one with a request path in the middle
(`/chat/completions/x`). An endpoint Switch model cannot check is not
discovered either, and the line beside **Discover models** gives the reason and
a fix. For an API path before `/api/v1/generate` (such as
`/v1/api/v1/generate`) it reads "Endpoint path has ambiguous API suffixes. Use
the server's /api/v1/generate route, such as
http://localhost:5001/api/v1/generate."
Listing from a root does not make it a koboldcpp send address: a koboldcpp
send posts KoboldAI's native payload to the saved endpoint, so **s** saves a
koboldcpp endpoint only when it ends in `/api/v1/generate`, the address the
Endpoint field's hint shows (`http://127.0.0.1:5001/api/v1/generate`). A bare
root or an OpenAI path such as `/v1` is refused before anything is written:
"KoboldCpp needs its native /api/v1/generate address. For an OpenAI-compatible
server, choose Custom instead." The Endpoint row's help says the same while the
field holds such an address, as you type it and before **s**, as first-run
setup does.

A cloud provider's Endpoint (OpenAI, Anthropic, Cohere, Google Gemini,
Hugging Face, Groq, OpenRouter, DeepSeek, Mistral AI, Moonshot, Z.AI or
QwenCloud) can be a gateway's base, such as a Cloudflare AI Gateway address
`https://gateway.ai.cloudflare.com/v1/<account>/<gateway>/openai` or
DeepInfra's `https://api.deepinfra.com/v1/openai`. **s** saves such a base as
typed (a pasted `/chat/completions` is dropped), the Console reads it as Ready,
and every chat, from the Console or from Dreams, ingest analysis or Evals, sends
to it with the provider's own route added: `…/openai/chat/completions`, or for
Google `…/google-ai-studio/v1beta/models/<model>:generateContent`. Enter the
address the provider's requests go under, as its default does: Anthropic's
default is `https://api.anthropic.com/v1`, so its gateway base ends in
`/anthropic/v1`. The host is checked as any endpoint's is. A gateway address
that names a request route, such as `…/openai/responses`, is refused, and so is
a provider's own route pasted into its Endpoint: Anthropic's `/v1/messages`,
Cohere's `/v2/chat` or Google's `…:generateContent` ("Endpoint path names a
request route; enter the API base."), with or without a `v1` before the route:
`https://api.openai.com/responses` is refused too. A provider's own
documented address is saved as typed even when its path has no `v1`
(Google's `https://generativelanguage.googleapis.com/v1beta`, Cohere's
`https://api.cohere.com`, DeepSeek's `https://api.deepseek.com`), and so is a
gateway's (`…/gemini/v1beta`). On the provider's own host, the bare host or
the start of its documented path is completed to that path: Groq's
`https://api.groq.com` or `https://api.groq.com/openai` is saved as
`…/openai/v1`, and Google's `https://generativelanguage.googleapis.com` as
`…/v1beta`. QwenCloud's China host counts as its own: `https://dashscope.aliyuncs.com`
or `…/compatible-mode` is saved as `…/compatible-mode/v1`. On any other host a bare address gets `/v1`, except under Cohere,
whose adapter adds its own `/v2/chat`. An earlier version saved some of these
addresses with `/v1` added. The app rewrites these once when it loads your
config, and **s** saves them that way too:

- Google's `https://generativelanguage.googleapis.com/v1beta/v1` becomes `…/v1beta`.
- Cohere's `https://api.cohere.com/v1`, and `https://api.cohere.ai/v1` on its
  older host, become the bare host.
- Groq's `https://api.groq.com/v1` becomes `…/openai/v1`.
- OpenRouter's `https://openrouter.ai/v1` becomes `…/api/v1`.
- QwenCloud's `https://dashscope-intl.aliyuncs.com/v1`, and
  `https://dashscope.aliyuncs.com/v1` on its China host, become
  `…/compatible-mode/v1` on the same host.

Each is rewritten with or without a pasted `/chat/completions` or `/models`
after it (QwenCloud: `/responses` or `/chat/completions`), and the host and any
port you typed are kept.
Loading rewrites only the address as an earlier version saved it; one you edited by
hand (capital letters in the host, a trailing slash) is rewritten the next time you
save a change to that provider with **s** (change any of its fields, the Endpoint
included); **s** with nothing changed saves nothing. Any other address, including a gateway's and Google's
`…/v1`, is left as it is. QwenCloud's Endpoint may be a pasted Responses endpoint
(`…/compatible-mode/v1/responses`): the Console, **s** and its chats all read
it as the base before `/responses`, which is what **s** saves. A QwenCloud
address ending in `/models` is refused with the route refusal, as its chats
refuse it. An inference cloud's Endpoint (Together, Fireworks and the other
presets) or Z.AI's that names a request route, such as
`https://api.z.ai/api/paas/v4/responses`, is refused the same way. When **s**
refuses an endpoint, the save result and the Endpoint row's help give the
reason, such as "Endpoint URL must include a valid host and port." or the
route refusal above, and the row gives it as you type.

MLX-LM is reached at `http://<host>:<port>/v1`, built from
`[api_settings.local_mlx_lm]` `host` and `port` (127.0.0.1 and 8080 when
unset), so its Endpoint field shows that address and **s** saves the host and
port. It refuses what a host and port cannot hold, before anything is written
and in the row's help as you type: an `https://` address ("MLX-LM is saved as
a host and port and reached over http://, so an https:// address cannot be
saved for it."), a path other than `/v1` (such as `/v1/chat/completions`), and
user information. An `api_url` saved for MLX-LM by an earlier version was
never used by its chats and is still ignored: the field shows the host and
port (`http://127.0.0.1:8080/v1` until you set them) until you enter the
address again.

Custom 2 (Custom OpenAI API 2) sends to the Endpoint saved for it,
`[api_settings.custom_2] api_url`, and falls back to the older
`[API] custom_openai2_api_ip`. A config that sets that older key to its own
address keeps sending there, and the Endpoint field shows it, while the saved
Endpoint is empty or still the shipped `http://localhost:5678/v1/chat/completions`;
once you enter and save a different Endpoint for Custom 2, that one is used. A
save that leaves the Endpoint as shown (a new model, key or env var) keeps the
saved Endpoint as it was, so the older key is still read. Nothing rewrites the
file for this.

Custom 2's key works as Custom's does: the key or env var saved for it, or no
key at all, so a server that needs none also answers Dreams and import analysis.
The older
`[API] custom_openai2_api_key` is read as Custom 2's saved key while Custom 2
has no saved key choice, no key of its own and an unset env var: the
**API key** row reads **saved in config**, and Console, Dreams and import
analysis all send it. Saving a change of provider, model or endpoint with
Custom 2 chosen copies it into `[api_settings.custom_2]`; a save of other rows
alone copies nothing. A key of its own that is still encrypted keeps the
older key out: Custom 2 is not ready, because its saved key is still encrypted,
until you enter the master password or re-enter the key.

The vLLM, TabbyAPI, Aphrodite, Custom and Custom 2 saved lists start empty and
fill through **Discover models**. A config file written by an older version
may still hold their sample IDs (`vllm-model-z`, `tabby-model`,
`aphrodite-engine`, `custom-model-alpha` and the like), which no server serves.
They are ignored: no saved list, count or default shows them, so switching to
one of those providers leaves Model **not set** until you choose or save a
model. The next time Settings saves that provider's list, they are removed from
the file; the app does not rewrite the file at startup for this.

**Model defaults** opens expanded, right under the default model, to edit
overrides for that provider and model. Supported controls remain reachable
with **Tab**; unsupported controls are hidden. "Supported" is the same answer Console uses: the provider's
capability rules (reasoning and thinking follow the model, e.g. a Claude model
that rejects a fixed thinking budget hides **Thinking budget**) narrowed to the
fields that provider's request actually sends. A value saved earlier for a
field that is now hidden stays in `config.toml` untouched, and it is never
sent. Searching **/** for a hidden field (say "seed" with Anthropic) opens
this category and says the field is hidden for this provider and model. Leave
an override blank and save to remove it and inherit the
fallback. Invalid or non-finite numbers keep the draft for correction. **Revert**
lets you keep editing or discard the draft. Model defaults and Sampling
remember whether you opened or closed them while moving between Settings
categories; resizing or editing keeps the active generation field in view.
On this card and on Console Behavior every Select is one row tall, like the
text fields, with the same thin left edge that thickens on focus. Inside the
detail pane neither card draws a frame of its own: the pane border is the only
frame, and each section — Connect, Default model for new chats, Model
defaults, Advanced — starts with a one-row header. Console Behavior's fields
sit in one control column, wide enough for its longest choice; its
free-text fields (Side chat's model and prompt template, Permission
summaries' Model) and Permission summaries' Provider list take the rest of their row instead. Its disclosures and Permission summaries group draw no box.
A checkbox on these cards shows ✓ when it is on and an empty box when it is off.

Catalog refresh shows whether changes are saving, saved ("Saved to config."),
or could not be saved; with nothing changed it says nothing. If a write fails, your choices remain visible when you leave this category and
return; choose **Retry** after making the config file writable.

**Session summary on quit** is a farewell screen, not a dashboard: after you
confirm a quit, the app briefly overlays a small card with the session's
token total and elapsed time, then exits. Any keypress skips it immediately,
and the screen auto-dismisses after the configured duration either way — it
appears only after shutdown cleanup has finished, so it never delays saving
or exit. Token totals are exact where the provider reports usage; char-based
estimates fold in (marked "includes estimates") when it doesn't. Embeddings
are not counted. The toggle and duration write to the
`[session_summary]` section of `config.toml` and default to off.

The refresh interval accepts fractional hours; **0** refreshes on every launch.
Empty, negative, and invalid values explain how to recover without replacing
the saved interval. Changing these controls does not record startup consent.

**Test (t)** on the Key check row (click it, or press **t**; Tab skips it,
as it skips **Clear**) checks your current draft
before saving, then lists the provider's models. Nothing is generated and
nothing is saved. A URL-based
local provider gets a short model-listing probe, sent with the draft's API key
when it has one (a server started with a key is tested with it, never
without), and it is listed even before you choose a model, since the list is
how you find one. As for a cloud provider below, only a 401 reads "key
rejected"; a 403 means the key may not list models and blocks nothing. When that probe sent no key, the Endpoint row of the result adds "if this server needs a key, enter one in the API key field", since a server may answer a missing key with a 403. A cloud provider gets one model listing at the endpoint a
send would use, with the key a send would use (saved, from the env var, or
typed and not yet saved). That listing is the key check: "Key verified
14:01" with "key accepted (*N* models listed) · generation not tested" (it
proves the key, not a reply; "Ready · verified" is kept for a paid
generation test). It verifies only the models it lists: when your model is
not among them, the word is "Ready · reachable 14:01", the **Model** row
leads with "not listed by the server — pick a listed model", and the notice
is a warning that says the same. It reads
"Not ready · key rejected" after a 401, or its own reason for a timeout
("timed out") or a failed connection. Any other answer checked nothing: a 403
(this key may not list models, which says nothing about chatting), a 404, a
429, a server error, or a list with no model in it. It reads "model listing
unavailable", stays "Ready · not tested" and never blocks sending. Only **t** sends it: opening Settings,
typing, saving, the Console and the model switcher never contact a cloud
provider, and the paid one-token test stays a separate, confirmed action.
A public model list answers any key, so on its own it is not a key check.
OpenRouter's key is then checked against OpenRouter's own key endpoint, so an
expired or made-up key reads "Not ready · key rejected", and the Key row
quotes OpenRouter's reason (for example "key rejected: User not found.").
Only a 401 there rejects the key; if the key check gets no clear answer (a
403, a rate limit or a server error), the models stay listed and the key reads
"models listed; key not checked". When the provider's endpoint points at
another host (a proxy or a dedicated endpoint), that host's key is never sent
to OpenRouter's key check. NVIDIA NIM and Novita have no such check, so they
read "models listed; key not checked" and stay "Ready · not tested". Google Gemini is listed from Google's
own model list (chat models only), which needs a valid key, so that listing
is its key check; it lists the shipped default first and Google's retired
or (when last checked) unserved ids last, as setup does. A provider with no non-billable listing says "No
non-billable key check is available" and sends nothing, as does a provider
with no model list in `[providers]`. The same holds when a send would not go where the listing
would: Hugging Face (its sends still take the endpoint from the legacy `[API]`
section) and, for OpenAI, Cohere, Google, Groq, OpenRouter and DeepSeek
(their sends read only `api_base_url`), an endpoint saved under another key or
behind a blank `api_base_url`. Moonshot (Kimi) and Z.AI sends use the first
endpoint key that is set, and so does their listing. A missing, placeholder
or blank key is reported as missing
and nothing is sent. If the listing cannot run at all (for example while
Chatbook uses a server), the result says "Key not checked" and records
nothing. The inspector's **Key** block starts, for a provider that needs a
key, with where to get one — the same line first-run setup shows, as in
"New keys: platform.openai.com/api-keys." (or "Get a key from your
*provider* account dashboard." where that page is not yet known). The
result's rows appear in the **Key** block, under its "Provider readiness:
*provider* / *model* — *word*" line (the word is the Key check row's) and
what **t** checks, so a result never pushes the card down. The result leads
with a **Readiness** row, which the Key check row repeats, in the same
words the Console uses for that connection ("Ready · not tested",
"Ready · reachable 14:01", "Key verified 14:01", "Ready · verified 14:01" or "Not ready ·
\<reason\>", see [Console](console.md); with no model chosen it reads "Not
ready · no model" even when the listing failed), then five labelled rows, one fact
each: **Config** (configured, or not ready), **Key** (saved in config, from
env var *NAME*, or missing; never the key itself), **Endpoint** (the address
without any user name, query or fragment, plus the model-listing outcome),
**Model** and **Generation**. Below the Readiness row, the row with the
problem comes first and says what to do next: a missing key leads with
"Key missing — enter one in the API key field or set *NAME*", a Databricks
profile without a workspace URL leads with the Endpoint row, and an
unreachable server leads with, for example, "model listing failed
(connection refused) — start the server or check the URL", and a model the
server's listing did not return leads with "*model* · not listed by the
server — pick a listed model". The Readiness row
also judges the model under test as the Console does, with the reply
maximum a new chat of that model would reserve: the model's own saved default
(Chat settings' **Default for new chats**) when it has one, otherwise the
provider's **Max tokens**. When that leaves the model no room for a message,
it reads "Not ready · window too small" and the Model row leads with "replies
fill its whole context window — lower Max tokens or choose another model"
("lower *model*'s saved Max tokens default in Chat settings" when the model's
default sets it, since the provider field would not change it). The toast says
the same in one line, as a warning in each of these cases. While another
setting blocks the provider, the Key row says
"not checked until the provider is ready" rather than guessing. Until a cloud
key is checked, the Key row says the key is present but not verified, and
Generation says not tested; after a 401 it says "key rejected", as the
Readiness row does. With the Endpoint field empty, the Endpoint row
names the address the field shows, for example "https://api.openai.com/v1
(provider default)". A successful model listing does not prove that
generation works. Running it again replaces the previous probe result: while
the new probe runs the Endpoint row says "checking the model listing", and
each fact appears once. If the tested values change, run **Test (t)**
again. Saving the values you tested keeps the result, and the rows then show
the saved values, no longer marked "(draft)". The last result for the saved connection is kept for the rest of the
session, whichever surface ran it: leave Settings and return, and the rows show
it, including a **Test connection & list models** run in Chat settings of the
same provider, endpoint and key. Nothing is saved; after a restart every
connection reads as not tested.

Model and Endpoint edits stay as a draft when you visit another destination and
return to Settings. Use **Tab** to move between fields. While typing, press
**Esc**, then **s** to save or **r** to revert. Revert asks first: **Keep editing**
retains the draft; **Discard changes** restores the saved values. Either way
nothing takes focus after the dialog, so **s** and **r** work at once and
**Enter** stays in Settings. When the
discarded draft changed the provider, model, endpoint, API key or env var, it
also marks the last Test result stale and discards a check still running; a draft
that changed only generation defaults such as Temperature keeps the result.
Saving writes the provider settings locally and clears the unsaved marker; it does not test
the endpoint. Reopening this page shows the saved model and endpoint. The save
result and its toast say what the save reaches: "new chats and open chats
nobody has used yet take them; chats with work keep their own settings (change
them in Console with Alt+M)". The State line says the same in one row:
"Applies to new and unused open chats · used chats keep theirs (Console:
Alt+M)". Focusing the **Provider** control shows its Purpose in the
inspector: "Sets the provider new chats start with; open chats nobody has used
yet follow it."; **Model** reads the same way for the model.

The inspector for this page reads top to bottom:

- **Applies to**: new chats (yes: Ctrl+T, temporary and workspace chats);
  unused open chats follow the saved default; chats with work keep their own
  (switch there with **Alt+M**); and the model defaults also reach chats that
  switch to this model.
- **Next new chat will use**: the provider · model and the core values
  ("T 0.7 · max 8192 · stream On") a new chat gets from the saved config. While
  the page has unsaved edits it names them and adds that they wait for
  save: "Unsaved: Provider, Model. Edits apply only after save (s)." (choosing
  another provider clears the model, so it counts as two).
- **Focused field guide**: the focused field's name, help, commit model and
  range. Its config key is not printed there: it sits in the closed **config
  key** disclosure under the guide ("Saved as: …"), together with the
  endpoint key, the provider catalog, the credential policy, how to enter a
  provider the catalog lacks, and where sampling fallbacks live. Opening the
  disclosure keeps describing the field you were on. No open row prints a
  config key.
- **Key**: what **t** checks and the last check's rows.

A clean form follows changes to the saved default provider, model and endpoint
when you return. An unsaved edit stays attached to the provider and model you
were editing, even if another action changes the defaults. This also applies
to API mode, credential-source and generation-profile edits. **Discard changes**
loads the latest saved defaults. New Console chats take the saved defaults, and
so does an open chat you have not touched yet: no messages and no edited
settings. It follows the next time Console shows it, even when its provider
already reads Ready, and Console tells you if its provider changed. A chat that
holds any work keeps its own settings; to give it the new defaults, open
**Chat settings** (**Ctrl+O**) in that chat, choose **Use saved defaults**,
then **Apply to this chat**. That applies them to the one chat and writes
nothing to `config.toml`.

#### Coming back from a provider fix

When Settings was opened to fix a provider — by Chat settings' **Configure
credential…**, or by a Console recovery such as the Get started card's **Set up
provider**, a blocked chat's setup action, a **NEEDS SETUP** row in Switch
model or a cloud **Retry connection** — it arrives on that provider with the
named field (API key, Endpoint or Model) in focus, and it remembers the way
back. The way back is a status line, a return button and **Stay in Settings**,
under the Default model's **Applies to** row. A **NEEDS SETUP** row names
**Model** when the provider has its key and endpoint and only a model is
missing.

The page shows the model the request named. A Console request that names
none (a **NEEDS SETUP** row of a provider that lists no models) shows that
provider's own saved model, or none, as choosing the provider here does; your
default model stays only when the request is for your default provider. So a
save never pairs the provider with another provider's model.

A named field that is disabled cannot take focus. The API key is, while **Sign
in with** is **Claude subscription**: a missing or expired subscription
credential is fixed outside the app, by logging in with Claude Code, but the
Console's **Review credentials** and Chat settings' **Configure credential…**
still name the API key for such a chat. Focus then starts on the return button
when it is showing. When it is not, focus starts on **Sign in with**, or, for a
Console recovery that arrives on unsaved edits to that provider, on **Return
without saving**.

The API key, Endpoint and Model of a named custom endpoint are disabled too:
its own entry holds them (see [Custom endpoints](#custom-endpoints)). The
Console's **Set up provider** still names the API key for a chat on such an
endpoint whose key is missing. The endpoint's **NEEDS SETUP** row in Switch
model opens Settings as well, and names the Model when the endpoint lists no
models.
Settings remembers no way back for a custom endpoint, so none of the return
buttons described below ever shows for one. On each of these routes focus
starts on **Edit this endpoint in Custom endpoints**, and **Enter** there opens
the entry's editor with focus on its **Endpoint**. When the endpoint is fixed,
go back to the Console yourself. If the entry was deleted, the row still opens
Settings but that button is hidden, and focus starts on **Provider**. Choosing
another provider there and saving replaces a deleted default, for new chats
and for an open chat you have not touched. A chat that holds work keeps the
deleted endpoint whatever you save here. If a chat is still on it when you go
back to the Console, move that chat to another model in Switch model
(**Alt+M**).

From Chat settings no **Return to Chat settings** shows until you save (Return
without saving shows while you have unsaved edits, below); the button then
reopens the dialog with your unsaved edits. It does so too when a save there
changes the default for new chats (below) and the unused chat follows it: a
field you had not edited shows the chat's new value, such as a new Endpoint,
and an edit the chat now holds, such as that model, no longer counts as
unsaved. If the chat itself is changed meanwhile, such as its settings or
Context and memory edited in another view, the dialog does not reopen, and
the Console says "Chat settings changed while credentials were open. The
earlier draft was not restored.". From the
Console the button reads **Return to Console** and is there as soon as you
arrive, so a visit that saves nothing, such as a key test with **t**, can go
straight back: the status names the chat, as in "No unsaved changes. Return to
Console to continue in “Chat 1”.". Focus stays in the named field; when the
recovery names none, as a cloud **Retry connection** does, focus starts on the
button, so **t** then **Enter** tests the key and goes back. It starts on the
button for **Review credentials** too, whose field is disabled: log in with
Claude Code, then **Enter** goes back. Until you save,
the button hides while you have unsaved edits to Providers & Models, and
**Return without saving** takes its place until they are saved or reverted, so
from the Console one way back is always there.

From either place a successful save puts focus on the button, so **Esc**,
**s**, **Enter** is save and go back; from the Console the status then reads
"Credential saved. New chats use OpenAI · gpt-5. Return to Console to
continue in “Chat 1”; provider acceptance is not yet verified.". Its middle
sentence is there because a save of a provider's key, Env var, Endpoint or
Default model for new chats also makes that provider, with the model the
page shows, the default for new chats, even when you saved only a key: it
names that pair. It is left out when the save leaves new chats on another
provider (a Model defaults change for a provider that is not the default). Press **t** there and, once **Key check**
reads "Key verified" (or "Ready · verified" after a paid test), the status ends "the provider accepted the key."
instead; focus stays on the button. After a save, from either place, the button
stays through any later edit and **Return without saving** no longer shows.
Returning then goes back without asking and does not save those later edits:
they stay in Settings as unsaved edits, a snapshot preference (the enable or
keep-count setting of **Prompt-cache snapshots**, under **Advanced**) among
them, so save again first if the chat should use them.

The return lands on that chat with the composer in focus (on the Get started
card instead, while setup is still unfinished). When a **NEEDS SETUP** row in
Switch model is what opened Settings, Switch model then reopens over it with
that provider's name in **Find**, saved or not (see
[Console — Session settings & model selection](console.md#session-settings--model-selection)).
A chat with no messages and no
edited settings then uses the provider · model you saved; a chat that holds
work keeps its own, as **Applies to** says. **Stay in Settings** drops the
return, and so does going back to the Console yourself: Settings offers no
return to that chat the next time you open it.

**Return without saving** asks "Discard all unsaved changes to Providers &
Models and return to Console?" (or "… to Chat settings?"). **Discard
changes** goes back with nothing written. **Keep editing**,
where focus starts, changes nothing and puts focus back on **Return without
saving**. **Return without saving** shows only until you save:
from Chat settings while you have unsaved edits to that provider, and from the
Console for any unsaved edit on this page, such as another provider picked in
**Provider** or a snapshot preference. A Console recovery can arrive on edits
to its provider that an earlier visit left unsaved. When it names no field, or
a disabled one, focus then starts on **Return without saving**, and **Enter**
there asks that question first; **Enter** again is **Keep editing**.

If Settings opens while unsaved edits to another provider are already waiting,
a short panel offers to review them, discard them, or return. Saving them is
not the save described above: the page moves on to the provider you came to
fix, as if you had just arrived. A save of only a snapshot preference is not
that save either: it moves no focus and leaves the way back as it was before
that edit.

If a newer request has replaced this one, Settings says the return is no longer
available and stays where it is; if the chat has closed meanwhile, the Console
opens as usual and says nothing changed. The return carries only which chat to
open and, from a **NEEDS SETUP** row, which provider and model Switch model
reopens on — never a key, an endpoint or message text.

#### QwenCloud

Choose **QwenCloud** to reveal its provider-scoped **API mode** field. The two
saved values are exactly `responses` and `chat_completions`; **Responses** is
the default when the setting is absent. The embedded model and endpoint are
`qwen3.8-max` and
`https://dashscope-intl.aliyuncs.com/compatible-mode/v1`. Set
`DASHSCOPE_API_KEY`, or save a local key in this page. If your account provides
a workspace-specific regional compatible-mode endpoint, replace the shared
international (Singapore) base with that regional base. A compatible custom
HTTP(S) base is also allowed; QwenCloud never borrows another provider's URL
or credential.

The mode changes only QwenCloud's external wire protocol:

| Mode | Behavior and parameter limits |
|---|---|
| **Responses** (`responses`, default) | Re-sends canonical history on every turn; it does not send `previous_response_id` or conversation IDs and does not rely on provider-managed session state. It requests `store=false` where the compatible endpoint honors it, without making a claim about provider operational retention or caching. Supported generation fields are temperature, top-p, maximum output, and reasoning effort `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, or `max`. Maximum output must be at least 16. Seed, penalties, response format, stop, `n`, log probabilities, verbosity, and reasoning summary are intentionally omitted. |
| **Chat Completions** (`chat_completions`) | Sends `preserve_thinking=false` because Chatbook does not store private `reasoning_content` for exact replay. It supports temperature, top-p/top-k, maximum completion tokens, seed, presence penalty, stop, text/JSON-object response format, `n`, log probabilities, and reasoning effort. Tool requests require `n=1`; min-p, frequency penalty, logit bias, user identifiers, reasoning summary, verbosity, Anthropic thinking fields, and prompt-caching fields are intentionally omitted. |

These lists are fail-closed: generic settings outside the selected mode's
allowlist are not forwarded. A model can still reject a supported mode or
parameter; Chatbook does not infer compatibility from its name.

For existing function tools in either mode, `tool_choice` may be unset,
`auto`, or `none`. Chatbook rejects `required`, a forced function/name, and
object-shaped choices before network I/O even if an upstream API supports
additional choices.

Existing Chatbook function tools use the ordinary Console agent runtime in
both modes, including structured continuation. QwenCloud-hosted built-in tool
types (such as hosted search or code execution) are excluded. **Discover
models** and startup refresh use the same disk TTL cache, configured fallback,
50-model selector cap, and full searchable catalog as other cloud providers;
an empty or failed refresh does not erase the configured/cached fallback.

Usage is still counted when the API returns it. If Chatbook has no verified
price for the selected QwenCloud model, the Console says **pricing unknown**;
it does not invent a dollar amount or treat unknown pricing as free.

Recovery is fail-closed:

- If **API mode** is invalid, sending and saving stay blocked. Open the field,
  choose **Responses** or **Chat Completions**, then save.
- If `api_settings.qwencloud` is not a TOML table, this page reports that the
  provider settings are invalid and cannot repair the table in place. Open
  **Advanced Config**, replace the malformed value with an
  `[api_settings.qwencloud]` table, set a valid `api_mode`, then **Validate Raw
  TOML**, **Save Raw TOML**, and **Reload Config** under Diagnostics.

#### Moonshot Kimi and Z.ai GLM

Choose **Moonshot AI** or **Z.ai** without changing their saved provider identity.
They use Chat Completions only, so neither provider shows an **API mode**
selector.

| Provider | Fresh default | Credential | General endpoint | Reasoning effort values |
|---|---|---|---|---|
| Moonshot / Kimi | `kimi-k3` | `MOONSHOT_API_KEY` | `https://api.moonshot.ai/v1` | exactly `low`, `medium`, `high`, or `max` — accepted for the whole Kimi series (`kimi-k3-turbo`, `kimi-k2.6`, `kimi-latest`, …), not just the default; the Settings selector offers this curated list for every Kimi-series id |
| Z.ai / GLM | `glm-5.2` | `ZAI_API_KEY` | `https://api.z.ai/api/paas/v4` | exactly `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, or `max` — accepted for GLM 5.2 and newer family releases; the Settings selector offers this curated list for every such release |

Moonshot can instead use the China base `https://api.moonshot.cn/v1` or a
validated custom compatible base. Z.ai's coding-only
`https://api.z.ai/api/coding/paas/v4` endpoint is not the general Chat default;
save the general endpoint or an intentional custom compatible gateway here.
Explicit historical IDs such as `moonshot-v1-128k` and `glm-4.5` remain
selected and editable. Settings does not guess their capabilities: its help
asks you to verify reasoning support instead of silently replacing the model.

The provider/model profile owns the visible reasoning selector. Versioned
Kimi models (K3, K2.x) do not receive legacy sampler fields — the API
rejects non-default values for them; their requests use the documented
common output/stop/format/function-tool subset. `kimi-latest` and the
historical Moonshot families retain their curated sampler surface. GLM 5.2
and newer accept their documented sampler and reasoning fields. For function tools, Moonshot accepts an unset choice,
`auto`, `none`, `required`, or an exact configured function selection; Z.ai
accepts only an unset choice or `auto`. Unsupported choices and values block
before network I/O.

Preserved Thinking is always on for the versioned Kimi reasoning family
(K3, K2.x — every member returns private reasoning; `kimi-latest` does not
and is excluded). Required Kimi reasoning and active or
restored GLM function-tool reasoning are kept in bounded assistant-owned
private continuation checkpoints. They are excluded from visible transcripts,
logs, summaries, ordinary text/Markdown exports, and usage records, but their
tokens still consume the shared context budget. Private-aware JSON/Chatbook
exports show a warning. Ordinary GLM chat clears prior thinking; no separate
Z.ai thinking selector is exposed.

**Discover models** uses authenticated `GET {base}/models` for Moonshot and a
best-effort request for Z.ai. Both reuse the exact normalized base and current
credential that chat would use. Failures keep configured/cached IDs, never
block an otherwise ready Z.ai chat, and never infer reasoning/tool support from
a discovered name. The selector stays capped at 50 while the model picker can
search the full cached list; the disk cache contains IDs and timestamps only.
Usage is recorded when returned. **Pricing unknown** means Chatbook has no
verified rate for that model, not that the call is free.

If the key check (**t**) reports invalid settings, keep exactly one canonical
`[api_settings.moonshot]` or `[api_settings.zai]` table, remove normalized
duplicates, enter a nonblank model and an absolute HTTP(S) base without
credentials in the URL, then correct timeout/retry/streaming types in
**Advanced Config**. Test the draft again before saving.

#### Databricks (AI Gateway)

**Databricks** serves the external models configured on your workspace's AI
Gateway through the OpenAI-compatible Chat Completions surface, with your
Databricks token as the credential. There is no API mode selector.

| Credential | Workspace base URL | Default model |
|---|---|---|
| `DATABRICKS_TOKEN` (or a Settings-saved key) | your workspace host, e.g. `https://adb-1234567890123456.7.azuredatabricks.com` | none shipped |

Databricks is per-account, so Settings ships no endpoint or model. Set
`api_base_url` to your workspace host; the `/openai/v1` path is appended
automatically when you paste the bare host, and a full
`https://<workspace-host>/openai/v1` URL is kept exactly as entered. A pasted
terminal `/chat/completions` URL is rejected with guidance. Readiness reports
the provider blocked until both the token and the workspace URL exist; the
blocked-send copy names the exact setting, section, and an example host.

The provider model list starts empty because gateway model availability is
workspace-dependent. Fill it with **Discover models** (authenticated
`GET {base}/models` reusing the chat credential) or by seeding
`[providers].Databricks` manually. Function tools are exposed for the
gateway models that support them. Model-specific pricing is usually
workspace-configured; unpriced models show **pricing unknown**, which means
no verified rate, not a free call.

If the key check (**t**) reports invalid settings, keep exactly one canonical
`[api_settings.databricks]` table, set the token and an absolute HTTP(S)
workspace URL without credentials in the URL, then correct
timeout/retry/streaming types under **Advanced Config**. Test the draft again
before saving.

#### Inference clouds

**Together**, **Fireworks**, **Cerebras**, **SambaNova**, **NVIDIA NIM**,
**DeepInfra**, **Nebius Token Factory**, **Novita AI**, **MiniMax**, the
gateways and hosts **Vercel AI Gateway**, **ZenMux**, **Kilo Gateway**,
**SiliconFlow**, **Baseten**, **GMI Cloud**, and **Ollama Cloud**, and the
model makers **Upstage**, **Arcee AI**, **Baidu Qianfan**, **Nous Research**,
**Venice**, and **Meta (Muse Spark)** are
engine presets: each one is
a provider registry record served through the shared strict hosted-provider
engine (the same path Databricks uses), not a per-provider adapter. There is
no API mode selector for any of them. Save stores each one's key, model and
base URL in its own `[api_settings.<provider>]` table, and the first-run
setup wizard's Provider step offers the same presets.

| Provider | Default base URL | Credential env var |
|---|---|---|
| **Together** | `https://api.together.xyz/v1` | `TOGETHER_API_KEY` |
| **Fireworks** | `https://api.fireworks.ai/inference/v1` | `FIREWORKS_API_KEY` |
| **Cerebras** | `https://api.cerebras.ai/v1` | `CEREBRAS_API_KEY` |
| **SambaNova** | `https://api.sambanova.ai/v1` | `SAMBANOVA_API_KEY` |
| **NVIDIA NIM** | `https://integrate.api.nvidia.com/v1` | `NVIDIA_API_KEY` |
| **DeepInfra** | `https://api.deepinfra.com/v1/openai` | `DEEPINFRA_API_KEY` |
| **Nebius Token Factory** | `https://api.tokenfactory.nebius.com/v1` | `NEBIUS_API_KEY` |
| **Novita AI** | `https://api.novita.ai/openai/v1` | `NOVITA_API_KEY` |
| **MiniMax** | `https://api.minimax.io/v1` | `MINIMAX_API_KEY` |
| **Vercel AI Gateway** | `https://ai-gateway.vercel.sh/v1` | `AI_GATEWAY_API_KEY` |
| **ZenMux** | `https://zenmux.ai/api/v1` | `ZENMUX_API_KEY` |
| **Kilo Gateway** | `https://api.kilo.ai/api/gateway` | `KILO_API_KEY` |
| **SiliconFlow** | `https://api.siliconflow.com/v1` | `SILICONFLOW_API_KEY` |
| **Baseten** | `https://inference.baseten.co/v1` | `BASETEN_API_KEY` |
| **GMI Cloud** | `https://api.gmi-serving.com/v1` | `GMI_API_KEY` |
| **Ollama Cloud** | `https://ollama.com/v1` | `OLLAMA_API_KEY` |
| **Upstage** | `https://api.upstage.ai/v1` | `UPSTAGE_API_KEY` |
| **Arcee AI** | `https://api.arcee.ai/api/v1` | `ARCEE_API_KEY` |
| **Baidu Qianfan** | `https://qianfan.baidubce.com/v2` | `QIANFAN_API_KEY` |
| **Nous Research** | `https://inference-api.nousresearch.com/v1` | `NOUS_API_KEY` |
| **Venice** | `https://api.venice.ai/api/v1` | `VENICE_API_KEY` |
| **Meta (Muse Spark)** | `https://api.meta.ai/v1` | `META_API_KEY` |

All except MiniMax, Upstage, and Baidu Qianfan are **discovery-first**: no
models ship in the config because each account serves a different catalog.
The provider model list starts empty — fill it with **Discover models** (an authenticated
`GET {base}/models` that reuses the chat credential) or by seeding the
provider's `[providers]` entry (for example `[providers].Together`) manually.
Until a model is set, readiness blocks sends with the model named as the
missing piece. **MiniMax** documents no models route, so its list ships
seeded with the models its API reference names (`MiniMax-M3`,
`MiniMax-M2.7`, …) and is not refreshed automatically. Upstage and
Baidu Qianfan ship seeded the same way (see the notes below).

SambaNova, NVIDIA NIM, DeepInfra, Nebius, Novita, and MiniMax were set up
from each provider's public API documentation rather than from a recorded
response, so an unexpected field in
a real reply fails with a protocol error instead of being passed through.
If that happens, please report the provider and the error.

Function tools are exposed for the models that support them. Reasoning
differs by provider. Most of these presets take no reasoning-effort setting,
so Console hides that control for them rather than offering a level the
request would refuse. Two exceptions: NVIDIA's Qwen3.5 models (below), and
**Fireworks**, which takes **None**, **Low**, **Medium**, **High** and
**X-High**. Fireworks has no **Minimal** level, so a **Minimal** choice is sent
as **Low**, its lightest. Whether a model honours
the level varies: some Fireworks models always reason. **Fireworks** returns
reasoning in a separate field that Chatbook keeps private: it stays off the
live stream and out of transcripts, and is sent back on tool turns as
Fireworks requires. **NVIDIA NIM**, **Nebius**,
**Novita**, and **MiniMax** reasoning models get the same private treatment;
Novita and MiniMax are asked to return reasoning separately so it never
leaks into the reply text as `<think>` tags. **SambaNova** documents reasoning
inline as `<think>` text on non-streaming replies (streamed replies send it in
a separate field, which is dropped); this preset does not split the inline
form out of the reply text.

**NVIDIA NIM** streams do not report token usage, so streamed NVIDIA replies
show no token counts. Nebius and MiniMax treat a `content_filter` finish as
a provider error rather than a partial reply.

**NVIDIA NIM's Qwen3.5 models think on every turn by default.** Set
**Reasoning effort** to **None** to turn thinking off; any other level leaves
it on, because NVIDIA offers on/off rather than levels. Other NVIDIA models
take no reasoning setting.

If a reasoning model spends its whole **Max tokens** budget thinking, on one
of these providers or on a local server such as llama.cpp, vLLM or Ollama,
the turn stops before any reply and the error says the max-tokens limit was
reached. Raise **Max tokens** or lower **Reasoning effort** (Chat settings ▸
Model and generation, Ctrl+O) and send again; the request is not retried
automatically, because it would stop the same way. On a provider with no
reasoning, the error says only that the reply hit **Max tokens** and to raise
it. A reply that the limit cut off after it had started is kept as it is.

On a local server, a model that reasons gets room to answer by default. The
shipped `[api_settings.<provider>] max_tokens = 4096` leaves a reasoning
model nothing once it has thought, so while that value is the only one set,
a model whose server reports reasoning support (llama.cpp's `/props`), or
that has streamed thinking in this session, is sent 32,768 instead, at most
half the context window the send uses and never less than 4,096. That window
is the one the server reports (llama.cpp's `/props`, vLLM's or Ollama's model
list), or, while the server reports none, the **Context window** override
saved for the model in Settings ▸ Providers & Models ▸ Advanced. While that
window is only an estimate, the send caps the reply further to keep room for
your message, and Chat settings names the capped number. Chat settings
says so on the Max tokens row: its Source reads **auto · 32,768** and its
help line names the budget sent. The server read for this, and for the
Reasoning effort list, is the one in the Endpoint field, which Apply stores as
the chat's own Endpoint even while it shows the provider's configured URL; so
after Apply a llama.cpp chat no longer follows `TLDW_CONSOLE_LLAMA_CPP_BASE_URL`
or `[console] llama_cpp_base_url_override`, unless you clear the field. Settings'
model-default list reads what a chat with no Endpoint would reach, or an
endpoint you have typed there and not yet saved. A Max tokens you set yourself is sent as it
is, even 4,096: one you typed in Chat settings or Switch model and applied to
the chat (the chat remembers which fields you set, so a typed 4,096 is not
mistaken for the inherited one), a model default, a saved Console default, or
Console Behavior's fallback. **Use saved defaults** clears what the chat set.
Chats saved before this version did not record which fields you set, so a
4,096 they stored reads as the provider table's: set Max tokens again on such
a chat to keep a 4,096 cap.
For a router, each model's own `/props` answer counts, so one model's report
never sets another model's budget; a model the Console has not read yet keeps
the 4,096 and the full Reasoning effort list until its own answer arrives. A
chat with a blank Model uses the model the server lists first, read again each
time the chat opens. When a reply still runs out, the error
names the budget the request carried ("Raise Max tokens above 32,768"), which
can differ from the 4,096 the Max tokens field shows.

GitHub Models and Hyperbolic are not offered: both services retired their
hosted inference APIs in 2026.

The gateways, hosts, and model makers added from the Hermes and oh-my-pi
comparison follow the same rules. A few notes:

- **Upstage** and **Baidu Qianfan** document no models route, so their lists
  ship seeded from each API reference and are not refreshed; enter any other
  model as a **Custom model**. Qianfan keys are the whole `bce-v3/ALTAK-...`
  string and require Baidu Cloud real-name verification.
- **Vercel AI Gateway** and **ZenMux** are asked to leave reasoning out of
  replies (their reasoning format is a list the strict parser rejects).
- **Meta's SDKs** read `MODEL_API_KEY`; this preset reads `META_API_KEY` so an
  unrelated key with that generic name is never sent to Meta. Set
  `api_key_env_var = "MODEL_API_KEY"` in `[api_settings.meta]` to use Meta's
  name. Meta accepts only automatic tool choice.
- **Nous Research** ships with function tools off until its response format
  is verified against a live call.
- **SiliconFlow** China users set `api_base_url` to
  `https://api.siliconflow.cn/v1`.
- **Kilo Gateway** reports a failure after the reply has started as a
  provider error rather than a cut-off reply.

If the key check (**t**) reports invalid settings, keep exactly one canonical
`[api_settings.<provider>]` table (for example `[api_settings.together]`), set the API key (or its env var), and leave
the shipped `api_base_url` unless your account documents a different one.
Test the draft again before saving.

#### Model makers' own APIs

These four presets reach a model maker directly. They cover the makers in
OpenRouter's most-used top 15 that had no first-party provider here (Meta is
absent because its Llama API was retired in July 2026; xAI is deliberately not
offered). Like the inference clouds, each one is set up from the provider's
public documentation, so an unexpected field in a real reply fails with a
protocol error instead of being passed through.

| Provider | Default base URL | Credential env var | Models |
|---|---|---|---|
| **Xiaomi MiMo** | `https://api.xiaomimimo.com/v1` | `MIMO_API_KEY` | seeded (`mimo-v2.6-flash`, `mimo-v2.6-pro`, …) |
| **Tencent TokenHub** | `https://tokenhub-intl.tencentcloudmaas.com/v1` | `TOKENHUB_API_KEY` | Discover models (Hy4 is `hy4-preview`) |
| **ByteDance Seed (BytePlus)** | `https://ark.ap-southeast.bytepluses.com/api/v3` | `ARK_API_KEY` | seeded (`seed-2-0-lite-260228`, `seed-1-8-251228`) |
| **StepFun** | `https://api.stepfun.ai/v1` | `STEPFUN_API_KEY` | Discover models |

- **Seeded lists go stale.** MiMo and BytePlus document no usable
  models route, so their lists ship with the models the docs name and are
  never refreshed. For a model that isn't listed, enter its exact ID as a
  **Custom model**. On BytePlus that includes your own `ep-…` endpoint IDs,
  and each model must first be activated in the BytePlus console.
- **Xiaomi MiMo** sends your key in an `api-key` header rather than
  `Authorization: Bearer`, because that is the header MiMo documents.
- **Tencent TokenHub** is Tencent Cloud's international model gateway. It
  serves Tencent's Hy4 preview (not available on the older, China-only
  Hunyuan API) plus DeepSeek, GLM, and Kimi models. For the US region set
  `api_base_url` to `https://tokenhub-us.tencentcloudmaas.com/v1`; for the
  Chinese mainland, `https://tokenhub.tencentcloudmaas.com/v1`.
- **ByteDance Seed** keys are tied to a region. A China (Volcengine Ark) key
  does not work against the international host; China users set
  `api_base_url` to `https://ark.cn-beijing.volces.com/api/v3`.
- **StepFun** ships with function tools off: its documentation shows
  tool calls arriving with a `stop` finish, which the strict engine rejects.
  China users set `api_base_url` to `https://api.stepfun.com/v1`. If you keep
  your key in `STEP_API_KEY` (the name StepFun's own samples use), set
  `api_key_env_var = "STEP_API_KEY"` in `[api_settings.stepfun]`.
- Reasoning from MiMo, TokenHub, and BytePlus models stays private (kept off
  the live stream, like Z.ai) and is sent back to the provider on later
  turns, which TokenHub and MiMo require for multi-step tool use. StepFun's
  reasoning field is dropped. A `content_filter` finish from MiMo, TokenHub,
  or BytePlus is reported as a provider error; a `repetition_truncation`
  finish from MiMo or TokenHub ends the reply normally.
- MiMo and BytePlus streams may arrive without token counts; the reply still
  completes.

#### Azure, W&B, Cloudflare, OpenCode Zen, and Command Code

Five more presets from the Hermes and oh-my-pi comparison, set up the same
way (public documentation, strict replies). Two of them need a URL that
belongs to your account, like Databricks: until you set `api_base_url`, the
provider shows as not ready and names the URL it needs.

| Provider | Base URL | API key env var |
| --- | --- | --- |
| **Azure OpenAI** | your resource host, e.g. `https://my-resource.openai.azure.com` (`/openai/v1` is added) | `AZURE_OPENAI_API_KEY` |
| **W&B Inference (CoreWeave)** | `https://api.inference.wandb.ai/v1` | `WANDB_API_KEY` |
| **Cloudflare Workers AI** | `https://api.cloudflare.com/client/v4/accounts/<account-id>/ai/v1` | `CLOUDFLARE_API_TOKEN` |
| **OpenCode Zen** | `https://opencode.ai/zen/v1` | `OPENCODE_API_KEY` |
| **Command Code** | `https://api.commandcode.ai/provider/v1` | `COMMANDCODE_API_KEY` |

- **Azure OpenAI** uses the v1 API with your resource key. Models are your
  **deployment names**: add each one as a **Custom model** (Azure's model list
  names base models, not deployments, so there is no Discover models).
  Requests send `max_completion_tokens`, which newer deployments require.
  Content-filter annotations are accepted; a reply Azure stops for content
  filtering is reported as a provider error. Deployments using
  **Asynchronous Filter** mode are not supported — use the default filter
  mode. Microsoft Entra ID tokens are not supported; use the resource key.
- **W&B Inference** fills its model list with **Discover models**. To bill a
  specific team and project, set `project = "team/project"` in
  `[api_settings.wandb]`; it is sent as the `OpenAI-Project` header, and
  nothing is sent when it is unset (W&B then uses your default project).
- **Cloudflare Workers AI** needs an API token with **Account > Workers AI >
  Read**. Put your account id (from the Cloudflare dashboard) in the URL
  above. The list ships with current Workers AI models (`@cf/...`); enter any
  other as a **Custom model**. To route through a named AI Gateway, set
  `gateway_id` in `[api_settings.cloudflare]` (sent as `cf-aig-gateway-id`).
  The `gateway.ai.cloudflare.com` compatibility endpoint is not used: it
  takes two credential headers, while this REST endpoint needs only the token.
- **OpenCode Zen** serves each model on one API style, and Chatbook uses the
  Chat Completions one, so its list ships with the Zen models that support it
  (DeepSeek, GLM, Kimi, MiniMax, Qwen Max, and the free models). GPT, Claude,
  Gemini, and the Qwen Flash/Plus models are on other API styles and are not
  offered. **OpenCode Go** is not offered either: it is a subscription meant
  for coding agents and requires a per-conversation session header.
- **Command Code** needs its Provider plan (or a GOAT, Pro, Max, or Team
  plan). Its Claude models are served only on the Messages API, so they are
  not in the list. Streams always include token usage.

#### Strata and PolyStrata

Connect to an already running server from **Providers & Models**. Choose
**Strata** or **PolyStrata**, enter its URL (default `http://127.0.0.1:8080/v1`),
then use **Discover models**, select the server's exact model ID, and save.
A server root, `/v1`, or `/v1/chat/completions` URL is accepted. Use the named
provider that matches your server so its settings and model list stay separate.
Chatbook connects over HTTP; start and manage the engine separately.

Leave credentials unset for a keyless server. If authentication is enabled,
configure the matching credential source in Settings. Both engines use
`STRATA_API_KEY` as their conventional server environment variable; the app can
read that variable or use the stored API key selected for that provider.

Streaming and non-streaming chat are supported. Reasoning effort accepts
**none**, **low**, **medium**, and **high**; a thinking-token budget is sent as
`reasoning_budget_tokens`. Native tools are enabled only when the selected model's
server metadata advertises both tools and tool calls, or an explicit per-model
setting enables them. Unknown chat templates keep the existing unverified replay
policy. SSE keep-alive comments do not appear in the reply.

Compatibility tests use the published APIs of
[Strata](https://github.com/Niko1221/Strata/blob/46c152a1310f77cd2f0ce2c7cd213962df14fe83/serve/server.py)
and [PolyStrata](https://github.com/VecSzn/PolyStrata/blob/504ff71d310a4a4d9dfcf9176978f68110814969/serve/server.py).
They exercise configuration, discovery, context metadata, tool capability and
actual client request/stream handling with scripted HTTP responses. Live inference
against these engines has not yet been qualified; a model's ability to follow tool
instructions still depends on its serving configuration and template.

#### Custom endpoints

A **custom endpoint** is a named endpoint entry you can template off any
provider — a localhost llama.cpp, a GPU box on the LAN, a rented
OpenAI-compatible server — saved in `config.toml` under
`[custom_endpoints.<slug>]`. Each entry runs as one of three families and
behaves exactly like that built-in provider pointed at another origin. The
editor refuses a base URL that **s** would refuse for that provider, such as
`http://-bad.corp:8080`, `http://127.1:8080` or one with a query, and says
why. An entry holding one in `config.toml` is not loaded: **Custom
endpoints** still lists it, as in "not loaded: Endpoint URL must not include
a query.", and counts it, with **Rename**, **Edit** and **Delete** (no
**Duplicate**), so you can fix or remove it there; a chat on it says the same
and points here.
An OpenAI-compatible endpoint's path is its API base, so a documented base
whose `v1` is not the last part, such as `https://api.deepinfra.com/v1/openai`
or Cloudflare's `https://gateway.ai.cloudflare.com/v1/<account>/<gateway>/compat`,
is accepted. A path that ends in, or runs past, an API route is not a base and
is refused: `/completions` (the legacy text route), `/chat`, `/embeddings`,
`/responses`, or `/chat/completions` with more after it:

| Family | Behavior |
|---|---|
| **llama.cpp** | The direct llama.cpp path, with llama-style base-URL normalization. A base URL typed without `http://` or `https://` is read as `http://` only for `localhost`, `127.0.0.1` or `[::1]`; the editor refuses any other, such as `gpu-box.lan:8080`, and an entry holding one in `config.toml` is skipped, as the other families already were. |
| **OpenAI-compatible** | The strict hosted-provider engine (see below) pointed at your URL — the same engine Databricks and the inference clouds use. |
| **Ollama** | The Ollama path, including its model-discovery fallback. |

In `config.toml` an entry's `family` is `llama_cpp`, `openai_compatible` or
`ollama`; any other value keeps the entry from loading, as in "not loaded:
Unknown endpoint family: vllm."

Entries show in the Console provider list under their display name (their
provider id is `custom-ep:<slug>`), each with its own cached model list.
Sampling and generation settings are never copied from a template — they
stay governed by the per-provider defaults chain. Credentials follow the
usual precedence — `api_key_env` (a variable name; the safer form) wins over
a stored `api_key` — and endpoint displays never show the key.

**Sampling params.** An entry can carry its own sampling values in a
`[custom_endpoints.<slug>.params]` table. They apply when an agent run sends
work to the entry — a sub-agent spawned onto it, or a chat an agent run
creates on it — where they rank below Console's saved per-provider defaults
and above `[chat_defaults]` (the whole order is under [Routing sub-agents to
other providers/models](console/agent-runs-and-tools.md#routing-sub-agents-to-other-providersmodels)).
A Console chat you switch to the entry yourself does not read them. The
**Params** box in "New endpoint from template" writes this table (one
`key = value` per line; empty means none) and refuses a bad value before
**Create**. After that the table is edited in `config.toml` only: **Edit**
and **Rename** keep it as it is.

```toml
[custom_endpoints.gpu-box.params]
temperature = 0.2
max_tokens = 4096
reasoning_effort = "low"
```

| Key | Accepted values |
|---|---|
| `temperature` | a number from 0.0 to 2.0 |
| `top_p`, `min_p` | a number from 0.0 to 1.0 |
| `presence_penalty`, `frequency_penalty` | a number from -2.0 to 2.0 |
| `top_k` | an integer, 0 or more |
| `max_tokens` | an integer, 1 or more |
| `seed` | an integer, 0 or more |
| `thinking_budget_tokens` | an integer, 1024 or more |
| `reasoning_effort` | `"none"`, `"minimal"`, `"low"`, `"medium"`, `"high"` or `"xhigh"` |
| `reasoning_summary` | `"auto"`, `"concise"`, `"detailed"` or `"none"` |
| `verbosity` | `"low"`, `"medium"` or `"high"` |
| `thinking_effort` | `"off"`, `"low"`, `"medium"`, `"high"`, `"xhigh"` or `"max"` |

A number key also takes an integer (`temperature = 1`), but an integer key
does not take a decimal (`max_tokens = 4096.0` is refused). `true`, `false`,
`inf` and `nan` are never valid, and any other key, `stop` and `streaming`
included, is refused. An entry holding an invalid value is not loaded:
**Custom endpoints** lists it with the first problem, as in "not loaded:
'temperature' must be between 0.0 and 2.0", and a chat on it reads "Provider
blocked: this custom endpoint is not loaded: 'temperature' must be between
0.0 and 2.0. Fix it in config.toml (see 'Custom endpoints' in the User
Guide's Settings page), or delete the entry in Settings ▸ Custom
endpoints." A `params` value that is not a table drops the whole entry: it
is not listed, and a chat on it reads "Provider blocked: this custom
endpoint is no longer configured."

**The strict engine behind OpenAI-compatible.** OpenAI-compatible
custom-endpoint entries — the `custom-ep:<slug>` registry entries — execute
through the shared strict hosted-provider engine rather than the old
per-provider handler. The built-in `custom`/`custom_2` slots are not part
of this swap: they keep the legacy handler regardless of the switch below.
The base URL, credential, saved sessions, and reasoning behavior are
unchanged — what changed is response validation and request strictness:

- **Tolerant parsing, only where long-tail servers proved it.** Unknown
  shape-safe extra fields at the top level of a response or stream event are
  ignored; unknown extra keys on a choice or message are ignored when their
  value is `null`; and exactly two non-null choice extras are allowlisted
  (`logprobs` as an object or null, `stop_reason` as a scalar). Anything
  else that deviates from the OpenAI shape — a malformed `choices` list, a
  message that is not an object, a broken tool call — still fails closed
  with a clear error instead of returning a half-parsed reply.
- **Keyless servers keep working.** An entry with no credential sends no
  `Authorization` header at all (the engine's keyless mode); an entry with
  a resolved key sends it as a bearer token, exactly as before.
- **Your `[api_settings.custom]` fallbacks still apply**, including the
  defaults when the section is silent: `streaming = false` and
  `max_tokens = 4096` (plus timeout/retry values). Console sends its own
  **Streaming** choice with every request, on by default, so that
  `streaming = false` applies only to a caller that sends none. Sampler
  and generation keys (`temperature`, `top_p`, `top_k`, `min_p`,
  `max_tokens`, `seed`, `stop`, `response_format`, and the legacy
  `temp`/`maxp`/`topk`/`minp` spellings) are read from the section, and
  explicit per-send values win.
- **Stricter request handling than the legacy path.** Sampler values are
  validated to the `[0, 1]` range — an out-of-range `temperature` is
  rejected with an error instead of forwarded. When no `[api_settings.custom]`
  value supplies a temperature, the payload omits the sampler entirely (the
  server default applies) — the legacy path sent `temperature = 0.7`.
  `top_logprobs` without `logprobs = true` is an error (the legacy path
  silently dropped it).
  String spellings like `streaming = "true"` are no longer coerced — use a
  real boolean. And the section-level `tools`, `tool_choice`, `logit_bias`,
  `presence_penalty`, `frequency_penalty`, `n`, and `user` keys are no
  longer read from the config section on this path (per-send values still
  work); move any pinned section values into the chat defaults chain.
- **Rollback switch.** If a long-tail server misbehaves under the engine,
  set `custom_endpoints_use_engine = false` under `[console]` in
  `config.toml` to return every OpenAI-compatible custom-endpoint entry to
  the legacy handler. The built-in `custom`/`custom_2` slots never execute
  through the engine, so the switch does not affect them. It defaults to
  `true`; any value other than an unquoted `true`/`false` (for example
  `"false"` in quotes) also selects the legacy handler and logs a warning; flip it only to isolate a suspected engine regression, and please
  report the server's response shape so the tolerant profile can be widened
  with evidence.

**Creating one.** In Chat settings, the **New endpoint…**
button sits with **Endpoint** (it appears for providers that take a base
URL, and whenever named endpoints exist). It opens "New endpoint from
template": pick a template — the "OpenAI-compatible (blank)" starter, any
provider, or an existing named entry (as a duplicate) — adjust the prefilled
**Family**, **Endpoint**, and **Models**, give it a **Display name** (the
slug is derived from the name), and press **Create**. The entry is written
to `config.toml` immediately; the modal lists the models the new server
serves and opens Switch model's pick mode on the entry, so the chat moves
only once you pick one of its models (see the Console guide's Chat
settings). **Cancel** leaves config untouched. Because entries are durable config, selecting one never trips
the "Endpoint not saved" block, and conversations using them survive
restart.

This page's **Custom endpoints** disclosure, under **Advanced**, manages them. Each row reads
*name · family · safe URL · model count*, with three actions:

| Action | What it does |
|---|---|
| **Rename** | Changes the display name only — the slug (the id conversations reference) never changes. |
| **Edit** | Rewrites **Endpoint**, **Env var**, and **Models**. Existing conversations re-resolve the URL on their next send. |
| **Delete** | Blocked while any conversation still uses the entry: the status line names them and reveals **Detach references**, which keeps each conversation's current endpoint as conversation-only and then deletes the entry. Switching those conversations' provider first also unblocks it. Detach is refused, and nothing changes, when any conversation would keep an endpoint its new provider refuses (the entry's URL, or the conversation's own). For an OpenAI-compatible base only a named endpoint accepts (such as `/v1/openai`), the status line says those conversations would lose their endpoint and the entry keeps working, so switch their provider first. For an entry URL that both readings refuse (such as one with a query), it says to fix it with **Edit**, or switch those conversations' provider, then delete the entry. When the entry's URL is not one of the refused URLs (every refused one is a conversation's own endpoint), Edit cannot help, so it says to switch those conversations to another provider, then delete the entry. An entry whose family Chatbook does not know (one written by hand in `config.toml`) has no provider to move conversations to, so Detach is refused with that reason; switch those conversations to another provider, then delete it. |

An entry can also be your saved default provider. Settings then names it by
its display name, and its readiness is the family's readiness plus the
entry's own `api_key_env` rule. Providers & Models shows the entry's own
facts, read-only: **Endpoint** is the entry's base URL, the inspector's
**config key** disclosure gives its **Endpoint key** as
`custom_endpoints.<slug>.base_url`, and the API key row reads **this
endpoint** beside where the key comes from — "env var `<NAME>`", "saved in
this endpoint", or "none required by this endpoint" (never the key itself,
and never the family's own `[api_settings]` key). **Test (t)** checks the
same facts and names the entry's URL. Providers & Models cannot save a named
endpoint, so its Model, Endpoint, API key, Env var, Context window, Generation
defaults, and model discovery controls are disabled for one; **Edit this
endpoint in Custom endpoints** opens that disclosure with the entry's editor. Picking
another provider enables those controls again.

If the entry's `api_key_env` is not a valid environment variable name (for
example `gpu-key`, hand-edited into `config.toml`), the entry stays listed
but is not ready: Overview reads **Not ready · check settings** and
Providers & Models' API key row reads **this endpoint** with "invalid Env
var · edit this endpoint". Fix it with **Edit ▸ Env var** (letters, digits,
and underscores, not starting with a digit). A stored key on the entry still
works meanwhile. An entry that is not ready for another reason (its variable
is not set in your shell, say) reads "not ready · Test (t) says why": press
**t** and the result's **Key** row names what to set.

If the entry the default names no longer exists (for example, it was removed
from `config.toml` by hand), Overview reads **Not ready · unsupported**
and Providers & Models' API key row reads **this endpoint** with "not found ·
choose another provider". Pick another provider, or recreate the endpoint.

A hand-edited default that is not a provider id at all — `custom-ep:` with
no slug, `foo:bar`, or an uppercase `CUSTOM-EP:<slug>` (endpoint ids are
lowercase) — reads **Not ready · unsupported**. Pick a provider in
Providers & Models.

The two built-in Custom OpenAI-compatible slots (`custom`, `custom_2`) are
listed below the entries once they have a configured endpoint, each with a
one-way **Convert to named endpoint** action: it creates a registry entry
from the slot's URL and models and leaves the slot untouched. Converting
carries an env-var reference but **not** the slot's stored API key — set an
env-var reference via **Edit ▸ Env var** (and export that variable), or the
converted endpoint will fail authentication.

### Core — Speech & TTS

Application-wide speech and text-to-speech defaults — which TTS provider
speaks by default, with what model, voice, output format, and speed — plus
per-provider setup. The pane opens with a two-line scope banner — "Editing
application-wide Speech & TTS defaults — Speech Studio preferences stay
separate." and "Voice profiles: Speech Lab (open it from the actions below).
Per-character voices: the Roleplay character editor." — because this pane
deliberately does *not* talk to any server: "Settings reuses accepted
in-memory observations only. Open Speech Lab to test the server or refresh
models and voices." Ordinary **Save** "validates and persists locally. Use
Speech Lab for connection tests, discovery, generation, and playback."

| Card | What's in it |
|---|---|
| **Global defaults** | A status line ("Default voice setup: …"), the default voice-profile row, **Default TTS provider** (audio.cpp, OpenAI, ElevenLabs, Kokoro, Chatterbox, Higgs, AllTalk), model policy (**Exact** / **First available**), **Model value** — a dropdown of the provider's known models plus **Custom…** for an exact ID (a saved unknown ID stays selectable as "(custom)"), voice policy (**Exact** / **Server default**), **Voice value** — a dropdown of the provider's known labeled voices plus **Custom…**, with a **Browse in Speech Lab** button beside it to preview voices first, **Output format** (MP3 / Opus / AAC / FLAC / WAV), and **Speed (0.25-4.0)**. Capability limits are stated inline — "audio.cpp requires WAV output and speed 1.0." — and validated before Save. Save also refuses a format other than WAV while OpenAI is the default provider and its Base URL ends in `/tts` (pocket-tts's own API, which returns WAV only; see [OpenAI-compatible TTS](openai-compatible-tts.md)). |
| **Provider setup** | A **Configure provider** picker for editing any provider's setup without switching the default ("Configure provider does not change the Default TTS provider."), plus a "Current status: …" readiness line. Local providers (Kokoro, Chatterbox, Higgs) open with their install/readiness fact inline — "Local Kokoro: not installed — install the extra 'tldw_chatbook[local_tts]' and restart Chatbook first." — and the Kokoro form names its model files ("kokoro-v0_19.onnx (~300 MB) plus voices.json") with a pointer to the download utility. Credentials get Set / Replace / Clear dialogs: the editor "starts empty", stores "a local config secret; an environment variable is safer and more portable", and Clear "removes only the local-config value. It cannot change a process environment variable." A saved OpenAI or ElevenLabs key that is still encrypted is not counted as a credential: its row reads "Saved API key is still encrypted — re-enter or clear it.", the inspector's provenance reads "Saved API key is still encrypted", and the provider reads as incomplete; **Replace credential** and **Clear saved credential** still work on it. When the provider's environment variable is set, the inspector adds "Saved API key is still encrypted — re-enter or clear it." instead of calling the saved key a shadowed fallback. Chatterbox and Higgs group their fields into collapsible sections (Compute and generation / Voice and processing / Streaming, and Model and voice / Compute / Generation). |
| **Configuration inspector** | Read-out of the selected setup and where each value comes from ("Selected provider setup source: …"). |
| **Realtime engine** | "Optional low-latency voice engine for the Console's hands-free loop (Ctrl+Shift+H)." — a switch plus its engine fields; off means the record → transcribe → reply → speak pipeline is used as before. Also the pipeline loop's tuning knobs: **Send delay (seconds)** (blank keeps the 1.5s default) and **Acoustic barge-in (headphones)** (voice-interrupt a spoken reply; no echo cancellation, headphones expected) — see [Voice & hands-free](console/voice-and-hands-free.md). |

Buttons: **Save**, **Revert**, **Restore Non-secret Defaults** (draft-only;
its tooltip and the result line name exactly what resets — global defaults
and the selected provider, with saved credentials and environment-owned
values untouched), **Open Speech Lab**.

The Voice value dropdown shares a row with **Browse in Speech Lab** when
there is room; narrow forms stack them. Both remain reachable with Tab.

**This is the one draft category that will not let you walk away silently.**
Leaving Speech & TTS with unsaved edits raises "Unsaved global Speech & TTS
settings — Save these application-wide changes before continuing, or discard
them?" with **Cancel** / **Discard and continue** / **Save and continue** —
the draft is resolved, not kept, and the State banner says so: "leaving
Speech & TTS resolves this draft: save or discard first" (task-2708).

### Interface — Appearance

"Settings owns launch visual defaults. Open the Theme category for full theme
editing and deeper visual preview." **Global visual defaults** leads with a
read-only **Theme** row — "\<Launch theme\> (launch default) · active: \<Active
theme\>" (or "launch default missing: \<id\> · active: …" if that theme is no
longer registered — the Theme picker shows the same case above its list, as
"Launch default missing: \<id\> — Use any theme to fix it") — and an **Open
Theme** button that jumps straight to the
Theme picker, highlighting the launch default (not whatever's merely active,
if the two differ); Appearance itself no longer sets or saves a theme. Below that:
**Palette limit (themes)**, **Web font size (px)**, and **Density**; **Motion
and scrolling** holds **Character expressions**, an **Animations** checkbox,
and **Reduce motion**, **ASCII glyphs**, and **Smooth scrolling** toggles. **ASCII glyphs**
swaps the app's own markers (status glyphs, expand chevrons, the staged-attachment 📎) for
plain-text stand-ins such as `[x]`, `>` and `[+]`; file, branch, task and agent names keep
their own characters. **Shared Library rail**
remembers whether the rail and destination Items panes are open. **Automatic
width** follows the 3:13 Library-to-canvas proportion plus five cells, bounded to 29–39 cells
when space allows.
**Custom width** enables explicit preferences (Library 24–48, Items 32–72);
ordinary layouts may temporarily shrink the rail to preserve 40 content cells,
and adaptive readers may collapse or prioritize panes. **Reset layout** restores
both panes open, automatic width, a 36-cell dormant Library preference, and
50-cell Items preferences. Below 64 columns, ordinary routes show either the
rail or canvas and provide **‹ Library** (or **< Library** with ASCII glyphs)
to return. Responsive compression, collapse, resizing, and mode changes are
temporary and never saved.
**Preview and boundary**
summarises what a save will touch. **Preview** checks the draft — density and
the other non-theme fields — and persists nothing ("Appearance defaults are
valid; Save persists them. Try themes in Settings ▸ Theme."). It no longer
touches the theme: to try a theme without saving, use **Try** on the Theme
picker instead.
Some launch-only fields are less immediate than they look (see
[Quirks](#quirks--troubleshooting)); Library layout changes refresh mounted
Library readers after a successful save.

### Interface — Theme

Theme now opens on a **picker**, not the editor. Every theme, including one
you save, gets frame lines and field edges at 3:1 or more against its own
backgrounds: when a theme loads, Chatbook works that colour out from its
surface colours. It does the same for a focused button's fill, so a focused
button never blends into its card more than the same button unfocused. A
**Filter themes** box
narrows the list live, by theme name or id (not by group words such as
"built-in" or "shipped" — the group headings already sort by those). Below it, one grouped,
scrollable list holds every theme: **YOUR THEMES**, **SHIPPED**, then
**BUILT-IN** (the themes that come with the Textual framework) — each group's heading shows a count
while you're filtering (e.g. "SHIPPED (12)"); the headings are bold, muted
text, not greyed-out rows. Every row paints a seven-colour
strip plus word markers, never colour alone: **active** on the theme running
right now, **launch** on the configured launch default, and **overrides
shipped** / **overrides built-in** when one of your saved themes shadows a
theme of the same id. Two themes whose names read the same (Textual's
`solarized-dark` and the shipped `solarized_dark`) are told apart by their
origin — "Solarized Dark · built-in" and "Solarized Dark · shipped" — and
only fall back to the id when both come from the same group. Each row stays
on one line: when the list is too narrow (e.g. at 80x24), the row keeps at
least ten cells of the name and gives up the rest in this order — "overrides
built-in" shortens to "overrides", then that marker goes, then the strip drops
to three colours, then **launch** goes; **active** always stays. Only then is
the name cut short with "…". Whatever the highlighted row had to shorten or
drop is spelled out on the line under the list — e.g. "launch default ·
overrides built-in" — so it stays visible even when the preview card is
scrolled out of view; the line is blank when the row already shows it all.
Moving the
highlight (mouse, **↑**/**↓** or **j**/**k**)
repaints the **preview card** on the right — a title line ("\<name\> ·
dark/light · yours/shipped/built-in", the origin named once even for a
name like "Solarized Dark · built-in") and a live swatch preview — without
touching the app you're actually using. The list takes all the height the
detail pane has (at full-screen sizes it no longer stops at 24 rows), and the
highlighted row is filled in the theme's primary text colour as well as bold.
When the picker is narrower than 100 columns (a mid-width terminal), the card
moves below the list instead of squeezing both. If the configured launch default no
longer exists (its file was deleted or renamed outside the app), a notice
appears above the list — "Launch default missing: \<id\> — Use any theme to
fix it" — the same wording Appearance's summary row uses; using any theme
clears it.

Entering Theme — from the rail or Appearance's **Open Theme** — puts focus
in the list, so these keys work at once.

**Keys**, active while the list has focus: **Enter** (or the **Use this
theme** button) — switch to the highlighted theme now *and* save it as the
launch default; **t** — **Try** it for this session only, without saving
anything; **c** — **Clone**, **n** — **New**, both of which open the full
editor below, pre-loaded from the highlighted theme; **i** — **Import…**,
which prompts for an external theme file's path; **↑** on the list's very
top row returns focus to the filter box instead of wrapping to the bottom.
When the highlighted theme is one of **yours**, three more keys work: **e** —
**Edit** it in place (no `_copy` suffix, unlike Clone), **r** — **Rename**,
and **Delete** — remove it. These three, plus **Export**, have no effect on a
shipped or built-in theme (Clone or New it first to make your own copy).
While the list has focus the footer lists these keys; **F1** lists them too.
**F6** / **Shift+F6** cycle focus through rail → detail pane → Scope Inspector
as everywhere else on this screen. With no match, the list shows "No themes
match '\<text\>'" with a **Clear filter** button under it, the preview card
is empty, and Enter does nothing; **New** (**n**) still works and starts from
the theme you are running. Clearing the filter (the button, or deleting the
text) returns the highlight to the theme you had before filtering, or else to
the active theme.

A **Try** or **Use** reveals a **Revert** button labelled "Revert to \<theme\>"
— the theme that was active before that change (chained across repeated
Try/Use, so one Revert always lands back where you started); it disappears
once pressed. Renaming a theme the pending Revert would return to makes it
return to the new name instead, and deleting that theme drops the Revert
button, so it never targets a theme that no longer exists. When a persisted Use captures a moment where the active theme
and the launch default already disagreed (e.g. an earlier Try left the
active theme unsaved), the label also names the launch default: "Revert to
\<theme\> (launch: \<launch theme\>)". If that earlier launch default is no
longer a registered theme (the "Launch default missing" case), Revert does not
write it back: the label reads "Revert to \<theme\> (launch unchanged)" and
the saved launch default stays as it is. The Revert button hides whenever
pressing it would change nothing — its theme is already the one running and
the launch default would not change (e.g. you switched back by hand). Switching back to a
theme you used recently in this session (Revert, or returning to an earlier row) is
faster than the first switch to it: the app keeps the styling it built for your last
four themes. Toasts name what happened: Try says
"Trying \<name\> for this
session"; Use switches at once and saves the launch default in the
background, then says "\<name\> is now your theme (was: \<previous\>)" (quitting
waits for that save to finish; a Revert or palette switch right after Use
drops that toast, since it no longer holds — and Revert, too, saves in the
background and always lands after Use's save); if saving
the launch default fails, Use still applies the theme for the session and
says so ("\<name\> applied; the launch default was not saved") — nothing
crashes and Revert stays available. If the save lands but the in-process
config cache fails to refresh, Use's toast instead adds "; configuration
refresh failed — reopen Settings to refresh". One shared helper builds this
toast, so the command palette's "Switch to \<theme\>" command — which also
persists like Use — shows the exact same wording, cache-refresh warning
included.

The card's buttons come in three groups, a blank row apart: switching —
**Use this theme** and **Try**, with **Revert** under them when it applies;
creating — **Clone**, **New** and **Import…**; and, for **your themes** only,
**Edit**, **Rename**, **Export** and **Delete**. Each group is one row when the
card is at least 48 columns wide; on a narrower card (always at compact
width) every button takes its own full-width row. The your-theme group is
visible only when the highlighted theme is one of yours (a shipped or built-in theme shows neither
the row's buttons nor its keys; Clone or New it first). An empty YOUR THEMES
group shows a disabled "(none yet)" row instead. The themes folder is read in
the background: the first time the picker opens, YOUR THEMES shows a disabled
"Loading your themes…" row until the read finishes, and after a file action
or Back from the editor the previous list stays up until the new one arrives.
File actions (Save, Save as…, Rename, Delete, Import…, Export) also read and
write in the background, and so do **Edit** on one of your themes and the
editor's **Reset** (they read the theme file): after Edit the picker stays up
until the file is read and the editor then opens on that theme (opening
another theme or leaving Theme first cancels the older open, Back cancels a
Reset still reading, and editing again before it lands skips the Reset with
a notice, keeping your new edits) — so the screen stays responsive with many saved
themes; they run one at a time, and a second one started meanwhile waits for
the first — even one started after you left Theme and came back. Leaving
Theme or quitting mid-action does not cut it short — including an action
you confirmed in its dialog. Quitting waits up to five seconds in all for
running file actions and the launch-default save together, and starts no new
file action ("Theme file action not started: the app is quitting"). An action finishes only its own file once you have moved on
(Back, or opened another theme): it does not change what the editor now shows,
and if it would have needed a confirmation it skips it and says so ("Did not
delete '\<name\>': the theme editor changed meanwhile. Delete it again.").
Leaving the editor while a Save is still running does not ask about unsaved
changes: Back and leaving wait for the Save, and stay in the editor, edits
kept, if it fails (its toast says why) or asks to overwrite.
**Edit** opens the full
editor on the saved file, in place — unlike Clone, it does not append
`_copy`. **Rename** and **Delete** ask first, and every theme dialog names
the theme as the list shows it together with its file ("'Warm Paper'
(warm_paper.toml)"): Rename opens a name prompt ("Rename theme 'Warm Paper'
(warm_paper.toml)"); a name already in use ("Name taken: '\<new\>'") or an
invalid one shows its reason inside the prompt, which stays open with what
you typed so you can correct it. Renaming your launch default updates the
saved launch default to the new name without changing the theme you are
running (if it is the running theme, the app follows it to the new name). **Delete** confirms ("Delete the saved theme
'\<Name\>' (\<file\>.toml)? This removes the theme file and cannot be undone."),
and when the theme is in use the dialog says what happens next: "It is your
current and launch theme; the app will switch to Textual Dark and launch
with it.", "It is your launch theme; the app will launch with Textual Dark
from now on.", or "It is your current theme; the app will switch to your
launch theme, \<Name\>." (Textual Dark if that launch theme is missing). If the
deleted theme is both the launch default and the one on screen, the launch
default and the running theme both reset to Textual Dark and the toast says
so; if it is the launch default but not the one on screen, only the launch
default setting resets to Textual Dark — the running theme is left alone —
and the toast says "launch default reset to Textual Dark"; if it was merely
active (not the launch default) it switches to your launch default instead;
and either way, deleting a saved theme that reuses a shipped or built-in
name (say `nord`) brings the original back. **Export** asks where to write
the saved file, prefilled with `~/Downloads/<name>_theme.toml`. The path must
be absolute, end in `.toml`, and be in a folder that already exists (only the
Downloads folder is created if missing) other than the themes folder — however
it is spelled (`..`, a symlinked folder, a different letter case); a
folder, symlink or other non-file at that path is refused. Each refusal shows
inside the prompt, which keeps what you typed. An existing file is replaced
only after an "Overwrite export" confirmation;
on success the card shows "Exported to \<full path\>" with a **Copy path**
button (copies the path to the clipboard and confirms "Path copied") — the
row clears the next time you highlight a different theme.

A saved file that can't be read — invalid TOML (the card names the line
and column, e.g. "not valid TOML (line 3, column 1)"), a missing or unparseable
primary colour, a `[colors]` key that isn't one of the ten base colours, a
colour that isn't `#RGB`, `#RRGGBB` or `#RRGGBBAA` ("invalid colour 'secondary'"), or
a name containing control characters ("name has control characters"), a
name starting with a reserved prefix ("reserved name"), a symlinked or
hard-linked file ("not a regular file"), or a second file claiming a name
another file already holds ("duplicate of '\<name\>'"; the app uses the
later file) — is not hidden: it appears under YOUR THEMES as "\<name\> (unreadable)", with
the reason as both a short label on the card — shown in place of the preview,
which a broken file can't paint — and every disabled button's tooltip. It is listed even when its file name matches a shipped or Textual
theme (a corrupted `nord.toml` shows as "Nord (unreadable)" beside Nord).
Use, Try, Clone, New, Edit, Rename and Export are all disabled on that row;
pressing one of their keys shows the reason instead. Only **Delete** works,
so a broken file can always be cleared — except a symlinked (even a
dangling symlink) or hard-linked one, which the app never writes through or
replaces: Delete, Save, Save as, Import and Rename onto that name all say
"'\<name\>.toml' is a link, not a regular file; remove it outside the app".
Such a file is also skipped at startup, so it never registers a theme —
a linked `nord.toml` shows only as "Nord (unreadable)" under YOUR THEMES,
next to the shipped Nord it would otherwise have replaced. That one file no
longer makes the whole themes folder read as unavailable. Control characters in anything a
theme file puts on screen — an error, a key, a value — show as `?`.

**Import…** (the button beside New, or the **i** key) brings a theme file
from outside the app into YOUR THEMES. A modal ("Import theme — full path to a .toml file") prompts for its path —
typed, pasted (quoted or not), or dropped from Finder or a terminal, which
unescapes every backslash-escaped character a drop pastes on macOS
(`My\ \&\ Theme.toml`). The file must be a real `.toml` under 64 KB with a valid
`[colors].primary`, using only the ten base colour keys — a stray
`variables` or `dark` entry under `[colors]`, a colour that isn't `#RGB`,
`#RRGGBB` or `#RRGGBBAA` (the editor's own rule: "background: 'blue' is not
#RGB, #RRGGBB or #RRGGBBAA" — no names or `rgb(…)`), invalid TOML, or a name that isn't
filename-safe, contains `[`, contains control characters, or starts with
`custom_` or `unreadable:` each refuse with a specific reason and write
nothing. The reason shows inside the Import prompt, which stays open with
the path you typed; invalid TOML names the parser's line and column ("File
is not valid TOML (line 3, column 1)"). A `[variables]` entry that isn't a colour,
a text style or `auto NN%` is dropped with a warning instead, the same as Save.
`auto NN%` is kept on `text`, `text-muted`, `text-disabled`, `link-color`,
`link-color-hover`, `block-cursor-foreground` and `button-color-foreground`, and
on a name the app does not use; every other built-in name drops it. A text style
on a built-in colour name is dropped too, and so is a colour on a built-in
text-style name such as `link-style`. `none` is a text style on its own only:
`none bold` is dropped on any name. Importing a name you already have asks first ("Replace the saved
theme '\<Name\>' (\<file\>.toml)?"); Cancel leaves the existing file byte-for-byte
unchanged. On success the picker highlights the new theme and shows
"Imported '\<name\>'". A valid theme file copied straight into the themes
folder while the app is running is not listed until you **Import…** it or
restart the app.

**Clone**, **New** or **Edit** swap in the full editor below, behind a **Back
to themes** button; the editor no longer has its own theme list — the header
says what you're editing ("Editing \<name\> · copy of \<source\>" for Clone,
"· new" for New, "· saved theme" for Edit). It keeps a **Name** box (live for
anything but the two Textual built-ins) and a **Dark theme** On/Off toggle.
**Actions**: **Try** previews the palette **for this session only** and
writes nothing (no Save needed); **Save** stores it as a TOML file in your
profile's `themes/` folder, registers it at once — so it appears in the
picker's YOUR THEMES group and the palette's "Theme: Switch to…" list without
a restart — and returns you to the picker with that theme highlighted (built-
ins can't be overwritten, and saving over another saved theme asks first); if
the theme you just saved is the one currently running, it repaints live so it
is never stale. Save no longer sets the launch default itself — use the
picker's **Use** for that. **Save as…** prompts for a new name ("Save theme
as", pre-filled `\<current\>_copy`) and always confirms an overwrite, even of
the loaded theme's own name, since Save as always means a new file. Save, Save as and Rename refuse a name
starting with `custom_` or `unreadable:` ("names starting with 'custom_' or
'unreadable:' are reserved") — the app uses those prefixes for its own
entries; like
Save, it then returns you to the picker with the new theme highlighted, not
back into the editor. **Reset** reloads it as last saved;
**Generate from Primary** derives a palette from the primary colour. **Color
Palette** is ten hex boxes, Primary through Error, each with a swatch showing
the colour and its hex; an invalid value marks the box and the swatch reads
"Invalid — use #RRGGBB". **Color Presets** fill the colour chosen in the
**Presets fill** box (Primary by default), by click or by focusing a swatch
and pressing Enter or Space. The **Live Preview** is a Console-shaped stub
that repaints as you type; on a wide window it sits beside the palette so
your edits show without scrolling (narrow windows stack it below). A theme cloned from a shipped one keeps that
theme's extra readability colours (muted text, footer keys, input selection)
through Try, Save and Export — they are stored in a `[variables]` table in
the TOML. They are tuned for that palette, so once you change any base
colour or the dark flag they are dropped and derived from your colours
instead. A `[variables]` entry that is not a colour, a text style or `auto NN%`
is skipped with a warning when the theme loads. `auto NN%` is kept on `text`,
`text-muted`, `text-disabled`, `link-color`, `link-color-hover`,
`block-cursor-foreground` and `button-color-foreground`, and on a name the app
does not use. Every other built-in name drops it (`surface-lighten-2`,
`block-cursor-blurred-background`, `primary`, `text-primary`, and also names
that read like a text colour, such as `footer-key-foreground` or `scrollbar`),
and the theme's own colour is used. A text style (`bold`, `italic`,
`underline`, `reverse`, `strike` and `dim`, alone or together, or `none` on
its own) is kept on a built-in
text-style name (`link-style`, `link-style-hover` and the `…-text-style` names
such as `block-cursor-text-style`) and on a name the app does not use; on a built-in colour
name it is skipped, and so is a colour on a built-in text-style name. `none`
beside another style (`none bold`) is skipped on any name. **Back** — or **Esc**
twice (the first releases the field you're typing in, the second acts as
Back) — returns to the picker; with unsaved edits it asks **Stay**, **Discard**, or **Save**
(Escape stays) — the same prompt appears if you switch to a different
Settings category while the editor is open, or leave Settings altogether
(the tab bar, the command palette or a shortcut) or quit the app, and a Save that needs an
overwrite confirmation or a valid name keeps you on the editor either way.
Changing only the **Name** box counts as an unsaved edit. The editor's
**Try** lasts only while you're in the editor: leaving it any way but
**Save** — **Back** with nothing unsaved, **Discard**, a category switch or
leaving Settings — puts back the theme that was running when you opened
the editor (unless you switched themes elsewhere since, e.g. from the
command palette; that choice stays). After **Save** or **Save as…**, the
saved theme is the one applied, under its saved name.
While the editor has unsaved edits, the rail shows **Theme \***, and the Scope
Inspector's header and its "Unsaved theme changes" row both say so.

While a backup or recovery holds the theme files, YOUR THEMES shows a
disabled "Theme files unavailable while backup/recovery is in progress" row
beneath the saved themes it last listed (they stay grouped as yours), and
Edit, Rename, Delete, Export and Import (list keys and picker buttons alike)
are disabled with that same reason as a tooltip — Use
and Try still work, and so does the editor's Try, but the editor's Save and
Save as are disabled with the same tooltip too, since both write a file. The
card's buttons are bracketed chips — Try, Save, Reset and (on the picker)
Delete keep their colour as label and brackets even when focused — and each
preset swatch is framed by thin side rules that thicken into brackets when it
has focus, so a preset close to the card colour still reads as a cell.

### Interface — Splash Screen

Auto-saved. Under **Startup defaults**, **Default card**, **Enabled**, **Show
progress**, and **Skip on keypress** save the moment you change them, while
**Duration (s)** and **Animation speed (x)** save when you press **Enter** in
the box. **Gallery** lists every card with a live preview — **Play selected**
replays it; **Default card** above the gallery selects the startup card.
A pending write shows **Saving** without moving keyboard focus. A failed file
write restores the saved value; a successful write followed by a configuration
refresh failure keeps the saved value and reports the refresh problem.
Newer text typed while a write is pending stays in the box; press Enter again
after it finishes to save that edit.
These preferences take effect **at the next launch**; the gallery preview is the only in-session
feedback.

**Skip on keypress** does what it says: with it on (the
default), any key pressed while the splash is up dismisses it and boot
continues immediately. That key is consumed by the splash and does nothing
else — pressing `F4` mid-splash skips to the app's normal startup screen
rather than jumping to Settings. The one exception is `ctrl+q`: it quits
straight away, splash or not. Turn the setting off and the splash always
runs its full **Duration (s)**, with keys routed exactly as before. Before the
fix the setting was inert: the splash was never focused, so it never saw a key.
While the skip is on, the splash says so: a dim **Press any key to skip** line
sits at its bottom edge.

A profile's very first launch plays no splash at all, so setup opens straight
away; the splash starts with the next launch. Random picks never include the
joke and persona cards (the "JULES" intro and character select, the arcade
high-score table, the old-film "Starring YOU" card); choose one by name as the
**Default card** if you want it. With **Reduce motion** on (Appearance), or the
`TLDW_REDUCE_MOTION` or `NO_MOTION` environment variable set when chatbook
starts, the card is drawn as a still frame. `TLDW_REDUCE_MOTION` set to `0`,
`false`, `no` or `off` does the opposite: the card animates even with **Reduce
motion** on. `NO_MOTION` only ever turns motion off, so a false word there counts
as unset. The environment variable is read at launch only and is never written
to config.toml. Setup's Appearance step offers
the same choice as **Startup animation: Off / Short (2 s) / Full**.

### Interface — Console Behavior

Most controls are drafted. Groups marked **applies immediately** save as you edit.

| Group | What's in it |
|---|---|
| **Model thinking presentation** | **Show model thinking** is on by default and applies immediately. Off hides displayable and **Thinking · unavailable** rows only; capture, persistence, replay policy, and token accounting continue unchanged. This is a device-local presentation preference, not a request for hidden chain-of-thought. |
| **Exchange capture** | Capture future exchanges, optional PII masking, and Safe/Full viewing are separate choices. Use **Apply exchange capture** to save; choosing Full requires **View Full** confirmation. See [trace viewer consent and recovery](console/semantic-trace-capture.md#safe-and-full-are-views-of-one-trace). |
| **Rail presentation** | **Stack collapsed rail labels** is off by default, so the collapsed handles read **Context ▸** and **Inspector** horizontally. Turn it on to use narrower three-column handles with the letters stacked upright. Save the category, then return to Console to see the new style; no restart is required. |
| **Status row placement** | A **Status row** choice, **Above composer** or **Below composer**, above by default: where the Console status-chip row (Provider, Model, Tools, …) sits relative to the composer input. Writes immediately — no save, no draft — and takes effect when you return to Console. |
| **Composer paste handling** | An Enabled/Disabled toggle plus **Threshold (chars)** (1–100000): "Collapse large pasted chunks only when they exceed the threshold." Normal typing stays literal and the message actually sent is unchanged. |
| **Chat images** | One **Render linked images** checkbox, off by default: "Render images linked in assistant replies (remote fetch)." and "Applies immediately. Off by default: fetching a model-suggested link reveals your IP address to that host." Like Status row placement, **this control writes immediately** — ticking it takes effect at once ("Linked images saved."), with no save and no draft. |
| **Parallel agent runs** | **Max parallel agent runs**, read live, so it applies to the running app once saved. |
| **Agent tool-result display cap** | **Display cap (chars)** (20–2000): how much of a tool result Console shows *you*, which is not what the model saw. Open a run's "View full log" to read past it. |
| **Permission summaries** | **Off** by default. **Fallback (no rationale)** or **Every approval** sends a bounded excerpt of user/assistant conversation text to your designated provider/model for an advisory summary. **Provider** is a list of the providers Providers & Models offers, by name (**not set** sends nothing); a saved name the list does not hold stays selected as "\<name\> (not in this list)". Mode, provider and model save immediately; summaries do not decide approvals. No summary is requested while the endpoint that provider sends to is one **s** would refuse, wherever it is configured (including an adapter's own table, such as `[api_settings.ooba_api] api_ip`), or while it has none. |
| **Global fallback defaults** | **Chat display name** (your speaker label), then the same rows as Providers & Models ▸ **Model defaults**, but app-wide: "Used when no provider+model profile or active Console session overrides them." **Temperature**, **Max tokens** and **Streaming** come first, then the reasoning and thinking controls under their note ("Reasoning and thinking controls are sent only to providers that support them."); **Top P**, **Min P**, **Top K**, **Seed**, **Presence penalty** and **Frequency penalty** sit in a closed one-row **Sampling** disclosure. Its title names the samplers `[chat_defaults]` holds or you have edited ("Sampling · Top P 0.95 · Min P 0.05 · Top K 50"), counts them when the names do not fit one row ("Sampling · 3 set"), and reads "Sampling · none set" when none does. A built-in Top P shown at rest is not counted. Each row shows its value, a word for where it comes from, and one help line. **Console Behavior** means `[chat_defaults]` holds the value. Values are read the way a new chat reads them, so a hand-edited out-of-range Temperature shows as saved, and a value a new chat ignores (for example `streaming = 0`) reads **built-in**. **built-in** means nothing is saved here, so the control shows tldw_chatbook's own value (Streaming **On**, Temperature 0.7, Top P 0.95) and its help line reads "used unless the provider sets its own": a provider's own table outranks a built-in value. tldw_chatbook ships `streaming = true`, Temperature 0.6 and Top P 0.95 in `[chat_defaults]`, and those shipped values apply whenever your `config.toml` does not set the key, so on a fresh install or an older `config.toml` Streaming reads **On** · **Console Behavior** here, every new chat streams whatever `streaming` a provider's own table holds, and Model defaults reads **Console Behavior**, "inherits On". Saving a value here puts it ahead of the provider's. A **built-in** row treats any change as an edit, even one that ends on the value it started with, so to pin a **built-in** value, change it, change it back, and save; the **Focused field guide** says so while a row reads **built-in**. Settings cannot clear a saved Streaming, Temperature or Top P, and removing the key from `[chat_defaults]` in `config.toml` brings back the shipped value, not the provider's own. To turn streaming off for one model or provider only, see [Turning streaming off](console/chat-basics.md#sending-streaming-and-stopping). **edited \*** marks an unsaved change. A blank optional field reads **provider** with "the provider decides", because nothing is sent; a blank reasoning or thinking choice shows **default**, as in Chat settings, and reads the same. A saved choice the list has no option for (a hand-edited `reasoning_effort = "High"`) also shows blank, but reads **Console Behavior** with "saved 'High' is not a choice": a new chat still reads it, so pick an option to replace it, or pick an option, then the blank **default**, and save to send nothing. Temperature and Top P cannot be blank: a cleared one reads "Required: 0.0 to 2.0." (Top P: "Required: 0.0 to 1.0."), the words Chat settings uses, and Save refuses it with the same range. **Streaming** is an **On**/**Off** choice from the same family as a model default's **Inherit**/**On**/**Off**; a model default left at **Inherit** says what it gets from here, for example **Console Behavior**, "inherits Off". Precedence runs active session, then provider + model profile, then these. Focusing one shows the same help and range in the **Focused field guide** as the Providers & Models inspector. The guide does not print the config key: "Saved as: chat_defaults.\<field\>" sits in the Inspector's closed **config key** disclosure, which also notes that `chat_defaults.streaming` is read before the older `enable_streaming` key and lists every `[chat_defaults]` key this group saves (**Fallbacks**). The card itself carries no config-key prose. |
| **Local reasoning history** | How much earlier reasoning a local model gets back, on one **Default replay** row: **Automatic (recommended)**, **Current exchange**, **All available** or **Off**. **Reasoning replay override** (collapsed) remembers a different choice in **This model's replay**, and **Native tool support**, for the local model Console is using now; its first line names that provider, model and endpoint, and **Use default** clears the override. With no local model in Console it holds only "Select a local model in Console to set a remembered override." |
| **Conversation context & memory** | Automatic/custom context budget; Ask/Automatic/Off compaction; summary representation; **Compact at (%)** and **Reduce context to (%)**; summary token limit; failure behavior and carry-forward mode. **Summary prompt** ▸ **Edit in Internal Prompts…** opens the matching Internal Prompts entry. |
| **Background effects** | An Enabled/Disabled toggle, **Background effect** (None / Snow / Rain / Matrix), **Scope**, **Intensity**, and **Frame rate** (1–12). |
| **Stream stall timeout** | **Timeout (seconds)**, 90 by default: how long a reply may go quiet before the Console stops waiting and the turn ends "no reply for 90 s — the provider stopped sending." Raise it for a slow local model that pauses while it thinks. 0 turns the check off; the connection's read timeout still applies, and Stop ends a reply. Save accepts 10 to 3600 seconds or 0, and the next turn uses the new value. When the `TLDW_STREAM_STALL_TIMEOUT_SECONDS` environment variable is set, the help line says so: it is used instead until you unset it. Saved as `chat_defaults.stream_stall_timeout_seconds`. |
| **OS notifications** | **Enable OS notifications** is off by default; turning it on also enables the three per-type toggles below it (**Notify: run finished**, **Notify: run failed**, **Notify: needs approval**), each of which can be turned off individually. When the terminal window is buried, a desktop notification fires for background Console events — a run finishing, a run failing, or a parked approval — matching the in-app toasts' one-per-event cadence. The notification body carries only the conversation name and the outcome category, never message content or tool output. macOS uses `osascript` and Linux uses `notify-send`; other platforms skip silently. |

The **Show model thinking** result stays beside its checkbox when you reopen
Settings. A failed save restores the previous value; fix the config-file problem
and toggle again to retry. Pending writes keep your latest choice when you leave
Settings. **Saved. Reload settings to refresh.** means the file was saved but
live settings could not refresh; use **Diagnostics → Reload Config** or restart.

While a reply is running, a setting you change in the app can take a moment
to show in Console's status chips, settings summary and Inspector.

Permission-summary results appear inside their group. **Changes not saved** keeps
your edits when you switch categories or reopen Settings; correct the config-file
problem and choose **Retry**. The previously saved choice remains active until a
write succeeds. If the file was saved but live settings could not refresh, restart
Chatbook or reload the configuration before relying on the new choice.

Global sampling fallbacks reach **new chats and untouched open chats**, not a
chat that already holds work. Context defaults follow the conversation's existing override
precedence. The target percentage must stay at least 15 points below the trigger;
invalid ratios and frame rates stay in the draft until corrected or reverted, and a refresh of the category neither replaces what you typed nor marks an untouched field as edited.

Saved background effects apply to the existing Console when you return, including
when a save finishes after leaving Settings. Disabling them stops the animation
without changing transcript content. **Workbench (advanced)** scope falls back
to **Transcript**, with an explanation beside the controls. Frame rates accept
1–12; a non-finite value in a hand-edited configuration loads the default of 6.

The current conversation's **Thinking history replay** control lives in its
Chat settings, because Auto/Include/Exclude is durable conversation state,
not a device presentation setting. **Save as default for new conversations**
copies that optional value to `console.thinking_history_policy_default` for
future conversations only. An effective **Required** state is derived from
mandatory provider continuation, is read-only, and never replaces the saved
optional default.

**Save (s)** and **Revert (r)** apply to every unsaved Console Behavior edit
together, including Rail presentation. A failed save keeps the draft and leaves
the active Console rail style unchanged.

### Data & Privacy — Storage

Eight path boxes under **Database paths (configured)** — **Base data
directory**, **ChaChaNotes DB**, **Prompts DB**, **Media DB**, **Research DB**,
**Writing DB**, **Library Collections DB**, **Workspaces DB** — each validated
on save with a message naming the field ("\<Field\> must end with .db, .sqlite,
or .sqlite3."). **Check Storage** verifies each draft path's parent folder
without touching anything: "Storage safety: no files were created, moved, or
reconnected." Two things to internalise:

1. **Saving here needs a restart** — "Storage defaults saved. Restart Chatbook
   to use saved paths." Settings writes the configuration only; it never moves a
   file, creates a folder, or reconnects a database.
2. **Configured is not active.** The boxes show what is configured; **Active
   files (resolved this session)** below them shows what this session is really
   using. They legitimately differ when a user profile is set, because a profile
   relocates the defaults under its own folder.

On a profile restored from a backup (see
[Expert — Advanced Config](#expert--advanced-config) for when a profile counts
as restored), Chatbook may use only the folders the restore
covered. Save refuses, before anything is written, a database path outside
them, a new relative one, or a value that is not a path: the status says
**Not saved**, says which of these applied, names the database and the
profile's folder, and your draft is kept. Choose an absolute path in a folder
that already exists inside the profile's folder (a database in a folder that
does not exist yet cannot be opened), or keep the current one. A database path an older
version saved outside them does not block other saves; set it to a path inside
the profile's folder, save, and restart. Such a path can also stop the app from
starting, and there is no way back inside the app yet. Do not edit
`config.toml` in a text editor to fix it: a restored profile then refuses to
start (see [Expert — Advanced Config](#expert--advanced-config)).

A model cache folder or a TTS voice folder outside the restored folders still
saves, but only that feature stops working, with no message yet, until the path
is back inside them. Settings ▸ Speech has fields for the Chatterbox, Higgs and
OmniVoice voice folders; the Kokoro voice-blends folder and the model cache are
set in Advanced Config. The default Chatterbox voice folder,
`~/.config/tldw_cli/chatterbox_voices`, sits in the default config folder,
which a restore never covers as a whole, so on a profile restored there it may
be outside even if you never changed it, and setting it back to the default
does not help: choose a voice folder inside the profile's folder.

### Data & Privacy — Workspaces

No draft — every action applies as you make it, and each is reversible
("unarchive, rename again, or set active"). **Create workspace…** opens the
same creation dialog Console and Library use (see
[Console sessions, tabs & workspaces](console/sessions-tabs-workspaces.md#workspaces)
for the full walkthrough): a name prefilled "Workspace N", an optional list
of folders to bind (validated as each is added; **Browse…** opens a directory
picker), and a "Switch to this workspace" checkbox, checked by default —
here, unlike the old inline row, checking it activates the workspace
immediately on Create. Escape cancels the dialog with nothing created.
**Show archived** widens the list; each row shows the workspace's name and
its bound-folder count ("N folders"); click a row to open its card. A
folder you add that contains a `.SKILLS/` project skills folder is
annotated "— contains N project skill(s)" in the list, and creation is
followed by a chained import prompt for it — see
[Project skills](library/skills.md#project-skills-skills).

Folders are optional. Every Console Chat already has an independent private
temporary scratch space; a named Workspace with no folders remains fully usable
in scratch-only mode. Bind a folder only to let local file tools reach that
external directory. `[console] workspace_root` is retained for compatibility
outside this Console authority path and never grants a Console Chat access.
Those file tools are off in plain chat until you turn them on: the local
`fs_*` and Git tools come with **Full agent tools**, and each built-in file
tool (Read file, List directory, …) has its own switch, both under **Settings
▸ Tools & MCP ▸ Servers ▸ built-in row ▸ Tool gates** (see
[Agent runs and tools](console/agent-runs-and-tools.md#what-plain-chat-offers--the-light-tool-surface)).

| Control | What it does |
|---|---|
| **Rename** | Renames the selected workspace (the box above it is pre-filled). |
| **Set active** | Makes it the active workspace; replaced by "This workspace is active." when it already is. Console doesn't switch immediately, but picks up the change and switches its own session to match the next time you visit it. |
| **Archive** | Confirms first: "Archive \<name\>? Its conversations stay saved and remain visible in Library; the workspace disappears from the active switcher list and the Console browser. Recover it using Show archived." Once archived, the result row below the list reads "Archived \<name\>. Saved conversations stay in Library.", with **Undo archive** and **View archived** under it, and focus moves to **Undo archive**, scrolled into view, so Enter takes the archive back. |
| **Unarchive** | Returns an archived workspace to the list. It does *not* activate it. |
| **Add folder** / **Remove** | Bind a folder for agent file tools (new bindings are read-only), or unbind it. |
| **Allow write** / **Read-only** | Flips a bound folder's access; the button is labelled with the state you would move to. |

The built-in **Default** workspace has no controls at all: "Chats in the
built-in Default workspace use private scratch. Create a named Workspace only
to bind external folders."

### Data & Privacy — Tool Profiles

A tool permission profile is a set of Allow / Ask / Deny rules (Deny is
shown as **Off** in Permissions mode) for the tools your agents can call: the policy [Tools & MCP's Permissions
mode](mcp.md#permissions-mode--allow-ask-off) edits. Tool Profiles moves a
profile between machines as a **Tool Pack**, a `.tldw-tool-pack` file. Under
its title the pane states the limit: "Portable permission profiles change
tool policy only. Importing a profile never installs tools or binds it to a
workspace." There is no draft; each action applies when you confirm it.

Each profile is a card showing its id; where it came from (**Local**,
**Workspace-managed** or **Imported Tool Pack**), whether any workspace references
it (**Bound** / **Unbound**) and "Policy lifecycle valid" (or "Invalid policy
lifecycle"); for an imported profile, "First bind review required" or "First
bind already reviewed"; its revision and policy digest; its import receipt
and how many workspaces reference it ("References: N active · N archived");
and how its rules resolve against the tools you have ("Allow N · Ask N ·
Deny N"). With no profiles the pane reads "No visible Tool profiles. Import a
Tool Pack to create an unbound profile."

| Control | What it does |
|---|---|
| **Import Tool Pack** | Opens a file picker for `.tldw-tool-pack` files; its button is **Inspect**. Next, confirm the profile id and add any server mappings, one `source -> destination` pair per line, for a pack whose MCP server is named differently here; **Inspect pack** continues. **Review Tool Pack** shows the pack's identity, its policy (rule counts, exact matches, changed contracts, missing tools), the tools it matched here and the mappings. **Change id or mappings** goes back; **Import unbound profile** imports it. The import creates a permission profile only: it installs no tools and binds no workspace. |
| **Export** | **Review Tool Pack export** shows the portable policy and what was left out; **Choose destination** saves the `.tldw-tool-pack` file, after which the pane reads "Exported Tool Pack · \<digest\>". The archive holds permission policy only, never tools, skills, plugins, credentials, workspace bindings or run history. |
| **Edit** | Opens **Tools & MCP ▸ Permissions** with this profile chosen in its **Tool policy profile** selector, to change its rules there. |
| **Bind** | Stages the profile for the active workspace and opens **Workspaces**: "Tool Profile staged — press Apply to review and save." (or "— choose a persona and apply." when the workspace has no persona yet). The first apply of an imported profile opens **Review first Tool Profile bind**, and **Confirm exact bind** authorizes that exact workspace, its assistant defaults, the profile revision, policy digest and tool inventory once; any later change needs a new review. With the built-in Default workspace active, Workspaces asks you to choose or create another workspace, make it active, and come back. |
| **Remove** | Only for an imported profile that no workspace references or is using. Asks "Remove Tool Profile?"; **Remove profile** removes it, and its id stays reserved by a permanent Deny tombstone. Otherwise the button is disabled and its tooltip names the reason ("Cannot remove · referenced", for example). |

### Data & Privacy — Privacy & Security

The page opens with the **Encryption** card, the one place after setup to
manage the master password that encrypts API keys in config.toml. Its state
line reads "Config encryption: Off — API keys are stored as plain text in
config.toml.", "On — you'll enter your master password when chatbook
starts.", or "On, but locked" when this session started without the password
(saved keys then read as missing until you relaunch and unlock). Three
actions, each gated by a password dialog that opens with its field focused:

| Action | Asks for | What happens |
|---|---|---|
| **Encrypt keys…** | A new master password, twice | Encrypts every saved key. Refused when encryption is already on. The dialog warns that rewriting config.toml drops comments and custom formatting. |
| **Change password…** | Your current master password and the new one (twice) | Re-encrypts the saved keys under the new password. A wrong current password changes nothing. |
| **Turn off encryption…** | Your current master password | Decrypts the saved keys and stores them as plain text again. |

Each action runs in the background and reports its result on the card ("Done:
…", "That password didn't match. Nothing was changed.", or a failure line). A
failed action never leaves config.toml half-written: the previous file is
restored. If restoring it fails too, the card says config.toml may have changed
and the state line shows what the file holds now. **Encrypt keys…** also
refuses when encryption is off but a saved key is still encrypted with an
earlier password; the card names that setting and where to re-enter or clear
it first: Settings ▸ Providers & Models for a provider's API key, Settings ▸
Advanced Config for anything else (a web-search key or a server token, for
example). Startup unlock, the forgotten-password reset
and what happens with a wrong password are described in
[First-Run Setup](First_Run_Setup.md#starting-chatbook-when-your-keys-are-encrypted).

Below it is a read-out of your privacy posture: whether redaction is active,
how many sensitive fields and provider secrets exist (counted, never shown),
how many referenced environment variables are actually set, and your
skill-trust status. **Check Privacy** recomputes it; **Open Providers &
Models** and **Open Advanced Config** are jump buttons. Credentials remain
read-only here; change secrets in Providers & Models or Advanced Config.

The exception is the unmistakable **DANGER!!! RAW CLI HOST ACCESS** section.
**Allow raw CLI host access** drafts the persistent
`[console] raw_cli_permitted` unlock. Enabling it opens a warning that says the
command has the OS user's full filesystem, process, and network authority, may
read credential files despite the scrubbed environment, may leave detached
descendants after cleanup, and persists bounded command/output locally. Confirm
and **Save** before **Arm raw CLI** becomes available; until then the button
reads **Save unlock first**. **Arm raw CLI** asks again, and you answer with
**Arm host access** (the same confirmation the Console composer's **Arm…**
opens on an unarmed `! ` command; it also says that arming makes the
model-facing `shell_exec` tool eligible). Arming applies only to this launch;
it is never written to config, and restart always returns to Unlocked/not
armed. **Disarm raw CLI** is immediate. Saving the
unlock Off also disarms and starts bounded cleanup of any active raw command.

Unlocking and arming also makes the model-facing `shell_exec` tool eligible,
but only while local tools are enabled and the global model-tool kill switch is
Off. This is not a silent model grant: Tools & MCP's Tools mode exposes raw shell as **Ask or
Off only**, and even a hand-edited Allow value is treated as Ask. Each model
command must show its full command and host-authority warning for **Run once**,
**All shell · session** (one grant covering every later raw command in this
live Console session), or **Deny**, unless
that live Console session already has the temporary session grant. Disarm,
locking raw CLI, shutdown, or restart clears every such grant. By contrast, a
physically typed `! ` command is a direct user action: once armed, it executes
without a model approval card and is not controlled by the model-tool kill
switch. See [Raw CLI: direct user commands and model `shell_exec`](console/agent-runs-and-tools.md#raw-cli-direct-user-commands-and-model-shell_exec)
for the complete boundary.

The same saved unlock also enables a separate **Arm Terminal** control. Its arm
is independent: arming Terminal does not arm raw `!` commands or model
`shell_exec`, and arming raw CLI does not arm Terminal. Both arms live only for
this Chatbook launch. Terminal starts a normal interactive account shell, so
startup profiles may restore secrets and commands despite the scrubbed initial
environment; shell history and other side effects can be written anywhere the
OS user can access. The selected Workspace or home directory is only the
starting directory, never confinement. Disarming Terminal immediately blocks
new input and begins bounded cleanup of every retained Terminal session.

Terminal is user-only: it never registers a model tool and its input, output,
screen, names, or paths are not added to conversation history, run logs,
exports, or reconnect state. There is no `terminal_armed` config field. Current
builds support POSIX PTYs on macOS/Linux and fail closed on Windows; a qualified
Windows boundary requires a new or superseding ADR.

### Troubleshooting — Diagnostics

Three buttons, no fields. Pressing **t** runs the first two together.

| Button | What it does |
|---|---|
| **Validate Config** | Parses your configuration file strictly and reports "valid" or "invalid - \<error\>", with secrets redacted out of the error. |
| **Reload Config** | Validates, then loads the file into the running app. |
| **Run Setup Wizard** | Re-runs the guided first-run setup — see [First run setup](First_Run_Setup.md). |

### Troubleshooting — About

The installed version, the license (AGPLv3+), a short feature list, and the
project links (GitHub, documentation, issues). Read-only. Clicking a link
opens it in your system browser and confirms with a notification; nothing on
this page writes config.

### Troubleshooting — Agents

Named sub-agent definitions the Console supervisor can spawn (Ctrl+2 ▸ ask it
to delegate). The supervisor delegates only with **Full agent tools** on
(Settings ▸ Tools & MCP ▸ Servers ▸ built-in row ▸ Tool gates), or for one
turn whose message names a skill (`$skill`); plain chat's light tool surface
has no sub-agents. A definition is a reusable persona: a name, a one-line
description the supervisor reads when deciding who to delegate to, and
instructions — plus optional narrowing of tools and model. It opens with a
scope note: "Named sub-agents the Console supervisor can spawn. Plain chat
spawns them only with Full agent tools on (Settings ▸ Tools & MCP ▸ Servers ▸
built-in row ▸ Tool gates), or for one turn that names a skill. Changes apply
immediately (stored in agent_runs.db, not config.toml) and take effect on the
next reply."

| Field | What it does |
|---|---|
| **Name** | A lowercase slug (letters, digits, hyphens; starts with a letter; max 64 chars). `general` and `subagent` are reserved and rejected. |
| **Description** | One line the supervisor reads when choosing a definition (max 200 chars). |
| **Instructions (appended to the sub-agent prompt)** | **Your text is added to, not swapped for, the built-in sub-agent prompt** — the child still starts from the same base identity every sub-agent gets, with your instructions appended after it. |
| **Model override** | Empty inherits the parent's model. A non-empty value replaces the model on the **same provider/endpoint** the parent used — it does not switch providers, and nothing here validates the string against that provider's model list. |
| **Tools (comma-separated; empty = inherit all; names only narrow, never grant)** | Empty means the sub-agent inherits every tool the parent could use. A non-empty list can only remove names from that inherited set — an intersection, never a union — so listing a tool the parent doesn't have access to has no effect. The always-available runtime control tools (`spawn_subagent`, `find_tools`, and similar) aren't ordinary catalog tools and are silently dropped from whatever you type here. If every name you list turns out unavailable (typo'd, or simply not one the parent has), the narrowing can reach zero — the child spawns with no tools at all rather than falling back to the inherited set. |
| **Enabled** | Off keeps the definition saved but out of the supervisor's roster and the spawn schema. |

Buttons: **New** (clears the form for a fresh definition), **Save** (create or
update, depending on whether a definition is selected in the list), **Delete**
(soft-deletes the selected one — re-creating or re-enabling it here restores
it). A status line under the buttons reports the outcome, including any
validation error verbatim.

**Bulk reader** fills the form with an unsaved read-only review preset; it does
not create or overwrite a definition until you press **Save**. Its model starts
blank. Choose a cheaper model only when the parent's provider endpoint accepts
that model with the same sampling/thinking settings. The preset's requested
file list is model guidance inside the active workspace, not an extra path
permission boundary. See the [bulk-reader comparison pilot](../Examples/agents/bulk-reader/README.md)
for its synthetic corpus, opt-in evaluator, limits, and manual review steps.

**This is not a draft category.** Unlike the "Draft — save with s"
categories, Agents writes straight to the database on every Save or Delete —
there is no **s**/**r** cycle and nothing to revert. Definitions are read once
per conversation turn, so an edit takes effect on the **next** reply, never
the one already streaming.

Past around 20 **enabled** definitions the status line adds a warning —
"N enabled definitions — every one rides the spawn schema each turn; consider
disabling some." — because every enabled definition's name and description
ride the model's context on every turn; it's advisory, not a hard limit.
Needs a saved (non-temporary) profile database — an in-memory or unsaved
session shows a notice instead of the panel. So does a second window on the same
profile while another window has Console.

### Expert — Internal Prompts

The system prompts the app uses internally. Filter with "Search prompts…", then
press a prompt to open its editor. A row can carry **[● customized]** (you have
overridden it) or **[⟳ default changed]** (the shipped default moved *under*
your override — worth opening to compare against "Shipped default"). The editor
shows the description, required placeholders, where it applies, the text, a
preview, and the shipped default, with **Save**, **Reset to default**, and
**Cancel**. Each prompt saves and resets on its own.

### Expert — Advanced Config

Advanced Config keeps a raw TOML draft while you switch categories or leave
Settings. Invalid and empty drafts are retained too. The **\*** marker and
**· 1 unsaved** State banner show that the draft has not been saved. Drafts live
only in this running app session; closing the app does not save them.

Expand **Raw editing guide** for shortcuts to Providers & Models, Console
Behavior, Storage, Privacy & Security, and Diagnostics. Prefer their guided
validation when those categories support the setting you need.

| Control | What it does |
|---|---|
| **Validate Raw TOML** | Checks syntax and the top-level TOML table. It does not test backend credentials or connectivity. |
| **Save Raw TOML** | Enabled only after the current text validates and the loaded file still matches. Writes atomically, keeps a `.bak` of an existing file, then refreshes runtime configuration. Newer edits made during a save remain unsaved. |
| **Load Backup** | Loads the backup into the editor without saving it. If you have unsaved work, asks before replacing it. Validate the loaded draft before saving. |
| **Revert Raw TOML** | Reloads the current file. Asks before discarding unsaved work. The **r** shortcut works outside text entry; **Esc** keeps the draft in the confirmation dialog. |

The validation line reads **Not validated**, **Current text validated**, or
**Text changed; validate again**. Editing after validation disables Save.
Background operations retain the draft and finish if you navigate elsewhere.
Recovery buttons stay unavailable until the current operation finishes.

If guided Settings, another process, or a different config profile changes the
file while you have a draft, saving is blocked. Copy any edits you want to keep,
choose **Revert Raw TOML** to load the current file, reapply those edits, then
validate and save. A failed disk write retains your draft. If the file was saved
but a later refresh fails, the status says **Saved to disk** and asks you to
restart. Any newer edits remain unsaved; copy them before restarting. If the
saved file could not be read back, Save stays blocked until **Revert Raw TOML**
reloads it; copy any newer edits before reverting too.

A profile is tied to its data folder once a backup **Replace** on it gets
past its review and archive checks, whether the Replace then finished or was
aborted, and so is an isolated profile a restore created. A Replace refused at
those checks leaves the profile as it was. Changing that folder is not supported
yet. On such a profile, a save that would change the
data folder (`[general] users_name`, or `data_dir` under `[paths]` or the older
`[Paths]`) is refused before anything is written: the config file and its
`.bak` stay as they were, and the status says **Not saved**. Restore the values
that select the current folder and save again; your draft is kept. A
`[database]` path is refused the same way when it would be outside the restored
folders, a new relative one, or not a path (see
[Data & Privacy — Storage](#data--privacy--storage)). A path inside them whose
folder does not exist yet saves, but its database cannot be opened, and for the
subscriptions and scheduled-task databases the app then stops starting.

- While only one default data folder exists, a change that keeps the same
  folder saves normally, for example a
  `users_name` that differs only in characters the folder name replaces with
  `_` (`default user` is the folder `default_user`), or a `data_dir` spelled
  with `~` or a trailing `/`.
- A new relative `data_dir` is refused, even one that selects the current
  folder, because the folder it selects depends on the folder the app is
  started from. Use an absolute path or one that starts with `~`.

Edit a restored profile's config.toml only here, never in a text editor: see
the known problems under [Restore a backup](First_Run_Setup.md#restore-a-backup).

#### The footer pet

The optional footer pet is turned on only here, with `enabled = true` in the
`[tamagotchi]` table (`name` and `personality` are optional). Each profile keeps
its own pets in `tamagotchi_pets.json` beside its `config.toml`, with dated
copies of earlier states, so a change under one profile is not seen by another.
Two profiles whose configuration files share one folder share their pets too.
The pets are backed up and restored with **Settings**. The dated copies are the
pet's own automatic backups, which it replaces as it saves, so a backup leaves
them out; it holds the current pets and the first-run marker. A restore from an
older backup that still holds dated copies restores only the current pets.

Pets used to live in one folder that every profile shared
(`~/.config/tldw_chatbook`, or `%APPDATA%\tldw_chatbook` on Windows). The first
time the pet runs in a profile that has no pet files of its own, it copies that
shared file, if there is one. On that first run it also writes
`tamagotchi_pets.seeded` beside the pet file, whether or not anything was
copied, so the copy is never made again. Pets you remove later, or that a
restore removes, are not copied back. The shared folder is only read; it is
never changed or removed.

### Domain Defaults — Image Gen

Drafted, but with its **own Save and Revert buttons** at the bottom of the panel
rather than the inspector pair.

| Group | What's in it |
|---|---|
| **Backends** | Every backend with a Configured / Not configured badge, an On/Off box, a **★ Default** marker, and a **Test** button that probes the values currently in the form (edited-but-unsaved counts) and writes nothing — the badge becomes "Reachable", "Reachable (auth unverified)", "Auth failed", "Binary found", or a named "Unreachable: …". Only one probe runs at a time. |
| **Backend settings** | A collapsible section per backend: base URL, default model, timeout, and a key or token where one applies. Non-secret boxes show the value that will actually be used as their placeholder, so an empty box never hides anything. Secret boxes are masked, never pre-filled, name their source below ("env: \<VAR\>", "local config key saved", "keyring", "missing"), and each has a **Clear** that removes the locally saved key while leaving environment and keyring sources intact. |
| **Generation defaults** | Batch size, variant caps, and the context-LLM options. |
| **Style templates** | A read-only count in this version. |

### Domain Defaults — the six view-only pages

Six categories exist so the destination is findable from Settings. Each is a
read-only page saying "Settings mode: View only - shows current defaults and
status" and "Writes allowed: No - change this in \<Destination\> instead", plus
a note on what would have to exist before Settings could own a default.

| Category | Owner destination | What is still missing |
|---|---|---|
| **Artifacts** (view) | [Artifacts](artifacts.md) 🚧 | Export/default controls wait on a persisted preference contract. |
| **Roleplay** (view) | [Roleplay & Chat Dictionaries](roleplay-chat-dictionaries.md) | Display/browsing preferences only — never which user profile is active. |
| **Skills** (view) | Skills — now [Library ▸ Skills](library/skills.md) | Defaults wait on a persisted import/attach policy. |
| **Watchlists** (view) | [Watchlists](watchlists.md) 🚧 | Waits on persisted polling/notification settings. |
| **Workflows** (view) | [Workflows](workflows.md) 🚧 | Waits on a persisted execution-safety contract. |
| **ACP Defaults** (view) | [ACP](acp.md) 🚧 | Waits on a persisted runtime/session preference contract. |

## Goal policy in Console behavior

**F4 → Console Behavior → Goal runs** stages changes with the existing **Save**
and **Revert** controls. Saving updates the `[agents]` section in the same atomic
batch as the other Console settings. Named Agents and fleet wake controls keep
their existing meaning.

| Setting | Initial value |
|---|---:|
| Enable goal runs | Off |
| Goal iterations (`max_goal_generations`) | 3 |
| Model calls, including helpers (`max_goal_model_calls`) | 32 |
| Budget tokens (`max_goal_budget_tokens`) | 500000 |
| Output tokens per call (`max_goal_output_tokens`) | 8192 |
| Elapsed seconds (`max_goal_wall_seconds`) | 900 |

Limits are finite, nonnegative integers; zero disables admission rather than
meaning unlimited. Each iteration also has at most 8 model turns, 64 steps and
240 seconds, narrowed by remaining goal allowance and executor limits. Live
reductions apply to saved goals; increases cannot exceed their launch snapshots.
Pauses and waits consume elapsed time. Environment overrides retain precedence.
See [Goal runs](console/agent-runs-and-tools.md#goal-runs) for launch and review.

## Workflow policy in Console behavior

**F4 → Console behavior → Workflow runs** uses the existing **Save** and
**Revert** controls. The feature starts off. Saved limits are eight accepted
planning/execution attempts, twelve task launches, 32 provider calls including
helpers, 500000 tokens, 8192 output tokens per call and 900 cumulative active
seconds. Zero refuses admission. Limits intersect the run's original ceilings
and live reductions. Physically drained review waits consume no active time.
Each phase and any revision still needs its own approval.

[Run a phased workflow](console/agent-runs-and-tools.md#run-a-phased-workflow-in-this-chat)

## Common tasks

1. **Point the app at a provider and check it works.** Open **Providers &
   Models**, pick your **Provider**, type or discover a **Model**, then fill in
   **Endpoint** for a local server or **API key** (or **Env var**) for a cloud
   one. Press **Test (t)** *before* saving — it tests your draft. For a
   cloud provider it checks the key with one model listing ("Key verified
   *HH:MM*"); for a local server it lists its models, so you can pick one even
   before a model is set. Then press **s**: a result for exactly the saved
   values carries over, so the Console shows the same word.
2. **Change what the app sounds like.** Open **Speech & TTS**, pick a
   **Default TTS Provider**, set model and voice policy (or an exact ID),
   choose **Output format** and **Speed**, then press **s** or **Save**.
   Saving only validates and stores the defaults — to actually hear a voice,
   test a connection, or refresh a provider's model list, press **Open Speech
   Lab**; this pane never contacts a server.
3. **Change the theme and make it stick.** Open **Theme**, type a few letters
   in the filter to narrow the list, highlight a row, and press **Enter** (or
   **Use this theme**) — it switches now and is saved as the launch default in
   one step. To try it first without committing, press **t** (**Try**); a
   **Revert** button appears either way if you change your mind. To build your
   own palette, press **c** (**Clone**) or **n** (**New**) to open the editor,
   adjust the colours, and press **Save** — it stores the file, registers it,
   and returns you to the picker with it highlighted; press **Use** there to
   make it the launch default.
4. **Move a database to a new location.** Open **Storage**, edit that database's
   path box, and press **Check Storage** — you want "ready", not "missing,
   create before restart" (Settings will not create the folder for you). Press
   **s**; the banner confirms "Storage defaults saved. Restart Chatbook to use
   saved paths." Move the file yourself, then restart: until you do, the app
   keeps using the old one, which is what **Active files (resolved this
   session)** is showing you.
5. **Create a workspace and optionally give an agent a folder.** Open **Workspaces** and
   press **Create workspace…**. In the dialog, keep the prefilled name (or
   type your own). Press **Create** immediately for a scratch-only Workspace,
   or enter a folder path and press **Add folder** first — it is validated and
   bound read-only. Leave "Switch to this workspace" checked to activate the
   new Workspace in the same step. If you added a folder and the agent needs
   to write there, open the Workspace card and press **Allow write** on that
   folder's row. Every step applies immediately; nothing to save.
6. **Repair a configuration you broke.** Open **Diagnostics** and press
   **Validate Config** — the error names the problem, with secrets redacted. Fix
   it in the guided pages if you can. If not, open **Advanced Config**, press
   **Load Backup** to pull the previous `.bak` copy into the editor, press
   **Validate Raw TOML**, and only then **Save Raw TOML** (disabled until the
   text on screen is the text that validated). Finish with **Reload Config** on
   Diagnostics if the app has not picked it up.
7. **Re-run the first-run setup.** Open **Diagnostics** and press **Run Setup
   Wizard** — see [First run setup](First_Run_Setup.md).

## Keyboard & commands

Screen-level keys only — global keys live in the [guide index](index.md).

**Read this first:** these are bare letter keys, so **a focused text box
swallows them** — typing `s` in a field types an "s". The app's answer is to
**press Esc first**, which releases the field; the footer even relabels its
hints as "Esc, s" while a field has focus. Only then do the letters work.

| Key | Action |
|---|---|
| s | Save this category — only on the **Draft — save with s** categories and Network |
| r | Revert this category — the same ones, plus Advanced Config's raw TOML draft and Image Gen's draft. On Theme, Splash Screen, Internal Prompts, and Workspaces it answers "Use the editor's own buttons for this category" |
| t | Run this category's check. The footer names the real verb: **test provider**, **validate config**, **check storage**, **check privacy**, **preview appearance**, **check index**. Only Providers & Models, Diagnostics, Storage, Privacy & Security, Appearance, and RAG have one. On Providers & Models it lists models without generating: a cloud provider's listing checks the API key, a local server's shows it answers |
| Ctrl+L | Providers & Models only, and the one key here that works *only* inside a field: with the cursor in **API key** (no **Esc** first), clear the saved key. An unsaved edit until **s**; **r** puts the key back |
| / | Focus the category filter from anywhere on the screen. Pressing it again while the filter has focus re-selects the text rather than typing a slash |
| Esc | Release a focused field; or, when the filter has text, clear the filter |
| Tab | From the nav bar, drop focus into the rail at **Overview**; then walk on into the detail pane |
| ↑ / ↓ | Move up and down the rail (while a category row has focus) |
| j / k | Move up and down the rail — while the rail has focus, or with nothing focused. Inert in the detail and inspector panes, so they never pull focus out of an editor (task-32944) |
| Enter | Open the focused category; in the filter, jump to the top match; on an action button, press it |
| a / c / b | RAG only — set active, clone, backfill. See [RAG defaults](settings/rag.md) |
| F6 | Move to the next pane: category rail, then detail pane, then inspector, then back to the rail. Works from inside a text field and leaves its text alone. Entering the rail lands on the active category's row (on the filter when a search hides that row); the detail pane and inspector land on their first control (an inspector with no control takes focus itself, so the arrow keys scroll it) |
| Shift+F6 | The same ring, backwards |

**F1** opens the active category's help: a "How this category works"
section (its save contract, scope, runtime owner, whether writes are allowed,
boundary, and
recovery — the same contract the State banner and Scope Inspector carry)
followed by the category's working shortcut keys, with the RAG-only keys shown
only while on RAG and Theme's list keys (Enter, t, c, n, i, e, r, Del) listed
for Theme. Every category has a non-empty help body; one without
category-specific keys says so.

Command palette (**Ctrl+P**) entries that land here: "Settings & Preferences:
Open Settings Tab" opens the screen; "Settings & Preferences: Show Database
Stats" opens database size and statistics; "Setup: Run setup wizard…" is the
same wizard as the Diagnostics button; and "Settings & Preferences: Open Config
File" **only tells you where the file is** ("Config file location: …") — it does
not open an editor.

## Related settings & docs

- Child page: **[RAG defaults](settings/rag.md)** — profiles, the built-in
  read-only trap, the index and **Backfill**, and the `a`/`c`/`b` keys.
- Screens these defaults feed: [Console](console.md) (provider, model, sampling
  fallbacks, paste handling, linked images, parallel runs), [Library](library.md)
  and [Library ▸ Search & RAG](library/search-and-rag.md) (retrieval defaults),
  [First run setup](First_Run_Setup.md).
- `config.toml` sections these pages write: `[chat_defaults]` (provider, model,
  global sampling fallbacks), `[api_settings.<provider>]` (endpoint, key,
  env-var name, per-model generation profiles), `[model_catalog]` (automatic
  refresh), `[app_tts]` (Speech & TTS defaults, per-provider setup, and the
  default voice profile), `[general]` + `[appearance]` + `[web_server]`
  (Appearance), `[splash_screen]`, `[console]` and `[chat.images]` (Console
  Behavior, including `show_model_thinking` and the new-conversation
  `thinking_history_policy_default`; `[console] raw_cli_permitted` is the
  Privacy & Security raw CLI unlock), `[database]` (Storage),
  `[image_generation]`,
  `[internal_prompts]`, `[encryption]`, and `[rag.service]` (which RAG profile
  is active). Workspaces are the exception — they live in their own database,
  not in `config.toml`.

## Quirks & troubleshooting

- **"s" typed a letter instead of saving.** A text box had focus. Press **Esc**,
  then **s**. The footer tells you this is happening: its hints read "Esc, s".
- **"s" saved nothing.** **s** saves only the categories whose State banner says
  "save with s": Providers & Models, Web Search, Speech & TTS, Appearance,
  Console Behavior, Hooks, Storage, Privacy & Security, RAG and Network. On
  Network and most of the others, "No Settings changes to save." means nothing
  is edited. Anywhere else **s** only shows a note — use the page's own controls.
- **Four Appearance fields are less than they appear.** **Animations** and
  **Smooth scrolling** are saved but **nothing in the app reads them yet**.
  **Palette limit (themes)** is read only by a legacy window, not the command
  palette. **Web font size (px)** applies to the browser terminal when you serve
  the app over the web — it changes **nothing** in the TUI.
- **Appearance no longer has a theme field.** It shows a read-only summary
  (launch default + active theme) and an **Open Theme** button; switching or
  previewing a theme happens on the **Theme** category itself, via **Use**
  (switches and saves the launch default), **t**/**Try** (switches for this
  session only, saves nothing), the Theme editor's **Try** (session only), or
  the command palette's "Theme: Switch to \<name\>" (applies *and* rewrites
  the launch default). A theme you **Save** in the Theme editor is stored,
  registered, and repaints live if it happens to be the theme already
  running, but it is not made the launch default — press **Use** on it from
  the picker (where Save leaves you, highlighted) for that.
- **A splash change had no effect.** All splash settings are startup-only.
  Separately, **Animation speed (x)** is saved to a place this page does not
  read back, so it looks unchanged when you return (backlog task-2706).
- **Privacy & Security cannot edit credentials.** The posture rows are
  read-only. Key encryption is changed through the Encryption card's
  password-gated actions, which apply at once (no Save). The raw CLI unlock is
  the one value that uses the category's Save/Revert draft, while Arm/Disarm
  changes process memory only.
- **"Open Config File" didn't open anything.** By design — that palette command
  only prints the file's location.
- **A Console setting didn't take.** Global fallbacks reach new chats and open
  chats you have not touched; a chat with messages or edited settings keeps
  what it resolved (in that chat, **Chat settings** ▸ **Use saved defaults**,
  then **Apply to this chat**, adopts them), and a session or provider+model
  setting outranks them. Rail presentation is different: after a
  successful Save, return to a freshly opened Console screen to see it; no app
  restart is required.
- **Save Raw TOML is greyed out.** Validate the current text. If the file changed
  elsewhere, keep a copy of your draft, then **Revert Raw TOML** to reload before
  reapplying and validating the edits. Read failures also require a successful reload.
- **A category still shows "\*" after you left it.** Deliberate: drafts survive
  switching categories and leaving the screen, and no dialog warns you, so the
  **\*** is the reminder. Go back and press **s** or **r**. Advanced Config
  uses its own **Validate Raw TOML**, **Save Raw TOML**, and **Revert Raw TOML** controls.
  (Exceptions: Speech & TTS never leaves a **\*** behind, because leaving it
  forces the save/discard choice; nor does Theme, whose editor asks **Stay**,
  **Discard**, or **Save** before you leave it with unsaved edits.)
- **The Scope Inspector looks truncated.** Scroll it — "▼ more — scroll the
  inspector" at the bottom means there is more below.

Use **Settings → Overview → Research workspace sources…** after enabling owned workspace and Media file sync. [Setup and recovery](../Development/Owned-workspace-sync.md#research-sources)
