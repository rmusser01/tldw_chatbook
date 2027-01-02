# Console — Chat, source handoffs, live runs, and control actions.

For a first chat, follow [Your first session](getting-started.md). If you're already connected, jump to [Send your first message](console/chat-basics.md#send-your-first-message). If the message box is locked, see [the Get started card](#first-run-the-get-started-card).

## What this screen is for

Console is the app's chat and agent workbench: you talk to your configured
provider here, stage Library sources and RAG evidence into the
conversation, run agents in parallel tabs, and approve or deny the actions
those runs request. Advanced users can also run an explicitly armed, user-only
raw host command or open a separately armed persistent Terminal without
involving a model. Reach for Console to send a message, drive a live run, hand
work off between your sources and a model, or use a real interactive shell.
This page is the orientation tour; the details live on the child pages below:

- [Chat basics](console/chat-basics.md) — compose, send, stream, stop, act on messages.
- [Sessions, tabs & workspaces](console/sessions-tabs-workspaces.md) — tab strip, "Switch Session", conversation browser, workspaces.
- [Branching & rewind](console/branching-and-rewind.md) — regenerate variants, edit-and-resend forks, `/rewind`.
- [Attachments, images & voice](console/attachments-images-voice.md) — Attach picker, paste/drop, clipboard images, image generation, dictation.
- [Voice & hands-free](console/voice-and-hands-free.md) — hands-free loop, spoken commands, Speak replies, platform setup (incl. Linux players).
- [Video generation, playback & streaming](console/video.md) — `/generate-video`, ephemeral videos & tombstones, in-app playback, `/stream-video`.
- [Agent runs & tools](console/agent-runs-and-tools.md) — per-tab runs, fleet markers, approvals, skills, MCP tools.
- [Canvas](console/canvas.md) — create, revise, inspect, recover, and safely export interactive artifacts.
- [Context & RAG](console/context-and-rag.md) — "Current Context" viewer, prompts, retrieval scope, staged sources, Library RAG.
- [Semantic trace capture](console/semantic-trace-capture.md) — what Capture On saves, Safe/Full views, masking, forks, legacy traces, export, and purge.

## Getting there

- Press **Ctrl+2** from anywhere, or click **⌃2 Console** in the nav bar.
- **Ctrl+P** → "Tab Navigation: Switch to Console" in the command palette.
- Console is where chatbook opens at launch (`default_tab = "chat"` under `[general]` in `config.toml` is the default).

## Layout tour

![Console overview](images/console/overview.svg)

Top to bottom:

- **Header** — the title "Console", the subtitle "— Chat, source handoffs,
  live runs, and control actions.", the **Speak replies** and **Hands-free**
  switches, and a status badge. The badge shows the
  active chat's readiness word (see **Readiness words** below), or
  **Running** while a reply is generating. A few states take the readiness
  word's place: **Blocked** for a blocked turn, **Held · emergency stop**
  while an emergency stop holds new runs, **Next send pauses to compact**
  when the next send will compact first, and **May pause to compact** when
  the history is over the compaction trigger but some input is only
  estimated, as in an agent chat (the default), so the pause is not certain;
  below the trigger the badge keeps the readiness word. **Next send won't
  fit** says the system prompt, tools and attached context leave no room.
  Below 84 columns, where the word does not fit, the badge reads **Ready**,
  **Blocked** (also when the next send won't fit), or a short **Pauses**,
  **May pause** or **May not fit**.
- **Control bar** — one row of buttons: **New tab**, **Settings**, **⚓**
  (hook permissions), **Context rail**, **Search Library**, **Help**.
  (**Save as Chatbook** lives in the composer's **Menu** button, left of
  the draft.)
- **Left rail: "Console context"** — a pinned **Terminal** button, then
  separate sections for **Workspaces** (named workspaces and their
  conversations), **Conversations** (Default and unassigned conversations;
  the active chat is the row marked "active session"), **Model**, **Agent**,
  and **Details**, plus **Character** when character avatars are enabled.
  **Conversations** starts open; the rest start collapsed, so the whole rail
  fits without scrolling on an ordinary terminal. The full-width
  **Context ◂** header button collapses the rail; while collapsed, the
  **Context ▸** handle on the far left brings it back. With focus anywhere in the rail, **Ctrl+Shift+←**
  collapses every section and **Ctrl+Shift+→** expands them all.
  Colour in the rail follows your theme and carries four meanings: the
  theme's **primary** hue marks what you are *in* (the active workspace
  name, the active-chat line, and the selected conversation row); the
  **accent** hue marks a *value* beside its grey label (Temperature,
  Max tokens, Storage, …); **status** colours mark *state* (the Agent line
  while a run is running, done, stuck, or failed, and conversation rows
  whose fleet marker shows a run is running, needs approval, or finished);
  plain grey is labels and help copy. Keyboard focus keeps its own
  separate tint, so "which chat am I in" and "where is focus" never look
  the same. Every built-in theme and any theme saved from
  **Settings ▸ Theme** recolours the rail automatically.
- **Conversation pane** — titled "Conversation", extended to
  "Conversation | \<session title\>" once a session is active.
  Above it sits the session tab strip: one button per tab (each with a
  **✕** close button) ending in **New tab**.
- **Right rail: "Inspector"** — collapsed by default. Its **◂ Inspect**
  handle on the right edge grows small badges when something needs you
  (pending approvals, an available artifact). Opened, its full-width
  **▸ Inspect** header button collapses it, and the body holds
  **Sources**, the retrieval scope row ("Scope: everything" until you
  narrow it), the **Outputs** list of
  [what this chat produced](console/context-and-rag.md#outputs-what-this-chat-produced),
  a run status line, groups such as **Run**, **Tools**,
  **Approvals**, and **Artifacts**, the **"Live work sources"** card
  (ask Library sources before sending), and the **Chat settings**
  summary.
- **Staged-evidence strip** — appears at the top of the control deck,
  directly under the conversation pane and above the status chip strip,
  only while Library RAG evidence is staged in the active chat (a send
  that accepts it shows **Sources (N) · attached to this turn** on the reply;
  this accepted count does not establish provider contact);
  lists what's staged with an **Un-stage** button — see
  [Context & RAG](console/context-and-rag.md). The prompt-queue shelf
  occupies the same slot while prompts are queued.
- **Status chip strip** — one row of chips directly below the
  conversation pane (and below any staged-evidence or prompt-queue
  strip), above the composer: **Provider**, **Model**,
  **Assistant**, **Library search**, **Sources**, **Tools**,
  **Approvals**, and — once retrieval is narrowed — **Scope**. (Settings ▸
  Console Behavior ▸ **Status row placement** can move this row below the
  composer instead, restoring the older bottom-row layout; the collapse
  choice on its leading **Status ▾** control is remembered across visits
  and restarts.)
  The chips are actions, not just readouts: **Sources** and **Tools** open
  the Inspector rail (the only way to reach it in single-pane mode, where
  the edge handles hide), **Provider**/**Model** open the model picker,
  **Library search** opens the search settings, **Approvals** jumps to the
  pending approval card, and **Scope** opens the scope picker. The **Tools**
  chip only appears once tools are counted for the session (after your
  first send) — before that it stays hidden rather than guessing.
- **Composer row** — a slim one-row bar (it grows with your draft, up to
  eight rows, and shrinks back as the draft empties) marked by a one-column edge on its left that brightens and
  thickens while the composer has focus — the "Composer ▾" collapse toggle, the draft area
  ("Ask, command, or paste task..."), then **Send** and **Dictate** (Attach
  and Save live behind **Menu**); while a reply is streaming Send reads
  **Queue** and a **Stop** button appears at the right end of the row
  (**Ctrl+G** also stops it). **Send** is genuinely disabled whenever a send can't
  go through — nothing typed yet, setup incomplete, or a reply still
  streaming — and the reason shows inline next to it (e.g. "Send blocked —
  choose a model to continue ›"), so you never have to hover to find out
  why. When setup is the blocker, that reason is clickable and opens the
  setup wizard directly. A full context window is not setup: "Send blocked —
  fix model limits to continue ›" opens Chat settings with the cursor in
  **Max tokens**, as **Fix model limits** does, and never the setup wizard.
  A staged image the model can't read is not setup either: the reason reads
  "Send blocked — this model can't accept images" and is not a link. Pressing Enter while Send is blocked keeps the draft and writes
  the reason as a System row. That row names the first thing that blocks the
  send: when none of the staged Library evidence is available, it says so,
  even if provider setup is also unfinished.
  You can just start typing from almost anywhere on
  the screen: a printable key that the focused control does not use moves
  focus to the draft and lands there, from a status-strip segment, a rail or
  header button or a tab. Text fields, the Terminal and the transcript keep
  their keys (the transcript's single letters are commands), and Space still
  presses a focused button. While focus is outside the composer its draft
  area says **Esc to type**. A physically typed
  `! ` prefix switches to a red raw-host-command state only after the saved
  unlock and per-launch Arm gates; see
  [Chat basics](console/chat-basics.md#raw-cli-user-commands--full-host-authority).
- **Footer** — shortcut hints (F6, Shift+F6, F1, Enter, Ctrl+K, Ctrl+T,
  Ctrl+P), a word count, and database sizes. (Token usage lives in the
  status row's cost chip — e.g. "2.7k tok" — not in the footer.)

### Rail scrolling and focus

Context sections keep complete reading bodies up to their own limits: 15 rows
for Model, Agent, and Details; 20 for Workspaces and Conversations;
and 35 for Character. Inspector sections keep a 20-row limit, except
**Outputs**, which scrolls with the rail. **▼ more —
scroll** means more content remains inside the current section. In the
Context rail the outer hint names what is below the fold instead — **▼ Agent
· Details · +1** — listing as many hidden sections as fit and counting the
rest, so you can tell whether scrolling reaches what you want. The
Inspector's **▼ more sections — scroll** keeps the generic wording.
See [Reading long Context and Inspector sections](console/context-and-rag.md#reading-long-context-and-inspector-sections)
for pointer and keyboard navigation.

### Terminology

The Console docs use these words consistently:

- **Context rail** — the LEFT rail (workspaces, conversations, model,
  agent, details). Its full name is the "Console context" rail; Alt+C
  toggles it.
- **Inspector** — the RIGHT rail (sources, scope, environment, the run
  inspector, session settings). Alt+I toggles it.
- **Handle** — a collapsed rail's edge tab (**Context ▸** / **◂ Inspect**);
  click it (or use the Alt chord) to reopen the rail.
- **Staged sources** — Library items staged for the next send, listed in
  the Inspector's Sources tray. Staging happens from Library surfaces;
  the "Context rail" control-bar button opens the rail, it does not
  attach anything.
- **Retrieval scope** ("Scope") — the Library items retrieval is narrowed
  to (the Scope row in the Inspector). "Sources" (the kinds searched)
  and "Scope" (the items searched) are different settings.
- **Conversation Inspector** (Ctrl+Shift+P) — the read-only viewer of
  what the model has seen (**Current Context** tab) and is about to see
  (**Next Send** tab). Not the same surface as the Inspector rail.
- **Run inspector** — the run-status groups (Run recipe, Tools,
  Approvals, …) inside the Inspector rail.

### Small terminals

The shell adapts instead of clipping: below 35 rows the header banner hides
(and the control bar gains a small **Ready**/**Running**/**Blocked** marker
so the status identity survives); below 150 columns the Inspector rail
starts collapsed and below 100 columns the left rail starts collapsed too —
these compact collapses are only the default: opening a rail from its
handle (or via the **Sources**/**Tools** chips) works while the viewport can
still keep a usable transcript, and your stored open/closed preference is
kept and restored at wider sizes;
and below 84 columns the workspace switches to a single pane — both edge
handles hide and the transcript takes the full width, so it stays usable
even at 80x24 or 60x18. An explicitly opened rail yields to this rule once
the terminal cannot fit the rail plus a usable transcript (~70 columns for
the Context rail, ~74 for the Inspector); the preference itself survives and
the rail returns when the terminal widens again. When one of these width
rules closes a rail you had open, a one-time notice (once per rail per
session) says which rail collapsed and how to bring it back — the
Context handle for the left rail, **Alt+I** for the Inspector. An Inspector
the Console opened by itself closes without a notice.

The full-width layout on larger terminals remains primary, while short
terminals keep every Context header and complete open section reachable by
scrolling the rail.

### Focus mode

Focus mode (`Ctrl+Shift+F`, or the palette's "Quick Actions: Toggle Focus
Mode") strips the Console down to the conversation: the navigation bar and
the workbench header disappear; the one-line status bar — token count and
key hints — stays. It is the claude-code-style surface for heads-down
coding, and the comfortable shape on a phone over `--serve`, where fine
pointers and function keys are scarce.

- Start chrome-free every launch: set `[general] focus_mode = true`, or
  launch with `--focus` (which also forces the Console as the startup
  screen, overriding `default_tab`; first-run onboarding still comes
  first).
- Leaving is any navigation — a destination hotkey or a palette jump
  lands you on the target screen with normal chrome, and one
  `Ctrl+Shift+F` brings the focused Console back.
- Context usage remains available in the status line (on wide terminals)
  and via `Ctrl+Shift+P`.

### Phone & remote use over `--serve`

Chatbook can serve itself to a browser, which is how the Console becomes
a phone surface: the app runs on your computer (or any box that stays
on), and the phone opens a plain web page — no terminal app needed on
the phone beyond the browser.

**Start the server** (requires the `web` extra: `pip install -e ".[web]"`).
The remote example below assumes you have already configured a dedicated
Chatbook web access token, an exact HTTPS `public_url`, and either direct TLS
or a trusted TLS-terminating proxy as described in the
[Web Server operations guide](../../tldw_chatbook/Web_Server/README.md):

```bash
tldw-cli --serve --host 0.0.0.0 --port 8765
# or equivalently:
python -m tldw_chatbook.app --serve --host 0.0.0.0 --port 8765
```

Both entry points accept the same flags (`--host`, `--port`,
`--web-title`, `--debug`). Without `--host`, `--port` or `--debug` the server
uses the `[web_server]` config's `host`, `port` and `debug`, default `localhost`,
8000 and off. A
configured `host` meets the same bind policy as `--host`: a host other than
loopback refuses to start without a Chatbook web access token. `--host 0.0.0.0` makes the
server listen on every interface, but Chatbook refuses remote admission unless
the authenticated TLS policy is valid. Open the configured HTTPS `public_url`
in the phone's browser. Keep `--serve` bound to `localhost` when you do not want
remote access; a firewall alone is not a substitute for authentication and
encrypted transport.

**Make it phone-shaped.** Focus mode is the phone surface — press
`Ctrl+Shift+F` from a desktop session first, or launch the server with
`--focus` so every connection starts chrome-free (set
`[general] focus_mode = true` to make that permanent). Below ~70 columns
the rails yield to the transcript automatically, so the conversation is
readable without any setup.

**What works by touch.** The things a soft keyboard cannot reach all
have on-screen routes:

- Sending uses the composer's **Send** button; the composer **Menu**
  gathers the actions desktop reaches through hotkeys.
- Tool approvals are fully tappable: **Allow once**, **Deny**, **More options**
  and **Details**, with counted batch actions or staged **Apply**.
- The header's **Hands-free** switch is the touch route into (and
  out of) the voice loop.
- The command palette (`Ctrl+P` — on-screen keyboards can usually
  produce this) is the universal escape hatch; on a phone without
  Escape or function keys, reaching Settings or another screen from
  the palette is the intended path, and any such jump also exits focus
  mode (one `Ctrl+Shift+F` returns to the focused Console).

Nothing about the desktop experience changes: `--serve` simply adds a
second, browser-based way in. Multiple browser tabs are independent
sessions of the same app instance.

### First run: the "Get started" card

On a brand-new install, an app-level first-run wizard
([First-run setup](First_Run_Setup.md)) offers to set up a provider and
model first — it is skippable, and Settings can do everything later.

If no provider is configured when you open Console, the shell is replaced
by a **Get started** card with three numbered steps — "Connect a provider
(API key or local server)", "Pick a model", "Send your first message" —
marked with ● (current) and ○ (pending) glyphs, plus the note "Composer
unlocks after setup". The current first step names this chat's provider
beside its readiness word, for example "OpenAI: Not ready · no key", so a
detected server offered below it is not mistaken for the one without a
key. A long provider name is shortened with "…" so the readiness word
stays on one line. Behind the card, the workbench is covered by a plain
dim fill with nothing drawn on it. Under its plain-language line about
providers, the card says "Cloud setup opens Settings and comes back here,
except for custom endpoints. Press Enter to use the highlighted action." —
Enter is the only key the card names, matching the footer's Enter hint.
While the card shows, the only Console keys the footer names are the ones
that work under it: **Enter**, **F1** help and **Ctrl+P** palette (the
app-wide Ctrl+Shift+F and Ctrl+Q stay). Alt+M, Ctrl+O, F6 and the other
Console keys do nothing until setup is done, so they are not listed.
Typing while the card shows brings up one notice: "Typing is locked until
setup finishes — press Enter to use the highlighted action."
While a dialog is open over the Console (Switch model, for one), with the
card showing or not, the footer names only **Ctrl+P** palette and **Ctrl+Q**
quit: Enter acts on the dialog, and F1, F6, Ctrl+Shift+F and the Console's
own keys (Alt+M, Ctrl+K and the rest) do nothing under it. The Console's
keys come back when the dialog closes.
Its button follows the current
step. **Set up provider** opens **Settings ▸ Providers & Models** on this chat's
provider with the API key field in focus. Type or paste the key, press **Esc**
then **s** to save, and focus moves to **Return to Console**: **Enter** there
brings you back to this chat with the composer ready (see
[Settings — Coming back from a provider fix](settings.md#coming-back-from-a-provider-fix)).
For Anthropic signed in with a Claude subscription whose credential is missing
or expired, the button reads **Review credentials** instead. That is fixed
outside the app, by logging in with Claude Code, so Settings opens with the API
key field disabled and focus on **Return to Console**: **Enter** there comes
back to this chat.
For a chat on a named custom endpoint whose key is missing, the button reads
**Set up provider** as well, but that page cannot save a custom endpoint: the
API key field is disabled, no **Return to Console** shows, and focus starts on
**Edit this endpoint in Custom endpoints**. **Enter** there opens the
endpoint's editor; come back to the Console yourself when it is fixed.
**Choose provider** and
**Choose model** open **Switch model**, where a model is always picked as a
provider·model pair (Choose model opens with Find filled with this chat's
provider name, so it lists that provider's models and any other row whose
provider name or model id contains it; clear Find to see every provider); an
endpoint step (**Configure endpoint**) opens **Chat settings**. The composer
stays locked until a provider and model are configured; once they are, the
empty transcript names what is connected, for example "Setup complete — OpenAI
· gpt-4.1-mini. Ready · not tested — type a message to begin." (a model saved
as a file path, as llama.cpp models often are, shows its file name). The
readiness word is the one the header shows, so after a test it reads, for
example, "Ready · reachable 14:01 — type a message to begin." That line is the
arrival receipt: it shows until your first-ever send, and nothing about it is
sent to the model. Once that first send's reply arrives, setup guidance is
gone for good: a tab you open afterwards, in the same visit or later, shows
"No messages yet." rather than the Get started card or the ready line.
Chatbook records that first send in config.toml once
Console is idle after the reply; a message you send while that save runs
waits for it and is then sent (a `!` command asks you to press Send again).


A pair picked in Switch model from the card applies to this chat. While no
default for new chats works yet (none is saved, or the saved one cannot
send), it also becomes that default, so the next new chat is not blocked
again. The switcher's scope line says which before you press Enter:
"Applies to: this chat · also the default for new chats", or "Applies to:
this chat only", and the Enter key's label matches it: "Enter apply to this
chat and new chats", or "Enter apply to this chat". When Enter also sets the
default, the **Ctrl+N** hint is left out of the key row, since Enter already
does what it would. A pair that cannot send
is refused there with the reason, and Esc returns to the card with nothing
saved.

**Arriving from setup.** Finishing first-run setup with **Start chatting**
opens one chat on the saved provider and model, with no notice. Notices that
do appear in Console are drawn below the nav tabs, header and control rows
and the chat tab strip, so they never cover the tab bar, the voice controls,
the readiness badge or the New tab and Temporary buttons.
"A Console turn completed while hidden" appears only when the turn finished
while Console was not on screen, or in a tab you were not viewing. A dialog
open over Console (Switch model, Rename, the command palette) does not count
as hidden.

If you skipped setup because a provider key is exported in your shell (for
example `ANTHROPIC_API_KEY`) but new chats still use a provider without a
key, the card also lists each provider whose key it found, one button each
(up to three): **Found ANTHROPIC_API_KEY · Use Anthropic**. Choosing one makes
that provider and its default model the chat default, reading the key from
the environment variable (only the variable's name is saved, never the key),
in one save, and this chat moves onto it. If the save fails, nothing changes
and a notice says so. A provider you already set up with a saved key is not
offered: its saved key is the one chats use, and choosing the environment
variable instead would replace it.

**Readiness words.** Every model surface — the header's status badge, the
Model section's status line, this card's current step, the
Switch model rows, Chat settings and the Settings test result — says the
same one of five things for the same connection:

| Word | Means |
|---|---|
| **Ready · not tested** | Nothing blocks a send, and nothing has been checked this session. |
| **Ready · reachable 14:01** | A local, URL or custom endpoint answered its model listing at that local time. A cloud key check that accepted the key but did not list this model reads this too. |
| **Ready · reachable 14:01 · model not listed** | A local server answered, but its model list names other models and not your default one. Sending is not blocked, since some servers answer whatever model name they are sent; if replies fail, pick a listed model in Switch model. Chat settings' Model row reads "Selected — not in this server's model list". Ollama lists a model by its tag, so `llama3.2` counts as listed when the list names `llama3.2:latest`, whichever provider reached the server (Custom OpenAI on Ollama's `/v1` too); a tagged id such as `llama3.2:1b` must match exactly. |
| **Key verified 14:01** | The provider accepted a cloud key at that local time, through an authenticated model listing that listed this model or the provider's own key check. Nothing was generated, so this proves the key, not a reply. In Switch model each row reads its own model this way, so one key check can show some of a provider's rows Key verified and others reachable. |
| **Ready · verified 14:01** | A paid generation test of this model succeeded at that time. A test of one model never verifies another. |
| **Not ready · \<reason\>** | A setup blocker or a known failure, such as "no key", "key rejected", "refused :9099", "timed out", "untrusted cert" (the server's certificate isn't trusted — add your CA in Settings ▸ Network), "plain http" (an https address on a plain-HTTP server), "no model", "window too small", "model not found" or "no reply" (the model's last first reply never started; see below). A setup blocker is named before a failed test: with no model chosen, a refused server still reads "no model". |

The words carry the state; colour only repeats it (the Model section line
turns red when Not ready). While an emergency stop (see Keyboard & commands)
is active the header badge reads **Held · emergency stop** instead, because
no send can start until it is cleared. A provider whose model list is public proves
nothing about your key by listing it. OpenRouter and Hugging Face get a
separate authenticated key check instead, so a rejected or expired key reads
"Not ready · key rejected". Any key check counts, not only a send: if setup's
check, Settings' **Test Provider** or the startup model-list check got a 401,
the chat reads "Not ready · key rejected" ("… rejected this API key when it
was checked") before you send anything. A new key starts clean, and a check
that accepts the key, or a reply, clears it. NVIDIA NIM and
Novita have no such check: they read "models listed; key not checked" and
stay "Ready · not tested".

"Not ready · window too small" means the chat's reply reservation (Max
tokens) leaves no room for your message in the model's context window; its
fix action is **Fix model limits**, which opens Chat settings with the
cursor in **Max tokens**, and the composer reads "Send blocked — fix model
limits to continue ›"; clicking that line opens the same place, never the
setup wizard. The composer still takes your message: a new
profile's empty chat shows the word, its reason ("Replies reserve 200,000 of
gpt-4o's 128,000-token context window…") and **Fix model limits** on one
line instead of the Get started card, and your draft is kept while you lower
Max tokens. Once a first reply has arrived on this profile, an empty chat
(a new tab, or after a restart) shows only **Fix model limits** under "No
messages yet."; the header word and the composer line still name the reason.
In the model switcher, a row is judged with the Max tokens typed in its
values strip, so the row turns "Not ready · window too small" as you type a
value Enter would refuse. **Save as model default** and **Default for new
chats** apply the pair to this chat too, so they refuse that value the same
way: the switcher says "… lower Max tokens, then save it as a default.", and
Chat settings dims both buttons and names the reason above the footer
("Unavailable: Replies reserve 200,000 of gpt-4o's …"). The same check runs before every
send, so this word appears before a send is refused, not after. When the
model's window is only estimated (no catalog entry and no size reported by
the server), the reply reservation never takes more than about half of that
estimate, so a first message always fits; a Max tokens that already leaves
that much room is sent unchanged. A window a local server reported (llama.cpp's
`-c`, Ollama's loaded context) is trusted for one minute and until you save
that provider's settings: restart the server with a larger context and the
word clears within a minute, or at once when you save a setting of that
provider. Saving anything else (another provider, a screen's layout) keeps
it. It also counts only for the server that reported it: another server
serving the same model id starts from its own window.

A send that fails also changes the word. If the provider rejects the key on
a message (401), the chat reads "Not ready · key rejected"; if it cannot find
the model (404), "Not ready · model not found"; if the model's first reply
never started before the first-token window and the 10 seconds after it ran
out, "Not ready · no reply" for that model (a reply that starts in those 10
seconds or stops partway changes nothing, and a refusal that arrives late
reads as that refusal). These words explain the last
failure but never lock the composer, not even before a new profile's first
reply: an empty chat shows the word and its reason on one line instead of the
Get started card. Send again to retry; a reply clears them, as does saving
any of that provider's settings (its key, endpoint or models). A later send to
that model that fails another way also replaces "no reply", and a "no reply"
replaces an earlier "model not found". "No reply" says the model was slow,
not that it is missing: it can still be made the default for new chats
(**Ctrl+N**, or **Make default for new chats** in Chat settings), and Home
still offers to start a conversation, though its Model word reads "Not
ready" too. Nothing offers a fix for it, since there is nothing to fix: the
Chat settings button reads **Configure**, as when the model is ready, the
empty chat shows no recovery button, and the reason lists the options
(send again, wait longer by raising the first-token setting, or choose
another model). Saving
anything else, such as another provider or the app's own state when you
visit a screen, keeps them. A 403 changes nothing, because it is often
about one message or model rather than the key.

A rate limit (429) says so, with the provider's own reason when it gives one,
for example "Provider error from Google Gemini: rate limit exceeded. Status:
429. Google Gemini says: You exceeded your current quota… Free-tier limit: 20
requests per day for gemini-3.8-flash. Retry in 38527s." A run retries a 429
or 5xx a couple of times first (`[console] agent_max_model_retries`, 2 by
default), with trace capture on or off. If the error persists, the run
switches to the next ready provider listed in `[console]
agent_fallback_providers`, with trace capture on or off; a 402 or 403 (out of
credit or quota) switches at once. When the list is spent, the provider's
error ends the run, and you send again when the limit allows. With capture on,
the trace shows the failed calls and the fallback provider's calls, each with
its provider (see [Semantic trace capture](console/semantic-trace-capture.md)).

A known connection failure blocks sending too. When a connection test of
this chat's server — **Test connection & list models** in Chat settings, or
the Key check's **Test (t)** in Settings — was refused or timed out, the Console reads,
for example, "Not ready · refused :9099" (the header badge, the Model
section, the Chat settings rows, the Inspector's **Setup** row and this
card's "Reconnect the provider server" step), and the composer reads "Send
blocked — retry the connection to continue". A test that reached the server
but got an error answer (an HTTP error, or a reply that is not a model list)
reads "Send blocked — finish provider setup to continue" instead, because
retrying cannot fix it. After a 401 ("Not ready · key
rejected") it reads "Send blocked — key rejected; update the API key",
never "add an API key". **Retry connection** tests that same server again
in place; it opens no settings. If the server now answers, the chat is Ready and Send
unlocks; if not, a "still unreachable" notice says so. A cloud provider's
key check (Settings **t**) that timed out or could not connect is the
exception: the Console never contacts a cloud provider itself, so **Retry
connection** opens **Settings ▸ Providers & Models** at that provider and
says "Press t to test \<provider\> again". Settings opens with focus on
**Return to Console**, under the Default model's **Applies to** row: press
**t** to test, then **Enter** to come back to this chat. If you change
something first, such as the key, the button hides until you save, and the
save puts focus back on it (saving only **Prompt-cache snapshots**, under
**Advanced**, brings the button back without moving focus to it); see
[Settings — Coming back from a provider fix](settings.md#coming-back-from-a-provider-fix).
When edits to that provider are still unsaved from an earlier visit, Settings
opens with focus on **Return without saving**, here and for **Review
credentials**.
Every test sends the
API key a message would use, so a local server started with a key (vLLM's
`--api-key`, for example) is tested with it, and "key rejected" means that
key was refused (a 401). A 403 from any model listing, local or cloud, means
only that the key may not list models: it reads "Ready · not tested" and
never blocks sending. When the test sent no key, Chat settings' **Test
connection** line adds "If this server needs a key, add it in Settings ▸
Providers & Models (F4).", since a server may answer a missing key that way.
Test results last for this session only, and a test of a
different endpoint or key never changes this chat's readiness.

A second action, **Write a note in Library**, stays available beside it for
as long as the card is showing — it needs no provider, and opens Library's
New note view directly. A local-first user who came for notes is not stuck
behind a provider-only card. A third action joins them when a loopback
server is found on this machine — "Use detected \<provider\> (\<host:port\>)",
naming what it found and where (only `127.0.0.1` and `localhost` are ever
offered, and the endpoint is shown without credentials or scheme). It takes
focus when it appears, so a local first run is two keys. **Enter** opens
Switch model on that provider: Find holds the provider's name, the rows are
the models the server listed (up to 30; type to narrow a longer list), read
from the address it answered on, and the first one is highlighted. **Enter**
again applies the highlighted model to this chat, makes the pair the default
for new chats and saves the server's address (for KoboldCpp, the native
`/api/v1/generate` route at that address, which its sends need); move the
highlight first to pick another. Nothing is saved until that second Enter,
and Esc returns to the card. An address still at the shipped default (llama.cpp's
`http://localhost:8080`) is not one you chose, even after you edited the
provider's other settings, so the detected one replaces it. If you saved a
different address for that provider, it is kept: the detected server is
used for the pair you picked here, in this chat only, until this chat's
model or settings change (another pick in Switch model, or Apply in Chat
settings, returns it to the saved address) or Chatbook restarts, and a
notice says so and names the saved address, as in "Keeping the saved
endpoint http://kobold_cpp:5001/api/v1/generate for KoboldCpp; using the
detected server for this session only." If the default cannot be saved, a notice says the pick
applies to this chat only, and the detected server is used the same way.
Discovery runs when Console first shows the card, and again each time
Console comes back to the card with nothing found, as after a trip to
Settings or a dialog closed over the card; a well-known port where nothing
answers stays silent. It checks the same addresses first-run setup checks
(LM Studio's :1234 among them). A server you start while the card shows is
offered the next time you come back to it, or at once when you choose **Look
again for a local server**, which the card shows while nothing was found —
the card never polls. Once one is found, discovery stops, and the current
step reads "No model connected" instead of "no key". If you exported a key
for a provider other than the configured one (only `ANTHROPIC_API_KEY`,
say), **Set up provider** opens Settings ▸ Providers & Models on that
provider.

Every action on the card is drawn as a button with a rounded edge, one under
the other; Tab and Shift+Tab move between the ones shown, wrapping at either
end, and the focused one grows heavy side rails, so which one Enter will press
is visible without reading the text. Focus stays where Tab put it while the
card refreshes; only a newly found server's action takes it, once. Esc does
not close the card.

If you land here with a handoff already staged — e.g. from Library's
**Use in Console** on a Search/RAG result or on an open note while a
provider isn't set up yet — the card shows an extra line under
"Get started" naming what's staged and that finishing setup is what
unlocks it (for example,
"Library Search/RAG evidence staged — finish provider setup to use it.").
The handoff itself is never lost: it's the same staged context the
composer-level strip below shows once setup completes.

## Features & controls

### Control bar

| Control | What it does |
|---|---|
| **New tab** | Creates a Console tab — see [Sessions, tabs & workspaces](console/sessions-tabs-workspaces.md). |
| **Settings** | Opens **Chat settings** (provider, model, generation, and context and memory). |
| **⚓** | Opens hook permissions: saved hook commands and what they may run. It shows a count (for example **⚓ 2**) while hooks need review — see [Run hooks](console/agent-runs-and-tools.md#run-hooks--your-own-commands-at-session-lifecycle-points). |
| **Context rail** | Opens the "Console context" rail (source staging is done from Library) — see [Context & RAG](console/context-and-rag.md). |
| **Search Library** | Runs a user-initiated **Manual Search Library** request before sending; it remains available regardless of the conversation's automatic or assistant policy — see [Context & RAG](console/context-and-rag.md#per-conversation-library-controls). |
| **Save as Chatbook** (composer **Menu**) | Saves this run as a Chatbook — see [Artifacts](artifacts.md). |
| **Buddy** (composer **Menu**) | Manage independent Buddy artwork, follow a conversation/workspace, and change Persona settings — see [Buddies](buddies.md). |
| **Help** | Opens the Console help panel (same as F1). |
| **Speak replies** (header) | Speaks new assistant replies in this conversation — see [Voice & hands-free](console/voice-and-hands-free.md). |
| **Hands-free** (header) | Enters/exits the voice conversation loop (same as Ctrl+Shift+H) — the switch is the touch/soft-keyboard route into the mode. See [Voice & hands-free](console/voice-and-hands-free.md). |

For local Kokoro, open **Settings > Speech & TTS** and use **Exact** voice policy
with a Kokoro voice value. If an older configuration shows **Server default**,
choose Exact and save. Selection errors identify the setting or voice profile
that needs attention; correct it before trying speech again. In **Lab > Speech**,
Kokoro's **Automatic (from voice)** language option follows the selected voice.
Automatic reply speech follows Kokoro's **Use ONNX** setting in global Settings.
Speech Lab starts with **Use ONNX** enabled and its switch can explicitly select
PyTorch for a preview.

Kokoro PyTorch uses the official Kokoro v1 runtime and requires Python 3.11 or
3.12. Install `tldw_chatbook[local_tts]`; if English language setup fails, run
`python -m spacy download en_core_web_sm` in that same environment and retry.
Use a v1 `.pth` checkpoint and `.pt` voice packs; an adjacent `config.json` is
used when provided, otherwise the official v1 configuration is cached on first
use. Japanese and Chinese also need `misaki[ja]` and `misaki[zh]`, respectively.
On Apple Silicon, the PyTorch MPS option runs neural inference on the GPU and
Fourier operations on CPU. On Python 3.13 or later, use ONNX.
Oversized non-English phoneme sequences
fail with a request to split the text with newlines, rather than silently losing
the end of the speech.

Kokoro WAV, MP3 and other encoded files are limited to five minutes per request.
For longer speech, shorten the text or choose PCM; an oversized encoded request
fails without playing a truncated file. For every format except WAV and PCM, also
install `pydub` (part of `tldw_chatbook[local_tts]`) and FFmpeg. If Kokoro cannot
encode the chosen format, the Console and Speech Lab say so and keep no empty clip:
install both and restart, or choose WAV.

### Rails and handles

| Control | What it does |
|---|---|
| **Context ◂** / **▸ Inspect** headers | Collapse the open Context or Inspector rail; the entire painted header is the button. |
| **Context ▸** handle | Reopens the collapsed "Console context" rail when the viewport can retain a usable transcript. |
| **◂ Inspect** handle | Reopens the collapsed "Inspector" rail when the viewport can retain a usable transcript; shows badges like "1 appr" (pending approvals) or "art" (artifact ready) — F1 lists this legend. |
| **Workspaces** section | Shows every named workspace with its associated conversations in a native Tree. Its compact strip keeps **Switch**, **New**, and **RAG** together; **Switch** is also the route to Default. Starred conversations sort first within their workspace. |
| **Conversations** section | Independently searches, starts, and resumes only Default and unassigned conversations; favourited entries sort first and are marked beside the title. Each row carries an **\*** that opens its action menu — Favourite, Change status, Archive, Rename, and More ▸ Delete. See [Context & RAG](console/context-and-rag.md#workspaces-and-conversation-ownership). |
| **Model** section | Read-only Temperature / Max tokens / Streaming (On or Off) lines, the chat's readiness word (red only when Not ready), the system-prompt line and **Change  Alt+M**, which opens Switch model. The rows follow the chat through Apply, a new chat and switching chats. The active provider and model are read from the status bar, which shows them at every width. |
| **Agent** section | Live run status and the full run log — see [Agent runs & tools](console/agent-runs-and-tools.md). |
| **Details** section | Storage, sync, file tools, server, and handoff status for the workspace. |
| **Character** section | Appears only when the character-avatar preference is on. Its complete portrait is centered and keeps its aspect ratio; it only scales down to fit and is never stretched, cropped, or enlarged merely to fill the 35-row body. |

### Status chips

| Chip | What it shows |
|---|---|
| **Provider** / **Model** | The active provider and model for this session. The provider shows its display name — "llama.cpp", "OpenAI", or a custom endpoint's own name — never its config key; a long name is shortened with "…" and shows in full when the chip has focus. |
| **Assistant** / **Library** | The active assistant; the Library chip summarizes the two independent conversation controls in plain words, **Auto off/on · Agent access off/on**, for example **Library · Auto off · Agent access off** (its editor labels them **Auto: Never / Automatic** and **Assistant: Blocked / Allowed**). Open it to edit those controls and see whether allowed assistant tools use **Direct / RAG** mode. |
| **Sources** / **Tools** | Staged source count (e.g. "Sources: 0"); tool readiness (e.g. "Tools: 10 ready" — hidden until tools are counted). |
| **Approvals** | Pending approvals; press Enter or Space on it to jump to the approval card. |
| **Scope** | Appears when retrieval is narrowed ("Scope: N"); Enter or Space opens the scope picker. |

An entry that opens a dialog (Provider, Model, System prompt, Assistant,
Scope, the cost figure, and the composer menu's **Library access…**) opens
one dialog however fast it is pressed: presses that arrive while its dialog
is opening or open are ignored, and once the dialog closes the next press
opens it again. The composer menu (☰) and its **Prompts…** and **Improve
current draft** rows, Chat settings (Ctrl+O), the session switcher (Ctrl+K),
the workspace switcher (Alt+W), a workspace's **Files**, the image-style
picker and the prompt picker that `/system <name>` opens when no saved prompt
matches the name, or more than one does, follow the same rule, and none of
them opens over another dialog you have open. A dialog's own buttons still
open theirs over it: when **Configure provider / model** in Prompts opens
Chat settings, Prompts stays open beneath it.
Closing a dialog opened from the status row returns focus to
the row, so if you go on typing there, each Space or Enter presses that
entry again.

### Long conversations

Opening or switching to a long conversation shows the most recent stretch of it
first, rather than mounting the whole history up front — a 500-message session
opens in about a second instead of tens of seconds. Scroll to the top of what is
shown (wheel, Page Up, or the scrollbar) and the previous chunk is prepended
under you, keeping the same message in view; the jump-to-latest pill or a new
send takes you back to the tail. Nothing is deleted: exports, `/rewind`, and the
context sent to the model always use the full history.

Scroll-back no longer stops at the watermarks: the view slides rather than
grows. Once the mounted stretch reaches `prune_low_watermark` (12,000 rows by
default), scrolling further back keeps loading older history while the newest
end of the stretch is set aside the same way — so a very long session stays
reachable by scrolling, at a roughly constant memory cost. One deliberate
exception: a selected message is never set aside, so a selection pinned at
either end of the stretch pauses the sliding in that direction until you
clear it (Esc) — after a jump to an old message, the jumped-to selection
sits at the oldest end, so reading far enough past it eventually pauses the
forward walk the same way (the view stays bounded instead of growing).
Scrolling back down (or a jump to an old message — selecting one far outside
the stretch lands you on a fresh window around it instead of loading
everything in between) walks forward the same way, and the jump-to-latest
pill or a new send always returns you straight to a fresh view of the tail.
Tune it under `[chat_defaults]` in `config.toml`:

- `transcript_window_lines` (144) and `transcript_scrollback_lines` (96) are
  **floors**, not the budget. The window actually used is the larger of the
  floor and your terminal height ×6 (×4 per scroll-back step), so on any
  terminal 24 rows or taller the shipped floors change nothing — raise them
  above `height × 6` to widen the window, or set `transcript_window_lines` to
  `0` to mount the whole history at load, as before.
- `prune_low_watermark` / `prune_high_watermark` bound the mounted view itself
  and keep working with the window disabled. With the window disabled (or with
  watermarks set too small to hold a scroll-back step), sliding is off too:
  history the watermarks pruned is then reachable only via export or a jump,
  as before TASK-15777.

### Composer

The composer is a slim bar that floats one blank line clear of the status
row above and the footer below (compact terminals under 35 rows drop both
gaps). It is exactly as tall as your draft — one row when empty, growing
to eight as text wraps, shrinking back as it empties. The one-column edge
on its left carries its state: muted at rest, ready-green while a draft is
present, and thick focus-blue while the composer has focus.

Editing keys, send/stream/stop, attachments, and Mic dictation live in
[Chat basics](console/chat-basics.md) and
[Attachments, images & voice](console/attachments-images-voice.md).
Shell-level: **Composer ▾** collapses the whole row to a single "Composer
hidden" line (with **Expand ▴** at its right, and **Stop** kept available
during a run); **Esc** expands it and returns the caret to your draft.

### Session settings & model selection

**Chat settings** is the one place provider, model, and generation settings
for one chat live. Open it with **Ctrl+O** from anywhere in
Console, `/settings`, the palette's "Console: Chat settings…", the control
bar's **Settings** button, or the action on the Inspector's **Chat
settings** card. Its title names the chat and counts your unsaved edits ("Chat
settings · Refactor plan · 2 unsaved edits"), and the line under the tabs
says what it changes: "Applies to this chat only · saved with the
conversation · defaults live in Settings ▸ Providers & Models (F4)". It is
176 columns by 22 rows, wide enough that every field's help line shows whole
at 211x44 and 235x52, and the **Model and generation**
view puts tuning first, so at 211x44 the whole view fits without scrolling:

- **Model**: the chat's model and its provider's name, where the pair comes
  from (*this chat*, or *edited \** once you change it here), the readiness
  word and the context window (e.g. "claude-sonnet-4-5 · Anthropic  this chat
  Ready · not tested · 200k context"), then **Change  Alt+M**. When no
  catalog knows the model's window, the row says so in the words Settings ▸
  Providers & Models ▸ Advanced uses: "context unknown". Request estimate
  then ends "(assumed; window unknown)" and the Context view names the
  fallback size budgets use until you enter the real limit there (e.g.
  "unknown, 32,000 assumed"). A long model
  id shows whole; only an id wider than the row is shortened in the middle,
  keeping its start and its end (a GGUF file's quant), and the provider's
  name is never cut. Below 100 columns the row shows only the pair and
  Change; the context window still reads in **Request estimate**. Change is
  the only way to change the model: it opens **Switch model** (below) in pick
  mode over Chat settings, listing the same provider·model pairs, plus the
  models a listing here found that a pick would keep on the **Endpoint** that
  listed them. A pick of another model on the chat's provider keeps an
  Endpoint you typed here, and on llama.cpp it keeps this chat's own server
  too (also after a pick of another provider in between); any other provider
  cannot send on an endpoint that is not saved, so there it takes the
  configured endpoint. A pick of a model already picked in this draft brings
  back the Endpoint it had, and a pick onto another provider takes that
  provider's own endpoint. A model whose pick would move the Endpoint is not listed, and
  changing the Endpoint drops the old listing. On the chat's provider, a
  listing here is that provider's rows: neither the configured server's
  listing nor a saved model the listing left out is offered. **Enter**
  picks a pair and returns to Chat settings with the draft moved to that
  exact provider and model; nothing is applied until **Apply**. **Esc** returns
  with nothing changed and focus on Change. Pick mode shows no values or
  default actions and cannot pick a NEEDS SETUP row; to use a model the list
  does not have, type its id in **Find** and pick the **TYPED MODEL ID** row.
  **Alt+M** works from anywhere in Chat settings, even in a text field; on
  macOS it needs the Option key set to send Meta, so the **Change** button is
  there for every keyboard.
- The core fields: **Temperature**, **Max tokens**, **Streaming** (On or Off)
  and the reasoning or thinking controls the model takes. Temperature takes
  the provider's own range: 0.0 to 2.0 for most, 0.0 to 1.0 for Anthropic.
  A cleared one says so ("Required: 0.0 to 1.0."), and Apply refuses a value
  outside it.
- Then four closed disclosures, each title one row: **Sampling** (Top P, Min P, Top K,
  Seed, Presence penalty, Frequency penalty), **Connection**, **Request
  estimate** and **Your name in this chat**. **Enter** on a title opens it.
  Each closed title already shows its value:
  - **Connection** names the server the chat sends to, where the key comes
    from, and where to change it, for example "Connection ·
    api.anthropic.com · key from env ANTHROPIC_API_KEY · change it in
    Settings ▸ Providers & Models". The key part reads *key from env
    \<variable\>*, *key saved*, *unsaved key* (typed here, not saved yet),
    *key missing* or *no key needed* (*Claude
    subscription* for Anthropic's subscription sign-in, and *key not
    checked* while another problem, such as a missing endpoint, comes
    first); the key itself is never shown, and neither is a user name or
    password written into the server address. A very long server name is shortened with "…" so
    the title stays one row. Typing a new **Endpoint** updates it at once.
  - **Request estimate** shows the estimate, for example "Request estimate ·
    10 / 200,000 tokens".
  - **Your name in this chat** shows the name this chat uses, or the global
    name with "(global default)" when the field is blank.

  Opened, **Connection** holds the **Endpoint** field (only for providers
  that take a server address; other providers show no Endpoint label),
  **Configure credential…** when a key is missing, **Test connection & list
  models**, the paid generation test with its confirmation step, and the
  readiness detail. It has no provider or model picker: a provider is never
  chosen without a model. A models listing reports what the server serves
  ("2 models listed") but never picks a model, even when it lists only one;
  **Change** does, and pick mode then lists the served models too. A model
  picked from a listing is not added to the provider's saved model list, and
  the listing's line says so after its count. To add one, use Settings ▸
  Providers & Models ▸ Advanced ▸ Saved model list: after **Discover models**,
  a model chosen in **Default model** joins the list when **s** saves, and
  **Add to model list** adds the models you check. A named custom endpoint
  (such as one made with **New endpoint…** or **Convert to named
  endpoint**) keeps its own model list instead, which the Saved model list
  controls do not change, so its line says the pick is
  not added to that endpoint's model list. To add one there, use Settings ▸
  Providers & Models ▸ Advanced ▸ Custom endpoints: **Edit** on the endpoint,
  add the model to **Models**, and press **Save endpoint**. When the chat is not ready (a missing key, an endpoint to
  set, no model), Chat settings opens with **Connection** already open and
  the fix focused (**Change** when the model is missing). Help that points at
  Settings names **F4**, the key that opens it.

Every field row reads the same way: the label, the value, a word saying
where the value comes from, and one line of help. The words are the ones
**Switch model** uses: *edited \** (changed in this open), *this chat*,
*model default*, *Console Behavior*, *provider* and *built-in*. A blank field
says what a blank sends: "the provider decides" (nothing is sent, so the
provider's own default applies), and its word reads *provider*; a blank
dropdown, such as **Reasoning effort**, shows *default* with the same help. A blank **Temperature** or **Top P** shows
its range instead, because Apply needs a value while the provider accepts the
field. Labels match Settings, for
example **Thinking budget**, and **Budget strategy** and **When limit nears**
under Context.

Fields the selected provider does not accept are hidden, not shown dimmed,
and the **Sampling** title says so on its one row. When their names fit it
names them, for example "Sampling · hidden for llama.cpp: Reasoning summary,
Verbosity, Thinking (this provider does not accept them)"; otherwise it
counts them, for Anthropic
"Sampling · Anthropic does not accept 7 fields (open to list them)". Opened,
**Sampling** lists every hidden field above its rows: "Anthropic does not
accept: Min P, Seed, Presence penalty, Frequency penalty, Reasoning effort,
Reasoning summary, Verbosity." A saved endpoint is judged
as the server type it was saved with, so a llama.cpp endpoint hides what
llama.cpp does not accept. Choosing another model updates the hidden fields,
the title and the list at once. A hidden field takes no focus,
is never sent, is cleared from the chat by **Apply**, and is not written by
**Save as model default**; a value saved for it earlier stays in
`config.toml` untouched. A cleared **Top P** (Custom OpenAI-compatible #2
does not accept it) reads *provider* in the chat's settings summary. A reasoning or thinking control whose support for
this model is not known stays visible, and its help line starts with "Support
not verified for this model." For **ONNX Runtime (local)** and
**Transformers (local)**, whose requests have no parameter map, no field's
support is known, so every field stays visible and each help line starts
that way. For llama.cpp and other strict local templates the **Reasoning
effort** list leaves out the levels the request would drop, such as
**Minimal**, as Settings' model defaults do. A level saved before stays
selected until you pick another; it is not cleared. The closed list shows
only "Minimal", the open list names it "Minimal (not supported here)", and
the row's help line says "Minimal is not supported here, so it is not sent."

Focus opens on **Temperature**, or, for a model that does not take it, on
the next core field shown (**Change** when none is). **Tab** walks the core fields, the four
disclosure titles and the footer to **Apply to this chat**, never into
a closed disclosure; **Shift+Tab** from Temperature reaches **Change**, then
the view tabs. A focus target that a credential round trip cannot restore
lands on **Change**.
The **Context and memory** view keeps its taller frame and scrolls.
Switching views opens the other view at its top, however far the one you
left was scrolled, so **Context and memory** starts at **Model capacity**
with **Budget strategy** focused, and **Model and generation** starts at the
**Model** row with **Temperature** focused. A chat that is not ready opens on
its fix instead, as it does when Chat settings opens: **Change** when no
model is chosen, or the open **Connection** disclosure's fix (such as
**Configure credential…**) below the tuning rows. Pressing the tab of the
view already shown does nothing. The tab of the view shown starts with "●"
("● Model and generation"), whichever way the view was
reached: a click, **Enter** on the tab, or **Alt+M** from **Context and
memory**, which returns to **Model and generation** with **Change** focused
once you pick a model or press **Esc**.

The footer reads, left to right: the Esc hint (below), **Use saved
defaults**, **Save as model default**, **Default for new chats (Ctrl+N)** and
**Apply to this chat (Ctrl+Enter)**. Each key works from any field. Only
**Save as model default** and **Default for new chats** write
`config.toml`; **Apply to this chat** changes this chat alone and writes no
configuration. **Save as model default** shows only while the draft differs
from the saved defaults, the same test that dims **Use saved defaults**, so
the footer never offers a save beside **Matches saved defaults**. While the
unsaved-changes prompt shows, **Alt+M** and **Ctrl+N** do nothing. The
**Context and memory** view's footer is the Esc hint and **Apply to this
chat**, without the default actions. The line above the footer names the button it
explains and where that default goes ("Save as model default: future chats on
this Anthropic model use these values.") and shows only beside **Save as model
default**, so the **Context and memory** view never shows it.

An **Endpoint** you change here has to be saved before the chat can use it,
for a provider whose server address is kept in Settings (vLLM or Ollama, for
example). While it is unsaved the **Model** row reads "Not ready · endpoint
unsaved", and the **Model and generation** footer offers **Save endpoint &
use model** in place of **Apply to this chat**: it saves the endpoint and
model for future conversations, then uses them in this chat. On **Context
and memory**, **Apply to this chat** is hidden as well and nothing stands in
for it, so the line above the footer says where to go: "Save the vLLM
endpoint in Model and generation to continue."
For KoboldCpp, **Save endpoint & use model** saves only its native
`/api/v1/generate` address: a bare root or an OpenAI path such as `/v1` is
refused with "KoboldCpp needs its native /api/v1/generate address. For an
OpenAI-compatible server, choose Custom instead." and nothing is written.
For MLX-LM it saves the address's host and port, and refuses an `https://`
address, a path other than `/v1` or user information, writing nothing.
For every provider it writes only an address **s** in Settings would accept,
in the form **s** writes it. For one **s** refuses, such as an address with a
query (`?api_key=…`), a fragment or an ambiguous path, it shows the reason
**s** gives, such as "Endpoint URL must not include a query.", and submits
nothing.
An address typed without `http://` or `https://` is read as **s** reads it.
`localhost`, `127.0.0.1` or `[::1]`, such as `localhost:8080`, is read as
`http://`, so for vLLM **Save endpoint & use model** writes
`http://localhost:8080/v1/chat/completions`. Any other address typed without
a scheme, such as `gpu-box.lan:8080` (or `LOCALHOST:8080` and
`127.0.0.2:8080`, which are not those exact spellings), reads "Invalid URL",
for llama.cpp too. The Endpoint line of the chat's settings summary then reads
"Endpoint: Invalid (add http:// or https://)": add the scheme, as in
`http://gpu-box.lan:8080`. A value that is not an address and port or an IP
address, such as a key pasted into the field, reads just "Endpoint: Invalid",
as does any other invalid endpoint. Console never contacts such an address for
llama.cpp, whether it is the chat's endpoint (including a chat saved before
Chat settings refused the address) or comes from `[api_settings.llama_cpp]`,
`[console] llama_cpp_base_url_override` or `TLDW_CONSOLE_LLAMA_CPP_BASE_URL`;
the Endpoint line reads the same for all of them, and Chat settings and a send
read "Provider blocked: invalid llama.cpp base URL:" and the reason, as in
"Remote endpoint URLs must include an HTTP or HTTPS scheme." A llama.cpp custom
endpoint whose base URL is such an address is not loaded, so a chat on it reads
"Provider blocked: this custom endpoint is not loaded:" with the reason, then
"Fix it in Settings ▸ Custom endpoints." A chat whose custom endpoint was
removed reads "Provider blocked: this custom endpoint is no longer configured.
Restore its entry or choose another provider before sending.", in Chat
settings and when you send.
Every other address **s** refuses is refused the same way, for every
provider: a host such as `-bad.corp`, `127.1`, `localhost..` or a non-ASCII
one such as `bücher.example`, an IPv6 address with a zone ID, and an address
with a query, a fragment or a user name and password read "Invalid URL",
whether it is the chat's endpoint or the provider's configured one, and a
send says why, as in "Provider blocked: Endpoint URL must not include a
query." Console neither sends to such an address nor checks it, and neither
does an agent's sub-call, an approval summary or `/image`'s conversation
context call. The provider's configured endpoint includes one in a table only
its adapter reads, such as `[api_settings.aphrodite_api] api_url`,
`[api_settings.ooba_api] api_ip` or HuggingFace's older `huggingface_api`
table (its `router_base_url` in router mode), when the provider's own table
has none; Console sends HuggingFace to the address it checked. For MLX-LM it is always the
address MLX-LM builds from its `host` and `port` (`http://127.0.0.1:8080/v1`
when neither is set), which is where it sends; its `api_url` is not used. A
custom endpoint whose base URL is one of these is not loaded,
like the llama.cpp one above; Settings lists it with the reason so you can fix
or delete it.
A value typed without a scheme and without a port is shown as "invalid
endpoint" unless it is on this computer (`localhost`, any `127.x.x.x` address
or `[::1]`), because it could be a key pasted into the field.
A Docker Compose service name, such as `http://kobold_cpp:5001` or
`http://vllm/v1`, is an endpoint like any other: two different ones are
different servers, so a chat on one that is not saved is blocked until you
save it, and the blocked message names both addresses. A bare name with no
port and no path, such as `http://kobold`, is compared the same way but shown
as "invalid endpoint", because it could be a key pasted into the field.

**Use saved defaults** is how a chat that already holds work picks up
defaults you saved later (a chat nobody has used yet follows them on its
own). It replaces the draft with exactly what a new chat on the same
provider and model would start with: the model's saved defaults, then the
provider's saved Console defaults, then Console Behavior, then the provider's
settings. Any unapplied edit to a generation field or the endpoint is
replaced (an edit to **Your name in this chat** is kept), every
field that now differs from the chat reads *edited \**, and the provider and
model stay as they are. Nothing changes until you **Apply to this chat**.
While the draft already equals those defaults, the button is dimmed and reads
**Matches saved defaults**.

The modal is a dense form: every field, dropdown and button in it (the
**Model and generation** / **Context and memory** tabs included) is one row
tall, with its label on the same row. The tab of the view shown starts with
"●". A thin bar at a field's left edge marks
it as editable; the focused field's bar turns thick, its row fills with the
focus colour and its value turns bold. The bars and the modal's frame are
drawn at 3:1 or more against the background in every theme, so they stay
visible. In an open dropdown or the model list, the highlighted choice is a
solid bar in the theme's primary text colour with its label in the panel
colour, and a focused **Apply to this chat** keeps its colour instead of
dimming; a focused plain button always stands out from the panel at least as much as it does unfocused. Each field is as wide as the value it
holds, not as wide as the window: a number gets 12 columns, a dropdown is as
wide as its longest choice, and text is capped by what it holds (your name in
this chat 32, an endpoint URL 64). The fields keep
their width on a wider terminal. The reasoning and thinking dropdowns
(**Reasoning effort**, **Reasoning summary**, **Verbosity**, **Thinking**)
show their choice, or "default" when none is set. A value saved earlier that
the dropdown does not offer is not dropped silently: "Saved value is
unavailable. Choose one of: …" appears beside the dropdown in the error
colour, and saving waits until you pick a choice. When the form is taller
than the window,
"▼ more — scroll for the rest" sits under it while anything is left below and
disappears once you have scrolled to the bottom; scroll back up and it
returns.

Closing never throws edits away without asking. At its left, the
footer reads "Esc close" while nothing is edited, and "Esc close (asks: 2
unsaved)" once something is, counting edits in both tabs and any carried in
from the **Alt+M** popover. Changing a value back to what the chat already
uses is not an edit. Clearing **Temperature** or **Top P** is one. A chat
whose **Streaming** follows its default shows the value it inherits and where
it comes from; picking On or Off pins it for this chat, which counts as an
edit even when it matches the inherited value. A model you pick with
**Change** counts as one edit, **Model**: what the switch itself changes is
not counted, such as the new model's defaults, **Streaming** following its
default again, or a field the new provider does not accept being cleared.
An edit you made before the switch still counts when the new model keeps
it, and picking the original model back counts only the edits you made to
it.
With edits, **Esc** and a click outside the modal
open a prompt that names the edited fields ("2 unsaved edits to
this chat: Temperature, Max tokens.") and offers **Apply to this chat**
(Enter), **Discard** (d) and **Keep editing** (Esc). Keep editing puts you
back in the field you were editing. Apply goes through the same path as the
footer's **Apply to this chat** button, so it writes nothing to
`config.toml`; if a value is invalid, the modal stays open with the error
summary. When Apply is unavailable (a run is active, say), the prompt says
so, shows **Apply to this chat** dimmed, and starts on **Keep editing**. A
pending memory reset or a running compaction still asks first, and the
footer says so ("Esc close (asks: memory reset)", "Esc close (asks:
compaction running)"); once you answer that, the unsaved prompt follows.
**Ctrl+Q** stops at the same three, naming each one that applies. With
unapplied edits it asks **Discard changes and quit?** (**Keep editing**
leaves the modal as it was). With only a pending memory reset or a running
compaction nothing you typed is lost, so it asks **Quit now?** instead:
**Quit anyway** keeps the reset (Undo is no longer available) or abandons the
compaction, and **Stay** returns to the modal.

Need another server beyond the built-in providers? **New endpoint…**, next
to **Endpoint**, creates a named custom endpoint without leaving the modal:
pick a template (blank OpenAI-compatible, any provider, or an existing named
entry), adjust family, URL, and models, name it, and **Create**. The entry
is saved to `config.toml` immediately. **Create** then lists the models the
new server serves (the **Connection** status line reads "Listing the models
<name> serves…" meanwhile; if the listing fails, pick mode still opens) and
opens Switch model's pick mode with the entry's name
in **Find**, offering those models beside the ones you named: pick one (or
type a model id after the name) and the chat moves to that pair, after
which the new server's connection is tested; **Esc** keeps the chat's pair.
If the unsaved-changes prompt is showing when the listing ends (you pressed
**Esc** meanwhile), pick mode does not open over it: a notice says "\<name\>
is saved. Pick its model with Change (Alt+M).", and after **Keep editing**,
**Change** offers the models the entry serves.
The `/endpoint` command opens Chat settings with this flow on top and lands
the entry the same way. Unlike a typed-in URL, an entry never trips the "Endpoint not
saved" block, and conversations using it survive restart. Renaming, editing, and deletion
(with a guard that detaches conversations first) live in **F4 ▸ Providers &
Models ▸ Custom endpoints**.

For a faster switch, **Alt+M** opens **Switch model**, a 140-column list of
provider·model pairs; every row is a pair, so you never pick a provider
without a model. Model ids are never shortened: on a very long id, the
row's notes and readiness words give way first. On the Model chip and the
status strip, a model whose id is a file path, as llama.cpp names the
`.gguf` it loaded, reads as the file's name without its extension (a
generic name such as `model.gguf`, or the `ggml-model-q4_0.gguf` that
llama.cpp's quantize writes, keeps its folder: `Q4/model`,
`7B/ggml-model-q4_0`); this
list and the Inspector's Run recipe show the exact id, which is what every
request sends. Provider names show whole
while the list has room for the whole row; only in a narrower window, or
beside a very long model id, is a long one shortened in the middle, as "Custom OpenAI-co… #2". The Provider and Model chips, the rail's **Change  Alt+M**,
the palette's "Console: Switch model…" and `/model` open it too. `/model
<query>` (for example `/model son`) opens it with the query already in
**Find** and the best match highlighted; nothing applies until you press
**Enter**, and what you type next is added to the query. Focus starts in
**Find** and the rows are grouped:

- **PREVIOUS**, highlighted when the list opens, so **Alt+M** then **Enter**
  swaps back to the model you used before.
- **RECENT**, your recently used pairs, with **● CURRENT** on this chat's
  pair and when each was last used. A pair whose local server now lists
  other models (its address moved, say) is left out; this chat's own pair
  always stays.
- **READY PROVIDERS**, the first three models of each provider with no known
  blocker, never repeating a pair PREVIOUS or RECENT already lists: this
  chat's model first when it is that provider's and RECENT does not list it,
  then that provider's saved default for new chats, when its rows include it,
  then the rest in list order. An "… N more" row counts the others (Enter on
  it puts the provider's name in Find, and what you type next is added after
  it).
  Chat settings' model picker orders each provider's rows the same way, with
  its draft's model in place of this chat's. Find's matches are ranked by
  what you type; the saved default does not move them. A provider with its
  key saved and no model chosen is listed here too once its cached catalog
  lists a model: it is checked again with the first one. Several providers
  still at their shipped settings can point at one address (llama.cpp,
  Strata, PolyStrata and TabbyAPI all ship on `:8080`); when that server
  answers, it is listed once, under the first of them, and its rows end with
  the address it answered on (such as `localhost:8080`). A provider you set
  up or used always keeps its own rows, and typing a provider's name in
  Find lists it.
- **NEEDS SETUP**, providers with a blocker such as a missing key. **Enter**
  on one never applies it: it closes the list and opens **Settings ▸
  Providers & Models** at that provider, with its key, endpoint or model
  field in focus. Keys are only ever entered in Settings. Saving there also makes
  that provider, with the model the page shows, the default for new chats:
  every new chat, and every open chat with no messages and no edited
  settings, moves to it. **Return to Console** there comes back to this chat
  and reopens Switch model on that provider, saved or not: see
  [After Return to Console](#after-return-to-console). A local server that
  refused or timed out is listed first and reads "start it; rechecked on
  open": the fix is outside the app, so **Enter** on it only repeats that
  hint (the group's heading says "Enter opens the fix or explains it"). A
  cloud provider whose key check timed out reads "Enter: open Settings"
  instead, since only **t** there checks it again.
- **NOT RUNNING**, a line naming the local servers you never set up that
  refused (it goes on to a second line when the names do not fit): a provider still at its shipped settings (such as TabbyAPI on
  `localhost:8080`) that is not this chat's, the default's or a recent
  chat's provider. The shipped sample sections (TabbyAPI's `tabby-model`,
  vLLM's `vllm-model-x`, MLX-LM and the other placeholder local servers)
  carry `template_sample = true` in `config.toml`, and stay here, never under
  READY PROVIDERS, even when something else answers on their port without
  listing models. They are checked like any other local server, so one
  that is running and lists its models reads "Ready · reachable" under READY
  PROVIDERS instead. An untouched local server with no model chosen (vLLM,
  llama.cpp, koboldcpp, Oobabooga, llamafile) is checked too: when it is
  running, it lists the models it serves, and when it refuses, it is named
  here. Change a provider's settings or use it, and its refusal is a NEEDS
  SETUP row again. A sample counts as one only while it carries the marker
  and still holds the shipped address and model. Saving the provider in
  Settings or setup writes `template_sample = false`. Pointing it at your
  own address or model makes it yours as well, whether you edit
  `config.toml` by hand (`api_url`, or `api_base_url`, `api_base` or
  `base_url`, which a send uses first) or use Chat settings' **Save endpoint
  & use model**. From then on it is listed like any provider you set up,
  never here, whether its server answered, refused or (a keyed server, or
  MLX-LM) was never checked. MLX-LM is the exception to the address keys: a
  send to it goes to its `host` and `port` (127.0.0.1 and 8080 unless you
  set them) and never reads `api_url`, so point it at your server with
  `host` and `port`; an `api_url` edit alone leaves it a sample. A provider
  section your `config.toml` already had before this marker existed counts
  as a sample only while the address a send would use and the model are
  still the ones the old template shipped; once you changed either, it is
  yours. Nothing in your file is rewritten. MLX-LM is a server too, but no
  model listing can check it, so while it is still at its shipped settings,
  unused and listing no models, it is named here as
  "MLX-LM (Apple silicon) (not checked)" rather than under READY PROVIDERS:
  nothing knows whether it is running, and opening the list again does not
  check it either. Typing in Find filters these names as it filters every
  group: "tabby" keeps TabbyAPI only.

Each row shows the model, the provider's name, its context size, readiness
and last use. A size no catalog knows reads `?` (unknown), never a guess;
once a chat uses that model, the Context view of Chat settings names the size
it assumes. Readiness comes from your configuration plus any connection test of that provider's connection this
session, in the same words as the rest of the Console: "Ready · not tested",
"Ready · reachable 14:01" once a local server's model listing answered,
"Key verified 14:01" once a cloud key check accepted the key and listed
that row's model (a row it did not list reads "Ready · reachable"), or
"Not ready · no key" (or another reason, such as "refused :9099" after a refused test, or
"window too small" for one model whose reply reservation fills its window;
that row is judged on its own, and the provider's other models stay Ready).
This chat's own row uses this chat's Max tokens, the same value the header
judges; other rows use the value the model would start with. A "window too
small" row ends with "lower Max tokens below": Enter on it refuses ("Replies
fill … context window: lower Max tokens, then Enter.") and moves to the Max
tokens field, and once the value leaves room, Enter applies the model.
Opening the list also checks, in the background, each local server it lists
that needs no key and runs on this computer or a private-network address
(llama.cpp, Ollama, vLLM and the like): at most three at a time, each with
the same short timeout as **Test connection**, and a result under 10 seconds
old is reused. The list opens and takes keys at once; the words change as
the answers come in, and a stopped server's "refused" reaches this chat's
status at once, under the open list. Once a server's model listing has
answered (this check, or **Test connection** of the same connection), that
server's rows are the models it listed (in Chat settings, with the models a
listing there found), and saved or cached models it did not list are no
longer offered; this chat's own model stays listed even when the server did
not list it. The provider's saved default for new chats still leads those
rows when it is one of them, after this chat's model on its own provider,
unless RECENT lists it; a pair PREVIOUS or RECENT lists is not repeated
there.
On llama.cpp, which sends to an endpoint set only on this chat, a pick keeps
this chat's endpoint, so while a llama.cpp chat runs on a
server other than the configured one, llama.cpp's readiness words and its
rows are this chat's endpoint's, not the configured server's: a configured
server that is down does not put llama.cpp under NEEDS SETUP, and its
listing is not llama.cpp's rows. They are what this chat's endpoint listed
(in Chat settings, a listing there), else the saved and cached models. Any
other provider cannot send on an endpoint that is not saved, so a pick there
lands on the configured server, and its rows and words are that server's.
In Chat settings an Endpoint you typed is kept on any provider, and a
provider picked earlier in the draft brings back the endpoint it had:
their rows and words are that endpoint's. Where the rows read an endpoint
other than the saved one, the background check that **Alt+M** starts
covers both servers: that endpoint for the rows, and the configured one,
which new chats use and **Ctrl+N** checks. Pick mode, which has no
**Ctrl+N**, checks only that endpoint. A listing is read up to 100 models, and
one that reaches 100 may be cut short, so then the saved and cached models
stay after the listed ones, except the provider's saved default, which moves
ahead of them all; this chat's own model, unless RECENT lists it, still
comes first.
Until then (not checked yet, refused or timed out) the rows are the saved
and cached models. A server on a carrier-grade NAT address
(100.64.0.0/10, as some VPNs use) counts as public and is not checked. Cloud providers, a server on a public address or host name, and
any endpoint that would send a key are never contacted automatically.
Typing filters every provider's listed, saved and cached models in memory
and highlights the best match from a provider that is ready to send; a
NEEDS SETUP row or a not-ready provider's RECENT pair is highlighted only
when nothing ready matches. It never starts a model listing or a network
call. Typing exactly a provider's name or id (`OpenAI`, `llama_cpp`) lists
that provider's own rows first in their group and highlights the first of
them, ahead of an aggregator's ids that start with the name (OpenRouter's
"openai/..."). A ready provider that lists no models has no row to
highlight: READY PROVIDERS opens with its own "no models reported" line,
and nothing is highlighted. A model id that no list has
appears under **TYPED MODEL ID** for this chat's provider; type a
provider's name first ("Ollama qwen3:32b") to pair the id with that
provider. It is offered only for a provider that is ready (or needs only a
model), and never for a local server whose own listing names the models it
serves: pick one of those instead. While a provider's saved key is still
encrypted (a locked session), the row stays but cannot be picked and reads
"key not readable", and a line under it reads "Saved API key is still
encrypted · re-enter it in Settings ▸ Providers & Models". The typed row
comes last in the list (that line aside), and
any listed row that holds every word you typed, in its model id or its
provider's name, is highlighted ahead of it, so **Down** may be needed to
reach it. A provider whose list is still loading,
empty or unavailable says so in its own row. Legacy alias providers (such
as "llama.cpp (legacy alias)") only appear when a chat uses them; until
then typing one's id (`mistral`) is an ordinary search.

Up and Down move the highlight while you type, and from the values too.
Under the list, "Values for <model> · <provider>" names the highlighted pair,
and the row below it shows that pair's **Temperature**, **Max tokens** and
**Streaming** (On or Off), each one row tall. Temperature takes the
provider's own range, as in Chat settings (0 to 1 for Anthropic), and a
value outside it is refused with that range. These three are exactly what
the default actions save; Thinking and every other setting stay in Chat
settings. Next to each value is a word saying where it comes from:

| Word | The value comes from |
|---|---|
| `edited *` | an edit you made here, not yet applied |
| `this chat` | this chat's own setting, different from its defaults |
| `model default` | the model's saved defaults (`[api_settings.<provider>.model_defaults.<model>]`) |
| `Console Behavior` | the global fallbacks in **Settings ▸ Console Behavior** (`[chat_defaults]`) |
| `provider` | a setting for the whole provider: Console's saved provider defaults, a custom endpoint's own parameters, or the provider's `[api_settings]` table |
| `built-in` | nothing is set; tldw_chatbook's own default applies (a blank Max tokens means no cap) |

**Tab** from Find moves to Temperature with its value selected, so you can
type over it; Tab again does the same for Max tokens. So switching to a
Sonnet model with Temperature 0.9 and Max tokens 8192 is **Alt+M**, `son`,
**Tab**, `0.9`, **Tab**, `8192`, **Enter**. Once you edit a value or Tab
into the values, the highlight stays on that pair while the list finishes
filling in, except on a **TYPED MODEL ID** row: a listed model that matches
better and arrives later takes the highlight, and your edits move with it.
Typing in Find again picks the best match for the new text. If
you edit a pair, move to another and come back, your edits for the first
pair are still there.

The keys, printed under the values, work while you type in Find:

- **Enter** applies the highlighted pair and its values to this chat only
  ("Applies to: this chat only"), then closes and returns you to the
  composer; nothing is written to `config.toml`. Its label follows the
  highlighted row: "Enter set up in Settings" on a NEEDS SETUP row, "Enter
  explain" on a server that did not answer, "Enter show them" on a
  "… N more" row, and "Enter choose a model first" while no row is
  highlighted (Enter then applies nothing).
- **Ctrl+N** makes the highlighted pair the default for new chats, with its
  Temperature, Max tokens and Streaming, and never this chat's endpoint. New
  chats use the configured endpoint, so a pair that cannot send there is not
  made the default, whatever this chat's endpoint says, and one that can is,
  even while this chat's endpoint is down. While the rows read this chat's
  endpoint, a refusal names the configured one (so does Enter's, where it
  sets the default too): "Unavailable for new chats
  (http://127.0.0.1:9099): llama.cpp failed its last connection test
  (connection refused)." **Save as model default** (no key; Shift+Tab from
  Find reaches it) saves those three as the model's defaults.
  Both also apply the pair to this chat. A blank Max tokens removes the
  model's saved cap.
- **Ctrl+O** opens Chat settings on the highlighted pair with your
  unapplied edits, without applying or discarding them. If Chat settings
  cannot open (another dialog covered the Console first, for one), a notice
  says your Switch model changes weren't applied.
- **Esc** closes without changing anything. If you edited a value, it asks
  first: "Enter apply · d discard · Esc keep editing". **Ctrl+Q** with edited
  values asks **Discard changes and quit?** (**Keep editing** returns to the
  popover).

Context and compaction settings live in Chat settings only; Apply here
keeps the chat's compaction setting as it is.

Switch model keeps no history of its own. Its **RECENT** group is built
from chats you already have: every open Console chat, temporary chats
included, and your 50 most recently changed saved chats in the global
scope. A workspace chat's model appears there only while that chat is
open, and a model you just applied to a chat counts as used now. A saved chat whose stored settings are damaged, or were written by a
newer version of tldw_chatbook, is left out. The list opens straight away
and RECENT fills in a moment later. **PREVIOUS** is the model you last
switched away from in this chat with Switch model, remembered while the
chat stays open; before that, it is the most recent other model in RECENT.

Switching the provider in the full modal picks that provider's own model:
its `model`, `api_model` or `default_model` in `[api_settings.<provider>]`,
or, for a custom endpoint, the first model listed in that endpoint's entry.
Your default model (`[chat_defaults] model`) only comes along when you switch
to your default provider. A provider with no configured model gets no model,
and Console asks you to choose one. It never borrows another provider's
model. A new tab (**Ctrl+T**) opened while the Console holds a provider
with no model chosen follows the same rule. The same holds when a
**NEEDS SETUP** row opens Settings: the page
shows the row's model, or, for a row that names none, that provider's own
saved model or none. In Switch model a chat with no model has no
**● CURRENT** row, and
**Enter** with nothing to apply answers "Choose a model: type to search,
then Enter." In the first moment after the list opens, while it is still
empty or reads "checking providers…", a row may not be highlighted yet, so
with no row highlighted, **Enter**, or **Ctrl+O** on a chat with no model,
answers "Still checking providers: press Enter again when the list fills."
instead, and that line goes as soon as the providers are listed.

Focusing the **Provider** or **Model** field, by Tab or by a click, keeps
its current value on screen, selected, and opens the full list below it;
the first key you type replaces the value and filters the list, and
**Escape** puts the value back.
In the model list, the model the field holds says **● CURRENT** after its
name and stays listed even when more models match than the list shows;
**Down** from the field highlights it first. When your filter hides it,
**Down** highlights the first match.
The line under the model field counts the list — "1 model available. Type
to filter." or "12 models available. Type to filter." — and when more models
match than the 20 rows the list shows, it says so: "Showing 20 of 57
matching models. Type to narrow the list." A catalog warning takes that
line first: "Current model is not in the latest catalog. Choose another or
keep it.", "Catalog unavailable. Use a configured model or Custom ID." and
"Live catalog unavailable. Showing N configured models." are never replaced
by the count, however long the list. When catalog refresh is turned off (for
every provider, or for this one in its list of opted-out providers), the last
of these says why instead: "Catalog refresh is off. Showing N configured
models." A provider that reports no models reads "No models reported for
this provider. Use Custom ID if needed."

#### After Return to Console

**Return to Console** in Settings (see
[Settings — Coming back from a provider fix](settings.md#coming-back-from-a-provider-fix))
comes back to the chat a **NEEDS SETUP** row left and reopens Switch model
with that provider's name in **Find**, whether or not you saved. Opened from
the Get started card, the list comes back over the card while setup is
unfinished, and **Esc** returns to the card. **Stay in Settings**, or walking
back to the Console yourself, drops the return, so the list does not reopen. A
custom endpoint's row opens Settings too, where its own entry is edited, but
Settings offers no way back from there, so nothing reopens for it.

- **After a save.** A provider that lists models reads "Ready · not tested"
  on each, and **Enter** applies the highlighted pair to this chat. The save
  itself, even of only a key, made that provider and the model Settings
  showed the default for new chats, and Settings' line above **Return to
  Console** said so ("New chats use …"); the scope line's "this chat only"
  is about this pick. A chat
  that holds work keeps its own pair through the save, so this is the step
  that moves it; a chat with no messages and no edited settings already
  follows the saved pair, and the list marks it **● CURRENT**. While no
  default for new chats works (a provider saved with no model leaves one
  that cannot send), the scope line reads "also the default for new chats"
  and the pick becomes that default too, whatever the chat holds; as on the
  Get started card, a pair that cannot send is refused with the reason.
- **Without a save.** The row is still under NEEDS SETUP and is the one
  highlighted, even when PREVIOUS or RECENT lists the same pair, so **Enter**
  opens its fix again; **Esc** leaves the chat as it was with the composer in
  focus.
- **What is highlighted.** The row's model; for a row that named none, the
  model now saved for that provider, such as one just saved in the **Model**
  field, listed even when no catalog has it. Other matches for the provider's
  name, however many, never push it off the list. If the list has no row for
  that model (no model is saved for it, or the provider no longer lists it), that
  provider's first row is highlighted instead and is kept on the list the
  same way; nothing is highlighted when the list has no row of that
  provider's. Until you change **Find** or move the highlight yourself, the
  highlight never lands on another provider's match for the name, so
  **Enter** cannot apply one by accident; once you type, it is Find's best
  match again.
- **A provider that lists no models.** Its row named no model. When its
  cached catalog lists models once the key is saved, they are READY rows,
  the first of them is highlighted and **Enter** applies it. While that
  catalog and the check it starts are still answering, nothing is
  highlighted, so an early **Enter** neither applies a model nor opens
  Settings; it answers "Still checking providers: press Enter again when
  the list fills.", and that line goes when they have. Otherwise it has
  none to offer: READY PROVIDERS opens with that provider's own line,
  "<name> · no models reported · type its name and an id". When no
  model is saved for it either, the provider stays under NEEDS SETUP, reading
  "Not ready · no model", with its row highlighted; **Enter** there opens
  Settings again with the **Model** field under **Default model for new
  chats** in focus, where a model can be chosen and saved; back in the list,
  that model is highlighted and **Enter** applies it. Or stay in the
  list: its name is already in **Find**, so type the model id after it (as
  in "Ollama qwen3:32b"): the pair appears under **TYPED MODEL ID**, the last
  row of the list, and **Enter** on that row applies it.
- **A typed id another provider lists.** A listed row that holds every word
  in **Find**, in its model id or its provider's name, is highlighted ahead
  of the TYPED MODEL ID row, and it can be another provider's: an
  aggregator's "openai/gpt-y" holds both words of "OpenAI gpt-y". So read the
  highlighted row's provider before **Enter**, and press **Down** until the
  TYPED MODEL ID row is highlighted.

#### QwenCloud in Console

QwenCloud behaves like the other hosted providers: select it once, use the
normal streaming Console and native function tools, and discover models
through the shared cached catalog. Configure its durable **API mode** in
**F4 ▸ Providers & Models**; it is not a per-session Console override. A run
pins the selected mode and endpoint for every model turn, so changing Settings
mid-run cannot switch its continuation to another API.

- `responses` is the default. It re-sends the required history, does not send
  `previous_response_id` or a provider conversation ID, and does not rely on
  provider-managed session state. It requests `store=false` where the
  compatible endpoint honors it; Chatbook makes no claim about provider
  operational retention or caching.
- `chat_completions` disables preserved-thinking replay because Chatbook does
  not retain private reasoning content.
- Existing Chatbook function tools work through the same approval, execution,
  cancellation, budget, and continuation path in both modes. QwenCloud-hosted
  built-in tools are not exposed.
- The default model is `qwen3.8-max`. Model/mode availability still depends on
  your QwenCloud account; use model discovery or the provider's recovery error
  instead of assuming compatibility from the model name.
- Token usage can be shown even when pricing is unavailable. **Pricing
  unknown** means no verified rate is configured, not zero cost.

Optional live verification makes paid requests and is never part of the
default suite. With `DASHSCOPE_API_KEY` already exported, explicitly opt in:

```bash
TLDW_LIVE_QWENCLOUD=1 .venv/bin/python -m pytest -q \
  Tests/Chat/test_live_qwencloud_api.py
```

The test runs both API modes in isolated temporary config and data profiles,
checks identifying text plus a marker derived from one calculator result, and
does not print the key, prompt, or response. Override the defaults only when
your account requires it with `TLDW_LIVE_QWENCLOUD_MODEL` or
`TLDW_LIVE_QWENCLOUD_API_BASE_URL`.

#### Moonshot Kimi and Z.ai GLM in Console

**Moonshot** and **Z.ai** use their stable provider identities and the ordinary
streaming Console path. They support Chat Completions only—there is no Responses
mode or provider conversation ID. Fresh defaults are `kimi-k3` at
`https://api.moonshot.ai/v1` and `glm-5.2` at
`https://api.z.ai/api/paas/v4`; saved historical models remain usable.
Moonshot's China endpoint and intentional compatible custom endpoints are
configured in **F4 ▸ Providers & Models**.

- Existing Chatbook function tools use the same approval, cancellation,
  execution, budget, and durable recovery loop for both providers. Moonshot
  and Z.ai hosted search, retrieval, code, memory, and other built-in tools are
  not exposed.
- Kimi K3 uses always-on Preserved Thinking. Its retained assistant reasoning
  is private but is replayed when K3 requires it. Other Kimi models follow only
  their curated policy. GLM keeps reasoning for an active or restored function
  tool run with `clear_thinking=false`; ordinary GLM chat clears prior thinking.
- Kimi models return reasoning even on a plain reply. In a saved chat, Console
  saves that reasoning privately with the reply so the next turn can replay
  it. A Temporary chat keeps no copy, so its later turns are sent without the
  earlier reasoning; these models answer either way. If that optional copy
  cannot be saved, the reply is still shown and saved as an ordinary assistant
  message, Send stays available, and the run's trace records **Reasoning not
  preserved for replay** instead of holding the reply behind a
  response-recovery card. The exception is a reply whose reasoning names a
  different provider destination than the one the send was accepted for (for
  example, a different endpoint). That reply stays on screen but is saved as
  failed, without its reasoning, and the run is marked failed. Its row reads
  **Agent run failed: This reply's reasoning did not match the provider
  endpoint your message was sent to, so the reply was marked as failed and will
  not be sent with your next message. Send again to continue the chat.** There
  is nothing to retry or recover, so no response-recovery card appears. Send
  stays available, and your next message goes to the provider without the
  failed reply in its history.
- With trace capture on (the default), each turn you send in a saved Kimi chat
  is traced like any other send: its request replays the earlier replies'
  saved reasoning, and **Trace** lists that turn's call with its reply.
- Private continuation data is assistant/variant-owned, bounded, and omitted
  from the visible transcript, logs, summaries, ordinary exports, and usage
  details. It still counts against the context window and is evicted atomically
  with its visible owner.
- **Capture On** preserves the same eligible saved continuation and thinking
  history as **Capture Off**, including subsequent sends. Provider compatibility
  and the conversation's thinking-history policy still determine what is
  replayed; trace masking does not change the provider's selected history.
- Terminal usage reaches Console when the provider returns it. If a selected
  model has no verified rate, **pricing unknown** means cost was not estimated;
  it never means free.
- Model discovery reuses the chat endpoint and credential. Moonshot discovery
  is authenticated; Z.ai is best-effort, so a failed catalog refresh keeps the
  configured/cached models and does not block generation.

If a tool run is interrupted, opening the conversation does not execute
anything. Use **Resume** only after checking the pending calls and approving
them again; Console pins the original provider, model, Chat-Completions
protocol, and normalized base while resolving the current credential. Use
**Take over** to continue visibly without replaying the provider checkpoint, or
**Discard** to clear it. Executing calls remain ambiguous and are blocked;
completed and failed calls are not run again. Invalid endpoint/config errors
must be repaired and saved in Settings before retrying.

Optional live verification is paid and skipped by default. Export the relevant
API key before running either command. Each command starts
a fresh isolated profile, suppresses child output/logging, and proves one real
Calculator result changes the final answer. It requires both the exact opt-in
flag and a nonblank key:

```bash
TLDW_LIVE_MOONSHOT=1 .venv/bin/python -m pytest -q \
  Tests/Chat/test_live_moonshot_zai_api.py -k moonshot

TLDW_LIVE_ZAI=1 .venv/bin/python -m pytest -q \
  Tests/Chat/test_live_moonshot_zai_api.py -k zai
```

Use `TLDW_LIVE_MOONSHOT_MODEL` / `TLDW_LIVE_MOONSHOT_API_BASE_URL` or
`TLDW_LIVE_ZAI_MODEL` / `TLDW_LIVE_ZAI_API_BASE_URL` only when your account
requires an override. The default test suite makes no paid request.

#### Databricks (AI Gateway) in Console

**Databricks** uses its stable provider identity and the ordinary streaming
Console path. It is per-account: set `DATABRICKS_TOKEN` (or a Settings-saved
key) and `api_base_url` to your workspace host — the `/openai/v1` path is
appended automatically; there is no shipped default model. Readiness blocks
sends with actionable copy until both exist.

- Chatbook function tools use the standard approval, cancellation,
  execution, budget, and durable recovery loop for the gateway models that
  support them.
- Model discovery reuses the chat endpoint and credential (authenticated
  `GET {base}/models`); the provider list starts empty because gateway
  availability is workspace-dependent, and a failed refresh keeps configured
  or cached models without blocking generation.
- Terminal usage reaches Console when returned. Unpriced models show
  **pricing unknown**, which never means free.

Optional live verification is paid and skipped by default. It requires a
nonblank `DATABRICKS_TOKEN` and `DATABRICKS_HOST` (for example
`https://adb-1234567890123456.7.azuredatabricks.com`); override the model
with `DATABRICKS_TEST_MODEL` when your account requires it:

```bash
DATABRICKS_TOKEN=… DATABRICKS_HOST=… .venv/bin/python -m pytest -q \
  Tests/Chat/test_live_databricks_api.py
```

The default test suite makes no paid request.

#### Inference clouds in Console

**Together**, **Fireworks**, **Cerebras**, **SambaNova**, **NVIDIA NIM**,
**DeepInfra**, **Nebius Token Factory**, **Novita AI**, **MiniMax**, and the
gateways, hosts, and model makers listed in the Settings guide (Vercel AI
Gateway, ZenMux, Kilo, SiliconFlow, Baseten, GMI Cloud, Ollama Cloud, Upstage,
Arcee AI, Baidu Qianfan, Nous Research, Venice, and Meta, plus Azure
OpenAI, W&B Inference, Cloudflare Workers AI, OpenCode Zen, and Command Code)
run
on the ordinary streaming Console path — set the provider's API key (for
example `TOGETHER_API_KEY` or `NVIDIA_API_KEY`) in Settings and pick a model.
Chatbook function tools use the standard approval and execution loop for the
models that support them, and **Discover models** reuses the chat credential
(authenticated `GET {base}/models`) to fill the provider's empty model list.
Fireworks reasoning is kept private — it never appears in the transcript.
Most of these presets take no reasoning-effort setting, so the settings modal
hides that control for them. For NVIDIA NIM's Qwen3.5 models, **Reasoning
effort** **None** turns thinking off. Fireworks has no **Minimal** level and
sends it as **Low**. When a provider answers 404, the error says to check the model
name and that the key can use it: several providers answer an unknown model,
or a model the key cannot reach, with 404 rather than an auth error. Streamed NVIDIA
NIM replies carry no token counts (NVIDIA does not report streamed usage).
Setup details, env vars, and per-provider notes live in
[Settings — Inference clouds](settings.md#inference-clouds).
**Xiaomi MiMo**, **Tencent TokenHub** (Hy4), **ByteDance Seed (BytePlus)**, and
**StepFun** work the same way; see
[Settings — Model makers' own APIs](settings.md#model-makers-own-apis) for
their env vars and region notes. StepFun runs without function tools.

### Leaving Console during a run

Accepted runs, queues, and pending decisions continue when you navigate to another
screen or open a modal. A hidden decision raises a notice and waits for you; a finite
decision timeout counts only while its card is available to answer. **Stop**, session
close, and application quit retain their cancellation behavior. Details in
[Agent runs & tools](console/agent-runs-and-tools.md) and the
[guide index](index.md#console-runs-continue-during-navigation).

Microphone, playback, and unaccepted speculative voice are view-owned: covering,
suspending, or removing Console stops them, and returning does not restart
Hands-free. A winning voice save already claimed by the runtime continues.
Before archiving a chat or its workspace, stop Hands-free and let its retained
work finish. An archived chat must be restored before it can accept a new reply.
See [Hands-free voice conversation](console/attachments-images-voice.md#hands-free-voice-conversation)
and [ADR-336](../../backlog/decisions/336-console-turn-lifetime-and-navigation-boundary.md).

## Common tasks

1. **Set up a provider from the Get started card.** With a local server
   running, press **Enter** on "Use detected …", then **Enter** on one of
   its models in Switch model. Otherwise press the card's button: **Set up
   provider** opens Settings ▸ Providers & Models at the API key (paste it,
   **Esc**, **s**, then **Enter** on **Return to Console** to come back), and
   **Choose provider** or **Choose model** opens Switch model. The card's steps tick off and the
   composer unlocks.
2. **Switch model for just this session.** Press **Alt+M**, type part of
   the model's name, and press **Enter** — or open **Settings** and press **Save**
   (not "Save as default"). Other tabs and future launches are unaffected.
3. **Make today's provider the default.** Open **Settings**, configure
   provider and model, and press **Save as default** — the next launch
   starts there.
4. **Get a distraction-free transcript.** Click **<---------|Context** in
   the "Console context" rail header (the Inspector is already collapsed by default);
   click **Composer ▾** to hide the composer too, and press **Esc** to
   bring it back. Reopen the rails from the edge handles.
5. **Find any Console shortcut.** Press **F1** — the help panel lists the
   visible actions, agent/fleet notes, and every shortcut grouped by pane.

## Keyboard & commands

Screen-level keys only — global keys live in the [guide index](index.md).

| Key | Action |
|---|---|
| F1 | Open the Console help panel (actions, agent notes, full shortcut list) |
| F6 / Shift+F6 | Focus the next / previous pane (context rail → transcript → Inspector → composer); F6 lands on each rail's first content control, never its collapse button. Focus on the session tab strip counts as the transcript, so F6 and Shift+F6 there move on from the transcript instead of starting over at the context rail or the composer |
| Tab / Shift+Tab | Move through rail controls and any overflowing section in normal order; sections that fit do not add an extra stop |
| Arrow keys / Page Up / Page Down / Home / End | Scroll within a focused overflowing section |
| n / p (Inspector focused) | Move to the next / previous named Inspector section, without wrapping or taking over editable input |
| Ctrl+K | Open the "Switch Session" conversation finder |
| Ctrl+T | New Console tab |
| Ctrl+G | Stop this tab's run (only while one is running; shown in the footer then) |
| Alt+1 … Alt+9 | Jump to Console tab 1–9 |
| Alt+M | Switch model (provider·model pairs; Enter applies to this chat, Tab edits Temperature and Max tokens, Ctrl+N default for new chats, Ctrl+O Chat settings); `/model <query>` opens it with Find filled in |
| Ctrl+O | Chat settings: every setting for this chat |
| Alt+C | Open or close the Context (left) rail |
| Alt+I | Open or close the Inspector (right) rail |
| Alt+W | "Change Workspace" switcher |
| Alt+V | Paste an image from the clipboard |
| Ctrl+Shift+P | Conversation Inspector (the Current Context / Next Send viewer — what the model will see) |
| Ctrl+Shift+F | Toggle focus mode — the chrome-free Console surface (see above) |
| Ctrl+Shift+H | Optional Hands-free binding when delivered by the terminal; use the visible **Hands-free** switch on macOS. |
| Esc | Return focus to the composer (expanding it first if collapsed) |

While Console is the active screen, the command palette (**Ctrl+P**) also
gains "Console: …" entries for these same actions. Slash commands
(`/prompt`, `/system`, `/skills`, `/prefill`, `/reasoning-prefill`, `/generate-image`, `/steer`,
`/redirect`, `/stop`, `/emergency-stop`, `/rewind`, `/compact`) are covered on the child pages, chiefly [Context & RAG](console/context-and-rag.md) and [Branching & rewind](console/branching-and-rewind.md).

**A slash command stays with its chat.** Commands run in the background, so
the Console keeps answering while one works — looking up a saved prompt,
running `/doctor`'s checks, checking a `/stream-video` URL. A command belongs
to the chat you sent it from. If you switch chats before it finishes, a
command that would change a chat (`/system <name>`, `/prompt <name>`) does
nothing and says so in a warning; send it again from the chat you meant. A
command that only reports (`/doctor`, `/skills`,
`/fewer-permission-prompts`, a failed `/stream-video`) posts its answer in
the chat you sent it from. Anything you type while a command runs stays in
the composer.

**A command that ran leaves an empty composer**, the same as a sent message.
`/doctor` and `/skills` take their own text out as soon as they start;
`/help`, `/research`, `/rules`, `/stream-video`, `/workflow` and `/rewind`
once they answer or open; `/system`, `/goal` and `/workflow new` once you
apply or start what they open, and Cancel there keeps it. A refused or
unknown command keeps its text so you can correct it. A command takes only
what you had typed when you sent it: anything you type after pressing Enter
stays.

**Learning a response rule.** After a completed answer, `/omfg <what was wrong>` drafts and tests a structured check for this Chat, then attempts to repair the answer while retaining completed work. `/rules` opens its manager; Workspace and current-profile promotion are explicit. Rules that need the judge model are checked after agent runs too, when the run has at least 30 seconds of its agent run budget's time limit left, at least 73,728 tokens left (unless its token budget is 0, unlimited), and no other run limit has run out. The judge's own tokens are not counted against the run budget. When less is left, those rules are not run and the status reads **Couldn't verify: too little agent run budget left**, or, when a literal rule failed, **Rule violation · some checks not run: too little agent run budget left**. See [Response rules](../../backlog/docs/console-response-rules.md) for testing, limits and local recovery behavior.

**Native reasoning input.** Context → **Reasoning prefill** and `/reasoning-prefill`
open the same editor for Next send and Pinned values. See [native reasoning
prefill](console/chat-basics.md#native-reasoning-prefill) for lifetimes, recovery,
privacy, and compatibility.

**Giving a queued prompt to an agent.** While one of your prompts is being answered, or
prompts are already queued, open the composer's **Menu** and pick **Agent for next prompt: Main…**
(also **Ctrl+P → Console: Choose agent for next prompt…**). Choose **Main agent** or
one of your turned-on agents with the arrow keys and **Enter**, or by clicking; **Esc**
keeps the current choice. Agents are added and turned on in Settings, under Agents.
- The strip above the composer then says who the draft is for. When nothing else is
  queued it has **Change** and **Use Main** buttons; otherwise open the **Menu** again to
  change it. The choice belongs to that chat's draft: it is still there after you
  switch chats, or if the prompt is refused, and goes back to Main once the prompt is
  queued. With nothing running and nothing queued the strip says the agent "takes
  prompts only during a reply" and **Send** is off until you choose **Use Main** or a
  reply starts; the prompt is not sent to Main instead. A reply from Regenerate or
  Continue, or one about an agent's result, takes no queued prompts, and the strip says
  so.
- The strip and **Manage** show the agent's name as it was when you chose it.
- The agent gets only the text of your prompt, not the conversation. It works in the
  background, so the next queued prompt starts without waiting for it to finish.
- When the agent starts, your request is added to the chat under "Delegated to" and the
  agent's name. Main does not see it; Main gets the agent's result. You can copy the
  request, but not edit, resend or continue it. **View agent** on it shows what the
  agent did, in the Context rail's **Agent** section.
- That message stays on this device: it is not synced. In a Chatbook export it keeps its
  label, without the link to the agent's run.
- To change who gets a waiting prompt, open **Manage**, select it, and press **a** or
  **Agent**. Automatic prompts always go to Main.
- While the queue waits, the strip gives the reason: "Waiting for a free agent" or
  "Waiting for main-agent capacity". Agent results reach Main after the queued prompts:
  "Results ready; queued prompts have priority". In a narrow window only **Manage**
  shows that last one.
- "Start refused" names what stopped the agent when that is known, such as "that agent is turned off or
  deleted" or "background agents are off in config.toml [agents]" (they need
  `max_live_subagents` above 1 and `subagents_outlive_turn` on). The prompt stays first
  in the queue: fix the cause and press **Try again**, or give it to another agent or
  Main in **Manage**. Attachments and staged sources stop a prompt for Main too, so
  remove those first.
- "Agent request not saved" means the agent started but its request could not be added to
  the chat. **Resume** tries again; it works only while the chat shows the message you
  asked at. **Manage** → **Clear** gives up on it instead and also removes every waiting
  prompt; the agent keeps running. Its result is then not sent to Main: the Inspector's
  **Agents** section says "Delegated request could not be restored", and **View all runs**
  there has the result. If another window changed the chat in the meantime, only
  **Clear** settles it.
- If the chat was changed in another Chatbook window, no agent is started from the older
  copy. Close the chat and open it again first.
- A prompt whose send to Main is waiting for your decision, or being retried, cannot be
  given to an agent, and no agent starts in that chat until that send is finished or
  cancelled.
- "Agent start not confirmed" means it is not known whether the agent started.
  **Resume** checks again; it does not start a second one. Both messages and their
  buttons stay when nothing else is queued.
- While Main is asking you a question, a prompt for an agent is still queued for that
  agent. Give the draft to Main to answer by typing.
- Running, waiting and failed agents are listed in the Inspector's **Agents** section,
  whether or not anything is queued.
- In a Temporary Chat such an agent and its result are kept in memory only. The chat
  cannot be saved until the agent finishes, and a message with others below it cannot be
  edited until then. Saving it, also with **Save & Send**, keeps the request but drops a
  result that Main has not read yet. Editing a message above the request removes the
  request and drops such a result too. **View agent** is not offered there, nor on a
  copied request (a fork, a saved Temporary Chat or an imported Chatbook).

**Steering a running turn.** `/steer <guidance>` delivers text into the
*currently running* agent turn — it is read before the next model call, after
the in-flight tool batch finishes, so it never interrupts a tool mid-write.
A plain message typed while a run is active still queues for the next turn
(that default is unchanged); `/steer` is the explicit per-message opt-in.
Steering is refused with a visible notice — never silently dropped — when no
run is active, the run has already finished, the text is empty, or it exceeds
the 4,000-character steering cap.

**Redirecting a running turn.** When the current response is already going
wrong, `/redirect <correction>` — or the **Redirect** button that appears next
to **Stop** while a run is active where the composer row has room for it (it
sends whatever is typed in the composer; **Ctrl+P → Console: Redirect this
tab's run** does the same at any width)
— cuts off the in-flight model response and re-runs the turn: completed tool
results from the turn are kept, the partial text you watched stream stays as
context, and your correction lands as a plain user message. Contrast with
`/steer`, which lets the current response finish and only influences the next
model call. A redirect that arrives while a *tool* is executing degrades to
steering (delivered before the next model call) rather than interrupting the
tool. A redirect sent before the model has started answering waits for its
first token; if the first-token window runs out first, the turn fails with
"no first token after N s, so the redirect could not correct this turn", and
you send the correction again as a new message. Plain **Stop** is unchanged: it ends
the run, no re-run. Refusal rules match steering (visible notice; same
4,000-character cap).

**Emergency stop.** `/emergency-stop` is the global brake: it holds **all**
new agent runs and new scheduled dispatches from starting, across the whole
app. A run that is already going keeps running, but none of its tool calls
executes while the stop is active — the shell tool, built-in, local and MCP
tools, and sub-agent spawns alike. Each call is refused with a result that
names the stop and the reason you typed, for example "tool call blocked: the
emergency stop is active (runaway agent)", so the model can wind down and
you can see why on the call's row. If the model asks for tools again on its
next turn, the run ends there ("Agent stopped: the emergency stop held its
tool calls 2 turns in a row …") instead of spending more model calls that
can run nothing. No approval card is raised during the stop, and a card you
approve after the stop lands is refused instead of run. A call that was
already executing when the stop landed finishes and keeps its own result.
Hooks don't run during the stop either: your run hooks (`[[hooks.hook]]`,
see [Run hooks](console/agent-runs-and-tools.md#run-hooks--your-own-commands-at-session-lifecycle-points))
and command and MCP hook handlers alike. Each is skipped because of the
emergency stop and the log says so (the event, never the command). A
PreToolUse guard that can't run still blocks its tool, and a send that was
already on its way when the stop landed is refused with the stop's message
before its UserPromptSubmit hooks run.
`/research` is refused while the stop is active, and a research run that is
already going stops at its next step ("Stopped by the emergency stop"),
keeping what it had saved. Automatic turns wait too: prompts queued behind a
running turn stay queued (the queue shows **Emergency stop**) and drain by
themselves once you clear the stop, and a follow-up turn for finished
sub-agent results waits and is delivered after Clear. A goal starts no new
iteration (none is charged) and pauses as `iteration_emergency_stop`; a
workflow finishes the task it is running, then pauses before its next step,
and planning, approving or repairing one is refused with the stop's message.
`/rewind` summaries, Summarize to note and `/compact` are refused too. A reply
that finishes during the stop is still checked against literal response rules,
but rules that need the judge model are not run: its status reads
**Couldn't verify: the emergency stop was on**.
A paused goal stays paused after Clear (its view says "Paused by the emergency stop. After the stop is cleared, choose Resume to continue."); resume it, or a paused workflow, as you would any paused one. A stop cleared from another Chatbook window, or by deleting its file, is noticed within a few seconds, and held queues and follow-ups continue.
[Run lifecycle webhooks](console/agent-runs-and-tools.md#run-lifecycle-webhooks-are-bounded-and-best-effort)
still fire during the stop: they carry no content and start no work. The stop is durable (it survives a restart) and
fail-safe: if its state can't be read, the app treats it as stopped rather
than proceeding. When even the stop's location can't be reached (for example
while a backup or restore holds the data folder), each tool call says "the
emergency stop's state couldn't be read, so tools are held", and a send or a
hook it holds says the same, as does a raw shell command (`! `); it doesn't
offer `/emergency-stop clear`, which can't reach that folder either. Send
again once Chatbook is ready. While it is active the Console shows it until it is
cleared, not just in the five-second toast: the header badge reads
**Held · emergency stop** (just **Held** in a narrow window) instead of
Ready, the status strip starts with **Emergency stop: runs and schedules
held · Clear** (the **Access** button moves to the right end meanwhile), the
Send button reads **Held** and is disabled at every
window width (where there is room beside it, the reason "Send held —
emergency stop is on" shows too; its tooltip says to clear it in the status
strip or with `/emergency-stop clear`), and an empty chat says the stop is
active.
Pressing **Held** does nothing; Enter is refused with a notice that names
`/emergency-stop clear`, and your draft stays. This holds raw shell commands
(`! ` drafts) too: they do not run, and the button reads **Held**. (Just
after the Console opens, before it has read the stop, a raw draft can still
read **Run**; Enter is refused all the same.) Once the stop is cleared the
button reads **Send** again. A stop still
active from an earlier session is announced once when the Console opens.
Choose **Clear** on the status strip, or run `/emergency-stop clear`, to
resume at once (sends, schedules, tool calls, hooks and research); no
restart is needed. If the stop can't be saved (for
example, the data folder is read-only), the Console says so and keeps
showing the stop's real state. A stop cleared from another copy of the app
is noticed the next time you send, and that send goes through. To end just
this tab's in-flight run, use **Stop**, **Ctrl+G**, or `/stop` instead.

## Phone supervision in served mode

Open the authenticated `/m` page on the same server as the browser terminal.
Chats shows live and saved conversations; choosing a chat on the phone does not
select a desktop tab. Send submits that chat's text through the native Console.
Steer, Redirect and Stop name the current main run; a worker's guidance and Stop
name that exact worker. Supported tool approvals and questions can be answered
on the phone. Reviews labelled **Open terminal** remain pending there.

After **New chat** or **Open saved chat**, the phone waits for that original
command's receipt and current live chat before selecting it. Choosing another
chat while it completes keeps your newer choice. Controls pause while the
selected target cannot be confirmed; reconnect does not repeat the action.

Closing the browser terminal leaves the served Console running. Reopening it
reattaches to the retained app; only one terminal attachment is current at a time.
Run either the native terminal app or the served app for an executing profile:
the physical execution lease prevents a second owner from taking over live work.

A missing response does not mean the command failed. The phone queries the
original command receipt after reconnect instead of sending it again. Preparing
is not acceptance, queued guidance is not confirmed consumption, and Stop
requested is not proof that the worker has physically exited.

Drafts live only in the page's memory. They are scoped to the selected chat or
worker, but a page reload or close can lose them. There is no offline queue or
browser localStorage persistence. Keep an unsent draft elsewhere before closing
the page if it matters.

Served-browser qualification and remaining release checks are listed
in the [qualification packet](../superpowers/qa/2026-10-25-shared-console-mobile-supervision/README.md).
Physical phone/VPN reconnection has not yet been verified.

## Related settings & docs

- **Settings ▸ Console Behavior** — parallel-run limit, paste collapse, and
  other Console preferences. **Settings ▸ Privacy & Security** owns the saved
  raw CLI unlock plus independent per-launch Arm/Disarm controls for raw CLI
  and Terminal.
- `config.toml`: `[chat_defaults]` (default provider/model/sampling, and
  `streaming`, on by default for every provider — see
  [Turning streaming off](console/chat-basics.md#sending-streaming-and-stopping)),
  `[api_settings.*]` (per-provider keys and endpoints — the modern
  form; an explicit key here now outranks that provider's environment
  variable; for Console, `[chat_defaults] streaming` outranks its
  `streaming`), `[API]` (legacy `<provider>_api_key` values — still honored,
  lowest precedence of the three, normalized once at load into the same
  credential both this screen's readiness check and Library's RAG Answer
  gate use), `[console]` and `[console.background_effects]` (paste
  collapse, ambience, and the false-by-default shared
  `raw_cli_permitted` unlock; Terminal's arm and sessions are never saved),
  `[chat.images]` (attachments), `[general]` `default_tab` (start
  here) and `focus_mode` (start the Console chrome-free every
  launch — the config-file twin of `--focus`).
- Child pages: [Chat basics](console/chat-basics.md) · [Sessions, tabs & workspaces](console/sessions-tabs-workspaces.md) · [Branching & rewind](console/branching-and-rewind.md) · [Attachments, images & voice](console/attachments-images-voice.md) · [Agent runs & tools](console/agent-runs-and-tools.md) · [Context & RAG](console/context-and-rag.md) · [Text selection & feedback](console/text-selection-and-feedback.md)
- Deep dives: [Speech services](../Features/Speech-Services-Guide.md) (Mic dictation backends) · [Chat dictionaries](../Features/ChatDictionaries-Documented.md).

## Quirks & troubleshooting

- **Status chips look truncated.** They ellipsize to fit the row — hover a
  chip for its full text. The cost chip at the end of the row shortens
  instead: when the chips before it leave too little room, it switches to
  its short words ("Ctx 0% · Now $0.00 · Next —") and then drops whole
  figures from its end, down to "…" when not even one fits, so no figure
  is cut. Hover it for all of them; when the chip has focus it shows them
  all and the row scrolls to it and keeps it in view as the window or the
  chips before it change (unless you scroll the row away from it), and
  back to its start when focus leaves.
- **The status strip says "Config file can't be read: showing the last loaded
  settings".** Your `config.toml` has a syntax error, so the Console keeps
  using the settings it last loaded. It refuses every Send until you fix the
  file, because Send first checks the file's
  [run hooks](console/agent-runs-and-tools.md#run-hooks--your-own-commands-at-session-lifecycle-points).
  When repeated failed reads of the file
  keep the Console from refreshing your provider and model choice, it keeps
  trying for about three seconds, then stops trying and shows this notice
  once. Fix the file (a copy of the unreadable version is kept beside it).
  Once it loads again, the Console's next refresh clears the notice and picks
  up your settings. On
  an idle Console that refresh may wait for your next action there, such as
  switching chats or sending a message.
- **The status strip shows no "Context" figure.** While the model's context
  window is unknown the cost chip leaves the context share out (hover it for
  why). It only matters if a send is refused, and then the refusal names the
  fix — see [When a message doesn't fit the model](console/chat-basics.md#when-a-message-doesnt-fit-the-model).
- **A small local model gets a plain request.** The assistant's tool list
  is sized against the context window the send itself uses. When a
  self-hosted server's window is only a guess (no catalog entry, and the
  server didn't report one), it is planned as 4,096 tokens; when the tools
  don't fit, the request carries just your system prompt (with it off,
  "You are a helpful assistant."), any workspace note, and the conversation,
  with no tool instructions. A
  llama.cpp server started with `-c 4096` therefore still answers a first
  "hi". A model with a known, large window keeps its tools, and so does a
  cloud model the catalog doesn't list yet (its provider's window is used).
- **The first reply from a large local model takes minutes.** Loading a
  model and reading the prompt can take a while on CPU. A self-hosted
  provider gets 300 seconds for the *first* token
  (`[chat_defaults] first_token_timeout_seconds`, or
  `TLDW_FIRST_TOKEN_TIMEOUT_SECONDS`); gaps between later tokens keep the
  90-second stall window (`stream_stall_timeout_seconds`). After 15 seconds
  with no answer the reply line reads "Waiting for a reply · 42s · model may
  be loading" (a cloud model's line has no loading hint). The
  composer's **Stop** (Ctrl+G) ends the wait. When the window runs out,
  Console waits up to 10 seconds more for an answer the provider may
  already be sending. A reply that starts in those 10 seconds is shown as
  usual, even one whose first streamed piece is blank; blank pieces alone
  never stretch those 10 seconds. So is a refusal, such as a rate limit that its handler retried
  before giving up: an error status the provider itself sent (a 429, 401
  or 404, say) is then shown as it would have been inside the window, and
  is retried the same way (except a 500, 502, 503 or 504, which Console
  can't tell apart from a network failure: in those 10 seconds it counts
  as no answer, even a provider's own "overloaded" 503). Stop, or a
  `/redirect` sent while the provider is silent, ends those 10 seconds at
  once (after a redirect the failure
  says the redirect could not correct this turn). If nothing else arrives (or a
  network error such as the request's own read timeout running out), the
  failure says the model may still be loading and names that setting, or
  suggests a smaller model, and the model reads "Not ready · no reply"
  until a reply arrives. A cloud model's first token gets the 90-second
  window unless you set `first_token_timeout_seconds`; if it runs out, the
  failure says the provider hasn't started answering and suggests Retry or
  that same setting. Console stops waiting at once, but a local server may
  keep reading the abandoned prompt for up to 30 seconds more, until its
  connection times out.
- **Quitting while a reply waits can hold the terminal.** If you quit while
  the provider is sending nothing (a model that is still loading, say), Quit
  stops the reply and saves it as stopped. With llama.cpp, Chatbook then
  exits within a few seconds. With any other provider, the abandoned request
  keeps the process alive until its connection times out or 120 seconds pass
  (`[general] shutdown_grace_seconds`), whichever comes first. At 120 seconds
  Chatbook prints "Shutdown did not finish within the grace period" and exits
  with status 1. The reply is saved either way.
- **Closing the terminal quits Chatbook.** On macOS and Linux, closing its
  window, losing the SSH connection or killing its tmux session ends Chatbook
  as **Ctrl+Q** does: it stops its work and the model servers it started, and
  closes its databases. But it can't ask its questions first: edits you haven't
  saved are lost. The clean-up goes on without a window, for up to the same 120
  seconds. If you start Chatbook again in that time, it can say "Profile
  already open". To keep Chatbook running, detach from tmux instead.
- **There's no Tools chip before the first send.** Tools are counted lazily,
  so the chip stays hidden until your first send in the session; it then
  reads e.g. "Tools: 10 ready".
- **A run vanished when you switched screens.** Leaving Console cancels
  runs and denies pending approvals — see [Leaving Console during a
  run](#leaving-console-during-a-run). Nothing is ever auto-approved.
- **Console didn't appear on first launch.** A brand-new install opens on
  Home beneath the setup wizard. Skipping or exiting setup lands on Console
  with its Get started card. After a skip, later launches open Console;
  after an exit that saved your place, the next launch opens Home and asks
  "Continue setup?".
- **Alt+M does nothing.** Alt chords arrive in one of three forms, and
  only the slowest one breaks the chord: kitty-keyboard-protocol terminals
  (kitty, Ghostty, WezTerm — negotiated automatically at startup) deliver
  Alt+M as a single key event, and a legacy `Esc` + `M` pair is merged
  back into Alt+M by the input parser whenever the two bytes arrive within
  a tenth of a second — including inside tmux, which forwards the pair
  together (verified on tmux 3.6a, default and extended-keys configs). The
  chord only fails when the `Esc` and the letter are delivered more than
  ~100 ms apart, which happens on slow SSH links or behind a multiplexer
  escape delay longer than that (in tmux, `set -s escape-time 10` keeps
  the pair together). Switch model is always reachable via `/model` or
  **Ctrl+P** → "Console: Switch model…".

## Optional keyword and semantic search for a workspace folder

Open **Local Files** from the command palette to search a folder yourself. Choose one local Workspace folder and enter a filename or words from the file. Choose a result to inspect the matching lines. **Reveal in file manager** selects the original on supported desktops; on Windows a path that contains a comma opens its folder instead, and the status line says so. **Ask** uses matching excerpts from that folder and cites the relative path and line range. The available answer destinations are configured loopback llama.cpp, loopback Ollama with an installed local model, and HTTPS Moonshot. Moonshot asks for confirmation before sending the question and excerpts.

**Keyword** searches names and contents without embeddings. **Semantic** uses the selected folder's compatible embedding index and requires Chatbook's optional `embeddings_rag` dependencies. **Hybrid** combines both and indicates when only keyword results are available. Search and Ask both use the selected mode. Use **Folder settings** to configure or refresh the semantic index for that folder.

Open **Settings > Workspaces**, select the named workspace, and find its local folder row. Keyword indexing starts **Off**. By default, all eligible UTF-8 text is included, including extensionless files and manifests. To narrow processing, enter folders relative to that binding and text suffixes, separated with semicolons. Blank folders means all folders; blank suffixes means all eligible text. `.` explicitly includes the binding root. **Enable** saves those choices. **Refresh** explicitly scans the folder. SSH folders do not support keyword indexing.

The row shows discovered and indexed counts, approximate cache storage, and **Last scan activity**. During a build, discovered counts are progress rather than a known total. **Ready** means the scan completed under the current choices. **Partial** means some paths or limits prevented full coverage. **Pause** stops a build safely; **Resume** continues a paused/interrupted job explicitly. After restart, indexing stays interrupted until you Resume or Refresh. **Apply choices** updates processing choices; use Refresh to establish coverage for widened choices.

The agent's `fs_search_index` tool can search an enabled, admitted binding. Like the other local `fs_*` tools, plain chat offers it only with **Full agent tools** on (see [Agent runs and tools](console/agent-runs-and-tools.md#what-plain-chat-offers--the-light-tool-surface)). Results include relative file paths and line locations, with at most10 hits and16 KiB of tool output. Files are reread and validated before results appear, so deleted, changed or newly excluded content is not disclosed from an old cache. Refresh after edits to restore current coverage. Read permissions and approvals still apply.

Semantic search is a further choice on that same folder row. Enter an embedding model ID and choose a semantic destination. The row shows the resolved provider, model and local path or endpoint before approval. An external destination stays **Paused** until you approve its disclosure; cancelling approval sends no project text. **Build semantic index** starts an explicit build after approval. The semantic status and coverage are separate from keyword status. If the destination or model configuration changes, semantic work pauses until you review and approve the new destination. A failed rebuild can leave a compatible earlier semantic index available, with the refresh failure shown separately. **Disable semantic index** revokes semantic use while keyword search continues; **Clear** revokes both and removes proven owned cache content. If semantic cleanup is pending, retry it from the same folder row and wait for the pending status to clear.

The local embedding backend is optional. If its package or model snapshot is missing, semantic setup reports that requirement without disabling keyword search. Local models must already be cached; choosing one does not download it automatically. Semantic search never changes Library Search/RAG source choices, scopes or the chat provider.

An older cache may show **upgrade required**. Refresh explicitly to upgrade and scan; if storage is insufficient, free space or use Clear. Opening Settings does not upgrade the cache.

**Disable** revokes index use; **Clear** revokes it and removes proven owned cached content. If cleanup reports a problem, check folder access/storage and retry rather than assuming removal succeeded. A busy message can mean active reads or maintenance; retry after that work settles. Changing binding access or detaching it immediately invalidates old index authority.

In Console **Workspace Files**, keyword status follows the selected folder. **Index settings** closes the inspector safely and opens the existing Workspaces Settings category; select the desired workspace row there. This does not switch the active Console workspace.

Only UTF-8 files up to1 MiB are eligible. Dependency/generated/VCS directories, sensitive paths, binding exclusions, binaries, archives and filesystem aliases are skipped. Limits are250,000 eligible entries and1 GiB total owned cache per binding; reaching a limit produces Partial coverage. No embeddings or network provider is required. This feature leaves saved Library search choices and sources unchanged.


### Removed-folder keyword caches

Removing a folder binding or archiving its workspace immediately stops keyword
search and publication for that binding. Chatbook attempts to remove its cached
source content after active work retires. If cleanup is busy or fails, open
**Settings → Workspaces → Retry removed-folder cache cleanup**. This action also
works after restart and does not need the original folder to be reattached. It
reports completed, pending and unverified cleanup; an unverified old cache is not
silently treated as deleted. Empty control and ownership metadata may remain.
**Disable** deliberately retains cached content; use **Clear** while the binding
exists to remove it.

Previously committed compatible files remain searchable during Refresh or a
partly committed initial build. Results say partial until the build is complete;
stale file content is still withheld. Included-folder choices compare without
case distinctions, consistently during scan and search. **Check status** preserves
unsaved processing choices; **Enable** or **Apply choices** saves them.
## Prompt mix-ins

Open the composer **Menu → Prompts**, then **Mix-ins**. Add saved Library mix-ins, toggle their checkboxes, and use Move up/down within each Before/After group. Tab moves focus; Space toggles a checkbox and Enter activates a button. Preview next send shows the exact literal instructions around the current draft. A mix-in cannot send an empty draft or grant tools, file access, rendering, or image-generation permission. SVG/HTML instructions remain text unless an existing authorized renderer/tool is explicitly used.

While a Library edit is saving, the status reads "Saving Library changes…", and Save and Preview next send do nothing until it finishes. While the edit is unsaved, the other Mix-ins controls (Search, Previous/Next, Add, the on/off switches, Move up/down, Remove, **Inspect / Edit**, **Retry saving choices** and **Browse Prompts / Recipes**), like Back, Close and Escape, open the "Unsaved changes would be lost" check. Its **Discard changes** shows "Saving Library changes…" and waits, so the save is never cut short: once the save succeeds, the window closes or goes back. If the save fails, nothing closes; your edit stays with the "Library changes were not saved" message, and the Discard is dropped. **Keep editing** or opening the check again cancels a waiting Discard, and typing again cancels any waiting leave. Once nothing is left unsaved (Save pressed on an unchanged mix-in, or the edit undone), the list controls only show that status until the save finishes, and Back, Close, Escape and **Browse Prompts / Recipes** wait for it without asking (an undone edit then asks, because it now differs from what was saved). Ctrl+Q waits as well: the first press says the save is still running. Library edits affect future sends. Queued/running sends keep their captured bodies; **Retry with original mix-ins** repeats the original attempt even after edits or toggling off. **Regenerate**, edit-and-resend and explicit Continue use current choices. If an original snapshot is unavailable, exact Retry is refused; regenerate explicitly with current choices. Turning off prevents explicit future injection; previous assistant replies remain normal context.

If a selected mix-in's saved prompt is gone, or its Library cannot be read, when you press Send, nothing is sent and the notice reads "Mix-ins unavailable; draft kept." Your draft stays in the composer: restore the mix-in or turn it off, then send. If the choices or their source changed while the Send prepared, the notice says so instead.

Reopening a saved chat restores its selected references, flags and order. New/copy/fork chats start with none selected, although inherited original receipts remain inspectable. Exact operational bodies are stored with the conversation even with diagnostic exchange capture off and follow conversation backup/deletion lifetimes. See [Library mix-ins](library/prompts.md#literal-mix-ins) for creation and portability.
