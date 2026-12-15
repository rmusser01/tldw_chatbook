# First-Run Setup

Choose **Quick setup** for your first chat. Have your provider's API key ready, or start your local model server before you reach **Provider**. Select a model on **Model** and use **Start chatting** on **Summary**. If Chatbook opens directly in Console, you can start there. [Your first session](getting-started.md#have-your-first-conversation)

For notes, you can leave setup on **Welcome** with **Skip setup**, then open **Library** with **Ctrl+3**. If you're already on **Summary**, choose **Write your first note**. [Keep a note without a model](getting-started.md#keep-a-note-without-a-model)

For details, see [the two tracks](#the-two-tracks), [local servers](#local-servers), [API keys and checks](#api-keys-and-checks), or [running setup again](#running-it-again).

## If you skip a step or a save fails
On your first launch, chatbook offers a guided setup. It is entirely optional —
every step can be skipped (Next moves on without configuring it; on the
Provider step, Next with an empty key field, **Enter** in that field, and the
**Skip — connect later** button beside it all skip the step once), Escape
asks before closing, and anything you configure (or
don't) can be changed later in Settings. A skipped provider stays picked:
go Back, paste a key, and Next saves it for that provider. Provider and Model
then show as skipped in the progress tracker, and the Model step asks you to
pick a provider first.

If a step can't save what you entered, the reason appears just above the
navigation buttons — fix it and press Next again, or go Back. The same line
reports an unexpected error on a step: the step stays on screen, the keyboard
keeps working, and **Esc** (exit setup) and, after the first step, **← Back**
stay available, from the keys (**Ctrl+B**, **Ctrl+N**, **Enter**, **Esc**)
as well as the buttons. That includes a run you resumed from "Continue
setup?", and a step that fails while it opens: setup lands on that step with
the error line. If picking a provider fails this way, the provider you had
picked before stays selected, together with any key you typed for it; a key
is never carried over to a different provider. The highlight stays on the row
you tried, so the line names the provider that is still selected ("Couldn't
switch to Anthropic — OpenAI is still selected"), and it goes away once you
pick a provider that works. If you had not picked one yet, none is selected,
and Next goes on without a provider, as if you had skipped the step. A
failure after the new provider is already selected leaves it selected, and
the line then names no other provider.

While a Next is saving, **← Back**, **Next →** and **Skip setup** / **Exit
setup** are disabled and drawn dimmed. A Next that is still working after
about half a second also shows a line just above them that names the work:
"Preparing the Full setup…" after Welcome, "Saving the OpenAI connection…"
after Provider, "Saving the provider and model…" after Model, "Saving voice
settings…" after Voice (that save can take up to 30 seconds), "Finishing
setup…" after a Summary button, and "Saving *step* settings…" elsewhere. After
two seconds the line also counts the seconds ("Saving voice settings… 4 s").
It goes away as soon as the next step opens, setup closes, or the step
explains why it can't move on. A quick Next shows no line at all. When a step does refuse to move on (a missing API key, say), the keyboard
stays where it was, on **Next →** if you pressed it, so once you have fixed
the problem, Enter there (or Ctrl+N anywhere) tries again.
The search for local servers that the Provider step starts runs in the
background, so the screen keeps responding while it looks.

The model list that the Provider step fetches is kept for that provider, key
and address, so going Back to Provider and forward again reuses it. Only a
list that arrived is kept. After a check that failed (the server wasn't
running yet, say), setup asks the server again in the background the next
time it needs the list: when you go Back to Provider, when you press **Next →**
there, when you come Back to the Model step from a later step, and when you
press **Retry** on the Model step. A model list that arrives after a failed
**Test connection** replaces that test's result. A different key or address
always counts as a new check. A **Test connection** result is the app's, not
only setup's: Console, Home, Settings and Chat settings show it for the same
provider, address and key (a key you typed counts once setup saves it), so a
refused test reads Not ready in Console too.

A model you pick from the server's list becomes the default that setup saves,
but it is not added to the provider's saved model list, and the line under
**Pick a default model** says so after "Models for *Provider*.". To add one
later, use Settings ▸ Providers & Models ▸ Advanced ▸ Saved model list: after
**Discover models**, a model chosen in **Default model** joins the list when
**s** saves, and **Add to model list** adds the models you check. When the
server listed nothing and the step offers the provider's saved model list
instead, the line names only the provider.

Select a model from the list or enter its name, even when setup recommends a
single model; the line above the list reads "Pick a model for new chats. With
none chosen, Next saves the connection only." **Next →** (or Enter) with no
model chosen asks first, in a "No model chosen" dialog that names the default
chat provider and model the skip leaves in place. After a failed check it also
says what the check found, for example "OpenAI rejected this key when models
were listed; Skip saves it anyway." (with the provider's own reason when it
gave one), since Skip saves the connection without asking "Continue anyway?"
as well. **Choose a model** (focused)
returns to the list, or to the model ID field when nothing is listed. **Skip —
keep the key, no default model** saves the connection, its key and server
address, in that provider's settings and moves on. The dialog says where that
key comes from: "Skip saves the *Provider* connection you entered" for a key
typed on the Provider step, "… with the key already saved" when you run setup
again and keep the saved key, and "… that reads its key from
ANTHROPIC_API_KEY" (the variable's name, never the key) for a key in an
environment variable. The button reads **Skip — keep the address, no default
model** for a provider set up without a key (the dialog then says "Skip saves
the *Provider* address without a key"), and **Skip — keep the sign-in, no
default model** for Anthropic signed in with a Claude subscription (the
sign-in is already saved, so nothing is written). The
default chat provider and model stay as they were, so skipping Model never
discards a key, and quitting afterwards resumes past Provider. The progress
tracker then marks Model with !, and the **Summary** reads "✓ Provider —
*Provider* (connection saved)" and "✗ Default model — not chosen — pick a
model from *Provider* to start chatting"; its **Review provider setup** then
opens the Model step. A key setup could not check is never ticked there
either (see [How setup checks your key](#how-setup-checks-your-key)): "–
Provider — NVIDIA NIM (connection saved; key not checked)". The row is read
from the saved config, not from what the wizard remembers: if the key is
removed after the skip (in another window, say), the Provider row is the one
config gives, such as "✗ Provider — no credentials or saved endpoint", and
**Review provider setup** opens Provider. When the default chat provider and model can already
chat, the Summary keeps them and offers **Start chatting**: "✓ Default model —
*model* (already the default; you skipped choosing one)" when that default's
provider is the one you just set up (OpenAI, on a fresh install), or, for
example, "✓ Default model — OpenAI · gpt-5.6-terra (unchanged; Anthropic saved
with no model)" when you set up another provider beside a working
default; if that provider's key has since been removed, it reads
"(unchanged)" alone. A Claude subscription sign-in counts as saved as soon
as Anthropic is set to use it, so a resumed Summary names it the same way.
After a failed connection check
the Provider row names the saved connection and what failed (for example "✗
Provider — llama.cpp — saved, but the server couldn't be reached when models
were checked"), and **Review provider setup** opens Provider. A Summary you
resume after quitting reads the same way, but its **Review provider setup**
opens Provider rather than Model: the connection held in the wizard is not
kept when setup is interrupted, so Provider shows the saved key and its
**Next →** brings you to Model. A model you pick after going Back,
even from the Summary, is the one saved.

When the Model step has no models to list, the list box shows one line of
plain text instead:

- "(loading models…)" while it asks the server.
- "Pick a provider first — or type a model name below" when no provider is chosen.
- "(no models found — enter one below)" when the server lists none.
- "Model listing unavailable; enter the model ID used by this endpoint." when the server has no model list, when it answers the model list with a 403 (that key may not list models, which says nothing about chatting, so the key is not marked as rejected), or when Anthropic uses your Claude subscription: its model list needs an API key, and the subscription is not one. The Provider step names the same cause, after its own model check and after **Test connection** alike: "Model listing unavailable; you can enter the model ID on the next step." After a 403 to a check that sent no key, both lines add where a key would go, since a server may answer a missing key that way: "If this server needs a key, add one under Authentication." on the Provider step, and "If this server needs a key, go Back to add one." on the Model step. A 403 to a check that sent a key (typed, saved or from an environment variable) adds neither, and neither does a Claude subscription.
- "Authentication failed — this API key was rejected. Go Back to fix it, or enter a model ID below." when the key is rejected.
- "*Provider* needs an API key and none was set. Go Back to add one, or enter a model ID below." when the server refused a check that carried no key (a llama.cpp server started with `--api-key`, say).

  These two show no **Retry**, because retrying cannot fix a key. For a
  provider that doesn't need a key (a local server, say), the Provider step
  names the same cause, after its own model check and after **Test
  connection** alike (the line starts with ✗): "*Provider* rejected this
  API key. Update it, or continue anyway." or "*Provider* needs an API key and
  none was set. Add one under Authentication, or continue anyway." (For a
  provider that needs a key, a rejected key keeps you on the Provider step
  instead; see *API keys and checks* below.) In both
  cases the section is
  titled "Authentication", not "Authentication (optional)", because a server
  that refuses a key, or asks for one, wants one. The title stays while that
  provider and address are selected, until a check of that address that sends
  no key gets through (the server was restarted without `--api-key`).

  Under a key you typed for such a provider, the line says what the last
  **Test connection** or model check of that key found: "Key staged — the server rejected it; update
  it above." after a 401, and "Key staged — the server did not refuse it." when
  the server answered. Before any check of that key, or when the check could
  not reach the server or got no usable model list (as after a 403 to **Test
  connection** or to the model check: that key may not list models, which
  says nothing about chatting), it reads "Key staged — it will be checked
  when you continue." (For a provider that needs a key, the line reads "Key
  staged. Press Check key to try it." and **Check key**'s answer is the
  step's status line.)
- "Couldn't reach the server (*reason*). Check it's running, then Retry — or enter a model ID below." when the check failed for another reason, such as a timeout. Ollama and llama.cpp name the server and its address instead: "Ollama isn't running at *address*. Start it (ollama serve), then Retry — or enter a model ID below." and "The llama.cpp server isn't reachable at *address*. Start it, then Retry — or enter a model ID below." These three show **Retry**.
- "*address* answered HTTP *code* — *what it means*. Retry, or enter a model ID below." when the server answered with an error (a 503 while llama.cpp still loads its model, say); "*address* answered, but its certificate isn't trusted — add your CA in Settings ▸ Network." for a certificate your computer doesn't trust; and "*address* speaks plain HTTP — go Back and use http:// instead of https://." for an `https://` address on a plain-HTTP server. These show **Retry** too, and none of them says the server couldn't be reached: it answered.

The line is a message, not an option: it has no radio marker, and the arrow
keys, Space and Enter cannot select it. Tab skips it (while models load it
holds the list's place), so focus goes to the **Or enter a model name** field
below, which always works.

The Provider step lists the same providers as Settings ▸ Providers & Models,
with a filter (matching names and IDs the way Settings' provider search does)
and a count line above the list. **Ready on this machine** comes first: each
local server setup found (see *Local servers* below) and each provider whose
key is already exported or saved ("Anthropic · key in ANTHROPIC_API_KEY").
Then Popular, Cloud, Local and Other; every row says whether it runs on
**This computer** or needs a **Cloud · API key**. Legacy aliases and the
"#2" custom slot sit behind **Show legacy entries (N)** at the end unless your
config already uses one; the filter still finds them, and Settings lists them
all. A filter that matches only a server setup found says so ("1 local
server matches “studio”"). Every row can be picked with the arrow keys and set up here, hosted
presets included (Together, Fireworks, NVIDIA NIM, BytePlus, DeepInfra and
the rest; see [Settings ▸ Inference clouds](settings.md#inference-clouds)).
Azure OpenAI and Databricks ask for their resource or workspace URL above
the key, and Cloudflare Workers AI for its base URL, which ends in `/ai/v1`
(a URL that stops at `/accounts/<account-id>` gets `/ai/v1` added; the Chat
URL line under the field shows the result); each shows an example. Setup saves each
preset's key, model and documented base URL in its own
`[api_settings.<provider>]` table. **Custom Hosted** is not listed: it is the
internal engine route for custom endpoints, which you set up as **Custom
OpenAI-compatible**. Entering an account URL keeps the selected environment
or saved key; an unfinished URL does not clear the credential.

## Local servers

Setup looks for model servers on this computer as soon as the Provider step
opens: llama.cpp (127.0.0.1:8080 and :9099), Ollama (:11434), LM Studio
(:1234), Jan (:1337), an OpenAI-compatible KoboldCpp (:5001), and any local
address already in your config. Both `127.0.0.1` and `localhost` are checked,
and one server shows as one row. A server it finds is the first row of the
list, already highlighted — "llama.cpp on this computer · 127.0.0.1:9099 ·
3 models" — so **Enter** uses it, and so does **Next** when you haven't picked
another row. LM Studio, Jan and KoboldCpp are set up
through the **Custom OpenAI-compatible** row. Picking another provider never
forgets the server, and picking that engine's own row later fills in the
port that was found. The **KoboldCpp** row itself uses the native address
ending in `/api/v1/generate`, as prefilled. For a server origin or `/v1`
OpenAI-compatible address, choose **Custom OpenAI-compatible** instead; the
KoboldCpp row explains this and refuses to save an incompatible route.
The **MLX-LM** row's address is saved as a host and port
(`http://<host>:<port>/v1`): it refuses an `https://` address, a path other
than `/v1` and user information, saying why under the field.
Committing setup for **Custom OpenAI API 2** saves the address its Endpoint
field shows into `[api_settings.custom_2] api_url`, so after that the older
`[API] custom_openai2_api_ip` is no longer read.

When nothing answers, the step says which addresses it checked, offers
**Check again**, and has a collapsed **Don't have a local server yet?** with
a pointer to this section, the set-it-up-now path (pick your engine, press
Next, and type the model you'll run), and **Use llama3.2 with Ollama — I'll
start it later**, which picks Ollama and starts the Model step with
`llama3.2` typed in (`ollama pull llama3.2` fetches it); the status line
says it is set and that Ollama needs starting before your first chat. While
the step is open it quietly looks again every 15 seconds, so a server you
start meanwhile appears on its own beside any already listed (a server that
was found stays listed). If the engine you picked
doesn't answer, the line under it names the address: "Nothing is answering
at http://localhost:11434 — start Ollama, then Check again."

A server that answers over https with a certificate your computer doesn't
trust (a self-signed server, or a company network that inspects secure
connections) is reported as exactly that — "The server answered, but its
certificate isn't trusted" — with a pointer to **Settings ▸ Network**, where
you can add your company's CA bundle. Setup never offers to turn
verification off. An `https://` address on a server that only speaks plain
HTTP is pointed at `http://` instead. Either way the server answered, so
neither the Model step nor the reminder you see after going Back says it
couldn't be reached.

## API keys and checks

Paste a key into the key field; a pasted key is cleaned of invisible
characters, wrapping quotes, a `Bearer ` or `NAME=` prefix and line breaks,
and the line under the field says what it removed and echoes only the length
and last four characters (cleared when you leave the field or press Next). A
typed key is cleaned the same way when you press Next. **Show** reveals
the key, and **Ctrl+U** clears the field. A key whose prefix belongs to
another provider (`sk-ant-`, `sk-or-`, `gsk_`, `AIza`, `sk-proj-`) offers to
switch to that provider; if you had already typed a key for that provider,
the line under the field says the moved key replaced it. With the key
already exported, the step offers
"Use OPENAI_API_KEY from your environment (found; not stored)" or **Store a
different key for this app**, which shows the key field; the line under it
says the variable must be set in the shell that starts chatbook. Console uses a
saved key instead of an exported one, and the step says so. If you move to
another provider after typing a key, a line under the list says that key
won't be saved unless you choose its provider (a key setup already saved,
when you come Back from a later step, gets no such line). When setup saves your
provider, every other provider whose key is exported, and that your config
doesn't already decide, is saved with the variable's name
(`api_key_env_var`). The key itself is never written to `config.toml`, and
nothing else changes: Console uses an `api_key` you add to that provider's
table later instead of the variable.

**Check key** beside the key lists the provider's models with that key — the
same non-billable check Settings makes — and reads "✓ Key works — OpenAI
returned 137 models.", or "✗ OpenAI rejected this key.". A provider the
wizard has no model listing for (Azure OpenAI, Cloudflare Workers AI, MiniMax
and a few other hosted presets) is sent nothing, and the line says only that
its key isn't checked here (it is checked when you send your first message).
A provider whose model-list route answers that it isn't there (HTTP 404 or
405) can't be checked without a paid request, and the line says so. A
provider that answered without a usable list says what it answered instead:
that it won't list models for this key (HTTP 403, which never keeps you on
the step: the key may still chat, though the tracker shows Provider with
**!** rather than ✓), an error with its status code, or an
empty list. OpenRouter, Hugging Face, NVIDIA NIM and Novita list models
without a valid key, so that list can't confirm one; OpenRouter and Hugging
Face are checked at their own key endpoint instead (see [How setup checks
your key](#how-setup-checks-your-key)). A rejected key (a 401)
keeps you on the Provider step, with the reason under the key field; for an
exported key the fix is **Store a different key for this app** (or another
provider), and **Skip — connect later** stays available — it skips even
when the field holds a key that can't be sent. Any other failed
check marks Provider with **!** in the tracker as soon as it is known,
including one the Model step finds. The status line under the step uses ✓,
✗ and ! with matching colours, nothing is reported as an error before you
act, "test again" appears only while **Test connection** can run, and
**Test connection** (on local and custom rows) reports "✓ Connected
— llama.cpp returned 3 models. Pick one on the next step." or names the HTTP
status it got; a local server started with an API key that answers a keyless
test says it needs one. A refusal that names the endpoint field goes away as
soon as you edit that field.

If startup reports that a configuration folder allows shared write access,
set `TLDW_CONFIG_PATH` to a `config.toml` in a private folder under your user
profile, then exit and launch Chatbook again.

## Keyboard

- **Enter** continues to the next step (from a choice list or a text field;
  in the API-key field it first checks a key you typed — the same check as
  **Check key** — and with the field empty it skips the provider step).
  **Ctrl+N** / **Ctrl+B** also move next/back, and **Escape** asks before
  leaving setup.
- **Arrow keys select** as they move through a choice list — what you land on
  is what you get; no extra keypress needed. Picking a provider that needs a
  key with **Enter**, **Space** or a click moves you into its key field.
- **Typing on the provider list filters it**: letters go to the "Filter
  providers — name or ID" field above the list while the list keeps the
  keyboard, **Backspace** edits the filter, and **Space** still picks.
- **Tab** moves from a step's content to **Next** first; the footer runs
  progress · Back · Next · Skip/Exit, left to right.

## Terminal size

Setup fits the terminal it runs in:

- **Shorter than 30 rows** (the stock 80×24 macOS Terminal, for example), the
  frame shrinks so each step keeps about 20 of 24 rows. There is no outer
  border. The title and the step tracker share one row at the top: the
  tracker shows a mark per step (✓ done, ! needs attention, – skipped or
  nothing to do, the number for steps still ahead) and names only the step
  you are on, as in `✓ ! 3 Model 4 5 6`. The Back, Next and Exit buttons
  take one row, and the focused one is drawn bold and underlined. On the
  Summary the five exits take two rows and the read-back starts right under
  the title and the note, so most of the read-back lines stay in view
  whether or not the optional extras are installed.
- **From 30 up to 40 rows** (100×30, for example) the frame keeps its full
  title, tracker and buttons, but the Summary is compact as in the short
  layout: its exits take two rows with no blank rows between them, and the
  read-back starts right under the title and the note, so at 100×30 it
  still shows at least eight rows of read-back. At 40 rows and taller the
  exits keep their spacing.
- **At every size**, the bottom row shows the step's keys (Welcome's
  "Esc skip setup", the other steps' "Esc exit setup", the Summary's own
  hints). Below 100 columns or 30 rows a "Small terminal" note shares that
  row; the note is cut short with "…" first, so at 80 columns and wider the
  keys are always shown whole.
- **50 rows or taller**, the setup panel fits itself to the step on screen,
  up to 50 rows, so Next is right under each step's content as it opens (at
  most two empty rows above it) and moves as you go from a short step to a
  long one. The panel stays put while you are on a step, apart from the
  found-server line below: its top stays where a full 50-row panel would sit
  in the middle of the screen (Provider's starts higher, at the top row on
  terminals up to about 120 rows, so that its tallest section fits below the
  list, and never below the other steps'), and a step grows only downward
  from it. Lines that come and go under a step, such as a refused Next's
  explanation or "Saving the OpenAI connection…", don't move it. While
  Provider is on screen its content never gets shorter: after a tall
  section, such as a local server's, a shorter one leaves blank rows below
  it rather than pulling anything up, and its scroll bar can stay. Rows that
  a line under the step takes, such as a refused Next's explanation, stay
  taken from the step until you leave Provider or resize the terminal, even
  after the line goes away. On a terminal too short for a tall section, a
  shorter provider picked after it can leave the step scrolled, with its
  heading and filter above the fold over blank rows, until you leave
  Provider; Shift+Tab back to the filter scrolls it into view, and the mouse
  wheel scrolls up to the rest. Picking a provider
  does not move the list under the pointer, with three exceptions, each
  tracked for a fix: below 55 rows (57 at 100 columns), a pick can scroll
  the step up a few rows to show the provider's key field
  (TASK-34100.12.5); picking a
  local server that setup found running adds a "✓ Using the … server found
  at …" line above the list, and below about 125 rows the list moves down by
  that line's rows, and back when another provider is picked, where taller
  terminals move the panel up instead (TASK-34100.12.6); and servers found
  while Provider is on screen (setup looks again every 15 seconds, and on
  Check again or Find local servers) join a group at the top of the list, so
  the rows below it move down (TASK-34100.12.7). What sits below new content
  still moves down as the content grows: Next does, for example, when
  Model's list of models arrives. A step longer than the panel scrolls
  inside it. The model list shows up to 18 rows. The provider list keeps the
  size it has at smaller sizes (up to two-fifths of the terminal's height)
  for as long as Provider is on screen, and on Provider the panel grows past
  50 rows by what that list needs. From about 105 rows the whole Provider
  step fits without scrolling whatever is open, including a local server's
  section with both of its panels expanded and the results of Find local
  servers. At about 70 rows it fits for every cloud provider: the list, then
  the Authentication box, or Azure's fields; a local server's section (its
  address, "Check again" and a status line such as "Nothing is answering")
  runs one row past the bottom there, or two or three rows at 100 columns.
  On a shorter terminal the end of a provider's section can sit below the
  fold: at 200x60 the last two or three rows of most cloud providers'
  Authentication box do (OpenAI's, Anthropic's and a few others fit whole),
  with the key field itself always in view.

Moving the keyboard to a control scrolls the step only as far as needed to
show it, together with the question just above it (the Search step's "When
you chat:") and the help and status lines directly under it (the key
field's "Needs an OpenAI API key …" line, for example). Whenever the control
fits under the step's heading, a heading in view stays in view, and moving
back up scrolls back to it; the help lines then show as far as they fit
below.
So a step opens with its heading whenever its focused control fits under
it, with or without the optional extras (without the search extras the
Search step's keyword-mode explanation can run a line below the fold at
100×30); Welcome opens with its heading and the track choice both visible at
80×24. In the provider list, what has to show
is the highlighted provider, so Provider opens with its heading in view at
80×24 and 100×30 as well, and arrowing down the list scrolls the step along
with it. When arrowing picks a provider, the step also scrolls that
provider's own section into view (the Authentication box, a local server's
address and "Check again", or Azure's fields), as far as it can while the
list you are browsing stays in view. When the terminal is resized, or an
error line above the buttons appears or clears, the step scrolls the field
you are typing in back into view.

The Summary lists anything that needs attention first, at every size: the ✗
lines, then the ! lines, then the rest in their usual order.

## Welcome

Welcome says what chatbook is ("With a model running on this computer, your
messages are answered on it" — the promise is about where the model runs, not
that nothing ever leaves your machine) and how long Quick takes: "Quick takes
about 2 minutes if you have an API key or a local AI server running. You can
change any of this later by running setup again."

Below the navigation buttons, one quiet row holds **Reduce motion** and
"Moving from another computer? **Restore a backup**". They sit after the
buttons on purpose: Tab goes from the track list to **Next** first. Reduce
motion takes effect at once for the animations already running (Buddy and
character expressions) and is saved when you press Next, only if you changed
it; once saved, the splash plays still from the next launch. Skip or exit setup
before pressing Next and the change is undone, so nothing you did not save stays
in effect.

A profile's first launch plays no splash screen, so Welcome appears as soon as
the app has loaded; warnings from optional dependencies go to the log file, not
the terminal before the app opens.

## The two tracks

- **Quick setup (recommended)** — connect one provider, pick a default model,
  optionally try a voice and protect your keys, done. Everything else stays at
  its default; the Summary lists what that means (light tools only — date and
  time, calculator and ask-you-a-question — Library searched only when you
  ask, and the default theme). Each is called a default only while it still
  is one: a setting changed on an earlier run, such as Library search on every
  message, is stated on its own with where to change it. The
  step count never changes mid-run — the key-protection step is always shown,
  and simply says so when there is nothing to protect (the progress tracker
  then marks it – instead of ✓).
- **Full setup** — adds search, dictation, tools and appearance (ten steps).
  Every added step starts on "leave as is": pressing Next without changing
  anything writes nothing. The one exception is Appearance on a terminal that
  asks for plain output (`NO_COLOR` set, or the Linux console) on a first run:
  it proposes plain ASCII status marks, and Next saves that proposal. On a
  re-run your saved glyph choice stands.

## How setup checks your key

On the Provider step, **Check key** (or Enter in the key field) checks the
key now; it is also checked when you press **Next →**. For most cloud
providers the check is the provider's own model list, which only answers a
valid key. Some providers need more than that:

- **Google Gemini**: Google's own model list is the key check, so setup
  lists Gemini's chat models and reads "✓ Key works — Google Gemini
  returned 15 models." A wrong key reads "✗ Google Gemini rejected this
  key: API key not valid. Please pass a valid API key." The Model step
  lists the shipped default (`gemini-flash-lite-latest`) first and the
  rest in Google's order, except that ids Google still lists but which
  did not serve a new key when last checked come last: the retired
  `gemini-2.5-*` ids, which answer 404, and `gemini-flash-latest` and
  `gemini-3.8-flash`, which answered 503 "This model is currently
  experiencing high demand" on 2026-11-12. They are still listed, since
  your key may be served.
- **Anthropic**: its authenticated model list. "✓ Key works — Anthropic
  returned 13 models." A wrong key reads "✗ Anthropic rejected this key.";
  when a provider gives its own reason for refusing a key, setup adds it
  after a colon.
- **OpenRouter** and **Hugging Face**: their model lists answer any key, so
  setup asks each provider's key endpoint. "✓ Key works — OpenRouter
  returned 466 models.", or "✗ OpenRouter rejected this key: User not
  found." The Model step quotes the same reason, and so does its **Continue
  anyway?** question.
- **NVIDIA NIM** and **Novita AI**: the model list answers without a valid
  key and there is no key endpoint, so the key is not checked until your
  first message. Setup says the list "can't confirm this one here" and never
  shows ✓; the summary reads "– Provider — nvidia (key not checked)", or
  "– Provider — NVIDIA NIM (connection saved; key not checked)" after a
  skipped Model step.

The summary's Provider row shows ✓ for OpenRouter and Hugging Face only when
their key check passed in this run of setup. If it didn't run (for example,
you continued without one), the row reads "(key not checked)" too.

The Model step also says what else the model is used for. While
`[analysis_defaults]` still has its shipped values, it reads "Document
analysis and summaries (Library import, Reader) use this model too."
If you set your own analysis model, it names that model instead.

## What each step does

| Step | What it configures | Where to change it later |
|---|---|---|
| Provider | API key or local server endpoint | Settings ▸ Providers & Models |
| Model | Default chat model | Settings ▸ Providers & Models |
| Search (full track) | When you chat: search your Library only when you ask (default) or automatically (by keyword without the optional search extras). Shows the embedding model RAG uses, read-only | Settings ▸ Domain Defaults ▸ RAG |
| Speech (full track) | Dictation engine: none for now, one already installed, Parakeet on this computer, or OpenAI Whisper in the cloud | `[transcription]` in config.toml — no Settings category owns it yet; Parakeet models in Lab ▸ Models |
| Tools (full track) | Tools beyond chat's light set: **Full agent tools** and the eight file, note and document tool switches (all off by default) | Settings ▸ Tools & MCP (Ctrl+9) ▸ Servers ▸ built-in row ▸ **Tool gates**, or `[tools]` in config.toml |
| Appearance (full track) | Theme, startup animation (Off / Short / Full), Reduce motion, plain ASCII status marks | Settings ▸ Theme (themes), Settings ▸ Splash Screen (splash card and startup animation), Settings ▸ Appearance (motion, glyphs) |
| Voice | Spoken replies — "No voice for now" (the default), PocketTTS (its own local server), OpenAI (your OpenAI key), a Custom endpoint, or OmniVoice (local, installs its model here); sample + "Test and Hear" (endpoint, model, voice and format under Advanced) | Settings ▸ Speech & TTS |
| Protect keys | Config encryption (password at startup) | Settings ▸ Privacy & Security ▸ **Encryption**: Encrypt keys, Change password, Turn off encryption (each asks for the master password) |

Plain Console chat starts with a **light tool set**: date and time,
calculator, and ask-you-a-question (the last one follows its own
`[tools] ask_user_enabled` switch). It offers no sub-agents, skills, web
search, Watchlists, workspace, character or other autonomous or costly
tools until you turn them on. The Tools step says so up front — "Chat starts
with date and time, calculator and ask you a question; a model with a small
or not-yet-known context window gets no tools. The switches below show your
saved choices and control additional tools; tools that read or change your
files ask before they run." — and is the place in setup to turn more on:

- **Full agent tools** (`[tools] full_agent_tools_enabled`, off by default)
  gives chat the whole agent surface: sub-agents, skills, web search and
  fetch, Watchlists, workspace tools, character cards, Canvas, chat forks
  and chatbook's own MCP tools. The local workspace, web and Watchlists
  master and the character switch still decide those groups within it; that
  master switch is not offered in setup.
- Each **built-in** row (Read file, List directory, Write file, Create note,
  Update note, Find files, Search in files, Expand document) turns on just
  that tool, and plain chat offers it on the next send without the full
  agent surface. Each row's line says where it reaches and how often it asks
  — file tools reach only your local Workspace folders (never a Workspace's
  SSH folders; Write file only the read-write ones) and the chat's scratch
  area, and every tool "Asks before running unless you approve a longer
  scope", which on the approval card is **Until Chatbook exits** — and one
  hint under the file rows says where to add a local folder (Settings ▸
  Workspaces). The ones that write are
  marked with ⚠, and each name ends with when a change takes effect
  ("(next chat)"), the same label the Tool gates pane shows.

The Summary's **Tools** row then names exactly what chat is offered. With
nothing switched on it reads "on: date and time, calculator and ask you a
question, plus tools from MCP servers you add and Library tools in chats you
allow. Sub-agents, skills, web, Watchlists, workspace tools and characters
stay off until you turn on Full agent tools under Settings ▸ Tools & MCP ▸
Servers ▸ built-in row ▸ Tool gates. A model with a small or not-yet-known
context window gets no tools." With tools switched on it lists them (with Deep
web research on, the off list says "web search and fetch" rather than "web"),
and with Full agent tools on it names the agent groups. The same switches live
there after setup (**Ctrl+9** opens Settings ▸ Tools & MCP); a switch flipped
there shows the same way if you re-run setup in the same session. Tools from
an MCP server you add yourself, and Library tools in a conversation that
allows assistant Library access, are offered in plain chat too; a plugin's own
MCP tools come with its skills and stay off with them. A message that names a
skill (`$skill`) gets the full agent surface
for that turn, since you asked for the skill. The app's internal
`chat_with_llm` tool, which the in-process server cannot run, is never
offered. A small local model whose context window cannot hold the light set
(a server whose window the app has not read yet is planned as 4,096 tokens)
gets a plain request with no tools and a one-line system prompt. With
**Create note** off, the app's own MCP server's `create_note` is left out of
the agent's tools too, even with Full agent tools on, and likewise its
character create and update tools while character tools are off. One note
tool stays outside these switches: when you let the assistant use your
Library in a conversation, it gets `library_save_note`, which asks before it
saves.

The Search step has one control, "When you chat": **Search my Library only when
I ask** (the default) or **Search my Library automatically**, the same setting
as Settings ▸ Domain Defaults ▸ RAG ▸ New Console conversations. New Console
conversations follow it. It also shows, read-only, the embedding model RAG
uses ("all-MiniLM-L6-v2 · on this computer"), with Settings' privacy sentence
when the model is a cloud one; change the model in Settings. If that model
isn't on this computer yet, the first automatic search downloads it: that first
message may wait for it, or on a slow connection stop at "Library search timed
out" until you choose **Retry**.

Without the optional search extras both choices can still be picked. The
line under them says what **Search my Library automatically** does then:
keyword mode. Console's automatic search finds Library passages that contain
every word of your message (small words like "the" are skipped, but
contractions like "what's" are not), not ones that only mean the same thing,
so a few key words find more than a whole sentence does.
A turn searched by keyword because the extras are missing is marked "keyword
search"; a BM25 Only profile always searches by keyword and its turns carry no
mark. Nothing is downloaded for it, and the model line reads **Embedding model
(with the search extras)**: the model the extras would use. Resuming setup
restores an "automatically" from your saved progress either way. Below that,
the step names the extras package, `tldw_chatbook[embeddings_rag]`, with a
**Copy package name** button: it adds search by meaning; install it with
whatever tool you installed chatbook with, then restart chatbook. The
Summary's Search row ticks a saved "automatic" and says "keyword search: the
optional search extras aren't installed"; for "only when you ask" it says
"automatic search would use keyword search", because only automatic search
falls back: on a profile that uses vectors, the Console's on-request Library
search still needs the extras.

The Speech step opens with the dictation engine: **No dictation for now**
(chosen on a first run, writes nothing), **Already available — <engine>** when
an engine such as Parakeet MLX or faster-whisper is installed (nothing to
download now; it fetches its speech model the first time you dictate),
**On this computer — Parakeet (633 MiB download)**, and, when an OpenAI key is
set up, **Cloud — OpenAI Whisper (audio is sent to OpenAI)**. Cloud Whisper is
used when you transcribe audio and video files and reuses your OpenAI provider
key — the key Console itself would use, so it is not offered when the OpenAI
provider is set to use no key, or names a variable that isn't set. It is not
offered either when the OpenAI provider points at a server other than OpenAI's
(an API base URL such as a company gateway): that key belongs to that server,
so it is never sent to OpenAI. Live dictation in the Console stays on this
computer. If audio files already go to a
Whisper server of your own, **No dictation for now** is chosen and says it
keeps that server; choosing Cloud instead points it at OpenAI and clears that
server's own key so it is never sent to OpenAI. If audio files are set to go to
OpenAI Whisper but no OpenAI key is available, **No dictation for now** says
so and points to Settings ▸ Providers & Models, and the Summary's Speech row is
marked for attention instead of ticked. Under Parakeet the
step reads choice first, then action: a "Recommended:" card with the download
size, a Language list, **Review and install…**, and an **Advanced** section
with precision, "Use model from disk…" and the transcribe.cpp GGUF option.
Nothing is written to `[transcription]` unless you chose something in this run.
On a re-run, even after a restart, the step starts from what config.toml
saved: a saved Parakeet model has its language and precision preselected and
reads "Already your default: …", a configured transcribe.cpp GGUF says so, and
picking a different model or precision warns that installing or activating it
will replace your default. On a first run the step names the dictation engine
your new config.toml already uses (picked for this computer: parakeet-mlx or
lightning-whisper-mlx on a Mac that has them, otherwise faster-whisper), since
installing Parakeet here replaces it.

The Appearance step lists themes by name with their tone ("Default dark",
"Nord · dark"), offers **Startup animation: Off / Short (2 s) / Full**,
**Reduce motion** and **Plain ASCII status marks** (ticked for you when
`NO_COLOR` is set or on the Linux console on a first run; a re-run keeps your
saved choice),
and names the current splash card
with a pointer to Settings ▸ Splash Screen for choosing one. A splash length
you set there keeps its seconds: the choice it falls under says so (for
example **Full (15 s, as saved)**), leaving it chosen keeps that length, and
the Summary names the same seconds. The Full track has
no Notes step: notes folder sync is set up from Library ▸ Notes ▸ Add from
files…, as the Summary says.

The Voice step's first choice is **No voice for now**, and it is selected
unless a voice is already saved: Next then writes nothing, and the step says
so ("Nothing is saved. Set up a voice any time in Settings ▸ Speech & TTS.").
On a re-run the step starts from the voice you saved, for example "Current
voice: OpenAI · tts-1-hd · shimmer — unchanged unless you edit it.", and Next
leaves it exactly as it was unless you change something, test a sample, or
change **Use this voice when Chatbook reads replies aloud**. Choosing **No
voice for now** over a saved voice keeps that voice and says so ("Keeps your
current voice (OpenAI · tts-1-hd · shimmer); Next changes nothing. Replies are
read aloud only while Speak replies is on in Console."). When another provider
reads your replies (for example kokoro, set up in Settings), the step starts on
**No voice for now** and names it ("Current voice: kokoro — kept as it is").
A profile that still holds the PocketTTS address an earlier version of setup
wrote (`127.0.0.1:8765/v1/audio/speech`, which pocket-tts never serves) also
starts on **No voice for now**, with a line saying that voice can't speak; pick
a service to replace it. Resuming a setup that an earlier version left
unfinished doesn't bring that address back either.

A line under the service choice says whether it will work: "PocketTTS — not
running at 127.0.0.1:8000" (one quick connection check), "OpenAI — uses your
OpenAI key (key found)", and so on. That check only shows that something is
listening at the address, so when it is, the line says "a server is listening"
and leaves it to **Test and Hear** to confirm the server is PocketTTS (port
8000 is a common default for other local servers). It only connects to an IP
address or `localhost`; for a host name the line says **Test and Hear** checks
it, so typing an address never waits on a name lookup. **Test and Hear** plays a
short sample; Enter in **Sample text** runs it too (the hint line says so). A
failed test starts "Test failed —" and names the cause: the server isn't
running at that address, the key was rejected, there is no speech endpoint at
that host, it timed out, or the reply wasn't audio. A PocketTTS address on
another port counts as Custom, but its failures still name PocketTTS and say
how to start it there (`pocket-tts serve --port 8766`). While **Test and
Hear** can't run, the status line under it says why ("Type some sample text
above to test the voice.", or "To test, fix this under Advanced: …", for
example a PocketTTS address with a format other than `wav`). After a test,
focus goes back to **Test and Hear**, unless you moved it while the test ran.

PocketTTS, OpenAI and Custom share one OpenAI-compatible voice slot. While no
other provider reads your replies, a voice saved there *is* the one replies
use, so **Use this voice when Chatbook reads replies aloud** is ticked and
can't be unticked, and the line under it says so ("Replies will use this voice
— no other voice is set up.", or "This becomes the voice replies use — it
replaces OpenAI · tts-1-hd · shimmer."). When another provider reads replies,
the box is yours: a successful test ticks it, and unticked the service is
saved for later while replies keep using that provider ("Saved for later;
replies keep using kokoro."). When OmniVoice reads your replies, the step
starts on **OmniVoice** with the box ticked and locked ("Replies use OmniVoice
now — pick another service to change that."), and the other services name it
("Saved for later; replies keep using OmniVoice."). The
endpoint, authentication, model, voice and format sit under "Advanced" (the
**API key** option uses your OpenAI key, from the Provider step, this step,
Settings or `OPENAI_API_KEY`); Voice and Format are pickers with an "Other…"
choice, and editing one of these away from the selected service's own values
switches the service to **Custom** (your edits are kept if you switch away and
back).

**PocketTTS** is a separate local server, not part of Chatbook: install
`pocket-tts` (from PyPI) and start it with `pocket-tts serve`. Chatbook talks
to its own API at `http://127.0.0.1:8000/tts` (its default port; change the
endpoint under Advanced if you started it on another port). It returns WAV
audio only.

**OpenAI** needs an OpenAI API key. If none is found, paste one into the
masked **OpenAI API key** field that appears: it is kept in setup until you
press Next, then saved where Settings ▸ Speech & TTS keeps it, so **Protect
keys** can still encrypt it. You can also pick another service or choose "No
voice for now". **Leave setup and add key in Settings…** asks first — setup
picks up at Voice next time.

When Voice does save, the step reports the result itself and refuses to move
on if the save failed, so setup never raises a pop-up notification over a
later step's buttons. Where one row is too narrow for every service name (80
columns, for example), the Voice service choice wraps to two rows so no name
is cut off.

The **Protect keys** step reads your config file each time it opens and
says what it holds:

- **A key saved as plain text** — it names each provider whose key is saved
  ("Your OpenAI key is saved as plain text in config.toml…") and the file's
  full path (a long path wraps at its `/` separators rather than being
  shortened), then offers two buttons: **Encrypt with a password…** and
  **Keep as plain text** (which simply continues). It counts every secret
  that encrypting would encrypt: a key under a provider's settings, an older
  `[API] openai_api_key`-style entry, a custom endpoint's key (named by the
  endpoint), and any other saved secret, which it names by its config key.
  After encrypting, the step says "✓ Encryption enabled.", the button becomes
  **Change password…**, and the keyboard moves to **Next →**, so Enter
  continues to the summary. A failed attempt's error goes away when you try
  again, so a success is never shown beside an earlier failure. While the
  keys are being encrypted (or the password changed), the step's buttons are
  disabled and **Next →** waits with "Encryption is still running", so setup
  never records the step before the outcome.
- **Keys already encrypted** (for example when you run setup again) — "Your
  saved API keys are encrypted", with **Change password…**, which asks for the
  current and the new password. After a change the keyboard moves to
  **Next →** as well. Setup never sets a second password over encrypted keys.
  A key you typed on this run but haven't saved yet is called out here too,
  with **Back to Model**.
- **A key you typed but that isn't saved yet** (setup saves it when you
  leave the Model step, with a model or without one) — it says so and offers
  **Back to Model**. The keyboard stays on **Next →**, so Enter still moves forward;
  **Back to Model** is one Tab away. An older key for the same provider does
  not count as saving its replacement. Encrypting saved keys also leaves this
  warning visible until Model saves the new draft. Only the key typed for the provider you
  last chose counts: switching to a provider that needs no key drops it.
- **Keys only from environment variables** — it names them (for example
  `OPENAI_API_KEY`) and says config.toml holds no key to encrypt.
- **No key at all** — "Nothing to protect".
- **A saved key that can't be read** (encryption is off, but a value is still
  encrypted with an earlier master password) — it names up to three such
  values, providers' keys first, then "and N more", and says where to
  re-enter or clear them: Settings ▸ Providers & Models when every one is a
  provider's key, Settings ▸ Advanced Config otherwise. It offers no Encrypt button,
  because encrypting is refused until that value is fixed. The summary's Key
  encryption row says the same.
- **config.toml can't be read** — it says so and offers nothing, rather than
  guessing whether your keys are encrypted (if the file says encryption is
  on, it shows the encrypted state instead).

The progress tracker marks this step ✓ only when your keys are encrypted;
otherwise (nothing to protect, keys kept as plain text, a file it couldn't
read, or a saved key it can't read) it shows –. When you resume setup, the
step and the tracker follow what config.toml holds now, not what your saved
progress recorded: if you turned encryption off after leaving setup, Protect
shows the plain-text offer again.

Every state says where to change this later: Settings ▸ Privacy & Security ▸
**Encryption**.

If **Exit setup** cannot save where you are in setup, it offers **Exit
without saving progress**: settings you already saved stay saved, and setup
just won't resume from that step. **Skip setup** on the first step does the
same when it cannot record that setup is finished; exiting then means setup
opens again the next time chatbook starts.

Skipping or exiting a first-run setup lands on Console, with its **Get
started** card. After **Skip setup**, later launches open Console too. **Exit
setup** leaves setup unfinished, so when it saved where you were, the next
launch opens Home and asks "Continue setup?". **Skip setup** also records the
Summary's default answer to the online model-list question (off), so skipping
never raises "Check model lists online?" afterwards; turn the check on any
time in Settings.

Choosing **OmniVoice** shows a local panel instead of the endpoint fields: it
tells you if the `omnivoice_tts` engine is missing, installs the 1.1 GB model
through the same consent dialog as the model browser, and tests a sample on
this computer. Saving it as the default also saves a fixed voice seed, but the
default voice can still vary between replies — create a voice profile in Voice
Cloning for a consistent voice.

**Model downloads (Speech and OmniVoice).** Both installs open the same
review as Lab ▸ Models. It leads with what you are deciding: the download
size, where it installs and how much space is free, and each component's
licence (for Parakeet: "CC-BY-4.0 (speech model) · MIT (voice-activity
detector)"). Source, pinned revision hash, provenance and staging figures
are under **Details**. While a download runs, the progress line shows
how much has arrived, the speed and the time left (Speech also repeats it on
its own status line: "Downloading Parakeet v2 (English, INT8) — 65.0 of
632.8 MiB · 4.1 MiB/s · about 2 min left"), and **Cancel download** stops it
within a few seconds: the partial download is removed and the step says
"Download cancelled — nothing was saved." Only one model downloads at a
time, so starting the second install while the first is running waits in
line ("Waiting for the OmniVoice voice model download to finish…") and then
starts on its own; Cancel works while it waits, too, and leaving setup
cancels an install that is still waiting its turn. **Use model from disk…**
(Parakeet files you already have) also installs the voice-activity detector
those files need when it is not installed yet, and that download waits in
line the same way. If
Chatbook is closed or killed part-way through, the next review says "A
previous download stopped at 120.0 of 632.8 MiB", its button reads
**Resume download**, and the download continues from about that point
instead of starting over.
While the Speech download runs, its language, precision and GGUF choices
are disabled.

The final summary shows a ✓/✗ line per area, read back from what was actually
saved — and if the connection check failed while you were setting up (a
rejected API key, a server that needs a key you didn't set, an unreachable
local server), the summary says so instead
of showing a ✓, the progress tracker marks those steps with !, and moving
past the model step asks for an explicit "Continue anyway". The Voice line names
the voice replies use — service, model and voice (for example "✓ Voice —
OpenAI · tts-1-hd · shimmer") — or another provider that reads them, adding a
voice saved beside it ("kokoro (default voice); PocketTTS also saved"). It
reads "not set up (optional)" when no voice is saved, and flags the old
`127.0.0.1:8765` PocketTTS address as unable to speak instead of showing a ✓.

Every Summary, on both tracks, has a **tldw server** line right after the
Provider and Default model lines. It says whether chatbook uses a tldw server,
the same way Settings ▸ Overview's **tldw server** row does, and is read when
the Summary appears, not remembered from earlier steps:

- "✓ tldw server — none — Library and notes stay on this computer": no server
  is set up. The address and token a new profile ships with
  (`http://127.0.0.1:8000`) do not count as one.
- "✓ tldw server — \<host\> — connected": a server is in use and answered.
- "! tldw server — \<host\> — not reachable now": a server is in use and did
  not answer its last check. A ! line is listed after the ✗ lines.
- "✓ tldw server — none in use — \<host\> is set up but off": a server is set
  up, but chatbook runs on this computer only.

When setup runs again with a server in use that has not been checked in the
last five minutes, the line reads "– tldw server — \<host\> — checking…" until
the server answers. When your chat provider's address is on that server (for
example a Custom OpenAI-compatible endpoint at `http://<host>/api/v1`), the
Provider line ends "via tldw server \<host\>". To connect a server, use the
**tldw server** row in Settings ▸ Overview.

The Summary's exits are **Review provider setup** (it opens the Model step
when only the default model is missing), **Add your first document**
(lands on Library's Import canvas — this is where your content lives),
**Write your first note** (lands on Library's New note view — no provider
needed), **Explore Home**, and **Review settings**.

Finishing with **Start chatting** opens Console on the provider and model you
just saved, in one chat tab, with no warning. The empty transcript says what
setup connected, for example "Setup complete — OpenAI · gpt-4.1-mini. Ready —
type a message to begin." If the saved default changed between setup and
Console opening, a single notice names the model Console is using instead.

The Summary also asks — once, default off — whether chatbook may check your
configured providers' model lists online at startup. Whatever you choose is
final until you change it in Settings; finishing setup never hands you a
separate consent pop-up afterwards. When chatbook does ask (an exported key, or
a config from before this question existed), it names only the providers whose
model lists it would check with your key, and it doesn't ask when none has a
key. Local servers (see *Local servers*) are
auto-detected on localhost only; no probe traffic leaves your machine without
your action.

## Starting chatbook when your keys are encrypted

If you set a master password (Protect keys, or Settings ▸ Privacy &
Security ▸ Encryption), chatbook asks for it in the terminal before the app
opens. Both ways of starting it — `tldw-cli` and
`python -m tldw_chatbook.app` — use the same prompt:

```
Your saved API keys are encrypted. Enter the master password you set during setup.
Master password (leave empty if you forgot it):
```

- **A wrong password** prints "That password didn't match. Try again." and
  asks again. There is no limit on attempts.
- **The right password, but a key encrypted with a different one** (left
  behind by an older version that let you set a second password) prints
  "That password is right, but some saved keys were encrypted with a
  different password and can't be read with it." The app does not open with
  keys it cannot read. If you remember the earlier master password, enter
  it; otherwise leave the prompt empty to reset the keys.
- **An earlier password that still reads every saved key** is accepted even
  though it is not the latest one you set. chatbook says "That password
  reads every saved key, so it is your master password again", re-encrypts
  the keys under it and waits for Enter before opening the app. The later
  password stops working.
- **Forgot it?** Press Enter on an empty prompt. chatbook explains what a
  reset does and offers `[R]eset saved keys or [Q]uit`. **Reset** removes
  every encrypted value from config.toml and turns encryption off, then
  waits for Enter so you can read what happened, and opens the app. Chats,
  notes and documents are not touched; you re-enter your API keys in
  Settings ▸ Providers & Models. **Quit** leaves everything as it was. The
  choice is read from the terminal even when standard input is redirected.
- **Ctrl+C or Ctrl+D** at the prompt, or while the password is being
  checked, quits without changing anything.
- **config.toml says encryption is on but its password check is missing**:
  chatbook says so. If saved keys are encrypted, it asks for the master
  password: one that reads every key unlocks them and repairs the check, and
  an empty entry offers the reset. If nothing is encrypted, it offers the
  `[R]eset saved keys or [Q]uit` choice straight away.
- If chatbook cannot ask privately (no terminal attached), it opens a small
  recovery window that says so in plain words; relaunch from a terminal to try
  again. Backup & Restore stays one button away there but no longer opens on
  its own.
- **Browser sessions (`tldw-cli --serve`) cannot ask for the master
  password.** Each browser session shows that recovery window instead of
  prompting on the server's terminal. To serve chatbook in a browser, turn
  encryption off first (from a terminal launch, in Settings ▸ Privacy &
  Security ▸ Encryption). In that window, opening another profile from
  Backup & Restore says it needs a terminal instead of ending the session.

A saved key that is still encrypted is never treated as a usable key. If a
key cannot be decrypted, its provider shows as not ready, never ready. A
provider that needs a key reads as missing its key ("API key missing", and
the API key row's source word **missing** in Providers & Models). A local
provider whose saved key is still encrypted reads "Not ready · no key" too,
even though it would need no key otherwise. Either way, re-enter or clear the
key in Settings ▸ Providers & Models. A custom endpoint (a local server saved under **Custom endpoints**)
whose key is still encrypted reads "Not ready · no key" the same way;
re-enter or clear its key there. A custom endpoint's own key decides: a
still-encrypted key saved under the provider it is built on (for example
llama.cpp in Providers & Models) does not block it. While a local server's
key is still encrypted, chatbook also stops asking that server for its
context size. OpenAI and ElevenLabs text-to-speech, remote Whisper transcription,
image generation (SwarmUI included) and the tldw server connection never send
a still-encrypted value either: they use the next place a key can come from
(an environment variable, the keychain, another saved field) or send none.

## Setting up another machine

A second computer does not need setup again. There are three routes:
carry your config.toml, export the same environment keys, or restore a
backup. The first two carry settings only; to bring your chats, notes and
documents with them, also copy the data folder (below). A backup can carry
both; see "Restore a backup" below for what restoring one needs today.

### Carry your config.toml

Setup saves what it configures in one file, `config.toml`, by default
`~/.config/tldw_cli/config.toml`. Copy it to the new machine, then either
put it at the same path and start `tldw-cli` as usual, or keep it anywhere
and point chatbook at it:

```
tldw-cli --config /path/to/config.toml
python -m tldw_chatbook.app --config /path/to/config.toml
TLDW_CONFIG_PATH=/path/to/config.toml tldw-cli
```

`--config` and the `TLDW_CONFIG_PATH` environment variable do the same
thing: `--config` for one launch, the variable for every launch that sees
it. When both are set, `--config` wins. If the file does not exist yet,
chatbook creates a new config there and offers setup as on a first launch;
its folder must already exist. Before anything starts, `--config` refuses
a folder ("give the config.toml file inside it"), a file in a folder that
does not exist ("… does not exist; create that folder or check the path"),
a new file in a folder you cannot write to ("cannot create …"), and a file
or folder you cannot read ("cannot read …"). With either, Settings names
the file an override config.

The `[first_run]` table decides whether setup is offered:

| In the copied file | On the new machine |
|---|---|
| `setup_completed = true` | Setup is not offered; chatbook opens as it did on the old machine. |
| `setup_started = true`, without `setup_completed` | The setup was left unfinished: chatbook asks "Continue setup?" when the file still holds that run's progress, and otherwise says setup isn't finished. It never restarts setup by itself. |
| No `[first_run]` table | Setup is offered once, unless a provider can already be used: an API key saved in the file that the provider's `credential_source` allows, a provider key exported in the environment, or a local server you set up (llama.cpp, Ollama and the like, saved in setup, in Settings ▸ Providers & Models or from Console's **Get started** card; each of those marks it in the file's `[provider_setup]` table). An address only written into the file, including the example addresses it ships with, does not count on its own. |

So copy the config of a finished setup. You can run setup again any time
from Settings ▸ Diagnostics ▸ Run Setup Wizard.

**Your keys travel with the file.** A copied config.toml carries every
provider API key saved in it, in plain text unless password encryption is on
(Protect keys, or Settings ▸ Privacy & Security ▸ Encryption). Handle the
copy like a password: don't commit it to a dotfiles repository, put it in a
shared or synced folder, or send it unencrypted. If encryption is on, the new
machine asks for the same master password before the app opens, through
both `tldw-cli` and `python -m tldw_chatbook.app`, including with
`--config` (see "Starting chatbook when your keys are encrypted" above).

What config.toml does not carry: your chats, notes, characters and documents
live in database files under `~/.local/share/tldw_cli/`, not in the config.
To bring them, quit chatbook on both machines and copy that whole folder,
every file in it, to the same place on the new machine. If chatbook has
already run there, move its folder aside first rather than copying into it;
the copy replaces anything chatbook saved there. A backup (below) carries
them too. Paths written in the
file are used as written: `~/...` paths follow the new machine's home
folder, while an absolute path (a notes sync folder, a custom database
location) must exist there. `--config` and `TLDW_CONFIG_PATH` choose the
config file only; they do not move the data folder.

### Environment keys

chatbook never writes a key it read from an environment variable
(`OPENAI_API_KEY`, `ANTHROPIC_API_KEY` and so on) into config.toml. A setup
that used an exported key therefore carries no key in the file: export the
same variables on the new machine. When the file also holds a saved key for
the same provider, the saved key is used. On a machine with no config at
all, an exported provider key is enough for chatbook to skip the setup
offer; it says once which variable it found ("Found OPENAI_API_KEY — you're
ready to chat. Run setup any time: Settings ▸ Diagnostics ▸ Run setup
wizard.").

### Launch flags

| Flag | What it does |
|---|---|
| `--config PATH` | Uses this config.toml for this launch (the same as `TLDW_CONFIG_PATH`; the flag wins when both are set). |
| `--no-splash` | Skips the splash screen for this launch only. `[splash_screen] enabled` in config is not changed. A `--serve` browser session is started without it, so it still shows the splash when config enables it. |

Neither flag writes to config.toml, and no launch flag marks setup as
completed. `tldw-cli --help` lists both and ends with a note that names
`TLDW_CONFIG_PATH` and this section, with a link to this page. A recovery
profile opened from Backup & Restore selects its own config, so `--config`
cannot be combined with it.

### Restore a backup

To bring your data as well as your settings, create a backup on the old
machine (Settings ▸ Overview ▸ **Backup & Restore** ▸ **Create backup**). It
writes a `.tldw-backup.zip` file, or `.tldw-backup.zip.age` when encrypted.
Backup coverage is still growing: the Review lists each store, and one
marked `unsupported` (on some profiles that includes the config and the main
databases) is not in the archive. Until the Review shows what you need as
included, carry config.toml and the data folder as described above.

On the new machine, restore the archive as an isolated profile. First make
a private folder for restores, for example `mkdir -m 700 ~/chatbook-restores`:
the destination must be a new folder inside a folder that you own and only
you can open. Then choose **Restore as isolated profile** with a new folder
inside it, such as `~/chatbook-restores/old-laptop`. The restored data is a
separate profile: open it from Backup & Restore ▸ **Restored profiles** ▸
**Open in new process**. A plain `tldw-cli` launch still opens the new
machine's own default profile.

**Known problems:**

- Restoring as an isolated profile stops at **Review restore** with
  "Choose a folder beneath a separate private restore directory, outside
  recovery control storage." (`isolated_destination_parent_overlaps_control`),
  whichever folder you choose, when the backup carries custom tokenizers.
  A backup carries them when the old profile has a
  `~/.config/tldw_cli/tokenizers` folder: tokenizers you added, or an empty
  folder that earlier versions created the first time Console opened. Carry
  config.toml and the data folder as described above instead.
- Do not remove a folder that a backup has included, such as that tokenizers
  folder, or the private folder you restored an isolated profile into, such
  as `~/chatbook-restores`. Backups and restores register the folders they
  use, so once such a folder is gone **Create backup**, **Replace selected
  stored data** and a later rollback stop with "The location shown above no
  longer exists…" (`registered_storage_missing`) under its path,
  and chatbook will not start ("Recovery required:
  storage_admission_unavailable", then the missing path). Create the folder
  again, empty, and they work again.
- **Replace selected stored data** has stopped at `recovery_required`
  (`credential_unreadable`) after a Review that listed no credential
  problems, and the next launch opened only recovery mode. **Abort untouched
  replacement** under **Recovery copies** leaves the profile as it was;
  restore as an isolated profile instead.

In the Create backup form, the line just above the buttons says why
**Create backup** is disabled: "Create backup unlocks after a successful
Review." until **Review** succeeds (and again after any change to the form),
or the review's own reason, such as a Partial backup that needs "Acknowledge
Partial archive…" ticked, or not enough free space (at the destination, or
in the temporary folder where the backup is staged). Pressing **Create
backup** uses up that review, so the line then reads "Backup started;
progress is shown at the top. Press Review to create another."

On the new machine, setup's Welcome step (and the "Continue setup?" dialog)
has **Restore a backup**. It opens "Restore from a backup" straight on the
Inspect / restore pane, with the cursor in the archive field and the format
named under it; **Inspect / restore** is the first of the actions above it.
Choose the archive and press **Inspect** (or Enter in the field); the
restore controls appear once the archive is verified. **Esc** returns to
setup with your choices intact.

- A config.toml there gets "That's a settings file, not a backup archive."
  with the `tldw-cli --config <this file>` command and this section's name.
  Carry it as described above instead.
- A folder gets "Choose the archive file, not a folder."
- Changing the archive path clears either message.

## Local servers stream

Console streams every provider's replies by default (`[chat_defaults]
streaming`; see [Console](console.md)), so a local OpenAI-compatible server
set up here (llama.cpp, Ollama, vLLM, LM Studio through **Custom
OpenAI-compatible**, and the other local servers) shows its first reply as it
is written. Setup also turns that provider's own `streaming` on, and the
shipped Custom and Custom 2 sections start with it on, so the provider's own
setting agrees. A server that cannot stream still answers through the
non-streaming path.

## If a provider key is already exported

If your shell already exports a provider key (for example
`ANTHROPIC_API_KEY`), chatbook skips the wizard and opens Console. If it asks
**Check model lists online?**, that question comes first; once you answer
it, one notice says what it found:

- "Found OPENAI_API_KEY — you're ready to chat with OpenAI · *model*" only
  when new chats would actually work: their provider has a key, nothing else
  blocks a send, and the model's context window has room for a message.
- Otherwise it names the key and why new chats can't use it yet, for example
  "Found ANTHROPIC_API_KEY, but new chats use OpenAI, which has no key", and
  points at Console's **Get started** card, which offers **Use Anthropic**
  (see [Console](console.md#first-run-the-get-started-card)) and **Set up
  provider**. Choosing **Use Anthropic** removes this notice, since it is no
  longer true. A provider whose key is already saved in your settings is not
  offered; its saved key stays the one chats use.
- When the key is for the provider new chats already use but something else
  stops a send, the notice names that instead. If the model's replies would
  fill its whole context window, it says "Use Fix model limits on Console's
  empty chat." If a past message to that model was refused (a rejected key,
  or a model that no longer exists), it says "Console's empty chat says what
  to change."

Your provider settings and chat default don't change until you choose one;
the only thing saved at launch is that the notice was shown, so it appears
once. The full setup is still in Settings ▸ Diagnostics ▸ Run setup wizard.
No notice appears when the config already holds a saved key or a local server
you set up: that setup, not the exported key, is why the wizard was skipped.

## Running it again

- **Settings ▸ Diagnostics ▸ Run Setup Wizard**, or
- Command palette: "Setup: Run setup wizard…", or
- the hint beside Console's composer when sending is blocked on provider setup (click it).

Cancelling a re-run (**Exit setup**, or **Skip setup** on its first step)
returns to the screen you opened it from. Only one setup can be open: asking
again while it is open keeps you where you are and says "Setup is already
open."

On a re-run, current values are prefilled and stored API keys are shown only
as "configured" — never displayed.
