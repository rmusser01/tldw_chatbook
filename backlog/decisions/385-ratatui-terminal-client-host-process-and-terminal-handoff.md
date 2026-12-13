# ADR-385: Ratatui terminal client, one host process, and terminal handoff with Textual

Status: Proposed (draft of 2026-12-11; not reviewed; the number is provisional until merge)
Date: 2026-12-11
Related Task: [TASK-46013](../tasks/task-46013%20-%20Design-the-ratatui-terminal-client-boundary-and-the-terminal-handoff-with-Textual.md)
Supersedes: N/A
Amends: [ADR-244](244-shared-console-ownership-and-mobile-supervision.md), its client set and its rejected "headless daemon" alternative only (rule 8)
Builds on: [ADR-250](250-application-services-bundle.md), [ADR-033](033-application-session-state-ownership.md), [ADR-022](022-textual-8-runtime-floor.md)
Evidence: [terminal-handoff spike of 2026-12-11](../../qa/ratatui-terminal-handoff-2026-12-11/README.md)
Implementation: Not started

## Decision

The Textual UI is replaced one destination at a time by a Rust ratatui client. One Python host process keeps owning the profile, the services and all execution; the ratatui client only draws and sends commands. While both UIs exist they share one terminal by handing it back and forth, and the Textual UI stays loaded but hidden inside the host process.

## Context

On 2026-12-11 the owner asked to split the UI from the backend so that the UI can move from Textual to ratatui piece by piece. The purpose is lower per-action latency and CPU cost than Textual gives; the owner confirmed that on 2026-12-11 (Q1).

Survey of `dev` at b29d18c84f, 2026-12-11:

| Measure | Value |
| --- | --- |
| Presentation Python (`UI/`, `Widgets/`, `Event_Handlers/`) | about 724,000 lines |
| Everything else | about 1.3 million lines |
| Frozen domain-to-presentation imports (`Tests/Architecture/layer_direction_allowlist.tsv`) | 36 rows |
| `getattr`/`hasattr` service lookups on the app object inside `UI/` and `Widgets/` | about 1,080, against 9 reads through the ADR-250 bundle |
| Presentation files that import `DB/` directly | 50 |
| Largest screens | Settings 35,000 lines, Library 33,600, Console 24,700, Personas 17,100, Watchlists 14,300 |
| Smallest screen | Logs, 105 lines |

- **Imports are not the obstacle.** The backend barely imports Textual, and `Tests/Architecture/test_layer_direction.py` holds that.
- **The screens are the application layer.** Validation, save ordering, dirty state and run gating live in screen classes that reach services through the app object. A ratatui view cannot replace a screen until that logic sits in a service that holds no app. ADR-250 is the route: its bundle is built (TASK-36947.2, Done), and the Console controller's move off the app is under way (TASK-36947.4 In Progress; its subtasks .4.2 to .4.6 are To Do).
- **A client that is not Textual already exists.** The mobile service drives the Console store, bridge and controller without the Textual app (ADR-234). ADR-244 replaces its separate engine with bounded reads, explicit commands and receipts over the native owners. Its implementation is PR #3345, which on 2026-12-11 was open, 632 commits behind `dev` and in conflict with it. That PR adds `Chat/console_remote_projection.py`, `console_remote_commands.py`, `console_remote_receipts.py` and `console_execution_owner.py`. None of them imports Textual.
- **A profile has one execution owner.** `AgentRunsDB.reconcile_orphaned_runs` assumes one app instance per data directory (ADR-244, Context). Two UI processes that each ran their own backend could mark each other's live runs as errors.
- **ADR-244 rejects a headless host.** It refused "a new headless daemon" because viewless execution already exists in `ConsoleRuntime`. A finished migration ends with a host that has no Textual presentation at all, so that clause needs an amendment (rule 8).
- **A private parent-to-child channel already exists.** `Canvas/control_protocol.py` carries bounded, length-prefixed JSON frames between the served parent and its child over loopback, with a per-child secret passed in the spawn environment. `Web_Server/served_relay_publisher.py` (ADR-236) already forwards Console approval rounds and run-status changes from the child over it.
- **Rust is a new toolchain here.** Packaging ([ADR-032](032-immutable-installed-distribution-assets.md)), CI ([ADR-366](366-tiered-development-and-release-ci.md)) and the Textual-native UI system ([ADR-011](011-chatbook-workbench-ui-system.md)) were all decided for a Python-only, Textual-only application.

## Evidence

A spike on 2026-12-11 ran a ratatui 0.30.2 / crossterm 0.29.0 shell that spawned a Textual child on the same console and traded the terminal with it. Environment: Windows 10 19045, Python 3.12.10, Textual 8.2.8, Rust 1.100.1, driven through a pseudo-terminal (pywinpty 3.1.2). The child was either a minimal app or production parts: the `TextualAppGuards` driver adapter, the full application CSS and `LogsScreen`, in a private profile. The full application was not started in these runs; the end of this section covers it. The freeze, guard and 180 s runs used a Python stand-in for the shell; in alternating runs the stand-in measured the same as the ratatui shell (17 to 24 ms and 109 to 111 ms).

| Action | Median | Worst | Conditions |
| --- | --- | --- | --- |
| Shell to Textual UI visible | 17 to 25 ms | 50 ms | production parts, 2 runs of 20 cycles, 61 to 89% CPU from other work |
| Textual UI to shell visible | 120 to 121 ms | 620 ms | same |
| Launch to first shell frame | 4.1 to 4.5 s | | same; the spike shell waits for the Python child before it draws |
| The same two switches at 99% CPU | 54 ms and 232 ms | 2.2 s | production parts, 30 cycles |

- **The return costs about 110 ms by construction.** Textual's Windows input thread polls every 100 ms and is joined on suspend.
- **An unguarded held `App.suspend()` freezes the application.** `WriterThread` has a 30-slot queue that nothing drains once the driver is stopped. The event loop blocked for good in `Queue.put` after 0.5 s of hidden repaints and did not recover on resume.
- **The guard is `with self.batch_update(), self.suspend():` plus a driver that discards writes while suspended.** `app_lifecycle.py:197` (at `dev` 647f3e6484) already uses the first half for the recovery child. With batch alone, one write still reached the dead queue. With the driver alone, Textual did full render work for output nobody saw (1,181 writes discarded in 20 s). With both, a 180 s hidden hold kept ticking and memory stayed between 42 and 45 MB.
- **No key was lost.** 600 sent and 600 received in each full run. Keys typed right after the handoff key reached Textual (50 of 50), because the shell stops reading after that key.
- **Keys typed right after the return key reached the hidden Textual UI** (50 of 50). Textual's input thread had already read them.
- **Forwarding those keys to the shell works (built 2026-12-12).** The host takes every key from the moment the return is asked for, waits for the ones its input thread had already read, and sends them with its hidden report; the shell handles them before it reads the terminal. In two runs of 40 cycles, 420 keys typed behind the return key reached the ratatui shell complete and in order each time, and none acted on the Textual UI; with Textual's own behaviour 38 of 100 did. A late key that asks for Textual again sent the keys behind it back (20 of 20). Without forwarding, a late Enter made the hidden full application send the draft in its composer to the provider; with it, nothing was sent, the shell received the Enter, and the draft was still the user's to send (2 of 2).
- **Forwarding costs a few milliseconds.** In ten alternated runs of 20 cycles the return to the shell took 119 to 126 ms with forwarding against 112 to 119 ms without (medians, 49 to 89% CPU), and the show of Textual 15 to 24 ms against 12 to 18 ms. The host's wait for the keys already read was 2.2 to 3.9 ms at the median. The slow first return after a resize (below) is in both arms.
- **A key typed at a switch could be misread by either side.** The Windows console stores a key in the form the input mode of that moment asks for: an Up arrow is three characters under Textual's mode and one key record under the shell's. With no added load an arrow typed right behind the shell's key for Textual reached Textual as `ctrl+@` 2 of 6 times, and with every core busy 12 of 12; arrows typed behind the return key reached the shell as the letters `[` and `A`, and Enter, Tab and Ctrl+A did not reach it. Letters are stored alike in both modes, which is why the earlier runs did not show it. In the spike the host now reads what is in the console's buffer whenever it changes the input mode and passes those keys on in order: 30 of 30 correct each way in five runs, two of them with every core busy.
- **A lone Escape was lost.** Textual's parser holds one for 100 ms; when the input thread stopped meanwhile the key was never reported (3 of 3). The host now takes it from the parser (15 of 15).
- **Rule 2's lifetimes are built in the spike, and all nine kill cases are cleaned up (2026-12-12).** One process was ended without warning in the pseudo-terminal: the host or the shell, with either UI on screen or timed into a switch (40 ms into a switch to the shell, 2 to 3 ms into one to Textual), and the virtual environment's launcher. Without the rule, only the host ending while the shell is on screen left the terminal as it was (two runs each): when the host ended while it held the terminal or during a switch, the shell exited without putting the terminal back, and when the shell ended the host never noticed, because the reset of the control channel raised an error in a worker that ends silently. With the rule (three runs each, the same every time) the console modes were those from before the run, no alternate screen, mouse reports or bracketed paste were left on, and nothing was left running. The shell was gone 8 to 28 ms after the host. When the shell ended, the host put the terminal back 0.3 to 0.6 ms after it noticed with Textual hidden and 29 to 77 ms with Textual on screen, before its shutdown, and was gone 53 to 61 ms (hidden) and 94 to 140 ms (on screen) after the shell. With its shutdown made to take 3 s the terminal was still back within those times; with its UI thread stuck, a thread ended it at the spike's 5 s bound. The host watches the control channel and the shell's process: with both on the channel noticed first in 16 of 21 runs, and with the channel watch off the process wait noticed in 3 of 3; the channel alone was not run. With the rule switched off again the host was still running 8 s after the shell (2 of 2). The full application, with the shell ended while a reply streamed and the application's own 120 s bound: terminal back 0.9 to 1.0 ms (hidden) and 36 to 105 ms (on screen) after noticing, host gone 408 to 663 ms after the shell, the words received so far in the database (4 runs). When the console itself was closed under a hidden host, Windows ended the host in the middle of that shutdown (2 runs); a closed window was not looked at further. Nobody saw a screen; the by-hand steps cover that.
- **A Ctrl+C typed between the two programs ended both, and now stays a key (built 2026-12-12).** The side that gave up the terminal put the console's start mode back, and there Windows sends Ctrl+C to every program on the console as a signal. With a Ctrl+C written every 4 ms behind the key that asks for the shell, the shell was ended at the first switch in 3 of 3 runs and the host exited with it. The shell now leaves processed input off when it gives up the terminal, and Textual restores the mode it found, so the console is never in that mode between the shell's first take and its exit. In 20 flooded switches toward the shell the shell read 800 of 800 Ctrl+C as keys, and in 20 toward Textual all 400 reached Textual, with no signal at either program. Both programs also handle the signal: with handlers alone, the host then ignoring it, and the start mode put back as before, nothing ended in 10 switches toward the shell, but 7 of 200 Ctrl+C in each run arrived as signals and were lost as keys, twice within one switch in some. Before the host's first report nothing reads keys, and a Ctrl+C there ends the session (shell exit code 130, terminal as before, 4 of 4 runs). Every run before 2026-12-12 had the signal ignored, by inheritance from the test tool, and typed no Ctrl+C. Under a pseudo-terminal only.
- **A Ctrl+C signal is answered by the application's own rule (owner's decision, built 2026-12-12).** A signal sent on purpose to the minimal child ended the session with the terminal put back in 12 of 12 runs: the shell was gone 74 to 122 ms after the signal with the host hidden and 120 to 300 ms with Textual on screen, and a second signal into a shutdown made to take 3 s ended the host 7 to 22 ms later, with the shell repairing the terminal. The full application, signalled while a reply streamed, answered with its own handler: host gone 482 to 584 ms and shell gone 497 to 616 ms after the signal, console modes as before, the words received so far in the database, exit code 0 (4 runs). With a Ctrl+C written every 4 ms across switches, no key became a signal in the full application or the minimal child: 1,200 Ctrl+C in 40 switches, all read as keys by the program they were meant for. In the control, with the start mode put back between the programs, a signal arrived in the first switch to the shell in 4 of 4 runs and ended the session with the terminal put back, in 2 of them with a second signal and an immediate exit; with the host ignoring the signal the same control had lost keys and ended nothing. Before the first screen the minimal child left by itself 10 to 21 ms after a Ctrl+C, and the shell did not have to end it (3 of 3). Not run: a second signal in the full application. Under a pseudo-terminal only.
- **A Ctrl+C before the first screen of the full application (run 2026-12-12).** One Ctrl+C a run at a chosen moment of the start, 13 runs. Ten ended the start, each by the host's own exit, with the shell waiting and gone 4 to 10 ms after the host: during imports and before the application's handlers were set, by Python's `KeyboardInterrupt`, 370 to 713 ms after the Ctrl+C (3 runs); while the app was being built and its databases made, by the application's handler, after 1.12 to 3.54 s (5 runs); and while Textual was starting hidden, by the application's ordinary exit, 6.75 and 9.70 s after a signal sent on purpose (2 runs), which is longer than the spike shell's default wait of 5 s. After an interrupted build the databases that existed passed `integrity_check`, and a second start on the same profile came up, took a turn and saved it in 11 of 11 tries. In the other three runs the typed Ctrl+C was not a signal and the start went on: once it was read and dropped by the code that asks the terminal which image protocol it has, which sets an input mode of its own for up to 2 s, and twice it was typed after Textual had taken the terminal and reached the shell as a key at its first screen. The same runs showed that the application writes its start log lines to the terminal before Textual starts, which with that question led to Q8 and its rule. Not run: a Ctrl+C during a pending migration of an older database. Under a pseudo-terminal only.
- **Console modes were restored on every cycle,** and both programs exited with code 0 from either side. A hidden child that exits resets the console input mode under a shell that believes it is in raw mode.
- **Resize was followed in both states** with the production driver adapter (TASK-40260).
- **Under `batch_update`, layout is frozen while hidden.** `call_after_refresh` callbacks still ran.
- **The spike child painted once at boot** before its first hide.
- **The first return after a window resize took about 0.62 s** in all three ratatui runs examined. The extra half second was inside the Textual suspend in one run and inside the shell's take-over in the other two. The console host under the pseudo-terminal is the suspect; this was not confirmed.

**The full application, the same day.** A second set of runs started the real `TldwCli` through its own entry point under the ratatui shell, in a new private profile per run, against a loopback stand-in for a llama.cpp server that streamed 400 words in 20 s. `dev` at 647f3e6484, both guards, 51 to 84% CPU from other work.

| Action | Time | Conditions |
| --- | --- | --- |
| Shell to application visible, while a reply streams | median 102 ms, worst 204 ms | 8 switches in 2 runs |
| Application to shell visible, while a reply streams | median 126 ms, worst 388 ms | 9 switches in the same runs |
| Shell to application visible after the reply ended hidden | median 102 ms, worst 312 ms | 7 runs; the reply's last line was on screen 154 to 529 ms after the key |
| Shell to application visible with an approval waiting | 95 to 356 ms | 3 runs; the card was on screen 162 to 471 ms after the key |
| First show after the hidden start | 1.4 to 4.7 s | 20 runs; the Console is drawn for the first time then |
| Launch until the host attaches | 28 to 45 s | 19 runs, existing and new profiles; this is the application's own start, and the plain application was not timed under the same load |

- **A turn ran to its end with Textual hidden.** In every streamed run the whole reply was saved in the profile database and was on screen after the return, with no streaming status left.
- **An approval raised while hidden waited.** The user left for the shell before the tool call arrived; 30 s later the run had not moved on. After the return the card was allowed from the keyboard, the tool ran and its note was saved. The approval timeout was the default, which waits for ever.
- **Hiding Textual removed about a third of the turn's CPU cost.** From typing the prompt to the provider's last word the application used 11.7 to 15.2 CPU-seconds on screen (4 runs, mean 13.4) and 7.6 to 9.3 hidden (4 runs, mean 8.5); idle is about 1 per 20 s either way. The next block splits what remains.
- **The application's own report slipped less while hidden:** a 250 ms report was at most 362 ms apart hidden (6 runs) and up to 816 ms on screen (4 runs).
- **The spike shell gave no sign of the waiting approval.** Rule 3 requires one.

**The same turn with no terminal UI, the same day.** A third set of runs sent the same two prompts through `MobileChatService`, the engine behind the mobile companion (ADR-234): the real Console controller, store, agent bridge and provider gateway, built as `Web_Server/serve.py` builds them, with no Textual application running. Same stand-in and reply, a new private profile per run, alternated with new hidden and on-screen runs of the full application; the machine was at 51 to 75% CPU. The tables also count the earlier runs.

| Action | No terminal UI (4 runs) | Textual application |
| --- | --- | --- |
| First send until the request reaches the provider | 3.6 to 4.5 s | 4.0 to 7.4 s (17 runs) |
| Second send until the request reaches the provider | 0.6 to 0.8 s | 1.6 to 3.0 s, median 2.3 s (10 runs) |
| Provider's last word until the turn is finished | 0.20 to 0.26 s, until the engine reports it | 0.6 to 1.2 s, until the last line is on screen (4 runs) |
| Launch until ready for a turn, new profile | 16 to 18 s | 30 to 45 s (17 runs) |

| Cost | No terminal UI | Textual hidden | Textual on screen |
| --- | --- | --- | --- |
| CPU-seconds for the 20 s reply | 2.0, 2.0, 2.4, 2.4 | 7.6, 8.3, 8.7, 9.3; with exchange capture off 9.4, 9.9 | 11.7, 13.0, 13.9, 15.2 |
| CPU-seconds for 20 s with no turn | 0.00 to 0.02 | 0.9 to 1.1 | 0.7 to 1.2 |
| Memory after the turn | 222 to 224 MB | 455 to 478 MB | 455 to 487 MB |
| Machine CPU in use during the reply | 57 to 75% | 51 to 69% | 61 to 73% |

- **The engine's own work is about a sixth of what the turn costs on screen.** Of the 13.4 CPU-seconds on screen, about 5 is painting, which the hidden hold removes; about 2.2 is the engine; about 6 is work the hidden application still does for the turn.
- **That 6 is not exchange capture.** The mobile engine keeps no trace store, which was the largest known difference in host work. With `[console] exchange_capture = false` the hidden runs used no less, and the profile's trace tables held no call or event.
- **Most of the 6 is the Console screen's own sync, on the UI thread.** Runs sampled with py-spy split the 20 s reply. The UI thread used 4.3 to 5.7 CPU-seconds hidden (5 runs) and 7.6 to 9.5 on screen (4 runs), against under 0.1 with no terminal UI; all other threads together used 1.3 to 2.4 in every arm. Hidden, 54 to 71% of the UI thread's time was `ChatScreen`'s run poll: a full Console sync from a 0.2 s timer, which runs whether or not the screen can be seen. On screen the poll cost about the same, and Textual's screen update (arranging the widget tree and rendering what changed) added 3.4 to 3.5. Hiding removes that part. The rest of the 6 is the send and the typing, which were on screen in every run.
- **With that poll paused while hidden, the hidden reply cost about what the headless engine's does.** A later batch paused the poll's timer while the app was hidden and ran one tick at the return. The machine was at 48 to 52% CPU and every arm used less CPU than above, so these compare with each other only. The 20 s reply cost 0.6 to 1.1 CPU-seconds (5 runs) against 3.7 to 5.2 with the poll running (3 runs) and 0.9 and 1.2 with no terminal UI (2 runs); the poll ticked 0 times against 99 to 100. Every run saved the whole reply, including one that was never shown again. An approval raised while hidden waited, and was answered after the return. The reply's last line was on screen 0.26 to 0.38 s after the return key, against 0.13 to 0.20 s.
- **That pause is the spike's, not a product change.** It pauses one timer on one screen from outside. Several chats or sub-agents at once, other screens, and whatever else reads state the poll keeps current were not covered. A product version is an implementation task with its own review.
- **The headless figure is for the host, not for a client, and it is not a lower bound.** The paused hidden application's reply cost as little. What a small client adds is the next item. The headless child still imported Textual (136 modules), because the engine's modules do; no application object ran.
- **A small ratatui client added under a quarter of a CPU-second to the reply.** A ratatui Console view (session rail, plain-text transcript, composer, status line) drew the same reply from the headless engine over a loopback channel. Its runs alternated with Textual on screen and headless runs at 17 to 44% machine CPU, so these figures compare with each other only. For the 20 s reply the client process used 0.00 to 0.22 CPU-seconds (12 runs, median 0.08) and its host 0.56 to 1.03, against 0.50 to 0.86 with no terminal UI (3 runs) and 3.98 to 6.91 for Textual on screen (4 runs). The last line was on screen 77 to 194 ms after the provider's last word, against 413 to 629 ms. The client process held 7 MB beside the host's 223 MB, against 476 to 485 MB, and wrote 21 to 28 KB to the terminal in a session against 803 to 861 KB.
- **Two waits in the host, not the drawing, set how soon text appears.** The first word was on screen 309 to 778 ms after the provider sent it with the client and 405 to 569 ms with Textual, and all but 1 to 2 ms of the client's figure had passed before the host sent the words. A trace then followed each word through the host. First, the tool-call fence gate (`Agents/agent_stream.py`) holds back the last 11 characters it has received, whatever they are: at 20 words a second the first word waited 195 to 202 ms and a word about 0.1 s. The gate sits below any UI, so Textual pays it too. Second, whatever shows the reply reads the store on a timer, and a word waits about half the interval: 252 and 259 ms at the mobile pump's 0.5 s, 108 ms at 0.2 s, 32 and 34 ms at 0.05 s. The host's send to the client's drawn frame took 1 to 3 ms. With a chunked stand-in and a 0.05 s scan the first word was on screen in 229 to 278 ms.
- **The spike's provider stand-in made every earlier first-word figure about 0.1 s too high, in every arm alike.** Its stream was not chunked, and on a turn that offers native tools the app's `requests` read then waits for 512 bytes: words arrived two or three at a time, 102 to 111 ms late on average. With chunked encoding that delay was under 1 ms. A real llama.cpp server was not run. Comparisons between arms stand.
- **The gate is not to be dropped for speed.** It keeps a partial tool-call tag out of the transcript. Holding back only text that can begin the tag would keep that; it is a product change outside this ADR and was not built.
- **PR #3345's projection hands reply text over by a timer and a fetch.** Read at head `93ef7f783b` on 2026-12-11; not run. In the application's process a 0.5 s timer (`ServedRelayPublisher._poll_projection`) hashes revision values for every session in the store and, when the hash has moved, publishes a `console.changed` event. The event carries no text, on purpose: every subscriber receives every event, and a chat is named and checked only when a snapshot is requested. The phone then requests `GET /console/snapshot` at least twice, and the open chat's snapshot carries `latest_message`, the last 2,000 characters or 8 KiB of the reply being written. There are no deltas. A terminal client on that projection as written would show a word after the 0.5 s timer (252 and 259 ms on average at that interval, measured above) plus a fetch that was not timed. The Textual Console's own poll is 0.2 s.
- **On that PR the engine is built only from the application object.** `ConsoleRuntime` is constructed in two places, both taking the app, and `mobile_service.py` builds no engine (634 lines there, 2,454 here). The spike's headless host and its ratatui client ran on the engine entry point that PR removes. Their figures are for the engine, not for a host that exists once the PR lands.
- **That client is not a Console view.** It shows plain text with no Markdown, cards, session list or scrolling, and it re-wraps the whole transcript for every frame. Its messages are the spike's own, not ADR-244's projection or the Canvas envelope. A real Console view will cost more; how much is not measured.
- **Hiding is not enough.** A flipped route whose Textual screen kept following the turn would pay the hidden cost and the new client's. Rule 5 covers this.

Not tested: a real provider, several tool calls or chats at once, voice, a finite approval timeout, and a hide longer than 30 s during a turn; Linux and macOS (Textual's Linux driver uses the same writer thread, by reading only); mouse input (the pseudo-terminal on this Windows build delivered typed mouse reports as key presses), and so mouse, focus and paste reports that arrive at a switch; a hand-driven terminal window (the steps are written in the spike's `HAND_CHECKS.md`, not run); ending either process, and Ctrl+C at a switch, in a real window; a closed window, a logoff and Ctrl+Break; a second Ctrl+C signal in the full application, and a Ctrl+C while it migrates an older database.

The spike code, its run instructions and one result summary per run are in [`qa/ratatui-terminal-handoff-2026-12-11/`](../../qa/ratatui-terminal-handoff-2026-12-11/README.md).

## Rules

### 1. One host process owns the profile

- **The host is the Python application process.** It alone opens profile databases, reads configuration and credentials, composes services (ADR-250), and runs providers, tools and agents.
- **The ratatui client owns nothing durable.** It opens no profile file, holds no credential and calls no provider. It draws state the host sent and sends commands the host may refuse.
- **One host per profile.** The shell and its host count together as the native execution owner under ADR-244 rule 9. The client never starts a second backend to "help".

### 2. The shell is the parent

- **The Rust shell owns the terminal and spawns the host** as a child on the same terminal.
- **The shell draws before Python has imported anything.** The spike shell did not, and with the full application its first frame came 28 to 45 s after launch on a loaded machine. A real shell shows its frame at once and fills it when the host attaches.
- **Until its first show the host leaves the terminal alone (owner's decision, 2026-12-12; Q8).** It writes nothing to the terminal and reads nothing from it. Today the application does both while it starts: its start log lines go to the terminal, and it asks the terminal whether it has Sixel or the kitty graphics protocol and how large a cell is, and reads the reply itself with the console's input in a mode of its own (`warm_up_image_protocol`, TASK-1650). Under the shell, the shell asks the terminal once, before it spawns the host, and passes the answer on; the host's start lines go to its log only. Not built: the spike's shell neither draws nor reads before the host's first report, so no run showed the clash (Evidence). Two things follow for the PR that first starts the host under a shell that draws. `textual_image` asks at import and has no public way to be told the answer, so the host side needs a change. And a host that fails while it starts has no terminal to print to, so the shell has to show that failure.
- **Lifetimes.** Host exit ends the session: the shell restores the terminal and reports the exit code. Shell loss is parent loss to the host: it restores the terminal as far as it can and begins the bounded shutdown it already has. Neither side outlives the other. A host that keeps running with no UI attached is not decided here.
- **How the host learns of shell loss, and the order (added 2026-12-12, built in the spike, not yet reviewed by the owner).** The host watches the control channel and the shell's process; an end or an error on the channel is loss. The terminal goes back first and the shutdown runs after it, because the shutdown may take as long as the application's bound allows (120 s by default, so that a write is not cut off) and the program that started the shell has the console back already. The bound is not shortened for this. A host whose UI thread is stuck keeps the terminal until the bound ends it.

### 3. Two UIs share the terminal by handoff

- **One reader at a time.** The side that gives up the terminal stops reading input and undoes the terminal modes it set before it signals the other side.
- **Shell side.** Take: raw mode, alternate screen, mouse capture, clear. Release: the reverse. After the key that hands over, the shell reads nothing more, so later keys stay queued for Textual.
- **Textual side.** Hidden means the guarded hold from "Evidence", both halves. The host starts hidden, so Textual does not paint before the shell's first frame. The first show of a Textual destination then pays for its first paint (1.4 to 4.7 s for Console in the spike); whether the host should draw once while hidden to avoid that is not decided here.
- **Late keys.** Keys that Textual reads after the user asked to return to the shell must never act on a hidden widget. They are forwarded to the shell in the order typed (Q3, answered 2026-12-11): the host takes every key from the moment the return is asked for and sends them with its hidden report, and the shell handles them before it reads the terminal. A late key that asks for the Textual UI again sends the keys behind it back to the host. The spike does this (Evidence).
- **Keys already in the terminal's buffer.** On Windows the console stores a key in the form the input mode of that moment asks for, so a key typed just before a switch can be misread by the side that reads it afterwards. The side that changes the input mode reads what was typed before the change and passes it on in order. In the spike the host does both reads; in the product they belong in the application's Windows driver adapter. Whether Linux has the same fault is part of the Linux check.
- **Mode repair.** The shell re-asserts its terminal modes whenever the host exits. The host can exit from the hidden state without resuming first. When the session ends, whichever side is left puts back the modes it found at its start, whoever held the terminal at that moment (2026-12-12).
- **Ctrl+C stays a key (added 2026-12-12, built in the spike, not yet reviewed by the owner).** Between the two programs nobody reads input. If the console is in its start mode then, Windows sends a Ctrl+C to every program on it as a signal, and both ended. So neither side turns processed input back on when it gives up the terminal, and the shell restores the console's start modes once, when the session ends.
- **A Ctrl+C signal is the host's to answer, by the application's own rule (owner's decision, 2026-12-12; Q7).** A signal that arrives all the same was sent by another program, or typed before the first screen. The host keeps the rule the application already has (`Utils/app_shutdown.py`, TASK-19561): the first signal starts its ordinary exit within its own bound, and a second ends the process at once. The shell does not act on the signal. It ends when the host has (rule 2) and says that a signal had arrived. Before the host's first report the shell waits for that exit as long as the application's bound allows and does not cut it off: the application may be replaying migrations then. Neither side uses the inherited "ignore Ctrl+C" flag, which would reach every program the host starts. Known cost: if a typed Ctrl+C does become a signal, the session ends, and a second one in the same moment ends the host at once; in the spike that took the old behaviour of putting the start mode back (Evidence). Linux has its own form of this; it is part of the Linux check.
- **Work continues while hidden.** A turn that is streaming, an approval that is pending and a run that ends must all make progress with Textual hidden. Code on those paths must not wait for a layout pass or for a widget to be mounted.
- **Attention reaches the visible UI.** Pending approvals, run endings and notifications raised by a hidden destination are published to the shell, which shows them. This reuses the approval and run-status relay of ADR-236.
- **No handoff where the driver cannot suspend.** Textual's web driver reports `can_suspend` as false, so served mode keeps running Textual alone, as today.
- **The guard is pinned by a test.** The hold depends on Textual internals (`WriterThread`, `_batch_count`), and so do the late-key capture and the buffer read (the input thread's parser); each gets such a test. A test holds a suspended application through more than 30 hidden repaints and fails if the event loop stalls. It runs against the Textual floor and the current pin (ADR-022).

### 4. One protocol for clients that are not Textual

- **Framing.** The shell and host exchange the envelope, length-prefixed frames, version field and bounds of `Canvas/control_protocol.py`. No second framing is introduced.
- **Console.** The terminal client uses ADR-244's projection, commands with stable IDs, and receipts (`console_remote_*`). It gets no separate Console vocabulary, and it never replays a command blindly after a reconnect.
- **Reply text does not wait on a timer.** The host publishes the change event when text is appended to a reply, and the client then fetches the tail of that reply through a read that names its target and has it checked. Events stay without content. The owner chose this on 2026-12-11 (Q6). It is an addition to ADR-244's projection and serves the phone as well (rule 8). It is not built: the Console slice measures the time from the provider's word to the screen before and after (rule 9).
- **Other destinations.** Each adds typed read models and commands in Python. Their JSON shapes are exported as fixture files that both the Python tests and the Rust tests load, so the two sides cannot drift unnoticed.
- **Version check.** The two sides compare protocol versions when the host attaches. On a mismatch the shell does not attach.
- **The host validates every command** at this boundary as it would any other input: identifiers, sizes, and paths through `path_validation.py`. Permissions, approvals and tool gates stay in the host. The client is never the place where a check happens.
- **Overflow.** Events that a newer one replaces may be dropped or merged, and a snapshot then reconciles the view (ADR-244 rule 4). Overflow never closes the channel.
- **Reach.** The channel must not be reachable by another OS account, the boundary [ADR-029](029-local-private-data-boundary.md) sets for profile files. Preferred: handles the host inherits from the shell, so nothing listens. Fallback: loopback with a per-launch secret, as served mode does and as the spike did. The choice is made by the first implementation task, with a security review, because this is a new local channel in native mode.
- **Where state lives.** Focus, scroll position and cursor live in the client. State that survives a restart or that another client can see stays in the host under its present owner (ADR-033).

### 5. A destination moves in five steps

1. Its application logic is in a service that holds no app (an ADR-250 slice), with tests that drive it with no Textual application.
2. Its protocol surface exists, with fixtures.
3. Its ratatui view exists.
4. Its route is flipped: under the shell, the destination opens in ratatui.
5. Its Textual screen and that screen's tests are deleted, after a soak period and only once rule 6 allows it.

- **One owner per route.** Under the shell a route opens in exactly one UI. Flipping back is the rollback.
- **A flipped route's Textual screen stops following it.** Under the shell that screen is not mounted, or its timers and subscriptions are stopped. In the spike a turn cost about four times the engine's own work while a hidden Textual Console followed it, and over half of the hidden UI thread's time was that screen's 0.2 s sync. With that one timer paused, the hidden reply cost about what the headless engine's does (see "Evidence").
- **Order follows readiness.** Logs is first because it is the smallest screen and only reads. Console is second because its seams for a client that is not Textual already exist. No other order is fixed here.

### 6. Opt-in first, and what blocks deletion

- **The shell is opt-in** until the owner makes it the default. Until then the existing entry points start Textual directly, with no shell and no handoff code active.
- **No Textual screen is deleted until three things are true:**
  - a packaging decision is accepted and the shell ships for every supported platform (amending ADR-032), because deletion makes the shell mandatory;
  - the future of served mode for migrated destinations is decided, because served mode cannot use the shell. The owner will decide it before the first deletion and not sooner (Q2, answered 2026-12-11);
  - a CI decision covers the Rust code in the required checks (amending ADR-366).
- **A continue-or-stop review follows the Console slice.** Everything built before it (services without the app, the ADR-244 transport, the per-action baseline) is useful even if the migration stops there.

### 7. Toolchain

- **Rust, ratatui and crossterm** are adopted for the terminal client only. No Rust enters the host.
- **One top-level directory** holds all Rust code, with the stable toolchain pinned by a `rust-toolchain.toml` and a committed `Cargo.lock`. The owner agreed on 2026-12-11 that it enters the repository with the first shell PR (Q5).
- **Crates** must have licences compatible with AGPLv3+, and their notices ship with the distribution (ADR-032).
- **Until the CI decision in rule 6,** a path-filtered job that is not required builds, tests and lints the Rust code. Rust-only changes do not start the Python suites, and Python-only changes do not start the Rust job.
- **Generated, not copied.** Route ids, key bindings and theme tokens the shell needs are generated from their Python sources into a file the Rust side reads.

### 8. Amendment to ADR-244

- **Client set.** A native terminal client joins the phone as a client of the runtime-owned snapshots, events and commands.
- **Prompt events for reply text.** PR #3345's publisher finds changes on a 0.5 s timer. For appended reply text the event is published at the append, and the tail of a reply can be fetched by itself through a target-checked read (rule 4, Q6). Events still carry no content, and overflow is handled as ADR-244 rule 4 says.
- **Headless host.** ADR-244's rejection stands as written: no second runtime, no new scheduler, no new engine. This record adds that the existing runtime's host may run with its Textual presentation hidden and, when the last screen is deleted, with none.
- **Everything else in ADR-244 is unchanged,** including the execution fence, exclusive native-or-served execution per profile, and command tickets.

### 9. Speed is measured, and no check is traded for it

- **Baseline first.** Before a route is flipped, the wall-clock time of each user action on its Textual screen is recorded on a named machine.
- **A flipped route must not be slower** on those actions. A regression blocks the flip or is accepted by the owner in writing.
- **No protection is removed to gain time.** A check the Textual screen ran runs in the host after the move.

## Alternatives considered

| Alternative | Reason rejected |
| --- | --- |
| Embed Python inside the Rust binary (PyO3) | Reads of backend state from the render side need the interpreter lock and wait behind backend threads, unless they go through messages, which is this design without process isolation. A Python crash would take down the program that must restore the terminal. Packaging the interpreter with the optional heavy dependencies is harder than spawning the installed one. Reconsider if the purpose is a single binary (Q1). |
| Run Textual in a pseudo-terminal pane inside the shell | Needs a full terminal emulator in the shell and renders everything twice. The spike's own pseudo-terminal harness hit two such problems on Windows 10: mouse reports arrived as key presses, and returns after a resize stalled for about 0.5 s. Its one advantage is showing both UIs at once, which the migration does not need. |
| Give the ratatui client its own backend | Breaks the one-owner assumption in `reconcile_orphaned_runs` and adds another composition root, the problem ADR-250 exists to remove. |
| Make Python the parent and the shell its child | Works for the handoff, but the first frame then waits for the Python import, and a host crash leaves nobody to restore the terminal. |
| A separate protocol for the terminal client | Two vocabularies for one runtime drift apart, the reason ADR-244 gave against a second engine. |
| Rewrite the UI in one step on a long-lived branch | No value until the end, against a `dev` that changes under it every day. |
| Rewrite the backend in Rust as well | About 1.3 million lines with no measured need. |
| Keep Textual and continue optimising it | The owner chose to pursue ratatui. This record does not weigh that choice; rule 9 and the review after Console are where its results are checked. |

## Consequences

- **Two UI toolkits for the length of the migration.** Contributors to a migrated destination need Rust. No date is given: there is no measured ratio of Rust to Python work until Logs and Console are done.
- **Most of the work is in Python.** Each destination first needs its logic moved out of its screen. That work is already on the roadmap and is worth having on its own.
- **Console depends on PR #3345.** The owner expects it to land in its present form (Q4, answered 2026-12-11), so the Console slice waits for it and builds on its `console_remote_*` modules as they are.
- **The Console slice adds to ADR-244's projection:** an event at the moment reply text is appended, and a read of a reply's tail (rule 4, Q6). The phone can use both.
- **The hidden hold, the late-key capture and the buffer read depend on Textual internals.** A Textual upgrade can break them; rule 3's tests are the tripwire.
- **Hidden destinations do not lay out.** A Textual screen that relied on layout while not shown needs a fix before the shell can hide it.
- **Features with no ratatui equivalent yet:** served mode in the browser, custom splash cards written in Python, and user-saved themes. Each needs its own decision before its destination's screen is deleted.
- **A ratatui counterpart to ADR-011 is needed** before a second ratatui destination is built, so that the two toolkits look and behave as one application.
- **A new local channel exists in native mode.** Rule 4 bounds its reach and requires a review.
- **Crash recovery is unchanged.** State stays in SQLite under the host. A lost shell or host is a normal restart boundary.

## Questions for the owner

| # | Question | Recommendation | Owner's answer |
| --- | --- | --- | --- |
| Q1 | Is the purpose lower latency and CPU cost, or something else such as a single binary? | Confirm latency and CPU. Another purpose changes the order and reopens the PyO3 alternative. The spike supports that purpose: with no terminal UI the same turn cost 2.0 to 2.4 CPU-seconds against 11.7 to 15.2 on screen, and the second send reached the provider in under 1 s against 1.6 to 3.0 s. Hiding Textual alone saved about a third, so the gain comes from flipping a route (rule 5), not from the handoff; with the hidden Console's poll paused as well, the reply cost about what the headless engine's does. A small plain-text ratatui client drawing that reply used 0.00 to 0.22 CPU-seconds of its own; a full Console view is not measured. | **Latency and CPU** (2026-12-11). Confirmed. |
| Q2 | When a destination's Textual screen is deleted, what does served mode show for it? Keep the Textual screen, serve the shell through a web terminal, or retire the served terminal in favour of `/m`? | Decide before the first deletion, not now. Logs and Console can be built and flipped without it. | **Decide later** (2026-12-11): before the first deletion, not now. Rule 6. |
| Q3 | Keys typed in the about 110 ms after "return to shell": forward them to the shell, or drop them? | Forward, in order. Dropping loses keystrokes for a fast typist. The spike only proved dropping. | **Forward, in order** (2026-12-11). Rule 3 says so; built and tested in the spike on 2026-12-12 (Evidence). |
| Q4 | Will PR #3345 land in its present form? | If not, say so: rule 4's Console clause then needs its remote modules extracted on their own. | **Yes, as it is** (2026-12-11). The Console slice builds on its modules as they are. |
| Q5 | Does the repository take a second toolchain now, in one top-level directory with a non-required CI job? | Yes, from the first shell PR, so the Rust code is never unbuilt on `dev`. | **Yes, from the first shell PR** (2026-12-11). Rule 7. |
| Q6 | Does reply text reach the terminal client without waiting on a timer, or does the client's feed read the store on one? | No timer. A timer costs a word about half its interval (measured: 108 ms at 0.2 s, 252 and 259 ms at 0.5 s) where the client's drawing costs 1 to 3 ms. PR #3345's projection has a 0.5 s timer and then a fetch (Evidence), so as written it would show text later than Textual does now. Its events carry no content on purpose. First choice, which keeps that: send the event when text is appended instead of on the timer, and let the client fetch the tail of the reply through a read that checks its target. Second choice: a text event scoped to a checked target. Either is an addition to ADR-244's projection, for the phone as well, not a second vocabulary, and rule 8 would then list it. Neither was built or measured. | **Event, then fetch** (2026-12-11): the first choice. Rules 4 and 8 now say so. |
| Q7 | Asked on 2026-12-12, after the Ctrl+C fault: what does the host do with a Ctrl+C that arrives as a signal under the shell? Ignore it, as the spike first did, or keep the application's own rule? | Keep the application's rule. With processed input kept off no typed Ctrl+C became a signal (0 of 1,200 at that point), so a signal that arrives was sent on purpose, and ignoring it would remove the bounded graceful exit the application has today (TASK-19561). | **Keep the application's exit** (2026-12-12). Rule 3 says so; built and run in the spike the same day (Evidence). |
| Q8 | Found on 2026-12-12 by interrupting the full application's start: before Textual starts, the application writes its start log lines to the terminal, and it asks the terminal which image protocol it has and reads the reply itself, with the console's input in a mode of its own for up to 2 s (`warm_up_image_protocol`, TASK-1650). Under rule 2 the shell is drawing and reading by then. May the host touch the terminal before its first show, and if not, who asks the terminal? | No: until its first show the host neither writes to the terminal nor reads from it. The shell asks the terminal once, before it spawns the host, and passes the answer on; the host's start lines go to its log only. This comes from reading the code and from one run in which that question swallowed a typed Ctrl+C. The clash itself was not seen: the spike's shell neither draws nor reads before the host's first report. `textual_image` asks at import and has no public way to be told the answer, so the host side needs a change. | **No; the shell asks** (2026-12-12). Rule 2 says so. Not built. |

## Before acceptance

These are TASK-46013's open criteria.

- Done on 2026-12-11: the owner's answers to Q1 to Q6 are in the table above. Q2's answer defers its choice to before the first Textual screen is deleted (rule 6).
- Done on 2026-12-12: late-key forwarding (Q3) is built and tested in the spike, on Windows under a pseudo-terminal.
- The remaining handoff checks are run and recorded: Linux, including whether a key typed at a switch can change form there; a hand-driven terminal with mouse and paste; killing each process in the middle of a switch. The full application with a streaming turn and a pending approval across a hide was run on Windows on 2026-12-11 (see "Evidence").
- Done on 2026-12-12 in the spike, on Windows under a pseudo-terminal: rule 2's lifetimes are built and the nine kill cases pass, and a Ctrl+C at a switch ends nothing and arrives as a key (Evidence). Not yet reviewed by the owner: the wording this added to rule 2 (how the host learns of shell loss, terminal first) and to rule 3 (mode repair at the end of a session, "Ctrl+C stays a key"). The one open point in it is decided: on 2026-12-12 the owner chose that the host keeps the application's own rule for a Ctrl+C signal (Q7), and the spike was changed and run that way the same day (Evidence). The hand-driven steps (`HAND_CHECKS.md` in the spike folder) are ready and not run.
- Done on 2026-12-12: the owner answered Q8. Until its first show the host leaves the terminal alone, and the shell asks the terminal about images and passes the answer on (rule 2). Not built in the spike.
- The number is re-verified against `origin/dev` and open branches at merge time. On 2026-12-11 the highest number on `dev` was 375 and open branches claimed up to 382.

## Links

- [ADR-244](244-shared-console-ownership-and-mobile-supervision.md): shared Console ownership and mobile supervision.
- [ADR-250](250-application-services-bundle.md): application services bundle.
- [ADR-234](234-served-mobile-companion-surface.md) and [ADR-236](236-served-desktop-approval-relay.md): the mobile surface and the approval relay.
- `Docs/Architecture/layer-map.md`, `app-shell.md`, `web-server.md`, `console.md`.
- `Docs/QA/architecture-review-2026-10-25/report.md`, findings F1 to F4.
- [Spike evidence](../../qa/ratatui-terminal-handoff-2026-12-11/README.md).
