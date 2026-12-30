# ADR-385: Ratatui terminal client, one host process, and terminal handoff with Textual

Status: Accepted 2026-12-13: rules 1 and 4 to 9 in full; rules 2 and 3 for Windows, provisional on Linux and macOS until the checks under "Open points" pass there. The number is provisional until merge.
Date: 2026-12-11 (accepted 2026-12-13)
Related Task: [TASK-46013](../tasks/task-46013%20-%20Design-the-ratatui-terminal-client-boundary-and-the-terminal-handoff-with-Textual.md)
Supersedes: N/A
Amends: [ADR-244](244-shared-console-ownership-and-mobile-supervision.md) decisions 6 and 9 and its client set, and adds prompt reply events to its projection; [ADR-236](236-served-desktop-approval-relay.md) decision 2 (rule 8)
Builds on: [ADR-250](250-application-services-bundle.md), [ADR-033](033-application-session-state-ownership.md), [ADR-022](022-textual-8-runtime-floor.md)
Also binds: [ADR-029](029-local-private-data-boundary.md) (rules 2 and 4), [ADR-231](231-console-polling-and-full-state-reconciliation.md) (rule 5), [ADR-319](319-console-bounded-rail-section-scrolling.md), [ADR-235](235-console-approval-interaction-and-feedback.md) and [ADR-336](336-console-turn-lifetime-and-navigation-boundary.md) (rule 3), [ADR-314](314-indefinite-human-approval-waits.md) (rule 8), [ADR-366](366-tiered-development-and-release-ci.md) and [ADR-103](103-fast-pr-lane-and-required-gate-aggregation.md) (rules 6 and 7)
Evidence: [terminal-handoff spike of 2026-12-11 to 2026-12-13](../../qa/ratatui-terminal-handoff-2026-12-11/README.md)
Implementation: Not started. The spike is evidence, not product code.

## Decision

The Textual UI is replaced one destination at a time by a Rust ratatui client. One Python host process keeps owning the profile, the services and all execution; the ratatui client only draws and sends commands. While both UIs exist they share one terminal by handing it back and forth, and the Textual UI stays loaded but hidden inside the host process.

## Acceptance

The owner answered Q1 to Q6 on 2026-12-11 and Q7 and Q8 on 2026-12-12. On 2026-12-13 the owner wrote "approved" after a summary of the nine rules, having been told that the wording added on 2026-12-12 and 2026-12-13 was not yet reviewed, and then asked for a review for issues, problems and improvements before continuing. A fact-check of the record's claims and an independent design review were run, and each finding was checked against the code and the other records before it was reported. The owner chose to revise the record as the review recommended and then accept it ("Revise, then accept").

This text is that revision. It was written after the owner's choice, and the owner has not read it line by line. The review changed: rules 2 and 3 limited to Windows until the Linux and macOS checks pass; terminal use before the first show (rule 2); "hidden is not on screen" and the gate on the spin (rule 3); gates before the shell is offered (rule 6); the amendments to ADR-236 and ADR-244 named (rule 8); ADR-231, ADR-366 and ADR-103 cited; about twenty factual corrections; and "Evidence" cut to one entry per finding. TASK-46013's notes list the findings.

A local code review of the pull request on the same day, standing in for the review bot, found that rule 3's mode repair contradicted rule 2, that rule 1's relaunch rule had no gate, and nine smaller slips (a wrong task number, a timeout bound misdescribed, first-frame times from different days set side by side, a key count, the Logs window's configuration writes, the scope of a CI sentence, how a Ctrl+C signal reaches the host's children, stale lines in the spike's notes, and the length of the task's notes). They were fixed before merge; the relaunch guard is now one of rule 6's gates.

## Context

On 2026-12-11 the owner asked to split the UI from the backend so that the UI can move from Textual to ratatui piece by piece. The purpose is lower per-action latency and CPU cost than Textual gives; the owner confirmed that on 2026-12-11 (Q1).

Survey of `dev` at b29d18c84f (a merge of 2026-12-04), made on 2026-12-11. Lines are all lines, blank ones included.

| Measure | Value |
| --- | --- |
| Presentation Python (`UI/`, `Widgets/`, `Event_Handlers/`) | about 724,000 lines |
| Everything else in `tldw_chatbook/` | about 1.46 million lines |
| Frozen domain-to-presentation imports (`Tests/Architecture/layer_direction_allowlist.tsv`) | 36 rows |
| `getattr`/`hasattr` service lookups on the app object inside `UI/` and `Widgets/` | about 1,080 by one pattern (1,136 by another), against 9 reads through the ADR-250 bundle |
| Presentation files that import `DB/` directly | 43 |
| Largest screens | Settings 35,000 lines, Library 33,600, Console 24,700, Personas 17,100, Watchlists 14,300 |
| Logs | a 105-line screen around `UI/Logs_Window.py`, 831 lines |

- **Imports are not the main obstacle.** 43 modules outside the three presentation folders import Textual, against 588 inside. `Tests/Architecture/test_layer_direction.py` freezes the remaining imports of higher layers from lower ones and checks that two named modules load without Textual; it does not stop another module from importing `textual`.
- **The screens are the application layer.** Validation, save ordering, dirty state and run gating live in screen classes that reach services through the app object. A ratatui view cannot replace a screen until that logic sits in a service that holds no app. ADR-250 is the route: its bundle is built (TASK-36947.2, Done), and the Console controller's move off the app is under way (TASK-36947.4 In Progress; its subtasks .4.2 to .4.6 are To Do).
- **A client that is not Textual already exists.** The mobile service drives the Console store, bridge and controller without the Textual app ([ADR-234](234-served-mobile-companion-surface.md)). ADR-244 replaces its separate engine with bounded reads, explicit commands and receipts over the native owners. Its implementation is PR #3345, which on 2026-12-11 was open, 632 commits behind `dev` and in conflict with it. That PR adds `Chat/console_remote_projection.py`, `console_remote_commands.py`, `console_remote_receipts.py` and `console_execution_owner.py`. None of them imports Textual.
- **A profile has one execution owner.** `AgentRunsDB.reconcile_orphaned_runs` assumes one app instance per data directory (ADR-244, Context). Two UI processes that each ran their own backend could mark each other's live runs as errors.
- **ADR-244 rejects a headless daemon.** It refused "a new headless daemon" for agent execution because viewless execution already exists in `ConsoleRuntime`. A finished migration ends with that existing runtime's host running with no Textual presentation, not with a new daemon, so the rejection stands; rule 8 records the end state and what else it needs.
- **A private parent-to-child channel already exists.** `Canvas/control_protocol.py` carries bounded, length-prefixed JSON frames between the served parent and its child over loopback, authenticated by a one-use per-child secret passed in the spawn environment. `Web_Server/served_relay_publisher.py` (ADR-236) forwards Console approval rounds and run-status changes from the served child over it.
- **First-party Rust is new here.** The Windows portable build already compiles WezTerm with cargo ([ADR-255](255-bundled-wezterm-portable-runtime-roots.md)), and a native voice component ships its own wheels ([ADR-338](338-low-latency-speculative-duplex-voice-pipeline.md)). Packaging ([ADR-032](032-immutable-installed-distribution-assets.md)), CI (ADR-366) and the Textual-native UI system ([ADR-011](011-chatbook-workbench-ui-system.md)) were decided for Python and Textual code.

## Evidence

A spike from 2026-12-11 to 2026-12-13 ran a ratatui 0.30.2 / crossterm 0.29.0 shell that spawned a Textual host on the same console and traded the terminal with it. Windows 10 19045, Python 3.12.10, Textual 8.2.8, Rust 1.100.1, driven through a pseudo-terminal (pywinpty 3.1.2) with the harness playing the terminal. No real terminal window, Linux or macOS was used, and no image was drawn. The host was a minimal app, production parts (the `TextualAppGuards` driver adapter, the full application CSS and `LogsScreen`), or the full application in a new private profile per run. The spike README names the runs behind each figure and has the full account; this section keeps one entry per finding. Times are each program's own report unless marked "seen from outside", which is the harness's time from the key to the first text in the terminal output.

| Action (production parts, 2 runs of 20 cycles, 54 to 89% CPU from other work) | Own clock: median, worst | Seen from outside: median, worst |
| --- | --- | --- |
| Shell to Textual UI visible | 17 to 25 ms, 50 ms | 36 to 37 ms, 364 ms |
| Textual UI to shell visible | 120 to 121 ms, 620 ms | 128 to 130 ms, 650 ms |
| The same two switches at 99% CPU (30 cycles) | 54 ms and 232 ms, 2.2 s | |
| Launch to first shell frame, shell waiting for the Python host | 4.1 to 4.5 s | |

The freeze, guard and 180 s runs used a Python stand-in for the shell. In alternating runs its medians were close to the ratatui shell's (17 to 24 and 109 to 111 ms, against 17 to 25 and 120 to 121), and its worst cases were not (471 and 949 ms, against 50 and 620).

**The handoff**

- **The return costs about 110 ms by construction.** Textual's Windows input thread polls every 100 ms and is joined on suspend.
- **An unguarded held `App.suspend()` freezes the application.** Nothing drains `WriterThread`'s 30-slot queue once the driver stops; the event loop blocked in `Queue.put` after 0.5 s of hidden repaints and did not recover on resume.
- **The guard needs both halves:** `with self.batch_update(), self.suspend():`, as `app_lifecycle.py:197` already does for the recovery child, and a driver that drops writes while suspended. Batch alone let one write reach the dead queue. The driver alone left Textual rendering for nobody (1,181 writes dropped in 20 s). With both, a 180 s hidden hold kept ticking with memory at 42 to 45 MB.
- **No key was lost** in any full run (530 to 600 keys each). Keys typed right after the handoff key reached Textual (50 of 50).
- **Keys typed right after the return key reached the hidden Textual UI** (50 of 50), so they are forwarded (Q3, built 2026-12-12). In each of two runs of 40 cycles, 420 late keys reached the shell complete and in order, against 38 of 100 acting on Textual without forwarding. A late Enter that had sent the composer's draft to the provider sent nothing with forwarding (2 of 2). Cost: returns of 119 to 126 ms against 112 to 119, shows of 15 to 24 ms against 12 to 18 (medians, ten alternated runs).
- **On Windows a key typed at a switch can change form.** The console stores a key in the form the input mode of that moment asks for. An Up arrow typed behind the shell's key reached Textual as `ctrl+@` (2 of 6; 12 of 12 with every core busy), and arrows behind the return key reached the shell as `[` and `A`. Reading the console's buffer at each mode change and passing those keys on in order fixed it (30 of 30 each way, five runs). A lone Escape held by Textual's parser was lost when the input thread stopped (3 of 3); taking it from the parser fixed that (15 of 15).
- **Rule 2's lifetimes (built 2026-12-12).** Nine cases ended one process without warning: the host or the shell, with either UI on screen or timed into a switch, and the virtual environment's launcher. Without the rule, two of the nine left the terminal as it was, and only one of those left nothing running. With it, all nine (three runs each) left the console modes as before, no alternate screen, mouse reports or bracketed paste, and nothing running. The shell was gone 8 to 28 ms after the host. After the shell ended, the host put the terminal back 0.3 to 0.6 ms (hidden) or 29 to 77 ms (on screen) after noticing, and was gone 53 to 140 ms after the shell. The full application, with the shell ended during a streamed reply: terminal back within 1 ms (hidden) or 36 to 105 ms (on screen) after noticing, host gone 408 to 663 ms after the shell, the words received so far saved (4 runs). Closing the console under a hidden host let Windows end the host during its shutdown (2 runs).
- **A Ctrl+C between the two programs ended both** (3 of 3) while the side giving up the terminal put back the console's start mode, in which Windows turns Ctrl+C into a signal to every program on the console. With processed input left off, 800 of 800 and 400 of 400 flooded Ctrl+C were read as keys by the program they were meant for. A signal sent on purpose is answered by the application's own rule (Q7): the minimal host ended the session with the terminal put back in 12 of 12 runs, and the full application, signalled during a reply, exited with code 0 and the words saved, host gone 482 to 584 ms after the signal (4 runs). 1,200 Ctrl+C in 40 switches were all keys.
- **A Ctrl+C during the full application's start (earlier order, host first, 13 runs).** Ten ended the start by the host's own exit: by `KeyboardInterrupt` during imports (370 to 713 ms), by the application's handler while it built (1.12 to 3.54 s), and by its ordinary exit once Textual was starting hidden (6.75 and 9.70 s, longer than the spike shell's 5 s wait). The databases passed `integrity_check` and every profile started again (11 of 11). In the other three the start went on: one Ctrl+C was swallowed by the application's question to the terminal about images, and two reached the shell as keys. These runs showed that the application writes start lines to the terminal and asks it a question before Textual starts, which led to Q8.
- **The shell on screen first (Q8, built 2026-12-13), full application, 18 starts.** The shell's first frame was up 2.4 to 4.3 ms after it began on its own clock, 29 to 119 ms seen from outside, against 15.5 to 22.5 s in the earlier order. The terminal's answer came in 6.2 to 9.6 ms. 634 looks found no line the shell had not drawn, and 1,180 samples of the console's modes were all the shell's. Of 222 keys typed during starts, 220 were read as keys by the shell and 2 by its read of the terminal's answer. One Ctrl+C or `q` stopped the start in 13 of 13 runs (81 ms to 4.5 s later). With the rule off, 58 to 221 start lines landed on the shell's screen, and in 4 of 6 runs with typing the application's image question did not end (83 s and longer).
- **A crash of the host's UI after a quiet start.** Without a report the shell printed nothing and both exit codes were 0 (4 runs): the entry points drop Textual's return code. With the report (rule 2) the shell had heard 2 to 17 ms after the crash and showed the error after 18 to 22 ms (hidden) or 0.20 to 0.70 s (on screen); the host was gone after 1.0 to 8.6 s; 29 of 29 runs reported, with exit codes that were not 0; the 16 crashed profiles passed `integrity_check`. Building it found that after a hidden crash Textual's own traceback is printed nowhere, that it prints every frame's local variables, and that Textual keeps the terminal 0.1 to 0.7 s after a crash (5.75 s once).
- **A host that holds updates while hidden before its first show spins.** The full application's host used a whole core until shown (29.0 CPU-s in 28 s, against 6.3 for a host that made its first screen first; 1 run each). Console's Conversations section (`Widgets/Console/console_bounded_section.py`) was laid out 14 lines high, wanted 13, and asked to check again after the next refresh; Textual runs such work without a layout while updates are held, so the check repeated 10 to 16 thousand times a second (4 runs). The UI thread held the interpreter in 82 to 85% of samples, the message pump waited over 30 s on a read of database file sizes, and a 2 s timer came 10 to 46 s late (8 of 8) or not within 62 s (1). It stopped at the first show and did not come back in later hides (5 runs). A hide that begins while a section's height is changing was not tested. The fault is in the application and is not fixed (rule 3).
- **The first show after a hidden start.** With updates held from the start, the first text came 0.9 to 1.8 s after a show asked for at the host's first report (20 runs in two sets), against 0.1 to 1.1 s in the earlier order, where Textual had painted once at the start (5 runs). That second is the rest of the application's own start, not the paint, which took 116 to 218 ms (92 to 328 ms in all): the UI thread was busy for 2.0 to 2.8 s in the 10 s after the first report, and the screen pre-import thread held the interpreter for 0.86 to 0.93 s at a time. With the first screen made while hidden (rule 3; the spike's default since 2026-12-13), a show after the host's "prepared" message had its first text up in 15 to 58 ms in 16 of 18 runs (0.8 and 0.9 s in the other two, which landed on the pre-import), and the host was idle afterwards (0.05 CPU-s in 10 s). A show asked for at the first report gained nothing (1.06 to 2.47 s over 8 runs, against 1.17 to 1.80 s over 9; the two of 2.4 s were on a busier machine). In 35 runs no other program's line reached the screen and the shell read all 447 keys. `textual_image` writes Kitty picture data to the console's stream past Textual's driver; the spike holds such writes until the next show (5 runs). All 83 of the spike's cases passed with this as the default.
- **Other.** Console modes were restored on every cycle, and both programs exited with code 0 from either side; a hidden child that exits resets the console input mode under the shell. Resize was followed in both states with the production driver adapter (TASK-40260). Under `batch_update` layout is frozen while hidden and `call_after_refresh` callbacks still run. The first return after a window resize took about 0.62 s in three ratatui runs; the cause was not found.

**The full application, 2026-12-11.** The real `TldwCli` started through its own entry point under the ratatui shell, in the earlier order (host first), in a new private profile per run, against a loopback stand-in for a llama.cpp server that streamed 400 words in 20 s. `dev` at 647f3e6484, both guards, 51 to 84% CPU from other work.

| Action | Time | Conditions |
| --- | --- | --- |
| Shell to application visible, while a reply streams | median 102 ms, worst 204 ms | 8 switches in 2 runs |
| Application to shell visible, while a reply streams | median 126 ms, worst 388 ms | 9 switches in the same runs |
| Shell to application visible after the reply ended hidden | median 102 ms, worst 312 ms | 7 runs; the reply's last line was on screen 154 to 529 ms after the key |
| Shell to application visible with an approval waiting | 95 to 356 ms | 3 runs; the card was on screen 162 to 471 ms after the key |
| First show after the hidden start | 1.4 to 4.7 s, median 2.2 s | 20 runs |
| Launch until the host attaches | 28 to 45 s; 79 s the first time in a new environment | 19 runs, existing and new profiles; the application's own start, not timed without the shell under the same load |

- **A turn ran to its end with Textual hidden.** The whole reply was saved and was on screen after the return, with no streaming status left.
- **An approval raised while hidden waited.** 30 s later the run had not moved on; after the return the card was answered from the keyboard and the tool ran. The approval timeout was the default, which waits for ever (ADR-314).
- **Hiding Textual removed about a third of the turn's CPU cost.** From typing the prompt to the provider's last word: 11.7 to 15.2 CPU-seconds on screen (mean 13.4) and 7.6 to 9.3 hidden (mean 8.5), 4 runs each. Idle was about 1 per 20 s either way, with one on-screen run at 3.7 right after the warm-up turn.
- **The application's 250 ms report slipped less while hidden during the reply:** at most 362 ms apart hidden (6 runs), against up to 816 ms on screen (4 runs). In the 2.3 to 2.8 s after the reply ended, the hidden runs' gaps were 256 to 798 ms.
- **The spike shell gave no sign of the waiting approval.** Rule 3 requires one.

**The same turn with no terminal UI, 2026-12-11.** The same two prompts went through `MobileChatService`, the engine behind the mobile companion: the real Console controller, store, agent bridge and provider gateway, built as `Web_Server/serve.py` builds them, with no Textual application running. Alternated with hidden and on-screen runs of the full application; 51 to 75% machine CPU.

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

- **Where the on-screen cost goes.** Of the 13.4 CPU-seconds on screen, about 5 is painting, which the hidden hold removes; about 2.2 is the engine; about 6 is work the hidden application still does. That 6 is not exchange capture: with `[console] exchange_capture = false` the hidden runs used no less. Sampled with py-spy, the UI thread used 4.3 to 5.7 CPU-seconds hidden and 7.6 to 9.5 on screen, against under 0.1 with no terminal UI, and 54 to 71% of the hidden UI thread's time was `ChatScreen`'s run poll, a full Console sync from a 0.2 s timer that runs whether or not the screen can be seen.
- **With that poll paused while hidden, the hidden reply cost about what the headless engine's does:** 0.6 to 1.1 CPU-seconds (5 runs), against 3.7 to 5.2 with the poll running (3 runs) and 0.9 and 1.2 with no terminal UI (2 runs), on a machine at 48 to 52%. Every reply was saved and a hidden approval waited. The pause was the spike's, from outside, on one chat and one screen; whatever else reads state the poll keeps current was not covered (rule 5).
- **The headless figure is for the host, not a lower bound.** The headless child still imported Textual (136 modules), because the engine's modules do.
- **A small ratatui client added under a quarter of a CPU-second.** A plain-text Console view drawing the same reply from the headless engine over a loopback channel used 0.00 to 0.22 CPU-seconds (12 runs, median 0.08). Its last line was on screen 77 to 194 ms after the provider's last word, against 413 to 629 ms for Textual on screen; it held 7 MB beside the host's 223 MB, against 476 to 485 MB; and it wrote 21 to 28 KB to the terminal in a session, against 803 to 861 KB (17 to 44% machine CPU). It is not a Console view: no Markdown, cards, session list or scrolling, and its messages were the spike's own.
- **Two waits in the host, not the drawing, set when the first word appears.** The tool-call fence gate (`Agents/agent_stream.py`) holds back the last 11 characters it has received, which held the first word 195 to 202 ms at 20 words a second; Textual pays it too. Whatever reads the store on a timer makes a word wait about half the interval: 252 and 259 ms at 0.5 s, 108 ms at 0.2 s, 32 and 34 ms at 0.05 s. The host's send to the client's drawn frame took 1 to 3 ms. The gate keeps a partial tool-call tag out of the transcript and is not to be dropped for speed. The spike's unchunked provider stand-in added about 0.1 s to every arm's first-word figures until this was found; comparisons between arms stand.
- **PR #3345's projection hands reply text over by a timer and a fetch** (read at `93ef7f783b`, not run). A 0.5 s timer publishes a content-free `console.changed` event; the phone then requests a snapshot at least twice, and the open chat's snapshot carries the last 2,000 characters or 8 KiB of the reply. There are no deltas. On that PR `ConsoleRuntime` is built only from the app object, in two places, and the engine entry point the spike's headless host used is gone.
- **Hiding is not enough.** A flipped route whose hidden Textual screen still followed the turn would pay the hidden cost and the new client's. Rule 5 covers this.

Not tested: a real provider or a real llama.cpp server; several tool calls or chats at once; voice; a finite approval timeout; a hide longer than 30 s during a turn; a hide that begins while a Console section changes height; a hidden screen other than Console and Logs; Linux and macOS; a real terminal window (the steps are in the spike's `HAND_CHECKS.md`, not run), and with it mouse, focus and paste reports at a switch, the screen flash at a switch, Windows Terminal against the classic console host, tmux and SSH; a closed window, a logoff and Ctrl+Break; a second Ctrl+C signal in the full application; a Ctrl+C while the application migrates an older database.

The spike code, its run instructions and one result summary per run are in [`qa/ratatui-terminal-handoff-2026-12-11/`](../../qa/ratatui-terminal-handoff-2026-12-11/README.md).

## Rules

Rules 2 and 3 are accepted for Windows. On Linux and macOS they are provisional until the checks under "Open points" pass there. A part of a rule that names Windows applies only there.

### 1. One host process owns the profile

- **The host is the Python application process.** It alone opens profile databases, reads configuration and credentials, composes services (ADR-250), and runs providers, tools and agents.
- **The ratatui client owns nothing durable.** It opens no profile file, holds no credential and calls no provider. It draws state the host sent and sends commands the host may refuse.
- **One host per profile.** The shell and its host count together as the native execution owner under ADR-244 decision 9. The client never starts a second backend to "help".
- **A relaunch is a second host.** A new shell must not start execution in a new host while an earlier host of the same profile is still in its bounded shutdown (rule 2). ADR-244's execution fence is where that is enforced; its implementation is in PR #3345, not yet on `dev`, so rule 6 gates the shell on the fence or on an interim guard. Without one, `reconcile_orphaned_runs` in the new host could mark the old host's still-running runs as errors when it first opens the run database, and relaunching in the same window is the natural reaction to a lost shell.

### 2. The shell is the parent

- **The Rust shell owns the terminal and spawns the host** as a child on the same terminal.
- **The shell draws before Python has imported anything.** The spike's first shell did not: it drew at the host's first report, which with the full application came 28 to 45 s after launch on 2026-12-11 (a loaded machine) and 15.5 to 22.5 s after it on 2026-12-13. With the shell first, its first frame was up 29 to 119 ms after launch seen from outside, 2.4 to 4.3 ms on its own clock (Evidence). It fills the frame when the host attaches.
- **Until its first show the host leaves the terminal alone (Q8).** It writes nothing to the terminal and reads nothing from it. Today the application does both while it starts: its start log lines go to the terminal, and it asks the terminal whether it has Sixel or the kitty graphics protocol and how large a cell is, and reads the reply itself with the console's input in a mode of its own (`warm_up_image_protocol`, TASK-1660). Under the shell, the shell asks the terminal once, before it spawns the host, and passes the answer on; the host's start lines go to its log only.
- **Terminal use before the first show.** Two existing steps need the terminal before Textual starts: the start-up unlock, which reads the master password with `getpass` from the controlling terminal (`Backup_Recovery/launcher.py::startup_unlock`), and the minimal recovery app (`RecoveryApp`, a second Textual app). Under the shell each asks the shell for the terminal as a show would, and hands it back when done. The shell never reads the password itself, because it holds no credential (rule 1). The recovery restart, which on Windows starts a successor process and exits (`Backup_Recovery/recovery_restart.py`), and the profile-open path, which treats any non-zero child exit as a failure (`recovery_service.py`), do not fit this rule's lifetimes as written; they are designed before the shell is offered (rule 6).
- **What the hidden start needs.**
  - The shell passes the host what the host can no longer find out: the terminal's answer, the terminal's size, and the console modes the session began with. With the shell first the console is in the shell's mode by the time the host starts, and a host that outlived the shell left the console in it (8 of 8 cases) until the shell passed the modes on.
  - The host watches the shell from its own first import, not from its first screen. A shell lost while the host started otherwise leaves the host starting unseen. With the watch, the terminal was back 3 ms to 1.6 s after the shell ended (three runs of the full application); the watch waits when the host's interpreter is busy.
  - While the host starts, a typed Ctrl+C or `q` is a key at the shell. The shell sends a Ctrl+C signal to the console and waits for the host's exit as rule 3 says for a signal (Q7); a second Ctrl+C sends a second signal. On Windows such a signal reaches every program on the console, the host's own children (tools, MCP servers) included, as a Ctrl+C typed before Textual starts does today. It is one event; the inherited "ignore Ctrl+C" flag that rule 3 refuses would instead stay with every program the host starts. A start can then be stopped at every moment. What these two keys do on the starting screen is the shell's choice.
  - A host that ends while it starts has no terminal to print to, so the shell shows the end of the host's log. What the host prints after its first show goes to the same log. That log is a persistent log under ADR-029; where it lives, and what the shell shows when ADR-029 turns file logging off, is open.
  - `textual_image` asks the terminal at import and has no public way to be told the answer. The spike sets its private cache; the product needs a supported way.
  - The quiet start covers Python's `stdout` and `stderr`. A hidden host also keeps back what any code but Textual's driver writes to the console's stream, and writes it at its next show, after Textual has switched to its own screen: `textual_image` writes a Kitty picture to that stream itself the first time the picture is rendered. A library that opens the console itself, or a started program, is not stopped by this.
- **A crash of the host's UI.** After a quiet start the host's traceback cannot go to the terminal, and the application's entry points end with exit code 0 after a UI crash today (`app_entry.py` calls `run()` and drops Textual's return code).
  - The host tells the shell at the crash, with the first line of the error, before it does anything slow. It tells the shell again when Textual has left the terminal and its last byte is written. After that second message the host writes nothing to the terminal.
  - The shell shows the error and reads keys while the host shuts down. It takes the terminal at the second message; if the host was hidden it holds the terminal already and shows the error at the first. It waits for the host's own exit as long as the application's bound allows (120 s), and the bound is not shortened for a crash. A Ctrl+C typed there is sent to the console as a signal, as above, which the host answers by its own rule (rule 3, Q7).
  - When the host has ended, the shell puts the terminal back, prints the error, how the host ended, the end of the host's log and where that log is, and ends with an exit code that is not 0.
  - The host's process ends with an exit code that is not 0 after a UI crash, so that a shell which got no message still reports it. This is a change to the product's entry points.
  - No variable's value goes to the log for it. Textual's own traceback prints the local variables of every frame; in a log file on disk, a key or a message held in a variable would stay. The host writes a plain traceback to the log.
  - Not tried: a host that crashes and never leaves the terminal. The shell would wait for the bound and then end the host.
- **Lifetimes.** Host exit ends the session: the shell restores the terminal and reports the exit code, after showing a crash first (above). Shell loss is parent loss to the host: it gives the terminal back at once and then runs the bounded shutdown it already has, up to the application's bound (120 s by default, so that a write is not cut off), which is not shortened for this. No session continues on either side; what remains of the host after shell loss is that shutdown. Whether a host may keep running with no UI attached is not decided here.
- **How the host learns of shell loss.** The host watches the control channel and the shell's process; an end or an error on the channel is loss. The terminal goes back first and the shutdown runs after it, because the program that started the shell has the console back already. A host whose UI thread is stuck keeps the terminal until the bound ends it.

### 3. Two UIs share the terminal by handoff

- **One reader at a time.** The side that gives up the terminal stops reading input and undoes the terminal modes it set, except processed input (below), before it signals the other side.
- **Shell side.** Take: raw mode, alternate screen, mouse capture, clear. Release: the reverse. After the key that hands over, the shell reads nothing more from the terminal; the host reads what follows, including keys already in the console's buffer (below).
- **Textual side.** Hidden means the guarded hold from "Evidence", both halves: `batch_update()` and a driver that drops writes. Under the shell the host starts hidden. It does not start Textual's driver; it lets Textual lay out and render its first screen with every byte dropped, holds updates once that screen has settled (or at a bound), and tells the shell its screen is ready. A show asked for before then goes ahead with what exists. In the spike a show after that message had its first text up in 15 to 58 ms in 16 of 18 runs; a show asked for at the host's first report took about as long as when updates were held from the start, because that time is the rest of the application's own start (Evidence).
- **Holding updates must not starve the host.** While updates are held Textual runs after-refresh work without a layout, so code that waits for a layout by asking to run again after the next refresh repeats without end. Console's bounded sections do this (their post-refresh reconciliation, ADR-319), and one of them made a hidden host use a whole core and starve its message pump (Evidence). Making the first screen while hidden avoids it at the start only. The section is fixed in the application before the shell is offered (rule 6), with a test that changes a section's height while updates are held, and a check hides every route for 10 s and fails if such a loop runs.
- **Late keys.** Keys that Textual reads after the user asked to return to the shell must never act on a hidden widget. They are forwarded to the shell in the order typed (Q3): the host takes every key from the moment the return is asked for and sends them with its hidden report, and the shell handles them before it reads the terminal. A late key that asks for the Textual UI again sends the keys behind it back to the host.
- **Keys already in the terminal's buffer (Windows).** The console stores a key in the form the input mode of that moment asks for, so a key typed just before a switch can be misread by the side that reads it afterwards. The side that changes the input mode reads what was typed before the change and passes it on in order. In the spike the host does both reads; in the product they belong in the application's Windows driver adapter. Whether Linux and macOS have the same fault is part of their checks.
- **Mode repair.** A hidden host can exit without resuming first, and a child that exits can reset the console's input mode under the shell. So the shell sets its own modes again whenever the host exits, before it shows anything more. When the session ends, whichever side is left puts back the modes the session began with, whoever held the terminal at that moment: the shell those it found at its own start, and the host those the shell passed it (rule 2), not the shell's modes, which are what the host itself finds when it starts.
- **Ctrl+C stays a key (Windows).** Between the two programs nobody reads input. If the console is in its start mode then, Windows sends a Ctrl+C to every program on it as a signal, and both end. So neither side turns processed input back on when it gives up the terminal, and the shell restores the console's start modes once, when the session ends.
- **A Ctrl+C signal is the host's to answer, by the application's own rule (Q7).** A signal that arrives all the same was sent by another program, or typed before the first screen. The host keeps the rule the application already has (`Utils/app_shutdown.py`, TASK-19561): the first signal starts its ordinary exit within its own bound, and a second ends the process at once. The shell does not act on the signal. It ends when the host has (rule 2) and says that a signal had arrived. Before the host's first report the shell waits for that exit as long as the application's bound allows and does not cut it off: the application may be replaying migrations then. Neither side uses the inherited "ignore Ctrl+C" flag, which would reach every program the host starts. Known cost: if a typed Ctrl+C does become a signal, the session ends, and a second one in the same moment ends the host at once. Linux and macOS have their own form of this; it is part of their checks.
- **Work continues while hidden.** A turn that is streaming, an approval that is pending and a run that ends all make progress with Textual hidden. Code on those paths does not wait for a layout pass or for a widget to be mounted. Decisions are retained apart from the view (ADR-336); only a card's own controls wait for mount and layout before they commit (ADR-235), and those exist only on screen.
- **Hidden is not on screen.** While the host is hidden nothing counts as seen: no receipt is acknowledged as rendered, decision clocks do not run (ADR-336 counts them only while the owning card is answerable), and a notice raised while hidden does not time out unseen. The host exposes "hidden" as state that these owners read; today nothing in the application has it.
- **Attention reaches the visible UI.** Pending approvals, run endings and notifications raised while hidden are published to the shell over rule 4's channel, and the shell shows them. This reuses ADR-236's approval and run-status relay, which rule 8 extends to the native host.
- **No handoff where the driver cannot suspend.** Textual's web driver reports `can_suspend` as false, so served mode keeps running Textual alone, as today.
- **The guard is pinned by tests and checked at start.** The hold depends on Textual internals (`WriterThread`, `_batch_count`), and so do the late-key capture and the buffer read (the input thread's parser). Each gets a test; one holds a suspended application through more than 30 hidden repaints and fails if the event loop stalls. They run against the Textual floor ADR-022 sets and the exact pin in `pyproject.toml`. At start the host checks that those internals are present and refuses shell mode if they are not (rule 4).

### 4. One protocol for clients that are not Textual

- **Framing.** The shell and host exchange the envelope, length-prefixed frames, version field and bounds of `Canvas/control_protocol.py`. No second framing is introduced.
- **Console.** The terminal client uses ADR-244's projection, commands with stable IDs, and receipts (`console_remote_*`), with command tickets issued by the host (rule 8). It gets no separate Console vocabulary, and it never replays a command blindly after a reconnect.
- **Reply text does not wait on a timer (Q6).** The host publishes the change event when text is appended to a reply, and the client then fetches the tail of that reply through a read that names its target and has it checked. Events stay without content. It is an addition to ADR-244's projection and serves the phone as well (rule 8). It is not built: the Console slice measures the time from the provider's word to the screen before and after (rule 9).
- **Other destinations.** Each adds typed read models and commands in Python. Their JSON shapes are exported as fixture files that both the Python tests and the Rust tests load, so the two sides cannot drift unnoticed.
- **Version check.** The two sides compare protocol versions when the host attaches. On a mismatch, or when the host refuses shell mode (rule 3), the shell does not attach: it says why, puts the terminal back and ends. The existing entry point still starts Textual alone.
- **The host validates every command** at this boundary as it would any other input: identifiers, sizes, and paths through `path_validation.py`. Permissions, approvals and tool gates stay in the host. The client is never the place where a check happens.
- **Overflow is not a fault.** Events that a newer one replaces may be dropped or merged, and a snapshot then reconciles the view (ADR-244 decision 4). `Canvas/control_protocol.py` today closes the connection when its event queue is full (`event_backpressure`), and rule 2 treats a closed channel as shell loss, so the shell's channel drops and merges instead.
- **Reach.** No other OS account can use the channel. Preferred: handles the host inherits from the shell, so nothing listens. Fallback: loopback with a per-launch secret, as served mode does and as the spike did; another account can connect there but cannot authenticate. The secret authenticates exactly one connection, as `control_protocol.py` does, and is not passed on to programs the host starts, such as tools and MCP servers, because approval answers cross this channel. ADR-029 makes this boundary owner-only for profile files on POSIX and reports it as unverified on Windows; the review checks it on each platform. The choice is made by the first implementation task, with a security review, because this is a new local channel in native mode.
- **Where state lives.** Focus, scroll position and cursor live in the client. State that another client can see stays in the host under its present owner (ADR-033 for screen and handoff state, which is process memory), and what survives a restart stays in SQLite.

### 5. A destination moves in five steps

1. Its application logic is in a service that holds no app (an ADR-250 slice), with tests that drive it with no Textual application.
2. Its protocol surface exists, with fixtures.
3. Its ratatui view exists.
4. Its route is flipped: under the shell, the destination opens in ratatui.
5. Its Textual screen and that screen's tests are deleted, after a soak period and only once rule 6 allows it.

- **One owner per route.** Under the shell a route opens in exactly one UI. Flipping back is the rollback.
- **A flipped route's Textual screen stops following it.** Under the shell that screen is not mounted, or its timers and subscriptions are stopped. In the spike over half of the hidden UI thread's time was Console's 0.2 s run poll, and with it paused the hidden reply cost about what the headless engine's does (Evidence). That poll does more than paint (ADR-231: provider and workspace selection, the agent-runtime gate, roleplay projections, pending persistence, attachment, tabs, attention and fleet state), so Console's step 1 is done only when every effect of the poll other than drawing has an owner off the screen.
- **Order follows readiness.** Logs is first because its window has few effects: it shows, filters and copies log records, starts the bug report, saves its filter and level choice to the configuration file (which its step 1 moves into the host, since the client opens no profile file), and imports nothing from `DB/` (`UI/Logs_Window.py`, 831 lines behind the 105-line screen). Console is second because its seams for a client that is not Textual are designed (ADR-244) and implemented in PR #3345, for the phone's narrower view. No other order is fixed here.

### 6. Opt-in first, and what gates it

- **The shell is opt-in** until the owner makes it the default. Until then the existing entry points start Textual directly, with no shell and no handoff code active.
- **Before the shell is offered to users, even as an opt-in,** five things hold:
  - the Console section that spins under held updates is fixed, and the route check passes (rule 3);
  - the host has the hidden state of rule 3 ("Hidden is not on screen");
  - the start-up unlock and the recovery app work under the shell, and the recovery restart is designed for it (rule 2);
  - a new shell cannot start a second host for a profile while an earlier host is still in its shutdown (rule 1): ADR-244's execution fence, or a guard in the shell or host until the fence lands;
  - on each platform it is offered on, that platform's handoff checks have passed ("Open points").
- **No Textual screen is deleted until three things are true:**
  - a packaging decision is accepted and the shell ships for every supported platform (amending ADR-032), because deletion makes the shell mandatory;
  - the future of served mode for migrated destinations is decided, because served mode cannot use the shell. The owner will decide it before the first deletion and not sooner (Q2);
  - a CI decision covers the Rust code in the required checks. It amends ADR-366, and ADR-103 as well, because any change to the required context must update ADR-103.
- **A continue-or-stop review follows the Console slice.** Everything built before it (services without the app, the ADR-244 transport, the per-action baseline) is useful even if the migration stops there.

### 7. Toolchain

- **Rust, ratatui and crossterm** are adopted for the terminal client only. No Rust enters the host.
- **One top-level directory** holds all Rust code, with the stable toolchain pinned by a `rust-toolchain.toml` and a committed `Cargo.lock`. It enters the repository with the first shell PR (Q5).
- **Crates** must have licences compatible with AGPLv3+, and their notices ship with the distribution (ADR-032).
- **Until the CI decision in rule 6,** a path-filtered job that is not required builds, tests and lints the Rust code, on Windows as well as Linux, because rules 2 and 3 have Windows-only parts. Its path filter includes the shared fixture files and the generated file (rule 4, below), so a Python change to either starts it. In a pull request into `dev`, a Rust-only change does not start the broad Python suites, and still runs the artifact and Ruff preflight and the smoke job, as ADR-366 requires; pull requests into `main` get ADR-366's full qualification either way.
- **Generated, not copied.** Route ids, key bindings and theme tokens the shell needs are generated from their sources (the theme tokens from the TCSS file that holds them, ADR-150) into a file the Rust side reads.

### 8. Amendments to ADR-244 and ADR-236

- **Client set (ADR-244).** A native terminal client joins the phone as a client of the runtime-owned snapshots, events and commands.
- **Native attachment (ADR-244 decision 9).** Decision 9 leaves native discovery and attachment to a later phase. This record allows one attachment only: the shell's own client to the host it started, over rule 4's channel. Discovery of native owners by other clients, and the phone attaching to a native owner, stay in that later phase.
- **Command tickets (ADR-244 decision 6).** Decision 6 has command tickets issued by the server. For the terminal client the host issues them, with the same binding of action, target and epochs and the same expiry and deduplication rules.
- **Prompt events for reply text (ADR-244).** PR #3345's publisher finds changes on a 0.5 s timer. For appended reply text the event is published at the append, and the tail of a reply can be fetched by itself through a target-checked read (rule 4, Q6). Events still carry no content, and overflow is handled as ADR-244 decision 4 says.
- **Native publishing (ADR-236 decision 2).** Decision 2 says native TUI runs never publish. Under the shell, the native host publishes approval rounds, run endings and notifications to its own shell over rule 4's channel. It still publishes nothing to a served parent, and without the shell nothing changes.
- **Headless host.** ADR-244's rejection of a new headless daemon stands: no second runtime, no new scheduler, no new engine. The existing runtime's host may run with its Textual presentation hidden and, once the last screen is deleted, with none. That end state also changes [ADR-036](036-application-service-composition-lifecycle.md) (`TldwCli` remains the composition root), ADR-250's `ConsoleRuntime(self)`, which is built around the app, and ADR-314's rule that a round with no running App settles as cancelled. Those changes are decided before the last screen is deleted, not here.
- **Everything else in ADR-244 and ADR-236 is unchanged,** including the execution fence and exclusive native-or-served execution per profile.

### 9. Speed is measured, and no check is traded for it

- **Baseline first.** Before a route is flipped, the wall-clock time of each user action on its Textual screen is recorded on a named machine.
- **A flipped route must not be slower** on those actions. A regression blocks the flip or is accepted by the owner in writing.
- **No protection is removed to gain time.** A check the Textual screen ran runs in the host after the move.

## Alternatives considered

| Alternative | Reason rejected |
| --- | --- |
| Embed Python inside the Rust binary (PyO3) | Reads of backend state from the render side need the interpreter lock and wait behind backend threads, unless they go through messages, which is this design without process isolation. A Python crash would take down the program that must restore the terminal. Packaging the interpreter with the optional heavy dependencies is harder than spawning the installed one. Reconsider if the purpose is a single binary (Q1). |
| Run Textual in a pseudo-terminal pane inside the shell | Needs a full terminal emulator in the shell and renders everything twice. The spike's own pseudo-terminal harness on Windows 10 delivered mouse reports as key presses. Its one advantage is showing both UIs at once, which the migration does not need. |
| Give the ratatui client its own backend | Breaks the one-owner assumption in `reconcile_orphaned_runs`, and adds a composition root outside the one shared factory ADR-250 gives the existing roots. |
| Make Python the parent and the shell its child | The handoff works this way too, and it avoids what the shell-as-parent order costs: Q8's quiet start and what it needs (rule 2), the crash report, a private `textual_image` cache, and a first show about a second slower when asked for at once. Rejected because a host crash would leave no program to restore the terminal, and the first frame would wait for the host (15.5 to 22.5 s after launch for the full application on 2026-12-13, against 29 to 119 ms with the shell first, both seen from outside). |
| A separate protocol for the terminal client | Two vocabularies for one runtime drift apart, the reason ADR-244 gave against a second engine. |
| Rewrite the UI in one step on a long-lived branch | No value until the end, against a `dev` that changes under it every day. |
| Rewrite the backend in Rust as well | About 1.46 million lines with no measured need. |
| Keep Textual and continue optimising it | The owner chose to pursue ratatui. The spike measured where the on-screen cost goes (13.4 CPU-seconds for a 20 s reply: about 5 painting, about 6 other host work, most of it the Console poll, and about 2.2 the engine), so work on the poll pays either way. Rule 9 and the review after Console are where the choice's results are checked. |

## Consequences

- **Two UI toolkits for the length of the migration.** Contributors to a migrated destination need Rust. No date is given: there is no measured ratio of Rust to Python work until Logs and Console are done.
- **Most of the work is in Python.** Each destination first needs its logic moved out of its screen. That work is already on the roadmap and is worth having on its own.
- **Console depends on PR #3345.** The owner expects it to land in its present form (Q4), so the Console slice waits for it and builds on its `console_remote_*` modules as they are.
- **The Console slice adds to ADR-244's projection:** an event at the moment reply text is appended, and a read of a reply's tail (rule 4, Q6). The phone can use both.
- **The hidden hold, the late-key capture and the buffer read depend on Textual internals.** A Textual upgrade can break them; rule 3's tests and start check are the tripwire.
- **Hidden destinations do not lay out.** A Textual screen that relied on layout while not shown, or that waits for a layout by asking to run again, needs a fix before the shell can hide it (rule 3).
- **Features with no ratatui equivalent yet:** served mode in the browser, custom splash cards written in Python, and user-saved themes. Each needs its own decision before its destination's screen is deleted.
- **A ratatui counterpart to ADR-011 is needed** before a second ratatui destination is built, so that the two toolkits look and behave as one application. The first destination already needs the shared chrome ("Open points").
- **A new local channel exists in native mode.** Rule 4 bounds its reach and requires a review.
- **Crash recovery keeps its state model.** State stays in SQLite under the host, and a lost shell or host is a normal restart boundary. The recovery restart itself needs a design under the shell (rule 2).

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
| Q8 | Found on 2026-12-12 by interrupting the full application's start: before Textual starts, the application writes its start log lines to the terminal, and it asks the terminal which image protocol it has and reads the reply itself, with the console's input in a mode of its own for up to 2 s (`warm_up_image_protocol`, TASK-1660). [Corrected 2026-12-13: the 2 s bounds each read, not the question, which ran 83 s and longer in the spike while keys were typed.] Under rule 2 the shell is drawing and reading by then. May the host touch the terminal before its first show, and if not, who asks the terminal? | No: until its first show the host neither writes to the terminal nor reads from it. The shell asks the terminal once, before it spawns the host, and passes the answer on; the host's start lines go to its log only. This comes from reading the code and from one run in which that question swallowed a typed Ctrl+C. The clash itself was not seen: the spike's shell neither draws nor reads before the host's first report. `textual_image` asks at import and has no public way to be told the answer, so the host side needs a change. | **No; the shell asks** (2026-12-12). Rule 2 says so. Built in the spike on 2026-12-13, where runs with the rule off showed the clash (Evidence). What building it added to rule 2 was accepted with this record on 2026-12-13. |

## Open points

### Gates before the shell is offered

These hold before the shell is offered to users, even as an opt-in (rule 6).

- **The spin (built).** The Console section fix with its test (TASK-47241), and the check that hides every route (rule 3; TASK-55037, `Tests/ProductionApp/test_hidden_host_routes.py`, run with `--run-slow`). Two more loops in Console's right rail were found while building and reviewing the check, and fixed with it. One ran at a single terminal height, which a test of the rail pins: the check itself tries four sizes. It enters each route in its opening state; open dialogs, changing content, and loops in workers or made of messages are not covered. It has no CI run of its own, so it is run by hand before the shell is offered.
- **The hidden state** of rule 3.
- **Terminal use before the first show:** the start-up unlock and the recovery app under the shell, and a design for the recovery restart (rule 2).
- **No second host during a shutdown:** ADR-244's execution fence, or an interim guard (rule 1).
- **Windows:** the by-hand steps in a real terminal window (the spike's `HAND_CHECKS.md`, written 2026-12-12, not run): mouse, focus and paste reports at a switch, the screen flash at a switch, ending either process and a Ctrl+C at a switch, a closed window, a logoff and Ctrl+Break, in Windows Terminal and in the classic console host.
- **Linux and macOS:** everything rules 2 and 3 say, plus what Windows does not have: job-control signals (Ctrl+Z, `SIGTSTP` and `SIGCONT`) reaching both programs; `SIGHUP` when the terminal closes; `SIGWINCH` reaching both; a mode restore by a process no longer in the terminal's foreground process group (`tcsetattr` then stops it with `SIGTTOU` or fails); an escape sequence split between two readers of one byte stream; a terminal's reply to a query landing at the other reader; kitty keyboard flags left set; whether a key typed at a switch can change form; tmux and SSH.

### Open decisions

- Whether a host may keep running with no UI attached (rule 2).
- Where the host's log lives, and what the shell shows when ADR-029 turns file logging off (rule 2).
- Whether the shell shows a crashed host's local variables on the terminal, as Textual does today (rule 2).
- Whether the shell keeps its own screen up after the key until the host's first screen is made (rule 3).
- A supported way to tell `textual_image` the terminal's answer (rule 2).
- The channel's transport, with its security review (rule 4).
- What Console must match before its route flips. ADR-244's projection was scoped for phone supervision and leaves out drafts, attachments, prefill and staged RAG, while rule 5 gives a route one owner.
- Before the first flip: who owns the current route (ADR-033's canonical tab and `PendingHandoffStore`), the shared chrome every screen composes (navigation bar, header, footer, global keys), and dialogs a hidden host raises at its start, such as the first-run wizard.
- How an opt-in user gets the shell's binary, and how the shell finds the interpreter (rule 6).
- In the application: the UI thread's work after the first screen is mounted, and the long holds of the screen pre-import, which decide how soon after its first report a first show can be fast. Proposed as a task of its own on 2026-12-13.
- The 0.62 s first return after a resize, whose cause was not found.

### Done

- Q1 to Q8 answered on 2026-12-11 and 2026-12-12.
- Built and run in the spike on Windows under a pseudo-terminal (2026-12-11 to 2026-12-13): a streamed turn and a pending approval across a hide in the full application, late-key forwarding, the buffer read at a switch, rule 2's lifetimes and the nine kill cases, Ctrl+C at a switch, the Ctrl+C signal rule, a Ctrl+C during the start, the shell on screen first, the crash report, and the first screen made while hidden.
- Reviewed and accepted on 2026-12-13 ("Acceptance").

### The number

385 is provisional. It is re-verified against `origin/dev` and every open branch at merge. On 2026-12-13 the highest number on `dev` was 382, and two open branches already used 385: `codex/portable-sync-background-20261211` (which holds 383 to 389) and `codex/llamacpp-lab-profiles`.

## Links

- [ADR-244](244-shared-console-ownership-and-mobile-supervision.md): shared Console ownership and mobile supervision.
- [ADR-250](250-application-services-bundle.md): application services bundle.
- [ADR-234](234-served-mobile-companion-surface.md) and [ADR-236](236-served-desktop-approval-relay.md): the mobile surface and the approval relay.
- [ADR-231](231-console-polling-and-full-state-reconciliation.md): the Console poll. [ADR-336](336-console-turn-lifetime-and-navigation-boundary.md): decisions retained apart from the view.
- `Docs/Architecture/layer-map.md`, `app-shell.md`, `web-server.md`, `console.md`.
- `Docs/QA/architecture-review-2026-10-25/report.md`, findings F1 to F4.
- [Spike evidence](../../qa/ratatui-terminal-handoff-2026-12-11/README.md).
