---
id: TASK-46013
title: Design the ratatui terminal client boundary and the terminal handoff with Textual
status: In Progress
assignee:
- '@claude'
created_date: 2026-12-11 15:43
updated_date: 2026-12-12 22:00
labels:
- architecture
- design
- ratatui
dependencies: []
documentation:
- backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md
- qa/ratatui-terminal-handoff-2026-12-11/README.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On 2026-12-11 the owner asked to split the UI from the backend so that the UI can move from Textual to ratatui one destination at a time.

Before any destination moves, the project needs one recorded decision on four things: which process owns the profile and all execution, how two UIs share one terminal while both exist, which protocol the new client speaks, and what must be true before a Textual screen is deleted. Without that record each migrated destination would settle those questions on its own, and the single-owner rule for agent runs (ADR-244) could be broken by a second backend.

This task covers the decision and its evidence only. It builds no part of the client.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A proposed ADR records the single host process, the shell as parent, the terminal handoff rules, the reuse of the existing control framing and of ADR-244's Console commands, the conditions that block deleting a Textual screen, and the alternatives rejected.
- [x] #2 The terminal-handoff spike's code and per-run results are in the repository with local paths removed, and the ADR links them.
- [x] #3 The owner's answers to the ADR's six questions are recorded in the ADR.
- [x] #4 The handoff is verified with the full application across a streaming turn and a pending approval while Textual is hidden, and the result is recorded.
- [ ] #5 The handoff is verified on Linux, and the result is recorded.
- [ ] #6 Mouse input, paste and a kill of each process in the middle of a switch are checked in a hand-driven terminal window, and the terminal is usable afterwards.
- [ ] #7 The owner has accepted or rejected the ADR, and its status line and README index row say which.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md
Reason: a new client process, a new toolchain and an amendment to ADR-244's client set.

1. Survey the presentation layer and the existing seams for a client that is not Textual (done).
2. Run a terminal-handoff spike on Windows with a stand-in shell, then with a real ratatui shell (done).
3. Draft the ADR from the survey, ADR-244, ADR-250 and the spike (done).
4. Commit the ADR and the spike on a branch and open a draft pull request (criteria 1 and 2).
5. Record the owner's answers to Q1 to Q5 (criterion 3).
6. Run the remaining handoff checks: the full application with a live turn, Linux, and the hand-driven checks (criteria 4 to 6).
7. Put the ADR to the owner for acceptance and re-verify its number at merge time (criterion 7).
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Progress on 2026-12-11, branch `docs/ratatui-terminal-client-adr` from `dev` 647f3e6484.

- **ADR-385 drafted, status Proposed.** Its number is provisional: `dev`'s highest was 375 and open branches claimed up to 382 that day.
- **Spike committed under `qa/ratatui-terminal-handoff-2026-12-11/`:** the ratatui shell (`shell-rs/`), the Python stand-in, the Textual mixin, both children, the pseudo-terminal harness and 18 result summaries. Local paths in the results are replaced by placeholders. The built binary and raw per-run logs are not committed.
- **Verified, Windows 10 19045, Python 3.12.10, Textual 8.2.8, ratatui 0.30.2, under a pseudo-terminal:** no lost keys (600 of 600 per full run), console modes restored on every cycle, resize followed in both states, clean exits from either side, and a 180 s hidden hold. Shell to Textual took 17 to 25 ms and the return 120 to 121 ms (medians, production parts, 54 to 89% CPU). An unguarded held `App.suspend()` froze the event loop after 0.5 s.
- **Criterion 4, the same day:** the real `TldwCli` ran under the ratatui shell in a new private profile per run, against a loopback stand-in for a llama.cpp server (`child_full.py`, `stub_provider.py`, `live_turn.py`; 14 result summaries, `results/live-*.json`). A 20 s streamed reply survived 8 round trips to the shell (median 102 ms to the app, 126 ms to the shell) and ended while hidden; the whole reply was saved and on screen after the return. An approval raised while hidden waited 30 s, was allowed from the keyboard after the return, and its note was saved. Hidden for a whole reply, the app used about 8 CPU-seconds against about 12 on screen. Limits: Windows, a pseudo-terminal, one stand-in provider, the default approval timeout (none), 51 to 84% CPU from other work.
- **The floor, the same day:** the same turn through the app's headless Console engine (`MobileChatService`; `child_headless.py`, `floor_turn.py`, four runs) cost 2.0 to 2.4 CPU-seconds, against 7.6 to 9.3 with Textual hidden and 11.7 to 15.2 on screen (four runs each, two of each alternated with the headless runs; ten more result summaries). The second send reached the provider in 0.6 to 0.8 s against 1.6 to 3.0 s, and the engine was ready 16 to 18 s after launch against 30 to 45 s. Exchange capture is not the difference (hidden with capture off: 9.4 and 9.9). A ratatui client's own cost is not measured. ADR-385 gained an Evidence block, a line in rule 5 (a flipped route's Textual screen stops following it) and a new Q1 recommendation.
- **Where the hidden cost goes, the same day:** thirteen more runs (`profile_window.py`, `stack_summary.py`; `results/live-phases-*.json`, `results/live-pyspy-*.json`, `results/profile-*.json`). During the 20 s reply the UI thread used 4.3 to 5.7 CPU-seconds hidden and 7.6 to 9.5 on screen, against under 0.1 headless; other threads used 1.3 to 2.4 in every arm. py-spy put 54 to 71% of the hidden UI thread's time in `ChatScreen`'s run poll (a full Console sync every 0.2 s while run work is live, hidden or not); on screen Textual's screen update added 3.4 to 3.5. ADR-385's Evidence and rule 5 say so. An in-process sampler was tried first and dropped: it either missed half of the UI thread's work or tripled the application's CPU.
- **The poll paused, the same day:** fourteen more runs (`HANDOFF_PAUSE_POLL=1` in `child_full.py`, which pauses the poll's Textual timer while hidden and runs one tick at the return; `results/live-paused-*.json`, `live-unpaused-*.json`, `live-pfloor-*.json`). In that batch the hidden 20 s reply cost 0.6 to 1.1 CPU-seconds paused (5 runs), 3.7 to 5.2 with the poll running (3 runs) and 0.9 and 1.2 headless (2 runs); 0 poll ticks against 99 to 100. Every run saved the whole reply, including one quit while hidden and never shown again; an approval raised while hidden was answered after the return; coming and going during a reply worked. The reply's last line was on screen 0.26 to 0.38 s after the return key against 0.13 to 0.20 s. The pause is the spike's, not a product change; several chats at once and other readers of the poll's state were not covered. ADR-385's Evidence, rule 5 and Q1 say so.
- **A ratatui client, the same day:** a small ratatui Console view (`shell-rs/src/console.rs`) drew the same reply from the headless engine (`child_host.py`) over a loopback channel, alternated with Textual on screen and headless runs at 17 to 44% machine CPU. For the 20 s reply the client process used 0.00 to 0.22 CPU-seconds (12 runs, median 0.08) and its host 0.56 to 1.03, against 0.50 to 0.86 headless (3 runs) and 3.98 to 6.91 for Textual on screen (4 runs). Last line on screen 77 to 194 ms after the provider's last word against 413 to 629 ms; first word 309 to 778 ms against 405 to 569 ms, nearly all of it before the host sent the words. The client is plain text with the spike's own messages, so a real Console view will cost more. README section "A ratatui client drawing the same reply"; ADR-385 Evidence and Q1 updated.
- **The first word traced, the same day:** `child_host.py --trace` followed each word through the host. The tool-call fence gate holds back the last 11 characters it has received (first word 195 to 202 ms at 20 words a second, a word about 0.1 s), and whatever shows the reply reads the store on a timer (a word waits about half the interval: 252 and 259 ms at 0.5 s, 32 and 34 ms at 0.05 s); host to drawn frame 1 to 3 ms. The spike's provider stand-in had made every earlier first-word figure about 0.1 s too high in every arm: its stream was not chunked and the app's `requests` read then waits for 512 bytes. With a chunked stand-in and a 0.05 s scan the first word was on screen in 229 to 278 ms. One traced run failed with the machine at about 90% CPU from other sessions' tests. README section "Where the first word waits"; ADR-385 Evidence corrected and Q6 added (push or poll for the Console slice's feed).
- **PR 3345's projection read, the same day (head `93ef7f783b`; not run):** it hands reply text over by a 0.5 s timer in the application's process that publishes a `console.changed` event with no text, after which the client requests a snapshot whose `latest_message` is the last 2,000 characters or 8 KiB of the reply. No deltas; the engine is built only from the application object, so the spike's headless host has no counterpart there. As written a terminal client on it would show text later than Textual does now. ADR-385 Evidence has both points and Q6 now gives two ways to drop the timer without putting content in events. README section "How PR 3345's projection delivers reply text".
- **Q6 answered by the owner, 2026-12-11:** event, then fetch. The change event is sent when reply text is appended, and the client fetches the tail of the reply through a target-checked read; events stay without content. ADR-385's question table now has an answer column (Q1 to Q5 open), and rules 4 and 8 and Consequences state the choice. Not built. Criterion 3 stays open until the other five are answered.
- **Q1 to Q5 answered by the owner, 2026-12-11:** Q1 the purpose is latency and CPU; Q2 served mode for deleted screens is decided before the first deletion, not now; Q3 late keys are forwarded in order (to be built: the spike proved only dropping); Q4 PR 3345 lands as it is; Q5 Rust enters with the first shell PR. ADR-385's table, Context, rules 3, 6 and 7 and Consequences carry them. Criterion 3 is met; 5, 6 and 7 remain.
- **Late-key forwarding built, 2026-12-12 (Q3's answer):** the host takes every key from the moment the return is asked for, waits for the ones Textual's input thread had already read (a marker sent by the same route, 2 s limit), and sends them with its hidden report; the shell handles them before it reads the console, and gives back the keys behind a late `l` (`handoff_child.py`, `shell-rs/src/main.rs`, `shell_stub.py`; scenario `latekeys` with `child_late.py`, scenario `lateenter` in `live_turn.py`; 23 more result summaries). Two runs of 40 cycles: 420 late keys at the ratatui shell complete and in order each time, none on the Textual UI; with Textual's own behaviour 38 of 100 acted on the hidden UI. In the full application a late Enter with a draft in the composer sent it to the provider from the hidden app without forwarding, and sent nothing with it (2 of 2). The return took 119 to 126 ms with forwarding against 112 to 119 ms without (ten alternated runs of 20 cycles, 49 to 89% CPU).
- **A fault found on the way, and fixed in the spike:** the Windows console stores a key in the form the input mode of that moment asks for, so an arrow, Enter, Tab or Ctrl+A typed at a switch could be misread or lost by the side that read it afterwards (an arrow behind the shell's `l` reached Textual as `ctrl+@` 2 of 6 times on a quiet machine and 12 of 12 with every core busy). The host now reads what is in the console's buffer whenever it changes the input mode: 30 of 30 correct each way in five runs, two of them under added load. A lone late Escape, which Textual's parser held and never reported, is recovered too (15 of 15). ADR-385 Evidence and rule 3 say so; rule 3 gained a bullet on keys in the terminal's buffer, which the owner has not reviewed.
- **Limits of the late-key work:** Windows under a pseudo-terminal; keys only (mouse, focus and paste reports at a switch, Alt combinations and a real keyboard were not tried); it leans on Textual internals (the input thread's parser), so a product version needs its own test in the Windows driver adapter. One control run was set up wrongly and is not kept.
- **By-hand steps written, 2026-12-12 (criterion 6, not run):** `HAND_CHECKS.md` in the spike folder covers the look of a switch, a real keyboard, mouse, paste, focus, resize and nine kill cases, with a helper (`hand_check.py`) that starts a run with key logs, shows which program read each key, and ends one process at once or timed into a switch. The documented commands and the helper were tried under the pseudo-terminal (`hand_check_pty.py`), not in a window.
- **Two faults found while trying the helper, fixed in the spike on 2026-12-12 (pseudo-terminal only):** (1) ADR-385 rule 2's lifetimes were not built: of nine kill cases only the host ending while the shell is on screen was cleaned up. Now the shell ends the session and puts the terminal back whenever the host ends, and the host watches the shell (control channel and process), puts the terminal back first and then shuts down within a bound. All nine cases and four test cases were clean in three runs each (`results/hand-pty-tf*-kill-*.json`): shell gone 8 to 28 ms after the host; terminal back 0.3 to 0.6 ms (hidden) or 29 to 77 ms (on screen) after the host noticed. The full application, shell ended while a reply streamed: terminal back 0.9 to 1.0 ms (hidden) and 36 to 105 ms (on screen) after noticing, host gone 408 to 663 ms after the shell (`results/live-shellloss-*.json`). (2) A Ctrl+C typed between the two programs on the way to the shell ended both. Now the shell keeps processed input off between the programs and both programs handle the signal: 800 of 800 Ctrl+C read as keys by the shell in 20 flooded switches and 400 of 400 by Textual, no signal at either (`results/hand-pty-fix*-ctrlc-*.json`, `hand-pty-tf1-ctrlc-*.json`). Product code is unchanged. The wording this added to ADR-385 rules 2 and 3 is not yet reviewed by the owner. The Python stand-in shell has neither fix. Criterion 6 still needs the hand-driven run.
- **A Ctrl+C signal under the shell: the owner chose the application's own rule (2026-12-12, ADR-385 Q7).** The spike's host had counted and ignored the signal. It now keeps the handler the application installs (graceful exit; a second signal ends it at once, TASK-19561), with a stand-in of the same rule for the minimal children, and the shell waits for the host's own exit before the first screen instead of ending the host with a kill. A signal sent on purpose ended the session with the terminal put back in 12 of 12 minimal runs (shell gone 74 to 122 ms hidden, 120 to 300 ms on screen) and in 4 of 4 full-application runs while a reply streamed (host gone 482 to 584 ms, the words received so far saved). Flooded with Ctrl+C at switches, the full application and the minimal child read 1,200 of 1,200 as keys with no signal; with the start mode put back between the programs (control) a signal arrived in the first switch in 4 of 4 runs and ended the session, twice by the rule's immediate exit. `hand_check.py signal` sends the signal, and `HAND_CHECKS.md` part 7 has the by-hand cases (`results/hand-pty-sg*`, `live-sigint-*`, `live-ctrlcflood-*`). Not run: a second signal, or one before the first screen, in the full application.
- **Costs the full application showed:** the first show after the hidden start took 1.4 to 4.7 s (the Console's first paint), and the shell's first frame came 28 to 45 s after launch because the spike shell waits for the host. Both are written into ADR-385 rules 2 and 3.
- **Fixed in passing:** `child_prod.py` put `qa/` on `sys.path` instead of the repository root after the spike moved into `qa/`.
- **Not verified:** criteria 5 and 6.
- **Found while drafting:** ADR-244's implementation is PR #3345, open and in conflict with `dev` that day. Its `console_remote_*` modules are the Console protocol ADR-385 reuses, so the Console slice depends on it (ADR-385, Q4).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
