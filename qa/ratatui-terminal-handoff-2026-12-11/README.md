# Terminal-handoff spike for a ratatui shell beside Textual (2026-12-11)

Evidence for [ADR-385](../../backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md).

Question: can a ratatui shell and the Textual UI share one terminal by trading
it back and forth, with the Textual process still running while hidden?

Answer on Windows: yes, if the held `App.suspend()` is guarded (see
`handoff_child.py::_hold_hidden`). Without the guard the Textual app freezes.
The real application kept a streamed reply and a pending approval going while
hidden ([below](#the-full-application-with-a-live-turn)). The same turn with
no terminal UI at all cost about a sixth of the CPU it cost on screen
([the floor](#the-same-turn-with-no-terminal-ui)). During a hidden reply over
half of the UI thread's time went to the Console screen's own 0.2 s sync,
which runs whether or not the screen is shown
([the profile](#where-the-hidden-applications-cpu-goes)). With that sync paused
while hidden, the hidden reply cost about what the headless engine's does
([the paused runs](#a-hidden-turn-with-the-console-poll-paused)). A small
ratatui client drawing the same reply from the headless engine used 0.00 to
0.22 CPU-seconds of its own for it
([the client](#a-ratatui-client-drawing-the-same-reply)). The first word is
no sooner with it: a tool-call fence gate in the engine holds back the last
11 characters of a reply, and whatever shows the reply reads it on a timer
([the trace](#where-the-first-word-waits)). The projection ADR-385 gives the
terminal client has a 0.5 s timer of its own
([PR 3345, read not run](#how-pr-3345s-projection-delivers-reply-text)).
Keys typed just after the return key are forwarded to the shell in order, and
arrows, Enter and Escape typed at a switch, which either side could misread,
now arrive as typed
([late keys](#late-keys-forwarded-to-the-shell)).
Ending either process was cleaned up in one case of nine. With ADR-385's
rule that neither side outlives the other built into the shell and the host,
all nine are: the shell is gone 8 to 28 ms after the host,
and when the shell goes the host has put the terminal back 0.3 to 0.6
ms (hidden) or 29 to 77 ms (on screen) after it notices, before its
shutdown ([ending either process](#ending-either-process)). A Ctrl+C typed in
the few milliseconds between the two programs on the way to the shell ended
both. With processed input kept off between them it arrives as a key, 800 of
800 ([Ctrl+C at a switch](#ctrlc-at-a-switch)). A Ctrl+C that reaches the host
as a signal all the same is answered by the application's own rule, the
owner's decision: sent on purpose while a reply streamed, the full
application was gone 482 to 584 ms later and the terminal was back
([a Ctrl+C signal](#a-ctrlc-signal-the-applications-own-rule)). A Ctrl+C
before the first screen of the full application ended the start in 10 of 13
runs, 0.4 to 9.7 s later, by the host's own exit each time, and each
profile started again afterwards; in the other 3 it was read as a key and
the start went on
([before the first screen](#before-the-first-screen-in-the-full-application)).
With the shell on screen first, as the owner then decided (ADR-385 Q8), its
first frame is up 3 ms after it starts, where it used to come with the
host's first report 16 to 22 s later. Nothing but the shell reached the
terminal before the application's first show, and all 13 interrupted starts
stopped. The application's first text then comes about a second later
when its first show is asked for at once
([the shell on screen first](#the-shell-on-screen-first)). That second is
the rest of the application's own start, not the first paint. Tracing it
found that a host hidden at its start uses one whole core until it is
first shown, in either order: a Console section checks its size 10 to 16
thousand times a second while updates are held, and the application's
start-up work stands still meanwhile
([a host hidden at its start spins](#a-host-hidden-at-its-start-spins)).
A host that makes its first screen while hidden does not spin and shows
that screen in 15 to 58 ms once it is made, 2.3 to 5.2 s after its first
report; asked at once it is no sooner than before. That is the spike's
default for a start with the shell first since 2026-12-13, the owner's
choice
([the first show](#the-first-show-after-a-quiet-start)).
All of this was built and run under the pseudo-terminal on 2026-12-12 and
2026-12-13. Steps for checking the handoff
by hand in a real terminal window are in [HAND_CHECKS.md](HAND_CHECKS.md);
they have not been run.

Environment: Windows 10 19045, Python 3.12.10, Textual 8.2.8, Rust 1.100.1,
ratatui 0.30.2, crossterm 0.29.0, driven through a pseudo-terminal
(pywinpty 3.1.2, pyte 0.8.2). Other work kept the machine at 11 to 100% CPU; each section says what it was.
The runs in the next two sections never started the Chatbook application; the
[section after them](#the-full-application-with-a-live-turn) does.

## Times per action

Production parts as the child, 20 cycles per run, shells alternated
(`ab-stub-1`, `ab-rust-1`, `ab-stub-2`, `ab-rust-2`), 54 to 89% CPU:

| Action | ratatui median | ratatui worst | Stand-in median | Stand-in worst |
| --- | --- | --- | --- | --- |
| Shell to Textual UI visible | 17 to 25 ms | 50 ms | 17 to 24 ms | 471 ms |
| Textual UI to shell visible | 120 to 121 ms | 620 ms | 109 to 111 ms | 949 ms |
| Launch to first shell frame | 4.1 to 4.5 s | | 4.4 to 6.1 s | |

At 99% CPU (`rs-prod-full`, 30 cycles) the two medians were 54 ms and 232 ms,
with a 2.2 s worst case. About 110 ms of every return is Textual's Windows
input thread, which polls every 100 ms and is joined on suspend. Both shells
wait for the Python child before they draw, so the launch time is the child's
start time.

## What the runs show

| Run | Shell | Child | Result |
| --- | --- | --- | --- |
| `freeze-none` | stand-in | minimal | Unguarded hold: the event loop stopped for good after 10 ticks (0.5 s) with 29 writes queued, blocked in `WriterThread.write`. |
| `main-batch-2` | stand-in | minimal | `batch_update` alone: passes, but one write still reached the stopped queue. |
| `main-driver-2` | stand-in | minimal | Write-dropping driver alone: passes, but 1,181 writes were rendered and dropped in 20 s. |
| `long-both` | stand-in | minimal | Both guards, 180 s hidden: 3,390 of 3,600 ticks, memory 42.2 to 44.7 MB. |
| `swallow` | stand-in | minimal | Late keys dropped on the Textual side: 50 dropped, none lost elsewhere. |
| `quit-direct`, `quitleg` | stand-in | minimal | Clean exit from the shell while hidden, and from Textual. |
| `prod-full` | stand-in | production parts | 30 cycles, 530 keys sent and received, resize followed in both states. |
| `min-final` | stand-in | minimal | Re-check after a refactor, at about 95% CPU. |
| `rs-min-short`, `rs-min-full` | ratatui | minimal | 600 keys sent and received; keys typed after the handoff key reach Textual (50 of 50). |
| `rs-prod-full` | ratatui | production parts | The same checks at 99% CPU. |
| `rs-quit-direct`, `rs-quitleg` | ratatui | minimal | Clean exits. A hidden child that exits resets the console input mode under the shell. |

In every full run: no Textual output reached the terminal while the shell
owned it, the console modes the shell found on each return equalled the ones
it had released, and both programs exited with code 0 with the original modes
restored.

Two things to know when reading `results/`:

- In every run made before forwarding was built (all but `late-*`, `ab-late-*`
  and `live-lateenter-*`), keys typed right after the return key (`ctrl+b`)
  reach the hidden Textual UI (`legacy_keys_while_suspended`): Textual's
  input thread has already read them. In a forwarding run that counter says
  how many were read late, and `late_keys_forwarded` how many went to the
  shell.
- The first return after a window resize took about 0.62 s in all three
  ratatui runs examined, and one of two stand-in A/B runs had a 0.95 s return
  at another point. The cause was not found.

## The full application with a live turn

The real `TldwCli`, started through the app's own `python -m tldw_chatbook.app`
entry with the handoff mixin on top (`child_full.py`), under the ratatui shell,
in a pseudo-terminal of 120 by 40. Each run used a new private profile. The
provider was a loopback stand-in for a llama.cpp server (`stub_provider.py`)
that streams 400 words at 20 a second. `dev` at 647f3e6484, both guards on.
Other work kept the machine at 51 to 84% CPU.

### Times per action

| Action | Time | Runs |
| --- | --- | --- |
| Shell to app visible, while a reply streams | median 102 ms (71 to 204) | 8 switches in `stream-1`, `stream-2` |
| App to shell visible, while a reply streams | median 126 ms (43 to 388) | 9 switches, same runs |
| App to shell visible, no reply streaming | median 133 ms (64 to 350) | 16 switches, all runs |
| Shell to app visible after the reply ended hidden | median 102 ms (62 to 312); the reply's last line was on screen 154 to 529 ms after the key (median 220) | `hidden-1` to `hidden-4`, `hidden-nocap-1`, `hidden-nocap-2`, `stream-2` |
| Shell to app visible with an approval waiting | 95 to 356 ms; the card was on screen 162 to 471 ms after the key | `card-1`, `approve-1`, `approve-2` |
| First show after the hidden start | 1.4 to 4.7 s (median 2.2 s) | 20 runs |
| Launch until the shell draws, new profile | 30 to 45 s (median 42 s); 79 s the first time in a new environment | 17 runs |
| Launch until the shell draws, existing profile | 28.4 s, 28.6 s | `boot2-1`, `boot2-2` |

The launch time is the application's own start, before the handoff does
anything: 11 to 17 s to import it and load configuration, then 14 to 28 s
until it is mounted (22 s and 52 s in the first run). The plain application
was not timed under the same load,
so these runs do not say whether the shell adds to it. The first show is slow
because the Console is drawn for the first time then. [Corrected 2026-12-13:
it is not the paint, see "The first show after a quiet start".]

### What the runs show

| Run | What happened |
| --- | --- |
| `visible-1` to `visible-4` | Control: the app stayed on screen for the whole reply. It used 13.0, 11.7, 15.2 and 13.9 CPU-seconds, and its 250 ms report was up to 816 ms apart. |
| `hidden-1` to `hidden-4` | The app was hidden for the whole reply and for 2.3 to 2.8 s after it. It used 7.6, 8.3, 8.7 and 9.3 CPU-seconds; during the reply its report was at most 362 ms apart. On return the whole reply was there. |
| `hidden-nocap-1`, `hidden-nocap-2` | The same with `[console] exchange_capture = false`: 9.4 and 9.9 CPU-seconds. The profile's trace tables held no call or event, so the setting was in force. |
| `stream-1`, `stream-2` | The app came and went while the reply streamed (5 and 3 round trips). In `stream-2` the reply then ended while hidden. 12.9 and 12.7 CPU-seconds. |
| `approve-2` | The user left for the shell before the tool call arrived. The approval waited 30 s with the app hidden and the run did not move on. After the return the card was on screen; Alt+A, Tab, Tab, Enter allowed the call, the provider received the tool result 1.4 s later, and the note was in the profile's database. |
| `approve-1` | Same, up to the card (30 s waiting, card on screen 471 ms after the key). The driver then looked for the wrong button id and stopped; that is a fault in `live_turn.py`, fixed before `approve-2`. |
| `card-1` | The card was raised with the app on screen, the app was hidden for 5 s, and the session was then quit from the shell with the approval still waiting. Both programs exited with code 0. |
| `idle-1`, `idle-2` | No turn running, 20 s each: 0.7 to 1.2 CPU-seconds on screen and 0.9 to 1.1 hidden, plus one 3.7 on screen right after the warm-up turn. |
| `look-1`, `boot2-1`, `boot2-2` | One short turn with no handoff during it; the last two on a profile an earlier run had made. |

In every streamed run the provider's whole reply (1,909 characters, last line
included) was saved in the profile's database, the final screen showed its
last line and no "Streaming" status, and both programs exited with code 0
with the console modes restored.

What this adds to the findings above:

- **A turn does not need the Textual UI on screen.** The reply was read to
  its end and saved while hidden, and an approval raised while hidden was
  still waiting 30 s later.
- **Hiding the UI removed about a third of the turn's CPU cost, not most of
  it.** 11.7 to 15.2 CPU-seconds on screen (mean 13.4) against 7.6 to 9.3
  hidden (mean 8.5), for the same 20 s reply, four runs a side; idle is about
  1. Other load was 61 to 73% on screen and 51 to 68% hidden.
  [The floor](#the-same-turn-with-no-terminal-ui) splits what remains.
- **Nothing was drawn while hidden.** With both guards no write was even
  attempted in any hidden stretch.
- **The shell knows nothing about a waiting approval.** The spike shell shows
  no sign of one; the user finds the card only on return.

The stand-in paces the reply itself, so these runs cannot show whether a
hidden app reads a provider faster or slower. The CPU figures cover the time
from typing the prompt to the provider's last word, so they include the send
(1.6 to 6.0 s from Enter to the provider's request, on screen in every run).

## The same turn with no terminal UI

The floor: what the turn costs when no Textual application runs at all.
`child_headless.py` builds `MobileChatService`, the engine behind the mobile
companion (ADR-234), the way `Web_Server/serve.py` does: the real Console
controller, store, agent bridge and provider gateway. `floor_turn.py` sends
it the same two prompts (a short warm-up, then the 400-word reply) against
the same stand-in and measures the same window, from handing the prompt over
to the provider's last word. There is no pseudo-terminal and no shell. Each
run used a new private profile. The runs alternated with `hidden-3`,
`visible-3`, `hidden-4`, `visible-4` and the two `hidden-nocap` runs; the
machine was at 51 to 75% CPU. The tables also count the earlier `hidden` and
`visible` runs.

### Times per action

| Action | No terminal UI (`floor-1` to `floor-4`) | Textual application |
| --- | --- | --- |
| First send until the request reaches the provider | 3.6 to 4.5 s | 4.0 to 7.4 s (17 runs) |
| Second send until the request reaches the provider | 0.59, 0.70, 0.82, 0.76 s | 1.6 to 3.0 s, median 2.3 s (10 runs) |
| Provider's last word until the turn is finished | 205 to 260 ms, until the engine reports the run complete | 630 to 1,153 ms, until the last line is on screen (4 on-screen runs) |
| Launch until ready for a turn, new profile | 15.9, 17.9, 18.0, 17.9 s | 30 to 45 s (17 runs) |

The Textual sends were typed with the app on screen in every run, and are
timed from the Enter key through the pseudo-terminal; the headless sends are
timed from the command line written to the child.

### What it costs

| Cost | No terminal UI | Textual hidden | Textual on screen |
| --- | --- | --- | --- |
| CPU-seconds for the 20 s reply | 2.0, 2.4, 2.4, 2.0 | 7.6, 8.3, 8.7, 9.3; with capture off 9.4, 9.9 | 13.0, 11.7, 15.2, 13.9 |
| CPU-seconds for 20 s with no turn | 0.02, 0.00, 0.00, 0.00 | 0.9 to 1.1 | 0.7 to 1.2 |
| Resident memory after the turn | 222 to 224 MB | 455 to 478 MB | 455 to 487 MB |
| Machine CPU in use during the reply | 57 to 75% | 51 to 69% | 61 to 73% |

In every headless run the whole reply (1,909 characters, last line included)
was in the session's saved messages and the child exited with code 0.

What this adds:

- **The engine's own work is about a sixth of what the turn costs on
  screen.** Mean 2.2 CPU-seconds against 13.4. About 5 of the 13.4 is
  painting, which the hidden hold removes; about 6 is work the hidden
  application still does for the turn.
- **That 6 is not exchange capture.** The mobile engine keeps no trace store,
  which was the largest known difference in host work, so the hidden run was
  repeated with capture off. It used no less.
- **Where the 6 goes** is in
  [the next section](#where-the-hidden-applications-cpu-goes). The mobile
  posture also leaves some Console work out: it offered `calculator` and
  `get_current_datetime` but not `ask_user`, and it dispatches no project
  instructions.
- **This is a floor for the host, not a figure for a client.** A ratatui
  client adds its own drawing and the protocol between the two;
  [a later section](#a-ratatui-client-drawing-the-same-reply) measures a
  small one.
- **The headless child still imported Textual** (136 modules, `textual.app`
  among them), because the engine's modules do. No application object ran.
- **The engine reports a streamed reply in steps of half a second** (40 or 41
  delta events for the 20 s reply): its pump polls. A terminal client that
  wants each word as it arrives needs a different feed.

## Where the hidden application's CPU goes

The floor left about 6 CPU-seconds a turn that the hidden Textual application
spends and the headless engine does not. Two more sets of runs split them.
`--phases` records the CPU time of the process and of each of its threads for
three stretches of the turn: typing, send and reply. `--py-spy` also samples
every thread's stack 100 times a second for 18 s of the reply (py-spy 0.4.4). Same turn, same
stand-in, a new private profile per run; the machine was at 58 to 79% CPU.

### CPU by stretch and thread

CPU-seconds, one figure per run, nothing attached to the process
(`phases-floor-1` and `-2`, `phases-hidden-1` and `-2`, `phases-visible-1` and
`-2`):

| Stretch of the turn | No terminal UI | Textual hidden | Textual on screen |
| --- | --- | --- | --- |
| Typing the 17-character prompt, 0.7 s | none | 0.5, 0.3 | 2.2, 0.5 |
| Send, until the request is at the provider | 1.2, 0.9 | 1.6, 2.0 | 2.4, 2.3 |
| The 20 s reply, UI thread | 0.02, 0.08 | 4.7, 5.7 | 9.5, 8.7 |
| The 20 s reply, all other threads | 2.0, 1.7 | 1.3, 2.4 | 2.0, 2.0 |

Counting the py-spy runs too, the UI thread used 4.3 to 5.7 CPU-seconds
during a hidden reply (5 runs) and 7.6 to 9.5 on screen (4 runs). The other
threads together used 1.3 to 2.4 in every arm. The typing and the send were on
screen in every Textual run. In one run the typing had 0.7 on each of two
other threads, which these runs do not name.

### What the UI thread ran during the reply

From the py-spy samples, scaled to the UI thread's CPU time; CPU-seconds, one
figure per run:

| Work on the UI thread | Hidden (`pyspy-hidden-1`, `-3`, `-2`) | On screen (`pyspy-visible-1`, `-2`) |
| --- | --- | --- |
| Console run poll: a full Console sync every 0.2 s | 2.3, 2.9, 4.0 | 2.3, 2.5 |
| Screen update timer: arrange the widget tree, render what changed | none | 3.5, 3.4 |
| Message handlers | 0.7, 0.5, 0.8 | 0.6, 0.5 |
| Other timers | 0.3, 0.2, 0.2 | 0.3, 0.3 |
| Wake-ups from other threads | 0.3, 0.3, 0.1 | 0.2, 0.4 |
| The spike's own 20 Hz beat and its log | 0.1, 0.2, 0.1 | 0.2, 0.3 |
| Everything else | 0.6, 0.5, 0.4 | 0.5, 0.4 |
| UI thread, total | 4.3, 4.5, 5.7 | 7.6, 7.6 |

`pyspy-hidden-2` used py-spy's other mode, which records only the thread that
holds the interpreter lock, as a check on the method.

- **Over half of the hidden UI thread's time is the Console screen's own
  sync** (54, 64 and 71%). While run work is live, `ChatScreen` calls
  `_sync_native_console_chat_ui` from a 0.2 s timer
  (`_start_console_transcript_sync_timer`), and the timer stops itself once
  the run has settled. Each tick is a full pass: the transcript (0.6 to 1.4
  CPU-seconds a reply), the checked projections of the rails and controls
  (0.5 to 1.2; they already skip ticks where nothing they read moved), and
  smaller parts for readiness, rail visibility, workspace and character
  context and session tabs. At five ticks a second that is roughly 25 to
  40 ms of CPU a tick. The ticks were not counted here;
  [later runs](#a-hidden-turn-with-the-console-poll-paused) counted 99 to
  100 a reply.
- **The poll runs whether or not the screen can be seen.** It cost about as
  much on screen (2.3 and 2.5) as hidden.
- **What hiding removes is Textual's screen update.** On screen it took 3.4
  to 3.5 CPU-seconds: arranging the widget tree 1.4 to 1.8 and rendering the
  changed regions 1.3 to 1.8. The thread that writes to the terminal used
  under 0.1. Hidden, that timer was in no sample.
- **Counting tokens for the rate chip is small:** 0.03 to 0.13 CPU-seconds a
  reply.
- **The other threads cost about the same with or without a UI,** but not
  on the same work. In the headless engine about nine tenths of the provider
  thread's time (1.4 of 1.6 and 1.6 of 1.8 CPU-seconds) was the guard in
  `LLM_Calls/recovery_review.py`, which checks storage admission by file
  stats on every chunk. In the full application the same guard took 0.3 to
  0.5 (5 runs); why it differs was not looked into. It is a protection, and
  nothing here says it can go.
- **So the 6 CPU-seconds are** 4.3 to 5.7 on the UI thread during the reply,
  about 1 more for the send (1.6 to 2.3 against the headless 0.9 to 1.2),
  0.3 to 0.6 for the typing, and 0.2 to 0.3 between those stretches, where
  the hide is.

About the method:

- **py-spy holds the process still while it reads about sixty threads.** In
  `pyspy-hidden-1` the app's 50 ms beat ran 330 times instead of 400, and
  two runs logged a stalled event loop. The turn's CPU stayed in the range
  of the runs with nothing attached, toward its top (9.3 to 10.4 CPU-seconds
  hidden against 7.6 to 10.7). The figures above are therefore shares scaled
  to the operating system's CPU time per thread, not timings.
- **A sampler thread inside the process was tried first and dropped.** With
  the default 5 ms switch interval it saw half of the UI thread's CPU time,
  because it only gets the interpreter lock where that thread gives it up.
  With the interval at 0.2 ms the application used three times the CPU (28.6
  and 36.9 CPU-seconds for the hidden and the on-screen turn). Those runs
  were not kept.
- Two to five runs a column, one Windows machine, a stand-in provider.

## A hidden turn with the Console poll paused

The profile says the Console screen's run poll is most of what a hidden
application spends on a reply. These runs test that: the same turn, with the
poll's timer paused while the app is hidden and one tick run at once when the
app comes back. The pause is the spike's, made from outside
(`HANDOFF_PAUSE_POLL=1`, see `child_full.py`): it pauses Textual's timer
object and wraps no product function. Paused runs, runs with the poll
running and headless runs were alternated. The machine was at 48 to 52% CPU,
less than for the sections above, and every arm used less CPU than it did
there, so compare within this section only.

### Times per action

| Action | Poll paused while hidden (5 runs) | Poll running (3 runs) |
| --- | --- | --- |
| Shell to app visible after the reply ended hidden | 26 to 64 ms (median 28) | 59, 69, 114 ms |
| Return key until the reply's last line is on screen | 259 to 384 ms (median 309) | 134, 166, 200 ms |
| Approval raised while hidden: return key until the card is on screen | 151 ms (1 run) | not run in this batch |
| Approve key until the provider has the tool result | 159 ms (1 run) | not run in this batch |

### What it costs

CPU-seconds, one figure per run (`paused-try`, `paused-1` to `paused-4`;
`unpaused-1` to `unpaused-3`; `pfloor-1`, `pfloor-2`):

| | Poll paused while hidden | Poll running | No terminal UI |
| --- | --- | --- | --- |
| The 20 s reply, whole process | 1.11, 0.69, 0.61, 0.58, 0.77 | 5.17, 3.73, 4.19 | 0.91, 1.17 |
| The 20 s reply, UI thread | 0.33, 0.09, 0.16, 0.16, 0.31 | 3.72, 2.80, 2.88 | 0.02, 0.00 |
| The 20 s reply, all other threads | 0.78, 0.60, 0.45, 0.42, 0.46 | 1.45, 0.93, 1.32 | 0.89, 1.17 |
| The whole turn; typing and send were on screen | 3.3, 2.7, 1.8, 2.5, 1.7 | 6.6, 5.0, 5.6 | 1.3, 2.1 (nothing typed) |
| Poll ticks while hidden | 0 in every run | 99, 99, 100 | none |

- **With the poll paused, the hidden reply cost about what the headless
  engine's does:** 0.58 to 1.11 CPU-seconds against 3.73 to 5.17 with the
  poll running, and 0.91 and 1.17 with no terminal UI.
- **More went than the poll's own share.** The UI thread fell from 2.8 to
  3.7 CPU-seconds to 0.1 to 0.3, and the other threads from 0.9 to 1.5 to
  0.4 to 0.8. In the one paused run sampled with py-spy (`paused-pyspy-1`,
  UI thread 0.27) what was left there was other timers (0.08), the spike's
  own beat (0.06) and smaller items.
- **The poll ticked 99 to 100 times in a 20 s reply.** The UI thread's
  difference in this batch, 2.5 to 3.6 CPU-seconds, makes that roughly 25
  to 36 ms a tick, counting what a tick sets off.
- **The return costs a little more.** The app was visible sooner, but the
  reply's last line was on screen 0.26 to 0.38 s after the key against 0.13
  to 0.20 s: the whole reply is laid out at once.
- **Nothing was lost in these runs.** Every run saved the whole reply (1,909
  characters) and exited with code 0. Three runs looked for loss on purpose:

| Run | What happened |
| --- | --- |
| `paused-noreturn-1` | The reply ended while hidden and the session was quit from the shell. The app was never shown again and the poll never resumed. The whole reply was saved. |
| `paused-cycles-1` | The app came and went three times during the reply, then left. No tick in any hidden stretch; back on screen in 28 to 37 ms each time; the whole reply was there at the end. |
| `paused-approve-1` | The approval was raised while hidden and waited 30 s with no tick; the run did not move on. After the return the card was on screen in 151 ms, the approve key sent the tool result in 159 ms, and the note was written. |

- **The headless figure is not a lower bound for the reply.** The engine's
  per-chunk guard costs more in the headless child than in the application
  (see the section above); the cause was not looked into.
- **This is not a product change.** It pauses one timer on the one Console
  screen. Not covered: several chats or sub-agents at once (the poll also
  keeps the tab marks and the Agent rail current for other sessions), a wake
  delivery or a review publication while hidden, other screens, and anything
  outside the Textual screen that reads state the poll keeps current.
- Five paused runs, three with the poll running, two headless; one Windows
  machine; a stand-in provider.

## A ratatui client drawing the same reply

What a client adds on top of the engine. `shell-rs/src/console.rs` is a
small ratatui Console view: a session rail, a transcript of plain wrapped
text, a composer and a status line. It owns the terminal for the whole
session and starts `child_host.py`, the engine of
[the floor](#the-same-turn-with-no-terminal-ui) behind a loopback channel: a
per-launch token, then frames of a 4-byte length and a JSON body, as
`Canvas/control_protocol.py` frames them. No Textual application runs.
`client_turn.py` types the same two prompts into the client through the
pseudo-terminal and measures as `live_turn.py` does.

Client runs alternated with Textual on screen (`tvis-1` to `tvis-4`) and
headless runs (`cfloor-1` to `cfloor-3`), in two batches at 17 to 29% and 25
to 44% machine CPU. That is less load than for any section above, and every
arm used less CPU than it did there, so compare within this section only.

The engine's delta pump scans the turn every 0.5 s in the product. The
client runs used 0.5 s (`client-05-1` to `-3`), 0.2 s, which is the Textual
Console's own poll (`client-02-1` to `-5`), and 0.05 s (`client-005-1` to
`-4`).

### Times per action

| Action | ratatui client (12 runs) | Textual on screen (4 runs) |
| --- | --- | --- |
| Launch until the first frame is drawn | 57 to 252 ms (median 66) | 19.4 to 21.3 s, until the shell draws with the app ready behind it |
| Launch until ready for a turn, new profile | 7.5 to 11.0 s | those 19.4 to 21.3 s, then 0.7 to 1.6 s to show the app |
| First send: Enter until the request reaches the provider | 1.8 to 2.9 s | 2.1 to 2.6 s |
| Second send: Enter until the request reaches the provider | 352 to 615 ms (median 397) | 559, 597, 625, 1,621 ms |
| Provider's first word until it is on screen | 351 to 412 ms at a 0.05 s scan, 434 to 499 at 0.2 s, 309 to 778 at 0.5 s | 405, 497, 541, 569 ms |
| Provider's last word until the last line is on screen | 77 to 194 ms (median 108) | 413, 422, 449, 629 ms |
| Host sends a piece of the reply until it is on a drawn frame | mean 1.3 to 2.9 ms; longest 2 to 90 ms (the 6 runs of the second batch) | does not apply |

The headless runs sent in 358, 442 and 512 ms (first send 1.8 to 2.3 s),
were ready 8.3 to 11.4 s after launch, and reported the turn finished 152
to 184 ms after the provider's last word. No time per key was taken in the
client.

### What it costs

CPU-seconds for the 20 s reply, one figure per run. The client's figures
are grouped by scan interval: 0.5 s / 0.2 s / 0.05 s.

| | First batch (17 to 29% CPU) | Second batch (25 to 44% CPU) |
| --- | --- | --- |
| ratatui client: the host process | 0.58 / 0.56, 0.73, 0.59 / 0.66, 0.72 | 0.62, 1.03 / 0.77, 0.75 / 0.95, 0.89 |
| ratatui client: the client process | 0.00 / 0.05, 0.08, 0.09 / 0.06, 0.06 | 0.03, 0.08 / 0.08, 0.08 / 0.22, 0.08 |
| ratatui client: both processes | 0.58 / 0.61, 0.81, 0.68 / 0.72, 0.78 | 0.65, 1.11 / 0.85, 0.83 / 1.17, 0.97 |
| Textual on screen | 4.81, 3.98, 4.25 | 6.91 |
| No terminal UI | 0.66, 0.50 | 0.86 |

| Cost | ratatui client (12 runs) | Textual on screen (4 runs) | No terminal UI (3 runs) |
| --- | --- | --- | --- |
| CPU-seconds, typing the prompt | host 0.00, client 0.00 | 0.12 to 0.30 | nothing typed |
| CPU-seconds, Enter until the request reaches the provider | host 0.28 to 0.55, client 0.00 to 0.02 | 0.56, 0.58, 0.62, 1.50 | 0.30, 0.36, 0.38 |
| CPU-seconds for 20 s with no turn | host 0.00 to 0.03, client 0.00 to 0.06 | not run in these batches | 0.00 (a 2 s hold) |
| Resident memory after the turn | host 222 to 224 MB, client 7.1 to 7.2 MB | 476 to 485 MB | 223 to 224 MB |
| Bytes written to the terminal, whole session | 20.7 to 28.3 KB | 803 to 861 KB | none |
| Pieces of the reply (deltas) and frames drawn for it | 40 to 41 and 42 to 43 at 0.5 s; 98 to 100 and 100 to 102 at 0.2 s; 153 to 164 and 156 to 168 at 0.05 s | not counted | 40 deltas |

Windows counts a process's CPU time in steps of 1/64 s, so 0.00 means under
0.02.

- **The client's own process used 0.00 to 0.22 CPU-seconds for the 20 s
  reply** (median 0.08; eleven of the twelve runs used 0.09 or less). Its
  draws for the reply took 26 to 351 ms of wall time in all.
- **The host with a client attached cost about what the headless engine
  costs:** 0.56 to 0.73 against 0.50 and 0.66 in the first batch, 0.62 to
  1.03 against 0.86 in the second. The host sent 54 to 184 frames and 12 to
  38 KB in a session.
- **Client and host together used 0.58 to 0.81 CPU-seconds against 3.98 to
  4.81 for Textual on screen in the first batch, and 0.65 to 1.17 against
  6.91 in the second.**
- **A faster scan did not stand out in the CPU figures.** Both processes
  together: 0.58 to 1.11 at 0.5 s, 0.61 to 0.85 at 0.2 s, 0.72 to 1.17 at
  0.05 s.
- **The last line was on screen sooner:** 77 to 194 ms after the provider's
  last word against 413 to 629 ms.
- **The first word was not, and the client is not why.** In the six runs
  that timed it, the host sent the reply's first words 307 to 770 ms after
  the provider sent them (347 and 348 ms at a 0.05 s scan), and the client
  had them on a drawn frame 0.8 to 1.8 ms later. In five of the six the
  host first sent the single character `w`, 220 to 265 ms after the
  provider's first word, and the words came with a later scan.
  [The next section](#where-the-first-word-waits) follows the words through
  the host.
- **The words arrived in groups, and that was the stand-in.** At a 0.05 s
  scan the host sent 153 to 164 pieces for 400 words in 20 s, about 8 a
  second, while the stand-in wrote 20 words a second. The next section
  shows why, and that the engine does not do this.
- **Some single draws were slow.** A draw took 0.55 to 2.1 ms on average,
  but four of the twelve runs had one of 16 ms or more during the reply,
  the longest 87 ms. A draw here includes the write to the pseudo-terminal;
  which part was slow was not looked into. The client draws at most once in
  16 ms.
- **Nothing was lost in these runs.** Every run had the reply's last word
  and last line on screen, saved the whole reply (1,909 characters), and
  ended with both processes at exit code 0 and no host process left. None
  of the host's own output (about 105 KB of log lines a run, sent to a
  file) reached the screen.
- **This client is not a Console view.** It shows plain text: no Markdown,
  no tool or approval cards, no session list, no scrolling, one session. It
  wraps the whole transcript again for every frame, so its cost grows with
  the transcript, and nothing longer than the 1,909-character reply was
  drawn. A real Console view will cost more; how much was not measured.
- **The messages are the spike's own:** the engine's mobile events, a send
  command and a receipt. ADR-244's `console_remote_*` projection and the
  checks of the Canvas envelope were not used, and the host is in the mobile
  posture described under the floor (no `ask_user`, no project
  instructions).
- Twelve client runs, four Textual, three headless; one Windows machine; a
  stand-in provider. `client-try`, the first check, ran alone before the
  batches and is not counted (host 1.06, client 0.11).

## Where the first word waits

The client runs put the first word on screen 0.3 to 0.8 s after the provider
sent it, nearly all of it before the host passed the words on. These runs
follow each word through the host. `child_host.py --trace` notes when the
HTTP library hands over a line of the reply, when the tool-call fence gate
(`Agents/agent_stream.py`) takes that text and when it releases it, and when
the host sends it to the client. `stub_provider.py --log-chunks` notes when
each word was written. The trace wraps two library methods and the gate's
`feed` and changes nothing they return. It adds work to every chunk, so its
runs give times, not costs.

Fourteen client runs (ten traced, one of which failed) and eight Textual
runs. Other sessions' test runs had the machine at 27 to 100% CPU; each
figure below that depends on it says so.

### Times per stage

Milliseconds a word spent between one stage and the next, for the 400-word
reply at 20 words a second. "Chunked" is the stand-in streaming with chunked
transfer encoding (`--chunked`); the other column is the stand-in as every
earlier run used it.

| Stage | Chunked stand-in (5 runs) | Stand-in as before (4 runs) |
| --- | --- | --- |
| Provider writes the word until the HTTP library hands its line over | mean 0.0 to 0.4 | mean 102 to 111, mostly two or three words at a time |
| HTTP line until the fence gate takes it | mean 0.3 to 1.4 | mean 1.1 to 2.0 |
| Held by the fence gate: the first word | 195 to 202 | 230 to 252 |
| Held by the fence gate: every word | mean 115 to 118, median 102 to 104 | mean 115 to 117, median 139 to 148 |
| Gate releases it until the host sends it | mean 32 and 34 at a 0.05 s scan; 108 at 0.2 s; 252 and 259 at 0.5 s | mean 34 to 51 at 0.05 s |
| Host sends the first words until they are on a drawn frame | 1.4 to 2.6 | 1.2 to 1.9; 263 in `tp-2` (below) |
| All of it, provider to host | mean 151 and 154 at 0.05 s; 226 at 0.2 s; 369 and 374 at 0.5 s | mean 254 to 270 at 0.05 s |

### Times per action

| Provider's first word until it is on screen | Chunked stand-in | Stand-in as before |
| --- | --- | --- |
| ratatui client, 0.05 s scan | 229, 248, 262, 278 ms | 332, 347, 354, 383, 385 ms; 553 in `tp-2` |
| ratatui client, 0.2 s scan | 374 ms | 434 to 499 ms (the section above) |
| ratatui client, 0.5 s scan | 291, 555 ms | 309 to 778 ms (the section above) |
| Textual on screen, machine under 50% CPU | 350 ms (1 run) | 405 to 569 ms (the section above) |
| Textual on screen, machine at 79 to 100% CPU | 500, 801, 902 ms | 567, 634, 679, 737 ms |

### What the trace shows

- **The fence gate is the engine's hold.** The gate keeps a tool-call tag
  out of the live transcript until the whole response can be checked. To do
  that it holds back the last 11 characters it has received, whatever they
  are (one fewer than the length of the tag's opening), and any white space
  after them. So nothing of a reply is shown until its 12th character has
  arrived, and from then on the transcript is 11 characters behind until
  the stream ends. At 20 words a second the first word waited 195 to 202 ms
  and a word about 0.1 s. The warm-up turn, which offers no tools, was held
  the same way (171 to 199 ms for its first word), and the gate sits below
  any UI, so Textual pays it too.
- **The scan is the next wait.** Whatever shows the reply reads the store on
  a timer, and a word waits about half the interval: 252 and 259 ms at the
  mobile pump's 0.5 s, 108 ms at 0.2 s (the Textual Console's own
  interval), 32 and 34 ms at 0.05 s.
- **The rest is small:** 1 to 2 ms from the HTTP line to the gate, and 1 to
  3 ms from the host to a drawn frame when the machine had CPU to spare.
- **The stand-in, not the engine, grouped the words in every earlier run.**
  Its streamed reply had no chunked encoding and ended by closing the
  connection. A turn that offers native tools is read with `requests`
  (`iter_lines`, 512 bytes at a time), and on such a body that read waits
  for 512 bytes. The stand-in's events are 191 bytes, so words arrived
  mostly two or three at a time, 102 to 111 ms late on average.
  `TCP_NODELAY` on the stand-in changed nothing (one run). With chunked
  encoding the delay was under 1 ms and the host sent 322 to 330 pieces of
  the reply at a 0.05 s scan instead of 147 to 173. The warm-up turn offers
  no tools and is read with `httpx`: 0.4 to 2.5 ms with either stand-in.
- **So the first-word figures above this section are about 0.1 s too
  high, in every arm alike.** Comparisons between arms stand. The claim in
  an earlier version of the section above, that the engine hands text over
  about 8 times a second, was wrong: that was the stand-in.
- **A real llama.cpp server was not run.** Whether it sends its stream
  chunked was not checked here, so the 512-byte wait is shown for this
  stand-in only.
- **This is not a recommendation to drop the gate.** It keeps a partial
  tool-call tag out of the transcript. Holding back only text that can be
  the start of the tag would keep that and release other text at once.
  That is a product change outside this spike; it was not built or tested.
- **Under heavy load the client's draws slowed.** With the machine at 27 to
  56% CPU a draw took 0.6 to 1.1 ms on average (3 runs). At 68 to 91% it
  took 1.4 to 28 ms in nine runs and 219 ms in `tp-2`, and `tc-2` failed:
  its draws took up to 1.7 s and the driver's 10 s wait for the typed
  prompt ran out. A draw includes the write to the pseudo-terminal, and the
  harness that reads it was short of CPU too; which part stalled was not
  looked into. Textual in the same batch took 31 to 89 s to start and 0.7
  to 3.9 s to show the last line.
- The Textual runs at 79 to 100% CPU say nothing about chunking: the load
  moved them more than the stand-in did.

## How PR 3345's projection delivers reply text

ADR-385 rule 4 gives the terminal client ADR-244's projection for the
Console. That code is in PR #3345 and not on this branch. It was read at
head `93ef7f783b` on 2026-12-11, when the PR was open and in conflict with
`dev`. None of it was run, so this section has no times of its own.

- **A 0.5 s timer in the application's process finds the change.**
  `ServedRelayPublisher._poll_projection`
  (`Web_Server/served_relay_publisher.py`) sleeps 0.5 s, then calls
  `ConsoleRemoteProjection.poll_changes`. That reads a set of revision
  values for every session in the store, among them the message count and
  the streamed length of the last message, hashes them, and publishes a
  `console.changed` event when the hash has moved. The task runs on the
  application's event loop from the moment the control channel connects,
  with or without a phone attached.
- **The event carries no text, on purpose.** The publisher's own
  description is "body-free invalidations". Every subscriber receives every
  event, and a chat is named and checked only when a snapshot is requested. From the
  publisher on the event is pushed, with no further timer: over the
  loopback control channel to the server, into a 64-frame buffer, and out
  on the phone's WebSocket.
- **The text is fetched.** On an event the phone's page
  (`static/mobile/app.js`) runs `refresh`, one at a time; an event that
  arrives during a refresh queues one more. A refresh requests
  `GET /console/snapshot` at least twice, for the chat list and for the open
  chat, and each is a request to the application's process. The open chat's
  snapshot carries its message rows, up to 100 rows or 64 KiB a page, and
  `latest_message`: the last 2,000 characters or 8 KiB of the reply being
  written, with its offset. If the state moves between two pages of one
  snapshot, the phone's page drops it and tries again 1 s later.
- **There are no deltas.** The delta pump this spike's host used
  (`MobileChatService._pump`) is not in that PR. `mobile_service.py` is 634
  lines there against 2,454 here, it builds no engine, and the old send
  endpoint answers 409.

What follows for the terminal client:

- **As written, that projection would show reply text later than Textual
  does today.** A word would wait for the 0.5 s timer, 252 and 259 ms on
  average at that interval ([the trace](#where-the-first-word-waits)), and
  then for a fetch that was not timed. The Textual Console's own poll is
  0.2 s.
- **The text could arrive without a timer and still stay out of events.**
  Send the event when text is appended, not on the timer, and let the
  client fetch the tail of the reply through a read that checks its target.
  A text event scoped to a checked target is the other way. Either is an
  addition to ADR-244's projection, for the phone as well. Neither was
  built or measured. The owner chose the first on 2026-12-11 (ADR-385 Q6,
  rules 4 and 8).
- **On that PR the engine is built only from the application object.**
  `ConsoleRuntime` is constructed in two places and both take the app. The
  spike's headless host and its ratatui client ran on the engine entry
  point that PR removes, so their figures are for the engine, not for a
  host that exists once the PR lands.

## Late keys forwarded to the shell

ADR-385 rule 3, as the owner answered Q3: a key that Textual reads after the
user asked for the shell never acts on a hidden widget, and reaches the shell
in the order typed. Built on 2026-12-12 in `handoff_child.py`,
`shell-rs/src/main.rs` and `shell_stub.py`. Scenario `latekeys` tests it with
`child_late.py`, a Textual app whose focused input field shows any key that
gets through; scenario `lateenter` of `live_turn.py` tests it with the full
application.

### Times per action

Ten runs of 20 cycles with the ratatui shell, the two arms alternated
(`ab-late-del-*` without forwarding, `ab-late-fwd-*` with it; the minimal
child three times each and production parts twice each), 49 to 89% CPU from
other work:

| Action | Without forwarding | With forwarding |
| --- | --- | --- |
| Textual UI to shell visible, median | 112 to 119 ms | 119 to 126 ms |
| Textual UI to shell visible, worst | 613 to 635 ms | 627 to 658 ms |
| Shell to Textual UI visible, median | 12 to 18 ms | 15 to 24 ms |
| Shell to Textual UI visible, worst | 40 to 360 ms | 27 to 158 ms |

- **The host's wait for the keys Textual had read** took 2.2 to 3.9 ms
  (median of 31 waits a run), 3.0 to 19.4 ms at the 95th percentile.
- **Once a run it took 508 to 516 ms.** That is the slow first return after a
  window resize noted [above](#what-the-runs-show), and it is in both arms:
  without forwarding the same half second (511 to 519 ms) passes between the
  host's report and the shell's first frame. The cause is still not found.
- **The full application:** with a draft in the composer, the return took
  109 and 118 ms with forwarding and 122 ms without (`live-lateenter-*`,
  33 to 38% CPU).
- These ten runs were made before the last change to the host's read of the
  console buffer (the order of a held Escape against an arrow). The runs in
  the next table were made after it.

### How it works

1. **Capture.** From the moment the return key is handled, the host takes
   every key event before any widget or binding sees it
   (`HandoffMixin.on_event`).
2. **Wait for what was already read.** Textual's Windows input thread hands
   each key to the application through the event loop. Once the driver is
   suspended that thread has ended, so the host sends a marker by the same
   route and waits for the application to reach it; every key read before
   then is in hand. The wait has a 2 s limit. Keys that turn up after the
   report would follow in a message of their own and are counted; no run
   had one.
3. **Read the console's buffer.** See [the next section](#keys-in-the-consoles-buffer-at-a-switch).
4. **A held Escape.** Textual's parser keeps a lone Escape for 100 ms to see
   whether a sequence follows. If the thread stops first, the key is still in
   the parser, and Textual would never report it. The host takes it from
   there.
5. **One report.** The `hidden` message carries the keys in order, each as
   Textual's key name and its character. The shell takes the terminal and
   handles those keys before it reads the console.
6. **A late key that asks for Textual again.** If one of the late keys is the
   shell's own key for the Textual UI, the shell sends back the keys behind
   it with `show`, and the host delivers them before its reader starts.

`HANDOFF_LATE=deliver` is Textual's own behaviour and `HANDOFF_LATE=drop`
discards the keys; forwarding is the default.

### Keys in the console's buffer at a switch

The first runs with forwarding found a fault that is not about forwarding.
The Windows console stores each key, when it is typed, in the form the
input mode of that moment asks for. Under Textual's mode an Up arrow is
stored as the three characters `ESC [ A` and Enter as a carriage return with
no key code; under the shell's mode each is one key record with no
characters. A key typed just before a switch is still in the buffer in the
old form when the other program starts to read:

- **Toward Textual:** an arrow typed right behind the shell's `l` reached
  Textual as `ctrl+@`.
- **Toward the shell:** arrows typed behind the return key reached the shell
  as the letters `[` and `A`, and Enter, Tab and Ctrl+A did not reach it.
  This needs a key to arrive between the stop of Textual's input thread and
  the reset of the input mode: 0.3 ms at the median on a quiet machine and
  30 and 32 ms with every core busy.

Letters and digits are stored alike in both modes and were never affected,
which is why the earlier runs' key counts did not show it.

The fix in the spike is on the host's side only: whoever changes the input
mode reads what was typed before the change.

- **When Textual stops reading:** the host puts the console's input mode back
  at once, reads what is in the buffer, decodes both forms, and adds those
  keys to the report after the ones the thread had read
  (`_drain_at_stop`).
- **When Textual starts reading:** the host sets Textual's input mode, reads
  what the shell left in the buffer, and posts those keys ahead of anything
  Textual's reader reads (`_drain_at_start`).

`HANDOFF_DRAIN=0` turns both off.

### What the runs show

| Run | Shell | Arm | Result |
| --- | --- | --- | --- |
| `late-fin-rs-1`, `late-fin-rs-2` | ratatui | forwarding | 40 cycles and 4 named-key cases each: 420 keys typed behind the return key, all at the shell, complete and in order (145 and 160 through the report, the rest read by the shell itself once it had the terminal). None acted on the Textual UI, and its field was unchanged after every cycle. 28 to 64% CPU. |
| `late-fin-stub-1` | stand-in | forwarding | The same, 143 through the report. 12 to 30% CPU. |
| `late-fin-load-drain-1`, `late-fin-load-drain-2` | ratatui | forwarding, with 24 busy processes added on a 20-core machine | 12 cycles each: 140 keys complete and in order, none on the Textual UI. The wait for the read keys was 16 ms at most. |
| `late-fin-deliver-2` | ratatui | Textual's own behaviour | 8 cycles: 38 of 100 late keys acted on the hidden UI. Its field ended as `v000ahpxemub...` where `v0v1...v7` had been typed for it, and Enter, Tab, Up and Ctrl+A reached it too. |
| `late-fin-nodrain-1` | ratatui | forwarding, buffer read off | 40 cycles at 11 to 29% CPU: letters all correct, an arrow behind `l` wrong 2 of 6 times, 2 of 3 floods of 150 arrows misread. |
| `late-fin-load-nodrain-1`, `late-fin-load-nodrain-2` | ratatui | forwarding, buffer read off, 24 busy processes added | An arrow behind `l` wrong 12 of 12 times; arrows behind the return key wrong in 2 of 12 cases; one named-key case reached the shell as `[`, `A`, `z`. |
| `late-fin-noheld-1` | ratatui | forwarding, buffer read off, held Escape left alone | A lone late Escape lost 3 of 3 times; floods misread 3 of 3. |
| `live-lateenter-fwd-1`, `live-lateenter-fwd-2` | ratatui | the full application, forwarding | A draft in the composer, the return key, then Enter: no request reached the provider in 8 s hidden, the shell received the Enter, and after the return the draft was still in the composer and the next Enter sent it (843 and 976 ms to the provider's request). |
| `live-lateenter-del-1` | ratatui | the full application, Textual's own behaviour | The hidden application sent the draft: one request reached the provider while the shell was on screen. |

In the five forwarding runs with the buffer read on (the first three rows):

- **An arrow typed behind the shell's `l`** reached Textual as Up 30 of 30
  times, at 0, 2 and 6 ms between keys.
- **Six arrows and a letter behind the return key** reached the shell
  correctly 30 of 30 times, and a flood of 150 arrows 15 of 15 times.
- **A late `l`** (return key, `x`, `y`, `l`, `p`, `w`): the shell handled
  `x`, `y` and `l`, and `p` and `w` were typed into the Textual field, 20 of
  20 times.
- **A lone late Escape** reached the shell 15 of 15 times. Escape, an arrow
  and a letter reached it as the same three keys Textual reports for them on
  screen, 15 of 15 times.
- **No wait reached the 2 s limit,** no key arrived after its report, and the
  shell could name every key. Both programs exited with code 0 with the
  console modes restored, in every run of the table.

Also:

- **A return with keys typed behind it is quicker, not slower.** An arriving
  key ends the 100 ms wait of Textual's input thread early: the return took
  11 to 39 ms at the median with 4 to 30 ms between keys, against 113 and
  119 ms when all ten arrived together with the return key.
- **With every core busy a return took 0.4 to 2.1 s at the median,** with the
  buffer read on or off.
- **The stand-in shell** reads every waiting console record at once, so it
  now gives back the keys it read behind an `l`, and no longer counts a
  modifier pressed alone as a key.
- **One control run was set up wrongly and is not kept**
  (`late-fin-deliver-1`): it ran the later steps, which assume forwarding,
  and stopped at the first of them. `late-fin-deliver-2` is the same control
  without those steps.

### Limits

- **It leans on Textual's internals:** `App._post_message`, the Windows
  driver's parser (`XTermParser.tick`, `_timeout_time`), `Driver._restore_console`
  and the `win32` module's console calls. A product version belongs in the
  application's own Windows driver adapter (`WindowsResizeDriver`), with a
  test against the Textual floor and the current pin, as rule 3 asks for the
  guard.
- **Only keys.** Mouse, focus and paste reports that arrive at a switch were
  not tested. The host's read of the buffer discards records that are not
  keys; both programs read the window size afresh when they take the
  terminal.
- **Everything came through a pseudo-terminal,** as text written to its
  input. A keyboard in a real terminal window was not tried.
- **Windows only.** Textual's Linux driver reads a terminal device, not key
  records; whether a key can change form there at a switch was not looked at.
- **The key names on the wire are Textual's,** and the messages are the
  spike's own. A key the ratatui shell cannot name is counted and dropped;
  no run had one. Alt combinations were not typed.

## Ending either process

ADR-385 rule 2 says that neither side outlives the other and that whoever is
left puts the terminal back. The spike first ran without that rule, and one
case of nine was cleaned up. The rule was built into the ratatui shell and
the host on 2026-12-12, and all nine are. `hand_check_pty.py` started the
shell and the minimal Textual child in the pseudo-terminal, ended one process
the way Task Manager's "End task" does, and recorded what was left.

### Times per action

With the rule built, three runs of each case
(`results/hand-pty-tf*-kill-*.json`). "Gone" is the process no longer
running, timed by the helper that ended the other one.

| Action | Time |
| --- | --- |
| Host ended: until the shell had put the terminal back and was gone | 8 to 28 ms (12 runs) |
| Launcher ended: until the host was gone, and the shell | 4 to 5 ms, 5 to 15 ms |
| Shell ended with Textual hidden: until the host had put the terminal back, from noticing | 0.3 to 0.6 ms (12 runs) |
| Shell ended with Textual on screen or coming: the same | 29 to 77 ms (9 runs) |
| Shell ended with Textual hidden: until the host was gone | 53 to 61 ms (6 runs) |
| Shell ended 40 ms into a switch to the shell: until the host was gone | 100 to 110 ms |
| Shell ended with Textual on screen, or 3 ms into a switch to it: until the host was gone | 94 to 140 ms (6 runs) |
| Shell ended and the host's shutdown made to take 3 s | Terminal back 0.4 to 0.5 ms (hidden) and 31 to 47 ms (on screen) after noticing; host gone after 3.04 to 3.12 s |
| Shell ended with the host's UI thread stuck | Host gone after 5.03 s: the spike's 5 s bound ended it |
| Full application, shell ended while a reply streamed, application hidden | Terminal back 0.9 to 1.0 ms after noticing; host gone 408 to 419 ms after the shell (2 runs) |
| The same with the application on screen | Terminal back 36 to 105 ms after noticing; host gone 542 to 663 ms after the shell (2 runs) |

The time from the kill to the host noticing is not split out. From noticing to
Textual stopped, the minimal child took 4 to 6 ms hidden and
33 to 82 ms on screen, and the full application 280 to 420 ms.
The rest of each "gone" figure is the interpreter's own exit.

### Before and after

Without the rule: two runs of each case with the same result both times
(`results/hand-pty-1-kill-*.json`, `hand-pty-2-kill-*.json`). With it: three
runs of each, the same result every time.

| Case | Ended | When | Without the rule | With it |
| --- | --- | --- | --- | --- |
| K1 | host | shell on screen | Terminal put back; nothing left running | The same |
| K2 | host | Textual on screen | Alternate screen, mouse reports and bracketed paste left on, cursor hidden, console input mode `0x0208` in place of `0x01f7` | Put back by the shell |
| K3 | shell | shell on screen | Alternate screen, cursor hidden, input mode `0x0098`; the host ran on until the pseudo-terminal was closed | Put back by the host; host gone |
| K4 | shell | Textual on screen | Textual stayed on screen; the host was still running 6 s after the pseudo-terminal was closed | Put back by the host; host gone |
| K5 | host | 40 ms into a switch to the shell | Alternate screen, cursor hidden, input mode `0x0208` | Put back by the shell |
| K6 | host | 2 to 3 ms into a switch to Textual | As K2 | Put back by the shell |
| K7 | shell | 40 ms into a switch to the shell | Terminal as before the run; the host ran on | Put back by the host; host gone |
| K8 | shell | 3 ms into a switch to Textual | Textual took the screen and stayed; the host ran on | Put back by the host; host gone |
| K9 | launcher | Textual on screen | As K2 | Put back by the shell; host and shell gone |

"Put back" means all of: the console modes are those from before the run
(`0x01f7` in, `0x0007` out), the last switches the programs wrote leave the
normal screen with mouse reports and bracketed paste off and the cursor
shown, and nothing of the run is still running 8 s later. Nobody saw a
screen. The host is the Python process that runs Textual.

### How it is built

- **The shell ends the session when the host's process ends,** whoever held
  the terminal. It leaves the alternate screen if nobody has, turns off mouse
  reports, bracketed paste, focus reports and the keyboard protocol, shows the
  cursor, and sets the console modes it found at its start. It exits with the
  host's exit code and prints one line: `shell-rs: the host ended on its own
  (exit code 1). The terminal was put back.` It does the same on its own error
  path and from a panic hook.
- **The host watches the shell in two ways.** The control channel: an end of
  the stream or an error on it is shell loss. A wait on the shell's process
  in a thread: the shell passes its process id in `HANDOFF_SHELL_PID`,
  because the host's parent is the virtual environment's launcher, not the
  shell.
- **On shell loss the host puts the terminal back first, then shuts down.**
  That is the order rule 2 gives, and the shutdown can be slow: the
  application allows itself 120 s so that a write is not cut off
  (`Utils/app_shutdown.py`). Hidden, Textual writes nothing, so the host
  leaves the shell's alternate screen, resets the modes and sets the console
  modes it found at its own start, at once. On screen, it first stops
  Textual's driver as a hide does, so Textual leaves the terminal itself.
  From then on Textual's writes are dropped and its driver no longer sets
  console modes. The host prints `The shell ended. The terminal was put back;
  the host is stopping.` It does not resume, asks Textual to exit, and sets
  the console modes once more after `run()` returns.
- **The shutdown is bounded.** A thread ends the process if it is still
  there when the bound runs out, after putting the terminal back if that has
  not happened. The minimal child's bound is 5 s
  (`HANDOFF_SHELL_LOSS_EXIT_S`). The full-application runs set it to 120 s,
  the application's own: rule 2 means the bound the application already has,
  not a shorter one.
- **Controls.** `HANDOFF_LIFETIME=0` gives the host as it was.
  `HANDOFF_TERMINAL_FIRST=0` puts the terminal back only after Textual has
  stopped. `HANDOFF_TEST_STALL_S`, `HANDOFF_TEST_SLOW_EXIT_S` and
  `HANDOFF_TEST_NO_CHANNEL_WATCH` are for the test cases below.

### What the runs show

- **All nine cases are cleaned up,** 27 of 27 runs, and so are the four test
  cases, 12 of 12.
- **One silent error was why the host had not noticed.** Ending the shell
  resets the control channel's connection. The read raised
  `ConnectionResetError` inside a worker whose errors do not end the
  application, so the worker ended and nothing else did. The quit path was
  reached only on a clean close.
- **With the rule switched off again the faults are back.** With
  `HANDOFF_LIFETIME=0` and the same shell, the host was still running 8 s
  after the shell in 2 of 2 runs, with the alternate screen up and the
  console input mode left at `0x0098` (hidden) and `0x0208` (Textual on
  screen) (`hand-pty-life0-*`).
- **Either watch notices.** With both on, the channel noticed first in 16
  of 21 runs and the process wait in 5. With the channel watch off
  (`kill-shell-process-watch`), the process wait noticed 3 of 3 times. The
  channel alone was not run: it is what a shell that passes no process id
  leaves, as the stand-in does.
- **A slow shutdown no longer holds the terminal.** With a 3 s sleep on the
  UI thread after the repair (`kill-shell-slow-exit-*`), the terminal was
  back 0.4 to 0.5 ms (hidden) and 31 to 47 ms (on screen) after the host
  noticed, and the host went on to stop by itself 3.04 to 3.12 s after the
  shell. Half a second after the repair
  the switches written so far left the normal screen with mouse reports and
  bracketed paste off and the cursor shown, and 0 to 78 characters
  reached the terminal from then to the stop, where the host writes its mode
  reset once more, about 70 characters (4 runs; this check
  was added after the first pass, and the characters were not kept).
- **A stuck UI thread is ended by the bound.** With a 30 s sleep on the UI
  thread before anything else (`kill-shell-host-stalled`), the thread ended
  the host 5.03 s after the shell, 3 of 3 times, with the console
  modes as before the run. Until then the terminal was not put back: only the
  bound helps a host that cannot run.
- **Each timed kill landed inside the switch:** 40.5 to 41.3 ms after
  the helper saw Ctrl+B read (a switch to the shell took about 115 ms), and
  2.6 to 3.3 ms after it saw the shell give up the terminal (a
  switch to Textual took about 20 ms). In all 12 of those runs the switch had
  not finished.
- **The full application stops the same way.** `live_turn.py --scenario
  shellloss` ended the shell while a 400-word reply was streaming (21 words
  sent with the application on screen, 61 with it hidden), with a waiting
  process in front of the shell, as a terminal's own shell is in a window.
  The terminal was back 0.9 to 1.0 ms (hidden) and 36 to 105
  ms (on screen) after the host noticed, the application had stopped
  280 to 420 ms after, and the host was gone 408 to 663 ms after
  the shell (`live-shellloss-5`, `-6`, `-hid-5`, `-hid-6`). The words that
  had arrived were in the database afterwards (111 and 115 characters of the
  reply on screen, 275 hidden). The 120 s bound was not reached.
- **Before the terminal-first order, the full application's terminal came
  back 300 to 341 ms after the host noticed,** once the application had
  stopped
  (`live-shellloss-3`, `-4`, `-hid-3`, `-hid-4`; the minimal child's kill
  cases in that order are `hand-pty-fix*-kill-*`, three runs each, all put
  back).
- **The application reports exit code 0, not the spike's 75.** Its entry
  point does not pass Textual's return code on.
- **Closing the console ends a hidden host in the middle of its shutdown.**
  In the first tries the shell was the pseudo-terminal's first process, so
  ending it closed the console. Windows then ended the hidden host 246 and
  247 ms after the shell with exit code `0xC000013A`: its log stops after it
  had asked the application to exit, and nothing later in a shutdown ran
  (`live-shellloss-hid-2`). With the application on screen the host finished
  its own exit (451 and 470 ms, `live-shellloss-2`). A window being closed
  was not looked at beyond this.
- **Nothing earlier changed.** With the final host, 40 late-key cycles and
  20 handoff cycles with the ratatui shell and 20 with the unchanged
  stand-in gave the same results as before: 420 late keys complete and in
  order at the shell with none on the Textual UI, a switch to Textual at
  18.5 ms and to the shell at 121.2 ms at the median with no key lost (24.2
  and 113.6 ms with the stand-in), and both programs exiting with code 0
  and the console modes restored (`tf-late-rs-1`, `tf-main-rs-1`,
  `tf-rs-quitleg`, `tf-main-stub-1`; on the build before the terminal-first
  order, `fix-late-rs-*`, `fix-main-rs-*`, `fix-rs-quit*` and
  `fix-*-stub-1`).

### Limits

- A pseudo-terminal, three runs a case, Windows. What a window looks like
  afterwards is for [HAND_CHECKS.md](HAND_CHECKS.md), part 6.
- A process ended without warning. A Python error that unwinds was not run;
  Textual puts the terminal back itself on that path. A closed window (but
  see above), a logoff and Ctrl+Break were not run.
- If both processes are ended together, nobody is left to put the terminal
  back.
- In a window the prompt's owner takes the console back as soon as the shell
  is gone, before the host has reacted. Its prompt can be printed onto the
  alternate screen that the host leaves a moment later, so the prompt may be
  missing until Enter is pressed. And when the shell is ended before it took
  the terminal (K7), the host's "leave the alternate screen" is one too
  many, which can move the cursor back to where it was saved. Both are from
  reasoning, not from a run.
- The host leans on Textual's driver internals for the early repair
  (`suspend_application_mode`, `_restore_console`), as the hide does.
- The Python stand-in shell (`shell_stub.py`) has none of this. It puts the
  terminal back only if it held it and sets no `HANDOFF_SHELL_PID`. Ending
  it was not run.

## Ctrl+C at a switch

Found while trying the by-hand helper, and fixed in the ratatui shell on
2026-12-12. Between the two programs nobody reads input. The side that gave
up the terminal used to put the console's start mode back, and the other side
set its own a few milliseconds later. In the start mode Windows does not
deliver Ctrl+C as a key. It sends a signal to every program on the console,
and a program with no handler for it ends.

`hand_check_pty.py` wrote a Ctrl+C every 4 ms across a switch, five switches
a run (`results/hand-pty-sig*-ctrlc-*.json` before the fix,
`hand-pty-fix*-ctrlc-*.json` and `hand-pty-tf1-ctrlc-*.json` with it,
`hand-pty-between*-ctrlc-*.json` for the control):

| Ctrl+C written | Before | Handlers only (control) | Fixed |
| --- | --- | --- | --- |
| behind Ctrl+B, toward the shell | The shell ended at the first switch, 3 of 3 runs (exit code `0xC000013A`); the host exited with it | 10 of 10 switches survived (2 runs); 7 of 200 Ctrl+C in each run arrived as a signal at both programs and reached neither as a key | 20 of 20 switches survived (4 runs); the shell read 800 of 800 as keys; no signal at either program |
| behind `l`, toward Textual | 15 of 15 switches survived (3 runs); all 100 reached Textual in each | 10 of 10 survived (2 runs); 100 of 100 at Textual; no signal | 20 of 20 survived (4 runs); 400 of 400 at Textual; no signal |
| once, 0.15 s after the shell started, before the host's first report | not run | not run | The run ended, 4 of 4: shell exit code 130, console modes as before, nothing left running |

### How it is built

- **Processed input stays off between the programs.** When the shell gives
  up the terminal it sets the start mode without `ENABLE_PROCESSED_INPUT`
  (`0x01f6` here) in place of crossterm's `disable_raw_mode`, which turns
  that flag back on. Textual saves the mode it finds and restores it when it
  suspends, so the host needed no change: from the shell's first take of the
  terminal to its exit the console is never in a mode in which Ctrl+C is a
  signal. The shell sets the start modes once, at its exit.
- **A signal that arrives all the same is the host's to answer.** The shell
  installs a console control handler that counts a Ctrl+C and leaves it to
  the host. The host keeps the application's own rule
  ([next section](#a-ctrlc-signal-the-applications-own-rule)). The runs in
  the table above were made while the host still counted the signal and
  ignored it (`HANDOFF_SIGINT=ignore` now). Each side logs a
  `ctrl_c_signal` record, and `hand_check.py` prints one that was not sent
  on purpose as trouble.
- **Handlers, not the inherited ignore flag.** Windows can mark a process so
  that it and every program it starts ignore Ctrl+C. That would reach the
  tools and servers the host starts, and it would leave no way out during
  boot. It is also what hid this fault from every earlier run here (below).
- **Before the host's first report a Ctrl+C ends the session.** Nothing is
  on screen then and no key is read, so the console is still in its start
  mode and the signal is the only way out. The shell waits for the host to
  leave by its own rule, puts the terminal back and exits with code 130. In
  the four runs in the table it still ended the host with a kill.
- **`HANDOFF_PROCESSED_BETWEEN=1`** makes the shell put the start mode back
  between the programs, as before. It is the control in the table.

### What the runs show

- **Toward the shell there was a window of a few milliseconds in which a
  Ctrl+C ended both programs.** It ran from the host putting the input mode
  back, once Textual's reader had stopped, to the shell setting its own. The
  host's report took 1 to 4 ms to reach the shell (`channel_ms`). With
  processed input kept off, no Ctrl+C became a signal in 40 flooded
  switches, and none was lost.
- **Handlers alone, with the host ignoring the signal as it then did, keep
  both programs alive and lose the key.** In the control, 7 of 200 Ctrl+C in each run arrived as a signal at the shell, the
  host and the waiting wrapper, two of them within one switch more than
  once. Nothing ended, and those 7 reached neither program as a key.
- **Every run in this README before 2026-12-12 had Ctrl+C ignored, and none
  typed one.** The tool that starts the pseudo-terminal harness passes
  "ignore Ctrl+C" down to every program it starts. `hand_check.py` undoes
  that for its run. With it left in place nothing ended and no signal
  arrived.
- **The stalls seen beside these runs are Textual's, not the handoff's.**
  In every run that wrote 20 Ctrl+C at Textual per switch, the minimal app's
  timers stopped for 1.5 to 1.8 s at a time (11 of 11 runs, before the fix
  and with it), and one switch to Textual in the run traced was reported
  1.9 s late. With `x` written in place of Ctrl+C there was no stall (2 of
  2 runs, `hand-pty-keyx*`). Reading Textual 8.2.8 gives the cause: a
  Ctrl+C with nothing selected falls through to the application's "Do you
  want to quit?" notice, each notice holds a 5 s timer, and on Windows every
  waiting Textual timer holds one thread of asyncio's default pool (24
  threads on this 20-core machine). The second flood's notices left no
  thread for any other timer. In the run traced, the late switch completed
  5.0 s after the first flood, when its notices ran out. No run without the
  notice was made to confirm it.
- **How often a hand hit the old window is not measured.** One Ctrl+C from a
  hand had to land in a few milliseconds; the runs wrote one every 4 ms.

### Limits

- A pseudo-terminal, Windows, the minimal Textual child. A keyboard in a
  window is for [HAND_CHECKS.md](HAND_CHECKS.md), step 2.6.
- What the host does with a Ctrl+C signal, and what the shell does with
  one before the first screen, changed after these runs: see
  [the next section](#a-ctrlc-signal-the-applications-own-rule).
- Ctrl+Break and closing the window are left to Windows and were not run.
- While the session runs, a program the host starts on the same console also
  gets no Ctrl+C signal, because the console's mode is shared. Whether any
  tool or server the application starts relies on one was not looked at.
- The Python stand-in shell is unchanged: it still puts the start mode back
  between the programs and has no handler.
- Linux has its own form of the question (the terminal's `ISIG` flag). It is
  part of the Linux check.

## A Ctrl+C signal: the application's own rule

With processed input kept off, a typed Ctrl+C is a key. A Ctrl+C that
reaches the host as a signal all the same was sent by another program, or
typed before the first screen. The spike's host first counted such a signal
and ignored it, in place of the application's own rule. On 2026-12-12 the
owner decided that under the shell the host keeps the application's rule:
the first signal starts the application's ordinary exit, bounded by its own
120 s, and a second signal ends the process at once (`Utils/app_shutdown.py`,
TASK-19561). The shell ends when the host does. Built and run the same day,
under the pseudo-terminal.

### Times per action

From the first signal, timed by the helper that sent it
(`results/hand-pty-sg*-signal-*.json`, `results/live-sigint-*.json`).

| Action | Host gone | Shell gone, terminal back |
| --- | --- | --- |
| One signal, minimal child hidden (4 runs) | 50 to 99 ms | 74 to 122 ms |
| One signal, minimal child on screen (4 runs) | 96 to 274 ms | 120 to 300 ms |
| Second signal 300 ms after the first, into a shutdown made to take 3 s (4 runs) | 307 to 322 ms | 316 to 344 ms |
| Full application, one signal while a reply streamed, hidden (2 runs) | 482 to 548 ms | 497 to 558 ms |
| The same with the application on screen (2 runs) | 498 to 584 ms | 511 to 616 ms |
| Ctrl+C typed before the first screen, minimal child: until the host had left by itself (3 runs) | 10 to 21 ms | shell exit code 130 |

Ctrl+C written every 4 ms across a switch, five rounds a run, each round one
switch to the shell (40 written) and one back (20 written):

| Run | Rounds survived | Read as keys | Arrived as signals |
| --- | --- | --- | --- |
| Full application (2 runs, `live-ctrlcflood-1`, `-2`) | 5 of 5 in both | 400 of 400 by the shell, 200 of 200 by the application | 0 |
| Full application, start mode put back between the programs (control, 2 runs) | 0: the session ended in the first switch to the shell, both runs | 39 and 4 of the 40 written before the end | 1 in one run (ordinary exit, code 0); 2 in the other (ended at once, code 130) |
| Minimal child (2 runs, `hand-pty-sg2-ctrlc-*`, `-sg3-`) | 5 of 5 in both | 400 of 400 by the shell, 200 of 200 by Textual | 0 |
| Minimal child, the same control (2 runs, `hand-pty-sgb*-ctrlc-behind-ctrlb`) | 0: ended in the first switch, both runs | 14 and 0 of those written before the end | 1 at the host in one run (ordinary exit); 2 in the other (ended at once) |

### How it is built

- **The host keeps a handler the application has installed.** The mixin
  reads the `SIGINT` handler in place when `run()` starts. If the
  application set one, as `child_full.py`'s does through the application's
  own entry point, the mixin counts the signal and passes it on. A minimal
  child has none, so a stand-in with the same rule is used: the first signal
  asks Textual to exit, a second ends the process with code 130.
  `HANDOFF_SIGINT=ignore` gives the earlier form.
- **The shell leaves the signal to the host.** It counts it, does nothing,
  and ends when the host has, by rule 2. If a signal had arrived it says so:
  `shell-rs: the host ended on its own (exit code 0); a Ctrl+C signal had
  arrived. The terminal was put back.` The application's ordinary exit
  returns code 0.
- **Before the first screen the shell waits for the host's own exit.** It
  used to end the host with a kill, which would cut off an application that
  is writing while it starts. It now waits for the host to leave by its own
  rule and ends it only after a bound (`HANDOFF_BOOT_EXIT_WAIT_S`, 5 s
  here; a product shell waits as long as the application's bound allows:
  the full application took up to 9.7 s,
  [below](#before-the-first-screen-in-the-full-application)).
- **`hand_check.py signal <name>`** sends the signal: a helper process
  joins the run's console, tells Windows to send Ctrl+C to every program on
  it, and ignores the signal itself. No key is typed.
- **The runs let the signal arrive.** The tool that starts the harness
  tells every program to ignore Ctrl+C. `hand_check.py run` undoes that,
  and the full-application runs put a waiting process in front of the shell
  that does the same, so a signal would have shown.

### What the runs show

- **A signal sent on purpose ends the session cleanly,** 12 of 12 runs
  with the minimal child and 4 of 4 with the full application: console
  modes as before the run, no alternate screen, mouse reports or bracketed
  paste left on, nothing left running.
- **The full application answered with its own handler,** hidden and on
  screen. The words that had arrived were in the database afterwards (279
  and 287 characters of the interrupted reply hidden, 115 and 131 on
  screen). Its exit code was 0, and the shell's with it.
- **A second signal ends the host at once, and the shell repairs the
  terminal.** With the first exit held for 3 s, the host was gone
  7 to 22 ms after the second signal with exit code 130, Textual
  still on screen, and the shell put the terminal back (4 of
  4). This is the application's rule for a shutdown that looks
  stuck; it does cut a write off. Not run with the full application.
- **A typed Ctrl+C never became a signal,** so the rule was never reached
  by a key: 1,200 Ctrl+C in 40 flooded switches, minimal
  child and full application, all read as keys by the program they were
  meant for.
- **The control shows what the rule costs if a key does become a signal.**
  With the console's start mode put back between the programs, a Ctrl+C
  typed at a switch to the shell arrived as a signal in the first round in
  4 of 4 runs, and the session ended, cleanly and with the terminal
  put back. In two of those four a second signal followed within the same
  switch and ended the host at once, which is the rule's hard exit. With
  the host ignoring the signal the same control lost 7 keys of 200 and
  nothing ended. So the decision trades a lost key for an ended session,
  and at worst a hard exit, in a case that the mode fix has removed in
  every run here. Step 2.6 of [HAND_CHECKS.md](HAND_CHECKS.md) is the
  check that a real window agrees.
- **With `HANDOFF_SIGINT=ignore` both programs live through the signal**
  (2 of 2, `hand-pty-sgign-*`).
- **Before the first screen the host leaves by itself.** A Python that is
  still starting has no handler yet, and Windows ends it (exit code
  `0xC000013A`); the shell saw the minimal child gone 10 to 21 ms later and
  did not have to end it (3 of 3). The full application sets its handlers
  in its main, before it builds the app, where databases are made and
  pending migrations run: from there a signal unwinds it through its own
  cleanup, and the shell no longer cuts that off. Before that point it does
  what it does today without the shell. Ten interrupted starts of the full
  application are
  [below](#before-the-first-screen-in-the-full-application).
- **Nothing earlier changed.** On this build the 13 kill cases were clean
  again, and 40 late-key cycles and 20 handoff cycles gave the same results as before:
  420 late keys complete and in order at the shell, a switch to Textual at
  19.7 ms and to the shell at 123.5 ms at the median with no key lost (24.0
  and 115.5 ms with the stand-in), every exit with code 0 and the console
  modes restored (`hand-pty-sg4-kill-*`, `sg-late-rs-1`, `sg-main-rs-1`,
  `sg-rs-quitleg`, `sg-main-stub-1`).

### Before the first screen, in the full application

One Ctrl+C a run, at a chosen moment of the application's start, 13 runs
(`results/live-bootsig-*.json`). Times are from the Ctrl+C.

| The application was | Runs | What answered | Host gone | Shell gone, terminal back | Host exit code |
| --- | --- | --- | --- | --- | --- |
| importing, 3.2 and 7.1 s after it started | 2 | Python's own `KeyboardInterrupt` | 370 and 587 ms | 377 and 591 ms | `0xC000013A` |
| in its main for 0.7 s, its handlers not yet set | 1 | Python's own `KeyboardInterrupt` | 713 ms | 721 ms | `0xC000013A` |
| asking the terminal which image protocol it has | 1 | nobody: the Ctrl+C was read as a key and lost | the start went on | | |
| building the app, 0.5 to 4.6 s in, databases being made | 5 | the application's handler, which unwinds | 1.12 to 3.54 s | 1.13 to 3.55 s | 130 |
| starting Textual, hidden, 1.2 and 4.2 s in; signal sent by the helper | 2 | the application's ordinary exit | 6.75 and 9.70 s | 6.76 and 9.71 s | 0 |
| in the same stretch; Ctrl+C typed | 2 | not a signal: the shell read it as a key at its first screen | the start went on | | |

- **In the ten runs that ended, the host left by itself and the shell
  waited for it.** The shell was gone 4 to 10 ms after the host, with exit
  code 130, and ended the host in none. In all 13 runs the console modes
  were as before the run and nothing was left running.
- **The wait must be the application's bound, not the spike's 5 s.** These
  runs set `HANDOFF_BOOT_EXIT_WAIT_S=120`. An application that was still
  mounting its first screen took 6.75 and 9.70 s over its ordinary exit;
  with the spike's default the shell would have ended it in both runs.
- **An interrupted app build left the profile usable.** At the Ctrl+C none
  of the profile's ten databases existed yet (1 run) or three did (4 runs),
  each with `integrity_check` ok. A second start on the same profile came
  up, took a turn and saved the whole reply, in 11 of 11 tries: every run
  in the table but the last row's two (`live-bootsig-*-again`). The first
  screen came after 22.6 to 31.3 s, the
  exit codes were 0, and all ten databases were there with
  `integrity_check` ok and the table counts of an uninterrupted start. What
  was interrupted is the making of databases in a new profile. A pending
  migration of an older database was not.
- **Until its handlers are set the application has Python's rule,** as it
  has today without the shell: a traceback that ends in `KeyboardInterrupt`
  on the terminal, and the exit code Windows gives a process ended by
  Ctrl+C. It sets them in its main, after it has asked the terminal about
  images and before it builds the app, which began 12.9 to 17.9 s after
  the shell started here. From there its own handler answers: `Received
  signal 2 outside the app's lifetime; unwinding.` in its log, exit code
  130.
- **Whether a typed Ctrl+C is a signal depends on the moment, because the
  application changes the console's input mode twice before its first
  screen.**
  - While it asks the terminal which image protocol it has
    (`warm_up_image_protocol`, TASK-1650) the input is in a mode of that
    code's own (`0x200`), and the code reads the reply itself, for up to
    2 s when the terminal does not answer. The pseudo-terminal does not. A
    Ctrl+C typed then was read by that code and dropped.
  - From the moment Textual takes the terminal to the shell's first screen,
    7.8 to 10.1 s here, the input is in Textual's mode. A Ctrl+C typed then
    is a key, and nobody reads it until the shell does at its first screen
    (2 of 2). It does not stop the start. A signal sent in that stretch
    does. This stretch is the spike's order of start. ADR-385 has the shell
    draw and read from the beginning and the host start hidden.
- **The application uses the terminal while it starts, before Textual
  does.** Its start log lines are written there: the screen held 26 to 39
  lines of a 40-line screen at the end of the ten runs that ended (log
  lines, and in the import runs Python's traceback). And it asks the
  terminal a question and reads the answer itself (above). The spike's
  shell neither draws nor reads before the host's first report, so neither
  clashed with it. A shell that draws first would have both on its screen
  and in its input. This is read from these runs and from the code; no run
  showed the clash. The owner decided it the same day (ADR-385 Q8, now in
  rule 2): until its first show the host leaves the terminal alone, and
  the shell asks the terminal and passes the answer on. That was built the
  next day, and runs with the rule off then showed the clash
  ([the shell on screen first](#the-shell-on-screen-first)).

### Limits

- A pseudo-terminal, Windows. In a window:
  [HAND_CHECKS.md](HAND_CHECKS.md), part 7.
- The full application was run with one signal, not two.
- These runs had the earlier order of start: the shell took the terminal
  only after the host's first report, did not ask the terminal about
  images, and its host was not silent. The order ADR-385 Q8 asks for is
  [below](#the-shell-on-screen-first).
- Before the first screen the full application was interrupted once at
  each moment in the table, 13 runs in all, in a new profile. A pending
  migration of an older database was not interrupted, and a Ctrl+C in the
  first second, before Python runs, was tried with the minimal child only.
- On its way out from the hidden state Textual resumes its driver before it
  stops it. Whether its screen shows for a moment before the shell puts the
  terminal back was not looked at; no screen was seen.
- A program the host starts on the same console can change the console's
  input mode. If it turns processed input on while the shell holds the
  terminal, a typed Ctrl+C is a signal again and ends the session by this
  rule. That is what happens today with Textual alone. Whether any tool or
  server the application starts does so was not looked at.
- Ctrl+Break and a closed window are left to Windows, as before.
- The Python stand-in shell is unchanged.
- Linux has its own form of all this (`SIGINT`, the terminal's `ISIG`
  flag). It is part of the Linux check.

## The shell on screen first

ADR-385 rule 2, as the owner decided it on 2026-12-12 (Q8): until its first
show the host leaves the terminal alone, and the shell asks the terminal
about images and passes the answer on. Built in the spike on 2026-12-13
behind `HANDOFF_SHELL_FIRST=1`; without it the order is the one every
section above ran. The runs of this section drew the host's first screen
at its first show; later the same day that became a control
(`HANDOFF_FIRST_FRAME=show`), and by default the host now makes that
screen while it is hidden
([the first show](#the-first-show-after-a-quiet-start)). The harness
answered as a terminal would
(`--terminal-answers`); every earlier run had a terminal that answers
nothing. Product code is unchanged. The machine was at 13 to 56% CPU at
the start of the seven runs that recorded it.

### Times per action

The full application in a new profile, both orders on the same day
(`results/live-first-*.json`). "Before" is the order of the sections above:
the host first, and the shell on screen at the host's first report
(`live-first-old-*` and `live-first-raw-old*`, with a terminal that answers
unless the cell says otherwise).

| Action | Shell first | Before |
| --- | --- | --- |
| Launch to the shell's first frame | 2.4 to 4.3 ms in the shell, 29 to 119 ms seen from outside (18 runs) | 15.5 to 18.6 s (5 runs); 21.2 to 22.5 s with a terminal that answers nothing (3 runs) |
| The shell asks the terminal and has the answer | 6.2 to 9.6 ms (17 runs); 1005 ms with a terminal that answers nothing (1 run, the shell's 1 s bound) | the shell does not ask |
| Launch to the host's first report | 15.5 to 20.2 s, median 16.9 (18 runs) | 15.5 to 18.6 s, median 16.7 (5 runs) |
| `l` to the host's report that the application is shown, the first time | 355 to 1417 ms, median 833 (11 runs) | 357 to 1305 ms, median 670 (5 runs) |
| `l` to the application's first text on the terminal, the first time | 913 to 1606 ms, median 1372 (11 runs) | 105 to 1053 ms, median 206 (5 runs) |
| Ctrl+C or `q` while the host starts, to the host gone | 81 ms to 4.5 s by the moment; 13 of 13 starts stopped | 0.4 to 9.7 s in 10 of 13; the other 3 went on (2026-12-12) |
| A second start after a stopped one, to the host's first report | 11.1 to 15.1 s (13 of 13 came up) | not run on the same day |

Stopping a start, by the moment (`results/live-first-stop-*.json`). Times
are from the key, or from the signal in the one run where the helper sent
it:

| The application was | Runs | What answered the signal | Host gone | Shell gone, terminal back | Host exit code |
| --- | --- | --- | --- | --- | --- |
| importing, 2.1 and 5.1 s after it started | 2 | Python's own `KeyboardInterrupt` | 81 and 296 ms | 91 and 304 ms | `0xC000013A` |
| in its main for 0.4 s, its handlers not yet set | 1 | Python's own `KeyboardInterrupt` | 344 ms | 358 ms | `0xC000013A` |
| building the app, 0.1 to 3.3 s in; one of them stopped with `q` | 5 | the application's handler, which unwinds | 0.32 to 2.81 s | 0.33 to 2.83 s | 130 |
| in Textual's run for 0.3 s, never shown | 1 | the application's handler, which unwinds | 729 ms | 742 ms | 130 |
| mounting its first screen, never shown, 1.1 to 3.1 s in; one signal sent by the helper | 3 | the application's ordinary exit | 2.44 to 4.49 s | 2.44 to 4.50 s | 0 |
| in the same stretch; Ctrl+C typed twice, 1.0 s apart | 1 | the ordinary exit, then the hard exit at the second | 1030 ms, 29 ms after the second | 1039 ms | 130 |

The minimal child (`results/first-min-*.json`): the shell's first frame
after 2.7 to 2.8 ms, the terminal's answer in 7.9 to 9.4 ms, the first show
14 to 20 ms after `l` (6 runs).

### How it is built

- **The shell** takes the terminal before it starts anything, draws a
  starting screen, and asks the terminal three questions in one write: the
  Kitty graphics query, the cell size (`CSI 16 t`) and the primary device
  attributes, which every terminal answers, as the end mark. It reads the
  replies itself with the console's input in the mode replies need, for at
  most 1 s (`HANDOFF_ASK_TIMEOUT_MS`), then starts the host. These are the
  questions `textual_image` asks today.
- **What the shell passes to the host**, in its environment: whether the
  terminal answered, Sixel, Kitty graphics, the cell size, the terminal's
  size, and the console modes the session began with.
- **The host** (`quiet_start.py`, first import) points Python's `stdout`
  and `stderr` at a start log beside the shell's log. `child_full.py`
  gives `textual_image` the shell's answer before the application imports
  it, so it asks nothing. Textual's driver does not start, and every write
  it makes is dropped and counted, until the first show; the first show
  starts the driver for the first time.
- **While the host starts the shell draws and reads.** `q` or Ctrl+C is a
  key there. The shell sends the host a Ctrl+C signal and waits for the
  host's own exit, as long as the application's bound allows (120 s). A
  second Ctrl+C sends a second signal. A Ctrl+C typed while the shell is
  still asking the terminal ends the shell before any host exists.
- **A host that ends while it starts** has no terminal to print to. The
  shell puts the terminal back and prints the last 12 lines of the start
  log under a line that says so, and ends with the host's exit code.

### What the runs show

- **Nothing but the shell reached the terminal before the first show.**
  18 starts of the full application: 634 looks at the screen found no line
  the shell had not drawn, and 1180 samples of the console's modes were all
  the shell's. On the wire each run had one Kitty question, one cell-size
  question, two attribute questions and one cursor question; the second
  attribute question and the cursor question are the pseudo-terminal's own.
  The application asked nothing. Its 24 start lines were in the start log.
- **Keys typed during the start were read by the shell.** One key every
  half second (`x`, Up, Enter, `y`, Down, Tab in turn), 222 keys in six
  runs: 220 read as keys by the shell, and 2 typed while the shell was
  asking a terminal that answers nothing, which that read took and counted.
- **The application used the answer it was told.** `textual_image` chose
  its Sixel class when the terminal said Sixel, its Kitty class when the
  terminal answered the Kitty question, and half cells otherwise, with the
  terminal's cell size (`image_class` in the results). When the terminal
  answered nothing it was told so and used half cells with its default cell
  size. No image was drawn in any run.
- **With the rule off, the clash the earlier section predicted is there**
  (`results/live-first-ctl-*.json`; the application asks and writes, the
  shell draws and reads; 8 runs).
  - The application's start lines were on the shell's screen: 58 to 221
    different lines a run that the shell had not drawn.
  - With keys typed during the start, the application's question did not
    end while the typing went on in 4 of 6 runs: 83 and 85 s where the
    typing stopped after 90 s, and not within 240 s where it went on for
    240 s. The host never reported in those two. `textual_image` gives each
    read 2 s, not the whole question, and the reply it waits for had been
    read by the shell (read from its code, `capture_until_primary_da`). In
    the other 2 runs the application got the reply first, and 2 typed keys
    in each went to a reader that was not the shell.
  - With no key typed (1 run) the question failed after 2.9 s, and the
    shell had read 5 characters nobody typed: the terminal's reply.
  - With the application told the answer but neither hidden nor quiet (1
    run): no question, 73 lines on the shell's screen, and Textual's input
    mode in 15 of 67 samples.
- **Every start that was interrupted stopped, and the profile started
  again.** 13 of 13 (table); the two moments at which a typed Ctrl+C was a
  key that nobody acted on are gone, because the application no longer
  asks the terminal and Textual no longer takes the input before the first
  show. In all 13 the host left by itself, the shell ended none and exited
  with code 130 (the host's own codes are in the table), no line but the shell's was on the screen, the console
  modes were as before the run and nothing was left running. The second
  start on each profile took a turn and saved the whole reply; all ten
  databases were there with `integrity_check` ok.
- **A host that failed while starting was shown by the shell.** The full
  application raised in its main (1 run): the shell printed its line and 12
  of the 28 lines in the start log, the error among them, 7.5 s after
  launch; both exit codes were 1 and the console modes were as before.
- **The application's first text comes about a second later at the first
  show.** The host's "shown"
  report comes about as soon as before (table), but the application's
  first text is on the terminal about a second later than before. In the
  two runs of each order whose terminal output was kept, the first text
  came 765 and 850 ms after Textual started, against 84 and 105 ms before:
  there Textual had painted once at the start, and its first show was a
  repaint. Traced later the same day: the time is not the paint
  ([the first show after a quiet start](#the-first-show-after-a-quiet-start)).
- **Whether the start itself is slower or faster was not shown.** Launch to
  the host's first report was within the spread of the runs in both orders
  when the terminal answers. When it answers nothing the old order waits
  for it in the application (3.8 s from its main to the app build, against
  0.7 to 1.7 s in every other run); the shell's bound for the same wait is
  1 s.
- **The earlier cases still pass with the shell first.** The full
  application: a streamed reply with four hides and three shows during it,
  the reply on screen from start to end, a late Enter, a Ctrl+C signal
  hidden and on screen (host gone 556 and 544 ms), the shell ended during a
  reply, and 300 Ctrl+C written across five switches, all read as keys (7
  runs, `results/live-first-reg-*.json`). The minimal child: the 20 kill,
  signal and Ctrl+C cases of `hand_check_pty.py`
  (`results/hand-pty-first-*.json`).

### What the rule brought with it

Building the rule added things it does not name; ADR-385 rule 2 lists
them. They are in the spike, and the owner has not reviewed them. The last
one here is about the pseudo-terminal, not about the rule.

- **The shell must pass the console's start modes to the host.** The host
  used to read them at its own start. With the shell first the console is
  already in the shell's raw mode by then, and a host that outlived the
  shell put that mode back: the console was left in `0x98` in 8 of 8
  shell-loss cases (`results/hand-pty-firstb-*.json`), and in its start
  mode in 8 of 8 once the shell passed the modes on.
- **The host must watch the shell from its own start, not from its first
  screen.** A shell ended while the host started left the host starting,
  hidden, with nothing on the terminal; it was gone only when the console
  closed 40.2 s later (`results/first-min-loss-before-fix.json`). Now a
  thread started with the host's first import waits on the shell's
  process, puts the terminal back and ends the start by the application's
  Ctrl+C rule. Minimal child, 5 runs: the terminal was back 9 to 14 ms
  after the shell was ended and the host was gone after 52 to 57 ms, after
  3.0 s when its exit takes 3 s, and after 5.0 s by the spike's bound when
  it ignores the signal. Full application, 3 runs
  (`results/live-first-loss-*.json`): the terminal was back after 230 ms
  while it imported, 3 ms while it built the app and 1.6 s while it
  mounted its first screen, and the host was gone after 0.4, 2.3 and 3.0 s.
  The watch runs inside the host's interpreter and waits when that is
  busy; the 1.6 s was not traced further.
- **`textual_image` has to be told through its private cache**
  (`probe_terminal._result`). It has no public way.
- **The pseudo-terminal asks the terminal for the cursor position** when a
  program reads the screen's state after a write the pseudo-terminal passed
  on without knowing it, and holds all output until the answer comes, about
  0.5 s when none does. The shell's first redraw after its question took
  507 ms with a silent stand-in and 3.5 ms once the harness answered. Every
  earlier run had the silent stand-in; a real terminal answers.

### Limits

- A pseudo-terminal, Windows, and a harness that plays the terminal. No
  real terminal's answers were read, and no image was drawn.
  [HAND_CHECKS.md](HAND_CHECKS.md) says how to start a run this way in a
  window.
- The quiet start covers Python's `stdout` and `stderr`. A write straight
  to the console by a library, or by a program the host starts, is not
  stopped; none was seen in these runs. A later look found one:
  `textual_image` writes a Kitty picture that way, and a first screen with
  such a picture put it on the shell's screen in this build
  ([the first show after a quiet start](#the-first-show-after-a-quiet-start),
  which holds it back).
- The start log also takes what the host prints after its first show. A
  fault in the spike's own first try showed what that means: its host
  crashed at the first show, Textual's traceback went into the log, the
  host's exit code was 0, and the shell said nothing.
  [The next section](#a-crash-of-textuals-ui) is what was built for it.
- Stopping a start was run once at each moment in the table, in a new
  profile. A pending migration of an older database was not interrupted.
- What `q` and Ctrl+C do on the starting screen, and that a Ctrl+C during
  the terminal question ends the shell at once, are the spike's choices.
- The shell's question is bounded at 1 s, and a terminal that answers
  later than that was not tried; its late reply would be read as keys.
- With the flag off, the shell and the host behave as in the sections
  above. The Python stand-in shell is unchanged.
- Linux: the questions and replies are the same bytes; the terminal modes
  and the signal are not. Part of the Linux check.

## A crash of Textual's UI

The gap the section above left open: after a quiet start the host's
traceback goes to its log, the application's entry points end with exit
code 0 after a UI crash (`tldw_chatbook/app_entry.py` calls `run()` and
drops Textual's return code), and the shell said nothing. Built in the
spike on 2026-12-13: the host tells the shell, the shell shows the crash
while the host shuts down, and both end with an exit code that is not 0.
The owner has not reviewed the design. The crash is a test exception on the
UI thread (`HANDOFF_TEST_UI_CRASH`), under the pseudo-terminal with the
harness playing a plain terminal. Product code is unchanged.

### Times per action

The full application in a new profile, the shell first
(`results/live-crash-*.json`). Times are from the host's record of the
crash. "On screen" is two runs that crashed 2 s after the first show and two
that crashed while the first show was being made; "hidden" is two that
crashed 2 s after a return to the shell and two that were never shown.
Found later: in the two never shown the crash, set for 2 s after the hide,
came 28 and 42 s late, because a host hidden at its start spins
([below](#a-host-hidden-at-its-start-spins)). The times in the table are
from the crash and stand.

| Action | Host on screen (4 runs) | Host hidden (4 runs) |
| --- | --- | --- |
| The shell has heard of the crash | 2.0 to 10.5 ms | 10.2 to 16.8 ms |
| Textual has left the terminal | 186 to 671 ms | 144 to 175 ms in 3 runs, 5.75 s in one |
| The shell's screen with the error is on the terminal | 197 to 697 ms | 18 to 22 ms |
| Textual's run has returned: the application's shutdown is done | 0.76 to 3.40 s | 0.83 to 7.80 s |
| The host is gone | 0.98 to 3.62 s | 1.08 to 8.63 s |
| The shell is gone: terminal back, error and log lines printed | 0.98 to 3.63 s | 1.09 to 8.64 s |

Before, which is the same build with the report off
(`live-crash-noreport*.json`, 2 runs): the shell printed nothing about a
crash, and both exit codes were 0.

The shutdown made slow on purpose, and Ctrl+C on the shell's screen
(`HANDOFF_TEST_SLOW_CRASH_EXIT_S`, one run each):

| Case | Full application | Minimal child |
| --- | --- | --- |
| Shutdown 12 s longer | host gone by itself after 16.2 s; the shell's screen sampled 280 times, no line but the shell's | after 12.2 s; 226 samples, none |
| One Ctrl+C, 1.2 s after the crash | host gone 1.3 s after the key, exit code 130; the 8 s stretch was cut short | the 6 s stretch ran in full; exit code 130 |
| A second Ctrl+C a second later | host gone 45 ms after it, exit code `0xC000013A` | 13 ms after it, exit code 130 |
| The host does not end within the shell's bound (set to 4 s) | not run | the shell ended it 4.03 s after the crash and said so; the log had the traceback |

The minimal child (`results/crash-min-*.json`, one run per moment): the
shell heard after 3.1 to 10.0 ms, Textual left the terminal after 111 to
208 ms, the shell's screen was there after 154 and 223 ms (on screen) and
9 and 12.5 ms (hidden), and the host was gone after 0.19 to 0.27 s.

### How it is built

- **The host says so at the crash.** Textual sends every exception nothing
  handled to one place (`App._handle_exception`) and then shuts down. The
  mixin overrides it: it sends the shell `ui_crashed` with the first line
  of the error, and then writes a plain traceback to the host's log.
  Textual's own traceback is left out of the log, because it prints every
  frame's local variables (`HANDOFF_CRASH_LOCALS=1` keeps it).
- **The host says when Textual has left the terminal.** Textual's driver
  leaves application mode before the rest of the shutdown runs. After a
  crash the mixin's driver joins Textual's writer thread there, drops every
  later write, and sends `ui_stopped`. From that message on the host writes
  nothing to the terminal.
- **The shell shows the crash while the host shuts down.** At `ui_stopped`
  the shell takes the terminal (state `ENDING`), draws the error and a
  count of seconds, and reads keys. If the host was hidden the shell holds
  the terminal already and draws at `ui_crashed`; it takes the terminal
  again at `ui_stopped`, because Textual's stop resets the console's input
  mode even when it was hidden. Ctrl+C on that screen sends the host a
  Ctrl+C signal, which the application answers by its own rule.
- **The shell waits for the host's own exit,** as long as the application's
  bound allows (`HANDOFF_BOOT_EXIT_WAIT_S`, 120 s). It used to end a host
  10 s after its channel closed.
- **At the end** the shell puts the terminal back and prints the error, how
  the host ended, the last 12 lines of the host's log and where that log
  is. Its exit code is the host's, and 1 if the host's was 0.
- **The exit code is the fallback.** The entry points of the children pass
  on Textual's return code after a crash (`ui_crash_exit_code()`), so a
  shell that got no message still sees a code that is not 0 and prints the
  end of the log.
- `HANDOFF_UI_CRASH_REPORT=0` turns all of it off in the host (control
  run). `HANDOFF_TEST_UI_CRASH=WHEN[:SECONDS]` raises an exception on the UI
  thread: `shown`, `first-show`, `hidden` or `never-shown`.
  `HANDOFF_TEST_SLOW_CRASH_EXIT_S` makes the shutdown after it slow.

### What the runs show

Full application, 16 runs with a crash; minimal child, 17.

- **The shell said so every time the host reported:** 14 of 14 and 15 of
  15 runs. It printed the error line and how the host ended, and after a
  quiet start 12 lines of the host's log. Exit codes were 1 and 1, or 130
  and 130 after a Ctrl+C (`0xC000013A` once, below).
- **Nothing but the shell's lines was on its crash screen:** 794 samples
  in 12 runs of the full application and 685 in 13 of the minimal child,
  from the screen's first frame until the host was gone. That frame was on
  the terminal 10 to 26 ms after Textual's last byte (16 runs).
- **Keys typed there were read by the shell:** 36 of 36 and 18 of 18.
- **The console modes were the start's after every run** (33 of 33), and
  no host was left running.
- **The plain traceback was in the log** in each of the 25 runs with a
  quiet start and the report on, also where the shell ended the host
  before its shutdown had finished.
- **Textual's boxes of local variables were in no log** (11 and 11 runs).
  They were in all three that asked for Textual's own traceback
  (`HANDOFF_CRASH_LOCALS=1`), and with the report off in both runs that
  crashed on screen, as before this work.
- **The profiles were whole.** All 10 databases of each of the 16 profiles
  passed `integrity_check` after the crash. Four of them were started
  again: the host's first report came after 16.1 to 18.4 s, each saved a
  streamed turn whole, and the databases passed again.
- **The earlier order (host first) reports a crash too:** the shell
  printed its two lines and ended with code 1 (4 runs). It has no crash
  screen there, because the host prints to the terminal itself.
- **The earlier cases still pass** (`results/crash-regress-summary.json`,
  81 runs, none failed): the 20 helper cases in each order; late keys in
  each order (420 typed late in each, all read by the shell in order, none
  by Textual), 20 switch cycles and a quit from Textual; 21 starts, stops
  and shell losses of the minimal child with the shell first; and 16 runs
  of the full application (a streamed turn hidden and on screen, a late
  Enter, a signal hidden and on screen, the loss of the shell, a Ctrl+C
  flood with no signal, two starts with 91 of 91 keys read by the shell, a
  failed start, two stopped starts and their second starts, and a streamed
  turn and a signal in the earlier order).

### What building it found

- **After a crash while hidden, Textual's traceback was printed nowhere.**
  Textual points `sys.stderr` at its own capture while it runs, and
  `App.suspend()` points it at the console for the length of the hold. A
  crash inside the hold unwinds the two out of order and leaves the
  capture in place, so the print at the end of the shutdown is lost
  (`results/crash-min-before-fix-*.json`: 2 lines in the log, none of them
  the traceback). It is so in the earlier order as well. The host now
  writes a plain traceback itself, at the crash.
- **A host that is ended during its shutdown left no traceback either,**
  because Textual prints it last. Same fix.
- **Textual's traceback prints the local variables of every frame.** On a
  terminal that is what Textual does today. After a quiet start the same
  print would go to a file on disk. The spike leaves it out and keeps the
  plain one.
- **Writing the traceback can be slow.** It took 2 to 13 ms in 10 runs of
  the full application and 0.41 and 0.46 s in the two that crashed during
  the first show (not traced). The host tells the shell before it writes;
  in a run of the same day that wrote first, the shell heard 0.33 s late.
- **A hidden host's stop still resets the console's input mode,** so the
  shell takes the terminal again when Textual has stopped (once in each of
  the 9 hidden runs).
- **How long Textual keeps the terminal after a crash varies.** It was
  0.1 to 0.7 s in 13 of 14 runs of the full application and 5.75 s in one
  that crashed while it started hidden (not traced; that host was spinning,
  see [a host hidden at its start spins](#a-host-hidden-at-its-start-spins)).
  When the host is on
  screen the shell cannot draw before that, and the user sees Textual's
  last frame, as today.
- **What one Ctrl+C does depends on where the host's shutdown is.** It is
  the application's own rule (`Utils/app_shutdown.py`, TASK-19561): a
  first signal asks the running app to exit, or unwinds the main thread
  with `SystemExit(130)` when no app is registered any more; a second
  ends the process. After a crash the first can therefore do nothing (the
  exit is under way; seen in two runs of the same day, where the 8 s
  stretch ran in full) or cut the rest of the shutdown short (the two runs
  in the table). The application's handler ran 0.02 to 0.97 s after the
  shell sent the signal (6 runs, not traced). The second Ctrl+C in the
  table arrived while the interpreter was exiting, hence `0xC000013A`.

### Limits

- A pseudo-terminal, Windows, and a harness that plays the terminal.
  Nothing here was seen in a real window; [HAND_CHECKS.md](HAND_CHECKS.md)
  part 9 has the steps.
- One kind of crash: a test exception on the UI thread, at four moments.
  Not run: a crash during a streamed turn or with an approval waiting, an
  exception in a worker thread, and an error that brings its own rendering
  (a stylesheet error), which Textual sends down another path.
- A host that crashes and never leaves the terminal was not tried. The
  shell would wait for the application's bound (120 s) and then end it.
- The slow shutdown is a stand-in that blocks the UI thread. What the
  application's own long shutdown does with a Ctrl+C was not run.
- The exit code is passed on by the spike's children, and only for a
  crash. The product's entry points drop it; that is a product change.
- The shell shows no local variables, where Textual shows them today.
  Whether it should is open.
- The shell prints the log's last 12 lines. Lines the application wrote
  after the traceback would push it out of them; none were written in
  these runs. The shell prints the log's path as well.
- The earlier cases were run again before two last changes that only run
  after a crash: the report sent ahead of the traceback write, and the
  harness's screen sampler.
- One run of an earlier build of the same day saw the crash screen's
  first frame about 130 ms after Textual's stop. No raw output was kept
  from it, and the 16 runs here show 10 to 26 ms.
- Linux: the messages are the same; the terminal modes and the signal are
  not. Part of the Linux check.

## The first show after a quiet start

The section above found the application's first text about a second later
at its first show than in the earlier order, and did not trace it. Traced
on 2026-12-13, with one thing built for it: the host makes its first
screen while it is hidden (`HANDOFF_FIRST_FRAME=settled`). It was built
behind that flag, and the runs below set it by hand, all but those under
"The new default, run again". The owner then chose to make it the default
("Yes, make default", 2026-12-13), so a start with the shell first now
does this with nothing set, and `HANDOFF_FIRST_FRAME=show` is the control that draws the first
screen at the first show. "Drawn at the show" below is that control, the
default when the runs were made. The owner has not reviewed the design's
wording in ADR-385. Product code is unchanged.

The trace found something larger than the second. **A host that is hidden
at its start uses one whole core until it is first shown, in every build of
this spike so far and in either order,** and its start-up work stands still
meanwhile ([below](#a-host-hidden-at-its-start-spins)). The cause is in the
application. A first screen made while hidden avoids it at a start with
the shell first. The earlier order, which the spike still runs without
`--shell-first`, spins at its first hide as before.

The full application ran in a new profile each time, under the
pseudo-terminal with the harness playing a plain terminal unless a row says
otherwise. The machine was busier than for the section above: 17 to 69% CPU
at the host's first report (median 36, 58 runs), and launch to that report
took 15.9 to 30.6 s (median 20.6, 53 runs with the shell first) where the
section above had 15.5 to 20.2 s.

### Times per action

`l` was pressed at one of three moments after the host's first report
(`results/live-firstshow-*.json`). "Drawn at the show" is the quiet start
as the section above built it. Times are from the key.

| Action | Drawn at the show | Made while hidden |
| --- | --- | --- |
| `l` at the host's first report, to the application's first text | 1170 to 1801 ms, median 1473 (9 runs) | 1061 to 2474 ms, median 1565 (8 runs) |
| the same, to the host's report that it is shown | 639 to 1602 ms, median 1152 | 511 to 2187 ms, median 1428 |
| `l` when the host says its first screen is made, to the first text | the host does not say | 15 to 56 ms in 12 of 14 runs; 812 and 941 ms in 2 |
| the same with the application's screen pre-import off | | 19 to 24 ms (3 runs) |
| `l` 6 s after the first report, to the first text | 74 to 176 ms, median 110 (6 runs) | 18 to 58 ms, median 22 (4 runs) |
| the same, to the host's report that it is shown | 817 to 1291 ms, median 1051 (6 runs) | 18 to 307 ms, median 26 (4 runs) |
| The second show, to the first text | 16 to 49 ms, median 26 (16 runs) | 16 to 62 ms, median 23 (37 runs) |
| The host's first report to its first frame, made unseen | no frame before the show | 1.2 to 2.3 s, median 1.6 (24 runs) |
| The host's first report to "the first screen is made" | the host does not say | 2.3 to 5.2 s, median 3.2 (14 runs) |
| Host CPU from the first report to an `l` 6 s later | 6.4 to 6.6 CPU-s (6 runs) | 4.9 to 6.7 CPU-s (4 runs) |
| Host CPU in the 3 s after that `l` | 3.2 to 4.1 CPU-s | 1.0 to 1.7 CPU-s |
| Host CPU while hidden, from 2 s to 30 s after the hide | 29.0 CPU-s (1 run) | 6.3 CPU-s (1 run) |
| of that, in the last 10 s | 10.4 CPU-s | 0.05 CPU-s |
| Passes of Console's section size check in 30 s hidden | 327 thousand | 91 |

The earlier order on the same day, in which the host starts on screen: `l`
at its first report, first text after 225 to 262 ms (3 runs); `l` 6 s
later, after 88 and 862 ms (2 runs).

The minimal child (`results/firstshow-min-*.json`), whose first show was
never slow: 18 to 30 ms to the first text drawn at the show, 13 to 62 ms
made while hidden (4 and 7 runs).

### A host hidden at its start spins

Found when one of the earlier cases failed with the first screen drawn at
the show, the default at the time: a test crash set for 2 s after a hidden
start had not come after 62 s. Traced with
a probe loaded into the host (`probe/sitecustomize.py`) and with `py-spy`
(`results/firstshow-spin-summary.json`).

- **What spins.** The Conversations section of Console's left rail
  (`Widgets/Console/console_bounded_section.py`). Its list was laid out 14
  lines high and then wanted 13. `_reconcile` sets the new height and asks
  to run again after the next refresh (`_wait_for_reconcile_layout`,
  `request_reconcile`, `call_after_refresh`). While updates are held,
  Textual runs "after refresh" work without a layout (`Screen._on_idle`).
  So at the next pass the height is still 14, and the pass repeats: 10 to
  16 thousand times a second (4 runs), until a layout comes.
- **When.** From about 1 s into the first hide of a start, in both orders.
  With the shell first, as the section above built it: 59 thousand passes
  in 5.8 s and 327 thousand in 30 s (2 runs; two more had 32 thousand
  after 3.5 s and after 5 s). In the earlier order, where the host is on screen first and hides
  at its first report: 74 and 75 thousand in 5.8 s (2 runs). It ended at
  the first show (no pass from 2 s after it on, 4 runs) and did not come
  back in a second hide (3 runs), nor in the five hides of a streamed reply
  (2 runs: about 30 passes a second, as on screen).
- **What it costs.** One core for as long as the host stays hidden (table).
  The UI thread held the interpreter in 82 and 85% of samples and some
  thread held it in 97% (2 runs of about 10 s); in the control some thread
  held it in 4%.
- **What it holds up.** The application's worker threads get the
  interpreter rarely, and the file checks they make at the start crawl.
  One such job reads the sizes of three database files
  (`Utils/db_status_manager.py::update_db_sizes`). It had not finished 30 s
  into the hide (1 run; not after 10 s in 2 more, nor after 5 s in a
  fourth). The application's
  message pump waits for that job, and what is queued through the pump
  waits with it: timer callbacks and "after refresh" work. In 8 of 8 runs
  hidden for 5.6 s or longer in this mode the count of "after refresh"
  calls stood still from 1.8 to 2.5 s into the hide. With the first screen
  made while hidden the job was done within 3 and 5 s of the hide (2 runs),
  and the count ran on in 25 of 26 runs.
- **What it explains above.** The "shown" report 0.8 to 1.3 s behind an
  `l` pressed 6 s into the hide, and the 3.2 to 4.1 CPU-s after it: that is
  start-up work the spin had held up. In the profiled run the first text
  was up after 108 ms and the UI thread was then busy from 450 to 890 ms
  after the key, in the build of the local skill trust service.
- **What it changes in "A crash of Textual's UI".** The test crash of the
  "never shown" runs is a timer callback set for 2 s. It came 10 to 46 s
  late in all 8 such runs of that day's builds and was not noticed, because
  that section's times are taken from the crash; they stand. The one wait
  of 5.75 s for Textual to leave the terminal was one of those runs;
  whether the spin made it was not checked. With the first screen made
  while hidden the same crash came 0.1 to 0.8 s late (3 runs).
- **What it does not touch.** Hides after a first show: the turn costs of
  the earlier sections were all measured there. The minimal child, which
  has no such section.
- **Why a first screen made while hidden avoids it.** The hold begins when the first screen has
  settled, so the section has its height by then (91 passes in all, none
  after 5 s; 1 run).
- **Not fixed.** The fault is in the application: a section that needs a
  layout queues itself again at once when no layout can come. For a screen
  covered by another screen the application already waits for the screen's
  layout signal instead (`_wait_for_reconcile_layout`); held updates are
  not treated that way. A section whose height changes during a later hide
  would start the spin again. None did in these runs, so that is not
  tested.

### Where the second goes

The section above guessed "the first paint". It is not the paint.

- **Layout and paint are small.** At a first show that draws for the first
  time, each layout took 20 to 70 ms and each paint 12 to 38 ms. Made while
  hidden, the first screen took 116 to 218 ms of layout and 92 to 328 ms of
  paint in all, over 6 to 17 frames (14 runs).
- **The host's first report comes before the application's start is over.**
  With the shell first the host reports as soon as Textual has mounted the
  app. In the 10 s after that report the UI thread was busy for 2.0 to
  2.8 s (8 runs with the first screen made while hidden, sampled every
  5 ms). The application's own functions in those samples: the build of
  the local skill trust service
  (`app_skill_wiring.py::_build_local_skill_trust_service`), 0.21 to 0.65 s
  in 8 of 8 runs; the deferred wiring of the collections capture services
  (`app_collections_wiring.py`), 0.19 to 0.38 s in 8 of 8; the workspace
  agent provisioning wiring, up to 0.3 s in 2 of 8. The rest is Textual
  mounting and styling the first screen. No frame exists until 1.2 to 2.3 s
  after the report, so an `l` pressed at the report cannot show text sooner
  than that, whatever the host does while hidden.
- **A background thread of the application keeps the interpreter.** The
  application imports its other screens ahead of use on a thread
  (`app.py::_preimport_screens`; TASK-21113 and TASK-22214 measured and
  paced it). While one of those imports runs, no other thread of the host
  runs. In 4 of 4 runs sampled for it there was one such stretch of 0.86 to
  0.93 s, 3.7 to 4.5 s after the host's first report, and three or four
  shorter ones of 0.06 to 0.42 s in the same 10 s. A show that lands on
  the long one waits for it: the 2 of 14 above. A key typed at the
  application in that stretch waits the same way today. With the
  pre-import off (`TLDW_SCREEN_PREIMPORT=0`, 3 runs) the one stretch left
  was 68 to 207 ms, and the three shows took 19 to 24 ms.
- **In the earlier order the report came later.** There the host was on
  screen from its own start and reported 27.3 to 37.1 s after it began (5
  runs), against 15.2 to 29.7 s with the shell first (42 runs); 2.0 to
  3.1 s of that was its read of the keys typed during the start. By then
  the application's start was over and a frame existed, so its first show
  was a repaint.

### How it is built

- **Made while hidden** (`HANDOFF_FIRST_FRAME=settled`, the default). After a hidden
  start the host does not hold updates at once. Textual lays out and
  renders as it would on screen, and the driver drops every byte, as it
  does for the whole hidden start. The host watches in 50 ms turns of its
  event loop. When for 400 ms no frame was made, no worker of the
  application started or ended and no turn came late, it holds updates as
  in any hide and tells the shell `prepared`. The wait is bounded at 20 s.
  A show asked for earlier is not held back: it goes ahead with what
  exists.
- **The shell** logs the message and shows `first_screen=preparing`,
  `ready` or `shown` on its status line. It does nothing else with it.
- **A library's own writes to the console are held.** `textual_image`
  writes a Kitty picture's data and its placement to the console's stream
  itself, past Textual's driver, the first time the picture is rendered
  (`renderable/tgp.py::_send_tgp_message`). A hidden host that renders
  would put that on the shell's screen. In a host that starts hidden a
  stand-in takes the place of `sys.__stdout__`: Textual's driver writes
  through it as before, and what any other code writes to it while the
  host is hidden is kept, in order, up to 8 MiB. At the next show the
  driver writes it out after Textual has switched to its own screen and
  before its first frame. The host's own repair of the terminal after
  shell loss writes to the real stream.
- **The size** is the one the shell passed at the start. If the window
  changed since, the first show lays out again.

### What the runs show

- **The gain is for a show asked for after the first screen is made.**
  Then the first text was up in 15 to 58 ms in 16 of 18 runs, against 74
  to 176 ms, and the host's "shown" report followed within 18 to 307 ms,
  against 0.8 to 1.3 s. The other 2 landed on the screen pre-import
  (above).
- **A show asked for at the host's first report gained nothing.**
  Four pairs run in turn: 1.06 to 1.63 s to the first text with the
  screen made while hidden, 1.17 to 1.47 s drawn at the show. Over all
  runs 1.06 to 2.47 s (8) against 1.17 to 1.80 s (9); the two of 2.4 s
  were among the first four, on a busier machine. In all 8 the host got
  to the request 0.63 to 1.12 s after its report, its UI thread being
  busy, and no frame existed yet.
- **A hidden host is idle.** Once its first screen was made the host used
  0.05 CPU-s in 10 s, where a host drawn at the show used 10.4 (above).
- **Nothing of it reached the terminal.** In the 35 runs that
  watched the hidden stretch, typing all the while: no line on the screen
  was another program's, the shell read all 447 keys, the console's
  modes were the shell's in all 834 samples, no text of the
  application was in the terminal's input stream, and Textual's driver had
  not started. The driver dropped 64 to 102 thousand characters per start.
- **A Kitty picture on the first screen, with the minimal child**
  (`HANDOFF_TEST_IMAGE=tgp`, the harness answering as a terminal with Kitty
  graphics). Held: nothing of the picture was in the terminal's input
  stream before the show, and its data and placement came after Textual
  had switched to its screen and before its first text (5 runs: 2 drawn
  at the show, 2 held from the first frame, 1 held when the wait ended).
  Passed through, as a control: the data and the placement were in the
  stream while the host was hidden, and 3 and 15 lines of picture data
  were on the shell's screen (2 runs). One of the two controls is the
  quiet start as the section above built it: there Textual renders once
  between its mount and the first hold, and the picture went out then. So
  the hold closes a gap the section above had, for a first screen with a
  Kitty picture.
- **The full application's first screen draws no picture.** With the
  harness answering as a Kitty, a Sixel and a silent terminal (1 run
  each), nothing was written past the driver, and the first text came 15
  to 23 ms after an `l` pressed at `prepared`.
- **A window resized while the host was hidden** (120x40 to 100x30, 1 run
  each): the first text came after 346 ms with the screen made while
  hidden, since it was made for the old size, and after 110 ms, "shown"
  after 708 ms, when drawn at the show. Both came up at the new size.
- **Every first-show run ended clean.** In all 58 runs of the full
  application for the table a turn typed after the shows was streamed and
  saved with its last line, both exit codes were 0, and the console's
  modes at the end were the start's. The 13 runs made for the trace of the
  spin saved their turns and ended clean as well.
- **The earlier cases, in both modes**
  (`results/firstshow-regress-summary.json`). With the first screen made while hidden, all 82 passed: the full
  application's 20 (two starts with keys typed, shell loss, a streamed
  reply across hides, a late Enter, a Ctrl+C signal while hidden, Ctrl+C
  floods, a start that fails, two starts stopped by Ctrl+C, six crashes
  of the UI, three of them while the first screen was being made or
  held, and four profiles started again after a stop or a crash) and the
  minimal child's 62 (the helper's 20 kill, signal and Ctrl+C cases, 40
  late-key cycles, 23 starts, stops and shell losses, 18 crashes). Drawn
  at the show, the default then, the minimal child's 82 passed (the same, and the
  earlier order's 20 helper cases, 40 late-key cycles and 20 handoff
  cycles), and 5 of the full application's 6. The sixth is the crash
  that did not come within 62 s ([above](#a-host-hidden-at-its-start-spins)).
- **The new default, run again** (`results/firstshow-default-summary.json`;
  nothing set, so the first screen is made while hidden and the wait is
  bounded at 20 s). All 83 runs passed.
  With the shell first: the helper's 20 kill, signal and Ctrl+C cases; the
  minimal child's 40 (40 late-key cycles, 21 starts, stops and shell
  losses, 16 crashes, and a first show asked for before the bound and one
  after it); and the full application's 13 (a start with 41 keys typed,
  all read by the shell, a shell loss, a streamed reply across hides, a
  start stopped by Ctrl+C, three crashes of the UI, two profiles started
  again after a stop or a crash, and four first shows). The crash that had
  not come within 62 s came on time (0.0 s late), and so did one set for
  9 s, after the first screen was made, at 5.2 s, and held. Two shows
  asked for at `prepared` had their first text up in 15 and 20 ms, with
  `prepared` 4.4 and 4.7 s after the first report; one asked for at the
  first report took 950 ms; one asked for 12 s after it took 17 ms, and
  that host had made 78 passes of the section's size check in its first
  10 s hidden. The control drawn at the show still spun: 47 thousand
  passes in 5 s (1 run); the minimal child's control showed in 17 ms. In
  the earlier order, where the setting does not apply, the helper's 4
  cases, 20 handoff cycles, 2 crashes of the minimal child and the full
  application's streamed reply passed. With the minimal child the wait
  ended at its 20 s bound in the 2 runs that waited that long, and at a
  show asked for earlier in 21.

### Limits

- An `l` at the host's first report is not faster, and was not shown to be
  as fast. What would make it faster is in the application: the work it
  does on the UI thread after its first screen is mounted.
- The default covers a start with the shell first only. The spike without
  `--shell-first` still runs the earlier order, in which the host hides at
  its first report with updates held, and the full application's host
  spins there until its first show. So does `HANDOFF_FIRST_FRAME=show`.
- The minimal child repaints 20 times a second and is never quiet, so with
  it the 20 s bound decides when the hold begins
  (`HANDOFF_FIRST_FRAME_MAX_S` shortens it). A show asked for before that
  goes ahead with what exists.
- The spin was counted in 6 runs and sampled with `py-spy` in 2, on this
  machine. Its cause was read in the code and seen in the section's own
  numbers (14 lines laid out, 13 wanted, the same at passes 2000 to 2002).
  A fix was not tried. How the 14 became 13 was not looked at.
- "The first screen is made" is a guess from outside: 400 ms without a
  frame, a worker starting or ending, or a late turn. The application has
  no signal for "my start is over". The screen pre-import was still
  running at that moment in every run.
- Made while hidden, the host renders 6 to 17 frames nobody sees.
- After `prepared` updates are held as in any hide. What the application
  changes after that is drawn at the first show, as at any later show.
- The application's start-up work now runs while the host is hidden. A
  notice it raises that goes away by itself after some seconds could be
  gone before the first show. Which notices the application raises at its
  start was not checked; one raised before the hold can time out unseen in
  the quiet start as first built, too.
- The stand-in covers writes to `sys.__stdout__`. A library that opens the
  console itself, or a program the host starts, is not covered. What is
  kept is replayed in order after Textual's switch to its screen; a write
  that depends on where the cursor was then would land elsewhere.
  `textual_image`'s do not: its placements are virtual. Over 8 MiB the
  rest is dropped and counted.
- No image was drawn: the harness played the terminal. Whether a real
  terminal with Kitty graphics shows the held picture is a by-hand step
  ([HAND_CHECKS.md](HAND_CHECKS.md), part 8).
- One run each for the resized window, for each terminal kind and for the
  30 s hidden. The 0.9 s stretch of the pre-import was seen in 4 of 4
  sampled runs on this machine and not on another.
- Windows, a pseudo-terminal. Linux is part of the Linux check.

## Not tested

- The shell first in a real window: what a real terminal answers to the
  three questions, an image drawn with that answer, and a terminal that
  answers later than the shell's bound
  ([above](#the-shell-on-screen-first)).
- The first screen made while hidden, in a real window: a held Kitty
  picture drawn by a real terminal; timed notices the application raises
  while hidden; an application screen with a picture on it
  ([above](#the-first-show-after-a-quiet-start)).
- The spin of a hidden host: a fix in the application; a Console section
  whose height changes during a later hide; a hide of the earlier order
  that begins after the first screen has settled; how long the
  application's message pump stands still in the earlier order.
- A UI crash in a real window; a host that crashes and never leaves the
  terminal; a crash during a streamed turn or with an approval waiting; an
  error with a rendering of its own, such as a stylesheet error
  ([above](#a-crash-of-textuals-ui)).
- Late keys: mouse, focus and paste reports that arrive at a switch, Alt
  combinations, and a keyboard in a real terminal window.
  [HAND_CHECKS.md](HAND_CHECKS.md) has the steps.
- PR 3345's code. It was read, not run: the time from its event to the
  fetched text, and what its 0.5 s poll costs on the application's event
  loop, are not measured.
- A real provider's stream: whether it is chunked, and its token sizes
  against the fence gate's 11 characters. A fence gate that holds back
  less.
- A ratatui Console view with Markdown, tool and approval cards, several
  sessions or a long transcript: the client measured here has none of them.
  Time per key in it.
- A product version of the poll pause, and the cases the paused runs left
  out (listed in that section).
- A real provider, more than one tool call in a turn, several chats or agents
  at once, voice, and a hide longer than 30 s during a turn.
- A finite approval timeout. The default (`[mcp] approval_timeout_seconds = 0`)
  waits for ever, and the runs used it. The User Guide says a finite timeout
  counts only while its card can be answered; whether a hidden app counts as
  that was not run.
- A user who is on another Textual screen than Console when leaving for the
  shell.
- Linux and macOS. `shell-rs` reads console modes through `kernel32` for its log.
- Mouse. The pseudo-terminal on this Windows build delivered typed mouse
  reports as key presses, so the `mouse_while_*` fields say nothing about real
  mouse routing.
- A hand-driven terminal window, so nothing here speaks to flicker. The
  steps are written ([HAND_CHECKS.md](HAND_CHECKS.md)) and not run.
- Ending either process in a real window; a closed window, a logoff and
  Ctrl+Break; ending the Python stand-in shell
  ([above](#ending-either-process)).
- Ctrl+C at a switch from a keyboard ([above](#ctrlc-at-a-switch)); a
  second Ctrl+C signal in the full application, and a Ctrl+C while it
  migrates an older database
  ([above](#a-ctrlc-signal-the-applications-own-rule)).

## Files

| File | Role |
| --- | --- |
| `shell-rs/` | The ratatui shell (binary `shell-rs`). Spawns the child on the same console; loopback control channel with a per-launch token. Handles forwarded late keys before it reads the console. Ends the session and puts the terminal back when the host ends, and keeps Ctrl+C a key between the two programs. With `HANDOFF_SHELL_FIRST=1` it draws and reads before it starts the host, asks the terminal about images, starts the host hidden and quiet, and can stop a start. When the host reports a crash of its UI it shows the error while the host shuts down, then prints the error and the end of the host's log. Windows only. |
| `shell-rs/src/console.rs` | A small ratatui Console view (binary `console`). Owns the terminal, starts `child_host.py` and draws what it streams. |
| `shell_stub.py` | Python stand-in for the shell, written before Rust was installed. Same protocol and log format. It has neither the lifetime rule nor the Ctrl+C fix. |
| `handoff_child.py` | The Textual side: suspend, hold, resume, guards, late-key capture, the read of the console's buffer at each switch, the watch on the shell and the stop when it is gone, the hidden start (Textual's driver does not start before the first show), the first screen made while hidden (`HANDOFF_FIRST_FRAME`) and the stand-in for `sys.__stdout__` that holds a library's own writes to the console until the next show, the report of a UI crash to the shell and the plain traceback in the host's log, counters, and a sampler of the UI thread (`HANDOFF_HIDDEN_PROFILE_S`, `HANDOFF_SHOW_PROFILE_S`). A mixin. |
| `quiet_start.py` | Imported first by a host: points Python's `stdout` and `stderr` at the start log the shell names, so the host's start lines stay off the terminal. |
| `child_min.py` | Minimal Textual app using the mixin. Like the other children, its process ends with Textual's return code after a UI crash. `HANDOFF_TEST_IMAGE=tgp` or `halfcell` puts a small `textual_image` picture on its screen. |
| `child_late.py` | `child_min.py` with a focused input field, so that a key reaching the Textual UI shows in the field. Test switches for a start: a delay, a failure, a slow or ignored Ctrl+C. |
| `child_prod.py` | Production `TextualAppGuards`, full app CSS and `LogsScreen` in a private profile, isolated as `qa/windows-terminal-resize-2026-10-28/native_probe.py` is. |
| `private_profile.py` | Puts a child in a private profile and saves the few settings the runs need. Refuses to go on if any profile path resolves outside that profile. |
| `child_full.py` | The real application in a private profile, with the mixin added. Counts the Console poll's ticks; with `HANDOFF_PAUSE_POLL=1` it pauses that poll while hidden. Gives `textual_image` the shell's answer about the terminal. |
| `child_headless.py` | The app's own Console engine (`MobileChatService`) in a private profile, with no Textual application. Takes `send` and `quit` on stdin. |
| `floor_turn.py` | Drives `child_headless.py` through the same two turns and measures them. No pseudo-terminal. |
| `child_host.py` | The same engine behind the ratatui client's loopback channel, in a private profile. `--trace` times the reply's text at each stage inside it. |
| `client_turn.py` | Drives the ratatui client through the same two turns and measures both processes. |
| `profile_window.py` | CPU per thread for a stretch of a run, and py-spy for the stacks. Used by `live_turn.py` and `floor_turn.py`. |
| `stack_summary.py` | Turns a profiled run into CPU-seconds per kind of work. Wrote `results/profile-*.json`. |
| `stub_provider.py` | Loopback stand-in for a llama.cpp server: a paced streamed reply, or one tool call. Logs every request. `--chunked` streams with chunked transfer encoding; the runs before the trace did not use it. |
| `live_turn.py` | Drives `child_full.py` through a streamed turn, an approval, a late Enter, the loss of the shell, a Ctrl+C signal, a Ctrl+C before the first screen, Ctrl+C floods at switches, a start with the shell first (watched, failed, or with the shell ended), a crash of the UI, or a first show asked for at a chosen moment (`--scenario firstshow`), on top of `harness_conpty.py`. |
| `collect_live.py` | Copies a live run's summary into `results/` without local paths. |
| `harness_conpty.py` | Drives everything under a Windows pseudo-terminal and measures. Can answer the questions programs ask the terminal, as a plain, a Sixel or a Kitty-graphics terminal would. |
| `HAND_CHECKS.md` | Steps for checking the handoff by hand in a real terminal window. Not run yet. |
| `hand_check.py` | Helper for those steps. Starts a run with the key logs on (`run --shell-first` for the shell on screen first), prints which program read each key and what the terminal answered the shell, ends one process at once or timed into a switch, sends the run's window a Ctrl+C signal, prints what the shell did about a crash of the UI, and prints the console modes. Standard library only. |
| `hand_check_pty.py` | Tries `hand_check.py`, the kill cases, Ctrl+C at a switch and at boot, and a Ctrl+C sent as a signal, under the pseudo-terminal. Wrote `results/hand-pty-*.json`. |
| `summarize.py` | Prints one result file compactly. |
| `probe/sitecustomize.py` | Measurement only, for the full application: put the folder on the host's `PYTHONPATH` (`--env PYTHONPATH=<abs path>\probe --env HANDOFF_PROBE_OUT=<file> --env HANDOFF_PROBE_AT=2,5,10`) and it records, at those seconds after the first hide, the host's CPU, the passes of Console's section size check, what each asyncio task awaits and where each thread is. It changes no file. |
| `results/*.json` | One summary per run; the full-application runs are `live-*.json`. Local paths are replaced. Raw per-run logs and screens were not kept. |

## Run it

Build the shell (Rust stable, MSVC):

```powershell
cargo build --release --manifest-path qa\ratatui-terminal-handoff-2026-12-11\shell-rs\Cargo.toml
```

By hand, in a real terminal from the repository root (`l` shows Textual,
`ctrl+b` returns, `q` quits):

```powershell
qa\ratatui-terminal-handoff-2026-12-11\shell-rs\target\release\shell-rs.exe qa\ratatui-terminal-handoff-2026-12-11\manual-shell.jsonl -- .venv\Scripts\python.exe qa\ratatui-terminal-handoff-2026-12-11\child_min.py
```

[HAND_CHECKS.md](HAND_CHECKS.md) has the steps for a full check by hand, with
a helper that shows which program read each key. Set
`$env:HANDOFF_SHELL_FIRST="1"` first for the shell on screen first.

The harness needs an interpreter with `pywinpty` and `pyte`, kept apart from
the project environment:

```powershell
uv venv C:\path\to\hvenv --python C:\Python312\python.exe
```

```powershell
$env:VIRTUAL_ENV="C:\path\to\hvenv"; uv pip install pywinpty pyte==0.8.2
```

```powershell
C:\path\to\hvenv\Scripts\python.exe qa\ratatui-terminal-handoff-2026-12-11\harness_conpty.py --python .venv\Scripts\python.exe --shell-exe qa\ratatui-terminal-handoff-2026-12-11\shell-rs\target\release\shell-rs.exe --out C:\path\to\runs --label try1 --scenario main --guard both
```

- Leave out `--shell-exe` to use the Python stand-in.
- `--scenario freeze --guard none` reproduces the freeze.
- Late keys: `--scenario latekeys --child late --child-args "<abs path>\child_late.py" --cycles 40`.
  `--env HANDOFF_DRAIN=0` turns the buffer read off. `--late deliver` is
  Textual's own behaviour; add `--bounces 0 --escapes 0 --floods 0 --switch-rounds 0`
  to it, because those steps assume forwarding. On a loaded machine raise
  `--key-wait` and `--step-timeout`.
- The shell first: add `--shell-first --terminal-answers plain` (or `sixel`,
  `kitty`, `none`) to any scenario. `--scenario start --start-keys` watches
  a start and types during it; `startstop --stop-how typed` (or `q`, `sent`,
  `typed-twice`) stops one; `startfail --env HANDOFF_TEST_FAIL_AT_START=1`
  fails one; `startloss --stop-at 2` ends the shell during one. `--env
  HANDOFF_TEST_START_DELAY_S=3` stands in for the application's imports, and
  `--env HANDOFF_START_HIDDEN=0 --env HANDOFF_START_LOG=` is the control with
  the rule off.
- The first show: `--scenario firstshow --shell-first --terminal-answers plain
  --before-show 6` presses `l` that many seconds after the host's first
  report. The first screen is made while the host is hidden; `--env
  HANDOFF_FIRST_FRAME=show` is the control that draws it at the first show
  (the full application's host then spins until that show). With
  `live_turn.py`, `--until-prepared` presses
  `l` when the host says that screen is made, `--env
  HANDOFF_HIDDEN_PROFILE_S=10` and `--env HANDOFF_SHOW_PROFILE_S=2.5` sample
  the UI thread, and the probe (Files) or `py-spy record --pid <host> --gil
  --threads` shows a hidden host's spin.
- A crash of the UI: `--scenario uicrash --shell-first --terminal-answers plain
  --env HANDOFF_TEST_UI_CRASH=shown:1` (or `first-show`, `hidden:1`,
  `never-shown:1`). `--env HANDOFF_TEST_SLOW_CRASH_EXIT_S=4` makes the
  shutdown after it slow, `--end-keys 6` types on the shell's crash screen,
  `--end-ctrlc 2` presses Ctrl+C there, and `--env HANDOFF_UI_CRASH_REPORT=0`
  is the control with the report off.
- For `child_prod.py` add `--child prod-parts --child-args "<abs path>\child_prod.py|--profile|<private profile dir>" --real-marker "Application logs" --boot-timeout 180`.
  The profile directory must sit under an owned private parent, not `%TEMP%`.
  Delete it afterwards.

The full application needs the project environment of this checkout (an
editable install of another checkout would run that checkout's code in the
app's worker processes), and `psutil` beside `pywinpty` and `pyte`:

```powershell
C:\path\to\hvenv\Scripts\python.exe qa\ratatui-terminal-handoff-2026-12-11\live_turn.py --python .venv\Scripts\python.exe --shell-exe qa\ratatui-terminal-handoff-2026-12-11\shell-rs\target\release\shell-rs.exe --profile C:\path\to\private\profile --out C:\path\to\runs --label stream-1 --scenario stream
```

- `--scenario visible` is the control; `--scenario stream --max-cycles 0` hides
  the app for the whole reply; `--scenario idle` runs no turn.
- The approval run: `--scenario approval --tool-name create_note --tool-args "{\"title\":\"handoff spike\",\"content\":\"written after approval\"}" --set tools:create_note_enabled=true --tool-delay 6 --hide-first --approve`.
- Add `--set console:exchange_capture=false` for the capture-off run.
- The late Enter: `--scenario lateenter --late forward` (or `deliver`)
  `--env HANDOFF_KEYLOG=1 --provider-chunked`.
- The shell ended in the middle of a reply: `--scenario shellloss`, with
  `--hide-first` for a hidden application. A waiting process is put in front
  of the shell, as a terminal's own shell is in a window; with
  `--no-root-wrapper` ending the shell closes the console.
- A Ctrl+C before the first screen: `--scenario bootsigint --signal-after
  init+1` (a mark of the start, plus seconds; `--signal-how sent` sends a
  signal where a typed Ctrl+C would be a key). A second start on the same
  `--profile`: `--scenario startagain`.
- The shell first: `--scenario start --shell-first --terminal-answers plain
  --start-keys` (`--start-only` ends at the host's first report, `--raw-out`
  keeps the terminal's output); `--scenario startloss --stop-at 8.5` ends
  the shell that many seconds after the host began; `--scenario startfail
  --env HANDOFF_TEST_FAIL_AT_START=1` fails the start. The other scenarios
  take `--shell-first` too.
- A Ctrl+C sent as a signal in the middle of a reply: `--scenario sigint`
  (`--hide-first` for a hidden application). Ctrl+C written across
  switches: `--scenario ctrlcflood`, and with `--env
  HANDOFF_PROCESSED_BETWEEN=1` the control in which a signal does arrive.
- Add `--env HANDOFF_PAUSE_POLL=1` to pause the Console poll while the app is
  hidden, and `--no-return` to quit from the shell without showing the app
  again.
- Use a new profile directory for each run, and delete it afterwards. Nothing
  leaves the machine: the provider stand-in listens on 127.0.0.1 only.

The floor needs only `psutil` in the harness interpreter. `--phases` on
either driver adds CPU per stretch and thread; `--py-spy <path to py-spy.exe>`
also samples stacks during the reply (`uv pip install py-spy` in the harness
environment), and `stack_summary.py <run folder>` reads the result:

```powershell
C:\path\to\hvenv\Scripts\python.exe qa\ratatui-terminal-handoff-2026-12-11\floor_turn.py --python .venv\Scripts\python.exe --profile C:\path\to\private\profile --out C:\path\to\runs --label floor-1
```

The ratatui client is the `console` binary of the same build.
`--delta-interval` sets how often the host scans the turn (0.5 s without
it); `--trace` adds the times per stage, and `--provider-chunked` makes the
stand-in stream with chunked transfer encoding (`live_turn.py` takes that
one too). Ctrl+Q quits the client by hand:

```powershell
C:\path\to\hvenv\Scripts\python.exe qa\ratatui-terminal-handoff-2026-12-11\client_turn.py --python .venv\Scripts\python.exe --client-exe qa\ratatui-terminal-handoff-2026-12-11\shell-rs\target\release\console.exe --profile C:\path\to\private\profile --out C:\path\to\runs --label client-1 --delta-interval 0.2
```

The kill cases and Ctrl+C at a switch, under the pseudo-terminal (case names
are in `hand_check_pty.py`; add `--env HAND_CHECK_KEEP_CTRL_C_IGNORED=1` for
the runs with the signal ignored, `--env HANDOFF_PROCESSED_BETWEEN=1` for the
Ctrl+C control, `--env HANDOFF_LIFETIME=0` for the host that does not end with
the shell, `--env HANDOFF_SIGINT=ignore` for the host that ignores a Ctrl+C
signal, and `--flood-key x` to flood with another key; the `signal-*` cases
send the signal with `hand_check.py signal`):

```powershell
C:\path\to\hvenv\Scripts\python.exe qa\ratatui-terminal-handoff-2026-12-11\hand_check_pty.py --python .venv\Scripts\python.exe --shell-exe qa\ratatui-terminal-handoff-2026-12-11\shell-rs\target\release\shell-rs.exe --runs C:\path\to\runs --out C:\path\to\summaries --prefix 1 kill-host-textual-shown ctrlc-behind-ctrlb
```
