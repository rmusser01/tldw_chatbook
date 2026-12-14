# Checking the terminal handoff by hand

Steps for a person at a real terminal window. They cover what the
pseudo-terminal runs in the [README](README.md) could not: what a switch looks
like, a real keyboard, the mouse, paste, focus, and what the window is left
like when one of the two processes is ended. They are the hand-driven check
that [ADR-385](../../backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md)
lists among the gates before the shell is offered (accepted
2026-12-13, "Open points").

Nothing in this file has been run in a real window. Where a step says what to
expect, it also says where that comes from: a pseudo-terminal run, or a
reading of the code.

Time: about 30 minutes for parts 1 to 5 in one kind of window, 20 more
for parts 6 and 7, and 10 each for parts 8 and 9.

## What you need

- Windows, a checkout of this branch, and its `.venv` (Textual is enough).
- The ratatui shell, built once:

  ```powershell
  cargo build --release --manifest-path qa\ratatui-terminal-handoff-2026-12-11\shell-rs\Cargo.toml
  ```

  If `cargo` is not found, it is at `$env:USERPROFILE\.cargo\bin\cargo.exe`.
- Two windows of the kind under test, side by side, both in the repository
  root. Window A runs the two programs. Window B shows what each of them read.
- Do the steps once in Windows Terminal (`wt`) and once in the classic console
  window (`conhost.exe powershell.exe` from Win+R opens one). A terminal panel
  inside another application is not what these steps are for.

## Each run

Window A, with a new name each time (`wt-1`, `wt-2`, `con-1`, ...):

```powershell
.venv\Scripts\python.exe qa\ratatui-terminal-handoff-2026-12-11\hand_check.py run wt-1
```

Window B, same name:

```powershell
.venv\Scripts\python.exe qa\ratatui-terminal-handoff-2026-12-11\hand_check.py follow wt-1
```

- **The shell** is four plain lines that start with `SHELL-STUB`. Its third
  line counts `keys`, `forwarded` (late keys the host passed on), `mouse` and
  `resize`. `l` shows Textual. `q` quits.
- **Textual** is a green box with `TEXTUAL-LEGACY`, a scrolling log of
  `stream chunk` lines, and a text field at the bottom that has the keyboard.
  Ctrl+B goes back to the shell.
- **Window B** prints one line per key, saying which program got it and how:
  `at the shell: up (from the host's report)`, `at Textual: a`. It prints each
  switch with its time, and every change of Textual's field or focus.
- **At the end** window A prints totals. The line that starts `must be 0`
  holds the counts that mean a fault, a Ctrl+C that arrived as a signal
  among them. The last lines compare the console modes before and after.
- The shell acts on `l` and `q`, so nothing typed or pasted in these steps
  contains them unless the step says so.
- The logs stay in `qa\ratatui-terminal-handoff-2026-12-11\hand-runs\<name>\`
  (git ignores them). `hand_check.py summary <name>` prints a run again.

`hand_check.py run` adds a waiting Python process in front of the shell. It
reads nothing from the terminal. The bare command is in the README's "Run it".

## Part 1: what a switch looks like

Not known from any run: a pseudo-terminal has no screen to look at. Both
programs leave the alternate screen when they give up the terminal, so the
normal screen (the prompt and what was printed before) may show for a moment
in between.

1. Start a run. Press `l`, wait a second, press Ctrl+B, wait a second. Do
   this ten times.
2. Note for each direction:
   - Does the normal screen flash in between? (no / visible / disturbing)
   - Is anything of the other program left on screen: text, colours, a
     cursor that does not belong?
   - Does each UI come back complete and at the window's size?
3. Press `q`. The window must be as it was before the run: earlier output
   still there, cursor visible, typed text echoed, text selectable with the
   mouse. The totals must say the console modes are the same.

## Part 2: keys at a switch, on a real keyboard

The pseudo-terminal runs wrote text into the terminal's input. A keyboard
sends key-down and key-up records, repeats a held key, and can be faster or
slower than the paces tried. In those runs every late key reached the shell
in order and none acted on the hidden Textual UI (README, "Late keys
forwarded to the shell").

Start a new run, press `l`, type `abc` into the field, and wait a second.

1. **Letters behind Ctrl+B.** Press Ctrl+B and at once type `123`. Window B
   must list `1`, `2`, `3` at the shell, in that order, and none at Textual.
   Press `l`: the field still says `abc`.
2. **Other keys behind Ctrl+B.** Press Ctrl+B and at once Up, Enter, Tab.
   Window B must list `up`, `enter`, `tab` at the shell. A fault looks like
   `[` and `A` in place of `up`, a missing key, or `ctrl+@`. Five times.
3. **Escape behind Ctrl+B.** Press Ctrl+B and at once Escape. Window B must
   list `escape` at the shell. Five times.
4. **Keys behind `l`.** In the shell press `l` and at once type `xyz`, then
   Left, Left, then `-`. The field must say `abcx-yz`. Then press Ctrl+B,
   `l`, and at once Home and `+`: the field must start with `+`. A fault
   looks like a missing key or `ctrl+@` in window B.
5. **A held key.** In the shell hold `l` for two seconds. Textual must
   appear and the field must gain a run of `l` and nothing else. Then hold
   Ctrl+B for two seconds: the shell must appear and stay, and window B
   must list the repeats as `ctrl+b` at the shell. Press `l`: the field has
   not changed.
6. **Ctrl+C at a switch.** Hold Ctrl and press B then C; press `l`; ten
   times. Then press `l` and at once Ctrl+C, ten times. Nothing must
   close. Window B must list each `ctrl+c` at the shell (behind Ctrl+B) or
   at Textual (behind `l`), and the totals must say `Ctrl+C as a signal 0
   (shell) 0 (host)`. Until 2026-12-12 this step could end both programs:
   between them the console was in its start mode for a few milliseconds,
   and there Windows turns Ctrl+C into a signal for every program in the
   window. The shell now keeps that mode off from its first take of the
   terminal to its exit, so a typed Ctrl+C is always a key. In the
   pseudo-terminal, with a Ctrl+C written every 4 ms behind Ctrl+B, the
   shell was ended at the first switch in 3 of 3 runs before, and read
   every one as a key after (1,200 of 1,200 in 30 switches; README,
   "Ctrl+C at a switch"). If window B prints `Ctrl+C arrived as a SIGNAL`,
   the key was not a key. The host then leaves by the application's own
   rule for that signal, the shell follows, and the prompt comes back with
   the terminal usable (part 7). That is a finding: note it, and at which
   switch. Textual answers each Ctrl+C it reads with its own "Do you want
   to quit?" notice.
7. **If the keyboard has them:** an accented letter or an emoji (Win+.)
   typed behind Ctrl+B must reach the shell as typed.
8. **Ctrl+C before the first screen.** Press `q`, start a new run, and
   press Ctrl+C at once, before the shell's four lines appear (about a
   second). The run must end and the prompt come back, with the earlier
   output still there. The totals must say `Ctrl+C before the first screen
   ended the run, as it should` and that nothing is still running. Nothing
   is on screen at that moment and no key is read, so the signal is the
   only way out. The shell waits for the host to leave by its own rule,
   puts the terminal back and exits with code 130. In the pseudo-terminal
   the host had left 10 to 21 ms later (3 of 3 runs): Windows ends a
   Python that is still starting. A Python traceback that ends in
   `KeyboardInterrupt` may be printed if the Ctrl+C lands a little later;
   note it if you see one. What the full application does with a Ctrl+C at
   each moment of its much longer start is in the README, "Before the first
   screen, in the full application"; it is not part of these steps.
   If the shell's lines appear first, the Ctrl+C was late and must show in
   window B as a key at the shell: try again.

Known before you start, by reading `wire_to_key` in the shell: an Alt
combination that comes through the host's report reaches the shell as the
plain key. The spike's shell does not show Alt either way, so these steps
cannot check it.

The totals must show 0 for "dropped by the shell", "late after the report",
"wait timed out" and "Textual's field or focus changed after Ctrl+B".

## Part 3: the mouse

Not known from any run: the pseudo-terminal delivered mouse reports as key
presses. Textual asks the terminal for mouse reports as escape sequences; the
shell asks Windows for mouse records. So a mouse report, like a key, can be
stored in one form and read by the program that expects the other.

1. **In the shell:** move, click, turn the wheel. `mouse=` on the shell's
   third line must climb. Nothing may appear as text, and window B must list
   no keys.
2. **In Textual** (press `l`): click the log, then the field. Window B must
   print `Textual's focus: 'field' -> 'log'` and back, each `[on screen]`.
   The wheel over the log must scroll it. Window B must list no keys.
3. **Moving at a switch.** Keep the mouse moving in circles over the window
   and press Ctrl+B, then `l`, ten times each. Window B must list no key you
   did not press. Mouse reports read as keys look like `escape`, `[`, `<`,
   digits, `;`, `M` or `m`. The field must not change.
4. **A click at a switch.** Put the pointer over the log. Press Ctrl+B and
   click at the same moment; press `l`; ten times. Window B must never print
   a focus change marked `[AT THE SWITCH TO THE SHELL]` or `[WHILE HIDDEN]`.
   By reading only: the host holds back late keys, not late clicks, so a
   click that Textual reads after Ctrl+B may act on the hidden UI. This step
   may fail.
5. **After `q`:** at the prompt, dragging must select text and the wheel
   must scroll the window's history.

## Part 4: paste

Not known from any run. Textual asks the terminal to mark pasted text
(bracketed paste) and takes it as one paste; the shell does not, and gets a
paste as keys.

Copy this line: `0123456789abcdefghijk`

In Windows Terminal paste with Ctrl+V. In the classic console window Ctrl+V
may reach the program as a key instead (not checked). If it does, use the
title bar's menu (Edit, Paste) for steps 1 and 2, skip steps 3 and 4 there,
and say so in the notes.

1. **In Textual:** paste. The field must gain the text once, in order.
   Window B shows a paste that came as one paste as a single
   `Textual's field` line with no key lines, and a paste that came as keys
   as 21 key lines. Note which.
2. **In the shell:** paste. `keys=` must climb by 21, and window B must list
   the 21 characters at the shell in order.
3. **Paste behind Ctrl+B.** Hold Ctrl and press B then V. Press `l` to look
   at the field. Ten times. All 21 characters must be at the shell, in
   order, and the field must not change. By reading only, three faults are
   possible: the text lands in the hidden field (window B prints the field
   change `[AT THE SWITCH TO THE SHELL]`), it is lost, or it is split
   between the two programs. The host holds back late keys, not a late
   paste.
4. **Paste behind `l`.** In the shell press `l` and at once Ctrl+V. The
   field must gain the 21 characters once, in order. Faults: part of it at
   the shell, part lost, or `[200~` in the field. Note whether it came as
   one paste or as keys: in the real application a paste that comes as keys
   turns each line break into an Enter.

## Part 5: focus and resize

Textual also asks the terminal to report when the window gains or loses
focus. In the pseudo-terminal the first Ctrl+B after a resize took about half
a second longer, and the cause was not found (README, "Late keys forwarded to
the shell", times per action).

1. **Focus at a switch.** Press Ctrl+B and at once Alt+Tab to another
   window; come back. Press `l` and at once Alt+Tab; come back. Five times
   each. Window B must list no key you did not press (`[`, `I`, `O`), and
   the field must not change.
2. **Resize in the shell.** Drag the window's edge. The shell's `size=` must
   follow. Press `l`: Textual must fill the window, and its `size=` must
   equal the shell's.
3. **Resize in Textual,** then press Ctrl+B. The shell's `size=` must equal
   Textual's.
4. **The first Ctrl+B after a resize.** Window B gives each switch's time
   and marks one over 300 ms `<-- SLOW`. Note the time, and whether you
   could see the wait.
5. **Maximise at a switch.** Press `l` and at once Win+Up; press Ctrl+B and
   at once Win+Down. Both UIs must fill the window afterwards and show the
   same size.

## Part 6: ending one of the two processes

A hand cannot hit a switch that takes a tenth of a second, so the helper
ends the process: at once, or timed from the moment a switch begins. It ends
a process the way Task Manager's "End task" does. Use window B for it in
this part, and print the run afterwards with `hand_check.py summary <name>`.

```powershell
.venv\Scripts\python.exe qa\ratatui-terminal-handoff-2026-12-11\hand_check.py kill wt-k1 --target host --when now
```

- `--target host` is the Python process that runs Textual; `shell` is the
  ratatui shell; `launcher` is the virtual environment's `python.exe`, which
  starts the real interpreter and is the shell's direct child.
- `--when to-shell` waits until you press Ctrl+B in Textual; `--when
  to-textual` waits until you press `l` in the shell.
- `--delay-ms` is how far into the switch the process is ended: 40 toward
  the shell and 2 toward Textual unless given. The helper says whether the
  switch had already finished; if so, run the case again with less.
- The helper says how long after the kill each of the other processes was
  gone, or `STILL RUNNING 8 s later`.
- Use a new run for each case, and a new window after a case that leaves the
  window in a bad state.

### What the pseudo-terminal showed (2026-12-12)

ADR-385 rule 2 says that neither side outlives the other and that whoever is
left puts the terminal back. The first runs were made without that rule, two
of each case. It was then built into the shell and the host, and the cases
were run three times each (`results/hand-pty-tf*-kill-*.json`). Nobody saw
a screen: "put back" is read from the console modes and from the last mode
switches the programs wrote.

| Case | Ended | When | Without the rule | With it |
| --- | --- | --- | --- | --- |
| K1 | host | shell on screen | Put back; nothing left running | The same; the shell gone 8 to 14 ms later |
| K2 | host | Textual on screen | Alternate screen, mouse reports and bracketed paste left on, cursor hidden, console input mode `0x0208` in place of `0x01f7` | Put back by the shell, gone 10 to 28 ms later |
| K3 | shell | shell on screen | Alternate screen, cursor hidden, input mode `0x0098`; the host ran on | Put back by the host, gone 58 to 61 ms later |
| K4 | shell | Textual on screen | Textual stayed on screen; the host ran on | Put back by the host, gone 94 to 111 ms later |
| K5 | host | 40 ms into a switch to the shell | Alternate screen, cursor hidden, input mode `0x0208` | Put back by the shell, gone 8 to 27 ms later |
| K6 | host | 2 to 3 ms into a switch to Textual | As K2 | Put back by the shell, gone 12 ms later |
| K7 | shell | 40 ms into a switch to the shell | As before the run; the host ran on | Put back by the host, gone 100 to 110 ms later |
| K8 | shell | 3 ms into a switch to Textual | Textual took the screen and stayed; the host ran on | Put back by the host, gone 133 to 140 ms later |
| K9 | launcher | Textual on screen | As K2 | Put back by the shell; host gone 4 to 5 ms later, shell 5 to 15 ms |

What was built, and what to look for in a window:

- **The shell ends the session when the host ends,** whoever held the
  terminal. It prints one line below the earlier output: `shell-rs: the host
  ended on its own (exit code 1). The terminal was put back.`
- **The host stops when the shell is gone,** and puts the terminal back
  before it shuts down: 0.3 to 0.6 ms after it noticed when hidden,
  29 to 77 ms with Textual on screen. It does not show Textual
  again. It prints `The shell ended. The terminal was put back; the host is
  stopping.` With the full application its shutdown took 280 to 420 ms
  more; the terminal is yours meanwhile.
- **The prompt may be missing until you press Enter** after K3, K4 and K8.
  PowerShell takes the console back the moment the shell is gone, before
  the host has reacted, so its prompt can be printed onto the alternate
  screen that the host leaves a moment later. This is from reasoning, not
  from a run: note what you see.
- **The cursor may sit in the wrong place after K7.** The shell is ended
  before it took the terminal, so the host's "leave the alternate screen"
  is one too many, and that sequence also puts the cursor back where it was
  saved. Also from reasoning: note where the cursor is and whether typing
  looks right.
- **Window B's totals** say `the shell was lost: the host noticed (...), put
  the terminal back N ms later and stopped N ms after noticing; terminal put
  back: yes`, or `the host ended with exit code 1 ...; the shell put the
  terminal back`.

So in a window every case should pass every question below. A case that
does not is a finding.

### The cases

| Case | In window A first | In window B | Then in window A |
| --- | --- | --- | --- |
| K1 | stay in the shell | `--target host --when now` | |
| K2 | `l` | `--target host --when now` | |
| K3 | stay in the shell | `--target shell --when now` | |
| K4 | `l` | `--target shell --when now` | |
| K5 | `l` | `--target host --when to-shell` | Ctrl+B |
| K6 | stay in the shell | `--target host --when to-textual` | `l` |
| K7 | `l` | `--target shell --when to-shell` | Ctrl+B |
| K8 | stay in the shell | `--target shell --when to-textual` | `l` |
| K9 | `l` | `--target launcher --when now` | |

### After a kill

For each case, in window A:

1. Is the prompt back within a few seconds?
2. Is the normal screen back, with the earlier output, and not a frozen or
   still-moving frame of either UI?
3. Is the cursor visible, is typed text echoed, and does Enter run a
   command?
4. Does moving or clicking the mouse print nothing, and can you select text
   by dragging?
5. Does `hand_check.py modes` print the modes that the run's first line
   gave as "console modes before"?
6. Is anything of the run still running? The kill helper says how long
   each of the others took to go, and the run's totals say what was still
   running eight seconds after.
7. Does a second `hand_check.py run` start normally in the same window?

## Part 7: a Ctrl+C sent as a signal

A typed Ctrl+C is a key (step 2.6). Another program can still send Ctrl+C
as a signal to every program in the window. The owner decided on 2026-12-12
that the host answers it with the application's own rule: the first signal
starts its ordinary exit, and a second ends it at once. The shell ends when
the host has. The helper sends the signal from window B; no key is typed:

```powershell
.venv\Scripts\python.exe qa\ratatui-terminal-handoff-2026-12-11\hand_check.py signal wt-s1
```

| Case | In window A first | In window B |
| --- | --- | --- |
| S1 | stay in the shell | `signal <name>` |
| S2 | `l` | `signal <name>` |
| S3 | start the run with `--env HANDOFF_TEST_SLOW_SIGNAL_EXIT_S=3`, then `l` | `signal <name> --times 2` |

- **S1 and S2:** both programs end. Window A prints `shell-rs: the host
  ended on its own (exit code 0); a Ctrl+C signal had arrived. The terminal
  was put back.` and the prompt. In the pseudo-terminal the shell was gone
  74 to 122 ms after the signal with the shell on screen and 120 to 300 ms
  with Textual on screen (4 runs each).
- **S3:** the first signal starts an exit that is made to take 3 s, and the
  second, 0.3 s later, ends the host at once with Textual on screen. The
  shell must put the terminal back; the exit code is 130. In the
  pseudo-terminal the shell was gone 316 to 344 ms after the first signal
  (4 runs).
- **In S1, watch for a flash of Textual's screen** before the prompt comes
  back: on its way out from the hidden state Textual resumes its driver
  before it stops it. No run could see that.
- Then answer the questions under "After a kill" for each case. The helper
  says how long each program took to go, and the run's totals say `a Ctrl+C
  signal was sent on purpose`.

## Part 8: the shell on screen first

ADR-385 rule 2 as the owner decided it on 2026-12-12 (Q8): the shell draws
and reads from the start and asks the terminal about images, and the host
leaves the terminal alone until its first show. `--shell-first` starts a run
that way. The minimal child starts in under a second, so these runs make it
wait 8 s first, as the application's imports would:

```powershell
.venv\Scripts\python.exe qa\ratatui-terminal-handoff-2026-12-11\hand_check.py run wt-f1 --shell-first --env HANDOFF_TEST_START_DELAY_S=8
```

Not known from any run: what a real terminal answers. Under the
pseudo-terminal a harness played the terminal (README, "The shell on screen
first").

1. **Start the run and watch window A.** The shell's four lines should be
   there at once, with `state=STARTING` and a line `host starting for … s`
   that counts up. Did anything else appear in window A before the count
   stopped: a line of text, a flicker, the cursor somewhere else? In the
   pseudo-terminal nothing did, in 18 starts of the full application.
2. **Type while it counts:** letters (not `q`), arrows, Enter, Tab. The
   shell's `shell keys=` line should count each of them once, and window B
   should print none of them as read by Textual.
3. **What did the terminal answer?** Window B prints it about as soon as
   the shell is up: `the terminal answered in … ms: Sixel yes/no, Kitty
   graphics yes/no, cell WxH pixels`, or that it did not answer within a
   second. Write the line down for each kind of window. Windows Terminal
   should say Sixel yes from version 1.22 on; the classic console window is
   not expected to answer the first two questions. Both are expectations
   from their documentation, not from a run.
4. **When the count stops** the state becomes `SHELL` and the ordinary
   four lines are there; the status line ends with
   `first_screen=preparing` (step 8). `l` shows Textual for the first time. Does its
   screen come up whole, at the window's size, with the keys typed in step
   2 absent from its field? Ctrl+B, then `q`.
5. **Stop a start.** New run, same command. While it counts, press Ctrl+C
   once. Window A should print `shell-rs: the start was stopped; the host
   ended on its own (exit code …). The terminal was put back.` and the
   prompt, and the totals should say the console modes are the same as at
   the start. Do it again with `q` instead.
6. **A start that fails.** New run with `--env HANDOFF_TEST_FAIL_AT_START=1`
   added. Window A should print `shell-rs: the host ended while it was
   starting (exit code 1). The terminal was put back. Its last lines:` and
   below it the host's traceback, each line behind `  | `.
7. **End the shell while the host starts.** New run; while it counts, in
   window B:

   ```powershell
   .venv\Scripts\python.exe qa\ratatui-terminal-handoff-2026-12-11\hand_check.py kill wt-f4 --target shell --when now
   ```

   Then answer the questions under "After a kill". In the pseudo-terminal
   the host put the terminal back 9 to 14 ms after the shell was ended and
   was gone after 52 to 57 ms (3 runs).

8. **The first screen made while hidden** (README, "The first show after
   a quiet start"). This is the default since 2026-12-13: once the count
   stops the host lays out and renders its first screen with every byte
   dropped, and the shell's status line ends with `first_screen=preparing`.
   When that screen has settled it reads `first_screen=ready`. The minimal
   child repaints 20 times a second and never settles, so with it that
   takes the full bound of 20 s; new run with
   `--env HANDOFF_FIRST_FRAME_MAX_S=3` added to see it after about 3 s.
   Did window A show anything but the shell's lines in that time?
   Then `l`: does Textual's screen come up whole, at the window's size?
   `--env HANDOFF_FIRST_FRAME=show` is the control: the status line then
   ends with `first_screen=at show` and the screen is first drawn at `l`.
   If the window's terminal has Kitty graphics (step 3 says so), do the
   same once more with `--env HANDOFF_TEST_IMAGE=tgp` added: the child
   then has a small picture on its screen. Before `l`, is any piece of a
   picture, or a run of letters and digits, on the shell's screen? After
   `l`, is the picture drawn, in its place? No real terminal has drawn it
   in any run.

Steps 5 to 7 were tried once each with this helper under the
pseudo-terminal, where the terminal answers nothing. With the shell
first and nothing else set, so with the first screen made while hidden
and its 20 s bound, the helper's 20 kill, signal and Ctrl+C cases passed
there on 2026-12-13, as they had with a 1.5 s bound. Step 8's picture
was run with the harness, not with this helper.

These steps use the minimal child. The full application's host uses a
whole core while hidden until it is first shown when it is started in the
earlier order (no `--shell-first`) or with `--env HANDOFF_FIRST_FRAME=show`
(README, "A host hidden at its start spins"). The minimal child has
no Console and does not.

## Part 9: a crash of Textual's UI

After a start as in part 8 the host cannot print a traceback to the window,
so the shell has to say that the UI crashed (README, "A crash of Textual's
UI"). `HANDOFF_TEST_UI_CRASH` makes the minimal child's UI raise an exception
that nothing handles, and `HANDOFF_TEST_SLOW_CRASH_EXIT_S` makes its shutdown
after that take as long as the application's may:

```powershell
.venv\Scripts\python.exe qa\ratatui-terminal-handoff-2026-12-11\hand_check.py run wt-c1 --shell-first --env HANDOFF_TEST_UI_CRASH=shown:5 --env HANDOFF_TEST_SLOW_CRASH_EXIT_S=10
```

1. **A crash on screen.** Start the run, press `l`, and wait 5 s. Textual's
   box should go and the shell's lines should be there instead: `state=ENDING`,
   the line `the application's UI crashed: RuntimeError: test: the UI crashes
   (shown)`, and a line `host shutting down for … s` that counts up. Did
   anything of Textual's screen stay in the window? Did a traceback flash by?
   Did the terminal ring its bell (Textual rings it at a crash)? In the
   pseudo-terminal no line but the shell's was on that screen.
2. **Type while it counts:** letters, arrows, Enter. The `shell keys=` line
   should count each of them once, and nothing else should happen.
3. **After 10 s** the prompt is back. Window A should show three things: a
   line `shell-rs: the application's UI crashed: …`, a line `shell-rs: the
   host then ended on its own (exit code 1). The terminal was put back.`, and
   the last lines of the host's log, each behind `  | `, with the error as
   the last of them. Type at the prompt: do the keys echo as usual? The
   totals should have a line `the host's UI crashed`, exit codes 1 and 1,
   and console modes the same as at the start.
4. **Ctrl+C on that screen.** New run with
   `HANDOFF_TEST_SLOW_CRASH_EXIT_S=60`. After the crash press Ctrl+C once and
   wait a few seconds. The count should go on: the shell passes the Ctrl+C
   to the host as a signal, and the host's rule for a first signal asks for
   an exit that is under way already. Press it again: the run should end at
   once, with `the host then ended after Ctrl+C (exit code 130)`.
5. **A crash while hidden.** New run with `HANDOFF_TEST_UI_CRASH=hidden:5`.
   Press `l`, then Ctrl+B, and wait. The shell's screen should change to
   `state=ENDING` with nothing of Textual's in between, and end as in step 3.
6. **A crash before the first show.** New run with
   `HANDOFF_TEST_UI_CRASH=never-shown:5`. Press nothing. The same as step 5,
   from the shell's ordinary screen.

The six steps were tried once each with this helper under the
pseudo-terminal, step 2 with letters only.

## What to record

For each kind of window: the run names, and for each part what only eyes can
tell. The logs hold the rest.

| Part | Window | Run names | What you saw |
| --- | --- | --- | --- |
| 1 look of a switch | | | |
| 2 keys | | | |
| 3 mouse | | | |
| 4 paste | | | |
| 5 focus and resize | | | |
| 6 K1 to K9 | | | |
| 7 S1 to S3 | | | |
| 8 shell first; the terminal's answer | | | |
| 9 a UI crash | | | |

## Limits of these steps

- They use the minimal Textual child (`child_late.py`), not the full
  application: no Console, no composer, no streamed reply.
- Windows only.
- One keyboard, one mouse and the terminals on one machine.
- In part 6 a process is ended without warning. An exception in Textual's
  UI is part 9. Any other Python error that unwinds was not tried by hand.
- `hand_check.py`, its kills and its signal were tried under the
  pseudo-terminal (`hand_check_pty.py`), not in a window.
- Ctrl+Break, and closing the window while the two programs run, are not in
  these steps. Nothing was built for them.
