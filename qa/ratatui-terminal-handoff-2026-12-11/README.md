# Terminal-handoff spike for a ratatui shell beside Textual (2026-12-11)

Evidence for [ADR-385](../../backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md).

Question: can a ratatui shell and the Textual UI share one terminal by trading
it back and forth, with the Textual process still running while hidden?

Answer on Windows: yes, if the held `App.suspend()` is guarded (see
`handoff_child.py::_hold_hidden`). Without the guard the Textual app freezes.

Environment: Windows 10 19045, Python 3.12.10, Textual 8.2.8, Rust 1.100.1,
ratatui 0.30.2, crossterm 0.29.0, driven through a pseudo-terminal
(pywinpty 3.1.2, pyte 0.8.2). Other work kept the machine at 48 to 99% CPU.
The Chatbook application itself was never started.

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

- Keys typed right after the return key (`ctrl+b`) reach the hidden Textual UI
  (`legacy_keys_while_suspended`). Textual's input thread has already read them.
- The first return after a window resize took about 0.62 s in all three
  ratatui runs examined, and one of two stand-in A/B runs had a 0.95 s return
  at another point. The cause was not found.

## Not tested

- The full application with a live streaming turn across a hide.
- Linux and macOS. `shell-rs` reads console modes through `kernel32` for its log.
- Mouse. The pseudo-terminal on this Windows build delivered typed mouse
  reports as key presses, so the `mouse_while_*` fields say nothing about real
  mouse routing.
- A hand-driven terminal window, so nothing here speaks to flicker.
- Killing either process in the middle of a switch.

## Files

| File | Role |
| --- | --- |
| `shell-rs/` | The ratatui shell. Spawns the child on the same console; loopback control channel with a per-launch token. Windows only. |
| `shell_stub.py` | Python stand-in for the shell, written before Rust was installed. Same protocol and log format. |
| `handoff_child.py` | The Textual side: suspend, hold, resume, guards, counters. A mixin. |
| `child_min.py` | Minimal Textual app using the mixin. |
| `child_prod.py` | Production `TextualAppGuards`, full app CSS and `LogsScreen` in a private profile, isolated as `qa/windows-terminal-resize-2026-10-28/native_probe.py` is. |
| `harness_conpty.py` | Drives everything under a Windows pseudo-terminal and measures. |
| `summarize.py` | Prints one result file compactly. |
| `results/*.json` | One summary per run. Local paths are replaced by `<repo>`, `<spike>`, `<scratch>` and `<private-profiles>`. Raw per-run logs were not kept. |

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
- For `child_prod.py` add `--child prod-parts --child-args "<abs path>\child_prod.py|--profile|<private profile dir>" --real-marker "Application logs" --boot-timeout 180`.
  The profile directory must sit under an owned private parent, not `%TEMP%`.
  Delete it afterwards.
