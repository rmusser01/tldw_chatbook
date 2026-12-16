"""Try hand_check.py, and its kills, under a Windows pseudo-terminal.

Run with the interpreter that has pywinpty and pyte (see the README):

    python hand_check_pty.py --python <project python> --shell-exe <shell-rs.exe> \
        --runs <scratch dir> --out <dir for summaries> --prefix r1 <case> [<case> ...]

Each case starts `hand_check.py run` in a pseudo-terminal, as a person would
in a window, ends one process with `hand_check.py kill`, and writes what was
left: the console modes, the last terminal modes either program switched,
and which processes still ran. A pseudo-terminal cannot show what a window
looks like afterwards; HAND_CHECKS.md covers that.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

import pyte
from winpty import PtyProcess

SPIKE = Path(__file__).resolve().parent
# case -> (process ended, when, what is on screen or which switch)
CASES = {
    "kill-host-shell-shown": ("host", "now", "shell"),
    "kill-host-textual-shown": ("host", "now", "textual"),
    "kill-shell-shell-shown": ("shell", "now", "shell"),
    "kill-shell-textual-shown": ("shell", "now", "textual"),
    "kill-host-to-shell": ("host", "to-shell", "textual"),
    "kill-host-to-textual": ("host", "to-textual", "shell"),
    "kill-shell-to-shell": ("shell", "to-shell", "textual"),
    "kill-shell-to-textual": ("shell", "to-textual", "shell"),
    "kill-launcher-textual-shown": ("launcher", "now", "textual"),
    # The two halves of the host's "end with the shell", each on its own:
    # a shutdown that hangs (only the bound ends the host), and the watch on
    # the shell's process with the control channel's end not acted on.
    "kill-shell-host-stalled": ("shell", "now", "textual"),
    "kill-shell-process-watch": ("shell", "now", "shell"),
    # A shutdown that takes 3 s: the terminal must be back long before it ends.
    "kill-shell-slow-exit-textual": ("shell", "now", "textual"),
    "kill-shell-slow-exit-hidden": ("shell", "now", "shell"),
    "ctrlc-behind-ctrlb": (None, None, None),
    "ctrlc-behind-l": (None, None, None),
    "ctrlc-at-boot": (None, None, None),
    # A Ctrl+C sent as a signal on purpose (hand_check.py signal). The host
    # answers with the application's rule: a graceful exit, and an immediate
    # one on a second signal. The shell ends when the host does.
    "signal-shell-shown": (None, None, "shell"),
    "signal-textual-shown": (None, None, "textual"),
    "signal-twice-slow-exit": (None, None, "textual"),
    "basic": (None, None, None),
}
CASE_ENV = {
    "kill-shell-host-stalled": {"HANDOFF_TEST_STALL_S": "30"},
    "kill-shell-process-watch": {"HANDOFF_TEST_NO_CHANNEL_WATCH": "1"},
    "kill-shell-slow-exit-textual": {"HANDOFF_TEST_SLOW_EXIT_S": "3"},
    "kill-shell-slow-exit-hidden": {"HANDOFF_TEST_SLOW_EXIT_S": "3"},
    "signal-twice-slow-exit": {"HANDOFF_TEST_SLOW_SIGNAL_EXIT_S": "3"},
}
# DEC private modes: alternate screen, mouse reporting (4), bracketed paste,
# focus reports, cursor shown.
TERMINAL_MODES = {"1049": "alternate_screen", "1000": "mouse_1000", "1003": "mouse_1003",
                  "1006": "mouse_1006", "1015": "mouse_1015", "2004": "bracketed_paste",
                  "1004": "focus_reports", "25": "cursor_shown"}
MODE_SWITCH = re.compile(r"\x1b\[\?(" + "|".join(TERMINAL_MODES) + r")([hl])")


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            records.append(json.loads(line))
        except ValueError:
            pass
    return records


def alive(pid: int) -> bool:
    listing = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True,
                             text=True, check=False).stdout
    return str(pid) in listing


class Session:
    def __init__(self, args: argparse.Namespace, name: str, case: str) -> None:
        self.args, self.name = args, name
        self.run = Path(args.runs) / name
        self.env = dict(os.environ)
        if self.env.get("TERM") == "dumb":
            self.env.pop("TERM")
        self.env.update(HAND_CHECK_RUNS=args.runs, PYTHONUNBUFFERED="1", PYTHONUTF8="1")
        for item in args.env or []:
            key, _, value = item.partition("=")
            self.env[key] = value
        self.env.update(CASE_ENV.get(case, {}))
        self.helper = [args.python, "-u", str(SPIKE / "hand_check.py")]
        argv = [*self.helper, "run", name, "--shell-exe", args.shell_exe]
        self.screen = pyte.Screen(120, 40)
        self.stream = pyte.Stream(self.screen)
        self.lock = threading.Lock()
        self.raw: list[str] = []
        self.raw_t: list[int] = []
        self.pending: list[str] = []
        self.proc = PtyProcess.spawn(argv, dimensions=(40, 120), env=self.env, cwd=str(SPIKE))
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self) -> None:
        while True:
            try:
                data = self.proc.read(65536)
            except Exception:  # noqa: BLE001 - the pty closed under us
                return
            if not data:
                time.sleep(0.005)
                continue
            with self.lock:
                self.raw.append(data)
                self.raw_t.append(time.time_ns())
                self.pending.append(data)

    def text(self) -> str:
        with self.lock:
            pending, self.pending = self.pending, []
            for data in pending:
                try:
                    self.stream.feed(data)
                except Exception:  # noqa: BLE001 - pyte does not know every sequence
                    pass
            return "\n".join(line.rstrip() for line in self.screen.display)

    def wait(self, predicate, timeout: float, what: str):  # type: ignore[no-untyped-def]
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            value = predicate()
            if value:
                return value
            time.sleep(0.02)
        raise RuntimeError(f"timed out waiting for {what}\n--- screen ---\n{self.text()}")

    def send(self, text: str, pace: float = 0.0) -> None:
        for char in text:
            self.proc.write(char)
            if pace:
                time.sleep(pace)

    def shell(self, kind: str) -> list[dict]:
        return [r for r in load(self.run / "shell.jsonl") if r.get("kind") == kind]

    def boot(self) -> None:
        # Shell first (HANDOFF_SHELL_FIRST=1): the shell has the terminal
        # before the host exists; the session is up when the host has attached.
        up = "host_attached" if self.env.get("HANDOFF_SHELL_FIRST") == "1" else "took_terminal"
        self.wait(lambda: self.shell(up), 60, "the shell on screen")
        self.wait(lambda: "SHELL-STUB" in self.text(), 10, "the shell's frame")

    def to_textual(self) -> None:
        before = len(self.shell("handoff_to_legacy"))
        self.send("l")
        self.wait(lambda: len(self.shell("handoff_to_legacy")) > before, 20, "Textual shown")
        self.wait(lambda: "TEXTUAL-LEGACY" in self.text(), 10, "Textual's frame")

    def to_shell(self) -> None:
        before = len(self.shell("handoff_to_shell"))
        self.send("\x02")
        self.wait(lambda: len(self.shell("handoff_to_shell")) > before, 20, "the shell shown")

    def kill(self, target: str, when: str, delay: float | None) -> str:
        command = [*self.helper, "kill", self.name, "--target", target, "--when", when]
        if delay is not None:
            command += ["--delay-ms", str(delay)]
        helper = subprocess.Popen(command, env=self.env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True)
        said = []
        if when != "now":
            assert helper.stdout is not None
            for line in helper.stdout:
                said.append(line)
                if line.startswith("armed"):
                    break
            time.sleep(0.3)
            self.send("\x02" if when == "to-shell" else "l")
        rest, _ = helper.communicate(timeout=40)
        return "".join(said) + rest

    def signal(self, times: int) -> str:
        command = [*self.helper, "signal", self.name, "--times", str(times), "--gap-ms", "300"]
        return subprocess.run(command, env=self.env, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=60).stdout

    def result(self) -> dict:
        deadline = time.monotonic() + 25.0
        while self.proc.isalive() and time.monotonic() < deadline:
            time.sleep(0.05)
        wrapper_ended = not self.proc.isalive()
        time.sleep(0.3)
        with self.lock:
            raw = "".join(self.raw)
            chunks = list(zip(self.raw, self.raw_t))
        last: dict[str, bool] = {}
        for number, flag in MODE_SWITCH.findall(raw):
            last[TERMINAL_MODES[number]] = flag == "h"
        notes = {r.get("kind"): r for r in load(self.run / "run.jsonl")}
        start, end = notes.get("wrapper_start", {}), notes.get("wrapper_end", {})
        hosts = [r.get("pid") for r in load(self.run / "child.jsonl") if r.get("kind") == "start"]
        left = end.get("left_running") or []
        result = {
            "wrapper_ended": wrapper_ended,
            "shell_exit_code": end.get("shell_code"),
            "console_modes_before": start.get("modes"),
            "console_modes_after": end.get("modes"),
            "console_modes_same": bool(start) and start.get("modes") == end.get("modes"),
            # The pseudo-terminal's own host asks for focus reports itself.
            "terminal_modes_last_switched": last,
            "left_running_8s_after_shell_ended": sorted(item.split()[0] for item in left),
            "ctrl_c_signals_at_wrapper": end.get("ctrl_c_signals"),
            "shell_log_end": [r.get("kind") + (f":{r['state']}" if "state" in r else "")
                              for r in load(self.run / "shell.jsonl")
                              if r.get("kind") not in ("stats", "key")][-4:],
            "host_log_end": [r.get("kind") for r in load(self.run / "child.jsonl")
                             if r.get("kind") not in ("stats", "key")][-3:],
        }
        if "killed" in notes:
            result["kill"] = {key: notes["killed"].get(key)
                              for key in ("target", "when", "detail", "mid_switch",
                                          "others_gone_ms")}
        if "signalled" in notes:
            result["signal"] = {key: notes["signalled"].get(key)
                                for key in ("sent", "delivered", "gap_ms", "gone_ms")}
        # Lifetimes and Ctrl+C, from the two programs' own logs.
        shell_log, host_log = load(self.run / "shell.jsonl"), load(self.run / "child.jsonl")
        by_kind = {r.get("kind"): r for r in shell_log}
        host_by_kind = {r.get("kind"): r for r in host_log}
        shell_exit = by_kind.get("exit", {})
        result["shell_reported"] = {key: shell_exit.get(key)
                                    for key in ("code", "host_code", "restored_from",
                                                "host_left_by_itself", "waited_ms")} \
            if shell_exit else None
        lost, stopped = host_by_kind.get("shell_lost"), host_by_kind.get("stopped_after_shell_loss")
        first = host_by_kind.get("terminal_put_back_first")
        result["host_on_shell_loss"] = None if not lost else {
            "noticed_by": lost.get("how"), "textual_was_hidden": lost.get("suspended"),
            "terminal_back_first_ms": (first or {}).get("ms"),
            "console_modes_then": (first or {}).get("modes"),
            "stop_ms": (stopped or {}).get("stop_ms"),
            "terminal_restored": (stopped or {}).get("terminal_restored"),
            "ended_by_the_bound": "shell_lost_forced_exit" in host_by_kind}
        if lost and first:
            # What the programs had switched half a second after the host put
            # the terminal back, long before a slow shutdown ends, and how much
            # reached the terminal from then until the host had stopped.
            cut = int(first.get("t") or 0) + 500_000_000
            end_t = int((stopped or {}).get("t") or 0)
            then: dict[str, bool] = {}
            for number, flag in MODE_SWITCH.findall("".join(c for c, t in chunks if t <= cut)):
                then[TERMINAL_MODES[number]] = flag == "h"
            result["host_on_shell_loss"]["terminal_modes_half_a_second_after"] = then
            result["host_on_shell_loss"]["characters_to_the_terminal_from_then_to_the_stop"] = (
                sum(len(c) for c, t in chunks if cut < t <= end_t) if end_t > cut else None)
        host_stats = [r for r in host_log if r.get("kind") == "stats"]
        flood = "ctrl+c" if self.args.flood_key == "\x03" else self.args.flood_key
        ctrl_c_shell = sum(1 for r in shell_log if r.get("kind") == "key"
                           and r.get("key") == flood)
        ctrl_c_textual = sum(1 for r in host_log if r.get("kind") == "key"
                             and r.get("key") == flood and r.get("where") in ("ui", "returned"))
        result["ctrl_c"] = {
            # The shell's own total at its exit; its log has one record per
            # signal only once the host has connected.
            "signals_at_shell": max(
                int(shell_exit.get("ctrl_c_signals") or 0),
                sum(int(r.get("count") or 0) for r in shell_log
                    if r.get("kind") == "ctrl_c_signal")),
            "signals_at_host": sum(1 for r in host_log if r.get("kind") == "ctrl_c_signal"),
            "host_did": [r.get("did") for r in host_log if r.get("kind") == "ctrl_c_signal"],
            "keys_at_shell": ctrl_c_shell, "keys_at_textual": ctrl_c_textual,
            "between_in": (by_kind.get("start") or {}).get("between_in"),
            "host_last_field": (host_stats[-1].get("field") if host_stats else None)}
        # Close the pseudo-terminal: does a host that outlived the shell end with it?
        self.proc.close(force=True)
        if left and hosts and isinstance(hosts[-1], int):
            deadline = time.monotonic() + 6.0
            while alive(hosts[-1]) and time.monotonic() < deadline:
                time.sleep(0.2)
            result["host_ended_when_console_closed"] = not alive(hosts[-1])
            if alive(hosts[-1]):
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(hosts[-1])],
                               capture_output=True, check=False)
        return result


def run_case(args: argparse.Namespace, case: str) -> dict:
    target, when, showing = CASES[case]
    name = f"{args.prefix}-{case}"
    session = Session(args, name, case)
    summary: dict[str, object] = {"case": case, "label": name}
    try:
        if case == "ctrlc-at-boot":
            session.wait(lambda: session.shell("start"), 30, "the shell's start record")
            time.sleep(0.15)
            session.send("\x03")
            summary["ctrl_c_sent"] = 1
        else:
            session.boot()
        if case == "basic":
            session.to_textual()
            session.send("abc", 0.03)
            time.sleep(0.6)
            session.send("\x02")
            session.send("12", 0.004)
            session.send("\x1b[A")
            session.send("\r")
            session.wait(lambda: len(session.shell("handoff_to_shell")) > 1, 20, "the shell again")
            time.sleep(0.6)
            session.send("l")
            session.send("xy", 0.004)
            session.wait(lambda: len(session.shell("handoff_to_legacy")) > 1, 20, "Textual again")
            time.sleep(0.8)
            session.to_shell()
            time.sleep(0.5)
            session.send("q")
        elif case == "ctrlc-at-boot":
            # Before the host's first report nothing reads keys, the console is
            # in its start mode, and Ctrl+C is the only way out.
            pass
        elif case in ("ctrlc-behind-ctrlb", "ctrlc-behind-l"):
            # Ctrl+C written every 4 ms across a switch. Between the two programs
            # the console is in its start mode, where Ctrl+C is a signal.
            sent, rounds, ended_in = 0, 0, None
            try:
                for number in range(1, args.rounds + 1):
                    ended_in = number
                    if case == "ctrlc-behind-ctrlb":
                        session.to_textual()
                        time.sleep(0.4)
                        before = len(session.shell("handoff_to_shell"))
                        session.send("\x02")
                        for _ in range(40):
                            session.send(args.flood_key)
                            sent += 1
                            time.sleep(0.004)
                        session.wait(lambda: len(session.shell("handoff_to_shell")) > before
                                     or not session.proc.isalive(), 20, "the shell, or the end")
                    else:
                        session.send("l")
                        for _ in range(20):
                            session.send(args.flood_key)
                            sent += 1
                            time.sleep(0.004)
                        time.sleep(0.8)
                        if session.proc.isalive():
                            session.to_shell()
                    time.sleep(0.6)
                    if not session.proc.isalive():
                        break
                    rounds, ended_in = number, None
                if session.proc.isalive():
                    session.send("q")
            except Exception as error:  # noqa: BLE001 - the pty closes when the programs end
                summary["stopped_by"] = str(error)[:200]
            summary.update(ctrl_c_sent=sent, switches_survived=rounds, ended_in_switch=ended_in,
                           ctrl_c_ignored=session.env.get("HAND_CHECK_KEEP_CTRL_C_IGNORED") == "1")
            summary["ctrl_c_sent"] = sent
            if args.flood_key != "\x03":
                summary["flood_key"] = args.flood_key
        elif case.startswith("signal-"):
            if showing == "textual":
                session.to_textual()
            time.sleep(0.5)
            summary["signal_helper_said"] = [
                re.sub(r" pid \d+", "", line) for line in
                session.signal(2 if "twice" in case else 1).splitlines()
                if line.startswith(("sent", "  host", "  shell", "  launcher", "could not",
                                    "no running"))]
            time.sleep(1.0)
            if not session.shell("exit") and session.proc.isalive():
                # The programs lived through it (the control run that ignores
                # the signal): leave by the shell's own quit.
                summary["survived_the_signal"] = True
                if showing == "textual":
                    session.to_shell()
                    time.sleep(0.4)
                session.send("q")
        else:
            if showing == "textual":
                session.to_textual()
            time.sleep(0.5)
            summary["kill_helper_said"] = [
                re.sub(r" pid \d+", "", line) for line in
                session.kill(str(target), str(when), args.delay).splitlines()
                if line.startswith(("ended", "  host", "  shell", "  launcher", "could not",
                                    "no running"))]
        summary.update(session.result())
        if "ctrl_c_sent" in summary and isinstance(summary.get("ctrl_c"), dict):
            counts = summary["ctrl_c"]
            counts["sent"] = summary["ctrl_c_sent"]
            counts["reached_neither"] = (summary["ctrl_c_sent"] - counts["keys_at_shell"]
                                         - counts["keys_at_textual"])
        if case == "basic" or case.startswith(("ctrlc", "signal")):
            totals = subprocess.run([*session.helper, "summary", name, "--short"], env=session.env,
                                    capture_output=True, text=True, encoding="utf-8",
                                    errors="replace").stdout
            summary["helper_summary"] = [line.strip() for line in totals.splitlines()[1:]
                                         if "console modes" not in line]
    except Exception as error:  # noqa: BLE001 - one failed case must not stop the rest
        summary["failed"] = str(error)[:2000]
        if session.proc.isalive():
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(session.proc.pid)],
                           capture_output=True, check=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--python", required=True, help="the project interpreter")
    parser.add_argument("--shell-exe", required=True)
    parser.add_argument("--runs", required=True, help="where hand_check.py keeps this try's logs")
    parser.add_argument("--out", required=True, help="where the summaries go")
    parser.add_argument("--prefix", default="r1")
    parser.add_argument("--delay", type=float, default=None, help="ms into a switch for a kill")
    parser.add_argument("--rounds", type=int, default=5, help="ctrlc cases: switches flooded")
    parser.add_argument("--env", action="append", help="NAME=value for hand_check.py")
    parser.add_argument("--flood-key", default="\x03",
                        help="ctrlc cases: the key written across the switch (Ctrl+C); "
                             "another key makes the control run")
    parser.add_argument("cases", nargs="+", choices=sorted(CASES))
    args = parser.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for case in args.cases:
        summary = run_case(args, case)
        (Path(args.out) / f"{args.prefix}-{case}.json").write_text(
            json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
