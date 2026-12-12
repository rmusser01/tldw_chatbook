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
    "ctrlc-behind-ctrlb": (None, None, None),
    "ctrlc-behind-l": (None, None, None),
    "basic": (None, None, None),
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
    def __init__(self, args: argparse.Namespace, name: str) -> None:
        self.args, self.name = args, name
        self.run = Path(args.runs) / name
        self.env = dict(os.environ)
        if self.env.get("TERM") == "dumb":
            self.env.pop("TERM")
        self.env.update(HAND_CHECK_RUNS=args.runs, PYTHONUNBUFFERED="1", PYTHONUTF8="1")
        for item in args.env or []:
            key, _, value = item.partition("=")
            self.env[key] = value
        self.helper = [args.python, "-u", str(SPIKE / "hand_check.py")]
        argv = [*self.helper, "run", name, "--shell-exe", args.shell_exe]
        self.screen = pyte.Screen(120, 40)
        self.stream = pyte.Stream(self.screen)
        self.lock = threading.Lock()
        self.raw: list[str] = []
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
        self.wait(lambda: self.shell("took_terminal"), 60, "the shell on screen")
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

    def result(self) -> dict:
        deadline = time.monotonic() + 25.0
        while self.proc.isalive() and time.monotonic() < deadline:
            time.sleep(0.05)
        wrapper_ended = not self.proc.isalive()
        time.sleep(0.3)
        with self.lock:
            raw = "".join(self.raw)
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
                              for key in ("target", "when", "detail", "mid_switch")}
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
    session = Session(args, name)
    summary: dict[str, object] = {"case": case, "label": name}
    try:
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
                            session.send("\x03")
                            sent += 1
                            time.sleep(0.004)
                        session.wait(lambda: len(session.shell("handoff_to_shell")) > before
                                     or not session.proc.isalive(), 20, "the shell, or the end")
                    else:
                        session.send("l")
                        for _ in range(20):
                            session.send("\x03")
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
        else:
            if showing == "textual":
                session.to_textual()
            time.sleep(0.5)
            summary["kill_helper_said"] = [
                re.sub(r" pid \d+", "", line) for line in
                session.kill(str(target), str(when), args.delay).splitlines()
                if line.startswith(("ended", "  3 s later", "could not", "no running"))]
        summary.update(session.result())
        if case == "basic" or case.startswith("ctrlc"):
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
