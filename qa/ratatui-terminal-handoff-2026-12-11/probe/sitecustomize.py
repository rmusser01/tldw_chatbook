"""Measurement only: what the full-application host does while it is hidden.

Python imports a module named ``sitecustomize`` at its start when one is on
its path. Put this folder on ``PYTHONPATH`` for the host of one run, and
name a file for the records:

    live_turn.py ... --env PYTHONPATH=<this folder>
                     --env HANDOFF_PROBE_OUT=<file.jsonl>
                     --env HANDOFF_PROBE_AT=2,5,10,20,30

It changes no file. Once the spike's app class exists (``child_full.py``)
it wraps two methods in memory:

* the app's ``handoff_hidden`` hook, to learn the app and the moment of the
  first hide;
* ``ConsoleBoundedSection._reconcile`` of the application, to count its
  passes per section.

At each of ``HANDOFF_PROBE_AT`` seconds after the first hide it appends one
record: the process's CPU seconds, the passes counted, and, unless
``HANDOFF_PROBE_LIGHT=1``, what each asyncio task awaits and where each
thread is. Without ``HANDOFF_PROBE_OUT`` it does nothing.
"""
import json
import os
import sys
import threading
import time

OUT = os.environ.get("HANDOFF_PROBE_OUT")
AT = [float(x) for x in os.environ.get("HANDOFF_PROBE_AT", "4,8").split(",") if x]
LIGHT = os.environ.get("HANDOFF_PROBE_LIGHT") == "1"
STATE: dict = {}
COUNTS: dict = {}
NAMES: dict = {}
DETAIL: list = []


def _where(code, lineno: int) -> str:
    folder = os.path.basename(os.path.dirname(code.co_filename))
    return f"{folder}/{os.path.basename(code.co_filename)}:{lineno}:{code.co_name}"


def _count_reconciles() -> bool:
    module = sys.modules.get("tldw_chatbook.Widgets.Console.console_bounded_section")
    cls = getattr(module, "ConsoleBoundedSection", None)
    if cls is None or "_reconcile" not in vars(cls):
        return False
    original = cls._reconcile

    def counted(self):  # type: ignore[no-untyped-def]
        key = id(self)
        COUNTS[key] = COUNTS.get(key, 0) + 1
        if key not in NAMES:
            NAMES[key] = (f"{type(self).__name__}#{self.id} in "
                          f"{type(self.parent).__name__}#{getattr(self.parent, 'id', None)}")
        if COUNTS[key] in (2000, 2001, 2002):
            # A section this far in is spinning: what does it see?
            try:
                viewport = self._native_scroll_owner or self.query_one(f"#{self.viewport_id}")
                DETAIL.append({"pass": COUNTS[key],
                               "viewport": f"{type(viewport).__name__}#{viewport.id}",
                               "laid_out_height": viewport.content_region.height,
                               "styles_height": str(viewport.styles.height),
                               "wanted_lines": self._desired_content_lines,
                               "max_content_lines": self.max_content_lines,
                               "on_the_active_screen": self.screen is self.app.screen})
            except Exception as error:  # a probe must not end the host
                DETAIL.append({"error": repr(error)[:200]})
        return original(self)

    cls._reconcile = counted
    return True


def _chain(task) -> list[str]:
    """The coroutines a task is suspended in, outermost first."""
    out, coro, seen = [], task.get_coro(), 0
    while coro is not None and seen < 60:
        frame = (getattr(coro, "cr_frame", None) or getattr(coro, "gi_frame", None)
                 or getattr(coro, "ag_frame", None))
        out.append(_where(frame.f_code, frame.f_lineno) if frame is not None
                   else f"<{type(coro).__name__}>")
        coro = (getattr(coro, "cr_await", None) or getattr(coro, "gi_yieldfrom", None)
                or getattr(coro, "ag_await", None))
        seen += 1
    return out


def _dump(label: float) -> None:
    import asyncio

    app = STATE["app"]
    record: dict = {
        "at_s": label, "since_hidden_s": round(time.monotonic() - STATE["t"], 2),
        "cpu_s": round(time.process_time(), 2),
        "hidden": getattr(app, "_handoff_suspended", None),
        "hides_so_far": getattr(app, "_hidden_count", None),
        "reconcile_passes": sum(COUNTS.values()), "reconcile_sections": len(COUNTS),
        "reconcile_by_section": [[NAMES.get(k), n] for k, n in
                                 sorted(COUNTS.items(), key=lambda kv: -kv[1])[:8]],
        "spinning_section_sees": DETAIL[:3]}
    try:
        record["updates_held"] = app._batch_count
        if not LIGHT:
            screens = list(app._screen_stack)
            record["app_queue"] = app._message_queue.qsize()
            loop = screens[-1]._task.get_loop()
            tasks: list = []
            for _ in range(20):
                try:
                    tasks = list(asyncio.all_tasks(loop))
                    break
                except RuntimeError:  # the set changed while it was copied
                    continue
            waiting = []
            for task in tasks:
                chain = _chain(task)
                if any("_get_message" in part for part in chain[-4:]):
                    continue  # a message pump with nothing to do
                if any("timer.py" in part for part in chain) and len(chain) <= 6:
                    continue  # a timer asleep
                waiting.append({"task": task.get_name()[:110], "chain": chain[-34:]})
            record["tasks"] = len(tasks)
            record["tasks_not_idle"] = waiting[:60]
            names = {t.ident: t.name for t in threading.enumerate()}
            threads = []
            for ident, frame in sys._current_frames().items():
                stack = []
                while frame is not None and len(stack) < 14:
                    stack.append(_where(frame.f_code, frame.f_lineno))
                    frame = frame.f_back
                threads.append({"thread": names.get(ident, str(ident)), "stack": stack})
            record["threads"] = threads
            executor = getattr(loop, "_default_executor", None)
            if executor is not None:
                record["default_executor"] = {
                    "max_workers": executor._max_workers, "threads": len(executor._threads),
                    "queued": executor._work_queue.qsize()}
    except Exception as error:  # a probe must not end the host
        record["error"] = repr(error)[:300]
    with open(OUT, "a", encoding="utf-8") as handle:  # type: ignore[arg-type]
        handle.write(json.dumps(record) + "\n")


def _probe() -> None:
    cls = None
    for turn in range(600):
        time.sleep(0.1)
        main = sys.modules.get("__main__")
        cls = getattr(main, "HandoffTldwCli", None)
        if cls is not None:
            break
        script = os.path.basename(getattr(main, "__file__", "") or "")
        if turn > 30 and script != "child_full.py":
            return  # another program that inherited the path
    if cls is None:
        return
    original = cls.handoff_hidden

    def hooked(self):  # type: ignore[no-untyped-def]
        if "app" not in STATE:
            STATE["app"], STATE["t"] = self, time.monotonic()
        return original(self)

    cls.handoff_hidden = hooked
    wrapped = False
    while "app" not in STATE:
        time.sleep(0.05)
        wrapped = wrapped or _count_reconciles()
    for at in AT:
        wait = STATE["t"] + at - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _dump(at)


if OUT:
    threading.Thread(target=_probe, daemon=True, name="probe-tasks").start()
