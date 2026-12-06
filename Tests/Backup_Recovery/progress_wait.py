"""Lack-of-progress waits for the F9 child scripts (TASK-43745, TASK-43760).

A fixed wall-clock budget fails a loaded run that is only slow. The helpers
below fail once the child's process tree spends under 5% of a CPU for ``idle``
seconds: a hang, since the product's work (native reviews, publication) burns
CPU however loaded the host is. They are source text, spliced into a child
script at its ``#PROGRESS_WAIT#`` line, because each child is a fresh
``python -c`` process (one of them re-exec'd by the product's restart).
"""

import sys

MARKER = "#PROGRESS_WAIT#\n"

#: The one idle bound (s) for the children and their parents. Windows's 180 is
#: scaled from its old fixed budgets (90-360 s); it was not measured.
IDLE = 180.0 if sys.platform == "win32" else 60.0

_HELPERS = r'''
import psutil
_tree = psutil.Process()

def _tree_cpu_seconds():
    total = 0.0
    for member in (_tree, *_tree.children(recursive=True)):
        try:
            total += sum(member.cpu_times()[:2])
        except psutil.Error:
            pass  # a child that just exited
    return total

# Await done() (its truthy value), failing only on lack of progress. Windows
# keeps the larger bound its fixed budgets had.
async def until(done, what, idle=__IDLE__):
    still = window = time.monotonic()
    used = _tree_cpu_seconds()
    while True:
        result = done()
        if result:
            return result
        await asyncio.sleep(.03)
        now = time.monotonic()
        if now - window >= 1.0:
            spent = _tree_cpu_seconds()
            if spent - used > 0.05 * (now - window):
                still = now
            window, used = now, spent
        if now - still > idle:
            error = AssertionError(f"{what}: no progress for {idle:.0f}s")
            # A thread stuck under to_thread would hold asyncio.run's shutdown
            # (up to 300s) and then interpreter exit, so record the failure
            # and leave now.
            from Tests.Backup_Recovery.later_failure_diagnostics import record_failure
            record_failure(FAILURE_LOG, error=error)
            # Not print(): inside app.run_test() Textual captures stdout, and
            # os._exit drops what it holds.
            sys.__stderr__.write(f"child stopped: {error}\n")
            sys.__stderr__.flush()
            os._exit(1)

# Any awaitable, bounded the same way.
async def awaited(awaitable, what):
    task = asyncio.ensure_future(awaitable)
    await until(task.done, what)
    return await task

# service.wait without a wall-clock budget.
async def settled(service, operation_id, what):
    def done():
        try:
            return service.wait(operation_id, timeout=0)
        except TimeoutError:
            return None
    return await until(done, what)
'''


def with_progress_wait(script: str, failure_log: str) -> str:
    """Splice the helpers into ``script`` at its marker line.

    The script must already have imported ``asyncio``, ``os``, ``sys``,
    ``time`` and ``Path``. A hang is recorded at ``Path.home() / failure_log``.
    """
    if script.count(MARKER) != 1:
        raise ValueError("progress_wait_marker_missing")
    helpers = _HELPERS.replace("__IDLE__", repr(IDLE))
    return script.replace(MARKER, f"FAILURE_LOG = Path.home() / {failure_log!r}\n{helpers}")
