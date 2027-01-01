"""Run one lasting-sync step away from the Library screen's message pump (TASK-34000.72).

A check of 1,000 files takes about 12 s and its activation minutes. The screen
handlers awaited those calls, so the screen handled no key, click or repaint
until the step ended: the page stayed as it was, or blank, and everything
pressed meanwhile landed on the page that came after it.

The helpers take the Notes "host" -- ``LibraryNotesController``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from functools import partial
from typing import Any

from loguru import logger

from ...Library.library_shell_state import LIBRARY_ROW_BROWSE_NOTES
from ...Widgets.Library.library_adaptive_reader_shell import (
    LIBRARY_ADAPTIVE_READER_GRIP_CLASS,
)
from ...Widgets.Library.library_notes_add_from_files_canvas import (
    LibraryNotesAddFromFilesCanvas,
)
from ...Widgets.Library.library_notes_sync_roots_canvas import (
    LibraryNotesSyncRootsCanvas,
)
from .canvas_sync import _sync_library_canvas
from .library_ux_helpers import focus_notes_sync_roots_control

#: The app-owned worker group that holds the one running step.
SYNC_STEP_GROUP = "library_notes_sync_step"
#: What a user who left the page is told about an activation that did not work.
ACTIVATION_FAILED = (
    "Activating the sync folder failed. Open Notes to check it or add it again."
)
#: And about one that broke off: the folder may be active or not.
ACTIVATION_STOPPED = (
    "Activating the sync folder stopped unexpectedly. Open Notes to check it."
)
#: What a press that has to wait for that step is told.
SYNC_STEP_RUNNING = "Wait for the current sync step to finish."


def run_lasting_sync_step(
    host: Any,
    step: Callable[..., Awaitable[object]],
    *args: Any,
    on_review_page: bool = False,
    **kwargs: Any,
) -> None:
    """Start one sync controller call, then show the page it ends on.

    The worker is the app's and the step is shielded: leaving the Library does
    not cut a write off half way, and on quit the runtime's own shutdown waits
    for the step, within the shutdown grace period. One step at a time: a
    second press is refused with a notice; it neither cancels the first nor
    waits behind it.

    Args:
        host: The Notes controller.
        step: The sync controller method to call.
        *args: Its positional arguments.
        on_review_page: Leave the folder list for the review page first.
        **kwargs: Its keyword arguments.
    """

    app = host.app
    if any(
        worker.group == SYNC_STEP_GROUP and not worker.is_finished
        for worker in app.workers
    ):
        app.notify(SYNC_STEP_RUNNING, severity="warning")
        return
    if on_review_page:
        _show(host, "lasting_add", origin="roots")
    began_on = host._library_notes_view
    activation = step == host._library_notes_sync_controller.activate_root

    async def run() -> None:
        notice = ""
        task = asyncio.create_task(step(*args, **kwargs))
        try:
            result = await asyncio.shield(task)
        except asyncio.CancelledError:
            task.add_done_callback(
                lambda done: None if done.cancelled() else done.exception()
            )
            return
        except Exception as error:  # noqa: BLE001 -- or the page waits for ever
            logger.warning("notes sync: step failed ({})", type(error).__name__)
            await host._library_notes_sync_controller.step_failed()
            notice = ACTIVATION_STOPPED if activation else ""
        else:
            if activation and result is False:
                notice = ACTIVATION_FAILED
        await _land(host, app, began_on, notice=notice)

    app.run_worker(
        run(), name=SYNC_STEP_GROUP, group=SYNC_STEP_GROUP, exit_on_error=False
    )


async def _land(host: Any, app: Any, began_on: str, *, notice: str) -> None:
    """Show the page a finished step ended on, if the user is still there.

    task-32604 AC#3: a folder check that found effects lands on its review
    instead of leaving the user on the folder list, looking at it through a
    closed door; one that found none says so and stays put. A step that ends
    on the folder list goes back to it, unless the user opened Add from files
    in the meantime.

    Args:
        host: The Notes controller.
        app: The running Textual application captured when the step began.
        began_on: The Notes view the step was started from.
        notice: What to tell a user who left the page, or an empty string.
    """

    if app is None or not getattr(app, "is_running", True):
        return
    view = host._library_notes_view
    left = (
        # Another tab keeps this screen off the stack, and coming back to it
        # starts Library afresh, so its page is not seen again.
        host._screen not in app.screen_stack
        or host._library_selected_row_id != LIBRARY_ROW_BROWSE_NOTES
        or view not in {"lasting_add", "lasting_roots"}
    )
    if left:
        if notice:
            app.notify(notice, severity="warning")
        # No page is left to release a setup's folder, so that happens here.
        await host._library_notes_sync_controller.abandon_setup()
        return
    snapshot = host._library_notes_sync_controller.snapshot
    if view == began_on == "lasting_add" and snapshot.phase == "roots":
        _show(host, "lasting_roots", origin=None)
    elif view == "lasting_roots" and snapshot.phase == "review":
        # Only ‹ Notes releases the folder of a first check, so that review
        # keeps it even when the folder list was opened meanwhile.
        origin = None if snapshot.review.source == "setup" else "roots"
        _show(host, "lasting_add", origin=origin)


def _show(host: Any, view: str, *, origin: str | None) -> None:
    """Change the sync page; its first control takes focus (WF7-01).

    Not from a control elsewhere in the app: a step can last minutes, and the
    user may be typing in another pane by the time it ends. A pane grip does not
    count: focus falls onto one when the control that had it goes away.
    """

    focused = host._screen.focused
    moved = (
        focused is not None
        and focused.is_attached
        and not focused.has_class(LIBRARY_ADAPTIVE_READER_GRIP_CLASS)
        and not any(
            isinstance(
                node, (LibraryNotesAddFromFilesCanvas, LibraryNotesSyncRootsCanvas)
            )
            for node in focused.ancestors_with_self
        )
    )
    focus = (
        partial(focus_notes_sync_roots_control, host)
        if view == "lasting_roots"
        else host._focus_library_notes_lasting_control
    )
    host._library_notes_lasting_origin = origin
    host._library_notes_view = view
    host._apply_library_notes_footer_context()
    _sync_library_canvas(host, "notes", then=None if moved else focus)


__all__ = ["SYNC_STEP_GROUP", "SYNC_STEP_RUNNING", "run_lasting_sync_step"]
