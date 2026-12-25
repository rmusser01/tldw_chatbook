"""TASK-48668: late Workflows updates must not query a removed widget's controls.

Textual removes a widget's children before the widget itself, and
``is_mounted`` never turns False again. A worker result or a deferred callback
that lands in between finds no controls and raises ``NoMatches``. From the
Console region's worker, that closes the app.
"""

import asyncio
from types import SimpleNamespace

import pytest
from textual.app import App
from textual.screen import Screen

from tldw_chatbook.UI.Workflows_Modules.console_context import WorkflowConsoleContext
from tldw_chatbook.UI.Workflows_Modules.editor import WorkflowEditor
from tldw_chatbook.UI.Workflows_Modules.run_controls import WorkflowRunPanel


def text_of(widget, selector):
    return str(widget.query_one(selector).render())


def _console_context():
    widget = WorkflowConsoleContext(SimpleNamespace())

    def shown():
        return text_of(widget, "#workflows-run-status") == "No active workflow run"

    return widget, lambda: widget.apply_context(None), shown


def _run_panel():
    view = SimpleNamespace(
        run_id="run",
        workflow_id="workflow",
        revision_id="revision",
        state="running",
        step_id="step",
        message_code=None,
        review_instructions=None,
        review_text=None,
        pending_effect=None,
        note_id=None,
    )
    session = SimpleNamespace(
        subscribe=lambda callback: lambda: None, view=lambda: view
    )
    widget = WorkflowRunPanel(session)

    def shown():
        return text_of(widget, "#workflow-session-status") == "Running · step"

    return widget, widget.refresh_view, shown


def _editor():
    widget = WorkflowEditor(SimpleNamespace())

    deferred, scrolls = [], []

    def restore_after_layout():
        # Queue the callback once, while the editor is live, as real callers do.
        if not deferred:
            form = widget.query_one("#workflow-form")
            form.scroll_to = lambda **options: scrolls.append(options)
            widget.call_after_refresh = deferred.append
            widget.restore_view(focus=False)
        deferred[0]()

    return widget, restore_after_layout, lambda: bool(scrolls)


@pytest.mark.asyncio
@pytest.mark.parametrize("leave", ["exit", "switch_screen", "remove"])
@pytest.mark.parametrize("build", [_console_context, _run_panel, _editor])
async def test_updates_during_removal_touch_no_controls(build, leave):
    widget, update, shown = build()
    errors = []
    childless = 0

    async def update_on_every_loop_step():
        nonlocal childless
        while True:
            # Its controls have gone, but it is still linked to its parent.
            childless += widget.parent is not None and not widget.children
            try:
                update()
            except Exception as error:  # noqa: BLE001 - collected for the assert
                errors.append(repr(error))
            await asyncio.sleep(0)

    app = App()
    async with app.run_test() as pilot:
        await app.push_screen(Screen())
        await app.screen.mount(widget)
        await pilot.pause()
        update()
        assert shown(), "a live panel must still take the update"
        updates = asyncio.create_task(update_on_every_loop_step())
        if leave == "exit":
            app.exit()
        elif leave == "switch_screen":
            await app.switch_screen(Screen())
        else:
            await widget.remove()
    updates.cancel()

    assert childless, "no update landed after the controls were gone"
    assert not errors, f"{len(errors)} late updates failed, first: {errors[0]}"
