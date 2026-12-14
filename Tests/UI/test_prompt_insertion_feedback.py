"""TASK-34000.35 (L-26): Prompt insertion says what happens to {{name}} and
to Instructions, before Apply and after insert, and a short insert stays
readable. The shared dialog (TASK-199 harnesses) and the real Console."""

from __future__ import annotations

import pytest
from textual.widgets import Button, Checkbox, Static

from Tests.UI.test_prompt_variables_dialog import (
    BundledDialogHarness,
    DialogHarness,
    _painted_region_text,
    _request,
)
from tldw_chatbook.Utils.input_validation import escape_markup
from tldw_chatbook.Widgets.Console.prompt_variables_dialog import (
    APPLY_BUTTON_ID,
    ORIGINAL_BUTTON_ID,
    STATUS_ID,
    SYSTEM_CHECKBOX_COPY,
    SYSTEM_CHECKBOX_ID,
    SYSTEM_COPY_ID,
)

# Mounted Console tests (Task 5) retain the configuration admitted at collection.
pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

SUMMARIZE = "Summarize the following notes into Decisions and Action Items: {{notes}}"
RENDERED = "Summarize the following notes into Decisions and Action Items: {notes}"


async def _until(pilot, predicate, message):
    from Tests.UI.test_library_shell import _wait_for_condition

    await _wait_for_condition(pilot, predicate, message=message)


def _notice(dialog) -> Static:
    """The one displayed Static that carries the escape notice."""
    carriers = [
        widget
        for widget in dialog.query(Static)
        if widget.display and " will be inserted " in str(widget.renderable)
    ]
    assert len(carriers) == 1, [str(widget.renderable) for widget in carriers]
    return carriers[0]


@pytest.mark.parametrize("size", [(120, 40), (64, 24)], ids=["120x40", "64x24"])
async def test_a_prompt_without_variables_names_its_literal_braces_and_its_instructions(size):
    """AC#4/#5 (L-26). RED on 5f89b829c1: the title is "Prompt variables",
    the status is empty and nothing says "Instructions"."""
    from tldw_chatbook.Widgets.Console.prompt_variables_dialog import (
        INSTRUCTIONS_ID, TITLE_ID,
    )

    app = BundledDialogHarness()
    async with app.run_test(size=size) as pilot:
        app.show(_request(system_text="Be terse.", user_text=SUMMARIZE, destination="append_active"))
        await _until(pilot, lambda: bool(app.screen.query(f"#{STATUS_ID}")), "dialog never mounted")
        dialog = app.screen
        assert str(dialog.query_one(f"#{TITLE_ID}", Static).renderable) == "Use prompt in Console"
        # Fix round 1 (review I-1): the title already says there are no
        # variables, so the notice carries no "No variables — " prefix.
        assert str(_notice(dialog).renderable) == "{{notes}} will be inserted as {notes}"
        line = dialog.query_one(f"#{INSTRUCTIONS_ID}", Static)
        assert line.display and str(line.renderable) == "Instructions not applied."
        assert _painted_region_text(line) == "Instructions not applied."
        checkbox = dialog.query_one(f"#{SYSTEM_CHECKBOX_ID}", Checkbox)
        copy = dialog.query_one(f"#{SYSTEM_COPY_ID}", Static)
        # Review minor 2: the line sits beside its checkbox's last row, under
        # the checkbox copy, not a blank row away next to the variables pane.
        assert (line.region.x, line.region.y) == (copy.region.x, checkbox.region.bottom - 1), (
            f"line {line.region} checkbox {checkbox.region} copy {copy.region}"
        )
        assert str(checkbox.label) == SYSTEM_CHECKBOX_COPY == (
            "Replace the current session System prompt with this System lane"
        ), "ADR-310 copy unchanged (guard)"
        assert checkbox.value is False, "ADR-310 default unchanged (guard)"
        apply_button = dialog.query_one(f"#{APPLY_BUTTON_ID}", Button)
        assert 0 <= apply_button.region.y < size[1], "Apply stays reachable at the floor"

        checkbox.focus()
        await _until(pilot, lambda: dialog.focused is checkbox, "checkbox never focused")
        await pilot.press("space")
        await _until(pilot, lambda: not line.display, "the Instructions line never cleared")
        assert str(dialog.query_one(f"#{TITLE_ID}", Static).renderable) == "Use prompt in Console"


async def test_a_prompt_with_variables_keeps_its_title_and_still_names_literal_braces():
    """AC#4. RED on 5f89b829c1: the status is empty."""
    from tldw_chatbook.Widgets.Console.prompt_variables_dialog import TITLE_ID

    app = DialogHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        app.show(_request(user_text="Hello {name}; literal {{name}}."))
        await _until(pilot, lambda: bool(app.screen.query(f"#{STATUS_ID}")), "dialog never mounted")
        dialog = app.screen
        assert str(dialog.query_one(f"#{TITLE_ID}", Static).renderable) == "Prompt variables"
        assert str(_notice(dialog).renderable) == "{{name}} will be inserted as {name}"


async def test_the_title_follows_the_plan_when_system_replacement_turns_on():
    """Review minor 1 (guard): a System lane with a variable flips the title
    to "Prompt variables" when replacement is turned on, and back."""
    from tldw_chatbook.Widgets.Console.prompt_variables_dialog import TITLE_ID

    app = DialogHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        app.show(_request(system_text="Use {tone}.", user_text=SUMMARIZE, destination="append_active"))
        await _until(pilot, lambda: bool(app.screen.query(f"#{STATUS_ID}")), "dialog never mounted")
        dialog = app.screen
        title = dialog.query_one(f"#{TITLE_ID}", Static)
        assert str(title.renderable) == "Use prompt in Console"
        checkbox = dialog.query_one(f"#{SYSTEM_CHECKBOX_ID}", Checkbox)
        checkbox.focus()
        await _until(pilot, lambda: dialog.focused is checkbox, "checkbox never focused")
        await pilot.press("space")
        await _until(
            pilot, lambda: str(title.renderable) == "Prompt variables",
            lambda: f"title stayed {title.renderable!s} with System {{tone}} on",
        )
        await pilot.press("space")
        await _until(
            pilot, lambda: str(title.renderable) == "Use prompt in Console",
            lambda: f"title stayed {title.renderable!s} with System off",
        )


@pytest.mark.parametrize(
    ("user_text", "painted", "full"),
    [
        (
            "Summarize for {{customer_account}} please.",
            "{{customer_account}} will be inserted as {customer_account}",
            "{{customer_account}} will be inserted as {customer_account}",
        ),
        (
            "{{notes}} and {{due_date}}",
            "{{notes}}, {{due_date}} will be inserted as {notes}, {due_date}",
            "{{notes}}, {{due_date}} will be inserted as {notes}, {due_date}",
        ),
        (
            "{{alpha}} {{beta}} {{gamma}} {{delta}}",
            "{{alpha}}, {{beta}} +2 more will be inserted with single braces",
            "{{alpha}}, {{beta}}, {{gamma}}, {{delta}} will be inserted as "
            "{alpha}, {beta}, {gamma}, {delta}",
        ),
    ],
    ids=["one-long-name", "two-names", "four-names"],
)
async def test_the_notice_is_painted_whole_at_the_64x24_floor(user_text, painted, full):
    """Review I-1 (AC#4). RED on 7bd6334ee4: the notice shared the one-row
    status and painted 'No variables — {{customer_account}} will be' at
    64x24, cut before the result it states."""
    app = BundledDialogHarness()
    async with app.run_test(size=(64, 24)) as pilot:
        app.show(_request(system_text="Be terse.", user_text=user_text, destination="append_active"))
        await _until(pilot, lambda: bool(app.screen.query(f"#{STATUS_ID}")), "dialog never mounted")
        dialog = app.screen
        notice = _notice(dialog)
        await _until(
            pilot, lambda: _painted_region_text(notice) == painted,
            lambda: f"painted {_painted_region_text(notice)!r} in {notice.region}",
        )
        assert str(notice.renderable) == painted
        assert notice.tooltip == escape_markup(full), "the full list is on hover"
        shell = dialog.query_one("#prompt-variables-dialog")
        actions = dialog.query_one("#prompt-variables-actions")
        assert notice.region.bottom <= actions.region.y
        assert shell.content_region.contains_region(actions.region), "Apply stays reachable"
        apply_button = dialog.query_one(f"#{APPLY_BUTTON_ID}", Button)
        assert "Apply" in _painted_region_text(apply_button)


@pytest.mark.parametrize("control", [APPLY_BUTTON_ID, ORIGINAL_BUTTON_ID])
async def test_the_dialog_application_carries_its_receipt_facts(control):
    """R5/PF1. RED on 5f89b829c1: AttributeError: instructions_left_out."""
    app = DialogHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        app.show(_request(system_text="Be terse.", user_text=SUMMARIZE, destination="append_active"))
        await _until(pilot, lambda: bool(app.screen.query(f"#{control}")), "dialog never mounted")
        button = app.screen.query_one(f"#{control}", Button)
        button.focus()
        await _until(pilot, lambda: app.screen.focused is button, "button never focused")
        await pilot.press("enter")
        await _until(pilot, lambda: bool(app.results), "the dialog never dismissed")
    application = app.results[0]
    assert application.instructions_left_out is True
    assert application.user_text == (RENDERED if control == APPLY_BUTTON_ID else SUMMARIZE)


async def test_the_library_handoff_keeps_the_instructions_lane_flag():
    """R5. Library's application reaches Console through the pending-handoff
    store, which rebuilds it field by field; the lane flag must survive that
    copy or Console's receipt could never say "Instructions not applied" for
    Library. RED on 5f89b829c1: TypeError, no instructions_left_out field."""
    from dataclasses import fields

    from tldw_chatbook.Prompt_Management.prompt_variables import PromptVariableApplication
    from tldw_chatbook.UI.Navigation.pending_handoff_store import (
        HandoffChannel,
        PendingHandoffStore,
    )

    application = PromptVariableApplication(
        system_text=None,
        user_text=RENDERED,
        apply_system=False,
        apply_user=True,
        destination="append_active",
        target_session_id="console-session-7",
        composer_fingerprint=None,
        system_fingerprint=None,
        instructions_left_out=True,
        created_monotonic=10.0,
    )
    store = PendingHandoffStore()
    store.stage(HandoffChannel.CONSOLE_PROMPT_INSERT, application)
    claim = store.claim(HandoffChannel.CONSOLE_PROMPT_INSERT)
    assert claim is not None and claim.value is not application
    assert claim.value.instructions_left_out is True
    for item in fields(application):
        assert getattr(claim.value, item.name) == getattr(application, item.name), item.name
