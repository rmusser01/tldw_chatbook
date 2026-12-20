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


# --- Console: the count receipt, and literal text under the cap ------------

ONE_LEFT = "Prompt inserted · 1 placeholder was left unfilled — it's shown in the composer"


def _recording_notify(app) -> list:
    calls: list = []
    app.notify = lambda message, **kwargs: calls.append((str(message), kwargs))
    return calls


def _prompt_insert_channel():
    from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel

    return HandoffChannel.CONSOLE_PROMPT_INSERT


def _record_send_attempts(console) -> list:
    """Record every call into the Console's visible send: Enter, the Send
    button, or anything else that asks to send. A `/prompt` Enter is one."""
    attempts: list = []
    real = console._send_console_message_from_visible_action

    async def recording(**kwargs):
        attempts.append(kwargs)
        return await real(**kwargs)

    console._send_console_message_from_visible_action = recording
    return attempts


async def _assert_nothing_sent(
    host, pilot, gateway, composer, draft: str, attempts: list, *, enters: int = 0
) -> None:
    """Spend guard (fix round 1, review M4): the insert asked for no send and
    none reached validation, and after the Console settles (idle, every
    worker done, idle again) that still holds, the draft is still in the
    composer, and no provider call ran. ``enters`` counts the test's own
    Enter presses (a `/prompt` command goes through the same entry)."""
    import asyncio

    assert len(attempts) == enters, f"{len(attempts)} send attempts, {enters} Enter"
    assert not gateway.validation_started.is_set(), "a send reached validation"
    await pilot.pause()
    await asyncio.wait_for(
        asyncio.gather(
            *(worker.wait() for worker in list(host.workers)), return_exceptions=True
        ),
        10,
    )
    await pilot.pause()
    assert len(attempts) == enters, f"{len(attempts)} send attempts, {enters} Enter"
    assert composer.draft_text() == draft, "the draft left the composer"
    assert not gateway.validation_started.is_set(), "a send reached validation"
    assert gateway.stream_calls == 0, "a provider call ran"


async def test_a_library_append_under_the_cap_is_text_with_a_receipt():
    """AC#5 (O2) + O1 receipt. RED on 5f89b829c1: the 70-character insert
    collapses into "Pasted text | 70 characters" and nothing is said."""
    from dataclasses import replace

    from Tests.UI.test_console_command_composer import _library_prompt_application
    from Tests.UI.test_console_send_acknowledgement import (
        build, eager_tasks, ready_console, until,
    )

    host, gateway, _timeline = build()
    async with host.run_test(size=(160, 45)) as pilot:
        with eager_tasks():
            console, composer = await ready_console(host, pilot, gateway)
            attempts = _record_send_attempts(console)
            gateway.validation_release.set()
            composer.load_draft("")
            await until(lambda: composer.draft_text() == "")
            calls = _recording_notify(host.app_instance)
            application = replace(
                _library_prompt_application(console, RENDERED), instructions_left_out=True,
            )
            host.app_instance.pending_handoffs.stage(_prompt_insert_channel(), application)
            await console._consume_pending_console_prompt_insert()
            await until(lambda: composer.draft_text() == RENDERED)
            shown = composer._display_draft_text()
            assert RENDERED in shown and "Pasted text" not in shown, shown
            assert composer.has_paste_segments(), "paste provenance kept (PF9)"
            await until(lambda: any(c[0].startswith("Prompt inserted") for c in calls))
            await _assert_nothing_sent(host, pilot, gateway, composer, RENDERED, attempts)
            assert (ONE_LEFT + " · Instructions not applied", {"markup": False}) in calls, calls
            assert all("{" not in message for message, _kw in calls), calls  # names nothing (PF1)


async def test_a_library_append_onto_a_draft_under_the_cap_is_text():
    """AC#5 (O2), the second append site: onto existing text the payload
    goes in after a line break, and the cap reads the payload, not the
    break. RED on 5f89b829c1: "\\n" + 70 characters collapses."""
    from Tests.UI.test_console_command_composer import _library_prompt_application
    from Tests.UI.test_console_send_acknowledgement import (
        build, eager_tasks, ready_console, until,
    )

    host, gateway, _timeline = build()
    async with host.run_test(size=(160, 45)) as pilot:
        with eager_tasks():
            console, composer = await ready_console(host, pilot, gateway)
            attempts = _record_send_attempts(console)
            gateway.validation_release.set()
            composer.load_draft("Question:")
            await until(lambda: composer.draft_text() == "Question:")
            calls = _recording_notify(host.app_instance)
            host.app_instance.pending_handoffs.stage(
                _prompt_insert_channel(), _library_prompt_application(console, RENDERED)
            )
            await console._consume_pending_console_prompt_insert()
            await until(lambda: composer.draft_text() == "Question:\n" + RENDERED)
            shown = composer._display_draft_text()
            assert RENDERED in shown and "Pasted text" not in shown, shown
            assert composer.has_paste_segments(), "paste provenance kept (PF9)"
            await until(lambda: any(c[0].startswith("Prompt inserted") for c in calls))
            await _assert_nothing_sent(
                host, pilot, gateway, composer, "Question:\n" + RENDERED, attempts
            )
            assert (ONE_LEFT, {"markup": False}) in calls, calls
            assert all("{" not in message for message, _kw in calls), calls


async def test_slash_prompt_under_the_cap_is_text_with_a_receipt(tmp_path):
    """AC#4/#5 (direct path). RED on 5f89b829c1: the body collapses and no receipt."""
    from Tests.UI.test_console_command_composer import _real_prompt_scope_service
    from Tests.UI.test_console_send_acknowledgement import (
        build, eager_tasks, press, ready_console, until,
    )

    host, gateway, _timeline = build()
    db, service = _real_prompt_scope_service(tmp_path)
    db.add_prompt(name="Summarize meeting notes", author="", details="",
                  system_prompt="", user_prompt=SUMMARIZE, keywords=[])
    host.app_instance.prompt_scope_service = service
    async with host.run_test(size=(160, 45)) as pilot:
        with eager_tasks():
            console, composer = await ready_console(host, pilot, gateway)
            attempts = _record_send_attempts(console)
            gateway.validation_release.set()
            calls = _recording_notify(host.app_instance)
            composer.load_draft("/prompt Summarize meeting notes")
            await until(lambda: composer.draft_text() == "/prompt Summarize meeting notes")
            press(host, "enter", "\r")
            await until(lambda: composer.draft_text() == RENDERED)
            shown = composer._display_draft_text()
            assert RENDERED in shown and "Pasted text" not in shown, shown
            assert composer.has_paste_segments(), "paste provenance kept (PF9)"
            await until(lambda: any(c[0].startswith("Prompt inserted") for c in calls))
            await _assert_nothing_sent(host, pilot, gateway, composer, RENDERED, attempts, enters=1)
            assert (ONE_LEFT, {"markup": False}) in calls, calls
            assert all("{" not in message for message, _kw in calls), calls


@pytest.mark.parametrize(
    ("payload", "count"),
    [
        ('{"key": "value"}', 0),       # the JSON escape {{"key": "value"}} rendered
        ("{X}", 1),                    # {{{name}}} rendered with value "X"
        ("{1x} and { a }", 0),         # not placeholder-shaped
        ("{a} {b} {a}", 2),            # unique names
        ("{" + "n" * 65 + "} {a} {b}", 3),  # past the name limit (fix round 1, M1)
    ],
)
async def test_the_receipt_counts_placeholder_shaped_spans_only(payload, count):
    """Review Focus 4 (PF1): the count is the unique valid {name} spans the
    composer now shows, limit-free (fix round 1). Pure, on the receipt's own
    counter. Async only because this module's pytestmark carries asyncio."""
    from tldw_chatbook.Prompt_Management.prompt_variables import unique_placeholder_count

    assert unique_placeholder_count(payload) == count


@pytest.mark.parametrize("flow", ["append", "append-collapse-off", "slash"])
async def test_a_prompt_over_the_cap_still_collapses(flow, tmp_path):
    """Guard (O2, R7, Review Focus 5): over the cap the paste rule still
    decides -- a chip when collapsing is on, text when it is off. Passes on
    5f89b829c1 and after."""
    from Tests.UI.test_console_command_composer import (
        _library_prompt_application, _real_prompt_scope_service,
    )
    from Tests.UI.test_console_send_acknowledgement import (
        build, eager_tasks, press, ready_console, until,
    )

    body = "w" * 401
    host, gateway, _timeline = build()
    if flow == "slash":
        db, service = _real_prompt_scope_service(tmp_path)
        db.add_prompt(name="Big", author="", details="", system_prompt="",
                      user_prompt=body, keywords=[])
        host.app_instance.prompt_scope_service = service
    async with host.run_test(size=(160, 45)) as pilot:
        with eager_tasks():
            console, composer = await ready_console(host, pilot, gateway)
            attempts = _record_send_attempts(console)
            gateway.validation_release.set()
            composer.load_draft("")
            if flow == "append-collapse-off":
                composer.collapse_large_pastes = False  # PF7: the setter
            if flow == "slash":
                composer.load_draft("/prompt Big")
                await until(lambda: composer.draft_text() == "/prompt Big")
                press(host, "enter", "\r")
                await until(lambda: composer.draft_text() == body)
            else:
                host.app_instance.pending_handoffs.stage(
                    _prompt_insert_channel(), _library_prompt_application(console, body)
                )
                await console._consume_pending_console_prompt_insert()
                await until(lambda: composer.draft_text() == body)
            shown = composer._display_draft_text()
            if flow == "append-collapse-off":
                assert body[:20] in shown and "characters" not in shown, shown
            else:
                assert composer.has_paste_segments(), shown
                assert "characters" in shown and body[:20] not in shown, shown
            await _assert_nothing_sent(
                host, pilot, gateway, composer, body, attempts, enters=int(flow == "slash")
            )


# --- Fix round 1 (review 2026-12-14): a limit-free count, the token variant,
# a final line break, and no receipt for a refused insert ------------------

THREE_LEFT = (
    "Prompt inserted · 3 placeholders were left unfilled — they're shown in the "
    "composer"
)
ONE_INSIDE = (
    "Prompt inserted · 1 placeholder was left unfilled — it's inside the pasted "
    "text (Ctrl+E expand)"
)
TOKEN_SOURCE = "Summarize these notes for the team: {{notes}}. " + "w" * 400
TOKEN_BODY = "Summarize these notes for the team: {notes}. " + "w" * 400
STEPS = [f"Step {index}: check the worker log and note the cause" for index in range(7)]


async def _stage_library_append(host, console, user_text) -> None:
    from Tests.UI.test_console_command_composer import _library_prompt_application

    host.app_instance.pending_handoffs.stage(
        _prompt_insert_channel(), _library_prompt_application(console, user_text)
    )
    await console._consume_pending_console_prompt_insert()


@pytest.mark.parametrize(
    "flow", ["append", "append-onto-a-draft", "slash", "append-collapse-off"]
)
async def test_the_receipt_says_where_the_placeholders_are_over_the_cap(flow, tmp_path):
    """Fix round 1 (review M2, ruling): a collapsed insert holds its
    placeholders, so the receipt says they are inside the pasted text, with
    the chip's own expand key. With collapsing off the insert is text and the
    receipt says the composer shows them. RED on e26ca5e2d1 for both appends
    and slash: "shown in the composer" for a token."""
    from Tests.UI.test_console_command_composer import _real_prompt_scope_service
    from Tests.UI.test_console_send_acknowledgement import (
        build, eager_tasks, press, ready_console, until,
    )

    host, gateway, _timeline = build()
    if flow == "slash":
        db, service = _real_prompt_scope_service(tmp_path)
        db.add_prompt(name="Team notes", author="", details="", system_prompt="",
                      user_prompt=TOKEN_SOURCE, keywords=[])
        host.app_instance.prompt_scope_service = service
    async with host.run_test(size=(160, 45)) as pilot:
        with eager_tasks():
            console, composer = await ready_console(host, pilot, gateway)
            attempts = _record_send_attempts(console)
            gateway.validation_release.set()
            start = "Question:" if flow == "append-onto-a-draft" else ""
            composer.load_draft(start)
            await until(lambda: composer.draft_text() == start)
            if flow == "append-collapse-off":
                composer.collapse_large_pastes = False  # PF7: the setter
            calls = _recording_notify(host.app_instance)
            draft = f"{start}\n{TOKEN_BODY}" if start else TOKEN_BODY
            if flow == "slash":
                composer.load_draft("/prompt Team notes")
                await until(lambda: composer.draft_text() == "/prompt Team notes")
                press(host, "enter", "\r")
            else:
                await _stage_library_append(host, console, TOKEN_BODY)
            await until(lambda: composer.draft_text() == draft)
            shown = composer._display_draft_text()
            await _assert_nothing_sent(
                host, pilot, gateway, composer, draft, attempts, enters=int(flow == "slash")
            )
            receipts = [call for call in calls if call[0].startswith("Prompt inserted")]
            if flow == "append-collapse-off":
                assert TOKEN_BODY[:20] in shown and "characters" not in shown, shown
                assert receipts == [(ONE_LEFT, {"markup": False})], calls
            else:
                assert "characters" in shown and TOKEN_BODY[:20] not in shown, shown
                assert receipts == [(ONE_INSIDE, {"markup": False})], calls
            assert all("{" not in message for message, _kw in calls), calls


async def test_the_receipt_counts_placeholders_past_the_variable_limits():
    """Fix round 1 (review M1, ruling): text inserted with "Use original
    placeholders" can hold a placeholder past the 64-character name limit;
    the receipt counts it with the rest. RED on e26ca5e2d1: no receipt at
    all (the render plan registers nothing after its first limit issue)."""
    from Tests.UI.test_console_send_acknowledgement import (
        build, eager_tasks, ready_console, until,
    )

    payload = "{" + "n" * 65 + "} {a} {b}"
    host, gateway, _timeline = build()
    async with host.run_test(size=(160, 45)) as pilot:
        with eager_tasks():
            console, composer = await ready_console(host, pilot, gateway)
            attempts = _record_send_attempts(console)
            gateway.validation_release.set()
            composer.load_draft("")
            await until(lambda: composer.draft_text() == "")
            calls = _recording_notify(host.app_instance)
            await _stage_library_append(host, console, payload)
            await until(lambda: composer.draft_text() == payload)
            await _assert_nothing_sent(host, pilot, gateway, composer, payload, attempts)
            receipts = [call for call in calls if call[0].startswith("Prompt inserted")]
            assert receipts == [(THREE_LEFT, {"markup": False})], calls


@pytest.mark.parametrize(
    ("payload", "as_text"),
    [("\n".join(STEPS[:6]) + "\n", True), ("\n".join(STEPS), False)],
    ids=["six-lines-and-a-final-break", "seven-lines"],
)
async def test_a_final_line_break_does_not_make_six_lines_a_chip(payload, as_text):
    """Fix round 1 (review M3, ruling): one final line break ends the sixth
    line, so that insert stays text; seven lines with no final break stay a
    chip. RED on e26ca5e2d1 for six-lines-and-a-final-break; seven-lines is
    a guard."""
    from Tests.UI.test_console_send_acknowledgement import (
        build, eager_tasks, ready_console, until,
    )

    host, gateway, _timeline = build()
    async with host.run_test(size=(160, 45)) as pilot:
        with eager_tasks():
            console, composer = await ready_console(host, pilot, gateway)
            attempts = _record_send_attempts(console)
            gateway.validation_release.set()
            composer.load_draft("")
            await until(lambda: composer.draft_text() == "")
            await _stage_library_append(host, console, payload)
            await until(lambda: composer.draft_text() == payload)
            shown = composer._display_draft_text()
            assert composer.has_paste_segments(), "paste provenance kept (PF9)"
            if as_text:
                assert STEPS[0] in shown and STEPS[5] in shown, shown
                assert "Pasted text" not in shown, shown
            else:
                assert "characters" in shown and STEPS[0] not in shown, shown
            await _assert_nothing_sent(host, pilot, gateway, composer, payload, attempts)


async def test_a_refused_insert_gets_no_receipt():
    """Fix round 1 (review M6, ruling): a Library append that a trusted
    raw-CLI draft refuses (over its 16 KiB limit) keeps the draft and warns,
    and Console says nothing about an insert. RED on e26ca5e2d1:
    "Prompt inserted · …" follows "Cannot insert: …"."""
    from Tests.UI.test_console_send_acknowledgement import (
        build, eager_tasks, press, ready_console, until,
    )

    payload = "Fill in {notes}: " + "x" * (16 * 1024)
    host, gateway, _timeline = build()
    async with host.run_test(size=(160, 45)) as pilot:
        with eager_tasks():
            console, composer = await ready_console(host, pilot, gateway)
            attempts = _record_send_attempts(console)
            gateway.validation_release.set()
            composer.load_draft("")
            await until(lambda: composer.draft_text() == "")
            for key, char in (("exclamation_mark", "!"), ("space", " "), ("l", "l"), ("s", "s")):
                press(host, key, char)
            await until(lambda: composer.draft_text() == "! ls")
            assert composer._raw_cli_prefix_typed, "typed, so a trusted raw-CLI draft"
            calls = _recording_notify(host.app_instance)
            host_calls = _recording_notify(host)  # the composer warns through its own app
            await _stage_library_append(host, console, payload)
            await _assert_nothing_sent(host, pilot, gateway, composer, "! ls", attempts)
            every = calls + host_calls
            assert any(
                message.startswith("Cannot insert: raw CLI command exceeds the 16 KiB")
                for message, _kw in host_calls
            ), every
            assert not any(message.startswith("Prompt inserted") for message, _kw in every), every
