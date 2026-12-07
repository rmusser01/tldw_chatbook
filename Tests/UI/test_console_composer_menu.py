"""Composer overflow menu: entries, image command, impersonate insertion.

tasks 1680-1683.
"""

import asyncio
from types import SimpleNamespace

import pytest

from tldw_chatbook.Chat.console_ephemeral import ACTION_SAVE_CHAT

# The menu mounts the real composer/config chain; per-test env redirect
# trips the config-participant admission (sibling strip suites' opt-in).
pytestmark = pytest.mark.bootstrap_profile


from textual import on
from tldw_chatbook.Widgets.Console.console_composer_menu_modal import (
    ACTION_GENERATE_CAPTION,
    ACTION_GENERATE_IMAGE,
    ACTION_ATTACH_CONTEXT,
    ACTION_LIBRARY_ACCESS,
    ACTION_IMPERSONATE,
    ACTION_SAVE_CHATBOOK,
    build_composer_menu_entries,
)
from tldw_chatbook.Widgets.Console.console_generate_image_modal import (
    DEFAULT_CHOICE,
    build_generate_image_command,
)

# Harness apps load the consolidated widget CSS the real app loads
# (TASK-15450); without it the widgets under test mount unstyled.
from Tests.UI.consolidated_css import ConsolidatedCSSApp


@pytest.mark.unit
def test_menu_lists_the_requested_actions_in_order():
    """task-1680: the menu carries exactly the requested entries.

    Attach and Save Chatbook lead because they moved here from the
    composer's action row and are the two a user previously reached with
    one click; the generative actions keep their original relative order
    below them.
    """
    ids = [e.action_id for e in build_composer_menu_entries()]
    assert ids == [
        "prompts",
        ACTION_ATTACH_CONTEXT,
        ACTION_LIBRARY_ACCESS,
        ACTION_SAVE_CHATBOOK,
        ACTION_GENERATE_IMAGE,
        ACTION_GENERATE_CAPTION,
        ACTION_IMPERSONATE,
        "buddy",
    ]


@pytest.mark.unit
def test_narrate_stays_out_of_the_menu_until_implemented():
    """task-2154.14 (DS-03): no visible-but-dead "Narrate Entire Conversation".

    The entry's only behavior was a "not implemented yet" toast; shipping
    dead UI erodes trust in every other row. Every menu state (normal,
    temporary, image staged, undo available) must be narrate-free, and no
    row may advertise an unimplemented feature as its description.
    """
    states = (
        build_composer_menu_entries(),
        build_composer_menu_entries(ephemeral=True),
        build_composer_menu_entries(
            attachment_kind="image",
            can_save_chatbook=True,
            improvement_undo_available=True,
        ),
    )
    for entries in states:
        ids = [entry.action_id for entry in entries]
        assert "narrate-conversation" not in ids
        assert all("narrate" not in entry.label.lower() for entry in entries)
        assert all(
            "not implemented" not in entry.description.lower() for entry in entries
        )


@pytest.mark.unit
def test_prompts_entry_is_stable_visible_and_descriptive():
    """Library discovery remains explicit when no draft can be improved."""
    entries = build_composer_menu_entries()

    prompts = entries[0]
    assert prompts.action_id == "prompts"
    assert prompts.label == "Prompts · 0 mix-ins…"
    assert prompts.enabled is True
    assert (
        prompts.description
        == "Browse saved Prompts and Recipes; manage enabled mix-ins for this chat"
    )


@pytest.mark.unit
def test_nonblank_draft_adds_a_direct_improve_destination_before_library():
    """Draft improvement and Library browsing remain separate destinations."""
    empty = build_composer_menu_entries(draft_available=False)
    drafted = build_composer_menu_entries(draft_available=True)

    assert "improve-current-draft" not in {entry.action_id for entry in empty}
    assert [entry.action_id for entry in drafted[:3]] == [
        "improve-current-draft",
        "save-prompt-draft",
        "prompts",
    ]
    assert drafted[0].label == "Improve current draft…"
    assert drafted[0].enabled is True
    assert drafted[1].label == "Save draft to shelf…"
    assert drafted[2].label == "Prompts · 0 mix-ins…"


@pytest.mark.unit
def test_prompts_preserves_normal_and_temporary_menu_prefixes():
    """Temporary Save may prepend, but never displaces the normal order."""
    normal = build_composer_menu_entries(can_save_chatbook=False)
    temporary = build_composer_menu_entries(
        ephemeral=True,
        can_save_chatbook=False,
    )

    assert [entry.action_id for entry in normal[:4]] == [
        "prompts",
        ACTION_ATTACH_CONTEXT,
        ACTION_LIBRARY_ACCESS,
        ACTION_SAVE_CHATBOOK,
    ]
    assert [entry.action_id for entry in temporary[:5]] == [
        ACTION_SAVE_CHAT,
        "prompts",
        ACTION_ATTACH_CONTEXT,
        ACTION_LIBRARY_ACCESS,
        ACTION_SAVE_CHATBOOK,
    ]
    assert [entry.action_id for entry in normal[1:]] == [
        entry.action_id for entry in temporary[2:]
    ]
    # Existing temporary-chat policy still changes Save Chatbook's visible
    # disabled reason; the new rows (Library access included) must not
    # flatten that distinction.
    assert normal[3].description != temporary[4].description


@pytest.mark.unit
def test_prompt_improvement_undo_is_conditional_and_stays_in_hamburger_menu():
    from tldw_chatbook.Widgets.Console import console_composer_menu_modal

    action_undo = getattr(
        console_composer_menu_modal,
        "ACTION_UNDO_PROMPT_IMPROVEMENT",
        "missing-undo-prompt-improvement-action",
    )
    idle = build_composer_menu_entries(improvement_undo_available=False)
    actionable = build_composer_menu_entries(improvement_undo_available=True)

    assert action_undo not in {entry.action_id for entry in idle}
    assert [entry.action_id for entry in actionable[:5]] == [
        "prompts",
        ACTION_ATTACH_CONTEXT,
        ACTION_LIBRARY_ACCESS,
        ACTION_SAVE_CHATBOOK,
        action_undo,
    ]
    undo = actionable[4]
    assert undo.label == "Undo Prompt change"
    assert undo.description == (
        "Restore the draft captured before the latest Prompt change."
    )
    assert undo.enabled is True

    temporary = build_composer_menu_entries(
        ephemeral=True,
        improvement_undo_available=True,
    )
    assert [entry.action_id for entry in temporary[:6]] == [
        ACTION_SAVE_CHAT,
        "prompts",
        ACTION_ATTACH_CONTEXT,
        ACTION_LIBRARY_ACCESS,
        ACTION_SAVE_CHATBOOK,
        action_undo,
    ]


@pytest.mark.unit
def test_attach_and_save_chatbook_left_the_action_row_for_the_menu():
    """The two buttons are gone from the width-bounded row, not duplicated.

    Leaving a button behind AND adding a menu row would give one action two
    surfaces that can disagree -- exactly the split this branch already had
    to fix for save-chatbook (blocked in one surface, open in two others).
    """
    import inspect

    from tldw_chatbook.Widgets.Console import console_composer_bar

    source = inspect.getsource(console_composer_bar.ConsoleComposerBar.compose)
    assert 'id="console-attach-context"' not in source
    assert 'id="console-save-chatbook"' not in source
    # The controls that stay: Send and Mic always, plus the two conditional
    # ones whose whole point is that they appear only when actionable.
    assert 'id="console-send-message"' in source
    assert 'id="console-dictation"' in source
    assert 'id="console-stop-generation"' in source
    assert 'id="console-clear-attachment"' in source


@pytest.mark.unit
def test_save_chatbook_row_states_why_it_is_unavailable():
    """Disabled-with-a-reason, carried over from the button it replaced."""

    def row(**kwargs):
        return {e.action_id: e for e in build_composer_menu_entries(**kwargs)}[
            ACTION_SAVE_CHATBOOK
        ]

    ready = row(can_save_chatbook=True)
    assert ready.enabled is True

    no_artifact = row(can_save_chatbook=False)
    assert no_artifact.enabled is False
    assert no_artifact.description == "No Chatbook artifact is available to save yet"

    # The temporary-chat block wins over artifact availability: the write
    # itself is the problem, so readiness is moot.
    temporary = row(can_save_chatbook=True, ephemeral=True)
    assert temporary.enabled is False
    assert (
        temporary.description
        == "Saving a Chatbook exports a file to disk — not available in a temporary chat."
    )


@pytest.mark.unit
def test_caption_entry_requires_an_IMAGE_attachment():
    """task-1682: captioning needs an image, and names the blocking case.

    The entry is disabled rather than hidden in both blocked cases, so an
    unavailable action still explains itself.
    """

    def caption(kind):
        return {
            e.action_id: e for e in build_composer_menu_entries(attachment_kind=kind)
        }[ACTION_GENERATE_CAPTION]

    nothing = caption("none")
    assert nothing.enabled is False
    assert nothing.description == "Attach an image first"

    # A PDF is staged: the entry stays visible and says why it can't act.
    other = caption("other")
    assert other.enabled is False
    assert other.description == "Attached file is not an image"

    image = caption("image")
    assert image.enabled is True
    assert "Caption" in image.description


@pytest.mark.unit
def test_attachment_kind_reads_the_staged_records():
    """The screen classifies real staged attachments, not the chip label."""
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    class _A:
        def __init__(self, mime, file_type=""):
            self.mime_type = mime
            self.file_type = file_type

    class _Store:
        def __init__(self, pendings):
            self.active_session_id = "s1"
            self._pendings = pendings

        def pending_attachments(self, session_id):
            return self._pendings

    screen = ChatScreen.__new__(ChatScreen)

    screen._ensure_console_chat_store = lambda: _Store([])
    assert screen._console_pending_attachment_kind() == "none"

    screen._ensure_console_chat_store = lambda: _Store([_A("application/pdf")])
    assert screen._console_pending_attachment_kind() == "other"

    screen._ensure_console_chat_store = lambda: _Store([_A("image/png")])
    assert screen._console_pending_attachment_kind() == "image"

    # Mixed staging counts as captionable.
    screen._ensure_console_chat_store = lambda: _Store(
        [_A("application/pdf"), _A("", file_type="image")]
    )
    assert screen._console_pending_attachment_kind() == "image"


@pytest.mark.unit
def test_generate_image_command_matches_the_documented_grammar():
    """task-1681: ``:backend`` and ``@style`` lead, then the prompt."""
    assert build_generate_image_command(prompt="a fox") == "/generate-image a fox"
    assert (
        build_generate_image_command(prompt="a fox", backend="swarmui", style="anime")
        == "/generate-image :swarmui @anime a fox"
    )
    # Defaults are omitted rather than emitted as literal tokens.
    assert (
        build_generate_image_command(
            prompt="a fox", backend=DEFAULT_CHOICE, style=DEFAULT_CHOICE
        )
        == "/generate-image a fox"
    )
    assert build_generate_image_command(prompt="  spaced  ") == "/generate-image spaced"


@pytest.mark.unit
def test_impersonate_appends_then_replaces_its_own_text():
    """task-1683: never clobber the user's text; replace only our own.

    Drives the real screen methods against fakes: the first suggestion is
    appended on a new line after existing text, and a second suggestion
    replaces the first rather than stacking.
    """
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    class _Composer:
        def __init__(self, text: str) -> None:
            self.text = text

        def draft_text(self) -> str:
            return self.text

        def load_draft(self, text: str) -> None:
            self.text = text

    class _Store:
        def __init__(self) -> None:
            self.active_session_id = "s1"
            self.drafts = {"s1": ""}

        def set_session_draft(self, session_id, text):
            self.drafts[session_id] = text

        def session_draft(self, session_id):
            return self.drafts[session_id]

    screen = ChatScreen.__new__(ChatScreen)
    composer = _Composer("my own words")
    store = _Store()
    screen._console_composer_or_none = lambda: composer
    screen._ensure_console_chat_store = lambda: store

    screen._replace_console_impersonate_text("s1", "FIRST draft")
    assert composer.text == "my own words\nFIRST draft"

    screen._replace_console_impersonate_text("s1", "SECOND draft")
    assert composer.text == "my own words\nSECOND draft", "must replace, not stack"
    assert "FIRST draft" not in composer.text


@pytest.mark.unit
def test_impersonate_appends_when_the_user_edited_our_text():
    """If the user changed our suggestion, appending beats rewriting it."""
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    class _Composer:
        def __init__(self, text: str) -> None:
            self.text = text

        def draft_text(self) -> str:
            return self.text

        def load_draft(self, text: str) -> None:
            self.text = text

    class _Store:
        def __init__(self) -> None:
            self.active_session_id = "s1"
            self.drafts = {"s1": ""}

        def set_session_draft(self, session_id, text):
            self.drafts[session_id] = text

        def session_draft(self, session_id):
            return self.drafts[session_id]

    screen = ChatScreen.__new__(ChatScreen)
    composer = _Composer("")
    store = _Store()
    screen._console_composer_or_none = lambda: composer
    screen._ensure_console_chat_store = lambda: store

    screen._replace_console_impersonate_text("s1", "generated")
    composer.load_draft("generated, then I edited it")

    screen._replace_console_impersonate_text("s1", "fresh")
    assert composer.text == "generated, then I edited it\nfresh"


@pytest.mark.unit
def test_draft_addition_never_doubles_a_newline():
    """Qodo PR #1160: a draft already ending in a newline gained a second.

    That put inserted text after a blank line instead of on the next one.
    """
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    assert ChatScreen._draft_addition("", "x") == "x"
    assert ChatScreen._draft_addition("   ", "x") == "x"
    assert ChatScreen._draft_addition("hello", "x") == "\nx"
    assert ChatScreen._draft_addition("hello\n", "x") == "x"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_menu_opens_from_the_composer_button_and_returns_an_action():
    """Integration: drive the real modal through its UI boundary.

    Qodo PR #1160 asked for coverage past the unit level: this mounts the
    menu in a running app, presses the Generate Image row, and asserts the
    screen receives that action id.
    """
    from textual.widgets import Button

    from tldw_chatbook.Widgets.Console.console_composer_menu_modal import (
        ConsoleComposerMenuModal,
    )

    class _Host(ConsolidatedCSSApp):
        pass

    received: list[str | None] = []
    app = _Host()
    async with app.run_test() as pilot:
        await app.push_screen(
            ConsoleComposerMenuModal(attachment_kind="none"), callback=received.append
        )
        await pilot.pause()

        caption = app.screen.query_one(
            f"#console-composer-menu-{ACTION_GENERATE_CAPTION}", Button
        )
        assert caption.disabled is True, "caption must be gated without an attachment"

        await pilot.click(f"#console-composer-menu-{ACTION_GENERATE_IMAGE}")
        await pilot.pause()
        await pilot.pause()

    assert received == [ACTION_GENERATE_IMAGE]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_generate_image_modal_returns_the_composed_command():
    """Integration: type a prompt, accept, and get the command back."""
    from textual.widgets import Input

    from tldw_chatbook.Widgets.Console.console_generate_image_modal import (
        ConsoleGenerateImageModal,
    )

    class _Host(ConsolidatedCSSApp):
        pass

    received: list[str | None] = []
    app = _Host()
    async with app.run_test() as pilot:
        await app.push_screen(
            ConsoleGenerateImageModal(backends=("swarmui",), styles={"anime": "Anime"}),
            callback=received.append,
        )
        await pilot.pause()
        app.screen.query_one("#console-generate-image-prompt", Input).value = "a fox"
        await pilot.pause()
        await pilot.click("#console-generate-image-accept")
        await pilot.pause()
        await pilot.pause()

    assert received == ["/generate-image a fox"]


@pytest.mark.asyncio
async def test_generate_image_modal_scrolls_80x24_button_order_and_selects():
    """TASK-45500.5 (F-07 + F-33): VerticalScroll body, [Cancel, Paste command],
    allow_blank=False on selects, and no button clipping at 80x24."""
    from textual.containers import VerticalScroll
    from textual.widgets import Button, Select

    from tldw_chatbook.Widgets.Console.console_generate_image_modal import (
        ConsoleGenerateImageModal,
    )

    class _Host(ConsolidatedCSSApp):
        pass

    app = _Host()
    async with app.run_test(size=(80, 24)) as pilot:
        modal = ConsoleGenerateImageModal(
            backends=("swarmui",), styles={"anime": "Anime"}
        )
        await app.push_screen(modal)
        await pilot.pause()

        assert isinstance(
            modal.query_one("#console-generate-image-body"), VerticalScroll
        )
        assert modal.query_one("#console-generate-image-backend", Select)._allow_blank is False
        assert modal.query_one("#console-generate-image-style", Select)._allow_blank is False

        actions = list(modal.query("#console-generate-image-actions Button").results(Button))
        assert [b.id for b in actions] == [
            "console-generate-image-cancel",
            "console-generate-image-accept",
        ]
        root = modal.query_one("#console-generate-image-modal")
        for button in actions:
            assert root.content_region.contains_region(button.region)
            assert app.screen.region.contains_region(button.region)


@pytest.mark.asyncio
async def test_generate_image_modal_dirty_cancel_confirms_before_discarding():
    from textual.widgets import Input

    from tldw_chatbook.Widgets.Console.console_generate_image_modal import (
        ConsoleGenerateImageModal,
    )
    from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

    class _Host(ConsolidatedCSSApp):
        pass

    received: list[str | None] = []
    app = _Host()
    async with app.run_test(size=(90, 30)) as pilot:
        modal = ConsoleGenerateImageModal(
            backends=("swarmui",), styles={"anime": "Anime"}
        )
        await app.push_screen(modal, callback=received.append)
        await pilot.pause()

        modal.query_one("#console-generate-image-prompt", Input).value = "a red fox"
        await pilot.press("escape")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmationDialog)

        await pilot.click("#cancel-button")
        await pilot.pause()
        assert app.screen is modal
        assert received == []

        await pilot.click("#console-generate-image-cancel")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmationDialog)

        await pilot.click("#confirm-button")
        await pilot.pause()
        await pilot.pause()

    assert received == [None]


def _fake_controller_with(messages):
    """Build a controller stub whose transcript is ``messages``.

    The stub bypasses ``__init__`` deliberately (it supplies only a store),
    so every controller collaborator the subject reaches has to be wired
    here by hand. task-14803 (commit 5be9e6a04) made ``impersonate_user_reply``
    resolve its provider selection through
    ``resolve_turn_execution_context`` -> ``_turn_context_provider``, which
    this stub then lacked entirely; the screen wires that seam in production,
    so wire the same production seam here rather than reaching past it.
    """
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
    from tldw_chatbook.Chat.console_chat_models import (
        ConsoleChatMessage,
        ConsoleMessageRole,
        ConsoleProviderSelection,
    )
    from tldw_chatbook.Chat.console_turn_context import ConsoleTurnConfigurationSnapshot

    class _Store:
        def sessions(self):
            return ()

        def messages_for_session(self, session_id):
            # The REAL transcript row type, not a three-attribute stand-in:
            # the hand-rolled one drifted twice (`metadata`, read by
            # `_context_content_for` since commit c2038dfe3, was the second),
            # and a stand-in for a dataclass whose fields all have defaults
            # buys nothing but drift.
            return [
                ConsoleChatMessage(
                    role=(
                        ConsoleMessageRole.USER
                        if r == "user"
                        else ConsoleMessageRole.ASSISTANT
                    ),
                    content=c,
                    status=s,
                )
                for r, c, s in messages
            ]

    controller = ConsoleChatController.__new__(ConsoleChatController)
    controller.store = _Store()
    controller._maintenance_calls = {}
    controller._maintenance_paused = False
    controller._turn_context_provider = lambda session_id: (
        ConsoleTurnConfigurationSnapshot.capture(
            session_id=session_id,
            provider_selection=ConsoleProviderSelection(provider="test-provider"),
        )
    )
    return controller


@pytest.mark.unit
@pytest.mark.asyncio
async def test_impersonate_payload_obeys_the_provider_contract():
    """cubic PR #1160: the request must be user-first and user-final.

    A seeded character greeting is an assistant-first row, which strict
    providers reject (task-427); a completed turn leaves the transcript
    ending on an assistant row, which user-final providers reject.
    """
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole

    captured: dict[str, list] = {}

    controller = _fake_controller_with(
        [
            ("assistant", "Greetings, traveller.", "ok"),  # seeded greeting
            ("user", "hello", "ok"),
            ("assistant", "broken reply", "failed"),  # failed row
            ("assistant", "a real reply", "ok"),  # ends assistant
        ]
    )

    class _Resolution:
        ready = True

    async def _resolve(_selection):
        return _Resolution()

    async def _capture(_session_id, _configuration):
        return _Resolution(), object()

    async def _collect(_resolution, messages, **_kwargs):
        captured["messages"] = messages
        return "drafted reply"

    controller.provider_gateway = type(
        "_G", (), {"resolve_for_send": staticmethod(_resolve)}
    )()
    controller._capture_and_resolve_turn_execution_context = _capture
    controller._collect_summary_completion = _collect
    # `_seeded_greeting_text` used to be a @staticmethod(session_messages),
    # which is why it was re-bound onto the instance here; commit c2038dfe3
    # (roleplay identity) made it an ordinary method taking (session_id,
    # session_messages), so the re-bind dropped `self` and the real method on
    # the class is now the right -- and only correct -- way to reach it.

    result = await controller.impersonate_user_reply("s1")
    assert result.text == "drafted reply"

    messages = captured["messages"]
    roles = [m["role"] for m in messages]
    assert roles[0] == ConsoleMessageRole.SYSTEM.value
    # First conversation row is the USER turn -- the greeting was dropped.
    assert roles[1] == ConsoleMessageRole.USER.value
    assert "Greetings, traveller." not in messages[1]["content"]
    # The greeting still reaches the model, folded into the system row.
    assert "Greetings, traveller." in messages[0]["content"]
    # The failed row never ships.
    blob = " ".join(str(m["content"]) for m in messages)
    assert "broken reply" not in blob
    # And the array ends on a USER turn.
    assert roles[-1] == ConsoleMessageRole.USER.value


@pytest.mark.unit
def test_transcript_trimming_keeps_newest_and_stays_user_first():
    """Long threads drop OLD turns, never leading with an assistant row."""
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController

    controller = ConsoleChatController.__new__(ConsoleChatController)
    rows = []
    for i in range(200):
        rows.append({"role": "user", "content": "u" * 400})
        rows.append({"role": "assistant", "content": "a" * 400})

    kept = ConsoleChatController._trim_transcript_to_budget(controller, rows)

    assert len(kept) < len(rows), "a huge thread must be trimmed"
    assert kept[0]["role"] == "user", "must never lead with an assistant row"
    assert kept[-1] == rows[-1], "the newest turn is always kept"


@pytest.mark.unit
def test_temporary_tab_has_no_chord_but_keeps_the_palette_entry():
    """Alt+T was removed after live verification proved it doesn't work.

    Textual 8.2.7 reports ``Key("alt+t", "t").is_printable == True``, so a
    focused composer ``Input`` -- where a chat user's focus almost always
    is -- consumed the chord and inserted a literal "t" into the draft
    instead of dispatching the action. The palette entry and the tab-strip
    button are the only entry points now; this asserts the chord stays gone
    and that both remaining paths (palette entry, underlying action) are
    still wired, so nobody re-adds a chord that doesn't work.
    """
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
    from tldw_chatbook.UI.console_command_provider import ConsoleCommandProvider

    keys = [b.key for b in ChatScreen.BINDINGS]
    assert "alt+t" not in keys, (
        "alt+t never reaches a focused composer -- do not re-add it"
    )
    assert callable(ChatScreen.action_new_temporary_console_tab)

    commands = ConsoleCommandProvider._commands(None, ChatScreen)
    entry = next(c for c in commands if c[0] == "Console: New temporary chat")
    assert entry[1] is ChatScreen.action_new_temporary_console_tab
    assert "Alt+T" not in entry[2], (
        "help text must not advertise a chord that doesn't work"
    )


@pytest.mark.unit
def test_controller_new_session_can_be_born_temporary():
    """`ephemeral` reaches the store, not just the controller signature."""
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore

    store = ConsoleChatStore()
    assert store.create_session(title="A").ephemeral is False
    assert store.create_session(title="B", ephemeral=True).ephemeral is True


@pytest.mark.unit
def test_temporary_chip_is_hidden_outside_a_temporary_chat():
    """The chip says one thing; when it does not apply it vanishes."""
    from tldw_chatbook.Chat.console_ephemeral import TEMPORARY_LABEL
    from tldw_chatbook.Widgets.Console.console_status_chips import (
        ConsoleStatusChips,
    )

    label, tooltip, hidden = ConsoleStatusChips._temporary_chip_render(True)
    assert label == TEMPORARY_LABEL
    assert hidden is False
    assert "not saved" in tooltip.lower()

    _label, _tooltip, hidden_normal = ConsoleStatusChips._temporary_chip_render(False)
    assert hidden_normal is True


@pytest.mark.unit
def test_console_active_session_is_ephemeral_reads_the_active_flag():
    """The shared accessor Task 8/9 build on: store-only, no widget needed.

    ``ConsoleChatStore`` has no public single-session getter, so this reads
    ``sessions()`` + ``active_session_id`` -- the same public surface any
    other caller has.
    """
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.UI.Console_Modules.session import ConsoleSessionController
    from Tests.UI.console_controller_stubs import (
        NO_APP,
        stub_fleet_controller,
        stub_library_activity_controller,
        stub_session_controller,
    )
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    screen = ChatScreen.__new__(ChatScreen)
    # The `_console_chat_store` setter below reaches
    # `ConsoleRuntime.attach_view` -> `ChatScreen.console_view_hooks`, which
    # reads `self._fleet._console_wake_user_priority` (TASK-21381) and
    # `self._library_activity.build_provider` (TASK-23144) unguarded.
    stub_fleet_controller(screen, context="composer menu bare screen")
    stub_library_activity_controller(
        screen,
        context="composer menu bare screen",
        # This shell has no app at all; it reads the store through the
        # session controller only.
        app_instance=NO_APP,
    )
    stub_session_controller(
        screen, context="composer menu bare screen", app_instance=NO_APP
    )
    # This store-only shell has no mounted decision/projection controls.
    screen.console_view_hooks = lambda: {}
    screen._console_chat_store = None
    session = ConsoleSessionController.__new__(ConsoleSessionController)
    session._current_chat_store_accessor = lambda: screen._console_chat_store
    screen._session = session
    assert screen._console_active_session_is_ephemeral() is False

    store = ConsoleChatStore()
    screen._console_chat_store = store
    normal = store.create_session(title="Normal")
    temp = store.create_session(title="Temp", ephemeral=True)

    store.switch_session(normal.id)
    assert screen._console_active_session_is_ephemeral() is False

    store.switch_session(temp.id)
    assert screen._console_active_session_is_ephemeral() is True


def _state(**overrides):
    from tldw_chatbook.Chat.console_display_state import ConsoleControlState

    base = dict(
        provider_label="Provider: Anthropic",
        model_label="Model: claude-3-haiku",
        assistant_label="Assistant: General",
        rag_label="RAG: off",
        sources_label="Sources: 0 staged",
        tools_label="Tools: 0 ready",
        approvals_label="Approvals: 0 pending",
        sources_active=False,
        tools_active=False,
        approvals_active=False,
    )
    base.update(overrides)
    return ConsoleControlState(**base)



def _temporary_segment_visible(console) -> bool:
    """TASK-35160: the Temporary marker is a SEGMENT on the one-line strip."""
    from tldw_chatbook.Widgets.Console.console_status_chips import ConsoleStatusText

    line = console.query_one("#console-status-text", ConsoleStatusText)
    return any(
        name == "temporary" for name, _start, _end in line.segment_spans
    )


def _temporary_segment_text(console) -> str:
    from tldw_chatbook.Widgets.Console.console_status_chips import ConsoleStatusText

    line = console.query_one("#console-status-text", ConsoleStatusText)
    renderable = line.renderable
    text = (
        renderable.plain if hasattr(renderable, "plain") else str(line.render())
    )
    for name, start, end in line.segment_spans:
        if name == "temporary":
            return text[start:end]
    return ""



@pytest.mark.asyncio
async def test_activate_console_session_for_workspace_keeps_temporary_chip_honest():
    """task-7 review: three callers reach ``_activate_console_session_for_
    workspace`` and none of them refresh the temporary chip afterward --
    they only await ``_sync_native_console_chat_ui()``, which did not touch
    it then. Since TASK-37840 a full sync pass re-pushes the chip too, so
    this pins the CONSEQUENCE (chip visibility after the real switch/create
    branches run) whichever push paints it, in both directions, so a push
    that hardcoded either answer would fail this.
    """
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
        ConsoleHarness,
    )

    app = _build_test_app()
    host = ConsoleHarness(app)
    async with host.run_test(size=(160, 44)) as pilot:
        await pilot.pause(0.2)
        console = host.screen_stack[-1]
        store = console._ensure_console_chat_store()

        normal = store.create_session(title="Normal", workspace_id="workspace-b")
        temp = store.create_session(
            title="Temp", workspace_id="workspace-a", ephemeral=True
        )
        # `temp` is active now (`create_session` activates inline). Establish
        # a verified-correct baseline via the real sync path rather than
        # trusting the chip's compose-time default.
        assert store.active_session_id == temp.id
        console._sync_console_temporary_chip()
        assert _temporary_segment_visible(console) is True

        # "switch to an existing session in the workspace" branch.
        console._workspace._activate_console_session_for_workspace("workspace-b")
        await pilot.pause()
        assert store.active_session_id == normal.id
        assert _temporary_segment_visible(console) is False, (
            "switching to a saved session's workspace must clear a stale Temporary chip"
        )

        # Same branch, opposite direction.
        console._workspace._activate_console_session_for_workspace("workspace-a")
        await pilot.pause()
        assert store.active_session_id == temp.id
        assert _temporary_segment_visible(console) is True
        assert "Temporary" in _temporary_segment_text(console)

        # "create a new session for the workspace" branch: a brand-new
        # workspace with no existing session. `create_session` here never
        # passes `ephemeral=True`, so switching there from the ephemeral
        # session must also hide the chip.
        console._workspace._activate_console_session_for_workspace("workspace-c")
        await pilot.pause()
        assert store.active_session_id not in (normal.id, temp.id)
        assert _temporary_segment_visible(console) is False


@pytest.mark.asyncio
async def test_character_picker_new_chat_clears_a_stale_temporary_chip():
    """task-7 review: the character picker's "new chat" placement creates
    and activates a session that is never ephemeral (``create_session`` is
    called with no ``ephemeral=`` there), but the method only awaits
    ``_sync_native_console_chat_ui()`` afterward, which never touches the
    temporary chip.

    Only one direction is tested: this specific call site cannot create an
    ephemeral session (its ``create_session`` call has no ``ephemeral=``
    argument at all), so there is no "chip becomes visible" case reachable
    from here to assert against.
    """
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
        ConsoleHarness,
    )
    from tldw_chatbook.Widgets.Console.console_character_picker_modal import (
        ConsoleCharacterChoice,
    )

    app = _build_test_app()
    host = ConsoleHarness(app)
    async with host.run_test(size=(160, 44)) as pilot:
        await pilot.pause(0.2)
        console = host.screen_stack[-1]
        store = console._ensure_console_chat_store()

        temp = store.create_session(title="Temp", ephemeral=True)
        store.switch_session(temp.id)
        console._sync_console_temporary_chip()
        assert _temporary_segment_visible(console) is True

        # Bypass the real character-card DB lookup (irrelevant to this
        # regression) while exercising the real create/switch/notify body.
        console._character._fetch_character_card_for_avatar = lambda character_id: {
            "name": "Nova",
            "first_message": "",
        }
        await console._character._apply_console_character_choice_async(
            ConsoleCharacterChoice(character_id=1, name="Nova", placement="new")
        )
        await pilot.pause()

        assert store.active_session_id != temp.id
        assert _temporary_segment_visible(console) is False


@pytest.mark.asyncio
async def test_workspace_conversation_row_click_on_open_tab_keeps_temporary_chip_honest():
    """task-7 review: clicking an already-open tab's workspace-conversation
    row (the branch that skips ``_resume_console_workspace_conversation``
    because the session is already open) only awaited
    ``_sync_native_console_chat_ui()`` before this fix (a full pass also
    re-pushes the chip since TASK-37840; the consequence is what is pinned).
    Ephemeral (native, unpersisted) sessions appear in this same row list --
    ``_native_console_browser_rows`` has no ephemeral filter -- so both
    directions are genuinely reachable here: clicking an open ephemeral
    tab's row must show the chip, and clicking a saved/normal tab's row
    must hide it.
    """
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_console_native_chat_flow import (
        _click_console_workspace_conversation_for_session,
        _configure_native_ready_console,
        _workspace_conversation_row_by_id,
    )
    from Tests.UI.test_destination_shells import _wait_for_selector
    from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
        ConsoleHarness,
    )

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()

        normal = store.create_session(title="Normal chat")
        temp = store.create_session(title="Temp chat", ephemeral=True)
        await console._sync_native_console_chat_ui()
        # The rail rows are recomposed on a later screen tick than one pause.
        for _ in range(40):
            if _workspace_conversation_row_by_id(console, f"native:{temp.id}"):
                break
            await pilot.pause(0.05)

        # `temp` is active (created last). Establish a verified-correct
        # baseline via the real sync path.
        assert store.active_session_id == temp.id
        console._sync_console_temporary_chip()
        assert _temporary_segment_visible(console) is True

        await _click_console_workspace_conversation_for_session(
            console, pilot, store, normal.id
        )
        await pilot.pause(0.2)
        assert _temporary_segment_visible(console) is False, (
            "switching onto the already-open saved tab must clear a stale "
            "Temporary chip"
        )

        await _click_console_workspace_conversation_for_session(
            console, pilot, store, temp.id
        )
        await pilot.pause(0.2)
        assert _temporary_segment_visible(console) is True
        assert "Temporary" in _temporary_segment_text(console)


@pytest.mark.asyncio
async def test_temporary_chip_survives_screen_recreation_return():
    """F1 (final-review): the chip must be visible after the REAL mount/
    restore navigation path (Console -> another screen -> Console), not
    only after a manual ``_sync_console_temporary_chip()`` call.

    Every chip test above calls ``_sync_console_temporary_chip()`` by hand,
    so none of them exercises the mount path. ``ConsoleStatusChips.__init__``
    hardcodes ``self.ephemeral = False`` no matter what session is active,
    and neither ``ChatScreen.on_mount`` nor ``ChatScreen.restore_state``
    ever pushes the real flag in -- ``on_mount`` only schedules
    ``_sync_native_console_chat_ui``, which by design never touches this
    chip. This reproduces the app's real navigation code path (``app.py``
    calls ``restore_state()`` on a freshly constructed screen BEFORE
    ``switch_screen``/mount), via the same ``RestoredConsoleHarness`` used
    for the screen-recreation regression in
    ``test_console_native_chat_flow.py``.
    """
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_console_native_chat_flow import RestoredConsoleHarness
    from Tests.UI.test_destination_shells import _wait_for_selector
    from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
        ConsoleHarness,
    )

    app = _build_test_app()
    host = ConsoleHarness(app)
    saved_state: dict | None = None
    async with host.run_test(size=(160, 44)) as pilot:
        await pilot.pause(0.2)
        console = host.screen_stack[-1]
        store = console._ensure_console_chat_store()
        store.create_session(title="Temp", ephemeral=True)
        await console._sync_native_console_chat_ui()
        saved_state = console.save_state()

    assert saved_state is not None

    restored_host = RestoredConsoleHarness(app, saved_state)
    async with restored_host.run_test(size=(160, 44)) as pilot:
        console = restored_host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-status-chips")
        store = console._ensure_console_chat_store()
        assert store.active_session_id is not None
        assert console._console_active_session_is_ephemeral() is True

        assert _temporary_segment_visible(console) is True, (
            "the Temporary segment must be visible after the real mount/"
            "restore navigation path, not just after a manual "
            "_sync_console_temporary_chip() call"
        )
        assert "Temporary" in _temporary_segment_text(console)


@pytest.mark.unit
def test_temporary_chip_posts_save_requested_on_activation():
    """The chip is the save affordance: activating it posts ``SaveRequested``.

    Mirrors ``ConsoleApprovalsChip``'s own activation contract test -- Task 8
    wires the handler for this message.
    """
    from textual.app import App, ComposeResult

    from tldw_chatbook.Widgets.Console.console_status_chips import (
        ConsoleStatusChips,
        ConsoleStatusText,
        ConsoleTemporaryChip,
    )

    captured: list[object] = []

    class _Host(App):
        def compose(self) -> ComposeResult:
            yield ConsoleStatusChips(_state(), id="console-status-chips")

        @on(ConsoleTemporaryChip.SaveRequested)
        def _capture(self, event: ConsoleTemporaryChip.SaveRequested) -> None:
            captured.append(event)

    async def _drive():
        app = _Host()
        async with app.run_test(size=(160, 6)) as pilot:
            await pilot.pause()
            line = app.query_one("#console-status-text", ConsoleStatusText)
            line.action_open_segment("temporary")
            await pilot.pause()

    asyncio.run(_drive())

    assert any(isinstance(m, ConsoleTemporaryChip.SaveRequested) for m in captured)


@pytest.mark.unit
def test_save_this_chat_appears_only_in_a_temporary_chat():
    """The entry is meaningless in a normal chat, so it is absent, not disabled.

    This is the one case where hiding beats disabling: a disabled "Save this
    chat" on an already-saved conversation would read as a failure.
    """
    from tldw_chatbook.Chat.console_ephemeral import ACTION_SAVE_CHAT

    normal = [e.action_id for e in build_composer_menu_entries()]
    assert ACTION_SAVE_CHAT not in normal

    temporary = build_composer_menu_entries(ephemeral=True)
    ids = [e.action_id for e in temporary]
    assert ids[0] == ACTION_SAVE_CHAT, "the escape hatch goes first"
    entry = temporary[0]
    assert entry.enabled is True
    assert "not saved" in entry.description.lower()


@pytest.mark.unit
def test_save_chat_row_promises_capture_only_when_saving_turns_it_on():
    """TASK-37811 (owner decision 2026-10-29): say what saving will do.

    Saving a Temporary chat hands Capture back to the chat's own choice,
    else the global setting. The row read 'Save chat (enables capture)' in
    every case, so with a stored conversation Capture Off or the global
    Capture Off it promised traces that never came.
    """
    from tldw_chatbook.Chat.console_ephemeral import ACTION_SAVE_CHAT
    from tldw_chatbook.Chat.console_exchange_capture import saved_chat_capture

    # (stored conversation Capture, global capture) -> Capture once saved.
    assert saved_chat_capture(None, global_enabled=True) is True
    assert saved_chat_capture(False, global_enabled=True) is False
    assert saved_chat_capture(None, global_enabled=False) is False
    assert saved_chat_capture(True, global_enabled=False) is True

    def save_row(**kwargs):
        entry = build_composer_menu_entries(ephemeral=True, **kwargs)[0]
        assert entry.action_id == ACTION_SAVE_CHAT
        return entry.label, entry.description

    enables = (
        "Save chat (enables capture)",
        "Not saved locally; records no traces until saved",
    )
    stays_off = ("Save chat", "Not saved locally; saving keeps traces off")
    assert save_row(save_enables_capture=True) == enables
    assert save_row(save_enables_capture=False) == stays_off
    # A one-time Next send choice that agrees changes nothing ...
    assert save_row(save_enables_capture=True, next_send_capture=True) == enables
    assert (
        save_row(save_enables_capture=False, next_send_capture=False) == stays_off
    )
    # ... and one that differs is named, because promotion keeps it and it
    # outranks the chat's setting for that one send (review of TASK-37811).
    assert save_row(save_enables_capture=False, next_send_capture=True) == (
        "Save chat",
        "Not saved locally; once saved, only your next send is traced",
    )
    assert save_row(save_enables_capture=True, next_send_capture=False) == (
        "Save chat (enables capture)",
        "Not saved locally; once saved, traces start after your next send",
    )
    # A caller that does not know makes no claim either way.
    assert save_row() == ("Save chat", "Not saved locally")
    assert save_row(next_send_capture=True) == save_row()


@pytest.mark.unit
def test_menu_state_opens_without_a_capture_claim_when_policy_is_unreadable():
    """Review of TASK-37811: only KeyError was caught, so any other failure
    reading the capture policy stopped the Menu (and palette composer
    actions) opening in a Temporary chat. Unknown now makes no claim."""
    from tldw_chatbook.UI.Console_Modules.composer_run_controls import (
        composer_menu_state,
    )

    def unreadable(_session_id):
        raise RuntimeError("capture policy hydration failed")

    controller = SimpleNamespace(
        store=SimpleNamespace(active_session_id="s1"),
        capture_policy_snapshot=unreadable,
    )
    screen = SimpleNamespace(
        _console_composer_or_none=lambda: None,
        _console_active_session_is_ephemeral=lambda: True,
        _console_pending_attachment_kind=lambda: "none",
        _console_chatbook_action_available=lambda: False,
        _ensure_console_chat_controller=lambda: controller,
    )

    state = composer_menu_state(screen)

    assert (state["save_enables_capture"], state["next_send_capture"]) == (None, None)
    entry = build_composer_menu_entries(**state)[0]
    assert (entry.action_id, entry.label, entry.description) == (
        ACTION_SAVE_CHAT,
        "Save chat",
        "Not saved locally",
    )


def _bare_promote_screen(store):
    """Build a ``ChatScreen`` stand-in wired to a fake Console store.

    Shared by the ``_promote_console_temporary_session`` tests below: each
    one only differs in what the fake store does, and in which of the
    captured lists it inspects afterwards.

    ``_promote_console_temporary_session`` moved to ``ConsoleSessionController``
    (wave-2 console decomposition, task 3); the bare screen now also carries a
    bare, minimally-wired ``ConsoleSessionController`` (constructed via
    ``__new__``, bypassing its own ``__init__`` the same way the screen
    bypasses ``ChatScreen.__init__``) so the real method under test still
    runs against the same fakes as before.
    """
    from tldw_chatbook.UI.Console_Modules.session import ConsoleSessionController
    from Tests.UI.console_controller_stubs import (
        NO_APP,
        stub_fleet_controller,
        stub_library_activity_controller,
        stub_session_controller,
    )
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    screen = ChatScreen.__new__(ChatScreen)
    # The `_console_chat_store` setter below reaches
    # `ConsoleRuntime.attach_view` -> `ChatScreen.console_view_hooks`, which
    # reads `self._fleet._console_wake_user_priority` (TASK-21381) and
    # `self._library_activity.build_provider` (TASK-23144) unguarded.
    stub_fleet_controller(screen, context="composer menu bare screen")
    stub_library_activity_controller(
        screen,
        context="composer menu bare screen",
        # `app_instance` is assigned further down this fixture; the promote
        # scenarios touch no library-activity seam.
        app_instance=NO_APP,
    )
    stub_session_controller(
        screen, context="composer menu bare screen", app_instance=NO_APP
    )
    # Promotion is tested through the real session controller below; this
    # unmounted shell has no view callbacks to bind during store assignment.
    screen.console_view_hooks = lambda: {}
    screen._console_chat_store = store
    screen._ensure_console_chat_store = lambda: store

    chip_calls: list[bool] = []

    invalidated: list[bool] = []

    dispatched: list[object] = []
    screen.run_worker = lambda coroutine, **_kwargs: dispatched.append(coroutine)

    notifications: list[tuple[str, str]] = []

    class _App:
        def notify(self, message, severity="information"):
            notifications.append((message, severity))

    screen.app_instance = _App()

    session = ConsoleSessionController.__new__(ConsoleSessionController)
    session._screen = screen
    session.app_instance = screen.app_instance
    session._chat_store_accessor = lambda: store
    session._current_chat_store_accessor = lambda: store
    session._sync_temporary_chip_fn = lambda: chip_calls.append(
        session._console_active_session_is_ephemeral()
    )
    session._invalidate_persisted_rows_cache_fn = lambda: invalidated.append(True)
    # Never awaited in these tests (only the coroutine OBJECT is captured
    # and closed) -- mirrors the pre-move test, which relied on the real
    # `ChatScreen._sync_native_console_chat_ui` bound method for the exact
    # same reason: calling it only creates the coroutine, it never runs.
    session._sync_native_console_chat_ui_fn = lambda: (
        screen._sync_native_console_chat_ui()
    )
    screen._session = session

    return screen, chip_calls, invalidated, dispatched, notifications


class _PromoteSession:
    def __init__(self, id_: str, ephemeral: bool) -> None:
        self.id = id_
        self.ephemeral = ephemeral


@pytest.mark.unit
def test_promote_console_temporary_session_saves_and_refreshes_the_chip():
    """The effect that matters: promotion ran and the chip actually clears.

    Guards the task-8 hazard directly: a handler that shows a toast and
    never reaches ``promote_ephemeral_session`` looks identical from the
    outside. This asserts the store call happened and the session came back
    non-temporary, not merely that a notification fired.

    F5 (final review): ``_promote_console_temporary_session`` is now async
    and offloads the store call via ``asyncio.to_thread`` -- driven directly
    with ``asyncio.run`` here (bypassing ``run_worker`` dispatch entirely,
    which is covered separately below) so this test still exercises the
    real save logic synchronously to completion.
    """

    class _Store:
        def __init__(self) -> None:
            self.active_session_id = "s1"
            self._session = _PromoteSession("s1", ephemeral=True)
            self.promote_calls: list[str] = []

        def sessions(self):
            return [self._session]

        def promote_ephemeral_session(self, session_id):
            self.promote_calls.append(session_id)
            self._session.ephemeral = False
            return "conv-123"

    store = _Store()
    screen, chip_calls, invalidated, dispatched, notifications = _bare_promote_screen(
        store
    )

    asyncio.run(screen._session._promote_console_temporary_session())

    assert store.promote_calls == ["s1"], "the store's promotion must actually run"
    assert store._session.ephemeral is False, "the session must come back non-temporary"
    assert chip_calls == [False], "the chip refresh must see the now-saved session"
    assert invalidated == [True]
    assert len(dispatched) == 1, "_sync_native_console_chat_ui must run as a worker"
    if hasattr(dispatched[0], "close"):
        dispatched[0].close()
    else:
        assert callable(dispatched[0])
    assert notifications == [("Chat saved.", "information")]


@pytest.mark.unit
def test_promote_console_temporary_session_restores_temporary_state_on_failure():
    """A failing save must leave the chat temporary, not silently persisted."""

    class _Store:
        def __init__(self) -> None:
            self.active_session_id = "s1"
            self._session = _PromoteSession("s1", ephemeral=True)

        def sessions(self):
            return [self._session]

        def promote_ephemeral_session(self, session_id):
            # Mirrors promote_ephemeral_session's own contract: restore to
            # temporary before re-raising.
            self._session.ephemeral = True
            raise RuntimeError("db exploded")

    store = _Store()
    screen, chip_calls, invalidated, dispatched, notifications = _bare_promote_screen(
        store
    )

    asyncio.run(screen._session._promote_console_temporary_session())

    assert store._session.ephemeral is True, "must stay temporary after a failed save"
    assert chip_calls == [], "a failed save must not tell the chip to disappear"
    assert invalidated == []
    assert dispatched == []
    assert notifications == [
        ("Could not save this chat. It is still temporary.", "error")
    ]


@pytest.mark.unit
def test_promote_console_temporary_session_notifies_when_already_saved():
    """F6 (final review): ``promote_ephemeral_session`` returning ``None``
    used to be entirely silent -- the user clicked "Save this chat" and got
    no feedback at all. This branch (session already non-temporary) must
    now say so.

    Residual-fix M1: this branch is exactly what a cancelled-then-retried
    ``console-promote`` worker hits -- the first (cancelled) run's DB write
    completed via ``asyncio.to_thread``, so the session really is saved by
    the time the second run gets here, but nothing has told the chip yet.
    Without a ``_sync_console_temporary_chip()`` call in this branch, the
    chip and the ``◌`` tab marker keep reading "Temporary" about a chat
    that is, in fact, saved. Asserting ``chip_calls == [False]`` (not the
    old ``[]``) is what pins that fix down.
    """

    class _Store:
        def __init__(self) -> None:
            self.active_session_id = "s1"
            self._session = _PromoteSession("s1", ephemeral=False)

        def sessions(self):
            return [self._session]

        def promote_ephemeral_session(self, session_id):
            return None

    store = _Store()
    screen, chip_calls, invalidated, dispatched, notifications = _bare_promote_screen(
        store
    )

    asyncio.run(screen._session._promote_console_temporary_session())

    assert chip_calls == [False], (
        "already saved -- the chip must still be refreshed so it stops "
        "claiming the chat is Temporary"
    )
    assert invalidated == []
    assert dispatched == []
    assert notifications == [("This chat is already saved.", "information")]


@pytest.mark.unit
def test_promote_console_temporary_session_notifies_when_it_cannot_save():
    """F6 (final review): the OTHER ``None`` branch -- no persistence
    adapter configured, so the chat is genuinely still temporary -- must
    read differently from "already saved". Silence here would leave the
    user believing nothing happened when in fact their save request went
    nowhere.
    """

    class _Store:
        def __init__(self) -> None:
            self.active_session_id = "s1"
            self._session = _PromoteSession("s1", ephemeral=True)

        def sessions(self):
            return [self._session]

        def promote_ephemeral_session(self, session_id):
            return None

    store = _Store()
    screen, chip_calls, invalidated, dispatched, notifications = _bare_promote_screen(
        store
    )

    asyncio.run(screen._session._promote_console_temporary_session())

    assert chip_calls == []
    assert invalidated == []
    assert dispatched == []
    assert notifications == [
        (
            "Could not save this chat right now. It is still temporary.",
            "warning",
        )
    ]


@pytest.mark.unit
def test_save_chat_menu_choice_dispatches_to_the_promote_handler():
    """The composer-menu row for ``ACTION_SAVE_CHAT`` reaches the real save
    dispatch path (F5: now a worker-kicking wrapper, not the save coroutine
    itself)."""
    from tldw_chatbook.UI.Console_Modules.session import ConsoleSessionController
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    screen = ChatScreen.__new__(ChatScreen)
    screen._session = ConsoleSessionController.__new__(ConsoleSessionController)
    calls: list[bool] = []
    screen._session._dispatch_promote_console_temporary_session = lambda: calls.append(
        True
    )

    screen._handle_console_composer_menu_choice(ACTION_SAVE_CHAT)

    assert calls == [True]


@pytest.mark.unit
def test_library_access_menu_choice_opens_the_policy_editor():
    """Review (TASK-35160 follow-up 4): the Library access row reaches the
    real policy-editor open path -- the SAME ``open_access`` the removed
    status-line segment's click used, not a second implementation."""
    from types import SimpleNamespace

    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    screen = ChatScreen.__new__(ChatScreen)
    calls: list[bool] = []
    screen._library_policy = SimpleNamespace(
        open_access=lambda: calls.append(True)
    )

    screen._handle_console_composer_menu_choice(ACTION_LIBRARY_ACCESS)

    assert calls == [True]


@pytest.mark.unit
def test_prompts_menu_choice_opens_exactly_one_browse_modal():
    """The existing callback dispatch owns the one modal entry point."""
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    screen = ChatScreen.__new__(ChatScreen)
    calls: list[bool] = []
    screen._open_console_prompts_modal = lambda: calls.append(True)

    screen._handle_console_composer_menu_choice("prompts")

    assert calls == [True]


@pytest.mark.unit
def test_temporary_chip_save_requested_reaches_the_promote_handler():
    """The chip's activation message (task-7) drives the same save
    dispatch path (F5: now a worker-kicking wrapper)."""
    from tldw_chatbook.UI.Console_Modules.session import ConsoleSessionController
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
    from tldw_chatbook.Widgets.Console.console_status_chips import (
        ConsoleTemporaryChip,
    )

    screen = ChatScreen.__new__(ChatScreen)
    screen._session = ConsoleSessionController.__new__(ConsoleSessionController)
    calls: list[bool] = []
    screen._session._dispatch_promote_console_temporary_session = lambda: calls.append(
        True
    )

    event = ConsoleTemporaryChip.SaveRequested()
    stopped: list[bool] = []
    event.stop = lambda: stopped.append(True)

    screen.on_console_temporary_chip_save(event)

    assert stopped == [True], (
        "the chip's own click/activation handling must not also fire"
    )
    assert calls == [True]


@pytest.mark.unit
def test_dispatch_promote_console_temporary_session_uses_its_own_worker_group():
    """F5 (final review): the dispatch wrapper must run the save as its own
    ``exclusive`` worker in a group distinct from ``console-sync``/
    ``console-run-*`` -- an ungrouped (or wrongly-grouped) exclusive worker
    already caused a real regression on this branch (Console sends silently
    cancelled by an overlapping sync kick).
    """
    from tldw_chatbook.UI.Console_Modules.session import ConsoleSessionController
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    screen = ChatScreen.__new__(ChatScreen)
    calls: list[tuple[object, dict]] = []
    screen.run_worker = lambda coroutine, **kwargs: calls.append((coroutine, kwargs))
    session = ConsoleSessionController.__new__(ConsoleSessionController)
    session._screen = screen
    session._promote_console_temporary_session = lambda: object()
    screen._session = session

    screen._session._dispatch_promote_console_temporary_session()

    assert len(calls) == 1
    _coroutine, kwargs = calls[0]
    assert kwargs.get("exclusive") is True
    assert kwargs.get("group") == "console-promote"
    assert kwargs["group"] not in {"console-sync", "console-run", "console-impersonate"}


@pytest.mark.unit
def test_artifact_actions_are_disabled_with_a_reason_in_a_temporary_chat():
    """Disabled and explained, never hidden -- and still enabled normally.

    The second half is the control: an assertion that an action is disabled
    proves nothing unless the same call proves it is enabled otherwise.
    """
    from tldw_chatbook.Chat.console_ephemeral import blocked_reason

    menu = {e.action_id: e for e in build_composer_menu_entries(ephemeral=True)}
    image = menu[ACTION_GENERATE_IMAGE]
    assert image.enabled is False
    assert image.description == blocked_reason("generate-image", ephemeral=True)

    normal = {e.action_id: e for e in build_composer_menu_entries()}
    assert normal[ACTION_GENERATE_IMAGE].enabled is True

    # Save Chatbook's temporary-chat block used to be asserted here on the
    # top control strip's action too; that button left the strip entirely
    # (the ☰ menu row above and the Inspector's Artifacts row are the
    # surviving surfaces, each with its own block coverage).
    chatbook = menu[ACTION_SAVE_CHATBOOK]
    assert chatbook.enabled is False
    assert chatbook.description == blocked_reason("save-chatbook", ephemeral=True)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_menu_dismisses_on_backdrop_click_but_not_on_inside_click():
    """A click outside the menu box closes it with no action selected.

    Escape already offered a no-action exit, but mouse-first users reach
    for the backdrop. A click INSIDE the menu chrome (header, padding)
    must not dismiss -- only the backdrop is an exit surface.
    """
    from tldw_chatbook.Widgets.Console.console_composer_menu_modal import (
        ConsoleComposerMenuModal,
    )

    class BackdropHost(ConsolidatedCSSApp):
        pass

    received: list[str | None] = []
    app = BackdropHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await app.push_screen(
            ConsoleComposerMenuModal(attachment_kind="none"), callback=received.append
        )
        await pilot.pause()
        modal = app.screen
        assert isinstance(modal, ConsoleComposerMenuModal)

        # Inside the menu box (its header line) -- stays open.
        menu = modal.query_one("#console-composer-menu")
        await pilot.click(offset=(menu.region.x + 2, menu.region.y + 1))
        await pilot.pause()
        assert app.screen is modal
        assert received == []

        # A click with no screen coordinates (synthesized clicks under
        # textual-web arrive that way) cannot be located: it must keep the
        # menu open rather than guess, and must not raise.
        await modal.on_click(
            SimpleNamespace(screen_x=None, screen_y=None, widget=None, button=1)
        )
        await pilot.pause()
        assert app.screen is modal
        assert received == []

        # On the backdrop -- dismisses with no action.
        await pilot.click(offset=(1, 1))
        await pilot.pause()
        await pilot.pause()
        assert app.screen is not modal

    assert received == [None]
