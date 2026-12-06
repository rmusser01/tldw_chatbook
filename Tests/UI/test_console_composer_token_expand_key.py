"""The expand key for collapsed draft tokens (owner decision 2026-10-30).

Enter always sends (``test_console_composer_token_enter.py``). A collapsed
paste, an inserted text file or a ``/prompt`` insert is expanded by a
dedicated key instead, Ctrl+E, which every chip names in its own hint
("Pasted text | N characters | Ctrl+E expand"). It expands the token next to
the caret, from either side of it, and a click still expands a token.

Ctrl+E was chosen against the Console's key map and ADR-299: bare letters
type into the draft; Ctrl+O, Ctrl+G, Ctrl+K, Ctrl+T, Ctrl+Y and Ctrl+Z are
Console actions; Ctrl+C/V/X/S/D/A/R/W are reserved or terminal-convention
keys; Alt chords type characters on macOS terminals; Ctrl+Shift+<letter>
reaches the app as plain Ctrl+<letter> without the Kitty protocol. Ctrl+E is
bound nowhere in the Console, its "E" is the chip's "expand", and terminals
and tmux send it as the C0 byte 0x05. An editor's built-in terminal can keep
it for itself (VS Code on Windows and Linux binds it to Quick Open); a click
still expands a token there.

Before this decision a paste that starts with a line break could be
expanded only by a click (TASK-37870): its break is drawn outside the chip,
so no caret position counted as on it.
"""

from __future__ import annotations

import pytest
from textual.events import Paste

from Tests.UI.test_console_composer_keymap import APP_SIZE, _focused_composer
from Tests.UI.test_console_dictation import _ready_host
from Tests.UI.test_console_send_acknowledgement import (
    build,
    eager_tasks,
    press,
    ready_console,
    until,
)

# Mounted Console tests retain the configuration admitted at collection time.
pytestmark = pytest.mark.bootstrap_profile

LOG = "\n".join(f"2026-10-30 worker log line {index}: restarted" for index in range(5))
FILE_TEXT = "Photosynthesis turns light into chemical energy. " * 3
FILE_LABEL = "📄 photosynthesis.md · 1 KB"
PROMPT_NAME = "Triage"
PROMPT_BODY = "Triage this incident: list the failing worker, the cause and a fix. " * 2
QUESTION = "Summarize this log: "
TAIL = " tail"


def _paste_chip(text: str) -> str:
    return f"Pasted text | {len(text)} characters | Ctrl+E expand"


def _paste_confirm(text: str) -> str:
    return f"Expand pasted text ({len(text)} characters)? Ctrl+E: yes · Esc: no"


def _type(host, text: str) -> None:
    names = {" ": "space", "?": "question_mark", ":": "colon"}
    for char in text:
        press(host, names.get(char, char), char)


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["before", "after"])
@pytest.mark.parametrize("kind", ["paste", "file", "prompt", "leading_break_paste"])
async def test_the_expand_key_expands_each_kind_of_token_from_either_side(
    kind, side, tmp_path, monkeypatch
):
    """Ctrl+E with the caret right before or right after a token expands it.

    Every kind of token -- a paste, a file inserted through the real
    attachment path, a real ``/prompt`` insert, and a paste that starts with
    a line break (TASK-37870) -- shows its full text in place after ONE
    press. The draft text and the caret do not move, and nothing sends.
    Before the decision Ctrl+E did nothing at all.
    """
    host, gateway, _timeline = build()
    if kind == "prompt":
        from Tests.UI.test_console_command_composer import (
            _real_prompt_scope_service,
        )

        db, service = _real_prompt_scope_service(tmp_path)
        db.add_prompt(
            name=PROMPT_NAME,
            author="",
            details="",
            system_prompt="",
            user_prompt=PROMPT_BODY,
            keywords=[],
        )
        host.app_instance.prompt_scope_service = service
    if kind == "file":
        import tldw_chatbook.Chat.attachment_core as attachment_core

        original = attachment_core.load_processed_file

        async def _rooted(file_path, *, allowed_root=None):
            # The file lives in tmp_path, outside $HOME: widen the safety root.
            return await original(file_path, allowed_root=str(tmp_path))

        monkeypatch.setattr(attachment_core, "load_processed_file", _rooted)
    async with host.run_test(size=(160, 45)) as pilot:
        with eager_tasks():
            console, composer = await ready_console(host, pilot, gateway)
            composer.load_draft("")
            await pilot.pause()
            gateway.validation_release.set()
            prefix = QUESTION
            if kind == "prompt":
                prefix = ""
                assert len(PROMPT_BODY) > composer.paste_collapse_threshold
                composer.load_draft(f"/prompt {PROMPT_NAME}")
                await pilot.pause()
                # The command's own Enter: it replaces the draft with the body.
                press(host, "enter", "\r")
                await until(lambda: composer.draft_text() == PROMPT_BODY)
            else:
                _type(host, QUESTION)
                await until(lambda: composer.draft_text() == QUESTION)
                if kind == "paste":
                    host.post_message(Paste(LOG))
                    await until(lambda: composer.draft_text() == QUESTION + LOG)
                elif kind == "leading_break_paste":
                    host.post_message(Paste("\n" + LOG))
                    await until(lambda: composer.draft_text() == QUESTION + "\n" + LOG)
                else:
                    path = tmp_path / "photosynthesis.md"
                    path.write_text(FILE_TEXT)
                    await console._process_console_attachment(str(path))
                    await until(
                        lambda: any(
                            "photosynthesis.md" in c.label
                            for c in composer.deck_tray_paste_chips()
                        )
                    )
            body = composer.draft_text()[len(prefix) :]
            assert body.strip()
            _type(host, TAIL)
            draft = prefix + body + TAIL
            await until(lambda: composer.draft_text() == draft)
            for _ in TAIL:
                press(host, "left")
            if side == "before":
                composer.move_cursor_left()
            caret = len(prefix) + (0 if side == "before" else len(body))
            await until(lambda: composer.cursor_index == caret)
            await pilot.pause(0.2)
            editor = composer.query_one("#console-draft-input")
            assert composer.deck_tray_paste_chips()
            assert body.strip()[:30] not in editor.text

            press(host, "ctrl+e")
            try:
                await until(lambda: editor.text == draft, timeout=5)
            except AssertionError:
                pytest.fail(
                    f"Ctrl+E did not expand the token; the editor shows {editor.text!r}"
                )
            await pilot.pause(0.2)

            assert composer.draft_text() == draft
            assert composer.deck_tray_paste_chips() == ()
            assert gateway.stream_calls == 0
            assert composer.draft_has_focus


@pytest.mark.asyncio
async def test_the_expand_key_takes_the_token_under_the_caret_then_the_one_before():
    """Ctrl+E expands the token right after/under the caret, else the one before it."""
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(host, pilot)
        first = "A" * (composer.paste_collapse_threshold + 1)
        second = "B" * (composer.paste_collapse_threshold + 2)
        composer.insert_pasted_text(first)
        composer.insert_pasted_text(second)
        await pilot.pause()
        draft = composer.draft_text()
        assert draft.startswith(first) and draft.endswith(second)
        composer.move_cursor_left()
        await pilot.pause()
        assert composer.cursor_index == len(draft) - len(second)
        editor = composer.query_one("#console-draft-input")
        assert first not in editor.text and second not in editor.text

        await pilot.press("ctrl+e")
        await pilot.pause()

        assert second in editor.text and first not in editor.text, editor.text

        await pilot.press("home")
        await pilot.pause()
        composer.set_cursor_index(len(first))
        await pilot.pause()

        await pilot.press("ctrl+e")
        await pilot.pause()

        assert editor.text == draft
        assert composer.draft_text() == draft
        assert composer.deck_tray_paste_chips() == ()


@pytest.mark.asyncio
async def test_the_expand_key_expands_the_nearest_token_when_none_touches_the_caret():
    """Paste, type a question, Ctrl+E: expands the nearest staged PASTE_CHIP."""
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(host, pilot)
        first = "A" * (composer.paste_collapse_threshold + 1)
        second = "B" * (composer.paste_collapse_threshold + 2)
        composer.insert_pasted_text(first)
        composer.insert_text(" and a longer middle ")
        composer.insert_pasted_text(second)
        composer.insert_text(" why")
        await pilot.pause()
        draft = first + " and a longer middle " + second + " why"
        assert composer.cursor_index == len(draft)

        await pilot.press("ctrl+e")
        await pilot.pause()

        editor = composer.query_one("#console-draft-input")
        assert second in editor.text and first not in editor.text, editor.text
        assert editor.text.endswith(f" and a longer middle {second} why")
        assert composer.draft_text() == draft


@pytest.mark.asyncio
@pytest.mark.parametrize("expand", ["expand_key", "tray_expand"])
async def test_undo_right_after_an_expand_collapses_the_token_and_keeps_the_typing(
    expand,
):
    """Ctrl+Z after an expand puts the PASTE_CHIP back in the tray and keeps typed text."""
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(host, pilot)
        pasted = "P" * (composer.paste_collapse_threshold + 1)
        composer.insert_pasted_text(pasted)
        await pilot.pause()
        await pilot.press("space", "w", "h", "y")
        await pilot.pause()
        draft = pasted + " why"
        assert composer.draft_text() == draft
        editor = composer.query_one("#console-draft-input")
        assert editor.text == " why"
        assert len(composer.deck_tray_paste_chips()) == 1

        if expand == "expand_key":
            await pilot.press("ctrl+e")
        else:
            tray = host.screen.query_one("#console-deck-tray")
            expand_btn = next(
                btn
                for btn in tray.query("Button")
                if str(btn.id or "").startswith("console-deck-expand-paste-")
            )
            await pilot.click(f"#{expand_btn.id}")
        await pilot.pause()
        assert editor.text == draft
        assert composer.deck_tray_paste_chips() == ()

        await pilot.press("ctrl+z")
        await pilot.pause()

        assert composer.draft_text() == draft, "undo lost the typed run"
        assert editor.text == " why"
        assert len(composer.deck_tray_paste_chips()) == 1

        await pilot.press("ctrl+shift+z")
        await pilot.pause()
        assert editor.text == draft

        await pilot.press("ctrl+z", "ctrl+z")
        await pilot.pause()
        assert composer.draft_text() == pasted
        assert pasted not in editor.text


@pytest.mark.asyncio
async def test_the_expand_key_in_a_draft_without_tokens_changes_nothing():
    """Ctrl+E is not a printable key: with no token it leaves the draft alone."""
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(host, pilot, "hello there")
        composer.move_cursor_home()
        await pilot.pause()

        await pilot.press("ctrl+e")
        await pilot.pause()

        assert composer.draft_text() == "hello there"
        assert composer.cursor_index == 0
        assert composer.draft_has_focus


@pytest.mark.asyncio
async def test_every_collapsed_chip_projects_into_deck_tray_with_expand_action():
    """A paste chip and a file chip project into ConsoleDeckTray with labels & Expand action."""
    from tldw_chatbook.UI.Console_Modules.deck_tray import DeckItemKind
    from tldw_chatbook.Widgets.Console.console_deck_tray import ConsoleDeckTray

    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(host, pilot)
        pasted = "P" * (composer.paste_collapse_threshold + 1)
        composer.insert_pasted_text(pasted)
        composer.insert_text(" and ")
        composer.insert_file_segment(FILE_TEXT, FILE_LABEL)
        await pilot.pause()

        tray = host.screen.query_one("#console-deck-tray", ConsoleDeckTray)
        paste_items = [i for i in tray.state.items if i.kind is DeckItemKind.PASTE_CHIP]
        assert len(paste_items) == 2
        assert any(f"{len(pasted)} chars" in item.summary_full for item in paste_items)
        assert any(FILE_LABEL in item.pill_label for item in paste_items)


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["tray_expand", "expand_key"])
async def test_deck_tray_button_and_ctrl_e_expand_token_and_preserve_label(answer):
    """Deck Tray Expand button or Ctrl+E expands the PasteChip cleanly into the editor."""
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(host, pilot)
        pasted = "P" * (composer.paste_collapse_threshold + 1)
        composer.insert_pasted_text(pasted)
        composer.insert_text(" and a tail")
        await pilot.pause()
        editor = composer.query_one("#console-draft-input")
        assert editor.text == " and a tail"

        if answer == "tray_expand":
            tray = host.screen.query_one("#console-deck-tray")
            expand_btn = next(
                btn
                for btn in tray.query("Button")
                if str(btn.id or "").startswith("console-deck-expand-paste-")
            )
            await pilot.click(f"#{expand_btn.id}")
        else:
            await pilot.press("ctrl+e")
        await pilot.pause()

        assert editor.text == f"{pasted} and a tail"
        assert composer.draft_text() == f"{pasted} and a tail"
        assert composer.deck_tray_paste_chips() == ()


@pytest.mark.asyncio
async def test_file_token_keeps_its_name_in_deck_tray_and_expands_on_ctrl_e():
    """Inserted inline file projects with its filename label in Deck Tray and expands via Ctrl+E."""
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(host, pilot)
        composer.insert_file_segment(FILE_TEXT, FILE_LABEL)
        await pilot.pause()
        chips = composer.deck_tray_paste_chips()
        assert len(chips) == 1
        assert chips[0].label == FILE_LABEL
        assert composer.draft_text() == FILE_TEXT

        await pilot.press("ctrl+e")
        await pilot.pause()

        editor = composer.query_one("#console-draft-input")
        assert editor.text == FILE_TEXT
        assert composer.deck_tray_paste_chips() == ()
        assert composer.draft_has_focus


def test_f1_help_names_the_expand_key():
    """F1's Composer group lists Ctrl+E beside Enter."""
    from tldw_chatbook.UI.Screens.chat_screen import CONSOLE_WORKBENCH_SHORTCUT_GROUPS

    composer_keys = dict(dict(CONSOLE_WORKBENCH_SHORTCUT_GROUPS)["Composer"])
    assert "Ctrl+E" in composer_keys
    assert "expand" in composer_keys["Ctrl+E"]
    assert "Enter" in composer_keys
    assert "expand" not in composer_keys["Enter"]
