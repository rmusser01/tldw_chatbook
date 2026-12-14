"""TASK-34000.35: the Prompts list gets the room (L-32) and the editor
explains double braces (L-26).

Real PromptsDatabase + PromptScopeService, the real LibraryScreen under the
production stylesheet, on the shared bootstrap profile.
"""

from __future__ import annotations

import re

import pytest
from textual.geometry import Region

from Tests.UI.test_library_prompts_canvas import (
    _open_prompts_list,
    _real_prompt_scope_service,
    _wire_empty_non_prompt_services,
)
from Tests.UI.test_library_shell import (
    LibraryProductionCSSHarness,
    _active_library_screen,
    _build_test_app,
    _painted_text,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

_PROMPT_NAME = re.compile(r"Prompt \d\d")


def _prompts_host(tmp_path, prompts):
    """``prompts``: (name, details, system, user) tuples, added in order."""
    db, service = _real_prompt_scope_service(tmp_path)
    ids = []
    for name, details, system, user in prompts:
        prompt_id, _, _ = db.add_prompt(
            name=name, author="", details=details,
            system_prompt=system, user_prompt=user,
        )
        ids.append(prompt_id)
    app = _build_test_app()
    _wire_empty_non_prompt_services(app)
    app.prompt_scope_service = service
    return db, ids, LibraryProductionCSSHarness(app)


def _ten_prompts():
    return [
        (f"Prompt {i:02d}", f"Detail line for prompt {i}", "", f"Do task {i}.")
        for i in range(1, 11)
    ]


# 120x36's margin is one row (4 whole vs > 3, dossier §2): any row added above
# the Prompts list turns that node red.
@pytest.mark.parametrize(
    ("size", "visible_on_2d34cbf80d"),
    [((160, 45), 5), ((120, 36), 3)],
    ids=["160x45", "120x36"],
)
async def test_the_prompts_pager_is_content_height_and_the_list_reaches_it(
    tmp_path, size, visible_on_2d34cbf80d
):
    """AC#6 (L-32). RED on 5f89b829c1: the pager is 12 rows at 160x45 and 7 at
    120x36 for 2 rows of content (a 10-row / 5-row blank band), only 4 /
    2 prompts are whole, and the list paints only 4 / 3 prompt names.

    The painted read (production stylesheet, compositor strips cropped to the
    list) is what "more prompts are visible" means; the range line must be
    painted on the row right under the list, with no blank band between."""
    _db, _ids, host = _prompts_host(tmp_path, _ten_prompts())
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_prompts_list(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-prompts-pager")
        await _wait_for_condition(
            pilot,
            lambda: len(screen.query(".library-prompt-row")) == 10,
            message=lambda: f"rows: {len(screen.query('.library-prompt-row'))}",
        )
        def geometry() -> tuple:
            listing = screen.query_one("#library-prompts-list")
            pager = screen.query_one("#library-prompts-pager")
            content = sum(c.outer_size.height for c in pager.children if c.display)
            # Whole: the row's unclipped region lies inside the list's region.
            whole = [
                row for row in screen.query(".library-prompt-row")
                if listing.region.contains_region(row.region)
            ]
            painted_names = set(
                _PROMPT_NAME.findall(_painted_text(host, listing.region))
            )
            row_after_list = _painted_text(
                host,
                Region(listing.region.x, listing.region.bottom, listing.region.width, 1),
            ).strip()
            return (
                pager.region.height, content, pager.region.y, listing.region.bottom,
                len(whole), len(painted_names), row_after_list,
            )

        def settled() -> bool:
            pager_h, content, pager_y, list_bottom, whole, painted, after = geometry()
            return (
                pager_h == content
                and pager_y == list_bottom
                and whole > visible_on_2d34cbf80d
                and painted > visible_on_2d34cbf80d
                and after == "1-10 of 10"
            )

        # PF3: geometry and paint settle after layout, so wait on the asserted fact.
        await _wait_for_condition(
            pilot, settled,
            message=lambda: "(pager rows, content rows, pager y, list bottom, whole rows, "
            f"painted names, row after list) = {geometry()}",
        )


async def test_the_prompt_editor_explains_double_braces_as_they_are_typed(tmp_path):
    """AC#4 (L-26, ruling R8). RED on 5f89b829c1: no #library-prompt-escape-hint."""
    from collections.abc import Mapping

    from textual.widgets import Static, TextArea

    from Tests.UI.test_library_prompts_canvas import _open_prompt_editor
    from tldw_chatbook.Library.library_prompts_state import _resolve_editor_prompt_id

    _db, ids, host = _prompts_host(tmp_path, [
        ("Summarize meeting notes", "", "Be terse.",
         "Summarize the following notes into Decisions and Action Items: {{notes}}"),
        ("Plain prompt", "", "", "Say hello."),
    ])
    async with host.run_test(size=(120, 36)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_prompt_editor(screen, pilot, ids[0])
        hint = await _wait_for_selector(screen, pilot, "#library-prompt-escape-hint")
        await _wait_for_condition(pilot, lambda: hint.display, message="hint hidden for {{notes}}")
        assert str(hint.renderable) == (
            "{{notes}} is inserted as the literal text {notes}; write {notes} "
            "with single braces to be asked for a value."
        )

        await _open_prompt_editor(screen, pilot, ids[1])
        # PF3 (pre-flight D3): _open_prompt_editor returns once ANY detail is
        # set, which is still prompt 1's here; wait for prompt 2's. The scope
        # service's detail carries a composite "id" and the raw one under
        # "local_id"; resolve it the way the editor does.
        await _wait_for_condition(
            pilot,
            lambda: screen._prompts_state.selected_prompt_id == ids[1]
            and isinstance(screen._prompts_state.detail, Mapping)
            and _resolve_editor_prompt_id(screen._prompts_state.detail) == ids[1],
            message=lambda: (
                f"prompt 2 never opened: {screen._prompts_state.selected_prompt_id!r} "
                f"{dict(screen._prompts_state.detail or {}).get('local_id')!r}"
            ),
        )
        await _wait_for_condition(
            pilot,
            lambda: not screen.query_one("#library-prompt-escape-hint", Static).display,
            message="the hint stayed for a prompt without {{name}}",
        )
        hint = screen.query_one("#library-prompt-escape-hint", Static)
        area = screen.query_one("#library-prompt-user", TextArea)
        area.focus()
        await _wait_for_condition(pilot, lambda: screen.focused is area, message="Message template never focused")
        area.move_cursor(area.document.end)  # setup: the typed keys below are the user's input
        await pilot.press("space", "left_curly_bracket", "left_curly_bracket", "x",
                          "right_curly_bracket", "right_curly_bracket")
        await _wait_for_condition(
            pilot, lambda: hint.display and "{{x}}" in str(hint.renderable),
            message=lambda: f"hint never followed the typing: {hint.display} {hint.renderable!s}",
        )


async def test_the_prompt_editor_hint_follows_an_advanced_edit_back_to_basic(tmp_path):
    """AC#4 (L-26). An Advanced block edit reaches the Basic lanes with their
    Changed message suppressed; the hint must still follow it. RED on
    5f89b829c1: no #library-prompt-escape-hint."""
    from textual.widgets import Button, Static, TextArea

    from Tests.UI.test_library_prompts_canvas import _open_prompt_editor

    _db, ids, host = _prompts_host(tmp_path, [("Plain prompt", "", "", "Say hello.")])
    async with host.run_test(size=(120, 36)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_prompt_editor(screen, pilot, ids[0])
        await _wait_for_selector(screen, pilot, "#library-prompt-escape-hint")

        def hint() -> Static:
            return screen.query_one("#library-prompt-escape-hint", Static)

        assert not hint().display, "no {{name}} yet"

        async def press_mode(selector: str) -> None:
            button = screen.query_one(selector, Button)
            button.focus()
            await _wait_for_condition(
                pilot, lambda: screen.focused is button, message=f"{selector} never focused"
            )
            await pilot.press("enter")

        await press_mode("#library-prompt-mode-advanced")
        await _wait_for_condition(
            pilot,
            lambda: any(
                isinstance(area, TextArea) and area.text == "Say hello." and area.region.height
                for area in screen.query(".prompt-block-content")
            ),
            message="the Advanced User block never showed",
        )
        block = next(
            area for area in screen.query(".prompt-block-content")
            if isinstance(area, TextArea) and area.text == "Say hello."
        )
        block.focus()
        await _wait_for_condition(pilot, lambda: screen.focused is block, message="block never focused")
        block.move_cursor(block.document.end)  # setup: the typed keys below are the user's input
        await pilot.press("space", "left_curly_bracket", "left_curly_bracket", "x",
                          "right_curly_bracket", "right_curly_bracket")
        await _wait_for_condition(
            pilot,
            lambda: screen.query_one("#library-prompt-user", TextArea).text == "Say hello. {{x}}",
            message=lambda: (
                "the Basic lane never received the Advanced edit: "
                f"{screen.query_one('#library-prompt-user', TextArea).text!r}"
            ),
        )

        await press_mode("#library-prompt-mode-basic")
        await _wait_for_condition(
            pilot,
            lambda: hint().display and "{{x}}" in str(hint().renderable),
            message=lambda: f"hint never followed the Advanced edit: {hint().display} {hint().renderable!s}",
        )


async def test_the_prompt_editor_scans_for_double_braces_once_per_keystroke(tmp_path, monkeypatch):
    """Review minor 4: a Basic keystroke rescans the lanes at most once. RED
    on 7bd6334ee4: 9 scans for 3 keystrokes (the handler's own call, its
    _sync_block_preview, and the BlockFieldChanged it posts)."""
    from textual.widgets import TextArea

    import tldw_chatbook.Widgets.Library.library_prompts_canvas as canvas_module
    from Tests.UI.test_library_prompts_canvas import _open_prompt_editor

    _db, ids, host = _prompts_host(tmp_path, [("Plain prompt", "", "", "Say hello.")])
    async with host.run_test(size=(120, 36)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_prompt_editor(screen, pilot, ids[0])
        await _wait_for_selector(screen, pilot, "#library-prompt-escape-hint")
        canvas = screen.query_one(canvas_module.LibraryPromptsListCanvas)
        area = screen.query_one("#library-prompt-user", TextArea)
        area.focus()
        await _wait_for_condition(pilot, lambda: screen.focused is area, message="Message template never focused")
        area.move_cursor(area.document.end)  # setup: the typed keys below are the user's input
        scans: list[tuple] = []
        real = canvas_module.escaped_variable_names

        def counting(*lanes):
            scans.append(lanes)
            return real(*lanes)

        monkeypatch.setattr(canvas_module, "escaped_variable_names", counting)
        await pilot.press("x", "y", "z")
        await _wait_for_condition(
            pilot,
            lambda: canvas.editor_state is not None
            and canvas.editor_state.user_prompt == "Say hello.xyz",
            message=lambda: f"the Basic edit never settled: {canvas.editor_state and canvas.editor_state.user_prompt!r}",
        )
        await pilot.pause()
        # At most once per keystroke (keys handled together may share one).
        assert 1 <= len(scans) <= 3, f"{len(scans)} scans for 3 keystrokes"
