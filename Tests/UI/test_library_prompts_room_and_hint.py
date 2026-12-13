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
