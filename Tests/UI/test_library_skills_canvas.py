"""Tests for the Library skills list canvas widget and its screen wiring.

Widget-only tests mount ``LibrarySkillsListCanvas`` directly in a bare
``App`` subclass (mirrors ``test_library_prompts_canvas.py``'s
``_CanvasHost`` harness) -- no app CSS loaded, so assertions stick to
structure/content, never geometry.

Screen-wiring tests call ``LibraryScreen`` bound methods directly against a
``SimpleNamespace`` stand-in for ``self`` (mirrors
``test_library_prompts_canvas.py``'s direct-method style), plus one real
``App.run_test()`` integration test reusing the existing
``Tests.UI.test_library_shell`` harness fixtures to prove the rail row ->
snapshot fetch -> canvas mount path end to end.
"""

from __future__ import annotations

import asyncio
import dataclasses
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from textual import events

pytestmark = pytest.mark.bootstrap_profile

# Harness apps load the consolidated widget CSS the real app loads
# (TASK-15450); without it the widgets under test mount unstyled.
from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp, app_css_text
from textual.pilot import _get_mouse_message_arguments
from textual.widgets import Button, Input, SelectionList, Static, TextArea

from tldw_chatbook.Library.library_shell_state import (
    LIBRARY_ROW_BROWSE_SKILLS,
    LIBRARY_ROW_CREATE_SKILL,
)
from tldw_chatbook.Library.library_pager_state import build_library_pager_display
from tldw_chatbook.Library.library_skills_state import (
    DEFAULT_SKILL_BROWSE_PAGE_SIZE,
    SkillBrowseScope,
    SkillEditorState,
    SkillEditorSupportingFile,
    SkillListRow,
    SkillsListState,
    build_skill_browse_result,
)
from tldw_chatbook.Skills_Interop.local_skills_service import LocalSkillsService
from tldw_chatbook.Skills_Interop.skills_scope_service import SkillsScopeService
from tldw_chatbook.UI.Library_Modules.library_skill_import_controller import (
    LibrarySkillImportCoordinator,
)
from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
from tldw_chatbook.UI.Screens import library_screen as library_screen_module
from tldw_chatbook.app import TldwCli
from tldw_chatbook.Widgets.Library.library_skills_canvas import (
    _TRUST_SETUP_EXPLANATION_COPY,
    LIBRARY_SKILLS_PAGE_NEXT_ID,
    LIBRARY_SKILLS_PAGE_PREVIOUS_ID,
    LibrarySkillsListCanvas,
    skill_context_toggle_label,
    skill_disable_model_label,
    skill_editor_warning_lines,
    skill_trust_needs_setup,
    skill_trust_state_line,
    skill_user_invocable_label,
)
from tldw_chatbook.Widgets.Library.library_skill_work_pane import (
    LibrarySkillWorkPane,
)

from Tests.UI.test_destination_shells import (
    StaticLibraryConversationScopeService,
    StaticLibraryMediaScopeService,
    StaticLibraryNotesListScopeService,
)
from Tests.UI.test_library_shell import (
    LIBRARY_TEST_SIZE,
    LibraryHarness,
    _FakeSkillsScopeService,
    _active_library_screen,
    _wait_for_condition,
    _wait_for_library_shell,
)
from Tests.UI.app_factory import _build_test_app as _build_shared_test_app


REPO_ROOT = Path(__file__).resolve().parents[2]
LIBRARY_PANELS = REPO_ROOT / "tldw_chatbook/css/features/_library_panels.tcss"


def _build_test_app(*args: Any, **kwargs: Any) -> TldwCli:
    """Build the legacy/full-Library app assumed by this Skill owner."""
    app = _build_shared_test_app(*args, **kwargs)
    app.library_new_profile_admission = False
    return app


def _css_block(text: str, selector: str) -> str:
    """Return a CSS rule body starting at ``selector`` (mirrors
    ``test_library_prompts_canvas.py``'s helper of the same name)."""
    start = text.index(selector)
    block_start = text.index("{", start)
    block_end = text.index("}", block_start)
    return text[block_start:block_end]


def _two_row_state(*, sort: str = "name") -> SkillsListState:
    return SkillsListState(
        rows=(
            SkillListRow(
                name="code-review",
                secondary="user · agent · Reviews a diff",
                trust_glyph="✓",
                blocked=False,
            ),
            SkillListRow(
                name="summarize",
                secondary="user · agent needs review [x]",
                trust_glyph="⚠",
                blocked=True,
            ),
        ),
        count=2,
        sort=sort,
    )


def _two_row_state_no_blocked(*, sort: str = "name") -> SkillsListState:
    """Like ``_two_row_state`` but with NO blocked rows (Task 4): used to
    prove the trust header's "ready + clean" quiet state, since
    ``_two_row_state`` itself always has one blocked row (which would make
    posture "ready" render the "review" header instead)."""
    return SkillsListState(
        rows=(
            SkillListRow(
                name="code-review",
                secondary="user · agent · Reviews a diff",
                trust_glyph="✓",
                blocked=False,
            ),
            SkillListRow(
                name="summarize",
                secondary="user · agent · Summarizes text",
                trust_glyph="✓",
                blocked=False,
            ),
        ),
        count=2,
        sort=sort,
    )


class _CanvasHost(ConsolidatedCSSApp):
    def __init__(self, state: SkillsListState | None, **kwargs: Any) -> None:  # type: ignore[valid-type]
        super().__init__()
        self._state = state
        self._kwargs = kwargs

    def compose(self):
        yield LibrarySkillsListCanvas(
            self._state, id="library-skills-canvas", **self._kwargs
        )


# ---------------------------------------------------------------------------
# Widget-only tests (Step 2 of the brief)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_skills_canvas_renders_a_button_per_row():
    """A 2-row state (one trusted, one blocked) renders exactly 2 skill row
    buttons, ids ``library-skill-row-<name>``."""
    app = _CanvasHost(_two_row_state())
    async with app.run_test() as pilot:
        for name in ("code-review", "summarize"):
            button = pilot.app.query_one(f"#library-skill-row-{name}", Button)
            assert button.skill_name == name
        rows = pilot.app.query(".library-skill-row")
        assert len(rows) == 2


@pytest.mark.asyncio
async def test_skills_canvas_blocked_row_has_blocked_class():
    """The needs-review (⚠) row carries ``library-skill-row-blocked`` in
    addition to the base ``library-skill-row`` class -- dim, still
    selectable (the trust panel needs it visible)."""
    app = _CanvasHost(_two_row_state())
    async with app.run_test() as pilot:
        trusted = pilot.app.query_one("#library-skill-row-code-review", Button)
        blocked = pilot.app.query_one("#library-skill-row-summarize", Button)
        assert not trusted.has_class("library-skill-row-blocked")
        assert blocked.has_class("library-skill-row-blocked")
        assert blocked.has_class("library-skill-row")


@pytest.mark.asyncio
async def test_skills_canvas_row_label_is_glyph_and_name_only():
    """The row Button's label is exactly ``f"{glyph} {name}"`` -- the
    flags/description line is a SEPARATE secondary Static, not packed into
    the same Button label (unlike the prompts canvas's two-line label)."""
    app = _CanvasHost(_two_row_state())
    async with app.run_test() as pilot:
        button = pilot.app.query_one("#library-skill-row-code-review", Button)
        assert str(button.label) == "✓ code-review"
        blocked_button = pilot.app.query_one("#library-skill-row-summarize", Button)
        assert str(blocked_button.label) == "⚠ summarize"


@pytest.mark.asyncio
async def test_skills_canvas_escapes_secondary_line_bracket_text_verbatim():
    """A skill name is impossible to seed with brackets (names are
    name-shaped), so the escape proof runs on the ``description`` shown in
    the secondary Static instead: unescaped, "[x]" would be silently
    swallowed by Rich markup parsing as an (invalid) tag."""
    app = _CanvasHost(_two_row_state())
    async with app.run_test() as pilot:
        secondaries = pilot.app.query(".library-skill-row-secondary")
        assert len(secondaries) == 2
        texts = [str(s.renderable) for s in secondaries]
        assert any("[x]" in text for text in texts)


@pytest.mark.asyncio
async def test_skills_canvas_toolbar_is_one_horizontal_row():
    """sort/Import share a single ``ds-toolbar`` Horizontal parent -- proven
    structurally (shared parentage), not via region/geometry (the bare
    harness has no app CSS loaded)."""
    app = _CanvasHost(_two_row_state())
    async with app.run_test() as pilot:
        sort_button = pilot.app.query_one("#library-skills-sort", Button)
        import_button = pilot.app.query_one("#library-skills-import", Button)
        toolbar = sort_button.parent
        assert toolbar is not None and toolbar.has_class("ds-toolbar")
        assert import_button.parent is toolbar


@pytest.mark.asyncio
async def test_skills_canvas_filter_input_prefilled():
    app = _CanvasHost(_two_row_state(), filter_value="review")
    async with app.run_test() as pilot:
        filter_input = pilot.app.query_one("#library-skills-filter", Input)
        assert filter_input.value == "review"


@pytest.mark.asyncio
async def test_skills_canvas_sort_label_reflects_sort_mode():
    app = _CanvasHost(_two_row_state(sort="status"), sort_mode="status")
    async with app.run_test() as pilot:
        sort_button = pilot.app.query_one("#library-skills-sort", Button)
        assert "Status" in str(sort_button.label)


@pytest.mark.asyncio
async def test_skills_canvas_suppresses_single_page_chrome_and_keeps_the_trust_count():
    """One page of skills renders the range and nothing else (task-32354).

    This REVERSES the pin that
    ``test_skills_canvas_renders_exact_pager_and_source_wide_trust_count``
    carried: this canvas composed its own pager and so never got the
    single-page suppression task-28016/31237 gave every other Library list.
    The source-wide trust count (``blocked_total``, which counts blocked
    skills across the whole source and not just this page) stays asserted
    here; the paged shape moved to the companion test below.
    """
    pager = build_library_pager_display(
        applied_page=1,
        requested_page=1,
        page_size=DEFAULT_SKILL_BROWSE_PAGE_SIZE,
        row_count=2,
        total=2,
        freshness="fresh",
    )
    state = dataclasses.replace(
        _two_row_state(),
        pager=pager,
        blocked_total=7,
        first_blocked_skill_name="blocked-off-page",
    )
    app = _CanvasHost(state, trust_posture="ready")
    async with app.run_test() as pilot:
        assert str(pilot.app.query_one("#library-skills-header").renderable) == (
            "Skills (2)"
        )
        assert "7 skills" in str(
            pilot.app.query_one("#library-skills-trust-header").renderable
        )
        assert str(pilot.app.query_one("#library-skills-range").renderable) == (
            "1-2 of 2"
        )
        assert not pilot.app.query("#library-skills-page"), (
            "Page 1 of 1 has nowhere to page to"
        )
        assert not pilot.app.query("#library-skills-pager-status")
        assert not pilot.app.query(f"#{LIBRARY_SKILLS_PAGE_PREVIOUS_ID}"), (
            "no dead Previous/Next"
        )
        assert not pilot.app.query(f"#{LIBRARY_SKILLS_PAGE_NEXT_ID}")


@pytest.mark.asyncio
async def test_skills_canvas_renders_the_full_pager_when_a_second_page_exists():
    """A second page brings back every part of the pager (task-32354).

    One skill more than the browse page size (``21``) is what makes a
    second page exist; the mounted row list stays the two-row fixture,
    since the canvas renders ``state.rows`` and ``state.pager`` from
    independent controller reads.
    """
    pager = build_library_pager_display(
        applied_page=1,
        requested_page=1,
        page_size=DEFAULT_SKILL_BROWSE_PAGE_SIZE,
        row_count=DEFAULT_SKILL_BROWSE_PAGE_SIZE,
        total=DEFAULT_SKILL_BROWSE_PAGE_SIZE + 1,
        freshness="fresh",
    )
    state = dataclasses.replace(_two_row_state(), pager=pager)
    app = _CanvasHost(state, trust_posture="ready")
    async with app.run_test() as pilot:
        # The header counts the SOURCE (``state.pager.title_count``), not the
        # rows mounted on this page -- 21 against 2 mounted rows is what makes
        # the two distinguishable, and the single-page companion cannot say so.
        assert str(pilot.app.query_one("#library-skills-header").renderable) == (
            f"Skills ({DEFAULT_SKILL_BROWSE_PAGE_SIZE + 1})"
        )
        status = str(pilot.app.query_one("#library-skills-range").renderable)
        assert status.endswith("· Page 1 of 2"), status
        assert pilot.app.query(f"#{LIBRARY_SKILLS_PAGE_PREVIOUS_ID}")
        assert (
            str(pilot.app.query_one("#library-skills-pager-status").renderable)
            == "Already on the first page."
        )
        assert not pilot.app.query_one(
            f"#{LIBRARY_SKILLS_PAGE_NEXT_ID}", Button
        ).disabled


@pytest.mark.asyncio
async def test_skills_canvas_stale_page_hides_totals_and_disables_actions():
    pager = build_library_pager_display(
        applied_page=2,
        requested_page=2,
        page_size=20,
        row_count=2,
        total=None,
        freshness="stale",
        stale_copy="Skills changed; refresh the page before acting.",
    )
    state = dataclasses.replace(
        _two_row_state(),
        pager=pager,
        blocked_total=7,
        first_blocked_skill_name="blocked-off-page",
        actions_disabled=True,
        source_summary_fresh=False,
    )
    app = _CanvasHost(state, trust_posture="ready")
    async with app.run_test() as pilot:
        assert str(pilot.app.query_one("#library-skills-header").renderable) == "Skills"
        assert not pilot.app.query("#library-skills-trust-header")
        assert pilot.app.query_one("#library-skill-row-code-review", Button).disabled
        assert pilot.app.query_one("#library-skills-page-previous", Button).disabled
        assert pilot.app.query_one("#library-skills-page-next", Button).disabled
        assert pilot.app.query_one("#library-skills-retry", Button)
        assert "refresh the page" in str(
            pilot.app.query_one("#library-skills-pager-status").renderable
        )


@pytest.mark.asyncio
async def test_skills_canvas_empty_state_renders_exact_copy_not_list():
    empty_state = SkillsListState(rows=(), count=0, sort="name")
    app = _CanvasHost(empty_state)
    async with app.run_test() as pilot:
        empty = pilot.app.query_one("#library-skills-empty")
        assert (
            str(empty.renderable)
            == "No skills yet — use Create ▸ New skill in the rail, or Import skill… above."
        )
        assert len(pilot.app.query(".library-skill-row")) == 0


@pytest.mark.asyncio
async def test_skills_canvas_empty_state_with_filter_shows_filter_copy():
    empty_state = SkillsListState(rows=(), count=0, sort="name")
    app = _CanvasHost(empty_state, filter_value="nope")
    async with app.run_test() as pilot:
        empty = pilot.app.query_one("#library-skills-empty")
        assert "match your filter" in str(empty.renderable)


# ---------------------------------------------------------------------------
# Adaptive trust header tests (Task 4): the list canvas's
# ``#library-skills-trust-header``/``#library-skills-trust-action``, driven
# by ``skill_trust_header_line`` (``library_skills_state.py``).
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_skills_list_renders_trust_header_setup():
    app = _CanvasHost(_two_row_state(), trust_posture="needs_setup")
    async with app.run_test() as pilot:
        header = pilot.app.query_one("#library-skills-trust-header", Static)
        # task-32363: the whole sentence, at the UI boundary. A substring
        # check on "isn't set up" survived reverting the explanation, so the
        # thing the task added had no integration coverage at all (Qodo
        # review of PR #2599, item 2).
        assert str(header.renderable) == (
            'Skill trust isn\'t set up, so every skill you added reads "needs review" '
            "— built-in skills don't need it. Set it up to review and use yours."
        )
        action = pilot.app.query_one("#library-skills-trust-action", Button)
        assert action.trust_action == "setup"


@pytest.mark.asyncio
async def test_skills_list_trust_header_hidden_when_ready_and_clean():
    """``_two_row_state`` has a blocked row (posture "ready" on it would
    render "review"), so this uses ``_two_row_state_no_blocked`` instead --
    the true "ready + clean" case: a quiet header with NO action button."""
    app = _CanvasHost(_two_row_state_no_blocked(), trust_posture="ready")
    async with app.run_test() as pilot:
        header = pilot.app.query_one("#library-skills-trust-header", Static)
        assert str(header.renderable) == "Skill trust: ready."
        assert not pilot.app.query("#library-skills-trust-action")


@pytest.mark.asyncio
async def test_skills_list_trust_header_shows_review_when_ready_with_blocked():
    """Companion to the clean case above: ``_two_row_state`` has one
    blocked row, so posture "ready" on it renders the "review" header with
    its action button -- proving ``blocked_count`` is actually threaded
    through from ``state.rows``, not hardcoded."""
    app = _CanvasHost(_two_row_state(), trust_posture="ready")
    async with app.run_test() as pilot:
        header = pilot.app.query_one("#library-skills-trust-header", Static)
        assert "1 skill" in str(header.renderable)
        action = pilot.app.query_one("#library-skills-trust-action", Button)
        assert action.trust_action == "review"


@pytest.mark.asyncio
async def test_skills_list_trust_header_hidden_when_posture_absent():
    app = _CanvasHost(_two_row_state(), trust_posture="")
    async with app.run_test() as pilot:
        assert not pilot.app.query("#library-skills-trust-header")
        assert not pilot.app.query("#library-skills-trust-action")


@pytest.mark.asyncio
async def test_skills_list_trust_header_hidden_when_zero_skills():
    """Spec's "don't nag" rule: with zero skills installed, the trust
    header (and its action button) stays hidden even for a posture that
    would otherwise render one -- there's nothing to review/trust yet."""
    empty_state = SkillsListState(rows=(), count=0, sort="name")
    app = _CanvasHost(empty_state, trust_posture="needs_setup")
    async with app.run_test() as pilot:
        assert not pilot.app.query("#library-skills-trust-header")
        assert not pilot.app.query("#library-skills-trust-action")


# ---------------------------------------------------------------------------
# Editor widget-only tests (Task 4): mounts LibrarySkillsListCanvas directly
# with mode="editor", mirroring test_library_prompts_canvas.py's own
# _compose_editor widget tests.
# ---------------------------------------------------------------------------


def _editor_state(
    *,
    name: str = "code-review",
    description: str = "Reviews a diff",
    argument_hint: str | None = "pr number",
    allowed_tools_csv: str = "git.diff",
    user_invocable: bool = True,
    disable_model_invocation: bool = False,
    context: str = "inline",
    model: str | None = None,
    body: str = "Review the diff.",
    supporting_files: tuple[SkillEditorSupportingFile, ...] = (
        SkillEditorSupportingFile(name="checklist.md", size=42),
    ),
    version: int | None = 3,
    trust_status: str = "trusted",
    trust_blocked: bool = False,
    trust_changed_files: tuple[str, ...] = (),
) -> SkillEditorState:
    return SkillEditorState(
        name=name,
        description=description,
        argument_hint=argument_hint,
        allowed_tools_csv=allowed_tools_csv,
        user_invocable=user_invocable,
        disable_model_invocation=disable_model_invocation,
        context=context,
        model=model,
        body=body,
        supporting_files=supporting_files,
        version=version,
        trust_status=trust_status,
        trust_blocked=trust_blocked,
        trust_changed_files=trust_changed_files,
    )


class _EditorHost(ConsolidatedCSSApp):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__()
        self._kwargs = kwargs

    def compose(self):
        yield LibrarySkillsListCanvas(id="library-skills-canvas", **self._kwargs)


class _ProductionEditorHost(_EditorHost):
    """Mount the isolated editor with the real application stylesheet stack."""

    CSS_PATH = [str(path) for path in APP_STYLESHEETS]


@pytest.mark.asyncio
async def test_skill_editor_basic_discloses_core_fields_and_hides_advanced_region():
    state = _editor_state(model="imported-model")
    app = _EditorHost(mode="editor", editor_state=state, editor_mode="basic")
    async with app.run_test() as pilot:
        assert pilot.app.query_one("#library-skill-name", Input).display is True
        assert pilot.app.query_one("#library-skill-description", Input).display is True
        assert pilot.app.query_one("#library-skill-body", TextArea).display is True
        assert pilot.app.query_one("#library-skill-user-invocable", Button).display
        assert pilot.app.query_one("#library-skill-disable-model", Button).display
        assert pilot.app.query_one("#library-skill-basic-fields").display is True
        assert pilot.app.query_one("#library-skill-advanced-fields").display is False
        assert pilot.app.query_one(
            "#library-skill-editor-mode", Button
        ).label.plain == ("Show advanced")


@pytest.mark.asyncio
async def test_skill_editor_advanced_discloses_runtime_and_bundle_metadata():
    state = _editor_state(model="imported-model")
    app = _EditorHost(mode="editor", editor_state=state, editor_mode="advanced")
    async with app.run_test() as pilot:
        assert pilot.app.query_one("#library-skill-basic-fields").display is False
        assert pilot.app.query_one("#library-skill-advanced-fields").display is True
        assert pilot.app.query_one("#library-skill-context", Button).display
        assert pilot.app.query_one("#library-skill-supporting", Static).display
        assert pilot.app.query_one("#library-skill-model", Input).value == (
            "imported-model"
        )
        assert pilot.app.query_one(
            "#library-skill-editor-mode", Button
        ).label.plain == ("Show basic")


@pytest.mark.asyncio
async def test_skill_editor_basic_hides_argument_hint_for_reference_only_skill():
    state = _editor_state(user_invocable=False, disable_model_invocation=True)
    app = _EditorHost(mode="editor", editor_state=state, editor_mode="basic")
    async with app.run_test() as pilot:
        assert pilot.app.query_one("#library-skill-argument-fields").display is False
        copy = pilot.app.query_one("#library-skill-invocation-copy", Static)
        assert str(copy.renderable) == (
            "Reference only — neither you nor the agent can invoke this Skill."
        )


@pytest.mark.asyncio
async def test_skill_editor_advanced_tool_picker_is_bounded_unique_and_lossless():
    catalog = tuple(f"tool-{index:02d}" for index in range(60))
    state = _editor_state(
        allowed_tools_csv="tool-02, mystery-tool, tool-02",
    )
    app = _EditorHost(
        mode="editor",
        editor_state=state,
        editor_mode="advanced",
        tool_catalog=catalog,
    )
    async with app.run_test() as pilot:
        pickers = pilot.app.query("#library-skill-tool-picker")
        assert len(pickers) == 1
        picker = pilot.app.query_one("#library-skill-tool-picker", SelectionList)
        assert picker.option_count == 61
        assert tuple(picker.selected) == ("tool-02", "mystery-tool")
        unknown = picker.get_option_at_index(60)
        assert unknown.disabled is True
        assert "unavailable" in str(unknown.prompt)
        captured = pilot.app.query_one("#library-skill-tool-captured", Static)
        assert str(captured.renderable) == "tool-02, mystery-tool, tool-02"
        descendant_count = len(tuple(pilot.app.walk_children()))
        canvas = pilot.app.query_one("#library-skills-canvas", LibrarySkillsListCanvas)
        canvas.set_tool_filter("tool-5")
        await pilot.pause()
        assert len(tuple(pilot.app.walk_children())) == descendant_count


@pytest.mark.parametrize("size", ((100, 30), (170, 48)))
@pytest.mark.asyncio
async def test_skill_editor_production_geometry_contains_basic_and_advanced_workflows(
    size,
):
    state = _editor_state(
        trust_status="quarantined_modified",
        trust_blocked=True,
        trust_changed_files=("SKILL.md",),
    )
    app = _ProductionEditorHost(
        mode="editor",
        editor_state=state,
        editor_mode="basic",
        dirty=True,
        tool_catalog=tuple(f"tool-{index:02d}" for index in range(60)),
    )
    async with app.run_test(size=size) as pilot:
        assert app.CSS_PATH == [str(path) for path in APP_STYLESHEETS]
        canvas = app.query_one("#library-skills-canvas", LibrarySkillsListCanvas)
        for selector in (
            "#library-skill-name",
            "#library-skill-description",
            "#library-skill-body",
            "#library-skill-save",
            "#library-skill-discard",
        ):
            widget = canvas.query_one(selector)
            widget.focus()
            widget.scroll_visible(animate=False)
            await pilot.pause()
            assert widget in app.screen._compositor.visible_widgets
            assert canvas.region.contains_region(widget.region)

        await canvas.set_editor_mode("advanced")
        await pilot.pause()
        picker = canvas.query_one("#library-skill-tool-picker", SelectionList)
        picker.focus()
        picker.scroll_visible(animate=False)
        await pilot.press("end")
        await pilot.pause()
        painted, _ = app.screen._compositor.get_widget_at(
            picker.region.x + 1, picker.region.y
        )
        assert painted is picker or picker in painted.ancestors_with_self
        assert 4 <= picker.region.height <= 10
        assert canvas.region.contains_region(picker.region)
        trust = canvas.query_one("#library-skill-trust-review", Button)
        trust.focus()
        trust.scroll_visible(animate=False)
        await pilot.pause()
        assert trust in app.screen._compositor.visible_widgets
        assert canvas.region.contains_region(trust.region)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "expected_labels"),
    (
        ({"is_create": True}, ("Save skill", "Cancel")),
        ({}, ("Back to list", "More actions")),
        ({"dirty": True}, ("Save changes", "Discard changes")),
        ({"conflict": True}, ("Reload",)),
        ({"confirming_delete": True}, ("Delete", "Cancel")),
    ),
)
async def test_skill_editor_lifecycle_exposes_only_valid_primary_actions(
    kwargs, expected_labels
):
    app = _EditorHost(mode="editor", editor_state=_editor_state(), **kwargs)
    async with app.run_test() as pilot:
        actions = pilot.app.query_one("#library-skill-lifecycle-actions")
        assert (
            tuple(
                button.label.plain for button in actions.query(Button) if button.display
            )
            == expected_labels
        )


@pytest.mark.asyncio
async def test_skill_editor_mutation_replaces_actions_with_progress_and_reason():
    app = _EditorHost(
        mode="editor",
        editor_state=_editor_state(),
        dirty=True,
        mutation_in_flight=True,
    )
    async with app.run_test() as pilot:
        assert not tuple(
            button
            for button in pilot.app.query_one("#library-skill-lifecycle-actions").query(
                Button
            )
            if button.display
        )
        assert (
            str(
                pilot.app.query_one(
                    "#library-skill-mutation-progress", Static
                ).renderable
            )
            == "Saving changes…"
        )
        assert (
            str(
                pilot.app.query_one("#library-skill-mutation-reason", Static).renderable
            )
            == "Editor actions are unavailable until saving finishes."
        )


@pytest.mark.asyncio
async def test_skill_lifecycle_patching_preserves_live_draft_widget_identity():
    app = _EditorHost(mode="editor", editor_state=_editor_state())
    async with app.run_test() as pilot:
        canvas = pilot.app.query_one("#library-skills-canvas", LibrarySkillsListCanvas)
        body = canvas.query_one("#library-skill-body", TextArea)
        body.insert("Draft: ", (0, 0))
        canvas.sync_lifecycle_actions(dirty=True)
        await pilot.pause()

        assert canvas.query_one("#library-skill-body", TextArea) is body
        assert body.text.startswith("Draft: ")
        assert canvas.query_one("#library-skill-save", Button).display
        assert canvas.query_one("#library-skill-discard", Button).display
        assert not canvas.query_one("#library-skill-back", Button).display


@pytest.mark.asyncio
async def test_skill_editor_healthy_trust_is_compact_until_details_are_requested():
    app = _EditorHost(
        mode="editor",
        editor_state=_editor_state(trust_status="trusted"),
        editor_mode="basic",
    )
    async with app.run_test() as pilot:
        assert pilot.app.query_one("#library-skill-trust-view-details", Button)
        assert not pilot.app.query("#library-skill-trust-review")
        assert not pilot.app.query("#library-skill-script-grant")


@pytest.mark.asyncio
async def test_skill_editor_actionable_trust_expands_automatically_in_basic():
    app = _EditorHost(
        mode="editor",
        editor_state=_editor_state(
            trust_status="quarantined_modified",
            trust_blocked=True,
            trust_changed_files=("SKILL.md",),
        ),
        editor_mode="basic",
    )
    async with app.run_test() as pilot:
        assert not pilot.app.query("#library-skill-trust-view-details")
        assert pilot.app.query_one("#library-skill-trust-review", Button)
        assert pilot.app.query_one("#library-skill-trust-review-files", Static)


@pytest.mark.asyncio
async def test_skill_editor_script_access_forces_trust_details_without_changing_mode():
    app = _EditorHost(
        mode="editor",
        editor_state=_editor_state(trust_status="trusted"),
        editor_mode="basic",
        script_access_granted=True,
    )
    async with app.run_test() as pilot:
        assert pilot.app.query_one("#library-skill-basic-fields").display is True
        assert pilot.app.query_one("#library-skill-trust-review", Button)
        assert pilot.app.query_one("#library-skill-script-grant", Static)


@pytest.mark.asyncio
async def test_skill_editor_mode_switch_preserves_textarea_identity_edit_and_undo():
    app = _EditorHost(
        mode="editor",
        editor_state=_editor_state(),
        editor_mode="basic",
    )
    async with app.run_test() as pilot:
        canvas = pilot.app.query_one("#library-skills-canvas", LibrarySkillsListCanvas)
        body = pilot.app.query_one("#library-skill-body", TextArea)
        original = body.text
        body.insert("Draft: ", (0, 0))
        body.focus()

        await canvas.set_editor_mode("advanced")
        assert pilot.app.query_one("#library-skill-body", TextArea) is body
        assert body.text == f"Draft: {original}"

        await canvas.set_editor_mode("basic")
        assert pilot.app.query_one("#library-skill-body", TextArea) is body
        body.undo()
        assert body.text == original


@pytest.mark.asyncio
async def test_skill_editor_mode_focus_fallback_honors_newer_user_focus():
    app = _EditorHost(
        mode="editor",
        editor_state=_editor_state(),
        editor_mode="basic",
        tool_catalog=("calculator",),
    )
    async with app.run_test(size=(100, 30)) as pilot:
        canvas = pilot.app.query_one("#library-skills-canvas", LibrarySkillsListCanvas)
        basic_toggle = canvas.query_one("#library-skill-user-invocable", Button)
        body = canvas.query_one("#library-skill-body", TextArea)
        basic_toggle.focus()

        switch = asyncio.create_task(canvas.set_editor_mode("advanced"))
        for _ in range(20):
            if canvas.query_one("#library-skill-advanced-fields").display:
                break
            await asyncio.sleep(0)
        body.focus()
        await switch
        await pilot.pause()
        assert body.has_focus

        tool_filter = canvas.query_one("#library-skill-tool-filter", Input)
        tool_filter.focus()
        await pilot.pause()
        await canvas.set_editor_mode("basic")
        await pilot.pause()
        assert canvas.query_one("#library-skill-editor-mode", Button).has_focus


@pytest.mark.asyncio
async def test_skill_editor_renders_all_field_ids_populated():
    state = _editor_state(model="imported-model")
    app = _EditorHost(
        mode="editor",
        editor_state=state,
        editor_mode="advanced",
        tool_catalog=("git.diff",),
    )
    async with app.run_test() as pilot:
        assert pilot.app.query_one("#library-skill-name", Input).value == "code-review"
        assert (
            pilot.app.query_one("#library-skill-description", Input).value
            == "Reviews a diff"
        )
        assert (
            pilot.app.query_one("#library-skill-argument-hint", Input).value
            == "pr number"
        )
        picker = pilot.app.query_one("#library-skill-tool-picker", SelectionList)
        assert tuple(picker.selected) == ("git.diff",)
        assert (
            str(pilot.app.query_one("#library-skill-tool-captured", Static).renderable)
            == "git.diff"
        )
        assert (
            pilot.app.query_one("#library-skill-model", Input).value == "imported-model"
        )
        assert pilot.app.query_one("#library-skill-model-hint", Static)
        model_hint = str(
            pilot.app.query_one("#library-skill-model-hint", Static).renderable
        )
        # task-2859 item 9: plain language, not internal-version talk --
        # a user has no "v1" to compare against.
        assert (
            model_hint
            == "Not used when running this skill — kept so saving doesn't lose the value."
        )
        assert "v1" not in model_hint
        assert "round-trip" not in model_hint
        body_area = pilot.app.query_one("#library-skill-body", TextArea)
        assert body_area.text == "Review the diff."
        supporting = str(
            pilot.app.query_one("#library-skill-supporting", Static).renderable
        )
        assert "checklist.md (42 bytes)" in supporting


@pytest.mark.asyncio
async def test_skill_editor_name_input_disabled_for_existing_skill_with_rename_hint():
    """Fix wave for the review Critical (rename corruption): an existing
    skill has no rename primitive to build on, so its Name Input must be
    disabled (not just visually discouraged) with a dim explanatory hint --
    ``is_create`` defaults to ``False``, matching every editor open via a
    real skill row (as opposed to the Create rail's "New skill" row,
    which passes ``is_create=True`` -- see the next test)."""
    state = _editor_state()
    app = _EditorHost(mode="editor", editor_state=state)
    async with app.run_test() as pilot:
        name_input = pilot.app.query_one("#library-skill-name", Input)
        assert name_input.disabled is True
        assert name_input.value == "code-review"
        hint = str(pilot.app.query_one("#library-skill-name-hint", Static).renderable)
        assert hint == "Rename isn't supported — create a new skill instead."


@pytest.mark.asyncio
async def test_skill_editor_name_input_editable_on_create_branch():
    """The create branch (Create rail's "New skill" row) is the only case
    where a Name is still being chosen -- so it must stay editable, with
    no rename hint shown."""
    state = _editor_state(name="")
    app = _EditorHost(mode="editor", editor_state=state, is_create=True)
    async with app.run_test() as pilot:
        name_input = pilot.app.query_one("#library-skill-name", Input)
        assert name_input.disabled is False
        assert len(pilot.app.query("#library-skill-name-hint")) == 0


@pytest.mark.asyncio
async def test_skill_editor_toggle_and_context_button_labels_reflect_state():
    state = _editor_state(
        user_invocable=False,
        disable_model_invocation=True,
        context="fork",
    )
    app = _EditorHost(mode="editor", editor_state=state)
    async with app.run_test() as pilot:
        user_button = pilot.app.query_one("#library-skill-user-invocable", Button)
        assert str(user_button.label) == skill_user_invocable_label(False)
        disable_button = pilot.app.query_one("#library-skill-disable-model", Button)
        assert str(disable_button.label) == skill_disable_model_label(True)
        context_button = pilot.app.query_one("#library-skill-context", Button)
        assert str(context_button.label) == skill_context_toggle_label("fork")


@pytest.mark.asyncio
async def test_skill_editor_warnings_static_shows_screen_computed_text():
    state = _editor_state()
    app = _EditorHost(mode="editor", editor_state=state, warnings="a warning line")
    async with app.run_test() as pilot:
        warnings = str(
            pilot.app.query_one("#library-skill-warnings", Static).renderable
        )
        assert warnings == "a warning line"


@pytest.mark.asyncio
async def test_skill_editor_clean_saved_mode_renders_navigation_actions_only():
    state = _editor_state()
    app = _EditorHost(mode="editor", editor_state=state)
    async with app.run_test() as pilot:
        assert pilot.app.query_one("#library-skill-back", Button).display
        assert pilot.app.query_one("#library-skill-more-actions", Button).display
        assert not pilot.app.query_one("#library-skill-save", Button).display
        assert not pilot.app.query_one("#library-skill-delete", Button).display
        assert not pilot.app.query_one("#library-skill-conflict-reload", Button).display
        assert pilot.app.query_one("#library-skill-save-status", Static).display


@pytest.mark.asyncio
async def test_skill_editor_conflict_mode_renders_reload_only():
    state = _editor_state()
    app = _EditorHost(mode="editor", editor_state=state, conflict=True)
    async with app.run_test() as pilot:
        assert pilot.app.query_one("#library-skill-conflict-reload", Button).display
        assert pilot.app.query_one("#library-skill-conflict-copy", Static).display
        assert not pilot.app.query_one("#library-skill-save", Button).display
        assert not pilot.app.query_one("#library-skill-delete", Button).display
        assert not pilot.app.query_one("#library-skill-save-status", Static).display


@pytest.mark.asyncio
async def test_skill_editor_trust_panel_shows_state_line_and_gates_buttons():
    state = _editor_state(
        trust_status="quarantined_modified",
        trust_blocked=True,
        trust_changed_files=("SKILL.md",),
    )
    app = _EditorHost(mode="editor", editor_state=state)
    async with app.run_test() as pilot:
        state_line = str(
            pilot.app.query_one("#library-skill-trust-state", Static).renderable
        )
        assert state_line == skill_trust_state_line(
            "quarantined_modified", ("SKILL.md",)
        )
        assert pilot.app.query_one("#library-skill-trust-state", Static).has_class(
            "library-skill-trust-state-blocked"
        )
        unlock_button = pilot.app.query_one("#library-skill-trust-unlock", Button)
        assert unlock_button.disabled is True
        review_button = pilot.app.query_one("#library-skill-trust-review", Button)
        assert review_button.disabled is False
        approve_button = pilot.app.query_one("#library-skill-trust-approve", Button)
        assert approve_button.disabled is True
        review_files = str(
            pilot.app.query_one("#library-skill-trust-review-files", Static).renderable
        )
        assert review_files == ""


@pytest.mark.asyncio
async def test_skill_editor_trust_panel_approve_enabled_with_active_review():
    state = _editor_state(trust_status="quarantined_modified", trust_blocked=True)
    app = _EditorHost(
        mode="editor",
        editor_state=state,
        active_review={"review_id": "r1", "changed_files": ["SKILL.md"]},
    )
    async with app.run_test() as pilot:
        approve_button = pilot.app.query_one("#library-skill-trust-approve", Button)
        assert approve_button.disabled is False
        review_files = str(
            pilot.app.query_one("#library-skill-trust-review-files", Static).renderable
        )
        assert review_files == "SKILL.md"


@pytest.mark.asyncio
async def test_skill_editor_trust_panel_shows_setup_state_when_uninitialized():
    """Fix wave (Skills Phase-1 gate, FIX 2): while
    ``trust_status == "trust_uninitialized"`` (a brand-new, never-
    bootstrapped trust store), the trust panel renders the first-run setup
    state -- an explanation line plus a single "Set up skill trust" action
    -- instead of a dead Unlock/Review/Approve row (Unlock only ever
    unlocks an EXISTING manifest, so it would never enable here)."""
    state = _editor_state(trust_status="trust_uninitialized", trust_blocked=True)
    app = _EditorHost(mode="editor", editor_state=state)
    async with app.run_test() as pilot:
        state_line = str(
            pilot.app.query_one("#library-skill-trust-state", Static).renderable
        )
        assert state_line == "Trust: not initialized"
        explanation = str(
            pilot.app.query_one(
                "#library-skill-trust-setup-explanation", Static
            ).renderable
        )
        assert explanation == _TRUST_SETUP_EXPLANATION_COPY
        setup_button = pilot.app.query_one("#library-skill-trust-setup", Button)
        assert setup_button.disabled is False
        assert len(pilot.app.query("#library-skill-trust-unlock")) == 0
        assert len(pilot.app.query("#library-skill-trust-review")) == 0
        assert len(pilot.app.query("#library-skill-trust-approve")) == 0
        assert len(pilot.app.query("#library-skill-trust-review-files")) == 0


@pytest.mark.asyncio
async def test_skill_editor_trust_panel_hides_setup_state_when_not_uninitialized():
    """The inverse of the setup-state test above: any OTHER trust status
    (trusted, locked, quarantined-*) must render the normal panel, never
    the first-run setup state."""
    state = _editor_state(trust_status="quarantined_modified", trust_blocked=True)
    app = _EditorHost(mode="editor", editor_state=state)
    async with app.run_test() as pilot:
        assert len(pilot.app.query("#library-skill-trust-setup")) == 0
        assert len(pilot.app.query("#library-skill-trust-setup-explanation")) == 0
        assert pilot.app.query_one("#library-skill-trust-unlock", Button)
        assert pilot.app.query_one("#library-skill-trust-review", Button)
        assert pilot.app.query_one("#library-skill-trust-approve", Button)


def test_skill_trust_needs_setup_predicate():
    assert skill_trust_needs_setup("trust_uninitialized") is True
    for other in (
        "trusted",
        "trust_locked",
        "quarantined_modified",
        "quarantined_added",
    ):
        assert skill_trust_needs_setup(other) is False


def test_skill_trust_state_line_appends_changed_files():
    assert skill_trust_state_line("trusted") == "Trust: trusted"
    line = skill_trust_state_line("quarantined_modified", ("SKILL.md", "notes.md"))
    assert line == "Trust: changed since trusted baseline (SKILL.md, notes.md)"


def test_skill_editor_warning_lines_shadow_and_needs_review():
    assert skill_editor_warning_lines(
        live_name="summarize",
        trust_status="trusted",
        trust_blocked=False,
    ) == (
        'Saving marks this skill "needs review" — re-approve it in the trust '
        "panel after saving.",
    )
    assert skill_editor_warning_lines(
        live_name="calculator",
        trust_status="quarantined_modified",
        trust_blocked=True,
    ) == (
        'Name shadows a built-in command/tool ("calculator") — it will not be '
        "invocable as /calculator or as an agent tool.",
    )
    assert (
        skill_editor_warning_lines(
            live_name="summarize",
            trust_status="quarantined_modified",
            trust_blocked=True,
        )
        == ()
    )


# ---------------------------------------------------------------------------
# Screen-wiring unit tests (direct-method style, mirrors
# test_library_prompts_canvas.py)
# ---------------------------------------------------------------------------


def _skills_browse_controller_stub(
    items: tuple[dict[str, Any], ...],
) -> SimpleNamespace:
    scope = SimpleNamespace(sort="name")
    pager = build_library_pager_display(
        applied_page=1,
        requested_page=1,
        page_size=20,
        row_count=len(items),
        total=len(items),
        freshness="fresh",
    )
    return SimpleNamespace(
        retained_items=items,
        visible_result=SimpleNamespace(scope=scope),
        pager=pager,
        blocked_total=sum(bool(item.get("trust_blocked")) for item in items),
        first_blocked_skill_name=next(
            (item["name"] for item in items if item.get("trust_blocked")),
            None,
        ),
        freshness="fresh",
        result=SimpleNamespace(status="ready"),
    )


def test_build_library_skills_state_reads_only_controller_page():
    fake = SimpleNamespace(
        _local_source_records={
            "skills": (
                3,
                {
                    "available_skills": [{"name": "must-not-leak"}],
                    "blocked_skills": [],
                },
            )
        },
        _library_skills_browse_controller=_skills_browse_controller_stub(
            (
                {"name": "code-review", "trust_blocked": False},
                {"name": "summarize", "trust_blocked": True},
            )
        ),
        # Task 3 cleanup: the screen's flat `_selected_skill_name` shim is
        # gone -- `_build_library_skills_state`'s body now reads
        # `self._skills_state.selected_skill_name`, so this fake nests it
        # under `_skills_state` (recipe §11's "unbound fake-self" retarget
        # precedent).
        _skills_state=SimpleNamespace(selected_skill_name=""),
    )
    state = LibraryScreen._build_library_skills_state(fake)
    assert state.count == 2
    assert [row.name for row in state.rows] == ["code-review", "summarize"]
    assert "must-not-leak" not in {row.name for row in state.rows}
    assert state.blocked_total == 1


def test_build_library_skills_state_tolerates_empty_controller_page():
    fake = SimpleNamespace(
        _local_source_records={"skills": (99, {"available_skills": []})},
        _library_skills_browse_controller=_skills_browse_controller_stub(()),
        _skills_state=SimpleNamespace(selected_skill_name=""),
    )
    state = LibraryScreen._build_library_skills_state(fake)
    assert state.rows == ()
    assert state.count == 0


def test_committed_mutation_marks_applied_page_stale_before_exact_refresh():
    screen = LibraryScreen(_build_test_app())
    scope = SkillBrowseScope(query="review", sort="status", page=2)
    applied = build_skill_browse_result(
        scope,
        {
            "skills": [{"name": "skill-020", "trust_blocked": False}],
            "count": 1,
            "total": 21,
            "limit": 20,
            "offset": 20,
            "blocked_total": 1,
            "first_blocked_skill_name": "blocked-off-page",
        },
    )
    controller = screen._library_skills_browse_controller
    controller.scope = scope
    controller.result = applied
    controller.applied_result = applied
    controller.retained_items = applied.items
    controller.freshness = "fresh"
    screen._library_selected_row_id = LIBRARY_ROW_BROWSE_SKILLS
    screen._skills_state.view = "list"
    requested: list[SkillBrowseScope] = []
    screen._request_library_skills_browse = lambda requested_scope: requested.append(
        requested_scope
    )

    screen._refresh_library_skills_after_committed_mutation()

    assert requested == [scope]
    assert controller.retained_items == applied.items
    assert controller.freshness == "stale"
    assert controller.pager.title_count is None
    assert controller.pager.previous_disabled is True
    assert controller.pager.next_disabled is True
    assert controller.pager.retry_visible is True


def test_handle_library_skills_sort_opens_the_choice_strip():
    """task-14902: the sort press no longer cycles -- it toggles the
    direct-pick strip open (and closed on a second press)."""
    calls = []
    fake = SimpleNamespace(
        # Task 3 cleanup: the screen's flat `_library_skills_<field>` shim
        # is gone -- `handle_library_skills_sort`'s body now reads
        # `self._skills_state.<field>`, so this fake nests its skills
        # fields under `_skills_state` (recipe §11's "unbound fake-self"
        # retarget precedent).
        _skills_state=SimpleNamespace(sort="name", sort_choices_visible=False),
        refresh=lambda recompose=False: calls.append(recompose),
        call_after_refresh=lambda *args, **kwargs: None,
        _focus_library_control=lambda selector: None,
        _focus_library_choice_strip_active=lambda selector, active: None,
    )
    event = SimpleNamespace(stop=lambda: None)
    LibraryScreen.handle_library_skills_sort(fake, event)
    assert fake._skills_state.sort == "name"
    assert fake._skills_state.sort_choices_visible is True
    assert calls == [True]
    LibraryScreen.handle_library_skills_sort(fake, event)
    assert fake._skills_state.sort_choices_visible is False


def test_handle_library_skills_sort_choice_applies_exact_value():
    requested = []
    fake = SimpleNamespace(
        _skills_state=SimpleNamespace(sort="name", sort_choices_visible=True),
        _library_skills_browse_controller=SimpleNamespace(
            mutation_refresh_scope=SkillBrowseScope(page=3)
        ),
        _request_library_skills_browse=lambda scope, focus_identity=None: (
            requested.append((scope, focus_identity))
        ),
        refresh=lambda recompose=False: None,
        call_after_refresh=lambda *args, **kwargs: None,
        _focus_library_control=lambda selector: None,
    )
    event = SimpleNamespace(
        stop=lambda: None,
        button=SimpleNamespace(choice_value="status"),
    )
    LibraryScreen.handle_library_skills_sort_choice(fake, event)
    assert fake._skills_state.sort == "status"
    assert fake._skills_state.sort_choices_visible is False
    assert requested == [
        (SkillBrowseScope(sort="status", page=1), "library-skills-sort")
    ]
    # An unknown payload closes the strip without mutating the sort.
    fake._skills_state.sort_choices_visible = True
    LibraryScreen.handle_library_skills_sort_choice(
        fake,
        SimpleNamespace(
            stop=lambda: None, button=SimpleNamespace(choice_value="bogus")
        ),
    )
    assert fake._skills_state.sort == "status"
    assert fake._skills_state.sort_choices_visible is False


def test_handle_library_skills_filter_submitted_sets_filter():
    requested = []
    fake = SimpleNamespace(
        _skills_state=SimpleNamespace(filter=""),
        _library_skills_browse_controller=SimpleNamespace(
            mutation_refresh_scope=SkillBrowseScope(page=3)
        ),
        _request_library_skills_browse=lambda scope, focus_identity=None: (
            requested.append((scope, focus_identity))
        ),
        _safe_text=LibraryScreen._safe_text,
    )
    event = SimpleNamespace(value="review", stop=lambda: None)
    LibraryScreen.handle_library_skills_filter(fake, event)
    assert fake._skills_state.filter == "review"
    assert requested == [
        (SkillBrowseScope(query="review", page=1), "library-skills-filter")
    ]


@pytest.mark.asyncio
async def test_handle_library_skill_row_opens_editor_and_records_selected_name():
    """Task 4 supersedes the recording-only shape ``handle_library_skill_row``
    had in Task 3: pressing a row now also switches into editor mode and
    kicks the detail-fetch worker (the full real-service open flow is
    covered end to end by ``Tests/Skills/test_skills_library_flow.py``;
    this direct-method test pins the SYNCHRONOUS side of the handler --
    state assignment + worker kickoff -- against a minimal fake ``self``)."""
    worker_calls = []
    reset_calls = []
    refresh_calls = []
    fake = SimpleNamespace(
        # Task 3 cleanup: the screen's flat `_selected_skill_name`/
        # `_library_skills_<field>` shims are gone --
        # `handle_library_skill_row`'s body now reads/writes
        # `self._skills_state.<field>`, so this fake nests them under
        # `_skills_state` (recipe §11's "unbound fake-self" retarget
        # precedent).
        _skills_state=SimpleNamespace(selected_skill_name="", view="list"),
        _library_selected_row_id="",
        _flush_library_skill_save=AsyncMock(return_value=True),
        _reset_library_skill_editor_state=lambda: reset_calls.append(True),
        # ``run_worker``'s first positional arg is evaluated eagerly (it's
        # the coroutine-producing call itself), so this needs a real (but
        # inert) callable rather than a bare attribute -- returning ``None``
        # is fine since the fake ``run_worker`` below never awaits it.
        _refresh_library_skill_detail=lambda name: None,
        run_worker=lambda coro, **kwargs: worker_calls.append(kwargs),
        refresh=lambda recompose=False: refresh_calls.append(recompose),
    )
    button = SimpleNamespace(skill_name="code-review")
    event = SimpleNamespace(stop=lambda: None, button=button)
    await LibraryScreen.handle_library_skill_row(fake, event)
    assert fake._skills_state.selected_skill_name == "code-review"
    assert fake._library_selected_row_id == LIBRARY_ROW_BROWSE_SKILLS
    assert fake._skills_state.view == "editor"
    assert reset_calls == [True]
    assert worker_calls and worker_calls[0]["group"] == "library_skill_detail"
    assert refresh_calls == [True]


@pytest.mark.asyncio
async def test_handle_library_skill_row_vetoed_while_dirty():
    """Mirrors ``handle_library_prompt_row``'s dirty veto: switching rows
    while the currently-open skill is dirty must NOT reset state or open a
    new fetch."""
    veto_notices: list[bool] = []
    fake = SimpleNamespace(
        _skills_state=SimpleNamespace(
            selected_skill_name="already-open", view="editor"
        ),
        _library_selected_row_id=LIBRARY_ROW_BROWSE_SKILLS,
        _flush_library_skill_save=AsyncMock(return_value=False),
        # task-449: the veto is no longer silent -- the handler reports it.
        _notify_skill_dirty_veto=lambda: veto_notices.append(True),
    )
    button = SimpleNamespace(skill_name="code-review")
    event = SimpleNamespace(stop=lambda: None, button=button)
    await LibraryScreen.handle_library_skill_row(fake, event)
    assert fake._skills_state.selected_skill_name == "already-open"
    assert veto_notices == [True]


# ---------------------------------------------------------------------------
# Real end-to-end integration test
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_library_shell_skills_row_press_renders_list_canvas():
    """Pressing the Skills rail row -- with a fake service exposing
    ``get_context`` (both available and blocked populations) -- renders
    ``LibrarySkillsListCanvas`` with a row button per fetched skill,
    replacing the old placeholder-empty canvas fallback."""
    app = _build_test_app()
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = _FakeSkillsScopeService(
        available=[{"name": "code-review", "description": "Reviews a diff"}],
        blocked=[{"name": "summarize", "description": "Summarizes text"}],
    )
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-skills").press()
        await pilot.pause()
        await pilot.pause()

        assert screen._library_selected_row_id == LIBRARY_ROW_BROWSE_SKILLS
        canvas = screen.query_one("#library-skills-canvas", LibrarySkillsListCanvas)
        assert canvas is not None
        trusted_row = screen.query_one("#library-skill-row-code-review", Button)
        blocked_row = screen.query_one("#library-skill-row-summarize", Button)
        assert not trusted_row.has_class("library-skill-row-blocked")
        assert blocked_row.has_class("library-skill-row-blocked")


@pytest.mark.asyncio
async def test_library_shell_skills_row_press_selects_row():
    """Pressing a skill row selects it (recording-only for now -- the
    in-canvas editor lands in a later task)."""
    app = _build_test_app()
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = _FakeSkillsScopeService(
        available=[{"name": "code-review"}],
    )
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-skills").press()
        await pilot.pause()
        await pilot.pause()

        screen.query_one("#library-skill-row-code-review", Button).press()
        await pilot.pause()

        assert screen._skills_state.selected_skill_name == "code-review"


@pytest.mark.asyncio
async def test_library_shell_skills_sort_strip_picks_and_recomposes():
    """task-14902: pressing Sort opens the direct-pick strip; picking a
    value applies it and recomposes (the per-press cycle retired)."""
    app = _build_test_app()
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = _FakeSkillsScopeService(
        available=[{"name": "code-review"}],
        blocked=[{"name": "summarize"}],
    )
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-skills").press()
        await pilot.pause()
        await pilot.pause()

        assert screen._skills_state.sort == "name"
        screen.query_one("#library-skills-sort", Button).press()
        await pilot.pause()
        await pilot.pause()

        assert screen._skills_state.sort == "name"
        screen.query_one("#library-skills-sort-status", Button).press()
        await pilot.pause()
        await pilot.pause()

        assert screen._skills_state.sort == "status"
        sort_button = screen.query_one("#library-skills-sort", Button)
        assert "Status" in str(sort_button.label)


@pytest.mark.asyncio
async def test_library_shell_skills_filter_submitted_rebuilds_state():
    app = _build_test_app()
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = _FakeSkillsScopeService(
        available=[{"name": "code-review"}, {"name": "translate"}],
    )
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-skills").press()
        await pilot.pause()
        await pilot.pause()

        filter_input = screen.query_one("#library-skills-filter", Input)
        filter_input.value = "review"
        filter_input.focus()
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        await pilot.pause()

        assert screen._skills_state.filter == "review"


@pytest.mark.parametrize("size", ((100, 30), (170, 48)))
@pytest.mark.asyncio
async def test_library_skills_45_item_pager_is_visible_and_reaches_middle_page(
    size,
):
    app = _build_test_app()
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = _FakeSkillsScopeService(
        available=[
            {"name": f"skill-{index:03d}", "description": f"Skill {index}"}
            for index in range(45)
        ]
    )
    host = LibraryHarness(app)

    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-skills").press()
        await _wait_for_condition(
            pilot,
            lambda: (
                len(screen.query(".library-skill-row")) == 20
                and screen.query_one("#library-skills-pager").region.height > 0
            ),
            message="Skills page 1 rows and pager did not settle",
        )

        pager = screen.query_one("#library-skills-pager")
        assert len(screen.query(".library-skill-row")) == 20
        assert pager.region.height > 0
        assert pager.region.bottom <= screen.region.bottom
        assert "1-20 of 45" in str(
            screen.query_one("#library-skills-range", Static).renderable
        )

        screen.query_one("#library-skills-page-next", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: (
                "Page 2 of 3"
                in str(screen.query_one("#library-skills-range", Static).renderable)
                and bool(screen.query("#library-skill-row-skill-020"))
                and screen._library_skills_browse_controller.freshness == "fresh"
                and not screen.query_one("#library-skills-page-next", Button).disabled
                and screen.query_one("#library-skills-page-next", Button).region.height > 0
            ),
            message="Skills page 2 did not settle",
        )
        assert screen.query_one("#library-skill-row-skill-020", Button)
        assert not screen.query("#library-skill-row-skill-000")
        assert "21-40 of 45" in str(
            screen.query_one("#library-skills-range", Static).renderable
        )
        await pilot.pause()

        screen.query_one("#library-skills-page-next", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: (
                "Page 3 of 3"
                in str(screen.query_one("#library-skills-range", Static).renderable)
                and bool(screen.query("#library-skill-row-skill-040"))
            ),
            message="Skills page 3 did not settle",
        )
        assert screen.query_one("#library-skill-row-skill-040", Button)
        assert len(screen.query(".library-skill-row")) == 5
        assert "41-45 of 45" in str(
            screen.query_one("#library-skills-range", Static).renderable
        )
        assert screen.query_one("#library-skills-page-next", Button).disabled


# ---------------------------------------------------------------------------
# Library decomposition wave-4 task 1 (skills state PR): characterization
# spot-check pins. `handle_library_skills_page_previous` had NO `.press()`
# coverage anywhere across Tests/UI, Tests/Library, Tests/Live, and
# Tests/Skills before this pin -- the two existing widget-only references to
# `#library-skills-page-previous` (above, `test_skills_canvas_page_two_of_two...`
# and `test_skills_canvas_stale_page_hides_totals_and_disables_actions`) only
# ever assert its `disabled` state on a hand-built `SkillsListState`, never
# press it against a real, fully-mounted `LibraryScreen`. This pin reuses
# the 45-item real-service setup immediately above (already exercises
# `handle_library_skills_page_next` genuinely) one page further back.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_library_skills_page_previous_returns_to_the_prior_exact_page():
    app = _build_test_app()
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = _FakeSkillsScopeService(
        available=[
            {"name": f"skill-{index:03d}", "description": f"Skill {index}"}
            for index in range(45)
        ]
    )
    host = LibraryHarness(app)

    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-skills").press()
        for _ in range(12):
            await pilot.pause()
            if len(screen.query(".library-skill-row")) == 20:
                break

        screen.query_one("#library-skills-page-next", Button).press()
        for _ in range(12):
            await pilot.pause()
            if "Page 2 of 3" in str(
                screen.query_one("#library-skills-range", Static).renderable
            ):
                break
        assert "21-40 of 45" in str(
            screen.query_one("#library-skills-range", Static).renderable
        )

        screen.query_one("#library-skills-page-previous", Button).press()
        for _ in range(12):
            await pilot.pause()
            if "Page 1 of 3" in str(
                screen.query_one("#library-skills-range", Static).renderable
            ):
                break
        assert screen.query_one("#library-skill-row-skill-000", Button)
        assert not screen.query("#library-skill-row-skill-020")
        assert "1-20 of 45" in str(
            screen.query_one("#library-skills-range", Static).renderable
        )
        assert screen.query_one("#library-skills-page-previous", Button).disabled


class _DelayedSkillsScopeService(_FakeSkillsScopeService):
    """Every `list_skills` call sleeps `delay` seconds before delegating.

    A bounded delay (never an indefinite wait -- avoids any risk of
    deadlocking the harness) that separates the SYNCHRONOUS "loading"-round
    settlement (and its own `queue_after_recompose`-scheduled focus
    restore) from the async "ready" round's own near-simultaneous resync.
    Against a near-instant fake service the two rounds' own focus-restore
    callbacks race -- confirmed directly: `_sync_library_skills_browse_
    result` runs FOUR times for one `focus_identity=None` refresh (an
    initial pair from earlier route-navigation settling, then a "loading"
    round that correctly derives `focus_identity="library-skills-filter"`
    from the live read, immediately followed -- same event-loop turn, no
    real service latency -- by a "ready" round that observes NOTHING
    focused yet, since the loading round's own queued restore hasn't run,
    and so re-derives `focus_identity=None`). `_sync_library_canvas`'s
    `queue_after_recompose` holds only one pending callback per host;
    the ready round's own resync overwrites the loading round's
    still-pending, CORRECT restore before it ever fires -- a genuine,
    pre-existing race in the production code, unrelated to whether
    `focused` is bound, that a delay-free test flakily/deterministically
    trips on regardless of which side of this pin's own fix it runs
    against.
    """

    def __init__(self, *, available, blocked=(), delay: float = 0.2):
        super().__init__(available=available, blocked=blocked)
        self._delay = delay

    async def list_skills(self, **kwargs):
        await asyncio.sleep(self._delay)
        return await super().list_skills(**kwargs)


class _FailOnceSkillsScopeService(_FakeSkillsScopeService):
    """Raises on the FIRST `list_skills` call, then delegates to the real
    fake for every call after -- mirrors `_RecoveringLibraryNoteDetailService`
    in `Tests/UI/test_library_shell.py` (same "fail once, then recover"
    shape for a retry pin)."""

    def __init__(self, *, available, blocked=()):
        super().__init__(available=available, blocked=blocked)
        self.failures_remaining = 1

    async def list_skills(self, **kwargs):
        if self.failures_remaining:
            self.failures_remaining -= 1
            raise RuntimeError("temporary skills list outage")
        return await super().list_skills(**kwargs)


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_library_skills_retry_recovers_transient_list_failure():
    """`handle_library_skills_retry` had ZERO coverage anywhere in the four
    test roots before this pin -- the one existing widget-only reference to
    `#library-skills-retry` (`test_skills_canvas_stale_page_hides_totals_
    and_disables_actions` above) only asserts the button exists on a
    hand-built `SkillsListState`, never presses it against a real screen."""
    app = _build_test_app()
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = _FailOnceSkillsScopeService(
        available=[{"name": "code-review", "description": "Reviews a diff"}]
    )
    host = LibraryHarness(app)

    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-skills").press()
        retry_button = None
        for _ in range(30):
            await pilot.pause()
            matches = list(screen.query("#library-skills-retry"))
            if matches:
                retry_button = matches[0]
                break
        assert isinstance(retry_button, Button)

        status = str(screen.query_one("#library-skills-pager-status", Static).content)
        assert "Couldn't load Skills. Check the local Library and retry." in status
        assert "temporary skills list outage" not in status
        assert not screen.query(".library-skill-row")
        assert host.seen_routes == []

        retry_button.press()
        for _ in range(30):
            await pilot.pause()
            if screen.query("#library-skill-row-code-review"):
                break
        assert screen.query_one("#library-skill-row-code-review", Button)
        assert not screen.query("#library-skills-retry")
        assert _active_library_screen(host) is screen
        assert host.seen_routes == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("width", "items_open", "items_width", "reader_width_positive"),
    # ADR-086 / TASK-32200 restored five-cell grips. At 89 cols (< 90), LIB-02
    # hands the empty stage to Items (79 cols, reader_width=0); at 90 cols both
    # grips (10), the 32-cell list, and the 48-cell reader fit side-by-side.
    [(89, True, 79, False), (90, True, 32, True)],
)
async def test_library_skills_items_priority_floor_moves_with_the_grip_width(
    width: int,
    items_open: bool,
    items_width: int,
    reader_width_positive: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    app = _build_test_app()
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = _FakeSkillsScopeService(
        available=[
            {"name": f"skill-{index:03d}", "description": f"Skill {index}"}
            for index in range(45)
        ]
    )
    host = LibraryHarness(app)

    async with host.run_test(size=(width, 24)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        monkeypatch.setattr(
            screen,
            "_persist_library_reader_preference",
            AsyncMock(),
        )
        screen.query_one("#library-row-browse-skills").press()

        def _painted() -> bool:
            # task-31953: anchor on the PAINTED Items width, not on
            # `effective_layout.reader_width` alone -- the layout field lands
            # a frame before the shell re-lays out its panes, so breaking on
            # it read `items.region.width == 0` about one run in nine.
            found = screen.query("#library-skills-reader-shell")
            if not found:
                return False
            candidate = found.first()
            return bool(
                (
                    candidate.effective_layout.reader_width > 0
                    if reader_width_positive
                    else candidate.effective_layout.reader_width == 0
                )
                and candidate.items.region.width == items_width
            )

        await _wait_for_condition(
            pilot,
            _painted,
            message="Skills reader shell never painted the expected Items width.",
        )
        shell = screen.query_one("#library-skills-reader-shell")

        assert shell.region.width == width
        assert shell.effective_layout.items_open is items_open
        assert shell.effective_layout.items_width == items_width
        assert shell.items.region.width == items_width
        if reader_width_positive:
            assert shell.effective_layout.reader_width >= 48
        else:
            assert shell.effective_layout.reader_width == 0


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_library_skills_manual_items_priority_survives_compact_layout_sync(
    monkeypatch: pytest.MonkeyPatch,
):
    """An explicit 80-column Items expansion must outlive ordinary refreshes."""
    app = _build_test_app()
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = _FakeSkillsScopeService(
        available=[
            {"name": f"skill-{index:03d}", "description": f"Skill {index}"}
            for index in range(45)
        ]
    )
    host = LibraryHarness(app)

    async with host.run_test(size=(80, 24)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        monkeypatch.setattr(
            screen,
            "_persist_library_reader_preference",
            AsyncMock(),
        )
        screen.query_one("#library-row-browse-skills").press()
        for _ in range(100):
            await pilot.pause(0.01)
            if len(screen.query(".library-skill-row")) == 20:
                break

        shell = screen.query_one("#library-skills-reader-shell")
        await _wait_for_condition(
            pilot,
            lambda: (
                shell.region.width == 80
                and (
                    shell.effective_layout.items_width
                    + shell.effective_layout.reader_width
                    > 0
                )
                and screen.query_one("#library-skills-items-grip").region.width == 5
            ),
            message="Compact Skills grip did not finish layout",
        )
        # LIB-02: at 80x24 with no skill open, Items owns the full stage.
        await pilot.pause()
        assert shell.effective_layout.items_open
        assert screen.query_one("#library-skills-pager").region.height > 0
        # Toggle Items closed then manually re-open to verify manual priority survives sync.
        screen.query_one("#library-skills-items-grip", Button).press()
        await pilot.pause()
        assert not shell.effective_layout.items_open
        screen.query_one("#library-skills-items-grip", Button).press()
        await pilot.pause()
        assert shell.effective_layout.items_open
        assert screen.query_one("#library-skills-pager").region.height > 0

        screen._sync_library_skills_reader_layout_from_shell()
        await pilot.pause()

        assert shell.effective_layout.items_open
        assert screen.query_one("#library-skills-pager").region.height > 0


@pytest.mark.asyncio
async def test_library_skills_filter_focus_survives_loading_ready_recompose():
    app = _build_test_app()
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = _FakeSkillsScopeService(
        available=[
            {"name": f"skill-{index:03d}", "description": f"Skill {index}"}
            for index in range(45)
        ]
    )
    host = LibraryHarness(app)

    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-skills").press()
        for _ in range(100):
            await pilot.pause(0.01)
            if len(screen.query(".library-skill-row")) == 20:
                break

        filter_input = screen.query_one("#library-skills-filter", Input)
        for _ in range(100):
            filter_input = screen.query_one("#library-skills-filter", Input)
            filter_input.value = "Skill 4"
            filter_input.focus()
            await pilot.pause(0.01)
            if filter_input.is_mounted and filter_input.has_focus:
                break
        assert filter_input.has_focus
        await pilot.press("enter")
        for _ in range(100):
            await pilot.pause(0.01)
            if "1-6 of 6" in str(
                screen.query_one("#library-skills-range", Static).renderable
            ):
                break

        for _ in range(100):
            current_filter = screen.query_one("#library-skills-filter", Input)
            if current_filter.has_focus:
                break
            await pilot.pause(0.01)
        assert current_filter.has_focus


@pytest.mark.asyncio
async def test_committed_mutation_refresh_with_no_focus_identity_restores_live_focus():
    """`_refresh_library_skills_after_committed_mutation` never passes an
    explicit `focus_identity` -- unlike `test_library_skills_filter_focus_
    survives_loading_ready_recompose` above (which exercises `handle_
    library_skills_filter`'s EXPLICIT `focus_identity=LIBRARY_SKILLS_
    FILTER_ID`, immune to this pin's own finding regardless of whether the
    live read works), this path can only recover focus through `_sync_
    library_skills_browse_result`'s own LIVE read of the currently-focused
    widget (`focused = getattr(self, "focused", None)`). `LibrarySkills
    Controller` had no `focused` property bound -- the `getattr` default
    silently returned `None` on every call, so a committed-mutation
    refresh (the delete/save/trust-reset completion path, and the
    rail-switch/`restore_state` call sites on the screen) permanently
    dropped whatever the user was focused on.

    NOT a bare `.has_focus` check: Textual mounts the rebuilt canvas's
    OWN first focusable descendant (this same filter Input, positionally)
    on its own -- confirmed empirically, `.has_focus` alone stayed True
    regardless of whether `focused` was bound, an unrelated, generic
    Textual behaviour this pin must not accidentally ride. The
    discriminating signal is instead a spy on `screen.query_one`: `_sync_
    library_skills_browse_result`'s own `restore_focus()` closure only
    ever calls `self.query_one(f"#{focus_identity}", Widget)` when
    `focus_identity` is truthy -- i.e. only when the live read resolved a
    focused `library-skills-*` control -- so observing that exact call is
    a direct trace of the CODE PATH, immune to Textual's own independent
    default-focus fallback landing on the same widget by coincidence.

    Uses `_DelayedSkillsScopeService` (see its own docstring) so the
    "loading" round's own queued restore is checked in isolation from the
    "ready" round's own near-simultaneous, callback-clobbering resync.
    """
    app = _build_test_app()
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = _DelayedSkillsScopeService(
        available=[
            {"name": f"skill-{index:03d}", "description": f"Skill {index}"}
            for index in range(45)
        ],
        delay=0.2,
    )
    host = LibraryHarness(app)

    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-skills").press()
        for _ in range(200):
            await pilot.pause(0.01)
            if len(screen.query(".library-skill-row")) == 20:
                break

        # Focus a `library-skills-*` control WITHOUT going through any
        # handler that would set an explicit `focus_identity` (typing or
        # submitting the filter would route through `handle_library_
        # skills_filter`, defeating the point of this pin).
        filter_input = None
        for _ in range(100):
            filter_input = screen.query_one("#library-skills-filter", Input)
            filter_input.focus()
            await pilot.pause(0.01)
            if filter_input.is_mounted and filter_input.has_focus:
                break
        assert filter_input.has_focus

        real_query_one = type(screen).query_one
        queried_selectors: list[str] = []

        def spying_query_one(self_screen, selector, *args, **kwargs):
            if isinstance(selector, str):
                queried_selectors.append(selector)
            return real_query_one(self_screen, selector, *args, **kwargs)

        screen.query_one = spying_query_one.__get__(screen, type(screen))

        # The committed-mutation refresh path itself: no `focus_identity`
        # anywhere in this call chain (mirrors this controller's own
        # delete/save/trust-reset completion callers, and the screen's
        # `restore_state`/`_select_library_rail_row_after_source_
        # admission` call sites). The "ready" round's own `list_skills`
        # call is held open by the delay, so only the "loading" round's
        # own synchronous settlement + queued restore is observed here.
        screen._refresh_library_skills_after_committed_mutation()

        for _ in range(10):
            await pilot.pause(0.01)
            if "#library-skills-filter" in queried_selectors:
                break

        del screen.query_one

        assert "#library-skills-filter" in queried_selectors, (
            "restore_focus() never queried '#library-skills-filter' after "
            "a focus_identity=None committed-mutation refresh -- the live "
            "read of the currently-focused widget did not resolve it, "
            "meaning `focused` is likely unbound on LibrarySkillsController "
            "again"
        )


_TAB_BAR_CLICK_BUG_SKILL_CONTENT = (
    "---\ndescription: Summarize notes\n---\n# Summarize\nSummarize body text.\n"
)


@pytest.mark.asyncio
async def test_opening_skill_editor_does_not_break_tab_bar_click_activation(tmp_path):
    """Regression lock for the Phase-2 gate's tab-bar-click finding.

    Root cause: ``Widget.recompose()`` (what ``self.refresh(recompose=True)``
    schedules) unconditionally removes and remounts every child of the
    screen. If ``App.mouse_captured`` happens to reference one of those
    children -- e.g. an ``Input`` mid click/selection whose ``MouseUp``
    hasn't arrived yet (plausible over textual-serve's websocket transport,
    where down/up travel as independently-timed messages) -- ``Input`` has
    no ``_on_hide`` handler to release the mouse on removal, unlike
    ``TextArea``/``ScrollBar`` (Textual's other two mouse-capturing
    widgets), which both do. ``mouse_captured`` is then left referencing a
    removed widget FOREVER: every subsequent mouse event anywhere in the
    app -- routed through ``Screen._forward_event``/``_handle_mouse_move``,
    both of which special-case ``if self.app.mouse_captured: ...
    self.find_widget(widget)`` -- hits ``NoWidget`` and is silently
    swallowed, permanently breaking click dispatch app-wide (including the
    top nav bar's own buttons). The Library skills detail editor is a
    reachable trigger: opening it recomposes the screen (list -> "Loading
    skill..." -> full editor), and any Input on the canvas a user's mouse
    is mid-interacting with when that fires can leak the capture.

    Fixed in ``BaseAppScreen.refresh`` (``tldw_chatbook/UI/Navigation/
    base_app_screen.py``): release any active mouse capture BEFORE a
    recompose, mirroring the same defensive ``capture_mouse(None)`` call
    Textual's own ``push_screen``/``switch_screen``/``_replace_screen``
    already make before swapping screens -- this same-screen content
    recompose path never had that protection.

    This test drives the REAL production path end to end: a real
    ``LocalSkillsService``/``SkillsScopeService``, a real skill row click to
    open the in-canvas editor, a simulated in-flight ``MouseDown`` on the
    Description ``Input`` (capturing the mouse) with no matching
    ``MouseUp``, an ordinary "Back to list" click (recomposing the canvas
    away from under it), and then a real click on the top nav bar's Console
    button -- which must still dispatch. A focused-widget Enter keypress
    (an entirely different, mouse-capture-oblivious dispatch path) is
    asserted too, confirming keyboard activation was never at risk either
    way.
    """
    local_service = LocalSkillsService(
        store_dir=tmp_path,
        trust_service=None,
        allow_untrusted_without_trust_service=True,
        policy_enforcer=None,
    )
    await local_service.create_skill(
        name="summarize-notes", content=_TAB_BAR_CLICK_BUG_SKILL_CONTENT
    )
    service = SkillsScopeService(
        local_service=local_service, server_service=None, policy_enforcer=None
    )

    app = _build_test_app()
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = service
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-skills").press()
        await pilot.pause()
        await pilot.pause()

        screen.query_one("#library-skill-row-summarize-notes", Button).press()
        for _ in range(150):
            if screen._skills_state.detail is not None:
                break
            await pilot.pause(0.02)
        await pilot.pause()
        assert screen._skills_state.view == "editor"
        screen.query_one("#library-skill-mode-edit", Button).press()
        await pilot.pause()

        # Simulate a user starting a click/selection gesture in the
        # Description Input -- MouseDown captures the mouse -- whose
        # MouseUp never arrives before the screen recomposes.
        description_input = screen.query_one("#library-skill-description", Input)
        message_arguments = _get_mouse_message_arguments(
            description_input, (1, 0), button=1
        )
        host.screen._forward_event(events.MouseDown(**message_arguments))
        await pilot.pause()
        assert host.app.mouse_captured is description_input

        # An ordinary "Back to list" click recomposes the canvas, removing
        # the Description Input (and every other editor widget) entirely.
        screen.query_one("#library-skill-back", Button).press()
        await pilot.pause()
        await pilot.pause()
        assert screen._skills_state.view == "list"

        # THE FIX: mouse capture must have been released before that
        # recompose, not left dangling on the now-removed Input.
        assert host.app.mouse_captured is None

        # A real click on the top nav bar's Console button must still work.
        nav_button = screen.query_one("#nav-console", Button)
        await pilot.click(nav_button)
        await pilot.pause()
        await pilot.pause()
        assert "chat" in host.seen_routes

        # Keyboard activation (an entirely separate, mouse-capture-oblivious
        # dispatch path) was never at risk, but is asserted for completeness.
        host.seen_routes.clear()
        nav_button_2 = screen.query_one("#nav-personas", Button)
        nav_button_2.focus()
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        await pilot.pause()
        assert "personas" in host.seen_routes


# ---------------------------------------------------------------------------
# Task 8 (skills-script-execution): the interactive "Revoke script access"
# path. Task 7 shipped the grant line + Revoke button but left the
# interactive wiring (button press -> real screen handler -> trust service
# -> panel patch), the disabled-state toggle, and the async staleness guard
# entirely untested -- ``Tests/Library`` has no Pilot/``App.run_test()``
# harness, but this file does. Revoke is the user's ONLY way to withdraw a
# skill's standing script-execution permission, so a silently-broken wire-up
# here would break a real security control while every other test kept
# passing.
#
# The skill itself, its detail fetch, and the button/handler wiring are all
# REAL -- mirrors ``test_opening_skill_editor_does_not_break_tab_bar_click_
# activation`` above (same ``LocalSkillsService``/``SkillsScopeService``
# construction). Only ``app_instance.local_skill_trust_service`` is a small
# controllable fake exposing exactly the two methods the trust panel calls
# (``script_execution_granted``/``revoke_script_execution``), matching this
# file's own established convention for trust-service stand-ins (see
# ``_MismatchService`` above) -- the persistence semantics of a REAL grant
# (digest-pinned, invalidated by content changes) are already covered by
# ``Tests/Skills/test_skill_script_grants.py``; what is untested until now
# is purely the UI wiring.
# ---------------------------------------------------------------------------


class _FakeScriptGrantTrustService:
    """Controllable stand-in for the two ``SkillTrustService`` methods the
    trust panel's script-grant line/button actually call.

    Mirrors the real service's signatures exactly (``script_execution_
    granted(name) -> bool`` / ``revoke_script_execution(name) -> None``),
    so a signature drift in production would break this fake's call sites
    too, rather than silently keep passing.
    """

    def __init__(self, *, granted: bool) -> None:
        self._granted = granted
        self.granted_calls: list[str] = []
        self.revoke_calls: list[str] = []

    def script_execution_granted(self, skill_name: str) -> bool:
        self.granted_calls.append(skill_name)
        return self._granted

    def revoke_script_execution(self, skill_name: str) -> None:
        self.revoke_calls.append(skill_name)
        self._granted = False


async def _open_real_skill_editor(host, pilot, skill_name: str) -> LibraryScreen:
    """Drive the real "browse skills -> open row" path and wait for the
    detail fetch to land.

    Args:
        host: The running ``LibraryHarness``.
        pilot: The active ``Pilot``.
        skill_name: The skill row to open (its DOM id suffix).

    Returns:
        The active ``LibraryScreen``, with the editor already open.
    """
    screen = _active_library_screen(host)
    await _wait_for_library_shell(screen, pilot)
    screen.query_one("#library-row-browse-skills").press()
    await pilot.pause()
    await pilot.pause()
    screen.query_one(f"#library-skill-row-{skill_name}", Button).press()
    for _ in range(150):
        if screen._skills_state.detail is not None:
            break
        await pilot.pause(0.02)
    await pilot.pause()
    assert screen._skills_state.view == "editor"
    screen.query_one("#library-skill-mode-edit", Button).press()
    await pilot.pause()
    return screen


@pytest.mark.asyncio
async def test_missing_trust_service_snapshot_preserves_open_skill_draft(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing posture service must not rebuild live editor fields."""
    local_service = LocalSkillsService(
        store_dir=tmp_path,
        trust_service=None,
        allow_untrusted_without_trust_service=True,
        policy_enforcer=None,
    )
    await local_service.create_skill(
        name="draft-demo",
        content=("---\nname: draft-demo\ndescription: Saved copy\n---\nDo the work."),
    )
    app = _build_test_app()
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.prompt_scope_service = object()
    app.study_scope_service = object()
    app.study_quiz_scope_service = object()
    app.skills_scope_service = SkillsScopeService(
        local_service=local_service,
        server_service=None,
        policy_enforcer=None,
    )
    # TldwCli lazily constructs this service when the attribute is None;
    # a non-service sentinel represents an unavailable posture seam.
    app.local_skill_trust_service = object()
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = await _open_real_skill_editor(host, pilot, "draft-demo")
        await screen.workers.wait_for_complete()
        canvas = screen.query_one("#library-skill-work-pane", LibrarySkillWorkPane)
        description = canvas.query_one("#library-skill-description", Input)
        description.value = "Unsaved draft"
        description.focus()
        await pilot.pause()
        assert screen._skills_state.dirty is True
        assert screen._skills_state.editor_state is not None
        assert screen._skills_state.editor_state.description == "Saved copy"
        screen._skills_state.trust_posture = "ready"
        sync_calls: list[None] = []
        original_sync_state = canvas.sync_state

        def recorded_sync_state(*args, **kwargs):
            sync_calls.append(None)
            return original_sync_state(*args, **kwargs)

        monkeypatch.setattr(canvas, "sync_state", recorded_sync_state)

        screen._refresh_local_source_snapshot()
        await screen.workers.wait_for_complete()
        await pilot.pause()

        assert screen._skills_state.trust_posture == ""
        assert sync_calls == []
        assert screen.query_one("#library-skill-description", Input) is description
        assert description.value == "Unsaved draft"
        assert description.has_focus


@pytest.mark.asyncio
async def test_library_skill_mode_switch_is_targeted_and_remembered(
    tmp_path, monkeypatch
):
    local_service = LocalSkillsService(
        store_dir=tmp_path,
        trust_service=None,
        allow_untrusted_without_trust_service=True,
        policy_enforcer=None,
    )
    await local_service.create_skill(
        name="mode-demo",
        content="---\nname: mode-demo\ndescription: Demo\n---\nDo the work.",
    )
    app = _build_test_app()
    app.library_new_profile_admission = False
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = SkillsScopeService(
        local_service=local_service,
        server_service=None,
        policy_enforcer=None,
    )
    app.app_config.setdefault("library", {}).pop("skill_editor_mode", None)
    writes: list[tuple[int, str]] = []

    def save_mode(section, key, value):
        if (section, key) == ("library", "skill_editor_mode"):
            writes.append((threading.get_ident(), value))
        return True

    monkeypatch.setattr(library_screen_module, "save_setting_to_cli_config", save_mode)
    host = LibraryHarness(app)
    async with host.run_test(size=(100, 30)) as pilot:
        screen = await _open_real_skill_editor(host, pilot, "mode-demo")
        canvas = screen.query_one("#library-skill-work-pane", LibrarySkillWorkPane)
        body = canvas.query_one("#library-skill-body", TextArea)
        assert canvas.query_one("#library-skill-basic-fields").display is True

        await pilot.click("#library-skill-editor-mode")
        for _ in range(100):
            if writes:
                break
            await pilot.pause(0.01)

        assert canvas.query_one("#library-skill-body") is body
        assert canvas.query_one("#library-skill-advanced-fields").display is True
        assert screen._skills_state.editor_mode == "advanced"
        assert app.app_config["library"]["skill_editor_mode"] == "advanced"
        assert writes == [(writes[0][0], "advanced")]
        assert writes[0][0] != threading.get_ident()
        assert screen._skills_state.dirty is False


@pytest.mark.asyncio
async def test_library_skill_tool_filter_is_read_only_until_keyboard_selection(
    tmp_path,
):
    local_service = LocalSkillsService(
        store_dir=tmp_path,
        trust_service=None,
        allow_untrusted_without_trust_service=True,
        policy_enforcer=None,
    )
    await local_service.create_skill(
        name="tool-demo",
        content=(
            "---\nname: tool-demo\ndescription: Demo\nallowed_tools:\n"
            "  - calculator\n  - mystery-tool\n  - calculator\n---\nDo the work."
        ),
    )
    app = _build_test_app()
    app.library_new_profile_admission = False
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = SkillsScopeService(
        local_service=local_service,
        server_service=None,
        policy_enforcer=None,
    )
    app.app_config.setdefault("library", {})["skill_editor_mode"] = "advanced"
    host = LibraryHarness(app)
    async with host.run_test(size=(100, 30)) as pilot:
        screen = await _open_real_skill_editor(host, pilot, "tool-demo")
        assert screen._skills_state.editor_state.allowed_tools_csv == (
            "calculator, mystery-tool, calculator"
        )

        tool_filter = screen.query_one("#library-skill-tool-filter", Input)
        tool_filter.value = "date"
        await pilot.pause()
        assert screen._skills_state.editor_state.allowed_tools_csv == (
            "calculator, mystery-tool, calculator"
        )
        assert screen._skills_state.dirty is False

        tool_filter.value = ""
        await pilot.pause()
        picker = screen.query_one("#library-skill-tool-picker", SelectionList)
        calculator_index = next(
            index
            for index, option in enumerate(picker.options)
            if option.value == "calculator"
        )
        picker.highlighted = calculator_index
        picker.focus()
        await pilot.press("space")
        await pilot.pause()
        assert screen._skills_state.editor_state.allowed_tools_csv == "mystery-tool"

        datetime_index = next(
            index
            for index, option in enumerate(picker.options)
            if option.value == "get_current_datetime"
        )
        picker.highlighted = datetime_index
        await pilot.press("space")
        await pilot.pause()
        assert screen._skills_state.editor_state.allowed_tools_csv == (
            "mystery-tool, get_current_datetime"
        )
        assert screen._skills_state.dirty is True


# ---------------------------------------------------------------------------
# Library decomposition wave-4 task 1 (skills state PR): characterization
# spot-check pins. `handle_library_skill_tool_filter`, `handle_library_skill_
# user_invocable_toggle`, `handle_library_skill_disable_model_toggle`, and
# `handle_library_skill_discard` had ZERO `.press()`/keystroke-dispatch
# coverage anywhere across Tests/UI, Tests/Library, Tests/Live, and
# Tests/Skills before this pin -- every existing reference to their
# selectors only asserted a WIDGET-only host's structure (`_EditorHost`, no
# real `LibraryScreen` behind it) or a hand-built `SkillsListState`'s
# display, never pressed/typed against a real, fully-mounted screen. All
# four are exercised together in one continuous editor session (this
# file's own established walkthrough-style pattern, same shape as
# `test_library_skill_tool_filter_is_read_only_until_keyboard_selection`
# immediately above).
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_skill_editor_tool_filter_toggles_and_discard_are_genuinely_pressed(
    tmp_path,
):
    local_service = LocalSkillsService(
        store_dir=tmp_path,
        trust_service=None,
        allow_untrusted_without_trust_service=True,
        policy_enforcer=None,
    )
    await local_service.create_skill(
        name="demo",
        content=(
            "---\nname: demo\ndescription: Demo\nallowed_tools:\n"
            "  - calculator\n---\nDo the work."
        ),
    )
    app = _build_test_app()
    app.library_new_profile_admission = False
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = SkillsScopeService(
        local_service=local_service,
        server_service=None,
        policy_enforcer=None,
    )
    app.app_config.setdefault("library", {})["skill_editor_mode"] = "advanced"
    host = LibraryHarness(app)
    async with host.run_test(size=(100, 30)) as pilot:
        screen = await _open_real_skill_editor(host, pilot, "demo")

        # handle_library_skill_tool_filter: typing into the filter Input
        # never touches the allowlist content itself, only the picker's
        # own visible-row filtering.
        tool_filter = screen.query_one("#library-skill-tool-filter", Input)
        tool_filter.value = "calc"
        await pilot.pause()
        assert screen._skills_state.tool_filter == "calc"
        assert screen._skills_state.dirty is False
        picker = screen.query_one("#library-skill-tool-picker", SelectionList)
        assert picker.options
        assert all("calc" in str(option.value).lower() for option in picker.options)
        tool_filter.value = ""
        await pilot.pause()

        # handle_library_skill_user_invocable_toggle
        user_invocable_button = screen.query_one(
            "#library-skill-user-invocable", Button
        )
        before = screen._skills_state.editor_state.user_invocable
        user_invocable_button.press()
        await pilot.pause()
        assert screen._skills_state.editor_state.user_invocable is not before
        assert screen._skills_state.dirty is True

        # handle_library_skill_disable_model_toggle
        disable_model_button = screen.query_one("#library-skill-disable-model", Button)
        before = screen._skills_state.editor_state.disable_model_invocation
        disable_model_button.press()
        await pilot.pause()
        assert screen._skills_state.editor_state.disable_model_invocation is not before
        assert screen._skills_state.dirty is True

        # handle_library_skill_discard: the dirty edit from the two toggles
        # above is dropped and the screen returns to the skills list.
        discard_button = screen.query_one("#library-skill-discard", Button)
        assert discard_button.disabled is False
        discard_button.press()
        for _ in range(150):
            if screen._skills_state.view == "list":
                break
            await pilot.pause(0.02)
        assert screen._skills_state.view == "list"
        assert screen._skills_state.dirty is False


@pytest.mark.asyncio
async def test_skill_editor_conflict_reload_clears_conflict_and_refetches(tmp_path):
    """`handle_library_skill_conflict_reload` had ZERO `.press()` coverage
    anywhere in the four test roots -- every existing reference to
    `#library-skill-conflict-reload` only asserts a WIDGET-only host's
    display, never presses it against a real screen. Driving the real
    update-conflict path (a genuine `expected_version` mismatch from the
    service) is out of this pin's scope -- the conflict flag is set
    directly on a real, fully-mounted screen instance instead (the same
    flag `_enter_library_skill_conflict` sets, whatever produced it), which
    is enough to characterize the BUTTON's own current behavior: clear the
    flag and re-fetch the open skill's detail."""
    local_service = LocalSkillsService(
        store_dir=tmp_path,
        trust_service=None,
        allow_untrusted_without_trust_service=True,
        policy_enforcer=None,
    )
    await local_service.create_skill(
        name="demo", content="---\nname: demo\ndescription: Demo\n---\nBody."
    )
    app = _build_test_app()
    app.library_new_profile_admission = False
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = SkillsScopeService(
        local_service=local_service,
        server_service=None,
        policy_enforcer=None,
    )
    host = LibraryHarness(app)
    async with host.run_test(size=(100, 30)) as pilot:
        screen = await _open_real_skill_editor(host, pilot, "demo")
        screen._skills_state.conflict = True
        screen._sync_library_skill_lifecycle_actions()
        await pilot.pause()
        reload_button = screen.query_one("#library-skill-conflict-reload", Button)
        assert reload_button.display is True

        reload_button.press()
        for _ in range(150):
            if screen._skills_state.conflict is False:
                break
            await pilot.pause(0.02)
        assert screen._skills_state.conflict is False
        assert screen._skills_state.detail is not None
        assert screen._skills_state.detail.get("name") == "demo"


async def _wait_for_revoke_button_disabled(screen, pilot, *, expected: bool) -> Button:
    """Poll the Revoke button until its disabled state matches ``expected``.

    The script grant is fetched off-thread (``_refresh_library_skill_script_
    grant``) after the skill editor first renders, so the button's real
    (post-fetch) disabled state can lag the compose-time default (always
    disabled) by one or more event-loop turns.

    Args:
        screen: The active ``LibraryScreen``.
        pilot: The active ``Pilot``.
        expected: The disabled state to wait for.

    Returns:
        The Revoke button widget, once its disabled state matches.

    Raises:
        AssertionError: The expected state never arrived within the budget.
    """
    button = screen.query_one("#library-skill-script-grant-revoke", Button)
    for _ in range(150):
        if button.disabled is expected:
            return button
        await pilot.pause(0.02)
    raise AssertionError(
        f"Revoke button disabled={button.disabled!r} never became {expected!r}"
    )


@pytest.mark.asyncio
async def test_revoke_button_enabled_for_a_granted_skill_and_pressing_it_revokes(
    tmp_path,
):
    """With a granted skill: the Revoke button enables once the async grant
    fetch lands, and pressing it calls the real handler -> the real (fake)
    trust service -> patches the panel back to "not granted" + disabled, in
    place (no recompose -- the same widget instance survives the press)."""
    local_service = LocalSkillsService(
        store_dir=tmp_path,
        trust_service=None,
        allow_untrusted_without_trust_service=True,
        policy_enforcer=None,
    )
    await local_service.create_skill(
        name="demo-skill", content=_TAB_BAR_CLICK_BUG_SKILL_CONTENT
    )
    service = SkillsScopeService(
        local_service=local_service, server_service=None, policy_enforcer=None
    )
    trust_service = _FakeScriptGrantTrustService(granted=True)

    app = _build_test_app()
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = service
    app.local_skill_trust_service = trust_service
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = await _open_real_skill_editor(host, pilot, "demo-skill")
        screen.query_one("#library-skill-mode-trust", Button).press()
        await pilot.pause()
        revoke_button = await _wait_for_revoke_button_disabled(
            screen, pilot, expected=False
        )
        assert trust_service.granted_calls == ["demo-skill"]
        grant_line = screen.query_one("#library-skill-script-grant", Static)
        assert "may run its bundled scripts without asking" in str(
            grant_line.renderable
        )

        revoke_button.press()
        await pilot.pause()
        await pilot.pause()

        assert trust_service.revoke_calls == ["demo-skill"]
        assert revoke_button.disabled is True
        assert (
            str(screen.query_one("#library-skill-script-grant", Static).renderable)
            == "Scripts: you are asked to confirm each time this skill runs a script."
        )
        # No recompose happened: the exact same Button instance is still
        # mounted (a recompose tears down and remounts every child, which
        # would make this identity check fail).
        assert (
            screen.query_one("#library-skill-script-grant-revoke", Button)
            is revoke_button
        )


@pytest.mark.asyncio
async def test_revoke_button_disabled_when_the_skill_has_no_grant(tmp_path):
    """With no standing grant, the Revoke button stays disabled once the
    async fetch settles. A bare "still disabled" assertion would pass
    vacuously if the fetch never ran at all (the compose-time default IS
    disabled) -- ``granted_calls`` proves the fetch actually reached the
    trust service and got back a real (negative) answer."""
    local_service = LocalSkillsService(
        store_dir=tmp_path,
        trust_service=None,
        allow_untrusted_without_trust_service=True,
        policy_enforcer=None,
    )
    await local_service.create_skill(
        name="demo-skill", content=_TAB_BAR_CLICK_BUG_SKILL_CONTENT
    )
    service = SkillsScopeService(
        local_service=local_service, server_service=None, policy_enforcer=None
    )
    trust_service = _FakeScriptGrantTrustService(granted=False)

    app = _build_test_app()
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = service
    app.local_skill_trust_service = trust_service
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = await _open_real_skill_editor(host, pilot, "demo-skill")
        screen.query_one("#library-skill-mode-trust", Button).press()
        await pilot.pause()
        for _ in range(150):
            if trust_service.granted_calls:
                break
            await pilot.pause(0.02)
        await pilot.pause()
        assert trust_service.granted_calls == ["demo-skill"]
        screen.query_one("#library-skill-trust-view-details", Button).press()
        await pilot.pause()
        revoke_button = screen.query_one("#library-skill-script-grant-revoke", Button)
        assert revoke_button.disabled is True
        assert trust_service.revoke_calls == []
        assert (
            str(screen.query_one("#library-skill-script-grant", Static).renderable)
            == "Scripts: you are asked to confirm each time this skill runs a script."
        )


# ---------------------------------------------------------------------------
# Stylesheet parity pin (dual-target: source + regenerated bundle) --
# mirrors test_library_prompts_canvas.py's own pin tests for its sibling
# canvas.
# ---------------------------------------------------------------------------


def test_library_skill_row_class_matches_prompt_row_visual_parity():
    """``.library-skill-row`` (the row Buttons in ``library_skills_canvas.py``)
    must have a stylesheet block, with the same width/height/border/
    background as ``.library-prompt-row`` -- visual parity with the sibling
    prompts list, not default auto-width Buttons."""
    library_panels = LIBRARY_PANELS.read_text(encoding="utf-8")
    bundled_stylesheet = app_css_text()

    for text in (library_panels, bundled_stylesheet):
        assert ".library-skill-row {" in text
        skill_row_block = _css_block(text, ".library-skill-row {")
        prompt_row_block = _css_block(text, ".library-prompt-row {")
        for pinned in (
            "width: $ds-width-full;",
            "border: none;",
            "background: $ds-surface-panel;",
        ):
            assert pinned in skill_row_block
            assert pinned in prompt_row_block
        # task-424: anatomy differs -- prompts pack name+secondary into one
        # 2-high Button label; skills render the secondary as a separate
        # Static, so the Button is 1 high and flush against it (the block
        # separation margin lives on the secondary line instead). The old
        # height-2 + bottom-margin combo left two blank rows between a
        # skill's name and its own metadata.
        assert "height: $ds-size-2;" in prompt_row_block
        assert "height: $ds-size-1;" in skill_row_block
        assert "margin: $ds-space-0;" in skill_row_block

        assert ".library-skill-row-blocked {" in text
        blocked_block = _css_block(text, ".library-skill-row-blocked {")
        assert "color: $ds-text-muted;" in blocked_block


def test_library_skills_header_filter_empty_have_css_blocks():
    """``#library-skills-header``/``#library-skills-filter`` (+ ``:focus``)/
    ``#library-skills-empty`` (``library_skills_canvas.py``) must have
    stylesheet rules matching their ``#library-prompts-*`` siblings, instead
    of silently falling back to unstyled defaults."""
    library_panels = LIBRARY_PANELS.read_text(encoding="utf-8")
    bundled_stylesheet = app_css_text()

    for text in (library_panels, bundled_stylesheet):
        assert "#library-skills-header {" in text
        assert "#library-skills-filter {" in text
        assert "#library-skills-filter:focus {" in text
        assert "#library-skills-empty {" in text

        header_block = _css_block(text, "#library-skills-header {")
        prompts_header_block = _css_block(text, "#library-prompts-header {")
        assert "height: auto;" in header_block
        assert "height: auto;" in prompts_header_block

        filter_block = _css_block(text, "#library-skills-filter {")
        prompts_filter_block = _css_block(text, "#library-prompts-filter {")
        for pinned in (
            "height: $ds-size-3;",
            "border: tall $ds-grid-line;",
            "background: $ds-surface-raised;",
        ):
            assert pinned in filter_block
            assert pinned in prompts_filter_block

        focus_block = _css_block(text, "#library-skills-filter:focus {")
        prompts_focus_block = _css_block(text, "#library-prompts-filter:focus {")
        for pinned in ("border: tall $ds-input-focus-accent;", "outline: none;"):
            assert pinned in focus_block
            assert pinned in prompts_focus_block

        empty_block = _css_block(text, "#library-skills-empty {")
        prompts_empty_block = _css_block(text, "#library-prompts-empty {")
        assert "color: $ds-text-muted;" in empty_block
        assert "color: $ds-text-muted;" in prompts_empty_block


def test_library_skill_name_input_css_blocks_match_prompt_name_parity():
    """``#library-skill-name`` (the editor's Name Input, Task 4) must have a
    stylesheet block matching its ``#library-prompt-name`` sibling's field
    look (same tall-border/focus-accent Input styling), dual-pinned against
    both the source module AND the regenerated bundle -- mirrors
    ``test_library_skills_header_filter_empty_have_css_blocks`` above."""
    library_panels = LIBRARY_PANELS.read_text(encoding="utf-8")
    bundled_stylesheet = app_css_text()

    for text in (library_panels, bundled_stylesheet):
        assert "#library-skill-name," in text or "#library-skill-name {" in text
        skill_name_block = _css_block(text, "#library-skill-name")
        prompt_name_block = _css_block(text, "#library-prompt-name")
        for pinned in (
            "height: $ds-size-3;",
            "border: tall $ds-grid-line;",
            "background: $ds-surface-raised;",
            "color: $ds-text-primary;",
        ):
            assert pinned in skill_name_block
            assert pinned in prompt_name_block

        assert "#library-skill-warnings {" in text
        warnings_block = _css_block(text, "#library-skill-warnings {")
        assert "color: $ds-status-warning-readable;" in warnings_block

        assert "#library-skill-trust-state.library-skill-trust-state-blocked {" in text
        blocked_state_block = _css_block(
            text, "#library-skill-trust-state.library-skill-trust-state-blocked {"
        )
        assert "color: $ds-text-muted;" in blocked_state_block


def test_library_skills_import_row_css_blocks_match_prompt_parity():
    """``#library-skills-import-path`` and ``#library-skills-import-status``
    (the inline import row in ``library_skills_canvas.py``, Task 5) must have
    stylesheet blocks matching their ``#library-prompts-import-*`` siblings,
    with same field look (tall-border/focus-accent Input) and muted status
    line -- dual-pinned against both the source module AND the regenerated
    bundle."""
    library_panels = LIBRARY_PANELS.read_text(encoding="utf-8")
    bundled_stylesheet = app_css_text()

    for text in (library_panels, bundled_stylesheet):
        assert "#library-skills-import-path {" in text
        assert "#library-skills-import-path:focus {" in text
        assert "#library-skills-import-status {" in text

        import_path_block = _css_block(text, "#library-skills-import-path {")
        prompts_import_path_block = _css_block(text, "#library-prompts-import-path {")
        for pinned in (
            "width: $ds-width-full;",
            "height: $ds-size-3;",
            "border: tall $ds-grid-line;",
            "background: $ds-surface-raised;",
            "color: $ds-text-primary;",
        ):
            assert pinned in import_path_block
            assert pinned in prompts_import_path_block

        import_path_focus_block = _css_block(
            text, "#library-skills-import-path:focus {"
        )
        prompts_import_path_focus_block = _css_block(
            text, "#library-prompts-import-path:focus {"
        )
        for pinned in (
            "border: tall $ds-input-focus-accent;",
            "outline: none;",
            "background: $ds-input-focus-bg;",
            "text-style: bold;",
        ):
            assert pinned in import_path_focus_block
            assert pinned in prompts_import_path_focus_block

        import_status_block = _css_block(text, "#library-skills-import-status {")
        prompts_import_status_block = _css_block(
            text, "#library-prompts-import-status {"
        )
        for pinned in (
            "width: $ds-width-full;",
            "height: auto;",
            "color: $ds-text-muted;",
        ):
            assert pinned in import_status_block
            assert pinned in prompts_import_status_block


def test_library_skill_trust_setup_explanation_css_block_matches_review_files_parity():
    """``#library-skill-trust-setup-explanation`` (the first-run trust
    setup state's explanation line, gate fix wave FIX 2) must have a
    stylesheet block with the same muted secondary-line look as its
    ``#library-skill-trust-review-files`` sibling -- dual-pinned against
    both the source module AND the regenerated bundle, same pattern as
    every other Skills CSS pin above."""
    library_panels = LIBRARY_PANELS.read_text(encoding="utf-8")
    bundled_stylesheet = app_css_text()

    for text in (library_panels, bundled_stylesheet):
        assert "#library-skill-trust-setup-explanation {" in text
        setup_block = _css_block(text, "#library-skill-trust-setup-explanation {")
        review_files_block = _css_block(text, "#library-skill-trust-review-files {")
        for pinned in (
            "width: $ds-width-full;",
            "height: auto;",
            "color: $ds-text-muted;",
        ):
            assert pinned in setup_block
            assert pinned in review_files_block


@pytest.mark.asyncio
async def test_library_shell_rail_switch_vetoed_while_skill_editor_dirty():
    """task-448 P0 regression: switching Library rail rows while the skill
    editor holds an unsaved edit must veto the switch -- the same contract
    ``_select_library_rail_row`` already enforces for dirty note and prompt
    edits. Before the fix the skill flush was omitted from that guard, so a
    rail-row press silently discarded the edit (verified live in the
    2026-07-21 Skills UX review)."""
    app = _build_test_app()
    app.library_new_profile_admission = False
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = _FakeSkillsScopeService(available=[], blocked=[])
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)

        screen.query_one("#library-row-create-skill").press()
        await pilot.pause()
        await pilot.pause()
        assert screen._skills_state.view == "editor"
        assert screen._library_selected_row_id == LIBRARY_ROW_CREATE_SKILL

        # Real user edit: the armed Name Input marks the editor dirty.
        screen.query_one("#library-skill-name", Input).value = "dirty-demo"
        await pilot.pause()
        assert screen._skills_state.dirty is True

        screen.query_one("#library-row-browse-media").press()
        await pilot.pause()
        await pilot.pause()

        # Vetoed: still in the skill editor with the unsaved edit intact.
        assert screen._library_selected_row_id == LIBRARY_ROW_CREATE_SKILL
        assert screen._skills_state.view == "editor"
        assert screen.query_one("#library-skill-name", Input).value == "dirty-demo"


@pytest.mark.asyncio
async def test_library_skill_back_veto_notifies_unsaved_changes():
    """task-449: the Back-to-list dirty veto must produce visible feedback
    (a notification) instead of silently doing nothing -- before the fix
    the vetoed click gave zero indication why navigation was blocked."""
    app = _build_test_app()
    app.library_new_profile_admission = False
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = _FakeSkillsScopeService(available=[], blocked=[])
    notifications: list[tuple[str, dict]] = []
    app.notify = lambda message, **kwargs: notifications.append((message, kwargs))
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-create-skill").press()
        await pilot.pause()
        await pilot.pause()
        screen.query_one("#library-skill-name", Input).value = "dirty-demo"
        await pilot.pause()
        assert screen._skills_state.dirty is True

        await pilot.press("escape")
        await pilot.pause()
        await pilot.pause()

        assert screen._skills_state.view == "editor"
        assert notifications, "Vetoed Back gave no visible feedback."
        assert "Unsaved skill changes" in notifications[-1][0]


@pytest.mark.asyncio
async def test_library_shell_rail_switch_veto_notifies_unsaved_changes():
    """task-449 companion to the task-448 guard: when the rail switch is
    vetoed by a dirty skill edit the user must be told why."""
    app = _build_test_app()
    app.library_new_profile_admission = False
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = _FakeSkillsScopeService(available=[], blocked=[])
    notifications: list[tuple[str, dict]] = []
    app.notify = lambda message, **kwargs: notifications.append((message, kwargs))
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-create-skill").press()
        await pilot.pause()
        await pilot.pause()
        screen.query_one("#library-skill-name", Input).value = "dirty-demo"
        await pilot.pause()

        screen.query_one("#library-row-browse-media").press()
        await pilot.pause()
        await pilot.pause()

        assert screen._library_selected_row_id == LIBRARY_ROW_CREATE_SKILL
        assert notifications, "Vetoed rail switch gave no visible feedback."
        assert "Unsaved skill changes" in notifications[-1][0]


@pytest.mark.asyncio
async def test_library_skill_new_cancel_leaves_without_saving():
    """A new Skill always offers one explicit Cancel exit without saving."""
    app = _build_test_app()
    app.library_new_profile_admission = False
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = _FakeSkillsScopeService(available=[], blocked=[])
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-create-skill").press()
        await pilot.pause()
        await pilot.pause()

        screen.query_one("#library-skill-name", Input).value = "dirty-demo"
        await pilot.pause()
        assert screen._skills_state.dirty is True
        cancel = screen.query_one("#library-skill-cancel", Button)
        cancel.press()
        await pilot.pause()
        await pilot.pause()

        assert screen._skills_state.view == "list"
        assert screen._skills_state.dirty is False


@pytest.mark.asyncio
async def test_library_flush_pending_work_skill_veto_notifies():
    """task-449: a dirty skill edit vetoing screen-level navigation
    (``flush_pending_work``) must surface the same unsaved-changes toast
    as the in-screen exits -- the app-level caller only logs the veto."""
    app = _build_test_app()
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = _FakeSkillsScopeService(available=[], blocked=[])
    notifications: list[tuple[str, dict]] = []
    app.notify = lambda message, **kwargs: notifications.append((message, kwargs))
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-create-skill").press()
        await pilot.pause()
        await pilot.pause()
        screen.query_one("#library-skill-name", Input).value = "dirty-demo"
        await pilot.pause()

        assert await screen.flush_pending_work() is False
        assert notifications, "Screen-leave veto gave no visible feedback."
        assert "Unsaved skill changes" in notifications[-1][0]


# ---------------------------------------------------------------------------
# task-414: Review changes must show the content under review, and a failed
# approve must say why (snapshot_mismatch) instead of the generic toast.
# ---------------------------------------------------------------------------


def test_skill_trust_review_preview_renders_per_file_content():
    from tldw_chatbook.Widgets.Library.library_skills_canvas import (
        skill_trust_review_preview,
    )

    preview = skill_trust_review_preview(
        {
            "changed_files": ["SKILL.md", "notes.md"],
            "current_files": {
                "SKILL.md": "---\nname: x\n---\nBody text.",
                "notes.md": "supporting notes",
            },
        }
    )
    assert "SKILL.md" in preview
    assert "Body text." in preview
    assert "notes.md" in preview
    assert "supporting notes" in preview


def test_skill_trust_review_preview_labels_deleted_files():
    from tldw_chatbook.Widgets.Library.library_skills_canvas import (
        skill_trust_review_preview,
    )

    preview = skill_trust_review_preview(
        {"changed_files": ["gone.md"], "current_files": {}}
    )
    assert "gone.md" in preview
    assert "deleted" in preview.lower()


def test_skill_trust_review_preview_truncates_huge_files():
    from tldw_chatbook.Widgets.Library.library_skills_canvas import (
        skill_trust_review_preview,
    )

    preview = skill_trust_review_preview(
        {
            "changed_files": ["SKILL.md"],
            "current_files": {"SKILL.md": "x" * 100_000},
        }
    )
    assert len(preview) < 20_000
    assert "truncated" in preview


def test_skill_trust_review_preview_empty_without_review():
    from tldw_chatbook.Widgets.Library.library_skills_canvas import (
        skill_trust_review_preview,
    )

    assert skill_trust_review_preview(None) == ""
    assert skill_trust_review_preview({}) == ""


@pytest.mark.asyncio
async def test_skill_editor_trust_panel_renders_review_content_preview():
    """task-414: with an active review the trust panel must show the actual
    file content under review -- before the fix only the filename list
    rendered, so Approve was blind sign-off."""
    state = _editor_state(
        trust_status="quarantined_modified",
        trust_blocked=True,
        trust_changed_files=("SKILL.md",),
    )
    app = _EditorHost(
        mode="editor",
        editor_state=state,
        active_review={
            "review_id": "r1",
            "changed_files": ["SKILL.md"],
            "current_files": {"SKILL.md": "reviewable body content"},
        },
    )
    async with app.run_test() as pilot:
        content = pilot.app.query_one("#library-skill-trust-review-content", Static)
        text = str(content.renderable)
        assert "reviewable body content" in text


@pytest.mark.asyncio
async def test_render_trust_panel_patches_review_content_in_place():
    """task-414: capturing a review patches the content preview without a
    recompose (same in-place contract as the changed-files line)."""
    app = _build_test_app()
    app.library_new_profile_admission = False
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = _FakeSkillsScopeService(available=[], blocked=[])
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-create-skill").press()
        await pilot.pause()
        await pilot.pause()
        # task-416: create mode renders no trust panel, so patch-test the
        # existing-skill shape (selected name set -> is_create False).
        screen._skills_state.selected_skill_name = "code-review"
        screen._skills_state.editor_state = dataclasses.replace(
            screen._skills_state.editor_state,
            trust_status="quarantined_modified",
            trust_blocked=True,
            trust_changed_files=("SKILL.md",),
        )
        screen.refresh(recompose=True)
        await pilot.pause()
        await pilot.pause()
        screen.query_one("#library-skill-mode-trust", Button).press()
        await pilot.pause()

        screen._skills_state.active_review = {
            "review_id": "r1",
            "changed_files": ["SKILL.md"],
            "current_files": {"SKILL.md": "patched preview content"},
        }
        screen._render_library_skill_trust_panel()
        await pilot.pause()

        content = screen.query_one("#library-skill-trust-review-content", Static)
        assert "patched preview content" in str(content.renderable)


@pytest.mark.asyncio
async def test_trust_service_call_uses_failure_copy_override():
    """task-414: a trust-service failure whose message has a registered
    override must toast that specific copy instead of the generic one."""
    notifications: list[str] = []

    class _MismatchService:
        def trust_reviewed_snapshot(self, review_id):
            raise ValueError("snapshot_mismatch")

    fake = SimpleNamespace(
        app_instance=SimpleNamespace(
            local_skill_trust_service=_MismatchService(),
            notify=lambda message, **kwargs: notifications.append(message),
        ),
    )
    result, ok = await LibraryScreen._call_library_skill_trust_service(
        fake,
        "trust_reviewed_snapshot",
        "r1",
        failure_copy={"snapshot_mismatch": "specific mismatch copy"},
    )
    assert ok is False
    assert notifications == ["specific mismatch copy"]


@pytest.mark.asyncio
async def test_approve_failure_discards_stale_review():
    """task-414: the service discards the review on every
    ``trust_reviewed_snapshot`` raise, so a failed approve must not leave
    the UI holding a dead review with Approve still enabled."""
    render_calls: list[bool] = []
    refresh_calls: list[bool] = []

    async def _call(method_name, *args, **kwargs):
        if method_name == "unlock_with_passphrase":
            return None, True
        return None, False

    async def _refresh_status():
        refresh_calls.append(True)

    fake = SimpleNamespace(
        _skills_state=SimpleNamespace(
            view="editor",
            active_review={"review_id": "r1"},
            selected_skill_name="code-review",
            detail_generation=3,
        ),
        _library_skill_detail_request_is_current=(
            lambda *, skill_name, generation: (
                skill_name == "code-review" and generation == 3
            )
        ),
        _request_library_skill_trust_passphrase=AsyncMock(return_value="pw"),
        _call_library_skill_trust_service=_call,
        _render_library_skill_trust_panel=lambda: render_calls.append(True),
        _refresh_library_skill_trust_status=_refresh_status,
    )
    await LibraryScreen._approve_library_skill_trust(fake)
    assert fake._skills_state.active_review is None
    assert render_calls == [True]
    assert refresh_calls == [True]


# ---------------------------------------------------------------------------
# task-415: Delete needs an explicit confirmation step (inline two-step,
# mirroring the notes/media confirming-delete pattern), and create mode must
# not render a Delete button at all (nothing exists to delete).
# ---------------------------------------------------------------------------


def test_skill_delete_confirm_copy_names_skill_and_supporting_files():
    from tldw_chatbook.Widgets.Library.library_skills_canvas import (
        skill_delete_confirm_copy,
    )

    copy = skill_delete_confirm_copy("code-review", 2)
    assert "code-review" in copy
    assert "2 supporting files" in copy
    bare = skill_delete_confirm_copy("code-review", 0)
    assert "supporting" not in bare
    assert "cannot be undone" in bare


@pytest.mark.asyncio
async def test_skill_editor_confirming_delete_renders_confirm_row():
    state = _editor_state()
    app = _EditorHost(mode="editor", editor_state=state, confirming_delete=True)
    async with app.run_test() as pilot:
        copy = pilot.app.query_one("#library-skill-delete-confirm-copy", Static)
        text = str(copy.renderable)
        assert "code-review" in text
        assert pilot.app.query_one("#library-skill-delete-confirm", Button)
        assert pilot.app.query_one("#library-skill-delete-cancel", Button)
        assert not pilot.app.query_one("#library-skill-save", Button).display
        assert not pilot.app.query_one("#library-skill-delete", Button).display


@pytest.mark.asyncio
async def test_skill_editor_create_mode_renders_no_delete_button():
    """A brand-new unsaved skill has nothing on disk to delete -- the old
    always-rendered Delete was a silent no-op in create mode."""
    state = _editor_state()
    app = _EditorHost(mode="editor", editor_state=state, is_create=True)
    async with app.run_test() as pilot:
        assert pilot.app.query_one("#library-skill-save", Button).display
        assert not pilot.app.query_one("#library-skill-delete", Button).display


@pytest.mark.asyncio
async def test_handle_library_skill_delete_enters_confirm_state():
    """First Delete press arms the inline confirmation -- it must NOT kick
    the delete worker anymore."""
    worker_calls: list[dict] = []
    sync_calls: list[bool] = []
    fake = SimpleNamespace(
        _skills_state=SimpleNamespace(
            view="editor",
            selected_skill_name="code-review",
            confirming_delete=False,
            editor_state=_editor_state(),
            editor_armed=True,
        ),
        _snapshot_library_skill_live_fields=lambda: None,
        _sync_library_skill_lifecycle_actions=lambda: sync_calls.append(True),
        query_one=lambda selector: SimpleNamespace(scroll_visible=lambda: None),
        run_worker=lambda coro, **kwargs: worker_calls.append(kwargs),
        is_mounted=True,
    )
    event = SimpleNamespace(stop=lambda: None)
    LibraryScreen.handle_library_skill_delete(fake, event)
    assert fake._skills_state.confirming_delete is True
    assert worker_calls == []
    assert sync_calls == [True]


@pytest.mark.asyncio
async def test_handle_library_skill_delete_confirm_kicks_delete_worker():
    worker_calls: list[dict] = []
    fake = SimpleNamespace(
        _skills_state=SimpleNamespace(
            view="editor",
            selected_skill_name="code-review",
            confirming_delete=True,
            mutation_in_flight=False,
            detail_generation=3,
        ),
        _delete_library_skill=lambda name: None,
        _run_library_skill_delete=lambda name, generation: None,
        _sync_library_skill_lifecycle_actions=lambda: None,
        run_worker=lambda coro, **kwargs: worker_calls.append(kwargs),
        refresh=lambda recompose=False: None,
    )
    event = SimpleNamespace(stop=lambda: None)
    LibraryScreen.handle_library_skill_delete_confirm(fake, event)
    assert worker_calls and worker_calls[0]["group"] == "library_skill_delete"


@pytest.mark.asyncio
async def test_handle_library_skill_delete_cancel_leaves_confirm_state():
    sync_calls: list[bool] = []
    fake = SimpleNamespace(
        _skills_state=SimpleNamespace(
            view="editor",
            confirming_delete=True,
            scroll_pending=False,
            editor_armed=True,
        ),
        # Cancel now re-snapshots live fields (review finding) so an edit
        # typed during the confirmation survives.
        _snapshot_library_skill_live_fields=lambda: None,
        _sync_library_skill_lifecycle_actions=lambda: sync_calls.append(True),
        query_one=lambda selector, kind=None: SimpleNamespace(focus=lambda: None),
        is_mounted=True,
    )
    event = SimpleNamespace(stop=lambda: None)
    LibraryScreen.handle_library_skill_delete_cancel(fake, event)
    assert fake._skills_state.confirming_delete is False
    assert sync_calls == [True]


# ---------------------------------------------------------------------------
# task-416: create mode must not render the trust panel -- a never-saved
# skill has no on-disk files, so "Trust: trusted" + Unlock/Review/Approve
# was a false state with dead buttons.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_skill_editor_create_mode_renders_no_trust_panel():
    state = _editor_state()
    app = _EditorHost(mode="editor", editor_state=state, is_create=True)
    async with app.run_test() as pilot:
        assert not pilot.app.query("#library-skill-trust-panel")


@pytest.mark.asyncio
async def test_skill_editor_existing_skill_still_renders_trust_panel():
    state = _editor_state()
    app = _EditorHost(mode="editor", editor_state=state, is_create=False)
    async with app.run_test() as pilot:
        assert pilot.app.query_one("#library-skill-trust-panel")


# ---------------------------------------------------------------------------
# task-417: the create-save recompose must land back on the action row
# (not snap to the top away from the just-pressed Save), and "Saved." must
# not persist as stale status across later edits/trust actions.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_skill_editor_scroll_to_actions_lands_on_save_row():
    """With ``scroll_to_actions`` the freshly-mounted editor canvas scrolls
    its action row into view instead of starting at the top."""
    state = _editor_state()
    app = _EditorHost(
        mode="editor", editor_state=state, dirty=True, scroll_to_actions=True
    )
    async with app.run_test(size=(80, 12)) as pilot:
        await pilot.pause()
        await pilot.pause()
        canvas = pilot.app.query_one("#library-skills-canvas")
        assert canvas.scroll_offset.y > 0


@pytest.mark.asyncio
async def test_create_save_success_consumes_scroll_receipt_after_recompose():
    app = _build_test_app()
    app.library_new_profile_admission = False
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = _FakeSkillsScopeService(available=[], blocked=[])
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-create-skill").press()
        await pilot.pause()
        await pilot.pause()

        screen._apply_library_skill_save_success(
            {"name": "fresh-skill", "description": "d", "body": "b", "version": 1},
            is_create=True,
        )
        await pilot.pause()
        await pilot.pause()

        assert screen._skills_state.scroll_pending is False
        assert screen.query_one("#library-skill-work-pane")
        assert screen.query_one("#library-skill-back").display is True
        assert screen.query_one("#library-skill-more-actions").display is True
        screen.query_one("#library-skill-mode-trust", Button).press()
        await pilot.pause()
        assert screen.query_one("#library-skill-trust-panel")


@pytest.mark.asyncio
async def test_mark_dirty_clears_stale_saved_status():
    """Typing after a save must clear the lingering 'Saved.' -- the status
    otherwise stays wrong across any number of later edits."""
    app = _build_test_app()
    app.library_new_profile_admission = False
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = _FakeSkillsScopeService(available=[], blocked=[])
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-create-skill").press()
        await pilot.pause()
        await pilot.pause()

        screen._update_library_skill_status_static("Saved.")
        screen.query_one("#library-skill-name", Input).value = "editing-again"
        await pilot.pause()

        assert screen._skills_state.status == ""
        status = screen.query_one("#library-skill-save-status", Static)
        assert str(status.renderable) == ""


@pytest.mark.asyncio
async def test_trust_review_press_clears_stale_saved_status():
    cleared: list[str] = []
    fake = SimpleNamespace(
        _update_library_skill_status_static=lambda text: cleared.append(text),
        _review_library_skill_trust=lambda: None,
        run_worker=lambda coro, **kwargs: None,
    )
    event = SimpleNamespace(stop=lambda: None)
    LibraryScreen.handle_library_skill_trust_review(fake, event)
    assert cleared == [""]


# ---------------------------------------------------------------------------
# task-418: copy pass -- self-referential empty state, jargon toggle
# labels, approve-purpose passphrase modal.
# ---------------------------------------------------------------------------


def test_skills_empty_state_copy_names_real_paths():
    from tldw_chatbook.Widgets.Library.library_skills_canvas import (
        _EMPTY_SKILLS_COPY,
    )

    assert "New skill" in _EMPTY_SKILLS_COPY
    assert "Import" in _EMPTY_SKILLS_COPY
    # The old copy pointed at "Library ▸ Skills" -- the list the user is
    # already looking at.
    assert "Library ▸ Skills" not in _EMPTY_SKILLS_COPY


def test_skill_toggle_labels_read_as_plain_statements():
    """task-14902: kept one-press toggles carry the FULL option set on the
    label with the ✓ marker on the active value (AC#1/AC#2)."""
    assert skill_user_invocable_label(True) == "User can invoke: ✓ yes ⇄ no"
    assert skill_user_invocable_label(False) == "User can invoke: yes ⇄ ✓ no"
    # Polarity inverted for display: the stored field stays
    # disable_model_invocation, the label answers the user's question.
    assert skill_disable_model_label(False) == "Agent can invoke: ✓ yes ⇄ no"
    assert skill_disable_model_label(True) == "Agent can invoke: yes ⇄ ✓ no"
    assert (
        skill_context_toggle_label("inline")
        == "Runs in: ✓ inline (this conversation) ⇄ fork"
    )
    assert skill_context_toggle_label("fork") == "Runs in: inline ⇄ ✓ fork (sub-agent)"


@pytest.mark.asyncio
async def test_trust_passphrase_modal_accepts_purpose_copy():
    """task-418: Approve re-uses the passphrase modal, which always said
    'Unlock Local Skill Trust' -- a task/dialog mismatch. The modal now
    takes purpose copy overrides."""
    from tldw_chatbook.UI.Library_Modules.skills_trust_modals import (
        SkillTrustPassphraseModal,
    )

    class _Host(ConsolidatedCSSApp):
        pass

    app = _Host(css_path=list(APP_STYLESHEETS))
    async with app.run_test() as pilot:
        modal = SkillTrustPassphraseModal(
            confirm_bootstrap=False,
            title="Approve Reviewed Skill Version",
            message="Enter the trust passphrase to approve.",
        )
        app.push_screen(modal)
        await pilot.pause()
        title = modal.query_one("#skill-trust-passphrase-title", Static)
        assert str(title.renderable) == "Approve Reviewed Skill Version"


def _skill_trust_modal(kind: str):
    from tldw_chatbook.UI.Library_Modules.skills_trust_modals import (
        SkillTrustBootstrapModal,
        SkillTrustPassphraseModal,
    )

    return (
        SkillTrustPassphraseModal(confirm_bootstrap=False)
        if kind == "passphrase"
        else SkillTrustBootstrapModal()
    )


@pytest.mark.parametrize("kind", ["passphrase", "bootstrap"])
@pytest.mark.parametrize("source", ["visible", "escape", "backdrop"])
@pytest.mark.asyncio
async def test_skill_trust_library_modal_contract_exact_negative_once(
    kind: str,
    source: str,
) -> None:
    app = ConsolidatedCSSApp(css_path=list(APP_STYLESHEETS))
    results: list[str | None] = []
    modal = _skill_trust_modal(kind)
    selector = f"#skill-trust-{kind}-modal"

    async with app.run_test(size=(100, 36)) as pilot:
        await app.push_screen(modal, callback=results.append)
        await pilot.pause()
        assert modal.query_one(selector)

        if source == "visible":
            await pilot.click(f"#skill-trust-{kind}-cancel")
        elif source == "escape":
            await pilot.press("escape")
        else:
            await pilot.click(offset=(0, 0))
        await pilot.pause()

    assert results == [None]


@pytest.mark.parametrize("kind", ["passphrase", "bootstrap"])
@pytest.mark.asyncio
async def test_skill_trust_library_modal_contract_inside_and_non_primary_stay_open(
    kind: str,
) -> None:
    app = ConsolidatedCSSApp(css_path=list(APP_STYLESHEETS))
    results: list[str | None] = []
    modal = _skill_trust_modal(kind)

    async with app.run_test(size=(100, 36)) as pilot:
        await app.push_screen(modal, callback=results.append)
        await pilot.pause()

        await pilot.click(f"#skill-trust-{kind}-message")
        event = events.Click(
            modal,
            x=0,
            y=0,
            delta_x=0,
            delta_y=0,
            button=3,
            shift=False,
            meta=False,
            ctrl=False,
            screen_x=0,
            screen_y=0,
        )
        await modal._dispatch_message(event)
        await pilot.pause()

        assert app.screen is modal
        assert results == []


@pytest.mark.parametrize("kind", ["passphrase", "bootstrap"])
@pytest.mark.asyncio
async def test_skill_trust_library_modal_contract_positive_is_str(kind: str) -> None:
    app = ConsolidatedCSSApp(css_path=list(APP_STYLESHEETS))
    results: list[str | None] = []
    modal = _skill_trust_modal(kind)

    async with app.run_test(size=(100, 36)) as pilot:
        await app.push_screen(modal, callback=results.append)
        await pilot.pause()
        modal.query_one(f"#skill-trust-{kind}-input", Input).value = "secret"
        if kind == "bootstrap":
            modal.query_one(
                "#skill-trust-bootstrap-confirm-input", Input
            ).value = "secret"
        await pilot.click(f"#skill-trust-{kind}-submit")
        await pilot.pause()

    assert results == ["secret"]
    assert type(results[0]) is str


@pytest.mark.parametrize("kind", ["passphrase", "bootstrap"])
@pytest.mark.asyncio
async def test_skill_trust_repeated_input_dismisses_once(kind: str) -> None:
    app = ConsolidatedCSSApp(css_path=list(APP_STYLESHEETS))
    results: list[str | None] = []
    modal = _skill_trust_modal(kind)

    async with app.run_test(size=(100, 36)) as pilot:
        await app.push_screen(modal, callback=results.append)
        await pilot.pause()
        await pilot.press("escape", "escape")
        await pilot.pause()

    assert results == [None]


@pytest.mark.asyncio
async def test_skill_editor_shows_derived_description_hint():
    """task-419: an auto-derived description renders as an explanatory
    hint under the (empty) Description field, not as silent field text."""
    state = _editor_state(description="")
    state = dataclasses.replace(state, description_derived=True)
    app = _EditorHost(mode="editor", editor_state=state)
    async with app.run_test() as pilot:
        assert pilot.app.query_one("#library-skill-description", Input).value == ""
        hint = pilot.app.query_one("#library-skill-description-hint", Static)
        assert "first body line" in str(hint.renderable)


@pytest.mark.asyncio
async def test_skill_editor_no_description_hint_for_real_description():
    state = _editor_state(description="Real description.")
    app = _EditorHost(mode="editor", editor_state=state)
    async with app.run_test() as pilot:
        assert not pilot.app.query("#library-skill-description-hint")


# ---------------------------------------------------------------------------
# task-420: dead chrome -- the inert Model override input and the footer
# "u" hint advertised on rows where the action is a no-op.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_skill_editor_model_override_is_read_only():
    """The field has no runtime effect in v1: render it disabled (still
    visible for SKILL.md round-tripping) instead of live-and-inert."""
    state = _editor_state(model="gpt-4o")
    app = _EditorHost(mode="editor", editor_state=state)
    async with app.run_test() as pilot:
        model_input = pilot.app.query_one("#library-skill-model", Input)
        assert model_input.disabled is True
        assert model_input.value == "gpt-4o"


@pytest.mark.asyncio
async def test_footer_u_hint_only_registered_on_search_row():
    """task-420: the u action hard-gates on the Search/RAG row; the footer
    hint must not advertise it anywhere else.

    F-012 update: non-search rows no longer register an EMPTY set -- they
    advertise the one key that works there (``/`` focus search). The
    task-420 contract being pinned here is that ``u`` (and the
    evidence-card keys) appear ONLY on the Search row.
    """
    app = _build_test_app()
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = _FakeSkillsScopeService(available=[], blocked=[])
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)

        screen.query_one("#library-row-browse-skills").press()
        await pilot.pause()
        await pilot.pause()
        await _wait_for_condition(
            pilot,
            lambda: screen.focused is screen.query_one("#library-skills-filter"),
            message="Empty Skills did not settle on its filter",
        )
        source, shortcuts = screen._footer_shortcut_registration
        # Empty Skills enters its filter; the footer describes typing there.
        assert screen.focused is screen.query_one("#library-skills-filter")
        assert ("", "typing in field") in shortcuts
        assert all(key != "u" for key, _label in shortcuts)

        screen.query_one("#library-row-browse-search").press()
        await pilot.pause()
        await pilot.pause()
        source, shortcuts = screen._footer_shortcut_registration
        assert any(key == "u" for key, _label in shortcuts)


# ---------------------------------------------------------------------------
# task-421: the two non-reviewable quarantine states (manifest error /
# unsupported path) left the trust panel with every button disabled and no
# way forward -- they must render remediation guidance naming the on-disk
# location.
# ---------------------------------------------------------------------------


def test_skill_trust_remediation_copy_covers_no_exit_states():
    from tldw_chatbook.Widgets.Library.library_skills_canvas import (
        skill_trust_remediation_copy,
    )

    manifest = skill_trust_remediation_copy(
        "quarantined_manifest_error", "/tmp/store/skills/demo"
    )
    assert "/tmp/store/skills/demo" in manifest
    assert "manifest" in manifest.lower()
    paths = skill_trust_remediation_copy(
        "quarantined_unsupported_path", "/tmp/store/skills/demo"
    )
    assert "/tmp/store/skills/demo" in paths
    assert "unsupported" in paths.lower()
    # Reviewable / healthy states render no remediation block.
    assert skill_trust_remediation_copy("trusted", "/tmp/x") == ""
    assert skill_trust_remediation_copy("quarantined_modified", "/tmp/x") == ""


@pytest.mark.asyncio
async def test_skill_editor_trust_panel_renders_remediation_for_manifest_error():
    """Task 5: ``quarantined_manifest_error`` now has a real in-panel
    recovery (Reset), so the remediation line is a short "reset to start
    over" pointer instead of task-421's "go inspect the files by hand /
    maybe delete the trust store" guidance -- the Reset button itself
    drives the actual recovery, reusing the same
    ``#library-skills-trust-reset`` id the list header's standalone Reset
    action uses (only one view is ever mounted at a time)."""
    state = _editor_state(trust_status="quarantined_manifest_error", trust_blocked=True)
    app = _EditorHost(
        mode="editor", editor_state=state, skill_path="/tmp/store/skills/demo"
    )
    async with app.run_test() as pilot:
        remediation = pilot.app.query_one("#library-skill-trust-remediation", Static)
        text = str(remediation.renderable)
        assert "manifest" in text.lower()
        assert "reset" in text.lower()
        reset_button = pilot.app.query_one("#library-skill-work-trust-reset", Button)
        assert reset_button is not None


# ---------------------------------------------------------------------------
# task-422: import row polish -- folder browse, stale-state reset on list
# re-entry, and a direct path to the imported skill's trust panel.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_skills_import_row_renders_folder_browse_button():
    app = _CanvasHost(_two_row_state(), import_open=True)
    async with app.run_test() as pilot:
        assert pilot.app.query_one("#library-skills-import-browse-folder", Button)


def test_reset_skill_editor_state_preserves_import_receipt():
    """Ordinary editor cleanup cannot dismiss an import receipt."""
    fake = SimpleNamespace(
        _skills_state=SimpleNamespace(
            view="editor",
            detail={},
            original_name="",
            editor_state=None,
            dirty=True,
            status="x",
            conflict=False,
            active_review=None,
            confirming_delete=False,
            scroll_pending=False,
            editor_armed=True,
        ),
        _library_skills_import_open=True,
        _library_skills_import_path="/stale",
        _library_skills_import_status="Please enter a file or folder path.",
        _library_skills_import_review_name="stale-skill",
        _invalidate_library_skill_detail_generation=lambda: None,
    )
    LibraryScreen._reset_library_skill_editor_state(fake)
    assert fake._library_skills_import_open is True
    assert fake._library_skills_import_path == "/stale"
    assert fake._library_skills_import_status == "Please enter a file or folder path."
    assert fake._library_skills_import_review_name == "stale-skill"


def test_reset_skill_editor_state_clears_trust_reset_confirm_flag():
    """Review finding (Spec 1 T5): arming the trust-reset confirm (from the
    editor's manifest_error panel or the list header) and then leaving the
    editor left ``_skills_state.trust_confirming_reset`` armed -- the
    confirm-gated Reset row could then reappear unprompted in another view.
    Mirrors ``test_reset_skill_editor_state_preserves_import_receipt`` above."""
    fake = SimpleNamespace(
        _skills_state=SimpleNamespace(
            view="editor",
            detail={},
            original_name="",
            editor_state=None,
            dirty=True,
            status="x",
            conflict=False,
            active_review=None,
            confirming_delete=False,
            scroll_pending=False,
            editor_armed=True,
            trust_confirming_reset=True,
        ),
        _library_skills_import_open=False,
        _library_skills_import_path="",
        _library_skills_import_status="",
        _library_skills_import_review_name="",
        _invalidate_library_skill_detail_generation=lambda: None,
    )
    LibraryScreen._reset_library_skill_editor_state(fake)
    assert fake._skills_state.trust_confirming_reset is False


@pytest.mark.asyncio
async def test_skills_import_success_offers_review_button():
    app = _CanvasHost(
        _two_row_state(),
        import_open=True,
        import_status='Imported "demo" · re-review it in the trust panel',
        import_review_name="demo",
    )
    async with app.run_test() as pilot:
        review = pilot.app.query_one("#library-skills-import-review", Button)
        assert "demo" in str(review.label)


def _as_current_screen(fake):
    """Make a fake screen the attached, current one (TASK-42012).

    ``_library_screen_is_current`` returns False for a screen it cannot
    prove attached and on top, so a fake handler test opts in explicitly.
    """
    fake.is_attached = True
    if not hasattr(fake, "app"):
        fake.app = SimpleNamespace()
    fake.app.screen = fake
    return fake


@pytest.mark.asyncio
async def test_handle_library_skills_import_review_opens_editor():
    worker_calls: list[dict] = []
    fake = _as_current_screen(SimpleNamespace(
        _skills_state=SimpleNamespace(view="list", selected_skill_name=""),
        _library_skill_import_coordinator=LibrarySkillImportCoordinator(
            SimpleNamespace()
        ),
        _library_skills_import_review_name="demo",
        _library_selected_row_id="",
        _flush_library_skill_save=AsyncMock(return_value=True),
        _reset_library_skill_editor_state=lambda: None,
        _refresh_library_skill_detail=lambda name: None,
        run_worker=lambda coro, **kwargs: worker_calls.append(kwargs),
        refresh=lambda recompose=False: None,
    ))
    event = SimpleNamespace(stop=lambda: None)
    await LibraryScreen.handle_library_skills_import_review(fake, event)
    assert fake._skills_state.selected_skill_name == "demo"
    assert fake._skills_state.view == "editor"
    assert worker_calls and worker_calls[0]["group"] == "library_skill_detail"


@pytest.mark.asyncio
async def test_handle_library_skills_import_browse_folder_pushes_directory_dialog():
    pushed: list[Any] = []
    fake = _as_current_screen(SimpleNamespace(
        app=SimpleNamespace(push_screen=lambda dialog, cb=None: pushed.append(dialog)),
    ))
    event = SimpleNamespace(stop=lambda: None)
    LibraryScreen.handle_library_skills_import_browse_folder(fake, event)
    assert pushed and type(pushed[0]).__name__ == "SelectDirectory"


# ---------------------------------------------------------------------------
# task-424: keyboard accelerators (Ctrl+S save, Escape back-with-guard),
# create-editor Name focus, and upfront name-format guidance.
# ---------------------------------------------------------------------------


def test_library_screen_binds_skill_editor_keys():
    # BINDINGS mixes plain tuples with `Binding(...)` objects (the
    # RAG-36 evidence-card keys) -- read the key off either shape.
    keys = {
        binding[0] if isinstance(binding, tuple) else binding.key
        for binding in LibraryScreen.BINDINGS
    }
    assert "ctrl+s" in keys
    assert "escape" in keys


def _bind_editor_active(fake):
    """Bind the real editor-active predicate onto a SimpleNamespace fake."""
    fake._library_skill_editor_active = lambda: (
        LibraryScreen._library_skill_editor_active(fake)
    )
    fake._library_skill_save_available = lambda: (
        LibraryScreen._library_skill_save_available(fake)
    )
    return fake


def _skill_save_target_fake(row_id: str, pane_id: str):
    """A fake whose focused control sits inside ``pane_id``, with the real
    ``_library_editor_save_target`` and ``_library_focus_within`` bound."""
    from types import MethodType

    focused = SimpleNamespace(id="library-skill-description")
    focused.ancestors_with_self = [focused, SimpleNamespace(id=pane_id)]
    fake = _bind_editor_active(
        SimpleNamespace(
            _skills_state=SimpleNamespace(view="editor"),
            _library_selected_row_id=row_id,
            focused=focused,
            _file_notes_active=lambda: False,
            _media_state=SimpleNamespace(editing=False, editing_analysis=False),
            _library_prompt_editor_active=lambda: False,
        )
    )
    fake._library_focus_within = MethodType(LibraryScreen._library_focus_within, fake)
    fake._library_editor_save_target = MethodType(
        LibraryScreen._library_editor_save_target, fake
    )
    # The notes branch is the last test; no note is open here.
    fake.check_action = lambda action, params: (
        False
        if action == "library_notes_save"
        else LibraryScreen.check_action(fake, action, params)
    )
    return fake


def test_check_action_gates_skill_editor_keys_to_editor():
    """task-424's two editor keys, gated to the open skill editor.

    TASK-34000.40 (N-33), rewritten 2026-10-27: the skill's Ctrl+S is now the
    screen's one ``library_editor_save`` binding, gated on the skill editor
    holding FOCUS (ADR-299 rule (d)) -- clean or dirty, since a clean editor
    answers "Saved — no changes." (ruling T9-g). The old ``library_skill_save`` gate
    ("a save is available", focus anywhere, the Skills list included) went
    with its binding. Pinned live by
    ``test_library_ctrl_s_saves_in_every_editor_skills.py``.
    """
    in_editor = _skill_save_target_fake(
        LIBRARY_ROW_BROWSE_SKILLS, "library-skill-work-pane"
    )
    assert LibraryScreen.check_action(in_editor, "library_editor_save", ()) is True
    beside_it = _skill_save_target_fake(LIBRARY_ROW_BROWSE_SKILLS, "library-skills-canvas")
    assert LibraryScreen.check_action(beside_it, "library_editor_save", ()) is False
    on_media = _skill_save_target_fake("browse-media", "library-skill-work-pane")
    assert LibraryScreen.check_action(on_media, "library_editor_save", ()) is False
    assert LibraryScreen.check_action(on_media, "library_skill_back", ()) is False
    fake_list = _bind_editor_active(
        SimpleNamespace(
            _skills_state=SimpleNamespace(view="list"),
            _library_selected_row_id=LIBRARY_ROW_BROWSE_SKILLS,
        )
    )
    assert LibraryScreen.check_action(fake_list, "library_skill_back", ()) is False


def test_action_library_skill_save_kicks_save_worker():
    worker_calls: list[dict] = []
    fake = _bind_editor_active(
        SimpleNamespace(
            _skills_state=SimpleNamespace(
                view="editor",
                conflict=False,
                confirming_delete=False,
                mutation_in_flight=False,
                dirty=True,
                selected_skill_name="demo",
            ),
            _library_selected_row_id=LIBRARY_ROW_BROWSE_SKILLS,
            _snapshot_library_skill_live_fields=lambda: None,
            _sync_library_skill_lifecycle_actions=lambda: None,
            _run_library_skill_save=lambda: None,
            run_worker=lambda coro, **kwargs: worker_calls.append(kwargs),
        )
    )
    fake._begin_library_skill_save = lambda: LibraryScreen._begin_library_skill_save(
        fake
    )
    LibraryScreen.action_library_skill_save(fake)
    LibraryScreen.action_library_skill_save(fake)
    assert worker_calls and worker_calls[0]["group"] == "library_skill_save"
    assert len(worker_calls) == 1


@pytest.mark.asyncio
async def test_action_library_skill_back_honors_dirty_guard():
    vetoes: list[bool] = []
    fake = _bind_editor_active(
        SimpleNamespace(
            _skills_state=SimpleNamespace(view="editor", more_actions_open=False),
            _library_selected_row_id=LIBRARY_ROW_BROWSE_SKILLS,
            _flush_library_skill_save=AsyncMock(return_value=False),
            _notify_skill_dirty_veto=lambda: vetoes.append(True),
        )
    )
    fake._exit_library_skill_editor_guarded = lambda: (
        LibraryScreen._exit_library_skill_editor_guarded(fake)
    )
    await LibraryScreen.action_library_skill_back(fake)
    assert vetoes == [True]

    resets: list[bool] = []
    refreshes: list[bool] = []
    focus_calls: list[object] = []
    page_requests: list[SkillBrowseScope] = []
    clean = _bind_editor_active(
        SimpleNamespace(
            _skills_state=SimpleNamespace(view="editor", more_actions_open=False),
            _library_selected_row_id=LIBRARY_ROW_BROWSE_SKILLS,
            _flush_library_skill_save=AsyncMock(return_value=True),
            _reset_library_skill_editor_state=lambda: resets.append(True),
            _refresh_local_source_snapshot=lambda: None,
            _library_skills_browse_controller=SimpleNamespace(
                mutation_refresh_scope=SkillBrowseScope()
            ),
            _request_library_skills_browse=lambda scope: page_requests.append(scope),
            _sync_library_skills_reader_layout_from_shell=lambda **kwargs: None,
            _replace_library_reader_preference=lambda *args: None,
            refresh=lambda recompose=False: refreshes.append(recompose),
            # task-2856: the guarded exit now also arms the entry-focus
            # follow-up (``_arm_library_list_entry_focus`` -- sets the
            # pending flag THEN schedules ``_focus_library_list_entry``,
            # so an independent ``_refresh_local_source_snapshot`` worker
            # completing later can re-request the focus after ITS OWN
            # recompose too; see ``_apply_local_source_snapshot``).
            _library_pending_list_entry_focus=False,
            _library_pending_list_entry_media_return=None,
            _library_list_entry_focus_generation=0,
            _focus_library_list_entry=lambda: None,
            call_after_refresh=lambda callback, *args: focus_calls.append(
                (callback, args)
            ),
            # ``_arm_library_list_entry_focus`` also arms a settle-window
            # timer (task-2856) -- a real ``set_timer`` needs a widget
            # actually mounted in a running App, which this bare fake
            # isn't.
            set_timer=lambda delay, callback: timer_calls.append((delay, callback)),
            _disarm_library_list_entry_focus=lambda: None,
            # task-3800: ``_arm_library_list_entry_focus`` reads this
            # __init__-only attribute (PR #1410's stored-timer-handle guard,
            # see its docstring) before scheduling a new timer, to stop any
            # prior one first. This SimpleNamespace bypasses ``__init__``
            # entirely (task-3022's fixture-bypass shape), so every
            # __init__-only attribute the guarded-exit path touches must be
            # supplied here explicitly -- this one was missing, raising
            # ``AttributeError`` instead of exercising the guard.
            _library_list_entry_focus_timer=None,
            _library_list_entry_focus_retry_timer=None,
            focused=None,
            _library_media_return_candidate=lambda receipt: False,
            _focus_library_list_entry_if_current=lambda generation: None,
            # wave-7 (media series): the same seam now writes
            # ``self._media_state.successful_focus_ownership``, so this
            # bypassed-construction fake needs the nested state object to
            # EXIST. Before the media state PR that write landed as a plain
            # attribute creation on this ``SimpleNamespace`` and passed
            # silently -- the recipe's seventh bypass shape, reaching a fake
            # that names no media field at all because a SHARED shell seam
            # reads one.
            _media_state=SimpleNamespace(successful_focus_ownership=None),
        )
    )
    timer_calls: list[object] = []
    clean._exit_library_skill_editor_guarded = lambda: (
        LibraryScreen._exit_library_skill_editor_guarded(clean)
    )
    clean._arm_library_list_entry_focus = lambda: (
        LibraryScreen._arm_library_list_entry_focus(clean)
    )
    await LibraryScreen.action_library_skill_back(clean)
    assert resets == [True]
    assert page_requests == [SkillBrowseScope()]
    assert refreshes == []
    assert len(focus_calls) == 1
    assert clean._library_pending_list_entry_focus is True
    assert len(timer_calls) == 1


@pytest.mark.asyncio
async def test_action_library_skill_back_closes_more_actions_before_exit():
    focused: list[bool] = []
    syncs: list[bool] = []
    fake = _bind_editor_active(
        SimpleNamespace(
            _skills_state=SimpleNamespace(view="editor", more_actions_open=True),
            _library_selected_row_id=LIBRARY_ROW_BROWSE_SKILLS,
            _sync_library_skill_lifecycle_actions=lambda: syncs.append(True),
            query_one=lambda selector, kind=None: SimpleNamespace(
                focus=lambda: focused.append(True)
            ),
        )
    )

    await LibraryScreen.action_library_skill_back(fake)

    assert fake._skills_state.more_actions_open is False
    assert syncs == [True]
    assert focused == [True]


@pytest.mark.asyncio
async def test_create_skill_editor_focuses_name_field():
    app = _build_test_app()
    app.library_new_profile_admission = False
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = _FakeSkillsScopeService(available=[], blocked=[])
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-create-skill").press()
        await pilot.pause()
        await pilot.pause()
        await pilot.pause()
        assert screen.query_one("#library-skill-name", Input).has_focus


@pytest.mark.asyncio
async def test_create_skill_name_placeholder_states_format():
    state = _editor_state(name="")
    app = _EditorHost(mode="editor", editor_state=state, is_create=True)
    async with app.run_test() as pilot:
        name_input = pilot.app.query_one("#library-skill-name", Input)
        assert "lowercase" in name_input.placeholder


# ---------------------------------------------------------------------------
# Code-review follow-ups (xhigh workflow review of the skills UX branch).
# ---------------------------------------------------------------------------


def test_delete_arm_patches_actions_and_scrolls_confirm_copy():
    """Delete disclosure keeps the draft mounted and reveals its receipt."""
    scrolls: list[bool] = []
    syncs: list[bool] = []
    fake = SimpleNamespace(
        _skills_state=SimpleNamespace(
            view="editor",
            selected_skill_name="x",
            confirming_delete=False,
            editor_armed=True,
        ),
        _snapshot_library_skill_live_fields=lambda: None,
        _sync_library_skill_lifecycle_actions=lambda: syncs.append(True),
        query_one=lambda selector: SimpleNamespace(
            scroll_visible=lambda: scrolls.append(True)
        ),
        is_mounted=True,
    )
    LibraryScreen.handle_library_skill_delete(fake, SimpleNamespace(stop=lambda: None))
    assert fake._skills_state.confirming_delete is True
    assert syncs == [True]
    assert scrolls == [True]


def test_delete_cancel_snapshots_and_patches_without_recompose():
    """Cancel preserves live edits while returning to saved-clean actions."""
    snapshots: list[bool] = []
    syncs: list[bool] = []
    fake = SimpleNamespace(
        _skills_state=SimpleNamespace(confirming_delete=True, editor_armed=True),
        _snapshot_library_skill_live_fields=lambda: snapshots.append(True),
        _sync_library_skill_lifecycle_actions=lambda: syncs.append(True),
        query_one=lambda selector, kind=None: SimpleNamespace(focus=lambda: None),
        is_mounted=True,
    )
    LibraryScreen.handle_library_skill_delete_cancel(
        fake, SimpleNamespace(stop=lambda: None)
    )
    assert fake._skills_state.confirming_delete is False
    assert snapshots == [True]
    assert syncs == [True]


@pytest.mark.asyncio
async def test_confirm_delete_recompose_scrolls_confirm_row_into_view():
    """Review finding: on a tall editor the confirm row sits below the fold.
    With scroll_to_actions armed in confirm mode the canvas scrolls it in."""
    state = _editor_state()
    app = _EditorHost(
        mode="editor",
        editor_state=state,
        confirming_delete=True,
        scroll_to_actions=True,
    )
    async with app.run_test(size=(80, 12)) as pilot:
        await pilot.pause()
        await pilot.pause()
        canvas = pilot.app.query_one("#library-skills-canvas")
        assert canvas.scroll_offset.y > 0
        # The confirm row must actually be the anchor that is visible.
        assert pilot.app.query_one("#library-skill-delete-confirm-copy", Static)


def test_ctrl_s_does_not_save_during_delete_confirm():
    """Review finding: Ctrl+S fired a save while only Delete/Cancel were
    shown. The accelerator must no-op during the delete confirmation."""
    worker_calls: list[dict] = []
    fake = _bind_editor_active(
        SimpleNamespace(
            _skills_state=SimpleNamespace(
                view="editor", conflict=False, confirming_delete=True
            ),
            _library_selected_row_id=LIBRARY_ROW_BROWSE_SKILLS,
            _save_library_skill=lambda: None,
            run_worker=lambda coro, **kwargs: worker_calls.append(kwargs),
        )
    )
    LibraryScreen.action_library_skill_save(fake)
    assert worker_calls == []


@pytest.mark.asyncio
async def test_import_browse_folder_clears_stale_status_and_review():
    """Review finding: picking a new folder left the previous import's
    success status and 'Review …' button showing against the new path."""
    pushed: dict = {}
    coordinator = LibrarySkillImportCoordinator(SimpleNamespace())
    coordinator.open_draft()
    coordinator.update(
        status='Imported "old" · re-review it in the trust panel',
        review_name="old",
    )
    fake = _as_current_screen(SimpleNamespace(
        _library_skill_import_coordinator=coordinator,
        _library_skills_import_generation=0,
        _library_skills_import_in_flight=False,
        _library_skills_import_open=True,
        _library_selected_row_id=LIBRARY_ROW_BROWSE_SKILLS,
        _library_skills_import_path="",
        _library_skills_import_status='Imported "old" · re-review it in the trust panel',
        _library_skills_import_review_name="old",
        refresh=lambda recompose=False: None,
        app=SimpleNamespace(
            push_screen=lambda dialog, cb=None: pushed.update(dialog=dialog, cb=cb)
        ),
    ))
    LibraryScreen.handle_library_skills_import_browse_folder(
        fake, SimpleNamespace(stop=lambda: None)
    )
    await pushed["cb"](Path("/new/folder"))
    assert coordinator.snapshot.path == "/new/folder"
    assert coordinator.snapshot.status == ""
    assert coordinator.snapshot.review_name == ""


@pytest.mark.asyncio
async def test_import_browse_file_clears_stale_status_and_review():
    """Same stranding via the file 'Browse…' variant."""
    pushed: dict = {}
    coordinator = LibrarySkillImportCoordinator(SimpleNamespace())
    coordinator.open_draft()
    coordinator.update(
        status='Imported "old" · re-review it in the trust panel',
        review_name="old",
    )
    fake = _as_current_screen(SimpleNamespace(
        _library_skill_import_coordinator=coordinator,
        _library_skills_import_generation=0,
        _library_skills_import_in_flight=False,
        _library_skills_import_open=True,
        _library_selected_row_id=LIBRARY_ROW_BROWSE_SKILLS,
        _library_skills_import_path="",
        _library_skills_import_status='Imported "old" · re-review it in the trust panel',
        _library_skills_import_review_name="old",
        refresh=lambda recompose=False: None,
        app=SimpleNamespace(
            push_screen=lambda dialog, cb=None: pushed.update(dialog=dialog, cb=cb)
        ),
    ))
    LibraryScreen.handle_library_skills_import_browse(
        fake, SimpleNamespace(stop=lambda: None)
    )
    await pushed["cb"](Path("/new/file/SKILL.md"))
    assert coordinator.snapshot.path == "/new/file/SKILL.md"
    assert coordinator.snapshot.status == ""
    assert coordinator.snapshot.review_name == ""


@pytest.mark.asyncio
async def test_late_skill_browse_callback_cannot_replace_accepted_import_outcome():
    """A picker opened before admission cannot write after that generation ran."""
    pushed: dict = {}
    fake = _as_current_screen(SimpleNamespace(
        _library_skills_import_generation=4,
        _library_skills_import_in_flight=False,
        _library_skills_import_path="/accepted",
        _library_skills_import_status='Imported "accepted" · re-review it in the trust panel',
        _library_skills_import_review_name="accepted",
        refresh=lambda recompose=False: None,
        app=SimpleNamespace(
            push_screen=lambda dialog, cb=None: pushed.update(dialog=dialog, cb=cb)
        ),
    ))
    LibraryScreen.handle_library_skills_import_browse(
        fake, SimpleNamespace(stop=lambda: None)
    )
    fake._library_skills_import_generation += 1

    await pushed["cb"](Path("/stale/picker/SKILL.md"))

    assert fake._library_skills_import_path == "/accepted"
    assert (
        fake._library_skills_import_status
        == 'Imported "accepted" · re-review it in the trust panel'
    )
    assert fake._library_skills_import_review_name == "accepted"


def test_skill_import_cancel_handler_fails_closed_while_operation_runs():
    """The handler preserves accepted state even if a disabled event is forced."""
    statuses: list[str] = []
    fake = _as_current_screen(SimpleNamespace(
        _library_skills_import_in_flight=True,
        _library_skills_import_open=True,
        _library_skills_import_path="/accepted",
        _library_skills_import_status="Inspecting/importing…",
        _library_skills_import_review_name="",
        _apply_library_skills_import_status=statuses.append,
    ))

    LibraryScreen.handle_library_skills_import_cancel(
        fake, SimpleNamespace(stop=lambda: None)
    )

    assert fake._library_skills_import_open is True
    assert fake._library_skills_import_path == "/accepted"
    assert statuses == ["An import is already in progress."]


@pytest.mark.asyncio
async def test_skill_import_unexpected_failure_releases_admission_with_outcome():
    """An unclassified worker failure cannot strand the running state."""
    coordinator = LibrarySkillImportCoordinator(SimpleNamespace())
    coordinator.open_draft()
    assert coordinator.claim("/skill") is True
    coordinator._import = AsyncMock(side_effect=RuntimeError("boom"))

    await coordinator.run(
        "/skill", runtime_app=SimpleNamespace(screen=SimpleNamespace())
    )

    assert coordinator.snapshot.in_flight is False
    assert coordinator.snapshot.status == "Could not import that skill."


# ---------------------------------------------------------------------------
# PR #750 review (Qodo): aggregate cap on the trust preview so many changed
# files can't build/render an unbounded string.
# ---------------------------------------------------------------------------


def test_trust_review_preview_caps_file_count():
    from tldw_chatbook.Widgets.Library.library_skills_canvas import (
        _TRUST_REVIEW_PREVIEW_MAX_FILES,
        skill_trust_review_preview,
    )

    n = _TRUST_REVIEW_PREVIEW_MAX_FILES + 5
    review = {
        "changed_files": [f"f{i}.md" for i in range(n)],
        "current_files": {f"f{i}.md": "body" for i in range(n)},
    }
    preview = skill_trust_review_preview(review)
    rendered = preview.count("── f")
    assert rendered == _TRUST_REVIEW_PREVIEW_MAX_FILES
    assert "5 more file" in preview
    assert "omitted" in preview


def test_trust_review_preview_caps_total_size():
    from tldw_chatbook.Widgets.Library.library_skills_canvas import (
        _TRUST_REVIEW_PREVIEW_FILE_CHAR_CAP,
        _TRUST_REVIEW_PREVIEW_TOTAL_CHAR_CAP,
        skill_trust_review_preview,
    )

    # A handful of near-max-per-file blocks that together blow the total
    # budget: rendering must stop and note the omission. The budget is soft
    # (checked before each file), so output can exceed it by at most one
    # capped file -- but growth is bounded, not proportional to file count.
    review = {
        "changed_files": [f"big{i}.md" for i in range(10)],
        "current_files": {f"big{i}.md": "x" * 3900 for i in range(10)},
    }
    preview = skill_trust_review_preview(review)
    assert len(preview) <= (
        _TRUST_REVIEW_PREVIEW_TOTAL_CHAR_CAP + _TRUST_REVIEW_PREVIEW_FILE_CHAR_CAP + 500
    )
    assert "omitted" in preview
    assert preview.count("── big") < 10


def test_trust_review_preview_within_caps_unchanged():
    from tldw_chatbook.Widgets.Library.library_skills_canvas import (
        skill_trust_review_preview,
    )

    review = {
        "changed_files": ["SKILL.md", "notes.md"],
        "current_files": {"SKILL.md": "body text", "notes.md": "notes"},
    }
    preview = skill_trust_review_preview(review)
    assert "body text" in preview
    assert "notes" in preview
    assert "omitted" not in preview


# ---------------------------------------------------------------------------
# Task 5 (skills-foundation): list-header trust action dispatch and the
# confirm-gated Reset, tested direct-method style against a SimpleNamespace
# stand-in for ``self`` (mirrors ``test_action_library_skill_save_kicks_save_worker``
# above).
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_trust_action_setup_dispatches_bootstrap():
    calls = []
    fake = SimpleNamespace(
        _library_selected_row_id=LIBRARY_ROW_BROWSE_SKILLS,
        _begin_library_skill_trust_setup=lambda: calls.append("setup"),
        _unlock_library_skill_trust=lambda: None,
        run_worker=lambda coro, **k: None,
    )
    button = SimpleNamespace(trust_action="setup")
    LibraryScreen.handle_library_skills_trust_action(
        fake, SimpleNamespace(stop=lambda: None, button=button)
    )
    assert calls == ["setup"]


def test_open_first_blocked_skill_uses_source_wide_off_page_target():
    worker_calls = []
    fake = SimpleNamespace(
        _library_skills_browse_controller=SimpleNamespace(
            first_blocked_skill_name="blocked-off-page",
            retained_items=[{"name": "visible-safe", "trust_blocked": False}],
        ),
        _open_library_skill_editor_for_review=lambda name: ("open", name),
        run_worker=lambda work, **kwargs: worker_calls.append((work, kwargs)),
    )

    LibraryScreen._open_first_blocked_skill(fake)

    assert worker_calls == [
        (
            ("open", "blocked-off-page"),
            {"exclusive": True, "group": "library_skill_review_open"},
        )
    ]


def test_reset_requires_confirmation():
    fake = SimpleNamespace(
        _skills_state=SimpleNamespace(trust_confirming_reset=False),
        refresh=lambda recompose=False: None,
        is_mounted=True,
    )
    LibraryScreen.handle_library_skills_trust_reset_request(
        fake, SimpleNamespace(stop=lambda: None)
    )
    assert fake._skills_state.trust_confirming_reset is True


# -- F-019: the skill editor's accelerators advertise themselves ---------


@pytest.mark.asyncio
async def test_skill_editor_shows_ctrl_s_and_escape_hints_inline():
    """F-019: the editor's ctrl+s/escape bindings (task-424) were
    advertised nowhere; a dim inline hint line carries them now, matching
    the file-notes git panel's guide line."""
    app = _EditorHost(mode="editor", editor_state=_editor_state())
    async with app.run_test() as pilot:
        hints = str(
            pilot.app.query_one("#library-skill-editor-hints", Static).renderable
        )
        assert "ctrl+s" in hints
        assert "esc" in hints.lower()


@pytest.mark.asyncio
async def test_skill_editor_hints_hidden_where_ctrl_s_is_gated_off():
    """ctrl+s does not save during the conflict banner or the delete
    confirmation (the Save button is gone in both), so the hint line must
    not advertise it there -- an advertised-but-dead key is the F-018/F-019
    defect class."""
    conflict_app = _EditorHost(
        mode="editor", editor_state=_editor_state(), conflict=True
    )
    async with conflict_app.run_test() as pilot:
        assert len(pilot.app.query("#library-skill-editor-hints")) == 0

    delete_app = _EditorHost(
        mode="editor", editor_state=_editor_state(), confirming_delete=True
    )
    async with delete_app.run_test() as pilot:
        assert len(pilot.app.query("#library-skill-editor-hints")) == 0


# -- F-018: every disabled Library button says why -----------------------


@pytest.mark.asyncio
async def test_skill_editor_discard_tooltip_explains_its_disabled_state():
    """Discard is absent when irrelevant and self-describing when dirty."""
    clean_app = _EditorHost(mode="editor", editor_state=_editor_state())
    async with clean_app.run_test() as pilot:
        assert not pilot.app.query_one("#library-skill-discard", Button).display

    dirty_app = _EditorHost(mode="editor", editor_state=_editor_state(), dirty=True)
    async with dirty_app.run_test() as pilot:
        discard = pilot.app.query_one("#library-skill-discard", Button)
        assert discard.disabled is False
        assert "without saving" in str(discard.tooltip).lower()


@pytest.mark.asyncio
async def test_skill_trust_buttons_carry_reason_tooltips():
    """F-018: the trust panel's Unlock/Review/Approve explain their
    disabled state per trust status, and describe the action when enabled."""
    # Trusted + clean: all three disabled, each with a reason.
    app = _EditorHost(
        mode="editor", editor_state=_editor_state(), trust_details_open=True
    )
    async with app.run_test() as pilot:
        unlock = pilot.app.query_one("#library-skill-trust-unlock", Button)
        review = pilot.app.query_one("#library-skill-trust-review", Button)
        approve = pilot.app.query_one("#library-skill-trust-approve", Button)
        assert unlock.disabled is True
        assert "isn't locked" in str(unlock.tooltip)
        assert review.disabled is True
        assert "isn't trust-blocked" in str(review.tooltip)
        assert approve.disabled is True
        assert "review" in str(approve.tooltip).lower()

    # Locked: Unlock becomes available with an action tooltip.
    locked_app = _EditorHost(
        mode="editor",
        editor_state=_editor_state(trust_status="trust_locked", trust_blocked=True),
    )
    async with locked_app.run_test() as pilot:
        unlock = pilot.app.query_one("#library-skill-trust-unlock", Button)
        assert unlock.disabled is False
        assert "unlock" in str(unlock.tooltip).lower()

    # Blocked + reviewable + an active review: Review and Approve available.
    review_app = _EditorHost(
        mode="editor",
        editor_state=_editor_state(
            trust_status="quarantined_modified", trust_blocked=True
        ),
        active_review={"changed_files": ["SKILL.md"]},
    )
    async with review_app.run_test() as pilot:
        review = pilot.app.query_one("#library-skill-trust-review", Button)
        approve = pilot.app.query_one("#library-skill-trust-approve", Button)
        assert review.disabled is False
        assert approve.disabled is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "interruption", [None, "cancel", "route", "generation", "backend_failure", "search"]
)
async def test_library_retry_recovers_immediately_through_real_posture_worker(
    tmp_path, monkeypatch, interruption
):
    """Retry refreshes real blocked rows only while its worker still owns the page."""
    from textual.app import App
    from textual.worker import WorkerCancelled
    from keyring.errors import KeyringError
    from Tests.Skills.test_skill_trust_keyring_autounlock import _fresh_service
    from Tests.Skills.test_skill_trust_service import (
        FakeSecureKeyring,
        _service,
    )
    from tldw_chatbook.Skills_Interop import skill_trust_service as service_module
    from tldw_chatbook.Skills_Interop import skill_trust_store as store_module
    from tldw_chatbook.Skills_Interop.skill_trust_store import (
        KeyringSkillTrustGenerationMarkerStore,
        KeyringSkillTrustKeyCache,
    )
    from tldw_chatbook.css.Themes.themes import ThemeVariableDefaultsMixin

    class RecoveringKeyring(FakeSecureKeyring):
        failed = False
        gate_reads = False

        def get_password(self, service_name, username):
            if self.gate_reads:
                retry_started.set()
                assert retry_release.wait(30), "Retry keyring gate was not released."
            reads.append((service_name, threading.get_ident()))
            if self.failed:
                raise KeyringError("keyring locked")
            return super().get_password(service_name, username)

    class GatedSkillsScopeService(SkillsScopeService):
        async def list_skills(self, **kwargs):
            if kwargs.get("query") == "newer":
                search_started.set()
                assert search_release.wait(30), "Newer search gate was not released."
            return await super().list_skills(**kwargs)

    search_started = threading.Event()
    search_release = threading.Event()
    reads = []
    retry_started = threading.Event()
    retry_release = threading.Event()
    backend = RecoveringKeyring()
    # The backend validator identifies the installed secure backend namespace.
    RecoveringKeyring.__module__ = FakeSecureKeyring.__module__
    cache = KeyringSkillTrustKeyCache(keyring_backend=backend)
    marker = KeyringSkillTrustGenerationMarkerStore(keyring_backend=backend)
    setup, skills_dir = _service(tmp_path, key_cache=cache)
    setup.trust_store.marker_store = marker
    await LocalSkillsService(store_dir=tmp_path, trust_service=setup).create_skill(
        name="demo", content="# Demo\n"
    )
    setup.bootstrap_trust()
    setup.enable_keyring_convenience()
    fresh = _fresh_service(
        tmp_path, skills_dir, KeyringSkillTrustKeyCache(keyring_backend=backend)
    )
    fresh.trust_store.marker_store = KeyringSkillTrustGenerationMarkerStore(
        keyring_backend=backend
    )
    reads.clear()
    # Neither the automatic cooldown nor store TTL can expire during this test.
    clock = SimpleNamespace(monotonic=lambda: 100.0)
    monkeypatch.setattr(service_module, "time", clock)
    monkeypatch.setattr(store_module, "time", clock)
    backend.failed = True
    local_service = LocalSkillsService(store_dir=tmp_path, trust_service=fresh)
    scope_service = GatedSkillsScopeService(local_service=local_service)
    scope = SkillBrowseScope(query="demo", sort="status")
    initial_page = await asyncio.to_thread(
        lambda: asyncio.run(
            scope_service.list_skills(
                mode="local", limit=20, query="demo", sort="status"
            )
        )
    )
    assert initial_page["blocked_total"] == 1
    assert initial_page["skills"][0]["trust_blocked"] is True
    instance = SimpleNamespace(
        app_config={},
        local_skill_trust_service=fresh,
        skills_scope_service=scope_service,
    )

    class Subject(LibraryScreen):
        def compose(self):
            yield LibrarySkillsListCanvas(
                state=self._build_library_skills_state(),
                trust_posture=self._skills_state.trust_posture,
                id="library-skills-canvas",
            )

        def on_mount(self, event):
            event.prevent_default()
            self._refresh_library_skills_trust_posture()

        async def on_unmount(self):
            pass

    class Host(ThemeVariableDefaultsMixin, App):
        def on_mount(self):
            self.subject = Subject(instance)
            self.subject._library_selected_row_id = LIBRARY_ROW_BROWSE_SKILLS
            self.subject._skills_state.view = "list"
            controller = self.subject._library_skills_browse_controller
            result = build_skill_browse_result(scope, initial_page)
            controller.scope = scope
            controller.result = controller.applied_result = result
            controller.retained_items = result.items
            controller.freshness = "fresh"
            self.push_screen(self.subject)

    host = Host()
    async with host.run_test(size=(110, 44)) as pilot:
        await pilot.pause()
        await host.workers.wait_for_complete()
        await pilot.pause()
        screen = host.subject
        assert screen._skills_state.trust_posture == "unavailable"
        assert screen._build_library_skills_state().blocked_total == 1
        assert screen._build_library_skills_state().rows[0].blocked is True
        button = screen.query_one("#library-skills-trust-action", Button)
        assert str(button.label) == "Retry"
        assert {name for name, _thread in reads} == {
            "tldw_chatbook.skill_trust.keys",
            "tldw_chatbook.skill_trust",
        }
        initial_reads = len(reads)
        controller = screen._library_skills_browse_controller
        prior_page = controller.applied_result
        backend.failed = interruption == "backend_failure"
        backend.gate_reads = True
        button.focus()
        try:
            await pilot.press("enter")
            await _wait_for_condition(
                pilot, retry_started.is_set, message="Retry did not reach the keyring."
            )
            if interruption == "cancel":
                cancelled = screen.workers.cancel_group(
                    screen, "library_skills_trust_posture"
                )
            elif interruption == "route":
                from tldw_chatbook.Library.library_shell_state import (
                    LIBRARY_ROW_BROWSE_CONVERSATIONS,
                )

                screen._library_selected_row_id = LIBRARY_ROW_BROWSE_CONVERSATIONS
            elif interruption == "generation":
                screen._library_snapshot_state_generation += 1
            elif interruption == "search":
                filter_input = screen.query_one("#library-skills-filter", Input)
                filter_input.value = "newer"
                filter_input.focus()
                await pilot.press("enter")
                await _wait_for_condition(
                    pilot,
                    search_started.is_set,
                    message="The newer Enter-submitted filter did not reach its service.",
                )
                assert controller.scope.query == "newer"
                assert controller.applied_result.scope.query == "demo"
        finally:
            retry_release.set()
        if interruption == "search":
            try:
                await _wait_for_condition(
                    pilot,
                    lambda: screen._skills_state.trust_posture == "ready",
                    message="Retry did not finish while the newer search was held.",
                )
                assert controller.scope.query == "newer"
                assert (
                    screen.query_one("#library-skills-filter", Input).value == "newer"
                )
            finally:
                search_release.set()
            await pilot.pause()
            await host.workers.wait_for_complete()
            await _wait_for_condition(
                pilot,
                lambda: controller.freshness == "fresh",
                message="The preserved newer search did not finish.",
            )
            assert controller.applied_result.scope == SkillBrowseScope(
                query="newer", sort="status"
            )
            assert screen.query_one("#library-skills-filter", Input).value == "newer"
            assert screen._build_library_skills_state().rows == ()
            assert controller.blocked_total == 0
            return
        if interruption == "cancel":
            with pytest.raises(WorkerCancelled):
                await host.workers.wait_for_complete(cancelled)
        else:
            await host.workers.wait_for_complete()
        if interruption != "backend_failure":
            await _wait_for_condition(
                pilot,
                lambda: fresh._keys is not None,
                message="The released Retry did not unlock the trust service.",
            )
        await pilot.pause()
        if interruption is not None:
            assert controller.applied_result is prior_page
            assert controller.freshness == "fresh"
            assert screen._build_library_skills_state().blocked_total == 1
            assert screen._build_library_skills_state().rows[0].blocked is True
            return
        assert screen._skills_state.trust_posture == "ready"
        await _wait_for_condition(
            pilot,
            lambda: screen._build_library_skills_state().blocked_total == 0,
            message="Retry left the skill page's blocked total stale.",
        )
        state = screen._build_library_skills_state()
        assert state.rows[0].blocked is False
        assert state.rows[0].trust_glyph == "✓"
        assert state.actions_disabled is False
        assert controller.applied_result.scope == scope
        assert "ready" in str(
            screen.query_one("#library-skills-trust-header", Static).content
        )
        assert len(reads) == initial_reads + 2
        assert all(thread_id != threading.get_ident() for _name, thread_id in reads)
        assert fresh.status_for_skill("demo").trust_status == "trusted"


@pytest.mark.asyncio
async def test_owned_skill_mount_is_literal_read_only_with_manage_and_standalone_neighbor():
    owned = dataclasses.replace(
        _editor_state(body="[red] package body"),
        plugin_owned=True,
        plugin_installation_id="owned-install",
        plugin_component_id="skill:review",
    )
    app = _ProductionEditorHost(mode="editor", editor_state=owned)
    async with app.run_test(size=(80, 24)) as pilot:
        canvas = app.query_one(LibrarySkillsListCanvas)
        assert not canvas.query("#library-skill-save")
        assert not canvas.query("#library-skill-trust-review")
        assert not canvas.query("#library-skill-body")
        manage = canvas.query_one("#library-skill-manage-plugin", Button)
        manage.focus()
        await pilot.pause()
        assert manage in app.screen._compositor.visible_widgets
        await canvas.set_editor_mode("advanced")
        assert not canvas.query("#library-skill-save")
    standalone = _ProductionEditorHost(mode="editor", editor_state=_editor_state())
    async with standalone.run_test():
        assert standalone.query_one("#library-skill-save", Button)
        assert standalone.query_one("#library-skill-body", TextArea)
