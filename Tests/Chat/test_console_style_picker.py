"""Tests for ``ConsoleStylePickerModal`` and its Console palette wiring
(image-gen P2b, Task 4).

Modal-level tests use a bare ``App[None]`` harness with ``push_screen(...,
callback=...)``. The picker follows the shared Console picker interaction
shape -- filter ``Input``, synthetic Up/Down
highlight, Enter-selects, Escape-cancels -- minus the injected async
search callable (the searched set is the small, static, in-memory
``BUILTIN_TEMPLATES`` table, so filtering is synchronous with no debounce).

Screen-level tests mirror ``Tests/UI/test_console_system_prompt.py``'s
palette-launch tests (``test_console_command_provider_lists_insert_prompt_
and_edit_system_prompt`` / ``test_action_open_console_prompt_insert_opens_
picker_with_empty_query``) using the same full ``ConsoleHarness`` app, since
the palette action under test (``action_open_console_style_insert``) is a
near-verbatim mirror of ``action_open_console_prompt_insert``.
"""

from __future__ import annotations

import pytest
from textual.app import App
from textual.widgets import Button, Input, Static

from Tests.UI.test_console_native_chat_flow import _configure_native_ready_console
from Tests.UI.test_destination_shells import _build_test_app, _wait_for_selector
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Chat.console_command_grammar import (
    KIND_COMMAND,
    default_console_registry,
)
from tldw_chatbook.Chat.console_generate_image import parse_generate_image_args
from tldw_chatbook.Media_Creation import generation_templates as gt
from tldw_chatbook.Media_Creation.generation_templates import (
    BUILTIN_TEMPLATES,
    GenerationTemplate,
)
from tldw_chatbook.UI.console_command_provider import ConsoleCommandProvider
from tldw_chatbook.Widgets.Console import ConsoleComposerBar
from tldw_chatbook.Widgets.Console import console_style_picker_modal as picker_module
from tldw_chatbook.Widgets.Console.console_style_picker_modal import (
    DETAIL_EMPTY_COPY,
    DETAIL_STATIC_ID,
    EMPTY_STORE_COPY,
    FILTER_INPUT_ID,
    FOOTER_HINT_COPY,
    HINT_STATIC_ID,
    ROW_CLASS,
    ROW_ID_PREFIX,
    ConsoleStylePickerModal,
    format_style_preview,
    search_style_templates,
)

# ---------------------------------------------------------------------------
# Modal-level: filtering (pure helper).
# ---------------------------------------------------------------------------


def test_search_style_templates_empty_query_returns_all_thirteen():
    results = search_style_templates("")
    assert len(results) == 13
    assert len(BUILTIN_TEMPLATES) == 13


def test_search_style_templates_filters_by_id_prefix():
    results = search_style_templates("style_")
    assert {t.id for t in results} == {
        "style_anime",
        "style_watercolor",
        "style_cyberpunk",
    }


def test_search_style_templates_filters_by_name_substring():
    results = search_style_templates("water")
    assert [t.id for t in results] == ["style_watercolor"]


def test_search_style_templates_filters_by_category_case_insensitive():
    results = search_style_templates("CHAT")
    assert {t.id for t in results} == {"chat_character_visual", "chat_scene_visual"}


def test_search_style_templates_unknown_query_returns_empty():
    assert search_style_templates("zzz-no-such-style") == []


# ---------------------------------------------------------------------------
# Modal-level: widget behavior (bare App harness).
# ---------------------------------------------------------------------------


class ModalHarness(App[None]):
    CSS = """
    Screen {
        layout: vertical;
    }
    """

    def __init__(self) -> None:
        super().__init__()
        self.dismissed_with = "not-called"

    def capture(self, value) -> None:
        self.dismissed_with = value


@pytest.mark.asyncio
async def test_modal_renders_all_thirteen_templates_unfiltered():
    app = ModalHarness()
    async with app.run_test(size=(100, 40)) as pilot:
        await app.push_screen(ConsoleStylePickerModal(), callback=app.capture)
        await pilot.pause()

        rows = app.screen.query(f".{'console-style-picker-row'}")
        assert len(rows) == 13


@pytest.mark.asyncio
async def test_modal_row_shows_name_category_and_id():
    """Uses `chat_scene_visual` deliberately: its category ("Chat") is NOT a
    substring of its name ("Scene Visualization"), unlike `style_anime`
    (name "Anime Style" already contains "Style", the same string as its
    own category) -- that overlap let a prior version of this assertion
    pass even if the category were silently missing from the label."""
    app = ModalHarness()
    async with app.run_test(size=(100, 40)) as pilot:
        await app.push_screen(ConsoleStylePickerModal(), callback=app.capture)
        await pilot.pause()

        row = app.screen.query_one(f"#{ROW_ID_PREFIX}chat_scene_visual", Button)
        label = row.label.plain
        assert "Scene Visualization" in label
        assert "Chat" in label
        assert "chat_scene_visual" in label


@pytest.mark.asyncio
async def test_modal_typing_filters_rows_by_id_prefix():
    app = ModalHarness()
    async with app.run_test(size=(100, 40)) as pilot:
        await app.push_screen(ConsoleStylePickerModal(), callback=app.capture)
        await pilot.pause()

        filter_input = app.screen.query_one(f"#{FILTER_INPUT_ID}", Input)
        filter_input.value = "style_"
        # Debounced (task-15476): the row list only re-renders once the
        # filter settles, not on every keystroke.
        await pilot.pause(picker_module.SEARCH_DEBOUNCE_SECONDS + 0.1)

        rows = app.screen.query(".console-style-picker-row")
        assert len(rows) == 3
        assert app.screen.query_one(f"#{ROW_ID_PREFIX}style_anime", Button)
        assert app.screen.query_one(f"#{ROW_ID_PREFIX}style_watercolor", Button)
        assert app.screen.query_one(f"#{ROW_ID_PREFIX}style_cyberpunk", Button)


@pytest.mark.asyncio
async def test_modal_unmatched_filter_shows_empty_copy():
    app = ModalHarness()
    async with app.run_test(size=(100, 40)) as pilot:
        await app.push_screen(ConsoleStylePickerModal(), callback=app.capture)
        await pilot.pause()

        filter_input = app.screen.query_one(f"#{FILTER_INPUT_ID}", Input)
        filter_input.value = "zzz-no-such-style"
        # Debounced (task-15476): the empty state only appears once the
        # filter settles.
        await pilot.pause(picker_module.SEARCH_DEBOUNCE_SECONDS + 0.1)

        empty = app.screen.query_one("#console-style-picker-empty", Static)
        assert str(empty.renderable) == EMPTY_STORE_COPY


# ---------------------------------------------------------------------------
# AC3: template preview detail line.
# ---------------------------------------------------------------------------


def test_format_style_preview_includes_base_and_negative_prompt():
    template = GenerationTemplate(
        id="t",
        name="T",
        category="C",
        description="",
        base_prompt="a dragon, epic fantasy",
        negative_prompt="blurry, low quality",
    )
    preview = format_style_preview(template)
    assert "a dragon, epic fantasy" in preview
    assert "blurry, low quality" in preview


def test_format_style_preview_omits_negative_line_when_blank():
    template = GenerationTemplate(
        id="t",
        name="T",
        category="C",
        description="",
        base_prompt="x",
        negative_prompt="",
    )
    preview = format_style_preview(template)
    assert "Negative:" not in preview


def test_format_style_preview_truncates_long_snippets():
    long_prompt = "word " * 60  # far past the 90-char snippet cap
    template = GenerationTemplate(
        id="t",
        name="T",
        category="C",
        description="",
        base_prompt=long_prompt,
        negative_prompt="",
    )
    preview = format_style_preview(template)
    prompt_line = next(
        line for line in preview.splitlines() if line.startswith("Prompt:")
    )
    # "Prompt: " prefix + the (<=90-char, ellipsis-terminated) snippet.
    assert len(prompt_line) <= len("Prompt: ") + 90
    assert prompt_line.endswith("…")


def test_format_style_preview_preserves_bracket_text_literally():
    """A template whose prompt text itself looks like markup must survive
    `format_style_preview` byte-for-byte -- the widget rendering it
    (`markup=False`) is what keeps it from being interpreted, not this
    function stripping/escaping anything."""
    template = GenerationTemplate(
        id="t",
        name="T",
        category="C",
        description="",
        base_prompt="a [red]dramatic[/red] scene",
        negative_prompt="[bold]ugly[/bold]",
    )
    preview = format_style_preview(template)
    assert "a [red]dramatic[/red] scene" in preview
    assert "[bold]ugly[/bold]" in preview


@pytest.mark.asyncio
async def test_modal_detail_shows_preview_of_first_row_on_open():
    app = ModalHarness()
    async with app.run_test(size=(100, 40)) as pilot:
        await app.push_screen(ConsoleStylePickerModal(), callback=app.capture)
        await pilot.pause()

        detail = app.screen.query_one(f"#{DETAIL_STATIC_ID}", Static)
        first_template = search_style_templates("")[0]
        assert str(detail.renderable) == format_style_preview(first_template)


@pytest.mark.asyncio
async def test_modal_detail_updates_when_highlight_moves():
    app = ModalHarness()
    async with app.run_test(size=(100, 40)) as pilot:
        await app.push_screen(ConsoleStylePickerModal(), callback=app.capture)
        await pilot.pause()

        await pilot.press("down")
        await pilot.pause()

        detail = app.screen.query_one(f"#{DETAIL_STATIC_ID}", Static)
        second_template = search_style_templates("")[1]
        assert str(detail.renderable) == format_style_preview(second_template)


@pytest.mark.asyncio
async def test_modal_detail_shows_placeholder_when_no_matches():
    app = ModalHarness()
    async with app.run_test(size=(100, 40)) as pilot:
        await app.push_screen(ConsoleStylePickerModal(), callback=app.capture)
        await pilot.pause()

        filter_input = app.screen.query_one(f"#{FILTER_INPUT_ID}", Input)
        filter_input.value = "zzz-no-such-style"
        # Debounced (task-15476): the detail preview only clears once the
        # filter settles.
        await pilot.pause(picker_module.SEARCH_DEBOUNCE_SECONDS + 0.1)

        detail = app.screen.query_one(f"#{DETAIL_STATIC_ID}", Static)
        assert str(detail.renderable) == DETAIL_EMPTY_COPY


@pytest.mark.asyncio
async def test_modal_detail_disables_markup_interpretation(monkeypatch):
    """Repo trap: labels/tooltips render markup by default -- pin that the
    detail Static is built with `markup=False` so a template containing
    `[red]`-style bracket text can never be interpreted as Rich markup."""
    malicious = GenerationTemplate(
        id="malicious",
        name="Malicious",
        category="Custom",
        description="",
        base_prompt="[red]bold[/red] injected",
        negative_prompt="",
    )
    monkeypatch.setattr(
        picker_module,
        "get_all_templates",
        lambda: {"malicious": malicious},
        raising=False,
    )
    app = ModalHarness()
    async with app.run_test(size=(100, 40)) as pilot:
        await app.push_screen(ConsoleStylePickerModal(), callback=app.capture)
        await pilot.pause()

        detail = app.screen.query_one(f"#{DETAIL_STATIC_ID}", Static)
        assert detail._render_markup is False
        assert "[red]bold[/red] injected" in str(detail.renderable)


@pytest.mark.asyncio
async def test_modal_lists_user_defined_template_after_merge(monkeypatch):
    """AC4 integration: a config-section-defined user template shows up in
    the picker's row list AND its preview, exactly like a builtin."""
    gt.reset_templates_cache()
    monkeypatch.setattr(
        gt,
        "_read_style_config_section",
        lambda: {
            "my_glow": {
                "name": "My Glow",
                "category": "Custom",
                "base_prompt": "{{subject}}, soft glow lighting",
                "negative_prompt": "harsh lighting",
            }
        },
        raising=False,
    )
    gt.get_all_templates(reload=True)
    try:
        app = ModalHarness()
        async with app.run_test(size=(100, 40)) as pilot:
            await app.push_screen(
                ConsoleStylePickerModal(initial_query="my_glow"), callback=app.capture
            )
            await pilot.pause()

            row = app.screen.query_one(f"#{ROW_ID_PREFIX}my_glow", Button)
            assert "My Glow" in row.label.plain
            assert "Custom" in row.label.plain

            detail = app.screen.query_one(f"#{DETAIL_STATIC_ID}", Static)
            assert "soft glow lighting" in str(detail.renderable)
            assert "harsh lighting" in str(detail.renderable)
    finally:
        gt.reset_templates_cache()


@pytest.mark.asyncio
async def test_modal_row_click_dismisses_with_id_and_name():
    app = ModalHarness()
    async with app.run_test(size=(100, 40)) as pilot:
        await app.push_screen(ConsoleStylePickerModal(), callback=app.capture)
        await pilot.pause()

        await pilot.click(f"#{ROW_ID_PREFIX}style_anime")
        await pilot.pause()

    assert app.dismissed_with == {"id": "style_anime", "name": "Anime Style"}


@pytest.mark.asyncio
async def test_modal_enter_on_highlighted_row_dismisses_with_that_record():
    app = ModalHarness()
    async with app.run_test(size=(100, 40)) as pilot:
        await app.push_screen(
            ConsoleStylePickerModal(initial_query="style_"), callback=app.capture
        )
        await pilot.pause()

        await pilot.press("down")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()

    # "style_" narrows to anime/watercolor/cyberpunk in BUILTIN_TEMPLATES'
    # declared order; one Down from row 0 lands on the second: watercolor.
    assert app.dismissed_with == {"id": "style_watercolor", "name": "Watercolor Style"}


@pytest.mark.asyncio
async def test_modal_escape_dismisses_none():
    app = ModalHarness()
    async with app.run_test(size=(100, 40)) as pilot:
        await app.push_screen(ConsoleStylePickerModal(), callback=app.capture)
        await pilot.pause()
        await pilot.press("escape")

    assert app.dismissed_with is None


@pytest.mark.asyncio
async def test_modal_filter_has_focus_on_open():
    app = ModalHarness()
    async with app.run_test(size=(100, 40)) as pilot:
        await app.push_screen(ConsoleStylePickerModal(), callback=app.capture)
        await pilot.pause()

        filter_input = app.screen.query_one(f"#{FILTER_INPUT_ID}", Input)
        assert filter_input.has_focus


def test_modal_css_blocks_pinned_in_source_and_bundle():
    """`ConsoleStylePickerModal`'s ids/classes must be styled in BOTH the
    module source (`_agentic_terminal.tcss`) and the generated bundle
    (`tldw_cli_modular.tcss`) -- proves `build_css.py` was re-run after the
    source edit, mirroring the skill picker's own dual-file CSS-parity test."""
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    agentic_terminal = (
        repo_root / "tldw_chatbook" / "css" / "components" / "_agentic_terminal.tcss"
    ).read_text(encoding="utf-8")
    bundled_stylesheet = (
        repo_root / "tldw_chatbook" / "css" / "tldw_cli_modular.tcss"
    ).read_text(encoding="utf-8")

    for text in (agentic_terminal, bundled_stylesheet):
        for selector in (
            "ConsoleStylePickerModal {",
            "#console-style-picker-modal {",
            f"#{FILTER_INPUT_ID} {{",
            f"#{FILTER_INPUT_ID}:focus {{",
            ".console-style-picker-row {",
            ".console-style-picker-row-highlighted {",
            "#console-style-picker-empty {",
            "#console-style-picker-detail {",
        ):
            assert selector in text, f"missing CSS for {selector!r}"


# ---------------------------------------------------------------------------
# Screen-level: command palette + composer insert.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_console_command_provider_lists_insert_image_style():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(180, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        provider = ConsoleCommandProvider(screen=console, match_style=None)

        hits = [hit async for hit in provider.search("insert image style")]
        matching = [hit for hit in hits if "Insert image style" in str(hit.text)]
        assert matching, "expected an 'Insert image style…' palette hit"
        assert matching[0].command == console.action_open_console_style_insert


@pytest.mark.asyncio
async def test_action_open_console_style_insert_opens_picker():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(180, 48)) as pilot:
        console = host.screen_stack[-1]
        baseline_depth = len(host.screen_stack)
        await _wait_for_selector(console, pilot, "#console-native-composer")

        console.action_open_console_style_insert()
        await pilot.pause(0.2)

        assert len(host.screen_stack) == baseline_depth + 1
        picker = host.screen_stack[-1]
        filter_input = picker.query_one(f"#{FILTER_INPUT_ID}", Input)
        assert filter_input.value == ""


@pytest.mark.asyncio
async def test_action_open_console_style_insert_is_unavailable_when_ephemeral():
    """F5 (task-9 review): this picker's only purpose is to insert an
    `@style` token into a `/generate-image` draft -- offering it in a
    temporary chat teases a command that can never run there (the
    dispatcher now refuses it). Refuses with the registry reason instead
    of opening the picker -- and still opens normally otherwise (the
    control)."""
    from tldw_chatbook.Chat.console_ephemeral import blocked_reason

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(180, 48)) as pilot:
        console = host.screen_stack[-1]
        baseline_depth = len(host.screen_stack)
        await _wait_for_selector(console, pilot, "#console-native-composer")
        store = console._ensure_console_chat_store()
        temp = store.create_session(title="Temp", ephemeral=True)
        store.switch_session(temp.id)

        notified: list = []
        console.app_instance.notify = lambda message, **kwargs: notified.append(
            (message, kwargs)
        )

        console.action_open_console_style_insert()
        await pilot.pause(0.2)

        assert len(host.screen_stack) == baseline_depth, "the picker must not open"
        assert notified == [
            (blocked_reason("generate-image", ephemeral=True), {"severity": "warning"})
        ]

        # Control: a normal (non-ephemeral) session still opens the picker.
        normal = store.create_session(title="Normal")
        store.switch_session(normal.id)
        notified.clear()

        console.action_open_console_style_insert()
        await pilot.pause(0.2)

        assert len(host.screen_stack) == baseline_depth + 1
        assert notified == []


@pytest.mark.asyncio
async def test_style_picker_selection_inserts_style_token_into_draft():
    """An empty draft is prefixed with the command word AND the style token
    (Major review fix): the old behavior of inserting a bare `@style_anime `
    with no command word ahead of it was never a valid `/generate-image`
    invocation -- it would ship to the LLM as plain chat text."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(180, 48)) as pilot:
        console = host.screen_stack[-1]
        baseline_depth = len(host.screen_stack)
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)

        console.action_open_console_style_insert()
        await pilot.pause(0.2)
        assert len(host.screen_stack) == baseline_depth + 1

        row = host.screen.query_one(f"#{ROW_ID_PREFIX}style_anime", Button)
        row.scroll_visible(animate=False, immediate=True)
        await pilot.pause()
        assert row.is_mounted and row.display and not row.disabled
        assert row.parent.content_region.contains_region(row.region)
        assert host.get_widget_at(row.region.x, row.region.y)[0] is row
        assert await pilot.click(row)
        await pilot.pause(0.2)

        assert len(host.screen_stack) == baseline_depth, (
            "the picker must have dismissed"
        )
        assert composer.draft_text() == "/generate-image @style_anime "


@pytest.mark.asyncio
async def test_style_picker_insert_composes_valid_command_after_command_word():
    """The insert must land the `@style` token right AFTER the command word,
    never before it: `ConsoleCommandRegistry.parse` only recognizes drafts
    that START with `/`, so prepending the token ahead of an already-typed
    `/generate-image ...` draft would silently stop it from parsing as a
    command at all (Major review fix -- this test replaces a prior version
    that pinned exactly that broken composition)."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(180, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("/generate-image a red dragon")

        console.action_open_console_style_insert()
        await pilot.pause(0.2)

        await pilot.click(f"#{ROW_ID_PREFIX}style_anime")
        await pilot.pause(0.2)

        assert composer.draft_text() == "/generate-image @style_anime a red dragon"


@pytest.mark.asyncio
async def test_style_picker_insert_replaces_existing_leading_style_token():
    """A draft that already carries a leading `@style` token gets that token
    REPLACED, not stacked -- closes the undisclosed last-wins double-style
    edge the reviewer flagged (both tokens surviving into the parsed args
    would silently pick whichever `parse_generate_image_args` sees last)."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(180, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("/generate-image :swarmui @old a red dragon")

        console.action_open_console_style_insert()
        await pilot.pause(0.2)

        row = host.screen.query_one(f"#{ROW_ID_PREFIX}style_anime", Button)
        row.scroll_visible(animate=False, immediate=True)
        await pilot.pause()
        assert row.is_mounted and row.display and not row.disabled
        assert row.parent.content_region.contains_region(row.region)
        assert host.get_widget_at(row.region.x, row.region.y)[0] is row
        assert await pilot.click(row)
        await pilot.pause(0.2)

        assert (
            composer.draft_text()
            == "/generate-image :swarmui @style_anime a red dragon"
        )


@pytest.mark.asyncio
async def test_style_picker_insert_result_parses_as_generate_image_command():
    """Closes the insert-to-send gap at the actual choke point: the
    post-insert draft must round-trip through `ConsoleCommandRegistry.parse`
    (exactly what dispatch runs on Send) as a `generate-image` command, and
    `parse_generate_image_args` must recover the chosen style AND the
    original prompt text -- not just "look right" as a string."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(180, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("/generate-image a red dragon")

        console.action_open_console_style_insert()
        await pilot.pause(0.2)

        await pilot.click(f"#{ROW_ID_PREFIX}style_anime")
        await pilot.pause(0.2)

        draft = composer.draft_text()
        registry = default_console_registry()
        parse = registry.parse(draft)
        assert parse.kind == KIND_COMMAND
        assert parse.name == "generate-image"

        args = parse_generate_image_args(parse.args)
        assert args.style == "style_anime"
        assert args.prompt == "a red dragon"


@pytest.mark.asyncio
async def test_style_picker_escape_leaves_draft_untouched():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(180, 48)) as pilot:
        console = host.screen_stack[-1]
        baseline_depth = len(host.screen_stack)
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("/generate-image a red dragon")

        console.action_open_console_style_insert()
        await pilot.pause(0.2)
        assert len(host.screen_stack) == baseline_depth + 1

        await pilot.press("escape")
        await pilot.pause(0.1)

        assert len(host.screen_stack) == baseline_depth
        assert composer.draft_text() == "/generate-image a red dragon"


@pytest.mark.asyncio
async def test_style_picker_footer_hint_and_scroll_visible_on_highlight(monkeypatch):
    monkeypatch.setattr(
        picker_module,
        "get_all_templates",
        lambda: BUILTIN_TEMPLATES,
        raising=False,
    )
    app = ModalHarness()
    scrolled: list[str] = []
    orig_scroll = Button.scroll_visible

    def track_scroll(self, *args, **kwargs):
        if self.has_class(ROW_CLASS):
            scrolled.append(self.id or "")
        return orig_scroll(self, *args, **kwargs)

    monkeypatch.setattr(Button, "scroll_visible", track_scroll)

    async with app.run_test(size=(100, 20)) as pilot:
        await app.push_screen(ConsoleStylePickerModal(), callback=app.capture)
        await pilot.pause()

        hint = app.screen.query_one(f"#{HINT_STATIC_ID}", Static)
        assert str(hint.renderable) == FOOTER_HINT_COPY
        scrolled.clear()

        for _ in range(8):
            await pilot.press("down")
        await pilot.pause()

    assert len(scrolled) >= 8
