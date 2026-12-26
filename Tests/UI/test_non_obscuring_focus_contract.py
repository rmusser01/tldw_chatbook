import re
from pathlib import Path

import pytest

from tldw_chatbook.css.build_css import CSS_MODULES


ROOT = Path(__file__).resolve().parents[2]
CSS_DIR = ROOT / "tldw_chatbook/css"
VARIABLES = ROOT / "tldw_chatbook/css/core/_variables.tcss"
RESET = ROOT / "tldw_chatbook/css/core/_reset.tcss"
BUTTONS = ROOT / "tldw_chatbook/css/components/_buttons.tcss"
FORMS = ROOT / "tldw_chatbook/css/components/_forms.tcss"
LISTS = ROOT / "tldw_chatbook/css/components/_lists.tcss"


def _detok(value: str) -> str:
    """Resolve the ADR-161 sizing-scale tokens to their literal values."""
    resolved = value
    for pattern, repl in (
        (r"\$ds-space-(\d+)", r"\1"),
        (r"\$ds-size-(\d+)", r"\1"),
        (r"\$ds-percent-(\d+)", r"\1%"),
        (r"\$ds-fr-(\d+)", r"\1fr"),
        (r"\$ds-width-full", "100%"),
        (r"\$ds-height-full", "100%"),
        (r"\$ds-width-fill", "1fr"),
        (r"\$ds-height-fill", "1fr"),
    ):
        resolved = re.sub(pattern, repl, resolved)
    return resolved


class _AgenticFamilySources:
    """ADR-161 task 10: the agentic terminal's vocabulary was carved into
    per-purpose source sheets (console/library/settings/home/destination,
    plus the ds-primitives family and the shared-shell chrome that stayed
    in the monolith). Contracts that read "the source" read the union --
    every rule exists in exactly one of these sheets."""

    _PATHS = (
        ROOT / "tldw_chatbook/css/components/_agentic_terminal.tcss",
        ROOT / "tldw_chatbook/css/components/_ds_primitives.tcss",
        ROOT / "tldw_chatbook/css/features/_console.tcss",
        ROOT / "tldw_chatbook/css/features/_console_panels.tcss",
        ROOT / "tldw_chatbook/css/features/_library.tcss",
        ROOT / "tldw_chatbook/css/features/_library_panels.tcss",
        ROOT / "tldw_chatbook/css/features/_library_rag_panels.tcss",
        ROOT / "tldw_chatbook/css/features/_library_notes_panels.tcss",
        ROOT / "tldw_chatbook/css/features/_settings.tcss",
        ROOT / "tldw_chatbook/css/features/_home.tcss",
        ROOT / "tldw_chatbook/css/layout/_destination.tcss",
    )

    def read_text(self, encoding: str = "utf-8") -> str:
        return _detok("\n".join(p.read_text(encoding=encoding) for p in self._PATHS))


AGENTIC = _AgenticFamilySources()
WIDGETS = ROOT / "tldw_chatbook/css/components/_widgets.tcss"
MESSAGES = ROOT / "tldw_chatbook/css/components/_messages.tcss"
CHAT = ROOT / "tldw_chatbook/css/features/_chat.tcss"
CONVERSATIONS = ROOT / "tldw_chatbook/css/features/_conversations.tcss"
SIDEBARS = ROOT / "tldw_chatbook/css/layout/_sidebars.tcss"
LAYOUT_TABS = ROOT / "tldw_chatbook/css/layout/_tabs.tcss"
BUNDLE = ROOT / "tldw_chatbook/css/tldw_cli_modular.tcss"

# TASK-25812 + ADR-161 task 10: the library/settings-owned rules were split
# out of the boot bundle into per-screen sheets the app loads lazily (the
# console sheet was dissolved -- its rules ride the bundle). Contracts that
# read "the generated CSS" read the union.
_SPLIT_SHEETS = tuple(
    ROOT / "tldw_chatbook/css" / name
    for name in (
        "screen_agentic_library.tcss",
        "screen_agentic_settings.tcss",
    )
)


def _bundle_union_text() -> str:
    return _detok(
        "\n".join(path.read_text(encoding="utf-8") for path in (BUNDLE, *_SPLIT_SHEETS))
    )


CODING = ROOT / "tldw_chatbook/css/features/_coding.tcss"
CODE_REPO = ROOT / "tldw_chatbook/css/features/_code_repo.tcss"
CONFIG_SEARCH = ROOT / "tldw_chatbook/css/features/config_search.tcss"
FEATURE_ALERTS = ROOT / "tldw_chatbook/css/features/feature_alerts.tcss"
NEW_INGEST = ROOT / "tldw_chatbook/css/features/_new_ingest.tcss"
WIZARDS = ROOT / "tldw_chatbook/css/features/_wizards.tcss"
#: ADR-161 task 8a: the wizard status-item rules (base + completed/active/
#: error) promote bare into the status family's owning sheet; the wizard
#: sheet keeps only Import's scoped `.warning` state.
STATUS = ROOT / "tldw_chatbook/css/components/_status.tcss"
EVALUATION_UNIFIED = ROOT / "tldw_chatbook/css/features/_evaluation_unified.tcss"
EMBEDDINGS = ROOT / "tldw_chatbook/css/features/_embeddings.tcss"
INGEST = ROOT / "tldw_chatbook/css/features/_ingest.tcss"
SETTINGS = ROOT / "tldw_chatbook/css/features/_settings.tcss"
TAB_DROPDOWN = ROOT / "tldw_chatbook/css/features/_tab_dropdown.tcss"
LLM_MANAGEMENT = ROOT / "tldw_chatbook/css/features/_llm-management.tcss"
MEDIA = ROOT / "tldw_chatbook/css/features/_media.tcss"
REPO_TREE_WIDGETS = ROOT / "tldw_chatbook/Widgets/Coding_Widgets/repo_tree_widgets.py"
CHATBOOKS_IMPROVED = ROOT / "tldw_chatbook/css/features/_chatbooks_improved.tcss"
CHATBOOKS_WINDOW_IMPROVED = ROOT / "tldw_chatbook/UI/Chatbooks_Window_Improved.py"
EMOJI_PICKER = ROOT / "tldw_chatbook/Widgets/emoji_picker.py"
ENHANCED_FILE_PICKER = ROOT / "tldw_chatbook/Widgets/enhanced_file_picker.py"
CONSOLE_MODAL_FILES = (
    ROOT / "tldw_chatbook/Widgets/Console/console_settings_modal.py",
    ROOT / "tldw_chatbook/Widgets/Console/console_edit_message_modal.py",
    ROOT / "tldw_chatbook/Widgets/Console/console_rename_session_modal.py",
    ROOT / "tldw_chatbook/Widgets/Console/console_save_as_modal.py",
    ROOT / "tldw_chatbook/Widgets/Console/console_workspace_switcher_modal.py",
)

BUNDLED_RESIDUAL_ACTIVE_SELECTED_CONTRACTS = (
    (LLM_MANAGEMENT, ".llm-nav-pane .llm-nav-button.-active"),
    (CODE_REPO, ".tree-node-selected"),
    (TAB_DROPDOWN, "#tab-dropdown-select SelectOverlay Option.-selected"),
)

SOURCE_ONLY_CSS_MODULES = (NEW_INGEST,)

#: TASK-33003.17, rewritten on purpose: `.selection-list--button-highlighted`
#: left this tuple and the two selector lists below. It is the unchecked box
#: under the cursor, not a selected state; the contract painted its X like a
#: checked one (Tests/UI/test_settings_discovered_model_toggle.py renders it).
NATIVE_CHOICE_SELECTED_MARKERS = (
    ".option-list--option-highlighted",
    ".selection-list--button-selected",
    ".selection-list--button-selected-highlighted",
    ".tree--cursor",
)

NATIVE_CHOICE_HOVER_MARKERS = (
    ".option-list--option-hover",
    ".tree--highlight-line",
)

# task-430 AC#1: the generic OptionList/Tree/SelectionList "selected" contract
# (assert_native_row_selected_state_contract, background: $surface) is close
# to invisible against the file picker dialog's own background. This
# id-scoped selector deliberately opts out of the neutral native-row contract
# in favor of the higher-contrast $ds-focus-bg/$ds-focus-fg readable-selected
# contract (assert_readable_selected_state_contract) -- see
# test_file_picker_list_highlight_uses_high_contrast_override_contract below.
NATIVE_CHOICE_HIGH_CONTRAST_OVERRIDES = (
    "#file-list-pane .option-list--option-highlighted",
    # TASK-14879: File Notes removes its perimeter outline, so the focused
    # Tree cursor intentionally carries the stronger workbench focus cue.
    "LibraryFileNotesWorkspace Tree:focus > .tree--cursor",
    # TASK-368: the discovered-model checkbox CHECKED glyph is a sanctioned
    # high-contrast override (scoped by id) so selected reads distinctly from the
    # empty unchecked box — the shared $surface/$text contract erases that.
    "#settings-discovered-models-list .selection-list--button-selected",
    "#settings-discovered-models-list .selection-list--button-selected-highlighted",
)

NATIVE_CHOICE_SETTINGS_OVERRIDES = (
    "#settings-workspace-persona-picker:focus > .option-list--option-highlighted",
    "#settings-workspace-profile-picker:focus > .option-list--option-highlighted",
    "#console-workspace-tree:focus > .tree--cursor",
)

# TASK-33065 / TASK-33003.6: where a list's highlighted row must read at 3:1
# against the other rows (the shared $surface highlight measured 1.0-1.12:1),
# it is an inverted bar -- the AA-pinned primary text tint as the fill, the
# panel colour as the label -- measured rendered by the owning tests
# (test_settings_theme_card_contrast.py, test_theme_contrast.py and
# test_console_session_settings.py / test_settings_configuration_hub.py).
NATIVE_CHOICE_BAR_OVERRIDES = (
    "#settings-theme-list > .option-list--option-highlighted",
    "ConsoleSettingsModal OptionList > .option-list--option-highlighted",
    "ConsoleSettingsModal OptionList:focus > .option-list--option-highlighted",
    "ConsoleModelPopover OptionList > .option-list--option-highlighted",
    "#settings-providers-models-card OptionList > .option-list--option-highlighted",
)


#: Compact native lists that drop the global focus outline put the focus cue
#: on the focused row instead (TASK-28226's two-row Console workspace tree;
#: #2707's Settings workspace pickers). The base highlighted rule still gives
#: the row its text style.
NATIVE_CHOICE_FOCUS_CUE_OVERRIDES = (
    # The inspector removes its outline; the focused cursor carries the cue.
    ".inspector-section-list:focus > .option-list--option-highlighted",
    "#console-workspace-tree:focus > .tree--cursor",
    "#library-media-trash-type-choices:focus > .option-list--option-highlighted",
    "#settings-workspace-persona-picker:focus > .option-list--option-highlighted",
    "#settings-workspace-profile-picker:focus > .option-list--option-highlighted",
)


def assert_native_choice_focus_cue_contract(block: str) -> None:
    assert "outline: heavy" not in block
    assert "reverse" not in block
    assert "$primary" not in block
    assert "$accent" not in block
    assert "background: $ds-focus-bg;" in block
    assert "color: $ds-focus-fg;" in block


def assert_native_choice_bar_contract(block: str) -> None:
    assert "reverse" not in block
    assert re.search(r"background: \$(text-primary|ds-active-fg);", block), block
    assert "color: $ds-surface-panel;" in block
    assert "text-style: bold;" in block


def css_blocks(text: str, selector: str) -> list[str]:
    """Return CSS rule bodies whose selector lists contain selector."""
    uncommented = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    blocks = []
    for match in re.finditer(r"\{(?P<body>[^{}]*)\}", uncommented, flags=re.DOTALL):
        prefix = uncommented[: match.start()]
        selector_start = max(prefix.rfind("}"), prefix.rfind(";")) + 1
        selector_text = prefix[selector_start : match.start()]
        selectors = [item.strip() for item in selector_text.split(",")]
        if selector in selectors:
            blocks.append(match.group("body"))
    return blocks


def css_selectors(text: str) -> list[str]:
    """Return every selector from CSS rule selector lists."""
    uncommented = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    selectors = []
    for match in re.finditer(r"\{(?P<body>[^{}]*)\}", uncommented, flags=re.DOTALL):
        prefix = uncommented[: match.start()]
        selector_start = max(prefix.rfind("}"), prefix.rfind(";")) + 1
        selector_text = prefix[selector_start : match.start()]
        selectors.extend(
            item.strip() for item in selector_text.split(",") if item.strip()
        )
    return selectors


def css_selectors_contain_class(
    selectors: list[str],
    class_selector: str,
) -> bool:
    """Return whether selectors contain an exact CSS class token."""
    token = re.compile(rf"{re.escape(class_selector)}(?![\w-])")
    return any(token.search(selector) is not None for selector in selectors)


def css_block(text: str, selector: str) -> str:
    """Return a CSS rule body whose selector list contains selector."""
    blocks = css_blocks(text, selector)
    if blocks:
        return blocks[0]
    raise AssertionError(f"Missing CSS block for {selector}")


def css_int_declaration(block: str, property_name: str) -> int:
    """Return an integer declaration from a CSS rule body.

    Args:
        block: CSS rule body to inspect.
        property_name: CSS property name whose integer value should be returned.

    Returns:
        The parsed integer value for the requested property.

    Raises:
        AssertionError: If the property is missing or not an integer declaration.
    """
    match = re.search(
        rf"^\s*{re.escape(property_name)}\s*:\s*(?P<value>\d+)\s*(?:!important\s*)?;",
        _detok(block),
        flags=re.MULTILINE,
    )
    if match is None:
        raise AssertionError(f"Missing integer CSS declaration for {property_name}")
    return int(match.group("value"))


def bundled_css_module_paths() -> set[Path]:
    """Return stylesheet module paths included by the generated app bundle."""
    return {
        (CSS_DIR / module).resolve()
        for module in CSS_MODULES
        if isinstance(module, str)
    }


def assert_non_obscuring_focus(block: str) -> None:
    assert "outline: heavy" not in block
    assert "reverse" not in block
    assert "text-style: bold underline;" in block


def assert_native_toggle_focus_contract(block: str) -> None:
    assert "outline: heavy" not in block
    assert "reverse" not in block
    assert "border: thick" not in block
    assert "$block-cursor" not in block
    assert "$block-hover" not in block
    assert "$primary" not in block
    assert "$accent" not in block
    assert "$warning" not in block
    assert "$error" not in block
    assert "background: $ds-focus-bg;" in block
    assert "color: $ds-focus-fg;" in block
    assert "text-style: bold underline;" in block


def assert_thin_input_focus(block: str) -> None:
    assert "outline: heavy" not in block
    assert "border: thick" not in block
    assert "border: solid $ds-input-focus-border;" in block
    assert "border-bottom: solid $ds-input-focus-accent;" in block
    assert "$error" not in block
    assert "$warning" not in block


def assert_thin_inline_input_focus(block: str) -> None:
    assert "outline: heavy" not in block
    assert "border: thick" not in block
    assert "border: round" not in block
    assert "border: solid $ds-input-focus-border;" in block
    assert "border-bottom: solid $ds-input-focus-accent;" in block
    assert "background: $ds-input-focus-bg;" in block
    assert "color: $ds-text-primary;" in block
    assert "$error" not in block
    assert "$warning" not in block


def assert_stable_solid_border_geometry(base: str, focus: str) -> None:
    for block in (base, focus):
        assert "border: thick" not in block
        assert "border: none" not in block
        assert "border: solid" in block
        assert "border-bottom: solid" in block


def assert_embeddings_focus_and_active_contracts(text: str) -> None:
    # The legacy embeddings nav/toggle/list-item selectors were removed with
    # the unreachable SearchWindow stack (task-253); the activity-log filter
    # button is the surviving selected-state contract in _embeddings.tcss.
    for selector in (".filter-button.active",):
        block = css_block(text, selector)
        assert "outline: heavy" not in block
        assert "$primary" not in block
        assert "$accent" not in block
        assert "background: $ds-focus-bg;" in block
        assert "color: $ds-focus-fg;" in block
        assert "text-style: bold underline;" in block

    for selector in (
        ".embeddings-list-item.-selected",
        "ModelListItem.-selected",
        "CollectionListItem.-selected",
    ):
        assert css_blocks(text, selector) == []


def assert_feature_nav_active_contract(block: str) -> None:
    assert "outline: heavy" not in block
    assert "reverse" not in block
    assert "$accent" not in block
    assert "$primary" not in block
    assert "background: $ds-focus-bg;" in block
    assert "color: $ds-focus-fg;" in block
    assert "text-style: bold underline;" in block


def assert_readable_selected_state_contract(block: str) -> None:
    assert "outline: heavy" not in block
    assert "reverse" not in block
    assert "$block-cursor" not in block
    assert "$block-hover" not in block
    assert "$accent" not in block
    assert "$primary" not in block
    assert "background: $ds-focus-bg;" in block
    assert "color: $ds-focus-fg;" in block
    assert "text-style: bold underline;" in block


def assert_no_dominant_selected_geometry(block: str) -> None:
    assert "border-left" not in block
    assert "border-right" not in block
    assert "border: thick" not in block
    assert "border: heavy" not in block


def assert_readable_inline_selected_state_contract(block: str) -> None:
    assert "outline: heavy" not in block
    assert "reverse" not in block
    assert "$accent" not in block
    assert "$primary" not in block
    assert "background: $surface;" in block
    assert "color: $text;" in block
    assert "text-style: bold underline;" in block


def assert_native_row_selected_state_contract(block: str) -> None:
    assert_readable_inline_selected_state_contract(block)
    assert_no_dominant_selected_geometry(block)
    assert "$block-cursor" not in block
    assert "$primary-background" not in block
    assert "$primary" not in block
    assert "$accent" not in block
    assert "$warning" not in block
    assert "$error" not in block


def assert_native_row_hover_state_contract(block: str) -> None:
    assert "outline: heavy" not in block
    assert "reverse" not in block
    assert "$block-hover" not in block
    assert "$block-cursor" not in block
    assert "$primary-background" not in block
    assert "$primary" not in block
    assert "$accent" not in block
    assert "$warning" not in block
    assert "$error" not in block
    # ADR-150's $ds-hover-bg/$ds-hover-fg are $surface-lighten-1/$text
    # (pinned in test_shared_button_hover_uses_non_obscuring_surface_contract).
    assert re.search(
        r"background: \$(surface|surface-lighten-1|ds-hover-bg);", block
    ), block
    assert re.search(r"color: \$(text|ds-hover-fg);", block), block


def assert_all_native_choice_selectors_follow_contracts(text: str) -> None:
    selected_selectors = [
        selector
        for selector in css_selectors(text)
        if any(marker in selector for marker in NATIVE_CHOICE_SELECTED_MARKERS)
        and selector not in NATIVE_CHOICE_HIGH_CONTRAST_OVERRIDES
        and selector not in NATIVE_CHOICE_SETTINGS_OVERRIDES
    ]
    assert selected_selectors
    for selector in selected_selectors:
        for block in css_blocks(text, selector):
            if selector in NATIVE_CHOICE_BAR_OVERRIDES:
                assert_native_choice_bar_contract(block)
            elif selector in NATIVE_CHOICE_FOCUS_CUE_OVERRIDES:
                assert_native_choice_focus_cue_contract(block)
            else:
                assert_native_row_selected_state_contract(block)

    hover_selectors = [
        selector
        for selector in css_selectors(text)
        if any(marker in selector for marker in NATIVE_CHOICE_HOVER_MARKERS)
    ]
    for selector in hover_selectors:
        for block in css_blocks(text, selector):
            assert_native_row_hover_state_contract(block)


def assert_all_native_tab_selectors_follow_contracts(text: str) -> None:
    active_selectors = [
        selector
        for selector in css_selectors(text)
        if ("Tab" in selector or "Tabs" in selector) and ".-active" in selector
    ]
    assert active_selectors
    for selector in active_selectors:
        for block in css_blocks(text, selector):
            assert_readable_selected_state_contract(block)


def assert_custom_widget_focus_contract(block: str) -> None:
    assert "outline: heavy" not in block
    assert "reverse" not in block
    assert "border: thick" not in block
    assert "$accent" not in block
    assert "$primary" not in block
    assert "$error" not in block
    assert "$warning" not in block
    assert "border: round $ds-focus-accent;" in block
    assert "background: $ds-focus-bg;" in block
    assert "color: $ds-focus-fg;" in block
    assert "text-style: bold underline;" in block


def assert_drop_zone_active_contract(text: str) -> None:
    block = css_block(text, ".drop-zone.active")
    assert "outline: heavy" not in block
    assert "reverse" not in block
    assert "border: thick" not in block
    assert "border-color:" not in block
    assert "transform:" not in block
    assert "box-shadow" not in block
    assert "$primary" not in block
    assert "$accent" not in block
    assert "background: $ds-focus-bg;" in block
    assert "border: round $ds-focus-accent;" in block
    assert "color: $ds-focus-fg;" in block
    assert "text-style: bold underline;" in block

    icon = css_block(text, ".drop-zone.active .drop-icon")
    assert "animation:" not in icon
    assert "$primary" not in icon
    assert "$accent" not in icon
    assert "color: $ds-focus-fg;" in icon
    assert "text-style: bold underline;" in icon

    message = css_block(text, ".drop-zone.active .drop-message")
    assert "$primary" not in message
    assert "$accent" not in message
    assert "color: $ds-focus-fg;" in message
    assert "text-style: bold underline;" in message


def assert_wizard_progress_active_contracts(text: str, scope: str = "") -> None:
    prefix = f"{scope} " if scope else ""
    number = css_block(text, f"{prefix}.step-number.active")
    assert "outline: heavy" not in number
    assert "reverse" not in number
    assert "border: thick" not in number
    assert "$primary" not in number
    assert "$accent" not in number
    assert "$warning" not in number
    assert "$error" not in number
    assert "background: $ds-focus-bg;" in number
    assert "border: round $ds-focus-accent;" in number
    assert "color: $ds-focus-fg;" in number
    assert "text-style: bold underline;" in number

    title = css_block(text, f"{prefix}.step-title.active")
    assert "outline: heavy" not in title
    assert "reverse" not in title
    assert "$primary" not in title
    assert "$accent" not in title
    assert "$warning" not in title
    assert "$error" not in title
    assert "color: $ds-focus-fg;" in title
    assert "text-style: bold underline;" in title

    if scope:
        return

    step = css_block(text, ".wizard-step.active")
    assert "visibility: visible;" in step
    assert "outline: heavy" not in step
    assert "reverse" not in step
    assert "border" not in step
    assert "background:" not in step
    assert "box-shadow" not in step
    assert "transform:" not in step
    assert "$primary" not in step
    assert "$accent" not in step


def assert_wizard_selection_active_contracts(text: str) -> None:
    for selector in (
        ".content-type-card.selected",
        ".preset-card.selected",
        # ADR-161 task 8a: promoted from ProgressStep/ImportProgressStep
        # scoped rules (declaration-identical) into components/_status.tcss.
        ".status-item.active",
        "SmartContentTree Tree > .selected-node",
    ):
        assert_readable_selected_state_contract(css_block(text, selector))

    for selector in (
        ".content-type-card.selected .content-type-title",
        ".content-type-card.selected .content-type-description",
        ".preset-card.selected .preset-name",
        ".preset-card.selected .preset-description",
        ".preset-card.selected .preset-detail",
    ):
        block = css_block(text, selector)
        assert "$text-muted" not in block
        assert "$primary" not in block
        assert "$accent" not in block
        assert "color: $ds-focus-fg;" in block
        assert "text-style: bold underline;" in block


def test_focus_tokens_are_defined_and_not_semantic_warning_or_error():
    text = VARIABLES.read_text(encoding="utf-8")
    for token in (
        "$ds-focus-fg",
        "$ds-focus-bg",
        "$ds-focus-accent",
        "$ds-input-focus-border",
        "$ds-input-focus-bg",
        "$ds-input-focus-accent",
    ):
        assert token in text
    assert "$ds-focus-accent: $ds-status-warning" not in text
    assert "$ds-focus-accent: $ds-status-error" not in text


def test_global_focus_fallback_is_visible_but_not_heavy():
    text = RESET.read_text(encoding="utf-8")
    block = css_block(text, "*:focus")
    assert "outline: heavy" not in block
    assert "outline: none" not in block
    assert any(cue in block for cue in ("outline: solid", "border:", "text-style:"))


#: TASK-33003.6 review round 1: the global Button focus fill is the guard's
#: FOCUS_FILL_VARIABLE -- the house $ds-focus-bg tint wherever that keeps a
#: focused default button at least as far from its card as at rest (gated
#: per theme in test_theme_contrast.py). Never the resting surface.
BUTTON_FOCUS_FILL = "background: $tldw-focus-fill;"


def test_global_button_focus_uses_two_non_obscuring_cues():
    text = BUTTONS.read_text(encoding="utf-8")
    for selector in ("Button:focus", "Button:hover:focus"):
        block = css_block(text, selector)
        assert_non_obscuring_focus(block)
        assert BUTTON_FOCUS_FILL in block


def test_shared_button_hover_uses_non_obscuring_surface_contract():
    variables = VARIABLES.read_text(encoding="utf-8")
    assert "$ds-hover-bg: $surface-lighten-1;" in variables
    assert "$ds-hover-fg: $ds-text-primary;" in variables
    assert "$ds-text-primary: $text;" in variables
    for label, text in (
        ("components/_buttons.tcss", BUTTONS.read_text(encoding="utf-8")),
        ("tldw_cli_modular.tcss + split sheets", _bundle_union_text()),
    ):
        blocks = css_blocks(text, "Button:hover")
        assert blocks, f"{label} is missing Button:hover"
        assert len(blocks) == 1, f"{label} should define exactly one Button:hover rule"
        assert_native_row_hover_state_contract(blocks[0])


def test_shared_form_and_native_inputs_use_thin_non_semantic_focus():
    text = FORMS.read_text(encoding="utf-8")
    for selector in (
        "Input:focus",
        "TextArea:focus",
        ".form-input:focus",
        ".form-textarea:focus",
    ):
        block = css_block(text, selector)
        assert "outline: heavy" not in block
        assert "border: solid $ds-input-focus-border;" in block
        assert "border-bottom: solid $ds-input-focus-accent;" in block
        assert "$error" not in block
        assert "$warning" not in block

    # TASK-2300: Select draws its visible focus border on SelectCurrent.
    # Adding the shared parent border consumes the control's value row, so
    # the parent keeps only the non-semantic colour cue.
    select_focus = css_block(text, "Select:focus")
    assert "outline: heavy" not in select_focus
    assert "border:" not in select_focus
    assert "background: $ds-input-focus-bg;" in select_focus
    assert "color: $ds-text-primary;" in select_focus
    assert "$error" not in select_focus
    assert "$warning" not in select_focus


def test_native_toggle_focus_states_use_non_obscuring_contracts():
    text = FORMS.read_text(encoding="utf-8")
    for selector in (
        "ToggleButton:focus > .toggle--label",
        "ToggleButton.-textual-compact:focus > .toggle--label",
        "ToggleButton:blur:hover > .toggle--label",
    ):
        assert_native_toggle_focus_contract(css_block(text, selector))

    focus = css_block(text, "Switch:focus")
    assert "border: thick" not in focus
    assert "$primary" not in focus
    assert "$accent" not in focus
    assert "$warning" not in focus
    assert "$error" not in focus
    assert "border: solid $ds-focus-accent;" in focus
    assert "background: $ds-focus-bg;" in focus


def test_bundled_native_toggle_focus_states_match_source_contracts():
    text = _bundle_union_text()
    for selector in (
        "ToggleButton:focus > .toggle--label",
        "ToggleButton.-textual-compact:focus > .toggle--label",
        "ToggleButton:blur:hover > .toggle--label",
    ):
        assert_native_toggle_focus_contract(css_block(text, selector))

    focus = css_block(text, "Switch:focus")
    assert "border: thick" not in focus
    assert "$primary" not in focus
    assert "$accent" not in focus
    assert "$warning" not in focus
    assert "$error" not in focus
    assert "border: solid $ds-focus-accent;" in focus
    assert "background: $ds-focus-bg;" in focus


def test_bundled_compact_focus_outline_opt_outs_match_source_contracts():
    """TASK-17961: the third `*:focus{outline:solid...}`-over-content-row
    family member, after TASK-1160 (`DataTable:focus`, components/
    _lists.tcss) and TASK-2300 (`Select.-textual-compact:focus`, also
    components/_lists.tcss). A compact `Input` is exactly one row tall
    (Textual pins `border: none !important` on `.-textual-compact`) and a
    compact `ToggleButton`/`Checkbox`/`RadioButton` loses its own perimeter
    the same way once this app's `ToggleButton:focus` border/background
    rule re-adds a border `!important` cannot keep off (app CSS always
    outranks a widget's own DEFAULT_CSS in Textual's cascade) -- so both
    opt out of the outline AND restate `border: none` rather than relying
    on Textual's compact contract alone. Mirrors
    `test_bundled_native_toggle_focus_states_match_source_contracts`'s
    two-surface shape (module source and bundle must agree)."""
    for label, text in (
        ("components/_forms.tcss", FORMS.read_text(encoding="utf-8")),
        ("tldw_cli_modular.tcss + split sheets", _bundle_union_text()),
    ):
        toggle_focus = css_block(text, "ToggleButton:focus")
        assert (
            "outline: none;" in toggle_focus
        ), f"{label} ToggleButton:focus is missing outline: none"
        assert "outline: solid" not in toggle_focus

        compact_toggle_focus = css_block(text, "ToggleButton.-textual-compact:focus")
        assert (
            "outline: none;" in compact_toggle_focus
        ), f"{label} ToggleButton.-textual-compact:focus is missing outline: none"
        assert (
            "border: none;" in compact_toggle_focus
        ), f"{label} ToggleButton.-textual-compact:focus is missing border: none"

        compact_input_focus = css_block(text, "Input.-textual-compact:focus")
        assert (
            "outline: none;" in compact_input_focus
        ), f"{label} Input.-textual-compact:focus is missing outline: none"
        assert (
            "border: none;" in compact_input_focus
        ), f"{label} Input.-textual-compact:focus is missing border: none"
        assert (
            "background: $ds-focus-bg;" in compact_input_focus
        ), f"{label} Input.-textual-compact:focus is missing its recolour cue"


def test_console_and_library_visible_offenders_do_not_obscure_labels():
    text = AGENTIC.read_text(encoding="utf-8")
    for selector in (
        ".console-transcript-action-button:focus",
        ".library-source-action:focus",
    ):
        block = css_block(text, selector)
        assert_non_obscuring_focus(block)
        assert "$ds-status-warning" not in block
        assert "$ds-status-error" not in block


def test_library_list_row_focus_uses_readable_non_obscuring_contract():
    """task-2856 AC4: the Media/Notes/Prompts/Skills list rows previously had
    no dedicated ``:focus`` rule at all -- they fell back to the generic
    ``*:focus{outline:solid}`` fallback (core/_reset.tcss), which is visible
    but not the readable, non-obscuring treatment every other selected/
    focused row in this file gets. Entering a list canvas now parks real
    DOM focus on the FIRST of these rows (AC1) and Up/Down move it between
    them, so a Tab/arrow stop landing on a row must be unambiguous. `outline:
    heavy` on a 2-row compact Button eats the label (round-3 lesson) -- these
    rules use the SAME color/background/text-style contract
    ``.library-media-row-selected`` already uses, never an outline.
    """
    for label, text in (
        ("agentic family source sheets", AGENTIC.read_text(encoding="utf-8")),
        ("tldw_cli_modular.tcss + split sheets", _bundle_union_text()),
    ):
        for selector in (
            ".library-media-row:focus",
            ".library-notes-row:focus",
            ".library-prompt-row:focus",
            ".library-skill-row:focus",
        ):
            block = css_block(text, selector)
            assert_readable_selected_state_contract(block)
            assert "outline: none;" in block, f"{label} {selector} missing outline:none"


def test_console_selected_message_actions_keep_clickable_hit_targets():
    # The console sheet was dissolved (ADR-161 task 10): the console-owned
    # rules ride the boot bundle.
    for text in (
        AGENTIC.read_text(encoding="utf-8"),
        _detok(BUNDLE.read_text(encoding="utf-8")),
    ):
        action_row = css_blocks(text, ".console-transcript-action-row")[-1]
        action_button = css_blocks(text, ".console-transcript-action-button")[-1]

        assert css_int_declaration(action_row, "height") >= 3
        assert css_int_declaration(action_row, "min-height") >= 3
        assert css_int_declaration(action_button, "height") >= 3
        assert css_int_declaration(action_button, "min-height") >= 3
        # PR #2152 (fork from message) chose min-width 4 with no padding over
        # 5 with `0 1` padding: one cell narrower, one more cell of label.
        assert css_int_declaration(action_button, "min-width") >= 4


def test_console_modal_headers_are_decoupled_from_transcript_action_rows():
    for path in CONSOLE_MODAL_FILES:
        text = path.read_text(encoding="utf-8")
        assert 'classes="console-transcript-action-row"' not in text
        assert "console-modal-header" in text

    for text in (
        AGENTIC.read_text(encoding="utf-8"),
        _bundle_union_text(),
    ):
        modal_header = css_block(text, ".console-modal-header")
        assert css_int_declaration(modal_header, "height") == 1
        assert css_int_declaration(modal_header, "min-height") == 1


def test_console_session_tab_active_state_uses_selected_contract():
    for text in (
        AGENTIC.read_text(encoding="utf-8"),
        _bundle_union_text(),
    ):
        for selector in (
            ".console-session-tab-active",
            ".console-session-tab-active:hover:focus",
        ):
            active = css_block(text, selector)
            assert_readable_selected_state_contract(active)
            assert_no_dominant_selected_geometry(active)
            assert "$ds-action-focus" not in active
        hovered = css_block(text, ".console-session-tab-active:hover")
        assert "background: $ds-hover-bg;" in hovered
        assert "color: $ds-hover-fg;" in hovered
        assert "$ds-focus-bg" not in hovered
        assert_no_dominant_selected_geometry(hovered)


def test_console_composer_action_availability_states_are_visually_distinct():
    variables = VARIABLES.read_text(encoding="utf-8")
    assert "$ds-text-disabled: $text-disabled;" in variables

    for text in (
        AGENTIC.read_text(encoding="utf-8"),
        _bundle_union_text(),
    ):
        console_button_base = next(
            block
            for block in css_blocks(text, "#console-send-message")
            if "height: 1;" in block
        )
        primary = css_block(text, ".console-action-primary")
        secondary = css_block(text, ".console-action-secondary")
        subdued = css_block(text, ".console-action-subdued")
        disabled = css_block(text, ".console-action-disabled")
        stop_active = css_block(text, "#console-stop-generation.console-stop-active")

        assert "height: 1;" in console_button_base
        assert "min-height: 1;" in console_button_base
        assert "color:" not in console_button_base
        assert "text-style:" not in console_button_base

        assert "border: none;" in primary
        assert "background: $ds-action-focus 35%;" in primary
        assert "color: $ds-text-primary;" in primary
        assert "text-style: bold;" in primary

        assert "border: none;" in secondary
        assert "background: $ds-surface-raised;" in secondary
        assert "color: $ds-text-primary;" in secondary
        assert "text-style: bold;" in secondary

        assert "border: none;" in subdued
        assert "background: $ds-surface-raised;" in subdued
        assert "color: $ds-text-muted;" in subdued
        assert "text-style: none;" in subdued
        assert "text-style: bold underline;" not in subdued
        assert "$primary" not in subdued
        assert "$accent" not in subdued
        assert "$warning" not in subdued
        assert "$error" not in subdued

        assert "border: none;" in disabled
        assert "background: $ds-disabled-bg;" in disabled
        assert "color: $ds-text-disabled-readable;" in disabled
        assert "text-style: none;" in disabled
        assert "text-style: bold underline;" not in disabled
        assert "$primary" not in disabled
        assert "$accent" not in disabled
        assert "$warning" not in disabled
        assert "$error" not in disabled

        for selector in (
            ".console-action-disabled:hover",
            ".console-action-disabled:focus",
            ".console-action-disabled:hover:focus",
        ):
            disabled_interaction = css_block(text, selector)
            assert "border: none;" in disabled_interaction
            assert "background: $ds-disabled-bg;" in disabled_interaction
            assert "color: $ds-text-disabled-readable;" in disabled_interaction
            assert "text-style: none;" in disabled_interaction
            assert "text-style: bold underline;" not in disabled_interaction
            assert "$ds-focus-bg" not in disabled_interaction
            assert "$ds-focus-fg" not in disabled_interaction
            assert "$primary" not in disabled_interaction
            assert "$accent" not in disabled_interaction
            assert "$warning" not in disabled_interaction
            assert "$error" not in disabled_interaction

        assert "border: none;" in stop_active
        assert "background: $ds-status-warning 20%;" in stop_active
        assert "color: $ds-text-primary;" in stop_active
        assert "text-style: bold;" in stop_active
        assert "$primary" not in stop_active
        assert "$accent" not in stop_active
        assert "$error" not in stop_active


def test_library_mode_chip_selector_is_retired_from_focus_contracts():
    """Retired Library and Notes mode-chip selectors stay absent."""
    for text in (
        AGENTIC.read_text(encoding="utf-8"),
        _bundle_union_text(),
    ):
        selectors = css_selectors(text)
        assert not css_selectors_contain_class(selectors, ".library-mode-chip")
        assert not css_selectors_contain_class(selectors, ".notes-mode-chip")


def test_search_rag_selectors_are_retired_from_bundled_css():
    """features/_search-rag.tcss was deleted (RAG UX v2 PR-2 Task 2); its
    selectors must not resurface in any bundled css module."""
    for module_path in bundled_css_module_paths():
        selectors = css_selectors(module_path.read_text(encoding="utf-8"))
        assert not css_selectors_contain_class(
            selectors, ".search-query-input-enhanced"
        )
        assert not css_selectors_contain_class(selectors, ".results-list-enhanced")


def test_css_class_selector_matching_uses_token_boundaries():
    assert css_selectors_contain_class(
        [".notes-mode-chip:focus", ".foo.notes-mode-chip.is-active"],
        ".notes-mode-chip",
    )
    assert not css_selectors_contain_class(
        [".legacy-notes-mode-chip-help", ".notes-mode-chip-help"],
        ".notes-mode-chip",
    )


def test_console_composer_focus_uses_thin_input_treatment():
    """task-17651: the composer follows the task-1586 dense-form convention.

    Focus flips the one-column left edge to the thick action accent with a
    focus background — never a border box (a Textual border box costs a row
    above and below, which is exactly the chrome the flattening removed).
    """
    text = AGENTIC.read_text(encoding="utf-8")
    block = css_block(text, "#console-native-composer.console-composer-focused")
    assert "border: heavy" not in block
    assert "border-left: thick $ds-active-fg;" in block
    assert "background: $ds-input-focus-bg;" in block
    assert "border: solid" not in block
    assert "border-bottom:" not in block


def test_console_structural_separators_use_visible_column_line_token():
    text = AGENTIC.read_text(encoding="utf-8")
    grid = css_block(text, "#console-workspace-grid")
    transcript_region_blocks = css_blocks(text, "#console-transcript-region")
    composer = css_block(text, "#console-native-composer")
    transcript_rule = css_block(text, ".console-transcript-rule")

    assert transcript_region_blocks
    assert all("$ds-grid-line" not in block for block in transcript_region_blocks)
    assert all(
        "border: solid $ds-column-line;" not in block
        for block in transcript_region_blocks
    )
    assert all(
        "border: round $ds-column-line;" not in block
        for block in transcript_region_blocks
    )
    assert any("border: none;" in block for block in transcript_region_blocks)
    assert "border-top: solid $ds-grid-line;" in grid
    assert "border-bottom: solid $ds-grid-line;" in grid
    assert "border-left:" not in grid
    assert "border-right:" not in grid
    # task-17651: the composer left the frame grammar — it is a dense-form
    # field with a one-column left edge, never a border box.
    assert "border: none;" in composer
    assert "border-left: solid $ds-control-edge;" in composer
    assert "border: round" not in composer
    assert "color: $ds-column-line;" in transcript_rule
    assert "color: $ds-grid-line;" not in transcript_rule


@pytest.mark.unit
def test_console_settings_modal_select_uses_dense_form_focus_edge():
    """TASK-33003.2 deliberately rewrote this pin (was ..._compact_focus_outline).

    Chat settings follows the dense-form convention: a one-row Select carries
    a one-column left edge that turns thick on focus. The old `outline: solid`
    was invisible behind SelectCurrent, but once the Select paints its own edge
    cell the outline's corner glyph lands on it, so the outline is now off.
    """
    for _, text in (
        ("agentic family source sheets", AGENTIC.read_text(encoding="utf-8")),
        ("tldw_cli_modular.tcss + split sheets", _bundle_union_text()),
    ):
        base = css_block(text, "ConsoleSettingsModal Select")
        focus = css_block(text, "ConsoleSettingsModal Select:focus")
        assert "height: $ds-control-height-compact;" in base
        assert "border: none;" in base
        assert "border-left: solid $ds-control-edge;" in base
        assert "border: none;" in focus
        assert "border-bottom: none;" in focus
        assert "border: solid" not in focus
        assert "border-bottom: solid" not in focus
        assert "border: thick" not in focus
        assert "border-left: thick $ds-input-focus-accent;" in focus
        assert "outline: none;" in focus
        assert "background: $ds-input-focus-bg;" in focus
        assert "color: $ds-text-primary;" in focus
        assert "$primary" not in focus
        assert "$accent" not in focus
        assert "$warning" not in focus
        assert "$error" not in focus


@pytest.mark.unit
def test_console_settings_modal_focused_inputs_keep_value_row_visible():
    """Focused settings inputs must keep Textual's editable value row visible.

    TASK-33003.2 deliberately rewrote this pin from the 3-row tall-border box
    to the one-row dense-form field: a left edge at rest, a thick left edge on
    focus, and no outline (which would paint over the only row). The painted
    proof is test_console_settings_focused_one_row_field_paints_value_and_focus_edge.
    """
    for _, text in (
        ("agentic family source sheets", AGENTIC.read_text(encoding="utf-8")),
        ("tldw_cli_modular.tcss + split sheets", _bundle_union_text()),
    ):
        base = css_block(text, "ConsoleSettingsModal Input")
        focus = css_block(text, "ConsoleSettingsModal Input:focus")

        assert "height: $ds-control-height-compact;" in base
        assert "min-height: $ds-control-height-compact;" in base
        assert "border: none;" in base
        assert "border-left: solid $ds-control-edge;" in base
        assert "border: tall" not in base
        assert "height: $ds-control-height-compact;" in focus
        assert "min-height: $ds-control-height-compact;" in focus
        assert "border: none;" in focus
        assert "border-left: thick $ds-input-focus-accent;" in focus
        assert "border: tall" not in focus
        assert "outline: none;" in focus


@pytest.mark.unit
def test_console_settings_modal_select_current_preserves_visible_value_row():
    for _, text in (
        ("agentic family source sheets", AGENTIC.read_text(encoding="utf-8")),
        ("tldw_cli_modular.tcss + split sheets", _bundle_union_text()),
    ):
        current = css_block(text, "ConsoleSettingsModal Select > SelectCurrent")
        current_focus = css_block(
            text, "ConsoleSettingsModal Select:focus > SelectCurrent"
        )

        assert "height: 1;" in current
        assert "min-height: 1;" in current
        assert "border: none;" in current
        assert "padding: 0 1;" in current
        assert "background: $ds-surface-raised;" in current
        assert "color: $ds-text-primary;" in current
        assert "color: $ds-text-primary;" in current_focus
        assert "background: $ds-input-focus-bg;" in current_focus
        assert "text-style: bold;" in current_focus
        assert "reverse" not in current_focus


@pytest.mark.unit
def test_console_settings_modal_select_overlay_is_readable():
    for _, text in (
        (
            "agentic family + list source sheets",
            AGENTIC.read_text(encoding="utf-8") + LISTS.read_text(encoding="utf-8"),
        ),
        ("tldw_cli_modular.tcss + split sheets", _bundle_union_text()),
    ):
        overlay = css_block(text, "ConsoleSettingsModal Select > SelectOverlay")
        highlighted = css_block(
            text,
            "ConsoleSettingsModal OptionList:focus > .option-list--option-highlighted",
        )

        assert "border: solid $ds-grid-line;" in overlay
        assert "background: $ds-surface-panel;" in overlay
        assert "color: $ds-text-primary;" in overlay
        assert "padding: 0 1;" in overlay
        assert "min-width: 30;" in overlay
        # Deliberately rewritten for TASK-33003.6 AC#5: the three
        # `SelectOverlay Option` rules this pinned never matched (Textual 8
        # options are lines, not widgets) and were removed. The highlighted
        # option is now a readable bar; its contrast is measured rendered in
        # test_console_settings_select_highlight_is_a_readable_bar.
        assert "ConsoleSettingsModal Select > SelectOverlay Option" not in text
        assert "background: $ds-active-fg;" in highlighted
        assert "color: $ds-surface-panel;" in highlighted
        assert "text-style: bold;" in highlighted
        assert "reverse" not in overlay + highlighted


@pytest.mark.unit
def test_console_transcript_focus_uses_stable_border_geometry():
    """task-17651: no border in either state — stable geometry at zero rows.

    The transcript's own frame is gone at every size (the compact-mode
    drop generalized); its stable title carries the non-color focus cue,
    while the transcript keeps only a scrollbar accent here. Neither state
    may reintroduce a border or outline, which would cost the rows the
    flattening reclaimed.
    """
    for _, text in (
        ("agentic family source sheets", AGENTIC.read_text(encoding="utf-8")),
        ("tldw_cli_modular.tcss + split sheets", _bundle_union_text()),
    ):
        base = css_block(text, "#console-native-transcript")
        focus = css_block(text, "#console-native-transcript:focus")
        assert "border: none;" in base
        assert "border: none;" in focus
        assert "border: solid" not in base + focus
        assert "border-bottom: solid" not in base + focus
        # The opt-out from the global *:focus outline is load-bearing:
        # without a border to absorb it, the reset's corner glyphs would
        # overpaint the outermost transcript content rows.
        assert "outline: none;" in focus
        assert "outline: solid" not in base + focus
        assert "outline: heavy" not in base + focus
        assert "scrollbar-color: $ds-focus-accent;" in focus


@pytest.mark.unit
def test_console_transcript_selected_message_uses_selected_contract_without_geometry():
    for _, text in (
        ("agentic family source sheets", AGENTIC.read_text(encoding="utf-8")),
        ("tldw_cli_modular.tcss + split sheets", _bundle_union_text()),
    ):
        selected = css_block(text, ".console-transcript-message-selected")
        assert_readable_selected_state_contract(selected)
        assert_no_dominant_selected_geometry(selected)
        assert "border:" not in selected


def test_settings_compact_input_focus_preserves_single_row_content():
    # ADR-161 task 9: .settings-compact-input moved (tokenized) to the forms
    # owning sheet -- a documented variant of form-input with a second
    # surface (the pattern gallery), so it rides the boot bundle; the
    # contract itself is unchanged. `text-style: bold` arrived as its token
    # ($ds-text-strong = bold).
    text = FORMS.read_text(encoding="utf-8")
    block = css_block(text, ".settings-compact-input:focus")
    assert "border: none;" in block
    assert "border-bottom:" not in block
    assert "outline: none;" in block
    assert "outline: solid" not in block
    assert "background: $ds-input-focus-bg;" in block
    assert "color: $ds-text-primary;" in block
    # Underline was dropped deliberately (2026-07-11 UAT): underlined
    # placeholders read as snake_case tokens. Bold + background still
    # satisfies the non-obscuring focus contract (no border/outline rows).
    assert "text-style: $ds-text-strong;" in block
    assert "underline" not in block


def test_settings_compact_select_uses_non_clipping_row_contract():
    text = AGENTIC.read_text(encoding="utf-8")
    row = css_block(text, ".settings-select-row")
    select = css_block(text, ".settings-compact-select")
    current = css_block(text, ".settings-compact-select > SelectCurrent")
    focus = css_block(text, ".settings-compact-select:focus")
    current_focus = css_block(text, ".settings-compact-select:focus > SelectCurrent")
    overlay = css_block(text, ".settings-compact-select > SelectOverlay")
    option = css_block(text, ".settings-compact-select > SelectOverlay Option")
    selected_option = css_block(
        text, ".settings-compact-select > SelectOverlay Option.-selected"
    )

    assert "height: 3;" in row
    assert "min-height: 3;" in row
    assert "height: 3;" in select
    assert "min-height: 3;" in select
    assert "max-height:" not in select
    assert "border: none;" in current
    assert "height: 1;" in current
    assert "color: $ds-text-primary;" in current
    assert "background: $ds-surface-inspector;" in current
    assert "color: $ds-text-primary;" in current_focus
    assert "background: $ds-input-focus-bg;" in current_focus
    assert "text-style: bold;" in focus
    assert "reverse" not in focus
    assert "padding: 0 1;" in overlay
    assert "padding: 0 2;" in option
    assert "min-height: 3;" in option
    assert "padding: 0 2;" in selected_option
    assert "text-style: bold underline;" in selected_option


def test_settings_detail_and_inspector_panes_scroll_long_content():
    """Both panes' scroll BODIES carry the scroll + scrollbar contract.

    Qodo PR #1147: each pane is a fixed header over a scrollable body
    (detail since task-1716, inspector since task-1560), so the theming
    belongs on the -body children that actually scroll; the outer panes
    only hold their column width and clip.
    """
    text = AGENTIC.read_text(encoding="utf-8")
    bodies = "\n".join(
        css_blocks(text, "#settings-detail-pane-body")
        + css_blocks(text, "#settings-impact-pane-body")
    )
    outers = "\n".join(
        css_blocks(text, "#settings-detail-pane")
        + css_blocks(text, "#settings-impact-pane")
    )

    assert "overflow-y: auto;" in bodies
    assert "overflow-x: hidden;" in bodies
    assert "scrollbar-size: 1 1;" in bodies
    assert "overflow-x: hidden;" in outers


def test_settings_category_active_states_use_selected_contract():
    """Deliberately rewritten for TASK-33003.6 AC#6: this pinned one body for
    the active row and the focused active row, so focus on the current
    category was invisible. The intent holds -- a readable selected label and
    no dominant geometry -- and the two focus states add a thick focus edge
    whose column the base rule reserves as a blank edge, so focus costs no
    row and moves no label (the rendered check is
    test_settings_rail_focus_draws_a_readable_edge_on_every_row)."""
    focus_edge = "border-left: thick $ds-active-fg;"
    for text in (
        AGENTIC.read_text(encoding="utf-8"),
        _bundle_union_text(),
    ):
        base = css_block(text, "Button.settings-category-button")
        assert "border-left: blank;" in base
        for selector in (
            ".settings-active-section",
            "Button.settings-category-button.settings-active-section",
            "Button.settings-category-button.settings-active-section:hover",
        ):
            active = css_block(text, selector)
            assert_readable_selected_state_contract(active)
            assert_no_dominant_selected_geometry(active)
        for selector in (
            "Button.settings-category-button.settings-active-section:focus",
            "Button.settings-category-button.settings-active-section:hover:focus",
        ):
            focused = css_block(text, selector)
            assert_readable_selected_state_contract(focused)
            assert focus_edge in focused, selector
            assert_no_dominant_selected_geometry(focused.replace(focus_edge, ""))


def test_acp_selected_session_row_uses_selected_contract():
    for text in (
        AGENTIC.read_text(encoding="utf-8"),
        _bundle_union_text(),
    ):
        blocks = css_blocks(text, ".acp-selected-session-row")
        assert len(blocks) == 1
        selected = blocks[0]
        assert_readable_selected_state_contract(selected)
        assert_no_dominant_selected_geometry(selected)


def test_top_navigation_inline_focus_uses_hybrid_contract():
    from tldw_chatbook.UI.Navigation.main_navigation import MainNavigationBar

    text = MainNavigationBar.BUNDLED_CSS
    focus = css_block(text, ".nav-button:focus")
    active = css_block(text, ".nav-button.is-active")
    active_focus = css_block(text, ".nav-button.is-active:focus")
    assert_non_obscuring_focus(focus)
    assert "outline: heavy" not in active
    assert_non_obscuring_focus(active_focus)


# test_shared_navigation_button_uses_non_obscuring_active_and_focus_states and
# test_shared_section_container_collapse_button_hover_is_non_obscuring were
# removed with tldw_chatbook/Widgets/base_components.py (ADR-161 task 2):
# they asserted solely on that dead module's NavigationButton and
# SectionContainer sources. The NavigationButton type-selector rules still
# sitting in css/components/_navigation.tcss are dead selectors for the same
# removed widget and are governed by the later component-pattern CSS work.


@pytest.mark.unit
def test_library_rag_collapsible_header_hover_uses_non_obscuring_surface_contract():
    for label, text in (
        ("components/_widgets.tcss", WIDGETS.read_text(encoding="utf-8")),
        ("tldw_cli_modular.tcss + split sheets", _bundle_union_text()),
    ):
        base = css_block(
            text, "#settings-library-rag-card Collapsible > CollapsibleTitle"
        )
        blocks = css_blocks(
            text,
            "#settings-library-rag-card Collapsible > CollapsibleTitle:hover",
        )
        assert "background: $surface-lighten-1;" in base
        assert blocks, f"{label} is missing Collapsible header hover"
        assert (
            len(blocks) == 1
        ), f"{label} should define exactly one Collapsible header hover"
        assert "background: $surface;" in blocks[0]
        assert_native_row_hover_state_contract(blocks[0])


def test_shared_collapsible_header_focus_is_underlined_and_non_heavy():
    # TASK-33003.1 review: the shared rule no longer adds a focus
    # border-bottom (it cost a row once titles became 1 row tall), so the
    # `.-collapsed` twin that re-added it is gone too.
    text = WIDGETS.read_text(encoding="utf-8")
    block = css_block(text, "Collapsible > CollapsibleTitle:focus")
    assert_non_obscuring_focus(block)
    assert "outline: heavy" not in block
    assert "background: $ds-focus-bg;" in block
    assert "border" not in block
    assert css_blocks(text, "Collapsible.-collapsed > CollapsibleTitle:focus") == []


def test_conversations_collapsible_active_header_uses_selected_contract():
    for text in (
        CONVERSATIONS.read_text(encoding="utf-8"),
        _bundle_union_text(),
    ):
        blocks = css_blocks(text, "Collapsible.-active > CollapsibleTitle")
        assert blocks, "Missing CSS block for Collapsible.-active > CollapsibleTitle"
        active = blocks[-1]
        assert_readable_selected_state_contract(active)
        assert_no_dominant_selected_geometry(active)
        assert "border-bottom: solid $ds-focus-accent;" in active


def test_message_action_buttons_focus_without_obscuring_labels():
    text = MESSAGES.read_text(encoding="utf-8")
    for selector in (
        ".message-actions Button:focus",
        ".message-actions Button:focus:hover",
    ):
        block = css_block(text, selector)
        assert_non_obscuring_focus(block)
        assert "$ds-focus-bg" in block or "$ds-surface-raised" in block


def test_chat_sidebar_toggle_focus_uses_two_non_obscuring_cues():
    text = CHAT.read_text(encoding="utf-8")
    block = css_block(text, ".chat-sidebar-toggle-button:focus")
    assert_non_obscuring_focus(block)
    assert "$ds-focus-bg" in block or "$ds-surface-raised" in block


def test_chat_rag_focus_within_uses_non_semantic_container_cue():
    text = CHAT.read_text(encoding="utf-8")
    blocks = css_blocks(text, ".rag-settings-panel:focus-within")
    assert len(blocks) == 1
    block = blocks[0]
    assert "$accent" not in block
    assert "$boost" not in block
    assert "border: round $ds-focus-accent;" in block
    assert "background: $ds-surface-panel;" in block  # $ds-surface-panel: $panel


def test_layout_tab_active_states_use_underlined_selected_contracts():
    for path, selector in (
        (LAYOUT_TABS, "#tabs Button.-active"),
        (LAYOUT_TABS, "Tab.-active"),
        (LAYOUT_TABS, "Tabs:focus .-active"),
        (SIDEBARS, "TabbedContent Tab.-active"),
    ):
        blocks = css_blocks(path.read_text(encoding="utf-8"), selector)
        assert blocks
        for block in blocks:
            assert_readable_selected_state_contract(block)
            assert "border:" not in block

    for text in (
        LAYOUT_TABS.read_text(encoding="utf-8"),
        _bundle_union_text(),
    ):
        active_link = css_block(text, ".tab-link.-active")
        assert "$accent" not in active_link
        assert "$primary" not in active_link
        assert "color: $ds-focus-fg;" in active_link
        assert "background: transparent;" in active_link
        assert "text-style: bold underline;" in active_link

    for selector in ("#tabs Button.-active", "TabbedContent Tab.-active"):
        blocks = css_blocks(_bundle_union_text(), selector)
        assert blocks
        for block in blocks:
            assert_readable_selected_state_contract(block)

    assert_all_native_tab_selectors_follow_contracts(
        LAYOUT_TABS.read_text(encoding="utf-8")
    )
    assert_all_native_tab_selectors_follow_contracts(_bundle_union_text())


def test_feature_buttons_inherit_shared_button_focus_contract_without_duplicate_rules():
    button_text = BUTTONS.read_text(encoding="utf-8")
    for selector in ("Button:focus", "Button:hover:focus"):
        block = css_block(button_text, selector)
        assert_non_obscuring_focus(block)
        assert BUTTON_FOCUS_FILL in block

    assert (
        css_blocks(CODING.read_text(encoding="utf-8"), ".coding-nav-button:focus") == []
    )
    assert (
        css_blocks(
            FEATURE_ALERTS.read_text(encoding="utf-8"),
            "FeatureNotAvailableDialog Button:focus",
        )
        == []
    )


def test_new_ingest_focus_overrides_defer_to_shared_contracts():
    text = NEW_INGEST.read_text(encoding="utf-8")
    card_base = css_block(text, ".media-card")
    card_focus = css_block(text, ".media-card:focus")
    assert "border: round $border;" in card_base
    assert "border: round $primary;" not in card_base
    assert "box-shadow" not in card_focus
    assert "border: round $ds-focus-accent;" in card_focus

    metadata_input_base = css_block(text, ".metadata-grid Input")
    assert "border: solid $border;" in metadata_input_base
    assert "border: solid $primary;" not in metadata_input_base

    assert css_blocks(text, ".mode-selector RadioButton") == []
    assert css_blocks(text, ".mode-selector RadioButton:hover") == []
    assert css_blocks(text, ".mode-selector RadioButton.-active") == []
    assert css_blocks(text, ".mode-description") == []
    assert css_block(text, "#mode-description")
    mode_button_base = css_block(text, "#mode-selector Button")
    mode_button_active = css_block(text, "#mode-selector Button.active")
    assert "border: round $border;" in mode_button_base
    assert_readable_selected_state_contract(mode_button_active)
    assert_no_dominant_selected_geometry(mode_button_active)

    widget_focus_selector = re.compile(r"\b(Button|Input|RadioButton)\b.*:focus")
    offenders = [
        selector
        for selector in css_selectors(text)
        if widget_focus_selector.search(selector)
    ]
    assert offenders == []


def test_new_ingest_drop_zone_active_state_is_readable():
    assert_drop_zone_active_contract(NEW_INGEST.read_text(encoding="utf-8"))


def test_wizard_progress_active_states_are_readable_without_dominant_fill():
    assert_wizard_progress_active_contracts(WIZARDS.read_text(encoding="utf-8"))


def test_bundled_wizard_progress_active_states_match_source_contracts():
    assert_wizard_progress_active_contracts(_bundle_union_text())


def test_wizard_progress_default_css_matches_active_state_contract():
    from tldw_chatbook.UI.Wizards.BaseWizard import WizardProgress

    # TASK-16811: the .active states moved into css/features/_wizards.tcss
    # (widget-local `$ds-*:` fallbacks shadowed the bundle tokens); the
    # DEFAULT_CSS must stay free of local $ds declarations.
    assert "$ds-" not in WizardProgress.DEFAULT_CSS.replace("$ds-focus-* tokens", "")
    assert_wizard_progress_active_contracts(
        WIZARDS.read_text(encoding="utf-8"), scope="WizardProgress"
    )


def test_wizard_selection_states_are_readable_without_dominant_fill():
    assert_wizard_selection_active_contracts(
        # The status-item rules live in the status owning sheet since
        # ADR-161 task 8a; the card/tree selectors stay in the wizards sheet.
        WIZARDS.read_text(encoding="utf-8") + "\n" + STATUS.read_text(encoding="utf-8")
    )


def test_bundled_wizard_selection_states_match_source_contracts():
    assert_wizard_selection_active_contracts(_bundle_union_text())


def test_evaluation_unified_focus_overrides_defer_to_shared_contracts():
    text = EVALUATION_UNIFIED.read_text(encoding="utf-8")
    widget_focus_selector = re.compile(r"\b(Input|TextArea|Select)\b.*:focus")
    offenders = [
        selector
        for selector in css_selectors(text)
        if widget_focus_selector.search(selector)
    ]
    assert offenders == []


def test_embeddings_focus_and_active_states_follow_shared_contracts():
    text = EMBEDDINGS.read_text(encoding="utf-8")
    assert_embeddings_focus_and_active_contracts(text)

    widget_focus_selector = re.compile(
        r"\b(Input|TextArea|Select|Button|Checkbox)\b.*:focus"
    )
    offenders = [
        selector
        for selector in css_selectors(text)
        if widget_focus_selector.search(selector)
    ]
    assert offenders == []


def test_bundled_embeddings_focus_and_active_states_match_source_contracts():
    text = _bundle_union_text()
    assert_embeddings_focus_and_active_contracts(text)


def test_feature_navigation_active_and_dropdown_focus_states_follow_contracts():
    tab_text = TAB_DROPDOWN.read_text(encoding="utf-8")
    tab_base = css_block(tab_text, "#tab-dropdown-select")
    tab_focus = css_block(tab_text, "#tab-dropdown-select:focus")
    assert_stable_solid_border_geometry(tab_base, tab_focus)
    assert_thin_input_focus(tab_focus)
    assert "background: $ds-input-focus-bg;" in tab_focus

    ingest_text = INGEST.read_text(encoding="utf-8")
    assert_feature_nav_active_contract(
        css_block(ingest_text, ".ingest-nav-pane .ingest-nav-button.active")
    )

    # ADR-240 moved Tools & MCP into the canonical Settings category rail.
    tools_text = SETTINGS.read_text(encoding="utf-8")
    assert_feature_nav_active_contract(
        css_block(tools_text, "Button.settings-category-button.settings-active-section")
    )


@pytest.mark.unit
def test_tab_dropdown_option_hover_uses_neutral_readable_surface():
    selector = "#tab-dropdown-select SelectOverlay Option:hover"
    for label, text in (
        ("_tab_dropdown.tcss", TAB_DROPDOWN.read_text(encoding="utf-8")),
        ("tldw_cli_modular.tcss + split sheets", _bundle_union_text()),
    ):
        blocks = css_blocks(text, selector)
        assert blocks, f"{label} is missing {selector}"
        assert len(blocks) == 1, f"{label} should define exactly one {selector}"
        assert_native_row_hover_state_contract(blocks[0])


@pytest.mark.unit
@pytest.mark.parametrize(
    ("path", "selector"),
    (
        (MEDIA, ".media-nav-pane .media-nav-button:hover"),
        (LLM_MANAGEMENT, ".llm-nav-pane .llm-nav-button:hover"),
        (INGEST, ".ingest-nav-pane .ingest-nav-button:hover"),
        (CODING, ".coding-nav-button:hover"),
    ),
)
def test_feature_navigation_hover_states_use_neutral_readable_surface(
    path: Path,
    selector: str,
):
    source_blocks = css_blocks(path.read_text(encoding="utf-8"), selector)
    assert source_blocks, f"{path.name} is missing {selector}"
    assert len(source_blocks) == 1, f"{path.name} should define exactly one {selector}"
    assert_native_row_hover_state_contract(source_blocks[0])

    bundled_blocks = css_blocks(_bundle_union_text(), selector)
    assert bundled_blocks, f"tldw_cli_modular.tcss is missing {selector}"
    assert (
        len(bundled_blocks) == 1
    ), f"tldw_cli_modular.tcss should define exactly one {selector}"
    assert_native_row_hover_state_contract(bundled_blocks[0])


def test_bundled_feature_navigation_states_match_source_contracts():
    text = _bundle_union_text()
    tab_base = css_block(text, "#tab-dropdown-select")
    tab_focus = css_block(text, "#tab-dropdown-select:focus")
    assert_stable_solid_border_geometry(tab_base, tab_focus)
    assert_thin_input_focus(tab_focus)
    assert_feature_nav_active_contract(
        css_block(text, ".ingest-nav-pane .ingest-nav-button.active")
    )
    assert_feature_nav_active_contract(
        css_block(text, "Button.settings-category-button.settings-active-section")
    )


def test_settings_category_hover_preserves_selected_state():
    """The Tools & MCP category uses the same rail state as other Settings."""
    selector = "Button.settings-category-button.settings-active-section:hover"
    for text in (SETTINGS.read_text(encoding="utf-8"), _bundle_union_text()):
        assert_feature_nav_active_contract(css_block(text, selector))


def test_native_choice_overrides_keep_their_explicit_readable_contracts():
    """Scoped exceptions must still assert their contrast treatment explicitly."""
    for text in (LISTS.read_text(encoding="utf-8"), _bundle_union_text()):
        assert_native_choice_bar_contract(
            css_block(
                text,
                "ConsoleModelPopover OptionList > .option-list--option-highlighted",
            )
        )
    for text in (SETTINGS.read_text(encoding="utf-8"), _bundle_union_text()):
        for selector in NATIVE_CHOICE_SETTINGS_OVERRIDES[:2]:
            block = css_block(text, selector)
            assert "background: $ds-focus-bg;" in block
            assert "color: $ds-focus-fg;" in block
            assert_no_dominant_selected_geometry(block)
    for text in (AGENTIC.read_text(encoding="utf-8"), _bundle_union_text()):
        assert_readable_selected_state_contract(
            css_block(text, "#console-workspace-tree:focus > .tree--cursor")
        )


def test_ingest_selected_files_list_uses_non_obscuring_container_cue():
    for path in (INGEST, BUNDLE):
        blocks = css_blocks(
            path.read_text(encoding="utf-8"), ".ingest-selected-files-list"
        )
        assert blocks, "Missing CSS block for .ingest-selected-files-list"
        for block in blocks:
            assert "outline: heavy" not in block
            assert "border: thick" not in block
            assert "border-left" not in block
            assert "border-right" not in block
            assert "$primary" not in block
            assert "$accent" not in block
            assert "$warning" not in block
            assert "$error" not in block
            assert "border: round $ds-focus-accent;" in block
            assert "background: $surface;" in block


def test_residual_active_selected_states_follow_shared_contracts():
    for path, selector in BUNDLED_RESIDUAL_ACTIVE_SELECTED_CONTRACTS:
        block = css_block(path.read_text(encoding="utf-8"), selector)
        assert_readable_selected_state_contract(block)
        assert_no_dominant_selected_geometry(block)


def test_bundled_residual_active_selected_source_files_are_shipped_modules():
    shipped_modules = bundled_css_module_paths()
    unshipped_contracts = [
        f"{path.relative_to(CSS_DIR).as_posix()} :: {selector}"
        for path, selector in BUNDLED_RESIDUAL_ACTIVE_SELECTED_CONTRACTS
        if path.resolve() not in shipped_modules
    ]
    assert unshipped_contracts == []


def test_source_only_css_modules_are_not_part_of_app_bundle():
    shipped_modules = bundled_css_module_paths()
    unexpectedly_shipped = [
        path.relative_to(CSS_DIR).as_posix()
        for path in SOURCE_ONLY_CSS_MODULES
        if path.resolve() in shipped_modules
    ]
    assert unexpectedly_shipped == []


def test_bundled_residual_active_selected_states_match_source_contracts():
    text = _bundle_union_text()
    for _, selector in BUNDLED_RESIDUAL_ACTIVE_SELECTED_CONTRACTS:
        block = css_block(text, selector)
        assert_readable_selected_state_contract(block)
        assert_no_dominant_selected_geometry(block)


def test_native_listview_row_states_follow_shared_contracts():
    text = LISTS.read_text(encoding="utf-8")
    assert "height: auto;" in css_block(text, "ListView ListItem")
    assert_native_row_hover_state_contract(css_block(text, "ListView ListItem:hover"))
    assert_native_row_selected_state_contract(
        css_block(text, "ListView ListItem.-highlight")
    )


def test_bundled_native_listview_row_states_keep_effective_contracts():
    text = _bundle_union_text()
    assert len(css_blocks(text, "ListView ListItem:hover")) == 1
    assert len(css_blocks(text, "ListView ListItem.-highlight")) == 1
    assert "height: auto;" in css_blocks(text, "ListView ListItem")[-1]
    assert_native_row_hover_state_contract(
        css_blocks(text, "ListView ListItem:hover")[-1]
    )
    assert_native_row_selected_state_contract(
        css_blocks(text, "ListView ListItem.-highlight")[-1]
    )

    assert_native_row_hover_state_contract(
        css_block(text, "#chatbooks-list ListItem:hover")
    )
    for selector in (
        "#chatbooks-list ListItem.-highlight",
        "ConfigSearchResult.-highlight",
    ):
        assert_native_row_selected_state_contract(css_block(text, selector))

    assert css_blocks(text, "ConfigSearchResult ListItem.-highlight") == []


def test_config_search_result_highlight_targets_rendered_list_item():
    text = CONFIG_SEARCH.read_text(encoding="utf-8")
    assert css_blocks(text, "ConfigSearchResult ListItem.-highlight") == []
    assert_native_row_selected_state_contract(
        css_block(text, "ConfigSearchResult.-highlight")
    )


def test_native_datatable_row_states_follow_shared_contracts():
    text = LISTS.read_text(encoding="utf-8")
    assert_native_row_selected_state_contract(
        css_block(text, "DataTable > .datatable--cursor")
    )
    assert_native_row_hover_state_contract(
        css_block(text, "DataTable > .datatable--hover")
    )
    assert_native_row_selected_state_contract(
        css_block(text, "DataTable > .datatable--selected")
    )


def test_bundled_native_datatable_row_states_keep_effective_contracts():
    text = _bundle_union_text()
    for selector in (
        "DataTable > .datatable--cursor",
        "DataTable > .datatable--hover",
        "DataTable > .datatable--selected",
    ):
        assert len(css_blocks(text, selector)) == 1

    for selector in (
        "DataTable > .datatable--cursor",
        "DataTable > .datatable--selected",
    ):
        assert_native_row_selected_state_contract(css_blocks(text, selector)[-1])
    assert_native_row_hover_state_contract(
        css_blocks(text, "DataTable > .datatable--hover")[-1]
    )


def test_native_choice_and_tree_states_follow_shared_contracts():
    text = LISTS.read_text(encoding="utf-8")
    for selector in (
        "OptionList > .option-list--option-highlighted",
        "OptionList:focus > .option-list--option-highlighted",
        "SelectionList > .selection-list--button-selected",
        "SelectionList > .selection-list--button-selected-highlighted",
        "Tree > .tree--cursor",
        "Tree:focus > .tree--cursor",
    ):
        assert_native_row_selected_state_contract(css_block(text, selector))

    for selector in (
        "OptionList > .option-list--option-hover",
        "Tree > .tree--highlight-line",
    ):
        assert_native_row_hover_state_contract(css_block(text, selector))

    assert_all_native_choice_selectors_follow_contracts(
        WIZARDS.read_text(encoding="utf-8")
    )


def test_bundled_native_choice_and_tree_states_match_source_contracts():
    text = _bundle_union_text()
    for selector in (
        "OptionList > .option-list--option-highlighted",
        "OptionList:focus > .option-list--option-highlighted",
        "SelectionList > .selection-list--button-selected",
        "SelectionList > .selection-list--button-selected-highlighted",
        "Tree > .tree--cursor",
        "Tree:focus > .tree--cursor",
    ):
        assert_native_row_selected_state_contract(css_block(text, selector))

    for selector in (
        "OptionList > .option-list--option-hover",
        "Tree > .tree--highlight-line",
    ):
        assert_native_row_hover_state_contract(css_block(text, selector))

    assert_all_native_choice_selectors_follow_contracts(text)


def test_inspector_section_cursor_keeps_its_content_safe_focus_cue():
    for text in (
        (CSS_DIR / "features/_console_panels.tcss").read_text(encoding="utf-8"),
        _bundle_union_text(),
    ):
        assert "outline: none;" in css_block(text, ".inspector-section-list:focus")
        block = css_block(
            text, ".inspector-section-list:focus > .option-list--option-highlighted"
        )
        assert_native_choice_focus_cue_contract(block)
        assert "text-style: bold underline;" in block


def test_file_notes_tree_cursor_uses_readable_high_contrast_focus_contract():
    selector = "LibraryFileNotesWorkspace Tree:focus > .tree--cursor"
    for text in (
        LISTS.read_text(encoding="utf-8"),
        _bundle_union_text(),
    ):
        assert_readable_selected_state_contract(css_block(text, selector))


def test_file_picker_list_highlight_uses_high_contrast_override_contract():
    """task-430 AC#1: the file picker's list pane opts out of the neutral
    native-row $surface contract in favor of the readable-selected
    $ds-focus-bg/$ds-focus-fg contract.

    The generic ``OptionList > .option-list--option-highlighted`` rule paints
    ``$surface``, which is near-invisible against the file picker dialog's
    own background. ``#file-list-pane .option-list--option-highlighted``
    beats that rule (same App-CSS origin tier, higher specificity) with the
    sanctioned non-obscuring focus tokens instead. It is intentionally
    excluded from ``NATIVE_CHOICE_SELECTED_MARKERS`` scans (see
    ``NATIVE_CHOICE_HIGH_CONTRAST_OVERRIDES``) because it targets the same
    native pseudo-class but deliberately does not follow the neutral
    native-row contract.
    """
    for _, text in (
        ("components/_lists.tcss", LISTS.read_text(encoding="utf-8")),
        ("tldw_cli_modular.tcss + split sheets", _bundle_union_text()),
    ):
        for selector in NATIVE_CHOICE_HIGH_CONTRAST_OVERRIDES:
            block = css_block(text, selector)
            assert_readable_selected_state_contract(block)


def test_media_selected_and_active_states_follow_shared_contracts():
    media_text = MEDIA.read_text(encoding="utf-8")
    for selector in (
        ".keyword-list .keyword-item.selected",
        ".keyword-list .keyword-item.selected:hover",
        ".review-items-list .review-item.selected",
        ".review-items-list .review-item.selected:hover",
    ):
        assert_readable_selected_state_contract(css_block(media_text, selector))

    # (The MediaNavigationPanel/MediaListPanel DEFAULT_CSS contract
    # assertions were removed with the Widgets/Media package,
    # TASK-38605 dead-code purge.)


def test_bundled_media_selected_states_match_source_contracts():
    text = _bundle_union_text()
    for selector in (
        ".keyword-list .keyword-item.selected",
        ".keyword-list .keyword-item.selected:hover",
        ".review-items-list .review-item.selected",
        ".review-items-list .review-item.selected:hover",
    ):
        assert_readable_selected_state_contract(css_block(text, selector))


@pytest.mark.unit
@pytest.mark.parametrize(
    "selector",
    (
        ".keyword-list .keyword-item:hover",
        ".review-items-list .review-item:hover",
    ),
)
def test_media_keyword_and_review_hover_states_use_neutral_surface(selector: str):
    for label, text in (
        ("_media.tcss", MEDIA.read_text(encoding="utf-8")),
        ("tldw_cli_modular.tcss + split sheets", _bundle_union_text()),
    ):
        blocks = css_blocks(text, selector)
        assert blocks, f"{label} is missing {selector}"
        assert len(blocks) == 1, f"{label} should define exactly one {selector}"
        assert_native_row_hover_state_contract(blocks[0])


@pytest.mark.unit
@pytest.mark.parametrize(
    "selector",
    (
        ".review-item",
        ".review-item.selected",
        ".review-item.selected:hover",
        ".review-item:hover",
    ),
)
def test_media_review_item_styles_are_scoped_to_media_review_list(selector: str):
    for label, text in (
        ("_media.tcss", MEDIA.read_text(encoding="utf-8")),
        ("tldw_cli_modular.tcss + split sheets", _bundle_union_text()),
    ):
        assert (
            css_blocks(text, selector) == []
        ), f"{label} should not define unscoped {selector}"


def test_repo_tree_widget_states_match_code_repo_contract():
    from tldw_chatbook.Widgets.Coding_Widgets.repo_tree_widgets import TreeNode

    hover = css_block(TreeNode.DEFAULT_CSS, ".tree-expand-btn:hover")
    source_hover = css_block(
        CODE_REPO.read_text(encoding="utf-8"), ".tree-expand-btn:hover"
    )
    # TASK-16811: the widget's own .tree-node-selected copy was dead weight
    # the bundle always beat, and its local `$ds-*:` fallbacks shadowed the
    # tokens; _code_repo.tcss is the single owner now.
    assert "$ds-focus-bg:" not in TreeNode.DEFAULT_CSS
    assert ".tree-node-selected {" not in TreeNode.DEFAULT_CSS
    selected = css_block(CODE_REPO.read_text(encoding="utf-8"), ".tree-node-selected")
    assert_native_row_hover_state_contract(hover)
    assert_native_row_hover_state_contract(source_hover)
    assert_readable_selected_state_contract(selected)
    assert_no_dominant_selected_geometry(selected)

    for text in (
        CODE_REPO.read_text(encoding="utf-8"),
        _bundle_union_text(),
    ):
        assert_native_row_hover_state_contract(
            css_block(text, ".tree-expand-btn:hover")
        )


def test_chatbooks_search_input_focus_uses_stable_thin_contracts():
    text = CHATBOOKS_IMPROVED.read_text(encoding="utf-8")
    base = css_block(text, "ChatbooksWindowImproved .search-input")
    focus = css_block(text, "ChatbooksWindowImproved .search-input:focus")
    assert_stable_solid_border_geometry(base, focus)
    assert_thin_input_focus(focus)
    assert "background: $ds-input-focus-bg;" in focus

    inline_text = CHATBOOKS_WINDOW_IMPROVED.read_text(encoding="utf-8")
    inline_base = css_block(inline_text, ".search-input")
    # TASK-16811: the :focus rule moved into css/components/_widgets.tcss,
    # scoped to the window (its local `$ds-input-focus-*:` fallbacks here
    # shadowed the bundle tokens); the window source must stay free of
    # local $ds declarations.
    assert "$ds-input-focus-bg:" not in inline_text
    bundle_focus = css_block(
        WIDGETS.read_text(encoding="utf-8"),
        "ChatbooksWindowImproved .search-input:focus",
    )
    assert_stable_solid_border_geometry(inline_base, bundle_focus)
    assert_thin_inline_input_focus(bundle_focus)


def test_library_rag_query_input_uses_stable_thin_contracts():
    text = AGENTIC.read_text(encoding="utf-8")
    base = css_block(text, "#library-rag-query-input")
    focus = css_block(text, "#library-rag-query-input:focus")
    assert_stable_solid_border_geometry(base, focus)
    assert_thin_input_focus(focus)
    assert "background: $ds-input-focus-bg;" in focus


@pytest.mark.unit
def test_library_rag_result_card_focus_uses_stable_border_geometry():
    """Task 12/RAG-36: the focusable evidence-row card border only changes
    COLOR on focus (never adds a border edge the base rule doesn't already
    reserve, per the stable-border-geometry rule from Task 5 -- otherwise
    Tab/Shift+Tab through the results list would visibly jitter). Also
    confirms focus is distinguished from `.library-rag-result-row.is-
    selected`'s own $ds-focus-bg/$ds-focus-fg treatment by NOT touching
    background/color, so "keyboard is here" never reads as "this evidence
    is selected"."""
    for _, text in (
        ("agentic family source sheets", AGENTIC.read_text(encoding="utf-8")),
        ("tldw_cli_modular.tcss + split sheets", _bundle_union_text()),
    ):
        base = css_block(text, ".library-rag-result-card")
        focus = css_block(text, ".library-rag-result-card:focus")
        assert_stable_solid_border_geometry(base, focus)
        assert "border: solid $ds-focus-accent;" in focus
        assert "border-bottom: solid $ds-focus-accent;" in focus
        assert "outline: heavy" not in focus
        assert "$primary" not in focus
        assert "$accent" not in focus
        assert "background:" not in focus
        assert "color:" not in focus


def test_tamagotchi_focus_uses_non_obscuring_custom_widget_contract():
    from tldw_chatbook.Widgets.Tamagotchi.base_tamagotchi import BaseTamagotchi

    text = BaseTamagotchi.DEFAULT_CSS
    base = css_block(text, "BaseTamagotchi")
    assert "border: round" in base
    assert "background: $panel;" in base
    assert "border: round $surface-lighten-1;" in base
    # TASK-16811: the :focus state moved into css/components/_widgets.tcss
    # (the widget-local `$ds-*:` fallbacks shadowed the bundle tokens); the
    # DEFAULT_CSS must stay free of local $ds declarations.
    assert "$ds-focus-bg:" not in text
    focus = css_block(WIDGETS.read_text(encoding="utf-8"), "BaseTamagotchi:focus")
    assert_custom_widget_focus_contract(focus)


def test_compact_custom_buttons_use_readable_focus_cues():
    # TASK-16811: both rules moved into css/components/_widgets.tcss (the
    # widget-local `$ds-*:` fallbacks beside them shadowed the bundle
    # tokens); the widget sources must stay free of local $ds declarations.
    widgets_text = WIDGETS.read_text(encoding="utf-8")
    for source, selector in (
        (EMOJI_PICKER, "EmojiButton.emoji_button:focus"),
        (ENHANCED_FILE_PICKER, "PathBreadcrumbs .breadcrumb-button:focus"),
    ):
        assert "$ds-focus-bg:" not in source.read_text(encoding="utf-8")
        block = css_block(widgets_text, selector)
        assert_non_obscuring_focus(block)
        assert "$primary" not in block
        assert "$accent" not in block
        assert "background: $ds-focus-bg;" in block
        assert "color: $ds-focus-fg;" in block


def test_config_search_highlight_focus_uses_thin_non_semantic_focus():
    text = CONFIG_SEARCH.read_text(encoding="utf-8")
    for base_selector, focus_selector in (
        (".search-highlight", "Input.search-highlight:focus"),
        ("TextArea.search-highlight", "TextArea.search-highlight:focus"),
    ):
        base = css_block(text, base_selector)
        focus = css_block(text, focus_selector)
        assert_stable_solid_border_geometry(base, focus)
        assert_thin_input_focus(focus)
        assert "background: $ds-input-focus-bg;" in focus


def test_legacy_sidebar_focus_overrides_defer_to_shared_contracts():
    text = SIDEBARS.read_text(encoding="utf-8")
    for selector in (
        ".sidebar *:focus",
        ".sidebar Button:focus",
        ".sidebar Select:focus",
        ".sidebar Input:focus",
        ".setting-input:focus",
        ".sidebar-resize-button:focus",
    ):
        assert css_blocks(text, selector) == []


def test_sidebar_section_focus_within_uses_non_semantic_container_cue():
    for path in (SIDEBARS, BUNDLE):
        blocks = css_blocks(
            path.read_text(encoding="utf-8"),
            ".sidebar-section-collapsible:focus-within",
        )
        assert blocks, "Missing CSS block for .sidebar-section-collapsible:focus-within"
        if path == SIDEBARS:
            assert len(blocks) == 1
        block = blocks[-1]
        assert "outline: heavy" not in block
        assert "border: thick" not in block
        assert "$primary" not in block
        assert "$accent" not in block
        assert "$warning" not in block
        assert "$error" not in block
        assert "border: round $ds-focus-accent;" in block
        assert "background: $ds-focus-bg;" in block


@pytest.mark.parametrize(
    "selector", (".setting-input", ".sidebar-input", ".sidebar Select")
)
def test_sidebar_inputs_use_stable_base_geometry_for_shared_focus(selector: str):
    text = SIDEBARS.read_text(encoding="utf-8")
    block = css_block(text, selector)
    assert "border: thick" not in block
    assert "border: round" not in block
    assert "border: solid" in block
    assert "border-bottom: solid" in block


@pytest.mark.parametrize(
    "selector", (".setting-input", ".sidebar-input", ".sidebar Select")
)
def test_bundled_sidebar_inputs_keep_stable_effective_geometry(selector: str):
    text = _bundle_union_text()
    blocks = css_blocks(text, selector)
    assert blocks
    block = blocks[-1]
    assert "border: thick" not in block
    assert "border: round" not in block
    assert "border: solid" in block
    assert "border-bottom: solid" in block


@pytest.mark.parametrize(
    "selector",
    (
        ".search-result-item:hover",
        ".reset-button:hover",
    ),
)
def test_sidebar_hover_states_use_neutral_readable_surface(selector: str):
    source_blocks = css_blocks(SIDEBARS.read_text(encoding="utf-8"), selector)
    assert source_blocks, f"layout/_sidebars.tcss is missing {selector}"
    assert (
        len(source_blocks) == 1
    ), f"layout/_sidebars.tcss should define exactly one {selector}"
    assert_native_row_hover_state_contract(source_blocks[0])

    bundled_blocks = css_blocks(_bundle_union_text(), selector)
    assert bundled_blocks, f"tldw_cli_modular.tcss is missing {selector}"
    assert_native_row_hover_state_contract(bundled_blocks[-1])


def test_library_notes_focus_cues_are_visible_without_obscuring_content():
    """Database Notes gives scroll surfaces and conflict recovery real focus cues."""
    for text in (
        AGENTIC.read_text(encoding="utf-8"),
        _bundle_union_text(),
    ):
        for selector in (
            "#library-note-preview-region:focus",
            "#library-note-context-region:focus",
        ):
            block = css_block(text, selector)
            assert "outline: heavy" not in block
            assert "reverse" not in block
            # task-32613 AC#1: `heavy`, not `solid`. The old accent-coloured
            # `solid` was the SAME glyph the blurred border already painted,
            # so the only thing that changed on focus was colour and the two
            # scroll owners were the one pair of Notes stops invisible in a
            # monochrome dump. `heavy` is still one cell, still non-obscuring
            # (it repaints border cells, not content), and `outline: none`
            # keeps the reset's `*:focus { outline: solid }` from painting
            # `solid` back over it.
            assert "border: heavy $ds-input-focus-accent;" in block
            assert "outline: none;" in block
            assert "background: $ds-input-focus-bg;" in block

        conflict = css_block(text, "#library-note-conflict-copy:focus")
        assert_non_obscuring_focus(conflict)
        assert "background: $ds-focus-bg;" in conflict
        assert "color: $ds-focus-fg;" in conflict


def test_library_notes_labeled_fields_keep_stable_non_semantic_focus_geometry():
    """Filter, title, body, and both keyword editors use the shared thin cue."""
    text = _bundle_union_text()
    for selector in (
        "Input:focus",
        "TextArea:focus",
    ):
        assert_thin_input_focus(css_block(text, selector))

    for selector in (
        "#library-notes-filter:focus",
        "#library-note-title:focus",
        "#library-note-keywords:focus",
    ):
        block = css_block(text, selector)
        assert "outline: heavy" not in block
        assert "reverse" not in block
        assert "background: $ds-input-focus-bg;" in block
        assert "color: $ds-text-primary;" in block
