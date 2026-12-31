"""TASK-1340: Settings footer hints must be honest (ADR-299).

Before this task the footer advertised ``s save category`` / ``r revert
category`` / ``t test category`` for ALL 19 Settings categories even though
``t`` is implemented for only five of them and ``s``/``r`` only apply to the
five guided-mutation categories; pressing those keys while a text input had
focus silently no-op'd; and revert discarded all staged edits instantly with
no confirmation.

These tests pin:
* per-category advertised hint sets (only working keys are advertised);
* REAL key behavior for s/r/t (task-1367): with a text field focused the
  printable keys type into the field (Textual Input consumes them -- the
  field IS the feedback); with focus outside text entry the screen bindings
  fire their actions;
* a confirmation dialog before a dirty category's staged edits are
  discarded (clean categories keep the "nothing to revert" path);
* narrow-width discoverability: task-2860/LIB-18 reordered the responsive
  ladder so the screen's OWN hints outrank the global cluster -- the
  globals compact first (``AppFooterStatus.GLOBAL_HINTS_COMPACT``) while
  the screen hints stay intact, and only once even that no longer fits
  does the screen context collapse to an ellipsis. F1 help must still list
  the ACTIVE category's working shortcuts once that collapse happens.
"""

from types import SimpleNamespace

import pytest
from textual.widgets import Input, Static

from Tests.private_profile import private_profile_test
from Tests.UI.test_destination_shells import (
    DestinationHarness,
    _active_destination_screen,
)
from Tests.UI.test_screen_navigation import _build_test_app
from Tests.UI.test_settings_category_sweep import (
    ALL_CATEGORY_IDS,
    _click_settings_category,
    _settle_settings,
)
from Tests.UI.test_settings_personal_context import (
    _ProfileServiceStub,
    _ready_snapshot,
)
from tldw_chatbook.state.settings_config_models import SettingsCategoryId
from tldw_chatbook.UI.Screens.settings_screen import (
    GUIDED_SETTINGS_MUTATION_CATEGORIES,
    SettingsScreen,
)
from tldw_chatbook.UI.Screens.settings_tools_hub import TOOLS_HUB_MODE_SHORTCUTS
from tldw_chatbook.UI.Workbench.help import WorkbenchHelpPanel
from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

_HINT_LABELS = ("save category", "revert category")
# task-1714: the `t` hint uses each category's real verb, so the honest-set
# checks must track every advertised verb, not a single generic label.
_TEST_VERB_LABELS = frozenset(SettingsScreen.TEST_ACTION_LABELS.values())
_PROFILE_ACTION_LABELS = frozenset(
    label for _key, label in SettingsScreen.PERSONAL_CONTEXT_SHORTCUTS
)
_ALL_KNOWN_LABELS = (
    frozenset(_HINT_LABELS)
    | _TEST_VERB_LABELS
    | _PROFILE_ACTION_LABELS
    | {"test category", "revert raw draft"}
)


def _expected_labels(
    screen: SettingsScreen, category: SettingsCategoryId
) -> tuple[str, ...]:
    return tuple(label for _key, label in screen._category_footer_shortcuts(category))


def test_category_footer_shortcuts_only_advertise_working_keys():
    """Pure mapping check across all 12 sidebar categories (no Pilot needed)."""
    assert len(ALL_CATEGORY_IDS) >= 12
    # task-35150: the mapping is an instance method now (the TOOLS branch
    # reads the mounted hub pane), but it is still instance-STATE-only --
    # an unmounted screen has no pane, so TOOLS resolves to its servers-mode
    # default set whatever app instance backs the screen. A stub keeps this
    # check pure instead of dragging in the `_build_test_app()` bootstrap
    # the rest of this file's mounted tests already own.
    screen = SettingsScreen(SimpleNamespace(unified_mcp_service=None))
    for category_value in ALL_CATEGORY_IDS:
        category = SettingsCategoryId(category_value)
        shortcuts = screen._category_footer_shortcuts(category)
        if category is SettingsCategoryId.TOOLS:
            # ADR-240 (task-35150): TOOLS & MCP runs the hub's own per-mode
            # key model (1-4/a/r everywhere, t in Tools mode, space in
            # Permissions) instead of the s/r/t draft verbs, so the generic
            # verb assertions below do not apply. Unmounted (no pane), the
            # mapping pins the servers-mode default set.
            assert shortcuts == TOOLS_HUB_MODE_SHORTCUTS["servers"]
            continue
        theme_keys = SettingsScreen.THEME_SHORTCUTS
        if category is SettingsCategoryId.THEME:
            # TASK-33062: the theme list's own bindings, listed after the
            # screen-level keys (and only there).
            assert shortcuts[-len(theme_keys) :] == theme_keys
            shortcuts = shortcuts[: -len(theme_keys)]
        keys = tuple(key for key, _label in shortcuts)
        # Guided categories own the paired save/revert path; Network's
        # registered panel (ADR-303 staged, no SettingsDraft) saves and
        # reverts too (TASK-1378.1).
        has_save = (
            category in GUIDED_SETTINGS_MUTATION_CATEGORIES
            or category
            in (
                SettingsCategoryId.NETWORK,
                SettingsCategoryId.IMAGE_GENERATION,
                SettingsCategoryId.VIDEO_GENERATION,
            )
        )
        assert ("s" in keys) == has_save
        assert ("r" in keys) == (
            has_save or category is SettingsCategoryId.ADVANCED_CONFIG
        )
        # t is only advertised where a test action is actually implemented.
        assert ("t" in keys) == (
            category in SettingsScreen.TESTABLE_SETTINGS_CATEGORIES
        )
        for key in {"a", "e", "d", "x"}:
            assert (key in keys) == (category is SettingsCategoryId.PERSONAL_CONTEXT)
        # Keys and labels stay in lockstep (ADR-299 rule 4: 1:1, no stubs).
        expected_labels = []
        if has_save:
            expected_labels.append("save category")
        if has_save:
            expected_labels.append("revert category")
        if category is SettingsCategoryId.ADVANCED_CONFIG:
            expected_labels.append("revert raw draft")
        if category in SettingsScreen.TESTABLE_SETTINGS_CATEGORIES:
            expected_labels += [
                SettingsScreen.TEST_ACTION_LABELS.get(category, "test category")
            ]
        if category is SettingsCategoryId.PERSONAL_CONTEXT:
            expected_labels += [
                label for _key, label in SettingsScreen.PERSONAL_CONTEXT_SHORTCUTS
            ]
        assert tuple(label for _key, label in shortcuts) == tuple(expected_labels)


# task-35597: the app-constructing tests below keep the collection-time
# bootstrap profile (same ADR-126 admission reason as the censused settings
# suites): under isolate_test_environment's per-test TLDW_CONFIG_PATH
# redirect, the guarded config reads on these mount paths fail closed with
# RecoveryRequired("raw_source_selection_changed") before any assertion
# runs. The @private_profile_test cases above already isolate per child.
@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_profile_footer_explains_escape_hatch_while_editor_owns_keys() -> None:
    app = _build_test_app()
    app._personal_context_service = _ProfileServiceStub(_ready_snapshot())
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, SettingsCategoryId.PERSONAL_CONTEXT.value)
        await host.workers.wait_for_complete()
        await pilot.pause()
        screen = _active_destination_screen(host)
        assert (
            screen._active_personal_context_shortcuts()
            == SettingsScreen.PERSONAL_CONTEXT_SHORTCUTS
        )
        screen._text_entry_focused = lambda: True

        assert screen._footer_shortcut_entries() == tuple(
            (f"Esc, {key}", label)
            for key, label in SettingsScreen.PERSONAL_CONTEXT_SHORTCUTS
        )


@pytest.mark.asyncio
@private_profile_test
async def test_footer_hints_follow_the_active_category(request):
    """The live footer re-registers its hint set on every category switch."""
    app = _build_test_app()
    app._personal_context_service = _ProfileServiceStub(_ready_snapshot())
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings(pilot)
        screen = _active_destination_screen(host)
        footer = screen.query_one(AppFooterStatus)

        for category_value in ALL_CATEGORY_IDS:
            await _click_settings_category(pilot, category_value)
            screen = _active_destination_screen(host)
            footer = screen.query_one(AppFooterStatus)
            expected = {label for _key, label in screen._footer_shortcut_entries()}
            if category_value == SettingsCategoryId.PERSONAL_CONTEXT.value:
                assert expected == _PROFILE_ACTION_LABELS
            for label in expected:
                assert label in footer.shortcut_text, (
                    f"{category_value}: footer must advertise {label!r}, "
                    f"got {footer.shortcut_text!r}"
                )
            for label in _ALL_KNOWN_LABELS - expected:
                assert label not in footer.shortcut_text, (
                    f"{category_value}: footer must NOT advertise dead key "
                    f"{label!r}, got {footer.shortcut_text!r}"
                )


@pytest.mark.asyncio
@private_profile_test
async def test_printable_shortcut_keys_type_into_focused_text_fields(request):
    """Real key behavior (task-1367): Textual Input consumes printable keys,
    so s/r/t with a text field focused legitimately type into the field --
    the field IS the feedback. No action fires, no dialog, no crash."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "providers-models")
        screen = _active_destination_screen(host)
        # TASK-33007.3, rewritten on purpose: the Model field users type in
        # is the Default model picker's; #settings-model-value is a hidden,
        # unfocusable adapter.
        model_input = screen.query_one("#model-search-picker-input", Input)
        model_input.focus()
        await pilot.pause()
        assert screen.app.focused is model_input
        before = model_input.value

        toasts = []
        host.notify = lambda message, **kwargs: toasts.append(message)

        await pilot.press("s", "r", "t")
        await pilot.pause()

        # The keys typed into the field; none of the s/r/t actions fired.
        # Not `before + "srt"`: Textual's `Input` ships `select_on_focus=True`,
        # so focusing a NON-EMPTY field selects its contents and the first
        # keystroke replaces them. That only became visible once the test
        # config stopped being empty (task-15270) -- the shipping app has
        # `[chat_defaults] model` set from the config template, so this is
        # the behaviour a real user gets, and the claim under test (printable
        # keys reach the field, not the screen bindings) is unchanged.
        assert model_input.value.endswith("srt")
        assert model_input.value != before
        assert not isinstance(host.screen, ConfirmationDialog)
        assert not toasts, f"no action toasts must fire, got {toasts}"


@pytest.mark.asyncio
@private_profile_test
async def test_shortcut_keys_fire_actions_outside_text_entry(request):
    """With focus outside text entry, s/r/t reach the screen bindings:
    s -> save notice, r -> revert confirmation dialog, t -> test stub toast."""
    app = _build_test_app()
    app.app_config["web_server"] = {"font_size": 12}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings(pilot)
        toasts = []
        host.notify = lambda message, **kwargs: toasts.append(message)

        # t on a category without a test action -> honest stub toast.
        await _click_settings_category(pilot, "theme")
        # ThemeOptionList owns `t` for Try; exercise the SCREEN binding.
        _active_destination_screen(host).set_focus(None)
        await pilot.pause()
        await pilot.press("t")
        await pilot.pause()
        assert any("No test action is available" in toast for toast in toasts), (
            f"expected the test stub toast, got {toasts}"
        )

        # s on a clean guided category -> "no changes" notice, nothing saved.
        await _click_settings_category(pilot, "console-behavior")
        toasts.clear()
        await pilot.press("s")
        await pilot.pause()
        assert any("No Settings changes to save" in toast for toast in toasts), (
            f"expected the clean-save notice, got {toasts}"
        )

        # r on a dirty guided category -> the revert confirmation dialog.
        await _click_settings_category(pilot, "appearance")
        screen = _active_destination_screen(host)
        font_size = screen.query_one("#settings-appearance-font-size", Input)
        font_size.value = "16"
        screen.handle_appearance_font_size_changed(
            Input.Changed(font_size, font_size.value)
        )
        category = SettingsCategoryId.APPEARANCE
        assert screen._category_has_unsaved_changes(category)
        await pilot.press("r")
        await pilot.pause()
        assert isinstance(host.screen, ConfirmationDialog)
        assert screen._category_has_unsaved_changes(category)  # nothing discarded
        await pilot.click("#cancel-button")
        await pilot.pause()
        assert not isinstance(host.screen, ConfirmationDialog)
        assert font_size.value == "16"


@pytest.mark.asyncio
@private_profile_test
async def test_revert_with_unsaved_changes_requires_confirmation(request):
    """Dirty-category revert asks first; confirm discards, cancel keeps."""
    app = _build_test_app()
    app.app_config["web_server"] = {"font_size": 12}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "appearance")
        screen = _active_destination_screen(host)
        font_size = screen.query_one("#settings-appearance-font-size", Input)
        font_size.value = "16"
        screen.handle_appearance_font_size_changed(
            Input.Changed(font_size, font_size.value)
        )
        category = SettingsCategoryId.APPEARANCE
        assert screen._category_has_unsaved_changes(category)

        screen.action_settings_revert_category()
        await pilot.pause()

        # A confirmation dialog is up and NOTHING was discarded yet.
        dialog = host.screen
        assert isinstance(dialog, ConfirmationDialog)
        assert screen._category_has_unsaved_changes(category)
        assert font_size.value == "16"

        # Cancel keeps the staged edits.
        await pilot.click("#cancel-button")
        await pilot.pause()
        assert not isinstance(host.screen, ConfirmationDialog)
        assert screen._category_has_unsaved_changes(category)
        assert font_size.value == "16"

        # Re-invoke and confirm: now the staged edits are discarded.
        screen.action_settings_revert_category()
        await pilot.pause()
        assert isinstance(host.screen, ConfirmationDialog)
        await pilot.click("#confirm-button")
        await pilot.pause()
        assert not screen._category_has_unsaved_changes(category)
        assert font_size.value == "12"


@pytest.mark.asyncio
@private_profile_test
async def test_revert_without_changes_keeps_the_nothing_to_revert_path(request):
    """A clean category never sees the confirmation dialog."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "console-behavior")
        screen = _active_destination_screen(host)
        assert not screen._category_has_unsaved_changes(
            SettingsCategoryId.CONSOLE_BEHAVIOR
        )

        toasts = []
        host.notify = lambda message, **kwargs: toasts.append(message)
        screen.action_settings_revert_category()
        await pilot.pause()

        assert not isinstance(host.screen, ConfirmationDialog)
        assert any("No Settings changes to revert" in toast for toast in toasts)


@pytest.mark.asyncio
@private_profile_test
async def test_narrow_footer_collapses_but_f1_help_stays_truthful(request):
    """The screen's own hints outrank the global cluster (task-2860/LIB-18).

    The ladder compacts the globals first, then retains the highest-priority
    screen actions that fit. At 70 columns Storage keeps ``s`` visible while
    lower-priority ``r``/``t`` move to F1 help, where every active shortcut
    remains discoverable."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    # At 70 columns the responsive prefix keeps only the primary Settings
    # action alongside compact globals.
    async with host.run_test(size=(70, 28)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "storage")
        screen = _active_destination_screen(host)
        footer = screen.query_one(AppFooterStatus)

        collapsed_text = str(footer.query_one("#footer-key-quit", Static).renderable)
        assert collapsed_text.startswith("s save category"), collapsed_text
        assert "revert category" not in collapsed_text
        assert "check storage" not in collapsed_text

        screen.action_show_workbench_help()
        await pilot.pause()

        panel = host.screen
        assert isinstance(panel, WorkbenchHelpPanel)
        help_text = panel.state.render_text()
        for label in _expected_labels(screen, SettingsCategoryId.STORAGE):
            assert label in help_text, (
                f"F1 help must keep {label!r} discoverable, got {help_text!r}"
            )

        await pilot.press("escape")
        await pilot.pause()

        # On a read-only category the help panel is equally honest: no dead
        # keys are taught.
        await _click_settings_category(pilot, "theme")
        screen = _active_destination_screen(host)
        screen.action_show_workbench_help()
        await pilot.pause()
        panel = host.screen
        assert isinstance(panel, WorkbenchHelpPanel)
        help_text = panel.state.render_text()
        for label in _ALL_KNOWN_LABELS:
            assert label not in help_text


@pytest.mark.bootstrap_profile
def test_f1_help_has_contract_content_for_every_category():
    """TASK-23110: every category's F1 help body carries the save contract,
    ownership, and verbs -- no category may open an empty (title-only)
    scroll body, as Schedules did."""
    app = _build_test_app()
    screen = SettingsScreen(app)
    members = tuple(SettingsCategoryId)
    # task-35597: re-pinned 30 -> 33 (three categories landed since the pin;
    # the loop below covers each new member, only the count had gone stale).
    assert len(members) == 33
    for category in members:
        state = screen._workbench_help_state(category)
        body = state.render_text()
        assert body.strip() != state.title.strip(), category
        assert state.notes, category
        assert all(note.strip() for note in state.notes), category
        assert any(note.startswith("Save contract: ") for note in state.notes), category
        # Ownership: either the matrix's runtime-owner line, or the
        # read-only domain pages' single "Owned by X" sentence
        # (review finding 11 de-duplicated their four echoes).
        assert any(
            note.startswith(("Runtime owner: ", "Owned by ")) for note in state.notes
        ), category
        # Verbs: either real category shortcuts, or an explicit statement
        # that none exist here.
        if category is SettingsCategoryId.PERSONAL_CONTEXT:
            # Live profile state narrows this category's actions; the
            # unmounted screen used here has none active, while the static
            # contract remains covered by the mounted footer tests above.
            assert (
                screen._category_footer_shortcuts(category)
                == SettingsScreen.PERSONAL_CONTEXT_SHORTCUTS
            )
        else:
            assert state.shortcuts or any(
                note.startswith("No shortcut keys") for note in state.notes
            ), category
        # The ownership matrix must actually cover the category -- the
        # missing-record placeholder is developer copy, not help.
        assert "Ownership record missing" not in body, category
        # Finding 11: no note's substantial value is repeated under a
        # second prefix within one body. The ownership line is exempt --
        # it stays explicit even when the boundary sentence names the
        # same owner.
        values = [
            note.split(": ", 1)[1].strip().rstrip(".").lower()
            for note in state.notes
            if ": " in note and not note.startswith("Runtime owner: ")
        ]
        for value in values:
            if len(value) >= 20:
                carriers = [v for v in values if value in v]
                assert len(carriers) == 1, (category, value)


@pytest.mark.bootstrap_profile
def test_f1_help_video_gen_states_a_coherent_write_contract():
    """Review finding 6 (TASK-23110): Video Gen mutates like Image Gen --
    its help must not pair a draft badge with read-only-ownership copy."""
    app = _build_test_app()
    screen = SettingsScreen(app)
    body = screen._workbench_help_state(
        SettingsCategoryId.VIDEO_GENERATION
    ).render_text()
    assert "Save contract: Draft — save/revert below." in body
    assert "Writes here: yes." in body
    assert "Console owns /generate-video" in body
    assert "read-only defaults" not in body, body
    assert "Settings shows read-only" not in body, body


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_f1_help_renders_literal_brackets_in_notes():
    """Review finding 7 (TASK-23110): the help body must not eat literal
    bracket text as Textual markup -- Agents' boundary copy contains
    "[tools]"."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "agents")
        screen = _active_destination_screen(host)
        screen.action_show_workbench_help()
        await pilot.pause()
        panel = host.screen
        assert isinstance(panel, WorkbenchHelpPanel)
        assert "[tools] gates" in panel.state.render_text()
        body = panel.query_one("#workbench-help-body", Static)
        assert "[tools] gates" in str(body.render()), (
            "help body consumed the literal [tools] text as markup"
        )


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_f1_help_panel_body_carries_category_contract_when_mounted():
    """TASK-23110 (review round): the contract notes must survive the REAL
    F1 flow, not just the builder.

    ``test_f1_help_has_contract_content_for_every_category`` calls the
    private ``_workbench_help_state`` builder directly, so every break
    BETWEEN that builder and the panel the user actually reads would stay
    green: notes dropped from the ``WorkbenchHelpState`` the action
    constructs, a ``notes_heading`` that never reaches the body, or a body
    widget fed something other than ``render_text()``. This test presses
    the real path -- ``action_show_workbench_help`` on the mounted screen
    -- and asserts against the rendered ``#workbench-help-body`` output for
    BOTH contract shapes:

    * a draft-save category (Storage): save contract, ownership, and its
      real verbs;
    * an immediate-write category (Schedules -- the page whose F1 body used
      to open empty, which is what TASK-23110 fixed): its live ownership
      contract and an explicit "no shortcuts" statement instead of
      advertised dead keys.
    """
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings(pilot)

        # --- Draft-save category -------------------------------------
        await _click_settings_category(pilot, "storage")
        screen = _active_destination_screen(host)
        screen.action_show_workbench_help()
        await pilot.pause()
        panel = host.screen
        assert isinstance(panel, WorkbenchHelpPanel)
        body = str(panel.query_one("#workbench-help-body", Static).render())

        assert "Settings: Storage" in body, body
        # Never a title-only scroll again.
        assert len(body.strip().splitlines()) > 1, body
        assert "How this category works" in body, body
        assert "Save contract: Draft — save with s." in body, body
        assert (
            "Runtime owner: Settings persisted defaults; storage services "
            "active handles." in body
        ), body
        assert "Writes here: yes." in body, body
        for label in _expected_labels(screen, SettingsCategoryId.STORAGE):
            assert label in body, f"rendered F1 body must teach {label!r}, got {body!r}"

        await pilot.press("escape")
        await pilot.pause()

        # --- Immediate-write domain category -------------------------
        await _click_settings_category(pilot, "schedules")
        screen = _active_destination_screen(host)
        screen.action_show_workbench_help()
        await pilot.pause()
        panel = host.screen
        assert isinstance(panel, WorkbenchHelpPanel)
        body = str(panel.query_one("#workbench-help-body", Static).render())

        assert "Settings: Schedules" in body, body
        assert len(body.strip().splitlines()) > 1, body
        assert "How this category works" in body, body
        assert "Save contract: Applies immediately." in body, body
        assert "Watchlists → Briefings" in body, body
        assert "daily time or rolling interval" in body, body
        assert "Artifacts collection cadence" not in body, body
        assert "Writes here: yes." in body, body
        assert "No shortcut keys are specific to this category." in body, body
        # Honesty: immediate persistence must not teach save/revert/test keys.
        for label in _ALL_KNOWN_LABELS:
            assert label not in body, (
                f"immediate-write F1 body must not advertise {label!r}, got {body!r}"
            )


_TEST_STUB_TOAST = "No test action is available"
_SAVE_STUB_TOAST = "has no save action yet"


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_advertised_capabilities_match_real_action_branches():
    """Drift guard (task-1340 review): advertised keys must track REAL code.

    Probes the actual actions per category instead of trusting the
    frozensets:

    * ``t``: the "No test action is available" stub toast must fire IFF the
      category is NOT in TESTABLE_SETTINGS_CATEGORIES. Adding a test
      branch (or deleting one) without updating the frozenset goes red.
      TOOLS & MCP (ADR-240, task-35150) is the one carve-out: its ``t``
      drives the hub pane's Test Tool flow instead of the stub, pinned in
      test_settings_tools_hub.py.
    * ``s``: probed in CLEAN state only, so nothing is ever written -- every
      guided save branch early-returns "No Settings changes to save." when
      the category has no staged edits. The "has no save action yet"
      fallthrough stub must NEVER fire for a GUIDED_SETTINGS_MUTATION_
      CATEGORIES member (a removed save branch goes red). The reverse
      direction (a real save branch added for a non-guided category while
      the frozenset stays stale) is structurally unreachable: the action's
      own ``category not in GUIDED...`` guard returns first -- the frozenset
      IS the save capability gate, unlike the test side, where the stub is
      a fallthrough. Dirty-state save behavior per guided category is
      covered by the real save tests in test_settings_configuration_hub.py.
    """
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings(pilot)
        toasts = []
        host.notify = lambda message, **kwargs: toasts.append(message)

        for category_value in ALL_CATEGORY_IDS:
            await _click_settings_category(pilot, category_value)
            screen = _active_destination_screen(host)
            category = SettingsCategoryId(category_value)

            toasts.clear()
            screen.action_settings_test_category()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            test_stubbed = any(_TEST_STUB_TOAST in toast for toast in toasts)
            testable = category in SettingsScreen.TESTABLE_SETTINGS_CATEGORIES
            if category is SettingsCategoryId.TOOLS:
                # ADR-240 (task-35150): TOOLS `t` dispatches to the hub
                # pane's Test Tool flow (pinned in
                # test_settings_tools_hub.py) instead of the stub toast,
                # so the frozenset contract does not model this category.
                assert not test_stubbed, (
                    f"{category_value}: TOOLS `t` must reach the hub pane, "
                    f"not the stub toast (toasts: {toasts})"
                )
            else:
                assert test_stubbed == (not testable), (
                    f"{category_value}: test stub fired={test_stubbed} but "
                    f"category membership in TESTABLE_SETTINGS_CATEGORIES="
                    f"{testable} -- update the frozenset or the action "
                    f"branches (toasts: {toasts})"
                )

            toasts.clear()
            screen.action_settings_save_category()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            save_stubbed = any(_SAVE_STUB_TOAST in toast for toast in toasts)
            if (
                category in GUIDED_SETTINGS_MUTATION_CATEGORIES
                or category
                in (
                    SettingsCategoryId.NETWORK,
                    SettingsCategoryId.IMAGE_GENERATION,
                    SettingsCategoryId.VIDEO_GENERATION,
                )
            ):
                assert not save_stubbed, (
                    f"{category_value}: save-capable category hit the save stub -- a "
                    "save branch was removed without updating "
                    f"its advertised capability (toasts: {toasts})"
                )
            else:
                # Non-guided: guidance only, never a completed real save
                # (save-success toasts end in "saved."; guidance copy like
                # "Splash defaults are saved automatically." does not).
                assert not any("saved." in toast for toast in toasts), (
                    f"{category_value}: non-guided category performed a save "
                    f"(toasts: {toasts})"
                )


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_stacked_revert_dialogs_revert_only_once():
    """Two queued confirms must not double the revert (double toast)."""
    app = _build_test_app()
    app.app_config["web_server"] = {"font_size": 12}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "appearance")
        screen = _active_destination_screen(host)
        font_size = screen.query_one("#settings-appearance-font-size", Input)
        font_size.value = "16"
        screen.handle_appearance_font_size_changed(
            Input.Changed(font_size, font_size.value)
        )
        category = SettingsCategoryId.APPEARANCE
        assert screen._category_has_unsaved_changes(category)

        toasts = []
        host.notify = lambda message, **kwargs: toasts.append(message)

        # Two stacked dialogs before either is confirmed.
        screen.action_settings_revert_category()
        await pilot.pause()
        screen.action_settings_revert_category()
        await pilot.pause()
        assert isinstance(host.screen, ConfirmationDialog)

        await pilot.click("#confirm-button")
        await pilot.pause()
        assert isinstance(host.screen, ConfirmationDialog)  # second one underneath
        await pilot.click("#confirm-button")
        await pilot.pause()

        assert not screen._category_has_unsaved_changes(category)
        assert font_size.value == "12"
        reverted = [toast for toast in toasts if "changes reverted" in toast]
        assert len(reverted) == 1, f"expected exactly one revert toast, got {reverted}"
