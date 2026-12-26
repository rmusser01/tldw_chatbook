"""Regression tests for Tier 4 Workflow #16 (Console Hooks, Skills, & Plugins UX)."""

from __future__ import annotations

import asyncio

import pytest
import toml
from textual.widgets import Button, Checkbox, Input, OptionList, Static, TextArea

from Tests.Agents.test_hook_permissions import hook_file as _hook_file
from Tests.private_profile import private_profile_test
from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
from Tests.UI.test_console_workbench_contract import (
    ConsoleHarness,
    _configure_native_ready_console,
)
from Tests.UI.test_destination_shells import (
    DestinationHarness,
    _active_destination_screen,
    _build_test_app,
    _wait_for_selector,
)
from Tests.UI.test_library_shell import (
    LibraryProductionCSSHarness,
    _active_library_screen,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector as _wait_for_library_selector,
)
from Tests.UI.test_library_skills_reader import _open_skills_reader, _wire_skills
from Tests.UI.test_plugins_browse import BrowseApp, settled
from Tests.Plugins.conftest import (
    native_console as _native_console,
    native_package as _native_package,
)
from tldw_chatbook.UI.Library_Modules.skills_trust_modals import (
    SkillTrustBootstrapModal,
)
from tldw_chatbook.UI.Screens.settings_hooks import HooksSettingsPanel
from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen
from tldw_chatbook.Widgets.Console.console_hooks_review_modal import (
    ConsoleHooksReviewModal,
)
from tldw_chatbook.Widgets.Library.library_skills_canvas import (
    SKILL_EDITOR_ESCAPE_ONLY_HINTS,
    SKILL_EDITOR_SHORTCUT_HINTS,
)
from tldw_chatbook.Widgets.plugin_review_modal import PluginAuthorityResetModal
from tldw_chatbook.state.settings_config_models import SettingsCategoryId

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

hook_file = _hook_file
native_console = _native_console
native_package = _native_package


# --- WF16-01: Library Skills mode strip fits all 4 tabs at 120x40 & 80x24 ---


@pytest.mark.parametrize("size", [(120, 40), (80, 24)])
async def test_wf16_01_skills_mode_strip_fits_all_four_buttons(tmp_path, size):
    app = _build_test_app()
    local = _wire_skills(app, tmp_path)
    await local.create_skill(
        name="release-notes",
        content="---\nname: release-notes\ndescription: Release notes\n---\nBe exact.",
    )
    host = LibraryProductionCSSHarness(app)
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skills_reader(screen, pilot)
        row = await _wait_for_library_selector(
            screen, pilot, "#library-skill-row-release-notes"
        )
        row.press()
        await _wait_for_library_selector(screen, pilot, "#library-skill-mode-files")
        await pilot.pause()

        strip = screen.query_one("#library-skill-mode-strip")
        for mode in ("overview", "edit", "trust", "files"):
            btn = screen.query_one(f"#library-skill-mode-{mode}", Button)
            assert btn.region.width >= len(str(btn.label)), (
                mode,
                str(btn.label),
                btn.region,
            )
            assert btn.region.right <= strip.region.right, (
                mode,
                btn.region,
                strip.region,
            )


# --- WF16-02 & WF16-06: Settings Hooks focus, validation status, quotes, name, remove confirm ---


async def test_wf16_02_hooks_focus_validation_quotes_name_and_two_step_remove(
    hook_file,
):
    host = DestinationHarness(_build_test_app(), "settings")
    async with host.run_test(size=(120, 40)) as pilot:
        screen = _active_destination_screen(host)
        screen.apply_navigation_context({"category": "hooks"})
        await _wait_for_selector(screen, pilot, "#settings-hooks-list")
        panel = screen.query_one(HooksSettingsPanel)

        # No literal outer JSON quotes in the option list labels.
        listing = panel.query_one("#settings-hooks-list", OptionList)
        first_label = str(listing.get_option_at_index(0).prompt)
        assert '"' not in first_label, first_label

        # Add hook restores focus inside Hooks panel (#settings-hooks-event).
        panel.query_one("#settings-hooks-add", Button).focus()
        await pilot.press("enter")
        await pilot.pause()
        await pilot.pause()
        assert host.focused is not None
        assert host.focused.id == "settings-hooks-event"

        # Invalid save (empty command on newly added hook) updates inline status.
        panel.query_one("#settings-hooks-save", Button).focus()
        await pilot.press("enter")
        await pilot.pause()
        status_text = str(panel.query_one("#settings-hooks-status", Static).content)
        assert "Saved hooks are ready." not in status_text
        assert "Cannot save:" in status_text

        # Optional Name input persists on Save and appears unquoted in the list.
        panel.query_one("#settings-hooks-name", Input).value = "Audit Guard"
        panel.query_one("#settings-hooks-command", TextArea).load_text(
            '["python3", "-c", "pass"]'
        )
        await pilot.pause()
        async with asyncio.timeout(3):
            while panel.query_one("#settings-hooks-save", Button).has_class("-active"):
                await pilot.pause(0.01)
        panel.query_one("#settings-hooks-save", Button).focus()
        await pilot.press("enter")
        await host.workers.wait_for_complete()
        await pilot.pause()
        await pilot.pause()

        saved_hooks = toml.loads(hook_file.read_text())["hooks"]["hook"]
        assert saved_hooks[1]["name"] == "Audit Guard"
        # Focus stays inside Hooks panel after Save (not dropped to nav-home or None).
        assert host.focused is not None
        assert host.focused.id != "nav-home"
        assert panel in host.focused.ancestors

        listing = panel.query_one("#settings-hooks-list", OptionList)
        second_label = str(listing.get_option_at_index(1).prompt)
        assert "Audit Guard" in second_label and '"' not in second_label

        # Removing an already-saved hook requires two-step inline confirmation.
        remove_btn = panel.query_one("#settings-hooks-remove", Button)
        remove_btn.focus()
        await pilot.press("enter")
        await pilot.pause()
        assert len(panel.section["hook"]) == 2
        assert str(remove_btn.label) == "Confirm remove"
        assert host.focused is remove_btn

        async with asyncio.timeout(3):
            while remove_btn.has_class("-active"):
                await pilot.pause(0.01)
        await pilot.press("enter")
        await pilot.pause()
        await pilot.pause()
        assert len(panel.section["hook"]) == 1
        assert host.focused is not None and host.focused.id == "settings-hooks-list"


async def test_wf16_06_console_hooks_review_modal_restores_focus_on_row_render(
    hook_file,
):
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen
        await _wait_for_selector(console, pilot, "#console-control-hooks")
        console.query_one("#console-control-hooks").focus()
        await pilot.press("enter")
        async with asyncio.timeout(5):
            while not isinstance(host.screen, ConsoleHooksReviewModal):
                await pilot.pause(0.01)
        modal = host.screen
        await _wait_for_selector(modal, pilot, "#hook-review-details-0")
        # Simulate focus lost during a row recompose (e.g. button removed).
        modal.set_focus(None)
        await modal._render_rows()
        await pilot.pause()
        assert host.focused is not None
        assert modal in host.focused.ancestors


# --- WF16-03: PluginsScreen empty validation, Esc back honesty, initial focus, reset modal, keyring ---


@private_profile_test
async def test_wf16_03_plugins_empty_location_footer_honesty_focus_and_keyring(
    request, native_console
):
    app = BrowseApp(native_console)
    async with app.run_test(size=(120, 35)) as pilot:
        screen = app.screen
        await settled(pilot, screen)

        # Initial focus lands on #plugins-list (not nav-home).
        assert screen.focused is not None
        assert screen.focused.id == "plugins-list"

        # On top-level list at wide size, footer must not advertise "Esc back".
        shortcuts = dict(screen._footer_shortcut_registration[1])
        assert "Esc" not in shortcuts

        # Open Repository… form -> footer now advertises ("Esc", "back").
        screen.query_one("#plugins-repository", Button).press()
        await pilot.pause()
        assert dict(screen._footer_shortcut_registration[1]).get("Esc") == "back"

        # Submitting empty location writes explicit error to #plugins-form-result.
        screen.query_one("#plugins-location", Input).value = "   "
        screen.query_one("#plugins-submit", Button).press()
        await pilot.pause()
        result_text = str(screen.query_one("#plugins-form-result", Static).content)
        assert result_text == "Enter a repository URL or absolute local directory."
        assert screen.focused is screen.query_one("#plugins-location", Input)

        # Esc returns from form and removes Esc back from footer.
        await pilot.press("escape")
        await settled(pilot, screen)
        assert "Esc" not in dict(screen._footer_shortcut_registration[1])

        # Keyring-unavailable posture shows plain-language guidance in #plugins-status.
        async def unavailable():
            return "unavailable"

        native_console.service.authority_status = unavailable
        screen.query_one("#plugins-authority", Button).press()
        await pilot.pause(0.1)
        status = str(screen.query_one("#plugins-status", Static).content)
        assert "OS keyring is unavailable" in status

        # PluginAuthorityResetModal focuses #plugin-reset-review on mount.
        reset_modal = PluginAuthorityResetModal(native_console.service)
        await app.push_screen(reset_modal)
        await pilot.pause()
        assert app.focused is reset_modal.query_one("#plugin-reset-review", Button)


# --- WF16-04: SkillTrustBootstrapModal Enter focus, Show toggle, error clearing, hint ---


async def test_wf16_04_skill_trust_bootstrap_modal_ergonomics():
    app = ConsolidatedCSSApp(css_path=list(APP_STYLESHEETS))
    results: list[str | None] = []
    modal = SkillTrustBootstrapModal()

    async with app.run_test(size=(100, 36)) as pilot:
        await app.push_screen(modal, callback=results.append)
        await pilot.pause()

        first = modal.query_one("#skill-trust-bootstrap-input", Input)
        confirm = modal.query_one("#skill-trust-bootstrap-confirm-input", Input)
        error = modal.query_one("#skill-trust-bootstrap-error", Static)
        hint = modal.query_one("#skill-trust-bootstrap-hint", Static)
        show = modal.query_one("#skill-trust-bootstrap-show", Checkbox)

        assert modal.focused is first
        assert "8" in str(hint.content)
        assert "cannot be recovered" in str(hint.content).lower()

        # Enter in first input advances focus to confirm input (no premature mismatch error).
        first.value = "short"
        await pilot.pause()
        assert "8+" in str(hint.content)
        await pilot.press("enter")
        await pilot.pause()
        assert modal.focused is confirm
        assert str(error.content) == ""
        assert results == []

        # Mismatch error clears immediately when editing confirm input.
        confirm.value = "other"
        await pilot.press("enter")
        await pilot.pause()
        assert str(error.content) == "Passphrases do not match."
        confirm.value = "short"
        await pilot.pause()
        assert str(error.content) == ""

        # Show passphrase toggle unmasks both inputs.
        assert first.password is True and confirm.password is True
        show.value = True
        await pilot.pause()
        assert first.password is False and confirm.password is False
        show.value = False
        await pilot.pause()
        assert first.password is True and confirm.password is True

        # Enter in confirm input submits cleanly.
        first.value = "strong-passphrase-123"
        confirm.value = "strong-passphrase-123"
        confirm.focus()
        await pilot.press("enter")
        await pilot.pause()
        assert results == ["strong-passphrase-123"]


# --- WF16-05: Settings Skills points to Library ▸ Skills with handoff button ---


async def test_wf16_05_settings_skills_handoff_and_copy():
    host = DestinationHarness(_build_test_app(), "settings")
    async with host.run_test(size=(120, 40)) as pilot:
        screen = _active_destination_screen(host)
        assert isinstance(screen, SettingsScreen)
        contract = screen._domain_category_contract(SettingsCategoryId.SKILLS)
        assert contract.owner_destination == "Library ▸ Skills"
        assert "persisted source contract" not in contract.follow_up

        screen.apply_navigation_context({"category": "skills"})
        await _wait_for_selector(screen, pilot, "#settings-open-library-skills")
        btn = screen.query_one("#settings-open-library-skills", Button)
        assert "Library ▸ Skills" in str(btn.label)

        posted = []
        original_post = screen.post_message

        def capture(msg):
            posted.append(msg)
            return original_post(msg)

        screen.post_message = capture
        btn.press()
        await pilot.pause()
        nav = [m for m in posted if type(m).__name__ == "NavigateToScreen"]
        assert nav and nav[-1].screen_name == "library"
        assert nav[-1].screen_context == {"mode": "skills"}


# --- WF16-07: #library-skill-editor-hints stays truthful with focus & dirty state ---


async def test_wf16_07_skill_editor_hints_follow_focus_and_ctrl_s_availability(
    tmp_path,
):
    app = _build_test_app()
    local = _wire_skills(app, tmp_path)
    await local.create_skill(
        name="release-notes",
        content="---\nname: release-notes\ndescription: Release notes\n---\nBe exact.",
    )
    host = LibraryProductionCSSHarness(app)
    async with host.run_test(size=(120, 40)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skills_reader(screen, pilot)
        row = await _wait_for_library_selector(
            screen, pilot, "#library-skill-row-release-notes"
        )
        row.press()
        edit_btn = await _wait_for_library_selector(
            screen, pilot, "#library-skill-mode-edit"
        )
        edit_btn.press()
        hint = await _wait_for_library_selector(
            screen, pilot, "#library-skill-editor-hints"
        )
        await pilot.pause()

        # Clean skill: Ctrl+S would not save, so hints must not advertise ctrl+s Save.
        assert str(hint.content) == SKILL_EDITOR_ESCAPE_ONLY_HINTS

        # Dirty skill with focus inside editor: advertises ctrl+s Save.
        desc = screen.query_one("#library-skill-description", Input)
        desc.focus()
        desc.value = "Release notes updated"
        await _wait_for_condition(
            pilot,
            lambda: str(
                screen.query_one("#library-skill-editor-hints", Static).content
            )
            == SKILL_EDITOR_SHORTCUT_HINTS,
            message="dirty focused skill editor should advertise ctrl+s Save",
        )

        # Move focus outside editor (to skills list filter): drops ctrl+s Save.
        screen.query_one("#library-skills-filter", Input).focus()
        await _wait_for_condition(
            pilot,
            lambda: str(
                screen.query_one("#library-skill-editor-hints", Static).content
            )
            == SKILL_EDITOR_ESCAPE_ONLY_HINTS,
            message="unfocused skill editor must not advertise ctrl+s Save",
        )


async def test_wf16_03_is_keyring_unavailable_error_does_not_overmatch_generic_keyring():
    """Only explicit secure-plugin-marker-unavailable errors map to keyring unavailable."""
    from tldw_chatbook.UI.Screens.plugins_screen import PluginsScreen

    assert PluginsScreen._is_keyring_unavailable_error(
        RuntimeError("Secure plugin marker unavailable: backend locked")
    )
    assert not PluginsScreen._is_keyring_unavailable_error(
        RuntimeError("Plugin marker mismatch in keyring store")
    )


async def test_wf16_02_hooks_whitespace_and_non_string_name_fallback(hook_file):
    """Whitespace-only or non-string hook names fall back to event · command label."""
    hook_file.write_text(
        "[hooks]\n"
        "enabled = true\n"
        "[[hooks.hook]]\n"
        'name = "   "\n'
        'event = "PreToolUse"\n'
        'command = ["/usr/bin/check-hook"]\n'
        "[[hooks.hook]]\n"
        "name = 123\n"
        'event = "PostToolUse"\n'
        'command = ["/usr/bin/audit-hook"]\n',
        encoding="utf-8",
    )
    host = DestinationHarness(_build_test_app(), "settings")
    async with host.run_test(size=(120, 40)) as pilot:
        screen = _active_destination_screen(host)
        screen.apply_navigation_context({"category": "hooks"})
        await _wait_for_selector(screen, pilot, "#settings-hooks-list")
        listing = screen.query_one("#settings-hooks-list", OptionList)
        first = str(listing.get_option_at_index(0).prompt)
        second = str(listing.get_option_at_index(1).prompt)
        assert "PreToolUse · check-hook" in first
        assert "PostToolUse · audit-hook" in second
        assert "123" not in second

