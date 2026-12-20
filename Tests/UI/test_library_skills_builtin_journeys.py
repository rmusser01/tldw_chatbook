"""Built-in skills on the real Library screen (TASK-34000.36 L-11, L-28).

Everything here mounts the real ``LibraryScreen`` over a real
``LocalSkillsService`` (its store under ``tmp_path``) behind a real
``SkillsScopeService``. The trust arms add a real ``SkillTrustService``.
Painted claims read ``_compositor.render_strips()`` under
``LibraryProductionCSSHarness``, the stylesheet sequence ``TldwCli`` loads.

The built-in is the one the app ships, ``character-creator``. Whether it is
disabled is read from the app's in-memory ``[skills] disabled_builtins``, as
the app's own loader does, so a toggle on screen reaches the list the
service builds.
"""

from __future__ import annotations

import itertools
import threading

import pytest
from textual.widgets import Button, Static, TextArea

import tldw_chatbook.app  # noqa: F401  -- collection-time import, as test_library_skills_builtin_rows.py
from tldw_chatbook.Skills_Interop.local_skills_service import LocalSkillsService
from tldw_chatbook.Skills_Interop.skills_scope_service import SkillsScopeService
from tldw_chatbook.UI.Library_Modules import library_skills_builtin_controller as lsbc
from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_destination_shells import (
    StaticLibraryConversationScopeService,
    StaticLibraryMediaScopeService,
    StaticLibraryNotesListScopeService,
)
from Tests.UI.test_library_shell import (
    LibraryProductionCSSHarness,
    _active_library_screen,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)

# _build_test_app reads config (TASK-41772); asyncio_mode is "auto".
pytestmark = pytest.mark.bootstrap_profile

NAME = "character-creator"
TOGGLE = "#library-skill-builtin-enabled"
ON = "Enabled: ✓ on ⇄ off"
OFF = "Enabled: on ⇄ ✓ off"


def _skills_app(tmp_path, *, disabled: bool = False, trust=None):
    """Build the app and its Library host over a real local skills store.

    Args:
        tmp_path: The test's temporary directory; the store lives under it.
        disabled: Start with the built-in in ``[skills] disabled_builtins``.
        trust: A ready ``SkillTrustService``, or ``None`` for the compat mode
            (no trust service, the escape hatch on).

    Returns:
        ``(host, app, local)``: the ``LibraryProductionCSSHarness``, the app
        whose ``app_config`` the toggle writes, and the ``LocalSkillsService``.
    """
    app = _build_test_app()
    app.app_config.setdefault("skills", {})["disabled_builtins"] = (
        [NAME] if disabled else []
    )
    app.library_new_profile_admission = False
    local = LocalSkillsService(
        store_dir=tmp_path / "store",
        trust_service=trust,
        allow_untrusted_without_trust_service=trust is None,
        policy_enforcer=None,
        builtin_disabled_loader=lambda: frozenset(
            app.app_config.get("skills", {}).get("disabled_builtins", [])
        ),
    )
    app.notes_scope_service = StaticLibraryNotesListScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.skills_scope_service = SkillsScopeService(
        local_service=local, server_service=None, policy_enforcer=None
    )
    return LibraryProductionCSSHarness(app), app, local


def _ready_trust(tmp_path):
    """A real ``SkillTrustService``, unlocked, over the store ``_skills_app`` uses.

    The generation marker lives inside the trust store directory, the only
    layout ``FileSkillTrustGenerationMarkerStore`` supports (pre-flight P8).
    Call ``bootstrap_trust()`` once the ``LocalSkillsService`` exists.
    """
    from tldw_chatbook.Skills_Interop.skill_trust_service import SkillTrustService
    from tldw_chatbook.Skills_Interop.skill_trust_store import (
        FileSkillTrustGenerationMarkerStore,
        SkillTrustStore,
    )

    trust_dir = tmp_path / "trust"
    trust = SkillTrustService(
        skills_dir=tmp_path / "store" / "skills",
        trust_store=SkillTrustStore(
            store_dir=trust_dir,
            marker_store=FileSkillTrustGenerationMarkerStore(
                trust_dir / "marker.json", store_dir=trust_dir
            ),
        ),
    )
    trust.unlock_with_passphrase("passphrase", salt=b"7" * 32)
    return trust


async def _open_skills(screen, pilot) -> None:
    """Setup: open Library ▸ Skills from the rail and wait for the built-in row."""
    screen.query_one("#library-row-browse-skills", Button).press()
    await _wait_for_selector(screen, pilot, f"#library-skill-row-{NAME}")


async def _press_by_key(screen, pilot, selector: str) -> Button:
    """Focus ``selector``'s Button, wait until it holds focus, press Enter.

    A Button ignores Enter for 0.2 s after its last press (Textual's
    ``Button.action_press`` skips while the ``-active`` press animation
    runs), so a second press of the same button waits that out, as a person
    would. Without it, Reset → Cancel → Reset ran inside the window about
    half the time and the second Reset press was dropped.
    """
    button = await _wait_for_selector(screen, pilot, selector)
    button.focus()
    await _wait_for_condition(
        pilot,
        lambda: screen.focused is button and not button.has_class("-active"),
        message=lambda: f"{selector} never took focus; focused={screen.focused!r}",
    )
    await pilot.press("enter")
    return button


def _row_labels(screen) -> list[str]:
    return [str(button.label) for button in screen.query("#library-skills-list Button")]


def _painted(host, region) -> str:
    """The text painted inside ``region``, one line per screen row."""
    strips = list(host.screen._compositor.render_strips())
    return "\n".join(
        strips[y].crop(region.x, region.right).text.rstrip()
        for y in range(region.y, min(region.bottom, len(strips)))
    )


def _record_focus(monkeypatch, screen) -> list:
    """Record every ``set_focus`` write on ``screen``, then call through."""
    writes: list = []
    set_focus = screen.set_focus

    def recording(widget, *args, **kwargs):
        writes.append(widget)
        return set_focus(widget, *args, **kwargs)

    monkeypatch.setattr(screen, "set_focus", recording)
    return writes


def _toggle_label(screen) -> str:
    return str(screen.query_one(TOGGLE, Button).label)


def _toggle_settled(screen) -> bool:
    """No Enabled write is still running."""
    return not any(
        worker.group == "library_skill_builtin_enabled" and not worker.is_finished
        for worker in screen.workers
    )


def _focus_writes_left_the_toggle(writes: list) -> list:
    """Every recorded write that named a widget other than the toggle.

    ``None`` is the canvas's own blur before it recomposes; it then focuses
    the toggle's newly composed same-ID twin.
    """
    return [w for w in writes if w is not None and w.id != TOGGLE.lstrip("#")]


@pytest.mark.parametrize("size", [(120, 36), (80, 24)])
async def test_disabled_builtin_reads_off_in_words_and_turns_on_by_key(
    tmp_path, monkeypatch, size
):
    """AC#1, AC#2 on the real screen: the disabled row has no ✓ and says
    Disabled; the toggle says off; Enter turns it on, the label, the row and
    the saved config follow, and focus never leaves the toggle.

    RED on 5f89b829c1: the painted row is '✓ character-creator · Built-in ·
    Disabled' (or cut before "Disabled"), and there is no Button toggle.
    """
    saved: list = []
    monkeypatch.setattr(lsbc, "save_setting_to_cli_config", lambda *a: saved.append(a) or True)
    host, app, _local = _skills_app(tmp_path, disabled=True)
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skills(screen, pilot)
        row = screen.query_one(f"#library-skill-row-{NAME}", Button)
        painted_row = _painted(host, row.region)
        assert "Disabled" in painted_row and "✓" not in painted_row, painted_row
        await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
        toggle = await _wait_for_selector(screen, pilot, TOGGLE)
        assert str(toggle.label) == OFF
        assert OFF in _painted(host, toggle.region)
        toggle.focus()
        await _wait_for_condition(
            pilot, lambda: screen.focused is toggle, message="toggle never focused"
        )
        writes = _record_focus(monkeypatch, screen)
        await pilot.press("enter")
        await _wait_for_condition(
            pilot,
            lambda: _toggle_label(screen) == ON
            and NAME not in app.app_config["skills"]["disabled_builtins"]
            and bool(saved)
            and f"› ✓ {NAME} · Built-in" in _row_labels(screen)
            and getattr(screen.focused, "id", None) == TOGGLE.lstrip("#"),
            message=lambda: (
                f"label/config/row/focus never followed: rows={_row_labels(screen)!r} "
                f"saved={saved!r} focused={screen.focused!r}"
            ),
        )
        # Painted on toggle, not only the label attribute.
        assert ON in _painted(host, screen.query_one(TOGGLE, Button).region)
        # Every write, not just the end state: a detour would be hidden by it.
        assert _focus_writes_left_the_toggle(writes) == [], writes
        assert screen.focused.id == TOGGLE.lstrip("#")
        assert saved[-1] == ("skills", "disabled_builtins", [])


@pytest.mark.parametrize("size", [(120, 36), (80, 24), (64, 24)])
async def test_a_disabled_builtin_row_paints_no_check_at_any_width(tmp_path, size):
    """AC#2, painted: the disabled built-in's row carries no ✓, unselected and
    selected (its preview open), down to 64 columns, and "Disabled" is painted
    whole.

    Below 120 columns the open preview takes the whole reader and the list
    folds to its grip, so the selected row is painted after the user opens
    the list again from that grip (the row keeps its "›").

    RED on 5f89b829c1: the row paints '✓ character-creator · Built-in ·
    Disabled' ('› ✓ …' once selected).
    """
    host, _app, _local = _skills_app(tmp_path, disabled=True)
    row_selector = f"#library-skill-row-{NAME}"
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skills(screen, pilot)
        row = screen.query_one(row_selector, Button)
        painted = _painted(host, row.region)
        assert "✓" not in painted and "Disabled" in painted, (size, painted)
        await _press_by_key(screen, pilot, row_selector)
        await _wait_for_selector(screen, pilot, TOGGLE)
        await _wait_for_condition(
            pilot,
            lambda: any(label.startswith("› ") for label in _row_labels(screen)),
            message=lambda: f"the row never read selected: {_row_labels(screen)!r}",
        )
        if screen.query_one(row_selector, Button).region.width == 0:
            await _press_by_key(screen, pilot, "#library-skills-items-grip")
        await _wait_for_condition(
            pilot,
            lambda: screen.query_one(row_selector, Button).region.width > 0,
            message="the selected row was never on screen",
        )
        row = screen.query_one(row_selector, Button)
        painted = _painted(host, row.region)
        assert str(row.label).startswith("› ")
        assert "✓" not in painted and "Disabled" in painted, (size, painted)


async def test_a_failed_save_leaves_the_toggle_honest(tmp_path, monkeypatch):
    """A save of ``[skills] disabled_builtins`` that fails leaves the label
    telling the truth. The change still applies for this session (the
    contract the Switch had, TASK-32954), so the label, the session config
    the skills service reads and the row agree on "off", and the notice says
    it was not saved. Focus stays on the toggle.

    RED on 5f89b829c1: there is no Button toggle (the control is a Switch).
    """
    monkeypatch.setattr(lsbc, "save_setting_to_cli_config", lambda *a: False)
    host, app, local = _skills_app(tmp_path)
    notices: list = []
    async with host.run_test(size=(120, 36)) as pilot:
        monkeypatch.setattr(
            host, "notify", lambda message, **k: notices.append((str(message), k))
        )
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skills(screen, pilot)
        await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
        toggle = await _wait_for_selector(screen, pilot, TOGGLE)
        assert str(toggle.label) == ON
        await _press_by_key(screen, pilot, TOGGLE)
        await _wait_for_condition(
            pilot,
            lambda: _toggle_settled(screen) and bool(notices),
            message=lambda: f"the failed save never settled: notices={notices!r}",
        )
        assert notices == [
            ("Changed for this session, but could not be saved.", {"severity": "warning"})
        ]
        await _wait_for_condition(
            pilot,
            lambda: _toggle_label(screen) == OFF
            and f"›   {NAME} · Disabled · Built-in" in _row_labels(screen)
            and getattr(screen.focused, "id", None) == TOGGLE.lstrip("#"),
            message=lambda: (
                f"label/row/focus disagree after a failed save: label={_toggle_label(screen)!r} "
                f"rows={_row_labels(screen)!r} focused={screen.focused!r}"
            ),
        )
        assert app.app_config["skills"]["disabled_builtins"] == [NAME]
        assert NAME in local._builtin_disabled_loader()
        assert OFF in _painted(host, screen.query_one(TOGGLE, Button).region)


async def test_two_quick_enter_presses_end_where_they_started(tmp_path, monkeypatch):
    """Review Focus 4 on the real screen: Enter twice on Enabled, the second
    while the first save is still held. The label, the session config and the
    last saved value all end where they started, and focus stays on the
    toggle.

    RED on 5f89b829c1: there is no Button toggle (the control is a Switch).
    """
    saved: list = []
    held = threading.Event()
    calls = itertools.count()

    def save(_section, _key, value):
        if next(calls) == 0:
            held.wait(10)  # the first save lands only after the second press
        saved.append(list(value))
        return True

    monkeypatch.setattr(lsbc, "save_setting_to_cli_config", save)
    host, app, _local = _skills_app(tmp_path)
    async with host.run_test(size=(120, 36)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skills(screen, pilot)
        await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
        toggle = await _wait_for_selector(screen, pilot, TOGGLE)
        toggle.focus()
        await _wait_for_condition(
            pilot, lambda: screen.focused is toggle, message="toggle never focused"
        )
        writes = _record_focus(monkeypatch, screen)
        await pilot.press("enter", "enter")
        await _wait_for_condition(
            pilot,
            lambda: _toggle_label(screen) == ON,
            message=lambda: f"the second press never landed: label={_toggle_label(screen)!r}",
        )
        held.set()  # only now may the first save land: both presses came first
        await _wait_for_condition(
            pilot,
            lambda: _toggle_settled(screen)
            and len(saved) >= 2
            and getattr(screen.focused, "id", None) == TOGGLE.lstrip("#"),
            message=lambda: (
                "precondition or settle failed: each press's save should run, the "
                f"first one held (saved={saved!r}, focused={screen.focused!r})"
            ),
        )
        assert _toggle_label(screen) == ON
        assert app.app_config["skills"]["disabled_builtins"] == []
        assert saved[-1] == []
        assert f"› ✓ {NAME} · Built-in" in _row_labels(screen)
        assert _focus_writes_left_the_toggle(writes) == [], writes


# --- TASK-34000.36 (L-28): Reset to built-in on an overriding copy ----------

ARM = "#library-skill-reset-builtin"
CANCEL = "#library-skill-reset-builtin-cancel"
CONFIRM = "#library-skill-reset-builtin-confirm"


async def _copy_still_overrides(local) -> bool:
    """The user copy is still on disk and still replaces the built-in.

    ``LocalSkillsService.get_skill`` puts ``source`` only on a built-in's
    record; a user copy carries ``overrides_builtin`` instead.
    """
    copy = await local.get_skill(NAME)
    return copy.get("source") != "builtin" and copy.get("overrides_builtin") is True


async def _arm_then_tab_to_reset(screen, pilot) -> tuple[Button, Button]:
    """Arm Reset by key, then Tab from Cancel (the default) to Reset."""
    await _press_by_key(screen, pilot, ARM)
    cancel = screen.query_one(CANCEL, Button)
    confirm = screen.query_one(CONFIRM, Button)
    await _wait_for_condition(pilot, lambda: screen.focused is cancel, message="arming never focused Cancel")
    await pilot.press("tab")
    await _wait_for_condition(pilot, lambda: screen.focused is confirm, message="Tab never reached Reset")
    return cancel, confirm


async def test_reset_to_builtin_is_one_confirm_away_on_an_overriding_copy(tmp_path, monkeypatch):
    """AC#4 (ruling Q2 (a)): the copy's row says it replaces the built-in; its
    pane offers Reset; the inline confirm is Cancel-left, Reset-right; focus
    follows each step; Reset deletes the copy and brings the built-in back,
    open, with the only "›" on its row.

    RED on 5f89b829c1: the row says "overrides built-in" and the pane has no
    Reset.
    """
    host, app, local = _skills_app(tmp_path)
    await local.seed_builtin_skills(names=[NAME])
    async with host.run_test(size=(120, 36)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skills(screen, pilot)
        assert f"✓ {NAME} · replaces built-in · trusted" in _row_labels(screen)
        await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
        arm = await _wait_for_selector(screen, pilot, "#library-skill-reset-builtin")
        writes = _record_focus(monkeypatch, screen)
        arm.focus()
        await _wait_for_condition(pilot, lambda: screen.focused is arm, message="arm never focused")
        # Fix round 1 (M4): every focus write at each step, not only where
        # focus ends -- a hide that ran before the focus would add a write.
        writes.clear()
        await pilot.press("enter")
        cancel = screen.query_one("#library-skill-reset-builtin-cancel", Button)
        confirm = screen.query_one("#library-skill-reset-builtin-confirm", Button)
        await _wait_for_condition(pilot, lambda: screen.focused is cancel, message="arming never focused Cancel")
        assert cancel.region.x < confirm.region.x and not arm.display
        await pilot.pause()  # let a late Hide (if any) post its blur before reading
        assert [getattr(w, "id", None) for w in writes] == [CANCEL.lstrip("#")], writes
        writes.clear()
        await pilot.press("enter")
        await _wait_for_condition(
            pilot, lambda: arm.display and screen.focused is arm,
            message="Cancel never returned focus to Reset to built-in…",
        )
        await pilot.pause()
        assert [getattr(w, "id", None) for w in writes] == [ARM.lstrip("#")], writes
        # The brief read ``["source"] == "local"``; a user copy has no
        # ``source`` key (see ``_copy_still_overrides``).
        assert await _copy_still_overrides(local)
        await _press_by_key(screen, pilot, "#library-skill-reset-builtin")
        await _wait_for_condition(
            pilot,
            lambda: screen.focused is cancel,
            message=lambda: (
                f"re-arm never focused Cancel: focused={screen.focused!r} "
                f"cancel attached={cancel.is_attached} display={cancel.display} "
                f"armed={screen._skills_state.builtin_reset_confirming} "
                f"arm attached={arm.is_attached} live arms={list(screen.query(ARM))!r} "
                f"writes={writes!r}"
            ),
        )
        await pilot.press("tab")
        await _wait_for_condition(pilot, lambda: screen.focused is confirm, message="Tab never reached Reset")
        writes.clear()
        await pilot.press("enter")
        await _wait_for_condition(
            pilot,
            lambda: screen._skills_state.view == "preview"
            and bool(screen.query("#library-skill-builtin-customize"))
            and getattr(screen.focused, "id", None) == "library-skill-builtin-customize",
            message=lambda: f"never back on the built-in: view={screen._skills_state.view!r} focused={screen.focused!r}",
        )
        assert (await local.get_skill(NAME, include_disabled_builtins=True))["source"] == "builtin"
        await _wait_for_condition(
            pilot,
            lambda: [label for label in _row_labels(screen) if label.startswith("› ")]
            == [f"› ✓ {NAME} · Built-in"],
            message=lambda: f"rows={_row_labels(screen)!r}",
        )
        assert [w.id for w in writes if w is not None] == ["library-skill-builtin-customize"]
        # The built-in's own preview never offers Reset.
        assert not screen.query(ARM)


async def test_reset_cancel_keeps_unsaved_edits_in_the_copy(tmp_path):
    """Review Focus 3: the confirm says unsaved changes go too, and Cancel
    keeps what was typed. RED on 5f89b829c1: no Reset."""
    host, app, local = _skills_app(tmp_path)
    await local.seed_builtin_skills(names=[NAME])
    async with host.run_test(size=(120, 36)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skills(screen, pilot)
        await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
        await _press_by_key(screen, pilot, "#library-skill-mode-edit")
        body = await _wait_for_selector(screen, pilot, "#library-skill-body")
        original = body.text
        body.focus()
        await _wait_for_condition(pilot, lambda: screen.focused is body, message="body never focused")
        await pilot.press("end")
        await pilot.press("x")
        await _wait_for_condition(pilot, lambda: screen._skills_state.dirty, message="typing never marked the copy dirty")
        # The brief asserted the text ends with "x", but End moves to the end
        # of the LINE in a TextArea: the "x" lands on the first line. What
        # Cancel must keep is exactly what was typed.
        typed = body.text
        assert typed != original and typed.splitlines()[0].endswith("x")
        await _press_by_key(screen, pilot, "#library-skill-reset-builtin")
        copy = screen.query_one("#library-skill-reset-builtin-confirm-copy", Static)
        assert "any unsaved changes" in str(copy.renderable)
        await _wait_for_condition(
            pilot, lambda: getattr(screen.focused, "id", None) == "library-skill-reset-builtin-cancel",
            message="arming never focused Cancel",
        )
        await pilot.press("enter")
        await _wait_for_condition(
            pilot, lambda: screen.query_one("#library-skill-reset-builtin").display,
            message="Cancel never withdrew the confirm",
        )
        assert screen._skills_state.dirty
        assert screen.query_one("#library-skill-body", TextArea).text == typed


async def test_reset_escape_withdraws_the_confirm_and_keeps_the_copy(tmp_path):
    """Escape on the armed confirm withdraws it in place: the copy stays open
    and focus returns to Reset to built-in…. Only a second Escape is the
    editor's own Back to the list, as before. RED on 5f89b829c1: no Reset."""
    host, _app, local = _skills_app(tmp_path)
    await local.seed_builtin_skills(names=[NAME])
    async with host.run_test(size=(120, 36)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skills(screen, pilot)
        await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
        await _press_by_key(screen, pilot, ARM)
        await _wait_for_condition(
            pilot,
            lambda: getattr(screen.focused, "id", None) == CANCEL.lstrip("#"),
            message="arming never focused Cancel",
        )
        await pilot.press("escape")
        await _wait_for_condition(
            pilot,
            lambda: screen.query_one(ARM).display
            and not screen.query_one("#library-skill-reset-builtin-confirm-row").display
            and getattr(screen.focused, "id", None) == ARM.lstrip("#"),
            message=lambda: f"Escape never withdrew the confirm: focused={screen.focused!r}",
        )
        assert screen._skills_state.view == "editor"
        assert screen._skills_state.builtin_reset_confirming is False
        assert await _copy_still_overrides(local)
        await pilot.press("escape")
        await _wait_for_condition(
            pilot,
            lambda: screen._skills_state.view == "list",
            message="the second Escape never left the editor",
        )
        assert await _copy_still_overrides(local)


async def test_a_failed_reset_keeps_the_copy_and_says_so(tmp_path, monkeypatch):
    """A delete that fails leaves the copy on disk and open, withdraws the
    confirm with focus back on Reset to built-in…, and says so. RED on
    5f89b829c1: no Reset."""
    host, _app, local = _skills_app(tmp_path)
    await local.seed_builtin_skills(names=[NAME])

    async def refuse(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(local, "delete_skill", refuse)
    notices: list = []
    async with host.run_test(size=(120, 36)) as pilot:
        monkeypatch.setattr(
            host, "notify", lambda message, **k: notices.append((str(message), k))
        )
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skills(screen, pilot)
        await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
        await _arm_then_tab_to_reset(screen, pilot)
        await pilot.press("enter")
        await _wait_for_condition(
            pilot,
            lambda: bool(notices)
            and not screen._skills_state.mutation_in_flight
            and getattr(screen.focused, "id", None) == ARM.lstrip("#"),
            message=lambda: f"the failure never settled: notices={notices!r} focused={screen.focused!r}",
        )
        assert notices == [("Couldn’t reset this skill to the built-in.", {"severity": "error"})]
        assert screen._skills_state.view == "editor"
        assert screen._skills_state.builtin_reset_confirming is False
        assert not screen.query_one("#library-skill-reset-builtin-confirm-row").display
        assert await _copy_still_overrides(local)
        assert f"› ✓ {NAME} · replaces built-in · trusted" in _row_labels(screen)


async def test_reset_drops_the_copys_script_grant_and_keeps_its_trust_record(tmp_path):
    """With skill trust on: Reset deletes the trusted copy and its script
    grant goes with it. The trust approval of the copy's files is left on
    record (the trust store is keyed by name and pins file contents), so
    customizing the same unchanged files again is trusted without a review.

    RED on 5f89b829c1: the row says "overrides built-in" and there is no Reset.
    """
    trust = _ready_trust(tmp_path)
    host, _app, local = _skills_app(tmp_path, trust=trust)
    await local.seed_builtin_skills(names=[NAME])
    trust.bootstrap_trust()
    trust.grant_script_execution(NAME)
    assert trust.script_execution_granted(NAME)
    async with host.run_test(size=(120, 36)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skills(screen, pilot)
        assert f"✓ {NAME} · replaces built-in · trusted" in _row_labels(screen)
        await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
        await _arm_then_tab_to_reset(screen, pilot)
        await pilot.press("enter")
        await _wait_for_condition(
            pilot,
            lambda: screen._skills_state.view == "preview"
            and [label for label in _row_labels(screen) if label.startswith("› ")]
            == [f"› ✓ {NAME} · Built-in"],
            message=lambda: f"never back on the built-in: rows={_row_labels(screen)!r}",
        )
    assert trust.script_execution_granted(NAME) is False
    assert trust.status_for_skill(NAME).trust_status == "quarantined_deleted"
    await local.seed_builtin_skills(names=[NAME])
    again = await local.get_skill(NAME)
    assert (again["trust_status"], again["trust_blocked"]) == ("trusted", False)


async def test_reset_to_builtin_is_painted_whole_at_80_columns(tmp_path):
    """At 80x24 the open copy paints "Replaces the built-in." and the whole
    "Reset to built-in…" label; armed, it paints the whole confirm sentence
    with Cancel left of Reset. RED on 5f89b829c1: no Reset."""
    host, _app, local = _skills_app(tmp_path)
    await local.seed_builtin_skills(names=[NAME])
    async with host.run_test(size=(80, 24)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skills(screen, pilot)
        await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
        arm = await _wait_for_selector(screen, pilot, ARM)
        note = screen.query_one("#library-skill-replaces-builtin", Static)
        await _wait_for_condition(
            pilot,
            lambda: arm.region.width > 0 and note.region.width > 0,
            message=lambda: f"never on screen: arm={arm.region} note={note.region}",
        )
        assert _painted(host, note.region).strip() == "Replaces the built-in."
        assert _painted(host, arm.region).strip() == "Reset to built-in…"
        await _press_by_key(screen, pilot, ARM)
        cancel = screen.query_one(CANCEL, Button)
        confirm = screen.query_one(CONFIRM, Button)
        copy = screen.query_one("#library-skill-reset-builtin-confirm-copy", Static)
        await _wait_for_condition(
            pilot,
            lambda: screen.focused is cancel and copy.region.width > 0,
            message="arming never focused Cancel",
        )
        from tldw_chatbook.Widgets.Library.library_skills_canvas import (
            skill_builtin_reset_confirm_copy,
        )

        assert " ".join(_painted(host, copy.region).split()) == (
            skill_builtin_reset_confirm_copy(NAME)
        )
        # The focused Cancel paints its focus bars ("┃    Cancel    ┃").
        assert _painted(host, cancel.region).strip(" ┃") == "Cancel"
        assert _painted(host, confirm.region).strip(" ┃") == "Reset"
        assert cancel.region.x < confirm.region.x


# --- TASK-34000.36 L-28 fix round 1 ------------------------------------------

STATUS = "#library-skill-save-status"


async def _type_into_the_copy(screen, pilot) -> str:
    """Setup: open Edit on the copy, type one character, wait until dirty."""
    await _press_by_key(screen, pilot, "#library-skill-mode-edit")
    body = await _wait_for_selector(screen, pilot, "#library-skill-body")
    body.focus()
    await _wait_for_condition(pilot, lambda: screen.focused is body, message="body never focused")
    await pilot.press("end")
    await pilot.press("x")
    await _wait_for_condition(
        pilot, lambda: screen._skills_state.dirty, message="typing never marked the copy dirty"
    )
    return body.text


async def test_reset_survives_a_save_of_the_copy(tmp_path):
    """Fix round 1 (I1): saving the copy keeps "Replaces the built-in." and
    Reset in its pane, after the post-save refresh lands too, and Reset then
    deletes the saved copy. RED on 3ddc54cf6f: the save response carries no
    ``overrides_builtin``, so the refreshed pane drops Reset."""
    host, _app, local = _skills_app(tmp_path)
    await local.seed_builtin_skills(names=[NAME])
    async with host.run_test(size=(120, 36)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skills(screen, pilot)
        await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
        await _type_into_the_copy(screen, pilot)
        await pilot.press("ctrl+s")
        pane = screen.query_one("#library-skill-work-pane")
        await _wait_for_condition(
            pilot,
            lambda: not screen._skills_state.dirty
            and not screen._skills_state.mutation_in_flight
            and getattr(pane.editor_state, "version", None) == 2,
            message=lambda: (
                f"the save never reached the pane: dirty={screen._skills_state.dirty} "
                f"pane version={getattr(pane.editor_state, 'version', None)}"
            ),
        )
        assert (await local.get_skill(NAME))["version"] == 2
        await _wait_for_condition(
            pilot,
            lambda: bool(screen.query(ARM)) and screen.query_one(ARM).display,
            message="Reset to built-in… is gone after the save",
        )
        assert str(screen.query_one("#library-skill-replaces-builtin", Static).renderable) == (
            "Replaces the built-in."
        )
        await _arm_then_tab_to_reset(screen, pilot)
        await pilot.press("enter")
        await _wait_for_condition(
            pilot,
            lambda: screen._skills_state.view == "preview"
            and [label for label in _row_labels(screen) if label.startswith("› ")]
            == [f"› ✓ {NAME} · Built-in"],
            message=lambda: f"never back on the built-in: rows={_row_labels(screen)!r}",
        )
        assert (await local.get_skill(NAME, include_disabled_builtins=True))["source"] == "builtin"


async def test_save_is_refused_while_reset_is_armed_and_escape_still_cancels(tmp_path):
    """Fix round 1 (I1): with Reset armed, Save is held the way Delete's
    confirm holds it -- the Save button is hidden and Ctrl+S says why -- and
    Escape still withdraws the confirm, keeping the edit. Once withdrawn,
    Ctrl+S saves. RED on 3ddc54cf6f: Ctrl+S saved the copy under the armed
    confirm."""
    refused = "Save unavailable — finish or cancel the reset first."
    host, _app, local = _skills_app(tmp_path)
    await local.seed_builtin_skills(names=[NAME])
    async with host.run_test(size=(120, 36)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skills(screen, pilot)
        await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
        typed = await _type_into_the_copy(screen, pilot)
        assert screen.query_one("#library-skill-save", Button).display
        await _press_by_key(screen, pilot, ARM)
        await _wait_for_condition(
            pilot,
            lambda: getattr(screen.focused, "id", None) == CANCEL.lstrip("#"),
            message="arming never focused Cancel",
        )
        assert not screen.query_one("#library-skill-save", Button).display
        await pilot.press("ctrl+s")
        await _wait_for_condition(
            pilot,
            lambda: str(screen.query_one(STATUS, Static).renderable) == refused,
            message=lambda: (
                f"Ctrl+S was not refused: status={screen.query_one(STATUS, Static).renderable!r} "
                f"in_flight={screen._skills_state.mutation_in_flight}"
            ),
        )
        assert not screen._skills_state.mutation_in_flight and screen._skills_state.dirty
        assert (await local.get_skill(NAME))["version"] == 1
        await pilot.press("escape")
        await _wait_for_condition(
            pilot,
            lambda: screen.query_one(ARM).display
            and getattr(screen.focused, "id", None) == ARM.lstrip("#")
            and screen.query_one("#library-skill-save", Button).display,
            message="Escape never withdrew the confirm",
        )
        assert screen.query_one("#library-skill-body", TextArea).text == typed
        await pilot.press("ctrl+s")
        await _wait_for_condition(
            pilot,
            lambda: not screen._skills_state.dirty and not screen._skills_state.mutation_in_flight,
            message="Ctrl+S never saved once Reset was withdrawn",
        )
        assert (await local.get_skill(NAME))["version"] == 2


async def test_reset_confirm_names_a_file_you_added_and_deletes_it(tmp_path):
    """Fix round 1 (I2): a copy with ``notes.md`` added says Reset deletes
    that file and cannot be undone; Reset then deletes it with the copy.
    RED on 3ddc54cf6f: the confirm named no files and said nothing about
    undo."""
    host, _app, local = _skills_app(tmp_path)
    await local.seed_builtin_skills(names=[NAME])
    await local.update_skill(NAME, supporting_files={"notes.md": "my notes\n"})
    notes = tmp_path / "store" / "skills" / NAME / "notes.md"
    assert notes.exists()
    async with host.run_test(size=(120, 36)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skills(screen, pilot)
        await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
        await _press_by_key(screen, pilot, ARM)
        copy = screen.query_one("#library-skill-reset-builtin-confirm-copy", Static)
        await _wait_for_condition(
            pilot,
            lambda: getattr(screen.focused, "id", None) == CANCEL.lstrip("#")
            and copy.region.width > 0,
            message="arming never focused Cancel",
        )
        expected = (
            f'Reset "{NAME}" to the built-in? This deletes your copy, its saved edits, '
            "any unsaved changes and 1 file you added (notes.md), and cannot be undone."
        )
        assert str(copy.renderable) == expected
        assert " ".join(_painted(host, copy.region).split()) == expected
        await pilot.press("tab")
        await _wait_for_condition(
            pilot,
            lambda: getattr(screen.focused, "id", None) == CONFIRM.lstrip("#"),
            message="Tab never reached Reset",
        )
        await pilot.press("enter")
        await _wait_for_condition(
            pilot,
            lambda: screen._skills_state.view == "preview" and not notes.exists(),
            message="Reset never deleted the copy and its added file",
        )


async def test_reset_of_a_copy_of_a_turned_off_builtin_says_it_stays_off(tmp_path):
    """Fix round 1 (M2): a copy of a built-in that is turned off warns, in
    the confirm and in the notice, that the built-in stays off until turned
    on; the built-in then opens reading off. RED on 3ddc54cf6f: neither says
    so."""
    host, _app, local = _skills_app(tmp_path, disabled=True)
    await local.seed_builtin_skills(names=[NAME])
    notices: list = []
    async with host.run_test(size=(120, 36)) as pilot:
        host.notify = lambda message, **k: notices.append((str(message), k))
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skills(screen, pilot)
        assert f"✓ {NAME} · replaces built-in · trusted" in _row_labels(screen)
        await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
        await _press_by_key(screen, pilot, ARM)
        copy = screen.query_one("#library-skill-reset-builtin-confirm-copy", Static)
        await _wait_for_condition(
            pilot,
            lambda: getattr(screen.focused, "id", None) == CANCEL.lstrip("#"),
            message="arming never focused Cancel",
        )
        assert str(copy.renderable).endswith(
            "and cannot be undone. The built-in is turned off; turn it on to use it."
        )
        await pilot.press("tab")
        await _wait_for_condition(
            pilot,
            lambda: getattr(screen.focused, "id", None) == CONFIRM.lstrip("#"),
            message="Tab never reached Reset",
        )
        await pilot.press("enter")
        await _wait_for_condition(
            pilot,
            lambda: screen._skills_state.view == "preview"
            and bool(screen.query(TOGGLE))
            and _toggle_label(screen) == OFF,
            message="the built-in never opened reading off",
        )
        assert notices == [
            (
                f'"{NAME}" is the built-in again — your copy was deleted. '
                "The built-in is turned off; turn it on to use it.",
                {"markup": False},
            )
        ]


@pytest.mark.parametrize("elsewhere", ["changed", "gone"])
async def test_reset_when_the_copy_changed_or_went_elsewhere(tmp_path, elsewhere):
    """Fix round 1 (M1): the copy changed elsewhere after it was opened -> the
    optimistic lock refuses, the copy stays open and the notice says it
    changed elsewhere. The copy was deleted elsewhere -> an honest success:
    the built-in opens, the notice says the copy was already deleted, and no
    row still claims a copy. RED on 3ddc54cf6f: both said "Couldn't reset"
    and kept a copy open."""
    host, _app, local = _skills_app(tmp_path)
    await local.seed_builtin_skills(names=[NAME])
    notices: list = []
    async with host.run_test(size=(120, 36)) as pilot:
        host.notify = lambda message, **k: notices.append((str(message), k))
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skills(screen, pilot)
        await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
        await _wait_for_selector(screen, pilot, ARM)
        if elsewhere == "changed":
            await local.update_skill(NAME, supporting_files={"elsewhere.md": "x\n"})
        else:
            await local.delete_skill(NAME)
        await _arm_then_tab_to_reset(screen, pilot)
        await pilot.press("enter")
        if elsewhere == "changed":
            await _wait_for_condition(
                pilot,
                lambda: bool(notices)
                and not screen._skills_state.mutation_in_flight
                and getattr(screen.focused, "id", None) == ARM.lstrip("#"),
                message=lambda: f"the refusal never settled: notices={notices!r}",
            )
            assert notices == [
                ("This skill changed elsewhere — refresh and try again.", {"severity": "warning"})
            ]
            assert screen._skills_state.view == "editor"
            assert await _copy_still_overrides(local)
            return
        await _wait_for_condition(
            pilot,
            lambda: screen._skills_state.view == "preview"
            and [label for label in _row_labels(screen) if label.startswith("› ")]
            == [f"› ✓ {NAME} · Built-in"]
            and not any("replaces built-in" in label for label in _row_labels(screen)),
            message=lambda: f"never an honest built-in: rows={_row_labels(screen)!r} notices={notices!r}",
        )
        assert notices == [
            (f'"{NAME}" is the built-in again — your copy was already deleted.', {"markup": False})
        ]


# --- TASK-34000.36 L-28 part 2: Customize warns first, then opens the copy ----

CUSTOMIZE = "#library-skill-builtin-customize"
CONSEQUENCE = "#library-skill-builtin-consequence"
COPIED = "Copied to your skills — edit your copy."
#: Review r1 I1: the toast when Customize finishes after the user moved on.
MOVED_ON = "Your copy was made — pick it from the Skills list to open it."


def _customize_settled(screen) -> bool:
    """No Customize worker is still running."""
    return not any(
        worker.group == "library_skill_builtin_customize" and not worker.is_finished
        for worker in screen.workers
    )


def _marked_rows(screen) -> list[str]:
    return [label for label in _row_labels(screen) if label.startswith("› ")]


async def _assert_reset_is_painted(host, screen, pilot) -> None:
    """The open copy shows "Replaces the built-in." and "Reset to built-in…",
    painted whole, with no further press (Task 6's row, straight away)."""
    note = await _wait_for_selector(screen, pilot, "#library-skill-replaces-builtin")
    arm = screen.query_one(ARM, Button)
    await _wait_for_condition(
        pilot,
        lambda: note.region.width > 0 and arm.region.width > 0 and arm.display,
        message=lambda: f"Reset never on screen: note={note.region} arm={arm.region}",
    )
    assert _painted(host, note.region).strip() == "Replaces the built-in."
    assert _painted(host, arm.region).strip(" ┃") == "Reset to built-in…"


async def _assert_focus_landed(screen, pilot, writes: list, target: str) -> None:
    """Every focus write from the Customize press on: Customize itself (the
    press), then only recompose blurs (``None``) and ``target`` inside the
    opened copy, ending on ``target`` -- never a list row, a hidden control
    or a neighbour on the way. A late second recompose may blur and
    re-focus the target's same-ID twin (seen 1 run in 3 as
    ``[customize, None, target, target]``), so the count is not pinned."""
    await _wait_for_condition(
        pilot,
        lambda: getattr(screen.focused, "id", None) == target,
        message=lambda: f"focus never reached {target}: focused={screen.focused!r} writes={writes!r}",
    )
    await pilot.pause()  # let a late blur (if any) post its write before reading
    ids = [getattr(w, "id", None) for w in writes]
    assert ids[0] == CUSTOMIZE.lstrip("#"), ids
    assert set(ids[1:]) <= {None, target} and ids[-1] == target, ids
    pane = screen.query_one("#library-skill-work-pane")
    assert pane in screen.focused.ancestors


@pytest.mark.parametrize("size", [(120, 36), (80, 24)])
async def test_customize_warns_first_then_opens_the_copy_in_edit(tmp_path, monkeypatch, size):
    """AC#3, AC#4 (compat: no trust service, escape hatch on, so the copy is
    runnable): the warning says only that the copy replaces the built-in;
    after Customize the copy is open in Edit, its row says it replaces the
    built-in and is the only "›" row, and Reset is on screen.

    RED on 2a89c75dc5: no warning line; after Customize the work pane reads
    "Select a skill to inspect it here." with view "list".
    """
    from tldw_chatbook.Widgets.Library.library_skills_canvas import (
        SKILL_BUILTIN_CUSTOMIZE_REPLACES_COPY,
    )

    host, app, local = _skills_app(tmp_path)
    notices: list = []
    async with host.run_test(size=size) as pilot:
        monkeypatch.setattr(host, "notify", lambda message, **k: notices.append(str(message)))
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skills(screen, pilot)
        await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
        line = await _wait_for_selector(screen, pilot, CONSEQUENCE)
        await _wait_for_condition(
            pilot, lambda: line.region.width > 0, message="the warning never painted"
        )
        assert str(line.renderable) == SKILL_BUILTIN_CUSTOMIZE_REPLACES_COPY
        assert " ".join(_painted(host, line.region).split()) == SKILL_BUILTIN_CUSTOMIZE_REPLACES_COPY
        writes = _record_focus(monkeypatch, screen)
        await _press_by_key(screen, pilot, CUSTOMIZE)
        await _wait_for_condition(
            pilot,
            lambda: screen._skills_state.view == "editor"
            and screen._skills_state.reader_mode == "edit"
            and screen._skills_state.editor_state is not None
            and screen._skills_state.editor_state.overrides_builtin
            and bool(screen.query("#library-skill-edit-region")),
            message=lambda: (
                f"copy never opened in Edit: view={screen._skills_state.view!r} "
                f"reader_mode={screen._skills_state.reader_mode!r}"
            ),
        )
        assert not screen.query("#library-skill-work-empty")
        await _wait_for_condition(
            pilot,
            lambda: _marked_rows(screen) == [f"› ✓ {NAME} · replaces built-in · trusted"],
            message=lambda: f"rows={_row_labels(screen)!r}",
        )
        await _assert_reset_is_painted(host, screen, pilot)
        await _wait_for_condition(pilot, lambda: _customize_settled(screen), message="Customize never settled")
        assert notices == [COPIED]
        assert await _copy_still_overrides(local)
        # Fix round 1 (Minor 2): focus lands in the opened copy, on its Edit
        # mode, and nowhere else on the way (the None is the recompose blur).
        await _assert_focus_landed(screen, pilot, writes, "library-skill-mode-edit")


@pytest.mark.parametrize("size", [(120, 36), (80, 24), (64, 24)])
async def test_customize_with_skill_trust_ready_says_review_and_opens_trust(
    tmp_path, monkeypatch, size
):
    """AC#3, AC#4 with a real, unlocked, bootstrapped SkillTrustService: the
    copy is quarantined_added, so the warning adds the review sentence and
    the copy opens in Trust, one press from review. Fix round 1: the
    two-sentence line is painted whole down to 64x24 (Minor 3), and focus
    lands on Review (Minor 2).

    RED on 2a89c75dc5: no warning line; the pane returns to the list.
    """
    from tldw_chatbook.Widgets.Library.library_skills_canvas import (
        skill_builtin_customize_consequence,
    )

    trust = _ready_trust(tmp_path)
    host, app, local = _skills_app(tmp_path, trust=trust)
    trust.bootstrap_trust()
    notices: list = []
    async with host.run_test(size=size) as pilot:
        monkeypatch.setattr(host, "notify", lambda message, **k: notices.append(str(message)))
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skills(screen, pilot)
        await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
        await _wait_for_selector(screen, pilot, CONSEQUENCE)
        # Decided off the loop when the preview loads, so wait for it.
        await _wait_for_condition(
            pilot,
            lambda: str(screen.query_one(CONSEQUENCE).renderable)
            == skill_builtin_customize_consequence(True)
            and screen.query_one(CONSEQUENCE).region.width > 0,
            message="the review sentence never showed",
        )
        line = screen.query_one(CONSEQUENCE)
        assert " ".join(_painted(host, line.region).split()) == (
            skill_builtin_customize_consequence(True)
        ), _painted(host, line.region)
        writes = _record_focus(monkeypatch, screen)
        await _press_by_key(screen, pilot, CUSTOMIZE)
        await _wait_for_condition(
            pilot,
            lambda: screen._skills_state.view == "editor"
            and screen._skills_state.reader_mode == "trust"
            and bool(screen.query("#library-skill-trust-region")),
            message=lambda: f"copy never opened in Trust: view={screen._skills_state.view!r}",
        )
        await _wait_for_condition(
            pilot,
            lambda: _marked_rows(screen) == [f"› ⚠ {NAME} · replaces built-in · needs review"],
            message=lambda: f"rows={_row_labels(screen)!r}",
        )
        assert screen._skills_state.editor_state.trust_status == "quarantined_added"
        await _assert_reset_is_painted(host, screen, pilot)
        await _wait_for_condition(pilot, lambda: _customize_settled(screen), message="Customize never settled")
        assert notices == [f"{COPIED} It needs review before the assistant can use it."]
        await _assert_focus_landed(screen, pilot, writes, "library-skill-trust-review")


@pytest.mark.parametrize("failure", ["same-name", "integrity", "write-error"])
async def test_customize_that_copies_nothing_keeps_the_builtin_open(tmp_path, monkeypatch, failure):
    """Review Focus 5: a Customize that copies nothing leaves the built-in
    selected and open with its warning line, opens no copy, marks only the
    built-in's row, and the toast says why.

    - same-name: a copy with this name reached the index after the list
      loaded (another session customized it), so the service skips it;
    - integrity: the shipped built-in fails its integrity check;
    - write-error: the copy's write fails.

    RED on 2a89c75dc5 only for the warning line (the old preview has none);
    the rest of it is a guard.
    """
    from tldw_chatbook.Skills_Interop import builtin_skills

    expected = {
        "same-name": (
            "Nothing was copied — a skill with this name may already exist in "
            "your skills folder.",
            "warning",
        ),
        "integrity": ("Nothing was copied — this built-in failed its integrity check.", "warning"),
        "write-error": ("Couldn’t copy this built-in skill.", "error"),
    }[failure]
    host, _app, local = _skills_app(tmp_path)
    if failure == "integrity":
        monkeypatch.setattr(
            builtin_skills, "snapshot_builtin_skill", lambda name, dest: "builtin_modified"
        )
    elif failure == "write-error":

        async def refuse(*_args, **_kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(local, "import_skill_directory", refuse)
    notices: list = []
    async with host.run_test(size=(120, 36)) as pilot:
        monkeypatch.setattr(
            host, "notify", lambda message, **k: notices.append((str(message), k.get("severity")))
        )
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skills(screen, pilot)
        await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
        await _wait_for_selector(screen, pilot, CONSEQUENCE)
        if failure == "same-name":
            await local.seed_builtin_skills(names=[NAME])
        await _press_by_key(screen, pilot, CUSTOMIZE)
        await _wait_for_condition(
            pilot,
            lambda: bool(notices) and _customize_settled(screen),
            message=lambda: f"Customize never settled: notices={notices!r}",
        )
        # An open runs inside the Customize worker (it sets the editor view
        # before the worker finishes), so a settled worker that opened nothing
        # has opened nothing.
        assert notices == [expected]
        assert screen._skills_state.view == "preview"
        assert screen._skills_state.editor_state is None
        assert screen._skills_state.builtin_preview["name"] == NAME
        assert screen.query(CONSEQUENCE) and screen.query(CUSTOMIZE)
        assert not screen.query("#library-skill-work-empty")
        assert not screen.query("#library-skill-replaces-builtin")
        marked = _marked_rows(screen)
        if failure == "same-name":
            # Fix round 1 (Minor 5): the nothing-copied path does not refresh
            # the list, so this row's words can be stale (an indexed copy now
            # overrides the built-in). Pin only that the one marked row is
            # this skill's, never its stale "Built-in".
            assert len(marked) == 1 and marked[0].startswith("› ") and f" {NAME}" in marked[0]
        else:
            assert marked == [f"› ✓ {NAME} · Built-in"]
            assert (await local.get_skill(NAME, include_disabled_builtins=True))["source"] == "builtin"


# --- TASK-34000.36 L-28 part 2, fix round 1 ----------------------------------

SAME_NAME_NOTICE = (
    "Nothing was copied — a skill with this name may already exist in your skills folder."
)


async def test_customize_never_overwrites_an_unindexed_folder_of_the_same_name(tmp_path, monkeypatch):
    """Review risk 1 (data loss): the skills folder already holds a
    ``character-creator`` folder of the user's that the index does not list
    (a hand-made folder, a lost index). Customize writes nothing into it: both
    files stay byte-identical, nothing is seeded or trusted, the notice says a
    skill with this name may already exist, and the built-in stays selected
    and open.

    RED on c856926507: the seed reports success, replaces the user's
    ``SKILL.md`` with the built-in's, and opens it as a trusted copy.
    """
    host, _app, local = _skills_app(tmp_path)
    folder = local.skills_dir / NAME
    folder.mkdir(parents=True)
    mine = b"---\nname: character-creator\n---\n# USER'S OWN WORK\n"
    notes = b"my notes\n"
    (folder / "SKILL.md").write_bytes(mine)
    (folder / "notes.md").write_bytes(notes)
    notices: list = []
    async with host.run_test(size=(120, 36)) as pilot:
        monkeypatch.setattr(
            host, "notify", lambda message, **k: notices.append((str(message), k.get("severity")))
        )
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skills(screen, pilot)
        # The index does not list the folder, so the built-in's row shows.
        assert f"✓ {NAME} · Built-in" in _row_labels(screen)
        await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
        await _wait_for_selector(screen, pilot, CONSEQUENCE)
        await _press_by_key(screen, pilot, CUSTOMIZE)
        await _wait_for_condition(
            pilot,
            lambda: bool(notices) and _customize_settled(screen),
            message=lambda: f"Customize never settled: notices={notices!r}",
        )
        assert notices == [(SAME_NAME_NOTICE, "warning")]
        assert (folder / "SKILL.md").read_bytes() == mine
        assert (folder / "notes.md").read_bytes() == notes
        assert sorted(p.name for p in folder.iterdir()) == ["SKILL.md", "notes.md"]
        assert NAME not in local._load_index()
        resolved = await local.get_skill(NAME, include_disabled_builtins=True)
        assert (resolved["source"], resolved["trust_status"]) == ("builtin", "builtin")
        assert screen._skills_state.view == "preview"
        assert screen._skills_state.editor_state is None
        assert screen._skills_state.builtin_preview["name"] == NAME
        assert screen.query(CONSEQUENCE) and not screen.query("#library-skill-replaces-builtin")
        assert _marked_rows(screen) == [f"› ✓ {NAME} · Built-in"]


async def test_customize_finishing_after_you_edit_another_skill_keeps_your_edits(
    tmp_path, monkeypatch
):
    """Review Minor 4, then review r1 I1: the user opens another skill and
    types while Customize runs. The copy is still made, the edits stay as
    typed in the open editor, and the toast says the copy was made and how to
    open it, never "edit your copy" as if it were open. Since I1 the open is
    not even tried once the user has moved on, so no veto toast is shown.

    RED before Minor 4's fix: the toast read "Copied to your skills — edit
    your copy." RED before I1's fix: the veto toast came first.
    """
    from tldw_chatbook.UI.Library_Modules.screen_constants import (
        LIBRARY_SKILL_DIRTY_VETO_COPY,
    )

    host, app, local = _skills_app(tmp_path)
    await local.create_skill(name="mine", content="---\nname: mine\n---\n# Mine\n")
    entered, release = threading.Event(), threading.Event()
    real_seed = local.seed_builtin_skills

    async def held_seed(**kwargs):
        # Runs on the Customize worker's own thread loop (isolate_in_worker).
        entered.set()
        release.wait(30)
        return await real_seed(**kwargs)

    monkeypatch.setattr(local, "seed_builtin_skills", held_seed)
    notices: list = []
    async with host.run_test(size=(120, 36)) as pilot:
        monkeypatch.setattr(host, "notify", lambda message, **k: notices.append(str(message)))
        # The dirty veto toasts through the app instance the screen holds.
        monkeypatch.setattr(app, "notify", lambda message, **k: notices.append(str(message)))
        screen = _active_library_screen(host)
        try:
            await _wait_for_library_shell(screen, pilot)
            await _open_skills(screen, pilot)
            await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
            await _wait_for_selector(screen, pilot, CONSEQUENCE)
            await _press_by_key(screen, pilot, CUSTOMIZE)
            await _wait_for_condition(pilot, entered.is_set, message="Customize never reached the copy")
            await _press_by_key(screen, pilot, "#library-skill-row-mine")
            await _wait_for_condition(
                pilot,
                lambda: getattr(screen._skills_state.editor_state, "name", None) == "mine",
                message="the other skill never opened",
            )
            typed = await _type_into_the_copy(screen, pilot)
        finally:
            release.set()
        await _wait_for_condition(
            pilot,
            lambda: _customize_settled(screen) and len(notices) >= 1,
            message=lambda: f"Customize never settled: notices={notices!r}",
        )
        # Review r1 I1: moving to another skill is moving on, so the open is
        # never tried (no veto toast) and the toast says how to open the copy.
        assert notices == [MOVED_ON]
        assert LIBRARY_SKILL_DIRTY_VETO_COPY not in notices
        assert screen._skills_state.view == "editor"
        assert screen._skills_state.editor_state.name == "mine"
        assert screen._skills_state.dirty
        assert screen.query_one("#library-skill-body", TextArea).text == typed
        assert await _copy_still_overrides(local)
        await _wait_for_condition(
            pilot,
            lambda: f"✓ {NAME} · replaces built-in · trusted" in _row_labels(screen)
            and len(_marked_rows(screen)) == 1
            and " mine" in _marked_rows(screen)[0],
            message=lambda: f"rows={_row_labels(screen)!r}",
        )


# --- Review r1 I1: Customize finishing after the user moved on --------------


@pytest.mark.parametrize("elsewhere", ["clean-notes", "clean-skill", "dirty-notes"])
async def test_customize_finishing_after_you_moved_on_leaves_you_where_you_are(
    tmp_path, monkeypatch, elsewhere
):
    """Review r1 I1: while the copy is made, the user opens Notes (with or
    without typing into a note) or another, clean skill. When Customize
    finishes, the user stays where they are -- same section, same open item,
    the typed text intact -- and the toast says the copy was made and how to
    open it. It never says "edit your copy", since no editor opened. The copy
    still exists and the list shows it.

    RED before the fix: the copy opened anyway and pulled the user back to
    Skills -- from Notes ``browse-notes`` became ``browse-skills`` with the
    copy in the editor, from ``mine`` the editor switched to the copy -- and
    the dirty-Notes arm toasted "Copied to your skills — edit your copy."
    """
    from Tests.UI.library_quit_guard_support import (
        _TITLE,
        _NotesProfile,
        _no_autosave,
        _open_note,
        _type_at_end,
    )
    from tldw_chatbook.Library.library_shell_state import (
        LIBRARY_ROW_BROWSE_NOTES,
        LIBRARY_ROW_BROWSE_SKILLS,
    )

    _no_autosave(monkeypatch)
    host, app, local = _skills_app(tmp_path)
    profile = _NotesProfile(tmp_path)
    app.chachanotes_db = profile.db
    app.notes_scope_service = profile.scope_service
    app.notes_service = profile.interop
    await local.create_skill(name="mine", content="---\nname: mine\n---\n# Mine\n")
    entered, release = threading.Event(), threading.Event()
    real_seed = local.seed_builtin_skills

    async def held_seed(**kwargs):
        # Runs on the Customize worker's own thread loop (isolate_in_worker).
        entered.set()
        release.wait(30)
        return await real_seed(**kwargs)

    monkeypatch.setattr(local, "seed_builtin_skills", held_seed)
    notices: list = []
    async with host.run_test(size=(120, 36)) as pilot:
        monkeypatch.setattr(host, "notify", lambda message, **k: notices.append(str(message)))
        monkeypatch.setattr(app, "notify", lambda message, **k: notices.append(str(message)))
        screen = _active_library_screen(host)
        typed = None
        try:
            await _wait_for_library_shell(screen, pilot)
            await _open_skills(screen, pilot)
            await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
            await _wait_for_selector(screen, pilot, CONSEQUENCE)
            await _press_by_key(screen, pilot, CUSTOMIZE)
            await _wait_for_condition(pilot, entered.is_set, message="Customize never reached the copy")
            if elsewhere == "clean-skill":
                await _press_by_key(screen, pilot, "#library-skill-row-mine")
                await _wait_for_condition(
                    pilot,
                    lambda: getattr(screen._skills_state.editor_state, "name", None) == "mine",
                    message="the other skill never opened",
                )
            else:
                body = await _open_note(screen, pilot, _TITLE, profile.note_id)
                if elsewhere == "dirty-notes":
                    await _type_at_end(pilot, body, " later")
                    typed = body.text
                    assert typed.endswith(" later")
        finally:
            release.set()
        await _wait_for_condition(
            pilot,
            lambda: _customize_settled(screen) and any(n.startswith(("Copied", "Your copy")) for n in notices),
            message=lambda: f"Customize never settled: notices={notices!r}",
        )
        await pilot.pause()
        assert [n for n in notices if n.startswith(("Copied", "Your copy"))] == [MOVED_ON]
        assert await _copy_still_overrides(local)
        if elsewhere == "clean-skill":
            assert screen._library_selected_row_id == LIBRARY_ROW_BROWSE_SKILLS
            assert screen._skills_state.view == "editor"
            assert screen._skills_state.editor_state.name == "mine"
            assert not screen._skills_state.dirty
            await _wait_for_condition(
                pilot,
                lambda: f"✓ {NAME} · replaces built-in · trusted" in _row_labels(screen),
                message=lambda: f"the list never showed the copy: {_row_labels(screen)!r}",
            )
        else:
            assert screen._library_selected_row_id == LIBRARY_ROW_BROWSE_NOTES
            assert screen._skills_state.view != "editor"
            body = screen.query_one("#library-note-body", TextArea)
            assert screen._library_note_session.snapshot.note_id == profile.note_id
            if typed is not None:
                assert body.text == typed


# --- TASK-34000.36 pre-PR fix round (close-out "Found" 2 and 4) --------------


@pytest.mark.parametrize("size", [(120, 36), (160, 45)])
async def test_an_open_copys_row_paints_that_it_replaces_the_builtin(tmp_path, size):
    """AC#4: with the copy open beside its work pane, its list row still says
    it replaces the built-in, painted whole. The copy needs review (a real,
    bootstrapped trust service, as in the shipped app), the longest row.

    RED on 99c5722e84: the trust words come first, so the badge is cut --
    "· replaces b…" at 120x36 and "· repl…" at 160x45 (live close-out).
    """
    trust = _ready_trust(tmp_path)
    host, _app, local = _skills_app(tmp_path, trust=trust)
    trust.bootstrap_trust()
    await local.seed_builtin_skills(names=[NAME])
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skills(screen, pilot)
        await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
        await _wait_for_condition(
            pilot,
            lambda: screen._skills_state.view == "editor"
            and getattr(screen._skills_state.editor_state, "overrides_builtin", False)
            and bool(screen.query("#library-skill-work-pane #library-skill-replaces-builtin")),
            message=lambda: f"the copy never opened: view={screen._skills_state.view!r}",
        )
        row = screen.query_one(f"#library-skill-row-{NAME}", Button)
        await _wait_for_condition(
            pilot,
            lambda: str(row.label).startswith("› ") and row.region.width > 0,
            message=lambda: f"row never marked: {str(row.label)!r} {row.region}",
        )
        painted = " ".join(_painted(host, row.region).split())
        assert "replaces built-in" in painted, (painted, row.region)
        # The trust state is still on the row, as its glyph.
        assert "⚠" in painted, painted


def _skills_list_settled(screen) -> bool:
    """The Skills page refresh Back requests has landed (fresh, not loading)."""
    controller = screen._library_skills_browse_controller
    return controller.freshness == "fresh" and controller.result.status != "loading"


async def test_back_from_a_copy_leaves_no_row_marked(tmp_path):
    """AC#4: "›" marks the skill the work pane shows. Back (Escape) from the
    open copy returns the pane to "Select a skill to inspect it here.", so no
    row may keep "›" -- once the list has refreshed too. Opening the copy
    again marks its row again.

    RED on 99c5722e84: the copy's row keeps "› ✓ character-creator ·
    replaces built-in · trusted" beside the empty pane (live close-out,
    capture 17).
    """
    host, _app, local = _skills_app(tmp_path)
    await local.seed_builtin_skills(names=[NAME])
    async with host.run_test(size=(120, 36)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_skills(screen, pilot)
        await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
        await _wait_for_selector(screen, pilot, ARM)
        await _wait_for_condition(
            pilot,
            lambda: _marked_rows(screen) == [f"› ✓ {NAME} · replaces built-in · trusted"],
            message=lambda: f"the open copy's row was never marked: {_row_labels(screen)!r}",
        )
        await pilot.press("escape")
        await _wait_for_condition(
            pilot,
            lambda: screen._skills_state.view == "list"
            and bool(screen.query("#library-skill-work-empty"))
            and _skills_list_settled(screen)
            and any(
                label.endswith(f"✓ {NAME} · replaces built-in · trusted")
                for label in _row_labels(screen)
            ),
            message=lambda: f"Back never settled: view={screen._skills_state.view!r} rows={_row_labels(screen)!r}",
        )
        await _wait_for_condition(
            pilot,
            lambda: not _marked_rows(screen),
            message=lambda: f"a row kept its marker beside the empty pane: {_row_labels(screen)!r}",
        )
        row = screen.query_one(f"#library-skill-row-{NAME}", Button)
        assert not row.has_class("is-selected")
        # Opening it again marks it again.
        await _press_by_key(screen, pilot, f"#library-skill-row-{NAME}")
        await _wait_for_condition(
            pilot,
            lambda: _marked_rows(screen) == [f"› ✓ {NAME} · replaces built-in · trusted"],
            message=lambda: f"re-opening never marked the row: {_row_labels(screen)!r}",
        )
