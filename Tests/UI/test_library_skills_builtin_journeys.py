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
from textual.widgets import Button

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
    """Focus ``selector``'s Button, wait until it holds focus, press Enter."""
    button = await _wait_for_selector(screen, pilot, selector)
    button.focus()
    await _wait_for_condition(
        pilot,
        lambda: screen.focused is button,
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
