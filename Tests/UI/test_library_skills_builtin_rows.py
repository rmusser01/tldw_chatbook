"""TASK-32954 Task 7: Library ▸ Skills built-in badge and read-only preview.

State/controller level: the handlers are exercised unbound against small
stand-ins, and the preview pane is mounted in a bare Textual app -- the
editor (dirty tracking, Save/Discard vetoes, trust review) must never mount
for a built-in row.

``tldw_chatbook.app`` is imported at module scope so the heavy import runs at
collection time, not inside the per-test sandbox that trips this checkout's
ADR-126 ``RecoveryRequired`` fixture gate (see
``Tests/UI/test_personas_character_changed.py``).
"""

from __future__ import annotations

import asyncio
import inspect
from types import SimpleNamespace
from typing import Any

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Button, Markdown

import tldw_chatbook.app  # noqa: F401  -- collection-time import, see docstring
from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
from tldw_chatbook.Library.library_shell_state import LIBRARY_ROW_BROWSE_SKILLS
from tldw_chatbook.Library.library_skills_state import build_skills_list_state
from tldw_chatbook.UI.Library_Modules import library_skills_builtin_controller as lsbc
from tldw_chatbook.UI.Library_Modules import library_skills_controller as lsc
from tldw_chatbook.UI.Library_Modules.library_skills_builtin_controller import (
    LibrarySkillsBuiltinController,
)
from tldw_chatbook.UI.Library_Modules.library_skills_controller import (
    LibrarySkillsController,
)
from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
from tldw_chatbook.Widgets.Library.library_skill_work_pane import (
    LibrarySkillWorkPane,
)

NAME = "character-creator"


def _rows(summaries):
    state = build_skills_list_state(
        {"available_skills": summaries}, query="", sort="name"
    )
    return {row.name: row for row in state.rows}


def test_builtin_row_badged():
    rows = _rows([{"name": NAME, "source": "builtin", "trust_blocked": False}])
    assert rows[NAME].is_builtin and not rows[NAME].overridden


def test_user_copy_marks_override():
    rows = _rows([{"name": NAME, "source": "local", "overrides_builtin": True}])
    assert rows[NAME].overridden and not rows[NAME].is_builtin


def test_plain_user_row_has_no_badge():
    rows = _rows([{"name": "mine"}])
    assert not rows["mine"].is_builtin and not rows["mine"].overridden


def test_builtin_activation_opens_preview_not_editor():
    calls: list[str] = []

    async def flush() -> bool:
        return True

    fake = SimpleNamespace(
        _flush_library_skill_save=flush,
        _skills_controller=SimpleNamespace(
            builtin=SimpleNamespace(
                _open_library_skill_builtin_preview=lambda n: calls.append(
                    f"preview:{n}"
                )
            )
        ),
        _reset_library_skill_editor_state=lambda: calls.append("editor-reset"),
        run_worker=lambda *a, **k: calls.append("editor-fetch"),
    )
    button = SimpleNamespace(skill_name=NAME, skill_builtin=True)
    event = SimpleNamespace(button=button, stop=lambda: None)
    asyncio.run(LibraryScreen.handle_library_skill_row(fake, event))
    assert calls == [f"preview:{NAME}"]


def _controller_stand_in(**extra: Any) -> SimpleNamespace:
    calls: list[Any] = []
    fake = SimpleNamespace(
        calls=calls,
        _selected_skill_name="",
        _library_selected_row_id="",
        _library_skills_view="list",
        _library_skill_reader_mode="edit",
        _library_skill_builtin_preview=None,
        _library_skill_detail_generation=0,
        _reset_library_skill_editor_state=lambda: calls.append("reset"),
        run_worker=lambda coro, **k: (coro.close(), calls.append(("worker", k))),
        _refresh_library_skills_after_committed_mutation=lambda: calls.append(
            "refresh"
        ),
        app=SimpleNamespace(
            notify=lambda message, **k: calls.append(("notify", message))
        ),
        is_mounted=False,
        **extra,
    )
    # R14: the built-in cluster lives on its own controller, bound to the
    # skills controller (here, this stand-in).
    fake.builtin = LibrarySkillsBuiltinController(fake)
    fake._claim_library_skill_detail_generation = (
        lambda: LibrarySkillsController._claim_library_skill_detail_generation(fake)
    )
    return fake


def test_open_preview_sets_preview_view_and_never_the_editor(monkeypatch):
    monkeypatch.setattr(lsc, "_sync_library_canvas", lambda *a, **k: True)
    monkeypatch.setattr(lsbc, "_sync_library_canvas", lambda *a, **k: True)
    fake = _controller_stand_in()
    fake._library_skill_detail_loading = False
    fake._library_skill_detail_error = ""
    fake._library_skill_detail_retryable = False
    fake.builtin._open_library_skill_builtin_preview(NAME)
    assert fake._library_skills_view == "preview"
    assert fake._selected_skill_name == NAME
    assert fake.calls[0] == "reset"
    assert ("worker", {"exclusive": True, "group": "library_skill_detail"}) in fake.calls


def _service(**methods: Any) -> SimpleNamespace:
    return SimpleNamespace(**methods)


async def _direct_call(fn, *args, isolate_in_worker=False, **kwargs):
    result = fn(*args, **kwargs)
    return await result if inspect.isawaitable(result) else result


def _run_customize(fake: SimpleNamespace, *, moved_on: bool = False) -> None:
    """Run Customize's worker body as a press on the built-in's preview would.

    ``moved_on`` claims a new detail generation before the copy lands, as
    opening anything else does (review r1 I1).
    """
    fake._library_selected_row_id = LIBRARY_ROW_BROWSE_SKILLS
    fake._selected_skill_name = NAME
    fake._library_skills_view = "preview"
    generation = fake._library_skill_detail_generation
    if moved_on:
        fake._library_skill_detail_generation += 1
    asyncio.run(fake.builtin._customize_library_skill_builtin(NAME, generation))


def _record_copy_opens(fake: SimpleNamespace, *, opened: bool = True) -> None:
    """Give ``fake`` the review-open seam Customize calls, as a recorder.

    TASK-34000.36 L-28 (AC#4): Customize opens the copy through
    ``_open_library_skill_editor_for_review``; the old code never called it,
    so an older stand-in without it stays valid. ``opened=False`` is a veto
    by unsaved edits in another skill (fix round 1, Minor 4).
    """

    async def open_copy(name: str, *, reader_mode: str = "trust") -> bool:
        fake.calls.append(("open", name, reader_mode))
        return opened

    fake._open_library_skill_editor_for_review = open_copy


@pytest.mark.parametrize(
    ("blocked", "needs_review"), [(False, False), (True, True)]
)
def test_customize_seeds_only_that_builtin_and_refreshes(blocked, needs_review):
    """AC#4 (ruling Q1 (a)): Customize refreshes, then opens the copy, in
    Trust when it is blocked and in Edit otherwise; the toast is today's
    (ruling R7). RED on 8e28b172af: no ``("open", NAME, …)`` call (the old
    tail reset to the list)."""
    seeded: list[Any] = []

    async def seed_builtin_skills(**kwargs):
        seeded.append(kwargs)
        return {"seeded": [NAME], "count": 1}

    async def get_skill(name, **kwargs):
        return {"name": name, "trust_blocked": blocked}

    fake = _controller_stand_in(
        app_instance=SimpleNamespace(
            skills_scope_service=_service(
                seed_builtin_skills=seed_builtin_skills, get_skill=get_skill
            )
        ),
        _run_library_service_call=_direct_call,
    )
    _record_copy_opens(fake)
    _run_customize(fake)
    assert seeded == [{"names": [NAME], "mode": "local"}]
    assert ("open", NAME, "trust" if blocked else "edit") in fake.calls, fake.calls
    assert "refresh" in fake.calls
    # The open owns the editor reset; the refresh runs before it, the toast after.
    opened = fake.calls.index(("open", NAME, "trust" if blocked else "edit"))
    assert fake.calls.index("refresh") < opened
    notice = next(m for m in fake.calls if isinstance(m, tuple) and m[0] == "notify")[1]
    assert fake.calls.index(("notify", notice)) > opened
    assert notice.startswith("Copied to your skills — edit your copy.")
    assert ("review" in notice) is needs_review


def test_enabled_switch_updates_memory_and_persists(monkeypatch):
    saved: list[Any] = []
    monkeypatch.setattr(
        lsbc, "save_setting_to_cli_config", lambda *a: saved.append(a) or True
    )
    monkeypatch.setattr(lsc, "_sync_library_canvas", lambda *a, **k: True)
    monkeypatch.setattr(lsbc, "_sync_library_canvas", lambda *a, **k: True)
    config: dict[str, Any] = {"skills": {"disabled_builtins": ["other"]}}
    fake = _controller_stand_in(app_instance=SimpleNamespace(app_config=config))
    fake._library_skill_builtin_preview = {"name": NAME, "enabled": True}

    asyncio.run(
        fake.builtin._set_library_skill_builtin_enabled(NAME, False)
    )
    assert config["skills"]["disabled_builtins"] == ["other", NAME]
    assert saved == [("skills", "disabled_builtins", ["other", NAME])]
    assert fake._library_skill_builtin_preview["enabled"] is False
    assert "refresh" in fake.calls

    asyncio.run(
        fake.builtin._set_library_skill_builtin_enabled(NAME, True)
    )
    assert config["skills"]["disabled_builtins"] == ["other"]
    assert saved[-1] == ("skills", "disabled_builtins", ["other"])


class _PaneApp(App):
    def compose(self) -> ComposeResult:
        yield LibrarySkillWorkPane(
            mode="preview",
            builtin_preview={
                "name": NAME,
                "content": "---\nname: character-creator\n---\n# Character Creator\n",
                "enabled": True,
            },
            id="library-skill-work-pane",
        )


def test_preview_pane_is_read_only_markdown_with_customize_and_enabled_toggle():
    async def run() -> None:
        app = _PaneApp()
        async with app.run_test() as pilot:
            await pilot.pause()
            preview = app.query_one("#library-skill-builtin-preview")
            assert preview.query(Markdown)
            assert isinstance(
                app.query_one("#library-skill-builtin-customize"), Button
            )
            # TASK-34000.36 L-11: the house text toggle, not a Switch.
            toggle = app.query_one("#library-skill-builtin-enabled", Button)
            assert str(toggle.label) == "Enabled: ✓ on ⇄ off"
            # Never the editor: no body TextArea, no Save.
            assert not app.query("#library-skill-body")
            assert not app.query("#library-skill-save")

    asyncio.run(run())


class _StyledPreviewApp(ConsolidatedCSSApp):
    """The built-in preview pane under the application stylesheet."""

    CSS_PATH = [str(path) for path in APP_STYLESHEETS]

    def __init__(self, *, enabled: bool = True, **preview_extra: Any) -> None:
        super().__init__()
        self._enabled = enabled
        self._preview_extra = preview_extra

    def compose(self) -> ComposeResult:
        yield LibrarySkillWorkPane(
            mode="preview",
            builtin_preview={
                "name": NAME,
                "content": "# Character Creator\n",
                "enabled": self._enabled,
                **self._preview_extra,
            },
            id="library-skill-work-pane",
        )


# --- Fix round 1 -----------------------------------------------------------


def test_disabled_builtin_row_is_badged_disabled():
    rows = _rows(
        [{"name": NAME, "source": "builtin", "builtin_disabled": True}]
    )
    assert rows[NAME].is_builtin and rows[NAME].builtin_disabled


def test_preview_enabled_state_comes_from_config_and_reads_disabled(monkeypatch):
    monkeypatch.setattr(lsc, "_sync_library_canvas", lambda *a, **k: True)
    monkeypatch.setattr(lsbc, "_sync_library_canvas", lambda *a, **k: True)
    calls: list[Any] = []

    async def get_skill(name, **kwargs):
        calls.append(kwargs)
        return {"name": name, "content": "---\nname: x\n---\n# Body\n"}

    fake = _controller_stand_in(
        app_instance=SimpleNamespace(
            skills_scope_service=_service(get_skill=get_skill),
            app_config={"skills": {"disabled_builtins": [NAME]}},
        ),
        _run_library_service_call=_direct_call,
    )
    fake._selected_skill_name = NAME
    fake._library_skills_view = "preview"
    fake._library_skill_detail_generation = 3
    asyncio.run(
        fake.builtin._refresh_library_skill_builtin_preview(NAME, 3)
    )
    assert calls == [{"mode": "local", "include_disabled_builtins": True}]
    # TASK-34000.36 L-28 (ruling R2): this scope service has no local
    # service, so the copy is not known to be runnable -- the preview warns.
    assert fake._library_skill_builtin_preview == {
        "name": NAME,
        "content": "# Body\n",
        "enabled": False,
        "copy_needs_review": True,
    }


def test_customize_that_copied_nothing_says_so():
    async def seed_builtin_skills(**kwargs):
        return {"seeded": [], "count": 0}

    async def get_skill(name, **kwargs):
        return {"name": name}

    fake = _controller_stand_in(
        app_instance=SimpleNamespace(
            skills_scope_service=_service(
                seed_builtin_skills=seed_builtin_skills, get_skill=get_skill
            )
        ),
        _run_library_service_call=_direct_call,
    )
    # Review Focus 5 (guard): nothing copied, so nothing opens and the
    # built-in's preview stays.
    _record_copy_opens(fake)
    fake._library_skills_view = "preview"
    _run_customize(fake)
    notices = [m[1] for m in fake.calls if isinstance(m, tuple) and m[0] == "notify"]
    assert notices and not notices[0].startswith("Copied")
    assert "Nothing was copied" in notices[0]
    assert "reset" not in fake.calls and "refresh" not in fake.calls
    assert not [c for c in fake.calls if isinstance(c, tuple) and c[0] == "open"]
    assert fake._library_skills_view == "preview"


def test_customize_of_a_modified_builtin_says_it_failed_integrity():
    # Qodo #2 (PR #2842): the service refuses a tampered built-in; the
    # notice must say why, not blame an existing folder.
    async def seed_builtin_skills(**kwargs):
        return {"seeded": [], "count": 0, "blocked": {NAME: "builtin_modified"}}

    async def get_skill(name, **kwargs):
        return {"name": name}

    fake = _controller_stand_in(
        app_instance=SimpleNamespace(
            skills_scope_service=_service(
                seed_builtin_skills=seed_builtin_skills, get_skill=get_skill
            )
        ),
        _run_library_service_call=_direct_call,
    )
    # Review Focus 5 (guard): refused, so nothing opens and the preview stays.
    _record_copy_opens(fake)
    fake._library_skills_view = "preview"
    _run_customize(fake)
    notices = [m[1] for m in fake.calls if isinstance(m, tuple) and m[0] == "notify"]
    assert notices and "integrity check" in notices[0]
    assert "reset" not in fake.calls and "refresh" not in fake.calls
    assert not [c for c in fake.calls if isinstance(c, tuple) and c[0] == "open"]
    assert fake._library_skills_view == "preview"


def test_rapid_enabled_toggles_leave_disk_matching_memory(monkeypatch):
    import itertools
    import time

    saved: list[list[str]] = []
    entered = itertools.count()

    def slow_first_save(section, key, value):
        if next(entered) == 0:
            time.sleep(0.3)  # the first (soon stale) write is the slow one
        saved.append(list(value))
        return True

    monkeypatch.setattr(lsbc, "save_setting_to_cli_config", slow_first_save)
    monkeypatch.setattr(lsc, "_sync_library_canvas", lambda *a, **k: True)
    monkeypatch.setattr(lsbc, "_sync_library_canvas", lambda *a, **k: True)
    config: dict[str, Any] = {"skills": {"disabled_builtins": []}}
    fake = _controller_stand_in(app_instance=SimpleNamespace(app_config=config))
    fake._library_skill_builtin_preview = {"name": NAME, "enabled": True}

    async def both() -> None:
        await asyncio.gather(
            fake.builtin._set_library_skill_builtin_enabled(NAME, False),
            fake.builtin._set_library_skill_builtin_enabled(NAME, True),
        )

    asyncio.run(both())
    assert config["skills"]["disabled_builtins"] == []
    assert saved[-1] == config["skills"]["disabled_builtins"]


@pytest.mark.parametrize(("source", "expected"), [("builtin", "preview"), ("local", "editor")])
def test_review_link_routes_builtin_only_names_to_preview(monkeypatch, source, expected):
    monkeypatch.setattr(lsc, "_sync_library_canvas", lambda *a, **k: True)
    monkeypatch.setattr(lsbc, "_sync_library_canvas", lambda *a, **k: True)
    opened: list[str] = []

    async def flush() -> bool:
        return True

    async def get_skill(name, **kwargs):
        return {"name": name, "source": source}

    fake = _controller_stand_in(
        app_instance=SimpleNamespace(skills_scope_service=_service(get_skill=get_skill)),
        _run_library_service_call=_direct_call,
        _flush_library_skill_save=flush,
        _refresh_library_skill_detail=lambda name: asyncio.sleep(0),
    )
    fake.builtin._open_library_skill_builtin_preview = lambda n: opened.append("preview")
    asyncio.run(
        LibrarySkillsController._open_library_skill_editor_for_review(fake, NAME)
    )
    if expected == "preview":
        assert opened == ["preview"] and fake._library_skills_view != "editor"
    else:
        assert opened == [] and fake._library_skills_view == "editor"


# --- TASK-34000.36 (L-11): the value in words --------------------------------


def test_builtin_enabled_label_states_its_value_in_text():
    """AC#1 (copy). RED on 5f89b829c1: ImportError (capability-absent)."""
    from tldw_chatbook.Widgets.Library.library_skills_canvas import (
        skill_builtin_enabled_label,
    )

    assert skill_builtin_enabled_label(True) == "Enabled: ✓ on ⇄ off"
    assert skill_builtin_enabled_label(False) == "Enabled: on ⇄ ✓ off"


@pytest.mark.parametrize("size", [(120, 36), (80, 24)])
def test_builtin_enabled_control_says_on_or_off_in_text(size):
    """AC#1, painted under the app stylesheet: a monochrome capture tells the
    two states apart. RED on 5f89b829c1: both states paint
    'Customize      Enabled ▊▔▔▔▔▔▔▔▔▎' (dossier probe)."""

    async def painted(enabled: bool) -> str:
        app = _StyledPreviewApp(enabled=enabled)
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            return "\n".join(s.text for s in app.screen._compositor.render_strips())

    on, off = asyncio.run(painted(True)), asyncio.run(painted(False))
    assert "Enabled: ✓ on ⇄ off" in on
    assert "Enabled: on ⇄ ✓ off" in off


def test_disabled_builtin_row_never_reads_as_enabled():
    """AC#2: no ✓ on a disabled built-in, and "Disabled" ahead of "Built-in"
    so truncation keeps it. RED on 5f89b829c1: ImportError (capability-absent);
    the row read '› ✓ character-creator · Built-in · Disabled'."""
    from dataclasses import replace

    from tldw_chatbook.Widgets.Library.library_skills_canvas import skill_list_row_label

    row = _rows([{"name": NAME, "source": "builtin", "builtin_disabled": True}])[NAME]
    assert skill_list_row_label(row) == "  character-creator · Disabled · Built-in"
    assert skill_list_row_label(replace(row, selected=True)) == (
        "›   character-creator · Disabled · Built-in"
    )
    enabled = _rows([{"name": NAME, "source": "builtin"}])[NAME]
    assert skill_list_row_label(enabled) == "✓ character-creator · Built-in"


def test_two_quick_enabled_presses_end_where_they_started(monkeypatch):
    """Review Focus 4: each press flips from the last press, not from a value
    a pending worker has not written yet. RED on 5f89b829c1: the handler
    reads ``event.value`` (the Switch contract) -- AttributeError."""
    monkeypatch.setattr(lsbc, "_sync_library_canvas", lambda *a, **k: True)
    fake = _controller_stand_in(app_instance=SimpleNamespace(app_config={}))
    fake._library_skill_builtin_preview = {"name": NAME, "enabled": True}
    targets: list[tuple[str, bool]] = []

    async def _done() -> None:
        return None

    def record(name, enabled):
        targets.append((name, enabled))
        return _done()

    fake.builtin._set_library_skill_builtin_enabled = record
    event = SimpleNamespace(
        button=SimpleNamespace(id="library-skill-builtin-enabled"), stop=lambda: None
    )
    fake.builtin.handle_library_skill_builtin_enabled(event)
    fake.builtin.handle_library_skill_builtin_enabled(event)
    assert targets == [(NAME, False), (NAME, True)]
    assert fake._library_skill_builtin_preview["enabled"] is True


# --- TASK-34000.36 (L-28): Reset to built-in on an overriding copy ----------


def _overriding_copy(**extra: Any):
    from tldw_chatbook.Library.library_skills_state import build_skill_editor_state

    return build_skill_editor_state(
        {
            "name": NAME,
            "content": "---\nname: character-creator\n---\n# Character Creator\n",
            "version": 4,
            "overrides_builtin": True,
            **extra,
        }
    )


def test_editor_state_carries_overrides_builtin():
    """RED on 5f89b829c1: AttributeError (no ``overrides_builtin``)."""
    from tldw_chatbook.Library.library_skills_state import build_skill_editor_state

    assert build_skill_editor_state({"name": NAME, "overrides_builtin": True}).overrides_builtin is True
    assert build_skill_editor_state({"name": NAME}).overrides_builtin is False


def test_overriding_copy_row_says_it_replaces_the_builtin():
    """Ruling Q2 (a). RED on 5f89b829c1: the row ends '· overrides built-in'.

    Pre-PR fix round (AC#4): the badge comes before the trust words, so a
    row cut beside an open work pane keeps it. RED on bb4305ac9a: '…
    · needs review · replaces built-in'."""
    from tldw_chatbook.Widgets.Library.library_skills_canvas import skill_list_row_label

    row = _rows(
        [
            {
                "name": NAME,
                "source": "local",
                "overrides_builtin": True,
                "trust_status": "quarantined_added",
                "trust_blocked": True,
            }
        ]
    )[NAME]
    assert skill_list_row_label(row) == "⚠ character-creator · replaces built-in · needs review"


class _StyledEditorApp(ConsolidatedCSSApp):
    """One skill open in the work pane's editor, under the app stylesheet.

    Pre-flight P7: an editor host, not ``_StyledPreviewApp`` (preview mode).
    """

    CSS_PATH = [str(path) for path in APP_STYLESHEETS]

    def __init__(self, *, mode: str = "editor", **pane: Any) -> None:
        super().__init__()
        self._mode = mode
        self._pane = pane

    def compose(self) -> ComposeResult:
        if self._mode == "preview":
            yield LibrarySkillWorkPane(
                mode="preview",
                builtin_preview={"name": NAME, "content": "# Body\n", "enabled": True},
                id="library-skill-work-pane",
            )
            return
        yield LibrarySkillWorkPane(
            mode="editor",
            is_create=False,
            id="library-skill-work-pane",
            **{"reader_mode": "overview", **self._pane},
        )


def test_reset_row_shows_only_on_an_overriding_copy():
    """AC#4: the open copy says it replaces the built-in and offers Reset; a
    plain user skill, a plugin-owned copy and a built-in's own preview never
    do. RED on 5f89b829c1: no ``#library-skill-replaces-builtin``."""
    from tldw_chatbook.Library.library_skills_state import build_skill_editor_state

    async def mount(app: _StyledEditorApp, check) -> None:
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            check(app)

    def overriding(app) -> None:
        note = app.query_one("#library-skill-replaces-builtin")
        assert str(note.renderable) == "Replaces the built-in."
        arm = app.query_one("#library-skill-reset-builtin", Button)
        assert str(arm.label) == "Reset to built-in…" and arm.display
        assert not app.query_one("#library-skill-reset-builtin-confirm-row").display
        assert not app.query_one("#library-skill-reset-builtin-confirm-copy").display

    def absent(app) -> None:
        assert not app.query("#library-skill-replacement-row")
        assert not app.query("#library-skill-reset-builtin")

    asyncio.run(mount(_StyledEditorApp(editor_state=_overriding_copy()), overriding))
    plain = build_skill_editor_state({"name": "mine", "content": "# Mine\n"})
    asyncio.run(mount(_StyledEditorApp(editor_state=plain), absent))
    owned = _overriding_copy(plugin_owned=True)
    asyncio.run(mount(_StyledEditorApp(editor_state=owned), absent))
    asyncio.run(mount(_StyledEditorApp(mode="preview"), absent))


def test_reset_confirm_puts_cancel_left_of_reset_and_names_what_goes():
    """Ruling Q2 (a) / TASK-45400.27: Cancel left, Reset right; the line names
    the copy, its saved edits and any unsaved changes, and says it cannot be
    undone (fix round 1, I2). Painted at 80x24.
    RED on 5f89b829c1: TypeError (no ``builtin_reset_confirming``)."""
    from tldw_chatbook.Widgets.Library.library_skills_canvas import (
        skill_builtin_reset_confirm_copy,
    )

    expected = skill_builtin_reset_confirm_copy(NAME)
    assert expected == (
        'Reset "character-creator" to the built-in? This deletes your copy, '
        "its saved edits and any unsaved changes, and cannot be undone."
    )

    async def run() -> None:
        app = _StyledEditorApp(
            editor_state=_overriding_copy(), builtin_reset_confirming=True
        )
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            copy = app.query_one("#library-skill-reset-builtin-confirm-copy")
            cancel = app.query_one("#library-skill-reset-builtin-cancel", Button)
            confirm = app.query_one("#library-skill-reset-builtin-confirm", Button)
            assert str(copy.renderable) == expected
            assert copy.display and cancel.display and confirm.display
            assert not app.query_one("#library-skill-reset-builtin", Button).display
            assert cancel.region.x < confirm.region.x, (cancel.region, confirm.region)
            strips = list(app.screen._compositor.render_strips())

            def painted(region) -> str:
                return " ".join(
                    strips[y].crop(region.x, region.right).text.strip()
                    for y in range(region.y, region.bottom)
                ).strip()

            assert " ".join(painted(copy.region).split()) == expected
            assert painted(cancel.region) == "Cancel"
            assert painted(confirm.region) == "Reset"

    asyncio.run(run())


def test_reset_confirm_names_the_files_you_added_and_a_builtin_left_off():
    """Fix round 1 (I2, M2): every file in a copy beyond SKILL.md was added by
    you (a built-in ships SKILL.md only), so the confirm names them -- up to
    three, then "and N more" -- and says Reset cannot be undone, as Delete's
    confirm does. A copy of a built-in that is turned off says the built-in
    stays off. RED on 7515068caa: TypeError (the copy takes no file names)."""
    from tldw_chatbook.Widgets.Library.library_skills_canvas import (
        skill_builtin_reset_confirm_copy,
    )

    head = 'Reset "character-creator" to the built-in? This deletes your copy, '
    assert skill_builtin_reset_confirm_copy(NAME, ("notes.md",)) == (
        head + "its saved edits, any unsaved changes and 1 file you added "
        "(notes.md), and cannot be undone."
    )
    assert skill_builtin_reset_confirm_copy(
        NAME, ("a.md", "b.md", "c.md", "d.md", "e.md")
    ) == (
        head + "its saved edits, any unsaved changes and 5 files you added "
        "(a.md, b.md, c.md and 2 more), and cannot be undone."
    )
    assert skill_builtin_reset_confirm_copy(NAME, builtin_off=True) == (
        head + "its saved edits and any unsaved changes, and cannot be undone. "
        "The built-in is turned off; turn it on to use it."
    )


def _record_notices(fake: SimpleNamespace) -> list[tuple[str, dict[str, Any]]]:
    notices: list[tuple[str, dict[str, Any]]] = []
    fake.app = SimpleNamespace(
        notify=lambda message, **k: notices.append((str(message), k))
    )
    return notices


def _reset_stand_in(
    *, delete_skill, pane, get_skill=None, app_config=None, **extra: Any
) -> SimpleNamespace:
    def still_a_copy(name, **_kwargs):
        return {"name": name, "overrides_builtin": True}

    values: dict[str, Any] = {
        "app_instance": SimpleNamespace(
            skills_scope_service=_service(
                delete_skill=delete_skill, get_skill=get_skill or still_a_copy
            ),
            app_config=app_config or {},
        ),
        "_run_library_service_call": _direct_call,
        "_library_skill_detail_request_is_current": lambda **k: True,
        "_sync_library_skill_lifecycle_actions": lambda: True,
        "_library_skill_mutation_in_flight": True,
        "_library_skill_builtin_reset_confirming": True,
        "query_one": lambda *a, **k: pane,
    }
    values.update(extra)
    return _controller_stand_in(**values)


def _recording_pane(order: list[Any]) -> SimpleNamespace:
    return SimpleNamespace(
        sync_builtin_reset=lambda confirming, focus=False: order.append(
            ("sync", confirming, focus)
        ),
        release_owned_focus=lambda: order.append("release"),
    )


def test_reset_deletes_the_copy_then_opens_the_builtin_preview():
    """AC#4 (reset half). RED on 5f89b829c1: AttributeError (no
    ``_reset_library_skill_to_builtin``)."""
    deletes: list[Any] = []
    order: list[Any] = []

    def delete_skill(*args, **kwargs):
        deletes.append((args, kwargs))
        return {"deleted": True}

    fake = _reset_stand_in(delete_skill=delete_skill, pane=_recording_pane(order))
    notices = _record_notices(fake)
    fake.builtin._open_library_skill_builtin_preview = lambda name: order.append(
        ("preview", name)
    )
    asyncio.run(fake.builtin._reset_library_skill_to_builtin(NAME, 4, 0))
    assert deletes == [((NAME,), {"mode": "local", "expected_version": 4})]
    assert "release" in order and ("preview", NAME) in order, order
    assert order.index("release") < order.index(("preview", NAME)), order
    assert "refresh" in fake.calls
    assert fake._library_skill_mutation_in_flight is False
    assert fake._library_skill_builtin_reset_confirming is False
    assert notices == [
        (
            '"character-creator" is the built-in again — your copy was deleted.',
            {"markup": False},
        )
    ]


@pytest.mark.parametrize(
    ("outcome", "notice"),
    [
        # Fix round 1 (M6): the curly apostrophe this controller uses.
        ("raises", ("Couldn’t reset this skill to the built-in.", {"severity": "error"})),
        # Fix round 1 (M1): the service's optimistic-lock refusal.
        (
            "conflict",
            (
                "This skill changed elsewhere — refresh and try again.",
                {"severity": "warning"},
            ),
        ),
        (
            "refuses",
            (
                "This skill changed elsewhere — refresh and try again.",
                {"severity": "warning"},
            ),
        ),
    ],
)
def test_reset_the_service_refuses_keeps_the_copy_open(outcome, notice):
    """A failed delete keeps the copy open, disarms the confirm with focus back
    on Reset to built-in…, and says why. RED on 5f89b829c1: AttributeError."""
    order: list[Any] = []

    def delete_skill(*args, **kwargs):
        if outcome == "raises":
            raise OSError("disk full")
        if outcome == "conflict":
            raise ValueError("local_skill_version_conflict:character-creator")
        return {"deleted": False}

    fake = _reset_stand_in(delete_skill=delete_skill, pane=_recording_pane(order))
    notices = _record_notices(fake)
    fake.builtin._open_library_skill_builtin_preview = lambda name: order.append(
        ("preview", name)
    )
    asyncio.run(fake.builtin._reset_library_skill_to_builtin(NAME, 4, 0))
    assert not [item for item in order if isinstance(item, tuple) and item[0] == "preview"]
    assert "release" not in order
    assert "refresh" not in fake.calls
    assert fake._library_skill_builtin_reset_confirming is False
    assert fake._library_skill_mutation_in_flight is False
    assert ("sync", False, True) in order, order
    assert notices == [notice]


@pytest.mark.parametrize("builtin_off", [False, True])
def test_reset_when_the_copy_is_already_gone_shows_the_builtin(builtin_off):
    """Fix round 1 (M1, M2): the copy was deleted elsewhere, so the service
    refuses the delete (the name now resolves to the read-only built-in).
    That is an honest success: the built-in opens and the notice says the
    copy was already deleted -- and, for a built-in left off, that it stays
    off. RED on 7515068caa: the error notice, the copy kept open."""
    order: list[Any] = []

    def delete_skill(*args, **kwargs):
        raise ValueError(
            "Built-in skills are read-only. Use Customize to make your own copy."
        )

    def get_skill(name, **kwargs):
        return {"name": name, "source": "builtin"}

    fake = _reset_stand_in(
        delete_skill=delete_skill,
        pane=_recording_pane(order),
        get_skill=get_skill,
        app_config={"skills": {"disabled_builtins": [NAME] if builtin_off else []}},
    )
    notices = _record_notices(fake)
    fake.builtin._open_library_skill_builtin_preview = lambda name: order.append(
        ("preview", name)
    )
    asyncio.run(fake.builtin._reset_library_skill_to_builtin(NAME, 4, 0))
    assert ("preview", NAME) in order and "refresh" in fake.calls
    assert fake._library_skill_mutation_in_flight is False
    expected = '"character-creator" is the built-in again — your copy was already deleted.'
    if builtin_off:
        expected += " The built-in is turned off; turn it on to use it."
    assert notices == [(expected, {"markup": False})]


def test_reset_of_a_copy_of_a_builtin_left_off_says_it_stays_off():
    """Fix round 1 (M2): Reset brings back a built-in that is turned off, so
    the notice says so. RED on 7515068caa: the plain notice."""
    order: list[Any] = []
    fake = _reset_stand_in(
        delete_skill=lambda *a, **k: {"deleted": True},
        pane=_recording_pane(order),
        app_config={"skills": {"disabled_builtins": [NAME]}},
    )
    notices = _record_notices(fake)
    fake.builtin._open_library_skill_builtin_preview = lambda name: order.append(
        ("preview", name)
    )
    asyncio.run(fake.builtin._reset_library_skill_to_builtin(NAME, 4, 0))
    assert notices == [
        (
            '"character-creator" is the built-in again — your copy was deleted. '
            "The built-in is turned off; turn it on to use it.",
            {"markup": False},
        )
    ]


def _reset_handler_stand_in(order: list[Any], **extra: Any) -> SimpleNamespace:
    fake = _controller_stand_in(
        _sync_library_skill_lifecycle_actions=lambda: order.append("lifecycle"),
        query_one=lambda *a, **k: _recording_pane(order),
    )
    values: dict[str, Any] = {
        "_selected_skill_name": NAME,
        "_library_skills_view": "editor",
        "_library_skill_editor_state": _overriding_copy(),
        "_library_skill_mutation_in_flight": False,
        "_library_skill_builtin_reset_confirming": True,
        "_library_skill_detail_generation": 7,
    }
    values.update(extra)
    for key, value in values.items():
        setattr(fake, key, value)
    return fake


def _press(button_id: str) -> SimpleNamespace:
    return SimpleNamespace(button=SimpleNamespace(id=button_id), stop=lambda: None)


def test_reset_confirm_runs_one_delete_of_the_open_copy():
    """Confirm on an armed overriding copy runs one worker in its own group,
    for the open copy's name, version and detail generation. RED on
    5f89b829c1: AttributeError (no handler)."""
    order: list[Any] = []
    started: list[Any] = []
    fake = _reset_handler_stand_in(order)

    async def _done() -> None:
        return None

    def record(name, version, generation):
        started.append((name, version, generation))
        return _done()

    fake.builtin._reset_library_skill_to_builtin = record
    fake.builtin.handle_library_skill_reset_builtin(
        _press("library-skill-reset-builtin-confirm")
    )
    assert started == [(NAME, 4, 7)]
    assert fake._library_skill_mutation_in_flight is True
    assert "lifecycle" in order
    assert (
        "worker",
        {"exclusive": True, "group": "library_skill_reset_builtin", "exit_on_error": False},
    ) in fake.calls
    # Never disabled or hidden while the delete runs (pre-flight P7).
    assert not [item for item in order if isinstance(item, tuple) and item[0] == "sync"]


@pytest.mark.parametrize(
    "case",
    ["plain user skill", "plugin-owned copy", "built-in preview", "create", "in flight"],
)
def test_reset_never_arms_or_deletes_anything_but_an_overriding_copy(case):
    """Data safety: Reset never touches a skill that does not replace a
    built-in, a built-in itself, or a copy whose reset is already running.
    RED on 5f89b829c1: AttributeError (no handler)."""
    from tldw_chatbook.Library.library_skills_state import build_skill_editor_state

    order: list[Any] = []
    extra: dict[str, Any] = {"_library_skill_builtin_reset_confirming": False}
    if case == "plain user skill":
        extra["_library_skill_editor_state"] = build_skill_editor_state(
            {"name": NAME, "version": 4}
        )
    elif case == "plugin-owned copy":
        extra["_library_skill_editor_state"] = _overriding_copy(plugin_owned=True)
    elif case == "built-in preview":
        extra["_library_skills_view"] = "preview"
        extra["_library_skill_editor_state"] = None
    elif case == "create":
        extra["_selected_skill_name"] = ""
    else:
        extra["_library_skill_mutation_in_flight"] = True
    fake = _reset_handler_stand_in(order, **extra)
    started: list[Any] = []
    fake.builtin._reset_library_skill_to_builtin = lambda *a: started.append(a)

    fake.builtin.handle_library_skill_reset_builtin(_press("library-skill-reset-builtin"))
    assert fake._library_skill_builtin_reset_confirming is False
    assert order == []
    fake._library_skill_builtin_reset_confirming = True  # even a stale armed flag
    fake.builtin.handle_library_skill_reset_builtin(
        _press("library-skill-reset-builtin-confirm")
    )
    assert started == []
    assert not [call for call in fake.calls if isinstance(call, tuple) and call[0] == "worker"]


def test_enabled_press_flips_the_value_the_pane_shows_when_none_is_recorded(monkeypatch):
    """Task 5 review Minor 3: the pane paints a preview with no ``enabled``
    key as on (``preview.get("enabled", True)``), so one press turns it off.
    RED on e325969fa2: the handler read the missing key as off and wrote on."""
    monkeypatch.setattr(lsbc, "_sync_library_canvas", lambda *a, **k: True)
    fake = _controller_stand_in(app_instance=SimpleNamespace(app_config={}))
    fake._library_skill_builtin_preview = {"name": NAME}
    targets: list[tuple[str, bool]] = []

    async def _done() -> None:
        return None

    def record(name, enabled):
        targets.append((name, enabled))
        return _done()

    fake.builtin._set_library_skill_builtin_enabled = record
    fake.builtin.handle_library_skill_builtin_enabled(_press("library-skill-builtin-enabled"))
    assert targets == [(NAME, False)]
    assert fake._library_skill_builtin_preview["enabled"] is False


def test_a_saved_copy_still_says_it_replaces_the_builtin(tmp_path):
    """Fix round 1 (I1): every response for a user copy of a built-in says it
    replaces the built-in -- a save's too, which is built from the raw index
    (``_load_index`` strips service-assigned keys). Derived from the name,
    never from the index. RED on 7515068caa: the update response had no
    ``overrides_builtin``, so the editor state lost it."""
    from tldw_chatbook.Library.library_skills_state import build_skill_editor_state
    from tldw_chatbook.Skills_Interop.local_skills_service import LocalSkillsService

    local = LocalSkillsService(
        store_dir=tmp_path / "store",
        trust_service=None,
        allow_untrusted_without_trust_service=True,
        policy_enforcer=None,
        builtin_disabled_loader=frozenset,
    )

    async def run() -> tuple[dict[str, Any], dict[str, Any]]:
        await local.seed_builtin_skills(names=[NAME])
        copy = await local.get_skill(NAME)
        saved = await local.update_skill(
            NAME, content=copy["content"] + "\nMore.\n", expected_version=copy["version"]
        )
        mine = await local.create_skill(name="mine", content="---\nname: mine\n---\nBody\n")
        return saved, mine

    saved, mine = asyncio.run(run())
    assert saved["version"] == 2 and saved["overrides_builtin"] is True
    assert build_skill_editor_state(saved).overrides_builtin is True
    assert not mine.get("overrides_builtin")


@pytest.mark.parametrize("confirming", [True, False])
def test_a_copy_composed_with_reset_armed_offers_no_save(confirming):
    """Review r1 M3: a copy with unsaved edits that recomposes while Reset is
    armed comes back with Save hidden, as the in-place arm hides it; with
    Reset not armed, Save shows. RED with the compose-time hold removed:
    Save shows beside the armed confirm."""

    async def run() -> bool:
        app = _StyledEditorApp(
            editor_state=_overriding_copy(),
            builtin_reset_confirming=confirming,
            dirty=True,
            reader_mode="edit",
        )
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            return app.query_one("#library-skill-save", Button).display

    assert asyncio.run(run()) is not confirming


def test_escape_is_claimed_only_while_the_reset_confirm_is_on_screen():
    """Fix round 1 (I1): the pane claims Escape only while the confirm row is
    mounted and shown, never from the armed flag alone, so a pane without
    that row never swallows Escape. RED on 7515068caa: the bare flag claimed
    it for a skill with no Reset row."""
    from tldw_chatbook.Library.library_skills_state import build_skill_editor_state

    async def claimed(state, confirming: bool) -> bool | None:
        app = _StyledEditorApp(editor_state=state, builtin_reset_confirming=confirming)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            pane = app.query_one(LibrarySkillWorkPane)
            return pane.check_action("cancel_builtin_reset", ())

    plain = build_skill_editor_state({"name": "mine", "content": "# Mine\n"})
    assert asyncio.run(claimed(_overriding_copy(), True)) is True
    assert asyncio.run(claimed(_overriding_copy(), False)) is False
    assert asyncio.run(claimed(plain, True)) is False


# --- TASK-34000.36 (L-28 part 2): Customize warns first -----------------------


@pytest.mark.parametrize(
    ("copy_needs_review", "expected"),
    [(True, True), (False, False), ("missing", True)],
    ids=["needs-review", "runnable", "missing-key-warns"],
)
def test_preview_says_customize_replaces_the_builtin_and_needs_review(
    copy_needs_review, expected
):
    """AC#3 (ruling R2): before any press, the preview says the copy replaces
    the built-in, and that it needs review unless the preview knows it will
    not; a missing answer warns. Painted whole at 80x24 under the app
    stylesheet. RED on 8e28b172af: ImportError for
    ``skill_builtin_customize_consequence`` (capability-absent)."""
    from textual.widgets import Static

    from tldw_chatbook.Widgets.Library.library_skills_canvas import (
        skill_builtin_customize_consequence,
    )

    extra = {} if copy_needs_review == "missing" else {"copy_needs_review": copy_needs_review}

    async def run() -> tuple[str, str]:
        app = _StyledPreviewApp(**extra)
        async with app.run_test(size=(80, 24)) as pilot:
            line = app.query_one("#library-skill-builtin-consequence", Static)
            for _ in range(200):
                if line.region.width > 0:
                    break
                await pilot.pause(0.01)
            region = line.region
            strips = list(app.screen._compositor.render_strips())
            painted = "\n".join(
                strips[y].crop(region.x, region.right).text
                for y in range(region.y, min(region.bottom, len(strips)))
            )
            return str(line.renderable), painted

    text, painted = asyncio.run(run())
    assert text == skill_builtin_customize_consequence(expected)
    assert " ".join(painted.split()) == skill_builtin_customize_consequence(expected)


def test_customize_consequence_copy_is_verbatim():
    """AC#3 copy (the brief's strings). RED on 8e28b172af: ImportError."""
    from tldw_chatbook.Widgets.Library.library_skills_canvas import (
        SKILL_BUILTIN_CUSTOMIZE_REPLACES_COPY,
        SKILL_BUILTIN_CUSTOMIZE_REVIEW_COPY,
        skill_builtin_customize_consequence,
    )

    assert SKILL_BUILTIN_CUSTOMIZE_REPLACES_COPY == (
        "Customize makes your own copy, which replaces this built-in until you reset it."
    )
    assert SKILL_BUILTIN_CUSTOMIZE_REVIEW_COPY == (
        "Your copy needs review before the assistant can use it."
    )
    assert skill_builtin_customize_consequence(False) == SKILL_BUILTIN_CUSTOMIZE_REPLACES_COPY
    assert skill_builtin_customize_consequence(True) == (
        f"{SKILL_BUILTIN_CUSTOMIZE_REPLACES_COPY} {SKILL_BUILTIN_CUSTOMIZE_REVIEW_COPY}"
    )


class _TrustServiceRaises:
    """A local service whose ``trust_service`` property fails to build it."""

    allow_untrusted_without_trust_service = True

    @property
    def trust_service(self) -> Any:
        raise RuntimeError("keyring locked")


@pytest.mark.parametrize(
    ("scope_service", "needs_review"),
    [
        (SimpleNamespace(), True),
        (SimpleNamespace(local_service=None), True),
        (
            SimpleNamespace(
                local_service=SimpleNamespace(
                    trust_service=None, allow_untrusted_without_trust_service=True
                )
            ),
            False,
        ),
        (
            SimpleNamespace(
                local_service=SimpleNamespace(
                    trust_service=None, allow_untrusted_without_trust_service=False
                )
            ),
            True,
        ),
        (
            SimpleNamespace(
                local_service=SimpleNamespace(
                    trust_service=object(), allow_untrusted_without_trust_service=True
                )
            ),
            True,
        ),
        (SimpleNamespace(local_service=_TrustServiceRaises()), True),
    ],
    ids=[
        "no-local-service",
        "local-service-none",
        "compat-runnable",
        "no-trust-no-escape-hatch",
        "trust-service",
        "trust-service-raises",
    ],
)
def test_builtin_copy_needs_review_follows_the_services_trust_rule(
    scope_service, needs_review
):
    """Ruling R2: a new copy is runnable only with no trust service and the
    escape hatch on (``LocalSkillsService._trust_fields_for_record``); any
    doubt warns. RED on 8e28b172af: ImportError (capability-absent)."""
    from tldw_chatbook.UI.Library_Modules.library_skills_builtin_controller import (
        builtin_copy_needs_review,
    )

    assert builtin_copy_needs_review(scope_service) is needs_review


# --- TASK-34000.36 L-28 part 2, fix round 1 ----------------------------------


def _customize_stand_in(*, seed_builtin_skills, get_skill) -> SimpleNamespace:
    fake = _controller_stand_in(
        app_instance=SimpleNamespace(
            skills_scope_service=_service(
                seed_builtin_skills=seed_builtin_skills, get_skill=get_skill
            )
        ),
        _run_library_service_call=_direct_call,
    )
    fake._library_skills_view = "preview"
    return fake


def test_customize_whose_write_fails_opens_nothing():
    """Review Minor 1 (guard): the seed itself raised, so nothing was copied:
    nothing opens, nothing refreshes, the preview stays, and the toast says
    the copy failed."""

    async def seed_builtin_skills(**kwargs):
        raise OSError("disk full")

    async def get_skill(name, **kwargs):
        return {"name": name}

    fake = _customize_stand_in(seed_builtin_skills=seed_builtin_skills, get_skill=get_skill)
    _record_copy_opens(fake)
    notices = _record_notices(fake)
    _run_customize(fake)
    assert notices == [("Couldn’t copy this built-in skill.", {"severity": "error"})]
    assert not [c for c in fake.calls if isinstance(c, tuple) and c[0] == "open"]
    assert "refresh" not in fake.calls
    assert fake._library_skills_view == "preview"


def test_customize_whose_copy_cannot_be_read_back_says_it_was_made():
    """Review Minor 5: the copy was made but reading it back failed. The toast
    says it was copied and the list refreshes to show it; nothing opens. RED
    on f2138a1026: "Couldn’t copy this built-in skill." and no refresh."""

    async def seed_builtin_skills(**kwargs):
        return {"seeded": [NAME], "count": 1}

    async def get_skill(name, **kwargs):
        raise OSError("index busy")

    fake = _customize_stand_in(seed_builtin_skills=seed_builtin_skills, get_skill=get_skill)
    _record_copy_opens(fake)
    notices = _record_notices(fake)
    _run_customize(fake)
    assert notices == [
        (
            "Copied to your skills, but your copy couldn’t be opened — the list "
            "will refresh to show it.",
            {"severity": "warning"},
        )
    ]
    assert "refresh" in fake.calls
    assert not [c for c in fake.calls if isinstance(c, tuple) and c[0] == "open"]


@pytest.mark.parametrize("blocked", [False, True])
def test_customize_vetoed_by_unsaved_edits_says_the_copy_was_made(blocked):
    """Review Minor 4: unsaved edits in another skill veto the open, so the
    toast must not read as if the copy were open: it says the copy was made
    and how to open it. RED on f2138a1026: "Copied to your skills — edit your
    copy." after a veto."""

    async def seed_builtin_skills(**kwargs):
        return {"seeded": [NAME], "count": 1}

    async def get_skill(name, **kwargs):
        return {"name": name, "trust_blocked": blocked}

    fake = _customize_stand_in(seed_builtin_skills=seed_builtin_skills, get_skill=get_skill)
    _record_copy_opens(fake, opened=False)
    notices = _record_notices(fake)
    _run_customize(fake)
    expected = "Your copy was made — pick it from the Skills list to open it."
    if blocked:
        expected += " It needs review before the assistant can use it."
    assert notices == [(expected, {"markup": False})]
    assert ("open", NAME, "trust" if blocked else "edit") in fake.calls


@pytest.mark.parametrize("moved_on", ["generation", "rail"])
def test_customize_after_you_moved_on_opens_nothing_and_says_how_to_open_it(moved_on):
    """Review r1 I1: the user left the built-in's preview while the copy was
    made -- opened something else (a new detail generation) or switched rail
    rows (which keeps the preview's fields). Nothing opens, the list
    refreshes, and the toast says how to open the copy, never "edit your
    copy". RED with the guard removed: "Copied to your skills — edit your
    copy." in both arms; with only the rail-row check removed, the rail arm."""

    async def seed_builtin_skills(**kwargs):
        return {"seeded": [NAME], "count": 1}

    async def get_skill(name, **kwargs):
        return {"name": name, "trust_blocked": False}

    fake = _customize_stand_in(seed_builtin_skills=seed_builtin_skills, get_skill=get_skill)
    _record_copy_opens(fake)
    notices = _record_notices(fake)
    if moved_on == "rail":
        fake.app_instance.skills_scope_service.seed_builtin_skills = _leave_for_notes(
            fake, seed_builtin_skills
        )
    _run_customize(fake, moved_on=moved_on == "generation")
    assert notices == [
        ("Your copy was made — pick it from the Skills list to open it.", {"markup": False})
    ]
    assert not [c for c in fake.calls if isinstance(c, tuple) and c[0] == "open"]
    assert "refresh" in fake.calls


def _leave_for_notes(fake, seed):
    """Wrap ``seed`` so the user switches to Notes while the copy is made."""

    async def leaving(**kwargs):
        fake._library_selected_row_id = "browse-notes"
        return await seed(**kwargs)

    return leaving


def test_customize_never_writes_into_an_unindexed_folder_of_the_same_name(tmp_path):
    """Review risk 1 (data loss): a folder of the built-in's name that the
    index does not list is the user's, so Customize (and the blanket seed)
    skip it and write nothing. RED on f2138a1026: ``seeded`` lists the name
    and the user's ``SKILL.md`` is replaced by the built-in's."""
    from tldw_chatbook.Skills_Interop.local_skills_service import LocalSkillsService

    svc = LocalSkillsService(
        store_dir=tmp_path / "store",
        trust_service=None,
        allow_untrusted_without_trust_service=True,
        policy_enforcer=None,
        builtin_disabled_loader=lambda: frozenset(),
    )
    folder = svc.skills_dir / NAME
    folder.mkdir(parents=True)
    mine = b"---\nname: character-creator\n---\n# USER'S OWN WORK\n"
    notes = b"my notes\n"
    (folder / "SKILL.md").write_bytes(mine)
    (folder / "notes.md").write_bytes(notes)
    assert NAME not in svc._load_index()

    async def run():
        named = await svc.seed_builtin_skills(names=[NAME])
        blanket = await svc.seed_builtin_skills()
        return named, blanket, await svc.get_skill(NAME, include_disabled_builtins=True)

    named, blanket, resolved = asyncio.run(run())
    assert named == {"seeded": [], "count": 0}
    assert NAME not in blanket["seeded"]
    assert (folder / "SKILL.md").read_bytes() == mine
    assert (folder / "notes.md").read_bytes() == notes
    assert sorted(p.name for p in folder.iterdir()) == ["SKILL.md", "notes.md"]
    assert NAME not in svc._load_index()
    assert (resolved["source"], resolved["trust_status"]) == ("builtin", "builtin")


def test_customize_skips_a_dangling_symlink_of_the_same_name(tmp_path):
    """Task 7 re-review nit (final-review round): a dangling symlink named
    like the built-in is the user's too. ``exists()`` is False for it, so the
    guard also asks ``is_symlink()``: nothing is seeded or raised, the link
    is left as it was, and Customize gives the same-name notice (its
    nothing-copied arm) instead of "Couldn't copy this built-in skill."

    RED on ce4bcc0b0c: the import's ``mkdir`` raises ``FileExistsError``.
    """
    from tldw_chatbook.Skills_Interop.local_skills_service import LocalSkillsService

    svc = LocalSkillsService(
        store_dir=tmp_path / "store",
        trust_service=None,
        allow_untrusted_without_trust_service=True,
        policy_enforcer=None,
        builtin_disabled_loader=lambda: frozenset(),
    )
    svc.skills_dir.mkdir(parents=True, exist_ok=True)
    link = svc.skills_dir / NAME
    link.symlink_to(tmp_path / "gone")  # dangling
    assert link.is_symlink() and not link.exists()

    named = asyncio.run(svc.seed_builtin_skills(names=[NAME]))
    assert named == {"seeded": [], "count": 0}
    assert link.is_symlink() and not link.exists()
    assert not (tmp_path / "gone").exists()
    assert NAME not in svc._load_index()
