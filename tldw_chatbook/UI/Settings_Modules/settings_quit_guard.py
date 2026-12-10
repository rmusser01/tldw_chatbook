"""Ask before leaving or quitting Settings drops unsaved work (TASK-33007).

``SettingsScreen.confirm_quit`` asks here once: staged drafts in any category
and what the showing pane alone holds (below) are named in one prompt, whose
Keep editing changes nothing and whose Discard and quit also undoes a theme
Try. A theme edit alone gets the editor's own prompt, with Save. Ctrl+Q with
"1 unsaved" used to quit at once and lose a draft (capture finding 22).

Leaving Settings keeps its drafts in ``app.screen_state_store`` until the
next visit (ruling C-N1). While Settings is not open, ``KeptSettingsDraft``
stands in for it in the quit walk (``quit_confirmation_screens``) and asks
the same question; Keep editing goes back to Settings, where the draft is.

Some edits no draft holds: leaving their pane drops them (TASK-43118,
``DROPPED_ON_LEAVE``). The owner, 2026-11-30: quitting and a category switch
ask first. A screen switch drops them too (measured), so it asks as well, and
also for a workspace pick, which a category switch keeps. One prompt per
leave, Stay first; Save only in the theme's prompt, where one press saves.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from textual.css.query import QueryError
from textual.widgets import Checkbox, Input
from textual.worker import WorkerCancelled, WorkerFailed

from ...Constants import TAB_SETTINGS
from ...Widgets.confirmation_dialog import (
    ConfirmationDialog,
    QUIT_CANCELLED_NOTICE,
    await_quit_prompt,
    confirm_quit_discarding_edits,
)
from ...Widgets.settings_theme_editor import (
    SettingsThemeEditor,
    ThemeLeaveModal,
    refused_colours_text,
)
from ..Navigation.main_navigation import NavigateToScreen
from ...state.settings_config_models import SettingsCategoryId

if TYPE_CHECKING:
    from ..Screens.settings_screen import SettingsScreen

#: The snapshot key ``SettingsScreen.save_state`` names its unsaved
#: categories under, for ``kept_settings_draft``.
KEPT_UNSAVED_TITLES = "unsaved_titles"
#: Unsaved Prompt-cache snapshot preferences, kept as the (loaded, raw) pair
#: so Save still refuses a value changed elsewhere since (ruling cf3r1-N1).
KEPT_SNAPSHOT_PREFERENCES = "snapshot_preferences"

#: What leaving each of these panes drops: edits no draft holds, so they live
#: only in the pane (TASK-43118). A Settings leave names them as
#: "<category> (<what>)".
DROPPED_ON_LEAVE = {
    SettingsCategoryId.DREAMS: "a model, region or topic not saved with Enter or Add",
    SettingsCategoryId.AGENTS: "an agent definition, routing or review team not saved",
    SettingsCategoryId.WORKSPACES: "workspace fields not applied",
    SettingsCategoryId.CONSOLE_BEHAVIOR: "Exchange capture choices not applied",
    SettingsCategoryId.THEME: "theme edits not saved",
}
#: A persona or Tool Profile picked for a workspace lives on the screen: a
#: category switch keeps it, leaving Settings drops it (measured).
WORKSPACE_PICK = "a persona or Tool Profile picked and not applied"
#: Writes whose landing makes their edit saved, so a leave or quit waits for
#: them rather than asking about (or keeping) a value being saved.
_SETTLING_SAVES = frozenset(
    {
        "settings-snapshot-save",
        "settings-dreams-provider",
        "settings-dreams-model",
        "settings-dreams-region",
        "settings-dreams-topic-write",
    }
)

#: One edit a leave drops: (category, its rail title, what is lost).
Loss = tuple[SettingsCategoryId, str, str]
#: A message on its way reads unknown for a turn: a leave waits this many
#: turns of this long for the pane's answer to settle.
_SETTLE_TURNS = 20
_SETTLE_SECONDS = 0.05


async def saves_settled(screen: SettingsScreen) -> bool:
    """Wait for a save that is still writing; False when the leave must stay.

    The screen notes a snapshot preference or a Dreams value as saved only
    once its write returns, so a leave or quit that did not wait kept (or
    asked about) a value being saved, and the unmount cancelled the save's
    report. A theme Save is waited for too (review M-4).

    Args:
        screen: The Settings screen being left.

    Returns:
        False when a theme Save left the edits unsaved: it was refused or
        failed (it said why) or waits on its overwrite confirmation, so the
        leave stays without another prompt. True otherwise.
    """
    for worker in list(screen.workers):
        if worker.node is screen and worker.group in _SETTLING_SAVES:
            try:
                await worker.wait()
            except (WorkerCancelled, WorkerFailed):
                pass  # the save said why; its edit stays unsaved
    editor = _theme_editor(screen)
    if editor is not None and editor.save_in_flight:
        await editor.save_settled()
        return not editor.is_modified
    return True


def keep_snapshot_preferences(screen: SettingsScreen, state: dict) -> None:
    """Keep unsaved Prompt-cache snapshot preferences in ``state``.

    The fields are read first: a value typed just before leaving may not
    have reached the screen yet.

    Args:
        screen: The Settings screen being left.
        state: Its ``save_state`` snapshot.
    """
    try:
        screen._snapshot_preferences_raw = (
            screen.query_one("#settings-snapshot-enabled", Checkbox).value,
            screen.query_one("#settings-snapshot-keep", Input).value,
        )
    except QueryError:  # the card is not open
        pass
    if screen._snapshot_preferences_dirty():
        state[KEPT_SNAPSHOT_PREFERENCES] = (
            screen._snapshot_preferences_loaded,
            screen._snapshot_preferences_raw,
        )


def restore_snapshot_preferences(screen: SettingsScreen, state: dict) -> None:
    """Put kept snapshot preferences back; the card then skips its reload.

    Args:
        screen: The fresh Settings screen.
        state: The snapshot ``keep_snapshot_preferences`` wrote to.
    """
    from ...LLM_Management.snapshot_settings import SnapshotPreferences

    kept = state.get(KEPT_SNAPSHOT_PREFERENCES)
    if not isinstance(kept, tuple) or len(kept) != 2:
        return
    loaded, raw = kept
    if (
        isinstance(loaded, SnapshotPreferences)
        and isinstance(raw, tuple)
        and len(raw) == 2
        and type(raw[0]) is bool
        and isinstance(raw[1], str)
    ):
        screen._snapshot_preferences_loaded = loaded
        screen._snapshot_preferences_raw = raw


def unsaved_settings_titles(screen: SettingsScreen) -> list[str]:
    """Name every category with unsaved changes, Theme aside.

    Theme is left out: its editor's edits are what the showing pane holds
    (``leave_losses``), and leaving Settings never keeps a theme edit.

    Args:
        screen: The Settings screen holding the drafts.

    Returns:
        The categories' titles, in rail order.
    """
    return [
        summary.title
        for summary in screen._category_summaries()
        if summary.category is not SettingsCategoryId.THEME
        and screen._category_has_unsaved_changes(summary.category)
    ]


def pane_answer(screen: SettingsScreen) -> bool | None:
    """Whether the showing pane holds an edit that leaving it drops.

    Read through the backup check's own pane check (``unsaved_state``), so
    the guard and the check agree (TASK-43118).

    Args:
        screen: The Settings screen being left.

    Returns:
        True or False; None when the check cannot answer, which a leave
        waits out and then asks about (``_settled_losses``).
    """
    from .unsaved_state import PANES, pane_dirty

    category = screen._active_category_id()
    if category not in DROPPED_ON_LEAVE:
        return False
    try:
        return pane_dirty(screen, PANES[category])
    except Exception:  # noqa: BLE001 - unknown, as the backup check refuses
        return None


def pane_holds_typed_edits(screen: SettingsScreen) -> bool:
    """Whether the showing pane's fields differ from their build, landed or not.

    A rebuild drops them; Workspaces' rebuild on resume asks this first.

    Args:
        screen: The Settings screen.

    Returns:
        True when they differ, or when the check cannot say (keep what is on
        screen); False when every field shows what it was built with.
    """
    from .unsaved_state import PANES, pane_dirty

    try:
        return pane_dirty(screen, PANES[screen._active_category_id()], delivered=False)
    except Exception:  # noqa: BLE001 - unknown: keep what is on screen
        return True


def leave_losses(
    screen: SettingsScreen, *, leaving_settings: bool, pane_dropped: bool
) -> list[Loss]:
    """What leaving drops that no draft keeps (TASK-43118).

    Args:
        screen: The Settings screen being left.
        leaving_settings: Quitting or a screen switch, which also drop a
            workspace pick; False for a category switch, which keeps it.
        pane_dropped: ``pane_answer`` is not False: the showing pane holds
            an edit, or cannot say it holds none.

    Returns:
        Each loss, the showing pane's first.
    """
    losses: list[Loss] = []
    category = screen._active_category_id()
    what = DROPPED_ON_LEAVE.get(category)
    if what is not None:
        if pane_dropped:
            editor = _theme_editor(screen) if category is SettingsCategoryId.THEME else None
            if editor is not None and (refused := editor.refused_colours()):
                what = refused_colours_text(refused)
            losses.append((category, screen._active_summary().title, what))
    if leaving_settings and screen._settings_workspace_assistant_pending is not None:
        title = next(
            summary.title
            for summary in screen._category_summaries()
            if summary.category is SettingsCategoryId.WORKSPACES
        )
        # One entry per category: the showing pane's, when it is Workspaces.
        if losses and losses[0][0] is SettingsCategoryId.WORKSPACES:
            losses[0] = (losses[0][0], title, f"{losses[0][2]}, and {WORKSPACE_PICK}")
        else:
            losses.append((SettingsCategoryId.WORKSPACES, title, WORKSPACE_PICK))
    return losses


async def _settled_losses(
    screen: SettingsScreen, *, leaving_settings: bool
) -> list[Loss]:
    """``leave_losses`` once the pane's messages have landed.

    An edit on its way to the screen, and this leave's own worker, read
    unknown for a turn; that is no reason to ask. An answer still unknown
    after ``_SETTLE_TURNS`` is asked about, never dropped silently.

    Args:
        screen: The Settings screen being left.
        leaving_settings: As ``leave_losses``.

    Returns:
        What the leave drops, as ``leave_losses`` names it.
    """
    for _turn in range(_SETTLE_TURNS):
        answer = pane_answer(screen)
        if answer is not None:
            break
        await asyncio.sleep(_SETTLE_SECONDS)
    return leave_losses(
        screen, leaving_settings=leaving_settings, pane_dropped=answer is not False
    )


def _theme_editor(screen: SettingsScreen) -> SettingsThemeEditor | None:
    try:
        return screen.query_one("#settings-theme-editor", SettingsThemeEditor)
    except QueryError:
        return None


def _theme_alone(screen: SettingsScreen, losses: list[Loss]) -> bool:
    """Whether the theme editor's own prompt (with Save) can ask about these."""
    if [category for category, *_ in losses] != [SettingsCategoryId.THEME]:
        return False
    if not screen._theme_editor_shown():
        return False
    editor = _theme_editor(screen)
    return editor is not None and (
        editor.is_modified or bool(editor.refused_colours())
    )


def _prompt_open(screen: SettingsScreen) -> bool:
    """One leave prompt at a time: one already asks about these edits."""
    return (
        screen._category_leave_in_progress
        or screen._speech_tts_leave_in_progress
        or isinstance(screen.app.screen, ThemeLeaveModal)
    )


def _undo_theme_try(screen: SettingsScreen) -> None:
    """TASK-33060: a Discard undoes the editor's Try before the leave."""
    if (editor := _theme_editor(screen)) is not None:
        editor.discard_try()


async def _ask_theme_leave_or_quit(screen: SettingsScreen, *, quitting: bool) -> bool:
    """The theme editor's Stay / Discard / Save prompt.

    Save is not offered while a colour is refused: it cannot keep it.

    Args:
        screen: The Settings screen showing the theme editor.
        quitting: The quit flow asks; a prompt that vanished then says so.

    Returns:
        True to leave (saved, or discarded with the Try undone); False to
        stay, including a Save that did not write and a prompt that vanished.
    """
    editor = _theme_editor(screen)
    choice = await await_quit_prompt(
        screen.app,
        ThemeLeaveModal(editor.refused_colours()),
        no_answer="cancel",
        vanished_notice=QUIT_CANCELLED_NOTICE if quitting else None,
    )
    if not editor.is_attached:
        return False
    if choice == "save":
        await editor.save_theme()
        return not editor.is_modified and not editor.refused_colours()
    if choice != "discard":
        # Stay -- and fail closed: a prompt closed with no answer keeps the
        # edits rather than dropping them (TASK-33622.10 review).
        return False
    editor.discard_try()
    return True


async def _ask_to_quit_discarding(owner: Any, names: list[str]) -> bool:
    return await confirm_quit_discarding_edits(
        owner,
        f"These Settings have unsaved changes: {', '.join(names)}.\n\n"
        "Keep editing to save them, or discard them and quit.",
        title="Quit and discard unsaved Settings changes?",
    )


async def confirm_settings_quit(screen: SettingsScreen) -> bool:
    """Ask once before a quit drops unsaved Settings work.

    Staged drafts in any category and what leaving drops (``leave_losses``)
    are named in one prompt; a theme edit alone gets the editor's own. Must
    run inside a worker; the app's quit flow is one.

    Args:
        screen: The Settings screen holding the work.

    Returns:
        True when nothing is unsaved or the user chose to discard; False to
        stay, including when the prompt vanished, a leave prompt is already
        open, or a theme Save in flight left its edits unsaved.
    """
    if _prompt_open(screen):
        return False
    screen._category_leave_in_progress = True
    try:
        if not await saves_settled(screen):
            return False
        names = unsaved_settings_titles(screen)
        losses = await _settled_losses(screen, leaving_settings=True)
        if not names and _theme_alone(screen, losses):
            return await _ask_theme_leave_or_quit(screen, quitting=True)
        for _category, title, what in losses:
            if title in names:
                names[names.index(title)] = f"{title} (staged changes, and {what})"
            else:
                names.append(f"{title} ({what})")
        if not names:
            return True
        if not await _ask_to_quit_discarding(screen, names):
            return False
    finally:
        screen._category_leave_in_progress = False
    _undo_theme_try(screen)
    return True


async def _ask_before_leaving(screen: SettingsScreen, *, leaving_settings: bool) -> bool:
    """One prompt for what a category or screen switch drops.

    Args:
        screen: The Settings screen being left.
        leaving_settings: A screen switch (also a workspace pick) rather than
            a category switch.

    Returns:
        True to leave (nothing to lose, saved, or discarded); False to stay,
        including a prompt that vanished or a theme Save that did not write.
    """
    if not await saves_settled(screen):
        return False
    losses = await _settled_losses(screen, leaving_settings=leaving_settings)
    if not losses:
        return True
    if _theme_alone(screen, losses):
        return await _ask_theme_leave_or_quit(screen, quitting=False)
    where = "Settings" if leaving_settings else losses[0][1]
    prompt = ConfirmationDialog(
        title=f"Leave {where} and discard unsaved changes?",
        message="\n".join(f"{title}: {what}." for _category, title, what in losses)
        + "\n\nLeaving drops this. Stay to keep it, or discard it.",
        confirm_label="Discard",
        cancel_label="Stay",
    )
    answer = await await_quit_prompt(
        screen.app, prompt, no_answer=False, vanished_notice=None
    )
    if answer is not True:
        return False
    _undo_theme_try(screen)
    return True


async def confirm_settings_leave(screen: SettingsScreen) -> bool:
    """Ask before a screen switch drops what no draft keeps.

    Drafts are kept for the next visit; the edits ``leave_losses`` names
    are not. Must run inside a worker; the app's navigation is one.

    Args:
        screen: The Settings screen being left.

    Returns:
        True to let the navigation proceed; False to stay (Stay, a prompt
        that vanished, one already open, or a theme Save that did not write).
    """
    if _prompt_open(screen):
        return False
    screen._category_leave_in_progress = True
    try:
        return await _ask_before_leaving(screen, leaving_settings=True)
    finally:
        screen._category_leave_in_progress = False


def start_category_leave(
    screen: SettingsScreen, category_value: str, restore_focus: bool
) -> None:
    """Start the category-leave prompt worker without leaking the in-progress flag."""
    if _prompt_open(screen):
        return
    screen._category_leave_in_progress = True
    try:
        screen.run_worker(
            confirm_category_leave(screen, category_value, restore_focus),
            group="settings-category-leave",
            exclusive=True,
            exit_on_error=False,
        )
    except Exception:
        screen._category_leave_in_progress = False
        raise


def start_theme_back(
    screen: SettingsScreen, pane: Any, editor: SettingsThemeEditor
) -> None:
    """Start the theme Back leave prompt worker under the shared prompt latch."""
    if _prompt_open(screen):
        return
    screen._category_leave_in_progress = True
    try:
        screen.run_worker(
            confirm_theme_back(screen, pane, editor),
            group="settings-theme-back",
            exclusive=True,
            exit_on_error=False,
        )
    except Exception:
        screen._category_leave_in_progress = False
        raise


async def confirm_theme_back(
    screen: SettingsScreen, pane: Any, editor: SettingsThemeEditor
) -> None:
    """Ask Stay / Discard / Save before returning from the Theme editor to picker."""
    try:
        choice = await await_quit_prompt(
            screen.app,
            ThemeLeaveModal(editor.refused_colours()),
            no_answer="cancel",
        )
        if not editor.is_attached or not pane.is_attached:
            return
        if choice not in ("save", "discard"):
            return  # Stay, or closed with no answer: keep the edits
        if choice == "save":
            await editor.save_theme()
            if not editor.is_attached or not pane.is_attached:
                return
            if editor.is_modified or editor.refused_colours():
                return  # refused name/colour or pending overwrite confirmation: stay
        else:
            # show_picker below undoes the Try (TASK-33060, review I-1).
            editor.is_modified = False
            screen.theme_editor_modified = False
            screen._refresh_theme_modified_widgets()
        pane.show_picker()
    finally:
        screen._category_leave_in_progress = False


async def confirm_category_leave(
    screen: SettingsScreen, category_value: str, restore_focus: bool
) -> None:
    """Ask before a category switch drops the showing pane's edits.

    The screen's worker, started by ``start_category_leave`` with
    ``_category_leave_in_progress`` set; switches once they are saved or
    discarded.

    Args:
        screen: The Settings screen.
        category_value: The category being switched to.
        restore_focus: Passed on to ``_select_category``.
    """
    try:
        if await _ask_before_leaving(screen, leaving_settings=False):
            if screen.is_attached:
                screen._category_leave_bypass = True
                screen._select_category(category_value, restore_focus=restore_focus)
    finally:
        screen._category_leave_bypass = False
        screen._category_leave_in_progress = False


class KeptSettingsDraft:
    """Settings' place in the quit walk while its draft is only kept."""

    def __init__(self, app: Any, names: list[str]) -> None:
        self.app = app
        self._names = names

    async def confirm_quit(self) -> bool:
        """Ask as Settings would; Keep editing goes back to Settings.

        Not from under a modal: navigating dismisses every modal with None,
        past its own close guard, so there the user stays in the modal. A
        prompt that vanished (only possible under a modal) stays too.

        Returns:
            True when the user chose Discard and quit; False to stay.
        """
        under_modal = getattr(self.app.screen, "is_modal", False)
        if await _ask_to_quit_discarding(self, self._names):
            return True
        if not under_modal and not getattr(self.app.screen, "is_modal", False):
            self.app.post_message(NavigateToScreen(TAB_SETTINGS))
        return False


def kept_settings_draft(app: Any, screens: list[Any]) -> KeptSettingsDraft | None:
    """Return a stand-in for Settings when a kept draft has unsaved changes.

    Args:
        app: The running app.
        screens: The screens the quit walk already asks.

    Returns:
        None while Settings is among ``screens`` (its own ``confirm_quit``
        asks about the live drafts; the store may still hold the snapshot
        it opened from), when the app keeps no Settings snapshot for the
        current runtime, or when that snapshot has nothing unsaved.
    """
    if any(getattr(screen, "screen_name", None) == TAB_SETTINGS for screen in screens):
        return None
    store = getattr(app, "screen_state_store", None)
    identity = getattr(app, "_current_runtime_identity", None)
    if store is None or not callable(identity):
        return None
    snapshot = store.restore(TAB_SETTINGS, identity()) or {}
    names = snapshot.get(KEPT_UNSAVED_TITLES)
    if not isinstance(names, list) or not names:
        return None
    return KeptSettingsDraft(app, names)
