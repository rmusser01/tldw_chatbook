"""Built-in skills in Library ▸ Skills: preview, Customize, Enabled, Reset.

TASK-32954 (spec §3.5). Split out of ``LibrarySkillsController`` so that
controller does not grow (ruling R14). This controller keeps no state of its
own: the preview lives in ``LibrarySkillsState.builtin_preview`` and every
shared binding (worker runner, service-call boundary, detail generation,
editor reset, canvas sync) is read through the owning skills controller.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Mapping
from typing import Any

from loguru import logger
from textual.css.query import NoMatches, QueryError
from textual.widgets import Button

from ...config import save_setting_to_cli_config
from ...Library.library_shell_state import LIBRARY_ROW_BROWSE_SKILLS
from ...Library.library_skills_state import classify_skill_save_error
from ...Skills_Interop.builtin_skills import (
    BUILTIN_SKILL_DIGESTS,
    disabled_builtins_from_config,
)
from ...Skills_Interop.local_skills_service import LocalSkillsService
from ...Widgets.Library.library_skill_work_pane import LibrarySkillWorkPane
from ...Widgets.Library.library_skills_canvas import SKILL_RESET_BUILTIN_OFF_CLAUSE
from .canvas_sync import _sync_library_canvas

#: Serializes ``[skills] disabled_builtins`` writes (TASK-32954).
_DISABLED_BUILTINS_SAVE_LOCK = threading.Lock()


def builtin_copy_needs_review(scope_service: Any) -> bool:
    """Whether a Customize copy would need review before the assistant uses it.

    TASK-34000.36 L-28 (ruling R2). Mirrors the rule
    ``LocalSkillsService._trust_fields_for_record`` applies to a user skill:
    with no trust service, the copy is trusted only when the
    ``allow_untrusted_without_trust_service`` escape hatch is on; with a
    trust service, a new copy is not in its manifest yet. The escape hatch is
    read first, so with it off (the shipped app) the trust service is never
    built here. Run it off the event loop: reading ``trust_service`` may
    build the trust service.

    Args:
        scope_service: The app's skills scope service.

    Returns:
        ``False`` only when the copy is known to be runnable; ``True`` on any
        doubt (no local service, or a trust service that fails to build).
    """
    local = getattr(scope_service, "local_service", None)
    if local is None or not getattr(local, "allow_untrusted_without_trust_service", False):
        return True
    try:
        return local.trust_service is not None
    except Exception:  # noqa: BLE001 -- doubt warns (ruling R2)
        return True


class LibrarySkillsBuiltinController:
    """Own the built-in preview, Customize, Enabled, and Reset to built-in.

    Args:
        skills: The owning ``LibrarySkillsController``; its state properties
            and framework bindings are read and written through it.
    """

    def __init__(self, skills: Any) -> None:
        self._skills = skills

    def preview_work_pane_values(self, values: dict[str, Any]) -> dict[str, Any]:
        """Work-pane values while a built-in is open: read-only, never the editor."""
        s = self._skills
        preview = s._library_skill_builtin_preview
        if preview is None:
            values["mode"] = "loading"
            values["detail_notice"] = s._library_skill_detail_error or "Loading skill…"
        else:
            values["mode"] = "preview"
            values["builtin_preview"] = preview
        return values

    def _open_library_skill_builtin_preview(self, skill_name: str) -> None:
        """Open a built-in skill read-only in the Work pane.

        The editor (dirty tracking, Save/Discard vetoes, trust review) has no
        read-only mode, so a built-in row never reaches it.
        """
        s = self._skills
        s._reset_library_skill_editor_state()
        s._selected_skill_name = skill_name
        s._library_selected_row_id = LIBRARY_ROW_BROWSE_SKILLS
        s._library_skills_view = "preview"
        s.run_worker(
            self._refresh_library_skill_builtin_preview(
                skill_name, s._claim_library_skill_detail_generation()
            ),
            exclusive=True,
            group="library_skill_detail",
        )
        _sync_library_canvas(s, "skills")

    def _library_skill_preview_is_current(self, skill_name: str, generation: int) -> bool:
        s = self._skills
        return bool(
            generation == s._library_skill_detail_generation
            and skill_name == s._selected_skill_name
            and s._library_skills_view == "preview"
        )

    async def _refresh_library_skill_builtin_preview(
        self, skill_name: str, generation: int
    ) -> None:
        """Fetch the built-in's content and render the read-only preview."""
        s = self._skills
        service = getattr(s.app_instance, "skills_scope_service", None)
        detail: Any = None
        needs_review = True  # ruling R2: doubt warns
        try:
            detail = await s._run_library_service_call(
                service.get_skill,
                skill_name,
                mode="local",
                include_disabled_builtins=True,
                isolate_in_worker=True,
            )
            needs_review = await s._run_library_service_call(
                builtin_copy_needs_review, service, isolate_in_worker=True
            )
        except Exception:  # noqa: BLE001 -- UI boundary: failure becomes a notice
            logger.opt(exception=True).warning("Failed to load a built-in skill preview.")
        if not self._library_skill_preview_is_current(skill_name, generation):
            return
        s._library_skill_detail_loading = False
        if not isinstance(detail, Mapping):
            s._library_skill_detail_error = "Couldn’t load this built-in skill."
        else:
            _front, body = LocalSkillsService._parse_front_matter(
                str(detail.get("content") or "")
            )
            s._library_skill_builtin_preview = {
                "name": skill_name,
                "content": body,
                "enabled": skill_name
                not in disabled_builtins_from_config(s.app_instance.app_config),
                "copy_needs_review": bool(needs_review),
            }
        if s.is_mounted:
            _sync_library_canvas(s, "skills")

    async def _library_skill_is_builtin_only(
        self, skill_name: str, *, unknown: bool = True
    ) -> bool:
        """Whether ``skill_name`` is a built-in with no user copy.

        Args:
            skill_name: The skill to look up.
            unknown: The answer when the lookup itself fails.
        """
        if skill_name not in BUILTIN_SKILL_DIGESTS:
            return False
        s = self._skills
        service = getattr(s.app_instance, "skills_scope_service", None)
        try:
            detail = await s._run_library_service_call(
                service.get_skill,
                skill_name,
                mode="local",
                include_disabled_builtins=True,
                isolate_in_worker=True,
            )
        except Exception:  # noqa: BLE001 -- unknown: the preview reports the error
            return unknown
        return isinstance(detail, Mapping) and detail.get("source") == "builtin"

    async def open_preview_if_builtin_only(self, skill_name: str) -> bool:
        """Review link: a built-in has no editor, so open its preview instead.

        Returns:
            ``True`` when the preview was opened (the caller must stop).
        """
        if not await self._library_skill_is_builtin_only(skill_name):
            return False
        self._open_library_skill_builtin_preview(skill_name)
        return True

    def handle_library_skill_builtin_customize(self, event: Button.Pressed) -> None:
        """Customize: copy the open built-in into the user's skills."""
        event.stop()
        s = self._skills
        preview = s._library_skill_builtin_preview
        if preview is None:
            return
        s.run_worker(
            self._customize_library_skill_builtin(
                str(preview["name"]), s._library_skill_detail_generation
            ),
            exclusive=True,
            group="library_skill_builtin_customize",
            exit_on_error=False,
        )

    async def _customize_library_skill_builtin(
        self, skill_name: str, generation: int
    ) -> None:
        """Seed only this built-in, open the copy, and say what happened.

        TASK-34000.36 L-28 (AC#4, ruling Q1 (a)): the copy opens in Trust when
        it is blocked, otherwise in Edit. Nothing copied leaves the preview.
        A copy that was made is never reported as a failure: a failed read
        back says it was copied (fix round 1). The copy opens only while the
        user is still on this built-in's preview (``generation``, claimed at
        the press); after they moved on, the toast says how to open it
        (review r1 I1).
        """
        s = self._skills
        service = getattr(s.app_instance, "skills_scope_service", None)
        try:
            result = await s._run_library_service_call(
                service.seed_builtin_skills,
                names=[skill_name],
                mode="local",
                isolate_in_worker=True,
            )
        except Exception:  # noqa: BLE001 -- UI boundary: failure becomes a notice
            logger.opt(exception=True).warning("Customize of a built-in skill failed.")
            s.app.notify("Couldn’t copy this built-in skill.", severity="error")
            return
        result = result if isinstance(result, Mapping) else {}
        seeded = result.get("seeded")
        if not seeded or skill_name not in seeded:
            # Refused as tampered (Qodo #2), or an unindexed same-name folder exists.
            s.app.notify(
                "Nothing was copied — this built-in failed its integrity check."
                if skill_name in (result.get("blocked") or {})
                else "Nothing was copied — a skill with this name may already "
                "exist in your skills folder.",
                severity="warning",
            )
            return
        try:
            copy = await s._run_library_service_call(
                service.get_skill, skill_name, mode="local", isolate_in_worker=True
            )
        except Exception:  # noqa: BLE001 -- the copy exists: say so, don't open
            logger.opt(exception=True).warning("Reading back a customized skill failed.")
            s._refresh_library_skills_after_committed_mutation()
            s.app.notify(
                "Copied to your skills, but your copy couldn’t be opened — the list "
                "will refresh to show it.",
                severity="warning",
            )
            return
        blocked = isinstance(copy, Mapping) and bool(copy.get("trust_blocked"))
        # A rail switch keeps the preview's fields, so the row is read too.
        still_here = (
            s._library_selected_row_id == LIBRARY_ROW_BROWSE_SKILLS
            and self._library_skill_preview_is_current(skill_name, generation)
        )
        s._refresh_library_skills_after_committed_mutation()
        opened = still_here and await s._open_library_skill_editor_for_review(
            skill_name, reader_mode="trust" if blocked else "edit"
        )
        notice = (
            "Copied to your skills — edit your copy."
            if opened
            else "Your copy was made — pick it from the Skills list to open it."
        )
        if blocked:
            notice += " It needs review before the assistant can use it."
        s.app.notify(notice, markup=False)

    def handle_library_skill_builtin_enabled(self, event: Button.Pressed) -> None:
        """Enabled toggle: hide or show the open built-in for every reader.

        TASK-34000.36 L-11: each press flips the value the label shows, and
        that value is written now, so a second press before the write runs
        flips it back.
        """
        event.stop()
        s = self._skills
        preview = s._library_skill_builtin_preview
        if preview is None:
            return
        target = not bool(preview.get("enabled", True))
        s._library_skill_builtin_preview = {**preview, "enabled": target}
        if s.is_mounted:
            _sync_library_canvas(s, "skills")
        s.run_worker(
            self._set_library_skill_builtin_enabled(str(preview["name"]), target),
            exclusive=True,
            group="library_skill_builtin_enabled",
            exit_on_error=False,
        )

    async def _set_library_skill_builtin_enabled(
        self, skill_name: str, enabled: bool
    ) -> None:
        """Apply ``[skills] disabled_builtins`` in memory now, then persist it.

        The skills service's built-in loader reads the in-memory app config,
        so the change applies without a restart.
        """
        s = self._skills
        config = s.app_instance.app_config
        skills_config = config.setdefault("skills", {})
        current = skills_config.get("disabled_builtins")
        disabled = [
            name for name in (current if isinstance(current, list) else [])
            if isinstance(name, str) and name != skill_name
        ]
        if not enabled:
            disabled.append(skill_name)
        skills_config["disabled_builtins"] = disabled
        preview = s._library_skill_builtin_preview
        if preview is not None and preview.get("name") == skill_name:
            s._library_skill_builtin_preview = {**preview, "enabled": enabled}
        s._refresh_library_skills_after_committed_mutation()
        if s.is_mounted:
            _sync_library_canvas(s, "skills")

        def persist_current() -> bool:
            # Serialized, and reads memory at write time: a cancelled earlier
            # toggle's thread can never land a stale list after a newer one.
            with _DISABLED_BUILTINS_SAVE_LOCK:
                current = config.get("skills", {}).get("disabled_builtins", [])
                return save_setting_to_cli_config(
                    "skills", "disabled_builtins", list(current)
                )

        try:
            saved = await asyncio.to_thread(persist_current)
        except Exception:  # noqa: BLE001 -- UI boundary: failure becomes a notice
            saved = False
        if saved is not True:
            s.app.notify(
                "Changed for this session, but could not be saved.",
                severity="warning",
            )

    # --- TASK-34000.36 L-28: Reset to built-in on an overriding copy -------

    def _library_skill_work_pane(self) -> LibrarySkillWorkPane | None:
        try:
            return self._skills.query_one(
                "#library-skill-work-pane", LibrarySkillWorkPane
            )
        except (NoMatches, QueryError):
            return None

    def _library_skill_reset_available(self) -> bool:
        """The open skill is a user copy that replaces a built-in, at rest."""
        s = self._skills
        state = s._library_skill_editor_state
        return bool(
            s._library_skills_view == "editor"
            and s._selected_skill_name
            and state is not None
            and state.overrides_builtin
            and not state.plugin_owned
            and not s._library_skill_mutation_in_flight
        )

    def replaced_builtin_off(self) -> bool:
        """The built-in the open copy replaces is turned off (fix round 1, M2)."""
        s = self._skills
        state = s._library_skill_editor_state
        return bool(
            state is not None
            and state.overrides_builtin
            and state.name in disabled_builtins_from_config(s.app_instance.app_config)
        )

    def _set_library_skill_reset_confirming(self, confirming: bool) -> None:
        s = self._skills
        s._library_skill_builtin_reset_confirming = confirming
        pane = self._library_skill_work_pane()
        if pane is not None:
            pane.sync_builtin_reset(confirming, focus=True)
        # Save is held while Reset is armed, as Delete's confirm holds it.
        s._sync_library_skill_lifecycle_actions()

    def handle_library_skill_reset_builtin(self, event: Button.Pressed) -> None:
        """Arm, cancel or confirm "Reset to built-in…" on the open copy.

        Each step flips the confirm in place (no recompose). Nothing is
        disabled while the delete runs: a disabled focused button hands focus
        to a neighbour (pre-flight P7). The in-flight flag is the interlock.
        """
        event.stop()
        s = self._skills
        button_id = event.button.id
        if not self._library_skill_reset_available():
            return
        if button_id == "library-skill-reset-builtin":
            self._set_library_skill_reset_confirming(True)
        elif button_id == "library-skill-reset-builtin-cancel":
            self._set_library_skill_reset_confirming(False)
        elif (
            button_id == "library-skill-reset-builtin-confirm"
            and s._library_skill_builtin_reset_confirming
        ):
            s._library_skill_mutation_in_flight = True
            s._sync_library_skill_lifecycle_actions()
            s.run_worker(
                self._reset_library_skill_to_builtin(
                    s._selected_skill_name,
                    s._library_skill_editor_state.version,
                    s._library_skill_detail_generation,
                ),
                exclusive=True,
                group="library_skill_reset_builtin",
                exit_on_error=False,
            )

    async def _reset_library_skill_to_builtin(
        self, skill_name: str, version: int | None, generation: int
    ) -> None:
        """Delete the user copy, then open the built-in it was replacing."""
        s = self._skills
        outcome = await self._delete_library_skill_copy(skill_name, version)
        if not s._library_skill_detail_request_is_current(
            skill_name=skill_name, generation=generation
        ):
            return
        s._library_skill_mutation_in_flight = False
        if outcome in ("failed", "changed"):
            s.app.notify(
                "Couldn’t reset this skill to the built-in."
                if outcome == "failed"
                else "This skill changed elsewhere — refresh and try again.",
                severity="error" if outcome == "failed" else "warning",
            )
            self._set_library_skill_reset_confirming(False)
            return
        s._library_skill_builtin_reset_confirming = False
        s._refresh_library_skills_after_committed_mutation()
        pane = self._library_skill_work_pane()
        if pane is not None:
            pane.release_owned_focus()
        self._open_library_skill_builtin_preview(skill_name)
        already = "already " if outcome == "gone" else ""
        notice = f'"{skill_name}" is the built-in again — your copy was {already}deleted.'
        if skill_name in disabled_builtins_from_config(s.app_instance.app_config):
            notice = f"{notice} {SKILL_RESET_BUILTIN_OFF_CLAUSE}"
        s.app.notify(notice, markup=False)

    async def _delete_library_skill_copy(
        self, skill_name: str, version: int | None
    ) -> str:
        """Delete the copy, as Delete does; say how it went.

        Returns:
            ``"deleted"``; ``"gone"`` when it was already deleted elsewhere
            (the name resolves to the built-in, so the service refused);
            ``"changed"`` when it changed elsewhere (the optimistic lock);
            otherwise ``"failed"``.
        """
        s = self._skills
        service = s.app_instance.skills_scope_service  # typed (TASK-36942.4)
        try:
            result = await s._run_library_service_call(
                service.delete_skill,
                skill_name,
                mode="local",
                expected_version=version,
                isolate_in_worker=True,
            )
        except Exception as exc:  # noqa: BLE001 -- UI boundary: failure becomes a notice
            logger.opt(exception=True).warning("Reset of a skill to its built-in failed.")
            if classify_skill_save_error(None, str(exc), exc) == "version-conflict":
                return "changed"
            if await self._library_skill_is_builtin_only(skill_name, unknown=False):
                return "gone"
            return "failed"
        if isinstance(result, Mapping):
            return "deleted" if result.get("deleted", True) else "changed"
        return "deleted" if result else "changed"
