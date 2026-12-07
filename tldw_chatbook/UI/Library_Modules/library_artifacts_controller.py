"""Library-owned artifact browsing; storage and mutations keep their owners."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from loguru import logger
from textual.widgets import Input

from ...Library.library_artifacts_catalog import LibraryArtifactsCatalog
from ...Library.library_artifacts_state import ArtifactKey, ArtifactScope
from ...Utils.adaptive_reader_state import (
    AdaptiveReaderLayoutProfile,
    normalize_adaptive_reader_preferences,
    resolve_adaptive_reader_layout,
)

if TYPE_CHECKING:
    from ...Library.library_rail_state import LibraryRailPreferences
    from ...Library.library_shell_state import LibraryShellState
    from ...Utils.adaptive_reader_state import AdaptiveReaderLayoutPreferences
    from ...Widgets.Library.library_artifacts_reader_shell import (
        LibraryArtifactsReaderShell,
    )
    from ..Screens.library_screen import LibraryScreen

ARTIFACT_READER_PROFILE = AdaptiveReaderLayoutProfile(
    list_first_when_empty=True,
    # TASK-38981: an explicitly opened list beside an open artifact takes the
    # stage. Its reader stays displayed at zero width (the shell's
    # ``hide_zero_width_work`` opt-out), so F6 or Tab into the body reveals it.
    list_stage_over_starved_work=True,
)


@dataclass(frozen=True)
class DemoConsent:
    """What the Reports empty-state consent block shows (TASK-34000.23).

    `lines` is the shared consequence copy (`daily_report_demo_consequences`)
    or the no-provider sentence; `existing` selects the reuse wording for the
    run button; `available` is False when no provider resolves, which
    disables the run button with `lines[0]` as its reason.
    """

    lines: tuple[str, ...]
    existing: bool = False
    available: bool = True


class LibraryArtifactsController:
    """Fence data by profile/scope/selection and presentation by active visit."""

    def __init__(self, screen: LibraryScreen) -> None:
        self.screen = screen
        self.scope = ArtifactScope()
        self.page = None
        self.selected = None
        self.detail = None
        self.error = ""
        self.detail_error = ""
        self.loading = False
        self.detail_loading = False
        self.busy = False
        self.mode = "preview"
        self.shell = None
        self.generation = 0
        self.detail_generation = 0
        self.presentation = 0
        self.disposed = False
        self._dreams_refresh_pending = False
        self.suspended = False
        self.search_timer = None
        self.reader_open = False
        self.demo_consent: DemoConsent | None = None
        self._views = {}
        self._restore_target = None
        self._restore_scroll = None
        self._profile = self.profile()
        self._preferences = self.preferences()
        self.layout = resolve_adaptive_reader_layout(
            160, self._preferences, ARTIFACT_READER_PROFILE, reader_has_item=False
        )

    @property
    def app_instance(self):
        return self.screen.app_instance

    def profile(self) -> tuple[int, ...]:
        return tuple(
            id(getattr(self.app_instance, name, None))
            for name in ("subscriptions_db", "chachanotes_db", "local_chatbook_service")
        )

    def catalog(self) -> LibraryArtifactsCatalog:
        return LibraryArtifactsCatalog(
            subscriptions_db=getattr(self.app_instance, "subscriptions_db", None),
            chachanotes_db=getattr(self.app_instance, "chachanotes_db", None),
            chatbook_service=getattr(self.app_instance, "local_chatbook_service", None),
            dreams_db_getter=self._dreams_db,
        )

    def _dreams_db(self):
        from ...Dreams.settings import dreams_setting

        if not dreams_setting("enabled"):
            return None
        getter = getattr(self.app_instance, "get_dreams_db", None)
        owner = (
            getter()
            if callable(getter)
            else getattr(self.app_instance, "dreams_db", None)
        )
        if owner is None:
            raise LookupError("Dreams storage is unavailable")
        return owner

    def _dreams_modal_getter(self, profile, owner):
        # Modal suspension changes presentation, but never grants a new profile.
        if self.disposed or self.profile() != profile:
            return None
        return owner if self._dreams_db() is owner else None

    def _dreams_changed(self, profile):
        if not self.disposed and self.profile() == profile and self.active():
            if self.suspended:
                self._dreams_refresh_pending = True
            else:
                self.request_scope(self.scope)

    async def _open_dreams_goals(self, profile, presentation):
        from ..Screens.artifacts_dreams_goals_modal import DreamsGoalsModal

        try:
            owner = await self.screen._run_library_service_call(self._dreams_db)
        except LookupError:
            if self.presentable(presentation, profile):
                self.notify(
                    "Dreams storage is unavailable. Retry after recovery.", "warning"
                )
            return
        if not self.presentable(presentation, profile):
            return
        if owner is None:
            self.notify("Enable Dreams in F4 Settings to edit goals.")
            return
        self.screen.app.push_screen(
            DreamsGoalsModal(
                dreams_db_getter=lambda: self._dreams_modal_getter(profile, owner),
                on_changed=lambda: self._dreams_changed(profile),
            )
        )

    def _open_dreams_story(self, detail, profile):
        from ..Screens.artifacts_dreams_modal import DreamsStoryModal

        owner = getattr(self.app_instance, "dreams_db", None)
        if owner is None:
            return

        def current_app_value(name):
            return (
                getattr(self.app_instance, name, None)
                if self._dreams_modal_getter(profile, owner)
                else None
            )

        def capture():
            ensure = current_app_value("ensure_collections_capture_services")
            return (
                ensure()
                if callable(ensure)
                else current_app_value("collections_capture_scope_service")
            )

        def scheduling():
            return getattr(current_app_value("scheduling_service"), "db", None)

        self.screen.app.push_screen(
            DreamsStoryModal(
                dict(detail.dream_story),
                dreams_db_getter=lambda: self._dreams_modal_getter(profile, owner),
                capture_backend_getter=capture,
                subs_service_getter=lambda: current_app_value(
                    "local_watchlists_service"
                ),
                scheduling_db_getter=scheduling,
                on_changed=lambda: self._dreams_changed(profile),
            )
        )

    def active(self) -> bool:
        return not self.disposed and self.screen._library_selected_row_id.startswith(
            "artifacts-"
        )

    def presentable(self, generation: int, profile: tuple[int, ...]) -> bool:
        return (
            self.active()
            and not self.suspended
            and self.presentation == generation
            and self.profile() == profile
            and self.screen.is_mounted
            and self.screen.is_attached  # TASK-41715: the stack may be empty
            and self.screen.app.screen is self.screen
        )

    def preferences(self) -> AdaptiveReaderLayoutPreferences:
        library = self.app_instance.app_config.get("library", {})
        shared = library.get("reader", {})
        destination = library.get("artifacts_reader", {})
        raw = {**shared, **destination}
        for key in ("library_open", "library_width", "custom_widths_enabled"):
            if key in shared:
                raw[key] = shared[key]
        return normalize_adaptive_reader_preferences(raw)

    def enter_view(self, view: str) -> None:
        """Keep each artifact view's applied scope, selected copy and scroll in memory."""
        if view == self.scope.view:
            return
        self.leave()
        self.generation += 1
        self.detail_generation += 1
        saved = self._views.get(view)
        self.scope = saved[0] if saved else ArtifactScope(view=view)
        self.page = self.detail = self.selected = None
        self.loading = self.detail_loading = False
        self.error = self.detail_error = ""
        self.reader_open = False
        self.demo_consent = None
        self._restore_target = saved[1] if saved else None
        self._restore_scroll = saved[2:] if saved else None

    def capture_view(self) -> None:
        items_y = body_y = 0
        if self.shell is not None:
            items = list(self.shell.query("#library-artifacts-list"))
            body = list(self.shell.query("#library-artifacts-body"))
            if not items or not body:
                return  # Recompose/disposal already removed the old pane children.
            items_y, body_y = items[0].scroll_y, body[0].scroll_y
        self._views[self.scope.view] = (
            self.scope,
            self.selected,
            items_y,
            body_y,
            self.mode,
            self.reader_open,
        )

    def build_shell(
        self, state: LibraryShellState, preferences: LibraryRailPreferences
    ) -> LibraryArtifactsReaderShell:
        from ...Widgets.Library.library_artifacts_reader_shell import (
            LibraryArtifactsReaderShell,
        )
        from ...Widgets.Library.library_rail import LibraryRail

        rail = LibraryRail(
            state,
            preferences,
            query=self.screen._library_rail_search_value(),
            search_placeholder=self.screen._library_rail_search_placeholder(),
            workspaces_body_factory=self.screen._compose_workspaces_rail_body,
            top_action_factory=self.screen._compose_library_rail_top_action,
            lifecycle=self.screen._library_lifecycle,
            onboarding_all_empty=self.screen._library_onboarding_all_empty,
            id="library-rail",
            classes="destination-workbench-pane",
        )
        return LibraryArtifactsReaderShell(rail, self)

    def attach(self, shell: LibraryArtifactsReaderShell) -> None:
        self.shell = shell
        self.resize()
        self.sync()
        if self.page is None and not self.loading:
            if self._restore_target:
                target, self._restore_target = self._restore_target, None
                self.open_target(target)
            else:
                self.request_scope(self.scope)
        self._queue_scroll_restore()
        self.screen._artifacts_navigation.resume()

    def sync(self) -> None:
        if (s := self.shell) and s.is_mounted and not s._pruning and self.active():
            self.shell.sync()  # r11n4: never into a shell a switch is removing

    @property
    def empty_actions_visible(self) -> bool:
        """Whether the Reports empty-state actions (Watchlists, "Set up a
        daily brief…") are offered (TASK-34000.23).

        True for an unfiltered, loaded Reports page with no rows, and --
        review 1 #2 (mirrors `ArtifactsScreen._latest_report_failed`) -- for
        one whose newest row is a `failed` first run: that run leaves a row,
        so the page is no longer empty, yet the failure toast says "run the
        demo again" and no other surface offers it. Newest-first at the top
        of the default page means `items[0]` IS the newest run.

        One predicate for both panes (final review 2026-10-20, F4): the items
        pane shows the actions on it and the work pane hides its own standing
        "Watchlists" button while they are visible, so the empty state never
        paints that control twice.
        """
        page = self.page
        if self.loading or self.error or not page:
            return False
        if self.scope.view != "reports" or self.scope.query or self.scope.kept_only:
            return False
        if not page.items:
            return True
        return bool(
            page.start == 0
            and self.scope.sort == "newest"
            and page.items[0].status == "failed"
        )

    def resize(self, *, priority=None, manual_reopen=None) -> None:
        shell = self.shell
        if not shell or not shell.is_mounted:
            return
        self._preferences = self.preferences()
        self.layout = resolve_adaptive_reader_layout(
            shell.size.width,
            self._preferences,
            ARTIFACT_READER_PROFILE,
            previous=self.layout,
            priority=priority,
            reader_has_item=self.reader_open,
        )
        shell.sync_layout(self.layout, manual_reopen=manual_reopen)

    def toggle_pane(self, pane: str) -> None:
        opening = not (
            self.layout.library_open if pane == "library" else self.layout.items_open
        )
        section = "reader" if pane == "library" else "artifacts_reader"
        key = f"{pane}_open"
        self.app_instance.app_config.setdefault("library", {}).setdefault(section, {})[
            key
        ] = opening
        self.resize(
            priority=pane if opening else None, manual_reopen=pane if opening else None
        )
        self.screen.run_worker(
            self._persist(section, key, opening), group="library-artifacts-preferences"
        )

    async def _persist(self, section, key, value) -> None:
        from ...config import save_setting_to_cli_config

        try:
            await asyncio.to_thread(
                save_setting_to_cli_config,
                "library",
                section,
                {**self.app_instance.app_config["library"][section], key: value},
            )
        except Exception:  # noqa: BLE001 - preserve the mounted reader on owner failure
            self.notify("Pane preference could not be saved.", "warning")

    def focus_reader(self, *, request_focus: bool = True) -> None:
        if not self.active() or self.selected is None:
            return
        self.reader_open = True
        # Drop a transient Items priority without changing the user's saved pane choice.
        self.layout = replace(self.layout, priority_pane=None)
        self.resize()
        if not request_focus:
            return
        generation, profile = self.presentation, self.profile()
        self.screen.call_after_refresh(
            self._focus, "#library-artifacts-body", generation, profile
        )

    def focus_items(self, *, search=False) -> None:
        self.reader_open = False
        self.resize(priority="items")
        generation, profile = self.presentation, self.profile()
        self.screen.call_after_refresh(
            self._focus,
            "#library-artifacts-search" if search else "#library-artifacts-list",
            generation,
            profile,
        )

    def _focus(self, selector, generation, profile) -> None:
        if (
            self.presentable(generation, profile)
            and self.shell
            and self.shell.is_mounted
        ):
            self.shell.query_one(selector).focus()

    def search(self, query: str) -> None:
        self.stop_timer()
        if query == self.scope.query:
            return
        self.presentation += 1
        self.search_timer = self.screen.set_timer(
            0.2, lambda: self.request_scope(replace(self.scope, query=query))
        )

    def stop_timer(self) -> None:
        if self.search_timer:
            self.search_timer.stop()
            self.search_timer = None

    def request_scope(self, scope: ArtifactScope) -> None:
        self.stop_timer()
        self.scope = scope
        self._read_page()

    def request_page(self, direction: str) -> None:
        if self.loading or self.error or not self.page:
            return
        boundary = None
        read_direction = "after"
        if direction in ("prev", "last"):
            read_direction = "before"
        if direction == "prev" and self.page.items:
            boundary = self.page.items[0].order_key
        elif direction == "next" and self.page.items:
            boundary = self.page.items[-1].order_key
        self._read_page(boundary=boundary, direction=read_direction)

    def open_target(self, key: ArtifactKey) -> None:
        self._read_page(target=key)

    def _read_page(
        self, *, boundary=None, direction="after", target=None, fallback_missing=False
    ) -> None:
        self.generation += 1
        self.presentation += 1
        self.detail_generation += 1
        generation, profile, scope = self.generation, self.profile(), self.scope
        self.loading = True
        self.detail_loading = False
        self.error = ""
        self.sync()
        catalog = self.catalog()
        self.screen.run_worker(
            self._load_page(
                catalog,
                generation,
                profile,
                scope,
                boundary,
                direction,
                target,
                fallback_missing,
            ),
            group="library-artifacts-page",
        )

    async def _load_page(
        self,
        catalog,
        generation,
        profile,
        scope,
        boundary,
        direction,
        target,
        fallback_missing=False,
    ) -> None:
        missing = False
        try:
            if target:
                page = await self.screen._run_library_service_call(
                    catalog.locate, scope, target
                )
                if page is None:
                    if fallback_missing:
                        target = None
                        page = await self.screen._run_library_service_call(
                            catalog.read_page, scope
                        )
                    else:
                        missing = True
                        raise LookupError(
                            "Requested artifact is missing or outside this filter."
                        )
            else:
                page = await self.screen._run_library_service_call(
                    catalog.read_page, scope, boundary=boundary, direction=direction
                )
                if not page.items and page.total and boundary is not None:
                    page = await self.screen._run_library_service_call(
                        catalog.read_page,
                        scope,
                        direction="before" if direction == "after" else "after",
                    )
            error = ""
        except Exception as exc:  # noqa: BLE001 - storage/action failures must remain recoverable
            logger.warning("Library artifact read failed: {}", type(exc).__name__)
            page = None
            error = (
                str(exc)
                if isinstance(exc, LookupError)
                else "Artifacts unavailable. Retry, or open Reports → Kept for saved reports."
            )
        if (
            self.disposed
            or generation != self.generation
            or self.profile() != profile
            or scope != self.scope
        ):
            return
        navigation = self.screen._artifacts_navigation
        if target and not navigation.target_is_current(target, generation):
            return
        self.loading = False
        self.error = error
        if missing:
            self.target_unavailable()
            navigation.target_finished(target, generation, missing=True)
        elif error and target:
            navigation.target_failed(target, generation)
        if page is not None:
            self.page = page
            keys = {row.key for row in page.items}
            selected = (
                target
                if target in keys
                else self.selected
                if self.selected in keys
                else page.items[0].key
                if page.items
                else None
            )
            self.select(selected, refresh=True)
            if target:
                navigation.target_finished(target, generation)
        self.sync()

    def target_unavailable(self) -> None:
        """Clear an exact missing handoff so an earlier selection cannot impersonate it."""
        self.page = self.detail = self.selected = None
        self.loading = self.detail_loading = False
        self.detail_generation += 1
        self.error = "Requested artifact is missing or outside this filter. Retry to browse available copies."
        self.sync()

    def select(self, key: ArtifactKey | None, *, refresh=False) -> None:
        if key == self.selected and not refresh:
            return
        if key and (
            not self.page or not any(row.key == key for row in self.page.items)
        ):
            return
        self.presentation += 1
        self.detail_generation += 1
        self.selected = key
        self.detail = None
        self.detail_error = ""
        self.detail_loading = key is not None
        self.mode = "preview"
        self.sync()
        if key:
            row = next(row for row in self.page.items if row.key == key)
            identity = (
                self.profile(),
                self.scope,
                key,
                row.revision,
                self.detail_generation,
            )
            self.screen.run_worker(
                self._load_detail(self.catalog(), identity),
                group="library-artifacts-detail",
            )

    async def _load_detail(self, catalog, identity) -> None:
        profile, scope, key, revision, generation = identity
        try:
            detail = await self.screen._run_library_service_call(
                catalog.read_detail, key
            )
            error = (
                "This copy is no longer available. Retry to refresh the list."
                if detail is None
                else ""
            )
            if detail is not None and detail.revision != revision:
                detail = None
                error = "This copy changed. Retry to read its latest version."
        except Exception:  # noqa: BLE001 - preserve the mounted reader on owner failure
            detail = None
            error = "This copy could not be read. Retry to refresh it."
        if self.disposed or (profile, scope, key, generation) != (
            self.profile(),
            self.scope,
            self.selected,
            self.detail_generation,
        ):
            return
        self.detail, self.detail_error, self.detail_loading = detail, error, False
        self.sync()
        self._queue_scroll_restore()

    def _queue_scroll_restore(self) -> None:
        if not self.detail or self._restore_scroll is None or not self.shell:
            return
        saved, self._restore_scroll = self._restore_scroll, None
        self.mode, self.reader_open = saved[2:]
        self.sync()
        self.resize()
        self.screen.run_worker(
            self._restore_view_scroll(
                saved, self.presentation, self.profile(), self.shell
            ),
            group="library-artifacts-scroll-restore",
            exclusive=True,
            exit_on_error=False,
        )

    async def _restore_view_scroll(self, saved, generation, profile, shell) -> None:
        # Markdown parses and mounts asynchronously; a layout refresh alone may
        # still see an empty body and clamp the remembered offset to zero.
        await shell.work.wait_for_body()
        self.screen.call_after_refresh(
            self._apply_view_scroll, saved, generation, profile, shell
        )

    def _apply_view_scroll(self, saved, generation, profile, shell) -> None:
        if (
            not self.presentable(generation, profile)
            or shell is not self.shell
            or not shell.is_mounted
            or self.mode != saved[2]
        ):
            return
        items_y, body_y = saved[:2]
        shell.query_one("#library-artifacts-list").scroll_to(y=items_y, animate=False)
        shell.query_one("#library-artifacts-body").scroll_to(y=body_y, animate=False)

    def suspend(self) -> None:
        self.suspended = True
        self.presentation += 1
        self.stop_timer()

    def resume(self) -> None:
        self.suspended = False
        if self.profile() != self._profile:
            self.screen._artifacts_navigation.invalidate()
            self._profile = self.profile()
            self.page = self.detail = self.selected = None
            self._views.clear()
            self.request_scope(self.scope)
        elif self.active():
            if self._dreams_refresh_pending:
                self._dreams_refresh_pending = False
                self.request_scope(self.scope)
            # Restart a query stopped while leaving; settled reads remain valid.
            if self.shell and self.shell.is_mounted:
                query = self.shell.query_one("#library-artifacts-search", Input).value
                if query != self.scope.query:
                    self.request_scope(replace(self.scope, query=query))
            self.sync()

    def leave(self) -> None:
        self.capture_view()
        if self.scope.view in self._views:
            self._restore_scroll = self._views[self.scope.view][2:]
        self.presentation += 1
        self.demo_consent = None  # The pair is re-resolved on the next press.
        self.stop_timer()

    def dispose(self) -> None:
        self.disposed = True
        self.generation += 1
        self.detail_generation += 1
        self.presentation += 1
        self.stop_timer()

    def notify(self, message, severity="information") -> None:
        self.screen.notify(message, severity=severity)

    def action(self, name: str) -> None:
        if name == "retry" and self.screen._artifacts_navigation.retry():
            return
        if name in {"first", "prev", "next", "last"}:
            self.request_page(name)
        elif name == "retry" and self.detail_error and not self.error:
            self.open_target(self.selected) if self.selected else self.request_scope(
                self.scope
            )
        elif name in {"all", "kept", "sort", "retry"}:
            scope = self.scope
            if name in {"all", "kept"}:
                scope = replace(scope, kept_only=name == "kept")
            elif name == "sort":
                scope = replace(
                    scope, sort="title" if scope.sort == "newest" else "newest"
                )
            self.request_scope(scope)
        elif name == "back":
            self.focus_items()
        elif name in {"preview", "details"}:
            self.mode = name
            self.sync()
        elif name == "dreams-goals" and self.active():
            self.screen.run_worker(
                self._open_dreams_goals(self.profile(), self.presentation),
                group="library-dreams-goals",
                exclusive=True,
            )
        elif name == "manage":
            from ..Navigation.main_navigation import NavigateToScreen

            self.screen.post_message(NavigateToScreen("chatbooks"))
        elif name == "share" and self.detail and self.detail.can_share:
            self.screen._artifacts_share_controller.open_dialog(self.selected)
        elif name in {"watchlists", "watchlists-items"}:
            self.open_watchlists()
        elif name == "demo":
            self.open_demo_consent()
        elif name == "demo-cancel":
            self.close_demo_consent(focus="#library-artifacts-demo")
        elif name == "demo-confirm-run":
            if self.demo_consent is not None and self.demo_consent.available:
                # The list is always present; the CTA block disappears once
                # the brief lands, and a hidden focused button is a dead end.
                self.close_demo_consent(focus="#library-artifacts-list")
                self.start_demo()
        elif (
            name
            in {
                "keep",
                "export",
                "scripts",
                "play",
                "source",
                "console",
                "dreams-actions",
            }
            and self.detail
            and not (self.loading or self.error or self.busy)
        ):
            self.busy = True
            self.sync()
            identity = (
                self.profile(),
                self.selected,
                self.detail.revision,
                self.presentation,
            )
            self.screen.run_worker(
                self._run_action(name, identity), group="library-artifacts-action"
            )

    def open_watchlists(self) -> None:
        from ...Constants import (
            WATCHLISTS_NAV_CONTEXT_BACKEND,
            WATCHLISTS_NAV_CONTEXT_BRIEFING_ID,
            WATCHLISTS_NAV_CONTEXT_SECTION,
        )
        from ..Navigation.main_navigation import NavigateToScreen

        context = {}
        if self.selected and self.selected.source == "live_report":
            context = {
                WATCHLISTS_NAV_CONTEXT_BACKEND: "local",
                WATCHLISTS_NAV_CONTEXT_SECTION: "artifacts",
                WATCHLISTS_NAV_CONTEXT_BRIEFING_ID: f"local:briefing:{self.selected.native_id}",
            }
        self.screen.post_message(NavigateToScreen("watchlists_collections", context))

    # -- Daily Report demo consent (TASK-34000.23) ---------------------------

    def open_demo_consent(self) -> None:
        """Show what the demo will create and bill; write and fetch nothing.

        The pair comes from `resolve_persisted_briefing_defaults`, the same
        call-time disk read the brief itself spends through, so the copy
        names the provider · model that will actually be billed. A schedule
        already on disk switches to the reuse wording (the service never
        re-seeds, ADR-323 §2). No provider -- or an unreadable config --
        leaves the run button disabled with the reason as its tooltip.
        """
        from ...Subscriptions.briefing_service import (
            resolve_persisted_briefing_defaults,
        )
        from ...Subscriptions.daily_report_demo import (
            NO_PROVIDER_CONSEQUENCE,
            daily_report_demo_consequences,
        )

        if getattr(self.app_instance, "daily_report_demo_service", None) is None:
            self.notify("The report demo is unavailable in this runtime.", "warning")
            return
        try:
            provider, model = resolve_persisted_briefing_defaults()
        except Exception as exc:  # noqa: BLE001 - a press handler must not crash the screen
            logger.debug(f"Reports demo consent: no pair ({type(exc).__name__})")
            self.demo_consent = DemoConsent(
                lines=(NO_PROVIDER_CONSEQUENCE,), available=False
            )
        else:
            db = getattr(self.app_instance, "subscriptions_db", None)
            try:
                schedules = db.list_briefing_schedules() if db is not None else []
            except Exception as exc:  # noqa: BLE001 - unreadable schedules read as none
                logger.warning(
                    f"Reports demo consent: schedules unreadable ({type(exc).__name__})"
                )
                schedules = []
            existing = bool(schedules)
            existing_name = ""
            if existing:
                # Review 1 minor 1: a reused schedule bills its default
                # preset's own provider/model when the preset carries them
                # (`generate_briefing`: `endpoint = provider or preset_provider`),
                # so that is the pair the copy must name. Final review F3:
                # `schedules[0]` is whatever watchlist has a cadence -- the
                # same row `run_demo` reuses -- so the copy names it.
                provider, model = self._reused_schedule_pair(
                    db, int(schedules[0]["watchlist_id"]), (provider, model)
                )
                existing_name = str(schedules[0].get("name") or "")
            self.demo_consent = DemoConsent(
                lines=daily_report_demo_consequences(
                    provider=provider,
                    model=model,
                    existing=existing,
                    existing_name=existing_name,
                ),
                existing=existing,
            )
        self.sync()
        generation, profile = self.presentation, self.profile()
        self.screen.call_after_refresh(
            self._focus, "#library-artifacts-demo-cancel", generation, profile
        )

    @staticmethod
    def _reused_schedule_pair(db, watchlist_id: int, persisted: tuple[str, str]):
        """The pair a reused schedule bills: its default preset's own
        provider (and model) when set, else the persisted pair."""
        try:
            with db.transaction() as conn:
                row = conn.execute(
                    "SELECT default_briefing_preset_id FROM watchlists WHERE id = ?",
                    (watchlist_id,),
                ).fetchone()
            preset_id = row["default_briefing_preset_id"] if row else None
            preset = db.get_briefing_preset(int(preset_id)) if preset_id else None
        except Exception as exc:  # noqa: BLE001 - an unreadable preset names the persisted pair
            logger.warning(
                f"Reports demo consent: preset unreadable ({type(exc).__name__})"
            )
            return persisted
        preset_provider = str((preset or {}).get("provider") or "").strip()
        if not preset_provider:
            return persisted
        return preset_provider, str((preset or {}).get("model") or "").strip()

    def close_demo_consent(self, *, focus: str) -> None:
        self.demo_consent = None
        self.sync()
        generation, profile = self.presentation, self.profile()
        self.screen.call_after_refresh(self._focus, focus, generation, profile)

    def start_demo(self) -> None:
        """The one way in: the service's detached run and its double-start guard."""
        service = getattr(self.app_instance, "daily_report_demo_service", None)
        if service is None:
            self.notify("The report demo is unavailable in this runtime.", "warning")
            return
        task = service.run_demo_detached()
        if task:
            task.add_done_callback(
                lambda _: (
                    self.request_scope(self.scope)
                    if not self.disposed and self.active()
                    else None
                )
            )

    async def _run_action(self, name, identity) -> None:
        profile, key, revision, presentation = identity
        try:
            catalog = self.catalog()
            fresh = await self.screen._run_library_service_call(
                catalog.read_detail, key
            )
            if not self.presentable(presentation, profile) or self.selected != key:
                return
            if fresh is None or fresh.revision != revision:
                self.detail = None
                self.detail_loading = False
                self.detail_error = (
                    "This copy is no longer available. Retry to refresh the list."
                    if fresh is None
                    else "This copy changed. Retry to read its latest version."
                )
                return
            if name == "dreams-actions" and fresh.dream_story is not None:
                self._open_dreams_story(fresh, profile)
            elif name == "keep" and fresh.can_keep:
                from ...Subscriptions.briefing_keep import keep_briefing

                result = await self.screen._run_library_service_call(
                    keep_briefing,
                    catalog.subscriptions_db,
                    catalog.chachanotes_db,
                    key.native_id,
                    origin="manual",
                )
                self.notify(
                    f"Kept in Library · {result['scripts_added']} scripts added"
                )
                if self.presentable(presentation, profile) and self.selected == key:
                    # An explicit successful Keep selects its durable copy even if
                    # the Watchlist was renamed after the earlier snapshot.
                    self.scope = replace(self.scope, query="")
                    if self.shell and self.shell.is_mounted:
                        self.shell.query_one(
                            "#library-artifacts-search", Input
                        ).value = ""
                    self.open_target(ArtifactKey("kept_report", result["kept_id"]))
            elif name == "scripts" and key.source == "kept_report":
                from ..Watchlists_Modules.kept_briefings_modal import KeptBriefingsModal

                scope = self.scope
                self.screen.app.push_screen(
                    KeptBriefingsModal(
                        catalog.chachanotes_db, initial_kept_id=key.native_id
                    ),
                    callback=lambda _: self.screen.call_after_refresh(
                        self._scripts_closed, key, profile, scope
                    ),
                )
            elif name == "export" and fresh.can_export:
                await self._export_dialog(key, profile, presentation)
            elif (
                name == "source"
                and fresh.source_available
                and fresh.source_conversation_id
            ):
                self.app_instance.resume_console_conversation(
                    fresh.source_conversation_id
                )
            elif name == "console" and key.source == "chatbook":
                from ..Screens.artifacts_screen import ArtifactsScreen

                service = self.app_instance.local_chatbook_service
                record = await self.screen._run_library_service_call(
                    lambda: service.artifact_read_snapshot().get_record(key.native_id)
                )
                if (
                    record
                    and self.presentable(presentation, profile)
                    and self.selected == key
                ):
                    launch = ArtifactsScreen._build_chatbook_console_launch(record)
                    if launch:
                        self.app_instance.open_console_for_live_work(**launch)
            elif name == "play" and fresh.can_play:
                await self._play(key, profile, presentation)
        except Exception as exc:  # noqa: BLE001 - storage/action failures must remain recoverable
            from ...Subscriptions.briefing_keep import KeepRefused

            from .library_safety_helpers import format_artifact_action_error
            msg = str(exc) if isinstance(exc, KeepRefused) else format_artifact_action_error(key, name)
            self.notify(msg, "warning")
            logger.warning(
                "Library artifact action {} failed: {}", name, type(exc).__name__
            )
        finally:
            self.busy = False
            self.sync()

    def _scripts_closed(self, key, profile, scope) -> None:
        # The modal's own suspension changes the visit token. Its exact source
        # still owns this read-only refresh when the same Library view returns.
        if (
            self.disposed
            or self.profile() != profile
            or self.scope != scope
            or self.selected != key
            or not self.active()
            or not self.screen.is_mounted
            or not self.screen.is_attached  # TASK-41715: the stack may be empty
            or self.screen.app.screen is not self.screen
        ):
            return
        self.detail = None
        self.detail_error = ""
        self._read_page(target=key, fallback_missing=True)

    async def _export_dialog(self, key, profile, presentation) -> None:
        from ...Subscriptions.briefing_export import default_briefing_filename
        from ...Third_Party.textual_fspicker import FileSave
        from .library_file_export import library_export_picker_location

        db = getattr(
            self.app_instance,
            "subscriptions_db" if key.source == "live_report" else "chachanotes_db",
            None,
        )
        getter = (
            db.get_briefing if key.source == "live_report" else db.get_kept_briefing
        )
        report = await self.screen._run_library_service_call(getter, key.native_id)
        if (
            not report
            or not self.presentable(presentation, profile)
            or key != self.selected
        ):
            return
        if key.source == "kept_report":
            report = {
                **report,
                "status": "complete",
                "created_at": report.get("original_created_at")
                or report.get("kept_at"),
            }
        # The accepted picker result owns its captured copy across parent suspension.
        await self.screen.app.push_screen(
            FileSave(
                location=library_export_picker_location(self.screen.app),
                title="Export report as Markdown",
                default_file=default_briefing_filename(
                    report, watchlist_name=str(report.get("watchlist_name") or "Report")
                ),
            ),
            callback=lambda path: self._write_export(path, report, profile),
        )

    async def _write_export(self, path, report, profile) -> None:
        # The body lives in library_file_export (TASK-34000.3): it asks before
        # replacing an existing file, writes atomically, and names the full path.
        from .library_file_export import export_library_report_file

        await export_library_report_file(self, path, report, profile)

    async def _play(self, key, profile, presentation) -> None:
        from ...Subscriptions.briefing_audio import briefing_audio_dir
        from ...TTS.audio_player import play_audio_file
        from ...Utils.path_validation import validate_path

        db = getattr(self.app_instance, "subscriptions_db", None)
        raw = await self.screen._run_library_service_call(
            db.get_artifact_audio_path, key
        )
        if not self.presentable(presentation, profile) or key != self.selected:
            return
        if not raw:
            self.notify("This report's audio is no longer available.", "warning")
            return
        path = validate_path(raw, briefing_audio_dir(), redact_paths=True)
        if not path.is_file():
            self.notify("This report's audio is no longer available.", "warning")
            return
        play_audio_file(path)
