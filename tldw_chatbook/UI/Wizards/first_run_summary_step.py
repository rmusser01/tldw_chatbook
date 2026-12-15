"""The first-run wizard's Summary step.

Moved whole out of ``FirstRunSetupWizard.py`` (TASK-34100.1), so its ``@on``
handlers and workers stay registered on the class and fixes to this step have
room under the size ratchet. ``FirstRunSetupWizard`` still exports the class.
Patch this module, not the wizard, to replace what the step calls.
"""

from __future__ import annotations

import os
from dataclasses import replace
from typing import (
    Any,
    Dict,
    Optional,
)

from loguru import logger
from textual import on
from textual.app import ComposeResult
from textual.containers import (
    Horizontal,
    Vertical,
)
from textual.css.query import NoMatches
from textual.widget import Widget
from textual.widgets import (
    Button,
    Checkbox,
    Static,
)
from textual.worker import Worker, WorkerState

from tldw_chatbook.Local_Ingestion.parakeet_v2_artifact import (
    active_managed_parakeet_dir,
)
from tldw_chatbook.Model_Artifacts.store import managed_model_artifact_root
from tldw_chatbook.UI.Wizards import first_run_model_skip as model_skip
from tldw_chatbook.UI.Wizards import first_run_speech_step_state as speech_state
from tldw_chatbook.UI.Wizards import first_run_setup_state as wizard_state
from tldw_chatbook.UI.Wizards.first_run_setup_widgets import (
    SetupCheckbox,
    SetupStep,
)
from tldw_chatbook.UI.Wizards.first_run_step_guard import run_wizard_worker
from tldw_chatbook.UI.Wizards.first_run_speech_step import SpeechSetupStep


#: task-32140: the Summary step's "Write your first note" exit. Not a real
#: tab id -- app.py's _continue_first_run_wizard_result rewrites it to
#: TAB_LIBRARY with the LIBRARY_NAV_CONTEXT_NOTES_CREATE context, the same
#: sentinel-then-rewrite shape TAB_LIBRARY itself uses for "Add your first
#: document" (task-32072), just one level further since two different
#: Library destinations both need to travel as one wizard exit_route.
EXIT_ROUTE_LIBRARY_NOTES = "library_notes"


#: The rows a Model skip's overlay may change (TASK-34100.7 AC#1).
_SKIP_ROWS = frozenset({"Provider", "Default model"})

#: TASK-34100.12 (a11y-01): the read-back's attention ranks. '!' lines are
#: ``SummaryRow``'s notice state: the tldw server row when the server in use
#: did not answer (TASK-34100.21); the outcome record (TASK-34100.9) may add
#: more.
_ATTENTION_RANK = {"✗": 0, "!": 1}


def _with_chat_route(
    rows: tuple[Any, ...], server: Any, config: Any, provider_named: str | None
) -> tuple[Any, ...]:
    """Say "via tldw server <host>" on the Provider row when chat goes there.

    TASK-34100.21 AC#3, owner-question default (option A): the endpoint of
    the provider the row names (the Model-skip overlay's, else the saved
    ``[chat_defaults]`` one) is matched by the presenter's
    ``chat_route_suffix``. A ✗ Provider row keeps its own words.

    Args:
        rows: The Summary rows after every overlay.
        server: The presenter's tldw server row.
        config: The config the rows were built from.
        provider_named: The provider a Model-skip overlay named, or None.

    Returns:
        The rows, the Provider row with the suffix when it applies.
    """
    from tldw_chatbook.Chat.console_provider_endpoints import first_configured_endpoint
    from tldw_chatbook.runtime_policy.server_row import chat_route_suffix

    if not server.base_url:
        return rows
    provider = provider_named
    if provider is None:
        defaults = config.get("chat_defaults") if isinstance(config, dict) else None
        provider = defaults.get("provider") if isinstance(defaults, dict) else None
    if not isinstance(provider, str) or not provider.strip():
        return rows
    try:
        settings = wizard_state._first_run_provider_settings(config, provider.strip())
    except ValueError:
        return rows
    suffix = chat_route_suffix(server, first_configured_endpoint(settings))
    if not suffix:
        return rows
    return tuple(
        replace(row, detail=f"{row.detail} {suffix}".strip())
        if row.label == "Provider" and row.state != wizard_state.ROW_ATTENTION
        else row
        for row in rows
    )


def attention_first(lines: list[str]) -> list[str]:
    """Order Summary read-back lines attention first, at every size.

    ✗ lines lead, then ! lines, then the rest in build order (a stable
    sort), so the rows a short terminal shows are the ones that need action
    and a resize never reshuffles them.

    Args:
        lines: The read-back lines in build order.

    Returns:
        A new list in that order.
    """
    return sorted(lines, key=lambda line: _ATTENTION_RANK.get(line[:1], 2))


class SummaryStep(SetupStep):
    """Read-back ✓/✗ matrix plus mode-dependent exits.

    Re-reads the persisted config to determine what was saved. Current
    wizard state can explain why provider setup still needs attention.
    """

    def __init__(
        self,
        wizard=None,
        config=None,
        *,
        load_config=None,
        rag_deps_installed=None,
        speech_installed=None,
        speech_runtime_installed=None,
        rag_model=None,
        **kwargs,
    ):
        super().__init__(wizard=wizard, config=config, **kwargs)
        self._load_config = load_config
        self._rag_deps_installed = rag_deps_installed
        # TASK-34100.13: the Search row names the embedding model RAG
        # resolves (blocking I/O, so it runs in the executor below).
        self._rag_model = rag_model
        # TASK-1301 AC#6: same injectable-callable shape as rag_deps_installed
        # -- defaults to a real, off-loop-safe check of the configured exact
        # managed Parakeet artifact's installed/active state.
        self._speech_installed = speech_installed
        # Review Important 4 residual: same shape again -- defaults to the
        # real onnx-asr runtime probe so Summary agrees with the Speech
        # step's own runtime gate instead of only checking files-on-disk.
        self._speech_runtime_installed = speech_runtime_installed
        self.exit_route: Optional[str] = None
        self.provider_model_complete = False
        self.review_lands_on_model = False  # TASK-34100.7 AC#1
        self._render_worker = None
        self._render_owed = False  # a re-show while the rows load
        self._hidden_during_render = False  # left while the rows load
        # TASK-34100.21: the last paint's inputs, so the tldw server check
        # can repaint when it answers.
        self._paint_inputs: tuple[Any, dict[str, Any]] | None = None

    def compose_step(self) -> ComposeResult:
        """Build the read-back matrix and the Summary's exit actions.

        Returns:
            The scrolling read-back body (title, per-track defaults note,
            summary rows, model-catalog consent checkbox, footer, and the
            post-setup interview checkbox) followed by the docked exit
            actions row (provider setup, add a document, write a note,
            explore Home, review settings).
        """
        with Vertical(classes="setup-summary"):
            yield Static("Setup summary", classes="setup-title setup-frame-summary-title")
            # Filled on Quick and emptied on Full at every render; while empty
            # it takes no row below 40 rows (TASK-34100.12 CI extras round).
            yield Static(
                "",
                id="setup-summary-defaults-note",
                classes=(
                    "setup-subtitle setup-frame-summary-note "
                    "setup-frame-summary-note-empty"
                ),
                markup=False,
            )
            # markup=False: row labels/details come from persisted config data
            # (embedding model ids, notes directories, ...) which may contain
            # literal "[...]" -- Static.update() otherwise parses that as Rich
            # markup and silently drops it from the rendered text.
            yield Static("", id="setup-summary-rows", markup=False)
            # TASK-21146 (UAT H-1): the online model-list consent belongs in
            # setup, not as a surprise modal the moment "Start chatting"
            # lands in Console. Default OFF (deny-by-default, same privacy
            # posture as the modal); shown only while no consent answer is
            # recorded (see _render_rows), so re-runs never re-ask. The
            # answer persists on completion (commit) via the exact
            # [model_catalog] contract _handle_model_catalog_consent writes.
            yield SetupCheckbox(
                "Keep model lists fresh — checks your configured providers "
                "online at startup",
                id="setup-summary-model-catalog-consent",
                classes="hidden",
            )
            yield Static(
                "", id="setup-summary-footer", classes="setup-subtitle", markup=False
            )
            yield Checkbox(
                "Get to know you after setup",
                False,
                id="setup-profile-interview-offer",
                compact=True,
            )
        # The exit actions are a DIRECT child of the step (the .setup-step
        # scroll container), not of the scrolling .setup-summary Vertical:
        # Textual docks position against the container's visible frame and
        # never scroll with content, which is what keeps the wizard's final
        # CTAs on screen no matter how tall the read-back matrix gets
        # (TASK-1495 AC #3 -- full-track content previously pushed them
        # below the fold at 120x40).
        # task-32140 review: five full-label buttons no longer fit in one
        # non-wrapping row at either supported wizard size (80x24 or
        # 120x40 -- Textual Horizontal never wraps). Two docked rows keep
        # every action on screen instead of running it off the right edge.
        with Vertical(classes="setup-summary-actions setup-frame-exits"):
            with Horizontal(classes="setup-summary-actions-row setup-frame-exit-row"):
                yield Button(
                    "Review provider setup", id="setup-exit-chat", variant="primary"
                )
                # task-32072: the Summary never said where content lives,
                # so a finished setup handed the user no way to put a
                # file anywhere.
                yield Button("Add your first document", id="setup-exit-library")
            with Horizontal(classes="setup-summary-actions-row setup-frame-exit-row"):
                # task-32140: a local-first user who came for notes was
                # told the only thing they could do needed an API key.
                yield Button("Write your first note", id="setup-exit-library-notes")
                yield Button("Explore Home", id="setup-exit-home")
                yield Button("Review settings", id="setup-exit-settings")

    def _on_quick_track(self) -> bool:
        track = (
            (self.wizard.wizard_data or {})
            .get(wizard_state.STEP_WELCOME, {})
            .get("track")
        )
        return track == wizard_state.TRACK_QUICK

    def _sync_defaults_note(self, config: Any) -> None:
        """TASK-34100.13: the Quick note is derived from the re-read config.

        It said "tools off, RAG off" as a literal; it now comes from
        ``quick_track_defaults_note`` -- TASK-34100.5.3's tool-surface
        reading plus the auto-retrieve flag and the theme, the same sources
        as the Tools, Search and Theme rows. Off Quick the note is emptied:
        the step is not rebuilt when the track changes, so a Quick visit's
        note otherwise stayed on Full (TASK-34100.12 CI extras review).
        """
        note = (
            wizard_state.quick_track_defaults_note(config)
            if self._on_quick_track()
            else ""
        )
        # TASK-34100.5.3: called after an await, so query() -- a removed
        # subtree is a no-op, not a NoMatches.
        for widget in self.query("#setup-summary-defaults-note").results(Static):
            widget.update(note)
            widget.set_class(not note, "setup-frame-summary-note-empty")

    def _render_running(self) -> bool:
        return self._render_worker is not None and self._render_worker.is_running

    def on_show(self) -> None:
        super().on_show()
        if self._render_running():
            # show_step calls this and Textual's Show event calls it again,
            # so one arrival lands here while its own render runs. Only a
            # step left (Back) and shown again since that render read the
            # config owes another one (TASK-34100.71 r1, code review).
            if self._hidden_during_render:
                self._render_owed = True
            return
        self._start_render()

    def on_hide(self) -> None:
        super().on_hide()
        if self._render_running():
            self._hidden_during_render = True

    def _start_render(self) -> None:
        self._render_owed = False
        # An owed render can start while the step is hidden (Back again
        # before the one it waited on ended); the next show must still
        # render, since that render may read the config before a change.
        # on_show sets is_active first, so an ordinary arrival reads False.
        self._hidden_during_render = not self.is_active
        self._render_worker = run_wizard_worker(
            self,
            self._render_rows(),
            exclusive=True,
            group="setup-summary-load",
        )

    def on_worker_state_changed(self, event: Worker.StateChanged) -> None:
        """Run the render a re-show asked for once the one it found ends."""
        if (
            event.worker is self._render_worker
            and event.state in (WorkerState.SUCCESS, WorkerState.ERROR)
            and self._render_owed
            and self.is_attached
        ):
            self._start_render()

    async def _render_rows(self) -> None:
        import asyncio

        load = self._load_config
        if load is None:
            from tldw_chatbook.config import load_cli_config_and_ensure_existence

            def load():
                return load_cli_config_and_ensure_existence(force_reload=True)

        config = await asyncio.get_running_loop().run_in_executor(None, load)

        deps = self._rag_deps_installed
        if deps is None:
            from tldw_chatbook.Utils.optional_deps import embeddings_rag_deps_installed

            deps = embeddings_rag_deps_installed
        speech_installed_check = self._speech_installed
        if speech_installed_check is None:
            prefill = speech_state.read_speech_prefill(config)
            selection = speech_state.recommended_speech_selection()
            if (
                prefill.provider_id
                == speech_state.routing_policy().parakeet_provider_id
            ):
                resolved = speech_state.resolve_speech_selection(
                    selected_language=prefill.language,
                    selected_precision=prefill.precision or "int8",
                    curated_selections=SpeechSetupStep._curated_selections(),
                )
                if resolved is not None and resolved.model_id == prefill.model_id:
                    selection = resolved

            def speech_installed_check() -> bool:
                # Minor 12: a Quick-track user (who never saw the Speech
                # step) reaching Summary must not cause the managed
                # artifact store's directories to be created on disk --
                # constructing a real ModelArtifactService (what
                # active_managed_parakeet_dir() does internally) mkdirs
                # unconditionally. A read-only existence check first means
                # "nothing was ever installed by anyone" costs zero
                # filesystem writes; only go on to the real check once
                # something has legitimately created the root already.
                if not managed_model_artifact_root().exists():
                    return False
                return (
                    active_managed_parakeet_dir(
                        selection.model_id,
                        selection.precision,
                    )
                    is not None
                )

        speech_runtime_check = self._speech_runtime_installed
        if speech_runtime_check is None:
            from tldw_chatbook.Utils.optional_deps import parakeet_onnx_deps_installed

            speech_runtime_check = parakeet_onnx_deps_installed

        speech_installed = await asyncio.get_running_loop().run_in_executor(
            None, speech_installed_check
        )
        speech_runtime_installed = await asyncio.get_running_loop().run_in_executor(
            None, speech_runtime_check
        )
        from tldw_chatbook.Utils.local_stt_providers import installed_local_providers

        # Review TE-2: probed with the other executor reads, so no await sits
        # between the attachment recheck below and the first paint.
        installed_stt = await asyncio.get_running_loop().run_in_executor(
            None, installed_local_providers
        )
        # TASK-32892: the wizard can be dismissed or advanced while the
        # await above is in flight, and a post-await `query_one` raising
        # out of a worker whose `exit_on_error` defaults to True exits the
        # whole app mid-setup. Recheck, and the launch sites pass
        # exit_on_error=False for everything this recheck cannot see.
        # Qodo review of PR #2799: `is_attached`, not `is_mounted` -- see
        # `ProtectKeysStep._apply_password_worker` for why the latter is inert.
        if not self.is_attached:
            return
        self._sync_defaults_note(config)

        # TASK-21146 (UAT H-1): offer the model-list consent only while no
        # answer is recorded — a rerun after any answer never re-asks.
        try:
            from tldw_chatbook.LLM_Provider_Catalog.model_catalog_settings import (
                load_model_catalog_settings,
            )

            consent_recorded = load_model_catalog_settings(
                config
            ).refresh_consent_recorded
        except Exception:
            consent_recorded = True  # fail closed: never re-ask on a bad read
        try:
            consent_box = self.query_one(
                "#setup-summary-model-catalog-consent", Checkbox
            )
            consent_box.set_class(consent_recorded, "hidden")
            self._model_catalog_consent_offered = not consent_recorded
        except NoMatches:
            self._model_catalog_consent_offered = False

        rows_inputs = {
            "rag_deps_installed": deps(),
            "speech_installed": speech_installed,
            "speech_runtime_installed": speech_runtime_installed,
            "installed_stt": installed_stt,
        }
        server = self._paint_rows(config, rag_model=None, **rows_inputs)
        if server is not None and server.check_due:
            # TASK-34100.21: Settings' reachability check, once per render;
            # it repaints the rows when it answers.
            run_wizard_worker(
                self,
                self._check_tldw_server(),
                exclusive=True,
                group="setup-summary-server-check",
            )
        from tldw_chatbook.config import get_cli_config_path

        # F-D fix: resolving the path and updating the widget were one bare
        # try/except Exception: pass -- ANY failure in either half (a
        # get_cli_config_path() error, or the query_one below) left the
        # footer exactly as compose() first rendered it (""), so the label
        # itself never even appeared, and any real failure vanished with no
        # trace. Resolve the path in its own guarded step with a visible
        # fallback string, so the footer's "Config file:" line always shows
        # SOMETHING and a genuine resolution failure is at least logged
        # instead of silently producing an empty-looking row.
        try:
            config_path_text = str(get_cli_config_path())
        except Exception:
            logger.warning(
                "Summary footer could not resolve the config path", exc_info=True
            )
            config_path_text = "(unknown — see Settings ▸ Diagnostics)"
        try:
            self.query_one("#setup-summary-footer", Static).update(
                "Config file: "
                f"{wizard_state.middle_truncate_path(config_path_text, max(40, (self.size.width or 120) - 18))}\n"
                "Re-run setup any time: Settings ▸ Diagnostics ▸ Run setup wizard."
            )
        except Exception:
            logger.debug("Summary footer widget unavailable to update", exc_info=True)
        # TASK-34100.13: the Search row names the embedding model RAG
        # resolves. Resolving the active profile can take seconds on a cold
        # start, so the rows paint first and the row is completed after.
        rag_model_check = self._rag_model
        if rag_model_check is None:
            from tldw_chatbook.UI.Wizards.first_run_rag_state import (
                resolve_active_embedding_model as rag_model_check,
            )
        rag_model = await asyncio.get_running_loop().run_in_executor(
            None, rag_model_check
        )
        if not self.is_attached or rag_model is None:
            return
        self._paint_rows(config, rag_model=rag_model, **rows_inputs)

    def _tldw_server_row(self, config: Any) -> Any:
        """The tldw server row, read from the runtime-source owner now.

        TASK-34100.21 AC#4: ``app.runtime_policy`` is read at every paint,
        never a value the wizard stored. A host with no runtime policy (an
        embedded test host) reads as no server.
        """
        from datetime import datetime, timezone

        from tldw_chatbook.runtime_policy.server_row import present_server_row

        try:
            state = self.app.runtime_policy.state
        except AttributeError:
            state = None
        return present_server_row(state, config, now=datetime.now(timezone.utc))

    async def _check_tldw_server(self) -> None:
        """Run Settings' reachability check, then repaint from its answer.

        TASK-34100.21: a re-run Summary with a server in use and no answer
        under 5 minutes old measures it the way Settings does
        (``check_server_reachability``, the capability refresh on the loop).
        """
        from tldw_chatbook.UI.Settings_Modules.tldw_server_row import (
            check_server_reachability,
        )

        await check_server_reachability(self.app)
        if self.is_attached and self._paint_inputs is not None:
            config, inputs = self._paint_inputs
            self._paint_rows(config, **inputs)

    def _paint_rows(
        self,
        config: Any,
        *,
        rag_deps_installed: bool,
        speech_installed: bool,
        speech_runtime_installed: bool,
        installed_stt: tuple[str, ...],
        rag_model: Any,
    ) -> Any:
        """Build the read-back rows from ``config`` and paint them.

        Review TE-2: called after an await. App teardown prunes this step's
        children before its worker is cancelled, so ``is_attached`` can hold
        while the widgets are gone; a removed subtree is a no-op, never a
        NoMatches out of the worker.

        Returns:
            The tldw server row painted (TASK-34100.21), or None when the
            widgets are gone.
        """
        rows_widget = next(iter(self.query("#setup-summary-rows").results(Static)), None)
        primary_button = next(iter(self.query("#setup-exit-chat").results(Button)), None)
        if rows_widget is None or primary_button is None:
            return None
        self._paint_inputs = (
            config,
            {
                "rag_deps_installed": rag_deps_installed,
                "speech_installed": speech_installed,
                "speech_runtime_installed": speech_runtime_installed,
                "installed_stt": installed_stt,
                "rag_model": rag_model,
            },
        )
        from tldw_chatbook.UI.Wizards.first_run_setup_state import build_summary_rows

        server = self._tldw_server_row(config)
        rows = build_summary_rows(
            config,
            dict(os.environ),
            rag_deps_installed=rag_deps_installed,
            speech_installed=speech_installed,
            speech_runtime_installed=speech_runtime_installed,
            installed_stt=installed_stt,
            rag_model=rag_model,
            themes=getattr(self.app, "available_themes", None),
            tldw_server=server,
        )
        row_states = {row.label: row.state for row in rows}
        from tldw_chatbook.UI.Wizards.first_run_key_check import (
            listing_key_verified,
            mark_unchecked_listing_keys,
        )
        from tldw_chatbook.UI.Wizards.first_run_setup_state import (
            ROW_CONFIGURED,
            apply_probe_failure_to_summary_rows,
            build_first_run_summary_actions,
        )

        # TASK-21143 (UAT S-1): build_summary_rows reads the config file,
        # where a saved-but-rejected key is indistinguishable from a working
        # one — the exact incident where the summary said "✓ Provider"
        # minutes after the probe got a 401. Overlay what the wizard's own
        # probe learned, and let it flip the primary action to
        # review_provider (the affordance that already existed for the
        # never-saved case).
        probe_failure = ""
        try:
            probe_failure = self.wizard.provider_probe_failure()
        except Exception:
            logger.debug("Summary probe-failure lookup skipped", exc_info=True)
        rows = apply_probe_failure_to_summary_rows(rows, probe_failure)
        staged = getattr(self.wizard, "staged_provider_draft", None)
        skipped = model_skip.skipped_provider(self.wizard)
        provider_named: str | None = None
        if skipped:
            # TASK-34100.7 AC#1: the skip saved the connection; name the model
            # (also after a resume, review r1-02, and after a failed check),
            # unless the unchanged default can already chat (review r2-01).
            rows, provider_named = model_skip.rows_after_skip(
                rows, skipped, row_states, config, probe_failure
            )
            # Review r1 F1: the action follows the rows as painted, so an
            # overlaid '✗ Default model' never offers Start chatting.
            row_states = {
                **row_states,
                **{row.label: row.state for row in rows if row.label in _SKIP_ROWS},
            }
        elif (
            not probe_failure
            and isinstance(staged, wizard_state.FirstRunProviderDraft)
            and row_states.get("Provider") != ROW_CONFIGURED
        ):
            from tldw_chatbook.Chat.provider_catalog import provider_display_name

            provider = provider_display_name(staged.provider)
            rows = tuple(
                replace(
                    row,
                    detail=f"{provider} setup is not saved yet. Select a default model.",
                )
                if row.label == "Provider"
                else row
                for row in rows
            )
        self.review_lands_on_model = model_skip.review_lands_on_model(
            self.wizard, rows, probe_failure
        )
        # TASK-34100.2 AC#3: a key nothing could check (NVIDIA NIM, Novita)
        # reads '– Provider — nvidia (key not checked)', never ✓; OpenRouter
        # and Hugging Face only when their key check really passed. After a
        # Model skip the row's detail is copy, so the skip names its provider.
        rows = mark_unchecked_listing_keys(
            rows,
            key_verified_for=lambda provider: listing_key_verified(
                self.wizard, provider
            ),
            provider=provider_named,
        )
        # TASK-34100.21 AC#3: after every overlay, so none overwrites it and
        # the listing-key mark still reads the bare provider.
        rows = _with_chat_route(rows, server, config, provider_named)

        primary, _, _ = build_first_run_summary_actions(
            provider_configured=row_states.get("Provider") == ROW_CONFIGURED,
            model_configured=row_states.get("Default model") == ROW_CONFIGURED,
            provider_probe_failed=bool(probe_failure),
        )
        self.provider_model_complete = primary == "start_chatting"
        primary_button.label = (
            "Start chatting"
            if self.provider_model_complete
            else "Review provider setup"
        )
        primary_button.tooltip = (
            "Open Console with this provider and model."
            if self.provider_model_complete
            else "Return to Model and choose a default model."
            if self.review_lands_on_model
            else "Return to Provider and finish the connection and model setup."
        )
        # Static.update() parses "[...]" as Rich markup by default, so any
        # bracketed literal in a label/detail (e.g. a package extra name)
        # must be escaped or it silently vanishes from the rendered text.
        lines = [
            f"{row.glyph} {row.label}" + (f" — {row.detail}" if row.detail else "")
            for row in rows
        ]
        # TASK-1266: steps dropped by the compose-crash policy get a reasoned
        # row — the matrix must reflect that an area was never presented, not
        # silently omit it.
        failed_titles = []
        try:
            failed_titles = self.wizard.compose_failed_steps()
        except Exception:
            logger.debug("compose_failed_steps unavailable", exc_info=True)
        lines.extend(
            f"✗ {title} — step couldn't be shown (skipped); configure in Settings"
            for title in failed_titles
        )
        # TASK-34100.12 (a11y-01): attention first, at every size.
        rows_widget.update("\n".join(attention_first(lines)))
        return server

    @on(Button.Pressed, "#setup-exit-chat")
    def _exit_chat(self) -> None:
        if not self.provider_model_complete:
            self.wizard.review_provider_setup(model=self.review_lands_on_model)
            return
        from tldw_chatbook.Constants import TAB_CHAT

        self._finish(TAB_CHAT)

    @on(Button.Pressed, "#setup-exit-library")
    def _exit_library(self) -> None:
        """Finish setup on Library's Import canvas (task-32072)."""
        from tldw_chatbook.Constants import TAB_LIBRARY

        self._finish(TAB_LIBRARY)

    @on(Button.Pressed, "#setup-exit-library-notes")
    def _exit_library_notes(self) -> None:
        """Finish setup on Library's New note view (task-32140)."""
        self._finish(EXIT_ROUTE_LIBRARY_NOTES)

    @on(Button.Pressed, "#setup-exit-home")
    def _exit_home(self) -> None:
        from tldw_chatbook.Constants import TAB_HOME

        self._finish(TAB_HOME)

    @on(Button.Pressed, "#setup-exit-settings")
    def _exit_settings(self) -> None:
        self.wizard.open_provider_settings()

    def _finish(self, exit_route: Optional[str]) -> None:
        self.exit_route = exit_route
        # Deviation from the task brief: the brief calls
        # self.wizard.handle_next() directly, but SetupWizardContainer's
        # handle_next is the @on(Button.Pressed, "#wizard-next") override
        # documented above -- it takes the Button.Pressed event and calls
        # event.prevent_default() on it (required so the base class's own
        # handle_next() doesn't ALSO fire per Textual's whole-MRO @on
        # dispatch; see that method's docstring/comment). Calling
        # handle_next() with no event, or with None, would raise on
        # event.prevent_default(). advance_programmatically() is the
        # extracted body (guard + worker dispatch) with no event
        # dependency, used by both the real button handler and this
        # programmatic exit path, so the dispatch semantics for the actual
        # Next button are unchanged.
        self.wizard.advance_programmatically()

    def preferred_focus(self) -> Optional[Widget]:
        """Land on the primary exit so Enter finishes setup (TASK-21146).

        Without this, whichever widget the async row-render reveals first
        (the consent checkbox) would race the step-change focus fix.
        """
        try:
            return self.query_one("#setup-exit-chat", Button)
        except NoMatches:
            return None

    async def commit(self) -> tuple[bool, str]:
        """Persist the model-list consent answer, when it was offered.

        TASK-21146 (UAT H-1): mirrors _handle_model_catalog_consent's exact
        [model_catalog] contract — the answer is recorded either way, and
        an unchecked box (the default) also disables auto refresh, so the
        Console modal never fires after a completed wizard. Skip setup
        records this same default answer (TASK-34100.10 AC#7).
        """
        if not getattr(self, "_model_catalog_consent_offered", False):
            return True, ""
        try:
            allowed = self.query_one(
                "#setup-summary-model-catalog-consent", Checkbox
            ).value
        except NoMatches:
            return True, ""
        section: Dict[str, Any] = {"refresh_consent_recorded": True}
        if not allowed:
            section["auto_refresh_enabled"] = False
        ok = await self.wizard.commit_config({"model_catalog": section})
        if not ok:
            return False, "Saving the model-list preference failed."
        if allowed:
            # TASK-21150 item (a): match the Console modal's allow path,
            # which refreshes immediately. Recording consent alone left the
            # first session on stale lists with no modal left to trigger
            # the fetch. Failure here is non-fatal: the answer is already
            # saved and the next launch refreshes on schedule.
            try:
                self.wizard.request_model_catalog_refresh()
            except Exception:
                logger.debug("Model catalog refresh request skipped", exc_info=True)
        return True, ""

    def get_step_data(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {"exit_route": self.exit_route}
        if self.query_one("#setup-profile-interview-offer", Checkbox).value:
            result["offer_profile_interview"] = True
        return result
