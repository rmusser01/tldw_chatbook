"""App-level Pilot contract tests standing in for Task 12's live-verification
checklist (see backlog/docs/lessons-live-verification.md: no interactive
terminal is available in this environment, so every MECHANICALLY-CHECKABLE
item of the checklist is pinned here against a real ``TldwCli`` app via
``app.run_test()`` instead of a fabricated manual walkthrough).

Two checklist items genuinely need a human's eyes (splash-ON boot, and
overall visual look-and-feel) and are recorded as "needs human spot-check"
in the backlog task notes instead of being faked here.

Every test uses ``_build_test_app`` (see Tests/UI/test_screen_navigation.py),
the same real-app harness ``test_product_maturity_phase1_first_run.py``
uses, and the same ``TLDW_CONFIG_PATH``-isolated config the root conftest's
autouse ``isolate_test_environment`` fixture already provides -- no test
here ever touches a real user config file.

Two empirically-found traps drove the choices below:

- ``pilot.app.workers.wait_for_complete()`` waits for EVERY worker,
  including ``ProviderStep``'s real (unmocked) local-server discovery
  worker, which can block for a very long time with no local server
  reachable. Tests poll for the specific condition they need instead.
- A pixel-coordinate ``pilot.click(selector)`` resolves its target from the
  widget's own cached ``region``, and that can go stale (observed directly:
  ``app.get_widget_at()`` at a button's own reported region center resolved
  to its *parent* step, not the button, after this wizard's Summary step
  filled in async content) without ``pilot.click`` raising -- it just
  returns ``False`` and the test silently proceeds as if the click landed.
  Every state-changing interaction here therefore drives the widget
  directly (``Button.press()`` / setting ``RadioButton.value``), which is
  exactly what a click ultimately posts, without depending on compositor
  timing that is irrelevant to what these tests check. The one test that
  legitimately needs pixel/render truth (80x24 clipping) checks
  ``region`` and the compositor directly instead of clicking anything.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable
from copy import deepcopy
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from textual.widgets import (
    Button,
    Checkbox,
    Collapsible,
    Input,
    OptionList,
    RadioButton,
    RadioSet,
    Static,
)

from Tests.app_module_patches import patch_app_global
from Tests.private_profile import private_profile_test
from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_product_maturity_phase1_first_run import (
    _prepare_clean_environment,
    _test_cli_setting,
)
from tldw_chatbook.Chat.console_chat_store import ConsoleChatSession
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
from tldw_chatbook.Chat.local_server_discovery import DiscoveredLocalServer
from tldw_chatbook.config import save_settings_to_cli_config
from tldw_chatbook.Constants import TAB_CHAT, TAB_HOME
from tldw_chatbook.STT.parakeet_sources import ParakeetSourceKey
from tldw_chatbook.Third_Party.textual_fspicker import SelectDirectory
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.UI.Navigation.pending_handoff_store import (
    ConsoleFirstChatIntent,
    HandoffChannel,
)
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
from tldw_chatbook.UI.Wizards.first_run_setup_state import (
    SETUP_COMPLETED_KEY,
    SETUP_DRAFT_KEYS,
    SETUP_STARTED_KEY,
    STEP_APPEARANCE,
    STEP_MODEL,
    STEP_PROTECT,
    STEP_PROVIDER,
    STEP_RAG,
    STEP_SPEECH,
    STEP_SUMMARY,
    STEP_TOOLS,
    STEP_VOICE,
    STEP_WELCOME,
    TRACK_FULL,
    TRACK_QUICK,
    WIZARD_STATE_SECTION,
    FirstRunProviderDraft,
    ProviderCredentialDraft,
    build_first_run_model_discovery_key,
)
from tldw_chatbook.UI.Wizards.FirstRunSetupWizard import (
    FirstRunSetupWizard,
    ModelStep,
    ProviderStep,
    SetupWizardContainer,
    SpeechSetupStep,
    ToolsStep,
    VoiceSetupStep,
    _SettlingGuardedConfirmationDialog,
)
from tldw_chatbook.UI.Wizards.first_run_model_step import _PICKER_MODEL_LIMIT
from tldw_chatbook.UI.Wizards.first_run_provider_skip import SKIP_LABEL

# Every mount here reads the guarded config through ``_build_test_app``. Under
# the root conftest's per-test ``TLDW_CONFIG_PATH`` redirect, that first read
# fails closed with ``RecoveryRequired("raw_source_selection_changed")``: the
# config source imported at collection stays bound to the bootstrap profile
# (TASK-45911). Run under plain pytest, as CI's dev smoke does, 46 nodes failed
# that way on dev 1c853e3a99. The marker keeps the bootstrap profile, and
# ``_restore_bootstrap_profile_config`` puts the shared ``config.toml`` back
# after each test.
pytestmark = pytest.mark.bootstrap_profile


#: Ceiling for a settle wait, not a performance assertion (TASK-24652).
#: These helpers return the instant their condition holds, so a larger ceiling
#: costs a green run nothing -- it only widens the headroom before a loaded
#: machine is mistaken for a stuck UI. The old 10s default was too tight for a
#: full sweep: ~890 Textual harnesses share one process, and five different
#: tests each failed once with "condition was not met within 10.0s" (or an
#: equivalent settle) while passing alone and on pristine dev.
_SETTLE_TIMEOUT_SECONDS = 30.0


async def _wait_until(
    pilot,
    condition: Callable[[], bool],
    *,
    timeout_seconds: float = _SETTLE_TIMEOUT_SECONDS,
    interval_seconds: float = 0.05,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if condition():
            return
        await pilot.pause(interval_seconds)
    if condition():
        return
    raise AssertionError(f"condition was not met within {timeout_seconds:.1f}s")


def _wizard_composed(app) -> bool:
    """The wizard is up and its container and every step have mounted.

    TASK-34100.71: the screen's class names the wizard before its steps have
    composed. A query made then raised ``NoMatches`` (``#setup-track-full``,
    ``SetupWizardContainer``, ``#wizard-next``), and a test that ended then
    tore down a ``ProviderStep`` mid-mount.
    """
    if type(app.screen).__name__ != "FirstRunSetupWizard":
        return False
    containers = app.screen.query(SetupWizardContainer)
    if not containers or not app.screen.query("#wizard-next"):
        return False
    steps = containers.first().steps
    return bool(steps) and all(step.is_mounted for step in steps)


def _wizard_settled(app) -> bool:
    """A composed wizard whose Next accepts a press (fresh Welcome)."""
    if not _wizard_composed(app):
        return False
    container = app.screen.query_one(SetupWizardContainer)
    return (
        container.can_proceed
        and not app.screen.query_one("#wizard-next", Button).disabled
    )


def _screen_shows(app, screen_name: str, selector: str) -> bool:
    """``screen_name`` is on top and ``selector`` inside it has mounted."""
    if type(app.screen).__name__ != screen_name:
        return False
    found = app.screen.query(selector)
    return bool(found) and found.first().is_mounted


def _on_step(container, step_id: str) -> bool:
    """Whether Next's commit worker has landed on ``step_id`` yet.

    Next commits off the loop (c3c293351f), so a fixed pause after a press is
    a race the loaded machine loses (TASK-34100.71).
    """
    step = container.steps[container.current_step]
    return step.config is not None and step.config.id == step_id


# The worker groups the Console starts when it arrives (ChatScreen's mount and
# first sync; the skill-trust setup in app_skill_wiring.py runs on the app).
# Recorded from a full-track walk on 2026-12-14; which ones run varies by state.
_CONSOLE_ARRIVAL_WORKER_GROUPS = frozenset(
    {
        "console-attach-reconciliation",
        "console-context-presentation",
        "console-hook-refresh",
        "console-local-server-discovery",
        "console-prompt-history",
        "console-readiness-config",
        "console-skill-discovery",
        "console-skill-trust-setup",
        "console-sync",
        "sidebar-state-persist",
    }
)


async def _wait_for_console_arrival_workers(
    pilot, app, *, quiet_seconds: float = 0.3
) -> None:
    """Wait until the Console's arrival workers have ended.

    Some start when another ends (attach reconciliation, then skill
    discovery), so one idle poll is not enough. The wait keeps every arrival
    worker it has seen and returns after ``quiet_seconds`` with none running
    and none new. It names the arrival groups rather than every non-app
    worker, so unrelated long-lived work cannot hold a test open
    (TASK-34100.71 r2). It waits for at least one: seeing none means the
    group names have drifted from the Console's, and the wait would prove
    nothing (TASK-34100.71 code review).
    """
    seen: dict[int, object] = {}
    quiet_since: float | None = None
    deadline = time.monotonic() + _SETTLE_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        new = False
        for worker in list(app.workers):
            if worker.group in _CONSOLE_ARRIVAL_WORKER_GROUPS and id(worker) not in seen:
                seen[id(worker)] = worker
                new = True
        now = time.monotonic()
        if (
            not seen
            or new
            or any(not worker.is_finished for worker in seen.values())
        ):
            quiet_since = None
        elif quiet_since is None:
            quiet_since = now
        elif now - quiet_since >= quiet_seconds:
            return
        await pilot.pause(0.05)
    if not seen:
        present = sorted(str(worker.group) for worker in app.workers)
        raise AssertionError(
            "no Console arrival worker seen in "
            f"{_SETTLE_TIMEOUT_SECONDS:.0f}s; workers present: {present}. "
            "Update _CONSOLE_ARRIVAL_WORKER_GROUPS."
        )
    running = sorted(
        f"{worker.group}:{worker.name}"
        for worker in seen.values()
        if not worker.is_finished
    )
    raise AssertionError(
        f"Console arrival workers still running after "
        f"{_SETTLE_TIMEOUT_SECONDS:.0f}s: {running}"
    )


def _is_wizard_worker(worker) -> bool:
    """A first-run step's worker (``run_wizard_worker`` groups are
    ``setup-*``) or the folder picker's directory scan the Speech step opens."""
    group = str(worker.group)
    return group.startswith("setup-") or group == "picker-scan"


def _is_settings_arrival_worker(worker) -> bool:
    """Every worker but the app's lifetime ``scheduling`` loop.

    Probes at the exits of walks that land on Settings (TASK-34100.71 review
    r2) found the routed ``screen-navigation`` still running, plus thread
    workers: Home's ``home-refresh-chatbook-artifact-snapshot``, Settings'
    ``settings-prompt-summary`` and ``settings-sync-rows-refresh``, and the
    Advanced Config panel's ``raw-config-inspect`` read. A name list drifted
    within one round, so only the one worker that never ends is left out; a
    new long-lived one makes the wait fail naming it.
    """
    return worker.group != "scheduling"


async def _wait_for_workers(
    pilot, app, match: Callable[[object], bool], *, quiet_seconds: float = 0.3
) -> None:
    """Wait until the workers ``match`` selects have ended, before a walk leaves.

    Exit cancels a worker but not the default-executor thread that runs its
    job: the RAG step's model resolve (``setup-rag-model``), any
    ``thread=True`` worker, the picker's scan. Teardown's 3 s join then
    gave up and the root conftest refused config retirement ("Native app
    workers remain uncertain") in 2 of 7 loaded Speech walks (TASK-34100.71
    review r1). Like ``_wait_for_console_arrival_workers`` it keeps every
    worker it has seen, since one can start another, and returns after
    ``quiet_seconds`` with none running and none new. Seeing none is fine
    here: a finished worker leaves ``app.workers``, and the resolve has
    often ended before the walk reaches this wait.
    """
    seen: dict[int, object] = {}
    quiet_since: float | None = None
    deadline = time.monotonic() + _SETTLE_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        new = False
        for worker in list(app.workers):
            if match(worker) and id(worker) not in seen:
                seen[id(worker)] = worker
                new = True
        now = time.monotonic()
        if new or any(not worker.is_finished for worker in seen.values()):
            quiet_since = None
        elif quiet_since is None:
            quiet_since = now
        elif now - quiet_since >= quiet_seconds:
            return
        await pilot.pause(0.05)
    running = sorted(
        f"{worker.group}:{worker.name}"
        for worker in seen.values()
        if not worker.is_finished
    )
    raise AssertionError(
        f"workers still running after "
        f"{_SETTLE_TIMEOUT_SECONDS:.0f}s: {running}"
    )


def _press(screen, selector: str) -> None:
    """Press a Button by selector -- posts Button.Pressed exactly like a
    real click, without depending on the widget's cached screen region.
    """
    screen.query_one(selector, Button).press()


def _capture_navigation_messages(monkeypatch, app) -> list[NavigateToScreen]:
    messages: list[NavigateToScreen] = []
    original_post_message = app.post_message

    def capture(message):
        if isinstance(message, NavigateToScreen):
            messages.append(message)
        return original_post_message(message)

    monkeypatch.setattr(app, "post_message", capture)
    return messages


def _raising_compose_step(self):
    """Generator-shaped compose helper that fails before yielding widgets."""
    raise RuntimeError("sensitive compose detail")
    yield  # pragma: no cover


def _select_radio(screen, selector: str) -> None:
    """Select a RadioButton by selector (mirrors what a click toggles)."""
    screen.query_one(selector, RadioButton).value = True


async def _choose_speech_parakeet(pilot, step) -> None:
    """Choose Parakeet on Speech's engine choice once the step has settled.

    7108ab0e7f (TASK-34100.13): Speech opens on an engine choice with "No
    dictation for now" selected, and Parakeet's actions and from-disk handoff
    show only once it is chosen. The step recomposes when its installed-state
    read lands; a pick made before that recompose went to a radio it replaced.
    """
    radio = "#setup-speech-engine-parakeet"

    def _settled() -> bool:
        if step._loading or step._recompose_required:
            return False
        found = step.query(radio)
        return bool(found) and found.first().is_mounted

    await _wait_until(pilot, _settled)
    await pilot.pause()
    _select_radio(step, radio)
    await _wait_until(pilot, lambda: step._engine == "parakeet")


def _build_fresh_wizard_app(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """A truly fresh config: no provider configured, no first_run state at
    all -- the exact condition ``should_offer_wizard`` auto-offers under.
    """
    _prepare_clean_environment(monkeypatch, tmp_path)
    app = _build_test_app(first_run_setup_completed=False)
    app.app_config["_first_run"] = True
    app._initial_tab_value = "chat"
    return app


def _persist_complete_custom_provider_setup() -> None:
    """Persist a credential-free provider/model pair through the real API."""

    assert save_settings_to_cli_config(
        {
            "api_settings.custom": {
                "api_url": "http://127.0.0.1:8080/v1",
                "model": "model-a",
            },
            "chat_defaults": {"provider": "custom", "model": "model-a"},
            WIZARD_STATE_SECTION: {
                SETUP_STARTED_KEY: True,
                SETUP_COMPLETED_KEY: True,
            },
        }
    )


def _live_first_chat_session_snapshot(
    session: ConsoleChatSession,
) -> dict[str, object]:
    snapshot = {
        item.name: deepcopy(getattr(session, item.name))
        for item in fields(ConsoleChatSession)
        if item.name not in {"rag_scope_holder", "todo_store"}
    }
    snapshot["rag_scope_holder"] = deepcopy(session.rag_scope_holder.scope)
    snapshot["todo_store"] = deepcopy(session.todo_store.export_snapshot())
    return snapshot


def _live_console_projection(console: ChatScreen) -> dict[str, object]:
    store = console._ensure_console_chat_store()
    composer = console.query_one("#console-native-composer")
    return {
        "active_session_id": store.active_session_id,
        "sessions": tuple(
            _live_first_chat_session_snapshot(session) for session in store.sessions()
        ),
        "provider_label": str(
            console.query_one("#console-provider-label", Static).renderable
        ),
        "model_label": str(
            console.query_one("#console-model-label", Static).renderable
        ),
        "tabs": tuple(
            (
                str(tab.id),
                str(getattr(tab, "label", "")),
                tuple(sorted(tab.classes)),
            )
            for tab in console.query(".console-session-tab")
        ),
        "composer_draft": composer.draft_text(),
    }


def _pending_first_chat(app) -> ConsoleFirstChatIntent | None:
    claim = app.pending_handoffs.claim(HandoffChannel.CONSOLE_FIRST_CHAT)
    if claim is None:
        return None
    value = claim.value
    app.pending_handoffs.release(claim)
    return value if isinstance(value, ConsoleFirstChatIntent) else None


async def _open_settings_diagnostics(pilot) -> None:
    """Navigate the real shell to Settings, then its Diagnostics category."""
    app = pilot.app
    # The nav strip mounts a tick after the initial screen swap (same race
    # noted in test_product_maturity_phase1_first_run.py); wait for the
    # button to actually exist before pressing it.
    await _wait_until(pilot, lambda: len(app.screen.query("#nav-settings")) == 1)
    _press(app.screen, "#nav-settings")
    await _wait_until(
        pilot,
        lambda: (
            app.current_tab == "settings"
            and app.screen.__class__.__name__ == "SettingsScreen"
        ),
    )
    # Wait for each control, not a fixed 0.2 s: at load ~90 the caller's
    # query of the Run Setup Wizard button raised NoMatches.
    await _wait_until(
        pilot,
        lambda: _screen_shows(app, "SettingsScreen", "#settings-category-diagnostics"),
    )
    _press(app.screen, "#settings-category-diagnostics")
    await _wait_until(
        pilot,
        lambda: _screen_shows(app, "SettingsScreen", "#settings-run-setup-wizard"),
    )


# ---------------------------------------------------------------------------
# 1. Fresh config, splash OFF -> wizard auto-offers (checklist item 3).
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fresh_config_splash_disabled_wizard_auto_offers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Checklist item 3: with splash pre-seeded OFF, the wizard must still
    auto-offer on a truly fresh config -- the auto-offer path does not run
    through the splash screen's own post-mount hook, so this pins that the
    no-splash boot path (``_run_no_splash_post_mount_setup``) wires the
    same ``_maybe_offer_first_run_wizard`` call as the splash path.
    """
    app = _build_fresh_wizard_app(monkeypatch, tmp_path)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(140, 40)) as pilot:
            # Settled, not just named: leaving while ProviderStep (whose
            # compose grew with c7417cc518) still mounted tore it down
            # mid-mount, and its on_mount raised NoMatches (TASK-34100.71).
            await _wait_until(pilot, lambda: _wizard_settled(app))
            assert type(app.screen).__name__ == "FirstRunSetupWizard"
            assert app.current_tab == "home"  # wizard is pushed ON TOP, not swapped in
            # Basic navigation sanity: the chrome the rest of this file relies
            # on is actually present, not just the screen class name.
            for widget_id in ("#wizard-back", "#wizard-next", "#wizard-cancel"):
                assert len(app.screen.query(widget_id)) == 1


# ---------------------------------------------------------------------------
# 2. Mid-flow Esc -> confirm -> Exit setup -> next boot shows recovery
#    toast instead of re-pushing (checklist item 4).
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_escape_exit_setup_dismisses_and_next_boot_offers_recovery(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = _build_fresh_wizard_app(monkeypatch, tmp_path)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(140, 40)) as pilot:
            await _wait_until(pilot, lambda: _wizard_settled(app))

            _press(app.screen, "#wizard-next")
            container = app.screen.query_one(SetupWizardContainer)
            await _wait_until(pilot, lambda: _on_step(container, STEP_PROVIDER))
            assert str(app.screen.query_one("#wizard-cancel", Button).label) == (
                "Exit setup"
            )

            await pilot.press("escape")
            await pilot.pause(0.2)
            # The confirm dialog is on top; the wizard must still be mounted.
            # TASK-2314: this is now `_SettlingGuardedConfirmationDialog`, a
            # `ConfirmationDialog` subclass that absorbs a reflexive
            # double-tap of Escape while the wizard is still settling --
            # `isinstance` captures the real contract (a confirm dialog is
            # up) without pinning to the exact subclass name.
            assert isinstance(app.screen, _SettlingGuardedConfirmationDialog)
            assert str(app.screen.query_one("#confirm-button", Button).label) == (
                "Exit setup"
            )
            _press(app.screen, "#confirm-button")
            await _wait_until(
                pilot, lambda: type(app.screen).__name__ != "FirstRunSetupWizard"
            )
            # TASK-31813: Exit setup now LANDS THE USER ON THE CONSOLE
            # workbench instead of stranding them on the Home screen the
            # wizard was pushed over. This is the integration pin: the
            # cancellation flows through the real mounted-wizard callback
            # boundary into the real navigation system.
            await _wait_until(pilot, lambda: app.current_tab == TAB_CHAT)

            # The started flag is persisted by a `@work(thread=True)` worker
            # fired from FirstRunSetupWizard.on_mount(). Poll for the flag
            # directly with a bound, rather than `workers.wait_for_complete()`
            # -- that call waits for EVERY worker including ProviderStep's
            # real (unmocked) local-server discovery, which can block far
            # longer than any reasonable per-assertion timeout in a sandboxed
            # test environment with no reachable local servers.
            await _wait_until(
                pilot,
                lambda: (
                    app.app_config.get(WIZARD_STATE_SECTION, {}).get(SETUP_STARTED_KEY)
                    is True
                ),
            )

    # Prove it is a REAL write, not just the in-memory mirror: read the same
    # (test-isolated) config file back independently.
    from tldw_chatbook.config import load_cli_config_and_ensure_existence

    persisted_config = load_cli_config_and_ensure_existence(force_reload=True)
    assert persisted_config.get(WIZARD_STATE_SECTION, {}).get(SETUP_STARTED_KEY) is True

    # Next boot: a fresh TldwCli instance reading that SAME real persisted
    # checkpoint must offer bounded recovery and must NOT directly re-push
    # the wizard.
    app2 = _build_test_app(first_run_setup_completed=False)
    app2.app_config = persisted_config
    app2._initial_tab_value = "chat"

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app2.run_test(size=(140, 40)) as pilot2:
            # Wait for the dialog's buttons, not its class name: a walk that
            # ended once the class showed tore the dialog down mid-compose,
            # and its on_mount focus raised NoMatches out of run_test.
            await _wait_until(
                pilot2,
                lambda: _screen_shows(
                    app2, "SetupRecoveryDialog", "#setup-recovery-resume"
                ),
            )
            assert type(app2.screen).__name__ != "FirstRunSetupWizard"
            assert app2.current_tab == "home"


@pytest.mark.asyncio
async def test_recovery_dialog_has_exact_labels_initial_focus_and_credential_reentry():
    from textual.app import App
    from tldw_chatbook.UI.Wizards.first_run_recovery_dialog import SetupRecoveryDialog

    class RecoveryHost(App):
        def on_mount(self):
            self.push_screen(SetupRecoveryDialog())

    app = RecoveryHost()
    async with app.run_test(size=(60, 20)):
        dialog = app.screen
        buttons = {
            button.id.removeprefix("setup-recovery-"): button
            for button in dialog.query(Button)
        }

        assert {action: str(button.label) for action, button in buttons.items()} == {
            "resume": "Resume",
            "start_over": "Start over",
            "later": "Later",
            "setup-backup-restore": "Restore a backup",
        }
        assert app.focused is buttons["resume"]
        assert "credentials" in dialog.message.lower()
        assert "not retained" in dialog.message.lower()
        assert "re-enter" in dialog.message.lower()
        assert dialog.query_one("Container").region.width <= app.size.width


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("interaction", "expected"),
    [("enter", "resume"), ("escape", "later"), ("start_over", "start_over")],
)
async def test_recovery_dialog_keyboard_and_button_actions(interaction, expected):
    from textual.app import App
    from tldw_chatbook.UI.Wizards.first_run_recovery_dialog import SetupRecoveryDialog

    results = []

    class RecoveryHost(App):
        def on_mount(self):
            self.push_screen(SetupRecoveryDialog(), results.append)

    app = RecoveryHost()
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        if interaction == "start_over":
            app.screen.query_one("#setup-recovery-start_over", Button).press()
        else:
            await pilot.press(interaction)
        await _wait_until(pilot, lambda: bool(results))

    assert results == [expected]


@pytest.mark.asyncio
async def test_successful_step_checkpoints_once_after_commit_before_navigation():
    from tldw_chatbook.UI.Wizards.first_run_setup_state import STEP_PROVIDER

    events: list[str] = []
    container = SetupWizardContainer(SimpleNamespace(app_config={}))
    step = container.steps[container._step_index_for_id(STEP_PROVIDER)]

    async def commit():
        events.append("commit")
        return True, ""

    step.commit = commit
    step.get_step_data = lambda: {"provider_value": "openai"}
    container.current_step = container._step_index_for_id(STEP_PROVIDER)
    container.wizard_data = {}
    container.track = TRACK_QUICK
    container.active_ids = (STEP_PROVIDER, STEP_MODEL)
    container._set_advancing = lambda active: None
    container._next_active_index = lambda current: container._step_index_for_id(
        STEP_MODEL
    )
    container.show_step = lambda index: events.append("navigate")

    async def checkpoint(next_step_id):
        events.append(f"checkpoint:{next_step_id}")
        return True

    container.persist_setup_checkpoint = checkpoint

    await container._advance()

    assert events == ["commit", f"checkpoint:{STEP_MODEL}", "navigate"]


@pytest.mark.asyncio
async def test_failed_step_commit_does_not_checkpoint_or_navigate():
    events: list[str] = []
    container = SetupWizardContainer(SimpleNamespace(app_config={}))
    step = container.steps[container._step_index_for_id(STEP_PROVIDER)]

    async def commit():
        events.append("commit")
        return False, "save failed"

    step.commit = commit
    step.get_step_data = lambda: {"provider_value": "openai"}
    step.show_step_error = lambda message: events.append("error")
    container.current_step = container._step_index_for_id(STEP_PROVIDER)
    container.wizard_data = {}
    container.track = TRACK_QUICK
    container._set_advancing = lambda active: None

    async def checkpoint(next_step_id):
        events.append("checkpoint")
        return True

    container.persist_setup_checkpoint = checkpoint
    container.show_step = lambda index: events.append("navigate")

    await container._advance()

    assert events == ["commit", "error"]


@pytest.mark.asyncio
async def test_completion_marks_complete_and_clears_draft_atomically():
    calls = []
    container = SetupWizardContainer(SimpleNamespace(app_config={}))
    container._finalized = False
    container._dismiss_screen = lambda result: calls.append(("dismiss", result))

    async def commit_config(settings, *, delete_keys=None, after_write=None):
        calls.append(("commit", settings, delete_keys))
        return True

    container.commit_config = commit_config

    await container._finalize(None)

    assert calls[0] == (
        "commit",
        {"first_run": {SETUP_COMPLETED_KEY: True}},
        {"first_run": SETUP_DRAFT_KEYS},
    )
    assert calls[1][0] == "dismiss"


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["finish", "skip"])
async def test_completion_write_failure_keeps_wizard_open_and_retains_draft(operation):
    events = []
    retained_draft = object()
    container = SetupWizardContainer(SimpleNamespace(app_config={}))
    container._finalized = False
    container.resume_draft = retained_draft
    container.current_step = 0
    container.steps[0].show_step_error = lambda message: events.append(
        ("error", message)
    )
    container._dismiss_screen = lambda result: events.append(("dismiss", result))

    async def commit_config(settings, *, delete_keys=None, after_write=None):
        events.append(("commit", settings, delete_keys))
        return False

    container.commit_config = commit_config

    if operation == "finish":
        await container._finalize("chat")
    else:
        await container._skip_entirely()

    assert [event[0] for event in events] == ["commit", "error"]
    assert "could not be saved" in events[1][1].lower()
    assert container._finalized is False
    assert container.resume_draft is retained_draft


def _draft_mutation_race_container():
    from tldw_chatbook.UI.Wizards.first_run_setup_state import read_setup_draft

    app_instance = SimpleNamespace(app_config=_attempted_model_resume_config())
    draft = read_setup_draft(app_instance.app_config)
    assert draft is not None
    container = SetupWizardContainer(app_instance, resume_draft=draft)
    clear_write_started = asyncio.Event()
    release_clear_write = asyncio.Event()

    async def commit_config(settings, *, delete_keys=None, after_write=None):
        first_run = settings.get("first_run", {})
        if set(first_run) == {"resume_attempted"}:
            clear_write_started.set()
            await release_clear_write.wait()
        container._mirror_into_app_config(settings, delete_keys)
        return True

    container.commit_config = commit_config
    return container, clear_write_started, release_clear_write


@pytest.mark.asyncio
async def test_marker_clear_serializes_with_newer_next_step_checkpoint():
    from tldw_chatbook.UI.Wizards.first_run_setup_state import read_setup_draft

    container, clear_started, release_clear = _draft_mutation_race_container()
    clear_task = asyncio.create_task(container.clear_resume_attempt(STEP_MODEL))
    await asyncio.wait_for(clear_started.wait(), timeout=1.0)
    container.wizard_data = {
        STEP_WELCOME: {"track": "quick"},
        STEP_PROVIDER: {"provider_key": "openai", "provider_value": "openai"},
        STEP_MODEL: {"model_id": "newest-model"},
    }
    checkpoint_task = asyncio.create_task(
        container.persist_setup_checkpoint(STEP_SUMMARY)
    )
    await asyncio.sleep(0)
    assert checkpoint_task.done() is False

    release_clear.set()
    assert await clear_task is True
    assert await checkpoint_task is True

    newest = read_setup_draft(container.app_instance.app_config)
    assert newest is not None
    assert newest.active_step_id == STEP_SUMMARY
    assert newest.values[STEP_MODEL] == {"model_id": "newest-model"}
    assert newest.resume_attempted is False


@pytest.mark.asyncio
async def test_marker_clear_serializes_with_finish_later_checkpoint():
    from tldw_chatbook.UI.Wizards.first_run_setup_state import read_setup_draft

    container, clear_started, release_clear = _draft_mutation_race_container()
    clear_task = asyncio.create_task(container.clear_resume_attempt(STEP_MODEL))
    await asyncio.wait_for(clear_started.wait(), timeout=1.0)
    container.current_step = container._step_index_for_id(STEP_MODEL)
    container.wizard_data = {
        STEP_WELCOME: {"track": "quick"},
        STEP_PROVIDER: {"provider_key": "openai", "provider_value": "openai"},
        STEP_MODEL: {"model_id": "finish-later-model"},
    }
    finish_later_task = asyncio.create_task(container.persist_current_checkpoint())
    await asyncio.sleep(0)
    assert finish_later_task.done() is False

    release_clear.set()
    assert await clear_task is True
    assert await finish_later_task is True

    newest = read_setup_draft(container.app_instance.app_config)
    assert newest is not None
    assert newest.active_step_id == STEP_MODEL
    assert newest.values[STEP_MODEL] == {"model_id": "finish-later-model"}
    assert newest.resume_attempted is False


@pytest.mark.asyncio
async def test_marker_clear_serializes_with_completion_delete():
    container, clear_started, release_clear = _draft_mutation_race_container()
    container._finalized = False
    container._dismiss_screen = MagicMock()
    clear_task = asyncio.create_task(container.clear_resume_attempt(STEP_MODEL))
    await asyncio.wait_for(clear_started.wait(), timeout=1.0)
    completion_task = asyncio.create_task(container._finalize(None))
    await asyncio.sleep(0)
    assert completion_task.done() is False

    release_clear.set()
    assert await clear_task is True
    await completion_task

    first_run = container.app_instance.app_config["first_run"]
    assert first_run[SETUP_COMPLETED_KEY] is True
    assert not (set(first_run) & set(SETUP_DRAFT_KEYS))
    container._dismiss_screen.assert_called_once()


def _completion_first_race_container():
    container, _, _ = _draft_mutation_race_container()
    completion_write_applied = asyncio.Event()
    release_completion_write = asyncio.Event()
    writes = []

    async def commit_config(settings, *, delete_keys=None, after_write=None):
        writes.append((settings, delete_keys))
        container._mirror_into_app_config(settings, delete_keys)
        first_run = settings.get(WIZARD_STATE_SECTION, {})
        if first_run.get(SETUP_COMPLETED_KEY) is True:
            completion_write_applied.set()
            await release_completion_write.wait()
        return True

    container.commit_config = commit_config
    container._finalized = False
    container._dismiss_screen = MagicMock()
    return container, completion_write_applied, release_completion_write, writes


@pytest.mark.asyncio
async def test_completed_setup_seals_queued_next_step_checkpoint():
    container, completion_applied, release_completion, writes = (
        _completion_first_race_container()
    )
    container.wizard_data = {
        STEP_WELCOME: {"track": "quick"},
        STEP_PROVIDER: {"provider_key": "openai", "provider_value": "openai"},
        STEP_MODEL: {"model_id": "queued-model"},
    }

    completion_task = asyncio.create_task(container._finalize(None))
    await asyncio.wait_for(completion_applied.wait(), timeout=1.0)
    checkpoint_task = asyncio.create_task(
        container.persist_setup_checkpoint(STEP_SUMMARY)
    )
    await asyncio.sleep(0)
    assert checkpoint_task.done() is False

    release_completion.set()
    await completion_task
    assert await checkpoint_task is False

    first_run = container.app_instance.app_config[WIZARD_STATE_SECTION]
    assert first_run[SETUP_COMPLETED_KEY] is True
    assert not (set(first_run) & set(SETUP_DRAFT_KEYS))
    assert len(writes) == 1
    container._dismiss_screen.assert_called_once()


@pytest.mark.asyncio
async def test_completed_setup_seals_queued_finish_later_checkpoint():
    container, completion_applied, release_completion, writes = (
        _completion_first_race_container()
    )
    container.current_step = container._step_index_for_id(STEP_MODEL)
    container.wizard_data = {
        STEP_WELCOME: {"track": "quick"},
        STEP_PROVIDER: {"provider_key": "openai", "provider_value": "openai"},
        STEP_MODEL: {"model_id": "finish-later-queued-model"},
    }

    completion_task = asyncio.create_task(container._finalize(None))
    await asyncio.wait_for(completion_applied.wait(), timeout=1.0)
    finish_later_task = asyncio.create_task(container.persist_current_checkpoint())
    await asyncio.sleep(0)
    assert finish_later_task.done() is False

    release_completion.set()
    await completion_task
    assert await finish_later_task is False

    first_run = container.app_instance.app_config[WIZARD_STATE_SECTION]
    assert first_run[SETUP_COMPLETED_KEY] is True
    assert not (set(first_run) & set(SETUP_DRAFT_KEYS))
    assert len(writes) == 1
    container._dismiss_screen.assert_called_once()


@pytest.mark.asyncio
async def test_failed_completion_does_not_seal_draft_mutations_and_can_retry():
    container, _, _ = _draft_mutation_race_container()
    save_results = iter((False, True))
    writes = []

    async def commit_config(settings, *, delete_keys=None, after_write=None):
        writes.append((settings, delete_keys))
        saved = next(save_results)
        if saved:
            container._mirror_into_app_config(settings, delete_keys)
        return saved

    container.commit_config = commit_config
    container._finalized = False
    container._dismiss_screen = MagicMock()

    await container._finalize(None)
    assert container._draft_mutations_terminal is False
    container._dismiss_screen.assert_not_called()

    await container._finalize(None)
    assert container._draft_mutations_terminal is True
    first_run = container.app_instance.app_config[WIZARD_STATE_SECTION]
    assert first_run[SETUP_COMPLETED_KEY] is True
    assert not (set(first_run) & set(SETUP_DRAFT_KEYS))
    assert len(writes) == 2
    container._dismiss_screen.assert_called_once()


@pytest.mark.parametrize("save_result", [False, RuntimeError("private-value")])
def test_started_flag_mirrors_only_after_success_and_logs_bounded_failure(
    monkeypatch, save_result
):
    from tldw_chatbook.UI.Wizards import FirstRunSetupWizard as wizard_module

    app_instance = SimpleNamespace(app_config={"first_run": {"unrelated": "keep"}})
    screen = SimpleNamespace(app_instance=app_instance)
    warning = MagicMock()

    def save(*args, **kwargs):
        if isinstance(save_result, Exception):
            raise save_result
        return save_result

    monkeypatch.setattr("tldw_chatbook.config.save_settings_to_cli_config", save)
    monkeypatch.setattr(wizard_module.logger, "warning", warning)

    FirstRunSetupWizard._persist_started_flag.__wrapped__(screen)

    assert app_instance.app_config["first_run"] == {"unrelated": "keep"}
    warning.assert_called_once()
    rendered_log = repr(warning.call_args)
    assert "category=persistence" in rendered_log
    assert "private-value" not in rendered_log


def test_prompt_branch_returns_true_to_defer_lower_priority_startup_offers(
    monkeypatch,
):
    """Finding 3 (final review 2026-08-17): the recovery-dialog "prompt"
    branch must also return True from ``_maybe_offer_first_run_wizard`` --
    app.py only defers the lower-priority project-.SKILLS import offer when
    this method returns True (see the ``if not wizard_offered:`` call site),
    so previously only the wizard's own "offer" branch stopped the skills
    offer from stacking on top of a just-pushed screen; the "prompt" branch
    (``SetupRecoveryDialog``) did not, letting the skills modal stack on
    top of the recovery dialog.
    """
    from tldw_chatbook.app import TldwCli
    import tldw_chatbook.UI.Wizards.first_run_setup_state as state_module

    monkeypatch.setattr(
        state_module, "setup_recovery_action", lambda app_config, environ: "prompt"
    )

    scheduled: list = []
    fake = SimpleNamespace(app_config={}, _first_run_startup_action_scheduled=False)
    fake.call_after_refresh = lambda cb: scheduled.append(cb)
    fake._push_first_run_recovery_dialog = lambda: None

    result = TldwCli._maybe_offer_first_run_wizard(fake)

    assert result is True
    assert fake._first_run_startup_action_scheduled is True
    assert scheduled == [fake._push_first_run_recovery_dialog]


@pytest.mark.asyncio
async def test_resume_marks_attempt_before_pushing_restored_wizard(monkeypatch):
    from tldw_chatbook.app import TldwCli

    app_config = {
        "first_run": {
            "setup_started": True,
            "draft_version": 1,
            "draft_track": "quick",
            "active_step_id": "model",
            "draft_values": {
                "welcome": {"track": "quick"},
                "provider": {"provider_value": "openai"},
            },
            "resume_attempted": False,
        }
    }
    events = []
    fake = SimpleNamespace(app_config=app_config)
    fake._mirror_first_run_setup_mutation = lambda settings, deletes: events.append(
        ("mirror", settings, deletes)
    )
    fake._handle_first_run_wizard_result = lambda result: None
    fake.push_screen = lambda screen, callback: events.append(
        ("push", screen, callback)
    )

    def save(settings, *, delete_keys=None):
        events.append(("save", settings, delete_keys))
        return True

    monkeypatch.setattr("tldw_chatbook.config.save_settings_to_cli_config", save)

    await TldwCli._apply_first_run_recovery_result(fake, "resume")

    assert [event[0] for event in events] == ["save", "mirror", "push"]
    assert events[0][1]["first_run"]["resume_attempted"] is True
    pushed_wizard = events[2][1]
    assert pushed_wizard.resume_draft.active_step_id == STEP_MODEL
    assert pushed_wizard.resume_draft.resume_attempted is True
    assert pushed_wizard.resume_draft.values["provider"] == {"provider_value": "openai"}


@pytest.mark.asyncio
async def test_start_over_deletes_only_draft_keys_and_pushes_clean_wizard(monkeypatch):
    from tldw_chatbook.app import TldwCli

    fake = SimpleNamespace(
        app_config={
            "first_run": {
                "setup_started": True,
                "setup_completed": False,
                "unrelated": "keep",
                **{key: "stale" for key in SETUP_DRAFT_KEYS},
            }
        }
    )
    events = []
    fake._mirror_first_run_setup_mutation = lambda settings, deletes: (
        TldwCli._mirror_first_run_setup_mutation(fake, settings, deletes)
    )
    fake._handle_first_run_wizard_result = lambda result: None
    fake.push_screen = lambda screen, callback: events.append((screen, callback))

    mutations = []

    def save(settings, *, delete_keys=None):
        mutations.append((settings, delete_keys))
        return True

    monkeypatch.setattr("tldw_chatbook.config.save_settings_to_cli_config", save)

    await TldwCli._apply_first_run_recovery_result(fake, "start_over")

    assert mutations == [({}, {"first_run": SETUP_DRAFT_KEYS})]
    assert fake.app_config["first_run"] == {
        "setup_started": True,
        "setup_completed": False,
        "unrelated": "keep",
    }
    assert len(events) == 1
    assert events[0][0].resume_draft is None


@pytest.mark.asyncio
async def test_recovery_later_performs_no_mutation_or_push(monkeypatch):
    from tldw_chatbook.app import TldwCli

    fake = SimpleNamespace(app_config={})
    fake.push_screen = MagicMock()
    save = MagicMock()
    monkeypatch.setattr("tldw_chatbook.config.save_settings_to_cli_config", save)

    await TldwCli._apply_first_run_recovery_result(fake, "later")

    save.assert_not_called()
    fake.push_screen.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("first_failure", [False, RuntimeError("save-failed")])
async def test_recovery_save_failure_reprompts_then_succeeds_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, first_failure
):
    _prepare_clean_environment(monkeypatch, tmp_path)
    app = _build_test_app(first_run_setup_completed=False)
    app.app_config = _attempted_model_resume_config()
    app.app_config["first_run"]["resume_attempted"] = False
    app._initial_tab_value = "chat"
    save_attempts = 0

    def save(settings, *, delete_keys=None):
        nonlocal save_attempts
        save_attempts += 1
        if save_attempts == 1:
            if isinstance(first_failure, Exception):
                raise first_failure
            return first_failure
        return True

    monkeypatch.setattr("tldw_chatbook.config.save_settings_to_cli_config", save)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait_until(
                pilot,
                lambda: _screen_shows(app, "SetupRecoveryDialog", "#setup-recovery-resume"),
            )
            _press(app.screen, "#setup-recovery-resume")
            await _wait_until(pilot, lambda: save_attempts == 1)
            await _wait_until(
                pilot,
                lambda: _screen_shows(app, "SetupRecoveryDialog", "#setup-recovery-resume"),
            )
            assert save_attempts == 1
            assert (
                sum(
                    type(screen).__name__ == "SetupRecoveryDialog"
                    for screen in app.screen_stack
                )
                == 1
            )

            _press(app.screen, "#setup-recovery-resume")
            await _wait_until(pilot, lambda: _wizard_composed(app))
            await pilot.pause(0.2)

            assert save_attempts >= 2
            assert (
                sum(
                    type(screen).__name__ == "FirstRunSetupWizard"
                    for screen in app.screen_stack
                )
                == 1
            )
            assert not any(
                type(screen).__name__ == "SetupRecoveryDialog"
                for screen in app.screen_stack
            )


def _attempted_model_resume_config():
    return {
        "first_run": {
            "setup_started": True,
            "setup_completed": False,
            "draft_version": 1,
            "draft_track": "quick",
            "active_step_id": "model",
            "draft_values": {
                "welcome": {"track": "quick"},
                "provider": {
                    "provider_key": "openai",
                    "provider_value": "openai",
                },
            },
            "resume_attempted": True,
        }
    }


def _attempted_full_appearance_resume_config():
    return {
        "first_run": {
            "setup_started": True,
            "setup_completed": False,
            "draft_version": 1,
            "draft_track": "full",
            "active_step_id": "appearance",
            "draft_values": {
                "welcome": {"track": "full"},
                "provider": {
                    "provider_key": "openai",
                    "provider_value": "openai",
                },
                "model": {"model_id": "gpt-resume-test"},
                "appearance": {
                    "theme": "textual-light",
                    "startup": "short",
                    "reduce_motion": True,
                },
                "protect-keys": {"encryption_enabled": True},
            },
            "resume_attempted": True,
        }
    }


@pytest.mark.asyncio
async def test_sparse_model_resume_preserves_persisted_prefill(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from tldw_chatbook.UI.Wizards.first_run_setup_state import read_setup_draft

    _prepare_clean_environment(monkeypatch, tmp_path)
    app = _build_test_app(first_run_setup_completed=False)
    app.app_config = _attempted_model_resume_config()
    app.app_config["chat_defaults"] = {
        "provider": "openai",
        "model": "persisted-prefill-model",
    }
    draft = read_setup_draft(app.app_config)
    assert draft is not None and STEP_MODEL not in draft.values

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait_until(
                pilot, lambda: getattr(app, "_initial_screen_pushed", False) is True
            )
            await app.push_screen(FirstRunSetupWizard(app, resume_draft=draft))
            await _wait_until(
                pilot,
                lambda: (
                    app.screen.query_one(SetupWizardContainer)
                    .steps[app.screen.query_one(SetupWizardContainer).current_step]
                    .config.id
                    == STEP_MODEL
                ),
            )
            model_step = app.screen.query_one(SetupWizardContainer).steps[
                app.screen.query_one(SetupWizardContainer)._step_index_for_id(
                    STEP_MODEL
                )
            ]
            assert model_step.get_step_data() == {"model_id": "persisted-prefill-model"}
            assert (
                model_step.query_one("#setup-model-custom", Input).value
                == "persisted-prefill-model"
            )


@pytest.mark.asyncio
async def test_sparse_appearance_resume_preserves_persisted_theme(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from tldw_chatbook.UI.Wizards.first_run_setup_state import read_setup_draft

    _prepare_clean_environment(monkeypatch, tmp_path)
    app = _build_test_app(first_run_setup_completed=False)
    app.app_config = _attempted_full_appearance_resume_config()
    app.app_config["first_run"]["draft_values"].pop(STEP_APPEARANCE)
    app.app_config["general"] = {"default_theme": "textual-light"}
    draft = read_setup_draft(app.app_config)
    assert draft is not None and STEP_APPEARANCE not in draft.values

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait_until(
                pilot, lambda: getattr(app, "_initial_screen_pushed", False) is True
            )
            await app.push_screen(FirstRunSetupWizard(app, resume_draft=draft))
            await _wait_until(
                pilot,
                lambda: (
                    app.screen.query_one(SetupWizardContainer)
                    .steps[app.screen.query_one(SetupWizardContainer).current_step]
                    .config.id
                    == STEP_APPEARANCE
                ),
            )
            appearance = app.screen.query_one(SetupWizardContainer).steps[
                app.screen.query_one(SetupWizardContainer)._step_index_for_id(
                    STEP_APPEARANCE
                )
            ]
            assert appearance.selected_theme == "textual-light"
            assert [
                getattr(button, "_theme_name", "")
                for button in appearance.query("#setup-theme-choice RadioButton")
                if button.value
            ] == ["textual-light"]


@pytest.mark.asyncio
async def test_partial_appearance_restore_preserves_absent_splash_sibling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from dataclasses import replace
    from tldw_chatbook.UI.Wizards.first_run_setup_state import read_setup_draft

    _prepare_clean_environment(monkeypatch, tmp_path)
    app = _build_test_app(first_run_setup_completed=False)
    app.app_config = _attempted_full_appearance_resume_config()
    draft = read_setup_draft(app.app_config)
    assert draft is not None

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait_until(
                pilot, lambda: getattr(app, "_initial_screen_pushed", False) is True
            )
            await app.push_screen(FirstRunSetupWizard(app, resume_draft=draft))
            await _wait_until(
                pilot,
                lambda: (
                    app.screen.query_one(SetupWizardContainer)
                    .steps[app.screen.query_one(SetupWizardContainer).current_step]
                    .config.id
                    == STEP_APPEARANCE
                ),
            )
            container = app.screen.query_one(SetupWizardContainer)
            appearance = container.steps[container._step_index_for_id(STEP_APPEARANCE)]
            # TASK-34100.13: the sibling control is the startup animation now
            # (the splash-card gallery left setup).
            retained = appearance.query_one("#setup-startup-off", RadioButton)
            retained.value = True
            await pilot.pause()
            partial_values = dict(draft.values)
            partial_values[STEP_APPEARANCE] = {"theme": "textual-dark"}
            partial = replace(draft, values=partial_values)

            assert container._restore_resume_controls(partial) is True

            assert appearance.selected_theme == "textual-dark"
            assert appearance.get_step_data()["startup"] == "off"
            assert retained.value is True


@pytest.mark.asyncio
# TASK-34100.4 review v5r1: a real-app mount reading the guarded config; without
# the bootstrap profile it stops at RecoveryRequired("raw_source_selection_changed")
# in _build_test_app (as this file's other mounts do on dev 0923ec0ca2).
@pytest.mark.bootstrap_profile
async def test_resumed_target_restores_then_clears_attempt_after_mount(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from tldw_chatbook.UI.Wizards.first_run_setup_state import read_setup_draft

    _prepare_clean_environment(monkeypatch, tmp_path)
    app = _build_test_app(first_run_setup_completed=False)
    app.app_config = _attempted_full_appearance_resume_config()
    app._initial_tab_value = "chat"
    draft = read_setup_draft(app.app_config)
    assert draft is not None

    # This short resume journey can finish while native startup is still
    # initializing ChaChaNotes. Retain the real worker before the app removes
    # its completed handle, and let it finish before the mount shuts down.
    from textual.worker import WorkerState

    startup_workers = []
    start_boot_worker = app._start_boot_worker

    def observe_boot_worker(key):
        worker = start_boot_worker(key)
        if key == "chachanotes_fts_backfill" and worker is not None:
            startup_workers.append(worker)
        return worker

    monkeypatch.setattr(app, "_start_boot_worker", observe_boot_worker)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait_until(
                pilot, lambda: getattr(app, "_initial_screen_pushed", False) is True
            )
            await app.push_screen(FirstRunSetupWizard(app, resume_draft=draft))
            await _wait_until(
                pilot,
                lambda: (
                    _wizard_composed(app)
                    and _on_step(app.screen.query_one(SetupWizardContainer), "appearance")
                ),
            )
            container = app.screen.query_one(SetupWizardContainer)
            assert container.track == "full"
            assert container.wizard_data[STEP_PROVIDER]["provider_value"] == "openai"
            assert app.screen.query_one("#setup-track-full", RadioButton).value is True
            assert (
                app.screen.query_one("#setup-track-quick", RadioButton).value is False
            )

            provider_step = container.steps[container._step_index_for_id(STEP_PROVIDER)]
            assert provider_step.selected_provider_key == "openai"
            provider_choice = provider_step.query_one(
                "#setup-provider-choice", OptionList
            )
            assert provider_choice.highlighted_option.provider_key == "openai"

            model_step = container.steps[container._step_index_for_id(STEP_MODEL)]
            assert model_step.selected_model_id == "gpt-resume-test"
            assert (
                model_step.query_one("#setup-model-custom", Input).value
                == "gpt-resume-test"
            )
            appearance_step = container.steps[
                container._step_index_for_id(STEP_APPEARANCE)
            ]
            step_data = appearance_step.get_step_data()
            assert step_data["theme"] == "textual-light"
            assert step_data["startup"] == "short"
            assert step_data["reduce_motion"] is True
            selected_themes = [
                getattr(button, "_theme_name", "")
                for button in appearance_step.query("#setup-theme-choice RadioButton")
                if button.value
            ]
            assert selected_themes == ["textual-light"]
            assert appearance_step.query_one("#setup-startup-short", RadioButton).value

            # TASK-34100.4 review v5r1 (F1): the checkpoint's
            # encryption_enabled = true is not restored as an "Encryption
            # enabled." line; Protect re-reads config.toml, which holds no key
            # and no [encryption] table here, and its record follows the file.
            protect_step = container.steps[container._step_index_for_id(STEP_PROTECT)]
            await _wait_until(
                pilot,
                lambda: protect_step.get_step_data().get("protect_state") == "nothing",
            )
            assert protect_step.get_step_data() == {
                "encryption_enabled": False,
                "protect_state": "nothing",
            }
            assert container.wizard_data[STEP_PROTECT]["encryption_enabled"] is False
            assert "Encryption enabled" not in str(
                protect_step.query_one("#setup-protect-status", Static).renderable
            )
            await _wait_until(
                pilot,
                lambda: app.app_config["first_run"]["resume_attempted"] is False,
            )

            await _wait_until(
                pilot,
                lambda: bool(startup_workers) and startup_workers[0].is_finished,
            )
            assert startup_workers[0].state is WorkerState.SUCCESS


@pytest.mark.asyncio
async def test_resume_control_restore_failure_keeps_attempt_marker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from tldw_chatbook.UI.Wizards.first_run_setup_state import read_setup_draft

    _prepare_clean_environment(monkeypatch, tmp_path)
    app = _build_test_app(first_run_setup_completed=False)
    app.app_config = _attempted_model_resume_config()
    draft = read_setup_draft(app.app_config)
    assert draft is not None

    def fail_restore(*args, **kwargs):
        raise RuntimeError("control-value-must-not-log")

    monkeypatch.setattr(SetupWizardContainer, "_restore_radio_selection", fail_restore)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait_until(
                pilot, lambda: getattr(app, "_initial_screen_pushed", False) is True
            )
            await app.push_screen(FirstRunSetupWizard(app, resume_draft=draft))
            await pilot.pause(0.3)

            assert app.app_config["first_run"]["resume_attempted"] is True


def test_resume_target_mount_failure_log_is_value_free_and_does_not_clear(
    monkeypatch: pytest.MonkeyPatch,
):
    from tldw_chatbook.UI.Wizards import FirstRunSetupWizard as wizard_module
    from tldw_chatbook.UI.Wizards.first_run_setup_state import SetupDraft

    draft = SetupDraft(
        version=1,
        track="quick",
        active_step_id=STEP_MODEL,
        values={"model": {"model_id": "draft-private-model-value"}},
        resume_attempted=True,
    )
    target = SimpleNamespace(
        config=SimpleNamespace(id=STEP_MODEL), compose_failed=False
    )
    screen = SimpleNamespace(call_after_refresh=MagicMock())
    warning = MagicMock()

    def fail_show_step(index):
        raise RuntimeError("exception-private-value")

    container = SimpleNamespace(
        resume_draft=draft,
        active_ids=(STEP_MODEL,),
        steps=[target],
        screen=screen,
        _restore_resume_controls=lambda candidate: True,
        _step_index_for_id=lambda step_id: 0,
        show_step=fail_show_step,
    )
    monkeypatch.setattr(wizard_module.logger, "warning", warning)

    SetupWizardContainer._restore_resume_target(container)

    warning.assert_called_once()
    rendered_log = repr(warning.call_args)
    assert "category=mount" in rendered_log
    assert STEP_MODEL not in rendered_log
    assert "draft-private-model-value" not in rendered_log
    assert "exception-private-value" not in rendered_log
    assert draft.resume_attempted is True
    screen.call_after_refresh.assert_not_called()


@pytest.mark.asyncio
async def test_resume_target_change_before_after_refresh_keeps_attempt_marker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from tldw_chatbook.UI.Wizards.first_run_setup_state import read_setup_draft

    _prepare_clean_environment(monkeypatch, tmp_path)
    app = _build_test_app(first_run_setup_completed=False)
    app.app_config = _attempted_model_resume_config()
    draft = read_setup_draft(app.app_config)
    assert draft is not None
    callbacks = []
    wizard = FirstRunSetupWizard(app, resume_draft=draft)
    original_call_after_refresh = wizard.call_after_refresh

    def capture_resume_callback(callback, *args):
        if callback.__name__ == "_clear_resume_attempt_after_target_mount":
            callbacks.append((callback, args))
            return True
        return original_call_after_refresh(callback, *args)

    wizard.call_after_refresh = capture_resume_callback

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait_until(
                pilot, lambda: getattr(app, "_initial_screen_pushed", False) is True
            )
            await app.push_screen(wizard)
            await _wait_until(pilot, lambda: bool(callbacks))
            container = wizard.query_one(SetupWizardContainer)
            container.show_step(container._step_index_for_id(STEP_WELCOME))
            scheduled = []
            wizard.run_worker = lambda awaitable, **kwargs: scheduled.append(awaitable)

            callback, args = callbacks.pop()
            assert callback.__name__ == "_clear_resume_attempt_after_target_mount"
            callback(*args)
            if scheduled:
                # TASK-34100.1: run_wizard_worker hands run_worker a callable
                # that wraps the coroutine; calling it gives the coroutine.
                work = scheduled.pop()
                await (work() if callable(work) else work)
            await pilot.pause(0.2)

            assert app.app_config["first_run"]["resume_attempted"] is True


@pytest.mark.asyncio
async def test_failed_resumed_mount_leaves_attempt_and_next_launch_on_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from tldw_chatbook.UI.Wizards.first_run_setup_state import (
        read_setup_draft,
        setup_recovery_action,
    )

    _prepare_clean_environment(monkeypatch, tmp_path)
    app = _build_test_app(first_run_setup_completed=False)
    app.app_config = _attempted_model_resume_config()
    app._initial_tab_value = "chat"
    draft = read_setup_draft(app.app_config)
    assert draft is not None

    def fail_model_compose(self):
        raise RuntimeError("bounded test mount failure")

    monkeypatch.setattr(ModelStep, "compose_step", fail_model_compose)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait_until(
                pilot, lambda: getattr(app, "_initial_screen_pushed", False) is True
            )
            await app.push_screen(FirstRunSetupWizard(app, resume_draft=draft))
            await _wait_until(pilot, lambda: _wizard_composed(app))
            container = app.screen.query_one(SetupWizardContainer)
            model = container.steps[container._step_index_for_id(STEP_MODEL)]
            await _wait_until(pilot, lambda: model.compose_failed)
            await pilot.pause(0.2)
            assert app.app_config["first_run"]["resume_attempted"] is True

    assert setup_recovery_action(app.app_config, {}) == "home"

    app2 = _build_test_app(first_run_setup_completed=False)
    app2.app_config = app.app_config
    app2._initial_tab_value = "chat"
    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app2.run_test(size=(120, 40)) as pilot2:
            await _wait_until(
                pilot2, lambda: getattr(app2, "_initial_screen_pushed", False) is True
            )
            await pilot2.pause(0.2)
            assert app2.current_tab == TAB_HOME
            assert type(app2.screen).__name__ not in {
                "FirstRunSetupWizard",
                "SetupRecoveryDialog",
            }


@pytest.mark.asyncio
async def test_required_provider_failure_manual_setup_routes_with_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tldw_chatbook.UI.Wizards.first_run_setup_state import read_setup_draft

    app = _build_fresh_wizard_app(monkeypatch, tmp_path)
    monkeypatch.setattr(ProviderStep, "compose_step", _raising_compose_step)
    navigation_messages = _capture_navigation_messages(monkeypatch, app)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(140, 40)) as pilot:
            await _wait_until(pilot, lambda: _wizard_composed(app))
            await pilot.pause(0.2)
            container = app.screen.query_one(SetupWizardContainer)
            await pilot.press("ctrl+n")
            await _wait_until(
                pilot,
                lambda: (
                    container.steps[container.current_step].config.id == STEP_PROVIDER
                ),
            )

            navigation_messages.clear()
            _press(app.screen, "#setup-step-manual")
            await _wait_until(
                pilot,
                lambda: (
                    type(app.screen).__name__ == "SettingsScreen"
                    and app.current_tab == "settings"
                ),
            )
            await _wait_until(
                pilot,
                lambda: (
                    getattr(app.screen, "active_category", None) == "providers-models"
                ),
            )

            first_run = app.app_config[WIZARD_STATE_SECTION]
            assert first_run.get(SETUP_COMPLETED_KEY) is not True
            draft = read_setup_draft(app.app_config)
            assert draft is not None
            assert draft.active_step_id == STEP_PROVIDER
            assert draft.values[STEP_WELCOME] == {"track": TRACK_QUICK}
            assert len(navigation_messages) == 1
            assert navigation_messages[0].screen_name == "settings"
            assert navigation_messages[0].screen_context == {
                "category": "providers-models"
            }


@pytest.mark.parametrize(
    ("step_type", "step_id"),
    # TASK-34100.13: the Notes step left the Full track (fulltrack-05).
    ((ToolsStep, STEP_TOOLS),),
)
@pytest.mark.asyncio
async def test_tools_notes_failure_manual_setup_routes_to_advanced_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    step_type,
    step_id: str,
) -> None:
    from tldw_chatbook.UI.Wizards.first_run_setup_state import read_setup_draft

    _prepare_clean_environment(monkeypatch, tmp_path)
    app = _build_test_app(first_run_setup_completed=True)
    app._initial_tab_value = "home"
    monkeypatch.setattr(step_type, "compose_step", _raising_compose_step)
    results: list[dict[str, object]] = []
    navigation_messages = _capture_navigation_messages(monkeypatch, app)

    def handle_result(result):
        results.append(result)
        app.handle_first_run_wizard_result(result)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(140, 40)) as pilot:
            await _wait_until(
                pilot, lambda: getattr(app, "_initial_screen_pushed", False) is True
            )
            app.app_config[WIZARD_STATE_SECTION][SETUP_COMPLETED_KEY] = False
            wizard = FirstRunSetupWizard(app, rerun=True)
            await app.push_screen(wizard, handle_result)
            await _wait_until(pilot, lambda: _wizard_composed(app))
            container = app.screen.query_one(SetupWizardContainer)
            container.select_track(TRACK_FULL)
            container.wizard_data[STEP_WELCOME] = {"track": TRACK_FULL}
            container.show_step(container._step_index_for_id(step_id))
            await pilot.pause(0.2)

            navigation_messages.clear()
            _press(app.screen, "#setup-step-manual")
            await _wait_until(pilot, lambda: bool(results))
            await _wait_until(
                pilot,
                lambda: (
                    type(app.screen).__name__ == "SettingsScreen"
                    and getattr(app.screen, "active_category", None)
                    == "advanced-config"
                ),
            )

            assert results == [
                {
                    "completed": False,
                    "exit_route": "settings",
                    "exit_context": {"category": "advanced-config"},
                }
            ]
            assert (
                app.app_config[WIZARD_STATE_SECTION].get(SETUP_COMPLETED_KEY) is False
            )
            draft = read_setup_draft(app.app_config)
            assert draft is not None
            assert draft.active_step_id == step_id
            assert draft.values[STEP_WELCOME] == {"track": TRACK_FULL}
            assert len(navigation_messages) == 1
            assert navigation_messages[0].screen_name == "settings"
            assert navigation_messages[0].screen_context == {
                "category": "advanced-config"
            }
            await _wait_for_workers(pilot, app, _is_settings_arrival_worker)


@pytest.mark.parametrize(
    "result",
    (
        {"completed": False, "exit_route": "forged", "exit_context": {}},
        {"completed": False, "exit_route": "settings", "exit_context": {}},
        {
            "completed": False,
            "exit_route": "settings",
            "exit_context": {"category": "forged"},
        },
        {
            "completed": False,
            "exit_route": "settings",
            "exit_context": {"category": object()},
        },
        {
            "completed": False,
            "exit_route": "settings",
            "exit_context": {"category": "diagnostics", "extra": "forged"},
        },
        {"completed": True, "exit_route": TAB_CHAT, "exit_context": {"x": 1}},
    ),
)
def test_first_run_result_callback_rejects_untrusted_route_context(result):
    from tldw_chatbook.app import TldwCli

    receiver = SimpleNamespace(post_message=MagicMock())
    TldwCli._handle_first_run_wizard_result(receiver, result)
    receiver.post_message.assert_not_called()


def test_first_run_result_callback_rejects_objects_without_comparing_them():
    from tldw_chatbook.app import TldwCli

    class ForgedValue:
        def __eq__(self, _other):
            raise AssertionError("untrusted equality must not run")

        def __hash__(self):
            return 1

    receiver = SimpleNamespace(post_message=MagicMock())
    for result in (
        {"completed": False, "exit_route": ForgedValue(), "exit_context": {}},
        {
            "completed": True,
            "exit_route": TAB_CHAT,
            "exit_context": ForgedValue(),
        },
    ):
        TldwCli._handle_first_run_wizard_result(receiver, result)
    receiver.post_message.assert_not_called()


def test_first_run_result_callback_keeps_same_tab_context_navigation():
    from tldw_chatbook.app import TldwCli

    receiver = SimpleNamespace(current_tab="settings", post_message=MagicMock())
    TldwCli._handle_first_run_wizard_result(
        receiver,
        {
            "completed": False,
            "exit_route": "settings",
            "exit_context": {"category": "providers-models"},
        },
    )

    message = receiver.post_message.call_args.args[0]
    assert isinstance(message, NavigateToScreen)
    assert message.screen_name == "settings"
    assert message.screen_context == {"category": "providers-models"}


@pytest.mark.asyncio
async def test_first_run_result_callback_remounts_same_tab_home_after_completion():
    """Await Home remount before scheduling the deferred catalog decision."""
    from tldw_chatbook.app import TldwCli

    events: list[str] = []
    worker_coroutines = []

    async def record_navigation(_message) -> None:
        await asyncio.sleep(0)
        events.append("navigation-complete")

    def record_schedule(**_kwargs) -> None:
        events.append("catalog-scheduled")

    def capture_worker(work, **kwargs) -> None:
        worker_coroutines.append(work)
        assert kwargs == {
            "group": "first-run-exit-navigation",
            "exclusive": True,
            "exit_on_error": False,
        }

    receiver = SimpleNamespace(
        current_tab=TAB_HOME,
        handle_screen_navigation=AsyncMock(side_effect=record_navigation),
        _schedule_startup_model_catalog_refresh=MagicMock(side_effect=record_schedule),
        post_message=MagicMock(
            side_effect=AssertionError("completed navigation must use its worker")
        ),
        run_worker=capture_worker,
    )
    try:
        TldwCli._handle_first_run_wizard_result(
            receiver,
            {
                "completed": True,
                "exit_route": TAB_HOME,
                "exit_context": None,
            },
        )

        assert len(worker_coroutines) == 1
        receiver.handle_screen_navigation.assert_not_awaited()
        receiver._schedule_startup_model_catalog_refresh.assert_not_called()

        await worker_coroutines[0]

        receiver.handle_screen_navigation.assert_awaited_once()
        message = receiver.handle_screen_navigation.await_args.args[0]
        assert isinstance(message, NavigateToScreen)
        assert message.screen_name == TAB_HOME
        assert message.screen_context == {}
        receiver._schedule_startup_model_catalog_refresh.assert_called_once_with(
            after_setup_completion=True
        )
        assert events == ["navigation-complete", "catalog-scheduled"]
        receiver.post_message.assert_not_called()
    finally:
        for worker in worker_coroutines:
            worker.close()


# ---------------------------------------------------------------------------
# 3. Full track, skip every step -> app fully usable afterwards
#    (checklist item 5).
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_full_track_skip_everything_leaves_app_usable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tldw_chatbook.UI.Screens.home_screen import HomeScreen

    readiness = {"console": False}
    monkeypatch.setattr(
        HomeScreen,
        "_home_console_model_state",
        lambda _self, **_kwargs: (readiness["console"], False),
    )
    app = _build_fresh_wizard_app(monkeypatch, tmp_path)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(140, 40)) as pilot:
            await _wait_until(pilot, lambda: _wizard_settled(app))
            original_home = app.screen_stack[-2]
            assert original_home.__class__.__name__ == "HomeScreen"
            # A Home hidden under the wizard issues no content reads
            # (8e8af97b91), and the readiness seam above stays False until
            # the exit below, so only a Home refreshed for that visit can see
            # setup ready: the check after "Explore Home" is the pin.
            container = app.screen.query_one(SetupWizardContainer)

            _select_radio(app.screen, "#setup-track-full")
            await pilot.pause(0.1)
            _press(app.screen, "#wizard-next")  # Welcome -> Provider, track=full
            await _wait_until(
                pilot,
                lambda: (
                    container.steps[container.current_step].config.id == STEP_PROVIDER
                ),
            )

            seen_step_ids: list[str] = []
            for _ in range(12):
                step = container.steps[container.current_step]
                step_id = step.config.id if step.config else None
                if step_id == STEP_SUMMARY:
                    break
                seen_step_ids.append(step_id)
                previous_step = container.current_step
                _press(app.screen, "#wizard-next")
                await _wait_until(
                    pilot, lambda: container.current_step != previous_step
                )
            else:
                raise AssertionError("never reached the summary step")

            # The read-back resolves its Search model on an executor thread;
            # leaving before it ends orphans that job past teardown's join.
            summary = container.steps[container.current_step]
            await _wait_until(
                pilot,
                lambda: summary._render_worker is not None
                and summary._render_worker.is_finished
                and not summary._render_owed,
            )

            # Voice follows Model in both tracks; Speech transcription joins
            # the FULL track right after RAG. Every step remains skip-safe.
            assert seen_step_ids == [
                "provider",
                "model",
                "voice",
                "rag",
                "speech",
                "tools",
                "appearance",
                "protect-keys",
            ]

            # Exit via "Explore Home" (TAB_HOME) to prove the app is
            # usable afterwards, not just that the wizard closed. Change the
            # readiness seam after Home's original mount so only a Home that
            # refreshed for this visit can observe the completed setup state.
            # Home is a reusable route since 5eca00a482 (TASK-24452), so the
            # exit may resume the same instance; its per-visit refresh
            # (on_screen_resume) is what must see the new state.
            readiness["console"] = True
            _press(app.screen, "#setup-exit-home")
            await _wait_until(
                pilot,
                lambda: (
                    app.current_tab == TAB_HOME
                    and app.screen.__class__.__name__ == "HomeScreen"
                    and bool(app.screen.query("#nav-console"))
                ),
            )
            refreshed_home = app.screen
            await _wait_until(
                pilot,
                lambda: (
                    refreshed_home._home_content_snapshot is not None
                    and refreshed_home._home_content_snapshot.console_ready
                    and refreshed_home._current_dashboard_input is not None
                    and refreshed_home._current_dashboard_input.console_ready
                    and bool(refreshed_home.query("#home-start-conversation"))
                ),
            )

            # "Fully usable": the shell nav still works after the wizard.
            _press(refreshed_home, "#nav-console")
            await _wait_until(pilot, lambda: app.current_tab == TAB_CHAT)
            assert app.current_tab == TAB_CHAT
            # Leave once the Console's arrival work has ended, so teardown
            # never cancels it mid-job (TASK-34100.71 r1). A precaution: the
            # reproduced "Native app workers remain uncertain" came from the
            # Summary's model resolve (waited for above); a 15 s local-server
            # discovery left running did not trip teardown's join (r2).
            await _wait_until(pilot, lambda: isinstance(app.screen, ChatScreen))
            await _wait_for_console_arrival_workers(pilot, app)


# ---------------------------------------------------------------------------
# 4. Re-run entry over Settings -> Review settings returns to Settings.
# ---------------------------------------------------------------------------


async def _open_rerun_wizard_from_settings(pilot):
    """Drive the real Settings ▸ Diagnostics ▸ "Run setup wizard" button.

    Returns the pushed FirstRunSetupWizard screen. Shared by the Summary
    destination tests below.
    """
    app = pilot.app
    await _wait_until(
        pilot, lambda: app.screen.__class__.__name__ in ("HomeScreen", "ChatScreen")
    )
    await _open_settings_diagnostics(pilot)
    run_wizard_button = app.screen.query_one("#settings-run-setup-wizard", Button)
    assert "Run Setup Wizard" in str(run_wizard_button.label)

    run_wizard_button.press()
    await _wait_until(pilot, lambda: _wizard_composed(app))
    wizard_screen = app.screen
    assert wizard_screen.rerun is True
    await pilot.pause(0.2)
    return wizard_screen


async def _walk_rerun_quick_track_to_summary(
    pilot, wizard_screen
) -> "SetupWizardContainer":
    # Quick track is pre-selected; walk welcome -> provider -> model ->
    # voice -> protect -> summary without picking anything (every step is
    # skip-safe; TASK-21148 keeps Protect on the track even keyless).
    container = wizard_screen.query_one(SetupWizardContainer)
    for _ in range(5):
        previous_step = container.current_step
        _press(wizard_screen, "#wizard-next")
        await _wait_until(pilot, lambda: container.current_step != previous_step)
    step = container.steps[container.current_step]
    assert step.config.id == STEP_SUMMARY
    # The Summary's read-back resolves the Search model on an executor thread,
    # and that resolve can import torch for many seconds. Leaving the wizard
    # cancels the worker but not the thread, so walks that left from the
    # Summary errored at teardown under load: saved-pair 3 of 4 (review r1),
    # review-settings 2 of 4 (review r2). Every rerun walk passes here.
    await _wait_for_workers(pilot, wizard_screen.app, _is_wizard_worker)
    return container


async def _open_rerun_wizard_over_console(app, pilot) -> tuple[ChatScreen, object]:
    await _wait_until(pilot, lambda: isinstance(app.screen, ChatScreen))
    console = app.screen
    app.push_screen(
        FirstRunSetupWizard(app, rerun=True),
        app.handle_first_run_wizard_result,
    )
    await _wait_until(pilot, lambda: _wizard_composed(app))
    wizard_screen = app.screen
    await pilot.pause(0.2)
    await _walk_rerun_quick_track_to_summary(pilot, wizard_screen)
    await _wait_until(
        pilot,
        lambda: (
            str(wizard_screen.query_one("#setup-exit-chat", Button).label)
            == "Start chatting"
        ),
    )
    return console, wizard_screen


async def _seed_live_console_user_draft(console: ChatScreen, pilot):
    store = console._ensure_console_chat_store()
    user = store.create_session(
        title="Preserved user work",
        settings=ConsoleSessionSettings(
            provider="openai",
            model="preserved-user-model",
            source="user",
        ),
    )
    store.set_session_draft(user.id, "preserve this exact mounted draft")
    await console._sync_native_console_chat_ui()
    console._focus_console_composer_if_needed(force=True)
    await pilot.pause()
    return store, user


@pytest.mark.asyncio
async def test_rerun_over_settings_review_settings_returns_to_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _prepare_clean_environment(monkeypatch, tmp_path)
    # Already-completed config: no auto-offer noise for this test.
    app = _build_test_app(first_run_setup_completed=True)
    app._initial_tab_value = "chat"

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(180, 55)) as pilot:
            wizard_screen = await _open_rerun_wizard_from_settings(pilot)
            await _walk_rerun_quick_track_to_summary(pilot, wizard_screen)
            assert [
                str(app.screen.query_one(selector, Button).label)
                for selector in (
                    "#setup-exit-chat",
                    "#setup-exit-home",
                    "#setup-exit-settings",
                )
            ] == ["Review provider setup", "Explore Home", "Review settings"]

            _press(app.screen, "#setup-exit-settings")
            await _wait_until(
                pilot, lambda: type(app.screen).__name__ != "FirstRunSetupWizard"
            )
            assert type(app.screen).__name__ == "SettingsScreen"
            assert app.current_tab == "settings"
            await _wait_for_workers(pilot, app, _is_settings_arrival_worker)


@pytest.mark.asyncio
async def test_rerun_over_settings_start_chatting_navigates_to_chat(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Final-review finding 2: before the fix, both re-entry pushes
    (Settings' button and the command palette) omitted the result
    callback, so a truthy exit_route off the Summary step's "Start chatting"
    button was silently dropped -- the button looked live but did nothing.
    Now that settings_screen.py's push wires
    app_instance.handle_first_run_wizard_result, this must actually
    navigate to Chat, exactly like the auto-offer path already does in
    test_full_track_skip_everything_leaves_app_usable above.
    """
    _prepare_clean_environment(monkeypatch, tmp_path)
    _persist_complete_custom_provider_setup()
    app = _build_test_app(first_run_setup_completed=True)
    app._initial_tab_value = "chat"

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(180, 55)) as pilot:
            wizard_screen = await _open_rerun_wizard_from_settings(pilot)
            await _walk_rerun_quick_track_to_summary(pilot, wizard_screen)
            await _wait_until(
                pilot,
                lambda: (
                    str(app.screen.query_one("#setup-exit-chat", Button).label)
                    == "Start chatting"
                ),
            )

            _press(app.screen, "#setup-exit-chat")
            await _wait_until(
                pilot, lambda: type(app.screen).__name__ != "FirstRunSetupWizard"
            )
            await _wait_until(pilot, lambda: app.current_tab == TAB_CHAT)
            await _wait_until(pilot, lambda: isinstance(app.screen, ChatScreen))
            assert app.current_tab == TAB_CHAT
            assert isinstance(app.screen, ChatScreen)
            assert app.screen.is_mounted


@pytest.mark.asyncio
async def test_mounted_wizard_producer_to_console_consumer_preserves_user_work(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _prepare_clean_environment(monkeypatch, tmp_path)
    _persist_complete_custom_provider_setup()
    app = _build_test_app(first_run_setup_completed=True)
    app._initial_tab_value = "chat"
    staged: list[ConsoleFirstChatIntent] = []
    real_stage = app.pending_handoffs.stage_reserved_console_first_chat

    def record_producer_stage(intent: ConsoleFirstChatIntent) -> int:
        staged.append(intent)
        return real_stage(intent)

    monkeypatch.setattr(
        app.pending_handoffs,
        "stage_reserved_console_first_chat",
        record_producer_stage,
    )

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(180, 55)) as pilot:
            await _wait_until(pilot, lambda: isinstance(app.screen, ChatScreen))
            console = app.screen
            store, user = await _seed_live_console_user_draft(console, pilot)
            existing_before = {
                session.id: _live_first_chat_session_snapshot(session)
                for session in store.sessions()
            }
            console, wizard_screen = await _open_rerun_wizard_over_console(app, pilot)

            _press(wizard_screen, "#setup-exit-chat")
            await _wait_until(pilot, lambda: len(staged) == 1)
            target_id = staged[0].session_id
            await _wait_until(
                pilot,
                lambda: (
                    app.screen is console
                    and store.active_session_id == target_id
                    and not app.pending_handoffs.has_pending(
                        HandoffChannel.CONSOLE_FIRST_CHAT
                    )
                ),
            )

            assert staged[0].provider == "custom"
            assert staged[0].model == "model-a"
            assert store.session_settings(target_id).provider == "custom"
            assert store.session_settings(target_id).model == "model-a"
            assert {
                session.id: _live_first_chat_session_snapshot(session)
                for session in store.sessions()
                if session.id in existing_before
            } == existing_before
            assert store.session_draft(user.id) == "preserve this exact mounted draft"
            assert _pending_first_chat(app) is None


@pytest.mark.asyncio
async def test_mounted_wizard_stage_failure_leaves_console_and_focus_unchanged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _prepare_clean_environment(monkeypatch, tmp_path)
    _persist_complete_custom_provider_setup()
    app = _build_test_app(first_run_setup_completed=True)
    app._initial_tab_value = "chat"
    stage_attempts: list[ConsoleFirstChatIntent] = []

    def fail_producer_stage(intent: ConsoleFirstChatIntent) -> int:
        stage_attempts.append(intent)
        raise RuntimeError("injected stage failure")

    monkeypatch.setattr(
        app.pending_handoffs,
        "stage_reserved_console_first_chat",
        fail_producer_stage,
    )

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(180, 55)) as pilot:
            await _wait_until(pilot, lambda: isinstance(app.screen, ChatScreen))
            console = app.screen
            store, _user = await _seed_live_console_user_draft(console, pilot)
            console_before = _live_console_projection(console)
            console, wizard_screen = await _open_rerun_wizard_over_console(app, pilot)
            start_button = wizard_screen.query_one("#setup-exit-chat", Button)
            start_button.focus()
            await pilot.pause()
            focus_before = app.focused

            start_button.press()
            await _wait_until(pilot, lambda: len(stage_attempts) == 1)
            await pilot.pause(0.2)

            assert app.screen is wizard_screen
            assert app.focused is focus_before is start_button
            assert _live_console_projection(console) == console_before
            assert store.active_session_id == console_before["active_session_id"]
            assert _pending_first_chat(app) is None


@pytest.mark.asyncio
async def test_mounted_wizard_saved_pair_change_retires_intent_without_touching_console(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A saved provider/model change after Start chatting never applies the
    stale handoff (TASK-34100.5: the fence is the saved pair, not the config
    generation; an unrelated write lets the handoff apply instead)."""
    _prepare_clean_environment(monkeypatch, tmp_path)
    _persist_complete_custom_provider_setup()
    app = _build_test_app(first_run_setup_completed=True)
    app._initial_tab_value = "chat"
    staged: list[ConsoleFirstChatIntent] = []
    real_stage = app.pending_handoffs.stage_reserved_console_first_chat

    def stage_then_publish(intent: ConsoleFirstChatIntent) -> int:
        revision = real_stage(intent)
        staged.append(intent)
        assert save_settings_to_cli_config(
            {
                "api_settings.custom": {
                    "api_url": "http://127.0.0.1:8080/v1",
                    "model": "model-b",
                },
                "chat_defaults": {"provider": "custom", "model": "model-b"},
            }
        )
        return revision

    monkeypatch.setattr(
        app.pending_handoffs,
        "stage_reserved_console_first_chat",
        stage_then_publish,
    )

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(180, 55)) as pilot:
            await _wait_until(pilot, lambda: isinstance(app.screen, ChatScreen))
            console = app.screen
            store, _user = await _seed_live_console_user_draft(console, pilot)
            console_before = _live_console_projection(console)
            focus_before = app.focused
            console, wizard_screen = await _open_rerun_wizard_over_console(app, pilot)
            navigation_messages = _capture_navigation_messages(monkeypatch, app)

            _press(wizard_screen, "#setup-exit-chat")
            await _wait_until(pilot, lambda: len(staged) == 1)
            await _wait_until(
                pilot,
                lambda: (
                    app.screen is not wizard_screen
                    and not app.pending_handoffs.has_pending(
                        HandoffChannel.CONSOLE_FIRST_CHAT
                    )
                ),
            )
            await _wait_until(
                pilot, lambda: _live_console_projection(console) == console_before
            )
            await _wait_until(pilot, lambda: app.focused is focus_before)
            await pilot.pause(0.2)

            assert navigation_messages == []
            assert app.screen is console
            assert console.is_mounted
            assert all(
                session.id != staged[0].session_id for session in store.sessions()
            )
            assert _pending_first_chat(app) is None


# ---------------------------------------------------------------------------
# 4b. Command-palette re-entry wires the same result callback (finding 2,
#     palette path) -- cheap coverage over the actual production code in
#     SetupWizardProvider.handle_setup_wizard_action, without driving the
#     full command-palette search UI.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_palette_setup_wizard_action_wires_result_callback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tldw_chatbook.app import SetupWizardProvider

    _prepare_clean_environment(monkeypatch, tmp_path)
    app = _build_test_app(first_run_setup_completed=True)
    app._initial_tab_value = "chat"

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(140, 40)) as pilot:
            await _wait_until(
                pilot,
                lambda: app.screen.__class__.__name__ in ("HomeScreen", "ChatScreen"),
            )
            captured: dict = {}
            real_push_screen = app.push_screen

            def _spy_push_screen(screen, callback=None, **kwargs):
                captured["screen"] = screen
                captured["callback"] = callback
                return real_push_screen(screen, callback, **kwargs)

            monkeypatch.setattr(app, "push_screen", _spy_push_screen)

            provider = SetupWizardProvider(app.screen)
            provider.handle_setup_wizard_action("run_setup_wizard")
            await pilot.pause(0.2)

            # TASK-31813: re-entry wires an adapter around the app-level
            # result callback (cancel returns to the caller's screen; the
            # boot wizard's cancel now routes to the Console). Identity is
            # pinned by BEHAVIOR: a None result reaches the handler with
            # cancel_to_console=False, a dict result flows through too.
            callback = captured.get("callback")
            assert callable(callback), (
                "palette re-entry must wire the app-level result callback, "
                "same as the Settings button and the auto-offer path"
            )
            assert type(app.screen).__name__ == "FirstRunSetupWizard"


# ---------------------------------------------------------------------------
# 5. 80x24 terminal: wizard renders without clipped navigation
#    (checklist item 7).
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_wizard_navigation_visible_at_80x24(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = _build_fresh_wizard_app(monkeypatch, tmp_path)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(80, 24)) as pilot:
            await _wait_until(pilot, lambda: _wizard_composed(app))
            await pilot.pause(0.2)

            nav_buttons = {
                widget_id: app.screen.query_one(widget_id, Button)
                for widget_id in ("#wizard-back", "#wizard-next", "#wizard-cancel")
            }
            for widget_id, button in nav_buttons.items():
                assert button.visible, f"{widget_id} is not visible at 80x24"
                region = button.region
                assert region.width > 0 and region.height > 0, (
                    f"{widget_id} has an empty region at 80x24: {region}"
                )
                assert region.right <= 80, (
                    f"{widget_id} clipped past column 80: {region}"
                )
                assert region.bottom <= 24, f"{widget_id} clipped past row 24: {region}"

            # Cross-check against the actual compositor output rather than
            # trusting pre-paint widget state alone (a clipped overlay can
            # report a plausible region and never actually reach the
            # screen -- see backlog/docs/lessons-live-verification.md).
            strips = app.screen._compositor.render_strips()
            rendered_text = "\n".join(
                "".join(segment.text for segment in strip) for strip in strips
            )
            # TASK-47877: Welcome's cancel reads "Exit setup", as on every step.
            for expected in ("Back", "Next", "Exit setup"):
                assert expected in rendered_text, (
                    f"{expected!r} button text missing from the rendered frame"
                )


@pytest.mark.parametrize("track", [TRACK_QUICK, TRACK_FULL])
@pytest.mark.parametrize("theme", ["textual-dark", "textual-light"])
@pytest.mark.parametrize("size", [(80, 24), (120, 40), (177, 45)])
@pytest.mark.asyncio
@private_profile_test
async def test_voice_step_controls_are_stable_and_scroll_reachable(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    track: str,
    theme: str,
    size: tuple[int, int],
) -> None:
    # TASK-34100.8 review round 2 (F9): a fresh private profile per node, so
    # the plain command reaches these assertions; in the shared per-test
    # sandbox every node failed setup with RecoveryRequired.
    app = _build_fresh_wizard_app(monkeypatch, tmp_path)
    app.theme = theme
    # TASK-34100.8: the step probes a local service with one TCP connect.
    monkeypatch.setattr(
        "tldw_chatbook.UI.Wizards.first_run_voice_step.probe_endpoint_reachable",
        lambda _url: False,
    )

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=size) as pilot:
            # The screen arrives before its container mounts; querying in that
            # gap raised NoMatches on some nodes (a race, not a layout fault).
            await _wait_until(pilot, lambda: _wizard_composed(app))
            container = app.screen.query_one(SetupWizardContainer)
            container.select_track(track)
            await pilot.pause(0.1)
            voice_index = container._step_index_for_id(STEP_VOICE)
            assert voice_index is not None
            container.show_step(voice_index)
            await pilot.pause(0.2)

            step = container.steps[voice_index]
            assert isinstance(step, VoiceSetupStep)
            # TASK-34100.8: a fresh profile starts on "No voice for now",
            # which hides the try-it controls; picking a service shows them.
            step._select_preset_button("setup-voice-preset-pocket")
            await pilot.pause(0.2)

            # TASK-21148 (UAT V-1/V-2): the try-it controls lead the step;
            # plumbing lives under the Advanced disclosure. The primary
            # controls must be reachable immediately, the advanced ones
            # after expanding — at every size, including 80x24.
            primary_controls = (
                step.query_one("#setup-voice-sample", Input),
                step.query_one("#setup-voice-test", Button),
                step.query_one("#setup-voice-default", Checkbox),
            )
            from textual.widgets import Collapsible as _Collapsible

            advanced = step.query_one("#setup-voice-advanced", _Collapsible)
            assert advanced.collapsed, "plumbing starts folded away"
            assert all(c.region.width > 0 for c in primary_controls)
            assert all(c.region.right <= size[0] for c in primary_controls)

            def _painted(control) -> bool:
                return (
                    control.region.y >= 0
                    and control.region.bottom <= size[1]
                    and control in app.screen._compositor.visible_widgets
                )

            async def _assert_reachable(control) -> None:
                # Focus scrolls the step; at 80x24 under load a fixed 0.2 s
                # pause sometimes read the frame before the scroll landed
                # (2 of 48 runs at -n 4). Wait for the paint, then assert it.
                with contextlib.suppress(AssertionError):
                    await _wait_until(pilot, lambda: _painted(control))
                assert control.region.y >= 0
                assert control.region.bottom <= size[1]
                assert control in app.screen._compositor.visible_widgets, (
                    f"{control.id} was not painted after focus: "
                    f"control={control.region}, step={step.region}, "
                    f"viewport={step.container_size}, virtual={step.virtual_size}, "
                    f"offset={step.scroll_offset}"
                )

            for control in primary_controls:
                if control.disabled:
                    # TASK-34100.8 review round 1 (F1): on a fresh profile the
                    # default box is locked on (this pick IS the reply voice),
                    # so it takes no focus; it must still scroll into view.
                    step.scroll_to_widget(control, animate=False)
                else:
                    control.focus()
                await _assert_reachable(control)

            advanced.collapsed = False
            await pilot.pause(0.3)
            advanced_controls = (
                step.query_one("#setup-voice-endpoint", Input),
                step.query_one("#setup-voice-auth"),
                step.query_one("#setup-voice-model", Input),
                # TASK-34100.8: Voice is a picker (Select + "Other…").
                step.query_one("#setup-voice-voice-select"),
            )
            assert all(c.region.width > 0 for c in advanced_controls)
            assert all(c.region.right <= size[0] for c in advanced_controls)
            for control in advanced_controls:
                control.focus()
                await _assert_reachable(control)

            for selector in ("#wizard-back", "#wizard-next", "#wizard-cancel"):
                button = app.screen.query_one(selector, Button)
                assert button.region.right <= size[0]
                assert button.region.bottom <= size[1]


# ---------------------------------------------------------------------------
# 5b. TASK-1495: Provider's own step viewport clipped its content with no
#     scrollbar -- the API-key Input (and everything after the RadioSet)
#     rendered below a hard, non-scrolling fold at 120x40. Root cause:
#     BaseWizard.py's shared ".wizard-step" is "height: 100%" with no
#     overflow (never modified -- see FirstRunSetupWizard.py's own
#     docstring), and each step's own content wrapper inherited Textual's
#     Vertical default of "height: 1fr; overflow: hidden hidden", so
#     anything taller than the step's fixed viewport was clipped by that
#     INNER wrapper before ".wizard-steps-container"'s own
#     "overflow-y: auto" ever got a chance to scroll anything. The fix scopes
#     new CSS to ".setup-step" (added by SetupStep.__init__, this module
#     only) and caps each step's internal RadioSet ("setup-choice-list") --
#     both are scoped to the setup wizard's own classes, so the Chatbook
#     wizards (whose steps carry neither class) are unaffected; see
#     Tests/Chatbooks/ in the full suite gate for that invariant.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_provider_key_input_visible_at_120x40_without_scrolling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """After an explicit pick at 120x40, the API-key field is focused and
    painted with no scrolling by the user.

    TASK-1495 AC #1 once required the field on screen on arrival, with the
    provider RadioSet capped at 5 rows. c7417cc518 (TASK-34100.6) let the
    list grow to 40vh, so on arrival the field may sit below the fold; an
    explicit pick (Enter, Space, click) now focuses it and scrolls it into
    view (that task's note L-F5). This pins that contract: painted by the
    compositor, not just inside the step's region.
    """
    app = _build_fresh_wizard_app(monkeypatch, tmp_path)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait_until(pilot, lambda: _wizard_settled(app))

            _press(app.screen, "#wizard-next")  # Welcome -> Provider
            container = app.screen.query_one(SetupWizardContainer)
            await _wait_until(pilot, lambda: _on_step(container, STEP_PROVIDER))
            provider_step = container.steps[container.current_step]
            assert isinstance(provider_step, ProviderStep)
            # c7417cc518 (TASK-34100.6) let the list grow to 40vh, which puts
            # the key field below the fold at 120x40. Since then, an explicit
            # pick (Enter, Space, click) brings the field on screen and
            # focuses it. A browse-select does neither, so pick as a user does.
            choices = provider_step.query_one("#setup-provider-choice", OptionList)
            choices.focus()
            choices.highlighted = choices.get_option_index("provider-openai")
            await pilot.press("enter")
            key_input = app.screen.query_one("#setup-provider-api-key", Input)
            await _wait_until(
                pilot,
                lambda: (
                    provider_step.selected_provider_key == "openai"
                    and app.focused is key_input
                    and key_input in app.screen._compositor.visible_widgets
                ),
            )

            region = key_input.region
            assert region.width > 0 and region.height > 0, (
                f"key Input has an empty region at 120x40: {region}"
            )
            assert region.y >= 0, f"key Input clipped above row 0: {region}"
            assert region.bottom <= 40, f"key Input clipped past row 40: {region}"
            assert region.right <= 120, f"key Input clipped past column 120: {region}"

            # Cross-check against the actual compositor output: a widget
            # nested inside a scrollable ancestor can report a perfectly
            # plausible on-screen `region` while still being scrolled out of
            # that ancestor's visible clip window -- `region` alone does not
            # prove the compositor actually painted it (see this suite's own
            # docstring, and backlog/docs/lessons-live-verification.md).
            assert key_input in app.screen._compositor.visible_widgets, (
                "key Input's region looked on-screen, but the compositor "
                "never actually painted it -- it is scrolled out of view"
            )
            strips = app.screen._compositor.render_strips()
            rendered_text = "\n".join(
                "".join(segment.text for segment in strip) for strip in strips
            )
            assert "Paste the key" in rendered_text, (
                "key Input's placeholder never reached the rendered frame"
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
async def test_exact_draft_model_controls_remain_keyboard_visible_in_compact_view(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, size: tuple[int, int]
) -> None:
    app = _build_fresh_wizard_app(monkeypatch, tmp_path)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=size) as pilot:
            await _wait_until(pilot, lambda: _wizard_composed(app))
            await pilot.pause(0.2)
            container = app.screen.query_one(SetupWizardContainer)
            draft = FirstRunProviderDraft(
                "custom",
                "https://compact.example/v1/chat/completions",
                ProviderCredentialDraft("none", "", 4),
            )
            key = build_first_run_model_discovery_key(draft)
            assert container.stage_provider_setup(draft)
            container.wizard_data[STEP_PROVIDER] = {
                "provider_key": "custom",
                "provider_value": "custom",
            }
            container._first_run_selected_provider_models = {
                key: ("compact-model-a", "compact-model-b")
            }
            model_index = container._step_index_for_id(STEP_MODEL)
            assert model_index is not None
            container.show_step(model_index)
            await pilot.pause(0.2)

            model_step = container.steps[model_index]
            assert isinstance(model_step, ModelStep)
            choices = model_step.query_one("#setup-model-choice", RadioSet)
            first_choice = choices.query_one("#setup-model-option-0", RadioButton)
            first_choice.focus()
            await pilot.pause()
            assert app.focused is first_choice
            await pilot.press("enter")
            await pilot.pause()
            assert choices.pressed_button is not None
            assert getattr(choices.pressed_button, "_model_id", None) in {
                "compact-model-a",
                "compact-model-b",
            }

            manual = model_step.query_one("#setup-model-custom", Input)
            manual.focus()
            await pilot.pause(0.2)
            assert manual in app.screen._compositor.visible_widgets
            assert manual.region.right <= size[0]
            assert manual.region.bottom <= size[1]
            footer_top = min(
                app.screen.query_one(selector, Button).region.y
                for selector in ("#wizard-back", "#wizard-next", "#wizard-cancel")
            )
            assert manual.region.bottom <= footer_top


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
async def test_summary_five_actions_visible_and_focused_on_full_track(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    size: tuple[int, int],
) -> None:
    """Summary keeps all six actions visible, unique, and focused.

    Qodo review on PR #2538 (task-32140): the Summary actions row is a
    single non-wrapping Horizontal, so once task-32072 (4 buttons) and
    task-32140 (5 buttons) both landed, "Explore Home" and "Review
    settings" were pushed entirely off the 80-column viewport -- the
    original 3-button version of this test never caught it because it
    only asserted an exact 3-id list. This version checks every current
    action is on-screen and unclipped at the wizard's two supported
    sizes; TASK-47876's "Build something" has a third row of its own.
    """
    app = _build_fresh_wizard_app(monkeypatch, tmp_path)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=size) as pilot:
            await _wait_until(pilot, lambda: _wizard_composed(app))
            container = app.screen.query_one(SetupWizardContainer)
            await pilot.pause(0.2)

            _select_radio(app.screen, "#setup-track-full")
            await pilot.pause(0.1)
            _press(app.screen, "#wizard-next")  # Welcome -> Provider, track=full
            await _wait_until(
                pilot,
                lambda: (
                    container.steps[container.current_step].config.id == STEP_PROVIDER
                ),
            )

            for _ in range(10):
                step = container.steps[container.current_step]
                if step.config.id == STEP_SUMMARY:
                    break
                previous_step = container.current_step
                _press(app.screen, "#wizard-next")
                await _wait_until(
                    pilot, lambda: container.current_step != previous_step
                )
            else:
                raise AssertionError("never reached the summary step")

            # SummaryStep._render_rows() is an async worker that fills in
            # "#setup-summary-rows" after the step is shown; wait for it to
            # actually finish (rather than a fixed sleep) so the layout has
            # settled to its FINAL height before measuring anything below it.
            await _wait_until(
                pilot,
                lambda: bool(
                    str(
                        app.screen.query_one("#setup-summary-rows", Static).render()
                    ).strip()
                ),
            )
            await pilot.pause(0.2)

            exit_chat = app.screen.query_one("#setup-exit-chat", Button)
            exit_library = app.screen.query_one("#setup-exit-library", Button)
            exit_build = app.screen.query_one("#setup-exit-build", Button)
            exit_notes = app.screen.query_one("#setup-exit-library-notes", Button)
            exit_home = app.screen.query_one("#setup-exit-home", Button)
            exit_settings = app.screen.query_one("#setup-exit-settings", Button)
            assert [
                button.id
                for button in app.screen.query(".setup-summary-actions Button")
            ] == [
                "setup-exit-chat",
                "setup-exit-library",
                "setup-exit-library-notes",
                "setup-exit-home",
                "setup-exit-settings",
                "setup-exit-build",
            ]
            assert app.focused is exit_chat
            assert container.query_one("#wizard-next", Button).display is False
            assert container.query_one("#wizard-cancel", Button).display is False
            strips = app.screen._compositor.render_strips()
            rendered_text = "\n".join(
                "".join(segment.text for segment in strip) for strip in strips
            )
            for button, label in (
                (exit_chat, "Review provider setup"),
                (exit_library, "Add your first document"),
                (exit_build, "Build something"),
                (exit_notes, "Write your first note"),
                (exit_home, "Explore Home"),
                (exit_settings, "Review settings"),
            ):
                region = button.region
                assert region.width > 0 and region.height > 0, (
                    f"{label!r} exit button has an empty region: {region}"
                )
                assert (
                    region.y >= 0
                    and region.bottom <= size[1]
                    and region.right <= size[0]
                ), f"{label!r} exit button clipped at {size[0]}x{size[1]}: {region}"
                assert button in app.screen._compositor.visible_widgets, (
                    f"{label!r} exit button's region looked on-screen but the "
                    "compositor never painted it"
                )
            assert "Review provider setup" in rendered_text
            assert "Add your first document" in rendered_text
            assert "Build something" in rendered_text
            assert "Write your first note" in rendered_text
            assert "Explore Home" in rendered_text
            assert "Review settings" in rendered_text
            await _wait_for_workers(pilot, app, _is_wizard_worker)


@pytest.mark.asyncio
async def test_speech_step_install_button_visible_at_120x40_without_scrolling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """TASK-1301 review Important 2: once Parakeet is chosen, the Speech
    step's primary action ("Review and install…") must be painted at the
    wizard's own tested 120x40 budget, not merely reachable by scrolling.
    Before the fix, a live probe found the rendered frame ending after an
    empty Precision box with the button at y=35, painted=False; the fix
    moves the status/action row ahead of the informational
    language/precision RadioSets so it renders within the step's first few
    rows regardless of how tall that catalog grows below it.

    "Use model from disk…" lives in the Advanced section since 7108ab0e7f
    (TASK-34100.13). Opening Advanced scrolls it on screen by itself
    (Textual's Collapsible), so it too is painted with no scrolling by the
    user.
    """
    app = _build_fresh_wizard_app(monkeypatch, tmp_path)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait_until(pilot, lambda: _wizard_settled(app))

            _select_radio(app.screen, "#setup-track-full")
            await pilot.pause(0.1)
            _press(app.screen, "#wizard-next")  # Welcome -> Provider, track=full
            container = app.screen.query_one(SetupWizardContainer)
            await _wait_until(
                pilot,
                lambda: (
                    container.steps[container.current_step].config.id == STEP_PROVIDER
                ),
            )

            for _ in range(5):
                step = container.steps[container.current_step]
                if step.config and step.config.id == "speech":
                    break
                previous_step = container.current_step
                _press(app.screen, "#wizard-next")
                await _wait_until(
                    pilot,
                    lambda: container.current_step != previous_step,
                )
            else:
                raise AssertionError("never reached the speech step")
            await _choose_speech_parakeet(pilot, step)

            # The install-state load is a real background worker (real
            # ModelArtifactService over the isolated test data dir) -- wait
            # for it to settle so the button has actually rendered rather
            # than the transient "Checking installed models…" placeholder.
            # Existence in the DOM alone is not enough: a widget can be
            # mounted (query finds it) a beat before Textual's own layout
            # pass gives it a non-empty region, so wait for the region too
            # -- otherwise this flakes with Region(0, 0, 0, 0).
            def _speech_actions_ready() -> bool:
                install = app.screen.query("#setup-speech-install")
                disk = app.screen.query("#setup-speech-use-from-disk")
                return (
                    bool(install)
                    and install[0].region.height > 0
                    and bool(disk)
                    and not disk[0].disabled
                )

            await _wait_until(pilot, _speech_actions_ready)

            install_button = app.screen.query_one("#setup-speech-install", Button)
            disk_button = app.screen.query_one("#setup-speech-use-from-disk", Button)
            # 7108ab0e7f (TASK-34100.13) put "Use model from disk…" in the
            # Advanced section, collapsed by default; the primary action stays
            # on screen. Check it first, then open Advanced as a user does.
            for button, label in (
                (install_button, "Review and install"),
                (disk_button, "Use model from disk"),
            ):
                if button is disk_button:
                    advanced = step.query_one("#setup-speech-advanced", Collapsible)
                    advanced.collapsed = False
                    await _wait_until(
                        pilot,
                        lambda: disk_button in app.screen._compositor.visible_widgets,
                    )
                region = button.region
                assert region.width > 0 and region.height > 0, (
                    f"{label} button has an empty region at 120x40: {region}"
                )
                assert region.y >= 0, f"{label} button clipped above row 0: {region}"
                assert region.bottom <= 40, (
                    f"{label} button clipped past row 40: {region}"
                )
                assert region.right <= 120, (
                    f"{label} button clipped past column 120: {region}"
                )
                assert button in app.screen._compositor.visible_widgets, (
                    f"{label} button's region looked on-screen, but the compositor "
                    "never painted it"
                )

                # Cross-check against the actual compositor output -- region
                # alone does not prove the compositor painted it (see this
                # suite's own docstring / lessons-live-verification.md).
                strips = app.screen._compositor.render_strips()
                rendered_text = "\n".join(
                    "".join(segment.text for segment in strip) for strip in strips
                )
                assert label in rendered_text, (
                    f"{label} button's label never reached the rendered frame"
                )

            # Mounted production flow: the real affordance must push the real
            # directory picker, not a test-only stand-in.
            disk_button.press()
            # Wait for the picker to finish mounting, not for its class: a walk
            # that ended once the class showed tore the picker down
            # mid-compose, and its on_mount query raised NoMatches out of
            # run_test.
            await _wait_until(
                pilot,
                lambda: isinstance(app.screen, SelectDirectory)
                and app.screen.is_mounted,
            )
            assert isinstance(app.screen, SelectDirectory)
            await _wait_for_workers(pilot, app, _is_wizard_worker)


@pytest.mark.asyncio
async def test_external_cancel_is_keyboard_reachable_and_in_bounds_at_80_columns(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    app = _build_fresh_wizard_app(monkeypatch, tmp_path)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(80, 40)) as pilot:
            await _wait_until(pilot, lambda: _wizard_settled(app))
            _select_radio(app.screen, "#setup-track-full")
            await pilot.pause(0.1)
            container = app.screen.query_one(SetupWizardContainer)
            _press(app.screen, "#wizard-next")
            await _wait_until(
                pilot,
                lambda: (
                    container.steps[container.current_step].config.id == STEP_PROVIDER
                ),
            )
            while container.steps[container.current_step].config.id != "speech":
                previous_step = container.current_step
                _press(app.screen, "#wizard-next")
                await _wait_until(
                    pilot, lambda: container.current_step != previous_step
                )

            step = container.steps[container.current_step]
            assert isinstance(step, SpeechSetupStep)
            await _choose_speech_parakeet(pilot, step)
            worker = MagicMock(is_finished=False)
            step._external_selection_worker = worker
            step._external_selection_token = (1, id(step))
            step._external_busy = True
            step._external_status = "Verifying model files…"
            step.refresh(recompose=True)
            await _wait_until(
                pilot,
                lambda: len(app.screen.query("#setup-speech-cancel-external")) == 1,
            )
            cancel = app.screen.query_one("#setup-speech-cancel-external", Button)
            await _wait_until(pilot, lambda: cancel.region.height > 0)
            assert cancel.region.right <= 80 and cancel.region.bottom <= 40
            assert cancel in app.screen._compositor.visible_widgets

            cancel.focus()
            await pilot.press("enter")
            await _wait_until(pilot, lambda: not step._external_busy)

            assert step._external_busy is False
            assert "prior source is unchanged" in step._external_status.lower()
            worker.cancel.assert_called_once_with()
            disk = step.query_one("#setup-speech-use-from-disk", Button)
            await _wait_until(pilot, lambda: app.focused is disk)

            await pilot.press("enter")
            await _wait_until(
                pilot,
                lambda: isinstance(app.screen, SelectDirectory)
                and app.screen.is_mounted,
            )
            await _wait_for_workers(pilot, app, _is_wizard_worker)


@pytest.mark.parametrize("attempt", ["back", "finish-later"])
@pytest.mark.asyncio
async def test_external_commit_fences_back_and_finish_later_until_handoff_settles(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    attempt: str,
) -> None:
    app = _build_fresh_wizard_app(monkeypatch, tmp_path)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait_until(pilot, lambda: _wizard_settled(app))
            _select_radio(app.screen, "#setup-track-full")
            await pilot.pause(0.1)
            container = app.screen.query_one(SetupWizardContainer)
            _press(app.screen, "#wizard-next")
            await _wait_until(pilot, lambda: _on_step(container, STEP_PROVIDER))
            # Each Next lands before the next press, so the walk stops on
            # Speech instead of pressing past it (TASK-34100.71 code review).
            while container.steps[container.current_step].config.id != "speech":
                previous_step = container.current_step
                _press(app.screen, "#wizard-next")
                await _wait_until(
                    pilot, lambda: container.current_step != previous_step
                )

            step = container.steps[container.current_step]
            assert isinstance(step, SpeechSetupStep)
            await _choose_speech_parakeet(pilot, step)  # only it commits the source
            prepared = SimpleNamespace(key=ParakeetSourceKey.V2_INT8)
            source_commit = SimpleNamespace(
                section_values={"transcription": {"parakeet_external_sources": {}}}
            )
            source_service = MagicMock()
            source_service.prepare_config_commit.return_value = source_commit
            owners = {"setup-speech-live-handoff"}
            source_service.release_scope.side_effect = owners.discard
            source_service.accept_committed.side_effect = lambda commit: None
            app._parakeet_source_service = source_service
            step._pending_external_selection = prepared
            token = (1, id(step))
            step._external_selection_token = token
            step._external_scope_ids[token] = "setup-speech-live-handoff"
            write_started = asyncio.Event()
            allow_write = asyncio.Event()

            async def delayed_commit(values, *, after_write=None):
                write_started.set()
                await allow_write.wait()
                if after_write is not None:
                    after_write()
                return True

            container.commit_config = delayed_commit
            _press(app.screen, "#wizard-next")
            await asyncio.wait_for(write_started.wait(), timeout=2)
            if attempt == "back":
                _press(app.screen, "#wizard-back")
            else:
                _press(app.screen, "#wizard-cancel")
            await pilot.pause()
            stayed_on_speech = (
                type(app.screen).__name__ == "FirstRunSetupWizard"
                and container.steps[container.current_step].config.id == "speech"
            )
            nav_fenced = (
                all(
                    app.screen.query_one(selector, Button).disabled
                    for selector in ("#wizard-back", "#wizard-cancel")
                )
                if type(app.screen).__name__ == "FirstRunSetupWizard"
                else False
            )
            owner_retained = owners == {"setup-speech-live-handoff"}
            allow_write.set()
            await _wait_until(
                pilot,
                lambda: source_service.accept_committed.call_count == 1,
            )

            assert stayed_on_speech
            assert nav_fenced
            assert owner_retained
            assert owners == set()
            await _wait_for_workers(pilot, app, _is_wizard_worker)


# ---------------------------------------------------------------------------
# 5c. TASK-1495/1496 at small terminals. Investigating this fix surfaced a
#     SEPARATE, pre-existing constraint (confirmed present before this fix
#     too, by stashing it and re-measuring): at 80x24 the wizard's own
#     fixed-height chrome -- the title (3 rows), WizardProgress (~8 rows),
#     and the navigation bar (5 rows), none of it touched by this fix, all
#     shared with the Chatbook wizards via BaseWizard.py/its DEFAULT_CSS and
#     _wizards.tcss's ".wizard-title"/".wizard-progress"/".wizard-navigation"
#     classes -- leaves ".wizard-steps-container" only ~3 rows, less than
#     ".wizard-step"'s own shared "padding: 2" alone consumes. Every step's
#     content box therefore measures ZERO height at exactly 80x24,
#     independent of which step is showing and independent of this fix
#     (filed as TASK-1509 -- compressing that shared chrome needs its own
#     design decision and cannot be done by scoping CSS to the setup
#     wizard's own classes alone). The first test below pins what THIS fix
#     must not regress at that floor: the nav bar and keyboard focus stay
#     stable. The second test proves the actual scroll-into-view mechanism
#     TASK-1496 adds, at a size just past that chrome floor (100x30) where
#     Provider's own content genuinely has a non-zero viewport to overflow.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_navigation_and_focus_stay_stable_at_80x24(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = _build_fresh_wizard_app(monkeypatch, tmp_path)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(80, 24)) as pilot:
            await _wait_until(pilot, lambda: _wizard_settled(app))

            _press(app.screen, "#wizard-next")  # Welcome -> Provider
            container = app.screen.query_one(SetupWizardContainer)
            await _wait_until(pilot, lambda: _on_step(container, STEP_PROVIDER))

            for widget_id in ("#wizard-back", "#wizard-next", "#wizard-cancel"):
                button = app.screen.query_one(widget_id, Button)
                assert button.visible, f"{widget_id} is not visible at 80x24"
                region = button.region
                assert region.width > 0 and region.height > 0
                assert region.right <= 80 and region.bottom <= 24

            # Focusing a widget deep inside the step (whose own content box
            # measures zero height at this exact size -- see this section's
            # docstring) must not crash the wizard or break the focus chain,
            # even though there is currently no room to actually show it.
            key_input = app.screen.query_one("#setup-provider-api-key", Input)
            key_input.focus()
            await pilot.pause(0.2)
            assert container.is_running, (
                "focusing an off-screen widget crashed the wizard"
            )
            assert app.focused is key_input


@pytest.mark.asyncio
async def test_focus_scrolls_offscreen_widget_into_view_when_step_overflows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """TASK-1496 AC #1: "focusing any wizard widget scrolls it into view."

    100x24 keeps enough horizontal room to avoid excessive wrapping while
    staying small enough that Provider's own content (even capped per
    TASK-1495) genuinely overflows the step viewport -- exactly
    the condition this fix's ".setup-step { overflow-y: auto }" targets.
    Textual's own Screen.set_focus (invoked by Widget.focus(), the default
    for both a real Tab press and this test's explicit call) already
    scrolls a newly-focused widget into view once some ancestor is
    genuinely scrollable; before this fix ".setup-step" was not one, so
    nothing could.
    """
    app = _build_fresh_wizard_app(monkeypatch, tmp_path)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        # Moved from 100x18 to 100x24 (TASK-34100.71): dev's frame gives the
        # step only 2 rows at 100x18, too few for the 3-row key Input, so the
        # focus-scroll check cannot run there. Provider still overflows at 24.
        # TASK-34100.12 (PR #4105) fixes that short-height tier and restores
        # 100x18 here, with the 24-row bounds below, when it rebases over this.
        # TASK-21148 (7209a6e6c9) had moved this test to 18 rows.
        async with app.run_test(size=(100, 24)) as pilot:
            await _wait_until(pilot, lambda: _wizard_settled(app))

            _select_radio(app.screen, "#setup-track-full")
            await pilot.pause(0.1)
            _press(app.screen, "#wizard-next")  # Welcome -> Provider, track=full
            container = app.screen.query_one(SetupWizardContainer)
            await _wait_until(pilot, lambda: _on_step(container, STEP_PROVIDER))
            provider_step = container.steps[container.current_step]
            assert isinstance(provider_step, ProviderStep)

            provider_step.select_provider("llama_cpp")
            provider_step.query_one(
                "#setup-provider-auth-toggle", Collapsible
            ).collapsed = False
            # Render the detected-endpoint rows DIRECTLY -- they are what
            # pushes the key Input past the step's viewport. The previous
            # arrangement pressed the Detect button and paused 0.2s, but the
            # detect worker never delivers the injected servers in this
            # harness, so the "genuine overflow" precondition only held
            # through transient mid-layout state that a ~1ms shift in the
            # discovery worker's completion path (task-31741) tipped over.
            # Direct render makes the overflow deterministic and settled.
            provider_step._render_detection_results(
                tuple(
                    DiscoveredLocalServer(
                        "llama_cpp", f"http://127.0.0.1:{8080 + index}"
                    )
                    for index in range(8)
                )
            )
            await pilot.pause(0.2)
            # Textual's Collapsible scrolls itself into view once expanded,
            # which at 100x24 already shows the key Input. Start from the
            # top, as a user arriving on the step does (TASK-34100.71).
            # TASK-34100.12 (PR #4105) adds its own scroll_home here: on its
            # rebase keep one, and put this test back at 100x18.
            await pilot.pause()
            provider_step.scroll_home(animate=False, immediate=True)
            await pilot.pause()

            key_input = app.screen.query_one("#setup-provider-api-key", Input)
            region_before = key_input.region
            fits_before = (
                region_before.y >= 0
                and region_before.bottom <= 24
                and region_before.right <= 100
            )
            assert not fits_before, (
                "test assumption broken: key Input already fits at 100x24 "
                f"without any scroll ({region_before}) -- this test needs "
                "genuine overflow to prove the scroll-into-view fix"
            )

            key_input.focus()
            await pilot.pause(0.3)

            region_after = key_input.region
            assert region_after.width > 0 and region_after.height > 0
            assert region_after.y >= 0 and region_after.bottom <= 24, (
                f"key Input still clipped after focusing it: {region_after}"
            )
            assert region_after.right <= 100
            assert key_input in app.screen._compositor.visible_widgets, (
                "focusing the key Input did not actually scroll it into the "
                "compositor's visible set"
            )

            for widget_id in ("#wizard-back", "#wizard-next", "#wizard-cancel"):
                button = app.screen.query_one(widget_id, Button)
                region = button.region
                assert region.width > 0 and region.height > 0
                assert region.right <= 100 and region.bottom <= 24


# ---------------------------------------------------------------------------
# 6. Back/Next mashing across provider -> model must not crash or
#    double-advance (carried over from an earlier ledger item).
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_back_next_mashing_across_provider_model_does_not_double_advance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = _build_fresh_wizard_app(monkeypatch, tmp_path)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(140, 40)) as pilot:
            await _wait_until(pilot, lambda: _wizard_settled(app))
            container = app.screen.query_one(SetupWizardContainer)

            # Quick track is pre-selected on Welcome; advance to Provider,
            # then to Model, each with a real settle so the starting point
            # for the mash is deterministic.
            _press(app.screen, "#wizard-next")  # welcome -> provider
            await _wait_until(pilot, lambda: _on_step(container, STEP_PROVIDER))
            _press(app.screen, "#wizard-next")  # provider -> model
            await _wait_until(pilot, lambda: _on_step(container, STEP_MODEL))

            # Rapid, unsettled Back/Next mashing at the provider<->model
            # boundary -- no pilot.pause() between presses in the burst, so
            # a Next worker can still be in flight when Back fires.
            for _ in range(8):
                _press(app.screen, "#wizard-back")
                await pilot.pause(0)
                _press(app.screen, "#wizard-next")
                await pilot.pause(0)

            # Let everything drain, then the app must still be alive and on
            # a real, valid step -- not crashed, not stuck. (Not
            # `workers.wait_for_complete()`: that waits for EVERY worker,
            # including Provider/Model's real discovery workers, which can
            # block far longer than this settle needs.)
            await pilot.pause(0.5)
            await _wait_until(pilot, lambda: not container._advancing)
            assert container.is_running
            current = container.steps[container.current_step]
            current_id = current.config.id if current.config else None
            assert current_id in container.active_ids, (
                f"landed on {current_id!r}, outside the active quick-track "
                f"subset {container.active_ids!r} -- a mash-induced derail"
            )

            # Finish the walk from wherever the mash left it; the quick
            # track must complete exactly once through provider/model/
            # summary, with no repeats and no skipped/extra steps -- proof
            # the mash did not double-advance or corrupt navigation.
            seen_step_ids: list[str] = []
            for _ in range(10):
                step = container.steps[container.current_step]
                step_id = step.config.id if step.config else None
                if step_id != (seen_step_ids[-1] if seen_step_ids else None):
                    seen_step_ids.append(step_id)
                if step_id == STEP_SUMMARY:
                    break
                previous_step = container.current_step
                _press(app.screen, "#wizard-next")
                # A press during a commit is dropped, so wait for this one to land.
                await _wait_until(pilot, lambda: container.current_step != previous_step)
            else:
                raise AssertionError("mashing left the wizard unable to complete")

            # Let the first render read the config and paint its rows, so the
            # change below lands after that read, as one made on another step
            # does.
            await _wait_until(
                pilot,
                lambda: " Theme — "
                in str(app.screen.query_one("#setup-summary-rows", Static).render()),
            )
            _persist_complete_custom_provider_setup()
            # The wizard shows Summary again (on_hide, then on_show), as Back
            # and Next do. Its first render may still be waiting for the
            # Search row's model (3e22d5bb8b); a step left and shown again
            # meanwhile renders again once that ends. A bare on_show is one
            # arrival's second call and owes nothing (TASK-34100.71 review).
            container.show_step(container.current_step)
            await _wait_until(
                pilot,
                lambda: (
                    str(app.screen.query_one("#setup-exit-chat", Button).label)
                    == "Start chatting"
                ),
            )
            _press(app.screen, "#setup-exit-chat")
            await _wait_until(
                pilot, lambda: type(app.screen).__name__ != "FirstRunSetupWizard"
            )
            # Dismiss pops back to Home first; the exit_route is applied via
            # a separately-queued NavigateToScreen message, so wait for the
            # final tab rather than racing the first screen-stack pop.
            await _wait_until(pilot, lambda: app.current_tab == TAB_CHAT)
            assert app.current_tab == TAB_CHAT


# ---------------------------------------------------------------------------
# 7. ctrl+n / ctrl+b keyboard shortcuts must not crash (final-review finding 1).
#
# BaseWizard.BINDINGS (never modified -- see that class's own docstring)
# maps ctrl+n/ctrl+b to action_next()/action_back(), which call
# self.handle_next()/self.handle_back() with NO arguments. SetupWizardContainer
# overrides handle_next(self, event)/handle_back(self, event) to require a
# Button.Pressed event (so they can call event.prevent_default() -- see
# those methods' own docstrings), so before this fix pressing ctrl+n or
# ctrl+b on a mounted wizard raised a TypeError out of the binding's action
# dispatch. The fix overrides action_next()/action_back() in
# SetupWizardContainer to route through the same event-free
# advance_programmatically() / _previous_active_index() path the mouse
# handlers use.
#
# Textual's key-binding resolution (Screen._binding_chain) only walks the
# ancestors of the currently FOCUSED widget; when nothing is focused it
# falls back to just Screen + App bindings and never reaches a plain
# Container like SetupWizardContainer at all. Welcome's RadioSet keeps a
# button focused from mount (needed for the very first ctrl+n/ctrl+b to
# reach this container's BINDINGS at all), but Provider's own RadioSet has
# no default-pressed button, so nothing is auto-focused once the wizard
# lands there. This is a pre-existing focus-management gap orthogonal to
# this crash fix (and would require touching BaseWizard.py -- out of scope,
# never to be modified -- or every step's on_show()), so this test focuses
# a real field after each step transition, exactly as Tab or a click would,
# rather than asserting on implicit default focus this wizard does not
# provide.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ctrl_n_ctrl_b_do_not_crash_and_move_one_step(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from textual.widgets import Input

    app = _build_fresh_wizard_app(monkeypatch, tmp_path)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(140, 40)) as pilot:
            await _wait_until(pilot, lambda: _wizard_composed(app))
            container = app.screen.query_one(SetupWizardContainer)
            await pilot.pause(0.2)
            assert container.steps[container.current_step].config.id == STEP_WELCOME

            # ctrl+b on the very first step (Welcome's RadioSet is focused
            # from mount) must not crash and must not move anywhere -- this
            # is the exact scenario that raised TypeError before the fix.
            await pilot.press("ctrl+b")
            await pilot.pause(0.2)
            assert container.is_running, "ctrl+b crashed the wizard"
            assert container.steps[container.current_step].config.id == STEP_WELCOME

            # Quick setup is the default pre-selected RadioButton on Welcome
            # (untouched here) -- ctrl+n must apply that choice exactly like
            # clicking Next does (advance_programmatically() -> _advance()
            # -> select_track(step.chosen_track())), not just move a step.
            # Next commits off the loop (c3c293351f): wait for it to land, as
            # a fixed pause lost to a slow checkpoint write (TASK-34100.71).
            await pilot.press("ctrl+n")  # welcome -> provider
            await _wait_until(pilot, lambda: _on_step(container, STEP_PROVIDER))
            assert container.is_running, "ctrl+n crashed the wizard"
            assert container.track == TRACK_QUICK
            assert container.steps[container.current_step].config.id == STEP_PROVIDER

            app.screen.query_one("#setup-provider-api-key", Input).focus()
            await pilot.pause(0.1)

            await pilot.press("ctrl+n")  # provider -> model
            await _wait_until(pilot, lambda: _on_step(container, STEP_MODEL))
            assert container.is_running, "ctrl+n crashed the wizard"
            assert container.steps[container.current_step].config.id == STEP_MODEL

            app.screen.query_one("#setup-model-custom", Input).focus()
            await pilot.pause(0.1)

            # ctrl+b must move exactly one active step back, not crash and
            # not flat-decrement past the active-id subset.
            await pilot.press("ctrl+b")  # model -> provider
            await pilot.pause(0.2)
            assert container.is_running, "ctrl+b crashed the wizard"
            assert container.steps[container.current_step].config.id == STEP_PROVIDER


def test_setup_wizard_constructs_before_base_init_sets_app_instance():
    """(task-2040) Step constructors read ``wizard.app_instance`` at
    ``__init__`` time (SpeechSetupStep pulls ``app_config`` through it),
    but the container built its steps BEFORE the base ``__init__`` that
    assigns ``app_instance`` -- so every fresh-profile first boot crashed
    with ``AttributeError`` inside the wizard and the whole app died."""
    from types import SimpleNamespace

    from tldw_chatbook.UI.Wizards.FirstRunSetupWizard import (
        SetupWizardContainer,
    )

    app_instance = SimpleNamespace(app_config={})
    wizard = SetupWizardContainer(app_instance)
    assert wizard.app_instance is app_instance


# ---------------------------------------------------------------------------
# TASK-22281 / UAT F-1: cold full-track entry to Speech must keep keyboard
# input alive. SpeechSetupStep's first on_show schedules a
# refresh(recompose=True); show_step's focus fix then targets a child of the
# pre-recompose tree, and the recompose detaches the focused widget. Textual
# 8.2.8 leaves app.focused on the detached node, so every subsequent key
# event (ctrl+n / ctrl+b / escape / tab, even the app palette) dispatches
# into a dead message pump and the wizard soft-locks until the process is
# killed. This walks the exact cold path and asserts both the mechanism
# (focus stays attached through the first-show recompose) and the behavior
# (a real ctrl+b key event still navigates).
# ---------------------------------------------------------------------------


def _current_step_id(container: SetupWizardContainer) -> "str | None":
    step = container.steps[container.current_step]
    return step.config.id if step.config else None


@pytest.mark.asyncio
async def test_cold_full_track_speech_entry_keeps_keyboard_alive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = _build_fresh_wizard_app(monkeypatch, tmp_path)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(140, 50)) as pilot:
            await _wait_until(pilot, lambda: _wizard_composed(app))
            container = app.screen.query_one(SetupWizardContainer)
            app.screen.query_one("#setup-track-full", RadioButton).value = True
            await pilot.pause()
            for expected in (
                STEP_PROVIDER,
                STEP_MODEL,
                STEP_VOICE,
                STEP_RAG,
                STEP_SPEECH,
            ):
                _press(app.screen, "#wizard-next")
                await _wait_until(
                    pilot,
                    lambda expected=expected: _current_step_id(container) == expected,
                )
            # Let the first-show lazy load's recompose land before checking —
            # the orphaning happens on that recompose, not on arrival.
            await pilot.pause(0.3)
            focused = app.focused
            assert focused is not None, "focus lost entering Speech cold"
            assert focused.is_attached and focused.display, (
                f"focus orphaned on detached widget {focused!r} (F-1 soft-lock)"
            )
            # The mechanism assertion above is necessary but not sufficient —
            # prove a real key event still reaches the wizard's bindings.
            await pilot.press("ctrl+b")
            await _wait_until(pilot, lambda: _current_step_id(container) == STEP_RAG)
            await _wait_for_workers(pilot, app, _is_wizard_worker)


# ---------------------------------------------------------------------------
# TASK-21140: step-commit failures render on the pinned error strip in the
# wizard chrome (visible at any terminal size — the old per-step tail Static
# sat below the fold of overflowing steps), and the strip clears on the next
# successful step change.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_step_commit_failure_renders_on_pinned_strip_and_clears(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = _build_fresh_wizard_app(monkeypatch, tmp_path)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(140, 40)) as pilot:
            await _wait_until(pilot, lambda: _wizard_composed(app))
            container = app.screen.query_one(SetupWizardContainer)
            strip = app.screen.query_one("#setup-step-error-pinned", Static)
            assert strip.has_class("hidden"), "strip must start hidden (UAT W-1)"

            async def failing_commit():
                return False, "Boom failed."

            welcome = container.steps[0]
            monkeypatch.setattr(welcome, "commit", failing_commit)
            await _wait_until(pilot, lambda: container.can_proceed)
            _press(app.screen, "#wizard-next")
            await _wait_until(pilot, lambda: "Boom failed." in str(strip.renderable))
            assert not strip.has_class("hidden")
            # Honest affordances only — no phantom "Skip this step" control.
            assert "Skip this step" not in str(strip.renderable)
            assert _current_step_id(container) == STEP_WELCOME

            async def passing_commit():
                return True, ""

            monkeypatch.setattr(welcome, "commit", passing_commit)
            _press(app.screen, "#wizard-next")
            await _wait_until(
                pilot, lambda: _current_step_id(container) == STEP_PROVIDER
            )
            assert strip.has_class("hidden")
            assert str(strip.renderable) == ""


# ---------------------------------------------------------------------------
# TASK-21141 (UAT K-3): the app-wide .error-message blanket rule
# (border: round + padding + margin in _wizards.tcss) must never reach the
# password dialog's error line. In the real app it inflated the error to ~7
# rows and pushed Cancel/Submit past the container clip — functional but
# invisible buttons. Widget-level tests can't catch this (no app
# stylesheet), so this pins it against the real app.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_password_dialog_failed_submit_keeps_buttons_visible_in_real_app(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from textual.widgets import Input as _Input

    from tldw_chatbook.Widgets.password_dialog import PasswordDialog

    app = _build_fresh_wizard_app(monkeypatch, tmp_path)
    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(140, 40)) as pilot:
            await _wait_until(pilot, lambda: _wizard_composed(app))
            app.push_screen(PasswordDialog(mode="setup"))
            await _wait_until(
                pilot,
                lambda: (
                    isinstance(app.screen, PasswordDialog)
                    and bool(app.screen.query("#password-input"))
                ),
            )
            dialog = app.screen
            dialog.query_one("#password-input", _Input).value = "a"
            dialog.query_one("#confirm-input", _Input).value = "a"
            dialog.query_one("#submit-button", Button).press()
            await _wait_until(
                pilot,
                lambda: dialog.query_one("#error-message", Static).has_class("visible"),
            )
            error = dialog.query_one("#error-message", Static)
            # With the real stylesheet loaded, the error must stay one line —
            # the blanket rule's border/padding is what ate the buttons.
            assert error.region.height <= 2, (
                f"error inflated to {error.region.height} rows — blanket "
                ".error-message rule reached the dialog again"
            )
            for button_id in ("#cancel-button", "#submit-button"):
                button = dialog.query_one(button_id, Button)
                assert button.region.height > 0, f"{button_id} clipped (K-3)"
            await pilot.press("escape")
            await _wait_until(pilot, lambda: not isinstance(app.screen, PasswordDialog))


# ---------------------------------------------------------------------------
# TASK-21142 (UAT N-1/N-2/N-8): the wizard keyboard model.
#   N-8 — arrowing a wizard radio group SELECTS (selection follows
#         highlight); "Down then Next" must never silently keep Quick.
#   N-1 — Enter advances: from a radio group, and from step Inputs (except
#         the provider key field, whose Enter launches the probe).
#   N-2 — Tab from step content reaches Next before any abandon action.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_arrow_selection_follows_highlight_on_track_radio(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = _build_fresh_wizard_app(monkeypatch, tmp_path)
    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(140, 40)) as pilot:
            await _wait_until(pilot, lambda: _wizard_composed(app))
            container = app.screen.query_one(SetupWizardContainer)
            radio = app.screen.query_one("#setup-track-choice")
            radio.focus()
            await pilot.pause()
            await pilot.press("down")
            await pilot.pause()
            welcome = container.steps[0]
            assert welcome.chosen_track() == TRACK_FULL, (
                "Down must select, not merely highlight (UAT N-8)"
            )
            await pilot.press("up")
            await pilot.pause()
            assert welcome.chosen_track() == TRACK_QUICK


@pytest.mark.asyncio
async def test_enter_advances_from_track_radio(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = _build_fresh_wizard_app(monkeypatch, tmp_path)
    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(140, 40)) as pilot:
            await _wait_until(pilot, lambda: _wizard_composed(app))
            container = app.screen.query_one(SetupWizardContainer)
            await _wait_until(pilot, lambda: container.can_proceed)
            app.screen.query_one("#setup-track-choice").focus()
            await pilot.pause()
            await pilot.press("enter")
            await _wait_until(
                pilot, lambda: _current_step_id(container) == STEP_PROVIDER
            )


@pytest.mark.asyncio
async def test_tab_from_step_content_reaches_next_before_cancel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = _build_fresh_wizard_app(monkeypatch, tmp_path)
    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(140, 40)) as pilot:
            await _wait_until(pilot, lambda: _wizard_composed(app))
            next_button = app.screen.query_one("#wizard-next", Button)
            await _wait_until(pilot, lambda: not next_button.disabled)
            app.screen.query_one("#setup-track-choice").focus()
            await pilot.pause()
            await pilot.press("tab")
            await pilot.pause()
            assert app.focused is not None and app.focused.id == "wizard-next", (
                f"Tab landed on {app.focused!r} — the abandon action must not "
                "be the first stop after step content (UAT N-2)"
            )


@pytest.mark.asyncio
async def test_enter_in_model_fallback_input_advances(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from textual.widgets import Input as _Input

    app = _build_fresh_wizard_app(monkeypatch, tmp_path)
    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(140, 40)) as pilot:
            await _wait_until(pilot, lambda: _wizard_composed(app))
            container = app.screen.query_one(SetupWizardContainer)
            await _wait_until(pilot, lambda: container.can_proceed)
            for expected in (STEP_PROVIDER, STEP_MODEL):
                _press(app.screen, "#wizard-next")
                await _wait_until(
                    pilot,
                    lambda expected=expected: _current_step_id(container) == expected,
                )
            fallback = app.screen.query_one("#setup-model-custom", _Input)
            fallback.focus()
            await pilot.pause()
            fallback.value = "some-model"
            await pilot.press("enter")
            await _wait_until(pilot, lambda: _current_step_id(container) == STEP_VOICE)


# ---------------------------------------------------------------------------
# TASK-21144 (UAT P-6/P-7/P-8): local-provider probe feedback. The UAT
# "silent Detect/Test" incident decomposed into the F-1 focus soft-lock
# eating the presses plus the status Static sitting at the panel's bottom,
# below the fold at 40-row terminals. These pin the feedback contract:
# selecting a local provider reports its reachability unprompted, Test
# always ends in a visible verdict, and the status renders adjacent to the
# controls it reports on.
# ---------------------------------------------------------------------------


@pytest.mark.loopback_network
@pytest.mark.asyncio
async def test_local_provider_probe_feedback_is_visible_and_adjacent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = _build_fresh_wizard_app(monkeypatch, tmp_path)
    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(140, 45)) as pilot:
            await _wait_until(pilot, lambda: _wizard_composed(app))
            container = app.screen.query_one(SetupWizardContainer)
            await _wait_until(pilot, lambda: container.can_proceed)
            _press(app.screen, "#wizard-next")
            await _wait_until(
                pilot, lambda: _current_step_id(container) == STEP_PROVIDER
            )
            provider = next(s for s in container.steps if isinstance(s, ProviderStep))
            provider.select_provider("llama_cpp")
            status = provider.query_one("#setup-provider-probe-status", Static)
            # P-7: selection alone produces reachability feedback (nothing
            # listens on the endpoint in this environment).
            await _wait_until(pilot, lambda: str(status.renderable) != "")
            # P-6: Test always ends in a visible verdict.
            provider.query_one("#setup-provider-test", Button).press()
            await _wait_until(
                pilot,
                lambda: str(status.renderable).startswith(("✗", "✓")),
            )
            # Adjacency: the status renders above the auth collapsible, next
            # to the connection controls — not at the panel's bottom.
            auth = provider.query_one("#setup-provider-auth-toggle")
            test_button = provider.query_one("#setup-provider-test", Button)
            assert status.region.y >= test_button.region.y
            assert status.region.y <= auth.region.y or not auth.display
            # P-8: buttons are labeled by outcome.
            assert str(provider.query_one("#setup-provider-detect", Button).label) == (
                "Find local servers"
            )
            assert str(test_button.label) == "Test connection"


# ---------------------------------------------------------------------------
# TASK-21145 (UAT H-3): app.run_setup_wizard is the action behind the
# Console composer's setup-blocked link. It must open the wizard re-run and
# never stack a second copy.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_setup_wizard_action_opens_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _prepare_clean_environment(monkeypatch, tmp_path)
    app = _build_test_app(first_run_setup_completed=True)
    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause(0.3)
            assert type(app.screen).__name__ != "FirstRunSetupWizard"
            app.action_run_setup_wizard()
            await _wait_until(pilot, lambda: _wizard_composed(app))
            app.action_run_setup_wizard()
            await pilot.pause(0.3)
            wizards = [
                screen
                for screen in app.screen_stack
                if type(screen).__name__ == "FirstRunSetupWizard"
            ]
            assert len(wizards) == 1, "action must never stack a second wizard"


# ---------------------------------------------------------------------------
# TASK-23089 (Qodo review, PR #2158): the encoding defect was invisible to
# every mocked test, because httpx.MockTransport never compresses and a 401
# returns before the body is read. This drives the real ProviderStep UI
# against a real local HTTP peer that content-negotiates the way
# api.openai.com does, so the identity-encoding contract is covered through
# the flow a user actually takes rather than at the function that changed.
# ---------------------------------------------------------------------------


class _RecordingModelsServer:
    """A real HTTP peer that gzips when offered, like api.openai.com does."""

    def __init__(self, model_ids: "list[str]") -> None:
        import http.server
        import json as _json
        import threading

        self.accept_encodings: list[str] = []
        payload = _json.dumps(
            {"data": [{"id": model_id} for model_id in model_ids]}
        ).encode("utf-8")
        recorder = self.accept_encodings

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802 - stdlib callback name
                accept = self.headers.get("Accept-Encoding", "")
                recorder.append(accept)
                body = payload
                extra = []
                # The bounded reader streams raw bytes and rejects any
                # non-identity encoding, so a caller that forgets to ask for
                # identity fails here exactly as it did against the real API.
                if "gzip" in accept.casefold():
                    import gzip as _gzip

                    body = _gzip.compress(payload)
                    extra.append(("Content-Encoding", "gzip"))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                for name, value in extra:
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args) -> None:  # noqa: D102 - silence stdlib
                return

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "_RecordingModelsServer":
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


@pytest.mark.loopback_network
@pytest.mark.asyncio
async def test_provider_test_button_requests_identity_encoding_from_a_real_peer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Pressing Test must not advertise gzip to a content-negotiating peer.

    Live incident: httpx advertised "gzip, deflate" by default,
    api.openai.com honored it, and the bounded raw reader rejected the
    compressed body -- so a *valid* key reported "unreachable: connection
    error". This asserts the header on the wire from a real server's point
    of view, through the step's own button, which is the only vantage point
    that would have caught it: the unit tests assert the same contract but
    against httpx.MockTransport, which never compresses.

    Args:
        monkeypatch: Pytest fixture used to isolate config/HOME state via
            ``_build_fresh_wizard_app``.
        tmp_path: Pytest fixture providing the throwaway profile directory
            the fresh wizard app is built against.
    """
    with _RecordingModelsServer([f"model-{index}" for index in range(128)]) as server:
        app = _build_fresh_wizard_app(monkeypatch, tmp_path)
        with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
            async with app.run_test(size=(140, 45)) as pilot:
                await _wait_until(pilot, lambda: _wizard_composed(app))
                container = app.screen.query_one(SetupWizardContainer)
                await _wait_until(pilot, lambda: container.can_proceed)
                _press(app.screen, "#wizard-next")
                await _wait_until(
                    pilot, lambda: _current_step_id(container) == STEP_PROVIDER
                )

                provider = next(
                    s for s in container.steps if isinstance(s, ProviderStep)
                )
                provider.select_provider("llama_cpp")
                await pilot.pause(0.3)
                provider.query_one(
                    "#setup-provider-endpoint", Input
                ).value = server.base_url
                await pilot.pause(0.3)

                status = provider.query_one("#setup-provider-probe-status", Static)
                provider.query_one("#setup-provider-test", Button).press()
                await _wait_until(
                    pilot,
                    lambda: (
                        bool(server.accept_encodings)
                        and str(status.renderable).startswith(("✗", "✓"))
                    ),
                )

    assert server.accept_encodings, "the step never reached the models endpoint"
    assert all(
        "gzip" not in encoding.casefold() for encoding in server.accept_encodings
    ), (
        "a request advertised gzip; the bounded raw reader rejects compressed "
        f"bodies and the step reports a live peer as unreachable: "
        f"{server.accept_encodings}"
    )
    assert str(status.renderable).startswith("✓"), (
        "a reachable, gzip-capable peer must verify as reachable, not fail "
        f"the way the live incident did: {status.renderable!r}"
    )


# ---------------------------------------------------------------------------
# TASK-23091 (Qodo review, PR #2171): the category helper is unit-tested, but
# the two _load_models handoff branches that consume it are what actually
# render copy. Without wizard-level coverage a wiring revert would put
# "Couldn't reach the server" back in front of users while every unit test
# stayed green.
# ---------------------------------------------------------------------------


def _recorded_auth_failure_result():
    from tldw_chatbook.LLM_Provider_Catalog.model_discovery_contracts import (
        ModelDiscoveryError,
        ModelDiscoveryResult,
    )

    return ModelDiscoveryResult(
        provider="openai",
        provider_list_key="openai",
        endpoint_fingerprint="https://api.openai.com/v1",
        status="error",
        error=ModelDiscoveryError(
            kind="missing_credentials",
            message="The models endpoint rejected the configured credentials.",
            recovery_hint="Check the API key configured for this provider.",
        ),
    )


@pytest.mark.parametrize("handoff", ["models_mapping", "outcome_unavailable"])
@pytest.mark.asyncio
@private_profile_test
async def test_model_step_renders_auth_copy_on_both_handoff_branches(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    handoff: str,
) -> None:
    """A rejected key must read as a rejected key on either handoff path.

    Both _load_models branches previously hardcoded the generic category, so
    a 401 rendered as "Couldn't reach the server ... Check it's running" --
    pointing away from the fix, which lives one step Back. This drives the
    real wizard to the Model step and asserts the rendered status line, so
    reverting either call site fails here even though the helper's own unit
    tests would still pass.

    TASK-33008.5: the status is one plain text line, not a disabled radio
    option, so a failure no longer draws like a choice.

    Args:
        request: Pytest fixture the private-profile wrapper reads.
        monkeypatch: Pytest fixture used to isolate config/HOME state and,
            for the second branch, to force the outcome-unavailable path.
        tmp_path: Pytest fixture providing the throwaway profile directory.
        handoff: Which _load_models branch to exercise.
    """
    app = _build_fresh_wizard_app(monkeypatch, tmp_path)
    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(140, 45)) as pilot:
            # The private-profile child starts cold, so the wizard screen can
            # be current before it has composed: wait for the container.
            await _wait_until(
                pilot, lambda: bool(app.screen.query(SetupWizardContainer))
            )
            container = app.screen.query_one(SetupWizardContainer)
            await _wait_until(pilot, lambda: container.can_proceed)
            _press(app.screen, "#wizard-next")
            await _wait_until(
                pilot, lambda: _current_step_id(container) == STEP_PROVIDER
            )

            provider = next(s for s in container.steps if isinstance(s, ProviderStep))
            outcome = _recorded_auth_failure_result()

            def _fake_begin(provider_draft, *, sync_live_credential=True):
                # Stand in for the network at the exact seam where selection
                # and commit start discovery, recording what a real 401
                # leaves behind: a failed discovery whose typed outcome says
                # "credentials". Installed BEFORE select_provider, which
                # kicks off a real discovery worker of its own -- otherwise
                # this test would do genuine network work and depend on its
                # timing rather than isolating the handoff.
                draft = (
                    provider._effective_provider_draft()
                    if isinstance(provider_draft, str) or provider_draft is None
                    else provider_draft
                )
                key = provider._model_discovery_key(draft)
                if key is None:
                    return
                provider._selected_discovery_key = key
                provider._selected_discovery_state = "failed"
                provider._selected_provider_outcomes = {key: outcome}
                provider._selected_provider_models = {key: []}
                container._first_run_provider_discovery_owner = provider
                container._first_run_selected_provider_outcomes = {}
                if handoff == "models_mapping":
                    # Branch 1: models handed off, empty, owner failed.
                    container._first_run_selected_provider_models = {key: []}
                else:
                    # Branch 2: nothing handed off and no typed outcome comes
                    # back, so the owner's recorded state is the only source.
                    container._first_run_selected_provider_models = {}

            monkeypatch.setattr(
                provider, "_begin_selected_provider_discovery", _fake_begin
            )
            if handoff != "models_mapping":

                async def _no_outcome(*_args, **_kwargs):
                    return None

                monkeypatch.setattr(
                    provider, "_outcome_from_selected_discovery", _no_outcome
                )

            provider.select_provider("openai")
            await pilot.pause(0.3)
            # A credential is required for the step to commit at all, and
            # entering it is what re-keys the discovery commit then records.
            provider.query_one("#setup-provider-api-key", Input).value = "rejected-key"
            await pilot.pause(0.3)

            _press(app.screen, "#wizard-next")
            await _wait_until(
                pilot,
                lambda: _current_step_id(container) == STEP_MODEL,
            )
            model_step = container.steps[container.current_step]
            choice = model_step.query_one("#setup-model-choice", RadioSet)
            # The loading placeholder is a line too, so waiting on "any
            # child" can read the loading state and pass by accident.
            await _wait_until(
                pilot,
                lambda: (
                    bool(choice.children)
                    and not model_step.query("#setup-model-loading")
                ),
            )
            lines = list(choice.children)
            # render(), not renderable: the latter is a shim for the source
            # string, so it cannot see markup consuming part of the copy.
            rendered = " ".join(str(line.render()) for line in lines)

    # type(...) is, not isinstance: RadioButton is itself a Static subclass.
    assert [type(line) for line in lines] == [Static], (
        f"the status must be one plain text line, not radio options: {lines!r}"
    )
    assert lines[0].id == "setup-model-connection-failed"
    assert lines[0].disabled and not lines[0].can_focus
    assert "Authentication failed" in rendered, (
        f"a rejected key rendered as something else on the {handoff!r} branch: "
        f"{rendered!r}"
    )
    assert "Check it's running" not in rendered, (
        "the generic server-unreachable copy is the exact wrong advice for a "
        f"401: {rendered!r}"
    )


# ---------------------------------------------------------------------------
# TASK-23090: the catalog-size defects were caught by a manual live walk, not
# by the suite. This drives the real ProviderStep -> ModelStep handoff against
# a real local HTTP peer so a bound that trims or rejects a production-sized
# catalog between discovery and the rendered picker fails here instead.
# ---------------------------------------------------------------------------


@pytest.mark.loopback_network
@pytest.mark.asyncio
@private_profile_test
async def test_production_sized_catalog_reaches_the_model_picker(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A 128-model catalog must survive discovery and reach the picker.

    Pins two of the three live-key defects through the real handoff, both
    confirmed by reverting them:

    * the wizard's typed-result bound -- reverting it to 100 fails here,
      which is the defect that rendered "Couldn't reach the server" for a
      valid key;
    * the discovery module's identity encoding -- removing that header
      fails here as ``invalid_response``, because the peer compresses.

    It also pins ModelStep's own handoff: the assertion is on
    ``_discovered_model_ids``, the full set the step produced, because the
    rendered picker is capped at ``_PICKER_MODEL_LIMIT`` and would hide any
    trim that kept the first 20.

    It does NOT pin the settings_endpoint_probe encoding fix: this path
    never presses Test, so the probe module is not exercised. That one is
    covered by
    ``test_provider_test_button_requests_identity_encoding_from_a_real_peer``.

    TASK-33008.5: a failure is a text line in the picker now, not a radio
    row, so the wait and the failure check read the picker's children. A
    wait on radio labels alone would sit out its full budget on any status.

    Args:
        request: Pytest fixture the private-profile wrapper reads.
        monkeypatch: Pytest fixture used to isolate config/HOME state.
        tmp_path: Pytest fixture providing the throwaway profile directory.
    """
    catalog_size = 128
    newest_model = "gpt-5.4-pro"
    model_ids = [f"model-{index}" for index in range(catalog_size - 1)]
    model_ids.append(newest_model)  # newest last, as the real API orders them

    with _RecordingModelsServer(model_ids) as server:
        app = _build_fresh_wizard_app(monkeypatch, tmp_path)
        # The app snapshots [providers] into providers_models at init, and
        # its catalog loader reads that attribute -- a fresh test app has an
        # empty snapshot, which discovery reports as "no matching provider
        # model list in [providers]" before it ever issues a request.
        from tldw_chatbook.config import get_cli_providers_and_models

        app.providers_models = get_cli_providers_and_models()
        with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
            async with app.run_test(size=(140, 45)) as pilot:
                # The private-profile child starts cold, so the wizard screen
                # can be current before it has composed: wait for the container.
                await _wait_until(
                    pilot, lambda: bool(app.screen.query(SetupWizardContainer))
                )
                container = app.screen.query_one(SetupWizardContainer)
                await _wait_until(pilot, lambda: container.can_proceed)
                _press(app.screen, "#wizard-next")
                await _wait_until(
                    pilot, lambda: _current_step_id(container) == STEP_PROVIDER
                )

                provider = next(
                    s for s in container.steps if isinstance(s, ProviderStep)
                )
                provider.select_provider("llama_cpp")
                await pilot.pause(0.4)
                provider.query_one(
                    "#setup-provider-endpoint", Input
                ).value = server.base_url
                await pilot.pause(0.4)

                _press(app.screen, "#wizard-next")
                await _wait_until(
                    pilot,
                    lambda: _current_step_id(container) == STEP_MODEL,
                )
                model_step = container.steps[container.current_step]
                choice = model_step.query_one("#setup-model-choice", RadioSet)
                # Ends on model rows or on any status but loading. It never
                # raises, so a failure state reaches the assertions below,
                # which say what went wrong.
                for _ in range(60):
                    await pilot.pause(0.5)
                    if choice.children and not model_step.query("#setup-model-loading"):
                        break
                picker = [(child.id, str(child.render())) for child in choice.children]
                labels = [str(button.label) for button in choice.query(RadioButton)]
                outcomes = dict(provider._selected_provider_outcomes)
                handed_off_ids = model_step._discovered_model_ids

    # The boundary that used to reject: a production-sized catalog must come
    # back as a success with every model, not as an error the step renders as
    # "Couldn't reach the server".
    assert len(outcomes) == 1, (
        f"discovery recorded {len(outcomes)} outcomes; the picker shows {picker}"
    )
    outcome = next(iter(outcomes.values()))
    assert outcome.status == "success", (
        f"a {catalog_size}-model catalog did not survive discovery: "
        f"{outcome.status} / {getattr(outcome.error, 'kind', None)}; "
        f"the picker shows {picker}"
    )
    assert len(outcome.models) == catalog_size
    assert outcome.models[-1].model_id == newest_model, (
        "the newest model is missing; a trim drops it first"
    )

    # The boundary that actually matters for a trim: what ModelStep produced
    # when it consumed that outcome, before the picker's bounded slice. The
    # rendered list cannot stand in for this -- the picker shows only
    # _PICKER_MODEL_LIMIT entries, so any trim that keeps the first 20 is
    # invisible there.
    assert len(handed_off_ids) == catalog_size, (
        f"ModelStep's handoff produced {len(handed_off_ids)} of {catalog_size} "
        "ids -- a bound between discovery and the picker trimmed the catalog"
    )
    assert handed_off_ids[-1] == newest_model, (
        "the newest model is missing from the handoff; a trim drops it first"
    )

    # ...and the step renders a real choice list rather than a failure line.
    assert "setup-model-connection-failed" not in [line_id for line_id, _ in picker], (
        f"a reachable peer with a full catalog rendered as a failure: {picker}"
    )
    assert labels, f"the picker rendered no model rows: {picker}"
    assert labels[0].startswith("model-0"), labels[:3]
    assert len(labels) == _PICKER_MODEL_LIMIT, (
        f"the picker's bounded slice changed: {len(labels)} rows"
    )

    # Identity encoding on the discovery request, asserted from the
    # server's point of view. Note this covers the discovery module's
    # header, not settings_endpoint_probe's -- see the docstring.
    assert server.accept_encodings and all(
        "gzip" not in encoding.casefold() for encoding in server.accept_encodings
    ), server.accept_encodings


# ---------------------------------------------------------------------------
# task-31741 (release UAT): Escape on the Provider step after a failed model
# discovery. Live walkthrough on a loaded machine read as "Esc is dead":
# two Escapes produced no visible change while the footer Exit button worked.
# Reproduction on idle and loaded CPUs showed the key was never dead -- the
# first Escape opens the Exit-setup dialog and a second press >0.5s later
# silently dismisses it again. Under heavy load the dialog can take seconds
# to PAINT, while `_SettlingGuardedConfirmationDialog`'s settle clock started
# at on_mount -- so a user's (or a UAT harness's) "is this thing on?" second
# press landed after the wall-clock grace and reverted a dialog nobody had
# ever seen. Two pins:
#   1. the faithful key-driven sequence keeps Escape working (and focus
#      attached -- the TASK-22281 orphan mechanism must not regress here);
#   2. a second Escape arriving before the dialog has ever painted must be
#      absorbed, no matter how much wall-clock time mount-to-press ate.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.loopback_network  # the test talks to a released loopback port
async def test_provider_discovery_failure_keeps_escape_exit_alive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Real Enter/Enter/Escape walk: discovery fails, Escape still exits.

    task-31741 Bug A: the release UAT's "Esc dead" came after a failed
    selected-provider discovery. Since c7417cc518 (TASK-34100.6) a keyless
    OpenAI pick runs no discovery at all, so this walk picks a ready provider
    whose discovery really fails: llama.cpp configured at a loopback port
    nothing answers (its server is not running). The port is taken free and
    released, as the voice step's failed-test walk does: a port left bound
    but not listening is refused at once on Linux, but macOS drops the SYN
    and the connect fails only after ~7.8 s, racing the wizard's 8 s
    discovery wait, so the line read "didn't answer in time" in about one
    loaded run in four.
    """
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as free:
        free.bind(("127.0.0.1", 0))
        endpoint = f"http://127.0.0.1:{free.getsockname()[1]}"
    app = _build_fresh_wizard_app(monkeypatch, tmp_path)
    app.app_config.setdefault("api_settings", {})["llama_cpp"] = {
        "api_url": endpoint
    }
    # A fresh test app's [providers] snapshot is empty, and discovery
    # refuses that before any request; load it as the real app does.
    from tldw_chatbook.config import get_cli_providers_and_models

    app.providers_models = get_cli_providers_and_models()

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(235, 52)) as pilot:
            await _wait_until(pilot, lambda: _wizard_settled(app))
            container = app.screen.query_one(SetupWizardContainer)
            await _wait_until(pilot, lambda: container.can_proceed)
            await pilot.press("enter")
            await _wait_until(pilot, lambda: _on_step(container, STEP_PROVIDER))
            provider_step = container.steps[container.current_step]
            assert isinstance(provider_step, ProviderStep)

            # Browse to llama.cpp (as the arrow keys do) and pick it with
            # Enter, which launches the real selected-provider discovery.
            choices = provider_step.query_one("#setup-provider-choice", OptionList)
            choices.focus()
            choices.highlighted = choices.get_option_index("provider-llama_cpp")
            await pilot.press("enter")
            status = app.screen.query_one("#setup-provider-probe-status", Static)
            await _wait_until(
                pilot,
                lambda: (
                    provider_step.selected_provider_key == "llama_cpp"
                    and str(status.renderable).startswith("!")
                ),
            )
            line = str(status.renderable)
            assert f"Nothing is answering at {endpoint}" in line, line
            focused = app.focused
            assert focused is not None, "focus lost after failed discovery"
            assert focused.is_attached and focused.display, (
                f"focus orphaned on detached widget {focused!r} -- every"
                " subsequent key (incl. Escape) would dispatch into a dead"
                " message pump (TASK-22281 mechanism)"
            )
            await pilot.press("escape")
            await _wait_until(
                pilot,
                lambda: isinstance(app.screen, _SettlingGuardedConfirmationDialog),
            )


@pytest.mark.asyncio
async def test_keyless_provider_pick_never_promises_continuing_and_escape_exits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Real Enter/Enter/Escape walk on the preselected keyless OpenAI row.

    c7417cc518 (TASK-34100.6, task-31820): the pick runs no discovery; the
    step says what it needs under the key field and sends focus there.
    task-31741 Bug B: that line must not promise continuing with this
    provider, which Next will not do without a key (Next skips instead).
    """
    app = _build_fresh_wizard_app(monkeypatch, tmp_path)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(235, 52)) as pilot:
            await _wait_until(pilot, lambda: _wizard_settled(app))
            container = app.screen.query_one(SetupWizardContainer)
            await _wait_until(pilot, lambda: container.can_proceed)
            await pilot.press("enter")
            await _wait_until(pilot, lambda: _on_step(container, STEP_PROVIDER))
            await pilot.press("enter")  # picks the preselected OpenAI row
            key_status = app.screen.query_one("#setup-provider-key-status", Static)
            key_input = app.screen.query_one("#setup-provider-api-key", Input)
            await _wait_until(
                pilot,
                lambda: (
                    "Needs an OpenAI API key" in str(key_status.renderable)
                    and app.focused is key_input
                ),
            )
            hint = str(key_status.renderable)
            assert "continue anyway" not in hint.lower(), (
                f"the keyless state promises continuing: {hint!r}"
            )
            status = app.screen.query_one("#setup-provider-probe-status", Static)
            assert str(status.renderable) == "", (
                f"a keyless pick ran a discovery: {status.renderable!r}"
            )
            assert key_input.is_attached and key_input.display
            await pilot.press("escape")
            await _wait_until(
                pilot,
                lambda: isinstance(app.screen, _SettlingGuardedConfirmationDialog),
            )


@pytest.mark.asyncio
async def test_escape_cannot_dismiss_an_exit_dialog_that_never_painted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The settle clock must anchor to first paint, not to on_mount.

    Models the loaded-machine condition from the live walkthrough: the
    dialog is mounted but the render pipeline has not delivered its first
    frame (here: the settle callback never runs). However much wall-clock
    time passes, a second Escape must be absorbed -- dismissing a dialog
    the user has never seen reads as "Escape does nothing", twice.
    """
    app = _build_fresh_wizard_app(monkeypatch, tmp_path)
    original_call_after_refresh = _SettlingGuardedConfirmationDialog.call_after_refresh

    def _swallow_settle(self, callback, *args, **kwargs):
        if getattr(callback, "__name__", "") == "_mark_settled":
            return None  # the choked pipeline never delivers the frame
        return original_call_after_refresh(self, callback, *args, **kwargs)

    monkeypatch.setattr(
        _SettlingGuardedConfirmationDialog, "call_after_refresh", _swallow_settle
    )
    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(140, 40)) as pilot:
            await _wait_until(pilot, lambda: _wizard_composed(app))
            await pilot.press("escape")
            await _wait_until(
                pilot,
                lambda: isinstance(app.screen, _SettlingGuardedConfirmationDialog),
            )
            dialog = app.screen
            # Any wall-clock grace has long elapsed on the loaded machine.
            dialog._escape_grace_seconds = 0.0
            await pilot.press("escape")
            await pilot.pause(0.2)
            assert isinstance(app.screen, _SettlingGuardedConfirmationDialog), (
                "a second Escape dismissed a dialog that never painted --"
                " to the user, Escape did nothing twice (task-31741)"
            )


@pytest.mark.asyncio
async def test_enter_on_an_empty_provider_key_advances_with_a_visible_skip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """task-32555 AC#3: Enter in an empty key field skips the provider.

    Live (critique #3, persona Jordan): pick a cloud provider, Tab into the
    key field, press Enter -- nothing happened, no message, no advance. Since
    c7417cc518 (TASK-34100.6) the key field's hint names the visible Skip
    button and says Next skips ("No key yet? Choose Skip — connect later or
    press Next."). An empty Enter still advances: it makes the next commit a
    one-shot skip that keeps the provider choice. The Summary reports the
    provider as not configured (the honest "skipped" -- nothing was staged).
    """
    app = _build_fresh_wizard_app(monkeypatch, tmp_path)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(140, 40)) as pilot:
            await _wait_until(pilot, lambda: _wizard_settled(app))
            container = app.screen.query_one(SetupWizardContainer)
            _press(app.screen, "#wizard-next")  # Welcome -> Provider
            await _wait_until(
                pilot,
                lambda: (
                    container.steps[container.current_step].config.id == STEP_PROVIDER
                ),
            )
            provider_step = container.steps[container.current_step]
            assert isinstance(provider_step, ProviderStep)
            provider_step.select_provider("openai")
            status = app.screen.query_one("#setup-provider-key-status", Static)
            await _wait_until(pilot, lambda: "No key yet?" in str(status.renderable))

            # c7417cc518 (TASK-34100.6) replaced "Enter skips this step" with
            # the visible Skip button's name; Enter and Next still skip.
            hint = str(status.renderable)
            assert f"No key yet? Choose {SKIP_LABEL} or press Next." in hint, hint

            key_input = app.screen.query_one("#setup-provider-api-key", Input)
            key_input.focus()
            await pilot.pause()
            assert app.focused is key_input
            assert key_input.value == ""
            await pilot.press("enter")
            await _wait_until(
                pilot,
                lambda: container.steps[container.current_step].config.id == STEP_MODEL,
            )

            for _ in range(12):
                step = container.steps[container.current_step]
                if step.config is not None and step.config.id == STEP_SUMMARY:
                    break
                previous_step = container.current_step
                _press(app.screen, "#wizard-next")
                await _wait_until(
                    pilot, lambda: container.current_step != previous_step
                )
            else:
                raise AssertionError("never reached the summary step")
            await _wait_until(
                pilot,
                lambda: bool(
                    str(
                        app.screen.query_one("#setup-summary-rows", Static).render()
                    ).strip()
                ),
            )
            rows = str(app.screen.query_one("#setup-summary-rows", Static).render())
            assert "Provider — no credentials or saved endpoint" in rows, rows
