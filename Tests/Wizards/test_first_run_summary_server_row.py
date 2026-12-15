"""The setup Summary's "tldw server" row (TASK-34100.21).

The Summary never said whether chatbook runs on this computer only or with a
tldw server. Spec D3 part 1 adds an always-present row, third (after the chat
pair, spec D4), on both tracks, with one of four values. The value is the one
Settings ▸ Overview shows (``runtime_policy.server_row``), read from the
runtime-source owner when the Summary paints (ADR-033), never from what the
wizard remembered.

RED: run against 674312b1fe + c4cad2a2ef (the presenter, before the Summary
used it), every test here failed on the missing row or the missing
``ROW_NOTICE``; Implementation Notes record the run.
"""

from __future__ import annotations

import asyncio
import copy
import tomllib
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Static

from tldw_chatbook.config import CONFIG_TOML_CONTENT
from tldw_chatbook.runtime_policy.bootstrap import (
    RuntimePolicyContext,
    synchronize_runtime_source_state_with_app_config,
)
from tldw_chatbook.runtime_policy.server_row import present_server_row
from tldw_chatbook.runtime_policy.types import RuntimeSourceState
from tldw_chatbook.UI.Wizards import first_run_setup_state as wizard_state
from tldw_chatbook.UI.Wizards.BaseWizard import WizardStepConfig
from tldw_chatbook.UI.Wizards.first_run_summary_step import (
    SummaryStep,
    attention_first,
)

SERVER = "http://127.0.0.1:18110"
HOST = "127.0.0.1:18110"
NOW = datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)
NONE_LINE = "✓ tldw server — none — Library and notes stay on this computer"


def _template() -> dict:
    return tomllib.loads(CONFIG_TOML_CONTENT)


def _with_server(config: dict | None = None) -> dict:
    config = copy.deepcopy(config or _template())
    config["tldw_api"] = {"base_url": SERVER, "auth_token": "real-key"}
    return config


def _state(config: dict, *, source="server", reachability="unknown", checked_at=None):
    state = synchronize_runtime_source_state_with_app_config(
        RuntimeSourceState(active_source=source), config
    )
    return replace(
        state,
        server_reachability=reachability,
        server_reachability_checked_at=checked_at,
    )


def _line(row: wizard_state.SummaryRow) -> str:
    return f"{row.glyph} {row.label}" + (f" — {row.detail}" if row.detail else "")


def _rows(config: dict, server=None) -> tuple[wizard_state.SummaryRow, ...]:
    return wizard_state.build_summary_rows(
        config, {}, rag_deps_installed=False, tldw_server=server
    )


# -- the rows, pure --------------------------------------------------------


def test_every_summary_has_the_row_third_and_a_fresh_profile_reads_none():
    """AC#1/AC#2: the shipped template's [tldw_api] (which the runtime state
    calls configured) is no server; the row is always there, after the chat
    pair, and the Summary has eleven rows."""
    template = _template()
    server = present_server_row(_state(template, source="local"), template, now=NOW)
    for rows in (_rows(template), _rows(template, server)):
        assert [row.label for row in rows][:3] == [
            "Provider",
            "Default model",
            "tldw server",
        ]
        assert len(rows) == 11
        assert _line(rows[2]) == NONE_LINE


@pytest.mark.parametrize(
    ("source", "reachability", "checked_at", "line"),
    (
        ("server", "reachable", NOW, f"✓ tldw server — {HOST} — connected"),
        ("server", "unreachable", NOW, f"! tldw server — {HOST} — not reachable now"),
        ("local", "unknown", None, f"✓ tldw server — none in use — {HOST} is set up but off"),
        ("server", "unknown", None, f"– tldw server — {HOST} — checking…"),
        (
            "server",
            "reachable",
            NOW - timedelta(minutes=6),
            f"– tldw server — {HOST} — checking…",
        ),
    ),
    ids=("connected", "not-reachable", "set-up-but-off", "checking", "stale"),
)
def test_the_four_values_and_the_checking_state(source, reachability, checked_at, line):
    """AC#1: the AC's four values, word for word, and "checking…" (never a
    claim) until a check under 5 minutes old answers."""
    config = _with_server()
    state = _state(config, source=source, reachability=reachability, checked_at=checked_at)
    rows = _rows(config, present_server_row(state, config, now=NOW))
    assert _line(rows[2]) == line


def test_the_notice_state_renders_bang_first_and_ranks_after_x():
    """AC#1/AC#5: '!' is the line's first character, so the read-back's
    attention order (g09, TASK-34100.12) puts it right after the ✗ lines."""
    assert wizard_state.SummaryRow("x", wizard_state.ROW_NOTICE).glyph == "!"
    assert not wizard_state.SummaryRow("x", wizard_state.ROW_NOTICE).ok
    config = _with_server()
    state = _state(config, reachability="unreachable", checked_at=NOW)
    rows = _rows(config, present_server_row(state, config, now=NOW))
    ordered = attention_first([_line(row) for row in rows])
    marks = [line[:1] for line in ordered]
    first_bang = marks.index("!")
    assert all(mark == "✗" for mark in marks[:first_bang])
    assert ordered[first_bang] == f"! tldw server — {HOST} — not reachable now"


def test_the_overlays_and_the_primary_action_leave_the_row_alone():
    """Only Provider and Default model drive the Summary's primary action;
    the probe-failure, listing-key and Model-skip overlays never touch the
    tldw server row."""
    from tldw_chatbook.UI.Wizards import first_run_model_skip as model_skip
    from tldw_chatbook.UI.Wizards.first_run_key_check import (
        mark_unchecked_listing_keys,
    )

    config = _with_server()
    state = _state(config, reachability="unreachable", checked_at=NOW)
    rows = _rows(config, present_server_row(state, config, now=NOW))
    server_row = rows[2]
    overlaid = wizard_state.apply_probe_failure_to_summary_rows(rows, "auth")
    overlaid = mark_unchecked_listing_keys(overlaid, key_verified_for=lambda _p: False)
    states = {row.label: row.state for row in rows}
    overlaid, _named = model_skip.rows_after_skip(overlaid, "anthropic", states, config)
    assert [row for row in overlaid if row.label == "tldw server"] == [server_row]
    for provider_ok, model_ok in ((True, True), (False, False)):
        assert wizard_state.build_first_run_summary_actions(
            provider_configured=provider_ok, model_configured=model_ok
        )[0] == ("start_chatting" if provider_ok and model_ok else "review_provider")


# -- the Summary step ------------------------------------------------------


class _Store:
    def save(self, state: RuntimeSourceState) -> None:
        self.saved = state


class _Refresh:
    """Commits what the real capability refresh commits (a held answer)."""

    def __init__(self, context: RuntimePolicyContext, reachability: str) -> None:
        self.context = context
        self.reachability = reachability
        self.release = asyncio.Event()
        self.calls = 0

    async def refresh(self) -> dict:
        self.calls += 1
        await self.release.wait()
        state, revision = self.context.snapshot()
        now = datetime.now(timezone.utc)
        self.context.commit_state(
            replace(
                state,
                server_reachability=self.reachability,
                server_reachability_checked_at=now,
                server_auth_state="authenticated",
                server_auth_checked_at=now,
            ),
            expected_revision=revision,
        )
        return {}


class _Host(App):
    """The running app: its runtime policy and capability service, or none."""

    CSS = ".hidden { display: none; }"

    def __init__(self, step: SummaryStep, *, runtime_policy=None, refresh=None) -> None:
        super().__init__()
        self._step = step
        if runtime_policy is not None:
            self.runtime_policy = runtime_policy
        if refresh is not None:
            self.active_server_capability_service = refresh

    def compose(self) -> ComposeResult:
        yield self._step


def _step(load_config, track: str = wizard_state.TRACK_FULL) -> SummaryStep:
    wizard = SimpleNamespace(
        app_instance=MagicMock(app_config={}),
        commit_config=AsyncMock(return_value=True),
        rerun=True,
        wizard_data={wizard_state.STEP_WELCOME: {"track": track}},
    )
    return SummaryStep(
        wizard=wizard,
        config=WizardStepConfig(id="summary", title="Summary", step_number=11),
        load_config=load_config,
        rag_deps_installed=lambda: False,
        speech_installed=lambda: False,
        speech_runtime_installed=lambda: False,
        rag_model=lambda: None,
    )


def _lines(step: SummaryStep) -> list[str]:
    return str(step.query_one("#setup-summary-rows", Static).render()).splitlines()


def _server_line(step: SummaryStep) -> str:
    return next((line for line in _lines(step) if " tldw server — " in line), "")


async def _wait(pilot, predicate, message: str) -> None:
    for _ in range(250):
        if predicate():
            return
        await pilot.pause(0.02)
    raise AssertionError(message)


async def _render(pilot, step: SummaryStep) -> None:
    step.on_show()
    await _wait(
        pilot,
        lambda: step._render_worker is not None and step._render_worker.is_finished,
        "the render never finished",
    )
    await pilot.pause()


@pytest.mark.asyncio
@pytest.mark.parametrize("track", (wizard_state.TRACK_QUICK, wizard_state.TRACK_FULL))
async def test_a_host_without_a_runtime_policy_reads_none_on_both_tracks(track):
    step = _step(lambda: _template(), track)
    async with _Host(step).run_test(size=(120, 40)) as pilot:
        await _render(pilot, step)
        assert _server_line(step) == NONE_LINE


@pytest.mark.asyncio
async def test_the_row_is_read_from_the_owner_at_every_render():
    """AC#4: the row follows the runtime-source owner between two renders of
    the same step; nothing the wizard stored can hold the old value."""
    config = _with_server()
    context = RuntimePolicyContext(
        _state(config, reachability="reachable", checked_at=datetime.now(timezone.utc)),
        _Store(),
    )
    step = _step(lambda: copy.deepcopy(config))
    async with _Host(step, runtime_policy=context).run_test(size=(120, 40)) as pilot:
        await _render(pilot, step)
        assert _server_line(step) == f"✓ tldw server — {HOST} — connected"
        state, revision = context.snapshot()
        context.commit_state(replace(state, active_source="local"), expected_revision=revision)
        await _render(pilot, step)
        assert _server_line(step) == (
            f"✓ tldw server — none in use — {HOST} is set up but off"
        )


@pytest.mark.asyncio
async def test_a_server_in_use_reads_checking_until_settings_check_answers():
    """AC#1/AC#4: with a server in use and no fresh answer the row reads
    "checking…", runs Settings' capability refresh once, then repaints from
    the state it committed ("not reachable now", ranked after ✗)."""
    config = _with_server()
    context = RuntimePolicyContext(_state(config), _Store())
    refresh = _Refresh(context, "unreachable")
    step = _step(lambda: copy.deepcopy(config))
    host = _Host(step, runtime_policy=context, refresh=refresh)
    async with host.run_test(size=(120, 40)) as pilot:
        await _render(pilot, step)
        await _wait(pilot, lambda: refresh.calls == 1, "the check never ran")
        assert _server_line(step) == f"– tldw server — {HOST} — checking…"
        refresh.release.set()
        await _wait(
            pilot,
            lambda: _server_line(step).startswith("!"),
            f"never repainted: {_server_line(step)!r}",
        )
        assert _server_line(step) == f"! tldw server — {HOST} — not reachable now"
        lines = _lines(step)
        marks = [line[:1] for line in lines]
        assert marks.index("!") == marks.count("✗")
        assert refresh.calls == 1


@pytest.mark.asyncio
async def test_chat_through_the_server_says_so_on_the_provider_row():
    """AC#3 (owner default, option A): a chat provider whose endpoint is on
    the configured tldw server reads "via tldw server <host>"; the same
    provider on another address does not."""
    config = _with_server()
    config["chat_defaults"]["provider"] = "custom"
    config["chat_defaults"]["model"] = "llama"
    config["api_settings"]["custom"]["api_url"] = f"{SERVER}/api/v1/chat/completions"
    config["api_settings"]["custom"]["api_key"] = "sk-test-123"
    context = RuntimePolicyContext(
        _state(config, reachability="reachable", checked_at=datetime.now(timezone.utc)),
        _Store(),
    )
    elsewhere = copy.deepcopy(config)
    elsewhere["api_settings"]["custom"]["api_url"] = "http://127.0.0.1:8181/v1"
    configs = [config, elsewhere]
    step = _step(lambda: copy.deepcopy(configs[0]))
    async with _Host(step, runtime_policy=context).run_test(size=(120, 40)) as pilot:
        await _render(pilot, step)
        provider = next(line for line in _lines(step) if " Provider — " in line)
        assert provider == f"✓ Provider — custom via tldw server {HOST}"
        configs.pop(0)
        await _render(pilot, step)
        provider = next(line for line in _lines(step) if " Provider — " in line)
        assert provider == "✓ Provider — custom"
