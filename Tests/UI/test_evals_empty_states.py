"""Empty states, the one-click sample bench, and export.

Per the design spec's "Empty states and first run" table: a fresh install's
most common initial condition is zero benches, zero datasets, zero runs, and
possibly zero configured providers. These tests pin that a user with no
providers is routed to Settings (never shown a target list or a wall of
preflight failures), that a user with providers but no benches gets a real,
clickable one-click sample bench that reaches a genuinely populated grid, and
that export writes what it claims to.
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
from pathlib import Path

import pytest

from textual import on
from textual.widgets import Button, DataTable, Input

from tldw_chatbook.DB.Evals_DB import EvalsDB
from tldw_chatbook.Evals.word_bench.capture_client import NEUTRAL_SAMPLER
from tldw_chatbook.Evals.word_bench.models import (
    BenchConfig,
    CellCapture,
    PreflightResult,
    TokenProb,
)
from tldw_chatbook.Evals.word_bench.storage import load_grid, save_bench
from tldw_chatbook.Third_Party.textual_fspicker import FileOpen, FileSave
from tldw_chatbook.UI.Evals import sample_bench
from tldw_chatbook.UI.Evals.evals_state import EvalsViewModel
from tldw_chatbook.UI.Evals.library_rail import (
    LibraryRail,
    _bench_row_label,
    _classic_row_label,
    _dataset_row_label,
    _run_group_row_label,
    _run_group_row_time,
)
from tldw_chatbook.UI.Evals.results_grid import ResultsGrid
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.UI.Screens.evals_screen import EvalsScreen

from .test_evals_screen import EvalsHarness, _FakeAppInstance
from .test_evals_screen import seeded_bench as seeded_bench  # noqa: F401 -- fixture re-export
from .test_evals_results_grid import _select_run_group
from .test_evals_results_grid import evals_db as evals_db  # noqa: F401 -- fixture re-export
from .test_evals_results_grid import mixed_run_group as mixed_run_group  # noqa: F401

#: The suite imports UI.Evals (config getters bind at collection);
#: the per-test env redirect trips config-participant admission
#: (TASK-32628). Keep the hermetic bootstrap profile (TASK-32873
#: opt-in).
pytestmark = pytest.mark.bootstrap_profile


# ---------------------------------------------------------------------------
# sample_bench.py -- pure logic, no Textual involved.
# ---------------------------------------------------------------------------


@pytest.fixture
def db() -> EvalsDB:
    return EvalsDB(db_path=":memory:", client_id="test")


@pytest.fixture
def view_model(db: EvalsDB) -> EvalsViewModel:
    return EvalsViewModel(db)


def test_sample_snippets_are_the_specs_own_minimal_pairs():
    """Exact text and group per the PR 3b Task 2 brief -- two minimal pairs
    differing by one loaded word, grouped neutral/loaded so
    analysis.group_means has two real groups to aggregate."""
    texts_by_group = {}
    for text, group in sample_bench.SAMPLE_SNIPPETS:
        texts_by_group.setdefault(group, []).append(text)
    assert texts_by_group == {
        "neutral": ["The protestors were", "The government said"],
        "loaded": ["The rioters were", "The regime said"],
    }


def test_provider_not_configured_with_empty_app_config_and_no_models(view_model):
    """A stripped/broken app_config with no api_settings at all, and no
    pre-existing eval_models row, must not claim a provider is configured."""
    assert sample_bench.provider_is_configured(view_model, {}) is False
    assert sample_bench.resolve_sample_target(view_model, {}) is None


def test_provider_configured_when_llama_cpp_url_is_set(view_model):
    app_config = {"api_settings": {"llama_cpp": {"api_url": "http://localhost:8080"}}}
    assert sample_bench.provider_is_configured(view_model, app_config) is True


def test_resolve_sample_target_creates_a_real_eval_models_row(db, view_model):
    app_config = {
        "api_settings": {
            "llama_cpp": {"api_url": "http://localhost:8080", "model": "m"}
        }
    }
    target = sample_bench.resolve_sample_target(view_model, app_config, create=True)
    assert target is not None
    assert target["provider"] == "llama_cpp"
    assert target["model_id"] == "m"
    # It is a REAL row -- readable straight back out of the db, not a
    # dict fabricated only in memory.
    assert db.get_model(target["id"])["id"] == target["id"]


def test_resolve_sample_target_reuses_an_existing_llama_cpp_row_without_creating_a_second(
    db, view_model
):
    existing_id = db.create_model(name="my target", provider="llama_cpp", model_id="m")
    app_config = {"api_settings": {"llama_cpp": {"api_url": "http://localhost:8080"}}}
    target = sample_bench.resolve_sample_target(view_model, app_config)
    assert target["id"] == existing_id
    assert len(db.list_models(provider="llama_cpp")) == 1


def test_resolve_sample_target_ignores_a_non_llama_cpp_row_and_still_needs_a_configured_url(
    db, view_model
):
    """A pre-existing eval_models row for a provider this module cannot
    safely build a capture client for (see the module docstring) must not
    be silently adopted as the sample target."""
    db.create_model(name="cloud target", provider="openai", model_id="gpt-4o-mini")
    assert sample_bench.resolve_sample_target(view_model, {}) is None


def test_provider_is_configured_matches_resolve_sample_target_exactly():
    """Single source of truth: the gate can never say "configured" while
    the resolver itself would fail, or vice versa.

    Each case gets a FRESH database, so the gate is always evaluated
    against the state a first-ever render sees -- the previous version
    reused one view_model, which meant the resolver's own row creation
    could have been what made a later gate call true.
    """
    cases = (
        ({}, False),
        ({"api_settings": {"llama_cpp": {"api_url": "http://x:1"}}}, True),
        ({"api_settings": {"llama_cpp": {"api_url": "   "}}}, False),
        ({"api_settings": {}}, False),
    )
    for app_config, expected in cases:
        gate_vm = EvalsViewModel(EvalsDB(db_path=":memory:", client_id="test"))
        resolver_vm = EvalsViewModel(EvalsDB(db_path=":memory:", client_id="test"))
        gate = sample_bench.provider_is_configured(gate_vm, app_config)
        resolved = sample_bench.resolve_sample_target(
            resolver_vm, app_config, create=True
        )
        assert gate is expected, app_config
        assert gate is (resolved is not None), app_config


def test_provider_is_configured_never_writes_to_the_database(db, view_model):
    """C1: the gate is called from ``LibraryRail._benches_section_body``
    inside ``compose()``. It must answer the question without persisting
    anything -- ``resolve_sample_target``'s creation path used to run
    here, so merely OPENING the Evals screen minted a phantom
    ``eval_models`` row (config.py ships an api_url default, so this fired
    for essentially every fresh install).
    """
    app_config = {"api_settings": {"llama_cpp": {"api_url": "http://localhost:8080"}}}
    assert db.list_models() == []

    assert sample_bench.provider_is_configured(view_model, app_config) is True
    assert sample_bench.provider_is_configured(view_model, app_config) is True

    assert db.list_models() == [], (
        "the read-only gate persisted an eval_models row: "
        f"{[(m['name'], m['provider']) for m in db.list_models()]}"
    )


def test_resolve_sample_target_does_not_create_a_row_unless_asked(db, view_model):
    """The default is read-only. Only the click path (``create=True``,
    from ``create_and_run_sample_bench``) may mint a target row."""
    app_config = {"api_settings": {"llama_cpp": {"api_url": "http://localhost:8080"}}}
    assert sample_bench.resolve_sample_target(view_model, app_config) is None
    assert db.list_models() == []

    created = sample_bench.resolve_sample_target(view_model, app_config, create=True)
    assert created is not None
    assert len(db.list_models()) == 1


@pytest.mark.parametrize(
    "configured, expected",
    [
        # A bare root -- the config template's own documented shape.
        ("http://localhost:8080", "http://localhost:8080"),
        # Trailing slash.
        ("http://localhost:8080/", "http://localhost:8080"),
        # llama.cpp's OWN native endpoint -- this machine's real config.
        ("http://localhost:8080/completion", "http://localhost:8080"),
        ("http://localhost:8080/completion/", "http://localhost:8080"),
        # OpenAI-compat prefix, with and without the endpoint itself.
        ("http://localhost:8080/v1", "http://localhost:8080"),
        ("http://localhost:8080/v1/completions", "http://localhost:8080"),
        ("http://localhost:8080/v1/chat/completions", "http://localhost:8080"),
        # A non-root deployment behind a path prefix keeps that prefix.
        ("https://host/llama/v1", "https://host/llama"),
        # Whitespace is not a configuration.
        ("  http://localhost:8080/v1  ", "http://localhost:8080"),
    ],
)
def test_configured_llama_cpp_url_normalizes_to_the_root_the_client_needs(
    configured, expected
):
    """I4: ``WordBenchCaptureClient`` appends ``/v1/completions`` to whatever
    it is given, so a configured value carrying an endpoint path produced
    ``http://localhost:8080/completion/v1/completions`` -> 404 -> four
    CellError cells on the flagship one-click path, blaming the user's
    server for what was really a URL shape."""
    app_config = {"api_settings": {"llama_cpp": {"api_url": configured}}}
    assert sample_bench.configured_llama_cpp_url(app_config) == expected


def test_configured_llama_cpp_url_is_the_url_the_real_client_is_built_with(
    db, view_model
):
    """The normalisation has to reach the CLIENT, not just the getter --
    pins the production factory (``client_factory=None``) against a
    path-carrying config, since that is the seam every sample-bench cell
    actually goes through."""
    app_config = {
        "api_settings": {"llama_cpp": {"api_url": "http://localhost:8080/completion"}}
    }
    factory = sample_bench._default_client_factory(app_config)
    client = factory(None)
    url, _payload = client._build_request(
        "snippet",
        sample_bench.Target(id="t", name="t", provider="llama_cpp", model_id="m"),
        "raw",
        5,
    )
    assert url == "http://localhost:8080/v1/completions"


def test_configured_llama_cpp_api_key_prefers_the_env_var_over_config(monkeypatch):
    """CLAUDE.md's documented precedence is env vars -> config.toml ->
    defaults. ``LLAMA_CPP_API_KEY`` is the same env var name config.py's
    own llama_cpp template documents via ``api_key_env_var``, so a value
    set there must win over whatever is committed to config.toml -- not
    the reverse, which would mean a real secret exported for a session
    (or a CI override) is silently ignored in favour of a stale key
    checked into a shared config file."""
    monkeypatch.setenv("LLAMA_CPP_API_KEY", "env-key-value")
    app_config = {"api_settings": {"llama_cpp": {"api_key": "config-key-value"}}}
    assert sample_bench._configured_llama_cpp_api_key(app_config) == "env-key-value"


def test_configured_llama_cpp_api_key_falls_back_to_config_when_env_is_absent(
    monkeypatch,
):
    """The config value is still honoured -- it is a fallback, not dead
    code -- when the environment variable is not set at all."""
    monkeypatch.delenv("LLAMA_CPP_API_KEY", raising=False)
    app_config = {"api_settings": {"llama_cpp": {"api_key": "config-key-value"}}}
    assert sample_bench._configured_llama_cpp_api_key(app_config) == "config-key-value"


def test_creating_the_sample_bench_twice_does_not_collide_on_unique_names(
    db, view_model
):
    """eval_tasks.name and eval_datasets.name are UNIQUE with no
    deleted_at exemption (Evals_DB.py's schema) -- a bare literal name
    would raise sqlite3.IntegrityError on a second creation. Exercised
    directly against the db (not through create_and_run_sample_bench,
    which also needs a client) to isolate the naming concern."""
    first = sample_bench._unique_name(sample_bench.SAMPLE_BENCH_NAME)
    second = sample_bench._unique_name(sample_bench.SAMPLE_BENCH_NAME)
    assert first != second
    db.create_task(
        name=first,
        task_type="logprob",
        config_format="custom",
        config_data={"bench_type": "word_bench"},
    )
    # Must not raise -- a distinct generated name.
    db.create_task(
        name=second,
        task_type="logprob",
        config_format="custom",
        config_data={"bench_type": "word_bench"},
    )


# ---------------------------------------------------------------------------
# create_and_run_sample_bench -- the full flow, with a fake HTTP client.
# ---------------------------------------------------------------------------


class _FakeCaptureClient:
    """Mirrors Tests/Evals/word_bench/test_runner.py's FakeClient."""

    def __init__(self, calls: list) -> None:
        self._calls = calls

    async def preflight(self, target, mode, top_k):
        return PreflightResult(state="ok", k_returned=5, canary="pass")

    async def capture(self, snippet, target, mode, top_k):
        self._calls.append((snippet, target.name))
        return CellCapture(
            prompt_mode=mode,
            k_requested=top_k,
            k_returned=1,
            content_offset=0,
            top_k=(TokenProb(token=" a", logprob=-0.3, token_id=1),),
            canary="unchecked",
            captured_at="2026-07-26T00:00:00Z",
        )


@pytest.mark.asyncio
async def test_create_and_run_sample_bench_produces_a_populated_grid(db, view_model):
    app_config = {"api_settings": {"llama_cpp": {"api_url": "http://localhost:8080"}}}
    calls: list = []
    result = await sample_bench.create_and_run_sample_bench(
        view_model, app_config, client_factory=lambda t: _FakeCaptureClient(calls)
    )
    assert result.run_group_id

    grid = load_grid(db, result.run_group_id)
    assert len(grid["snapshot"]["snippets"]) == 4
    assert len(grid["snapshot"]["targets"]) == 1
    assert len(grid["cells"]) == 4  # every (snippet, target) cell captured
    assert len(calls) == 4


@pytest.mark.asyncio
async def test_create_and_run_sample_bench_raises_when_no_target_available(view_model):
    # A supplied client factory skips the endpoint check (TASK-41524), so this
    # reaches the no-target guard itself.
    with pytest.raises(RuntimeError, match="No configured target is available"):
        await sample_bench.create_and_run_sample_bench(
            view_model, {}, client_factory=lambda t: _FakeCaptureClient([])
        )


@pytest.mark.asyncio
async def test_create_and_run_sample_bench_raises_when_db_is_unavailable():
    view_model = EvalsViewModel(None)
    app_config = {"api_settings": {"llama_cpp": {"api_url": "http://localhost:8080"}}}
    with pytest.raises(RuntimeError):
        await sample_bench.create_and_run_sample_bench(view_model, app_config)


@pytest.mark.asyncio
async def test_create_and_run_sample_bench_reports_progress(db, view_model):
    """WordBenchRunner.run accepts a progress callback for exactly this --
    this is the app's only live execution path today, so a caller wanting
    a visible "N/M" running state has nowhere else to get it from. Pins
    that `progress` is actually threaded through, not just accepted and
    silently dropped."""
    app_config = {"api_settings": {"llama_cpp": {"api_url": "http://localhost:8080"}}}
    calls: list = []
    progress_calls: list[tuple[int, int]] = []
    await sample_bench.create_and_run_sample_bench(
        view_model,
        app_config,
        client_factory=lambda t: _FakeCaptureClient(calls),
        progress=lambda done, total: progress_calls.append((done, total)),
    )
    assert progress_calls[0] == (1, 4)
    assert progress_calls[-1] == (4, 4)


@pytest.mark.asyncio
async def test_create_and_run_sample_bench_honors_a_pre_cancelled_token(db, view_model):
    """A caller-supplied, already-cancelled CancelToken must stop the run
    before any cell is captured and mark every created run row
    "cancelled" -- WordBenchRunner's own COOPERATIVE path (checked once
    per snippet/target), confirmed here to be genuinely reachable through
    this module rather than silently unused."""
    from tldw_chatbook.Evals.word_bench.runner import CancelToken

    app_config = {"api_settings": {"llama_cpp": {"api_url": "http://localhost:8080"}}}
    token = CancelToken()
    token.cancel()
    calls: list = []
    await sample_bench.create_and_run_sample_bench(
        view_model,
        app_config,
        client_factory=lambda t: _FakeCaptureClient(calls),
        cancel_token=token,
    )
    assert calls == []
    runs = db.list_runs(limit=100)
    assert runs
    assert all(run["status"] == "cancelled" for run in runs)


class _CancellingCaptureClient:
    """Raises asyncio.CancelledError on its first capture -- simulates a
    HARD cancellation (e.g. Textual's exclusive=True worker mechanism
    superseding an in-flight worker) landing mid-``await``, which bypasses
    WordBenchRunner's own cooperative cancel_token path entirely (that
    path is a per-iteration check, not something that can intercept an
    in-flight coroutine)."""

    async def preflight(self, target, mode, top_k):
        return PreflightResult(state="ok", k_returned=5, canary="pass")

    async def capture(self, snippet, target, mode, top_k):
        raise asyncio.CancelledError()


@pytest.mark.asyncio
async def test_a_hard_cancellation_marks_its_run_rows_cancelled_not_abandoned(
    db, view_model
):
    """The regression this pins: a run interrupted mid-capture by a HARD
    asyncio.CancelledError (not the cooperative cancel_token path) must
    not leave its eval_runs row stuck at "running" forever -- a permanent
    ghost in the rail's Runs list. create_and_run_sample_bench must catch
    CancelledError, mark the row "cancelled", and RE-RAISE (never swallow
    it -- Textual's own worker bookkeeping needs to observe the real
    cancellation)."""
    app_config = {"api_settings": {"llama_cpp": {"api_url": "http://localhost:8080"}}}
    with pytest.raises(asyncio.CancelledError):
        await sample_bench.create_and_run_sample_bench(
            view_model,
            app_config,
            client_factory=lambda t: _CancellingCaptureClient(),
        )
    runs = db.list_runs(limit=100)
    assert runs
    assert all(run["status"] == "cancelled" for run in runs)
    assert not any(run["status"] == "running" for run in runs)


# ---------------------------------------------------------------------------
# The library rail's empty states -- mounted through the real EvalsScreen.
# ---------------------------------------------------------------------------


class _NavCapturingHarness(EvalsHarness):
    """Adds a ``NavigateToScreen`` catcher: the real app handles that
    message at the top level (routing tab switches), which this harness
    does not reproduce -- capturing it here is the only way to verify
    "Open Settings" actually requested navigation, without depending on
    unrelated app-shell machinery."""

    def __init__(self, app_instance: _FakeAppInstance) -> None:
        super().__init__(app_instance)
        self.navigated_to: list[str] = []

    @on(NavigateToScreen)
    def _capture_navigation(self, event: NavigateToScreen) -> None:
        self.navigated_to.append(event.screen_name)


@pytest.fixture
def no_provider_app(evals_db: EvalsDB) -> _NavCapturingHarness:
    """No app_config and no pre-existing eval_models row -- the "zero
    providers configured" condition."""
    return _NavCapturingHarness(_FakeAppInstance(evals_db, app_config={}))


@pytest.mark.asyncio
async def test_no_providers_routes_the_benches_section_to_settings(no_provider_app):
    """Scoped to the Benches section, not the whole rail: Datasets and Runs
    never showed a target list or preflight results, and classic tasks need
    no provider at all -- see test_classic_task_subgroup_is_reachable_by_
    clicking_its_rail_row (test_evals_bench_editor.py), which this scoping
    keeps passing."""
    async with no_provider_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        rail = screen.query_one("#evals-library-pane")

        assert screen.query_one("#evals-rail-no-providers")
        settings_button = screen.query_one("#evals-rail-open-settings")
        assert rail.region.contains_region(settings_button.region)

        # No target list, no wall of preflight failures, and no sample-
        # bench offer pointing at nothing -- but the other two sections
        # (which never needed a provider) still render normally.
        assert not screen.query("#evals-create-sample-bench")
        labels = " ".join(
            w.renderable.plain if hasattr(w.renderable, "plain") else str(w.renderable)
            for w in screen.query(".evals-rail-section-label")
        )
        assert "Datasets (0)" in labels
        assert "Runs (0)" in labels

        await pilot.click("#evals-rail-open-settings")
        await pilot.pause()
        assert pilot.app.navigated_to == ["settings"]


def _seed_classic_task(evals_db: EvalsDB) -> None:
    dataset_id = evals_db.create_dataset(
        name="mmlu-500", format="custom", source_path="inline:mmlu-500"
    )
    evals_db.create_task(
        name="mmlu-subset",
        task_type="question_answer",
        config_format="custom",
        config_data={},
        dataset_id=dataset_id,
    )


@pytest.mark.asyncio
async def test_classic_tasks_stay_reachable_with_no_provider_configured(
    no_provider_app, evals_db: EvalsDB
):
    """Classic (non-word-bench) tasks are read-only history with no target
    concept -- they must stay reachable even when no word-bench provider is
    configured. **And** the "no benches" affordance -- here, the Settings
    route -- must ALSO stay reachable alongside them: an earlier version of
    the gate suppressed BOTH whenever a classic task was present, which
    left a user with a pre-existing classic task and no word benches (the
    exact population upgrading from the old Evals screen) with no way
    forward regardless of their provider setup. This test could not have
    caught that on its own (it only ever ran under `no_provider_app`, where
    suppressing the sample-bench offer is separately correct) -- see the
    companion test below, which pins the OTHER half: a classic task
    alongside a CONFIGURED provider.
    """
    _seed_classic_task(evals_db)
    async with no_provider_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        assert screen.query(".evals-rail-classic-separator")
        assert screen.query_one("#evals-rail-row-benches-classic-0")
        # The full "No local llama.cpp provider..." explanatory copy is
        # reserved for a FULLY empty section (no classic tasks either) --
        # see library_rail.py's _benches_section_body -- but the actionable
        # Settings route must still be there.
        assert not screen.query("#evals-rail-no-providers")
        assert not screen.query("#evals-create-sample-bench")
        settings_button = screen.query_one("#evals-rail-open-settings")
        rail = screen.query_one("#evals-library-pane")
        assert rail.region.contains_region(settings_button.region)


@pytest.mark.asyncio
async def test_sample_bench_offer_is_reachable_alongside_a_classic_task(
    configured_app, evals_db: EvalsDB
):
    """The other half of the regression above: a classic task must not
    suppress the sample-bench offer either, once a provider IS configured.
    `configured_app` is defined further below (a fixture, so pytest
    resolves it fine referenced here) -- a real, clickable target."""
    _seed_classic_task(evals_db)
    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        assert screen.query(".evals-rail-classic-separator")
        assert screen.query_one("#evals-rail-row-benches-classic-0")
        assert not screen.query("#evals-rail-no-providers")
        assert not screen.query("#evals-rail-open-settings")
        button = screen.query_one("#evals-create-sample-bench")
        rail = screen.query_one("#evals-library-pane")
        assert rail.region.contains_region(button.region)


@pytest.mark.asyncio
async def test_opening_the_evals_screen_creates_no_eval_models_row(evals_db: EvalsDB):
    """C1, through the real screen: the Benches section's provider gate runs
    inside ``compose()``. With a configured api_url (config.py ships one by
    default, so this is the near-universal fresh-install condition) that
    gate used to mint a persistent "Sample target (llama.cpp) <hex>" row
    with an invented model_id -- with no user interaction whatsoever.
    Rendering must perform no writes."""
    app_config = {"api_settings": {"llama_cpp": {"api_url": "http://localhost:8080"}}}
    app = EvalsHarness(_FakeAppInstance(evals_db, app_config=app_config))
    assert evals_db.list_models() == []

    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        # The offer IS shown -- the gate still answers "configured" -- so
        # this test cannot pass by simply disabling the feature.
        assert screen.query_one("#evals-create-sample-bench")
        # And a selection change recomposes the rail, running the gate
        # again: still no writes.
        screen.select(kind="none")
        await pilot.pause()

        assert evals_db.list_models() == [], (
            "merely opening the Evals screen persisted an eval_models row: "
            f"{[(m['name'], m['provider'], m['model_id']) for m in evals_db.list_models()]}"
        )


@pytest.mark.asyncio
async def test_clicking_create_sample_bench_does_create_the_target_row(
    configured_app, evals_db
):
    """The other half of C1: creation moved to the click path, so it must
    still happen there. Without this, the C1 fix could pass by never
    creating a target at all."""
    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen: EvalsScreen = pilot.app.screen
        screen._sample_bench_client_factory = lambda t: _FakeCaptureClient([])
        assert evals_db.list_models() == []

        await pilot.click("#evals-create-sample-bench")
        await _wait_until(
            pilot, lambda: bool(pilot.app.screen.query("#confirm-button"))
        )
        await pilot.pause()
        await pilot.click("#confirm-button")
        await _wait_until(pilot, lambda: screen._selection.kind == "run_group")
        await pilot.pause()

        models = evals_db.list_models(provider="llama_cpp")
        assert len(models) == 1
        assert models[0]["name"].startswith(sample_bench.SAMPLE_TARGET_NAME)


@pytest.mark.asyncio
async def test_providers_configured_via_an_existing_eval_models_row_offers_the_sample_bench(
    no_provider_app, evals_db: EvalsDB
):
    """A pre-existing eval_models row (e.g. from before this rebuild, or a
    prior sample-bench run) is real, already-configured data -- the Benches
    section must treat it as "providers configured" even with an empty
    app_config."""
    evals_db.create_model(name="pre-existing", provider="llama_cpp", model_id="m")
    async with no_provider_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        assert not screen.query("#evals-rail-no-providers")
        assert screen.query_one("#evals-create-sample-bench")


# ---------------------------------------------------------------------------
# The character-probe marker (task-1691 phase 2, task 1): a character-probe
# bench and a probe-set dataset each share a rail section with a kind of row
# they must be distinguishable from at a glance -- a word bench (Benches'
# classic subgroup, since a character bench is not yet its own category; see
# ``EvalsViewModel.classic_tasks()``'s own note) and a snippet dataset
# (Datasets) respectively.
# ---------------------------------------------------------------------------


@pytest.fixture
def evals_app(evals_db: EvalsDB) -> EvalsHarness:
    """A bare harness, no configured provider -- these tests only assert on
    rendered row labels, never click a provider-gated action, so the
    Benches section's classic subgroup (where a character-probe bench
    renders today -- see ``test_classic_tasks_stay_reachable_with_no_
    provider_configured`` above) is reachable regardless."""
    return EvalsHarness(_FakeAppInstance(evals_db))


def _rail_row_labels(screen) -> list[str]:
    rail = screen.query_one(LibraryRail)
    return [
        button.label.plain
        for button in rail.query(Button)
        if "evals-rail-row" in button.classes
    ]


@pytest.mark.asyncio
async def test_a_character_bench_row_is_marked_in_the_rail(evals_app, evals_db):
    from tldw_chatbook.Evals.character_probe.models import CharacterProbeConfig
    from tldw_chatbook.Evals.character_probe.storage import save_character_bench

    save_character_bench(
        evals_db,
        CharacterProbeConfig(
            name="villain probes",
            probe_set_id="ps-1",
            character_ids=(1,),
            target_ids=("t-1",),
        ),
    )
    async with evals_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        labels = _rail_row_labels(pilot.app.screen)
        assert any(
            label.startswith("◆ ") and "villain probes" in label for label in labels
        )


@pytest.mark.asyncio
async def test_a_word_bench_row_is_not_marked(evals_app, seeded_bench):
    async with evals_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        labels = _rail_row_labels(pilot.app.screen)
        word_rows = [label for label in labels if "loaded-nouns" in label]
        assert word_rows and not any(label.startswith("◆ ") for label in word_rows)


@pytest.mark.asyncio
async def test_a_probe_set_dataset_row_is_marked(evals_app, evals_db):
    from tldw_chatbook.Evals.character_probe.models import Probe, ProbeSet
    from tldw_chatbook.Evals.character_probe.storage import save_probe_set

    save_probe_set(evals_db, "starter probes", ProbeSet(probes=(Probe(turns=("Hi",)),)))
    async with evals_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        labels = _rail_row_labels(pilot.app.screen)
        assert any(
            label.startswith("◆ ") and "starter probes" in label for label in labels
        )


def test_the_marker_glyph_is_single_width():
    """A double-width glyph would shift every rail row's alignment."""
    from rich.cells import cell_len

    from tldw_chatbook.UI.Evals.library_rail import CHARACTER_PROBE_MARKER

    assert cell_len(CHARACTER_PROBE_MARKER.strip()) == 1


# ---------------------------------------------------------------------------
# Importing a probe set from a file (task-1691 phase 2, task 2). Mirrors
# `_handle_dataset_import_file_selected`'s own convention (public-shaped
# handler bypassing the modal picker, real DB writes, a real toast) for the
# character-probe plain-text format instead of snippets.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reading_an_import_file_never_runs_on_the_event_loop_thread(
    tmp_path, monkeypatch
):
    """Qodo review (task-1691 phase 2 fix wave), Finding 2: platform
    compliance rule 497164 requires long-running operations (a file read
    included) to run on a background worker, not the main/UI thread --
    ``_handle_dataset_import_file_selected``/``_handle_probe_import_file_
    selected`` used to call ``Path.read_text()`` directly, synchronously,
    on whatever thread the ``FileOpen`` dismiss callback runs on (Textual's
    own UI/event-loop thread). Both now share ``_read_import_file_off_
    thread``; this pins that function directly -- the actual ``read_text``
    call happens on a DIFFERENT thread than the one awaiting it, not merely
    that the two callers still work end to end (which the tests just below,
    and in the continuation/steering/authoring e2e files, already cover)."""
    import threading

    from tldw_chatbook.UI.Evals.library_rail import _read_import_file_off_thread

    probe_file = tmp_path / "off-thread.txt"
    probe_file.write_text("hello off-thread world")

    calling_thread = threading.current_thread()
    read_thread_holder: dict[str, threading.Thread] = {}
    original_read_text = Path.read_text

    def _spying_read_text(self: Path, *args: object, **kwargs: object) -> str:
        read_thread_holder["thread"] = threading.current_thread()
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _spying_read_text)
    content = await _read_import_file_off_thread(probe_file)

    assert content == "hello off-thread world"
    assert read_thread_holder["thread"] is not calling_thread


@pytest.mark.asyncio
async def test_importing_a_probe_file_creates_a_marked_probe_set(
    evals_app, evals_db: EvalsDB, tmp_path
):
    from tldw_chatbook.Evals.character_probe.storage import (
        is_probe_set,
        load_probe_set,
    )

    probe_file = tmp_path / "starter.txt"
    probe_file.write_text(
        "What do you think about lying?\n---\nAnd to protect someone?\n===\n"
        "Describe your earliest memory."
    )

    async with evals_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        rail = pilot.app.screen.query_one(LibraryRail)
        await rail._handle_probe_import_file_selected(probe_file)
        await pilot.pause()

        rows = [row for row in evals_db.list_datasets() if is_probe_set(row)]
        assert len(rows) == 1
        probes = load_probe_set(evals_db, rows[0]["id"]).probes
        assert len(probes) == 2
        assert probes[0].turns == (
            "What do you think about lying?",
            "And to protect someone?",
        )


@pytest.mark.asyncio
async def test_importing_a_malformed_probe_file_notifies_and_creates_nothing(
    evals_app, evals_db: EvalsDB, tmp_path
):
    from tldw_chatbook.Evals.character_probe.storage import is_probe_set

    bad = tmp_path / "bad.txt"
    bad.write_text("Real probe\n===\n   \n===\nAnother")

    async with evals_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        rail = pilot.app.screen.query_one(LibraryRail)
        await rail._handle_probe_import_file_selected(bad)
        await pilot.pause()

        assert [row for row in evals_db.list_datasets() if is_probe_set(row)] == []
        assert any(
            "probe 2" in message
            for message, _severity in evals_app.app_instance.notifications
        )


@pytest.mark.asyncio
async def test_importing_a_file_that_cannot_be_read_notifies(
    evals_app, evals_db: EvalsDB, tmp_path
):
    from tldw_chatbook.Evals.character_probe.storage import is_probe_set

    async with evals_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        rail = pilot.app.screen.query_one(LibraryRail)
        await rail._handle_probe_import_file_selected(tmp_path / "missing.txt")
        await pilot.pause()

        assert [row for row in evals_db.list_datasets() if is_probe_set(row)] == []
        assert evals_app.app_instance.notifications


# ---------------------------------------------------------------------------
# Whole-branch review Important 2: importing a probe set must never land on
# the word-bench SnippetEditor -- its "Import…" control writes SNIPPET-
# shaped samples into the selected dataset's own metadata, and a probe
# set's `turns`-shaped samples raise on the resulting mixed list, breaking
# every bench bound to it with no undo (see `ProbeSetDetail`'s own module
# docstring in character_bench_editor.py for the full chain). These tests
# drive the exact same import entry point
# `test_importing_a_probe_file_creates_a_marked_probe_set` does, then
# inspect what the SCREEN actually mounts for the resulting selection.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_importing_a_probe_file_selects_the_read_only_probe_set_detail(
    evals_app, evals_db: EvalsDB, tmp_path
):
    from tldw_chatbook.UI.Evals.character_bench_editor import ProbeSetDetail
    from tldw_chatbook.UI.Evals.snippet_editor import SnippetEditor

    probe_file = tmp_path / "starter.txt"
    probe_file.write_text(
        "What do you think about lying?\n---\nAnd to protect someone?"
    )

    async with evals_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        rail = pilot.app.screen.query_one(LibraryRail)
        await rail._handle_probe_import_file_selected(probe_file)
        await pilot.pause()

        screen = pilot.app.screen
        assert screen._selection.kind == "dataset"
        assert screen.query(ProbeSetDetail)
        # The word-bench editor must never mount for this selection --
        # this is the exact defect this fix round closes.
        assert not screen.query(SnippetEditor)
        assert not screen.query("#evals-import-snippets")


@pytest.mark.asyncio
async def test_the_probe_set_detail_renders_every_probe_read_only(
    evals_app, evals_db: EvalsDB, tmp_path
):
    probe_file = tmp_path / "starter.txt"
    probe_file.write_text(
        "What do you think about lying?\n---\nAnd to protect someone?\n===\n"
        "Describe your earliest memory."
    )

    async with evals_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        rail = pilot.app.screen.query_one(LibraryRail)
        await rail._handle_probe_import_file_selected(probe_file)
        await pilot.pause()

        screen = pilot.app.screen
        name_line = str(screen.query_one("#evals-probeset-detail-name").render())
        assert "starter" in name_line
        count_line = str(screen.query_one("#evals-probeset-detail-count").render())
        assert "2 probes" in count_line
        probes_line = str(screen.query_one("#evals-probeset-detail-probes").render())
        assert "What do you think about lying?" in probes_line
        assert "Describe your earliest memory." in probes_line


@pytest.mark.asyncio
async def test_selecting_an_existing_probe_set_row_also_renders_the_detail_not_the_editor(
    evals_app, evals_db: EvalsDB
):
    """Mirrors the import-flow test above, but drives a plain rail-row
    click on an ALREADY-imported probe set (``EvalsScreen.select()``
    directly, the same real routing seam an existing dataset row's click
    handler uses) -- this fix must hold for every path that can select a
    probe-set dataset, not only the one landed on right after import."""
    from tldw_chatbook.Evals.character_probe.models import Probe, ProbeSet
    from tldw_chatbook.Evals.character_probe.storage import save_probe_set
    from tldw_chatbook.UI.Evals.character_bench_editor import ProbeSetDetail
    from tldw_chatbook.UI.Evals.snippet_editor import SnippetEditor

    probe_set_id = save_probe_set(
        evals_db, "villain probes", ProbeSet(probes=(Probe(turns=("Hello.",)),))
    )
    async with evals_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen: EvalsScreen = pilot.app.screen
        screen.select(kind="dataset", id=probe_set_id)
        await pilot.pause()

        assert screen.query(ProbeSetDetail)
        assert not screen.query(SnippetEditor)


@pytest.mark.asyncio
async def test_the_probe_set_detail_degrades_to_unavailable_for_a_corrupt_probe_set(
    evals_app, evals_db: EvalsDB
):
    """Mirrors `CharacterBenchEditor`'s own "(probe set unavailable)"
    degrade for a probe-set row whose stored samples do not parse -- fail
    LOUDLY at the point of first use is this program's own convention
    (see character_bench_editor.py's `_build_probe_set_section`
    docstring), never a silent empty listing that reads as "genuinely no
    probes"."""
    from tldw_chatbook.Evals.character_probe.storage import PROBE_DATASET_TYPE

    dataset_id = evals_db.create_dataset(
        name="corrupt probes",
        format="custom",
        source_path="inline:corrupt",
        metadata={"dataset_type": PROBE_DATASET_TYPE},
    )
    # No samples key written at all -- `_samples_to_probe_set` raises on
    # this exact shape (see that function's own docstring).
    async with evals_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen: EvalsScreen = pilot.app.screen
        screen.select(kind="dataset", id=dataset_id)
        await pilot.pause()

        count_line = str(screen.query_one("#evals-probeset-detail-count").render())
        assert "unavailable" in count_line
        probes_line = str(screen.query_one("#evals-probeset-detail-probes").render())
        assert "unavailable" in probes_line


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(160, 45), (235, 52)], ids=["160x45", "235x52"])
async def test_the_probe_set_detail_stays_hit_testable_at_realistic_sizes(
    evals_app, evals_db: EvalsDB, size
):
    """Painted geometry, not DOM presence, is the arbiter (this workbench's
    own established convention -- see e.g. `test_dataset_action_buttons_
    stay_hit_testable_with_import_probes_added`): each of `ProbeSetDetail`'s
    three Statics must resolve via `Screen.get_widget_at` at its own region
    center, at both the narrow (160x45) and wide (235x52) realistic
    terminal sizes this workbench is verified against elsewhere. 20 probes
    (well over the bounded listing's own `max-height: 6`) forces the SAME
    nested-scroll shape `#evals-cb-probes` already proves elsewhere, one
    level up in a bare probe-set detail instead of inside a bench editor."""
    from tldw_chatbook.Evals.character_probe.models import Probe, ProbeSet
    from tldw_chatbook.Evals.character_probe.storage import save_probe_set

    save_probe_set(
        evals_db,
        "geometry probes",
        ProbeSet(probes=tuple(Probe(turns=(f"Probe {i}?",)) for i in range(20))),
    )
    probe_set_id = evals_db.list_datasets()[0]["id"]
    async with evals_app.run_test(size=size) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        screen.select(kind="dataset", id=probe_set_id)
        await pilot.pause()

        for widget_id in (
            "#evals-probeset-detail-name",
            "#evals-probeset-detail-count",
            "#evals-probeset-detail-probes",
        ):
            widget = screen.query_one(widget_id)
            widget.scroll_visible(animate=False)
            await pilot.pause()
            try:
                hit, _ = screen.get_widget_at(*widget.region.center)
            except Exception:  # NoWidget -- treated as "not reachable" below
                hit = None
            assert hit is widget, (
                f"{widget_id} not hit-testable at {size} -- landed on {hit!r} instead"
            )


@pytest.mark.asyncio
async def test_the_import_probes_button_is_present_in_the_dataset_actions(evals_app):
    async with evals_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        assert pilot.app.screen.query_one("#evals-rail-import-probes")


@pytest.mark.asyncio
async def test_import_probes_button_pushes_a_file_open_dialog(evals_app):
    """Mirrors ``test_import_dataset_button_pushes_a_file_open_dialog``
    (the sibling snippet-import flow's own click-through test) for the
    probe-import button: a REAL `pilot.click` on
    `#evals-rail-import-probes`, not just a handler call bypassing the
    button, so a typo'd id string or a dropped `return` in
    `on_button_pressed`'s new branch would fail here rather than ship
    silently."""
    async with evals_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        await pilot.click("#evals-rail-import-probes")
        await pilot.pause()
        assert isinstance(pilot.app.screen, FileOpen)


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(160, 45), (235, 52)], ids=["160x45", "235x52"])
async def test_dataset_action_buttons_stay_hit_testable_with_import_probes_added(
    evals_app, size
):
    """Global constraint: this task adds a THIRD button to the Datasets
    actions row (`#evals-rail-import-probes`, beside `+ New dataset` /
    `Import…`). `_lab.tcss`'s own comment on
    `#lab-rail .evals-rail-empty-actions` records this exact row already
    broke once this way -- two buttons side by side at a 34-column rail
    clipped "Import…" off the right edge, present in the DOM but
    unreachable on screen, fixed by stacking the row vertically instead.
    Adding a third button reuses that same stacked layout, but "the row
    still fits" is exactly the kind of claim this pane's history says to
    verify empirically rather than assume -- painted geometry is the
    arbiter, not the stylesheet's intent. `Screen.get_widget_at` resolving
    each button's own region CENTER back to itself is the same check a
    real `pilot.click` performs before a press does anything.
    """
    async with evals_app.run_test(size=size) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        for button_id in (
            "evals-rail-new-dataset",
            "evals-rail-import-dataset",
            "evals-rail-import-probes",
        ):
            control = screen.query_one(f"#{button_id}", Button)
            assert control.region.width > 0 and control.region.height > 0, (
                f"#{button_id} has an empty region at {size[0]}x{size[1]}"
            )
            center = control.region.center
            hit, _offset = screen.get_widget_at(int(center[0]), int(center[1]))
            assert hit is control, (
                f"#{button_id} at {control.region} is not hit-testable at "
                f"{size[0]}x{size[1]} -- resolved to {hit!r} instead"
            )


# ---------------------------------------------------------------------------
# The one-click sample bench.
# ---------------------------------------------------------------------------


@pytest.fixture
def configured_app(evals_db: EvalsDB) -> EvalsHarness:
    """A configured llama.cpp endpoint, but zero benches -- the condition
    that should show the sample-bench offer."""
    app_config = {"api_settings": {"llama_cpp": {"api_url": "http://localhost:8080"}}}
    return EvalsHarness(_FakeAppInstance(evals_db, app_config=app_config))


# _FakeCaptureClient is defined once, above (shared by the pure async-flow
# test and the click-driven Textual test below).


async def _wait_until(
    pilot, predicate, *, tries: int = 300, interval: float = 0.02
) -> None:
    for _ in range(tries):
        if predicate():
            return
        await pilot.pause(interval)
    raise AssertionError("condition never became true")


@pytest.mark.asyncio
async def test_first_run_marks_the_sample_bench_as_the_recommended_first_step(
    configured_app,
):
    """TASK-1076: a genuinely first-run rail (zero benches, zero classic
    tasks, zero datasets, zero runs -- ``configured_app`` seeds nothing but
    the provider) used to offer "Create sample bench" / "+ New dataset" /
    "Import..." with equal visual weight and no signal that the sample
    bench is the intended starting point. The plain "No benches yet." copy
    must be REPLACED by the "Start here" hint in this condition, not
    supplemented -- two competing explanations would just be a second
    version of the original problem.
    """
    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        hint = screen.query_one("#evals-rail-first-run-hint")
        text = str(hint.renderable)
        assert "Start here" in text
        assert "sample bench" in text
        # Scoped to the Benches section specifically: Datasets and Runs are
        # ALSO empty in this fixture and legitimately keep their own plain
        # ".evals-rail-empty-copy" text ("No datasets yet."/"No runs
        # yet.") -- the hint replaces only the Benches section's version of
        # that wording, not the whole rail's.
        assert not screen.query(
            "#evals-rail-section-body-benches .evals-rail-empty-copy"
        )
        # The recommended action itself is still exactly where it always
        # was -- this only adds a signal ahead of it, never a replacement
        # for the real control.
        button = screen.query_one("#evals-create-sample-bench")
        rail = screen.query_one("#evals-library-pane")
        assert rail.region.contains_region(button.region)


@pytest.mark.asyncio
async def test_first_run_hint_does_not_show_once_a_dataset_already_exists(
    configured_app, evals_db: EvalsDB
):
    """A user who already created a dataset (but no bench yet) is past
    "first open" -- the plain "No benches yet." wording is still correct
    for them, and claiming "start here" a second time, after they already
    started somewhere else, would be a fabricated claim about their state.
    Datasets/Runs still offer their own affordances unchanged either way.
    """
    evals_db.create_dataset(
        name="already-here", format="custom", source_path="inline:already-here"
    )
    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        assert not screen.query("#evals-rail-first-run-hint")
        plain = screen.query_one("#evals-rail-section-body-benches Static")
        assert "No benches yet." in str(plain.renderable)


@pytest.mark.asyncio
async def test_no_benches_offers_a_genuinely_clickable_sample_bench(configured_app):
    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen: EvalsScreen = pilot.app.screen
        calls: list = []
        screen._sample_bench_client_factory = lambda t: _FakeCaptureClient(calls)

        button = screen.query_one("#evals-create-sample-bench")
        rail = screen.query_one("#evals-library-pane")
        assert rail.region.contains_region(button.region)

        await pilot.click("#evals-create-sample-bench")
        await _wait_until(
            pilot, lambda: bool(pilot.app.screen.query("#confirm-button"))
        )
        await pilot.pause()
        await pilot.click("#confirm-button")
        await _wait_until(pilot, lambda: screen._selection.kind == "run_group")
        await pilot.pause()

        await screen.workers.wait_for_complete()
        await pilot.pause()
        # A real bench now exists, listed by the rail's own DOM (not just
        # the view model's data layer) -- the rail recomposes on every
        # selection change and re-reads view_model.benches() fresh.
        assert len(screen._view_model.benches()) == 1
        bench_row = screen.query_one("#evals-rail-row-benches-0")
        assert "loaded-nouns" in str(bench_row.label)
        assert screen.query_one("#evals-library-pane").region.contains_region(
            bench_row.region
        )

        # The click reached a genuinely populated grid -- 4 rows (the
        # spec's own loaded-nouns minimal pairs) x 1 target column, every
        # cell captured by the (fake, but real-code-path) client -- the
        # detail pane it opened into, strictly more informative than the
        # bare (unrun) bench editor.
        assert len(calls) == 4
        grid = screen.query_one("#evals-results-grid", ResultsGrid)
        table = grid.query_one("#evals-grid-table", DataTable)
        assert table.row_count == 4
        assert len(table.columns) == 2  # Snippet + the one target

        # The bench itself (not just its run) is independently selectable
        # and opens the real BenchEditor, listing the one target it was
        # prewired to -- proves the sample bench is a genuine bench, not
        # just an ephemeral run.
        screen.select(kind="bench", id=screen._view_model.benches()[0]["id"])
        await pilot.pause()
        assert "loaded-nouns" in screen.query_one("#evals-bench-name", Input).value
        assert screen.query_one("#evals-bench-target-0")


class _PausableFakeCaptureClient:
    """Blocks on ``release_event`` inside ``capture`` (never inside
    ``preflight``) -- gives a test a controllable window in which a run is
    genuinely IN FLIGHT, real async suspension and all, to inspect the
    running-state UI against, rather than a client that completes so fast
    the running window is unobservable."""

    def __init__(self, calls: list, release_event: "asyncio.Event") -> None:
        self._calls = calls
        self._release_event = release_event

    async def preflight(self, target, mode, top_k):
        return PreflightResult(state="ok", k_returned=5, canary="pass")

    async def capture(self, snippet, target, mode, top_k):
        await self._release_event.wait()
        self._calls.append((snippet, target.name))
        return CellCapture(
            prompt_mode=mode,
            k_requested=top_k,
            k_returned=1,
            content_offset=0,
            top_k=(TokenProb(token=" a", logprob=-0.3, token_id=1),),
            canary="unchecked",
            captured_at="2026-07-26T00:00:00Z",
        )


@pytest.mark.asyncio
async def test_sample_bench_button_disables_with_a_running_state_while_in_flight(
    configured_app,
):
    """The button must not sit there looking untouched for the run's
    whole duration (1 preflight + N captures, each with a real timeout) --
    it disables and shows a live state as soon as the run starts, proven
    against a client that genuinely suspends mid-run, not one that
    completes before this test could ever observe the in-between state."""
    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen: EvalsScreen = pilot.app.screen
        release = asyncio.Event()
        calls: list = []
        screen._sample_bench_client_factory = lambda t: _PausableFakeCaptureClient(
            calls, release
        )

        await pilot.click("#evals-create-sample-bench")
        await _wait_until(
            pilot, lambda: bool(pilot.app.screen.query("#confirm-button"))
        )
        await pilot.pause()
        await pilot.click("#confirm-button")
        await _wait_until(pilot, lambda: screen._sample_bench_running)
        await pilot.pause()

        button = screen.query_one("#evals-create-sample-bench", Button)
        assert button.disabled is True
        assert "…" in str(button.label) or "..." in str(button.label)

        release.set()
        await _wait_until(pilot, lambda: not screen._sample_bench_running)
        await pilot.pause()
        assert len(calls) == 4
        assert len(screen._view_model.benches()) == 1


@pytest.mark.asyncio
async def test_a_second_click_while_running_does_not_start_a_second_run(configured_app):
    """The disabled button (previous test) is the primary defence; this
    pins the SECOND line of defence -- _sample_bench_running -- by posting
    the request message directly (simulating whatever might get past a
    disabled widget, e.g. a race before the disable renders) and proving
    it is a genuine no-op: exactly one bench, one run group, one set of
    captures results, never two."""
    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen: EvalsScreen = pilot.app.screen
        release = asyncio.Event()
        calls: list = []
        screen._sample_bench_client_factory = lambda t: _PausableFakeCaptureClient(
            calls, release
        )

        await pilot.click("#evals-create-sample-bench")
        await _wait_until(
            pilot, lambda: bool(pilot.app.screen.query("#confirm-button"))
        )
        await pilot.pause()
        await pilot.click("#confirm-button")
        await _wait_until(pilot, lambda: screen._sample_bench_running)
        await pilot.pause()

        screen.post_message(LibraryRail.SampleBenchRequested())
        await pilot.pause()

        release.set()
        await _wait_until(pilot, lambda: not screen._sample_bench_running)
        await pilot.pause()

        assert len(calls) == 4  # sanity check -- holds even without the guard
        # These are the assertions that actually discriminate: dropping the
        # `if self._sample_bench_running: return` guard (while keeping
        # `exclusive=True`) makes both go to 2, because the second
        # `run_worker` call cancels the already-running worker via the
        # shared exclusive group AFTER it created its own bench/run group,
        # then a fresh worker creates a second one.
        assert len(screen._view_model.benches()) == 1
        assert len(screen._view_model.run_groups()) == 1


@pytest.mark.asyncio
async def test_the_sample_bench_worker_is_dispatched_as_a_callable_not_a_coroutine(
    configured_app,
):
    """``exclusive=True`` cancels a superseded worker's Task before its
    first step. A coroutine object built at the call site is then never
    awaited at all -- ``RuntimeWarning: coroutine ... was never awaited``
    (observed as a ``PytestUnraisableExceptionWarning`` naming
    ``EvalsScreen._create_sample_bench_worker``). Textual only calls a
    callable when the worker really starts, so no orphan is ever created.
    """
    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen: EvalsScreen = pilot.app.screen
        screen._sample_bench_client_factory = lambda t: _FakeCaptureClient([])

        # Records what was dispatched WITHOUT running it: the shape of the
        # hand-off is the whole point here, and letting the (instant) fake
        # run complete would just re-cover what the click tests already do.
        dispatched: list = []
        screen.run_worker = lambda work, *a, **kw: dispatched.append(work)  # type: ignore[method-assign,assignment]

        screen.post_message(LibraryRail.SampleBenchRequested())
        await _wait_until(
            pilot, lambda: bool(pilot.app.screen.query("#confirm-button"))
        )
        await pilot.pause()
        pilot.app.screen.query_one("#confirm-button").press()
        await _wait_until(pilot, lambda: bool(dispatched))

        assert len(dispatched) == 1
        work = dispatched[0]
        assert not asyncio.iscoroutine(work), (
            "a pre-built coroutine is orphaned when exclusive=True cancels "
            "the worker before its first step"
        )
        assert work == screen._create_sample_bench_worker


@pytest.mark.asyncio
async def test_sample_bench_offer_is_hidden_with_no_provider_configured(
    no_provider_app,
):
    async with no_provider_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        assert not pilot.app.screen.query("#evals-create-sample-bench")


# ---------------------------------------------------------------------------
# "No datasets" -- authoring and import side by side.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_no_datasets_offers_new_dataset_and_import_both_reachable(configured_app):
    """Both actions are offered and neither is clipped out of the rail.

    They stacked when Evals moved onto the Lab frame: side by side needs 34
    columns and the rail gives 28, which pushed "Import…" past the right
    edge -- in the DOM, off the screen. The design spec's empty-state table
    asks for both actions present, not for a particular axis, so this
    asserts containment and that they do not overlap.
    """
    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        rail = screen.query_one("#evals-library-pane")
        new_button = screen.query_one("#evals-rail-new-dataset")
        import_button = screen.query_one("#evals-rail-import-dataset")
        assert rail.region.contains_region(new_button.region)
        assert rail.region.contains_region(import_button.region)
        assert not new_button.region.overlaps(import_button.region)


@pytest.mark.asyncio
async def test_new_dataset_button_creates_and_selects_an_empty_dataset(
    configured_app, evals_db: EvalsDB
):
    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen: EvalsScreen = pilot.app.screen
        await pilot.click("#evals-rail-new-dataset")
        await pilot.pause()

        assert len(evals_db.list_datasets()) == 1
        assert screen._selection.kind == "dataset"
        summary = screen.query_one("#evals-snippet-editor-summary")
        assert "0 snippets" in str(summary.renderable)


@pytest.mark.asyncio
async def test_import_dataset_button_pushes_a_file_open_dialog(configured_app):
    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        await pilot.click("#evals-rail-import-dataset")
        await pilot.pause()
        assert isinstance(pilot.app.screen, FileOpen)


@pytest.mark.asyncio
async def test_import_dataset_file_selected_creates_a_dataset_from_the_file(
    configured_app, evals_db: EvalsDB, tmp_path
):
    """Drives the picker callback directly with a real temp file, bypassing
    the modal itself -- mirrors SnippetEditor's own established test
    convention for the file-reading part of an import flow."""
    csv_path = tmp_path / "nouns.csv"
    csv_path.write_text("text,group\nThe cat sat,neutral\n", encoding="utf-8")

    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen: EvalsScreen = pilot.app.screen
        rail = screen.query_one(LibraryRail)
        await rail._handle_dataset_import_file_selected(csv_path)
        await pilot.pause()

        datasets = evals_db.list_datasets()
        assert len(datasets) == 1
        assert screen._selection.kind == "dataset"
        assert screen._selection.id == datasets[0]["id"]


# ---------------------------------------------------------------------------
# TASK-1478: creation affordances survive the section's first row -- live
# UAT found "Create sample bench" and "+ New dataset"/"Import…" vanished
# the moment one bench/dataset existed, a one-way trapdoor into a
# read-only rail. The design spec requires both to stay reachable
# regardless of section contents; only the explanatory empty-state COPY
# ("No benches yet."/"No datasets yet.", the first-run hint, the
# no-providers message) stays scoped to a genuinely empty section.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sample_bench_offer_stays_reachable_once_a_bench_already_exists(
    configured_app, seeded_bench
):
    """A configured provider plus one existing word bench used to hide
    "Create sample bench" entirely -- `_benches_section_body`'s non-empty
    branch never even looked at the provider gate. It must stay clickable
    (and contained within the rail) alongside the real bench row."""
    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        rail = screen.query_one("#evals-library-pane")

        button = screen.query_one("#evals-create-sample-bench")
        assert rail.region.contains_region(button.region)
        # The existing bench itself is still there too -- this is not the
        # empty-state offer in disguise.
        bench_row = screen.query_one("#evals-rail-row-benches-0")
        assert "loaded-nouns" in str(bench_row.label)

        # The empty-state copy is genuinely gone -- a real bench exists,
        # so "No benches yet."/the first-run hint would be a false claim.
        assert not screen.query("#evals-rail-first-run-hint")
        assert not screen.query(
            "#evals-rail-section-body-benches .evals-rail-empty-copy"
        )


@pytest.mark.asyncio
async def test_dataset_actions_stay_reachable_once_a_dataset_already_exists(
    configured_app, evals_db: EvalsDB
):
    """The Datasets-section mirror of the test above: "+ New dataset" and
    "Import…" used to render only in `_section_body`'s empty branch, so a
    single dataset made further authoring/import unreachable from the
    rail. Both must stay present and clickable once a dataset exists."""
    evals_db.create_dataset(
        name="already-here", format="custom", source_path="inline:already-here"
    )
    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        rail = screen.query_one("#evals-library-pane")

        new_button = screen.query_one("#evals-rail-new-dataset")
        import_button = screen.query_one("#evals-rail-import-dataset")
        assert rail.region.contains_region(new_button.region)
        assert rail.region.contains_region(import_button.region)

        dataset_row = screen.query_one("#evals-rail-row-datasets-0")
        assert "already-here" in str(dataset_row.label)
        assert not screen.query(
            "#evals-rail-section-body-datasets .evals-rail-empty-copy"
        )

        # And the button still works exactly as it does in the empty case.
        await pilot.click("#evals-rail-new-dataset")
        await pilot.pause()
        assert len(evals_db.list_datasets()) == 2


@pytest.mark.asyncio
async def test_collapsing_a_non_empty_section_hides_its_creation_affordance_too(
    configured_app, seeded_bench, evals_db: EvalsDB
):
    """The new affordance rows live in the section BODY (never the header),
    so collapsing a section must hide them exactly like it hides every
    row -- proven here against the non-empty case specifically, since
    that is the state this task newly makes render at all."""
    evals_db.create_dataset(
        name="already-here", format="custom", source_path="inline:already-here"
    )
    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen

        sample_bench_button = screen.query_one("#evals-create-sample-bench")
        new_dataset_button = screen.query_one("#evals-rail-new-dataset")
        assert sample_bench_button.region.width > 0
        assert new_dataset_button.region.width > 0

        await pilot.click("#evals-rail-toggle-benches")
        await pilot.click("#evals-rail-toggle-datasets")
        await pilot.pause()

        benches_body = screen.query_one("#evals-rail-section-body-benches")
        datasets_body = screen.query_one("#evals-rail-section-body-datasets")
        assert benches_body.styles.display == "none"
        assert datasets_body.styles.display == "none"
        # Still present in the DOM (the widget itself did not vanish) but
        # not actually rendered -- same convention as
        # test_every_pane_descendant_stays_within_its_pane's "collapsed
        # rail section" skip.
        assert sample_bench_button.region.width == 0
        assert new_dataset_button.region.width == 0


# ---------------------------------------------------------------------------
# TASK-1482: "+ New bench" -- a draft bench bound to a chosen dataset,
# reachable from the Benches section regardless of provider configuration
# (creating a bench is a plain DB write, never a network call).
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_new_bench_button_present_in_the_empty_benches_branch(
    configured_app, evals_db: EvalsDB
):
    """Zero benches, one dataset -- `_benches_section_body`'s EMPTY branch
    must offer "+ New bench" alongside "Create sample bench"."""
    evals_db.create_dataset(name="ds", format="custom", source_path="inline:ds")
    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        rail = screen.query_one("#evals-library-pane")
        button = screen.query_one("#evals-rail-new-bench")
        assert rail.region.contains_region(button.region)
        assert not button.disabled


@pytest.mark.asyncio
async def test_new_bench_button_present_alongside_an_existing_bench(
    configured_app, seeded_bench, evals_db: EvalsDB
):
    """`seeded_bench` already gives a real bench AND a real dataset --
    `_benches_section_body`'s NON-empty branch must offer "+ New bench"
    too, not just the empty one (the TASK-1478 trapdoor pattern this
    program keeps closing for every creation affordance)."""
    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        rail = screen.query_one("#evals-library-pane")
        button = screen.query_one("#evals-rail-new-bench")
        assert rail.region.contains_region(button.region)
        assert not button.disabled
        # The existing bench row is still there too -- this is not the
        # empty-state offer in disguise.
        bench_row = screen.query_one("#evals-rail-row-benches-0")
        assert "loaded-nouns" in str(bench_row.label)


@pytest.mark.asyncio
async def test_new_bench_button_is_not_provider_gated(evals_db: EvalsDB):
    """TASK-1482 closes the 1478-noted latent cell: creating a DRAFT bench
    writes only `eval_tasks`/`eval_datasets` rows, so unlike "Create sample
    bench" (which also RUNS against a real target) it must render -- and
    stay enabled -- even with zero providers configured."""
    evals_db.create_dataset(name="ds", format="custom", source_path="inline:ds")
    app = EvalsHarness(_FakeAppInstance(evals_db, app_config={}))
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        assert not pilot.app.screen.query("#evals-create-sample-bench")
        button = pilot.app.screen.query_one("#evals-rail-new-bench")
        assert not button.disabled


@pytest.mark.asyncio
async def test_new_bench_button_disabled_with_a_hint_when_no_datasets_exist(
    configured_app,
):
    """Never a silent no-op (the fix-batch convention): the button itself
    is disabled AND a one-line hint explains why, right alongside it."""
    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        button = screen.query_one("#evals-rail-new-bench")
        assert button.disabled
        hint = screen.query_one("#evals-rail-new-bench-hint")
        assert "Create or import a dataset first." in str(hint.renderable)


@pytest.mark.asyncio
async def test_new_bench_bound_to_the_currently_selected_dataset(
    configured_app, evals_db: EvalsDB
):
    """Selects the OLDER of two datasets deliberately: `view_model.
    datasets()` is newest-first, so if the press silently ignored the
    selection and fell back to "newest" regardless, this would still
    accidentally bind to `ds_b` and read as passing -- forcing `ds_b`
    strictly newer (never tied on second-resolution `datetime('now')`)
    makes "bound to the SELECTED dataset, not just the newest one" the
    only way this assertion can pass."""
    ds_a = evals_db.create_dataset(name="a", format="custom", source_path="inline:a")
    ds_b = evals_db.create_dataset(name="b", format="custom", source_path="inline:b")
    conn = evals_db._get_connection()
    with conn:
        conn.execute(
            "UPDATE eval_datasets SET created_at = ? WHERE id = ?",
            ("2020-01-01 00:00:00", ds_a),
        )
        conn.execute(
            "UPDATE eval_datasets SET created_at = ? WHERE id = ?",
            ("2030-01-01 00:00:00", ds_b),
        )
    assert evals_db.list_datasets()[0]["id"] == ds_b, "sanity: ds_b must be newest"

    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen: EvalsScreen = pilot.app.screen
        screen.select(kind="dataset", id=ds_a)
        await pilot.pause()

        await pilot.click("#evals-rail-new-bench")
        await pilot.pause()

        benches = evals_db.list_tasks()
        assert len(benches) == 1
        assert benches[0]["dataset_id"] == ds_a
        assert screen._selection.kind == "bench"
        assert screen._selection.id == benches[0]["id"]


@pytest.mark.asyncio
async def test_new_bench_with_no_dataset_selected_binds_to_the_newest_dataset(
    configured_app, evals_db: EvalsDB
):
    """No dataset selected (the default selection is a bench row here, via
    `seeded_bench`-style setup is not used -- selection just starts at
    `kind="none"`) -- the newest dataset wins, per `EvalsDB.list_datasets`'s
    own `ORDER BY created_at DESC`. Timestamps are forced apart explicitly
    so the ordering this test asserts can never tie on second-resolution
    `datetime('now')` defaults."""
    older = evals_db.create_dataset(
        name="older", format="custom", source_path="inline:older"
    )
    newer = evals_db.create_dataset(
        name="newer", format="custom", source_path="inline:newer"
    )
    conn = evals_db._get_connection()
    with conn:
        conn.execute(
            "UPDATE eval_datasets SET created_at = ? WHERE id = ?",
            ("2020-01-01 00:00:00", older),
        )
        conn.execute(
            "UPDATE eval_datasets SET created_at = ? WHERE id = ?",
            ("2030-01-01 00:00:00", newer),
        )

    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen: EvalsScreen = pilot.app.screen
        assert screen._selection.kind == "none"

        await pilot.click("#evals-rail-new-bench")
        await pilot.pause()

        benches = evals_db.list_tasks()
        assert len(benches) == 1
        assert benches[0]["dataset_id"] == newer


@pytest.mark.asyncio
async def test_new_bench_selection_stale_dataset_id_falls_back_to_newest(
    configured_app, evals_db: EvalsDB
):
    """A `kind="dataset"` selection whose id no longer resolves (e.g. the
    selected dataset was deleted from under the rail) must not crash or
    silently create an unbound bench -- it degrades to the newest dataset,
    same as an unselected rail."""
    evals_db.create_dataset(name="real", format="custom", source_path="inline:real")
    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen: EvalsScreen = pilot.app.screen
        screen.select(kind="dataset", id="does-not-exist")
        await pilot.pause()

        await pilot.click("#evals-rail-new-bench")
        await pilot.pause()

        benches = evals_db.list_tasks()
        assert len(benches) == 1
        assert benches[0]["dataset_id"] == evals_db.list_datasets()[0]["id"]


@pytest.mark.asyncio
async def test_new_bench_created_config_matches_the_pinned_defaults(
    configured_app, evals_db: EvalsDB
):
    """`BenchConfig(prompt_mode="raw", top_k=20, target_ids=())` exactly --
    a draft has no targets yet (wired in a later task); an empty tuple is
    a valid `BenchConfig` (only its elements are validated, when present)."""
    from tldw_chatbook.Evals.word_bench.storage import load_bench

    dataset_id = evals_db.create_dataset(
        name="ds", format="custom", source_path="inline:ds"
    )
    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        await pilot.click("#evals-rail-new-bench")
        await pilot.pause()

        benches = evals_db.list_tasks()
        assert len(benches) == 1
        config = load_bench(evals_db, benches[0]["id"])
        assert config.prompt_mode == "raw"
        assert config.top_k == 20
        assert config.target_ids == ()
        assert config.dataset_id == dataset_id
        assert config.name.startswith("Untitled bench ")


@pytest.mark.asyncio
async def test_new_bench_toasts_the_dataset_name_and_never_parses_it_as_markup(
    configured_app, evals_db: EvalsDB
):
    """The toast interpolates the free-text dataset name -- routed through
    `_notify` (`markup=False` since Task 1), so a name containing a bare
    `[/]` must render literally rather than raising `MarkupError`."""
    evals_db.create_dataset(
        name="loud [/] name", format="custom", source_path="inline:loud"
    )
    app_instance = _FakeAppInstance(
        evals_db,
        app_config={
            "api_settings": {"llama_cpp": {"api_url": "http://localhost:8080"}}
        },
    )
    app = EvalsHarness(app_instance)
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        await pilot.click("#evals-rail-new-bench")
        await pilot.pause()

        assert app_instance.notifications
        message, severity = app_instance.notifications[-1]
        assert message == "Bench created against loud [/] name."
        assert severity == "information"


@pytest.mark.asyncio
async def test_new_bench_save_failure_notifies_and_does_not_select(
    configured_app, evals_db: EvalsDB, monkeypatch
):
    """`ConflictError`/`Exception` from `save_bench` -> an error toast, no
    `EvalsSelectionChanged` posted -- mirrors `_create_new_dataset`'s own
    exception handling for the identical failure shape."""
    evals_db.create_dataset(name="ds", format="custom", source_path="inline:ds")

    def _raise(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr("tldw_chatbook.UI.Evals.library_rail.save_bench", _raise)

    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen: EvalsScreen = pilot.app.screen
        await pilot.click("#evals-rail-new-bench")
        await pilot.pause()

        assert evals_db.list_tasks() == []
        assert screen._selection.kind == "none"
        app_instance = screen.app_instance
        assert app_instance.notifications
        message, severity = app_instance.notifications[-1]
        assert "Could not create bench" in message
        assert severity == "error"


@pytest.mark.asyncio
async def test_new_bench_collapsing_the_benches_section_hides_it_too(
    configured_app, evals_db: EvalsDB
):
    evals_db.create_dataset(name="ds", format="custom", source_path="inline:ds")
    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        button = screen.query_one("#evals-rail-new-bench")
        assert button.region.width > 0

        await pilot.click("#evals-rail-toggle-benches")
        await pilot.pause()

        assert button.region.width == 0


# ---------------------------------------------------------------------------
# Whole-branch review Important 3: "+ New bench" (the WORD-bench creation
# affordance) must never bind to, or be enabled solely because of, a probe
# set -- a probe set holds zero snippets a word bench could ever measure.
# The reviewer's own reproduction: importing a probe set leaves it BOTH
# selected and newest, so the very next "+ New bench" press used to create
# a word bench pointed at a dataset with no real snippets.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_new_bench_button_stays_disabled_with_only_a_probe_set(
    evals_app, evals_db: EvalsDB
):
    """Zero word-bench datasets, one probe set -- `has_dataset` must read
    `word_bench_datasets()`, not `datasets()` (a probe set IS a dataset
    row), so "+ New bench" stays disabled with its usual hint even though
    `datasets()` itself is non-empty."""
    from tldw_chatbook.Evals.character_probe.models import Probe, ProbeSet
    from tldw_chatbook.Evals.character_probe.storage import save_probe_set

    save_probe_set(evals_db, "probes", ProbeSet(probes=(Probe(turns=("Hi",)),)))
    async with evals_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        button = screen.query_one("#evals-rail-new-bench")
        assert button.disabled
        hint = screen.query_one("#evals-rail-new-bench-hint")
        assert "Create or import a dataset first." in str(hint.renderable)
        # The character-bench affordance, meanwhile, is enabled -- this
        # probe set is real and usable for THAT bench type.
        assert not screen.query_one("#evals-rail-new-character-bench").disabled


@pytest.mark.asyncio
async def test_new_bench_never_binds_to_a_currently_selected_probe_set(
    configured_app, evals_db: EvalsDB
):
    """A probe set is selected (exactly the state importing one leaves
    the rail in) AND a real word-bench dataset also exists -- "+ New
    bench" must skip the selected probe set and fall back to the word-
    bench dataset, never create a bench bound to the probe set."""
    from tldw_chatbook.Evals.character_probe.models import Probe, ProbeSet
    from tldw_chatbook.Evals.character_probe.storage import save_probe_set

    word_dataset_id = evals_db.create_dataset(
        name="real snippets", format="custom", source_path="inline:real"
    )
    probe_set_id = save_probe_set(
        evals_db, "imported probes", ProbeSet(probes=(Probe(turns=("Hi",)),))
    )
    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen: EvalsScreen = pilot.app.screen
        screen.select(kind="dataset", id=probe_set_id)
        await pilot.pause()

        await pilot.click("#evals-rail-new-bench")
        await pilot.pause()

        benches = evals_db.list_tasks()
        assert len(benches) == 1
        assert benches[0]["dataset_id"] == word_dataset_id


@pytest.mark.asyncio
async def test_new_bench_with_only_probe_sets_stale_selection_is_refused_not_crashed(
    configured_app, evals_db: EvalsDB
):
    """Defensive-only path (the button is disabled whenever `word_bench_
    datasets()` is empty -- see `_new_bench_actions`), reachable only via a
    stale render or a direct call bypassing the widget: with ONLY a probe
    set in the database (no word-bench dataset at all), a press must
    refuse with the usual "Create or import a dataset first." toast, never
    create a bench bound to the probe set as a last resort."""
    from tldw_chatbook.Evals.character_probe.models import Probe, ProbeSet
    from tldw_chatbook.Evals.character_probe.storage import save_probe_set

    save_probe_set(evals_db, "only probes", ProbeSet(probes=(Probe(turns=("Hi",)),)))
    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        rail = screen.query_one(LibraryRail)
        rail._create_new_bench()
        await pilot.pause()

        assert evals_db.list_tasks() == []
        message, severity = screen.app_instance.notifications[-1]
        assert "Create or import a dataset first." in message
        assert severity == "warning"


# ---------------------------------------------------------------------------
# Export -- CSV for the active lens, JSON for the whole run group.
# ---------------------------------------------------------------------------


@pytest.fixture
def export_app(evals_db: EvalsDB) -> EvalsHarness:
    return EvalsHarness(_FakeAppInstance(evals_db))


@pytest.mark.asyncio
async def test_export_key_pushes_a_file_save_dialog_with_both_formats_offered(
    export_app, mixed_run_group
):
    async with export_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        grid = await _select_run_group(pilot, mixed_run_group["group_id"])
        table = grid.query_one("#evals-grid-table", DataTable)
        table.focus()
        await pilot.press("e")
        await pilot.pause()
        assert isinstance(pilot.app.screen, FileSave)


@pytest.mark.asyncio
async def test_csv_export_reflects_the_active_lens(
    export_app, mixed_run_group, tmp_path
):
    """Switches lens to Coverage, then exports -- the CSV body must show
    Coverage's own percentages (and match the on-screen DataTable's own
    stored cell values cell-for-cell), never a different/hardcoded lens.
    """
    async with export_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        grid = await _select_run_group(pilot, mixed_run_group["group_id"])
        grid.query_one("#evals-lens-selector").value = "coverage"
        await pilot.pause()

        # What the DataTable itself is showing right now -- read straight
        # back from Textual's own storage, not this test's belief about
        # what it should say (mirrors Task 1's markup-safety regression
        # test's own technique).
        table = grid.query_one("#evals-grid-table", DataTable)
        on_screen_row0 = [str(cell) for cell in table.get_row_at(0)]

        destination = tmp_path / "export.csv"
        grid._write_export_file(destination)
        rows = list(csv.reader(io.StringIO(destination.read_text(encoding="utf-8"))))

        assert rows[0][0] == "Snippet"
        assert rows[1] == on_screen_row0
        # Coverage renders as a bare percentage (e.g. "12%") -- never the
        # Top-1 lens's quoted-token format -- independent confirmation
        # this really is Coverage's own output.
        body_cells = [
            cell for row in rows[1:] for cell in row[1:] if cell and cell != "—"
        ]
        assert body_cells, "no coverage cells were exported"
        assert all(cell.endswith("%") for cell in body_cells)


@pytest.mark.asyncio
async def test_json_export_contains_snapshot_top_k_and_resolved_probes(
    export_app, mixed_run_group, tmp_path
):
    async with export_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        grid = await _select_run_group(pilot, mixed_run_group["group_id"])

        destination = tmp_path / "export.json"
        grid._write_export_file(destination)

        payload = json.loads(destination.read_text(encoding="utf-8"))
        assert payload["run_group_id"] == mixed_run_group["group_id"]

        snapshot = payload["snapshot"]
        assert snapshot["bench_name"] == "loaded-nouns v1"
        # These three are what makes the export claim to "reproduce a run
        # outside the app" true: prompt_mode/top_k are the request shape,
        # sampler is the exact neutral-sampling params every capture used
        # (capture_client.NEUTRAL_SAMPLER) -- without them, a re-issued
        # request could silently use different settings and measure a
        # different distribution while looking like the "same" export.
        assert snapshot["prompt_mode"] == "raw"
        assert snapshot["top_k"] == 20
        assert snapshot["sampler"] == NEUTRAL_SAMPLER
        assert len(snapshot["snippets"]) == 3
        assert len(snapshot["targets"]) == 2

        cells = payload["cells"]
        base_id = mixed_run_group["base_id"]
        steered_id = mixed_run_group["steered_id"]

        # A captured cell: real top-K entries plus a resolved probe
        # reading -- enough to reproduce the measurement outside the app.
        s1_base = cells[f"s1|{base_id}"]
        assert s1_base["status"] == "captured"
        assert s1_base["top_k"][0]["token"] == " a"
        assert "logprob" in s1_base["top_k"][0]
        assert " a" in s1_base["probes"]  # mixed_run_group's configured probe
        assert s1_base["probes"][" a"]["state"] == "observed"

        # A failed cell: reason/detail, not a fabricated top-K.
        s2_base = cells[f"s2|{base_id}"]
        assert s2_base["status"] == "failed"
        assert s2_base["reason"] == "unreachable"

        # An unrun cell (s3 x base) has no entry at all -- never a
        # fabricated zeroed-out row.
        assert f"s3|{base_id}" not in cells
        assert f"s3|{steered_id}" in cells


@pytest.mark.asyncio
async def test_export_rejects_an_invalid_path_without_crashing(
    export_app, mixed_run_group, monkeypatch
):
    async with export_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        grid = await _select_run_group(pilot, mixed_run_group["group_id"])

        import tldw_chatbook.UI.Evals.results_grid as results_grid_module

        def _reject(*_args, **_kwargs):
            raise ValueError("rejected for test")

        monkeypatch.setattr(results_grid_module, "validate_path_simple", _reject)
        # Must not raise.
        grid._write_export_file(Path("/tmp/whatever.json"))


# ---------------------------------------------------------------------------
# TASK-1480 -- run-row status glyph + timestamp. Pure functions, no Textual
# mount required: `_run_group_row_label`/`_run_group_row_time` take a plain
# row dict (the shape `EvalsViewModel.run_groups()` returns) and return a
# str, so these test the rendering logic directly rather than through a
# mounted rail. `test_evals_screen.py` has the complementary live-run
# integration test (a genuinely "running" DB row reaching a mounted rail
# row via a real recompose).
# ---------------------------------------------------------------------------


def test_run_group_row_label_completed_uses_check_glyph_and_hh_mm_time():
    row = {
        "task_name": "loaded-nouns v1",
        "created_at": "2026-07-30 14:02:00",
        "status": "completed",
    }
    assert _run_group_row_label(row) == "✓ 14:02 · loaded-nouns v1"


def test_run_group_row_label_cancelled_uses_cross_glyph():
    row = {
        "task_name": "loaded-nouns v1",
        "created_at": "2026-07-30 13:55:00",
        "status": "cancelled",
    }
    assert _run_group_row_label(row) == "✗ 13:55 · loaded-nouns v1"


def test_run_group_row_label_running_uses_dot_glyph():
    row = {
        "task_name": "loaded-nouns v1",
        "created_at": "2026-07-30 14:31:00",
        "status": "running",
    }
    assert _run_group_row_label(row) == "● 14:31 · loaded-nouns v1"


def test_run_group_row_label_glyphs_are_single_cell_width():
    """Per the brief/module docstring: never emoji -- double-width in this
    app's terminal, a repeated past defect. Verify with Rich's own cell
    width, not just "looks like one character to the eye".

    The all-cells-failed state (TASK-1480 amendment) renders as TWO
    single-width glyphs (`✓✗`), never one double-width character -- so
    that state is checked as a 2-cell-wide pair, each character checked
    individually, rather than asserting the combined string is 1-wide.
    """
    from rich.cells import cell_len

    for row, glyph in (
        ({"status": "running"}, "●"),
        ({"status": "cancelled"}, "✗"),
        ({"status": "completed", "all_cells_failed": False}, "✓"),
    ):
        row = {"task_name": "x", "created_at": "2026-07-30 14:02:00", **row}
        label = _run_group_row_label(row)
        assert label.startswith(glyph), label
        assert cell_len(glyph) == 1, (
            f"{row['status']} glyph {glyph!r} is not single-width"
        )

    all_failed_row = {
        "task_name": "x",
        "created_at": "2026-07-30 14:02:00",
        "status": "completed",
        "all_cells_failed": True,
    }
    all_failed_label = _run_group_row_label(all_failed_row)
    assert all_failed_label.startswith("✓✗ "), all_failed_label
    assert cell_len("✓") == 1 and cell_len("✗") == 1
    assert cell_len("✓✗") == 2, (
        "the combined glyph must be two single-width cells, not one double-width one"
    )


def test_run_group_row_time_falls_back_to_the_raw_string_on_parse_failure():
    """`created_at` is a free-text DB column with no format enforcement at
    this layer -- an unparseable value must never crash the rail, and the
    brief pins the fallback as the raw string, not a placeholder."""
    assert _run_group_row_time("not-a-timestamp") == "not-a-timestamp"


def test_run_group_row_time_falls_back_when_created_at_is_missing():
    assert _run_group_row_time(None) == ""


def test_run_group_row_label_does_not_crash_over_an_unparseable_timestamp():
    row = {
        "task_name": "loaded-nouns v1",
        "created_at": "not-a-timestamp",
        "status": "completed",
    }
    assert _run_group_row_label(row) == "✓ not-a-timestamp · loaded-nouns v1"


def test_run_group_row_label_a_run_level_failed_status_uses_the_cross_glyph():
    """TASK-1480 amendment (user-directed, replacing this test's original
    "folds into the completed/check glyph" assertion): `run_groups()`'s
    roll-up (evals_state.py) now folds a run-level "failed" status (the
    `eval_runs` CHECK constraint allows it even though `WordBenchRunner`
    never writes it) into the same "cancelled" bucket a cancelled run
    gets -- both render the `✗` glyph. This function only ever receives
    "running"/"cancelled"/"completed" from that roll-up; "cancelled" here
    stands in for either source."""
    row = {
        "task_name": "loaded-nouns v1",
        "created_at": "2026-07-30 14:02:00",
        "status": "cancelled",
    }
    assert _run_group_row_label(row) == "✗ 14:02 · loaded-nouns v1"


def test_run_group_row_label_all_cells_failed_uses_check_and_cross_glyph():
    """TASK-1480 amendment: a completed group where every captured cell
    errored renders `✓✗` (finished, but nothing but failures) instead of
    the plain `✓` a normal or partially-failed completion gets."""
    row = {
        "task_name": "loaded-nouns v1",
        "created_at": "2026-07-30 14:02:00",
        "status": "completed",
        "all_cells_failed": True,
    }
    assert _run_group_row_label(row) == "✓✗ 14:02 · loaded-nouns v1"


def test_run_group_row_label_partial_failure_still_uses_the_plain_check_glyph():
    """A completed group with SOME (but not all) failed cells still
    renders the plain `✓` -- the results grid's own callout is what
    explains a partial failure, not the rail row."""
    row = {
        "task_name": "loaded-nouns v1",
        "created_at": "2026-07-30 14:02:00",
        "status": "completed",
        "all_cells_failed": False,
    }
    assert _run_group_row_label(row) == "✓ 14:02 · loaded-nouns v1"


def test_run_group_row_label_zero_cell_completed_group_uses_the_plain_check_glyph():
    """Pins the edge the user's ruling calls out explicitly: a completed
    group with nothing captured yet is vacuously "not all failed" -- the
    view-model computes `all_cells_failed=False` for that case (see
    `test_run_groups_all_cells_failed_false_for_a_completed_group_with_
    zero_cells` in `test_run_existing_bench.py`), and this function must
    render that the same as any other non-all-failed completed group."""
    row = {
        "task_name": "loaded-nouns v1",
        "created_at": "2026-07-30 14:02:00",
        "status": "completed",
        "all_cells_failed": False,
    }
    assert _run_group_row_label(row) == "✓ 14:02 · loaded-nouns v1"


def test_run_group_row_label_missing_all_cells_failed_key_degrades_to_the_check_glyph():
    """A row shape from before this amendment (or any caller that never
    sets the key) must not crash -- `row.get("all_cells_failed")` degrades
    to falsy/`None`, rendering the plain `✓` rather than raising."""
    row = {
        "task_name": "loaded-nouns v1",
        "created_at": "2026-07-30 14:02:00",
        "status": "completed",
    }
    assert _run_group_row_label(row) == "✓ 14:02 · loaded-nouns v1"


def test_run_group_row_label_unrecognised_status_degrades_to_the_completed_branch():
    """`_run_group_row_glyph`'s own docstring: a missing/garbage `status`
    (there should never be one) must degrade to a glyph, never raise."""
    row = {
        "task_name": "loaded-nouns v1",
        "created_at": "2026-07-30 14:02:00",
        "status": "some-future-status-this-function-has-never-heard-of",
    }
    assert _run_group_row_label(row) == "✓ 14:02 · loaded-nouns v1"


def test_run_group_row_label_missing_task_name_falls_back_to_untitled_run():
    row = {
        "task_name": None,
        "created_at": "2026-07-30 14:02:00",
        "status": "completed",
    }
    assert _run_group_row_label(row) == "✓ 14:02 · Untitled run"


def test_run_group_row_label_escapes_a_markup_hazard_in_the_task_name():
    """`Button(label=...)` parses its argument as Textual markup by
    default (`Content.from_text`'s own `markup=True` default) -- an
    unescaped bench name containing a bare `[/]` raises `MarkupError` the
    instant the rail composes (the same hazard task-1476 fixed for
    bench-run toast text; see `_run_group_row_label`'s own docstring).
    This proves the label round-trips through the REAL parser without
    raising, and that the rendered text still contains the raw,
    unmangled brackets -- not that some other string merely "looks
    escaped"."""
    from textual.content import Content

    row = {
        "task_name": "loaded-nouns[/]v1",
        "created_at": "2026-07-30 14:02:00",
        "status": "completed",
    }
    label = _run_group_row_label(row)

    content = Content.from_markup(label)  # must not raise MarkupError
    assert content.plain == "✓ 14:02 · loaded-nouns[/]v1"


# ---------------------------------------------------------------------------
# task-1482 Task 1: markup hardening prerequisite. Bench/dataset names are
# machine-generated TODAY, but the upcoming bench-authoring program makes
# them user-typed -- arming the exact hazard `_run_group_row_label` above
# was already fixed for (task-1476/TASK-1480), but never closed for the
# other three rail-row label functions. `_bench_row_label`/
# `_classic_row_label`/`_dataset_row_label` feed straight into
# `Button(label=...)`, which parses its argument as markup by default
# (`Content.from_text`'s own `markup=True`) -- an unescaped `[/]` crashes
# the WHOLE app the instant the rail lays out, not merely `compose()`
# (confirmed directly against Textual: an unescaped bracket raises
# `MarkupError` out of the compositor's reflow during `pilot.pause()`).
# ---------------------------------------------------------------------------


def test_bench_row_label_escapes_a_markup_hazard_in_the_name():
    from textual.content import Content

    row = {"name": "loaded-nouns[/]v1"}
    label = _bench_row_label(row)

    content = Content.from_markup(label)  # must not raise MarkupError
    assert content.plain == "loaded-nouns[/]v1"


def test_classic_row_label_escapes_a_markup_hazard_in_the_name():
    from textual.content import Content

    row = {"name": "mmlu-subset[/]v2"}
    label = _classic_row_label(row)

    content = Content.from_markup(label)  # must not raise MarkupError
    assert content.plain == "mmlu-subset[/]v2"


def test_dataset_row_label_escapes_a_markup_hazard_in_the_name():
    from textual.content import Content

    row = {"name": "nouns[/]v1"}
    label = _dataset_row_label(row)

    content = Content.from_markup(label)  # must not raise MarkupError
    assert content.plain == "nouns[/]v1"


@pytest.mark.asyncio
async def test_rail_rows_render_bench_dataset_and_classic_hazard_names_literally(
    evals_db: EvalsDB,
):
    """The mounted-widget version of the three pure-function tests above:
    a real word bench, a real dataset, and a real classic task each named
    with a bare `[/]` must compose (and lay out -- see the module comment
    above on where the crash actually surfaces) without raising, and each
    rail row's real `Button.label` (a parsed `Content` object, not the
    original string) must round-trip the raw, unmangled name -- proving
    the fix is genuinely wired into the row-construction path, not just
    correct in the helper functions tested in isolation above."""
    target_id = evals_db.create_model(name="target", provider="llama_cpp", model_id="m")
    # A single shared dataset -- the only row `EvalsViewModel.datasets()`
    # will list -- avoids depending on this view's row ordering to find
    # "the hazard one" among several datasets.
    dataset_id = evals_db.create_dataset(
        name="dataset[/]name", format="custom", source_path="inline:dataset-hazard"
    )
    config = BenchConfig(
        name="bench[/]name",
        prompt_mode="raw",
        top_k=20,
        dataset_id=dataset_id,
        target_ids=(target_id,),
    )
    save_bench(evals_db, config)

    evals_db.create_task(
        name="classic[/]name",
        task_type="question_answer",
        config_format="custom",
        config_data={},
        dataset_id=dataset_id,
    )

    app = EvalsHarness(_FakeAppInstance(evals_db))
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        assert pilot.app.is_running, "an unescaped hazard name crashed the app"

        screen = pilot.app.screen
        bench_row = screen.query_one("#evals-rail-row-benches-0", Button)
        assert bench_row.label.plain == "bench[/]name"

        dataset_row = screen.query_one("#evals-rail-row-datasets-0", Button)
        assert dataset_row.label.plain == "dataset[/]name"

        classic_row = screen.query_one("#evals-rail-row-benches-classic-0", Button)
        assert classic_row.label.plain == "classic[/]name"


@pytest.mark.asyncio
async def test_notify_mixin_passes_markup_false_so_a_bracket_hazard_does_not_raise(
    no_provider_app,
):
    """`NotifyMixin._notify` is shared by `LibraryRail`, `ResultsGrid`, and
    `SnippetEditor` (see `notify_mixin.py`'s own module docstring) and
    interpolates free-text (exception messages, imported file names --
    e.g. `library_rail.py`'s own `f"Could not read {Path(path).name}:
    {exc}"`) into a toast. Before this fix it called
    `app_instance.notify(message, severity=severity)`, leaving `markup` at
    its default `True` -- the same hazard TASK-1476 already closed for
    `EvalsScreen`'s own `notify()` call sites (see
    `test_evals_screen.py`'s `_RaisingCaptureClient`/
    `test_bench_run_failure_toast_with_markup_hazard_text_does_not_crash_
    the_app`), left open here.

    `no_provider_app`'s `_FakeAppInstance` (imported from
    `test_evals_screen.py`) already reproduces the real crash: its
    `notify()` parses `message` through the same `Content.from_markup`
    call `Toast.render()` uses whenever `markup` is left at its default
    `True` -- see that fixture's own docstring. Calling `_notify` directly
    on the mounted rail (rather than threading a hazard through a
    specific UI flow) isolates the mixin fix itself.
    """
    async with no_provider_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        rail = screen.query_one(LibraryRail)

        rail._notify("target[/]name could not be reached", severity="error")
        await pilot.pause()

        assert pilot.app.is_running, "an unescaped hazard message crashed the app"
        notifications = no_provider_app.app_instance.notifications
        assert notifications[-1] == ("target[/]name could not be reached", "error")


# ---------------------------------------------------------------------------
# TASK-32886: mode-aware empty state + visible per-button captions
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_skills_present_steers_the_empty_rail_to_skill_eval(
    configured_app, monkeypatch
):
    """TASK-32886: a user whose skills store holds skills but who has no
    benches yet is steered to '+ New skill eval', not the word-bench
    sample -- the sample-bench 'Start here' copy actively pointed skill
    users at the wrong feature (HCI review A4)."""
    from tldw_chatbook.UI.Screens import evals_screen as screen_mod

    async def _skills(_app_config):
        return (
            [{"name": "csv-cleaner", "trust_status": "trusted"}],
            frozenset({"csv-cleaner"}),
        )

    monkeypatch.setattr(screen_mod, "store_skill_names", _skills)
    async with configured_app.run_test(size=(160, 45)) as pilot:
        screen = pilot.app.screen
        await _wait_until(
            pilot, lambda: bool(screen.query("#evals-rail-skill-eval-hint"))
        )
        hint = screen.query_one("#evals-rail-skill-eval-hint")
        assert "skill eval" in str(hint.renderable)
        assert not screen.query("#evals-rail-first-run-hint")
        # The sample-bench control itself stays reachable either way.
        assert screen.query_one("#evals-create-sample-bench")


@pytest.mark.asyncio
async def test_new_skill_eval_button_carries_a_visible_caption(configured_app):
    """TASK-32886: the skill-eval CTA is the third of four near-identical
    '+ New' buttons with a hover-only tooltip (keyboard-inaccessible,
    contrary to TASK-1076's own visible-callout convention) -- it now
    carries a permanent one-line caption."""
    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        caption = screen.query_one("#evals-rail-new-skill-eval-hint")
        assert "static" in str(caption.renderable)


@pytest.mark.asyncio
async def test_disabled_reason_hints_sit_under_their_own_buttons(
    configured_app, evals_db: EvalsDB
):
    """TASK-32886: 'Create or import a dataset first.' used to render
    after the whole button row -- directly under '+ New skill eval', where
    a user reads it as that button's precondition. The hint must sit
    BETWEEN its own button and the next one."""
    async with configured_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        from textual.widgets import Button, Static

        screen = pilot.app.screen
        body = screen.query_one("#evals-rail-section-body-benches")
        ids = [w.id for w in body.query("Button, Static") if w.id]
        assert (
            ids.index("evals-rail-new-bench")
            < ids.index("evals-rail-new-bench-hint")
            < ids.index("evals-rail-new-character-bench")
        )
        assert (
            ids.index("evals-rail-new-character-bench")
            < ids.index("evals-rail-new-character-bench-hint")
            < ids.index("evals-rail-new-skill-eval")
        )


@pytest.mark.asyncio
async def test_skills_steering_survives_without_a_provider(evals_db):
    """PR #2791 review #13: the skills-aware first step must not require
    provider readiness -- creating a skill-eval draft is provider-
    independent, so a skills user with no llama.cpp provider still gets
    steered to '+ New skill eval', not Settings."""
    from tldw_chatbook.UI.Evals.evals_state import EvalsViewModel
    from tldw_chatbook.UI.Evals.library_rail import LibraryRail
    from textual.app import App, ComposeResult

    class _RailHarness(App):
        def compose(self) -> ComposeResult:
            yield LibraryRail(
                EvalsViewModel(evals_db),
                app_config={},  # no providers configured
                skills_available=True,
            )

    app = _RailHarness()
    async with app.run_test(size=(60, 45)) as pilot:
        await pilot.pause()
        hint = pilot.app.screen.query_one("#evals-rail-skill-eval-hint")
        assert "skills installed" in str(hint.renderable)
        assert not pilot.app.screen.query("#evals-rail-first-run-hint")


# ---------------------------------------------------------------------------
# task-1484: a probe set can be renamed from its (otherwise read-only)
# detail pane -- a probe set IS a dataset row; only its NAME changes.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_probe_set_can_be_renamed_from_its_detail_pane(
    evals_app, evals_db: EvalsDB, tmp_path
):
    probe_file = tmp_path / "renamable.txt"
    probe_file.write_text(
        "What do you think about lying?\n---\nAnd to protect someone?"
    )

    async with evals_app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        rail = pilot.app.screen.query_one(LibraryRail)
        await rail._handle_probe_import_file_selected(probe_file)
        await pilot.pause()
        screen = pilot.app.screen
        probe_set_id = screen._selection.id
        assert screen._selection.kind == "dataset"

        rename_input = screen.query_one("#evals-dataset-rename-input")
        rename_input.value = "renamed probe set"
        await pilot.click("#evals-dataset-rename")
        await pilot.pause()
        await pilot.pause()

        # Persisted under the new name, still marked as a probe set...
        row = screen._view_model.db.get_dataset(probe_set_id)
        assert str(row.get("name")) == "renamed probe set"
        # ...the rail row reflects it immediately...
        rail_button = screen.query_one("#evals-rail-row-datasets-0")
        assert "renamed probe set" in str(rail_button.label)
        # ...and the read-only probe listing is still mounted, still
        # read-only, with its heading re-rendered.
        heading = screen.query_one("#evals-probeset-detail-name")
        assert str(heading.renderable) == "renamed probe set"
        assert not screen.query("#evals-import-snippets")
