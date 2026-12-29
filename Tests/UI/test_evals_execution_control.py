"""Approval, Stop and partial-result edge cases of the Evals run controls.

Each case is a way the ADR-403 review once failed: a stale approval, a second
dialog, a damaged earlier run, or a run settling after the screen is gone.
"""

from __future__ import annotations

import asyncio
import json
import threading

import pytest
from textual.screen import Screen
from textual.widgets import Button, Select

from tldw_chatbook.DB.Evals_DB import EvalsDB
from tldw_chatbook.Evals.skill_eval.models import (
    EvalTarget,
    SkillEvalConfig,
    SkillEvalDepth,
    SkillSubject,
)
from tldw_chatbook.Evals.skill_eval.storage import (
    _static_engine_id,
    save_skill_eval_bench,
)
from tldw_chatbook.UI.Evals import sample_bench
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

from .test_evals_screen import (
    EvalsHarness,
    _create_three_snippet_bench,
    _FakeAppInstance,
    _FakeCaptureClient,
    _FirstCellThenGatedCaptureClient,
    _wait_until,
)
from .test_evals_skill_eval_screen import _seed_run_group, _write_skill_dir

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]

_CONFIG = {"api_settings": {"llama_cpp": {"api_url": "http://localhost:8080"}}}


@pytest.fixture
def evals_db() -> EvalsDB:
    return EvalsDB(db_path=":memory:", client_id="test")


@pytest.fixture
def app(evals_db: EvalsDB) -> EvalsHarness:
    return EvalsHarness(_FakeAppInstance(evals_db, app_config=_CONFIG))


def _bench(db: EvalsDB, *, unknown_model: bool = False) -> str:
    """A saved bench; an unknown model always makes the review ask."""
    bench_id = _create_three_snippet_bench(db)
    if unknown_model:
        with db.connection() as conn:
            conn.execute("UPDATE eval_models SET model_id = 'default'")
    return bench_id


def _dialogs(app: EvalsHarness) -> list[Screen]:
    return [s for s in app.screen_stack if isinstance(s, ConfirmationDialog)]


async def _open_review(pilot, screen, bench_id: str) -> None:
    screen.select(kind="bench", id=bench_id)
    await screen.workers.wait_for_complete()
    await pilot.pause()
    screen.query_one("#evals-primary-action", Button).press()
    await _wait_until(pilot, lambda: bool(_dialogs(pilot.app)))
    await _wait_until(pilot, lambda: bool(pilot.app.screen.query("#confirm-button")))


@pytest.mark.parametrize("change", ["route", "model", "steering", "snippets"])
async def test_input_changed_during_review_is_refused(app, evals_db, change):
    """Approval covers the reviewed route, targets, steering and text only."""
    bench_id = _bench(evals_db, unknown_model=True)
    async with app.run_test(size=(120, 40)) as pilot:
        screen, calls = app.screen, []
        screen._sample_bench_client_factory = lambda t: _FakeCaptureClient(calls)
        await _open_review(pilot, screen, bench_id)
        if change == "route":
            app.app_instance.app_config = {
                "api_settings": {"llama_cpp": {"api_url": "http://localhost:9"}}
            }
        else:
            statement = {
                "model": "UPDATE eval_models SET model_id = 'other'",
                "steering": 'UPDATE eval_models SET config = \'{"prefix": "x"}\'',
                "snippets": "UPDATE eval_datasets SET metadata = "
                "replace(metadata, 'snippet 1', 'edited 1')",
            }[change]
            with evals_db.connection() as conn:
                before = sample_bench.execution_review(
                    screen._view_model, _CONFIG, bench_id
                )
                conn.execute(statement)
            assert before != sample_bench.execution_review(
                screen._view_model, _CONFIG, bench_id
            ), "the edit must be visible to the review"
        app.screen.query_one("#confirm-button", Button).press()
        await _wait_until(
            pilot,
            lambda: any(
                "Review the run again" in m for m, _ in app.app_instance.notifications
            ),
        )
        assert not calls
        assert not evals_db.list_runs()


async def test_a_run_without_an_approval_is_refused(app, evals_db):
    bench_id = _bench(evals_db)
    async with app.run_test(size=(120, 40)):
        with pytest.raises(RuntimeError, match="Review the run again"):
            await app.screen._validate_execution(_CONFIG, bench_id)


async def test_selection_moved_during_review_does_not_run(app, evals_db):
    bench_id = _bench(evals_db, unknown_model=True)
    async with app.run_test(size=(120, 40)) as pilot:
        screen, calls = app.screen, []
        screen._sample_bench_client_factory = lambda t: _FakeCaptureClient(calls)
        await _open_review(pilot, screen, bench_id)
        screen.select(kind="none")
        app.screen.query_one("#confirm-button", Button).press()
        await _wait_until(pilot, lambda: not _dialogs(app))
        await screen.workers.wait_for_complete()
        assert not calls and not evals_db.list_runs()


@pytest.mark.parametrize("leave", [False, True], ids=["double-press", "left"])
async def test_a_slow_review_opens_at_most_one_dialog(
    app, evals_db, monkeypatch, leave
):
    """The review reads storage off the loop; nothing may stack behind it."""
    bench_id = _bench(evals_db, unknown_model=True)
    async with app.run_test(size=(120, 40)) as pilot:
        screen = app.screen
        gate, waiting = asyncio.Event(), []
        original = screen._read_review

        async def slow(*args):
            waiting.append(1)
            await gate.wait()
            return await original(*args)

        monkeypatch.setattr(screen, "_read_review", slow)
        screen.select(kind="bench", id=bench_id)
        await screen.workers.wait_for_complete()
        first = asyncio.create_task(screen._review_execution(bench_id))
        await _wait_until(pilot, lambda: len(waiting) == 1)
        if leave:
            other: Screen = Screen()
            await app.push_screen(other)
            gate.set()
            await first
            await pilot.pause()
            assert app.screen is other
        else:
            second = asyncio.create_task(screen._review_execution(bench_id))
            await _wait_until(pilot, lambda: len(waiting) == 2)
            gate.set()
            await asyncio.gather(first, second)
            await pilot.pause()
            assert len(_dialogs(app)) == 1


@pytest.mark.parametrize(
    "stored",
    [
        '{"snapshot": "oops"}',
        "[1]",
        '"text"',
        "{not json",
        '{"snapshot": {"targets": null}}',
        '{"snapshot": {"targets": [1], "snippets": [2]}}',
    ],
)
async def test_a_damaged_earlier_run_neither_crashes_nor_blocks(evals_db, stored):
    """Existing evaluation data must still open and still run."""
    bench_id = _bench(evals_db)
    vm = sample_bench.EvalsViewModel(evals_db)
    await sample_bench.run_existing_bench(
        vm, _CONFIG, bench_id, client_factory=lambda t: _FakeCaptureClient([])
    )
    assert not sample_bench.execution_review(vm, _CONFIG, bench_id).requires_choice
    with evals_db.connection() as conn:
        conn.execute("UPDATE eval_runs SET config_overrides = ?", (stored,))
    review = sample_bench.execution_review(vm, _CONFIG, bench_id)
    assert review.requires_choice
    assert "Since last run" in review.text


async def test_a_run_recorded_before_adr_403_still_compares(evals_db):
    """Older snapshots carry neither a route nor the continuation flag."""
    bench_id = _bench(evals_db)
    vm = sample_bench.EvalsViewModel(evals_db)
    await sample_bench.run_existing_bench(
        vm, _CONFIG, bench_id, client_factory=lambda t: _FakeCaptureClient([])
    )
    (run,) = evals_db.list_runs()
    overrides = run["config_overrides"]
    for key in ("route_identity", "capture_continuations"):
        del overrides["snapshot"][key]
    with evals_db.connection() as conn:
        conn.execute(
            "UPDATE eval_runs SET config_overrides = ?", (json.dumps(overrides),)
        )
    text = sample_bench.execution_review(vm, _CONFIG, bench_id).text
    assert text.endswith("Since last run · previous route unknown")


async def test_review_counts_continuation_requests(evals_db):
    from dataclasses import replace

    from tldw_chatbook.Evals.word_bench.storage import load_bench, save_bench

    bench_id = _bench(evals_db)
    vm = sample_bench.EvalsViewModel(evals_db)
    config = load_bench(evals_db, bench_id)
    save_bench(evals_db, replace(config, capture_continuations=False), bench_id)
    assert (
        "continuation" not in sample_bench.execution_review(vm, _CONFIG, bench_id).text
    )
    await sample_bench.run_existing_bench(
        vm, _CONFIG, bench_id, client_factory=lambda t: _FakeCaptureClient([])
    )
    save_bench(evals_db, replace(config, capture_continuations=True), bench_id)
    text = sample_bench.execution_review(vm, _CONFIG, bench_id).text
    assert "3 cells + up to 3 continuation requests" in text
    # Chat mode reads the continuation off the reply it already has.
    save_bench(
        evals_db,
        replace(config, capture_continuations=True, prompt_mode="chat"),
        bench_id,
    )
    text = sample_bench.execution_review(vm, _CONFIG, bench_id).text
    assert "continuation" not in text.split("Since last run")[0]
    assert "continuation capture changed" in text


async def test_partial_results_open_the_stopped_run(app, evals_db):
    bench_id = _bench(evals_db)
    gate, calls = asyncio.Event(), []
    async with app.run_test(size=(120, 40)) as pilot:
        screen = app.screen
        screen._sample_bench_client_factory = lambda t: (
            _FirstCellThenGatedCaptureClient(calls, gate)
        )
        screen.select(kind="bench", id=bench_id)
        await screen.workers.wait_for_complete()
        await pilot.pause()
        screen.query_one("#evals-primary-action", Button).press()
        await _wait_until(pilot, lambda: len(calls) == 1)
        # Elsewhere when it stops: only the button leads back to the run.
        screen.select(kind="none")
        screen.query_one("#evals-cancel-bench-run", Button).press()
        await _wait_until(pilot, lambda: screen._bench_run_cancel_token.is_cancelled)
        gate.set()
        await _wait_until(pilot, lambda: not screen._bench_run_running)
        partial = screen.query_one("#evals-partial-results", Button)
        await _wait_until(pilot, lambda: partial.display)
        assert "2/3" in str(partial.label)
        partial.press()
        (run,) = evals_db.list_runs()
        await _wait_until(pilot, lambda: screen._selection.kind == "run_group")
        assert screen._selection.id == run["run_group_id"]
        assert not partial.display


def _skill_bench(db: EvalsDB, tmp_path, depth: SkillEvalDepth) -> str:
    return save_skill_eval_bench(
        db,
        SkillEvalConfig(
            name="csv eval",
            subject_ref=_write_skill_dir(tmp_path),
            subject_kind="directory",
            depth=depth,
            generator_target_id="",
            judge_target_id="",
        ),
    )


async def test_leaving_during_a_skill_run_does_not_close_the_app(
    app, evals_db, tmp_path, monkeypatch
):
    """The worker settles after the screen's widgets are gone."""
    from tldw_chatbook.UI.Screens import evals_screen as screen_mod

    bench_id = _skill_bench(evals_db, tmp_path, SkillEvalDepth.QUICK)
    started, release = threading.Event(), threading.Event()
    original = screen_mod.EvalsScreen._reset_skill_eval_running_ui
    settled = []

    def reset(screen):
        original(screen)
        settled.append(1)

    monkeypatch.setattr(screen_mod.EvalsScreen, "_reset_skill_eval_running_ui", reset)
    async with app.run_test(size=(160, 45)) as pilot:
        screen = app.screen
        real_run = screen_mod.SkillEvalRunner.run

        async def held(self, *args, **kwargs):
            started.set()
            while not release.is_set():
                await asyncio.sleep(0.01)
            return await real_run(self, *args, **kwargs)

        monkeypatch.setattr(screen_mod.SkillEvalRunner, "run", held)
        screen.select(kind="skill_eval_bench", id=bench_id)
        await screen.workers.wait_for_complete()
        await _wait_until(pilot, lambda: bool(screen.query("#skill-eval-run")))
        await pilot.pause()
        screen.query_one("#skill-eval-run", Button).press()
        await _wait_until(pilot, started.is_set)
        await app.pop_screen()
        release.set()
        await _wait_until(pilot, lambda: bool(settled))
        await pilot.pause()
        assert app.is_running and app._exception is None


async def test_skill_stop_moves_outside_when_its_panel_is_hidden(app, evals_db):
    class Token:
        cancelled = False

        def cancel(self) -> None:
            self.cancelled = True

    async with app.run_test(size=(120, 40)) as pilot:
        screen, token = app.screen, Token()
        screen._skill_eval_cancel = token
        screen._skill_progress = "2/16"
        screen._sync_skill_stop()
        stop = screen.query_one("#evals-cancel-bench-run", Button)
        assert stop.display and "2/16" in str(stop.label)
        stop.press()
        await _wait_until(pilot, lambda: token.cancelled)


@pytest.mark.parametrize("same_depth", [False, True])
async def test_run_again_never_starts_a_run_the_report_did_not_show(
    app, evals_db, tmp_path, same_depth
):
    """A new depth, or a new judge at the same depth, goes back to review."""
    models = [
        EvalTarget(
            id=evals_db.create_model(name=n, provider="llama_cpp", model_id=n),
            provider="llama_cpp",
            model_id=n,
        )
        for n in ("gen", "judge")
    ]
    bench_id = save_skill_eval_bench(
        evals_db,
        SkillEvalConfig(
            name="csv eval",
            subject_ref=str(tmp_path),
            subject_kind="directory",
            depth=SkillEvalDepth.DEEP,
            generator_target_id=models[0].id,
            judge_target_id=models[0 if same_depth else 1].id,
        ),
    )
    subject = SkillSubject(
        name="csv-cleaner",
        description="d",
        body="b",
        source_kind="directory",
        source_path=str(tmp_path),
        trust_status="unknown",
        digest="d" * 64,
        line_count=2,
    )
    group_id, _ = _seed_run_group(
        evals_db,
        tmp_path,
        bench_id,
        subject,
        *models,
        80.0,
        0.8,
        depth="deep" if same_depth else "quick",
    )
    async with app.run_test(size=(160, 45)) as pilot:
        screen = app.screen
        screen.select(kind="run_group", id=group_id)
        await _wait_until(pilot, lambda: bool(screen.query("#skill-eval-run-again")))
        await pilot.pause()
        screen.query_one("#skill-eval-run-again", Button).press()
        await _wait_until(pilot, lambda: screen._selection.kind == "skill_eval_bench")
        assert not screen._skill_eval_run_running
        assert len(evals_db.list_runs()) == 1
        assert any("set to deep" in m for m, _ in app.app_instance.notifications)
        await _wait_until(pilot, lambda: bool(screen.query("#skill-eval-depth")))
        await _wait_until(
            pilot,
            lambda: (
                screen.query_one("#skill-eval-depth", Select).value
                is SkillEvalDepth.DEEP
            ),
        )


async def test_static_engine_row_is_reused_and_survives_a_name_collision(evals_db):
    imported = evals_db.create_model(
        name="Skill static analysis",
        provider="static-analyzer",
        model_id="skill-static-v1",
        config={"mine": True},
    )
    engine = _static_engine_id(evals_db)
    assert engine != imported
    assert _static_engine_id(evals_db) == engine
    assert evals_db.get_model(imported)["config"] == {"mine": True}
    assert evals_db.get_model(engine)["name"] == "Skill static analysis (2)"


async def test_stop_during_the_last_cell_is_a_finished_run(app, evals_db):
    """Nothing was skipped, so nothing may be called cancelled or partial."""
    bench_id = _bench(evals_db)
    calls: list = []
    async with app.run_test(size=(120, 40)) as pilot:
        screen = app.screen

        class StopOnLast(_FakeCaptureClient):
            async def capture(self, *args):
                cell = await super().capture(*args)
                if len(calls) == 3:
                    screen._bench_run_cancel_token.cancel()
                return cell

        screen._sample_bench_client_factory = lambda t: StopOnLast(calls)
        screen.select(kind="bench", id=bench_id)
        await _wait_until(
            pilot,
            lambda: any(
                not button.disabled for button in screen.query("#evals-primary-action")
            ),
        )
        screen.query_one("#evals-primary-action", Button).press()
        await _wait_until(pilot, lambda: screen._selection.kind == "run_group")
        assert app.app_instance.notifications[-1][0] == "Bench run finished."
        assert not screen.query_one("#evals-partial-results", Button).display
        assert [run["status"] for run in evals_db.list_runs()] == ["completed"]


async def test_run_preview_names_models_and_size(app, evals_db):
    bench_id = _bench(evals_db)
    model_id = evals_db.list_models()[0]["model_id"]
    async with app.run_test(size=(120, 40)) as pilot:
        screen = app.screen
        screen.select(kind="bench", id=bench_id)
        await screen.workers.wait_for_complete()
        await pilot.pause()
        await _wait_until(pilot, lambda: bool(screen.query("#evals-execution-preview")))
        preview = str(screen.query_one("#evals-execution-preview").renderable)
        assert model_id in preview and "3 cells" in preview
        assert "http://localhost:8080" in preview


async def test_run_preview_says_when_it_cannot_be_built(app, evals_db, monkeypatch):
    def broken(*args):
        raise RuntimeError("target is gone")

    monkeypatch.setattr(sample_bench, "execution_preview", broken)
    bench_id = _bench(evals_db)
    async with app.run_test(size=(120, 40)) as pilot:
        screen = app.screen
        screen.select(kind="bench", id=bench_id)
        await _wait_until(pilot, lambda: bool(screen.query("#evals-execution-preview")))
        preview = str(screen.query_one("#evals-execution-preview").renderable)
        assert "Preview unavailable" in preview


async def test_sample_review_says_when_it_creates_a_target(app, evals_db):
    async with app.run_test(size=(120, 40)):
        vm = app.screen._view_model
        assert (
            "dataset, bench and target"
            in sample_bench.execution_review(vm, _CONFIG).text
        )
        sample_bench.resolve_sample_target(vm, _CONFIG, create=True)
        text = sample_bench.execution_review(vm, _CONFIG).text
        assert "dataset and bench." in text


async def test_empty_state_review_is_disabled_while_its_run_is_in_flight(app):
    gate, calls = asyncio.Event(), []
    async with app.run_test(size=(120, 40)) as pilot:
        screen = app.screen
        screen._sample_bench_client_factory = lambda t: (
            _FirstCellThenGatedCaptureClient(calls, gate)
        )
        await _wait_until(pilot, lambda: bool(screen.query("#evals-review-sample")))
        review = screen.query_one("#evals-review-sample", Button)
        review.press()
        await _wait_until(pilot, lambda: bool(app.screen.query("#confirm-button")))
        app.screen.query_one("#confirm-button", Button).press()
        await _wait_until(pilot, lambda: len(calls) == 1)
        assert all(button.disabled for button in screen.query("#evals-review-sample"))
        gate.set()
        await _wait_until(pilot, lambda: not screen._sample_bench_running)


async def test_empty_state_review_returns_after_a_failed_run(app):
    async with app.run_test(size=(120, 40)) as pilot:
        screen = app.screen
        await _wait_until(pilot, lambda: bool(screen.query("#evals-review-sample")))
        review = screen.query_one("#evals-review-sample", Button)
        screen._show_run_progress(
            screen.query_one("#evals-cancel-bench-run", Button), 0, 0
        )
        assert review.disabled
        screen._settle_run(None, "", screen._selection)
        assert not review.disabled
