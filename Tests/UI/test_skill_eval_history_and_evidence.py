"""Skill evaluation history, visible evidence and cancel-before-dispatch contracts."""

import asyncio
import threading

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Button, Static

from Tests.UI.test_evals_skill_eval_screen import _seed_run_group, _write_skill_dir
from Tests.UI.test_evals_screen import EvalsHarness, _FakeAppInstance
from tldw_chatbook.DB.Evals_DB import EvalsDB
from tldw_chatbook.Evals.skill_eval.models import (
    EvalTarget,
    SkillEvalConfig,
    SkillEvalDepth,
    SkillSubject,
)
from tldw_chatbook.Evals.skill_eval.storage import save_skill_eval_bench
from tldw_chatbook.UI.Evals.evals_state import EvalsViewModel
from tldw_chatbook.UI.Evals.skill_eval_detail import SkillEvalDetail
from tldw_chatbook.UI.Screens import evals_screen


def _bench(db, directory):
    model_id = db.create_model(name="Model", provider="llama_cpp", model_id="model")
    target = EvalTarget(id=model_id, provider="llama_cpp", model_id="model")
    config = SkillEvalConfig(
        name="Bench",
        subject_ref=str(directory),
        subject_kind="directory",
        depth=SkillEvalDepth.STANDARD,
        generator_target_id=model_id,
        judge_target_id=model_id,
    )
    return save_skill_eval_bench(db, config), target


def _subject(directory):
    return SkillSubject(
        name="example",
        description="",
        body="body",
        source_kind="directory",
        source_path=str(directory),
        trust_status="unknown",
        digest="d" * 64,
        line_count=1,
    )


def test_eligible_target_older_than_200_unsupported_targets(tmp_path):
    evals_db = EvalsDB(db_path=str(tmp_path / "models.sqlite"), client_id="test")
    try:
        _, target = _bench(evals_db, "/example")
        with evals_db.connection() as conn:
            conn.execute(
                "UPDATE eval_models SET created_at='2000-01-01' WHERE id=?", (target.id,)
            )
        for i in range(201):
            evals_db.create_model(name=str(i), provider="unsupported", model_id=str(i))
        assert [row["id"] for row in EvalsViewModel(evals_db).skill_eval_targets()] == [
            target.id
        ]
    finally:
        evals_db.close()


def test_previous_report_survives_later_rows_and_uses_group_id_for_ties(tmp_path):
    db = EvalsDB(db_path=str(tmp_path / "runs.sqlite"), client_id="test")
    try:
        bench, model = _bench(db, tmp_path)
        groups = [
            _seed_run_group(db, tmp_path, bench, _subject(tmp_path), model, model, n, 0.5)[
                0
            ]
            for n in (60.0, 70.0, 80.0)
        ]
        with db.connection() as conn:
            for i, group in enumerate(groups):
                conn.execute(
                    "UPDATE eval_runs SET created_at=?,run_group_id=? WHERE run_group_id=?",
                    ("2001-01-01" if i < 2 else "2002-01-01", f"group-{i}", group),
                )
        detail = SkillEvalDetail(EvalsViewModel(db), "group-1")
        assert detail._previous_group_report()["composite"] == 60.0
        assert (
            SkillEvalDetail(EvalsViewModel(db), "group-0")._previous_group_report() is None
        )
        with db.connection() as conn:
            conn.executemany(
                "INSERT INTO eval_runs(id,name,task_id,model_id,run_group_id,created_at,client_id) "
                "VALUES(?,?,?,?,?,'2020-01-01','test')",
                [(str(i), "unreported", bench, model.id, str(i)) for i in range(197)],
            )
        for count in (200, 201, 202):
            assert detail._previous_group_report()["composite"] == 60.0
            db.create_run(f"new {count}", bench, model.id)
    finally:
        db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("total", [12, 1200])
async def test_preview_reads_only_newly_visible_artifact_pages(
    tmp_path, monkeypatch, total
):
    db = EvalsDB(db_path=str(tmp_path / "artifacts.sqlite"), client_id="test")
    try:
        bench, model = _bench(db, tmp_path)
        group, run = _seed_run_group(
            db, tmp_path, bench, _subject(tmp_path), model, model, 72.0, 0.5
        )
        with db.connection() as conn:
            conn.executemany(
                "INSERT INTO eval_results(run_id,sample_id,input_data,metrics,metadata,logprobs,client_id) "
                "VALUES(?,?,'{}','{}','{}','{}','test')",
                [(run, str(i)) for i in range(total)],
            )
        reads = []
        read = db.get_run_results

        def observed(*args, **kwargs):
            result = read(*args, **kwargs)
            reads.append((kwargs.get("offset", 0), len(result)))
            return result

        monkeypatch.setattr(db, "get_run_results", observed)

        class Preview(App):
            def compose(self) -> ComposeResult:
                yield SkillEvalDetail(EvalsViewModel(db), group)

        async with Preview().run_test() as pilot:
            await pilot.pause()
            visible = [str(w.content) for w in pilot.app.query(Static)]
            assert f"artifacts: {total}" in visible
            assert [line.split(" · ")[0] for line in visible if line.startswith("· ")] == [
                f"· {i}" for i in range(12)
            ]
            assert reads == [(0, 12)]
            if total > 12:
                reads.clear()
                pilot.app.query_one("#skill-eval-artifacts-more", Button).press()
                await pilot.pause()
                assert reads == [(12, 24)]
                assert any(
                    str(w.content).startswith("· 35 ·") for w in pilot.app.query(Static)
                )
    finally:
        db.close()


@pytest.mark.asyncio
async def test_preview_paginates_artifacts_across_multiple_runs_in_group(tmp_path):
    db = EvalsDB(db_path=str(tmp_path / "multi_run_artifacts.sqlite"), client_id="test")
    try:
        bench, model = _bench(db, tmp_path)
        group, run_1 = _seed_run_group(
            db, tmp_path, bench, _subject(tmp_path), model, model, 72.0, 0.5
        )
        run_2 = db.create_run("second run", bench, model.id)
        with db.connection() as conn:
            conn.execute(
                "UPDATE eval_runs SET run_group_id=? WHERE id=?", (group, run_2)
            )
            conn.executemany(
                "INSERT INTO eval_results(run_id,sample_id,input_data,metrics,metadata,logprobs,client_id) "
                "VALUES(?,?,'{}','{}','{}','{}','test')",
                [(run_1, f"r1-{i}") for i in range(5)]
                + [(run_2, f"r2-{i}") for i in range(20)],
            )

        class Preview(App):
            def compose(self) -> ComposeResult:
                yield SkillEvalDetail(EvalsViewModel(db), group)

        async with Preview().run_test() as pilot:
            await pilot.pause()
            visible = [
                str(w.content).split(" · ")[0]
                for w in pilot.app.query(Static)
                if str(w.content).startswith("· ")
            ]
            assert visible == [f"· r1-{i}" for i in range(5)] + [
                f"· r2-{i}" for i in range(7)
            ]
            pilot.app.query_one("#skill-eval-artifacts-more", Button).press()
            await pilot.pause()
            visible_after = [
                str(w.content).split(" · ")[0]
                for w in pilot.app.query(Static)
                if str(w.content).startswith("· ")
            ]
            assert visible_after == [f"· r1-{i}" for i in range(5)] + [
                f"· r2-{i}" for i in range(20)
            ]
    finally:
        db.close()


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_cancel_during_directory_snapshot_starts_no_eval(tmp_path, monkeypatch):
    evals_db = EvalsDB(db_path=str(tmp_path / "cancel.sqlite"), client_id="test")
    try:
        evals_app = EvalsHarness(_FakeAppInstance(evals_db))
        directory = _write_skill_dir(tmp_path)
        bench, model = _bench(evals_db, directory)
        loop = asyncio.get_running_loop()
        owner = threading.get_ident()
        entered = asyncio.Event()
        release = threading.Event()
        threads = []
        snapshot = evals_screen.subject_from_directory

        def blocked(path):
            threads.append(threading.get_ident())
            loop.call_soon_threadsafe(entered.set)
            if threads[-1] != owner:
                assert release.wait(10)
            return snapshot(path)

        starts = []
        monkeypatch.setattr(evals_screen, "subject_from_directory", blocked)
        monkeypatch.setattr(
            evals_screen,
            "make_skill_eval_chat",
            lambda *args: (starts.append(True), ["offline"]),
        )
        async with evals_app.run_test() as pilot:
            screen = pilot.app.screen
            screen._skill_eval_bench_id = bench
            screen._skill_eval_depth = SkillEvalDepth.STANDARD
            screen._skill_eval_generator_target_id = screen._skill_eval_judge_target_id = (
                model.id
            )
            job = asyncio.create_task(screen._run_skill_eval_worker())
            try:
                await asyncio.wait_for(entered.wait(), timeout=5)
                assert threads != [owner]
                screen._skill_eval_cancel.cancel()
            finally:
                release.set()
                await asyncio.wait_for(job, timeout=10)
        assert starts == []
        assert evals_db.list_runs(task_id=bench) == []
    finally:
        evals_db.close()
