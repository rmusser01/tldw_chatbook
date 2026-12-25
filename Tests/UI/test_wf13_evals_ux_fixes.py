"""Focused regression tests for Tier 3 · Workflow #13 Evals UX fixes
(F-03, F-04, F-10, F-11, F-16 & F-17).
"""

from __future__ import annotations

import pytest
from textual.containers import VerticalScroll
from textual.widgets import Button, Checkbox, Label, Select, Static

from Tests.UI.test_evals_screen import (
    EvalsHarness,
    _FakeAppInstance,
    _wait_until,
)
from tldw_chatbook.DB.Evals_DB import EvalsDB
from tldw_chatbook.Evals.skill_eval.models import SkillEvalConfig, SkillEvalDepth
from tldw_chatbook.Evals.skill_eval.storage import save_skill_eval_bench
from tldw_chatbook.Evals.word_bench.models import (
    BenchConfig,
    CellError,
    PreflightResult,
    Snippet,
    Target,
)
from tldw_chatbook.Evals.word_bench.storage import (
    create_run_group,
    save_bench,
    save_cell,
)
from tldw_chatbook.UI.Evals.bench_editor import CAPTURE_CONTINUATIONS_LABEL
from tldw_chatbook.UI.Evals.evals_state import EvalsViewModel
from tldw_chatbook.UI.Evals.library_rail import (
    CLASSIC_SUBGROUP_LABEL,
    EVALS_RAIL_SKILL_EVAL_ROW_PREFIX,
    SKILL_EVAL_SUBGROUP_LABEL,
    LibraryRail,
    _run_group_row_label,
)
from tldw_chatbook.UI.Evals.skill_eval_panel import SkillEvalPanel
from tldw_chatbook.UI.Lab_Modules import lab_rail_store
from tldw_chatbook.UI.Screens import evals_screen as evals_screen_mod
from tldw_chatbook.UI.Screens.evals_screen import EvalsScreen
from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus

pytestmark = pytest.mark.bootstrap_profile


@pytest.fixture
def evals_db() -> EvalsDB:
    db = EvalsDB(db_path=":memory:", client_id="wf13-test")
    try:
        yield db
    finally:
        db.close()


class _AllFailingCaptureClient:
    """Simulates an unreachable server: preflight fails and every cell errors."""

    async def preflight(self, target, mode, top_k) -> PreflightResult:
        return PreflightResult(
            state="unreachable",
            k_returned=0,
            canary="missing",
            detail="Connection refused",
        )

    async def capture(self, snippet, target, mode, top_k) -> CellError:
        return CellError(reason="unreachable", detail="Connection refused")


# ---------------------------------------------------------------------------
# F-03: Rescue EvalsScreen at 80x24 (detail width, scrollable SkillEvalPanel,
# non-collapsed target Select, non-clipped continuation checkbox)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f03_narrow_80x24_ephemerally_collapses_inspector_and_gives_detail_usable_width(
    evals_db, monkeypatch
):
    saved_layouts: list = []
    monkeypatch.setattr(lab_rail_store, "save_rail_layout", saved_layouts.append)

    ds_id = evals_db.create_dataset(
        name="loaded-nouns", format="custom", source_path="inline:loaded-nouns"
    )
    model_a = evals_db.create_model(name="llama-a", provider="llama_cpp", model_id="m1")
    model_b = evals_db.create_model(name="llama-b", provider="llama_cpp", model_id="m2")
    bench_id = save_bench(
        evals_db,
        BenchConfig(
            name="loaded-nouns bench",
            prompt_mode="raw",
            top_k=20,
            dataset_id=ds_id,
            target_ids=(model_a,),
        ),
    )
    _ = model_b

    app = EvalsHarness(_FakeAppInstance(evals_db))
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        screen: EvalsScreen = app.screen
        assert screen.has_class("evals-narrow")
        assert screen.query_one("#lab-inspector").display is False
        assert screen.query_one("#lab-inspector-handle").display is True
        assert saved_layouts == [], "narrow auto-collapse must not persist user prefs"

        detail = screen.query_one("#evals-detail-pane")
        assert detail.region.width >= 45, f"detail crushed at 80x24: {detail.region}"

        screen.select(kind="bench", id=bench_id)
        await _wait_until(
            pilot, lambda: bool(screen.query("#evals-bench-add-target"))
        )
        await pilot.pause()

        detail = screen.query_one("#evals-detail-pane")
        assert detail.region.width >= 45, f"detail crushed at 80x24: {detail.region}"

        add_select = screen.query_one("#evals-bench-add-target", Select)
        assert add_select.region.height > 0, add_select.region
        assert add_select.region.width >= 12, add_select.region

        checkbox = screen.query_one("#evals-bench-capture-continuations", Checkbox)
        assert len(CAPTURE_CONTINUATIONS_LABEL) + 4 <= detail.region.width
        assert checkbox.region.width <= detail.region.width

        # Toggling Inspector open while narrow ephemerally collapses the left rail
        # without persisting preferences, and resizing back wide restores both rails.
        screen.toggle_lab_rail("inspector")
        await pilot.pause()
        assert screen.query_one("#lab-inspector").display is True
        assert screen.query_one("#lab-rail").display is False
        assert saved_layouts == []

        await pilot.resize_terminal(140, 40)
        await pilot.pause()
        assert not screen.has_class("evals-narrow")
        assert screen.query_one("#lab-rail").display is True
        assert screen.query_one("#lab-inspector").display is True
        assert saved_layouts == []


@pytest.mark.asyncio
async def test_f03_skill_eval_panel_scrolls_to_reachable_run_button_at_80x24(
    evals_db, monkeypatch
):
    async def _empty_store(_cfg):
        return [], frozenset()

    monkeypatch.setattr(evals_screen_mod, "store_skill_names", _empty_store)
    bench_id = save_skill_eval_bench(
        evals_db,
        SkillEvalConfig(
            name="narrow skill eval",
            subject_ref="csv-cleaner",
            subject_kind="store",
            depth=SkillEvalDepth.STANDARD,
            generator_target_id="",
            judge_target_id="",
        ),
    )

    app = EvalsHarness(_FakeAppInstance(evals_db))
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        screen: EvalsScreen = app.screen
        screen.select(kind="skill_eval_bench", id=bench_id)
        await pilot.pause()

        panel = screen.query_one(SkillEvalPanel)
        scroller = panel.query_one("#skill-eval-panel-scroll", VerticalScroll)
        run_btn = panel.query_one("#skill-eval-run", Button)
        scroller.scroll_to_widget(run_btn, animate=False)
        await pilot.pause()

        detail = screen.query_one("#evals-detail-pane")
        assert run_btn.region.width > 0 and run_btn.region.height > 0
        assert detail.region.contains_region(run_btn.region), (
            f"#skill-eval-run {run_btn.region} not reachable inside {detail.region}"
        )


# ---------------------------------------------------------------------------
# F-04: Honest local llama.cpp target scope & optional datasets chip
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f04_bench_editor_clarifies_llama_cpp_scope_and_surfaces_missing_datasets(
    evals_db, monkeypatch
):
    monkeypatch.setattr(evals_screen_mod, "_hf_datasets_available", lambda: False)
    ds_id = evals_db.create_dataset(
        name="scope-ds", format="custom", source_path="inline:scope-ds"
    )
    bench_id = save_bench(
        evals_db,
        BenchConfig(
            name="scope bench",
            prompt_mode="raw",
            top_k=10,
            dataset_id=ds_id,
            target_ids=(),
        ),
    )

    app = EvalsHarness(_FakeAppInstance(evals_db))
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        screen: EvalsScreen = app.screen

        chip = screen.query_one("#lab-status-chip-datasets", Static)
        assert "not installed" in str(chip.renderable).lower()

        screen.select(kind="bench", id=bench_id)
        await pilot.pause()

        heading = str(screen.query_one("#evals-bench-targets-heading", Static).renderable)
        hint = str(screen.query_one("#evals-bench-target-scope-hint", Static).renderable)
        assert "llama.cpp" in heading.lower()
        assert "F2 Lab ▸ Models" in hint
        assert "F4 Settings ▸ Providers & Models" in hint


# ---------------------------------------------------------------------------
# F-10: Leaving ResultsGrid restores Lab footer shortcuts
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f10_leaving_results_grid_restores_lab_footer_shortcuts(evals_db):
    ds_id = evals_db.create_dataset(
        name="grid-ds",
        format="custom",
        source_path="inline:grid-ds",
        metadata={"samples": [{"text": "The cat sat", "group": "a"}], "sample_count": 1},
    )
    t_id = evals_db.create_model(name="base", provider="llama_cpp", model_id="m")
    config = BenchConfig(
        name="grid bench",
        prompt_mode="raw",
        top_k=5,
        dataset_id=ds_id,
        target_ids=(t_id,),
    )
    bench_id = save_bench(evals_db, config)
    snippet = Snippet(id="s0", text="The cat sat", group="a")
    group_id, run_ids = create_run_group(
        evals_db,
        bench_id,
        config,
        [Target(id=t_id, name="base", provider="llama_cpp", model_id="m")],
        [snippet],
        preflight={
            t_id: PreflightResult(state="ready", k_returned=5, canary="normal")
        },
    )
    save_cell(evals_db, run_ids[t_id], snippet, CellError(reason="unreachable", detail="down"))

    app = EvalsHarness(_FakeAppInstance(evals_db))
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen: EvalsScreen = app.screen
        footer = screen.query_one(AppFooterStatus)
        assert "Move mode focus" in footer.shortcut_text

        screen.select(kind="run_group", id=group_id)
        await pilot.pause()
        # Grid shortcuts take over while focused on ResultsGrid.
        assert any(a.key == "l" for a in footer._context_actions)

        # Leave run_group back to bench -> Lab shortcuts MUST return.
        screen.select(kind="bench", id=bench_id)
        await pilot.pause()
        assert "Move mode focus" in footer.shortcut_text
        assert "Go" in footer.shortcut_text
        assert not any(a.key == "l" for a in footer._context_actions)


# ---------------------------------------------------------------------------
# F-11: Skill Eval rail grouping, picker labels, & disabled Run guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f11_skill_eval_rail_grouping_picker_labels_and_run_guard(
    evals_db, monkeypatch
):
    async def _empty_store(_cfg):
        return [], frozenset()

    monkeypatch.setattr(evals_screen_mod, "store_skill_names", _empty_store)
    skill_id = save_skill_eval_bench(
        evals_db,
        SkillEvalConfig(
            name="my skill bench",
            subject_ref="",
            subject_kind="store",
            depth=SkillEvalDepth.STANDARD,
            generator_target_id="",
            judge_target_id="",
        ),
    )
    classic_id = evals_db.create_task(
        name="legacy classic",
        description="",
        task_type="logprob",
        config_format="custom",
        config_data={},
    )
    gen_id = evals_db.create_model(name="gen", provider="llama_cpp", model_id="m1")
    jud_id = evals_db.create_model(name="jud", provider="llama_cpp", model_id="m2")

    vm = EvalsViewModel(evals_db)
    assert skill_id not in [row["id"] for row in vm.classic_tasks()]
    assert classic_id in [row["id"] for row in vm.classic_tasks()]
    assert [row["id"] for row in vm.skill_eval_benches()] == [skill_id]

    app = EvalsHarness(_FakeAppInstance(evals_db))
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen: EvalsScreen = app.screen
        rail = screen.query_one(LibraryRail)

        separators = [
            str(s.renderable) for s in rail.query(".evals-rail-classic-separator")
        ]
        assert SKILL_EVAL_SUBGROUP_LABEL in separators
        assert CLASSIC_SUBGROUP_LABEL in separators

        skill_row = rail.query_one(f"#{EVALS_RAIL_SKILL_EVAL_ROW_PREFIX}0", Button)
        assert "my skill bench" in str(skill_row.label)

        screen.select(kind="skill_eval_bench", id=skill_id)
        await pilot.pause()

        panel = screen.query_one(SkillEvalPanel)
        assert str(panel.query_one("#skill-eval-depth-label", Label).renderable) == "Depth"
        assert (
            str(panel.query_one("#skill-eval-generator-label", Label).renderable)
            == "Generator model"
        )
        assert (
            str(panel.query_one("#skill-eval-judge-label", Label).renderable)
            == "Judge model"
        )

        run_btn = panel.query_one("#skill-eval-run", Button)
        assert run_btn.disabled is True
        hint = panel.query_one("#skill-eval-readiness-hint", Static)
        assert hint.display is True

        panel.set_subject("csv-cleaner", "store")
        panel.query_one("#skill-eval-generator", Select).value = gen_id
        panel.query_one("#skill-eval-judge", Select).value = jud_id
        await pilot.pause()

        assert run_btn.disabled is False
        assert hint.display is False


# ---------------------------------------------------------------------------
# F-16 & F-17: All-failed warning + ✗ glyph, wrapped status, initial focus
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f16_all_failed_sample_run_warns_and_uses_cross_glyph(evals_db):
    app = EvalsHarness(
        _FakeAppInstance(
            evals_db,
            app_config={
                "api_settings": {
                    "llama_cpp": {
                        "api_url": "http://127.0.0.1:8080",
                        "model": "m",
                    }
                }
            },
        )
    )
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen: EvalsScreen = app.screen
        screen._sample_bench_client_factory = lambda _t: _AllFailingCaptureClient()

        await pilot.click("#evals-create-sample-bench")
        await _wait_until(pilot, lambda: not screen._sample_bench_running)
        await _wait_until(pilot, lambda: bool(app.app_instance.notifications))
        await pilot.pause()

        message, severity = app.app_instance.notifications[-1]
        assert severity == "warning", (message, severity)
        assert "all 4 cells failed" in message
        assert "server unreachable" in message

        groups = screen._view_model.run_groups()
        assert len(groups) == 1
        assert groups[0]["all_cells_failed"] is True
        label = _run_group_row_label(groups[0])
        assert label.startswith("✗ ")
        assert "✓✗" not in label


@pytest.mark.asyncio
async def test_f17_primary_action_status_wraps_at_120x40_and_initial_focus_leaves_nav_home(
    evals_db,
):
    ds_id = evals_db.create_dataset(
        name="wrap-ds", format="custom", source_path="inline:wrap-ds"
    )
    bench_id = save_bench(
        evals_db,
        BenchConfig(
            name="loaded-nouns (sample) long bench name",
            prompt_mode="raw",
            top_k=20,
            dataset_id=ds_id,
            target_ids=(),
        ),
    )

    app = EvalsHarness(_FakeAppInstance(evals_db))
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.pause()
        screen: EvalsScreen = app.screen
        assert app.focused is not None
        assert app.focused.id != "nav-home"
        assert any(
            getattr(node, "id", None) == "lab-rail"
            for node in app.focused.ancestors_with_self
        )

        screen.select(kind="bench", id=bench_id)
        await pilot.pause()

        status = screen.query_one("#evals-primary-action-status", Static)
        inspector = screen.query_one("#lab-inspector")
        assert status.region.width <= inspector.region.width
        assert status.region.height >= 2, (
            f"long Blocked status should wrap cleanly at 120x40: {status.region}"
        )
        strips = [
            "".join(seg.text for seg in screen._compositor.render_strips()[y])
            for y in range(status.region.y, status.region.bottom)
        ]
        rendered = " ".join(strips)
        assert "Blocked" in rendered, f"Blocked clipped in {rendered!r}"
