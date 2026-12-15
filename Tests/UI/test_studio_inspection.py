"""Exercise saved four-way reports through the mounted Library dialogs."""

import asyncio

import pytest
from textual.widgets import Button, Collapsible, Select, Static
from textual.widgets.select import InvalidSelectValueError

from Tests.UI.pump_probe import until
from Tests.UI.test_studio_ablation import IDS, ROLES, UUID, open_dialog, report, run
from Tests.UI.test_studio_ablation import service as service
from Tests.UI.test_studio_version_compare import (
    StudioApp,
    choose_loaded_option,
    wait_for_text,
)

pytestmark = pytest.mark.asyncio


async def reopen(app, pilot):
    """Wait for the report picker, then reopen the saved optimization."""
    dialog = await open_dialog(app, pilot)
    await choose_loaded_option(app, "#saved-reports", 90)
    await wait_for_text(dialog, "#report", "Optimization #90")
    await pilot.pause()
    return dialog


async def test_reopen_inspects_four_bound_answers_by_keyboard(service):
    def detail(run_id):
        result = run(run_id)
        if run_id == 100:
            result.update(output_state="truncated")
            result["outputs"]["response"] = "[red]" + "x" * 3985 + "\nlast line"
        if run_id == 101:
            result["ablation"]["variant"] = "original"
        if run_id == 102:
            raise PermissionError("private detail")
        if run_id == 103:
            result["scores"]["aggregate_score"] = 0
        return result

    service.get_test_run.side_effect = detail
    app = StudioApp(service)
    async with app.run_test(size=(60, 20)) as pilot:
        dialog = await reopen(app, pilot)
        service.create_ablation.assert_not_called()
        service.get_test_run.assert_not_called()
        assert dialog.query_one("#saved-examples", Collapsible).collapsed
        await wait_for_text(dialog, "#saved-examples-text", "[b]item 1[/b]")
        picker = dialog.query_one("#held-case", Select)
        picker.focus()
        await pilot.press("enter", "down", "enter")
        assert dialog.selection("held-case") == 5
        await wait_for_text(dialog, "#output-original", "Score used the full answer")
        await wait_for_text(dialog, "#output-original", "[red]xxx")
        await wait_for_text(dialog, "#output-original", "last line")
        for role in ROLES:
            await pilot.press("tab")
            target = dialog.query_one(f"#output-{role}", Static)
            assert target.has_focus
            assert "private" not in str(target.content)
            if role != "original":
                assert "Output unavailable" in str(target.content)
                assert "[red]" not in str(target.content)
        await pilot.press("escape")
        assert await until(lambda: bool(app.screen.query("#candidate")), seconds=5)


async def test_slow_answer_cannot_overwrite_another_case_or_survive_reset(service):
    release = asyncio.Event()
    started = asyncio.Event()
    done = asyncio.Event()

    async def delayed(run_id):
        if run_id == 100:
            started.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                await release.wait()
            done.set()
        return run(run_id)

    service.get_test_run.side_effect = delayed
    app = StudioApp(service)
    async with app.run_test() as pilot:
        dialog = await reopen(app, pilot)
        picker = dialog.query_one("#held-case", Select)
        picker.value = 5
        try:
            assert await until(started.is_set, seconds=5)
            picker.value = 6
            await wait_for_text(dialog, "#output-original", "output 104")
        finally:
            release.set()
        assert await until(done.is_set, seconds=5)
        await pilot.pause()
        for i, role in enumerate(ROLES):
            await wait_for_text(dialog, f"#output-{role}", f"output {104 + i}")
        dialog.query_one("#saved-reports", Select).clear()
        await pilot.pause()
        assert not dialog.query_one("#four-way-results").display
        for role in ROLES:
            assert not dialog.query_one(f"#output-{role}", Static).content


@pytest.mark.parametrize("context", ["dismiss", "account"])
async def test_late_answer_after_account_switch_or_dismissal(service, context):
    started = asyncio.Event()
    release = asyncio.Event()

    async def delayed(run_id):
        started.set()
        await release.wait()
        return run(run_id)

    service.get_test_run.side_effect = delayed
    app = StudioApp(service)
    async with app.run_test() as pilot:
        dialog = await reopen(app, pilot)
        output = dialog.query_one("#output-original", Static)
        dialog.query_one("#held-case", Select).value = 5
        try:
            assert await until(started.is_set, seconds=5)
            if context == "account":
                app.account = object()
            else:
                await pilot.press("escape")
        finally:
            release.set()
        assert await until(lambda: app.screen is not dialog, seconds=5)
        await pilot.pause()
        assert "output 100" not in str(output.content)


@pytest.mark.parametrize("prompt_id", IDS)
async def test_choice_rechecks_saved_version_and_selects_it_in_compare(
    service, prompt_id
):
    service.get_prompt_lineage.return_value["data"].extend(
        {
            "id": pid,
            "name": "Experimental",
            "version_number": 1,
            "experiment_uuid": UUID,
            "experiment_variant": role,
            "parent_version_id": parent,
        }
        for pid, role, parent in zip(IDS[2:], ROLES[2:], IDS[:2], strict=True)
    )
    app = StudioApp(service)
    async with app.run_test() as pilot:
        dialog = await reopen(app, pilot)
        assert dialog.selection("chosen-version") is None
        picker = dialog.query_one("#chosen-version", Select)
        picker.value = prompt_id
        dialog.query_one("#use-version", Button).press()
        assert await until(lambda: app.screen is not dialog, seconds=5)
        compare = app.screen
        await wait_for_text(
            compare,
            "#feedback",
            "another version" if prompt_id == 18 else f"#{prompt_id}",
        )
        assert compare.selection("candidate") == prompt_id
        assert compare.selection("baseline") == (None if prompt_id == 18 else 18)
        assert service.get_optimization.await_count == 2
        assert service.get_prompt_lineage.call_args.args[0] == prompt_id
        service.execute_prompt.assert_not_called()
        service.create_ablation.assert_not_called()


@pytest.mark.parametrize(
    "change",
    ["deleted", "stale", "digest", "examples_digest", "role", "project", "invalid"],
)
async def test_changed_detail_refuses_choice(service, change):
    app = StudioApp(service)
    async with app.run_test() as pilot:
        dialog = await reopen(app, pilot)
        fresh = report()
        held = fresh["final_metrics"]["held_out"]
        variants = held["variants"]
        if change == "deleted":
            variants["rewrite_examples"].update(
                available=False, unavailable_reason="unavailable"
            )
        elif change == "stale":
            variants["original"].update(
                available=False, unavailable_reason="source_changed"
            )
        elif change in ("digest", "examples_digest"):
            held[change] = "f" * 64
        elif change == "role":
            variants["rewrite_examples"]["prompt_id"] = 41
            variants["original_examples"]["prompt_id"] = 42
        elif change == "project":
            fresh["project_id"] = 9
        else:
            held.pop("variants")
        service.get_optimization.return_value = fresh
        dialog.query_one("#chosen-version", Select).value = 42
        dialog.query_one("#use-version", Button).press()
        await wait_for_text(dialog, "#feedback", "Refresh")
        assert app.screen is dialog
        assert dialog.chosen_original is None


async def test_unavailable_child_cannot_be_chosen(service):
    held = service.get_optimization.return_value["final_metrics"]["held_out"]
    held["variants"]["rewrite_examples"].update(
        available=False, unavailable_reason="source_changed"
    )
    app = StudioApp(service)
    async with app.run_test() as pilot:
        dialog = await reopen(app, pilot)
        await wait_for_text(dialog, "#report", "source changed")
        with pytest.raises(InvalidSelectValueError):
            dialog.query_one("#chosen-version", Select).value = 42


@pytest.mark.parametrize("manual_refresh", [True, False])
async def test_cancel_once_then_refresh_authoritative_status(service, manual_refresh):
    record = report()
    held = record["final_metrics"]["held_out"]
    held.update(decision_reason="running", recommended_prompt_id=18)
    record.update(status="running", optimized_prompt_id=None)
    service.get_optimization.return_value = record
    release = asyncio.Event()

    async def stop(opt_id):
        await release.wait()
        return {"status": "cancelled"}

    service.cancel_optimization.side_effect = stop
    app = StudioApp(service)
    async with app.run_test() as pilot:
        dialog = await reopen(app, pilot)
        cancel = dialog.query_one("#cancel-experiment", Button)
        cancel.press()
        cancel.press()
        try:
            assert await until(
                lambda: service.cancel_optimization.await_count > 0, seconds=5
            )
            assert cancel.disabled
            if manual_refresh:
                dialog.query_one("#refresh-report", Button).press()
                assert await until(
                    lambda: service.get_optimization.await_count == 2, seconds=5
                )
                await wait_for_text(dialog, "#report", "Optimization #90 · running")
                assert cancel.disabled
            service.cancel_optimization.assert_awaited_once_with(90)
            service.get_optimization.return_value = report()
        finally:
            release.set()
        await wait_for_text(dialog, "#report", "Optimization #90 · completed")
        assert cancel.disabled
        assert service.get_optimization.await_count == 2 + int(manual_refresh)


async def test_missing_run_keeps_failure_reason_without_request(service):
    saved = service.get_optimization.return_value
    held = saved["final_metrics"]["held_out"]
    held.update(
        complete_count=1,
        decision_reason="incomplete_evidence",
        recommended_prompt_id=18,
    )
    saved["optimized_prompt_id"] = 18
    held["rows"][0]["cells"]["original"].update(
        outcome="failed", reason="timeout", score=None, run_id=None
    )
    held["variants"]["original"].update(graded=1, failed=1)
    for variant in held["variants"].values():
        variant.update(
            unchanged=variant["unchanged"] // 2, gained=variant["gained"] // 2
        )
        for measure in variant["usage"].values():
            measure["observed"] //= 2
    app = StudioApp(service)
    async with app.run_test() as pilot:
        dialog = await reopen(app, pilot)
        dialog.query_one("#held-case", Select).value = 5
        await wait_for_text(dialog, "#output-original", "timeout")
        await wait_for_text(dialog, "#output-original", "Output unavailable")
        await wait_for_text(dialog, "#output-rewrite_examples", "output 103")
        assert {call.args[0] for call in service.get_test_run.await_args_list} == {
            101,
            102,
            103,
        }


async def test_late_version_check_cannot_close_refreshed_report(service):
    started = asyncio.Event()
    release = asyncio.Event()

    async def delayed(opt_id):
        if not started.is_set():
            started.set()
            await release.wait()
        return report()

    app = StudioApp(service)
    async with app.run_test() as pilot:
        dialog = await reopen(app, pilot)
        service.get_optimization.side_effect = delayed
        dialog.query_one("#chosen-version", Select).value = 35
        dialog.query_one("#use-version", Button).press()
        try:
            assert await until(started.is_set, seconds=5)
            dialog.query_one("#refresh-report", Button).press()
            assert await until(
                lambda: service.get_optimization.await_count == 3, seconds=5
            )
            await wait_for_text(dialog, "#report", "Optimization #90")
        finally:
            release.set()
        await pilot.pause()
        assert app.screen is dialog and dialog.chosen_original is None
        assert dialog.selection("chosen-version") is None
