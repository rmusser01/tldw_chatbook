"""Drive saved-version ablations through the actual Library modal stack."""

import asyncio
from copy import deepcopy
from unittest.mock import AsyncMock

import pytest
from textual.widgets import Button, Checkbox, Input, Select, SelectionList, Static

from Tests.UI.pump_probe import until
from Tests.UI.test_studio_version_compare import (
    StudioApp,
    choose_versions,
    studio_service,
    wait_for_text,
)

ROLES = ("original", "rewrite", "original_examples", "rewrite_examples")
IDS = (18, 35, 41, 42)
UUID = "341d86d2-419f-4a3b-a9cb-c165fd7090d1"
MODEL = {
    "provider": "local",
    "model": "mock",
    "parameters": {"temperature": 0.7, "max_tokens": 1000},
}


def preview():
    return {
        "protocol": "studio_ablation_v1",
        "initial_prompt_id": 18,
        "rewrite_prompt_id": 35,
        "raw_count": 6,
        "eligible_count": 6,
        "target_metric": "aggregate_score",
        "model_config": deepcopy(MODEL),
        "max_examples": 3,
        "training_ids": [1, 2, 3, 4],
        "training_count": 4,
        "held_out_ids": [5, 6],
        "held_out_count": 2,
        "example_ids": [1, 2, 3],
        "examples": [
            {
                "source_case_id": i,
                "source_task_digests": ["c" * 64, "d" * 64],
                "inputs": {"q": f"[b]item {i}[/b]"},
                "outputs": {"response": f"private answer {i}"},
            }
            for i in (1, 2, 3)
        ],
        "aliases": {},
        "exclusions": [],
        "skipped_training": [{"case_id": 4, "reason": "example_limit"}],
        "evaluation_count": 8,
        "ready": True,
        "reason": None,
        "digest": "a" * 64,
        "examples_digest": "b" * 64,
    }


def report():
    rows = [
        {
            "case_id": case,
            "grader": "exact_response",
            "cells": {
                role: {
                    "outcome": "graded",
                    "score": int(role == "rewrite_examples"),
                    "run_id": 100 + 4 * i + j,
                    "reason": None,
                }
                for j, role in enumerate(ROLES)
            },
        }
        for i, case in enumerate((5, 6))
    ]
    variants = {
        role: {
            "prompt_id": pid,
            "source_prompt_id": IDS[i % 2],
            "graded": 2,
            "failed": 0,
            "not_run": 0,
            "gained": 2 if i == 3 else 0,
            "regressed": 0,
            "unchanged": 0 if i == 3 else 2,
            "mean": float(i == 3),
            "available": True,
            "unavailable_reason": None,
            "usage": {
                "input_tokens": {"observed": 2, "mean": 0},
                "latency_ms": {"observed": 2, "mean": 15},
                "cost": {"observed": 0, "mean": None, "currency": None},
            },
        }
        for i, (role, pid) in enumerate(zip(ROLES, IDS, strict=True))
    }
    held = {
        **preview(),
        "rows": rows,
        "complete_count": 2,
        "variants": variants,
        "contrasts": {
            "rewrite_without_examples": 0,
            "rewrite_with_examples": 1,
            "examples_on_original": 0,
            "examples_on_rewrite": 1,
            "combined": 1,
            "interaction": 1,
        },
        "recommended_prompt_id": 42,
        "decision_reason": "variant_improved",
    }
    return {
        "id": 90,
        "uuid": UUID,
        "project_id": 8,
        "initial_prompt_id": 18,
        "status": "completed",
        "optimized_prompt_id": 42,
        "final_metrics": {"held_out": held},
    }


def run(run_id):
    idx = (run_id - 100) % 4
    case = 5 + (run_id - 100) // 4
    return {
        "id": run_id,
        "project_id": 8,
        "prompt_id": IDS[idx],
        "test_case_id": case,
        "outputs": {"response": f"[red]output {run_id}[/red]\nnext line"},
        "scores": {"aggregate_score": int(idx == 3)},
        "output_state": "complete",
        "output_limit": 4000,
        "ablation": {
            "optimization_uuid": UUID,
            "protocol": "studio_ablation_v1",
            "variant": ROLES[idx],
            "case_id": case,
            "prompt_id": IDS[idx],
            "preview_digest": "a" * 64,
        },
    }


def receipt(protocol="studio_ablation_v1"):
    return {
        "optimization": {
            "id": 90,
            "project_id": 8,
            "initial_prompt_id": 18,
            "test_case_ids": [1, 2, 3, 4, 5, 6],
            "approval": {
                "rewrite_prompt_id": 35,
                "preview_digest": "a" * 64,
                "approved_examples_digest": "b" * 64,
            },
            "optimization_config": {
                "optimizer_type": "bootstrap",
                "model_config": deepcopy(MODEL),
                "max_examples": 3,
                "target_metric": "aggregate_score",
            },
            "final_metrics": {"held_out": {"protocol": protocol}},
        },
        "job_id": "job-one",
    }


@pytest.fixture
def service(tmp_path, monkeypatch):
    from tldw_chatbook.Utils import paths

    monkeypatch.setattr(paths, "get_user_data_dir", lambda: tmp_path)
    svc = studio_service()
    svc.ablation_account = AsyncMock(return_value=("https://studio.invalid", 7))
    svc.preview_ablation = AsyncMock(return_value=preview())
    svc.create_ablation = AsyncMock(return_value=receipt())
    svc.list_test_cases.return_value = {
        "data": [{"id": i, "name": f"Case {i}"} for i in range(1, 7)]
    }
    svc.list_optimizations = AsyncMock(
        return_value={
            "data": [
                {
                    "id": 90,
                    "optimizer_type": "bootstrap",
                    "name": "Four",
                    "status": "completed",
                }
            ]
        }
    )
    svc.get_optimization = AsyncMock(return_value=report())
    svc.get_test_run = AsyncMock(side_effect=run)
    svc.cancel_optimization = AsyncMock()
    return svc


async def open_dialog(app, pilot):
    await choose_versions(app, pilot)
    app.screen.query_one("#compare-examples", Button).press()
    assert await until(
        lambda: (
            bool(app.screen.query("#cases"))
            and len(app.screen.query_one("#cases", SelectionList).selected) == 6
        ),
        seconds=5,
    )
    await pilot.pause()
    return app.screen


async def approve(screen):
    screen.query_one("#preview", Button).press()
    await wait_for_text(screen, "#split", "8 evaluations")
    assert screen.query_one("#launch", Button).disabled
    screen.query_one("#approve-examples", Checkbox).value = True
    assert await until(
        lambda: not screen.query_one("#launch", Button).disabled, seconds=5
    )


@pytest.mark.parametrize("width,height", [(60, 20), (170, 48)])
@pytest.mark.asyncio
async def test_review_then_launch(service, width, height):
    app = StudioApp(service)
    async with app.run_test(size=(width, height)) as pilot:
        app.set_class(width >= 160, "-wide-viewport")
        dialog = await open_dialog(app, pilot)
        await approve(dialog)
        service.create_ablation.assert_not_called()
        request = service.preview_ablation.call_args.args[0]
        assert (request["initial_prompt_id"], request["rewrite_prompt_id"]) == (18, 35)
        await wait_for_text(dialog, "#examples", "private answer 3")
        dialog.query_one("#launch", Button).press()
        await wait_for_text(dialog, "#report", "Very limited evidence")
        summary = dialog.query_one("#report", Static)
        assert ("Version       " in str(summary.content)) == (width >= 160)
        if width >= 160:
            assert summary.content_size.width >= 110
        sent = service.create_ablation.call_args.args[0]
        assert (
            sent["approved_examples_digest"] == "b" * 64
            and sent["preview_digest"] == "a" * 64
        )
        assert service.create_ablation.call_count == 1
        dialog.query_one("#held-case", Select).value = 5
        for i, role in enumerate(ROLES):
            await wait_for_text(
                dialog, f"#output-{role}", f"[red]output {100 + i}[/red]"
            )
        await pilot.press("escape")
        assert await until(lambda: bool(app.screen.query("#candidate")), seconds=5)


def test_evidence_and_direction():
    from tldw_chatbook.Widgets.Library.studio_ablation import (
        evidence_label,
        interaction_text,
        ablation_report_text,
    )

    assert [evidence_label(i) for i in (0, 1, 2, 4, 5, 19, 20)] == [
        "No complete cases"
    ] + ["Very limited evidence"] * 3 + ["Limited evidence"] * 2 + [
        "Larger evaluation sample"
    ]
    assert "10 points smaller" in interaction_text(0.2, 0.1)
    assert "larger" in interaction_text(0.1, 0.2)
    assert "same" in interaction_text(-0.1, -0.1)
    assert "decrease was 10 points smaller" in interaction_text(-0.2, -0.1)
    assert "reversed" in interaction_text(0.1, -0.2)
    text, cases = ablation_report_text(report())
    assert "2 of 2" in text and "0 tokens" in text and "Unavailable" in text
    assert [i for _, i in cases] == [5, 6]


def test_private_store_is_scoped_and_minimal(tmp_path, monkeypatch):
    from tldw_chatbook.Widgets.Library.studio_pending import PendingStore
    from tldw_chatbook.Utils import paths

    monkeypatch.setattr(paths, "get_user_data_dir", lambda: tmp_path)
    receipt = {
        "project_id": 8,
        "initial_prompt_id": 18,
        "rewrite_prompt_id": 35,
        "test_case_ids": [1, 2, 3, 4, 5, 6],
        "target_metric": "aggregate_score",
        "max_examples": 3,
        "model_config": MODEL,
        "preview_digest": "a" * 64,
        "approved_examples_digest": "b" * 64,
    }
    store = PendingStore("https://studio.invalid", 7, 8)
    assert store.read() is None
    store.save(receipt, UUID)
    assert store.read().request == receipt
    for other in (
        ("https://studio.invalid", 8, 8),
        ("https://another.invalid", 7, 8),
        ("https://studio.invalid", 7, 9),
    ):
        assert PendingStore(*other).read() is None
    with pytest.raises((OSError, ValueError)):
        store.save(receipt, "9cf14019-5f58-4d42-a016-54fb881a05e7")
    import portalocker
    from tldw_chatbook.Utils.private_paths import open_private_lock_stream

    with open_private_lock_stream(store.path.with_suffix(".lock")) as locked:
        portalocker.lock(
            locked, portalocker.LockFlags.EXCLUSIVE | portalocker.LockFlags.NON_BLOCKING
        )
        with pytest.raises(OSError):
            store.clear(UUID)
        with pytest.raises(OSError):
            store.save(receipt, UUID, 90)
    assert store.read().key == UUID
    store.clear(UUID)
    assert store.read() is None
    with pytest.raises(ValueError):
        store.save({**receipt, "answers": ["private answer"]}, UUID)
    assert store.read() is None


class LaunchFailure(Exception):
    def __init__(self, body):
        self.response_data = body


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        ["unconfirmed"],
        "connection lost",
        {"detail": {"code": "dispatch_pending", "optimization_id": 90}},
    ],
)
async def test_retry_survives_edits_restart_and_other_accounts(service, tmp_path, body):
    service.create_ablation.side_effect = [
        LaunchFailure(body),
        receipt(),
    ]
    app = StudioApp(service)
    async with app.run_test(size=(60, 20)) as pilot:
        dialog = await open_dialog(app, pilot)
        await approve(dialog)
        dialog.query_one("#launch", Button).press()
        await wait_for_text(dialog, "#feedback", "Retry same job")
        dialog.query_one("#score-model", Input).value = "other"
        await pilot.pause()
        assert (
            dialog.query_one("#launch", Button).disabled
            and not dialog.query_one("#approve-examples", Checkbox).value
        )
        assert dialog.query_one("#retry-same", Button).display
        assert service.create_ablation.call_count == 1
    files = list((tmp_path / "studio-pending").glob("*.json"))
    assert (
        len(files) == 1
        and "private answer" not in files[0].read_text()
        and "studio.invalid" not in files[0].read_text()
    )
    service.ablation_account.return_value = ("https://studio.invalid", 8)
    app = StudioApp(service)
    async with app.run_test() as pilot:
        dialog = await open_dialog(app, pilot)
        assert not dialog.query_one("#retry-same", Button).display
    service.ablation_account.return_value = ("https://studio.invalid", 7)
    app = StudioApp(service)
    async with app.run_test() as pilot:
        dialog = await open_dialog(app, pilot)
        assert await until(
            lambda: dialog.query_one("#retry-same", Button).display, seconds=5
        )
        assert service.create_ablation.call_count == 1
        dialog.query_one("#retry-same", Button).press()
        await wait_for_text(dialog, "#feedback", "Optimization #90")
        assert service.create_ablation.call_count == 2
        assert (
            service.create_ablation.call_args_list[0]
            == service.create_ablation.call_args_list[1]
        )
        assert not files[0].exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("validation", [True, False])
async def test_changed_settings_and_stale_launch_require_new_approval(
    service, validation
):
    from tldw_chatbook.tldw_api.exceptions import APIRequestError

    app = StudioApp(service)
    async with app.run_test() as pilot:
        dialog = await open_dialog(app, pilot)
        await approve(dialog)
        dialog.query_one("#example-limit", Input).value = "2"
        await pilot.pause()
        assert not dialog.query_one("#approve-examples", Checkbox).value
        assert dialog.query_one("#launch", Button).disabled
        dialog.query_one("#example-limit", Input).value = "3"
        await pilot.pause()
        await approve(dialog)
        service.create_ablation.side_effect = (
            APIRequestError(
                "refused", response_data={"detail": [{"type": "value_error"}]}
            )
            if validation
            else LaunchFailure({"detail": {"code": "preview_changed"}})
        )
        dialog.query_one("#launch", Button).press()
        await wait_for_text(dialog, "#feedback", "Preview again")
        assert (
            dialog.query_one("#launch", Button).disabled
            and not dialog.query_one("#retry-same", Button).display
        )


@pytest.mark.asyncio
async def test_storage_failure_never_launches(service, monkeypatch):
    from tldw_chatbook.Widgets.Library.studio_pending import PendingStore

    def denied(*args, **kwargs):
        raise OSError("read only")

    monkeypatch.setattr(PendingStore, "save", denied)
    app = StudioApp(service)
    async with app.run_test() as pilot:
        dialog = await open_dialog(app, pilot)
        await approve(dialog)
        dialog.query_one("#launch", Button).press()
        await wait_for_text(dialog, "#feedback", "storage")
        service.create_ablation.assert_not_called()


@pytest.mark.asyncio
async def test_discard_requires_warning_and_new_preview(service, tmp_path):
    service.create_ablation.side_effect = TimeoutError()
    app = StudioApp(service)
    async with app.run_test() as pilot:
        dialog = await open_dialog(app, pilot)
        await approve(dialog)
        dialog.query_one("#launch", Button).press()
        await wait_for_text(dialog, "#feedback", "Retry same job")
        discard = dialog.query_one("#discard-request", Button)
        discard.press()
        await wait_for_text(dialog, "#feedback", "duplicate charges")
        assert list((tmp_path / "studio-pending").glob("*.json"))
        await pilot.pause()
        assert await until(lambda: not discard.has_class("-active"), seconds=2)
        discard.focus()
        await pilot.press("enter")
        await wait_for_text(dialog, "#feedback", "discarded")
        assert not list((tmp_path / "studio-pending").glob("*.json"))
        assert dialog.query_one("#launch", Button).disabled and not discard.display
        service.create_ablation.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "patch",
    [
        {"protocol": "bootstrap_holdout_v1"},
        {"rewrite_prompt_id": 33},
        {"examples_digest": None},
    ],
)
async def test_reject_unverified_preview_without_fallback(service, patch):
    service.preview_ablation.return_value.update(patch)
    app = StudioApp(service)
    async with app.run_test() as pilot:
        dialog = await open_dialog(app, pilot)
        dialog.query_one("#preview", Button).press()
        await wait_for_text(dialog, "#feedback", "preview unavailable")
        assert dialog.query_one("#launch", Button).disabled
        assert dialog.query_one("#approve-examples", Checkbox).disabled
        assert not dialog.query_one("#examples", Static).content
        service.create_ablation.assert_not_called()


@pytest.mark.asyncio
async def test_late_preview_cannot_restore_approval_after_round_trip_edit(service):
    started, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def delayed(*args):
        started.set()
        await release.wait()
        finished.set()
        return preview()

    service.preview_ablation.side_effect = delayed
    app = StudioApp(service)
    async with app.run_test() as pilot:
        dialog = await open_dialog(app, pilot)
        dialog.query_one("#preview", Button).press()
        await asyncio.wait_for(started.wait(), timeout=4)
        model = dialog.query_one("#score-model", Input)
        model.value = "other"
        await pilot.pause()
        model.value = "mock"
        await pilot.pause()
        release.set()
        await asyncio.wait_for(finished.wait(), timeout=4)
        await pilot.pause()
        assert dialog.query_one("#approve-examples", Checkbox).disabled
        assert not dialog.query_one("#examples", Static).content
        assert "Checking" not in str(dialog.query_one("#feedback", Static).content)


@pytest.mark.asyncio
async def test_edit_during_identity_check_does_not_submit_stale_approval(
    service, tmp_path
):
    release = asyncio.Event()

    async def delayed():
        await release.wait()
        return ("https://studio.invalid", 7)

    app = StudioApp(service)
    async with app.run_test() as pilot:
        dialog = await open_dialog(app, pilot)
        await approve(dialog)
        service.ablation_account.side_effect = delayed
        dialog.query_one("#launch", Button).press()
        assert await until(lambda: service.ablation_account.await_count == 2, seconds=4)
        dialog.query_one("#score-model", Input).value = "new"
        await pilot.pause()
        release.set()
        assert await until(lambda: not dialog.experiment.busy, seconds=4)
        service.create_ablation.assert_not_called()
        assert not list((tmp_path / "studio-pending").glob("*.json"))
        assert dialog.query_one("#launch", Button).disabled


@pytest.mark.asyncio
async def test_next_preview_reopens_examples_and_explains_cancellation(service):
    from textual.widgets import Collapsible

    app = StudioApp(service)
    async with app.run_test() as pilot:
        dialog = await open_dialog(app, pilot)
        panel = dialog.query_one("#example-review", Collapsible)
        panel.collapsed = True
        await approve(dialog)
        assert not panel.collapsed
        assert "cancel" in str(dialog.query_one("#split", Static).content)


@pytest.mark.asyncio
async def test_confirmed_id_survives_local_cleanup_error(service, monkeypatch):
    from tldw_chatbook.Widgets.Library.studio_pending import PendingStore

    def denied(*args):
        raise OSError("readonly")

    monkeypatch.setattr(PendingStore, "clear", denied)
    app = StudioApp(service)
    async with app.run_test() as pilot:
        dialog = await open_dialog(app, pilot)
        await approve(dialog)
        dialog.query_one("#launch", Button).press()
        await wait_for_text(dialog, "#feedback", "Optimization #90")
        assert "storage" in str(dialog.query_one("#feedback", Static).content)
        assert dialog.query_one("#launch", Button).disabled
        service.create_ablation.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mismatch",
    ["protocol", "cases", "rewrite", "preview", "examples", "model", "limit"],
)
async def test_wrong_receipt_on_create_keeps_recovery_key(service, mismatch):
    opt = service.create_ablation.return_value["optimization"]
    if mismatch == "protocol":
        opt["final_metrics"]["held_out"]["protocol"] = "bootstrap_holdout_v1"
    elif mismatch == "cases":
        opt["test_case_ids"][-1] = 99
    elif mismatch == "rewrite":
        opt["approval"]["rewrite_prompt_id"] = 99
    elif mismatch == "preview":
        opt["approval"]["preview_digest"] = "d" * 64
    elif mismatch == "examples":
        opt["approval"]["approved_examples_digest"] = "d" * 64
    elif mismatch == "model":
        opt["optimization_config"]["model_config"]["model"] = "other"
    else:
        opt["optimization_config"]["max_examples"] = 1
    app = StudioApp(service)
    async with app.run_test() as pilot:
        dialog = await open_dialog(app, pilot)
        await approve(dialog)
        dialog.query_one("#launch", Button).press()
        await wait_for_text(dialog, "#feedback", "Retry same job")
        assert dialog.query_one("#retry-same", Button).display
        service.get_optimization.assert_not_called()


def test_partial_coverage_and_usage_do_not_change_recommendations():
    from tldw_chatbook.Widgets.Library.studio_ablation import ablation_report_text

    data = report()
    held = data["final_metrics"]["held_out"]
    before, _ = ablation_report_text(data)
    held["variants"]["rewrite_examples"]["usage"]["cost"] = {
        "mean": 0.0,
        "observed": 1,
        "currency": "USD",
    }
    after, _ = ablation_report_text(data)
    assert (
        "Recommended #42" in before
        and "Recommended #42" in after
        and "0 USD (1)" in after
    )
    held.update(
        complete_count=1,
        recommended_prompt_id=18,
        decision_reason="incomplete_coverage",
    )
    partial, _ = ablation_report_text(data)
    assert (
        "1 of 2" in partial
        and "Provisional" in partial
        and "Recommended #18" in partial
    )
    held["complete_count"] = 0
    for variant in held["variants"].values():
        variant["mean"] = None
    empty, _ = ablation_report_text(data)
    assert (
        "No complete cases" in empty
        and "Interaction" not in empty
        and "Examples left" not in empty
    )


@pytest.mark.asyncio
async def test_offline_reopen_rechecks_recovery_without_resubmission(service):
    service.create_ablation.side_effect = TimeoutError()
    app = StudioApp(service)
    async with app.run_test() as pilot:
        dialog = await open_dialog(app, pilot)
        await approve(dialog)
        dialog.query_one("#launch", Button).press()
        await wait_for_text(dialog, "#feedback", "Retry same job")
    service.ablation_account.side_effect = ConnectionError()
    app = StudioApp(service)
    async with app.run_test() as pilot:
        dialog = await open_dialog(app, pilot)
        await wait_for_text(dialog, "#feedback", "Connect to the server")
        assert dialog.query_one("#launch", Button).disabled
        service.ablation_account.side_effect = None
        dialog.query_one("#check-recovery", Button).press()
        assert await until(
            lambda: dialog.query_one("#retry-same", Button).display, seconds=4
        )
        assert "Connect to the server" not in str(
            dialog.query_one("#feedback", Static).content
        )
        service.create_ablation.assert_awaited_once()


@pytest.mark.asyncio
async def test_paired_and_four_way_reports_can_switch_in_both_modes(service):
    from Tests.UI.test_studio_version_compare import choose_loaded_option

    service.list_optimizations.return_value["data"].append(
        {"id": 91, "optimizer_type": "bootstrap", "name": "Pair", "status": "completed"}
    )
    paired = {
        "id": 91,
        "project_id": 8,
        "status": "completed",
        "final_metrics": {
            "held_out": {
                "protocol": "bootstrap_holdout_v1",
                "eligible_count": 6,
                "held_out_count": 2,
                "graded_pair_count": 2,
                "gained": 1,
                "regressed": 0,
                "unchanged": 1,
                "incomplete": 0,
                "failed_side_count": 0,
                "not_run_side_count": 0,
            }
        },
    }
    service.get_optimization.side_effect = lambda oid: report() if oid == 90 else paired
    app = StudioApp(service)
    async with app.run_test() as pilot:
        dialog = await open_dialog(app, pilot)
        for mode in ("four", "paired"):
            if mode == "paired":
                await pilot.press("escape")
                app.screen.query_one("#score", Button).press()
                assert await until(
                    lambda: bool(app.screen.query("#saved-reports")), seconds=4
                )
                dialog = app.screen
                assert not dialog.query("#approve-examples")
            await choose_loaded_option(app, "#saved-reports", 90)
            await wait_for_text(dialog, "#report", "Very limited evidence")
            assert dialog.query_one("#four-way-results").display
            await choose_loaded_option(app, "#saved-reports", 91)
            await wait_for_text(dialog, "#report", "2 of 2 pairs graded")
            assert not dialog.query_one("#four-way-results").display
        service.create_ablation.assert_not_called()


@pytest.mark.asyncio
async def test_accepted_report_stays_selected_when_list_refresh_fails(service):
    from Tests.UI.test_studio_version_compare import choose_loaded_option

    service.list_optimizations.return_value["data"][0]["id"] = 91
    service.get_optimization.side_effect = lambda oid: {**report(), "id": oid}
    app = StudioApp(service)
    async with app.run_test() as pilot:
        dialog = await open_dialog(app, pilot)
        await choose_loaded_option(app, "#saved-reports", 91)
        await wait_for_text(dialog, "#report", "Optimization #91")
        service.list_optimizations.side_effect = ConnectionError()
        await approve(dialog)
        dialog.query_one("#launch", Button).press()
        await wait_for_text(dialog, "#report", "Optimization #90")
        await pilot.pause()
        assert dialog.selection("saved-reports") == 90
        assert "Optimization #90" in str(dialog.query_one("#feedback", Static).content)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "patch", [{"status": None}, {"status": "running"}, {"initial_prompt_id": 71}]
)
async def test_malformed_report_cannot_show_a_winner_or_enable_inspection(
    service, patch
):
    from Tests.UI.test_studio_version_compare import choose_loaded_option

    service.get_optimization.return_value.update(patch)
    app = StudioApp(service)
    async with app.run_test() as pilot:
        dialog = await open_dialog(app, pilot)
        await choose_loaded_option(app, "#saved-reports", 90)
        assert await until(
            lambda: (
                "Optimization #90" in str(dialog.query_one("#report", Static).content)
                or "verified comparison"
                in str(dialog.query_one("#report", Static).content)
            ),
            seconds=3,
        )
        assert "verified comparison" in str(dialog.query_one("#report", Static).content)
        assert not dialog.query_one("#four-way-results").display
        assert not dialog.four_way


def test_equal_gains_do_not_report_roundoff_as_a_difference():
    from tldw_chatbook.Widgets.Library.studio_ablation import ablation_report_text

    data = report()
    held = data["final_metrics"]["held_out"]
    left, right = 2 / 5 - 1 / 5, 4 / 5 - 3 / 5
    held["contrasts"].update(
        examples_on_original=left, examples_on_rewrite=right, interaction=right - left
    )
    text, _ = ablation_report_text(data)
    assert "The effect was the same" in text
    assert "Interaction · +0 pp" in text
    assert held["contrasts"]["interaction"] != 0


def test_blocked_held_out_example_names_the_variant():
    from tldw_chatbook.Widgets.Library.studio_ablation import preview_summary

    data = preview()
    data.update(ready=False, reason="prompt_length_limit", evaluation_count=0)
    data["exclusions"] = [
        {"case_id": 5, "variant": "rewrite_examples", "reason": "prompt_length_limit"}
    ]
    text = preview_summary(data)
    assert "Blocked #5 · Rewrite + examples · prompt length limit" in text
    assert "Excluded #5" not in text


@pytest.mark.asyncio
async def test_removed_review_panel_cannot_enable_late_approval(service):
    started = asyncio.Event()
    response = asyncio.get_running_loop().create_future()

    async def delayed(*args):
        started.set()
        return await response

    service.preview_ablation.side_effect = delayed
    app = StudioApp(service)
    async with app.run_test() as pilot:
        dialog = await open_dialog(app, pilot)
        dialog.query_one("#preview", Button).press()
        await asyncio.wait_for(started.wait(), timeout=4)
        await dialog.query_one("#example-review").remove()
        response.set_result(preview())
        await pilot.pause()
        assert dialog.preview_request is None
        assert dialog.query_one("#launch", Button).disabled
        service.create_ablation.assert_not_called()
