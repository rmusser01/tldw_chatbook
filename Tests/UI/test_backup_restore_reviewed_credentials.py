"""Review restore lists Replace's credential omissions before Confirm.

TASK-34100.16.1.3 AC#2. The service's Review-time credential pass is real in
``Tests/Backup_Recovery/test_review_restore_credentials.py``; here the screen
is driven with that pass's result, to pin what the user sees and does: each
credential named under its cause, Start held until each is ticked, the ticks
read back as acknowledgements by the next Review and kept across it.
"""

import asyncio
from pathlib import Path

import pytest

_SERVER = "Server API key for http://127.0.0.1:8000 (Profile settings)"
_IMAGE = "Image generation key: fal (Profile settings)"
_KEPT = "Server bearer token for http://127.0.0.1:8000 (Profile settings)"


def _plan(acknowledged=()):
    from tldw_chatbook.Backup_Recovery.models import Inventory
    from tldw_chatbook.Backup_Recovery.restore_plan import RestorePlan

    return RestorePlan(
        "a" * 64,
        "replace",
        (("profile:p:config", Path("/fixture/config.toml")),),
        (),
        (),
        "fingerprint",
        target=Inventory((), True, "scope", ()),
        acknowledged_credential_issues=tuple(acknowledged),
    )


@pytest.mark.asyncio
async def test_review_lists_named_omissions_and_holds_start_until_ticked(
    tmp_path, monkeypatch
):
    from textual.widgets import Button, Checkbox, Select, Static

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.credential_review import (
        CredentialReview,
        CredentialReviewRow,
    )
    from tldw_chatbook.Backup_Recovery.recovery_service import (
        RecoveryService,
        credential_row_cause,
        issue_message,
    )
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    unavailable = credential_row_cause("credential_keychain_unavailable")
    missing = credential_row_cause("credential_missing")
    kept = credential_row_cause("credential_manual_recovery_required")
    rows = (
        CredentialReviewRow("credential_keychain_unavailable:" + "1" * 64, _SERVER, unavailable),
        CredentialReviewRow("credential_keychain_unavailable:" + "2" * 64, _IMAGE, unavailable),
        CredentialReviewRow(
            "credential_missing:" + "3" * 64,
            "Citation provenance key (Notes and chats)",
            missing,
        ),
        CredentialReviewRow(
            "credential_manual_recovery_required:" + "4" * 64, _KEPT, kept
        ),
    )
    codes = tuple(row.code for row in rows)
    service = RecoveryService(tmp_path / "control")
    requested = []
    started = []

    def preview_restore(inspection, **choices):
        requested.append(choices["acknowledged_credential_issues"])
        return _plan(choices["acknowledged_credential_issues"])

    monkeypatch.setattr(service, "preview_restore", preview_restore)
    monkeypatch.setattr(service, "restore_group_requirements", lambda *a, **k: None)
    monkeypatch.setattr(
        service, "replacement_capability", lambda plan: (True, "release_capability_available")
    )
    monkeypatch.setattr(
        service,
        "review_restore_credentials",
        lambda inspection, plan, **choices: (plan, CredentialReview(rows)),
    )
    monkeypatch.setattr(service, "start_restore", lambda *a, **k: started.append(a))

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service))

    async def review(pilot, screen):
        button = screen.query_one("#backup-review-restore", Button)
        # A press inside the button's previous active effect is dropped.
        async with asyncio.timeout(5):
            while button.has_class("-active"):
                await asyncio.sleep(0.02)
        button.focus()
        await pilot.press("enter")
        async with asyncio.timeout(10):
            while screen._restore_plan is None:
                await asyncio.sleep(0.02)
        await pilot.pause()

    app = Harness()
    try:
        async with app.run_test(size=(110, 44)) as pilot:
            screen = app.screen
            screen._show_mode("inspect")
            screen._inspection_id = "fixture-inspection"
            screen._inspection_summary = {"destination_slots": (), "profile_ids": ()}
            screen.query_one("#backup-restore-form").display = True
            screen.query_one("#backup-restore-mode", Select).value = "replace"
            await pilot.pause()

            await review(pilot, screen)

            preview = str(screen.query_one("#backup-restore-preview", Static).render())
            # The list renders above the safety-copy files and the plan.
            assert (
                "Credentials the safety copy cannot keep: 3 (listed above the plan)"
                in preview
            )
            # What the safety copy does keep is not counted among those.
            assert (
                "Credentials a rollback cannot write back: 1 (listed above the plan)"
                in preview
            )
            assert "rollback_credential_review_required" in preview
            start = screen.query_one("#backup-start-restore", Button)
            assert start.disabled
            area = screen.query_one("#backup-restore-credential-review")
            assert area.display
            texts = [str(widget.render()) for widget in area.query(Static)]
            assert texts[0].startswith("Before replacing anything, the safety copy")
            assert "nothing has been changed yet" in texts[0]
            assert "above the plan" in issue_message("rollback_credential_review_required")
            # Each cause once, with the code it is listed under, above the
            # credentials it applies to; no value.
            assert unavailable + " (credential_keychain_unavailable)" in texts
            assert missing + " (credential_missing)" in texts
            # Review r1: no listed cause can be fixed on this screen, so nothing
            # offers to fix one.
            for text in (texts[0], issue_message("rollback_credential_review_required")):
                assert "fix its cause" not in text and "goes ahead only once" in text
                # Neither speaks for every row: one of these is kept.
                assert "cannot keep" not in text and "without it" not in text
            assert kept + " (credential_manual_recovery_required)" in texts
            plan_view = screen.query_one("#backup-restore-preview", Static)
            assert area.virtual_region.y < plan_view.virtual_region.y
            boxes = list(area.query(Checkbox))
            assert [box.name for box in boxes] == list(codes)
            assert [str(box.label) for box in boxes] == [
                *("Replace without: " + row.label for row in rows[:-1]),
                "Replace, though a rollback cannot write back: " + _KEPT,
            ]
            assert not any(box.value for box in boxes)
            assert not any("credential_" in str(box.label) for box in boxes)

            # Ticking all but one still holds Start on the next Review.
            for box in boxes[:-1]:
                box.value = True
            await pilot.pause()
            await review(pilot, screen)
            assert set(requested[-1]) == set(codes[:-1])
            assert screen.query_one("#backup-start-restore", Button).disabled

            boxes = list(area.query(Checkbox))
            assert [box.value for box in boxes] == [True, True, True, False]
            boxes[-1].value = True
            await pilot.pause()
            await review(pilot, screen)
            assert set(requested[-1]) == set(codes)
            assert not screen.query_one("#backup-start-restore", Button).disabled
            preview = str(screen.query_one("#backup-restore-preview", Static).render())
            # Acknowledged rows are named, not opaque codes.
            assert "Acknowledged safety-copy credential omission: " + _SERVER in preview
            assert "Acknowledged credential a rollback cannot write back: " + _KEPT in preview
            assert "credential omission: " + _KEPT not in preview
            assert "credential_keychain_unavailable:" not in preview
            # The ticks survive a Review that finds the same credentials.
            assert all(box.value for box in area.query(Checkbox))
    finally:
        await asyncio.to_thread(service.close)


@pytest.mark.asyncio
async def test_review_says_when_credentials_could_not_be_checked(tmp_path, monkeypatch):
    """A pass that cannot run (too little space) holds nothing, and says so."""
    from textual.widgets import Button, Select, Static

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.credential_review import CredentialReview
    from tldw_chatbook.Backup_Recovery.recovery_service import (
        RecoveryService,
        issue_message,
    )
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    service = RecoveryService(tmp_path / "control")
    monkeypatch.setattr(service, "preview_restore", lambda inspection, **c: _plan())
    monkeypatch.setattr(service, "restore_group_requirements", lambda *a, **k: None)
    monkeypatch.setattr(
        service, "replacement_capability", lambda plan: (True, "release_capability_available")
    )
    monkeypatch.setattr(
        service,
        "review_restore_credentials",
        lambda inspection, plan, **choices: (
            plan,
            CredentialReview((), unavailable="insufficient_space"),
        ),
    )

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service))

    app = Harness()
    try:
        async with app.run_test(size=(110, 44)) as pilot:
            screen = app.screen
            screen._show_mode("inspect")
            screen._inspection_id = "fixture-inspection"
            screen._inspection_summary = {"destination_slots": (), "profile_ids": ()}
            screen.query_one("#backup-restore-form").display = True
            screen.query_one("#backup-restore-mode", Select).value = "replace"
            await pilot.pause()
            screen.query_one("#backup-review-restore", Button).focus()
            await pilot.press("enter")
            async with asyncio.timeout(10):
                while screen._restore_plan is None:
                    await asyncio.sleep(0.02)
            await pilot.pause()
            preview = str(screen.query_one("#backup-restore-preview", Static).render())
            assert (
                issue_message("rollback_credential_review_unavailable")
                + " (insufficient_space)"
            ) in preview
            assert not screen.query_one("#backup-start-restore", Button).disabled
            assert not screen.query_one("#backup-restore-credential-review").display
    finally:
        await asyncio.to_thread(service.close)


@pytest.mark.asyncio
async def test_review_holds_start_when_the_listed_credentials_changed(
    tmp_path, monkeypatch
):
    """Ticks kept from a Review whose list changed do not enable Start.

    Review round r1 (F2). When a second Review finds fewer credentials, the
    plan still carries the earlier ticks; Start was enabled, and Confirm
    stopped after its journal, because the safety copy accepted only an equal
    set until TASK-48348. The user must still confirm the current list.

    Review round r2 (vr2-N1): the rebuilt list keeps the ticks of credentials
    it still lists, so after a changed Review only a new row needs a tick and
    the stale-set refusal covers just the rows that dropped out.
    """
    from textual.widgets import Button, Checkbox, Select, Static

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.credential_review import (
        CredentialReview,
        CredentialReviewRow,
    )
    from tldw_chatbook.Backup_Recovery.recovery_service import (
        RecoveryService,
        credential_row_cause,
    )
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    unavailable = credential_row_cause("credential_keychain_unavailable")
    rows = (
        CredentialReviewRow("credential_keychain_unavailable:" + "1" * 64, _SERVER, unavailable),
        CredentialReviewRow("credential_keychain_unavailable:" + "2" * 64, _IMAGE, unavailable),
    )
    added = CredentialReviewRow(
        "credential_keychain_unavailable:" + "4" * 64,
        "Video generation key: minimax (Profile settings)",
        unavailable,
    )
    found = [rows]
    service = RecoveryService(tmp_path / "control")
    monkeypatch.setattr(
        service,
        "preview_restore",
        lambda inspection, **choices: _plan(choices["acknowledged_credential_issues"]),
    )
    monkeypatch.setattr(service, "restore_group_requirements", lambda *a, **k: None)
    monkeypatch.setattr(
        service, "replacement_capability", lambda plan: (True, "release_capability_available")
    )
    monkeypatch.setattr(
        service,
        "review_restore_credentials",
        lambda inspection, plan, **choices: (plan, CredentialReview(found[-1])),
    )

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service))

    async def review(pilot, screen):
        button = screen.query_one("#backup-review-restore", Button)
        async with asyncio.timeout(5):
            while button.has_class("-active"):
                await asyncio.sleep(0.02)
        screen._restore_plan = None
        button.focus()
        await pilot.press("enter")
        async with asyncio.timeout(10):
            while screen._restore_plan is None:
                await asyncio.sleep(0.02)
        await pilot.pause()

    app = Harness()
    try:
        async with app.run_test(size=(110, 44)) as pilot:
            screen = app.screen
            screen._show_mode("inspect")
            screen._inspection_id = "fixture-inspection"
            screen._inspection_summary = {"destination_slots": (), "profile_ids": ()}
            screen.query_one("#backup-restore-form").display = True
            screen.query_one("#backup-restore-mode", Select).value = "replace"
            await pilot.pause()

            await review(pilot, screen)
            area = screen.query_one("#backup-restore-credential-review")
            for box in area.query(Checkbox):
                box.value = True
            await pilot.pause()
            # The next Review finds one credential fewer.
            found.append(rows[:1])
            await review(pilot, screen)
            assert set(screen._restore_plan.acknowledged_credential_issues) == {
                row.code for row in rows
            }
            assert screen._restore_availability == (
                False,
                "rollback_credential_review_changed",
            )
            assert screen.query_one("#backup-start-restore", Button).disabled
            preview = str(screen.query_one("#backup-restore-preview", Static).render())
            assert "rollback_credential_review_changed" in preview
            boxes = list(area.query(Checkbox))
            assert [box.name for box in boxes] == [rows[0].code]
            # Review r2: the row still listed keeps its tick.
            assert boxes[0].value

            # Reviewing again, with nothing re-ticked, settles it.
            await review(pilot, screen)
            assert screen._restore_plan.acknowledged_credential_issues == (rows[0].code,)
            assert not screen.query_one("#backup-start-restore", Button).disabled

            # A Review that adds a credential keeps the existing tick and
            # leaves only the new row to tick.
            found.append((rows[0], added))
            await review(pilot, screen)
            boxes = {box.name: box.value for box in area.query(Checkbox)}
            assert boxes == {rows[0].code: True, added.code: False}
            assert screen._restore_availability == (
                False,
                "rollback_credential_review_required",
            )
    finally:
        await asyncio.to_thread(service.close)


@pytest.mark.asyncio
async def test_locked_personal_context_ticks_survive_reviews_credential_list(
    tmp_path, monkeypatch
):
    """Start's locked-case list and Review's credential list both stick.

    Review round r1. Start asks for Personal Context locked cases before
    anything is written (TASK-40136), in the same acknowledge area Review's
    credential list uses. Each list replaced the other's boxes, so ticking
    one dropped the other's ticks: the next Review lacked the locked case and
    Start asked again, then Review dropped those ticks, and so on.
    """
    from textual.widgets import Button, Checkbox, Select

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.credential_review import (
        CredentialReview,
        CredentialReviewRow,
    )
    from tldw_chatbook.Backup_Recovery.recovery_service import (
        RecoveryService,
        credential_row_cause,
    )
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    locked = (
        "credential_personal_context_restore_locked:"
        "personal_context_keyring_unavailable:profile:p:personal_context"
    )
    unavailable = credential_row_cause("credential_keychain_unavailable")
    rows = (
        CredentialReviewRow("credential_keychain_unavailable:" + "1" * 64, _SERVER, unavailable),
    )
    service = RecoveryService(tmp_path / "control")
    monkeypatch.setattr(
        service,
        "preview_restore",
        lambda inspection, **choices: _plan(choices["acknowledged_credential_issues"]),
    )
    monkeypatch.setattr(service, "restore_group_requirements", lambda *a, **k: None)
    monkeypatch.setattr(
        service, "replacement_capability", lambda plan: (True, "release_capability_available")
    )
    monkeypatch.setattr(
        service,
        "review_restore_credentials",
        lambda inspection, plan, **choices: (plan, CredentialReview(rows)),
    )

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service))

    async def review(pilot, screen):
        button = screen.query_one("#backup-review-restore", Button)
        async with asyncio.timeout(5):
            while button.has_class("-active"):
                await asyncio.sleep(0.02)
        screen._restore_plan = None
        button.focus()
        await pilot.press("enter")
        async with asyncio.timeout(10):
            while screen._restore_plan is None:
                await asyncio.sleep(0.02)
        await pilot.pause()

    app = Harness()
    try:
        async with app.run_test(size=(110, 44)) as pilot:
            screen = app.screen
            screen._show_mode("inspect")
            screen._inspection_id = "fixture-inspection"
            screen._inspection_summary = {"destination_slots": (), "profile_ids": ()}
            screen.query_one("#backup-restore-form").display = True
            screen.query_one("#backup-restore-mode", Select).value = "replace"
            await pilot.pause()
            area = screen.query_one("#backup-restore-credential-review")

            await review(pilot, screen)
            for box in area.query(Checkbox):
                box.value = True
            await pilot.pause()
            await review(pilot, screen)
            assert not screen.query_one("#backup-start-restore", Button).disabled

            # Start asks for the locked case, as the operation poll delivers it.
            screen._requested_restore_operation = "fixture-start"
            screen._restore_review_codes_seen = (locked,)
            await screen._show_restore_credential_review("fixture-start", (locked,))
            await pilot.pause()
            boxes = list(area.query(Checkbox))
            assert [box.name for box in boxes] == [locked]
            boxes[0].value = True
            await pilot.pause()

            # Review lists its credentials again; the locked tick is kept.
            await review(pilot, screen)
            assert locked in screen._restore_plan.acknowledged_credential_issues
            for box in area.query(Checkbox):
                box.value = True
            await pilot.pause()
            await review(pilot, screen)
            assert set(screen._restore_plan.acknowledged_credential_issues) == {
                locked,
                rows[0].code,
            }
            assert not screen.query_one("#backup-start-restore", Button).disabled
    finally:
        await asyncio.to_thread(service.close)


@pytest.mark.parametrize(
    ("left_over", "kept"),
    [
        ("credential_manual_recovery_required:" + "1" * 64, False),
        ("credential_isolated_retention_required", True),
        (
            "credential_personal_context_restore_locked:"
            "personal_context_keyring_unavailable:profile:p:personal_context",
            True,
        ),
    ],
    ids=["safety-copy", "retention", "locked"],
)
@pytest.mark.asyncio
async def test_a_review_that_finds_nothing_clears_a_stopped_restores_boxes(
    tmp_path, monkeypatch, left_over, kept
):
    """A box the safety copy's stop left behind does not hold Start for good.

    The safety copy stopped on a credential; the user aborted, ticked the box
    as told and reviewed again, and by then the keychain answered, so Review
    found nothing. Only a list Review had built itself was cleared, so the
    stop's tick was sent every time and refused every time
    (``rollback_credential_review_changed``). Encrypted retention and locked
    Personal Context are not Review's findings: those boxes and their ticks
    stay, and Start goes ahead with them.

    The stopped operation stays ``current()`` here, as when it was aborted from
    the command line: with the box cleared, the status poll listed its codes
    again and voided the Review, every time.
    """
    from textual.widgets import Button, Checkbox, Select

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.credential_review import CredentialReview
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    service = RecoveryService(tmp_path / "control")
    state = {"op": None}
    monkeypatch.setattr(service, "current", lambda: state["op"])
    monkeypatch.setattr(
        service,
        "preview_restore",
        lambda inspection, **choices: _plan(choices["acknowledged_credential_issues"]),
    )
    monkeypatch.setattr(service, "restore_group_requirements", lambda *a, **k: None)
    monkeypatch.setattr(
        service, "replacement_capability", lambda plan: (True, "release_capability_available")
    )
    monkeypatch.setattr(
        service,
        "review_restore_credentials",
        lambda inspection, plan, **choices: (plan, CredentialReview(())),
    )

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service))

    async def review(pilot, screen):
        button = screen.query_one("#backup-review-restore", Button)
        async with asyncio.timeout(5):
            while button.has_class("-active"):
                await asyncio.sleep(0.02)
        screen._restore_plan = None
        button.focus()
        await pilot.press("enter")
        async with asyncio.timeout(10):
            while screen._restore_plan is None:
                await asyncio.sleep(0.02)
        await pilot.pause()

    app = Harness()
    try:
        async with app.run_test(size=(110, 44)) as pilot:
            screen = app.screen
            screen._show_mode("inspect")
            screen._inspection_id = "fixture-inspection"
            screen._inspection_summary = {"destination_slots": (), "profile_ids": ()}
            screen.query_one("#backup-restore-form").display = True
            screen.query_one("#backup-restore-mode", Select).value = "replace"
            await pilot.pause()
            area = screen.query_one("#backup-restore-credential-review")

            # The stopped Start's list, delivered by the operation poll.
            screen._requested_restore_operation = "fixture-start"
            state["op"] = {
                "operation_id": "fixture-start",
                "kind": "restore",
                "state": "recovery_required",
                "phase": "recovery_required",
                "result": {},
                "issues": [],
                "review_issues": (left_over,),
            }
            async with asyncio.timeout(5):
                while [b.name for b in area.query(Checkbox)] != [left_over]:
                    await asyncio.sleep(0.05)
            await pilot.pause()
            [box] = area.query(Checkbox)
            box.value = True
            await pilot.pause()

            await review(pilot, screen)
            await asyncio.sleep(1.0)  # five poll ticks
            await pilot.pause()
            assert screen._restore_plan is not None, "the poll voided Review"
            assert [b.name for b in area.query(Checkbox)] == ([left_over] if kept else [])
            assert area.display is kept

            await review(pilot, screen)
            assert screen._restore_plan.acknowledged_credential_issues == (
                (left_over,) if kept else ()
            )
            assert not screen.query_one("#backup-start-restore", Button).disabled
    finally:
        await asyncio.to_thread(service.close)


@pytest.mark.asyncio
async def test_a_review_that_could_not_check_keeps_the_boxes_and_ticks(
    tmp_path, monkeypatch
):
    """Not checked is not the same as nothing found.

    A Review whose credential pass could not run has no rows either, so it
    cleared the ticks. The next one then acknowledged nothing, Start was
    enabled, and Confirm stopped at ``recovery_required`` a second time.
    """
    from textual.widgets import Button, Checkbox, Select

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.credential_review import (
        CredentialReview,
        CredentialReviewRow,
    )
    from tldw_chatbook.Backup_Recovery.recovery_service import (
        RecoveryService,
        credential_row_cause,
    )
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    cause = credential_row_cause("credential_keychain_unavailable")
    rows = tuple(
        CredentialReviewRow("credential_keychain_unavailable:" + digit * 64, label, cause)
        for digit, label in (("1", _SERVER), ("2", _IMAGE))
    )
    codes = {row.code for row in rows}
    found = [CredentialReview(rows)]
    service = RecoveryService(tmp_path / "control")
    monkeypatch.setattr(
        service,
        "preview_restore",
        lambda inspection, **choices: _plan(choices["acknowledged_credential_issues"]),
    )
    monkeypatch.setattr(service, "restore_group_requirements", lambda *a, **k: None)
    monkeypatch.setattr(
        service, "replacement_capability", lambda plan: (True, "release_capability_available")
    )
    monkeypatch.setattr(
        service,
        "review_restore_credentials",
        lambda inspection, plan, **choices: (plan, found[0]),
    )

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service))

    async def review(pilot, screen):
        button = screen.query_one("#backup-review-restore", Button)
        async with asyncio.timeout(5):
            while button.has_class("-active"):
                await asyncio.sleep(0.02)
        screen._restore_plan = None
        button.focus()
        await pilot.press("enter")
        async with asyncio.timeout(10):
            while screen._restore_plan is None:
                await asyncio.sleep(0.02)
        await pilot.pause()

    app = Harness()
    try:
        async with app.run_test(size=(110, 44)) as pilot:
            screen = app.screen
            screen._show_mode("inspect")
            screen._inspection_id = "fixture-inspection"
            screen._inspection_summary = {"destination_slots": (), "profile_ids": ()}
            screen.query_one("#backup-restore-form").display = True
            screen.query_one("#backup-restore-mode", Select).value = "replace"
            await pilot.pause()
            area = screen.query_one("#backup-restore-credential-review")

            await review(pilot, screen)
            found[0] = CredentialReview((), unavailable="insufficient_space")
            await review(pilot, screen)
            assert area.display
            # Still Review's own list: its "Check all" works.
            area.query_one(".backup-acknowledge-restore-cause", Button).press()
            await pilot.pause()
            assert [box.value for box in area.query(Checkbox)] == [True, True]

            for _ in range(2):
                await review(pilot, screen)
                assert set(screen._restore_plan.acknowledged_credential_issues) == codes
                assert not screen.query_one("#backup-start-restore", Button).disabled
                assert [box.value for box in area.query(Checkbox)] == [True, True]
    finally:
        await asyncio.to_thread(service.close)


@pytest.mark.parametrize("listed", ["credentials", "locked"])
@pytest.mark.asyncio
async def test_the_lists_text_is_true_in_every_state(tmp_path, monkeypatch, listed):
    """The text over the listed boxes follows what last happened.

    After a Review that could not check, the list still said the replacement
    "goes ahead only once each one is checked" while Start was enabled. When
    the safety copy then stopped on the same credentials, nothing new was
    listed, so the text still said "nothing has been changed yet" and never
    named the abort steps. A confirmed Start left that text up as well.
    """
    from textual.widgets import Button, Checkbox, Input, Select, Static

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.credential_review import (
        CredentialReview,
        CredentialReviewRow,
    )
    from tldw_chatbook.Backup_Recovery.recovery_service import (
        RecoveryService,
        credential_row_cause,
    )
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    cause = credential_row_cause("credential_keychain_unavailable")
    rows = tuple(
        CredentialReviewRow("credential_keychain_unavailable:" + digit * 64, label, cause)
        for digit, label in (("1", _SERVER), ("2", _IMAGE))
    )
    locked = (
        "credential_personal_context_restore_locked:"
        "personal_context_keyring_unavailable:profile:p:personal_context"
    )
    asked = tuple(row.code for row in rows) if listed == "credentials" else (locked,)
    unchecked = CredentialReview((), unavailable="insufficient_space")
    clean = CredentialReview(rows if listed == "credentials" else ())
    found = [clean]
    state = {"op": None}
    service = RecoveryService(tmp_path / "control")
    monkeypatch.setattr(service, "current", lambda: state["op"])
    monkeypatch.setattr(
        service,
        "preview_restore",
        lambda inspection, **choices: _plan(choices["acknowledged_credential_issues"]),
    )
    monkeypatch.setattr(service, "restore_group_requirements", lambda *a, **k: None)
    monkeypatch.setattr(
        service, "replacement_capability", lambda plan: (True, "release_capability_available")
    )
    monkeypatch.setattr(
        service,
        "review_restore_credentials",
        lambda inspection, plan, **choices: (plan, found[0]),
    )

    def operation(name, status, issues=()):
        state["op"] = {
            "operation_id": name,
            "kind": "restore",
            "state": status,
            "phase": status,
            "result": {},
            "issues": [],
            "review_issues": tuple(issues),
        }
        return name

    starts = iter(("op1", "op2"))
    monkeypatch.setattr(
        service, "start_restore", lambda *a, **k: operation(next(starts), "running")
    )

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service))

    async def press(pilot, screen, selector):
        button = screen.query_one(selector, Button)
        async with asyncio.timeout(5):
            while button.has_class("-active"):
                await asyncio.sleep(0.02)
        button.focus()
        await pilot.press("enter")

    async def review(pilot, screen, result):
        found[0] = result
        screen._restore_plan = None
        await press(pilot, screen, "#backup-review-restore")
        async with asyncio.timeout(10):
            while screen._restore_plan is None:
                await asyncio.sleep(0.02)
        await pilot.pause()

    def intro(screen):
        area = screen.query_one("#backup-restore-credential-review")
        shown = area.query(Static) if area.display else ()
        return str(shown.first().render()) if shown else ""

    async def intro_says(screen, text):
        async with asyncio.timeout(5):
            while text not in intro(screen):
                await asyncio.sleep(0.05)

    async def confirm(pilot, screen):
        for name in ("password", "confirm"):
            screen.query_one("#backup-rollback-" + name, Input).value = "fake-rollback"
        await pilot.pause()
        await review(pilot, screen, found[0])
        assert not screen.query_one("#backup-start-restore", Button).disabled
        await press(pilot, screen, "#backup-start-restore")
        async with asyncio.timeout(5):
            while screen._requested_restore_operation != state["op"]["operation_id"]:
                await asyncio.sleep(0.02)
        await pilot.pause()

    def ticks(screen):
        return {
            box.name: box.value
            for box in screen.query_one("#backup-restore-credential-review").query(
                Checkbox
            )
        }

    app = Harness()
    try:
        async with app.run_test(size=(110, 44)) as pilot:
            screen = app.screen
            screen._show_mode("inspect")
            screen._inspection_id = "fixture-inspection"
            screen._inspection_summary = {"destination_slots": (), "profile_ids": ()}
            screen.query_one("#backup-restore-form").display = True
            screen.query_one("#backup-restore-mode", Select).value = "replace"
            await pilot.pause()

            if listed == "locked":
                own = "Personal Context will be restored but stay locked"
                await confirm(pilot, screen)
                operation("op1", "failed", asked)
                await intro_says(screen, own)
                for box in screen.query(".backup-acknowledge-restore-credential"):
                    box.value = True
                await pilot.pause()
                # Not Review's finding: its own text stays right either way.
                await review(pilot, screen, unchecked)
                assert own in intro(screen)
                await confirm(pilot, screen)
                assert "Nothing has been written yet" not in intro(screen)
                await review(pilot, screen, clean)
                assert own in intro(screen)
                assert ticks(screen) == {locked: True}
                return

            held = "goes ahead only once each one is checked"
            await review(pilot, screen, clean)
            assert held in intro(screen)
            assert screen.query_one("#backup-start-restore", Button).disabled

            # 2. Not checked: Start is enabled, and the text says why.
            await review(pilot, screen, unchecked)
            assert not screen.query_one("#backup-start-restore", Button).disabled
            assert held not in intro(screen)
            assert "could not check credentials" in intro(screen)
            # A Review that can check again puts its own text back.
            await review(pilot, screen, clean)
            assert held in intro(screen)
            await review(pilot, screen, unchecked)

            # 3. Confirmed: the replacement is running.
            await confirm(pilot, screen)
            assert "nothing has been changed yet" not in intro(screen)
            assert "could not check credentials" not in intro(screen)
            assert ticks(screen) == dict.fromkeys(asked, False)

            # 4. The safety copy stops on the very same credentials.
            operation("op1", "recovery_required", asked)
            await intro_says(screen, "Abort untouched replacement")
            assert ticks(screen) == dict.fromkeys(asked, False)
            for box in screen.query(".backup-acknowledge-restore-credential"):
                box.value = True
            await asyncio.sleep(0.6)  # listed once: the poll keeps the ticks
            assert ticks(screen) == dict.fromkeys(asked, True)

            # 5. Aborted and reviewed again: Review's own list, ticks kept.
            await review(pilot, screen, clean)
            assert held in intro(screen)
            assert ticks(screen) == dict.fromkeys(asked, True)
            assert not screen.query_one("#backup-start-restore", Button).disabled
            assert screen.query(".backup-acknowledge-restore-cause")
    finally:
        await asyncio.to_thread(service.close)


@pytest.mark.parametrize(
    "op_codes",
    [
        (
            "credential_personal_context_restore_locked:"
            "personal_context_keyring_unavailable:profile:p:personal_context",
        ),
        ("credential_isolated_retention_required",),
        ("credential_unreadable:" + "2" * 64,),
    ],
    ids=["locked", "retention", "safety-copy"],
)
@pytest.mark.parametrize("poll_live", [True, False], ids=["poll", "control"])
@pytest.mark.asyncio
async def test_the_status_poll_does_not_void_the_review_after_a_refused_start(
    tmp_path, monkeypatch, op_codes, poll_live
):
    """A Start refused before writing stays answered once reviewed (PR #4078 review r1).

    Start can stop before anything is written and ask for the Personal
    Context locked cases or encrypted retention. The refused operation stays
    ``current()``, so the 5 Hz poll kept seeing its codes differ from the
    list Review had just mounted, re-delivered them, and voided that Review:
    Start held, boxes unticked, every time. The ``control`` case has nothing
    left to deliver and passed before the fix too.
    """
    from textual.widgets import Button, Checkbox, Select

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.credential_review import (
        CredentialReview,
        CredentialReviewRow,
    )
    from tldw_chatbook.Backup_Recovery.recovery_service import (
        RecoveryService,
        credential_row_cause,
    )
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    unavailable = credential_row_cause("credential_keychain_unavailable")
    rows = (
        CredentialReviewRow("credential_keychain_unavailable:" + "1" * 64, _SERVER, unavailable),
    )
    service = RecoveryService(tmp_path / "control")
    state = {"op": None}
    monkeypatch.setattr(service, "current", lambda: state["op"])
    monkeypatch.setattr(
        service,
        "preview_restore",
        lambda inspection, **choices: _plan(choices["acknowledged_credential_issues"]),
    )
    monkeypatch.setattr(service, "restore_group_requirements", lambda *a, **k: None)
    monkeypatch.setattr(
        service, "replacement_capability", lambda plan: (True, "release_capability_available")
    )
    monkeypatch.setattr(
        service,
        "review_restore_credentials",
        lambda inspection, plan, **choices: (plan, CredentialReview(rows)),
    )

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service))

    async def review(pilot, screen):
        button = screen.query_one("#backup-review-restore", Button)
        async with asyncio.timeout(5):
            while button.has_class("-active"):
                await asyncio.sleep(0.02)
        screen._restore_plan = None
        button.focus()
        await pilot.press("enter")
        async with asyncio.timeout(10):
            while screen._restore_plan is None:
                await asyncio.sleep(0.02)
        await pilot.pause()

    app = Harness()
    try:
        async with app.run_test(size=(110, 44)) as pilot:
            screen = app.screen
            screen._show_mode("inspect")
            screen._inspection_id = "fixture-inspection"
            screen._inspection_summary = {"destination_slots": (), "profile_ids": ()}
            screen.query_one("#backup-restore-form").display = True
            screen.query_one("#backup-restore-mode", Select).value = "replace"
            await pilot.pause()
            area = screen.query_one("#backup-restore-credential-review")

            await review(pilot, screen)
            for box in area.query(Checkbox):
                box.value = True
            await pilot.pause()
            await review(pilot, screen)
            assert not screen.query_one("#backup-start-restore", Button).disabled

            # Start stopped before writing anything, with review issues, and
            # stays current() as RecoveryService._start leaves it.
            screen._requested_restore_operation = "fixture-start"
            state["op"] = {
                "operation_id": "fixture-start",
                "kind": "restore",
                "state": "failed",
                "phase": "failed",
                "result": {},
                "issues": [],
                "review_issues": op_codes,
            }
            async with asyncio.timeout(5):
                while [b.name for b in area.query(Checkbox)] != list(op_codes):
                    await asyncio.sleep(0.05)
            if not poll_live:
                state["op"] = None
            for box in area.query(Checkbox):
                box.value = True
            await pilot.pause()

            # The user follows the after-failure copy: tick, then Review again.
            await review(pilot, screen)
            await asyncio.sleep(1.0)  # five poll ticks
            await pilot.pause()
            assert [b.name for b in area.query(Checkbox)] == [rows[0].code]
            assert screen._restore_plan is not None, "the poll voided Review"
            assert set(op_codes) <= set(screen._restore_plan.acknowledged_credential_issues)
    finally:
        await asyncio.to_thread(service.close)


@pytest.mark.parametrize("review_mid_start", [True, False], ids=["review-mid-start", "control"])
@pytest.mark.asyncio
async def test_a_review_during_a_running_start_keeps_tracking_it(
    tmp_path, monkeypatch, review_mid_start
):
    """Only an ended, reviewed Start stops being tracked (PR #4078 review r2).

    A refused Start's locked box stays mounted when Review lists no rows. A
    Review pressed while the next Start runs untracked that Start, so when it
    was refused (here for encrypted retention) its box never mounted. The
    ``control`` case reviews nothing mid-Start and passed before the fix too.
    """
    from textual.widgets import Button, Checkbox, Select

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.credential_review import CredentialReview
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    locked = (
        "credential_personal_context_restore_locked:"
        "personal_context_keyring_unavailable:profile:p:personal_context"
    )
    service = RecoveryService(tmp_path / "control")
    state = {"op": None}
    monkeypatch.setattr(service, "current", lambda: state["op"])
    monkeypatch.setattr(
        service,
        "preview_restore",
        lambda inspection, **c: _plan(c["acknowledged_credential_issues"]),
    )
    monkeypatch.setattr(service, "restore_group_requirements", lambda *a, **k: None)
    monkeypatch.setattr(
        service, "replacement_capability", lambda plan: (True, "release_capability_available")
    )
    monkeypatch.setattr(
        service,
        "review_restore_credentials",
        lambda inspection, plan, **c: (plan, CredentialReview(())),
    )

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service))

    async def review(pilot, screen):
        button = screen.query_one("#backup-review-restore", Button)
        async with asyncio.timeout(5):
            while button.has_class("-active"):
                await asyncio.sleep(0.02)
        screen._restore_plan = None
        button.focus()
        await pilot.press("enter")
        async with asyncio.timeout(10):
            while screen._restore_plan is None:
                await asyncio.sleep(0.02)
        await pilot.pause()

    def operation(name, status, issues=()):
        return {
            "operation_id": name,
            "kind": "restore",
            "state": status,
            "phase": status,
            "result": {},
            "issues": [],
            "review_issues": tuple(issues),
        }

    app = Harness()
    try:
        async with app.run_test(size=(110, 44)) as pilot:
            screen = app.screen
            screen._show_mode("inspect")
            screen._inspection_id = "fixture-inspection"
            screen._inspection_summary = {"destination_slots": (), "profile_ids": ()}
            screen.query_one("#backup-restore-form").display = True
            screen.query_one("#backup-restore-mode", Select).value = "replace"
            await pilot.pause()
            area = screen.query_one("#backup-restore-credential-review")
            await review(pilot, screen)

            # Start 1 is refused before writing, asking for the locked case.
            screen._requested_restore_operation = "op1"
            state["op"] = operation("op1", "failed", (locked,))
            async with asyncio.timeout(5):
                while [b.name for b in area.query(Checkbox)] != [locked]:
                    await asyncio.sleep(0.05)
            for box in area.query(Checkbox):
                box.value = True
            await pilot.pause()
            await review(pilot, screen)
            assert locked in screen._restore_plan.acknowledged_credential_issues

            # Start 2 runs, as _operation_start_ready records it ...
            screen._requested_restore_operation = "op2"
            state["op"] = operation("op2", "running")
            await asyncio.sleep(0.5)
            if review_mid_start:
                # ... and the user presses Review while it runs.
                await review(pilot, screen)
                assert screen._requested_restore_operation == "op2"
            # Start 2 is then refused for encrypted retention.
            state["op"] = operation(
                "op2", "failed", ("credential_isolated_retention_required",)
            )
            async with asyncio.timeout(5):
                while [b.name for b in area.query(Checkbox)] != [
                    "credential_isolated_retention_required"
                ]:
                    await asyncio.sleep(0.05)
    finally:
        await asyncio.to_thread(service.close)


@pytest.mark.asyncio
async def test_a_revision_bump_while_rows_rebuild_does_not_strand_review(
    tmp_path, monkeypatch
):
    """The list is mounted again after an interrupted rebuild (review r2, cr2-F1).

    ``_show_reviewed_restore_credentials`` recorded the codes before awaiting
    ``remove_children`` and checked the revision only after it. A keystroke in
    the rollback password (which invalidates without forgetting the review)
    during that await left the area empty with the codes recorded, so every
    later Review with the same codes returned early: nothing to tick, and
    Start held for good.
    """
    from textual.containers import Vertical
    from textual.widgets import Button, Checkbox, Input, Select

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.credential_review import (
        CredentialReview,
        CredentialReviewRow,
    )
    from tldw_chatbook.Backup_Recovery.recovery_service import (
        RecoveryService,
        credential_row_cause,
    )
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    unavailable = credential_row_cause("credential_keychain_unavailable")
    rows = (
        CredentialReviewRow("credential_keychain_unavailable:" + "1" * 64, _SERVER, unavailable),
        CredentialReviewRow("credential_keychain_unavailable:" + "2" * 64, _IMAGE, unavailable),
    )
    service = RecoveryService(tmp_path / "control")
    monkeypatch.setattr(
        service,
        "preview_restore",
        lambda inspection, **c: _plan(c["acknowledged_credential_issues"]),
    )
    monkeypatch.setattr(service, "restore_group_requirements", lambda *a, **k: None)
    monkeypatch.setattr(
        service, "replacement_capability", lambda plan: (True, "release_capability_available")
    )
    monkeypatch.setattr(
        service,
        "review_restore_credentials",
        lambda inspection, plan, **choices: (plan, CredentialReview(rows)),
    )

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service))

    fired = []

    async def review(pilot, screen, *, until):
        button = screen.query_one("#backup-review-restore", Button)
        async with asyncio.timeout(5):
            while button.has_class("-active"):
                await asyncio.sleep(0.02)
        screen._restore_plan = None
        button.focus()
        await pilot.press("enter")
        async with asyncio.timeout(10):
            while not until():
                await asyncio.sleep(0.02)
        await pilot.pause()
        await asyncio.sleep(0.3)
        await pilot.pause()

    app = Harness()
    try:
        async with app.run_test(size=(110, 44)) as pilot:
            screen = app.screen
            screen._show_mode("inspect")
            screen._inspection_id = "fixture-inspection"
            screen._inspection_summary = {"destination_slots": (), "profile_ids": ()}
            screen.query_one("#backup-restore-form").display = True
            screen.query_one("#backup-restore-mode", Select).value = "replace"
            await pilot.pause()
            area = screen.query_one("#backup-restore-credential-review", Vertical)
            original = area.remove_children

            async def interleaved(*args, **kwargs):
                result = await original(*args, **kwargs)
                if not fired:
                    fired.append(True)
                    # The user types into the rollback password while the
                    # rows are being rebuilt: the revision moves on.
                    screen.query_one("#backup-rollback-password", Input).value = "x"
                    await asyncio.sleep(0.1)
                return result

            area.remove_children = interleaved
            await review(pilot, screen, until=lambda: bool(fired))

            # The user presses Review again, as the screen asks.
            await review(pilot, screen, until=lambda: screen._restore_plan is not None)
            boxes = list(area.query(Checkbox))
            assert [box.name for box in boxes] == [row.code for row in rows], (
                "rows never listed again: Start held with nothing to tick"
            )
            assert area.display
            for box in boxes:
                box.value = True
            await pilot.pause()
            await review(pilot, screen, until=lambda: screen._restore_plan is not None)
            assert set(screen._restore_plan.acknowledged_credential_issues) == {
                row.code for row in rows
            }
            assert not screen.query_one("#backup-start-restore", Button).disabled
    finally:
        await asyncio.to_thread(service.close)


@pytest.mark.asyncio
async def test_check_all_ticks_every_row_listed_under_one_cause(tmp_path, monkeypatch):
    """One control per cause ticks its rows (review r2, vr2-N1).

    A fresh profile that never stored a credential needed 21 separate ticks
    under one cause in the live run (8 generation slots, 5 citation keys, the
    shipped ``[tldw_api]`` binding's 4 server tokens and the MCP target's 4).
    Each cause with more than one row now has "Check all N listed under this
    cause". It ticks only that cause's rows, and Start still waits for a
    Review that reads every tick back.
    """
    from textual.widgets import Button, Checkbox, Select

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.credential_review import (
        CredentialReview,
        CredentialReviewRow,
    )
    from tldw_chatbook.Backup_Recovery.recovery_service import (
        RecoveryService,
        credential_row_cause,
    )
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    unavailable = credential_row_cause("credential_keychain_unavailable")
    unreadable = credential_row_cause("credential_unreadable")
    keychain = tuple(
        CredentialReviewRow(
            "credential_keychain_unavailable:" + str(digit) * 64,
            f"Image generation key: slot{digit} (Profile settings)",
            unavailable,
        )
        for digit in range(1, 4)
    )
    other = CredentialReviewRow(
        "credential_unreadable:" + "9" * 64,
        "Citation provenance key (Notes and chats)",
        unreadable,
    )
    rows = (*keychain, other)
    service = RecoveryService(tmp_path / "control")
    monkeypatch.setattr(
        service,
        "preview_restore",
        lambda inspection, **c: _plan(c["acknowledged_credential_issues"]),
    )
    monkeypatch.setattr(service, "restore_group_requirements", lambda *a, **k: None)
    monkeypatch.setattr(
        service, "replacement_capability", lambda plan: (True, "release_capability_available")
    )
    monkeypatch.setattr(
        service,
        "review_restore_credentials",
        lambda inspection, plan, **choices: (plan, CredentialReview(rows)),
    )

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service))

    async def review(pilot, screen):
        button = screen.query_one("#backup-review-restore", Button)
        async with asyncio.timeout(5):
            while button.has_class("-active"):
                await asyncio.sleep(0.02)
        screen._restore_plan = None
        button.focus()
        await pilot.press("enter")
        async with asyncio.timeout(10):
            while screen._restore_plan is None:
                await asyncio.sleep(0.02)
        await pilot.pause()

    app = Harness()
    try:
        async with app.run_test(size=(110, 60)) as pilot:
            screen = app.screen
            screen._show_mode("inspect")
            screen._inspection_id = "fixture-inspection"
            screen._inspection_summary = {"destination_slots": (), "profile_ids": ()}
            screen.query_one("#backup-restore-form").display = True
            screen.query_one("#backup-restore-mode", Select).value = "replace"
            await pilot.pause()
            await review(pilot, screen)
            area = screen.query_one("#backup-restore-credential-review")
            controls = list(area.query(".backup-acknowledge-restore-cause"))
            # One control for the cause with three rows; none for a lone row.
            assert [str(control.label) for control in controls] == [
                "Check all 3 listed under this cause"
            ]
            controls[0].focus()
            await pilot.press("enter")
            await pilot.pause()
            ticked = {box.name: box.value for box in area.query(Checkbox)}
            assert ticked == {
                **{row.code: True for row in keychain},
                other.code: False,
            }
            # Ticks change nothing until Review reads them back.
            assert screen.query_one("#backup-start-restore", Button).disabled
            await review(pilot, screen)
            assert set(screen._restore_plan.acknowledged_credential_issues) == {
                row.code for row in keychain
            }
            assert screen._restore_availability == (
                False,
                "rollback_credential_review_required",
            )
            assert screen.query_one("#backup-start-restore", Button).disabled
            next(box for box in area.query(Checkbox) if box.name == other.code).value = True
            await pilot.pause()
            await review(pilot, screen)
            assert set(screen._restore_plan.acknowledged_credential_issues) == {
                row.code for row in rows
            }
            assert not screen.query_one("#backup-start-restore", Button).disabled
    finally:
        await asyncio.to_thread(service.close)


@pytest.mark.asyncio
async def test_credentials_with_nothing_stored_are_not_listed(tmp_path, monkeypatch):
    """Rows for credentials that provably hold no value are not listed (r2).

    Review round r2 (vr2-N1). A working keychain that answers "nothing
    stored" (``credential_missing``) proves there is nothing to keep, yet
    Review listed each such credential for a tick. They are now settled by
    the service, which acknowledges them in the plan it returns: no
    checkbox, no "Acknowledged …" line, one count line, and Start waits only
    for the rows that are listed.
    """
    from dataclasses import replace

    from textual.widgets import Button, Checkbox, Select, Static

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.credential_review import (
        CredentialReview,
        CredentialReviewRow,
    )
    from tldw_chatbook.Backup_Recovery.recovery_service import (
        RecoveryService,
        credential_row_cause,
    )
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    listed = CredentialReviewRow(
        "credential_unreadable:" + "1" * 64, _SERVER, credential_row_cause("credential_unreadable")
    )
    settled = ("credential_missing:" + "2" * 64, "credential_missing:" + "3" * 64)
    service = RecoveryService(tmp_path / "control")
    monkeypatch.setattr(
        service,
        "preview_restore",
        lambda inspection, **c: _plan(c["acknowledged_credential_issues"]),
    )
    monkeypatch.setattr(service, "restore_group_requirements", lambda *a, **k: None)
    monkeypatch.setattr(
        service, "replacement_capability", lambda plan: (True, "release_capability_available")
    )

    def review_restore_credentials(inspection, plan, **choices):
        # As the service does: the settled codes join the plan's acknowledgements.
        merged = tuple(sorted({*plan.acknowledged_credential_issues, *settled}))
        return (
            replace(plan, acknowledged_credential_issues=merged),
            CredentialReview((listed,), settled=settled),
        )

    monkeypatch.setattr(service, "review_restore_credentials", review_restore_credentials)

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service))

    async def review(pilot, screen):
        button = screen.query_one("#backup-review-restore", Button)
        async with asyncio.timeout(5):
            while button.has_class("-active"):
                await asyncio.sleep(0.02)
        screen._restore_plan = None
        button.focus()
        await pilot.press("enter")
        async with asyncio.timeout(10):
            while screen._restore_plan is None:
                await asyncio.sleep(0.02)
        await pilot.pause()

    app = Harness()
    try:
        async with app.run_test(size=(110, 44)) as pilot:
            screen = app.screen
            screen._show_mode("inspect")
            screen._inspection_id = "fixture-inspection"
            screen._inspection_summary = {"destination_slots": (), "profile_ids": ()}
            screen.query_one("#backup-restore-form").display = True
            screen.query_one("#backup-restore-mode", Select).value = "replace"
            await pilot.pause()
            await review(pilot, screen)
            area = screen.query_one("#backup-restore-credential-review")
            assert [box.name for box in area.query(Checkbox)] == [listed.code]
            preview = str(screen.query_one("#backup-restore-preview", Static).render())
            assert "Credentials with nothing stored to keep: 2 (acknowledged for you)" in preview
            assert "credential_missing:" not in preview
            assert screen._restore_availability == (
                False,
                "rollback_credential_review_required",
            )
            next(iter(area.query(Checkbox))).value = True
            await pilot.pause()
            await review(pilot, screen)
            assert set(screen._restore_plan.acknowledged_credential_issues) == {
                listed.code,
                *settled,
            }
            assert not screen.query_one("#backup-start-restore", Button).disabled
    finally:
        await asyncio.to_thread(service.close)


@pytest.mark.asyncio
async def test_review_shows_progress_skips_a_repeat_press_and_cancels_on_edit(
    tmp_path, monkeypatch
):
    """Review's credential pass is visible, single and cancellable (code review item 5).

    The first Review of a plan copies every credential-bearing original,
    the citation owner's whole chat database included. Nothing said so, a
    quick second press started a second pass alongside the first (which then
    waited for the 60 s maintenance lease), and no cancel reached the pass.
    """
    import threading

    from textual.widgets import Button, Checkbox, Input, Select, Static

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.credential_review import (
        CredentialReview,
        CredentialReviewRow,
    )
    from tldw_chatbook.Backup_Recovery.recovery_service import (
        RecoveryService,
        credential_row_cause,
    )
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    rows = (
        CredentialReviewRow(
            "credential_keychain_unavailable:" + "1" * 64,
            _SERVER,
            credential_row_cause("credential_keychain_unavailable"),
        ),
    )
    gate = threading.Event()
    calls = []
    service = RecoveryService(tmp_path / "control")
    monkeypatch.setattr(
        service,
        "preview_restore",
        lambda inspection, **c: _plan(c["acknowledged_credential_issues"]),
    )
    monkeypatch.setattr(service, "restore_group_requirements", lambda *a, **k: None)
    monkeypatch.setattr(
        service, "replacement_capability", lambda plan: (True, "release_capability_available")
    )

    def review_restore_credentials(inspection, plan, cancel=None, **choices):
        calls.append(cancel)
        gate.wait(10)
        return plan, CredentialReview(rows)

    monkeypatch.setattr(service, "review_restore_credentials", review_restore_credentials)

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service))

    async def press_review(pilot, screen):
        button = screen.query_one("#backup-review-restore", Button)
        async with asyncio.timeout(5):
            while button.has_class("-active"):
                await asyncio.sleep(0.02)
        button.focus()
        await pilot.press("enter")

    async def until(condition):
        async with asyncio.timeout(10):
            while not condition():
                await asyncio.sleep(0.02)

    app = Harness()
    try:
        async with app.run_test(size=(110, 44)) as pilot:
            screen = app.screen
            screen._show_mode("inspect")
            screen._inspection_id = "fixture-inspection"
            screen._inspection_summary = {"destination_slots": (), "profile_ids": ()}
            screen.query_one("#backup-restore-form").display = True
            screen.query_one("#backup-restore-mode", Select).value = "replace"
            await pilot.pause()
            preview = screen.query_one("#backup-restore-preview", Static)

            await press_review(pilot, screen)
            await until(lambda: len(calls) == 1)
            await until(lambda: "Checking which credentials" in str(preview.render()))
            assert screen.query_one("#backup-start-restore", Button).disabled
            first = calls[0]
            assert first is not None and not first.is_set()

            # A second press while the same review is still checking starts
            # no second pass.
            await press_review(pilot, screen)
            await pilot.pause()
            await asyncio.sleep(0.5)
            assert len(calls) == 1

            # Editing the form voids the review and cancels its pass.
            screen.query_one("#backup-rollback-password", Input).value = "edited"
            await pilot.pause()
            assert first.is_set()
            assert "Stopped checking credentials" in str(preview.render())
            gate.set()
            await pilot.pause()
            await asyncio.sleep(0.3)

            # The next Review runs a fresh pass with its own cancel.
            screen._restore_plan = None
            await press_review(pilot, screen)
            await until(lambda: screen._restore_plan is not None)
            assert len(calls) == 2 and calls[1] is not first and not calls[1].is_set()
            area = screen.query_one("#backup-restore-credential-review")
            assert [box.name for box in area.query(Checkbox)] == [rows[0].code]
            assert "Checking which credentials" not in str(preview.render())
    finally:
        gate.set()
        await asyncio.to_thread(service.close)


def _blocking_service(tmp_path, monkeypatch, *, block_preview, block_pass):
    """A service whose preview and/or credential pass waits on a gate."""
    import threading
    from dataclasses import replace as dc_replace

    from tldw_chatbook.Backup_Recovery.credential_review import CredentialReview
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    gate = threading.Event()
    calls = {"previews": 0, "passes": []}
    service = RecoveryService(tmp_path / "control")

    def preview_restore(inspection, **c):
        calls["previews"] += 1
        if block_preview:
            gate.wait(10)
        return dc_replace(_plan(c["acknowledged_credential_issues"]), mode=c["mode"])

    def review_restore_credentials(inspection, plan, cancel=None, **choices):
        calls["passes"].append(cancel)
        if block_pass:
            gate.wait(10)
        return plan, CredentialReview(())

    monkeypatch.setattr(service, "preview_restore", preview_restore)
    monkeypatch.setattr(service, "restore_group_requirements", lambda *a, **k: None)
    monkeypatch.setattr(
        service, "replacement_capability", lambda plan: (True, "release_capability_available")
    )
    monkeypatch.setattr(service, "review_restore_credentials", review_restore_credentials)
    return service, gate, calls


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["isolated", "replace"])
async def test_a_form_edit_while_review_plans_never_mentions_credentials(
    tmp_path, monkeypatch, mode
):
    """Only a running credential check is reported as stopped (re-review M1).

    "Stopped checking credentials…" was written whenever any Review was in
    flight: an isolated Review, which never checks credentials, or a Replace
    Review still planning. Review now shows a neutral "Reviewing…" when it
    starts, and an edit before any credential check says only that the review
    stopped.
    """
    from textual.widgets import Input, Select, Static

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    service, gate, calls = _blocking_service(
        tmp_path, monkeypatch, block_preview=True, block_pass=False
    )

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service))

    async def until(condition):
        async with asyncio.timeout(10):
            while not condition():
                await asyncio.sleep(0.02)

    app = Harness()
    try:
        async with app.run_test(size=(110, 44)) as pilot:
            screen = app.screen
            screen._show_mode("inspect")
            screen._inspection_id = "fixture-inspection"
            screen._inspection_summary = {"destination_slots": (), "profile_ids": ()}
            screen.query_one("#backup-restore-form").display = True
            screen.query_one("#backup-restore-mode", Select).value = mode
            await pilot.pause()
            preview = screen.query_one("#backup-restore-preview", Static)
            screen._review_restore()
            await until(lambda: calls["previews"] == 1)
            await pilot.pause()
            assert str(preview.render()).startswith("Reviewing")

            screen.query_one("#backup-rollback-password", Input).value = "edited"
            await pilot.pause()
            text = str(preview.render())
            assert "Review stopped because the form changed" in text
            assert "credential" not in text.lower()
            assert calls["passes"] == []
    finally:
        gate.set()
        await asyncio.to_thread(service.close)


@pytest.mark.asyncio
async def test_a_non_form_invalidation_during_the_check_shows_no_stop_line(
    tmp_path, monkeypatch
):
    """Invalidations that are not form edits say nothing about stopping (re-review M1).

    ``_select_required_safety``, ``_review_extraction`` and the poll's
    ``_show_credential_review`` also invalidate. They cancel a running check,
    but they are not "the form changed", so the preview shows neither stop
    line; the cancelled check's "Checking…" line is cleared, not left behind.
    """
    from textual.widgets import Select, Static

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    service, gate, calls = _blocking_service(
        tmp_path, monkeypatch, block_preview=False, block_pass=True
    )

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service))

    async def until(condition):
        async with asyncio.timeout(10):
            while not condition():
                await asyncio.sleep(0.02)

    app = Harness()
    try:
        async with app.run_test(size=(110, 44)) as pilot:
            screen = app.screen
            screen._show_mode("inspect")
            screen._inspection_id = "fixture-inspection"
            screen._inspection_summary = {"destination_slots": (), "profile_ids": ()}
            screen.query_one("#backup-restore-form").display = True
            screen.query_one("#backup-restore-mode", Select).value = "replace"
            await pilot.pause()
            preview = screen.query_one("#backup-restore-preview", Static)
            screen._review_restore()
            await until(lambda: "Checking which credentials" in str(preview.render()))
            # The worker shows the line before it calls the pass, so wait for
            # the pass itself too (a loaded host lost this race).
            await until(lambda: calls["passes"])
            cancel = calls["passes"][0]

            screen._invalidate()
            await pilot.pause()
            text = str(preview.render())
            assert cancel.is_set()
            assert "Stopped checking credentials" not in text
            assert "Review stopped" not in text
            assert "Checking which credentials" not in text
    finally:
        gate.set()
        await asyncio.to_thread(service.close)


@pytest.mark.asyncio
@pytest.mark.parametrize("leave", ["mode", "screen"])
async def test_leaving_inspect_during_the_check_stops_it_and_clears_its_line(
    tmp_path, monkeypatch, leave
):
    """A mode switch or leaving the screen voids a running check (PR #4078 review r1).

    Both bump the revision without ``_invalidate``, so the pass kept copying
    under its maintenance lease and, after a switch back to Inspect,
    "Checking which credentials…" stayed up with nothing running.
    """
    from textual.widgets import Select, Static

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    service, gate, calls = _blocking_service(
        tmp_path, monkeypatch, block_preview=False, block_pass=True
    )

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service))

    async def until(condition):
        async with asyncio.timeout(10):
            while not condition():
                await asyncio.sleep(0.02)

    app = Harness()
    try:
        async with app.run_test(size=(110, 44)) as pilot:
            screen = app.screen
            screen._show_mode("inspect")
            screen._inspection_id = "fixture-inspection"
            screen._inspection_summary = {"destination_slots": (), "profile_ids": ()}
            screen.query_one("#backup-restore-form").display = True
            screen.query_one("#backup-restore-mode", Select).value = "replace"
            await pilot.pause()
            preview = screen.query_one("#backup-restore-preview", Static)
            screen._review_restore()
            await until(lambda: calls["passes"])
            await until(lambda: "Checking which credentials" in str(preview.render()))
            cancel = calls["passes"][0]

            if leave == "screen":
                app.pop_screen()
                await pilot.pause()
                assert cancel.is_set()
                return
            screen._show_mode("copies")
            await pilot.pause()
            assert cancel.is_set()
            screen._show_mode("inspect")
            await pilot.pause()
            gate.set()
            await until(lambda: screen._restore_review_running is None)
            await pilot.pause()
            assert "Checking which credentials" not in str(preview.render())
    finally:
        gate.set()
        await asyncio.to_thread(service.close)
