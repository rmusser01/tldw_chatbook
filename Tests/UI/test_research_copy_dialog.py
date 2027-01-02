"""Mounted Copy actions require a frozen confirmation and a completed receipt."""

from types import SimpleNamespace

import pytest
from textual.widgets import Button, Input, Select, Static

from Tests.app_module_patches import patch_app_global
from Tests.Research_Workspace.test_copy_service import ItemOwner
from Tests.Research_Workspace.test_server_migration_receipts import RecordingServer
from Tests.UI.library_quit_guard_support import _settings_without_splash, _until
from Tests.UI.test_research_chat_region import build_research_app, open_chat
from tldw_chatbook.Research_Workspace.contracts import QualifiedWorkspaceRef
from tldw_chatbook.Research_Workspace.copy_manifest import (
    ResearchCopyCandidate,
    ResearchCopyPreflightBuilder,
)
from tldw_chatbook.Research_Workspace.copy_models import (
    CopyConflictChoice,
    CopyItemKind,
    CopyOwnerRef,
    CopyTreatment,
    ResearchCopyItem,
    ResearchCopyManifest,
    ResearchCopyStatus,
)
from tldw_chatbook.Research_Workspace.copy_receipts import (
    CopyReceiptConflict,
    ResearchCopyReceiptStore,
)
from tldw_chatbook.Research_Workspace.copy_service import ResearchCopyService
from tldw_chatbook.Research_Workspace.server_migration_receipts import (
    ServerMigrationReceiptService,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


@pytest.mark.parametrize("completed", (True, False))
async def test_copy_and_share_opens_sharing_only_after_completed_copy(
    tmp_path, monkeypatch, completed
):
    app, _, _ = build_research_app(tmp_path, monkeypatch)
    planned = []
    executed = []
    shares = []
    target = QualifiedWorkspaceRef(
        "server", "server-copy-test", "profile-1", "principal-1"
    )

    async def preflight(source, destination, *, target_name):
        assert destination == target
        item = ResearchCopyItem(
            CopyOwnerRef(source, "artifact", "42", version=1),
            "copy_content",
            estimated_bytes=500,
        )
        manifest = ResearchCopyManifest(
            source, target, (item,), "2026-11-24T19:00:00Z", target_name
        )
        planned.append(manifest)
        return manifest

    async def execute(manifest, confirmation, **_kwargs):
        confirmation.validate(manifest)
        executed.append(manifest)
        status = (
            ResearchCopyStatus.COMPLETED
            if completed
            else ResearchCopyStatus.PARTIALLY_COMPLETED
        )
        return SimpleNamespace(
            manifest=manifest,
            items=(),
            status=status,
            server_migration_finalized=completed,
        )

    async def recover(_ref):
        return ()

    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(60, 20)) as pilot:
            screen, _ = await open_chat(app, pilot)
            current = screen.controller.selected_ref
            screen.copy_workspace = SimpleNamespace(
                new_server_target=lambda: target,
                preflight_copy=preflight,
                list_history=recover,
                service=SimpleNamespace(execute_copy=execute),
            )

            async def share(ref, *, draft=None):
                shares.append((ref, draft))

            monkeypatch.setattr(screen, "_open_research_sharing", share)
            screen.query_one("#research-workspace-actions", Button).press()
            await _until(
                pilot,
                lambda: bool(app.screen.query("#research-action-copy-server-share")),
                "Local workspace actions",
            )
            assert not app.screen.query("#research-action-share")
            app.screen.query_one("#research-action-copy-server-share", Button).press()
            await _until(
                pilot,
                lambda: bool(app.screen.query("#research-copy-name")),
                "Server target form",
            )
            app.screen.query_one(
                "#research-copy-name", Input
            ).value = "Copy of reading group"
            app.screen.query_one("#research-copy-share-settings", Button).press()
            await _until(
                pilot,
                lambda: bool(app.screen.query("#research-share-target")),
                "optional share settings",
            )
            app.screen.query_one("#research-share-target", Input).value = "17"
            app.screen.query_one("#research-share-create", Button).press()
            await _until(
                pilot,
                lambda: bool(app.screen.query("#research-copy-preview")),
                "returned to Copy",
            )
            app.screen.query_one("#research-copy-preview", Button).press()
            await _until(
                pilot,
                lambda: bool(app.screen.query("#research-copy-confirm")),
                "frozen Copy preview",
            )
            await _until(
                pilot,
                lambda: any(
                    "500 bytes" in str(widget.render())
                    for widget in app.screen.query(Static)
                ),
                "Copy size disclosure",
            )
            preview = " ".join(
                str(widget.render()) for widget in app.screen.query(Static)
            )
            assert (
                "500" in preview
                and "Device-only" in preview
                and "Copy content" in preview
            )
            assert not executed and not shares
            app.screen.query_one("#research-copy-confirm", Button).press()
            if completed:
                await _until(
                    pilot, lambda: bool(shares), "completed destination sharing"
                )
                assert shares[0][0] == target and shares[0][1].scope_id == 17
            else:
                await _until(
                    pilot,
                    lambda: bool(app.screen.query("#research-copy-receipt-status")),
                    "partial receipt",
                )
                assert not shares
            assert executed == planned and screen.controller.selected_ref == current


async def test_copy_and_share_can_omit_blocked_media_for_a_new_server_workspace(
    tmp_path, monkeypatch
):
    app, _, _ = build_research_app(tmp_path, monkeypatch)
    target = QualifiedWorkspaceRef(
        "server", "b5abc8e3-b12e-4caa-9238-280394803454", "profile-1", "principal-1"
    )
    owner = ItemOwner(target)
    remote = RecordingServer()
    revisions = []
    shared = []
    service = ResearchCopyService(
        ResearchCopyReceiptStore(app.workspace_registry_service.db),
        lambda item, _: owner if item.source.kind is CopyItemKind.ARTIFACT else None,
        assert_current=lambda _: None,
        migrations=ServerMigrationReceiptService(lambda _: remote),
    )

    async def preflight(source, destination, candidates=None, *, target_name):
        if candidates is None:
            candidates = (
                ResearchCopyCandidate(CopyOwnerRef(source, "artifact", "report", 1)),
                ResearchCopyCandidate(CopyOwnerRef(source, "media", "5", 1)),
            )
        manifest = ResearchCopyPreflightBuilder().build(
            source,
            destination,
            candidates,
            available={CopyItemKind.ARTIFACT: frozenset({CopyTreatment.CONTENT})},
            created_at="2026-11-24T19:00:00Z",
            target_name=target_name,
        )
        revisions.append(manifest)
        return manifest

    async def share(ref, *, draft=None):
        shared.append(ref)

    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(60, 20)) as pilot:
            screen, _ = await open_chat(app, pilot)
            screen.copy_workspace = SimpleNamespace(
                new_server_target=lambda: target,
                preflight_copy=preflight,
                service=service,
            )
            monkeypatch.setattr(screen, "_open_research_sharing", share)
            screen.query_one("#research-workspace-actions", Button).press()
            await _until(
                pilot,
                lambda: bool(app.screen.query("#research-action-copy-server-share")),
                "Local workspace actions",
            )
            app.screen.query_one("#research-action-copy-server-share", Button).press()
            await _until(
                pilot,
                lambda: bool(app.screen.query("#research-copy-preview")),
                "Server target",
            )
            app.screen.query_one("#research-copy-preview", Button).press()
            await _until(
                pilot,
                lambda: bool(app.screen.query("#research-copy-choice-1 SelectCurrent")),
                "first Copy preview",
            )
            original = app.screen
            assert original.query_one("#research-copy-confirm", Button).disabled
            original.query_one(
                "#research-copy-choice-1", Select
            ).value = CopyConflictChoice.OMIT
            original.query_one("#research-copy-resolve", Button).press()
            await _until(
                pilot,
                lambda: (
                    app.screen is not original
                    and bool(app.screen.query("#research-copy-confirm"))
                ),
                "revised Copy preview",
            )
            assert len(revisions) == 2
            first, reviewed = revisions
            assert first.manifest_hash != reviewed.manifest_hash
            assert first.items[1].treatment is CopyTreatment.BLOCKED
            assert reviewed.items[1].treatment is CopyTreatment.OMIT
            assert owner.saved == {} and remote.session is None and shared == []
            confirm = app.screen.query_one("#research-copy-confirm", Button)
            assert not confirm.disabled
            confirm.press()
            await _until(pilot, lambda: bool(shared), "sharing after finalization")
            assert shared == [target]
            receipt = await service.get_copy_receipt(
                reviewed.transfer_id, workspace=target
            )
            assert receipt.status is ResearchCopyStatus.COMPLETED
            assert receipt.server_migration_finalized
            assert [row.owner_id for row in owner.saved.values()] == ["created-report"]
            assert len(remote.accepted) == 1


async def test_workspace_actions_export_the_reviewed_local_bundle(
    tmp_path, monkeypatch
):
    from dataclasses import replace
    from zipfile import ZipFile

    from Tests.Research_Workspace.test_workspace_export import _LocalOwner

    app, _, _ = build_research_app(tmp_path, monkeypatch)
    target = tmp_path / "workspace-bundle.zip"
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(100, 30)) as pilot:
            screen, _ = await open_chat(app, pilot)
            fixture = _LocalOwner()
            fixture.ref = screen.controller.selected_ref
            fixture.notes = tuple(
                replace(note, ref=fixture.ref) for note in fixture.notes
            )
            port = screen.controller.port_for_data_source(fixture.ref.data_source)
            monkeypatch.setattr(port, "list_sources", fixture.list_sources)
            monkeypatch.setattr(port, "list_notes", fixture.list_notes)
            monkeypatch.setattr(port, "list_outputs", fixture.list_outputs)
            monkeypatch.setattr(port, "get_note", fixture.get_note)
            monkeypatch.setattr(
                app.workspace_registry_service,
                "get_item_memberships",
                fixture.get_item_memberships,
            )

            screen.query_one("#research-workspace-actions", Button).press()
            await _until(
                pilot,
                lambda: bool(app.screen.query("#research-action-export")),
                "Export action",
            )
            app.screen.query_one("#research-action-export", Button).press()
            await _until(
                pilot,
                lambda: bool(app.screen.query("#confirm-button")),
                "Export review",
            )
            assert not target.exists()
            app.screen.query_one("#confirm-button", Button).press()
            await _until(
                pilot, lambda: bool(app.screen.query("#filename-input")), "File picker"
            )
            app.screen.query_one("#filename-input", Input).value = str(target)
            app.screen.query_one("#select", Button).press()
            await _until(pilot, target.exists, "Export written")
            with ZipFile(target) as bundle:
                assert b"Reviewed notes" in bundle.read("items/1-note.md")
                manifest = bundle.read("manifest.md")
                assert (
                    b"Metadata only" in manifest and b"Device preferences" in manifest
                )
                assert b"Device-only body" not in manifest


async def test_workspace_actions_reopen_completed_receipt_without_resuming(
    tmp_path, monkeypatch
):
    app, _, _ = build_research_app(tmp_path, monkeypatch)
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(84, 24)) as pilot:
            screen, _ = await open_chat(app, pilot)
            ref = screen.controller.selected_ref
            target = QualifiedWorkspaceRef(
                "server", "completed-copy", "profile", "account"
            )
            item = ResearchCopyItem(
                CopyOwnerRef(ref, "artifact", "41", version=1), "copy_content"
            )
            manifest = ResearchCopyManifest(
                ref, target, (item,), "2026-11-24T19:00:00Z"
            )
            receipt = SimpleNamespace(
                manifest=manifest, items=(), status=ResearchCopyStatus.COMPLETED
            )

            async def history(workspace):
                assert workspace == ref
                return (receipt,)

            async def get_receipt(transfer_id, *, workspace):
                assert (transfer_id, workspace) == (manifest.transfer_id, ref)
                return receipt

            screen.copy_workspace = SimpleNamespace(
                list_history=history,
                service=SimpleNamespace(get_copy_receipt=get_receipt),
            )
            screen.query_one("#research-workspace-actions", Button).press()
            await _until(
                pilot,
                lambda: bool(app.screen.query("#research-action-receipts")),
                "workspace actions",
            )
            app.screen.query_one("#research-action-receipts", Button).press()
            await _until(
                pilot,
                lambda: bool(app.screen.query("#research-copy-open-receipt")),
                "receipt history",
            )
            await pilot.pause()
            app.screen.query_one(
                "#research-copy-receipt-select", Select
            ).value = manifest.transfer_id
            app.screen.query_one("#research-copy-open-receipt", Button).press()
            await _until(
                pilot,
                lambda: bool(app.screen.query("#research-copy-receipt-status")),
                "completed receipt opened",
            )
            assert "Completed" in str(
                app.screen.query_one("#research-copy-receipt-status", Static).render()
            )
            assert not app.screen.query("#research-copy-resume")


async def test_one_action_omits_every_unsupported_item_and_rows_show_titles(
    tmp_path, monkeypatch
):
    app, _, _ = build_research_app(tmp_path, monkeypatch)
    target = QualifiedWorkspaceRef(
        "server", "b5abc8e3-b12e-4caa-9238-280394803454", "profile-1", "principal-1"
    )
    owner, remote, revisions = ItemOwner(target), RecordingServer(), []
    service = ResearchCopyService(
        ResearchCopyReceiptStore(app.workspace_registry_service.db),
        lambda item, _: owner if item.source.kind is CopyItemKind.ARTIFACT else None,
        assert_current=lambda _: None,
        migrations=ServerMigrationReceiptService(lambda _: remote),
    )

    async def preflight(source, destination, candidates=None, *, target_name):
        if candidates is None:
            candidates = (
                ResearchCopyCandidate(
                    CopyOwnerRef(source, "artifact", "report", 1), title="Field report"
                ),
                *(
                    ResearchCopyCandidate(
                        CopyOwnerRef(source, "media", str(number), 1),
                        title=f"[b]Paper {number}[/i]",
                    )
                    for number in range(3)
                ),
                ResearchCopyCandidate(CopyOwnerRef(source, "media", "untitled", 1)),
            )
        revisions.append(
            ResearchCopyPreflightBuilder().build(
                source,
                destination,
                candidates,
                available={CopyItemKind.ARTIFACT: frozenset({CopyTreatment.CONTENT})},
                created_at="2026-11-24T19:00:00Z",
                target_name=target_name,
            )
        )
        return revisions[-1]

    def shown():
        return "\n".join(str(widget.render()) for widget in app.screen.query(Static))

    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(100, 30)) as pilot:
            screen, _ = await open_chat(app, pilot)
            screen.copy_workspace = SimpleNamespace(
                new_server_target=lambda: target,
                preflight_copy=preflight,
                service=service,
            )
            screen.query_one("#research-workspace-actions", Button).press()
            for selector, step in (
                ("#research-action-copy-server", "Local workspace actions"),
                ("#research-copy-preview", "Server target"),
                ("#research-copy-omit-unsupported", "first Copy preview"),
            ):
                await _until(
                    pilot,
                    lambda selector=selector: bool(app.screen.query(selector)),
                    step,
                )
                button = app.screen.query_one(selector, Button)
                if selector != "#research-copy-omit-unsupported":
                    button.press()
            first = app.screen
            assert first.query_one("#research-copy-confirm", Button).disabled
            assert "1 to copy · 4 unsupported · 0 left out" in shown()
            assert "Field report" in shown() and "[b]Paper 2[/i]" in shown()
            assert "media untitled" in shown()
            assert len(revisions) == 1

            button.press()
            await _until(
                pilot,
                lambda: (
                    app.screen is not first
                    and bool(app.screen.query("#research-copy-confirm"))
                ),
                "revised Copy preview",
            )
            assert "1 to copy · 0 unsupported · 4 left out" in shown()
            assert "[b]Paper 2[/i]" in shown()
            assert not app.screen.query("#research-copy-omit-unsupported")
            assert owner.saved == {}
            app.screen.query_one("#research-copy-confirm", Button).press()
            await _until(
                pilot,
                lambda: bool(app.screen.query("#research-copy-receipt-status")),
                "Copy receipt",
            )
            assert "4 of 5 items left out" in shown()
            assert "artifact Field report · verified" in shown()
            assert "media [b]Paper 2[/i] · left out" in shown()
            assert len(owner.saved) == 1


async def test_keep_all_existing_items_leaves_the_choices_already_made():
    from textual.app import App

    from tldw_chatbook.UI.Research_Workspace_Modules.copy_dialog import (
        ResearchCopyPreview,
    )

    source = QualifiedWorkspaceRef("server", "source", "profile-1", "principal-1")
    target = QualifiedWorkspaceRef("local", "target")

    def build(choices):
        return ResearchCopyPreflightBuilder().build(
            source,
            target,
            tuple(
                ResearchCopyCandidate(
                    CopyOwnerRef(source, "artifact", str(position), 1),
                    destination=CopyOwnerRef(target, "artifact", f"old-{position}", 1)
                    if position < 4
                    else None,
                    conflict=choices.get(position),
                )
                for position in range(5)
            ),
            available={CopyItemKind.ARTIFACT: frozenset({CopyTreatment.CONTENT})},
            created_at="2026-11-24T19:00:00Z",
        )

    app = App()
    async with app.run_test(size=(140, 45)) as pilot:
        results = []
        first = build({0: CopyConflictChoice.COPY_AS_NEW})
        await app.push_screen(ResearchCopyPreview(first), results.append)
        picked = app.screen.query_one("#research-copy-choice-1", Select)
        picked.value = CopyConflictChoice.COPY_AS_NEW
        await pilot.pause()
        app.screen.query_one("#research-copy-keep-existing", Button).press()
        await _until(pilot, lambda: bool(results), "the choices")
        assert results == [
            {
                0: CopyConflictChoice.COPY_AS_NEW,
                1: CopyConflictChoice.COPY_AS_NEW,
                2: CopyConflictChoice.KEEP_DESTINATION,
                3: CopyConflictChoice.KEEP_DESTINATION,
            }
        ]

        reviewed = build(results[0])
        await app.push_screen(ResearchCopyPreview(reviewed))
        assert not app.screen.query("#research-copy-keep-existing")
        assert not app.screen.query_one("#research-copy-confirm", Button).disabled
        assert [item.actionable for item in reviewed.items] == [
            True,
            True,
            False,
            False,
            True,
        ]


async def test_a_copy_that_another_window_runs_says_when_to_try_again(
    tmp_path, monkeypatch
):
    app, _, _ = build_research_app(tmp_path, monkeypatch)
    messages = []
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(100, 30)) as pilot:
            screen, _ = await open_chat(app, pilot)

            async def busy(_ref):
                raise CopyReceiptConflict("owned by another worker")

            screen.copy_workspace = SimpleNamespace(list_history=busy)
            monkeypatch.setattr(
                screen, "notify", lambda text, **_: messages.append(text)
            )
            screen.query_one("#research-workspace-actions", Button).press()
            await _until(
                pilot,
                lambda: bool(app.screen.query("#research-action-receipts")),
                "workspace actions",
            )
            app.screen.query_one("#research-action-receipts", Button).press()
            await _until(pilot, lambda: bool(messages), "plain message")
            assert "Wait two minutes" in messages[0]


async def test_a_paused_import_shows_the_workspace_and_a_repeat_says_what_it_kept(
    tmp_path, monkeypatch
):
    from Tests.Research_Workspace.test_workspace_import import _artifact_bundle
    from tldw_chatbook.Chatbooks.local_chatbook_service import LocalChatbookService
    from tldw_chatbook.UI.Research_Workspace_Modules.workspace_export import (
        import_local_workspace,
    )

    app, _, _ = build_research_app(tmp_path, monkeypatch)
    registry = app.workspace_registry_service
    bundle, messages = _artifact_bundle(tmp_path), []
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(100, 30)) as pilot:
            screen, _ = await open_chat(app, pilot)
            app.local_chatbook_service = LocalChatbookService(
                registry_path=tmp_path / "chatbooks.json"
            )
            monkeypatch.setattr(
                screen, "notify", lambda text, **_: messages.append(text)
            )

            async def run(name):
                answers = [bundle, name]

                async def answer(_dialog):
                    return answers.pop(0)

                with monkeypatch.context() as patch:
                    patch.setattr(app, "push_screen_wait", answer)
                    await import_local_workspace(screen, lambda: True)

            with monkeypatch.context() as patch:

                def locked(*_args, **_kwargs):
                    raise RuntimeError("locked")

                patch.setattr(registry, "link_membership", locked)
                await run("Reading")
            assert "Import paused" in messages.pop()
            names = {row.name for row in screen.controller.catalog_state.workspaces}
            assert "Reading" in names

            await run("Another name")
            [message] = messages
            assert "existing workspace “Reading”" in message
            assert "name you typed was not used" in message
