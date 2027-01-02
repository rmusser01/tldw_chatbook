"""Private Library comparison and cited human review through the local owners."""

from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from Tests.Backup_Recovery.test_participant_lifetimes import local_root as local_root
from Tests.Subscriptions.test_radar_collection import setup as radar_setup
from Tests.Subscriptions.test_radar_insights import add
from tldw_chatbook.Backup_Recovery import storage_admission
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Notes.Notes_Library import NotesInteropService
from tldw_chatbook.Notes.notes_scope_service import NotesScopeService
from tldw_chatbook.Research_Workspace import (
    LocalResearchWorkspaceAdapter,
    QualifiedWorkspaceRef,
    WorkspaceDataSource,
)
from tldw_chatbook.Research_Workspace.quick_notes import ResearchNoteSaveRequest
from tldw_chatbook.Subscriptions import radar_analysis as analysis
from tldw_chatbook.Subscriptions.radar_review import ReviewSession
from tldw_chatbook.Workspaces.registry_service import LocalWorkspaceRegistryService

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]
setup = radar_setup
REF = QualifiedWorkspaceRef(WorkspaceDataSource.LOCAL, "lab")


@pytest.fixture
def library(tmp_path):
    work = WorkspaceDB(tmp_path / "work.db", client_id="research")
    registry = LocalWorkspaceRegistryService(work)
    for name in ("lab", "other"):
        registry.create_workspace(workspace_id=name, name=name)
    local = CharactersRAGDB(str(tmp_path / "notes.db"), client_id="research")
    notes = NotesScopeService(
        local_notes_service=NotesInteropService(
            base_db_directory=tmp_path, api_client_id="review", global_db_to_use=local
        ),
        server_service=None,
        policy_enforcer=None,
    )
    media = SimpleNamespace(
        get_media_detail=AsyncMock(
            return_value={"id": 7, "content": "Recall improved during practice."}
        )
    )
    membership = registry.link_membership(
        "lab", item_type="media", item_id="7", role="source", title="Study"
    )
    app = SimpleNamespace(
        workspace_registry_service=registry,
        notes_scope_service=notes,
        notes_user_id="research-user",
        media_reading_scope_service=media,
        service_policy_enforcer=Mock(),
    )
    port = LocalResearchWorkspaceAdapter(
        registry,
        media_scope_service=media,
        notes_scope_service=notes,
        notes_user_id=app.notes_user_id,
    )
    try:
        yield app, port, membership
    finally:
        work.close()
        local.close_connection()


async def make_note(port):
    created = await port.save_note(
        REF,
        ResearchNoteSaveRequest(
            title="Review",
            content="Private observation. Recall improved.",
            tags=("memory",),
        ),
    )
    return await port.get_note(REF, created.note_id)


async def test_only_approved_workspace_excerpts_and_live_evidence(
    setup, library, monkeypatch
):
    from tldw_chatbook.Subscriptions import radar_review as review

    db, _, sid, _, _ = setup
    app, port, media = library
    item = add(
        db, sid, "Memory", 1, abstract="Recall improved. Synaptic plasticity changed."
    )
    note = await make_note(port)
    session = review.ReviewSession(app, db, sid, lambda: True)
    sources = await session.catalog(REF)
    assert len(sources) == 2 and "on device" in review.DESTINATION
    with pytest.raises(PermissionError):
        await session.compare(REF, [item], sources, consent=False)
    with pytest.raises(PermissionError):
        await session.compare(
            QualifiedWorkspaceRef(WorkspaceDataSource.LOCAL, "other"),
            [item],
            sources,
            consent=True,
        )
    app.media_reading_scope_service.get_media_detail.assert_not_awaited()
    result = await session.compare(REF, [item], sources, consent=True)
    assert (
        "Overlap" in result.text
        and "Possible novelty" in result.text
        and "Missing evidence" in result.text
    )
    assert "Synaptic plasticity" in result.text and "Recall improved" in result.text
    assert (
        note.note_id in result.text
        and "media 7" in result.text
        and f"item {item}" in result.text
    )
    assert await port.get_note(REF, note.note_id) == note
    app.service_policy_enforcer.require_allowed.side_effect = PermissionError
    with pytest.raises(PermissionError):
        await session.validate(result)
    app.service_policy_enforcer.require_allowed.side_effect = None
    app.workspace_registry_service.unlink_membership(
        "lab", item_type="media", item_id="7", role="source"
    )
    with pytest.raises(PermissionError):
        await session.validate(result)
    monkeypatch.setattr(review, "retrieve", Mock(side_effect=ImportError))
    fallback = await session.compare(
        REF, [item], await session.catalog(REF), consent=True
    )
    assert "unavailable" in fallback.text and "Private observation" not in fallback.text
    db.delete_subscription(sid)
    with pytest.raises(PermissionError):
        await session.validate(fallback)


def paper(
    db,
    sid,
    n,
    *,
    sample="adults",
    method="randomized trial",
    finding="Recall improved.",
    question="Does sleep help?",
    context=None,
):
    fields = dict(
        method=method,
        sample=sample,
        findings=finding,
        question=question,
        opportunity="Test a larger group.",
    )
    # Preserve sentence boundaries between fixture metadata and findings.
    abstract = (
        f"{method} {sample}. {context or finding} {question} {fields['opportunity']}"
    )
    item = add(db, sid, f"Sleep study {n}", n, abstract=abstract)
    key = analysis._key(
        dict(
            source_id=sid,
            item_id=item,
            endpoint="local",
            model="m",
            title=f"Sleep study {n}",
            content=abstract,
        )
    )
    with db.transaction() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO radar_analysis_settings VALUES(?,?,?,?,?,0)",
            (sid, "local", "m", 5000, 1),
        )
        conn.execute(
            """INSERT INTO radar_jobs(job_key,source_id,item_id,endpoint,model,created,status,available,result,completed)
            VALUES(?,?,?,'local','m',0,'done',0,?,1)""",
            (key, sid, item, json.dumps(fields)),
        )
    return item


def correction(db, sid, item, n):
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO radar_events VALUES(?,?,?,?,?,?,?,?)",
            (
                sid,
                "10.1234/err",
                f"10.1234/{n}",
                "correction",
                "crossref",
                "2026-01-01",
                "https://example.org/err",
                item,
            ),
        )


async def test_pair_candidates_review_reopen_and_correction(setup):
    from contextlib import closing
    from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
    from tldw_chatbook.Subscriptions import radar_pairs as pairs

    db, _, sid, _, _ = setup
    a = paper(db, sid, 1)
    b = paper(db, sid, 2, finding="Recall declined.")
    first = pairs.inspect_pair(db, sid, a, b)
    assert first.kind == "contradiction" and first.status == "candidate"
    assert all(
        w in first.text
        for w in ("adults", "randomized trial", "Recall improved.", "Recall declined.")
    )
    fixtures = [
        ({}, "replication"),
        ({"sample": "children"}, "incomparable"),
        ({"finding": "Pain improved."}, "incomparable"),
        ({"method": "survey"}, "incomparable"),
        ({"finding": "Recall may improve."}, "uncertain"),
        ({"sample": ""}, "incomparable"),
    ]
    for n, (args, kind) in enumerate(fixtures, 3):
        assert pairs.inspect_pair(db, sid, a, paper(db, sid, n, **args)).kind == kind
    assert "Candidate contradiction" in pairs.briefing_reviews(db, [a, b])
    assert not pairs.briefing_reviews(db, [a])
    pairs.judge(db, first, "confirmed")
    with closing(SubscriptionsDB(db.db_path_str)) as reopened:
        again = pairs.inspect_pair(reopened, sid, b, a)
        assert again.status == "confirmed"
        assert "Reviewed · confirmed contradiction" in pairs.briefing_reviews(
            reopened, [a, b]
        )
        pairs.judge(reopened, again, "dismissed")
    assert pairs.inspect_pair(db, sid, a, b).status == "dismissed"
    assert "dismissed" in pairs.briefing_reviews(db, [a, b])
    correction(db, sid, b, 2)
    assert not pairs.briefing_reviews(db, [a, b])
    with pytest.raises(ValueError):
        pairs.judge(db, first, "confirmed")
    assert pairs.inspect_pair(db, sid, a, b).kind == "incomparable"


async def test_selective_synthesis_is_append_only_versioned_and_repeatable(
    setup, library
):
    from tldw_chatbook.Subscriptions import radar_review as review
    from tldw_chatbook.Subscriptions import radar_synthesis as synth

    db, _, sid, _, _ = setup
    app, port, media = library
    first = paper(db, sid, 1)
    second = paper(db, sid, 2, question="Does practice help?")
    note = await make_note(port)
    session = review.ReviewSession(app, db, sid, lambda: True)

    async def draft():
        result = await session.compare(
            REF, [first, second], await session.catalog(REF), consent=True
        )
        return await synth.propose(session, result, note.note_id)

    proposal = await draft()
    assert (
        "Does sleep help?" in proposal.diff and "Does practice help?" in proposal.diff
    )
    assert (
        "Hypothesis" in proposal.diff
        and "reviewed material" in proposal.diff
        and "https://example.org/1" in proposal.diff
    )
    assert await port.get_note(REF, note.note_id) == note
    await port.save_note(
        REF,
        ResearchNoteSaveRequest(
            title="New title",
            content="User edit",
            note_id=note.note_id,
            expected_version=note.version,
            tags=note.tags,
        ),
    )
    with pytest.raises(ValueError):
        await synth.accept(session, proposal, [0])
    changed = await synth.accept(session, await draft(), [0])
    assert (
        changed.content.startswith("User edit")
        and "Does sleep help?" in changed.content
    )
    assert changed.tags == note.tags and "Does practice help?" not in changed.content
    assert "Does sleep help?" not in (await draft()).diff
    correction(db, sid, first, 1)
    pending = await draft()
    assert (
        "correction" in pending.diff.lower()
        and "https://example.org/err" in pending.diff
    )
    with db.transaction() as conn:
        conn.execute("DELETE FROM subscription_items WHERE id=?", (second,))
    with pytest.raises(PermissionError):
        await synth.accept(session, pending, [0])
    stored = await port.get_note(REF, note.note_id)
    assert (stored.content, stored.version) == (changed.content, changed.version)


async def test_review_dialog_gates_scope_revisits_pairs_and_discards_changes(
    setup, library, monkeypatch
):
    import asyncio

    from textual.app import App
    from textual.widgets import SelectionList, Select, Static
    from tldw_chatbook.UI.Watchlists_Modules.radar_details import AnalysisDialog

    db, _, sid, _, _ = setup
    app, port, media = library
    first = paper(db, sid, 1)
    second = paper(db, sid, 2, finding="Recall declined.")
    note = await make_note(port)
    host = App()
    queue = analysis.AnalysisQueue(db, policy=app.service_policy_enforcer)
    route = SimpleNamespace(ready=False)
    async with host.run_test(size=(112, 42)) as pilot:
        from textual.widgets import Button

        async def press(selector):
            button = host.screen.query_one(selector, Button)
            button.focus()
            await pilot.press("enter")
            await pilot.pause()
            await host.workers.wait_for_complete()
            await pilot.pause()

        await host.push_screen(
            AnalysisDialog(
                queue, sid, lambda: True, route, {}, "pending", local_app=app
            )
        )
        await pilot.pause()
        await press("#analysis-review")
        screen = host.screen
        selected = screen.query_one("#review-papers", SelectionList)
        selected.select(first).select(second)
        await pilot.pause()
        await press("#review-pair")
        assert "contradiction" in str(screen.query_one("#pair-result", Static).content)
        await press("#review-confirm")
        assert "Confirmed" in str(screen.query_one("#pair-result", Static).content)
        screen.query_one("#review-workspace", Select).value = REF
        await pilot.pause()
        await host.workers.wait_for_complete()
        screen.query_one("#review-evidence", SelectionList).select_all()
        await pilot.pause()
        app.media_reading_scope_service.get_media_detail.assert_not_awaited()
        await press("#review-compare")
        assert "Overlap" in str(screen.query_one("#review-result", Static).content)
        screen.query_one("#review-target", Select).value = note.note_id
        await pilot.pause()

        async def press_during_recheck(selector):
            # Hold the periodic check across the keypress. The foreground
            # action must still verify the current inputs for itself.
            await host.workers.wait_for_complete()
            started = asyncio.Event()
            release = asyncio.Event()
            validate = screen.session.validate
            verified = []

            async def gated(result):
                if not started.is_set():
                    started.set()
                else:
                    verified.append(result)
                await release.wait()
                return await validate(result)

            with monkeypatch.context() as patch:
                patch.setattr(screen.session, "validate", gated)
                screen._recheck()
                try:
                    await asyncio.wait_for(started.wait(), 10)
                    screen.query_one(selector, Button).focus()
                    await pilot.press("enter")
                    await pilot.pause()
                    # A repeated input while the foreground check is blocked
                    # cannot restart it or trigger a second append.
                    screen.on_button_pressed(
                        Button.Pressed(screen.query_one(selector, Button))
                    )
                    # The action first reopens the workspace database off the loop.
                    async with asyncio.timeout(10):
                        while not verified:
                            await pilot.pause(0.01)
                    await pilot.pause()
                    assert len(verified) == 1
                finally:
                    release.set()
                await host.workers.wait_for_complete()
                await pilot.pause()

        await press_during_recheck("#review-draft")
        assert "Does sleep help?" in str(
            screen.query_one("#review-diff", Static).content
        )
        await press("#review-discard")
        assert await port.get_note(REF, note.note_id) == note
        await press("#review-draft")
        screen.query_one("#review-additions", SelectionList).focus()
        await pilot.press("home", "space")
        assert screen.query_one("#review-additions", SelectionList).selected == [0]
        await press_during_recheck("#review-accept")
        saved = await port.get_note(REF, note.note_id)
        assert (
            saved.version == note.version + 1
            and "Item 1" in saved.content
            and "Item 2" not in saved.content
        )
        await press("#review-compare")
        screen.query_one("#review-workspace", Select).value = QualifiedWorkspaceRef(
            WorkspaceDataSource.LOCAL, "other"
        )
        await pilot.pause()
        assert "Overlap" not in str(screen.query_one("#review-result", Static).content)


async def test_scope_revocation_during_retrieval_rejects_late_result(
    setup, library, monkeypatch
):
    from tldw_chatbook.Chat.rag_scope import RagScope
    from tldw_chatbook.Subscriptions import radar_review as review

    db, _, sid, _, _ = setup
    app, port, _ = library
    item = paper(db, sid, 1)
    await make_note(port)
    session = review.ReviewSession(app, db, sid, lambda: True)
    sources = await session.catalog(REF)

    def revoke(*_):
        app.workspace_registry_service.set_workspace_scope(
            "lab", RagScope(items=(), updated_at="now", empty_is_scoped=True)
        )
        return "Stale content"

    monkeypatch.setattr(review, "retrieve", revoke)
    with pytest.raises(PermissionError):
        await session.compare(REF, [item], sources, consent=True)
    assert not await session.catalog(REF)


async def test_publication_rechecks_pair_status_without_sending_review_to_model(
    setup, monkeypatch
):
    from tldw_chatbook import config

    settings = {"chat_defaults": {"provider": "local_llm", "model": "test-model"}}
    monkeypatch.setattr(config, "load_settings", lambda **_: settings)
    monkeypatch.setattr(
        config, "load_cli_config_and_ensure_existence", lambda **_: settings
    )
    from datetime import timedelta
    from Tests.Subscriptions.test_briefing_service import _FakeChat, _now
    from tldw_chatbook.Subscriptions import radar_pairs
    from tldw_chatbook.Subscriptions.briefing_service import generate_briefing

    db, _, sid, wid, _ = setup
    a, b = paper(db, sid, 1), paper(db, sid, 2)
    with db.transaction() as conn:
        conn.execute(
            "UPDATE subscription_items SET created_at=?",
            ((_now() - timedelta(hours=1)).isoformat(),),
        )
    pair = radar_pairs.inspect_pair(db, sid, a, b)
    radar_pairs.judge(db, pair, "confirmed")
    chat = _FakeChat(reply=f"Report [item {a}]")
    report = await generate_briefing(db, wid, chat=chat)
    assert report["status"] == "complete", report
    assert "confirmed replication" in db.get_briefing(report["id"])["body_markdown"]
    assert "confirmed replication" not in str(chat.calls)


async def test_synthesis_preserves_numeric_findings_and_selection_privacy(
    setup, library
):
    from tldw_chatbook.Subscriptions import (
        radar_review as review,
        radar_synthesis as synth,
    )

    db, _, sid, _, _ = setup
    app, port, _ = library
    item = paper(db, sid, 1, finding="Recall rose 15% ± 2%.")
    note = await make_note(port)
    session = review.ReviewSession(app, db, sid, lambda: True)
    sources = [s for s in await session.catalog(REF) if s.kind == "note"]
    result = await session.compare(REF, [item], sources, consent=True)
    proposal = await synth.propose(session, result, note.note_id)
    assert "15% ± 2%" in proposal.diff and "Private observation" not in proposal.diff
    app.media_reading_scope_service.get_media_detail.assert_not_awaited()
    app.notes_user_id = "another-user"
    with pytest.raises(PermissionError):
        await synth.accept(session, proposal, [0])
    assert await port.get_note(REF, note.note_id) == note


async def test_draft_uses_selected_excerpts_and_only_current_confirmations(
    setup, library
):
    from tldw_chatbook.Subscriptions import radar_pairs as pairs
    from tldw_chatbook.Subscriptions import radar_review as review
    from tldw_chatbook.Subscriptions import radar_synthesis as synth

    db, _, sid, _, _ = setup
    app, port, _ = library
    a, b = paper(db, sid, 1), paper(db, sid, 2, finding="Recall declined.")
    note = await make_note(port)
    session = review.ReviewSession(app, db, sid, lambda: True)
    media = [s for s in await session.catalog(REF) if s.kind == "media"]

    async def draft(items):
        result = await session.compare(REF, items, media, consent=True)
        return await synth.propose(session, result, note.note_id)

    confirmed = pairs.judge(db, pairs.inspect_pair(db, sid, a, b), "confirmed")
    matched = await draft([a])
    assert "Shared wording in 1/1" in matched.diff
    assert "Human-confirmed" not in matched.diff
    app.media_reading_scope_service.get_media_detail.return_value = {
        "id": 7,
        "content": "Confidential oceanography material.",
    }
    unmatched = await draft([a, b])
    assert (
        "No shared wording" in unmatched.diff and "Confidential" not in unmatched.diff
    )
    assert matched.additions[0].marker == unmatched.additions[0].marker
    assert "Human-confirmed contradiction" in unmatched.diff
    pairs.judge(db, confirmed, "dismissed")
    with pytest.raises(ValueError, match="Evidence changed"):
        await synth.accept(session, unmatched, [2])
    assert "Human-confirmed" not in (await draft([a, b])).diff
    pairs.judge(db, pairs.inspect_pair(db, sid, a, b), "confirmed")
    correction(db, sid, b, 2)
    assert "Human-confirmed" not in (await draft([a, b])).diff
    assert await port.get_note(REF, note.note_id) == note


async def test_the_library_catalog_leaves_no_workspace_lease(tmp_path, local_root):
    """A lease kept by a pool thread blocks every later Create backup."""
    db = WorkspaceDB(tmp_path / "workspaces.db")
    registry = LocalWorkspaceRegistryService(db)
    registry.create_workspace(workspace_id="lab", name="lab")
    app = SimpleNamespace(
        workspace_registry_service=registry,
        notes_scope_service=object(),
        media_reading_scope_service=object(),
        notes_user_id="research-user",
        service_policy_enforcer=Mock(),
    )
    await ReviewSession(app, None, 1, lambda: True).catalog(REF)

    with storage_admission._lock:
        kept = [
            lease
            for lease in storage_admission._live_leases
            if lease.resource_path == db.db_path
            and lease.resource_thread is not threading.current_thread()
        ]
    assert kept == []


@pytest.mark.parametrize("how", ["escape", "close"])
async def test_closing_the_review_while_it_works_keeps_the_app_open(
    setup, library, monkeypatch, how
):
    from textual.app import App
    from textual.widgets import Button, Select

    from tldw_chatbook.UI.Watchlists_Modules.radar_details import AnalysisDialog
    from tldw_chatbook.UI.Watchlists_Modules.radar_review_dialog import ReviewDialog

    db, _, sid, _, _ = setup
    app, port, _ = library
    paper(db, sid, 1)
    await make_note(port)
    host = App()
    queue = analysis.AnalysisQueue(db, policy=app.service_policy_enforcer)
    async with host.run_test(size=(112, 42)) as pilot:
        await host.push_screen(
            AnalysisDialog(
                queue,
                sid,
                lambda: True,
                SimpleNamespace(ready=False),
                {},
                "pending",
                local_app=app,
            )
        )
        await pilot.pause()
        host.screen.query_one("#analysis-review", Button).press()
        await pilot.pause()
        await host.workers.wait_for_complete()
        await pilot.pause()
        screen = host.screen
        assert isinstance(screen, ReviewDialog)
        started = asyncio.Event()

        async def slow(self, ref):
            started.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(ReviewSession, "catalog", slow)
        screen.query_one("#review-workspace", Select).value = REF
        await asyncio.wait_for(started.wait(), 10)
        if how == "escape":
            await pilot.press("escape")
        else:
            screen.query_one("#review-close", Button).press()
        async with asyncio.timeout(10):
            while screen.is_attached or not screen._review_worker.is_finished:
                await pilot.pause(0.01)
        await pilot.pause()
        assert host._exception is None
        assert isinstance(host.screen, AnalysisDialog)
