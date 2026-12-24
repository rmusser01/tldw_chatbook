"""Ephemeral comparison of two verified product revisions."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, repr=False)
class NativeReview:
    """Owner-issued comparison. Never put the displayed records into diagnostics."""

    local: dict
    home: dict
    witness: tuple
    choices: tuple[str, ...] = ("home", "local")

    def confirm(self, decision: Decision) -> str:
        """Require a fresh read of exactly the versions the user compared."""
        previous, choice = decision
        if previous != self or choice not in self.choices:
            raise ValueError("The comparison changed. Review both versions again.")
        return choice


Decision = tuple[NativeReview, str]


async def review_notes(service, db, scope, target, decision):
    """Reopen the held Notes history under current deletion and credential fences."""
    from ..Notes.notes_first_link_store import NotesFirstLinkStore
    from . import manual_database_notes, notes_first_link
    from .notes_purge_sync import NotesPurgeSync

    with manual_database_notes._source(service, db, scope, target) as source:
        if not source.selection:
            raise ValueError("Notes sync is not enabled")
        await source.negotiate(enable=False)
        writer, revision, admit = source.attach()
        purges = NotesPurgeSync(
            writer,
            state_repository=source.state,
            workspace_scope=scope["workspace_scope"],
            admit=admit,
            recovery_scope=source.selection["purge_scope"],
        )
        with notes_first_link._source(writer, admit) as check:
            if not await purges.reconcile():
                raise ValueError("Notes recovery is unavailable")
            state = NotesFirstLinkStore(writer, check_scope=check).get()
            if not state or not state.review_object_id:
                return None
            if state.enrollment_revision != revision or state.phase not in (
                "remote",
                "catch_up",
            ):
                raise ValueError("The Notes checkpoint changed")
            cut = state.frontier if state.phase == "remote" else state.catch_up_frontier
            if cut is None:
                raise ValueError("No verified Notes history")
            remote = notes_first_link.NotesFirstLinkRemote(
                writer,
                check_scope=check,
                server_owner_user_id=state.server_owner_user_id,
            )
            with remote._source() as guard:
                history, reservation = await remote._verified_history(
                    state.review_object_id, cut, 100, 1000, guard
                )
                owner = remote._review(history, cut, guard, reservation)
                with db.transaction() as cursor:
                    linked = cursor.execute(
                        """SELECT 1 FROM note_sync_replica_heads WHERE server_profile_id=?
                        AND authenticated_principal_id=? AND dataset_id=? AND object_id=?""",
                        (*writer.replica.scope, state.review_object_id),
                    ).fetchone()
                if linked:
                    return owner.review_edit(history[-1], cut, decision)
                # First link has different choices and a durable adoption witness.
                opened = owner.open(history, frontier=cut)
                review = NativeReview(
                    opened["local"],
                    opened["remote"],
                    (opened["review_id"], cut),
                    opened["choices"],
                )
                if decision is not None:
                    choice = review.confirm(decision)
                    owner.confirm(
                        opened["review_id"], history, choice=choice, frontier=cut
                    )
                return review


async def review_chat(service, db, scope, target, decision):
    """Replay the held Chat revision up to a verified frontier without moving cursors."""
    import asyncio
    from . import manual_chat as chat

    with chat._source(
        service, db, scope, target, source_type=chat._ChatSource
    ) as source:
        if not source.selection:
            raise ValueError("Chat sync is not enabled")
        await source.negotiate()
        from ..Backup_Recovery.participants import run_finite_local_worker

        owner = await asyncio.to_thread(
            run_finite_local_worker, chat._local, source, source.attach
        )
        hold = await asyncio.to_thread(
            run_finite_local_worker, chat._local, source, owner.first_hold
        )
        if not hold:
            return None
        if hold[1] != "chat_local_change":
            raise ValueError("This hold requires Chat recovery")
        frontier = await chat._frontier(source, owner)
        files = source.selection.get("attachments")
        token = frontier.initial_pull_cursor if files else "0"
        if not token or hold[0] > frontier.through_server_cursor:
            raise ValueError("Missing Chat history")
        found = None
        previous = 0
        for _ in range(1000):
            with source.request() as client:
                page = await client.pull_sync_v2_envelopes(
                    dataset_id=owner.dataset_id,
                    device_id=source.device,
                    domains=list(chat.DOMAINS),
                    cursor=token,
                    page_size=100,
                    include_own_changes=False,
                )
            source.check()
            if (
                page.dataset_id != owner.dataset_id
                or not page.next_cursor
                or token == page.next_cursor
                or len(page.envelopes) > 100
            ):
                raise ValueError("Invalid Chat page")
            if not files:
                chat._validate_page(page, source, int(token), 100)
            for event in page.envelopes:
                if (
                    event.dataset_id != owner.dataset_id
                    or event.device_id == source.device
                    or event.status != "accepted"
                    or event.apply_status != "applied"
                    or event.domain not in chat.DOMAINS
                    or type(event.server_cursor) is not int
                    or not previous
                    < event.server_cursor
                    <= frontier.through_server_cursor
                    or event.server_sequence not in (None, event.server_cursor)
                ):
                    raise ValueError("Chat history changed")
                previous = event.server_cursor
                if previous == hold[0]:
                    found = event
                elif found and (event.domain, event.object_id) == (
                    found.domain,
                    found.object_id,
                ):
                    raise ValueError("The home has a newer conversation")
            if previous == frontier.through_server_cursor or not page.has_more:
                break
            token = page.next_cursor
        if (
            not found
            or previous != frontier.through_server_cursor
            or (await chat._frontier(source, owner)).through_server_cursor != previous
        ):
            raise ValueError("Chat review needs current history")
        return await asyncio.to_thread(
            chat._local, source, owner.review_edit, found, decision
        )


async def review_media(service, db, scope, target, decision):
    """Verify the existing Media selection without authorizing additional transfers."""
    from . import manual_media as media
    from .media_originals import review_originals

    with media._source(
        service, db, scope, target, source_type=media._MediaSource
    ) as source:
        if not source.selection:
            raise ValueError("Media sync is not enabled")
        with source.provider.sync_client_for_principal(
            source.server, source.principal
        ) as client:
            selected = await source.negotiate(client, enabling=False)
            dataset = selected["dataset_id"]
            return await review_originals(
                client,
                db,
                media.media_owner_scope(source.server, source.principal, dataset),
                dict(dataset_id=dataset, device_id=source.device),
                source.check_transfer,
                decision,
            )
