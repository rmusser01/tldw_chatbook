"""Local character-conversation projection and selected-branch search storage."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from tldw_chatbook.Character_Chat.character_conversation_navigation import (
    CharacterConversationCursor,
    CharacterConversationGroup,
    CharacterConversationPage,
    CharacterConversationRow,
    CharacterKeywordIndexStatus,
    CharacterKeywordSnapshot,
    CharacterRepairCandidate,
    CharacterRepairPage,
    CharacterRepairRequest,
    CharacterRepairResult,
    EligibleConversationDocument,
    LocalCharacterConversationTarget,
    ResolvedLocalCharacterKey,
    UnavailableCharacterReason,
    UnresolvedConversationKey,
)

if TYPE_CHECKING:
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB


class SelectedBranchEligibilityProjector:
    """Build the one canonical eligible document from one SQLite snapshot."""

    def __init__(self, database: CharactersRAGDB) -> None:
        """Capture the selected database's local authority without indexing.

        Args:
            database: Authoritative local conversation database.
        """
        self._database = database
        self._authority = database.get_local_authority_id()

    def project(
        self,
        conversation_id: str,
        *,
        connection: sqlite3.Connection | None = None,
    ) -> EligibleConversationDocument | None:
        """Return selected visible user/assistant text, failing closed on bad graphs.

        Args:
            conversation_id: Exact local conversation ID to project.
            connection: Optional caller-owned SQLite snapshot. Otherwise this
                method opens its own transaction on the selected database.

        Returns:
            Eligible content and the live revision read through that connection,
            or None for foreign/nonlocal/unresolved/deleted content or invalid
            branch graphs. The revision is not a stored search-document revision.
        """

        if connection is not None:
            return self._project(connection, conversation_id)
        with self._database.transaction() as snapshot:
            return self._project(snapshot, conversation_id)

    def _project(
        self, connection: sqlite3.Connection, conversation_id: str
    ) -> EligibleConversationDocument | None:
        authority = self._authority
        conversation = connection.execute(
            """
            SELECT conversations.id, conversations.title,
                   conversations.character_id,
                   conversations.assistant_kind,
                   conversations.assistant_authority_id,
                   conversations.runtime_backend,
                   conversations.active_leaf_message_id,
                   conversations.version
              FROM conversations
              JOIN character_cards AS card
                ON card.id = conversations.character_id
               AND card.deleted = 0
             WHERE conversations.id = ? AND conversations.deleted = 0
            """,
            (conversation_id,),
        ).fetchone()
        if (
            conversation is None
            or conversation["runtime_backend"] != "local"
            or conversation["assistant_kind"] != "character"
            or conversation["assistant_authority_id"] != authority
            or not isinstance(conversation["character_id"], int)
            or conversation["character_id"] < 1
        ):
            return None

        rows = connection.execute(
            """
            SELECT id, parent_message_id, role, content, deleted,
                   variant_of, is_selected_variant, timestamp, rowid
              FROM messages
             WHERE conversation_id = ?
             ORDER BY timestamp, rowid
            """,
            (conversation_id,),
        ).fetchall()
        live = {str(row["id"]): row for row in rows if not row["deleted"]}
        if not live:
            return None

        active_leaf = conversation["active_leaf_message_id"]
        if active_leaf is None:
            parent_ids = {
                str(row["parent_message_id"])
                for row in live.values()
                if row["parent_message_id"] is not None
                and str(row["parent_message_id"]) in live
            }
            leaves = [message_id for message_id in live if message_id not in parent_ids]
            if len(leaves) != 1:
                return None
            active_leaf = leaves[0]
        if not isinstance(active_leaf, str) or active_leaf not in live:
            return None

        ordered: list[sqlite3.Row] = []
        seen: set[str] = set()
        current_id: str | None = active_leaf
        while current_id is not None:
            if current_id in seen:
                return None
            seen.add(current_id)
            row = live.get(current_id)
            if row is None:
                return None
            ordered.append(row)
            parent = row["parent_message_id"]
            current_id = None if parent is None else str(parent)
        ordered.reverse()

        variant_groups: dict[str, list[sqlite3.Row]] = {}
        for candidate in live.values():
            variant_root = str(candidate["variant_of"] or candidate["id"])
            variant_groups.setdefault(variant_root, []).append(candidate)
        for row in ordered:
            variant_of = row["variant_of"]
            root_id = str(variant_of) if variant_of is not None else str(row["id"])
            group = variant_groups[root_id]
            if len(group) == 1 and variant_of is None:
                continue
            selected = [
                candidate
                for candidate in group
                if bool(candidate["is_selected_variant"])
            ]
            if len(selected) != 1 or selected[0]["id"] != row["id"]:
                return None

        eligible = [
            (str(row["id"]), str(row["content"]))
            for row in ordered
            if row["role"] in ("user", "assistant")
        ]
        if not eligible:
            return None
        title = str(conversation["title"] or "Untitled conversation")
        digest_input = json.dumps(
            {"policy": 1, "title": title, "messages": eligible},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        revision = self._read_revision(connection)
        target = LocalCharacterConversationTarget(
            character=ResolvedLocalCharacterKey(
                authority, int(conversation["character_id"])
            ),
            conversation_id=str(conversation["id"]),
        )
        return EligibleConversationDocument(
            target=target,
            title=title,
            body="\n\n".join(content for _message_id, content in eligible),
            source_revision=revision,
            eligibility_digest=hashlib.sha256(digest_input).hexdigest(),
        )

    @staticmethod
    def _read_revision(connection: sqlite3.Connection) -> int:
        try:
            row = connection.execute(
                "SELECT data_revision FROM character_conversation_search_revision "
                "WHERE singleton_id = 1"
            ).fetchone()
        except sqlite3.OperationalError:
            return 0
        return 0 if row is None else int(row[0])


class CharacterConversationSearchRepository:
    """SQLite-backed browse, Keyword, and repair operations for the façade."""

    _POLICY_VERSION = 1
    _BACKFILL_BATCH_SIZE = 128
    #: TASK-32309 workspace-wins: the Console Character section owns only
    #: global/Default-scope character conversations. A workspace-scoped
    #: character conversation belongs to its workspace's Console Tree node
    #: and must never also count/list under its character. (``c`` is the
    #: conversations table alias every read query below already uses.)
    _CHARACTER_SCOPE_SQL = (
        "(c.scope_type IS NULL OR c.scope_type = 'global' "
        "OR (c.scope_type = 'workspace' "
        "AND (c.workspace_id IS NULL OR c.workspace_id = 'workspace-default')))"
    )

    def __init__(
        self,
        database: CharactersRAGDB,
        *,
        current_character: ResolvedLocalCharacterKey | None = None,
        progress_callback: Callable[[int], None] | None = None,
    ) -> None:
        """Capture read-model dependencies without activating any index.

        Args:
            database: Authoritative selected local conversation database.
            current_character: Optional current card; foreign authority is ignored.
            progress_callback: Optional processed-count callback during explicit
                builds; callback failures produce a failed build, not partial READY.
        """

        self._database = database
        self._authority = database.get_local_authority_id()
        if (
            current_character is not None
            and current_character.data_authority_id != self._authority
        ):
            current_character = None
        self._current_character = current_character
        self._progress_callback = progress_callback
        self._projector = SelectedBranchEligibilityProjector(database)

    def recent_groups(
        self, *, group_limit: int = 4, row_limit: int = 5
    ) -> tuple[CharacterConversationGroup, ...]:
        """Return section-first recent groups, including the current live card.

        Args:
            group_limit: Integer section bound 1..4 (booleans rejected).
            row_limit: Integer rows-per-section bound 1..5 (booleans rejected).

        Returns:
            Bounded groups with exact totals and complete descending date order.
            An unavailable section is reserved when space permits.

        Raises:
            ValueError: Either bound is outside its supported range."""

        group_limit = self._bounded_limit(group_limit, maximum=4)
        row_limit = self._bounded_limit(row_limit, maximum=5)
        with self._database.transaction() as connection:
            current_card = self._resolved_current_card(connection)
            unavailable_total = self._unavailable_total(connection)
            reserve_unavailable = unavailable_total > 0 and (
                current_card is None or group_limit > 1
            )
            resolved_slots = (
                group_limit - int(current_card is not None) - int(reserve_unavailable)
            )
            summaries = self._recent_resolved_summaries(
                connection,
                exclude_character_id=(
                    None
                    if current_card is None
                    else self._current_character.character_id
                ),
                limit=resolved_slots,
            )

            groups: list[CharacterConversationGroup] = []
            if current_card is not None:
                groups.append(
                    self._resolved_group(
                        connection,
                        character_id=self._current_character.character_id,
                        character_label=str(current_card["name"]),
                        row_limit=row_limit,
                        is_current=True,
                    )
                )
            groups.extend(
                self._resolved_group(
                    connection,
                    character_id=int(summary["character_id"]),
                    character_label=str(summary["card_name"]),
                    row_limit=row_limit,
                    is_current=False,
                    total=int(summary["total"]),
                )
                for summary in summaries
            )
            if reserve_unavailable:
                groups.append(
                    self._unavailable_group(
                        connection, total=unavailable_total, row_limit=row_limit
                    )
                )
        return tuple(groups)

    def unavailable_page(
        self,
        *,
        offset: int = 0,
        limit: int = 20,
        query: str = "",
    ) -> CharacterConversationPage:
        """Return a bounded metadata-filtered page of unresolved local chats.

        Args:
            offset: Nonnegative integer row offset (booleans rejected).
            limit: Integer result bound 1..50 (booleans rejected).
            query: Text of at most 200 characters before stripping whitespace.
                Empty/whitespace text selects ordinary date browsing; LIKE
                metacharacters remain literal, never SQL or FTS instructions.

        Returns:
            Newest-first unresolved rows, exact filtered total and live revision.
            Continue with offset plus row count while below total; no keyset
            cursor is returned. Restart after source mutations.

        Raises:
            TypeError: Query is not text; objects are never coerced.
            ValueError: Query is overlong, or offset/limit is invalid."""

        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("offset must be a non-negative integer")
        limit = self._bounded_limit(limit, maximum=50)
        normalized_query = self._validated_query(query)
        with self._database.transaction() as connection:
            revision = self._revision(connection)
            total = self._unavailable_total(connection, query=normalized_query)
            sources = self._unavailable_sources(
                connection,
                limit=limit,
                offset=offset,
                query=normalized_query,
            )
        return CharacterConversationPage(
            rows=tuple(self._presentation_row(source) for source in sources),
            total=total,
            next_cursor=None,
            data_revision=revision,
        )

    def page_for_character(
        self,
        key: ResolvedLocalCharacterKey,
        *,
        cursor: CharacterConversationCursor | None = None,
        limit: int = 20,
    ) -> CharacterConversationPage:
        """Return a complete descending date-keyset page for one exact character.

        Args:
            key: Resolved local character identity; foreign keys return empty.
            cursor: Previous page's complete (last_modified, created_at, ID)
                boundary for this character, or None to start/restart.
            limit: Integer result bound 1..20 (booleans rejected).

        Returns:
            Rows, total, next cursor and live revision from one SQLite snapshot.
            Restart after mutations to discover rows moved before the boundary.

        Raises:
            ValueError: Limit is invalid."""

        limit = self._bounded_limit(limit, maximum=20)
        if key.data_authority_id != self._authority:
            return CharacterConversationPage((), 0, None, self._revision())
        cursor_sql = ""
        params: list[object] = [self._authority, key.character_id]
        if cursor is not None:
            cursor_sql = "AND (c.last_modified, c.created_at, c.id) < (?, ?, ?)"
            params.extend(
                [cursor.last_modified, cursor.created_at, cursor.conversation_id]
            )
        params.append(limit + 1)
        with self._database.transaction() as connection:
            revision = self._revision(connection)
            total = connection.execute(
                f"""
                SELECT COUNT(*)
                  FROM conversations AS c
                  JOIN character_cards AS card ON card.id = c.character_id
                 WHERE c.deleted = 0 AND card.deleted = 0
                   AND c.runtime_backend = 'local'
                   AND c.assistant_kind = 'character'
                   AND c.assistant_authority_id = ?
                   AND c.character_id = ?
                   AND {self._CHARACTER_SCOPE_SQL}
                """,
                (self._authority, key.character_id),
            ).fetchone()[0]
            sources = connection.execute(
                f"""
                SELECT c.id, c.title,
                       CAST(c.last_modified AS TEXT) AS last_modified,
                       CAST(c.created_at AS TEXT) AS created_at,
                       c.character_id,
                       c.assistant_id, c.assistant_authority_id,
                       c.runtime_backend, c.assistant_kind,
                       card.name AS card_name, card.deleted AS card_deleted
                  FROM conversations AS c
                  JOIN character_cards AS card ON card.id = c.character_id
                 WHERE c.deleted = 0 AND card.deleted = 0
                   AND c.runtime_backend = 'local'
                   AND c.assistant_kind = 'character'
                   AND c.assistant_authority_id = ?
                   AND c.character_id = ?
                   AND {self._CHARACTER_SCOPE_SQL}
                   {cursor_sql}
                 ORDER BY c.last_modified DESC, c.created_at DESC, c.id DESC
                 LIMIT ?
                """,
                tuple(params),
            ).fetchall()
        has_more = len(sources) > limit
        visible = sources[:limit]
        result_rows = tuple(self._presentation_row(source) for source in visible)
        next_cursor = None
        if has_more and result_rows:
            last = result_rows[-1]
            assert last.target is not None
            next_cursor = CharacterConversationCursor(
                last.last_modified, last.created_at, last.target.conversation_id
            )
        return CharacterConversationPage(result_rows, int(total), next_cursor, revision)

    def keyword_search(
        self,
        query: str,
        *,
        character: ResolvedLocalCharacterKey | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> CharacterConversationPage:
        """Search a retained ready corpus and revalidate against live source state.

        Args:
            query: Literal phrase text; blank or nontext input returns no rows.
            character: Optional exact character filter; foreign keys return empty.
            offset: Nonnegative integer result offset, not a date cursor.
            limit: Integer result bound 1..50 (booleans rejected).

        Returns:
            Relevance-ordered rows, exact eligible total and live data_revision.
            keyword_snapshot identifies the possibly older retained ready corpus.
            Changed/ineligible candidates are excluded before paging; a concurrent
            source change retries once, then fails closed with an absent page.

        Raises:
            ValueError: Offset or limit is invalid."""

        limit = self._bounded_limit(limit, maximum=50)
        if character is not None and character.data_authority_id != self._authority:
            return CharacterConversationPage((), 0, None, self._revision())
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            raise ValueError("offset must be a non-negative integer")
        if not isinstance(query, str) or not query.strip():
            revision = self._revision()
            return CharacterConversationPage(
                (), 0, None, revision, self.keyword_index_status()
            )
        for _attempt in range(2):
            if character is None:
                page = self._keyword_search_snapshot(query, offset=offset, limit=limit)
            else:
                page = self._keyword_search_snapshot(
                    query, character=character, offset=offset, limit=limit
                )
            if self._revision() == page.data_revision:
                return page
        revision = self._revision()
        return CharacterConversationPage(
            (), 0, None, revision, CharacterKeywordIndexStatus.ABSENT
        )

    def _keyword_search_snapshot(
        self,
        query: str,
        *,
        character: ResolvedLocalCharacterKey | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> CharacterConversationPage:
        match_query = '"' + query.strip().replace('"', '""') + '"'
        # CROSS JOIN pins the full-text matches as the outer loop. Without
        # statistics some SQLite versions run one MATCH per indexed chat instead.
        with self._database.transaction() as connection:
            revision = self._revision(connection)
            generation = connection.execute(
                """
                SELECT generation_id, policy_version, source_revision, completed_at
                  FROM character_conversation_search_generations
                 WHERE data_authority_id = ? AND status = 'ready'
                   AND policy_version <= ? AND source_revision <= ?
                   AND DATETIME(completed_at) IS NOT NULL
                 LIMIT 1
                """,
                (self._authority, self._POLICY_VERSION, revision),
            ).fetchone()
            if generation is None:
                status = self._keyword_status_for_revision(connection, revision)
                if status is CharacterKeywordIndexStatus.READY:
                    status = CharacterKeywordIndexStatus.FAILED
                return CharacterConversationPage((), 0, None, revision, status)
            search_params = (
                match_query,
                self._authority,
                generation["generation_id"],
                generation["source_revision"],
                character.character_id if character is not None else None,
                character.character_id if character is not None else None,
            )
            total = int(
                connection.execute(
                    f"""
                    SELECT COUNT(*)
                      FROM character_conversation_fts
                      CROSS JOIN character_conversation_search_documents AS d
                        ON d.document_id = character_conversation_fts.rowid
                      JOIN conversations AS c ON c.id = d.conversation_id
                      JOIN character_cards AS card ON card.id = c.character_id
                     WHERE character_conversation_fts MATCH ?
                       AND d.data_authority_id = ? AND d.generation_id = ?
                       AND d.source_revision = ?
                       AND (? IS NULL OR d.character_id = ?)
                       AND d.eligibility_digest = d.validated_eligibility_digest
                       AND NOT EXISTS (
                           SELECT 1 FROM character_conversation_search_dirty AS dirty
                            WHERE dirty.conversation_id = d.conversation_id
                              AND dirty.data_authority_id = d.data_authority_id
                              AND dirty.source_revision > d.source_revision
                       )
                       AND c.deleted = 0 AND card.deleted = 0
                       AND c.runtime_backend = 'local'
                       AND c.assistant_kind = 'character'
                       AND c.assistant_authority_id = d.data_authority_id
                       AND c.character_id = d.character_id
                       AND {self._CHARACTER_SCOPE_SQL}
                    """,
                    search_params,
                ).fetchone()[0]
            )
            validated: list[CharacterConversationRow] = []
            rejected = 0
            scanned = 0
            candidate_offset = offset
            batch_limit = limit
            while scanned < 50 and candidate_offset < total:
                candidates = self._keyword_candidates(
                    connection,
                    search_params=search_params,
                    limit=min(batch_limit, 50 - scanned),
                    offset=candidate_offset,
                    character_scope_sql=self._CHARACTER_SCOPE_SQL,
                )
                if not candidates:
                    break
                candidate_offset += len(candidates)
                scanned += len(candidates)
                batch_rejected = 0
                for candidate in candidates:
                    current = self._projector.project(
                        str(candidate["conversation_id"]), connection=connection
                    )
                    if (
                        current is None
                        or current.source_revision != revision
                        or current.eligibility_digest != candidate["eligibility_digest"]
                    ):
                        batch_rejected += 1
                        continue
                    validated.append(
                        self._presentation_row(
                            candidate, selected_excerpt=str(candidate["body"])[:240]
                        )
                    )
                rejected += batch_rejected
                if rejected == 0 or candidate_offset >= total:
                    break
                batch_limit = max(1, min(limit, total - candidate_offset))
            if rejected and (offset != 0 or candidate_offset < total):
                return CharacterConversationPage(
                    (), 0, None, revision, CharacterKeywordIndexStatus.FAILED
                )
            return CharacterConversationPage(
                tuple(validated[:limit]),
                total - rejected,
                None,
                revision,
                CharacterKeywordIndexStatus.READY,
                CharacterKeywordSnapshot(
                    str(generation["generation_id"]),
                    int(generation["policy_version"]),
                    int(generation["source_revision"]),
                    str(generation["completed_at"]),
                ),
            )

    @staticmethod
    def _keyword_candidates(
        connection: sqlite3.Connection,
        *,
        search_params: tuple[str, str, str, int, int | None, int | None],
        limit: int,
        offset: int,
        character_scope_sql: str,
    ) -> list[sqlite3.Row]:
        return connection.execute(
            f"""
            SELECT d.conversation_id, d.title, d.body,
                   d.eligibility_digest, d.source_revision,
                   CAST(c.last_modified AS TEXT) AS last_modified,
                   CAST(c.created_at AS TEXT) AS created_at,
                   c.character_id, c.assistant_id,
                   c.assistant_authority_id, c.runtime_backend,
                   c.assistant_kind, card.name AS card_name,
                   card.deleted AS card_deleted,
                   bm25(character_conversation_fts) AS search_rank
              FROM character_conversation_fts
              CROSS JOIN character_conversation_search_documents AS d
                ON d.document_id = character_conversation_fts.rowid
              JOIN conversations AS c ON c.id = d.conversation_id
              JOIN character_cards AS card ON card.id = c.character_id
             WHERE character_conversation_fts MATCH ?
               AND d.data_authority_id = ? AND d.generation_id = ?
               AND d.source_revision = ?
               AND (? IS NULL OR d.character_id = ?)
               AND d.eligibility_digest = d.validated_eligibility_digest
               AND NOT EXISTS (
                   SELECT 1 FROM character_conversation_search_dirty AS dirty
                    WHERE dirty.conversation_id = d.conversation_id
                      AND dirty.data_authority_id = d.data_authority_id
                      AND dirty.source_revision > d.source_revision
               )
               AND c.deleted = 0 AND card.deleted = 0
               AND c.runtime_backend = 'local'
               AND c.assistant_kind = 'character'
               AND c.assistant_authority_id = d.data_authority_id
               AND c.character_id = d.character_id
               AND {character_scope_sql}
             ORDER BY search_rank, c.last_modified DESC, c.id DESC
             LIMIT ? OFFSET ?
            """,
            (*search_params, limit, offset),
        ).fetchall()

    def repair_candidates(
        self, key: UnresolvedConversationKey, *, offset: int = 0, limit: int = 20
    ) -> CharacterRepairPage:
        """Page live cards admitted by the unresolved key's exact authority.

        Args:
            key: Unresolved local conversation to revalidate before enumeration.
            offset: Nonnegative row offset; use the previous page's next_offset.
            limit: Integer page size from 1 through 50 (booleans rejected).

        Returns:
            Candidates ordered by SQLite NOCASE name then ID, exact total and
            next offset, or an empty page if the key is foreign or no longer
            unresolved. Pages are independent snapshots: restart after a card
            rename, insertion, deletion, or repair. Names never confer identity.

        Raises:
            ValueError: Offset or limit is invalid.
        """

        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("offset must be a non-negative integer")
        limit = self._bounded_limit(limit, maximum=50)
        if key.data_authority_id != self._authority:
            return CharacterRepairPage((), 0, None)
        with self._database.transaction() as connection:
            conversation = connection.execute(
                "SELECT c.character_id, c.assistant_authority_id, "
                "card.id AS live_card_id FROM conversations AS c "
                "LEFT JOIN character_cards AS card "
                "ON card.id = c.character_id AND card.deleted = 0 "
                "WHERE c.id = ? AND c.deleted = 0 "
                "AND c.runtime_backend = 'local' AND c.assistant_kind = 'character'",
                (key.conversation_id,),
            ).fetchone()
            if conversation is None or self._is_resolved_conversation(conversation):
                return CharacterRepairPage((), 0, None)
            total = connection.execute(
                "SELECT COUNT(*) FROM character_cards WHERE deleted = 0"
            ).fetchone()[0]
            rows = connection.execute(
                "SELECT id, name, version FROM character_cards "
                "WHERE deleted = 0 ORDER BY name COLLATE NOCASE, id LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        candidates = tuple(
            CharacterRepairCandidate(
                ResolvedLocalCharacterKey(self._authority, int(row["id"])),
                str(row["name"]),
                int(row["version"]),
            )
            for row in rows
        )
        next_offset = offset + len(candidates)
        return CharacterRepairPage(
            candidates, total, next_offset if next_offset < total else None
        )

    def refresh_unresolved_evidence(
        self, key: UnresolvedConversationKey
    ) -> tuple[int, str] | None:
        """Read current unresolved evidence and its compare-and-set version.

        Args:
            key: Exact unresolved identity from the selected local authority.

        Returns:
            (conversation version, historical identity display text), or None
            if foreign, missing, deleted, nonlocal, or now resolved. Historical
            text is evidence only and must never select a replacement card."""

        if key.data_authority_id != self._authority:
            return None
        with self._database.transaction() as connection:
            row = connection.execute(
                "SELECT c.version, c.assistant_id, c.character_id, "
                "c.assistant_authority_id, card.id AS live_card_id "
                "FROM conversations AS c LEFT JOIN character_cards AS card "
                "ON card.id = c.character_id AND card.deleted = 0 "
                "WHERE c.id = ? AND c.deleted = 0 "
                "AND c.runtime_backend = 'local' AND c.assistant_kind = 'character'",
                (key.conversation_id,),
            ).fetchone()
            if row is None or self._is_resolved_conversation(row):
                return None
            historical = str(row["assistant_id"] or row["character_id"] or "Unknown")
            return int(row["version"]), historical

    def validated_preview_messages(
        self,
        target: LocalCharacterConversationTarget,
        *,
        data_revision: int,
        limit: int = 200,
    ) -> tuple[dict[str, Any], ...] | None:
        """Read a transcript only while its exact live identity remains valid.

        Args:
            target: Exact resolved local character conversation.
            data_revision: Live page revision, not a retained corpus revision.
            limit: Integer message bound 1..200 (booleans rejected).

        Returns:
            Oldest-first nondeleted message dictionaries, or None if revision,
            authority, card or conversation eligibility changed. This is a
            transcript preview, not the selected-branch Keyword document.

        Raises:
            ValueError: Limit is invalid."""

        limit = self._bounded_limit(limit, maximum=200)
        if target.character.data_authority_id != self._authority:
            return None
        with self._database.transaction() as connection:
            if self._revision(connection) != data_revision:
                return None
            owner = connection.execute(
                "SELECT c.deleted, c.runtime_backend, c.assistant_kind, "
                "c.assistant_authority_id, c.character_id, "
                "card.id AS live_card_id, card.deleted AS card_deleted "
                "FROM conversations AS c "
                "LEFT JOIN character_cards AS card ON card.id = c.character_id "
                "WHERE c.id = ?",
                (target.conversation_id,),
            ).fetchone()
            if (
                owner is None
                or bool(owner["deleted"])
                or owner["runtime_backend"] != "local"
                or owner["assistant_kind"] != "character"
                or owner["assistant_authority_id"] != self._authority
                or owner["character_id"] != target.character.character_id
                or owner["live_card_id"] is None
                or bool(owner["card_deleted"])
            ):
                return None
            rows = connection.execute(
                "SELECT m.* FROM messages AS m "
                "WHERE m.conversation_id = ? AND m.deleted = 0 "
                "ORDER BY m.timestamp ASC, m.id ASC LIMIT ?",
                (target.conversation_id, limit),
            ).fetchall()
        return tuple(dict(row) for row in rows)

    def repair(self, request: CharacterRepairRequest) -> CharacterRepairResult:
        """Compare-and-set one exact unresolved local conversation identity.

        Args:
            request: Explicitly confirmed replacement and conversation version.

        Returns:
            APPLIED after source update and derived-document invalidation;
            STALE_VERSION, NOT_FOUND or INVALID_CANDIDATE without a repair when
            validation fails. A resolved conversation cannot be repaired again."""

        if (
            request.unresolved.data_authority_id != self._authority
            or request.replacement.data_authority_id != self._authority
        ):
            return CharacterRepairResult.INVALID_CANDIDATE
        with self._database.transaction(immediate=True) as connection:
            candidate = connection.execute(
                "SELECT version FROM character_cards WHERE id = ? AND deleted = 0",
                (request.replacement.character_id,),
            ).fetchone()
            if candidate is None:
                return CharacterRepairResult.INVALID_CANDIDATE
            conversation = connection.execute(
                "SELECT c.version, c.character_id, c.assistant_authority_id, "
                "card.id AS live_card_id FROM conversations AS c "
                "LEFT JOIN character_cards AS card "
                "ON card.id = c.character_id AND card.deleted = 0 "
                "WHERE c.id = ? AND c.deleted = 0 "
                "AND c.runtime_backend = 'local' AND c.assistant_kind = 'character'",
                (request.unresolved.conversation_id,),
            ).fetchone()
            if conversation is None:
                return CharacterRepairResult.NOT_FOUND
            if self._is_resolved_conversation(conversation):
                return CharacterRepairResult.INVALID_CANDIDATE
            if int(conversation["version"]) != request.expected_conversation_version:
                return CharacterRepairResult.STALE_VERSION
            updated = connection.execute(
                """
                UPDATE conversations
                   SET character_id = ?, assistant_id = ?,
                       assistant_authority_id = ?, version = version + 1,
                       last_modified = ?, client_id = ?
                 WHERE id = ? AND version = ? AND deleted = 0
                   AND runtime_backend = 'local'
                   AND assistant_kind = 'character'
                """,
                (
                    request.replacement.character_id,
                    str(request.replacement.character_id),
                    self._authority,
                    self._database._get_current_utc_timestamp_iso(),
                    self._database.client_id,
                    request.unresolved.conversation_id,
                    request.expected_conversation_version,
                ),
            )
            if updated.rowcount != 1:
                return CharacterRepairResult.STALE_VERSION
            connection.execute(
                "DELETE FROM character_conversation_search_documents "
                "WHERE data_authority_id = ? AND conversation_id = ?",
                (self._authority, request.unresolved.conversation_id),
            )
        return CharacterRepairResult.APPLIED

    def _keyword_ready_snapshot_confirmed(self) -> bool:
        """Read-only probe: is the activated READY corpus already current?

        Mirrors the write path's READY determination using SELECTs only:
        the singleton is activated for this authority/policy, no live build
        lease exists, and the newest generation for the current source
        revision is READY. Any doubt (dormant singleton, authority/policy
        mismatch, live build, stale or missing generation) returns False and
        the caller runs the original write path, which re-reads and re-guards
        everything inside its own ``BEGIN IMMEDIATE`` -- so a writer racing
        this probe is caught there, never missed. (The write path's singleton
        UPDATE is itself unconditional rather than status-guarded, but in the
        probe-confirmed state it would only rewrite the identical values plus
        ``updated_at``, and nothing reads that timestamp.)

        Returns:
            True when ``ensure_keyword_index`` can only return READY as-is.
        """

        with self._database.transaction() as connection:
            state = connection.execute(
                "SELECT activated, data_authority_id, active_policy_version "
                "FROM character_conversation_search_state WHERE singleton_id = 1"
            ).fetchone()
            if (
                state is None
                or not int(state["activated"] or 0)
                or str(state["data_authority_id"] or "") != self._authority
                or str(state["active_policy_version"] or "")
                != str(self._POLICY_VERSION)
            ):
                return False
            active_build = connection.execute(
                "SELECT 1 FROM character_conversation_search_generations "
                "WHERE data_authority_id = ? AND status = 'building' "
                "AND lease_expires_at > CURRENT_TIMESTAMP LIMIT 1",
                (self._authority,),
            ).fetchone()
            if active_build is not None:
                return False
            current = connection.execute(
                "SELECT status FROM character_conversation_search_generations "
                "WHERE data_authority_id = ? AND policy_version = ? "
                "AND source_revision = ? ORDER BY rowid DESC LIMIT 1",
                (self._authority, self._POLICY_VERSION, self._revision(connection)),
            ).fetchone()
            return current is not None and str(current["status"]) == "ready"

    def ensure_keyword_index(self) -> CharacterKeywordIndexStatus:
        """Explicitly activate and build or maintain the local Keyword corpus.

        Returns:
            READY after complete fenced promotion/maintenance, BUILDING when
            another lease owns a build, or FAILED on a handled build/maintenance
            failure. Prior ready snapshots survive failed replacement builds.
            Construction alone never starts work; call from an owning worker.

        A read-only probe short-circuits the steady state: when the activated
        corpus is already READY for the current revision, no write transaction
        is opened at all (this used to take ``BEGIN IMMEDIATE`` plus the
        singleton UPDATE on every call).
        """

        if self._keyword_ready_snapshot_confirmed():
            return CharacterKeywordIndexStatus.READY
        with self._database.transaction(immediate=True) as connection:
            revision = self._revision(connection)
            connection.execute(
                "UPDATE character_conversation_search_state "
                "SET data_authority_id = ?, active_policy_version = ?, "
                "activated = 1, updated_at = CURRENT_TIMESTAMP "
                "WHERE singleton_id = 1",
                (self._authority, self._POLICY_VERSION),
            )
            active_build = connection.execute(
                "SELECT 1 FROM character_conversation_search_generations "
                "WHERE data_authority_id = ? AND status = 'building' "
                "AND lease_expires_at > CURRENT_TIMESTAMP LIMIT 1",
                (self._authority,),
            ).fetchone()
            if active_build is not None:
                return CharacterKeywordIndexStatus.BUILDING
            connection.execute(
                "DELETE FROM character_conversation_search_generations "
                "WHERE data_authority_id = ? AND status = 'building'",
                (self._authority,),
            )
            current = connection.execute(
                """
                SELECT generation_id, status
                  FROM character_conversation_search_generations
                 WHERE data_authority_id = ? AND policy_version = ?
                   AND source_revision = ?
                 ORDER BY rowid DESC LIMIT 1
                """,
                (self._authority, self._POLICY_VERSION, revision),
            ).fetchone()
            if current is not None and current["status"] == "ready":
                return CharacterKeywordIndexStatus.READY
            if current is not None:
                connection.execute(
                    "DELETE FROM character_conversation_search_generations "
                    "WHERE generation_id = ?",
                    (current["generation_id"],),
                )
            ready = connection.execute(
                "SELECT generation_id FROM character_conversation_search_generations "
                "WHERE data_authority_id = ? AND policy_version = ? "
                "AND status = 'ready' LIMIT 1",
                (self._authority, self._POLICY_VERSION),
            ).fetchone()
            if ready is not None:
                reconcile_generation = str(ready["generation_id"])
            else:
                reconcile_generation = None
                generation_id = str(uuid.uuid4())
                connection.execute(
                    """
                    INSERT INTO character_conversation_search_generations(
                        generation_id, data_authority_id, status,
                        policy_version, source_revision, lease_expires_at
                    ) VALUES(?, ?, 'building', ?, ?, DATETIME('now', '+5 minutes'))
                    """,
                    (
                        generation_id,
                        self._authority,
                        self._POLICY_VERSION,
                        revision,
                    ),
                )

        if reconcile_generation is not None:
            maintained = self._apply_dirty_generation(reconcile_generation)
            if maintained is not None:
                return maintained
            return self._reconcile_generation(reconcile_generation)

        try:
            processed = 0
            batch_processed = 0
            documents: list[EligibleConversationDocument] = []
            reported_at = time.monotonic()
            last_id = ""
            while True:
                with self._database.transaction() as connection:
                    ids = [
                        str(row[0])
                        for row in connection.execute(
                            """
                            SELECT c.id
                              FROM conversations AS c
                              JOIN character_cards AS card
                                ON card.id = c.character_id
                             WHERE c.deleted = 0 AND card.deleted = 0
                               AND c.runtime_backend = 'local'
                               AND c.assistant_kind = 'character'
                               AND c.assistant_authority_id = ?
                               AND c.id > ?
                             ORDER BY c.id
                             LIMIT 128
                            """,
                            (self._authority, last_id),
                        ).fetchall()
                    ]
                if not ids:
                    break
                last_id = ids[-1]
                for conversation_id in ids:
                    document = self._projector.project(conversation_id)
                    if document is not None:
                        documents.append(document)
                    processed += 1
                    batch_processed += 1
                    now = time.monotonic()
                    report_progress = (
                        batch_processed >= self._BACKFILL_BATCH_SIZE
                        or now - reported_at >= 1.0
                    )
                    if report_progress:
                        self._replace_documents(
                            generation_id, tuple(documents), processed=processed
                        )
                        documents.clear()
                        batch_processed = 0
                        if self._progress_callback is not None:
                            self._progress_callback(processed)
                        reported_at = now
                if len(ids) < self._BACKFILL_BATCH_SIZE:
                    break
            if batch_processed:
                self._replace_documents(
                    generation_id, tuple(documents), processed=processed
                )
            with self._database.transaction(immediate=True) as connection:
                self._require_build_ownership(connection, generation_id)
                if self._revision(connection) != revision:
                    connection.execute(
                        "UPDATE character_conversation_search_generations "
                        "SET status = 'failed', error_code = 'source_changed', "
                        "updated_at = CURRENT_TIMESTAMP "
                        "WHERE generation_id = ?",
                        (generation_id,),
                    )
                    connection.execute(
                        "DELETE FROM character_conversation_search_documents "
                        "WHERE generation_id = ?",
                        (generation_id,),
                    )
                    return CharacterKeywordIndexStatus.FAILED
                connection.execute(
                    "DELETE FROM character_conversation_search_generations "
                    "WHERE data_authority_id = ? AND generation_id != ? "
                    "AND status IN ('ready', 'failed')",
                    (self._authority, generation_id),
                )
                promoted = connection.execute(
                    "UPDATE character_conversation_search_generations "
                    "SET status = 'ready', processed_conversations = ?, "
                    "completed_at = CURRENT_TIMESTAMP, lease_expires_at = NULL, "
                    "updated_at = CURRENT_TIMESTAMP WHERE generation_id = ? "
                    "AND status = 'building'",
                    (processed, generation_id),
                )
                if promoted.rowcount != 1:
                    raise RuntimeError("Keyword build lost its promotion claim")
                connection.execute(
                    "DELETE FROM character_conversation_search_dirty "
                    "WHERE data_authority_id = ?",
                    (self._authority,),
                )
            return CharacterKeywordIndexStatus.READY
        except Exception:  # noqa: BLE001 - persist a typed failed generation for callers
            with self._database.transaction(immediate=True) as connection:
                failed = connection.execute(
                    "UPDATE character_conversation_search_generations "
                    "SET status = 'failed', error_code = 'build_failed', "
                    "lease_expires_at = NULL, updated_at = CURRENT_TIMESTAMP "
                    "WHERE generation_id = ? AND status = 'building'",
                    (generation_id,),
                )
                if failed.rowcount == 1:
                    connection.execute(
                        "DELETE FROM character_conversation_search_documents "
                        "WHERE generation_id = ?",
                        (generation_id,),
                    )
            return CharacterKeywordIndexStatus.FAILED

    def _require_build_ownership(
        self, connection: sqlite3.Connection, generation_id: str
    ) -> None:
        """Fence writes and promotion by the live SQLite generation claim."""

        owned = connection.execute(
            "SELECT 1 FROM character_conversation_search_generations "
            "WHERE generation_id = ? AND data_authority_id = ? "
            "AND policy_version = ? AND status = 'building' "
            "AND lease_expires_at > CURRENT_TIMESTAMP",
            (generation_id, self._authority, self._POLICY_VERSION),
        ).fetchone()
        if owned is None:
            raise RuntimeError("Keyword build claim expired or was superseded")

    def _require_ready_ownership(
        self, connection: sqlite3.Connection, generation_id: str
    ) -> None:
        """Do not maintain a replaced ready generation or race a rebuild."""

        owned = connection.execute(
            "SELECT 1 FROM character_conversation_search_generations "
            "WHERE generation_id = ? AND data_authority_id = ? "
            "AND policy_version = ? AND status = 'ready' "
            "AND NOT EXISTS (SELECT 1 FROM character_conversation_search_generations "
            "WHERE data_authority_id = ? AND status = 'building')",
            (generation_id, self._authority, self._POLICY_VERSION, self._authority),
        ).fetchone()
        if owned is None:
            raise RuntimeError("Keyword ready generation was superseded")

    def keyword_index_status(self) -> CharacterKeywordIndexStatus:
        """Read maintenance status for the current source revision and policy.

        Returns:
            Current status without starting work. ABSENT/FAILED can coexist with
            an older ready snapshot that keyword_search can still safely query."""

        with self._database.transaction() as connection:
            revision = self._revision(connection)
            return self._keyword_status_for_revision(connection, revision)

    def _keyword_status_for_revision(
        self, connection: sqlite3.Connection, revision: int
    ) -> CharacterKeywordIndexStatus:
        row = connection.execute(
            "SELECT status, lease_expires_at > CURRENT_TIMESTAMP AS lease_valid "
            "FROM character_conversation_search_generations "
            "WHERE data_authority_id = ? AND policy_version = ? "
            "AND source_revision = ? ORDER BY rowid DESC LIMIT 1",
            (self._authority, self._POLICY_VERSION, revision),
        ).fetchone()
        if row is not None:
            if row["status"] == "building" and not bool(row["lease_valid"]):
                return CharacterKeywordIndexStatus.FAILED
            return CharacterKeywordIndexStatus(str(row["status"]))
        failed = connection.execute(
            "SELECT 1 FROM character_conversation_search_generations "
            "WHERE data_authority_id = ? AND policy_version = ? "
            "AND status = 'failed' ORDER BY rowid DESC LIMIT 1",
            (self._authority, self._POLICY_VERSION),
        ).fetchone()
        if failed is not None:
            return CharacterKeywordIndexStatus.FAILED
        return CharacterKeywordIndexStatus.ABSENT

    def reconcile_keyword_index(self) -> CharacterKeywordIndexStatus:
        """Reconcile an already activated ready corpus against authoritative SQLite.

        Returns:
            ABSENT when dormant or without a compatible ready generation;
            otherwise the fenced reconciliation result. This never activates a
            dormant index or publishes partially processed content."""

        with self._database.transaction() as connection:
            state = connection.execute(
                "SELECT activated FROM character_conversation_search_state "
                "WHERE singleton_id = 1"
            ).fetchone()
            ready = connection.execute(
                "SELECT generation_id FROM character_conversation_search_generations "
                "WHERE data_authority_id = ? AND policy_version = ? "
                "AND status = 'ready' LIMIT 1",
                (self._authority, self._POLICY_VERSION),
            ).fetchone()
        if state is None or not state["activated"] or ready is None:
            return CharacterKeywordIndexStatus.ABSENT
        return self._reconcile_generation(str(ready["generation_id"]))

    def maintain_keyword_index(self) -> CharacterKeywordIndexStatus | None:
        """Apply only changed conversations to a ready corpus, for passive checks.

        Each changed conversation is projected once; every indexed row is also
        stamped with the new source revision, so the write grows with the corpus.
        Unlike ``ensure_keyword_index`` this never activates, builds or fully
        reconciles, and it opens no write transaction when nothing is dirty.
        ``keyword_search`` validates a retained corpus against live source rows,
        so a revision that moved without dirtying a conversation needs no write.

        Returns:
            None when there is nothing to apply (including no ready corpus);
            otherwise READY, or FAILED when the changes could not be applied.
        """

        with self._database.transaction() as connection:
            ready = connection.execute(
                "SELECT generation_id FROM character_conversation_search_generations "
                "WHERE data_authority_id = ? AND policy_version = ? "
                "AND status = 'ready' "
                "AND EXISTS (SELECT 1 FROM character_conversation_search_dirty "
                "WHERE data_authority_id = ?) "
                "AND NOT EXISTS (SELECT 1 FROM "
                "character_conversation_search_generations "
                "WHERE data_authority_id = ? AND status = 'building') LIMIT 1",
                (
                    self._authority,
                    self._POLICY_VERSION,
                    self._authority,
                    self._authority,
                ),
            ).fetchone()
        if ready is None:
            return None
        return self._apply_dirty_generation(str(ready["generation_id"]))

    def _apply_dirty_generation(
        self, generation_id: str
    ) -> CharacterKeywordIndexStatus | None:
        """Atomically replace/remove only ledger entries; return None if missed."""

        try:
            with self._database.transaction(immediate=True) as connection:
                self._require_ready_ownership(connection, generation_id)
                revision = self._revision(connection)
                dirty_exists = connection.execute(
                    "SELECT 1 FROM character_conversation_search_dirty "
                    "WHERE data_authority_id = ? LIMIT 1",
                    (self._authority,),
                ).fetchone()
                if dirty_exists is None:
                    return None
                processed = 0
                last_id = ""
                while True:
                    ids = [
                        str(row[0])
                        for row in connection.execute(
                            "SELECT conversation_id "
                            "FROM character_conversation_search_dirty "
                            "WHERE data_authority_id = ? AND conversation_id > ? "
                            "ORDER BY conversation_id LIMIT 128",
                            (self._authority, last_id),
                        ).fetchall()
                    ]
                    if not ids:
                        break
                    last_id = ids[-1]
                    for conversation_id in ids:
                        document = self._projector.project(
                            conversation_id, connection=connection
                        )
                        if document is None:
                            connection.execute(
                                "DELETE FROM character_conversation_search_documents "
                                "WHERE data_authority_id = ? AND generation_id = ? "
                                "AND conversation_id = ?",
                                (self._authority, generation_id, conversation_id),
                            )
                        else:
                            self._upsert_document(connection, generation_id, document)
                        processed += 1
                    if len(ids) < self._BACKFILL_BATCH_SIZE:
                        break
                connection.execute(
                    "UPDATE character_conversation_search_documents "
                    "SET source_revision = ? WHERE data_authority_id = ? "
                    "AND generation_id = ?",
                    (revision, self._authority, generation_id),
                )
                connection.execute(
                    "UPDATE character_conversation_search_generations "
                    "SET source_revision = ?, processed_conversations = "
                    "processed_conversations + ?, completed_at = CURRENT_TIMESTAMP, "
                    "updated_at = CURRENT_TIMESTAMP "
                    "WHERE generation_id = ? AND status = 'ready'",
                    (revision, processed, generation_id),
                )
                connection.execute(
                    "DELETE FROM character_conversation_search_dirty "
                    "WHERE data_authority_id = ?",
                    (self._authority,),
                )
                connection.execute(
                    "DELETE FROM character_conversation_search_generations "
                    "WHERE data_authority_id = ? AND generation_id != ? "
                    "AND status = 'failed'",
                    (self._authority, generation_id),
                )
            return CharacterKeywordIndexStatus.READY
        except Exception:  # noqa: BLE001 - maintenance is a typed boundary
            return CharacterKeywordIndexStatus.FAILED

    def _reconcile_generation(self, generation_id: str) -> CharacterKeywordIndexStatus:
        try:
            with self._database.transaction(immediate=True) as connection:
                self._require_ready_ownership(connection, generation_id)
                revision = self._revision(connection)
                processed = 0
                last_id = ""
                while True:
                    ids = [
                        str(row[0])
                        for row in connection.execute(
                            """
                            SELECT conversation_id FROM (
                                SELECT id AS conversation_id FROM conversations
                                 WHERE runtime_backend = 'local'
                                   AND assistant_kind = 'character'
                                UNION
                                SELECT conversation_id
                                  FROM character_conversation_search_documents
                                 WHERE data_authority_id = ? AND generation_id = ?
                            )
                             WHERE conversation_id > ?
                             ORDER BY conversation_id
                             LIMIT 128
                            """,
                            (self._authority, generation_id, last_id),
                        ).fetchall()
                    ]
                    if not ids:
                        break
                    last_id = ids[-1]
                    for conversation_id in ids:
                        document = self._projector.project(
                            conversation_id, connection=connection
                        )
                        if document is None:
                            connection.execute(
                                "DELETE FROM character_conversation_search_documents "
                                "WHERE data_authority_id = ? AND generation_id = ? "
                                "AND conversation_id = ?",
                                (self._authority, generation_id, conversation_id),
                            )
                        else:
                            self._upsert_document(connection, generation_id, document)
                        processed += 1
                    if len(ids) < self._BACKFILL_BATCH_SIZE:
                        break
                connection.execute(
                    "UPDATE character_conversation_search_documents "
                    "SET source_revision = ? WHERE data_authority_id = ? "
                    "AND generation_id = ?",
                    (revision, self._authority, generation_id),
                )
                connection.execute(
                    "UPDATE character_conversation_search_generations "
                    "SET source_revision = ?, processed_conversations = ?, "
                    "completed_at = CURRENT_TIMESTAMP, "
                    "updated_at = CURRENT_TIMESTAMP WHERE generation_id = ?",
                    (revision, processed, generation_id),
                )
                connection.execute(
                    "DELETE FROM character_conversation_search_dirty "
                    "WHERE data_authority_id = ?",
                    (self._authority,),
                )
                connection.execute(
                    "DELETE FROM character_conversation_search_generations "
                    "WHERE data_authority_id = ? AND generation_id != ? "
                    "AND status = 'failed'",
                    (self._authority, generation_id),
                )
            return CharacterKeywordIndexStatus.READY
        except Exception:  # noqa: BLE001 - reconciliation is a typed boundary
            return CharacterKeywordIndexStatus.FAILED

    def _replace_documents(
        self,
        generation_id: str,
        documents: tuple[EligibleConversationDocument, ...],
        *,
        processed: int,
    ) -> None:
        with self._database.transaction(immediate=True) as connection:
            self._require_build_ownership(connection, generation_id)
            for document in documents:
                self._upsert_document(connection, generation_id, document)
            connection.execute(
                "UPDATE character_conversation_search_generations "
                "SET processed_conversations = ?, "
                "lease_expires_at = DATETIME('now', '+5 minutes'), "
                "updated_at = CURRENT_TIMESTAMP WHERE generation_id = ? "
                "AND status = 'building'",
                (processed, generation_id),
            )

    @staticmethod
    def _upsert_document(
        connection: sqlite3.Connection,
        generation_id: str,
        document: EligibleConversationDocument,
    ) -> None:
        character = connection.execute(
            "SELECT name FROM character_cards WHERE id = ? AND deleted = 0",
            (document.target.character.character_id,),
        ).fetchone()
        if character is None:
            return
        connection.execute(
            """
            INSERT INTO character_conversation_search_documents(
                data_authority_id, conversation_id, character_id,
                character_label, title, body, eligibility_digest,
                validated_eligibility_digest, source_revision, generation_id
            ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(data_authority_id, generation_id, conversation_id)
            DO UPDATE SET character_id = excluded.character_id,
                          character_label = excluded.character_label,
                          title = excluded.title,
                          body = excluded.body,
                          eligibility_digest = excluded.eligibility_digest,
                          validated_eligibility_digest =
                              excluded.validated_eligibility_digest,
                          source_revision = excluded.source_revision
            """,
            (
                document.target.character.data_authority_id,
                document.target.conversation_id,
                document.target.character.character_id,
                str(character["name"]),
                document.title,
                document.body,
                document.eligibility_digest,
                document.eligibility_digest,
                document.source_revision,
                generation_id,
            ),
        )

    def _resolved_current_card(
        self, connection: sqlite3.Connection
    ) -> sqlite3.Row | None:
        if self._current_character is None:
            return None
        return connection.execute(
            "SELECT id, name FROM character_cards WHERE id = ? AND deleted = 0",
            (self._current_character.character_id,),
        ).fetchone()

    def _unavailable_total(
        self,
        connection: sqlite3.Connection,
        *,
        query: str = "",
    ) -> int:
        escaped_query = self._escape_like_query(query)
        query_pattern = f"%{escaped_query.casefold()}%"
        return int(
            connection.execute(
                f"""
                SELECT COUNT(*)
                  FROM conversations AS c
                  LEFT JOIN character_cards AS card ON card.id = c.character_id
                 WHERE c.deleted = 0 AND c.runtime_backend = 'local'
                   AND c.assistant_kind = 'character'
                   AND (c.assistant_authority_id IS NOT ?
                        OR typeof(c.character_id) != 'integer'
                        OR c.character_id < 1
                        OR card.id IS NULL OR card.deleted != 0)
                   AND {self._CHARACTER_SCOPE_SQL}
                   AND (? = ''
                        OR LOWER(COALESCE(c.title, '')) LIKE ? ESCAPE '\\'
                        OR LOWER(COALESCE(c.id, '')) LIKE ? ESCAPE '\\'
                        OR LOWER(COALESCE(c.assistant_id, '')) LIKE ? ESCAPE '\\'
                        OR LOWER(COALESCE(card.name, '')) LIKE ? ESCAPE '\\')
                """,
                (
                    self._authority,
                    escaped_query,
                    query_pattern,
                    query_pattern,
                    query_pattern,
                    query_pattern,
                ),
            ).fetchone()[0]
        )

    @staticmethod
    def _escape_like_query(query: str) -> str:
        """Escape a literal user query for SQLite LIKE with ``\\`` escape."""

        return query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")

    def _recent_resolved_summaries(
        self,
        connection: sqlite3.Connection,
        *,
        exclude_character_id: int | None,
        limit: int,
    ) -> list[sqlite3.Row]:
        if limit <= 0:
            return []
        return connection.execute(
            f"""
            SELECT c.character_id, card.name AS card_name,
                   COUNT(*) AS total,
                   MAX(CAST(c.last_modified AS TEXT)) AS latest
              FROM conversations AS c
              JOIN character_cards AS card
                ON card.id = c.character_id AND card.deleted = 0
             WHERE c.deleted = 0 AND c.runtime_backend = 'local'
               AND c.assistant_kind = 'character'
               AND c.assistant_authority_id = ?
               AND (? IS NULL OR c.character_id != ?)
               AND {self._CHARACTER_SCOPE_SQL}
             GROUP BY c.character_id, card.name
             ORDER BY latest DESC, c.character_id DESC
             LIMIT ?
            """,
            (
                self._authority,
                exclude_character_id,
                exclude_character_id,
                limit,
            ),
        ).fetchall()

    def _resolved_group(
        self,
        connection: sqlite3.Connection,
        *,
        character_id: int,
        character_label: str,
        row_limit: int,
        is_current: bool,
        total: int | None = None,
    ) -> CharacterConversationGroup:
        if total is None:
            total = int(
                connection.execute(
                    f"""
                    SELECT COUNT(*) FROM conversations AS c
                     WHERE c.deleted = 0 AND c.runtime_backend = 'local'
                       AND c.assistant_kind = 'character'
                       AND c.assistant_authority_id = ? AND c.character_id = ?
                       AND {self._CHARACTER_SCOPE_SQL}
                    """,
                    (self._authority, character_id),
                ).fetchone()[0]
            )
        sources = connection.execute(
            f"""
            SELECT c.id, c.title,
                   CAST(c.last_modified AS TEXT) AS last_modified,
                   CAST(c.created_at AS TEXT) AS created_at,
                   c.character_id, c.assistant_id, c.assistant_authority_id,
                   c.runtime_backend, c.assistant_kind,
                   card.name AS card_name, card.deleted AS card_deleted
              FROM conversations AS c
              JOIN character_cards AS card
                ON card.id = c.character_id AND card.deleted = 0
             WHERE c.deleted = 0 AND c.runtime_backend = 'local'
               AND c.assistant_kind = 'character'
               AND c.assistant_authority_id = ? AND c.character_id = ?
               AND {self._CHARACTER_SCOPE_SQL}
             ORDER BY c.last_modified DESC, c.created_at DESC, c.id DESC
             LIMIT ?
            """,
            (self._authority, character_id, row_limit),
        ).fetchall()
        key = ResolvedLocalCharacterKey(self._authority, character_id)
        return CharacterConversationGroup(
            key=key,
            character_label=character_label,
            rows=tuple(self._presentation_row(source) for source in sources),
            total=total,
            is_current=is_current,
        )

    def _unavailable_group(
        self,
        connection: sqlite3.Connection,
        *,
        total: int,
        row_limit: int,
    ) -> CharacterConversationGroup:
        sources = self._unavailable_sources(
            connection,
            limit=row_limit,
            offset=0,
        )
        return CharacterConversationGroup(
            key=UnresolvedConversationKey(
                self._authority, "unavailable-character-conversations"
            ),
            character_label="Chats with unavailable characters",
            rows=tuple(self._presentation_row(source) for source in sources),
            total=total,
            is_current=False,
        )

    def _unavailable_sources(
        self,
        connection: sqlite3.Connection,
        *,
        limit: int,
        offset: int,
        query: str = "",
    ) -> list[sqlite3.Row]:
        escaped_query = self._escape_like_query(query)
        query_pattern = f"%{escaped_query.casefold()}%"
        return connection.execute(
            f"""
            SELECT c.id, c.title,
                   CAST(c.last_modified AS TEXT) AS last_modified,
                   CAST(c.created_at AS TEXT) AS created_at,
                   c.character_id,
                   c.assistant_id, c.assistant_authority_id,
                   c.runtime_backend, c.assistant_kind,
                   card.name AS card_name, card.deleted AS card_deleted
              FROM conversations AS c
              LEFT JOIN character_cards AS card ON card.id = c.character_id
             WHERE c.deleted = 0 AND c.runtime_backend = 'local'
               AND c.assistant_kind = 'character'
               AND (c.assistant_authority_id IS NOT ?
                    OR typeof(c.character_id) != 'integer'
                    OR c.character_id < 1
                    OR card.id IS NULL OR card.deleted != 0)
               AND {self._CHARACTER_SCOPE_SQL}
               AND (? = ''
                    OR LOWER(COALESCE(c.title, '')) LIKE ? ESCAPE '\\'
                    OR LOWER(COALESCE(c.id, '')) LIKE ? ESCAPE '\\'
                    OR LOWER(COALESCE(c.assistant_id, '')) LIKE ? ESCAPE '\\'
                    OR LOWER(COALESCE(card.name, '')) LIKE ? ESCAPE '\\')
             ORDER BY c.last_modified DESC, c.created_at DESC, c.id DESC
             LIMIT ? OFFSET ?
            """,
            (
                self._authority,
                escaped_query,
                query_pattern,
                query_pattern,
                query_pattern,
                query_pattern,
                limit,
                offset,
            ),
        ).fetchall()

    def _presentation_row(
        self, source: Any, *, selected_excerpt: str = ""
    ) -> CharacterConversationRow:
        source_keys = source.keys()
        conversation_id = str(
            source["conversation_id"]
            if "conversation_id" in source_keys
            else source["id"]
        )
        card_name = source["card_name"]
        card_deleted = source["card_deleted"]
        character_id = source["character_id"]
        authority = source["assistant_authority_id"]
        label = str(card_name or source["assistant_id"] or "Unavailable character")
        title = str(source["title"] or "Untitled conversation")
        modified = str(source["last_modified"])
        resolved = (
            authority == self._authority
            and isinstance(character_id, int)
            and character_id > 0
            and card_name is not None
            and not card_deleted
        )
        if resolved:
            target = LocalCharacterConversationTarget(
                ResolvedLocalCharacterKey(self._authority, int(character_id)),
                conversation_id,
            )
            return CharacterConversationRow.resolved(
                target,
                character_label=label,
                title=title,
                last_modified=modified,
                created_at=str(source["created_at"]),
                is_current=target.character == self._current_character,
                selected_excerpt=selected_excerpt,
            )
        if card_name is None:
            reason = UnavailableCharacterReason.MISSING_CARD
        elif card_deleted:
            reason = UnavailableCharacterReason.DELETED_CARD
        elif authority is None:
            reason = UnavailableCharacterReason.AMBIGUOUS_LEGACY_LINK
        else:
            reason = UnavailableCharacterReason.MISSING_CHARACTER_AUTHORITY_LINK
        return CharacterConversationRow.unavailable(
            UnresolvedConversationKey(self._authority, conversation_id),
            reason=reason,
            character_label=label,
            title=title,
            last_modified=modified,
            created_at=str(source["created_at"]),
            selected_excerpt=selected_excerpt,
        )

    def _revision(self, connection: sqlite3.Connection | None = None) -> int:
        if connection is not None:
            row = connection.execute(
                "SELECT data_revision FROM character_conversation_search_revision "
                "WHERE singleton_id = 1"
            ).fetchone()
            return int(row[0])
        return self._database.get_character_conversation_search_revision()

    def _is_resolved_conversation(self, source: Any) -> bool:
        return (
            source["assistant_authority_id"] == self._authority
            and isinstance(source["character_id"], int)
            and source["character_id"] > 0
            and source["live_card_id"] is not None
        )

    @staticmethod
    def _validated_query(value: object) -> str:
        if not isinstance(value, str):
            raise TypeError("query must be text")
        if len(value) > 200:
            raise ValueError("query must not exceed 200 characters")
        return value.strip()

    @staticmethod
    def _bounded_limit(value: int, *, maximum: int) -> int:
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 1 <= value <= maximum
        ):
            raise ValueError(f"limit must be between 1 and {maximum}")
        return value
