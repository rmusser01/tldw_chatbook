"""Local academic sources and publication evidence owned by SubscriptionsDB."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from uuid import uuid4

from ..Research_Interop.radar_models import Publication as Publication
from ..Research_Interop.radar_models import OPENALEX_PREFIX, RadarProfile, openalex_key
from ..Utils.input_validation import validate_text_input

if TYPE_CHECKING:
    from .Subscriptions_DB import SubscriptionsDB


@dataclass(frozen=True)
class SavedProfile:
    profile: RadarProfile
    revision: int
    paused: bool
    frequency: int


@dataclass(frozen=True)
class Resolution:
    work_id: int | None
    conflict: bool = False


# Old clients derived an incomplete DOI from legacy archive/category IDs.
# Project the correct candidate without changing aliases, decisions or items.
# UNION also deduplicates the same claim if a replay has quarantined it.
_CONFLICTS = """
WITH claims AS (
    SELECT source_id,provider,record_id,version,doi FROM radar_conflicts
    WHERE (:source IS NULL OR source_id=:source)
    UNION
    SELECT source_id,provider,record_id,version,'10.48550/arxiv.' || lower(record_id)
    FROM radar_observations
    WHERE (:source IS NULL OR source_id=:source) AND provider='arxiv'
      AND instr(record_id,'/')>0 AND doi LIKE '10.48550/arxiv.%'
      AND doi <> '10.48550/arxiv.' || lower(record_id)
)
"""


class RadarStore:
    """Join an enclosing collection transaction when one is already active."""

    def __init__(self, db: SubscriptionsDB) -> None:
        self.db = db

    @staticmethod
    def _settings(profile: RadarProfile, frequency: int, paused: bool) -> str:
        if (
            type(frequency) is not int
            or not 1 <= frequency <= 31536000
            or type(paused) is not bool
        ):
            raise ValueError("Invalid monitoring settings")
        # Revalidate copies created through unvalidated model_copy updates.
        validated = RadarProfile.model_validate(profile.model_dump())
        if validated.unsupported():
            raise ValueError("Unsupported provider restrictions")
        return validated.model_dump_json()

    def create(
        self,
        name: str,
        profile: RadarProfile,
        *,
        frequency: int = 86400,
        paused: bool = False,
    ) -> int:
        """Reserve an opaque, inactive API subscription until confirmation."""
        if (
            not isinstance(name, str)
            or not name.strip()
            or not validate_text_input(name, 256)
        ):
            raise ValueError("Invalid subscription name")
        settings = self._settings(profile, frequency, paused)
        with self.db.transaction(immediate=True) as conn:
            source = conn.execute(
                """INSERT INTO subscriptions(name,type,source,check_frequency,is_paused,is_active)
                   VALUES (?,'api',?,?,?,0) RETURNING id""",
                (name.strip(), f"radar:{uuid4()}", frequency, paused),
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO radar_profiles(source_id,settings) VALUES (?,?)",
                (source, settings),
            )
            return source

    def authorized(self, source: int, *, revision: int | None = None) -> bool:
        """Check live local execution authority, independently of scheduler state."""
        return (
            self.db.conn.execute(
                """SELECT 1 FROM radar_profiles p JOIN subscriptions s ON s.id=p.source_id
               JOIN watchlist_sources m ON m.subscription_id=s.id
               JOIN watchlists w ON w.id=m.watchlist_id
               WHERE s.id=? AND s.type='api' AND s.source GLOB 'radar:*'
               AND s.is_active=1 AND s.is_paused=0 AND w.is_active=1
               AND (? IS NULL OR p.revision=?) LIMIT 1""",
                (source, revision, revision),
            ).fetchone()
            is not None
        )

    def get(self, source: int) -> SavedProfile:
        """Load the current revision and the subscription-owned clock."""
        with self.db.transaction() as conn:
            row = conn.execute(
                """SELECT settings,revision,is_paused,check_frequency FROM radar_profiles
                   JOIN subscriptions ON subscriptions.id=source_id WHERE source_id=?""",
                (source,),
            ).fetchone()
            if row is None:
                raise KeyError(source)
            return SavedProfile(
                RadarProfile.model_validate_json(row[0]), row[1], bool(row[2]), row[3]
            )

    def edit(
        self,
        source: int,
        revision: int,
        profile: RadarProfile,
        *,
        frequency: int,
        paused: bool,
    ) -> None:
        """Reject stale edits before changing either the clock or provider cursors."""
        settings = self._settings(profile, frequency, paused)
        with self.db.transaction(immediate=True) as conn:
            previous = self.get(source)
            changed = conn.execute(
                """UPDATE radar_profiles SET revision=revision+1,settings=?
                   WHERE source_id=? AND revision=?""",
                (settings, source, revision),
            )
            if not changed.rowcount:
                raise ValueError("Stale academic profile revision")
            if previous.profile != profile:
                # A new page size only moves page boundaries. Keep the completed
                # dates, or the days since the last lookback are never requested.
                # A finished window is a receipt, so only an unfinished one restarts.
                resized = previous.profile.model_copy(update={"limit": profile.limit})
                conn.execute(
                    """DELETE FROM radar_progress WHERE source_id=? AND (? OR
                       CASE WHEN json_valid(cursor)
                       THEN json_extract(cursor,'$.state')='page_limit' ELSE 1 END)""",
                    (source, resized != profile),
                )
                conn.execute(
                    """UPDATE radar_progress SET cursor=json_set(cursor,'$.page',1,
                       '$.seen',json('[]'),'$.expected_total',NULL,
                       '$.skip_invalid',json(iif(
                       coalesce(json_extract(cursor,'$.skip_invalid'),0)
                       OR json_extract(cursor,'$.skipped')>0,'true','false')),
                       '$.skipped',0)
                       WHERE source_id=? AND json_extract(cursor,'$.state')
                       NOT IN ('complete','stale')""",
                    (source,),
                )
            conn.execute(
                "UPDATE subscriptions SET check_frequency=?,is_paused=? WHERE id=?",
                (frequency, paused, source),
            )

    def conflict_counts(self, source: int | None = None) -> dict[int, int]:
        """Count distinct unresolved identifier claims, including pre-fix records."""
        return dict(
            self.db.conn.execute(
                _CONFLICTS + "SELECT source_id,count(*) FROM claims GROUP BY source_id",
                {"source": source},
            )
        )

    def conflicts(self, source: int, offset: int = 0, limit: int = 20) -> list[dict]:
        """Read both claims in stable order for a local, read-only review."""
        rows = self.db.conn.execute(
            _CONFLICTS
            + """
            SELECT c.*,w.doi AS original,coalesce(f.title,o.title) AS title
            FROM claims c
            LEFT JOIN radar_aliases a USING(provider,record_id)
            LEFT JOIN radar_works w ON w.id=a.work_id
            LEFT JOIN radar_conflicts f USING(source_id,provider,record_id,version,doi)
            LEFT JOIN radar_observations o ON o.source_id=c.source_id AND o.provider=c.provider
              AND o.record_id=c.record_id AND o.version=c.version AND o.doi=w.doi
            ORDER BY c.provider,c.record_id,c.version,c.doi LIMIT :limit OFFSET :offset""",
            {
                "source": source,
                "limit": min(100, max(1, limit)),
                "offset": max(0, offset),
            },
        )
        return [dict(row) for row in rows]

    def _binding(
        self, source: int, paper: Publication
    ) -> tuple[Publication | None, tuple[int, str | None] | None]:
        """Resolve both spellings in the current transaction before any DOI merge."""
        key = paper.record_id
        canonical = openalex_key(key) if paper.provider == "openalex" else None
        keys = (
            (canonical, canonical.removeprefix(OPENALEX_PREFIX))
            if canonical
            else (key, key)
        )
        aliases = {
            record: (work, doi)
            for record, work, doi in self.db.conn.execute(
                """SELECT record_id,work_id,doi FROM radar_aliases JOIN radar_works ON work_id=id
                   WHERE provider=? AND record_id IN (?,?)""",
                (paper.provider, *keys),
            )
        }
        if len(set(aliases.values())) > 1:
            # Existing reader decisions can differ. Never collapse these works.
            self.db.conn.execute(
                """INSERT INTO radar_conflicts(source_id,provider,record_id,version,doi,title)
                   VALUES (?,?,?,?,?,?) ON CONFLICT DO NOTHING""",
                (
                    source,
                    paper.provider,
                    key,
                    paper.version,
                    paper.doi or "",
                    paper.title,
                ),
            )
            return None, None
        if aliases and key not in aliases:
            key = next(iter(aliases))
            paper = paper.model_copy(update={"record_id": key})
        return paper, aliases.get(key)

    def bind_record(self, source: int, paper: Publication) -> Publication | None:
        """Keep filtered notices and supplier history on the original reader alias."""
        if paper.provider != "openalex":
            return paper
        return self._binding(source, paper)[0]

    def observe(
        self, source: int, paper: Publication, *, item_id: int | None = None
    ) -> Resolution:
        """Resolve stable identifiers and preserve conflicting DOI claims for review."""
        with self.db.transaction(immediate=True) as conn:
            if (
                item_id is not None
                and not conn.execute(
                    "SELECT 1 FROM subscription_items WHERE id=? AND subscription_id=?",
                    (item_id, source),
                ).fetchone()
            ):
                raise ValueError("Reader item belongs to a different source")
            paper, alias = self._binding(source, paper)
            if paper is None:
                return Resolution(None, conflict=True)
            key = (paper.provider, paper.record_id)
            doi = paper.doi
            evidence = (source, *key, paper.version, doi or "", paper.title)
            if alias and alias[1] and doi and alias[1] != doi:
                conn.execute(
                    """INSERT INTO radar_conflicts(source_id,provider,record_id,version,doi,title)
                       VALUES (?,?,?,?,?,?) ON CONFLICT DO NOTHING""",
                    evidence,
                )
                return Resolution(None, conflict=True)
            known = conn.execute(
                "SELECT id FROM radar_works WHERE doi=?", (doi,)
            ).fetchone()
            if known:
                work = known[0]
                if alias and alias[0] != work:
                    # A provider-only placeholder can be absorbed by a known DOI.
                    # Observations point to the alias, so reader state stays put.
                    conn.execute(
                        "UPDATE radar_aliases SET work_id=? WHERE work_id=?",
                        (work, alias[0]),
                    )
                    conn.execute("DELETE FROM radar_works WHERE id=?", (alias[0],))
            elif alias:
                work = alias[0]
                if doi and not alias[1]:
                    conn.execute("UPDATE radar_works SET doi=? WHERE id=?", (doi, work))
            else:
                work = conn.execute(
                    "INSERT INTO radar_works(doi) VALUES (?) RETURNING id", (doi,)
                ).fetchone()[0]
            if not alias:
                conn.execute(
                    "INSERT INTO radar_aliases(provider,record_id,work_id) VALUES (?,?,?)",
                    (*key, work),
                )
            conn.execute(
                """INSERT INTO radar_observations(source_id,provider,record_id,version,doi,title,url,item_id)
                   VALUES (?,?,?,?,?,?,?,?) ON CONFLICT DO UPDATE SET item_id=excluded.item_id
                   WHERE radar_observations.item_id IS NULL AND excluded.item_id IS NOT NULL""",
                (*evidence, paper.url, item_id),
            )
            return Resolution(work)
