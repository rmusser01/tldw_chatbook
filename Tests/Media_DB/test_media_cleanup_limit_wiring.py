"""Regression tests for P1-13a: hard_delete_old_media limit & app_lifecycle wiring."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase


def _seed_old_soft_deleted(db: MediaDatabase, count: int) -> list[int]:
    ids: list[int] = []
    base = datetime.now(timezone.utc) - timedelta(days=90)
    for idx in range(count):
        media_id, _uuid, _msg = db.add_media_with_keywords(
            title=f"Old Media {idx}",
            media_type="document",
            content=f"Body {idx}",
            keywords=[],
        )
        old_ts = db._utc_timestamp_str(base + timedelta(minutes=idx))
        db.execute_query(
            "UPDATE Media SET deleted = 1, last_modified = ?, version = version + 1 WHERE id = ?",
            (old_ts, media_id),
            commit=True,
        )
        ids.append(media_id)
    return ids


def test_hard_delete_old_media_honors_limit(tmp_path: Path):
    """hard_delete_old_media(limit=2) deletes only the 2 oldest soft-deleted rows."""
    db = MediaDatabase(str(tmp_path / "media.db"), "test_client")
    try:
        seeded = _seed_old_soft_deleted(db, 5)

        deleted = db.hard_delete_old_media(days_old=30, limit=2)
        assert deleted == 2

        remaining_rows = db.execute_query(
            "SELECT id FROM Media ORDER BY id"
        ).fetchall()
        remaining_ids = [row["id"] for row in remaining_rows]
        assert remaining_ids == seeded[2:]

        # Without limit, all remaining eligible rows are deleted.
        deleted_rest = db.hard_delete_old_media(days_old=30)
        assert deleted_rest == 3
    finally:
        db.close_connection()


@pytest.mark.asyncio
async def test_perform_media_cleanup_passes_max_items_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """TldwCli.perform_media_cleanup passes max_items_per_cleanup to hard_delete_old_media."""
    import tldw_chatbook.app_lifecycle as lifecycle_mod

    db = MediaDatabase(str(tmp_path / "media.db"), "test_client")
    try:
        _seed_old_soft_deleted(db, 4)

        def fake_setting(section: str, key: str, default=None):
            if section == "media_cleanup":
                return {
                    "cleanup_days": 30,
                    "max_items_per_cleanup": 2,
                    "notify_before_cleanup": False,
                }.get(key, default)
            return default

        monkeypatch.setattr(lifecycle_mod, "get_cli_setting", fake_setting)

        from tldw_chatbook.Backup_Recovery import activation as activation_mod
        from contextlib import contextmanager

        @contextmanager
        def allow_scope(*_args, **_kwargs):
            yield True

        monkeypatch.setattr(activation_mod, "execution_scope", allow_scope)

        fake_app = SimpleNamespace(
            media_db=db,
            loguru_logger=SimpleNamespace(
                info=lambda *a, **k: None,
                warning=lambda *a, **k: None,
                opt=lambda **_k: SimpleNamespace(error=lambda *a, **kw: None),
            ),
            notify=lambda *a, **k: None,
        )

        await lifecycle_mod.LifecycleMixin.perform_media_cleanup(fake_app)

        remaining = db.execute_query("SELECT COUNT(*) AS cnt FROM Media").fetchone()[
            "cnt"
        ]
        assert remaining == 2
    finally:
        db.close_connection()
