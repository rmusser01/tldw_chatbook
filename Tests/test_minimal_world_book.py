#!/usr/bin/env python3
"""Minimal test case to reproduce world book corruption issue."""

import sqlite3
import tempfile
from pathlib import Path

import pytest


# Create a minimal test database
def test_world_book_corruption():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"

        # Create database with the same schema
        conn = sqlite3.connect(str(db_path))
        conn.execute("PRAGMA journal_mode=WAL")

        # Create simplified world_books table
        conn.execute("""
        CREATE TABLE world_books(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            description TEXT,
            enabled BOOLEAN DEFAULT 1,
            version INTEGER DEFAULT 1,
            deleted BOOLEAN DEFAULT 0
        )
        """)

        # Create FTS table
        conn.execute("""
        CREATE VIRTUAL TABLE world_books_fts
        USING fts5(name, description, content='world_books', content_rowid='id')
        """)

        # Test with invalid direct UPDATE trigger on external-content FTS5 table
        conn.execute("""
        CREATE TRIGGER world_books_au
        AFTER UPDATE ON world_books BEGIN
            UPDATE world_books_fts 
            SET name = NEW.name, description = NEW.description
            WHERE rowid = NEW.id;
        END
        """)

        # Insert a record
        conn.execute(
            "INSERT INTO world_books (name, description) VALUES (?, ?)",
            ("Original Name", "Original description"),
        )
        conn.commit()

        # External-content FTS5 tables reject direct UPDATE statements; this
        # pins the exact SQLite error that motivates the delete+insert trigger.
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute(
                "UPDATE world_books SET name = ?, description = ?, version = version + 1 WHERE id = ?",
                ("Updated Name", "New description", 1),
            )
        conn.rollback()

        # Table remains queryable and original row is preserved
        rows = conn.execute("SELECT id, name, description, version FROM world_books").fetchall()
        assert rows == [(1, "Original Name", "Original description", 1)]

        conn.close()


if __name__ == "__main__":
    test_world_book_corruption()
