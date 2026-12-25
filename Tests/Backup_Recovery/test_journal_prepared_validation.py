"""Reading a restore's log validates its ``prepared`` record once per read."""

import hashlib
import json

import pytest

from Tests.Backup_Recovery.test_publication_crashes import (
    _published,
    _published_journal,
)


def test_one_read_validates_the_prepared_record_once(tmp_path, monkeypatch):
    """Later records are checked against the ``prepared`` record. Each of those
    checks validated it again: 1,308 times for one log of 1,051 records."""
    from tldw_chatbook.Backup_Recovery import journal

    writer = _published_journal(tmp_path, 4)
    reader = journal.Journal(tmp_path, "op")
    validated, real_validate = [], journal._Prepared.model_validate

    def validate(value):
        validated.append(value)
        return real_validate(value)

    monkeypatch.setattr(journal._Prepared, "model_validate", validate)

    def read():
        validated.clear()
        with reader._locked(exclusive=False) as parent:
            return len(reader._records(parent)), len(validated)

    # Once, however many records follow it.
    assert read() == (6, 1)

    move = {
        "logical_id": "a4",
        "step": "publish",
        "source": _published(tmp_path, 4, "candidate"),
        "destination": str(tmp_path / "target-4"),
        "parents": [
            {
                "state": {
                    "path": str(tmp_path),
                    "device": 1,
                    "inode": 1,
                    "mode": 0o700,
                    "mtime_ns": 1,
                    "ctime_ns": 1,
                },
                "children": {},
            }
        ],
    }
    moved = {
        "intent_digest": journal._evidence_digest(move),
        "moved": True,
        "directories": [],
    }
    published = {"logical_id": "a4", "observed": _published(tmp_path, 4)}
    with writer._locked(exclusive=True) as parent:
        writer._append(parent, "move_intended", move)
        writer._append(parent, "move_observed", moved)
        writer._append(parent, "artifact_published", published)
    # The records read before are not parsed again; the three new ones share one.
    assert read() == (9, 1)


def test_a_changed_prepared_record_is_not_remembered(tmp_path):
    """The validated record is kept for one read only. A reader that has already
    read the log must check its later records against what the file says now."""
    from tldw_chatbook.Backup_Recovery import journal

    reader = _published_journal(tmp_path, 4)

    def read():
        with reader._locked(exclusive=False) as parent:
            return len(reader._records(parent))

    assert read() == 6
    # Another target for a published artifact, in a log whose hash chain is valid.
    previous = ""
    for path in sorted(reader.root.glob("0*.json")):
        value = json.loads(path.read_bytes()) | {"previous": previous}
        if value["event"] == "prepared":
            value["evidence"]["artifacts"][3]["target"] = str(tmp_path / "elsewhere")
        path.write_bytes(journal._encoded(journal._Event.model_validate(value)))
        previous = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="journal_evidence_invalid"):
        read()
