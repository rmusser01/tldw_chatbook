"""Keep the portable Sync assessment exhaustive as product storage owners change."""

import re
from collections import Counter
from pathlib import Path

from tldw_chatbook.Backup_Recovery.data_groups import _GROUP_OWNERS
from tldw_chatbook.Backup_Recovery.owner_registry import install_adapters


def test_every_durable_and_registered_owner_has_one_sync_assessment():
    """Both grouped owners and the installed exclusions require an explicit assessment."""
    source = Path(__file__).resolve().parents[2] / "Docs/Development/Sync-portable-content.md"
    owners = Counter()
    scopes = {"Portable", "Mixed", "Derived", "Device", "Review"}
    for line in source.read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) == 3 and cells[0] in scopes:
            row_owners = re.findall(r"`([a-z0-9_.]+)`", cells[1])
            assert row_owners and cells[2], line
            owners.update(row_owners)
    expected = {owner for group in _GROUP_OWNERS.values() for owner in group}
    expected.update(adapter.owner_id for adapter in install_adapters())
    assert set(owners) == expected
    assert all(count == 1 for count in owners.values())
