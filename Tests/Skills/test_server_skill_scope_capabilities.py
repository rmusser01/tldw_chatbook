"""The public Skills scope resolves server counts and rejects local-only input."""

from unittest.mock import AsyncMock

import pytest

from tldw_chatbook.Skills_Interop.server_skills_service import ServerSkillsService
from tldw_chatbook.Skills_Interop.skills_scope_service import SkillsScopeService
from tldw_chatbook.tldw_api import TLDWAPIClient


async def test_default_count_reads_total_for_all_managed_server_skills(monkeypatch):
    client = TLDWAPIClient("http://127.0.0.1:9")
    transport = AsyncMock(
        return_value={
            "skills": [],
            "count": 0,
            "total": 137,
            "limit": 1,
            "offset": 0,
            "blocked_total": 3,
        }
    )
    monkeypatch.setattr(client, "_request", transport)
    try:
        scope = SkillsScopeService(server_service=ServerSkillsService(client))
        assert await scope.count_skills() == 137
        assert transport.await_count == 1
        params = transport.await_args.kwargs["params"]
        assert params["include_hidden"] is True and params["limit"] == 1
    finally:
        await client.close()


async def test_server_directory_import_explains_local_source_before_access():
    class UnusablePath:
        def __fspath__(self):
            raise AssertionError("a server operation accessed a local path")

    scope = SkillsScopeService(server_service=ServerSkillsService(None))
    with pytest.raises(ValueError, match="local"):
        await scope.import_skill_directory(UnusablePath(), mode="server")
