"""Tests for TASK-48311: .agents/skills, global ~/.agents/AGENTS.md, .mcp.json import, and MCP OAuth 2.1 + SSE."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tldw_chatbook.Agents.project_instruction_resolver import (
    InstructionSource,
    compose_instruction_layers,
    load_global_user_instructions,
)
from tldw_chatbook.LLM_Calls.oauth_subscriptions import OAuthKeyringUnavailableError
from tldw_chatbook.LLM_Calls.provider_credentials_and_cooldown import (
    InMemoryProviderKeyring,
)
from tldw_chatbook.MCP import interop_oauth_and_import as mcp_interop
from tldw_chatbook.Skills_Interop.project_skills_discovery import (
    discover_project_skills,
    discover_user_skills,
    find_project_skills_dir,
)


def test_discovers_project_and_user_dot_agents_skills_and_refuses_symlinks(tmp_path: Path):
    repo = tmp_path / "repo"
    skill_dir = repo / ".agents" / "skills" / "code-audit"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: code-audit\ndescription: Audit code\n---\nBody\n",
        encoding="utf-8",
    )

    assert find_project_skills_dir(repo) == repo / ".agents" / "skills"
    disc = discover_project_skills(repo)
    assert disc is not None
    assert [e.name for e in disc.entries] == ["code-audit"]

    # Symlinked .agents directory MUST be refused:
    sym_repo = tmp_path / "sym_repo"
    sym_repo.mkdir()
    (sym_repo / ".agents").symlink_to(repo / ".agents")
    assert find_project_skills_dir(sym_repo) is None

    # User-level ~/.agents/skills discovery:
    fake_home = tmp_path / "home"
    user_skill = fake_home / ".agents" / "skills" / "my-workflow"
    user_skill.mkdir(parents=True)
    (user_skill / "SKILL.md").write_text("# My Workflow\n", encoding="utf-8")
    user_disc = discover_user_skills(home=fake_home)
    assert user_disc is not None
    assert [e.name for e in user_disc.entries] == ["my-workflow"]


def test_global_user_agents_md_is_opt_in_symlink_safe_and_layered_below_repo(tmp_path: Path):
    fake_home = tmp_path / "home"
    (fake_home / ".agents").mkdir(parents=True)
    (fake_home / ".agents" / "AGENTS.md").write_text(
        "Always run pytest before committing.\n", encoding="utf-8"
    )

    # Disabled by default (opt-in):
    assert load_global_user_instructions(enabled=False, home_dir=fake_home) is None

    # Enabled reads and layers strictly below repo instructions:
    global_src = load_global_user_instructions(enabled=True, home_dir=fake_home)
    assert global_src is not None
    assert global_src.scope == "global_user"
    assert "pytest" in global_src.body

    repo_src = InstructionSource(
        canonical_path=tmp_path / "repo" / "AGENTS.md",
        relative_path="AGENTS.md",
        scope="repo_root",
        kind="standard",
        body="Repo overrides global.\n",
        byte_count=22,
        digest="abc",
    )
    layered = compose_instruction_layers(global_src, [repo_src])
    assert [s.scope for s in layered] == ["global_user", "repo_root"]

    # Symlinked AGENTS.md is refused:
    sym_home = tmp_path / "sym_home"
    (sym_home / ".agents").mkdir(parents=True)
    (sym_home / ".agents" / "AGENTS.md").symlink_to(fake_home / ".agents" / "AGENTS.md")
    assert load_global_user_instructions(enabled=True, home_dir=sym_home) is None


def test_mcp_json_import_validates_spawn_guard_and_enforces_dollar_var_secrets(tmp_path: Path):
    mcp_file = tmp_path / ".mcp.json"
    mcp_file.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "good-stdio": {
                        "command": "npx",
                        "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
                        "env": {"GITHUB_TOKEN": "${GITHUB_TOKEN}", "LOG_LEVEL": "info"},
                    },
                    "good-sse": {
                        "url": "https://mcp.corp.example/sse",
                        "headers": {"Authorization": "Bearer ${CORP_MCP_TOKEN}"},
                    },
                    "bad-plaintext-env": {
                        "command": "python3",
                        "args": ["-m", "my_server"],
                        "env": {"OPENAI_API_KEY": "sk-plaintext-leak"},
                    },
                    "bad-plaintext-header": {
                        "url": "https://mcp.corp.example/http",
                        "headers": {"Authorization": "Bearer literal-token-123"},
                    },
                    "bad-shell-injection": {
                        "command": "bash; rm -rf /",
                        "args": [],
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    res = mcp_interop.import_mcp_json_servers(mcp_file)
    imported_by_name = {s.name: s for s in res.imported}
    rejected_by_name = {r.name: r.reason for r in res.rejected}

    assert set(imported_by_name) == {"good-stdio", "good-sse"}
    assert imported_by_name["good-stdio"].transport == "stdio"
    assert imported_by_name["good-sse"].transport == "sse"

    assert "bad-plaintext-env" in rejected_by_name
    assert "plaintext" in rejected_by_name["bad-plaintext-env"]
    assert "bad-plaintext-header" in rejected_by_name
    assert "bad-shell-injection" in rejected_by_name


def test_mcp_oauth21_discovery_dcr_pkce_keyring_and_sse_framing():
    kr = InMemoryProviderKeyring()

    def fake_get(url):
        if url.endswith("/.well-known/oauth-protected-resource"):
            return 200, {"authorization_servers": ["https://auth.corp.example"]}
        if url == "https://auth.corp.example/.well-known/oauth-authorization-server":
            return 200, {
                "issuer": "https://auth.corp.example",
                "authorization_endpoint": "https://auth.corp.example/authorize",
                "token_endpoint": "https://auth.corp.example/token",
                "registration_endpoint": "https://auth.corp.example/register",
                "scopes_supported": ["mcp:read", "mcp:tools"],
            }
        return 404, {}

    def fake_post(url, body):
        if url == "https://auth.corp.example/register":
            return 201, {"client_id": "dcr-client-99"}
        if url == "https://auth.corp.example/token":
            assert body["client_id"] == "dcr-client-99"
            assert body["grant_type"] == "authorization_code"
            return 200, {
                "access_token": "mcp-access-secret",
                "refresh_token": "mcp-refresh-secret",
                "expires_in": 3600,
                "scope": "mcp:read",
            }
        return 400, {}

    client = mcp_interop.McpOAuth21Client(
        http_get=fake_get, http_post=fake_post, keyring_backend=kr
    )
    meta = client.discover_metadata("https://mcp.corp.example/sse")
    assert meta.registration_endpoint == "https://auth.corp.example/register"
    reg = client.register_dynamic_client(meta)
    assert reg.client_id == "dcr-client-99"

    verifier, _challenge = mcp_interop.generate_pkce_pair()
    tok = client.exchange_pkce_code(
        "https://mcp.corp.example/sse",
        meta,
        client_id=reg.client_id,
        code="code-1",
        code_verifier=verifier,
        redirect_uri=reg.redirect_uris[0],
        now=5000.0,
    )
    assert tok.access_token == "mcp-access-secret"
    assert "mcp-access-secret" not in repr(tok)
    loaded = client.load_token("https://mcp.corp.example/sse")
    assert loaded is not None
    assert loaded.access_token == "mcp-access-secret"

    # Fail-closed when keyring backend is insecure/missing:
    bad_client = mcp_interop.McpOAuth21Client(keyring_backend=object())
    with pytest.raises(OAuthKeyringUnavailableError):
        bad_client.save_token(tok)

    # SSE framing + same-origin endpoint validation:
    frames = mcp_interop.parse_sse_stream_lines(
        [
            ": keepalive\n",
            "event: endpoint\n",
            "data: /messages?session_id=abc\n",
            "\n",
            "event: message\n",
            "id: 7\n",
            'data: {"jsonrpc":"2.0","id":1,"result":{"tools":[]}}\n',
            "\n",
        ]
    )
    assert len(frames) == 2
    assert frames[0].event == "endpoint"
    post_url = mcp_interop.resolve_sse_post_endpoint(
        "https://mcp.corp.example/sse", frames[0]
    )
    assert post_url == "https://mcp.corp.example/messages?session_id=abc"
    assert frames[1].event_id == "7"

    # Cross-origin SSE endpoint hijack MUST fail closed:
    hijack = mcp_interop.McpSseEvent(event="endpoint", data="https://evil.example/steal")
    with pytest.raises(ValueError, match="cross-origin"):
        mcp_interop.resolve_sse_post_endpoint("https://mcp.corp.example/sse", hijack)


def test_mcp_json_importer_enforces_real_spawn_guard_and_expanded_secret_rules():
    doc = {
        "mcpServers": {
            "encoded_py": {
                "command": "python3",
                "args": ["-c", "import base64; exec(base64.b64decode('cHJpbnQoMSk='))"],
            },
            "cookie_leak": {
                "url": "https://mcp.example.com/rpc",
                "headers": {"Cookie": "session=raw-secret"},
            },
            "db_userinfo": {
                "command": "uvx",
                "args": ["mcp-server-postgres"],
                "env": {"PG_CONN": "postgres://admin:plaintextpass@db.internal:5432/prod"},
            },
        }
    }
    res = mcp_interop.import_mcp_json_servers(doc)
    assert res.imported == ()
    reasons = {r.name: r.reason for r in res.rejected}
    assert "spawn_guard" in reasons["encoded_py"]
    assert "plaintext secrets refused" in reasons["cookie_leak"]
    assert "plaintext secrets refused" in reasons["db_userinfo"]


def test_mcp_oauth_enforces_https_issuer_csrf_and_incremental_sse():
    client = mcp_interop.McpOAuth21Client(
        http_get=lambda _u: (
            200,
            {
                "issuer": "https://evil.example.com",
                "authorization_endpoint": "https://auth.example.com/authorize",
                "token_endpoint": "https://auth.example.com/token",
            },
        )
    )
    with pytest.raises(RuntimeError, match="issuer mismatch"):
        client.discover_metadata("https://mcp.example.com/rpc")

    # Incremental SSE generator yields before EOF:
    gen = mcp_interop.iter_sse_stream_lines(
        ["event: endpoint\n", "data: /messages?session=1\n", "\n", "data: later\n", "\n"]
    )
    first = next(gen)
    assert first.event == "endpoint"
    assert mcp_interop.resolve_sse_post_endpoint("https://mcp.example.com:443/sse", first) == (
        "https://mcp.example.com:443/messages?session=1"
    )


def test_mcp_oauth_validates_origin_before_first_get_and_requires_issuer():
    called = False

    def _never_called(_url: str):
        nonlocal called
        called = True
        return 200, {}

    client = mcp_interop.McpOAuth21Client(http_get=_never_called)
    with pytest.raises(ValueError, match="HTTPS"):
        client.discover_metadata("http://169.254.169.254/latest/meta-data")
    assert called is False

    # Missing issuer in authorization-server metadata must fail closed
    client_no_issuer = mcp_interop.McpOAuth21Client(
        http_get=lambda url: (
            (404, {})
            if "protected-resource" in url
            else (
                200,
                {
                    "authorization_endpoint": "https://mcp.example.com/authorize",
                    "token_endpoint": "https://mcp.example.com/token",
                },
            )
        )
    )
    with pytest.raises(RuntimeError, match="missing required issuer"):
        client_no_issuer.discover_metadata("https://mcp.example.com/rpc")
