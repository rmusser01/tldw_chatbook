from __future__ import annotations

from types import SimpleNamespace

import pytest
from textual.widgets import Button

from Tests.LLM_Management.test_llamacpp_launch_preview import _start_fixture
from tldw_chatbook.Event_Handlers.LLM_Management_Events import (
    llm_management_events as events,
)
from tldw_chatbook.Event_Handlers.LLM_Management_Events.server_lifecycle import (
    current_server_claim,
)
from tldw_chatbook.LLM_Management import llamacpp_connection as connection
from tldw_chatbook.LLM_Management import snapshot_settings


@pytest.mark.parametrize(
    "arguments,environment,expected",
    [
        ((), {}, "http://127.0.0.1:8181"),
        (
            ("--gpu-layers", "-1", "--api-prefix=/tenant"),
            {},
            "http://127.0.0.1:8181/tenant",
        ),
        (("--api-prefix", "/tenant/api"), {}, "http://127.0.0.1:8181/tenant/api"),
        (("--api-prefix=/tenant",), {}, "http://127.0.0.1:8181/tenant"),
        (
            (
                "--ssl-key-file",
                "/PRIVATE/key",
                "--ssl-cert-file=/PRIVATE/cert",
                "--api-prefix=/tenant",
            ),
            {},
            "https://127.0.0.1:8181/tenant",
        ),
        (
            (),
            {
                "LLAMA_ARG_API_PREFIX": "/tenant",
                "LLAMA_ARG_SSL_KEY_FILE": "/PRIVATE/key",
                "LLAMA_ARG_SSL_CERT_FILE": "/PRIVATE/cert",
            },
            "https://127.0.0.1:8181/tenant",
        ),
        (
            ("--api-prefix=/explicit",),
            {"LLAMA_ARG_API_PREFIX": "/environment"},
            "http://127.0.0.1:8181/explicit",
        ),
    ],
)
def test_transport_targets_exact_canonical_root(arguments, environment, expected):
    assert (
        connection.local_launch_target("0.0.0.0", "8181", arguments, environment)
        == expected
    )


@pytest.mark.parametrize(
    "arguments,environment",
    [
        (("--ssl-key-file", "/PRIVATE/key"), {}),
        (("--ssl-cert-file=/PRIVATE/cert",), {}),
        (("--api-prefix",), {}),
        (("--api-prefix", "--ssl-key-file=PRIVATE"), {}),
        (("--api-prefix=/a", "--api-prefix=/b"), {}),
        (("--api-prefix=//PRIVATE",), {}),
        (("--api-prefix=/PRIVATE?token=SECRET",), {}),
        (("--api-prefix=/PRIVATE#SECRET",), {}),
        (("--api-prefix=/a/../PRIVATE",), {}),
        (("--api-prefix=/v1",), {}),
        (("--api-prefix=/a/v1",), {}),
        (("--api-prefix=/a/",), {}),
        (("--api-prefix=/tenant%20name",), {}),
        (("--api-prefix=/tenant%25blue",), {}),
        (("--api-prefix=/tenant+",), {}),
        (("--api-prefix=/tenant(blue)",), {}),
        (("--api-prefix=/tenant.name",), {}),
        (("--api-key", "--api-prefix=/PRIVATE"), {}),
        (("--prompt", "--ssl-key-file=PRIVATE", "--ssl-cert-file=PRIVATE"), {}),
        (("--ssl-unknown=PRIVATE",), {}),
        (("--tls=PRIVATE",), {}),
        ((), {"LLAMA_ARG_SSL_KEY_FILE": "PRIVATE"}),
        ((), {"LLAMA_ARG_SSL_UNKNOWN": "PRIVATE"}),
    ],
)
def test_ambiguous_transport_never_falls_back_to_http_root(arguments, environment):
    assert (
        connection.local_launch_target("127.0.0.1", "8080", arguments, environment)
        is None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw,expected",
    [
        ("--api-prefix=/tenant", "http://127.0.0.1:8080/tenant"),
        ("--ssl-key-file=PRIVATE", None),
    ],
)
async def test_start_freezes_target_and_environment_for_exact_process(
    monkeypatch, tmp_path, raw, expected
):
    monkeypatch.setattr(
        "tldw_chatbook.config.get_user_data_dir",
        lambda: tmp_path,
    )
    window, app = _start_fixture(tmp_path, raw=raw)
    environment = {"OTHER": "original"}
    monkeypatch.setattr(events.os, "environ", environment)
    monkeypatch.setattr(
        snapshot_settings,
        "load_snapshot_preferences",
        lambda: SimpleNamespace(enabled=False),
    )
    monkeypatch.setattr(events, "_preflight_llamacpp_listener", lambda *_args: None)
    captured = []
    monkeypatch.setattr(
        events, "run_server_subprocess", lambda *args, **kwargs: captured.append(kwargs)
    )
    await events.handle_start_llamacpp_server_button_pressed(
        window, app, Button.Pressed(Button("Start"))
    )
    claim = current_server_claim(app, "llamacpp")
    assert claim is not None and claim._connection_url == expected
    assert "PRIVATE" not in repr(claim)
    environment["LLAMA_ARG_API_PREFIX"] = "/changed-after-admission"
    environment["OTHER"] = "changed"
    work, _ = app.workers[0]
    work()
    assert captured[0]["env"] == {"OTHER": "original"}


@pytest.fixture
def tls_contexts(tmp_path):
    import datetime
    import ipaddress
    import ssl

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.datetime.now(datetime.UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=1))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(
            x509.SubjectAlternativeName(
                [
                    x509.DNSName("localhost"),
                    x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
                ]
            ),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    cert_path, key_path = tmp_path / "certificate.pem", tmp_path / "key.pem"
    cert_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(cert_path, key_path)
    client = ssl.create_default_context(cafile=str(cert_path))
    return server, client


@pytest.mark.asyncio
@pytest.mark.loopback_network
@pytest.mark.parametrize("transport", ["http", "trusted_tls", "untrusted_tls"])
async def test_loopback_prefix_and_tls_verify_exact_routes_and_certificates(
    tls_contexts, transport
):
    import asyncio
    import json

    import httpx

    observed = []

    async def respond(reader, writer):
        try:
            request = (await reader.readuntil(b"\r\n\r\n")).decode("ascii")
            observed.append(request)
            path = request.split()[1]
            body = json.dumps({"data": [{"id": "chatbook-llamacpp"}]}).encode()
            status = (
                "200 OK"
                if path in {"/tenant/health", "/tenant/v1/models"}
                else "404 Not Found"
            )
            writer.write(
                f"HTTP/1.1 {status}\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                + body
            )
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    server_tls, trusted = tls_contexts
    async with await asyncio.start_server(
        respond, "127.0.0.1", 0, ssl=None if transport == "http" else server_tls
    ) as server:
        port = str(server.sockets[0].getsockname()[1])
        args = ("--api-prefix=/tenant",)
        if transport != "http":
            args += ("--ssl-key-file=PRIVATE", "--ssl-cert-file=PRIVATE")
        endpoint = connection.local_launch_target("127.0.0.1", port, args, {})
        owner = connection.LlamaCppConnectionOwner()
        request = owner.begin(
            endpoint, runtime_owner="lab_process", live_check=lambda: True
        )
        if transport == "trusted_tls":
            # A real trust store, never verify=False; hostname and signature checks remain enabled.
            async with httpx.AsyncClient(verify=trusted, trust_env=False) as client:
                result = await connection.probe_llamacpp_target(
                    request, client=client, credential="test-token"
                )
        else:
            result = await connection.probe_llamacpp_target(
                request, credential="test-token"
            )
        assert owner.accept(result)
        if transport == "untrusted_tls":
            assert result.code == "connection_failed"
            assert owner.snapshot().target is None
            assert not observed
        else:
            assert result.code == "ready"
            assert owner.snapshot().target.base_url == endpoint
            assert [entry.split()[1] for entry in observed] == [
                "/tenant/health",
                "/tenant/v1/models",
            ]
            assert all(
                "authorization: Bearer test-token" in entry for entry in observed
            )
            owner.invalidate()
            assert not owner.accept(result)


@pytest.mark.asyncio
async def test_redirect_cannot_change_exact_prefix_or_forward_credentials():
    import httpx

    visited = []
    request = connection.LlamaCppConnectionOwner().begin(
        "https://localhost:8181/tenant", runtime_owner="external_server"
    )

    def redirect(incoming):
        visited.append(str(incoming.url))
        return httpx.Response(
            302, headers={"location": "https://different.invalid/health"}
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(redirect), follow_redirects=True
    ) as client:
        result = await connection.probe_llamacpp_target(
            request, client=client, credential="test-token"
        )
    assert result.code == "health_failed"
    assert visited == ["https://localhost:8181/tenant/health"]
