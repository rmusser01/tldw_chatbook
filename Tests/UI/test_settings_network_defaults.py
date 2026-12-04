import pytest
from loguru import logger

from tldw_chatbook.UI.Screens.settings_network_defaults import (
    SettingsNetworkTLS,
    build_network_save_sections,
    load_network_tls,
    network_ssl_toml_value,
    validate_network_tls,
)
from tldw_chatbook.Utils import tls_trust


def test_load_defaults_to_verify():
    assert load_network_tls({}).mode == "verify"


def test_load_bool_off():
    assert load_network_tls({"network": {"ssl_verify": False}}).mode == "off"


def test_load_lenient_strings():
    assert load_network_tls({"network": {"ssl_verify": "off"}}).mode == "off"
    assert load_network_tls({"network": {"ssl_verify": "1"}}).mode == "verify"


def test_load_custom_ca(tmp_path):
    ca = tmp_path / "corp.pem"
    ca.write_text("# ca")
    loaded = load_network_tls({"network": {"ssl_verify": str(ca)}})
    assert loaded.mode == "custom-ca"
    assert loaded.ca_bundle_path == str(ca)


def test_load_missing_path_is_invalid():
    loaded = load_network_tls({"network": {"ssl_verify": "/nope.pem"}})
    assert loaded.mode == "invalid"
    assert loaded.raw == "/nope.pem"


def test_load_unsupported_type_is_invalid():
    assert load_network_tls({"network": {"ssl_verify": 7}}).mode == "invalid"


def test_validate_custom_ca_requires_existing_readable_file(tmp_path):
    missing = validate_network_tls(SettingsNetworkTLS("custom-ca", "/nope.pem"))
    assert not missing.valid
    empty = validate_network_tls(SettingsNetworkTLS("custom-ca", "  "))
    assert not empty.valid
    ca = tmp_path / "corp.pem"
    ca.write_text("# ca")
    ok = validate_network_tls(SettingsNetworkTLS("custom-ca", str(ca)))
    assert ok.valid
    assert validate_network_tls(SettingsNetworkTLS("verify")).valid
    assert validate_network_tls(SettingsNetworkTLS("off")).valid
    assert not validate_network_tls(SettingsNetworkTLS("invalid", raw="x")).valid
    for path in ("~nosuchuser/ca.pem", "~no\x00such/ca.pem", "a" * 5000):
        unprobeable = validate_network_tls(SettingsNetworkTLS("custom-ca", path))
        assert not unprobeable.valid and "CA bundle" in unprobeable.message


def test_build_sections_round_trip(tmp_path):
    ca = tmp_path / "corp.pem"
    ca.write_text("# ca")
    assert build_network_save_sections(SettingsNetworkTLS("off")) == {
        "network": {"ssl_verify": False}
    }
    assert build_network_save_sections(SettingsNetworkTLS("verify")) == {
        "network": {"ssl_verify": True}
    }
    assert build_network_save_sections(SettingsNetworkTLS("custom-ca", str(ca))) == {
        "network": {"ssl_verify": str(ca)}
    }


# --- What the clients make of the same value (Utils/tls_trust) -----------
# Here rather than in Tests/Utils/test_tls_trust.py, which no PR lane runs.


@pytest.fixture
def client_setting(monkeypatch):
    """``tls_verify_setting()`` for one configured value, and its error lines."""

    def run(value):
        monkeypatch.setattr(tls_trust, "get_cli_setting", lambda *a, **k: value)
        monkeypatch.setattr(tls_trust, "_warned_modes", set())
        errors: list[str] = []
        sink = logger.add(errors.append, level="ERROR", format="{message}")
        try:
            return tls_trust.tls_verify_setting(), errors
        finally:
            logger.remove(sink)

    return run


@pytest.mark.parametrize(
    "value",
    ["~nosuchuser/ca.pem", "~no\x00such/ca.pem", "~" + "a" * 5000 + "/ca.pem"],
    ids=["no-such-user", "nul-user", "over-long-user"],
)
def test_client_setting_keeps_verification_on_for_an_unexpandable_path(
    client_setting, value
):
    """TASK-43100: expanding these raised, and the app did not start."""
    result, errors = client_setting(value)
    assert result is True
    assert len(errors) == 1
    assert errors[0].startswith("[network] ssl_verify path rejected (")
    assert "falling back to default certificate verification" in errors[0]


def test_client_setting_results_for_every_other_value(
    client_setting, monkeypatch, tmp_path
):
    """TASK-43100 AC#3: the values the function already handled, all pinned."""
    monkeypatch.setenv("HOME", str(tmp_path))
    ca = tmp_path / "ca.pem"
    ca.write_text("# not a PEM body: the function only asks that the file exists")
    locked = tmp_path / "locked.pem"
    locked.write_text("# unreadable")
    locked.chmod(0)
    loop = tmp_path / "loop.pem"
    loop.symlink_to(loop)
    missing = "is not an existing file; falling back to default certificate"
    rejected = "path rejected ("
    table = [
        (True, True, None),
        (False, False, None),
        *((text, True, None) for text in ("true", "TRUE", "1", "on", "", "  ")),
        *((text, False, None) for text in ("false", "False", "0", "no", "off")),
        *((odd, True, "unsupported type") for odd in (0, 1, 5, 1.5, None, [], {})),
        (str(ca), str(ca), None),
        (f"  {ca}  ", str(ca), None),
        ("~/ca.pem", str(ca), None),
        (str(locked), str(locked), None),
        (str(tmp_path / "missing.pem"), True, missing),
        ("~/missing.pem", True, missing),
        ("[/x]", True, missing),
        ("yes", True, missing),
        (str(tmp_path), True, missing),  # a directory
        (str(loop), True, missing),
        ("../../ca.pem", True, rejected),
        ("/certs/a\x00b.pem", True, rejected),
        ("~/a\x00b.pem", True, rejected),
        ("a" * 5000, True, rejected),
        ("/certs/\udcff.pem", True, missing),  # a lone surrogate
    ]
    for value, expected, error in table:
        result, errors = client_setting(value)
        assert result == expected and type(result) is type(expected), value
        if error is None:
            assert errors == [], value
        else:
            assert len(errors) == 1 and error in errors[0], (value, errors)
