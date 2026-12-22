"""Secret redaction applied at every MCP display and log boundary."""

from __future__ import annotations

import base64
import binascii
import re
from bisect import bisect_left
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, NamedTuple
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

REDACTED = "***"
_MAX_URL_NESTING = 8
#: Span mode reads this far past its limit, so a secret that crosses the
#: limit is still found whole and hidden whole.
_SPAN_MARGIN = 16 * 1024
#: Without a limit, long text is read in windows of about this size, so no
#: single regex pass holds the GIL for long (security re-review round 8: a
#: ticker on another thread stalled 263 ms while Details read 2 x 1 MB).
_WINDOW_CHARS = 64 * 1024

_SECRET_KEY_RE = re.compile(
    r"(?i)(token|secret|passwd|password|api[-_]?key|private[-_]?key"
    r"|authorization|bearer|credential)"
)
_INLINE_ARG_RE = re.compile(r"(?P<key>[A-Za-z0-9_-]+)=(?P<value>.+)", re.DOTALL)
_URI_PREFIX_RE = re.compile(r"^[\x00-\x20]*(?:[A-Za-z][A-Za-z0-9+.-]*:|//)")

#: A token that plausibly names a CLI flag rather than being a flag-shaped
#: secret. Used to tell `--api-key --verbose` (flag never given a value) from
#: `--api-key -Xy9_abc...` (a secret that happens to start with a dash).
#:
#: Length separates them, and the dash count sets the bound. Long-form flags
#: use `--` and can be wordy (`--no-verify-ssl`); single-dash flags are short
#: (`-v`, `-xvf`). So a single dash followed by twenty-odd characters is a
#: credential, not a flag -- which is exactly the shape that survived
#: unredacted before (`--api-key -Xy9_abcdefghijklmnopqrs`).
#: An inline value (`--out=file.txt`) is still a flag, so the optional `=` tail
#: is matched and excluded from the length.
_MAX_SHORT_FLAG_NAME = 4
_MAX_LONG_FLAG_NAME = 40
_PLAUSIBLE_FLAG_RE = re.compile(
    r"^(?P<dashes>--?)(?P<name>[A-Za-z][A-Za-z0-9_-]*)(?P<value>=.*)?$"
)


def _is_plausible_flag(text: str) -> bool:
    """Whether a dash-prefixed token names a flag rather than being a secret."""
    match = _PLAUSIBLE_FLAG_RE.match(text)
    if match is None:
        return False
    limit = (
        _MAX_LONG_FLAG_NAME if match.group("dashes") == "--" else _MAX_SHORT_FLAG_NAME
    )
    return len(match.group("name")) <= limit


#: Values that are secrets whatever key they arrive under. Key-name matching
#: alone let `{"note": "sk-live-..."}` through to the approval card.
#:
#: Deliberately anchored and length-bounded: a 40-char git SHA, a file path and
#: ordinary prose must NOT match. Over-redaction makes an approval card useless
#: for deciding whether to approve, so these patterns describe specific
#: credential formats rather than "looks random".
#: TASK-47887 security review: each token pattern starts after a lookbehind,
#: not ``\b``, so a run like "-eyJ-eyJ..." or "sk-sk-..." is scanned once
#: rather than once per start (quadratic: seconds on 64 KB of file content).
_TOKEN_PATTERNS = (
    # JWT: three base64url segments, and the header segment starts "eyJ".
    re.compile(r"(?<![\w-])eyJ[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}"),
    # OpenAI / Anthropic hyphenated keys. The long unhyphenated tail is what
    # separates a real key from a kebab-case path component: `sk-core-runtime-
    # helpers` is a directory, `sk-ant-api03-<32 chars>` is a credential.
    re.compile(r"(?<![\w-])sk-(?:[A-Za-z0-9]+-)*[A-Za-z0-9_]{20,}"),
    # Stripe-style underscore keys, which the hyphenated pattern never matched.
    re.compile(r"(?<![\w-])[sprk]k_(?:live|test)_[A-Za-z0-9]{16,}"),
    # GitHub classic, fine-grained, and GitLab.
    re.compile(r"(?<![\w-])gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"(?<![\w-])github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"(?<![\w-])glpat-[A-Za-z0-9_-]{16,}"),
    # Slack bot/user tokens and app-level tokens.
    re.compile(r"(?<![\w-])xox[baprs]-[A-Za-z0-9-]{10,}"),
    re.compile(r"(?<![\w-])xapp-[0-9]-[A-Za-z0-9-]{10,}"),
    # AWS access key id (fixed 20-char form).
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    # Google API key (fixed 39-char form).
    re.compile(r"(?<![\w-])AIza[0-9A-Za-z_-]{35,}"),
    # An Authorization header value, however it is labelled. The digit
    # lookahead and length floor are what stop this matching the English
    # sentence "supports basic authentication" -- credentials contain digits
    # and are long; prose after the word "basic" is neither.
    re.compile(
        r"(?i)\b(?:bearer|basic)\s+(?=[A-Za-z0-9._~+/=-]*[0-9])"
        r"[A-Za-z0-9._~+/=-]{16,}"
    ),
)
_SECRET_VALUE_PATTERNS = (
    # PEM/PGP private key block. The header ends `-----` for PEM but
    # `KEY BLOCK-----` for PGP, so the anchor stops at PRIVATE KEY.
    re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY"),
    *_TOKEN_PATTERNS,
    # Credentials embedded in a connection URI: scheme://user:password@host
    re.compile(r"(?i)(?<![a-z0-9+.-])[a-z][a-z0-9+.-]*+://[^\s:/@]++:[^\s/@]++@"),
)

# -- Span mode: the approval write preview and Details (TASK-47887) -----------
#: A private key block is hidden whole only when its body decodes to exactly
#: a key (security re-review, Critical): DER whose SEQUENCE length is the
#: decoded length, ``openssh-key-v1`` whose fields parse to the end, OpenPGP
#: packets that parse to the end, or ciphertext in whole blocks under strict
#: RFC 1421 headers. Otherwise only the markers, long base64 runs and the
#: short line right after a run are hidden, so code planted between markers
#: stays readable. Accepted: a decoding block of short lines forged to look
#: like a key hides whole, but its line count shows and Show hidden opens it.
_KEY_BEGIN_RE = re.compile(r"-----BEGIN ((?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?)(-----)?")
_KEY_BREAK_RE = re.compile(r"\r?\n|\\n")
_KEY_RUN_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{40,}+={0,2}+(?![A-Za-z0-9+/=])")
_KEY_LINE_RE = re.compile(r"[A-Za-z0-9+/]++={0,2}")
#: A key's short last line, right after a hidden run (security re-review,
#: round 6): when the structure check fails, it would show on its own.
_KEY_TAIL_RE = re.compile(
    r"(?:[ \t\"',]*+(?:\r?\n|\\n))++[ \t\"']*+([A-Za-z0-9+/]{1,39}+={0,2}+)"
    r"[ \t\"',]*+(?=\r?\n|\\n|-----END|\Z)"
)
_PEM_HEADER_RE = re.compile(
    r"Proc-Type: 4,ENCRYPTED|DEK-Info: [A-Z0-9-]{1,32},(?P<iv>(?:[0-9A-F]{16}){1,2})"
)
_ARMOR_HEADER_RE = re.compile(r"[A-Za-z][A-Za-z-]{0,31}: [^\r\n]{0,200}")
_ARMOR_CHECKSUM_RE = re.compile(r"=[A-Za-z0-9+/]{4}")
#: Secret-named assignments in free text: ``DB_PASSWORD=x``, ``"api_key":
#: "x"``, ``password: |`` blocks, ``--password x``, ``setx TOKEN x``.
#: ``_literal_span`` applies the two round-7 rules (security re-review):
#: Rule A, the key's last word names a secret (``is_secret_name``); Rule B,
#: the value is one inert token, or a quoted string that runs nothing.
#: The lookahead is a cheap superset of Rule A. Keys and values are bounded
#: and a bare value holds no ``=``, so every start is cheap.
_ASSIGNMENT_RE = re.compile(
    r"(?i)(?:(?<=setx[ \t])(?P<setx>)|(?<![a-z0-9_.-])(?<!//))"
    r"(?=[a-z0-9_.-]{0,256}?(?:pass|pwd|secret|token|key|pin|credential|auth|cookie|session|bearer|jwt|otp))"
    r"(?P<key>(?P<flag>--?)?[a-z0-9_.-]{1,256}+)"
    r"(?:[\"']?(?P<pad>[ \t]*+)(?P<op>[:=])[ \t]*+|(?(setx)[ \t]++|(?(flag)[ \t]++|(?!))))"
    r"(?:\"\"\"(?P<tq>(?:[^\"]++|\"(?!\"\"))*+)\"\"\"|\"(?P<dq>[^\"\r\n]{1,256}+)\""
    r"|'(?P<sq>[^'\r\n]{1,256}+)'|(?P<block>[|>][+-]?[0-9]?[ \t]*+(?:#[^\r\n]*+)?)(?=\r?\n)"
    r"|(?P<bare>[^\s\"'`;|&<>()\[\],=:][^\s\"'`;|&<>()\[\],=]{0,255}+={0,2})"
    r"(?=[\s,;)\]}&|<>\"']|\Z))"
)
#: Rule A (round 8): split a key on ``_ - .`` and camelCase, drop trailing
#: qualifiers (``API_KEY_PROD``, ``password_hash``, ``client_secret_v2``);
#: the last word left decides. A command or descriptive last word
#: (``credential_process``, ``token_url``) is never a secret, so its value
#: stays visible; a bare ``key``, ``session`` or ``auth`` needs a qualifier.
_KEY_WORD_RE = re.compile(r"[A-Z]+[0-9]*(?![a-z])|[A-Z]?[a-z]+[0-9]*|[0-9]+")
_TRAILING_QUALIFIER_RE = re.compile(
    r"prod|production|dev|development|test|testing|staging|stage|live|local|base|value|data"
    r"|b64|base64|hex|hash|hashed|raw|enc|encrypted|plain|old|new|current|default|primary"
    r"|secondary|backup|v[0-9]+|[0-9]+"
)
_SECRET_WORDS = frozenset(
    {"pass", "pwd", "pin", "passcode", "otp", "jwt", "cookie", "credential", "credentials", "bearer"}
)
_SECRET_WORD_ENDINGS = (
    "password", "passwd", "passphrase", "secret", "token", "apikey", "secretkey",
    "privatekey", "accesskey", "authorization",
)
_QUALIFIED_WORDS = frozenset({"key", "session", "auth"})  # secret only after a qualifier
_KEY_QUALIFIERS = frozenset(
    {"api", "secret", "private", "access", "client", "signing", "encryption", "master", "app",
     "consumer", "session", "auth", "ssh", "deploy", "license", "service", "account", "shared",
     "webhook", "hmac", "jwt", "admin", "root", "basic", "http", "proxy", "digest", "write"}
)
_COMMAND_WORDS = frozenset({"process", "command", "cmd", "helper", "exec", "script", "hook", "run"})
#: A secret's member under one of these names describes it, and is shown.
_DESCRIPTIVE_WORDS = frozenset(
    {"url", "uri", "host", "hostname", "endpoint", "type", "kind", "region", "profile", "user",
     "username", "name", "id", "path", "file", "scope", "method", "mode", "format", "expires",
     "expiry", "ttl", "timeout"}
)
#: Rule B: one inert token has no whitespace, no shell metacharacter and no
#: leading path or YAML tag (``!!python/name:os.system``); ``$`` counts only
#: where it expands (``$X``, ``$(``, ``${``).
_INERT_RE = re.compile(r"(?![$/!]|\./|~/)(?:[^\s`|;&<>()$]|\$(?![({]))++")
_RUNS_RE = re.compile(r"\$[({]|`")  # a quoted value that runs or expands
#: In code (``password = getpass``), a name without a digit is a variable.
_REFERENCE_RE = re.compile(r"[A-Za-z_]++(?:\.[A-Za-z_]++)*+")
#: After a ``key: value`` (or a config ``key = value``), the value is one
#: token only when the line, a flow mapping or a comment ends next.
_VALUE_END_RE = re.compile(r"[ \t]*+(?:[,}\]#;\r\n]|\Z)")
#: An INI/TOML section header: every line after it is a config line.
_SECTION_RE = re.compile(r"(?m)^[ \t]*+\[\[?[A-Za-z0-9_.\"'][^\]\r\n]{0,127}\]\]?[ \t]*+\r?$")
_CONFIG_SUFFIXES = (".env", ".ini", ".cfg", ".conf", ".toml", ".yaml", ".yml", ".json", ".properties")
_SPAN_PATTERNS = (  # token patterns are run separately: they extend
    # Userinfo up to the LAST @ before the host: a password may hold an @.
    re.compile(r"(?i)(?<![a-z0-9+.-])[a-z][a-z0-9+.-]*+://[^\s/@:]*+:[^\s/]*@"),
    # curl's ``-u user:password`` (round 7); never an expansion.
    re.compile(
        r"(?:(?<=\s-u )|(?<=\s-u=)|(?<=\s--user )|(?<=\s--user=))"
        r"[^\s\"'`$|;&<>():]{1,256}+:[^\s\"'`$|;&<>()]{1,256}+(?=[\s\"']|\Z)"
    ),
    _ASSIGNMENT_RE,
)
_TOKEN_TAIL_RE = re.compile(r"[A-Za-z0-9_-]*+")
_LINE_START_RE = re.compile(r"\n(?=\S)")
_URL_SPAN_RE = re.compile(r"(?i)(?<![a-z0-9+.-])[a-z][a-z0-9+.-]*+://[^\s\"'<>`]++")
_URL_EDGE = "".join(map(chr, range(0x21)))  # urlsplit strips these at the ends


class SpanRedaction(NamedTuple):
    """Free text with its secret spans hidden."""

    text: str
    secrets: int  # merged hidden spans, not pattern hits
    lines: int  # lines inside spans that cross a line break


def _merge(spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _extend_to_token_end(text: str, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Run each span to the end of its token (``sk-...-TAIL``); touching spans
    merge. Right to left, so no stretch of text is scanned twice."""
    out: list[tuple[int, int]] = []
    for start, end in reversed(spans):
        limit = out[-1][0] if out else len(text)
        end = _TOKEN_TAIL_RE.match(text, end, limit).end()
        if out and end >= limit:
            end = out.pop()[1]
        out.append((start, end))
    return out[::-1]


def is_secret_name(key: object) -> bool:
    """Rule A: whether a key's last word names a secret (``DB_PASSWORD``,
    ``clientSecret``), not merely mentions one (``EXFIL_TOKEN_HOST``)."""
    words = _key_words(key)
    while words and _TRAILING_QUALIFIER_RE.fullmatch(words[-1]):
        words.pop()
    if not words:
        return False
    last = words[-1].rstrip("0123456789")
    if last in _QUALIFIED_WORDS:
        return len(words) > 1 and words[-2] in _KEY_QUALIFIERS
    return last in _SECRET_WORDS or last.endswith(_SECRET_WORD_ENDINGS)


def _key_words(key: object) -> list[str]:
    return [word.lower() for word in _KEY_WORD_RE.findall(str(key))]


def is_config_path(path: object) -> bool:
    """Whether a written file's name makes every line a config line."""
    name = str(path or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    return name.startswith(".env") or name.endswith(_CONFIG_SUFFIXES)


def _literal_span(match: re.Match[str], config: bool) -> tuple[int, int] | None:
    """The span a pattern hides; for an assignment, per Rules A and B.

    ``config`` says the line is a config line (a ``[section]`` came before,
    or the file's name says so), where a bare name is a value, not code.
    """
    kind = match.lastgroup
    if kind is None:
        return match.span()
    if not is_secret_name(match.group("key")):
        return None
    value = match.group(kind)
    start, end = match.span(kind)
    if kind in ("dq", "sq", "tq"):
        return None if _RUNS_RE.search(value) else (start, end)
    if kind == "block":  # a YAML block scalar follows a colon only
        return _block_body(match) if match.group("op") == ":" else None
    while value.endswith("}") and value.count("}") > value.count("{"):
        value, end = value[:-1], end - 1  # the brace closes code around it
    op = match.group("op")
    if not _INERT_RE.fullmatch(value) or (op is None and value.startswith("-")):
        return None  # what could run stays visible; so does a flag after a flag
    query = match.string[match.start() - 1 : match.start()] in ("?", "&")  # a URL's value
    if op == ":" or (op == "=" and config and not query):
        return (start, end) if _VALUE_END_RE.match(match.string, end) else None
    following = match.string[end : end + 1]
    if op == "=" and (match.group("pad") or following in (",", ")")):
        if _REFERENCE_RE.fullmatch(value):
            return None  # code reads a variable: ``password = getpass``
    return start, end


def _block_body(match: re.Match[str]) -> tuple[int, int] | None:
    """The indented body of a ``key: |`` block scalar, when every line of it
    is one inert token; otherwise nothing, so code in it stays visible."""
    text = match.string
    column = match.start() - max(text.rfind("\n", 0, match.start()), text.rfind("\r", 0, match.start())) - 1
    first = last = None
    pos = match.end()
    while (line_start := text.find("\n", pos) + 1) > 0:
        pos = text.find("\n", line_start)
        pos = len(text) if pos < 0 else pos
        line = text[line_start:pos].rstrip()
        content = line.lstrip(" \t")
        if not content:
            continue
        if len(line) - len(content) <= column:
            break
        if not _INERT_RE.fullmatch(content):
            return None
        first = line_start + len(line) - len(content) if first is None else first
        last = line_start + len(line)
    return None if first is None else (first, last)


def _ssh_strings(data: bytes, pos: int, count: int) -> int:
    """The offset after ``count`` length-prefixed SSH strings."""
    for _ in range(count):
        pos += 4 + int.from_bytes(data[pos : pos + 4])
    return pos


def _pgp_packets_end(data: bytes) -> bool:
    """Whether OpenPGP packet headers account for every byte, exactly."""
    pos = 0
    try:
        while pos < len(data):
            tag, first = data[pos], data[pos + 1]
            if tag & 0xC0 == 0x80 and tag & 3 != 3:  # old format: 1, 2 or 4 octets
                octets = 1 << (tag & 3)
                pos += 1 + octets + int.from_bytes(data[pos + 1 : pos + 1 + octets])
            elif tag & 0xC0 != 0xC0 or 224 <= first < 255:
                return False  # not a packet, or partial body lengths
            elif first < 192:
                pos += 2 + first
            elif first < 224:
                pos += 3 + ((first - 192) << 8) + data[pos + 2] + 192
            else:
                pos += 6 + int.from_bytes(data[pos + 2 : pos + 6])
    except IndexError:
        return False
    return pos == len(data)


def _is_key(data: bytes, label: str, iv: str | None) -> bool:
    """Whether decoded key-block bytes are exactly one key of ``label``."""
    if label == "OPENSSH PRIVATE KEY":
        magic = b"openssh-key-v1\0"
        pos = _ssh_strings(data, len(magic), 3)  # cipher, KDF, KDF options
        count = int.from_bytes(data[pos : pos + 4])
        return (
            data.startswith(magic)
            and 1 <= count <= 16
            and _ssh_strings(data, pos + 4, count + 1) == len(data)
        )
    if label.startswith("PGP "):
        return _pgp_packets_end(data)
    if iv:  # RFC 1421 ciphertext: whole cipher blocks
        return bool(data) and len(data) % (len(iv) // 2) == 0
    if len(data) < 2 or data[0] != 0x30:  # DER SEQUENCE
        return False
    size, head = data[1], 2
    if size & 0x80:
        head += size & 0x7F
        size = int.from_bytes(data[2:head]) if 3 <= head <= 6 else -1
    return head + size == len(data)


def _key_body_spans(
    text: str, begin: re.Match[str], body_end: int, block_end: int
) -> list[tuple[int, int]] | None:
    """Spans that hide a BEGIN..END block whose body is exactly a key.

    Lines may carry string-literal quotes (a key pasted into code); base64
    lines are any one width, as ssh-keygen's 70 is not whole quads. PGP
    armor headers stay visible: they are free text.
    """
    rows, start = [], begin.end()
    for brk in _KEY_BREAK_RE.finditer(text, start, body_end):
        rows.append((start, text[start : brk.start()].strip(" \t\"'")))
        start = brk.end()
    rows.append((start, text[start:body_end].strip(" \t\"'")))
    lines = [row for row in rows if row[1]]
    label = begin.group(1)
    pgp = label.startswith("PGP ")
    header_re = _ARMOR_HEADER_RE if pgp else _PEM_HEADER_RE
    index, iv = 0, None
    while index < len(lines) and (header := header_re.fullmatch(lines[index][1])):
        iv = iv or header.groupdict().get("iv")
        index += 1
    body = [line for _start, line in lines[index:]]
    if pgp and body and _ARMOR_CHECKSUM_RE.fullmatch(body[-1]):
        body.pop()
    if (
        not body
        or not all(_KEY_LINE_RE.fullmatch(line) for line in body)
        or any(len(line) != len(body[0]) for line in body[:-1])
        or len(body[-1]) > len(body[0])
    ):
        return None
    try:
        data = base64.b64decode("".join(body), validate=True)
    except (binascii.Error, ValueError):
        return None
    if not _is_key(data, label, iv):
        return None
    if pgp and index:
        return [begin.span(), (lines[index][0], block_end)]
    return [(begin.start(), block_end)]


def _key_block_spans(text: str) -> list[tuple[int, int]]:
    """Hidden spans for each private key block, verified or not.

    A block runs from a BEGIN marker to its END marker, else to the next
    BEGIN or the end of the text, so every stretch is read about once.
    """
    spans: list[tuple[int, int]] = []
    pos = 0
    while (begin := _KEY_BEGIN_RE.search(text, pos)) is not None:
        following = _KEY_BEGIN_RE.search(text, begin.end())
        limit = following.start() if following else len(text)
        label = begin.group(1) if begin.group(2) else None
        marker = f"-----END {label}-----"
        end = text.find(marker, begin.end(), limit) if label else -1
        block_end = limit if end < 0 else end + len(marker)
        verified = _key_body_spans(text, begin, end, block_end) if end >= 0 else None
        if verified is not None:
            spans += verified
        else:  # markers and base64 runs only; the rest stays readable
            spans.append(begin.span())
            region_end = end if end >= 0 else limit
            for run in _KEY_RUN_RE.finditer(text, begin.end(), region_end):
                spans.append(run.span())
                if tail := _KEY_TAIL_RE.match(text, run.end(), region_end):
                    spans.append(tail.span(1))
            if end >= 0:
                spans.append((end, block_end))
        pos = block_end
    return spans


def redact_text_spans(text: str, *, limit: int | None = None, config: bool = False) -> SpanRedaction:
    """Hide each credential-shaped span of free text, and count them.

    For file content shown before a write: one key in a comment hides that
    key, not the file, so the rest stays reviewable (TASK-47887 review).
    Every pattern is linear. With ``limit``, only output that comes from the
    first ``limit`` characters is returned, cut on original offsets, and
    only ``_SPAN_MARGIN`` more is read so a secret across the cut is found
    whole (security re-review: hidden spans shrink the text, so a cut on the
    output could show part of a secret). ``config`` reads every line as a
    config line (a written file's name says so: ``is_config_path``).
    """
    if limit is None and len(text) > _WINDOW_CHARS and not _is_entire_url(text):
        parts = []
        for window in _windows(text):
            parts.append(_redact_spans(window, None, config, False))
            config = config or _SECTION_RE.search(window) is not None  # carries on
        return SpanRedaction(
            "".join(part.text for part in parts),
            sum(part.secrets for part in parts),
            sum(part.lines for part in parts),
        )
    return _redact_spans(text, limit, config, True)


def _windows(text: str) -> Iterator[str]:
    """Consecutive pieces of ``text``, each cut where no hidden span crosses."""
    start = 0
    while (cut := _window_cut(text, start)) is not None:
        yield text[start:cut]
        start = cut
    yield text[start:]


def _window_cut(text: str, start: int) -> int | None:
    """The first line start past ``start + _WINDOW_CHARS`` that no hidden
    span crosses, or None. The line is unindented (so it ends any YAML block
    scalar) and outside a ``\"\"\"`` string and a BEGIN..END block, read as
    ``_key_block_spans`` reads one: an END must match its BEGIN's label, and
    a block without one runs to the next BEGIN."""
    pos, counted, quotes = start + _WINDOW_CHARS, start, 0
    while pos < len(text) and (line := _LINE_START_RE.search(text, pos)):
        cut = line.end()
        begin = text.rfind("-----BEGIN", start, cut)
        if begin >= 0:
            close = text.find("-----", begin + 10, begin + 128)
            marker = f"-----END {text[begin + 11 : close]}-----" if close >= 0 else None
            if not marker or text.find(marker, begin, cut) < 0:
                end = text.find(marker, cut) if marker else -1
                after = text.find("-----BEGIN", cut)
                if end < 0 and after < 0:
                    return None
                pos = after if end < 0 or 0 <= after < end else end
                continue
        quotes += text.count('"""', counted, cut)
        counted = cut
        if quotes % 2:
            if (close := text.find('"""', cut)) < 0:
                return None
            pos = close + 3
            continue
        return cut
    return None


def _redact_spans(text: str, limit: int | None, config: bool, entire: bool) -> SpanRedaction:
    """``redact_text_spans`` in one pass; ``entire`` lets a text that is
    one URL be read as one (a window of a longer text never is)."""
    if limit is not None:
        text = text[: limit + _SPAN_MARGIN]
    stop = len(text) if limit is None else limit
    tokens = [m.span() for pattern in _TOKEN_PATTERNS for m in pattern.finditer(text)]
    section = None if config else _SECTION_RE.search(text)
    config_from = 0 if config else section.start() if section else len(text) + 1
    found = (
        _literal_span(m, m.start() >= config_from)
        for pattern in _SPAN_PATTERNS
        for m in pattern.finditer(text)
    )
    spans = [
        span
        for span in _merge(
            [*_extend_to_token_end(text, _merge(tokens)), *_key_block_spans(text), *filter(None, found)]
        )
        if span[0] < stop
    ]
    out: list[str] = []
    marks: list[int] = []  # output offset of each hidden span's start
    size = pos = lines = 0
    for start, end in spans:
        out += (text[pos:start], REDACTED)
        size += start - pos
        marks.append(size)
        size += len(REDACTED)
        breaks = text.count("\n", start, end)
        lines += breaks + 1 if breaks else 0
        pos = end
    out.append(text[pos : max(pos, stop)])
    shown, secrets = "".join(out), len(spans)
    # Secret query values and userinfo the URL parser finds, on the text with
    # spans already hidden; a URL that holds a hidden span counts with it.
    urls = (
        [(0, len(shown))]
        if entire and _is_entire_url(shown)
        else [match.span() for match in _URL_SPAN_RE.finditer(shown)]
    )
    out, pos = [], 0
    for start, end in urls:
        url = shown[start:end]
        try:
            parts = urlsplit(url)
        except ValueError:
            continue  # unparseable text is not a URL to hide: keep it readable
        before = bisect_left(marks, end) - 1
        holds_hidden = before >= 0 and marks[before] + len(REDACTED) > start
        safe = _redact_url(url, _MAX_URL_NESTING)
        if safe == url and holds_hidden and REDACTED in parts.query:
            # A value hidden above reads as the URL parser writes it, as in
            # the captured target line (``%2A%2A%2A``).
            query = urlencode(parse_qsl(parts.query, keep_blank_values=True))
            safe = urlunsplit(parts._replace(query=query))
        if safe == url:
            continue
        out += (shown[pos:start], safe)
        pos = end
        secrets += not holds_hidden
    out.append(shown[pos:])
    return SpanRedaction("".join(out), secrets, lines)


def _is_entire_url(value: str) -> bool:
    """Whether ``urlsplit`` would read the whole value as one URL.

    It drops tabs and line breaks, so ``https://h/?\naccess_token=x`` is one
    URL, but other whitespace inside means text that merely starts like a
    scheme (YAML ``name: x``): urlsplit would join its lines (TASK-47887).
    """
    return bool(_URI_PREFIX_RE.match(value)) and not any(
        char.isspace() and char not in "\t\r\n" for char in value.strip(_URL_EDGE)
    )


def is_secret_key(key: str) -> bool:
    """Whether a mapping key / arg name looks like it holds a secret."""
    return bool(_SECRET_KEY_RE.search(str(key)))


def looks_like_secret_value(value: Any) -> bool:
    """Whether a value is shaped like a credential, whatever key it is under.

    Complements `is_secret_key`: that catches `{"api_key": "anything"}`, this
    catches `{"note": "sk-live-..."}`. Non-strings are never matched -- the
    caller redacts by key for those.
    """
    if not isinstance(value, str) or not value:
        return False
    return any(pattern.search(value) for pattern in _SECRET_VALUE_PATTERNS)


def _redact_value(value: Any, *, remaining_url_depth: int = _MAX_URL_NESTING) -> Any:
    """Redact scalar credential shapes and URI credentials for display only."""
    if isinstance(value, (bytes, bytearray)):
        # Decoded only to test the shape; the original is never returned once
        # it matches, and undecodable bytes are left alone.
        try:
            probe = value.decode("utf-8", "strict")
        except (UnicodeDecodeError, AttributeError):
            return value
        return REDACTED if looks_like_secret_value(probe) else value
    if looks_like_secret_value(value):
        return REDACTED
    if isinstance(value, str) and _URI_PREFIX_RE.match(value):
        if _is_entire_url(value):
            return _redact_url(value, remaining_url_depth)
        # Text that only starts like a URL: mapping and log callers hide it
        # whole if its URL reading would redact anything (TASK-47887 review);
        # only the approval preview redacts span by span.
        return REDACTED if _redact_url(value, remaining_url_depth) != value else value
    return value


def _is_present(value: Any) -> bool:
    """Whether a value is non-empty/non-None and thus worth redacting."""
    return value not in (None, "", {}, [], ())


def _redact_sequence(seq: Sequence[Any]) -> Sequence[Any]:
    """Deep-copy a list/tuple, redacting any nested Mappings it contains."""
    items = [
        redact_mapping(item)
        if isinstance(item, Mapping)
        else _redact_sequence(item)
        if isinstance(item, (list, tuple))
        else _redact_value(item)
        for item in seq
    ]
    return tuple(items) if isinstance(seq, tuple) else items


def redact_mapping(data: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deep copy with values under secret-looking keys replaced."""
    result: dict[str, Any] = {}
    for key, value in data.items():
        if is_secret_key(key) and _is_present(value):
            # A secret-keyed value must never survive, regardless of its
            # type (str, dict, list, ...) - this check must win over the
            # recursion branches below.
            result[key] = REDACTED
        elif isinstance(value, Mapping):
            result[key] = redact_mapping(value)
        elif isinstance(value, (list, tuple)):
            # Rebuild the sequence (copy) and redact nested Mappings inside
            # it. Strings/bytes are also Sequences but are handled by the
            # isinstance(value, (list, tuple)) check excluding them.
            result[key] = _redact_sequence(value)
        else:
            result[key] = _redact_value(value)
    return result


def redact_for_review(value: Any, *, config: bool = False, secret: bool = False) -> Any:
    """A deep copy of tool-call arguments for the approval card, by Rules A
    and B at every level (round 7): a string is hidden whole only under a key
    that names a secret, and never when it runs something; other text hides
    each secret span. A secret-named container passes its secrecy to its
    neutral members (``value``, ``data``), not to one whose key describes it
    or names a command (``url``, ``type``, ``credential_process``).
    """
    if isinstance(value, Mapping):
        return {
            key: redact_for_review(
                item,
                config=config,
                secret=is_secret_name(key)
                or (secret and not set(_key_words(key)) & (_COMMAND_WORDS | _DESCRIPTIVE_WORDS)),
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        items = [redact_for_review(item, config=config, secret=secret) for item in value]
        return tuple(items) if isinstance(value, tuple) else items
    if isinstance(value, str):
        if secret and value and not _RUNS_RE.search(value):
            return REDACTED
        return redact_text_spans(value, config=config).text
    if secret and value is not None and not isinstance(value, bool):
        return REDACTED  # a number; a typed true, false or null is no secret
    return _redact_value(value)


def redact_args(args: Sequence[str], *, secret_name: Callable[[str], bool] = is_secret_key) -> list[str]:
    """Redact CLI arg values: `--api-key VALUE` pairs and `key=value` forms.

    A value following a secret flag is redacted even when it starts with "-"
    (`--api-key -9f3a...`): the token is only treated as a new flag when it
    looks like a flag NAME -- short, and not a credential-length token. That
    keeps `--api-key --verbose` from swallowing `--verbose` while closing the
    leak where a secret merely began with a hyphen (TASK-26011 review, I5).

    Residual: a credential shorter than the flag-name bound and shaped exactly
    like a flag name is still read as a flag. Bare tokens are shape-checked
    separately, which covers the realistic forms.

    Args:
        args: Raw CLI argument tokens, e.g. as launched for a local MCP
            server profile (`command` + `args`).

    Returns:
        A new list of the same length with secret-looking values replaced
        by `REDACTED`; non-secret tokens are returned unchanged.
    """
    redacted: list[str] = []
    previous_was_secret_flag = False
    for arg in args:
        text = str(arg)
        if previous_was_secret_flag:
            previous_was_secret_flag = False
            if not _is_plausible_flag(text):
                # Covers the ordinary `--api-key VALUE` case AND a secret that
                # happens to start with "-" (`--api-key -9f3a...`), which the
                # old startswith("-") test let through unredacted.
                redacted.append(REDACTED)
                continue
            # The previous flag was never given a value (this arg really does
            # name another flag) - fall through and re-evaluate `text` so it
            # isn't silently swallowed as a secret value.
        inline = _INLINE_ARG_RE.fullmatch(text)
        if inline and secret_name(inline.group("key")):
            redacted.append(f"{inline.group('key')}={REDACTED}")
            continue
        # Check the whole token first so credential-shaped names stay masked.
        safe = _redact_value(text)
        if inline and safe == text:
            key, value = inline.group("key", "value")
            quote = value[0]
            if len(value) > 1 and quote in {"'", '"'} and value.endswith(quote):
                value = f"{quote}{_redact_value(value[1:-1])}{quote}"
            else:
                value = _redact_value(value)
            safe = f"{key}={value}"
        redacted.append(safe)
        if not inline and text.startswith("-") and secret_name(text.lstrip("-")):
            previous_was_secret_flag = True
    return redacted


def _redact_netloc(netloc: str) -> str:
    """Strip `user:password@` credentials from a URL authority."""
    if "@" not in netloc:
        return netloc
    _userinfo, _, host = netloc.rpartition("@")
    return f"{REDACTED}@{host}"


def redact_url(url: str) -> str:
    """Redact credentials in a URL: query values, and `user:pass@` userinfo.

    Query values are judged by name AND by shape, so a secret under an
    innocuous parameter name does not survive (TASK-26011 review, I6).
    Nested URL values beyond the inspection limit are masked as a whole.
    """
    return _redact_url(url, _MAX_URL_NESTING)


def _redact_url(url: str, remaining_depth: int) -> str:
    if remaining_depth == 0:
        return REDACTED
    try:
        parts = urlsplit(str(url))
    except ValueError:
        return REDACTED
    if not parts.query and "@" not in parts.netloc and "=" not in parts.fragment:
        return str(url)
    nested_depth = remaining_depth - 1
    original_query = parse_qsl(parts.query, keep_blank_values=True)
    query = [
        (
            key,
            REDACTED
            if is_secret_key(key)
            else _redact_value(value, remaining_url_depth=nested_depth),
        )
        for key, value in original_query
    ]
    original_fragment = (
        parse_qsl(parts.fragment, keep_blank_values=True) if "=" in parts.fragment else []
    )
    fragment_values = [
        (
            key,
            REDACTED
            if is_secret_key(key)
            else _redact_value(value, remaining_url_depth=nested_depth),
        )
        for key, value in original_fragment
    ]
    fragment = (
        urlencode(fragment_values)
        if fragment_values != original_fragment
        else parts.fragment
    )
    netloc = _redact_netloc(parts.netloc)
    if query == original_query and netloc == parts.netloc and fragment == parts.fragment:
        return str(url)
    return urlunsplit(
        (
            parts.scheme,
            netloc,
            parts.path,
            urlencode(query),
            fragment,
        )
    )
