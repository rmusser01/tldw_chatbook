"""Secret redaction applied at every MCP display and log boundary."""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

REDACTED = "***"
_MAX_URL_NESTING = 8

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
#: A private key block is hidden whole only when every line between BEGIN and
#: END is key body: base64 in whole quads, a PGP checksum, an RFC 1421 or
#: armor header with a plain value, or a blank line. Anything else (code)
#: ends the block, and then only the header itself is hidden: a planted
#: header must never hide the code after it (security review, Critical).
_PEM_EOL = r"(?=[ \t]*+(?:\r?\n|\\n))"
_PEM_SEP = r"[ \t]*+(?:\r?\n|\\n)[ \t]*+"
_PEM_LINE = (
    r"(?>(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{4}|[A-Za-z0-9+/]{3}=|[A-Za-z0-9+/]{2}==)"
    + _PEM_EOL
    + r"|=[A-Za-z0-9+/]{4}"
    + _PEM_EOL
    + r"|(?:Proc-Type|DEK-Info|Version|Comment|Hash|Charset): [A-Za-z0-9 .,:/+_-]{0,100}"
    + _PEM_EOL
    + r"|"
    + _PEM_EOL
    + r")"
)
_PEM_LABEL = r"(?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----"
#: Secret-looking assignments in free text, where the value has no known
#: shape (``aws_secret_access_key = ...``, ``DB_PASSWORD=hunter2``,
#: ``"api_key": "..."``). The key must hold a secret word and the value must
#: be one plain token: a call, substitution or subscript stays readable.
_ASSIGNMENT_RE = re.compile(
    r"(?i)(?<![a-z0-9_.-])(?<!//)"
    r"(?=[a-z0-9_.-]*?(?:token(?!s|iz)|secret|passw(?:or)?d|api[-_]?key|private[-_]?key"
    r"|access[-_]?key|authorization|bearer|credential))"
    r"[a-z0-9_.-]++[\"']?[ \t]*+[:=][ \t]*+"
    r"(?:\"(?P<dq>[^\"\s$`();|&<>{}\\]++)\"|'(?P<sq>[^'\s$`();|&<>{}\\]++)'"
    r"|(?P<bare>[^\s\"'$`();|&<>{}\\,\[\]]++)(?=[\s,;})\]&]|\Z))"
)
_SPAN_PATTERNS = (  # token patterns are run separately: they extend
    re.compile(rf"-----BEGIN {_PEM_LABEL}(?:{_PEM_SEP}{_PEM_LINE})*+{_PEM_SEP}-----END {_PEM_LABEL}"),
    re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?(?:-----)?"),
    # Userinfo up to the LAST @ before the host: a password may hold an @.
    re.compile(r"(?i)(?<![a-z0-9+.-])[a-z][a-z0-9+.-]*+://[^\s/@:]*+:[^\s/]*@"),
    _ASSIGNMENT_RE,
)
_TOKEN_TAIL_RE = re.compile(r"[A-Za-z0-9_-]*+")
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


def redact_text_spans(text: str) -> SpanRedaction:
    """Hide each credential-shaped span of free text, and count them.

    For file content shown before a write: one key in a comment hides that
    key, not the file, so the rest stays reviewable (TASK-47887 review).
    Every pattern is linear, but callers bound what they pass: this runs on
    the run's worker before the card shows.
    """
    tokens = [m.span() for pattern in _TOKEN_PATTERNS for m in pattern.finditer(text)]
    spans = _merge(
        [
            *_extend_to_token_end(text, _merge(tokens)),
            *(
                match.span(match.lastgroup) if match.lastgroup else match.span()
                for pattern in _SPAN_PATTERNS
                for match in pattern.finditer(text)
            ),
        ]
    )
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
    out.append(text[pos:])
    shown, secrets = "".join(out), len(spans)
    # Secret query values and userinfo the URL parser finds, on the text with
    # spans already hidden; a URL that holds a hidden span counts with it.
    urls = (
        [(0, len(shown))]
        if _is_entire_url(shown)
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


def redact_args(args: Sequence[str]) -> list[str]:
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
        if inline and is_secret_key(inline.group("key")):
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
        if not inline and text.startswith("-") and is_secret_key(text.lstrip("-")):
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
