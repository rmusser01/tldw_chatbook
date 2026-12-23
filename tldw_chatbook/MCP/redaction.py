"""Secret redaction applied at every MCP display and log boundary.

The approval card's span mode (TASK-47887 security reviews) has three rules:

* Rule A: a value is hidden only under a key whose last word names a secret
  (``is_secret_name``).
* Rule B (rounds 15 to 21): quoted or not, a span is hidden only when its
  value is one inert token (``_INERT_RE``): no whitespace of any kind, no
  shell metacharacter, no quote or backslash (a hidden one changes how the
  rest of the line reads), nothing that expands (round 20: bash, as sh too,
  ran ``{env,/abs/x}`` from package.json's ``"token"`` script): no ``$``
  (``env$IFS/abs/x`` splits), backtick, brace ``{`` or glob ``*``, ``?`` or
  ``[``, no zsh ``=cmd`` start, and no leading path (``/``, ``./``, ``../``,
  ``~``, ``C:/``) or ``!``, at its start or after any ``=`` or ``:`` in it
  (round 18: ``Bearer GIT_SSH=/abs/x`` hid as a token, and git ran
  ``/abs/x``; round 19: ``PATH=ab:/abs/bin`` put a shim on git's PATH), and
  no ``/..`` anywhere (round 21: sh ran ``Docs/../../abs/x``, which climbs
  from a directory that exists to any path). Every
  text-mode span goes through that check in ``_literal_span`` (values, URL
  userinfo, an Authorization header's credential, a token68 that ends its
  word), and so do every word of a token, each value the URL
  stage masks, and an unverified key block's runs and short last line (which
  shows if it holds ``/``); only a verified key block (Rule C b) and the
  fixed-shape BEGIN/END markers are exempt. A URL is masked where each value
  stands and never re-serialized (``urlencode`` turned ``&/abs/x&`` into
  ``&%2Fabs%2Fx=&``), its scheme shows (git runs ``git-remote-<scheme>``), it
  is read with tabs and line breaks dropped as urlsplit reads it, over lines
  too, and a nested URL that hides anything is masked whole; no value hides
  past a tab or line break after its ``=``, where a shell splits words (round
  18: bash ran the word after ``&token=<TAB>``). Curl's ``-u`` never hides
  in text (round 24): rounds 19 to 23 each found a shell reading (an
  expansion, a quote, a comment, a ``\\`` line end, data that xargs reads)
  in which the text parse took curl for the command while the shell ran GNU
  sed, and the hidden word was its ``s:...:e`` script. An
  argv element reads as text does, masked in place, and is never hidden whole
  (rounds 17 to 18: git ran the ``--upload-pack`` marker beside a
  credential); only a key block that decodes hides there, and Rule A adds,
  each only as one inert word (round 19: argv runs, and
  ``sh -c "GH_TOKEN=abc; /abs/x"`` hid the command), a secret flag's value, a
  secret-named ``key=value``, the part after the first ``:`` of curl's ``-u``
  or ``--user`` value when it holds no ``:`` (the user name always shows),
  and the glued ``-pPASSWORD`` of the mysql family (elsewhere ``-p2222`` is
  a port). The program is the first element, or a ``program`` or
  ``command`` key beside ``argv``, ``args`` or ``arguments`` when the list
  starts with an option (it cannot name its own program), each of the two
  keys given is a string of one plain word (``_PROGRAM_WORD_RE``), and they
  name the same program (round 25: ``{"command": "curl", "argv": ["sed",
  ...]}`` hid sed's script; round 26: ``"sed -i/curl"`` read as curl, and a
  list-valued ``program`` was skipped). The price: a key with a space, such
  as ``C:\\Program Files\\curl\\curl.exe``, or a ``\\`` (``C:\\bin\\curl.exe``,
  round 28) names no program, so curl's password shows. A hub launch
  config's ``command`` is the program, since the hub runs it with ``args``
  (a command line there is a relative file, ceiling (i)), when it is such a
  word (round 28). It is read past a wrapper (``sudo``, ``env``,
  ``nohup``, ``xargs``, ``exec``, ``command``), its options and their
  values as getopt reads them (``_program_at``, rounds 20 to 23: a
  cluster's first value letter takes the rest, an option takes a word only
  when it is listed as taking one, a unique long prefix reads as its name,
  after ``--`` the next word is the program, only env and sudo take
  ``NAME=x``, and an unknown option, an ambiguous prefix, ``env -S`` or
  ``=x`` on a long option that takes none reads as no program), and ``-u``
  or ``-p`` counts only after it. A flag takes no value when it is a glued
  ``-xVALUE`` (``env -uGH_TOKEN /abs/x`` hid the path), when a word of it is
  ``no``, ``skip``, ``ask``, ``prompt`` or ``stdin``, or when it is mysql's
  bare ``--password``, which prompts.
  Position rule: a key that is also a command (the closed
  ``_COMMAND_SECRETS`` list: ``pwd``, ``passwd``, ``pass``, ``jwt``...) is
  hidden only at the start of its statement
  (``_starts_statement``), where it names a variable: after a line start,
  ``;``, ``&``, ``|`` or ``(`` (not a redirect's ``>|``, ``>&``, ``<&``),
  reserved words such as ``then``, ``!``, ``time`` or ``coproc``, a
  ``function NAME`` or ``NAME ()`` before its ``{``, and ``NAME=x`` or
  ``export``-style words. After any other word (``alias`` in any spelling,
  ``eval``, a command it is an argument of) its value shows, so
  ``alias pwd='reboot'`` shows. Rounds 7 to 14 hid any quoted value without
  ``$(``, ``${`` or a backtick, so a quote opened earlier on the line made
  the command after it the "value"
  (``NOTE="see password="; /abs/marker; echo "done"``). Accepted ceilings:
  (i) a single token used as a command name is hidden: npm's
  ``"scripts": {"token": "reboot"}``, an argv ``--token reboot``, an argv
  that starts with an option under a ``program`` key that names another
  program (the key is believed there), a key block's short last line
  without ``/``, a name given by
  ``eval`` or a function, any secret word that is a command on the user's
  PATH but not in the closed list (``alias jwt=reboot`` hid until round 17
  added jwt-cli's ``jwt``), and a relative ``dir/file`` that never climbs
  (no ``/..``, round 21), which runs only an executable an attacker already
  placed (base64 values hold ``/``, so ``/`` alone cannot be refused), and
  in argv, when the program is misread as curl, the colon-free inert part
  after the first ``:`` of a ``-u`` value, which is a sed script's command
  and ``e`` flag when the ``:`` sits in its regex (``s,^.*:,m,e`` hides
  ``,m,e``). A misread needs a wrong wrapper table, or a believed key over a
  list that starts with an option (round 25 narrowed it to that). A list a
  tool joins for ``sh -c`` (Node's ``shell: true``) misreads no program, by
  two rules. First (round 28): a hidden value harms only if the program
  runs it, so what must agree is which program runs, and it is the one
  exec runs exactly when every word ``_program_at`` reads (wrapper names,
  their options and option values, ``NAME=x`` and the program word) is one
  the shell reads as that same single literal word. Each must match
  ``_PROGRAM_WORD_RE`` (the program word and wrapper names) or
  ``_LITERAL_ARG_RE`` (the words between), or no program is known. They
  leave out each character POSIX quoting makes special in a word:
  whitespace, ``|``, ``&``, ``;``, ``<``, ``>``, ``(``, ``)``, ``$``, a
  backtick, ``\\``, ``"``, ``'``, the pattern characters ``*``, ``?`` and
  ``[``, brace expansion's ``{`` and ``}``, ``~`` and ``#``; ``=`` is
  allowed after the first word only, since a shell reads an assignment only
  before the command name. The words between also take ``,``, ``@``, ``%``
  and an empty ``{}`` (round 29: ``xargs -I {}``, ``sudo -u u@d`` and
  ``--preserve-env=PATH,HOME`` showed): a ``,`` matters only inside a brace
  expansion, which needs a ``{`` with content before its ``}``; ``@``
  expands only as ``$@`` or ``@(``, which need ``$`` or ``(``; ``%`` is a
  job spec only as a command word, which these words never are; and an
  empty ``{}`` is never expanded. A ``{`` must be followed at once by ``}``,
  so ``{,}``, ``{a}`` and ``{a,b}`` still fail.
  ``["X=/curl", "sed", ...]`` runs sed under a
  shell, and ``["env", "-u", ">", "curl", "v", "sed", ...]`` redirects into
  a file named curl and runs sed; both show. The price: a ``\\``, ``$``,
  ``*`` or space in those words shows curl's and mysql's passwords
  (``C:\\bin\\curl.exe``, ``env -u $E curl``, ``sudo -p '*' curl``).
  Second (round 27), once the program agrees: curl's and mysql's rules
  stop at the first element holding ``;``, ``&``, ``|``, ``(``, ``\\n`` or
  a backtick (``_SHELL_STARTS``). In
  the POSIX grammar with bash's additions a command starts only after a
  control operator (``;``, ``&``, ``|``, a newline, and their forms
  ``;;``, ``&&``, ``||``, ``|&``, ``;&``) or inside a subshell or a command,
  process or arithmetic substitution, each opened by ``(`` (``$(``, ``<(``,
  ``>(``, ``$((``) or a backtick. Reserved words (``then``, ``do``, ``{``,
  ``!``), aliases and assignments act only where a command starts, a
  here-doc body needs a newline, and no expansion without ``(`` or a
  backtick runs a command the list names. bash 3.2 and 5.2, dash and macOS
  ``/bin/sh`` read only ``\\n`` as a line end (``\\r``, ``\\v``, ``\\f``,
  NEL, U+2028 and U+2029 stay in the word), and a ``\\`` at an element's
  end quotes only the joining space. The price: an element before curl's
  ``-u`` that holds one shows the password (``["curl",
  "https://h/?a=1&b=2", "-u", "u:S1"]``); after it, it still hides; (ii)
  a hidden token glued onto a visible word runs with it
  (``/abs/dir/"password="x"`` runs ``/abs/dir/password=x``), though the
  visible ``/abs/dir/`` shows that something runs; (iii) a BEGIN marker glued
  to an assignment (``x=-----BEGIN RSA PRIVATE KEY``) makes its label's first
  word a command, so only the real labels are read, and none of them names a
  standard command. Details' Show hidden values reads each. The price, in the
  text view only: a passphrase with a space, ``&``, ``()``, a quote or a
  backslash, a bearer token or unverified key line starting with a path, in
  argv a value with a space, a path or a line break (``--password 'a b'``),
  ``sshpass -pSECRET``, curl's glued ``-uuser:pass``, a curl password with
  a ``:`` (``-u admin:pa:ss``), curl's ``-u`` after another wrapper
  (``nice curl``), after ``--`` and ``NAME=x`` (``env -- FOO=1 curl``,
  though GNU env reads ``FOO=1``), after a wrapper option the tables do not
  hold or an ambiguous prefix (``sudo --frobnicate curl``, ``sudo -Z curl``,
  ``env --i curl``; ``sudo -Z mysql -pX`` too) or after ``env -S`` (its
  value is the command), curl's ``-u`` password anywhere in text (round
  24), a value with ``$``, ``{``, ``*``, ``?`` or ``[`` (``Pa$$w0rd``) or
  with ``/..`` (``x/...``), a URL
  value past the depth cap that holds a ``?``, a URL's values past a ``;``,
  ``|`` or ``$(`` or with a tab or line break after the ``=``
  (``api_key=S<TAB>K`` shows ``K``), and a command-named key anywhere but a
  statement's start (a JSON key after a comma, a YAML ``- pwd:`` item,
  ``case a in a) pwd=x``, a line after a comment that ends in ``\\`` such
  as ``# C:\\dir\\``, after a CR-only line end, or after a run of 256 or
  more ``\\``, read as continued since its parity is not counted) show; a
  verified key block stays hidden whole, and a tool argument named as a
  secret is hidden whole (Rule A). In argv, ``-pX`` hides only when the
  program is mysql, mysqldump, mariadb or mysqladmin.
* Rule C (round 14): a hidden span crosses a line break only for
  (a) a JSON value on the line after its key, in a file named ``.json``,
  ``.jsonc`` or ``.json5`` (a JSON string holds no raw line break, so it
  cannot carry a script over lines), or
  (b) a BEGIN..END block whose body decodes to exactly a key (``_is_key``).
  Accepted ceiling of (b): a crafted key whose base64 line is a 64-character
  path to an executable the attacker already placed hides that line.
  Every other hidden span is on one line. Rounds 12 and 13 also let a
  quoted value over lines in a data language (``.py``, ``.toml``, ``.yaml``
  ...) and a YAML block scalar hide lines; both were dropped, because data
  files embed shell (a CI ``run: |`` block, a cargo-make ``script``,
  ``os.system`` of a triple-quoted string, a ``.py`` with an sh shebang),
  and in Python a hidden ``return`` skips the visible code after it.
"""

from __future__ import annotations

import base64
import binascii
import re
from bisect import bisect_left
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, NamedTuple
from urllib.parse import unquote_plus, urlsplit

REDACTED = "***"
_MAX_URL_NESTING = 8
#: Span mode reads this far past its limit, so a secret that crosses the
#: limit is still found whole and hidden whole.
_SPAN_MARGIN = 16 * 1024
#: Without a limit, long text is read in windows of about this size, so no
#: single regex pass holds the GIL for long (security re-review round 8: a
#: ticker on another thread stalled 263 ms while Details read 2 x 1 MB).
_WINDOW_CHARS = 64 * 1024
#: A span that can cross a line (a JSON value on the line after its key, a
#: value on the line after its ``name``) starts and ends this close to a cut.
_CUT_MARGIN = 2048
_MAX_CROSSINGS = 16  # past that many spans across candidate cuts, read the rest whole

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
    # and are long; prose after the word "basic" is neither. Round 18: an
    # RFC 6750 b64token, ``=`` only as padding and ending its word, so
    # ``Bearer GIT_SSH=/x`` is no token (it hid ``NAME=/path``; git ran it).
    re.compile(
        r"(?i)\b(?:bearer|basic)\s+(?=[A-Za-z0-9._~+/-]*[0-9])"
        r"[A-Za-z0-9._~+/-]{16,}+=*+(?![A-Za-z0-9._~+/=-])"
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
#: Only real labels (OpenSSL's PEM strings, OpenSSH, PGP): glued to ``x=``,
#: a label's first word runs, and none of these names a command (round 15).
_KEY_BEGIN_RE = re.compile(
    r"-----BEGIN ((?:(?:ANY|RSA|DSA|EC|SM2|ENCRYPTED|OPENSSH) )?PRIVATE KEY|PGP PRIVATE KEY BLOCK)(-----)?"
)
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
#: "x"``, ``--password x``, ``setx TOKEN x``.
#: ``_literal_span`` applies the rules in the module docstring: Rule A, the
#: key's last word names a secret (``is_secret_name``); Rule B, the value,
#: quoted or not, is one inert token; and Rule C for a JSON value on the
#: next line.
#: The lookahead is a cheap superset of Rule A. Keys and values are bounded
#: and a bare value holds no ``=``, so every start is cheap.
_ASSIGNMENT_RE = re.compile(
    r"(?i)(?:(?<=setx[ \t])(?P<setx>)|(?<![a-z0-9_.-])(?<!//))"
    r"(?=[a-z0-9_.-]{0,256}?(?:pass|pwd|secret|token|key|pin|credential|auth|cookie|session|bearer|jwt|otp|code))"
    r"(?P<key>(?P<flag>--?)?[a-z0-9_.-]{1,256}+)"
    r"(?:[\"']?(?P<pad>[ \t]*+)(?P<op>[:=])[ \t]*+|(?(setx)[ \t]++|(?(flag)[ \t]++|(?!))))"
    # Round 14 (Rule C): a quoted value ends on its key's line.
    r"(?:\"\"\"(?P<tq>(?:[^\"\r\n\x85\u2028\u2029]|\"(?!\"\")){1,1024}+)\"\"\"|'''(?P<tsq>(?:[^'\r\n\x85\u2028\u2029]|'(?!'')){1,1024}+)'''"
    r"|\"(?P<dq>[^\"\r\n\x85\u2028\u2029]{1,1024}+)\"|'(?P<sq>[^'\r\n\x85\u2028\u2029]{1,256}+)'"
    r"|\r?\n[ \t]{0,256}+\"(?P<ndq>[^\"\r\n\x85\u2028\u2029]{1,256}+)\""  # JSON: the value on the next line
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
    {"pass", "pwd", "pin", "passcode", "otp", "totp", "jwt", "cookie", "credential", "credentials", "bearer"}
)
_SECRET_WORD_ENDINGS = (
    "password", "passwd", "passphrase", "secret", "token", "apikey", "secretkey",
    "privatekey", "accesskey", "authorization",
)
_KEY_QUALIFIERS = frozenset(
    {"api", "secret", "private", "access", "client", "signing", "encryption", "master", "app",
     "consumer", "session", "auth", "ssh", "deploy", "license", "service", "account", "shared",
     "webhook", "hmac", "jwt", "admin", "root", "basic", "http", "proxy", "digest", "write"}
)
_CODE_QUALIFIERS = frozenset(
    {"pin", "otp", "mfa", "totp", "recovery", "backup", "verification", "auth", "security", "access", "sms",
     "2fa", "oauth", "authorization", "login", "reset", "onetime"}  # 2fa_code, one_time_code
)
_TOKENS_QUALIFIERS = frozenset({"access", "refresh", "api", "auth", "bearer", "session", "id"})
#: Secret only after one of its qualifiers: ``api_key``, ``pin_code``,
#: ``access_tokens``; a bare ``key``, ``session``, ``auth``, ``code``
#: (``status_code``) or ``tokens`` (``max_tokens``) shows.
_QUALIFIED_WORDS = {"key": _KEY_QUALIFIERS, "session": _KEY_QUALIFIERS, "auth": _KEY_QUALIFIERS,
                    "code": _CODE_QUALIFIERS, "tokens": _TOKENS_QUALIFIERS}
_NO_SINGULAR = frozenset({"tokens", "pins"})  # a count, and GPIO or version pins
_COMMAND_WORDS = frozenset({"process", "command", "cmd", "helper", "exec", "script", "hook", "run"})
#: A secret's member under one of these names describes it, and is shown.
_DESCRIPTIVE_WORDS = frozenset(
    {"url", "uri", "host", "hostname", "endpoint", "type", "kind", "region", "profile", "user",
     "username", "name", "id", "path", "file", "scope", "method", "mode", "format", "expires",
     "expiry", "ttl", "timeout"}
)
#: Rule B: one inert token has no whitespace, no shell metacharacter, no
#: quote or backslash (round 16: a hidden one changes how the rest of the
#: line reads), and does not start with a path (``/``, ``./``, ``../``,
#: ``~``, ``C:/``) or ``!``, a YAML tag or git alias. A backslash path cannot
#: be inert at all, so the lookahead needs only the ``/`` forms. Round 18: the same leads
#: are refused after any ``=`` in it (``GIT_SSH=/abs/x`` runs ``/abs/x``), and
#: round 19 after any ``:`` (``PATH=ab:/abs/bin`` put the shim on git's PATH).
#: Round 20: nothing in it expands (bash, as sh too, ran ``{env,/abs/x}``):
#: no brace ``{``, glob ``*``, ``?`` or ``[``, no ``$`` at all
#: (``env$IFS/abs/x`` splits into two words), and no zsh ``=cmd`` start.
_INERT_LEAD = r"(?![/!~]|\.{1,2}/|[A-Za-z]:/)"
#: Round 21: no ``/..`` anywhere (``Docs/../../abs/x`` climbs from a
#: directory that exists to any path); a ``/`` or ``.`` alone still counts.
_INERT_RE = re.compile(rf"(?!=){_INERT_LEAD}(?:[^\s`|;&<>()$'\"\\=:{{*?\[/]|/(?!\.\.)|[=:]{_INERT_LEAD})++")
_RUNS_RE = re.compile(r"\$[({]|`")  # a tool argument that runs or expands (structured mode)
#: A JSON value on the line after its key (round 10) is hidden only when
#: its key leads its line, as in a JSON object (after ``#`` it is a comment).
_LINE_LEAD_RE = re.compile(r"[ \t]*+(?:export[ \t]++|[-{,][ \t]*+)*+[\"']?")
#: Secret names that are also commands (round 16): ``is_secret_name`` of
#: every executable in /bin, /usr/bin, /sbin and /usr/sbin on macOS 26, and
#: of common Linux packages (shadow, coreutils, apache2-utils, samba, krb5,
#: ldap-utils, slapd, cups, NIS, TigerVNC, pass, makepasswd, mosquitto,
#: wpa_supplicant, systemd), and developer CLIs (round 17: jwt-cli's
#: ``jwt``, ``totp``, ``otp``, ``bearer``). ``alias pwd=reboot`` makes
#: ``pwd`` run reboot. The list is closed: another secret word that is a
#: command on the user's PATH is ceiling (i).
_COMMAND_SECRETS = frozenset({
    "pwd", "passwd", "kpasswd", "ldappasswd", "firmwarepasswd", "htpasswd", "slappasswd", "unsetpassword",
    "pass", "gpasswd", "chpasswd", "chgpasswd", "mkpasswd", "makepasswd", "smbpasswd", "vncpasswd",
    "tigervncpasswd", "lppasswd", "yppasswd", "mosquitto_passwd", "wpa_passphrase", "systemd-ask-password",
    "jwt", "totp", "otp", "bearer",
})
#: Such a key is hidden only where it starts its statement, so it names a
#: variable: a line start (unless the line before ends in an odd run of
#: ``\``), or after a ``;``, ``&``, ``|`` or ``(`` that no ``\``, ``<`` or
#: ``>`` comes right before (round 17: ``>|``, ``>&``, ``2>&1``, ``<&0``
#: are redirects, and ``alias >|x pwd=x`` defines ``pwd``); then ``{`` or
#: ``[`` and the reserved words ``then``, ``do``, ``else``, ``elif``,
#: ``if``, ``while``, ``until``, ``!``, ``coproc`` and ``time`` (``-p``), a
#: ``function NAME`` or ``NAME ()`` before its ``{`` (round 18), any ``NAME=x``
#: prefixes, and ``export``, ``local``, ``declare``, ``readonly`` or
#: ``typeset`` with its options. Any other word before it (``alias`` in any
#: spelling, ``eval``, a command it is an argument of) shows the value. A
#: closing ``)`` or backtick is no start: ``$(echo alias) pwd=x`` and
#: ``\`echo alias\` pwd=x`` define ``pwd`` (bash ran both), as do ``x=\;``
#: and ``x={`` before it. A match holds no line break, so the search reads
#: the key's own line, at most 256 characters back (``_starts_statement``).
_ASSIGN_WORD = r"[A-Za-z_][A-Za-z0-9_]*+=[^\s;&|()<>`'\"\\]*+[ \t]++"
_STATEMENT_BODY = (
    r"[ \t]*+(?:[{\[][ \t]*+|(?:then|do|else|elif|if|while|until|!|coproc|time(?:[ \t]++-p)?)[ \t]++"
    r"|(?:function[ \t]++[^\s;&|()<>`'\"\\$=]++(?:[ \t]*+\(\))?|[^\s;&|()<>`'\"\\$=]++[ \t]*+\(\))[ \t]*+)*+"
    rf"(?:{_ASSIGN_WORD})*+(?:(?:export|local|declare|readonly|typeset)(?:[ \t]++[-+][A-Za-z-]*+)*+[ \t]++(?:{_ASSIGN_WORD})*+)?"
    r"[\"']?\Z"
)
_STATEMENT_LEAD_RE = re.compile(r"(?m)(?:^|(?<![\\<>])[;&|(])" + _STATEMENT_BODY)
_STATEMENT_MID_RE = re.compile(r"(?<![\\<>])[;&|(]" + _STATEMENT_BODY)  # on a continued line
#: A public key grants access and is no secret, so it is never hidden
#: (round 10: a create-server ``ssh_keys`` value that grants root showed as
#: ``***`` with no way to read it). Only a whole public-key line counts
#: (round 11: ``ssh-rsa hunter2`` is a password with a prefix).
#: Round 12: as in authorized_keys, with sshd's options before it (whose
#: ``command="…"`` shows with the line; any other word first is no key) and
#: certificate types.
_KEY_OPTION = (
    r"(?i:agent-forwarding|cert-authority|command|environment|expiry-time|from|no-agent-forwarding"
    r"|no-port-forwarding|no-pty|no-touch-required|no-user-rc|no-x11-forwarding|permitlisten|permitopen"
    r"|port-forwarding|principals|pty|restrict|tunnel|user-rc|verify-required|x11-forwarding)"
    r'(?:="(?:[^"\\]|\\.)*+")?'
)
_PUBLIC_KEY_RE = re.compile(
    rf"(?:{_KEY_OPTION}(?:,{_KEY_OPTION})*+ )?"
    r"(?:(?:ssh-(?:ed25519|rsa|dss)|ecdsa-sha2-nistp[0-9]++)(?:-cert-v01@openssh\.com)?|sk-[^\s@]++@openssh\.com)"
    r" AAAA[A-Za-z0-9+/]++={0,3}+(?: \S.*)?"
)
_SSH2_BLOCK_RE = re.compile(  # RFC 4716: headers, then the key's base64
    r"(?m)^[ \t]*+---- BEGIN SSH2 PUBLIC KEY ----[ \t]*+\r?\n(?:[ \t]*+[!-9;-~]{1,64}+: [^\r\n]*+\r?\n)*+"
    r"[ \t]*+AAAA[A-Za-z0-9+/]*+={0,3}+[ \t]*+\r?\n(?:[ \t]*+[A-Za-z0-9+/]++={0,3}+[ \t]*+\r?\n)*+"
    r"[ \t]*+---- END SSH2 PUBLIC KEY ----[ \t]*+$"
)


def _is_public_key(value: str, ssh: bool = False) -> bool:
    """Whether ``value`` holds public keys and nothing else: key lines and
    RFC 4716 blocks, at least one key. ``#`` comments and blank lines may
    sit between them only under an SSH name (``_names_ssh``, round 13:
    ``{"password": "# hunter2\\nssh-ed25519 …"}`` showed its password)."""
    rest, blocks = _SSH2_BLOCK_RE.subn("", value) if "---- BEGIN SSH2" in value else (value, 0)
    lines = [line.strip() for line in rest.strip().splitlines()]
    if ssh:
        lines = [line for line in lines if line and not line.startswith("#")]
    return bool(blocks or lines) and all(_PUBLIC_KEY_RE.fullmatch(line) for line in lines)


def _names_ssh(key: object) -> bool:
    """Whether a key names SSH public keys (round 14): its last word is
    ``key(s)`` or ``pubkey(s)``, or it ends ``known_hosts``, and no other
    word is one of Rule A's (``ssh_keys``, ``public_key`` and
    ``authorized_keys`` do; ``ssh_password``, ``ssh_private_key`` and
    ``ssh_api_key`` do not)."""
    *others, last = _key_words(key) or [""]
    if others[-1:] == ["known"] and last == "hosts":
        others.pop()
    elif last not in ("key", "keys", "pubkey", "pubkeys"):
        return False
    return not any(
        word in _SECRET_WORDS or word.endswith(_SECRET_WORD_ENDINGS) or (word in _KEY_QUALIFIERS and word != "ssh")
        for word in others
    )


#: In code (``password = getpass``), a name without a digit is a variable.
_REFERENCE_RE = re.compile(r"[A-Za-z_]++(?:\.[A-Za-z_]++)*+")
#: After a ``key: value`` (or a config ``key = value``), the value is one
#: token only when the line, a flow mapping or a comment ends next.
_VALUE_END_RE = re.compile(r"[ \t]*+(?:[,}\]#;\r\n\x85\u2028\u2029]|\Z)")
#: An INI/TOML section header: every line after it is a config line.
_SECTION_RE = re.compile(r"(?m)^[ \t]*+\[\[?[A-Za-z0-9_.\"'][^\]\r\n]{0,127}\]\]?[ \t]*+\r?$")
_CONFIG_SUFFIXES = (".env", ".ini", ".cfg", ".conf", ".toml", ".yaml", ".yml", ".json", ".properties")
_JSON_SUFFIXES = (".json", ".jsonc", ".json5")  # Rule C (a)
_LINE_BREAK_RE = re.compile(r"[\r\n\x85\u2028\u2029]")  # YAML 1.1 reads NEL, LS and PS as breaks too


class _Wrapper(NamedTuple):
    """A wrapper's options, as getopt reads them (rounds 20 to 22)."""

    values: str  # short letters that take a value, glued or the next word
    flags: str  # short letters that take none
    long_values: tuple[str, ...] = ()  # long names that take ``=x`` or the next word
    long_flags: tuple[str, ...] = ()  # long names that take none; ``=x`` stops (round 23)
    long_optional: tuple[str, ...] = ()  # long names that take only ``=x`` (``--preserve-env=PATH``)
    glued: str = ""  # short letters whose optional value is only glued (GNU xargs ``-in``)
    commands: tuple[str, ...] = ()  # options whose value is the command (``env -S``)
    assigns: bool = False  # ``NAME=x`` words before the program; no option after one
    host: str = ""  # sudo's ``-h``: the next word only without a leading ``-`` or ``=``


#: Rounds 20 to 22: the wrappers that run the word after their options, read
#: in argv (round 24: text reads none): sudo 1.9, GNU coreutils 9 and BSD
#: env, GNU findutils 4.10 and BSD xargs,
#: bash's ``exec`` and ``command``, nohup. An option in no list, or a long
#: prefix of none or of several names, reads as no program (round 22), so
#: an unknown option errs toward showing.
_WRAPPERS = {
    "sudo": _Wrapper(
        "ugCDhprtTURac", "ABbEeHiKklNnPSsVv",
        tuple("auth-type chdir chroot close-from command-timeout group host login-class other-user prompt role type "
              "user".split()),
        tuple("askpass background bell edit help list login no-update non-interactive preserve-groups "
              "remove-timestamp reset-timestamp set-home shell stdin validate version".split()),
        ("preserve-env",), assigns=True, host="h",
    ),
    "env": _Wrapper(
        "uCSPaLU", "i0v", ("argv0", "chdir", "split-string", "unset"),
        ("debug", "help", "ignore-environment", "list-signal-handling", "null", "version"),
        ("block-signal", "default-signal", "ignore-signal"), commands=("S", "split-string"), assigns=True,
    ),
    "xargs": _Wrapper(
        "nILPsdEaJRS", "0oprtx", ("arg-file", "delimiter", "max-args", "max-chars", "max-procs", "process-slot-var"),
        tuple("exit help interactive no-run-if-empty null open-tty show-limits verbose version".split()),
        ("eof", "max-lines", "replace"), glued="eil",
    ),
    "exec": _Wrapper("a", "cl"),
    "command": _Wrapper("", "pvV"),
    "nohup": _Wrapper("", ""),
}
_ASSIGN_ARG_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=.*", re.S)  # a ``NAME=x`` that env and sudo read
#: Round 28: words a shell reads as themselves (Rule A's argv note): a
#: program word, wrapper name or ``program`` key (round 26), and the
#: wrapper options, values and ``NAME=x`` after the first word (round 29:
#: with ``,``, ``@``, ``%`` and an empty ``{}``).
_PROGRAM_WORD_RE = re.compile(r"[A-Za-z0-9._+/:-]++")
_LITERAL_ARG_RE = re.compile(r"(?:[A-Za-z0-9._+/:=,@%-]|\{\})++")
_SPAN_PATTERNS = (  # token patterns are run separately: they extend
    # Userinfo up to the LAST @ before the host: a password may hold an @.
    # Round 18: only ``info`` hides; the scheme picks a ``git-remote-*``.
    re.compile(r"(?i)(?<![a-z0-9+.-])[a-z][a-z0-9+.-]*+://(?P<info>[^\s/@:]*+:[^\s/]*)@"),
    # An Authorization header's credential after its scheme, GitHub's
    # ``token`` too (round 18: ``-H "Authorization: token X"`` showed X).
    # Round 19: an RFC 7235 token68 that ends its word, as a b64token does
    # (``token PATH=ab:/abs/bin`` hid ``PATH=...``, and git ran the shim).
    re.compile(
        r"(?i)\bauthorization[ \t]*+:[ \t]*+(?:bearer|basic|token)[ \t]++"
        r"(?P<info>[A-Za-z0-9._~+/-]{1,256}+=*+)(?![A-Za-z0-9._~+/=-])"
    ),
    _ASSIGNMENT_RE,
    # A value named by its sibling (round 9): Kubernetes ``- name: X`` then
    # ``value: y``, and JSON ``{"name": "X", "value": "y"}``.
    re.compile(
        r"(?<![A-Za-z0-9_.-])(?P<q1>[\"']?)(?i:name)(?P=q1)[ \t]*+:[ \t]*+(?P<q2>[\"']?)"
        r"(?P<key>[A-Za-z0-9_.-]{1,256}+)(?P=q2)[ \t]*+"
        r"(?:,[ \t]*+(?:\r?\n[ \t]{0,256}+)?|\r?\n[ \t]{0,256}+)"
        r"(?P<q3>[\"']?)(?i:value)(?P=q3)(?P<pad>[ \t]*+)(?P<op>:)[ \t]*+"
        r"(?:\"(?P<dq>[^\"\r\n\x85\u2028\u2029]{1,256}+)\"|'(?P<sq>[^'\r\n\x85\u2028\u2029]{1,256}+)'"
        r"|(?P<bare>[^\s\"'`;|&<>()\[\],=:][^\s\"'`;|&<>()\[\],=]{0,255}+={0,2})(?=[\s,;)\]}&|<>\"']|\Z))"
    ),
    # The same pair with its value first (round 10). The name is read
    # ahead, so the value is the last group a match closes.
    re.compile(
        r"(?<![A-Za-z0-9_.-])(?P<q3>[\"']?)(?i:value)(?P=q3)(?P<pad>[ \t]*+)(?P<op>:)[ \t]*+"
        r"(?=(?:\"[^\"\r\n\x85\u2028\u2029]{1,256}+\"|'[^'\r\n\x85\u2028\u2029]{1,256}+'|[^\s\"'`;|&<>()\[\],=:][^\s\"'`;|&<>()\[\],=]{0,255}+)"
        r"[ \t]*+(?:,[ \t]*+(?:\r?\n[ \t]{0,256}+)?|\r?\n[ \t]{0,256}+)"
        r"(?P<q1>[\"']?)(?i:name)(?P=q1)[ \t]*+:[ \t]*+(?P<q2>[\"']?)(?P<key>[A-Za-z0-9_.-]{1,256}+)(?P=q2)"
        r"(?![A-Za-z0-9_.-]))"
        r"(?:\"(?P<dq>[^\"\r\n\x85\u2028\u2029]{1,256}+)\"|'(?P<sq>[^'\r\n\x85\u2028\u2029]{1,256}+)'"
        r"|(?P<bare>[^\s\"'`;|&<>()\[\],=:][^\s\"'`;|&<>()\[\],=]{0,255}+={0,2})(?=[\s,;)\]}&|<>\"']|\Z))"
    ),
)
_TOKEN_TAIL_RE = re.compile(r"[A-Za-z0-9_-]*+")
_LINE_START_RE = re.compile(r"\n")
_URL_SPAN_RE = re.compile(r"(?i)(?<![a-z0-9+.-])[a-z][a-z0-9+.-]*+://[^\s\"'<>`]++")
_URL_EDGE = "".join(map(chr, range(0x21)))  # urlsplit strips these at the ends
_INNER_SPACE_RE = re.compile(r"[^\S\t\r\n]")  # what ``str.isspace`` reads, but tabs and line breaks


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


def _token_spans(text: str) -> list[tuple[int, int]]:
    """Each credential token in ``text``, run to its end (span mode, and an
    argv element: round 17b). Rule C: no token crosses a line; Rule B: each
    word is inert (``x=basic ../x``)."""
    tokens = [
        m.span() for pattern in _TOKEN_PATTERNS for m in pattern.finditer(text)
        if not _LINE_BREAK_RE.search(text, *m.span()) and all(map(_INERT_RE.fullmatch, m.group().split()))
    ]
    return _extend_to_token_end(text, _merge(tokens))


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
    before = words[-2] if len(words) > 1 else ""
    pair = "".join(words[-3:-1])  # two words before it: ``one_time_code``
    # A plural names what its singular names (``passwords``, ``apiKeys``,
    # ``recovery_codes``), except ``tokens`` and ``pins`` (round 10).
    forms = (last, last[:-1]) if last.endswith("s") and last not in _NO_SINGULAR else (last,)
    return any(
        before in _QUALIFIED_WORDS[form] or pair in _QUALIFIED_WORDS[form]
        if form in _QUALIFIED_WORDS
        else form in _SECRET_WORDS or form.endswith(_SECRET_WORD_ENDINGS)
        for form in forms
    )


def _key_words(key: object) -> list[str]:
    return [word.lower() for word in _KEY_WORD_RE.findall(str(key))]


def _file_name(path: object) -> str:
    return str(path or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def is_config_path(path: object) -> bool:
    """Whether a written file's name makes every line a config line: one
    ``key = value`` there is a value, not code (single lines only)."""
    name = _file_name(path)
    return name.startswith(".env") or name.endswith(_CONFIG_SUFFIXES)


def _is_json_path(path: object) -> bool:
    """Whether a written file's name says it is JSON (Rule C a)."""
    return _file_name(path).endswith(_JSON_SUFFIXES)


def _literal_span(match: re.Match[str], config: bool, in_json: bool = False) -> tuple[int, int] | None:
    """The span a pattern hides, per Rules A, B and C.

    ``config`` says the line is a config line (a ``[section]`` came before,
    or the file's name says so), where a bare name is a value, not code.
    ``in_json`` says the written file is JSON, the one place a value on the
    line after its key is hidden (Rule C a).
    """
    kind = match.lastgroup
    if kind == "info":  # URL userinfo, a header's credential: Rule B only
        return match.span("info") if _INERT_RE.fullmatch(match.group("info")) else None
    key, at = match.group("key"), match.start("key")
    if not is_secret_name(key) or (
        match.re is _ASSIGNMENT_RE and key.lower() in _COMMAND_SECRETS and not _starts_statement(match.string, at)
    ):
        return None  # Rule A; a command-named key off its statement's start defines a command (round 16)
    value = match.group(kind)
    start, end = match.span(kind)
    op = match.group("op")
    while kind == "bare" and value.endswith("}") and value.count("}") > value.count("{"):
        value, end = value[:-1], end - 1  # the brace closes code around it
    # Rule B (round 15), the one check every value passes, quoted or not.
    if not _INERT_RE.fullmatch(value) or (op == "=" and not match.group("pad") and match.string[match.end("op")] in " \t"):
        return None  # what could run stays visible; a shell runs ``NAME= cmd`` (rounds 12, 14)
    if kind == "ndq":  # Rule C (a): a next-line value in JSON only
        return (start, end) if op == ":" and in_json and _leads_its_line(match) else None
    if kind != "bare":
        return start, end
    if op is None and value.startswith("-"):
        return None  # a flag after a flag
    query = match.string[match.start() - 1 : match.start()] in ("?", "&")  # a URL's value
    if query and "#" in value:  # a fragment ends a URL's value (round 18)
        value, end = value[: value.index("#")], start + value.index("#")
        if not value:
            return None
    if op == ":" or (op == "=" and config and not query):
        return (start, end) if _VALUE_END_RE.match(match.string, end) else None
    following = match.string[end : end + 1]
    if op == "=" and (match.group("pad") or following in (",", ")")):
        if _REFERENCE_RE.fullmatch(value):
            return None  # code reads a variable: ``password = getpass``
    return start, end


def _starts_statement(text: str, at: int) -> bool:
    """Whether the key at ``at`` starts its statement (round 16). Its
    statement lies on its line, so the search starts there, at most 256
    characters back; the line continues the one before only after an odd
    run of ``\\`` (round 17: ``\\\\`` is an escaped backslash), or one of 256,
    which fills the slice read and so may be odd (round 18: 257 was even)."""
    lo = max(0, at - 256)
    line = max(lo, text.rfind("\n", lo, at) + 1)
    lead = _STATEMENT_MID_RE if _continued(text, line) else _STATEMENT_LEAD_RE
    return lead.search(text, line, at) is not None


def _continued(text: str, line: int) -> bool:
    """Whether the line starting at ``line`` continues the one before."""
    if not line or text[line - 1] != "\n":
        return False
    end = line - 1 - text.endswith("\r\n", 0, line)
    run = text[max(0, end - 256):end]
    backslashes = len(run) - len(run.rstrip("\\"))
    return backslashes % 2 == 1 or backslashes == 256


def _leads_its_line(match: re.Match[str]) -> bool:
    """Whether only whitespace, ``export``, ``-``, ``{`` or ``,`` comes
    before the key on its line (round 10); a longer line never does."""
    text, at = match.string, match.start("key")
    lo = max(0, at - 256)
    line = max(text.rfind("\n", lo, at), text.rfind("\r", lo, at)) + 1
    return (line > 0 or lo == 0) and _LINE_LEAD_RE.fullmatch(text, line, at) is not None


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
    # ponytail: Rule C (b) trusts a body that decodes to exactly a key, so a
    # crafted key whose base64 line is a 64-character path to an executable
    # already in place hides that line; reading the key's fields would close it.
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


def _key_block_spans(text: str, verified_only: bool = False) -> list[tuple[int, int]]:
    """Hidden spans for each private key block, verified or not
    (``verified_only``, an argv element: only one that decodes, round 17b).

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
        elif not verified_only:  # markers and base64 runs only; the rest stays readable
            spans.append(begin.span())
            region_end = end if end >= 0 else limit
            # Rule B: a run or last line that starts with "/" is a path that
            # may run, so it shows (round 15); the markers are a fixed shape.
            # The short last line is only a guess, so one holding "/" (a
            # relative ``pipe/marker`` ran) shows too (round 16).
            for run in _KEY_RUN_RE.finditer(text, begin.end(), region_end):
                if not _INERT_RE.fullmatch(run.group()):
                    continue
                spans.append(run.span())
                tail = _KEY_TAIL_RE.match(text, run.end(), region_end)
                if tail and "/" not in tail.group(1) and _INERT_RE.fullmatch(tail.group(1)):
                    spans.append(tail.span(1))
            if end >= 0:
                spans.append((end, block_end))
        pos = block_end
    return spans


def redact_text_spans(text: str, *, limit: int | None = None, path: object = None, argv: bool = False) -> SpanRedaction:
    """Hide each credential-shaped span of free text, and count them.

    For file content shown before a write: one key in a comment hides that
    key, not the file, so the rest stays reviewable (TASK-47887 review).
    Every pattern is linear. With ``limit``, only output that comes from the
    first ``limit`` characters is returned, cut on original offsets, and
    only ``_SPAN_MARGIN`` more is read so a secret across the cut is found
    whole (security re-review: hidden spans shrink the text, so a cut on the
    output could show part of a secret). ``path`` names the file the text
    is written to: its name says whether every line is a config line
    (``is_config_path``) and whether it is JSON (Rule C a). ``argv`` reads
    an argv element: only a key block that decodes hides there (round 17b).
    """
    config, in_json = is_config_path(path), _is_json_path(path)
    if limit is None and len(text) > _WINDOW_CHARS and not _is_one_url(text):
        parts = []
        for window in _windows(text):
            parts.append(_redact_spans(window, None, config, False, in_json, argv))
            config = config or _SECTION_RE.search(window) is not None  # carries on
        shown, secrets = _url_over_lines("".join(part.text for part in parts), sum(part.secrets for part in parts))
        return SpanRedaction(shown, secrets, sum(part.lines for part in parts))
    return _redact_spans(text, limit, config, True, in_json, argv)


def _windows(text: str) -> Iterator[str]:
    """Consecutive pieces of ``text``, each cut where no hidden span crosses."""
    start = 0
    while (cut := _window_cut(text, start)) is not None:
        yield text[start:cut]
        start = cut
    yield text[start:]


def _window_cut(text: str, start: int) -> int | None:
    """The first line start past ``start + _WINDOW_CHARS`` that no hidden
    span crosses, or None. The line is outside a BEGIN..END block, read as
    ``_key_block_spans`` reads one (an END must match its BEGIN's label, and
    a block without one runs to the next BEGIN), and not inside a span that
    crosses lines (round 14: indented or not; no hidden YAML block needs a
    flush line any more). Every
    search is bounded, so the scan stays linear (round 9: a flood of BEGIN
    lines searched to the end of the text once per line)."""
    pos, crossings = start + _WINDOW_CHARS, 0
    while pos < len(text) and (line := _LINE_START_RE.search(text, pos)):
        cut = line.end()
        begin = text.rfind("-----BEGIN", start, cut)
        if begin >= 0:
            close = text.find("-----", begin + 10, begin + 128)
            marker = f"-----END {text[begin + 11 : close]}-----" if close >= 0 else None
            if not marker or text.find(marker, begin, cut) < 0:
                # An END counts only before the next BEGIN, as in _key_block_spans.
                after = text.find("-----BEGIN", cut)
                end = text.find(marker, cut, after if after >= 0 else len(text)) if marker else -1
                if end < 0 and after < 0:
                    return None
                pos = end if end >= 0 else after
                continue
        if text.endswith(("\\\n", "\\\r\n"), start, cut):
            pos = cut  # a continued line joins the next (round 16)
            continue
        if (end := _crossing_end(text, cut)) is not None:
            crossings += 1
            if crossings > _MAX_CROSSINGS:
                return None
            pos = end
            continue
        return cut
    return None


def _crossing_end(text: str, cut: int) -> int | None:
    """Where a span that may cross ``cut`` ends, or None. Spans that can
    cross a line are short, so a bounded stretch around the cut holds them."""
    lo, hi = max(0, cut - _CUT_MARGIN), min(len(text), cut + _CUT_MARGIN)
    # The assignment and name/value patterns. A cut follows a ``\n``, and the
    # URL userinfo and header patterns match no line break, so no match of
    # theirs can hold the ``\n`` that a crossing needs (round 25).
    for pattern in _SPAN_PATTERNS[2:]:
        for match in pattern.finditer(text, lo, hi):
            # What it read ahead counts (a name after its value: round 10).
            end = max(group_end for _, group_end in match.regs)
            if match.start() < cut <= end:
                return end
    return None


def _redact_spans(
    text: str, limit: int | None, config: bool, entire: bool, in_json: bool = False, argv: bool = False
) -> SpanRedaction:
    """``redact_text_spans`` in one pass; ``entire`` lets a text that is
    one URL be read as one (a window of a longer text never is)."""
    if limit is not None:
        text = text[: limit + _SPAN_MARGIN]
    stop = len(text) if limit is None else limit
    section = None if config else _SECTION_RE.search(text)
    config_from = 0 if config else section.start() if section else len(text) + 1
    found = (
        _literal_span(m, m.start() >= config_from, in_json) for pattern in _SPAN_PATTERNS for m in pattern.finditer(text)
    )
    spans = [
        span
        for span in _merge(
            [*_token_spans(text), *_key_block_spans(text, verified_only=argv), *filter(None, found)]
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
        if entire and _is_one_url(shown)
        else [match.span() for match in _URL_SPAN_RE.finditer(shown)]
    )
    out, pos = [], 0
    for start, end in urls:
        url = shown[start:end]
        if "=" not in url and ("@" not in url or url[url.find("//") + 2 : url.rfind("@")] == REDACTED):
            continue  # no value, and no userinfo or one hidden already (round 19: a URL flood parsed each)
        try:
            urlsplit(url)
        except ValueError:
            continue  # unparseable text is not a URL to hide: keep it readable
        # Rule B per value (round 16): each masked value is inert, and the
        # rest of the URL stays as written, so ``&/abs/marker&`` reads as it runs.
        safe = _mask(url, _url_secret_spans(url, _MAX_URL_NESTING, inert=True))
        if safe == url:
            continue
        before = bisect_left(marks, end) - 1
        holds_hidden = before >= 0 and marks[before] + len(REDACTED) > start
        out += (shown[pos:start], safe)
        pos = end
        secrets += not holds_hidden
    out.append(shown[pos:])
    shown = "".join(out)
    if entire:
        shown, secrets = _url_over_lines(shown, secrets)
    return SpanRedaction(shown, secrets, lines)


def _url_over_lines(shown: str, secrets: int) -> tuple[str, int]:
    """Round 18: a text that is one URL over lines, read as urlsplit reads it
    (``https:\\n//u:p@h`` showed ``p``), windowed or not; no value hides past
    a tab or line break after its ``=`` (``_url_secret_spans``)."""
    if not (_LINE_BREAK_RE.search(shown) and _is_entire_url(shown)):
        return shown, secrets
    spans = [span for span in _url_secret_spans(shown, _MAX_URL_NESTING, inert=True) if shown[slice(*span)] != REDACTED]
    return _mask(shown, spans), secrets + len(spans)


def _is_entire_url(value: str) -> bool:
    """Whether ``urlsplit`` would read the whole value as one URL.

    It drops tabs and line breaks, so ``https://h/?\naccess_token=x`` is one
    URL, but other whitespace inside means text that merely starts like a
    scheme (YAML ``name: x``): urlsplit would join its lines (TASK-47887).
    """
    return bool(_URI_PREFIX_RE.match(value)) and not _INNER_SPACE_RE.search(value.strip(_URL_EDGE))


def _is_one_url(value: str) -> bool:
    """Whether span mode reads ``value`` as one URL: on one line only (Rule
    C: urlsplit drops line breaks, so a URL read over lines hid the lines
    after it, ``reboot`` included)."""
    return not _LINE_BREAK_RE.search(value) and _is_entire_url(value)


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


def redact_for_review(
    value: Any, *, path: object = None, secret: bool = False, limit: int | None = None, ssh: bool = False
) -> Any:
    """A deep copy of tool-call arguments for the approval card, by Rules A
    and B at every level (round 7): a string is hidden whole only under a key
    that names a secret, and never when it runs something; other text hides
    each secret span. A secret-named container passes its secrecy to its
    neutral members (``value``, ``data``), not to one whose key describes it
    or names a command (``url``, ``type``, ``credential_process``). A
    ``value`` whose sibling ``name`` or ``key`` names a secret is one, and so
    is the second item of a ``[secret_name, x]`` pair (round 9). With
    ``limit``, text keeps only what its first ``limit`` characters show, and
    ends with an ellipsis when it was cut. ``path`` names the file a text,
    or a mapping's ``content`` member, is written to; any other member is
    read as text with no file name (round 12). ``ssh`` says the value's key
    names SSH public keys (``_names_ssh``).
    """
    if isinstance(value, Mapping):
        named = any(
            str(key).lower() in ("name", "key") and isinstance(item, str) and is_secret_name(item)
            for key, item in value.items()
        )
        out = {}
        # Round 19 (m1): the program an argv list is for, when it is named.
        # Round 25: only when ``program`` and ``command`` agree, and (below)
        # only for a list that starts with an option, which cannot name its
        # own; ``{"command": "curl", "argv": ["sed", ...]}`` hid sed's script.
        # Round 26: each key given must be one plain word (``"sed -i/curl"``
        # read as curl, and a list-valued ``program`` was skipped).
        programs = [value[name] for name in ("program", "command") if name in value]
        plain = all(isinstance(name, str) and _PROGRAM_WORD_RE.fullmatch(name) for name in programs)
        program = programs[0] if plain and len({_file_name(name).removesuffix(".exe") for name in programs}) == 1 else None
        for key, item in value.items():
            hidden = (
                is_secret_name(key)
                or (named and str(key).lower() == "value")
                or (secret and not set(_key_words(key)) & (_COMMAND_WORDS | _DESCRIPTIVE_WORDS))
            )
            if (
                key in ("argv", "args", "arguments") and not hidden
                and isinstance(item, (list, tuple)) and all(isinstance(a, str) for a in item)
            ):
                # Round 18: as Details and the target read it (``redact_args``);
                # round 19 (m2): ``args`` and ``arguments`` too.
                own = program if item and item[0].startswith("-") else None  # round 25
                out[key] = [
                    shown[:limit] + "\u2026" if limit is not None and len(arg) > limit else shown
                    for arg, shown in zip(item, redact_args(item, secret_name=is_secret_name, limit=limit, program=own))
                ]
                continue
            out[key] = redact_for_review(
                item, path=path if key == "content" else None, ssh=_names_ssh(key), limit=limit, secret=hidden
            )
        return out
    if isinstance(value, (list, tuple)):
        # A [name, value] pair counts only in a list of pairs (round 10), so
        # ``{"argv": ["passwd", "root"]}`` shows.
        pairs = all(isinstance(item, (list, tuple)) and len(item) == 2 for item in value)
        items = [
            redact_for_review(item, path=path, limit=limit, secret=secret, ssh=ssh)
            if not (pairs and isinstance(item[0], str) and is_secret_name(item[0]))
            else type(item)(
                (redact_for_review(item[0], path=path, limit=limit),
                 redact_for_review(item[1], path=path, limit=limit, secret=True, ssh=_names_ssh(item[0])))
            )
            for item in value
        ]
        return tuple(items) if isinstance(value, tuple) else items
    if isinstance(value, str):
        if secret and value and not _RUNS_RE.search(value) and not _is_public_key(value, ssh):
            return REDACTED
        shown = redact_text_spans(value, path=path, limit=limit).text
        return shown + "\u2026" if limit is not None and len(value) > limit else shown
    if secret and value is not None and not isinstance(value, bool):
        return REDACTED  # a number; a typed true, false or null is no secret
    return _redact_value(value)


_MYSQL_PROGRAMS = frozenset({"mysql", "mysqldump", "mariadb", "mysqladmin"})  # where ``-pX`` is a password
#: Round 27: where a list joined for ``sh -c`` can start another command (Rule A's argv note).
_SHELL_STARTS = frozenset(";&|(\n`")
#: A secret flag with one of these words takes no value (round 19:
#: ``--ask-pass /abs/evil.yml`` hid the playbook; ``--password-stdin`` too).
_NO_VALUE_WORDS = frozenset({"no", "skip", "ask", "prompt", "stdin"})


def _option_width(wrapper: _Wrapper, word: str, following: str) -> int | None:
    """How many words a wrapper's option ``word`` takes (1 or 2), or None
    when it is unknown, an ambiguous long prefix, or names the command."""
    if word.startswith("--"):
        name, equals, _ = word[2:].partition("=")
        names = [
            full for full in (*wrapper.long_values, *wrapper.long_optional, *wrapper.long_flags) if full.startswith(name)
        ]
        full = name if name in names else names[0] if len(names) == 1 else None  # getopt takes a unique prefix
        if full is None or full in wrapper.commands or (equals and full in wrapper.long_flags):
            return None  # round 23: ``--login=`` is refused, so nothing runs
        return 1 + (full in wrapper.long_values and not equals)
    for index, letter in enumerate(word[1:], 2):  # a cluster's first value letter takes the rest
        if letter in wrapper.glued:
            return 1
        if letter in wrapper.values:
            if letter in wrapper.commands:
                return None
            last = index == len(word)
            return 1 + (last and not (letter in wrapper.host and (following[:1] == "-" or "=" in following)))
        if letter not in wrapper.flags:
            return None
    return 1 if word != "-" else None


def _program_at(words: list[str]) -> int | None:
    """The index of the program in ``words``, past wrappers (``sudo``,
    ``env``, ``nohup``...), their options, those options' values and, for
    env and sudo, ``NAME=x`` (rounds 20 to 22). After ``--`` the next word
    is the program, ``NAME=x`` too (round 23). None when a wrapper's option
    is unknown or names the command itself (``env -S``), or when a word read
    here is not one a shell reads as itself (round 28, Rule A's argv note):
    no program is known, so none is curl."""
    at = 0
    while at < len(words) and _PROGRAM_WORD_RE.fullmatch(words[at]) and (wrapper := _WRAPPERS.get(_file_name(words[at]))):
        at += 1
        while at < len(words) and words[at].startswith("-"):
            if words[at] == "--":
                at += 1
                break
            width = _option_width(wrapper, words[at], words[at + 1] if at + 1 < len(words) else "")
            if width is None:
                return None
            at += width
        else:  # no ``--``
            while wrapper.assigns and at < len(words) and _ASSIGN_ARG_RE.fullmatch(words[at]):
                at += 1
    named = at == len(words) or _PROGRAM_WORD_RE.fullmatch(words[at])
    return at if named and all(map(_LITERAL_ARG_RE.fullmatch, words[:at])) else None


def _takes_secret(flag: str, secret_name: Callable[[str], bool], mysql: bool) -> bool:
    """Whether ``flag`` takes the next argument as its secret (round 19).

    Not a glued ``-xVALUE``, a single dash whose name starts with a
    one-letter word (``env -uGH_TOKEN``, ``sudo -pToken``: each hid the
    program after it) or is one word that names a secret without its first
    letter (``sshpass -psecret``); not a flag that says it takes none; and
    not mysql's bare ``--password``, which prompts.
    """
    name = flag.lstrip("-")
    if not (flag.startswith("-") and secret_name(name)) or (mysql and flag == "--password"):
        return False
    words = _key_words(name)
    glued = flag[1:2] != "-" and (
        len(words[0].rstrip("0123456789")) == 1
        or (len(words) == 1 and words[0] not in _SECRET_WORDS and secret_name(name[1:]))
    )
    return not glued and not _NO_VALUE_WORDS.intersection(words)


def redact_args(
    args: Sequence[str],
    *,
    secret_name: Callable[[str], bool] = is_secret_key,
    limit: int | None = None,
    program: str | None = None,
) -> list[str]:
    """Redact CLI arg values: `--api-key VALUE` pairs and `key=value` forms.

    A value following a secret flag is redacted even when it starts with "-"
    (`--api-key -9f3a...`): the token is only treated as a new flag when it
    looks like a flag NAME -- short, and not a credential-length token. That
    keeps `--api-key --verbose` from swallowing `--verbose` while closing the
    leak where a secret merely began with a hyphen (TASK-26011 review, I5).

    Residual: a credential shorter than the flag-name bound and shaped exactly
    like a flag name is still read as a flag. Any other element reads as
    text (``redact_text_spans``), masked in place (round 18). Argv runs, so
    a value hides whole only as one inert word (Rule B, round 19).

    Args:
        args: Raw CLI argument tokens, e.g. as launched for a local MCP
            server profile (`command` + `args`).
        limit: As ``redact_text_spans`` reads each element.
        program: The program ``args`` are for, when they do not start with
            it (a tool's ``program`` or ``command`` key, round 19).

    Returns:
        A new list of the same length with secret-looking values replaced
        by `REDACTED`; non-secret tokens are returned unchanged.
    """
    redacted: list[str] = []
    armed = False  # whether this arg may be a secret flag's value
    words = [str(arg) for arg in args] if program is None else [program, *map(str, args)]
    at = _program_at(words)  # rounds 20 to 22: past sudo, env... and their options
    command = _file_name(words[at]).removesuffix(".exe") if at is not None and at < len(words) else ""
    start = (at or 0) + (program is None)  # the first of args after the program
    previous, joined = "", False  # joined: an element so far can start another command (round 27)
    for index, arg in enumerate(args):
        text = str(arg)
        joined = joined or not _SHELL_STARTS.isdisjoint(text)
        mysql = not joined and index >= start and command in _MYSQL_PROGRAMS
        curl = not joined and index >= start and command == "curl"
        user, previous = curl and previous in ("-u", "--user"), text
        if armed:
            armed = False
            # One inert word hides (a path, ``a b`` or a line break shows);
            # a flag-shaped one names another flag and is read as its own.
            if _INERT_RE.fullmatch(text) and not _is_plausible_flag(text):
                redacted.append(REDACTED)
                continue
        inline = _INLINE_ARG_RE.fullmatch(text)
        key, value = inline.group("key", "value") if inline else ("", "")
        password = (value if curl and key in ("-u", "--user") else text if user else "").partition(":")[2]
        if inline and secret_name(key) and _INERT_RE.fullmatch(value):
            redacted.append(f"{key}={REDACTED}")
            continue
        if password and ":" not in password and _INERT_RE.fullmatch(password):  # rounds 18 to 24
            redacted.append(text[: -len(password)] + REDACTED)  # curl's ``-u user:password``: the user shows
        elif mysql and text.startswith("-p") and _INERT_RE.fullmatch(text, 2):
            redacted.append(f"-p{REDACTED}")  # ``-pPASSWORD``: a port elsewhere (``ssh -p2222``)
            continue  # its value is glued on: the next element is not one
        else:
            # Round 18: each element reads as text does (Rules B and C, the
            # position rule), masked in place: ``-H "X-Api-Key: S"`` showed S,
            # and so does a secret-named ``key=value`` that is not one inert
            # word (round 19: ``GH_TOKEN=abc; /abs/x`` hid the command).
            # A public key under a secret name is read without its name.
            public = inline and secret_name(key) and _is_public_key(value.strip("'\""), _names_ssh(key))
            head = f"{key}=" if public else ""
            redacted.append(head + redact_text_spans(text[len(head):], limit=limit, argv=True).text)
        armed = not inline and _takes_secret(text, secret_name, mysql)
    return redacted


def redact_url(url: str) -> str:
    """Redact credentials in a URL: query values, and `user:pass@` userinfo.

    Query values are judged by name AND by shape, so a secret under an
    innocuous parameter name does not survive (TASK-26011 review, I6).
    Each is masked where it stands and the rest is kept as written (round
    16); a nested URL that hides anything, or one past the inspection
    limit, is masked as a whole.
    """
    return _redact_url(url, _MAX_URL_NESTING)


def _redact_url(url: str, remaining_depth: int) -> str:
    if remaining_depth == 0:
        return REDACTED
    try:
        urlsplit(str(url))
    except ValueError:
        return REDACTED
    return _mask(str(url), _url_secret_spans(str(url), remaining_depth))


#: RFC 3986 appendix B: the authority, query and fragment, where written.
_URL_PARTS_RE = re.compile(r"(?s)[^:/?#]*+:?(?://(?P<netloc>[^/?#]*+))?[^?#]*+(?:\?(?P<query>[^#]*+))?(?:#(?P<fragment>.*+))?")
_URL_DROPPED = str.maketrans("", "", "\t\r\n")  # urlsplit removes these before it reads


def _url_secret_spans(url: str, remaining_depth: int, inert: bool = False) -> list[tuple[int, int]]:
    """Where ``url`` holds userinfo, and query or fragment values that name
    or look like a secret, as written (round 16: ``urlencode`` re-serialized
    the rest, so ``&/abs/marker&`` showed as ``&%2Fabs%2Fmarker=&``). A value
    is judged as ``parse_qsl`` reads it; a nested URL that hides anything is
    masked whole. ``inert`` keeps only Rule B values (span mode, argv). The
    URL is read with tabs and line breaks dropped, as urlsplit reads it, and
    the spans point into it as written (round 17: ``https:\\t//u:p@h`` hid
    nothing)."""
    raw, url = url, url.translate(_URL_DROPPED)  # read as urlsplit reads it (round 17)
    parts = _URL_PARTS_RE.match(url)
    spans = []
    if (netloc := parts.group("netloc")) and "@" in netloc:
        spans.append((parts.start("netloc"), parts.start("netloc") + netloc.rindex("@"), parts.start("netloc")))
    for name in ("query", "fragment"):
        text, pos = parts.group(name), parts.start(name)
        if text is None or (name == "fragment" and "=" not in text):
            continue
        for piece in text.split("&"):
            key, eq, value = piece.partition("=")
            start = pos + len(key) + len(eq)
            pos += len(piece) + 1
            value = value.rstrip(_URL_EDGE)
            if not value or value == REDACTED:
                continue  # nothing, or a value span mode hid already
            plain = unquote_plus(value)
            if is_secret_key(unquote_plus(key)) or _redact_value(plain, remaining_url_depth=remaining_depth - 1) != plain:
                spans.append((start, start + len(value), start - 1))
    if url != raw:  # map back past the tabs and line breaks urlsplit drops
        kept = [i for i, char in enumerate(raw) if char not in "\t\r\n"]
        # Round 18, Rule B: a dropped character after a value's ``=`` (or in
        # userinfo) splits shell words, and ``&token=\treboot`` hid reboot.
        spans = [(kept[a], kept[b - 1] + 1, kept[b - 1] - kept[at] == b - 1 - at) for a, b, at in spans if a < b]
    else:
        spans = [(a, b, True) for a, b, _ in spans]
    return [(a, b) for a, b, whole in spans if a < b and (not inert or (whole and _INERT_RE.fullmatch(raw, a, b)))]


def _mask(text: str, spans: list[tuple[int, int]]) -> str:
    """``text`` with each of the ordered ``spans`` replaced by ``REDACTED``."""
    out, pos = [], 0
    for start, end in spans:
        out += (text[pos:start], REDACTED)
        pos = end
    return "".join([*out, text[pos:]])
