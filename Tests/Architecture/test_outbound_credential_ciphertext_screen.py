"""A config secret that can reach a request is screened for `enc:` ciphertext.

TASK-34100.4.1 AC#3. Turning config encryption on encrypts every value whose
key passes `Utils/sensitive_config_keys.is_sensitive_config_key`. A session
that never unlocked, or a copied config with encryption off, keeps the
`enc:` form, and a service that reads such a key straight from config sends
the ciphertext as its key, token or HMAC secret. TASK-34100.4 and this task
screened the known paths; this check stops a new one.

What it flags: a string-literal subscript (``cfg["api_key"]``) or ``.get()``
call (``cfg.get("api_key")``) whose key is sensitive, in a module that
imports an HTTP client (requests, httpx, aiohttp, openai, gradio_client,
urllib.request, http.client, websockets) or ``hmac``, inside a function that
does not route anything through one of the screens (``without_ciphertext``,
``is_encrypted_config_value``, ``resolve_provider_api_key``,
``resolve_provider_credential``). Environment reads (``os.environ``,
``environ.get``) are not config reads and are skipped.

Every flagged read needs a reviewed row in ``outbound_credential_reads.tsv``
(path, function, key, count, classification, note), keyed by module and
function, never by line (lessons-testing-evidence: a census pinned by line
number was red the day it landed). The census is exact: a new read fails,
and so does a row whose read is gone or now screened.

Known limits, so nobody reads more into green than it says:

* The screen is per function, not per value: a function that screens one key
  and sends another unscreened one passes.
* Only literal keys are seen. ``search_settings.get(key_name)`` (Brave's
  web/AI key switch) and attribute reads on typed config objects
  (``OpenAICfg.api_key``) are not; those are guarded where the value is
  produced (`WebSearch_APIs.initialize_config`, `OpenAICfg._default_api_key`).
* The HTTP-client filter is per module: a read in one module whose value is
  sent by another (config.py's projections, for example) is out of scope.
  Those paths are pinned by the request-recorder tests in
  Tests/test_ciphertext_never_sent_outside_chat.py.

The scan is stdlib AST over the package's source; it imports no app module
beyond the sensitive-key predicate.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from pathlib import Path

from tldw_chatbook.Utils.sensitive_config_keys import is_sensitive_config_key

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = REPO_ROOT / "tldw_chatbook"
CENSUS_NAME = "Tests/Architecture/outbound_credential_reads.tsv"
CENSUS = REPO_ROOT / CENSUS_NAME

#: Importing one of these (or a submodule) marks a module as able to send.
HTTP_CLIENT_MODULES = frozenset(
    {
        "requests",
        "httpx",
        "aiohttp",
        "openai",
        "gradio_client",
        "urllib.request",
        "http.client",
        "websockets",
        "hmac",
    }
)

#: A cheap superset of the import lines `_imports_http_client` accepts, so only
#: about 200 of the package's ~3,000 modules are parsed. Over-matching is
#: harmless (the AST decides); it must never miss an import the AST would see.
_CLIENT_IMPORT_LINE = re.compile(
    r"^[ \t]*(?:from[ \t]+(?:requests|httpx|aiohttp|openai|gradio_client|urllib|http"
    r"|websockets|hmac)\b|import[ \t][^\n#]*\b(?:requests|httpx|aiohttp|openai"
    r"|gradio_client|urllib|http|websockets|hmac)\b)",
    re.MULTILINE,
)

#: A function that references any of these screens its own reads.
SCREENS = frozenset(
    {
        "without_ciphertext",
        "is_encrypted_config_value",
        "resolve_provider_api_key",
        "resolve_provider_credential",
    }
)

#: Reviewed reasons a flagged read may stay unscreened.
CLASSIFICATIONS = {
    "screened-upstream": "the mapping was screened before this function read it",
    "screened-downstream": "the value passes a screen before anything is sent",
    "screened-inline": "the function screens ciphertext itself, without a named helper",
    "not-config-sourced": "the value never comes from config.toml",
    "inbound": "a credential someone else supplied, compared rather than sent",
    "not-sent": "read for comparison or display only; never reaches a request",
    "not-a-credential": "the key name matches, but the value is not a secret",
}

Read = tuple[str, str, str]


def _module_name_sends(name: str) -> bool:
    return any(
        name == module or name.startswith(module + ".")
        for module in HTTP_CLIENT_MODULES
    )


def _imports_http_client(tree: ast.AST) -> bool:
    """Whether the module imports an HTTP client or hmac anywhere, lazily included."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(_module_name_sends(alias.name) for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if _module_name_sends(node.module) or any(
                _module_name_sends(f"{node.module}.{alias.name}")
                for alias in node.names
            ):
                return True
    return False


def _is_environment(node: ast.AST) -> bool:
    """``os.environ`` / ``environ`` receivers are environment, not config."""
    return (isinstance(node, ast.Attribute) and node.attr == "environ") or (
        isinstance(node, ast.Name) and node.id == "environ"
    )


def _literal_sensitive_key(node: ast.AST) -> str | None:
    """The sensitive literal key this node reads, if it is such a read."""
    key: object = None
    if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
        if not _is_environment(node.value) and isinstance(node.slice, ast.Constant):
            key = node.slice.value
    elif (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and not _is_environment(node.func.value)
    ):
        key = node.args[0].value
    if isinstance(key, str) and is_sensitive_config_key(key):
        return key
    return None


def _references_screen(function: ast.AST) -> bool:
    return any(
        (isinstance(node, ast.Name) and node.id in SCREENS)
        or (isinstance(node, ast.Attribute) and node.attr in SCREENS)
        for node in ast.walk(function)
    )


def unscreened_reads(source: str, path: str) -> Counter[Read]:
    """Count the flagged reads in one module's source.

    Args:
        source: Python source text.
        path: Repo-relative posix path recorded in each read.

    Returns:
        ``(path, function qualname, key) -> count``; ``<module>`` for a read
        outside any function.
    """
    reads: Counter[Read] = Counter()
    if not _CLIENT_IMPORT_LINE.search(source):
        return reads
    tree = ast.parse(source)
    if not _imports_http_client(tree):
        return reads

    def visit(node: ast.AST, names: tuple[str, ...], screened: bool) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names = (*names, node.name)
            screened = _references_screen(node)
        elif isinstance(node, ast.ClassDef):
            names = (*names, node.name)
        key = _literal_sensitive_key(node)
        if key is not None and not screened:
            reads[(path, ".".join(names) or "<module>", key)] += 1
        for child in ast.iter_child_nodes(node):
            visit(child, names, screened)

    visit(tree, (), False)
    return reads


def production_reads() -> Counter[Read]:
    reads: Counter[Read] = Counter()
    for module in sorted(PACKAGE_ROOT.rglob("*.py")):
        path = module.relative_to(REPO_ROOT).as_posix()
        reads.update(unscreened_reads(module.read_text(encoding="utf-8"), path))
    return reads


def _census_rows() -> list[tuple[str, ...]]:
    rows = []
    for line in CENSUS.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        rows.append(tuple(line.split("\t")))
    return rows


def _census() -> Counter[Read]:
    return Counter(
        {
            (path, function, key): int(count)
            for path, function, key, count, *_ in _census_rows()
        }
    )


# --- negative and positive controls ------------------------------------------

_UNSCREENED_SOURCE = """
import requests


class Client:
    def send(self, settings):
        key = settings["serper_search_api_key"]
        token = settings.get("auth_token")
        again = settings.get("auth_token", "")
        return requests.post("https://x.invalid", headers={"K": key, "T": token + again})
"""


def test_the_checker_flags_an_unscreened_secret_read_in_a_sending_module():
    assert unscreened_reads(_UNSCREENED_SOURCE, "pkg/mod.py") == Counter(
        {
            ("pkg/mod.py", "Client.send", "serper_search_api_key"): 1,
            ("pkg/mod.py", "Client.send", "auth_token"): 2,
        }
    )


def test_the_checker_flags_a_lazily_imported_client_and_an_hmac_signer():
    lazy = (
        "def send(cfg):\n"
        "    import httpx\n"
        "    return httpx.post('https://x.invalid', headers={'A': cfg['api_key']})\n"
    )
    signer = (
        "import hmac\n"
        "def sign(section, body):\n"
        "    return hmac.new(section.get('secret').encode(), body, 'sha256')\n"
    )
    listed = "import json, requests\ndef f(cfg):\n    return cfg['api_key']\n"
    from_urllib = "from urllib import request\ndef f(cfg):\n    return cfg['api_key']\n"
    assert unscreened_reads(lazy, "a.py") == Counter({("a.py", "send", "api_key"): 1})
    assert unscreened_reads(signer, "b.py") == Counter({("b.py", "sign", "secret"): 1})
    assert unscreened_reads(listed, "c.py") == Counter({("c.py", "f", "api_key"): 1})
    assert unscreened_reads(from_urllib, "d.py") == Counter(
        {("d.py", "f", "api_key"): 1}
    )


#: Any line that names both `import` and a client: everything the prefilter
#: could plausibly be wrong about. Only a handful of skipped modules match, so
#: re-checking them with the AST stays cheap.
_IMPORT_AND_CLIENT_ON_ONE_LINE = re.compile(
    r"\bimport\b[^\n]*\b(?:requests|httpx|aiohttp|openai|gradio_client|urllib"
    r"|websockets|hmac|http)\b|\b(?:requests|httpx|aiohttp|openai|gradio_client"
    r"|urllib|websockets|hmac|http)\b[^\n]*\bimport\b"
)


def test_the_prefilter_never_skips_a_module_the_ast_would_flag():
    skipped = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if _CLIENT_IMPORT_LINE.search(
            text
        ) or not _IMPORT_AND_CLIENT_ON_ONE_LINE.search(text):
            continue
        if _imports_http_client(ast.parse(text)):
            skipped.append(path.relative_to(REPO_ROOT).as_posix())
    assert skipped == []


def test_a_screened_function_passes():
    screened = _UNSCREENED_SOURCE.replace(
        'key = settings["serper_search_api_key"]',
        'key = without_ciphertext(settings["serper_search_api_key"])',
    )
    assert unscreened_reads(screened, "pkg/mod.py") == Counter()


def test_reads_the_checker_must_not_flag():
    no_client = "def f(cfg):\n    return cfg['api_key']\n"
    environment = (
        "import os, requests\n"
        "def f():\n"
        "    return os.environ.get('OPENAI_API_KEY'), os.environ['EXA_API_KEY']\n"
    )
    not_sensitive = "import requests\ndef f(cfg):\n    return cfg['api_key_env_var'], cfg.get('max_tokens')\n"
    writes = "import requests\ndef f(cfg):\n    cfg['api_key'] = 'x'\n"
    for source in (no_client, environment, not_sensitive, writes):
        assert unscreened_reads(source, "m.py") == Counter()


# --- the production census ------------------------------------------------------


def test_every_unscreened_secret_read_in_a_sending_module_is_reviewed():
    actual = production_reads()
    expected = _census()
    new = sorted(
        f"{path}\t{function}\t{key}\t{count}"
        for (path, function, key), count in actual.items()
        if expected.get((path, function, key)) != count
    )
    stale = sorted(
        f"{path}\t{function}\t{key}\t{count}"
        for (path, function, key), count in expected.items()
        if actual.get((path, function, key)) != count
    )
    assert not new, (
        "A config read of a secret in a module that sends requests has no `enc:` "
        "ciphertext screen in its function (TASK-34100.4.1). Route the value through "
        "config.without_ciphertext / is_encrypted_config_value / "
        "resolve_provider_api_key, or, if it is not an outbound config credential, "
        f"add a reviewed row (with a classification and note) to {CENSUS_NAME}:\n"
        + "\n".join(new)
    )
    assert not stale, (
        f"These {CENSUS_NAME} rows no longer match a flagged read (gone, moved or "
        "now screened); update or delete them:\n" + "\n".join(stale)
    )


def test_census_rows_are_classified_sorted_and_unique():
    rows = _census_rows()
    assert rows, "the census is empty"
    for row in rows:
        assert len(row) == 6, row
        path, function, key, count, classification, note = row
        assert (REPO_ROOT / path).is_file(), row
        assert is_sensitive_config_key(key), row
        assert count.isdigit() and int(count) > 0, row
        assert classification in CLASSIFICATIONS, row
        assert note.strip(), row
    keys = [row[:3] for row in rows]
    assert keys == sorted(keys)
    assert len(keys) == len(set(keys))
