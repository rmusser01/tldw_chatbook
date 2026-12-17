"""A config secret that can reach a request is screened for `enc:` ciphertext.

TASK-34100.4.1 AC#3. Turning config encryption on encrypts every value whose
key passes `Utils/sensitive_config_keys.is_sensitive_config_key`. A session
that never unlocked, or a copied config with encryption off, keeps the
`enc:` form, and a service that reads such a key straight from config sends
the ciphertext as its key, token or HMAC secret. TASK-34100.4 and this task
screened the known paths; this check stops a new one.

What it flags: a read whose literal key is sensitive -- a subscript
(``cfg["api_key"]``), a ``.get()`` call (``cfg.get("api_key")``) or the house
config accessors (``get_cli_setting("github", "api_token")``, its dotted
``get_cli_setting("API.x_api_key")`` and ``key=`` forms, and
``_get_typed_value(section, "x_api_key")``) -- in a module that imports an
HTTP client (requests, httpx, aiohttp, openai, gradio_client,
urllib.request, http.client, websockets), ``hmac``, or one of the in-repo
modules that send requests themselves (``Utils.tls_trust``, ``Utils.egress``,
``Image_Generation.http_client``; relative imports are resolved), inside a
function that does not route anything through one of the screens
(``without_ciphertext``, ``is_encrypted_config_value``,
``resolve_provider_api_key``, ``is_valid_provider_api_key``,
``resolve_tldw_api_auth_token``, ``resolve_provider_credential``). Environment
reads (``os.environ``, ``environ.get``) are not config reads and are skipped.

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
* The sending-module filter is per module: a read in one module whose value
  is sent by another (config.py's projections, for example) is out of scope.
  Those paths are pinned by the request-recorder tests in
  Tests/test_ciphertext_never_sent_outside_chat.py.
* In-repo senders are the three listed above. A module that sends only
  through some other in-repo helper (``chat_api_call``, an MCP transport, a
  provider client class) is not a sending module here; ``chat_api_call``
  screens its own keys (TASK-34100.4). Add a helper to ``IN_REPO_SENDERS``
  when it starts sending requests for its callers.
* A ``screened-upstream`` row is a reviewer's claim that another function
  screened the mapping first. ``SCREENED_UPSTREAM_AT`` names that function
  per module, and a test fails if it stops referencing a screen; it does not
  prove every value on that path passes through it.

The scan is stdlib AST over the package's source; it imports no app module
beyond the sensitive-key predicate.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from pathlib import Path, PurePosixPath

import pytest

from tldw_chatbook.Utils.sensitive_config_keys import is_sensitive_config_key

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = REPO_ROOT / "tldw_chatbook"
CENSUS_NAME = "Tests/Architecture/outbound_credential_reads.tsv"
CENSUS = REPO_ROOT / CENSUS_NAME

#: Third-party clients (and ``hmac``): importing one, or a submodule, marks a
#: module as able to send.
THIRD_PARTY_SENDERS = frozenset(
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

#: In-repo modules that send requests for their callers (review r1, F3):
#: ``build_httpx_client``/``build_requests_session``, the ``guarded_fetch_*``
#: helpers, and the image adapters' HTTP shim.
IN_REPO_SENDERS = frozenset(
    {
        "tldw_chatbook.Utils.tls_trust",
        "tldw_chatbook.Utils.egress",
        "tldw_chatbook.Image_Generation.http_client",
    }
)

HTTP_CLIENT_MODULES = THIRD_PARTY_SENDERS | IN_REPO_SENDERS

#: The config accessors whose second argument (or ``key=``) is the key read.
CONFIG_ACCESSORS = frozenset({"get_cli_setting", "_get_typed_value"})

#: Prefilter: a module that imports a sender must spell the sender's top-level
#: name (a third-party package cannot be imported relatively) or the in-repo
#: module's own name (``from . import egress``, ``from ..Utils.egress import
#: x``, ``import tldw_chatbook.Utils.egress``) as a word somewhere in its text,
#: so skipping modules with none of these words can never skip one the AST
#: would flag. About 530 of the package's ~3,100 modules are parsed.
_SENDER_TOKENS = sorted(
    {name.split(".")[0] for name in THIRD_PARTY_SENDERS}
    | {name.rsplit(".", 1)[-1] for name in IN_REPO_SENDERS}
)
_SENDER_WORD = re.compile(r"\b(?:" + "|".join(_SENDER_TOKENS) + r")\b")

#: A function that references any of these screens its own reads.
SCREENS = frozenset(
    {
        "without_ciphertext",
        "is_encrypted_config_value",
        "resolve_provider_api_key",
        "is_valid_provider_api_key",
        "resolve_tldw_api_auth_token",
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


def _absolute_module(node: ast.ImportFrom, path: str) -> str | None:
    """The module an ``ImportFrom`` names, resolving a relative import.

    ``path`` is the importing module's repo-relative path; its package is the
    directory (for ``__init__.py`` too), and each extra leading dot climbs one
    package. ``None`` when the import climbs above the top package.
    """
    if node.level == 0:
        return node.module
    package = PurePosixPath(path).with_suffix("").parts[:-1]
    climb = node.level - 1
    if climb > len(package):
        return None
    base = package[: len(package) - climb]
    return ".".join((*base, node.module) if node.module else base) or None


def _imports_http_client(tree: ast.AST, path: str) -> bool:
    """Whether the module imports a sender anywhere, lazily included."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(_module_name_sends(alias.name) for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            module = _absolute_module(node, path)
            if module and (
                _module_name_sends(module)
                or any(
                    _module_name_sends(f"{module}.{alias.name}") for alias in node.names
                )
            ):
                return True
    return False


def _is_environment(node: ast.AST) -> bool:
    """``os.environ`` / ``environ`` receivers are environment, not config."""
    return (isinstance(node, ast.Attribute) and node.attr == "environ") or (
        isinstance(node, ast.Name) and node.id == "environ"
    )


def _call_name(call: ast.Call) -> str:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _accessor_keys(call: ast.Call) -> list[object]:
    """Candidate keys of a config-accessor call: the second argument, a
    ``key=`` keyword, and the last segment of a dotted first argument."""
    keys: list[object] = []
    if len(call.args) > 1 and isinstance(call.args[1], ast.Constant):
        keys.append(call.args[1].value)
    keys.extend(
        keyword.value.value
        for keyword in call.keywords
        if keyword.arg == "key" and isinstance(keyword.value, ast.Constant)
    )
    if (
        _call_name(call) == "get_cli_setting"
        and call.args
        and isinstance(call.args[0], ast.Constant)
        and isinstance(call.args[0].value, str)
        and "." in call.args[0].value
    ):
        keys.append(call.args[0].value.rsplit(".", 1)[-1])
    return keys


def _literal_sensitive_key(node: ast.AST) -> str | None:
    """The sensitive literal key this node reads, if it is such a read."""
    keys: list[object] = []
    if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
        if not _is_environment(node.value) and isinstance(node.slice, ast.Constant):
            keys.append(node.slice.value)
    elif isinstance(node, ast.Call) and _call_name(node) in CONFIG_ACCESSORS:
        keys.extend(_accessor_keys(node))
    elif (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and not _is_environment(node.func.value)
    ):
        keys.append(node.args[0].value)
    for key in keys:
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
    if not _SENDER_WORD.search(source):
        return reads
    tree = ast.parse(source)
    if not _imports_http_client(tree, path):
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


def test_the_checker_flags_a_house_config_accessor_read():
    # Review r1 (F2): `get_cli_setting(section, key)` is the house accessor.
    # Seeing only subscripts and `.get()` missed three outbound credentials
    # (GitHub API token, Semantic Scholar, HuggingFace).
    source = (
        "import httpx\n"
        "from tldw_chatbook.config import get_cli_setting, _get_typed_value\n"
        "def token():\n"
        "    return get_cli_setting('github', 'api_token', '')\n"
        "def dotted():\n"
        "    return config.get_cli_setting('API.semantic_scholar_api_key', None)\n"
        "def keyword():\n"
        "    return get_cli_setting('API', key='huggingface_api_key')\n"
        "def typed(section):\n"
        "    return _get_typed_value(section, 'bing_search_api_key', None)\n"
        "def not_secret():\n"
        "    return get_cli_setting('github', 'api_token_env_var', 'GITHUB_TOKEN')\n"
    )
    assert unscreened_reads(source, "e.py") == Counter(
        {
            ("e.py", "token", "api_token"): 1,
            ("e.py", "dotted", "semantic_scholar_api_key"): 1,
            ("e.py", "keyword", "huggingface_api_key"): 1,
            ("e.py", "typed", "bing_search_api_key"): 1,
        }
    )


def test_the_checker_sees_modules_that_send_through_an_in_repo_wrapper():
    # Review r1 (F3): a module that sends through `build_httpx_client`,
    # `Utils.egress` or the image `http_client`, imported relatively or not,
    # is a sending module too. Relative imports are resolved against the
    # module's own package, not matched by suffix.
    read = "def f(cfg):\n    return cfg['api_key']\n"
    flagged = {
        "tldw_chatbook/Image_Generation/adapters/a.py": (
            "from ...Utils.tls_trust import build_httpx_client\n" + read
        ),
        "tldw_chatbook/Utils/b.py": "from . import egress\n" + read,
        "tldw_chatbook/Image_Generation/adapters/c.py": (
            "from ..http_client import post\n" + read
        ),
        "tldw_chatbook/X/d.py": (
            "from tldw_chatbook.Utils.egress import guarded_fetch_requests\n" + read
        ),
    }
    for path, source in flagged.items():
        assert unscreened_reads(source, path) == Counter({(path, "f", "api_key"): 1})
    # `..tls_trust` from tldw_chatbook/X/ is tldw_chatbook.tls_trust: not a sender.
    assert (
        unscreened_reads(
            "from ..tls_trust import build_httpx_client\n" + read,
            "tldw_chatbook/X/e.py",
        )
        == Counter()
    )


def test_the_prefilter_sees_every_spelling_of_a_sender_import():
    # The prefilter's soundness argument, checked per sender: every import
    # spelling the AST accepts also contains a prefilter word, so a module the
    # prefilter skips can never be one the AST would flag. Adding a sender
    # whose name the tokens miss fails here.
    for name in sorted(HTTP_CLIENT_MODULES):
        package, _, leaf = name.rpartition(".")
        spellings = {"pkg/m.py": [f"import {name}\n", f"import {name} as alias\n"]}
        if package:
            spellings["pkg/m.py"] += [
                f"from {package} import {leaf}\n",
                f"from {package} import (\n    other,\n    {leaf} as alias,\n)\n",
            ]
        if name in IN_REPO_SENDERS:
            sibling = package.replace(".", "/") + "/sibling.py"
            spellings[sibling] = [
                f"from . import {leaf}\n",
                f"from .{leaf} import thing\n",
                f"from . import (\n    other,\n    {leaf},\n)\n",
            ]
        for path, sources in spellings.items():
            for source in sources:
                assert _imports_http_client(ast.parse(source), path), (name, source)
                assert _SENDER_WORD.search(source), (name, source)


@pytest.mark.parametrize(
    "screen",
    [
        "without_ciphertext",
        "is_encrypted_config_value",
        "resolve_provider_api_key",
        # Both reject `enc:` through resolve_provider_api_key (config.py).
        "is_valid_provider_api_key",
        "resolve_tldw_api_auth_token",
        "resolve_provider_credential",
    ],
)
def test_a_screened_function_passes(screen):
    screened = _UNSCREENED_SOURCE.replace(
        'key = settings["serper_search_api_key"]',
        f'key = {screen}(settings["serper_search_api_key"])',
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


#: Where each "screened-upstream" module's values are screened before its
#: flagged functions read them: path -> the function that holds the screen.
#: A reviewer's claim the census cannot check by itself (review r1, F6).
SCREENED_UPSTREAM_AT = {
    "tldw_chatbook/Web_Scraping/WebSearch_APIs.py": "initialize_config",
}


def _function_named(tree: ast.AST, name: str) -> ast.AST | None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            node.name == name
        ):
            return node
    return None


def test_every_screened_upstream_row_names_a_screen_that_still_exists():
    for path, _function, _key, _count, classification, _note in _census_rows():
        if classification != "screened-upstream":
            continue
        assert path in SCREENED_UPSTREAM_AT, (
            f"{path}: a screened-upstream row needs its screening function in "
            "SCREENED_UPSTREAM_AT"
        )
        tree = ast.parse((REPO_ROOT / path).read_text(encoding="utf-8"))
        screen = _function_named(tree, SCREENED_UPSTREAM_AT[path])
        assert screen is not None and _references_screen(screen), (
            f"{path}: {SCREENED_UPSTREAM_AT[path]} no longer screens ciphertext, "
            "so its screened-upstream rows are unproven"
        )


def test_the_upstream_anchor_check_fails_when_the_screen_is_removed():
    source = (REPO_ROOT / "tldw_chatbook/Web_Scraping/WebSearch_APIs.py").read_text(
        encoding="utf-8"
    )
    screen = _function_named(ast.parse(source), "initialize_config")
    assert screen is not None and _references_screen(screen)
    unscreened = source.replace(
        "if is_encrypted_config_value(value):", "if value is None:"
    )
    screen = _function_named(ast.parse(unscreened), "initialize_config")
    assert screen is not None and not _references_screen(screen)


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
