#!/usr/bin/env python3
"""Live smoke: does every shipped model id still answer, or still get listed?

TASK-34100.2 AC#6 (gap-03). The 2026-10-02 first-run review found all eight
shipped Google ids retired upstream: each was still *listed* by Google's
models.list, so a model list could not catch it -- only a generate call
returned the 404 ("no longer available to new users"). This script makes one
1-output-token call per shipped default model and per curated catalog id and
reports any id the provider says is gone.

It reads the shipped template straight from
``tldw_chatbook/Config_Files/default_config.toml`` (nothing from the app is
imported, so no profile, config file or keychain is touched). The generate
call needs an API key from the environment:

* Google: ``GEMINI_API_KEY`` or ``GOOGLE_API_KEY``
* OpenAI: ``OPENAI_API_KEY``
* Anthropic: ``ANTHROPIC_API_KEY``

A provider without a key is skipped and says so. Keys are never printed.

* OpenRouter: no key. TASK-34100.2.2 AC#2: OpenRouter's public model list
  (``GET https://openrouter.ai/api/v1/models``) needs none, so this script
  makes one keyless GET of it and checks ``[api_settings.openrouter] model``
  and every ``[providers] OpenRouter`` id against it by exact match,
  including case. The plain list leaves out image-only models, so the
  image-generation default ``[image_generation.openrouter] default_model``
  is checked the same way against a second keyless GET,
  ``?output_modalities=all``. It never sends a key or an ``Authorization``
  header, even when ``OPENROUTER_API_KEY`` is set. An id the list lacks is
  ``missing`` and fails the run; one listed only in other casing is
  ``missing`` too, and the listed form is named. On 2026-12-03, 9 of the 14
  shipped ids and the shipped default's casing were missing.

Outcomes per id: ``ok`` (answered), ``retired`` (404: the provider no longer
serves it -- this fails the run), ``quota`` (429: the id exists, this key may
not use it now), ``unavailable`` (5xx: a transient provider outage such as
Google's 503 "high demand" -- retry later), ``rejected`` (another 4xx, with the
provider's message), ``key`` (401/403: the key, not the id -- the
provider's remaining ids are skipped) and ``unreachable`` (no HTTP answer at
all: a network error or a timeout, with the error type -- never counted as
retired; retry later).

A provider's shipped default is held to more: it is what a first chat sends
to, so a default that is ``unavailable`` or ``unreachable`` is tried
``DEFAULT_ATTEMPTS`` times and, if every try is, fails the run.
TASK-34100.2 review v5r2 (G2C-R3-1): every run from 2026-10-29 to 2026-11-05
recorded a 503 "high demand" or a timeout for Google's then default
``gemini-flash-latest`` while this script exited 0. A catalog id that is
unavailable or unreachable is named in the summary, with its verdict, and
does not fail the run. A public model list that gives no usable answer (no
HTTP answer, an error status, a cut-off body, or a body with no model ids) is
held to the same rule: it is tried ``DEFAULT_ATTEMPTS`` times, with a short
pause before each retry that grows each time (``_LIST_RETRY_DELAYS_SECONDS``),
and if no try returns a usable list, the run fails and names it, because the
default went unchecked, and the all-clear line is not printed. None of these
is ever reported as a missing id.

Usage::

    python Helper_Scripts/smoke_shipped_model_ids.py [--providers google,openrouter]

Exit status: 0 when no shipped id is retired or missing and every default
answered, 1 when an id is retired or missing, a default was unavailable or
unreachable on every try, or no try returned a usable public model list, 2
on a usage or template-parse error.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
import time
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

#: The shipped default config template: a packaged data file since
#: TASK-36945.1 (it used to be config.py's ``CONFIG_TOML_CONTENT`` literal).
_TEMPLATE_TOML = (
    Path(__file__).resolve().parents[1]
    / "tldw_chatbook"
    / "Config_Files"
    / "default_config.toml"
)
_TIMEOUT_SECONDS = 30
#: Tries for a provider's shipped default before an outage fails the run.
DEFAULT_ATTEMPTS = 3
#: Pause before each retry of a public model list, longer each time: one
#: entry per retry (``DEFAULT_ATTEMPTS - 1``). Code review item 5: three
#: back-to-back GETs would likely all meet the same 429.
_LIST_RETRY_DELAYS_SECONDS = (2.0, 5.0)
#: How a pause is taken; tests replace it to record pauses instead of sleeping.
_sleep = time.sleep
#: Verdicts that say nothing about the id itself: a 5xx, or no HTTP answer
#: (the id may still be served; retry later).
_RETRY_LATER = frozenset({"unavailable", "unreachable"})
#: Template section name -> ([providers] list key, env vars holding a key).
_PROVIDERS = {
    "google": ("Google", ("GEMINI_API_KEY", "GOOGLE_API_KEY")),
    "openai": ("OpenAI", ("OPENAI_API_KEY",)),
    "anthropic": ("Anthropic", ("ANTHROPIC_API_KEY",)),
}
#: Providers checked against a public, keyless model list instead of a
#: generate call: template section -> ([providers] list key, list URL).
_LISTED_PROVIDERS = {
    "openrouter": ("OpenRouter", "https://openrouter.ai/api/v1/models"),
}
#: Further shipped ids a public-list provider is held to: (label, template
#: key path, the list it is checked against). Review round r2 (N1): every
#: OpenRouter image generation that names no model sends
#: ``[image_generation.openrouter] default_model``, and that field went stale
#: once already (task-620: ``openai/gpt-image-1`` 404'd). Code review item 1:
#: the plain list leaves out image-only models (on 2026-12-03, 58 ids were
#: listed only with ``?output_modalities=image`` or ``=all``, which listed
#: 739), so the image default is checked against the ``=all`` list.
_LISTED_EXTRA_IDS = {
    "openrouter": (
        (
            "image-generation default",
            ("image_generation", "openrouter", "default_model"),
            "https://openrouter.ai/api/v1/models?output_modalities=all",
        ),
    ),
}
_ALL_PROVIDERS = (*_PROVIDERS, *_LISTED_PROVIDERS)


@dataclass(frozen=True)
class Outcome:
    """One id's verdict and the provider's own (bounded) words for it."""

    model: str
    verdict: str
    detail: str = ""


def shipped_template() -> dict:
    """Parse the shipped template (``Config_Files/default_config.toml``) without importing config.py."""
    text = _TEMPLATE_TOML.read_bytes().decode("utf-8")
    # Placeholders config.py substitutes at import time.
    text = text.replace("__DEFAULT_TRANSCRIPTION_PROVIDER__", "auto")
    text = text.replace("__DEFAULT_SPLASH_DURATION__", "1")
    return tomllib.loads(text)


def shipped_ids(template: dict, section: str) -> list[str]:
    """The provider's default model first, then its curated catalog ids."""
    list_key = (_PROVIDERS.get(section) or _LISTED_PROVIDERS[section])[0]
    default = template.get("api_settings", {}).get(section, {}).get("model")
    ids = [default] if isinstance(default, str) and default else []
    ids += [str(model) for model in template.get("providers", {}).get(list_key, [])]
    return list(dict.fromkeys(model for model in ids if model.strip()))


def shipped_extra_ids(template: dict, section: str) -> list[tuple[str, str, str]]:
    """Further shipped ids the template names for a public-list provider.

    Returns ``(label, id, list URL)`` for each ``_LISTED_EXTRA_IDS`` path the
    template sets: the id is checked against that list, not the plain one.
    """
    extras = []
    for label, path, url in _LISTED_EXTRA_IDS.get(section, ()):
        value: object = template
        for key in path:
            value = value.get(key) if isinstance(value, dict) else None
        if isinstance(value, str) and value.strip():
            extras.append((label, value, url))
    return extras


def _request(section: str, model: str, key: str) -> urllib.request.Request:
    if section == "google":
        return urllib.request.Request(
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent",
            data=json.dumps(
                {
                    "contents": [{"role": "user", "parts": [{"text": "Say OK"}]}],
                    "generationConfig": {"maxOutputTokens": 1},
                }
            ).encode(),
            headers={"x-goog-api-key": key, "Content-Type": "application/json"},
        )
    if section == "anthropic":
        return urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps(
                {
                    "model": model,
                    "max_tokens": 1,
                    "messages": [{"role": "user", "content": "Say OK"}],
                }
            ).encode(),
            headers={
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
        )
    return urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(
            {
                "model": model,
                "max_completion_tokens": 1,
                "messages": [{"role": "user", "content": "Say OK"}],
            }
        ).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )


def _error_body(error: urllib.error.HTTPError) -> bytes:
    """An error answer's body, or ``b""`` if reading it fails.

    Review round r2 (N2): the status has already arrived and decides the
    verdict. A body that breaks off while it is read (``IncompleteRead``,
    ``ConnectionResetError``) must not escape the ``HTTPError`` handler.
    """
    try:
        return error.read()
    except (OSError, http.client.HTTPException):
        return b""


def _provider_message(body: bytes) -> str:
    """The provider's own error message, bounded to one short line."""
    try:
        payload = json.loads(body or b"{}")
    except ValueError:
        return ""
    error = payload.get("error") if isinstance(payload, dict) else None
    message = error.get("message") if isinstance(error, dict) else ""
    return " ".join(str(message or "").split())[:160]


def probe(section: str, model: str, key: str) -> Outcome:
    """Make one 1-output-token call and classify the answer."""
    try:
        with urllib.request.urlopen(  # noqa: S310 -- fixed https hosts above
            _request(section, model, key), timeout=_TIMEOUT_SECONDS
        ):
            return Outcome(model, "ok")
    except urllib.error.HTTPError as error:
        detail = _provider_message(_error_body(error))
        verdict = {404: "retired", 429: "quota", 401: "key", 403: "key"}.get(
            error.code, "unavailable" if error.code >= 500 else "rejected"
        )
        if verdict == "rejected" and "max_tokens" in detail.lower():
            # A 1-token cap some reasoning models refuse: the id is served.
            verdict = "ok"
        return Outcome(model, verdict, f"HTTP {error.code} {detail}".strip())
    except (OSError, http.client.HTTPException) as error:
        # No HTTP answer at all: URLError and TimeoutError, and (code review
        # item 6) a connection dropped before the status line arrived --
        # RemoteDisconnected, ConnectionResetError, BadStatusLine -- which
        # used to escape as a traceback. Never an answer about the id.
        return Outcome(model, "unreachable", type(error).__name__)


def fetch_listed_ids(url: str) -> frozenset[str] | Outcome:
    """One keyless GET of a public model list: its ids, or why none came back.

    Only ``Accept`` is sent -- never a key or an ``Authorization`` header.
    """
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(  # noqa: S310 -- fixed https host above
            request, timeout=_TIMEOUT_SECONDS
        ) as response:
            body = response.read()
    except urllib.error.HTTPError as error:
        verdict = "unavailable" if error.code >= 500 else "rejected"
        detail = _provider_message(_error_body(error))
        return Outcome(url, verdict, f"HTTP {error.code} {detail}".strip())
    except (OSError, http.client.HTTPException) as error:
        # URLError and TimeoutError are OSErrors; a cut-off body is an
        # HTTPException. Neither is an answer about any id.
        return Outcome(url, "unreachable", type(error).__name__)
    try:
        payload = json.loads(body)
        records = payload["data"]
        ids = frozenset(
            record["id"]
            for record in records
            if isinstance(record, dict)
            and isinstance(record.get("id"), str)
            and record["id"].strip()
        )
    except (ValueError, KeyError, TypeError) as error:
        return Outcome(url, "unreadable", type(error).__name__)
    if not ids:
        return Outcome(url, "unreadable", "no model ids in the list")
    return ids


def check_listed(ids: list[str], listed: frozenset[str]) -> list[Outcome]:
    """Exact-match each id against the list; name an other-casing listing."""
    by_casefold: dict[str, str] = {}
    for listed_id in sorted(listed):
        by_casefold.setdefault(listed_id.casefold(), listed_id)
    outcomes = []
    for model in ids:
        if model in listed:
            outcomes.append(Outcome(model, "ok"))
            continue
        other_casing = by_casefold.get(model.casefold())
        outcomes.append(
            Outcome(
                model,
                "missing",
                f"listed only as {other_casing}" if other_casing else "",
            )
        )
    return outcomes


def _check_listed_provider(
    template: dict, section: str, missing: list[str], unchecked: list[str]
) -> None:
    """Check one public-list provider's shipped ids; record what is wrong."""
    _list_key, url = _LISTED_PROVIDERS[section]
    _check_against_list(
        section, section, shipped_ids(template, section), url, missing, unchecked
    )
    for label, model, extra_url in shipped_extra_ids(template, section):
        _check_against_list(
            section, f"{section} {label}", [model], extra_url, missing, unchecked
        )


def _check_against_list(
    section: str,
    name: str,
    ids: list[str],
    url: str,
    missing: list[str],
    unchecked: list[str],
) -> None:
    """Check ``ids`` against one public list, named ``name`` in the output."""
    for attempt in range(DEFAULT_ATTEMPTS):
        if attempt:
            _sleep(
                _LIST_RETRY_DELAYS_SECONDS[
                    min(attempt - 1, len(_LIST_RETRY_DELAYS_SECONDS) - 1)
                ]
            )
        listed = fetch_listed_ids(url)
        if not isinstance(listed, Outcome):
            break
    if isinstance(listed, Outcome):
        print(
            f"{name}: no usable public model list on all "
            f"{DEFAULT_ATTEMPTS} tries ({listed.verdict} {listed.detail}".rstrip()
            + f"); {len(ids)} shipped ids unchecked"
        )
        unchecked.append(f"{name} ({listed.verdict})")
        return
    print(f"{name}: {len(ids)} shipped ids against {len(listed)} listed (no key sent)")
    for outcome in check_listed(ids, listed):
        print(f"  {outcome.verdict:<11} {outcome.model}  {outcome.detail}".rstrip())
        if outcome.verdict == "missing":
            missing.append(
                f"{section}/{outcome.model}"
                + (f" ({outcome.detail})" if outcome.detail else "")
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--providers",
        default=",".join(_ALL_PROVIDERS),
        help="comma-separated subset of: " + ", ".join(_ALL_PROVIDERS),
    )
    args = parser.parse_args(argv)
    sections = [part.strip() for part in args.providers.split(",") if part.strip()]
    unknown = [section for section in sections if section not in _ALL_PROVIDERS]
    if unknown:
        print(f"unknown provider(s): {', '.join(unknown)}", file=sys.stderr)
        return 2
    try:
        template = shipped_template()
    except (OSError, ValueError, tomllib.TOMLDecodeError) as error:
        print(f"could not read the shipped template: {error}", file=sys.stderr)
        return 2

    retired: list[str] = []
    missing: list[str] = []
    down_defaults: list[str] = []
    down: list[str] = []
    unchecked: list[str] = []
    for section in sections:
        if section in _LISTED_PROVIDERS:
            _check_listed_provider(template, section, missing, unchecked)
            continue
        _list_key, env_vars = _PROVIDERS[section]
        key = next((os.environ[name].strip() for name in env_vars if os.environ.get(name, "").strip()), "")
        ids = shipped_ids(template, section)
        if not key:
            print(f"{section}: skipped ({' or '.join(env_vars)} not set; {len(ids)} ids)")
            continue
        print(f"{section}: {len(ids)} shipped ids")
        default = template.get("api_settings", {}).get(section, {}).get("model")
        for model in ids:
            attempts = DEFAULT_ATTEMPTS if model == default else 1
            for _attempt in range(attempts):
                outcome = probe(section, model, key)
                if outcome.verdict not in _RETRY_LATER:
                    break
            print(f"  {outcome.verdict:<11} {model}  {outcome.detail}".rstrip())
            if outcome.verdict == "retired":
                retired.append(f"{section}/{model}")
            elif outcome.verdict in _RETRY_LATER:
                (down_defaults if model == default else down).append(
                    f"{section}/{model} ({outcome.verdict})"
                )
            if outcome.verdict == "key":
                print(f"  {section}: the key was refused; remaining ids not checked")
                break
    if down:
        print("Unavailable or unreachable (retry later): " + ", ".join(down))
    if down_defaults:
        print(
            "Shipped default unavailable or unreachable on all "
            f"{DEFAULT_ATTEMPTS} tries: " + ", ".join(down_defaults)
        )
    if unchecked:
        print(
            f"No usable public model list on all {DEFAULT_ATTEMPTS} tries "
            "(shipped default unchecked): " + ", ".join(unchecked)
        )
    if retired:
        print("RETIRED shipped ids: " + ", ".join(retired))
    if missing:
        print("MISSING shipped ids: " + ", ".join(missing))
    if retired or missing:
        return 1
    if unchecked:
        # No all-clear: a provider's ids were not checked at all.
        return 1
    print("No checked id is retired or missing.")
    return 1 if down_defaults else 0


if __name__ == "__main__":
    sys.exit(main())
