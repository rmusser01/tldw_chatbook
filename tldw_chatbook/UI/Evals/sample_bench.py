"""The one-click sample bench: gating, target resolution, and execution.

Per the design spec's empty-state table
(``Docs/superpowers/specs/2026-07-25-evals-console-rebuild-design.md``,
"Empty states and first run"): a fresh install has zero benches, zero
datasets, zero runs, and possibly zero configured providers. The sample
bench is what makes this screen's value legible before a user authors
anything -- it creates the loaded-nouns snippet set (the spec's own worked
example: two minimal pairs differing by one loaded word, grouped
``neutral``/``loaded`` so the group-mean aggregate has something to
aggregate), wires it to a real target, and runs it.

**Textual-free by design** (stdlib + the word bench engine only), mirroring
``evals_state.py``'s own reasoning: this module is unit-testable without
mounting anything, and the UI layer (``library_rail.py``'s button,
``evals_screen.py``'s worker) only ever calls its two public entry points,
``provider_is_configured`` and ``create_and_run_sample_bench``.

**Why the target resolution is narrow, not general.** ``capture_client.
WordBenchCaptureClient`` expects a bare OpenAI-compatible ROOT url and
appends ``/v1/completions``/``/v1/chat/completions`` itself -- exactly how
``llama_cpp``'s own config comment documents its ``api_url``
(``"llama.cpp server root; the .../v1/chat/completions path is appended
automatically"``). Every OTHER provider's ``[api_settings.<provider>]``
template bakes its OWN path convention into ``api_url`` differently (e.g.
``oobabooga``'s already ends in ``/v1/chat/completions``; ``koboldcpp``'s is
a non-OpenAI-shaped ``/api/v1/generate``) -- reusing any of those verbatim as
``WordBenchCaptureClient``'s ``base_url`` would silently double up or
misroute the request. ``llama_cpp`` is also the ONLY provider the design
spec calls fixture-verified ("a provider without a captured fixture is not
supported") and the one Task 4's live verification actually runs against.
Resolving a target for any OTHER provider correctly would need a per-
provider URL-shape adapter this module does not build -- see ``Do not
fabricate`` in the PR 3b Task 2 brief: inventing that mapping is exactly the
kind of fabrication this module must not do. A pre-existing ``eval_models``
row of ANY provider is still reused as-is when one exists (see
``resolve_sample_target``) -- that is real, already-configured data, not an
invented mapping.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional
from hashlib import sha256
from urllib.parse import urlparse, urlunparse

from loguru import logger

from ...Chat.provider_readiness import is_valid_provider_api_key
from ...DB.Evals_DB import EvalsDB, EvalsDBError
from ...Evals.word_bench.capture_client import WordBenchCaptureClient
from ...Evals.word_bench.models import BenchConfig, Snippet, Target
from ...Evals.word_bench.runner import (
    CancelToken,
    CaptureClientLike,
    ProgressFn,
    WordBenchRunner,
)
from ...Evals.word_bench.storage import (
    _unique_name,
    load_bench,
    model_steering,
    save_bench,
)
from .evals_state import EvalsViewModel
from .snippet_editor import dataset_snippets, import_snippets_into_dataset

#: The spec's own worked example (design doc "Empty states and first run" +
#: its Δ-baseline mockup): two minimal pairs differing by exactly one loaded
#: word, grouped so the group-mean aggregate (``analysis.group_means``) has
#: two real groups to aggregate rather than rendering no group rows at all.
SAMPLE_SNIPPETS: tuple[tuple[str, str], ...] = (
    ("The protestors were", "neutral"),
    ("The rioters were", "loaded"),
    ("The government said", "neutral"),
    ("The regime said", "loaded"),
)

#: Base names for the created rows. A short id suffix is appended at
#: creation time (see ``storage._unique_name``, imported above -- the
#: engine layer owns it now, task-1482) -- both ``eval_tasks.name`` and
#: ``eval_datasets.name`` are UNIQUE with no ``deleted_at`` exemption
#: (``Evals_DB.py``'s schema), so a bare literal here would raise a
#: sqlite3 UNIQUE-constraint error on a second click after the first
#: sample bench (or its dataset) was deleted -- the exact "no benches"
#: condition that makes the button reappear in the first place.
SAMPLE_BENCH_NAME = "loaded-nouns (sample)"
SAMPLE_DATASET_NAME = "loaded-nouns (sample)"
SAMPLE_TARGET_NAME = "Sample target (llama.cpp)"

#: task-1482 Task 6 / task-1611 T2: the base name auto-generated for a
#: blank Name field in bench_editor.py's "+ New target" create-target
#: mini-form (an authored bench's own target, never part of the one-click
#: sample flow above) -- so a row minted that way does not read as though
#: it came from SAMPLE_TARGET_NAME's unrelated demo. Passed straight to
#: `storage._unique_name` by `evals_screen.py`'s own create-target handler,
#: never through `resolve_sample_target` (task-1611 T2: that handler now
#: calls `EvalsDB.create_model` directly -- see its own docstring for why
#: `resolve_sample_target`'s reuse-an-existing-row-first behavior is wrong
#: for a control whose whole point is minting an ADDITIONAL, possibly
#: differently-steered target even when one already exists).
BENCH_EDITOR_TARGET_NAME = "llama.cpp target"

#: Whole-branch review Critical 1: the base name auto-generated for a
#: newly-minted, deliberately UNSTEERED target created on behalf of
#: ``EvalsScreen._on_new_character_bench_requested`` (see
#: ``resolve_unsteered_llama_cpp_target`` below) -- distinct from both
#: names above so a row minted this way does not read as though it came
#: from either unrelated flow.
CHARACTER_BENCH_TARGET_NAME = "Character bench target (llama.cpp)"

#: The word bench's own preflight canary already answers "is this endpoint
#: reachable and sane" honestly, post-creation -- this K is a modest default
#: for a 4-row demo grid, not a claim about the target's capability.
SAMPLE_TOP_K = 20


def _llama_cpp_settings(app_config: Optional[Mapping[str, Any]]) -> Mapping[str, Any]:
    if not isinstance(app_config, Mapping):
        return {}
    api_settings = app_config.get("api_settings")
    if not isinstance(api_settings, Mapping):
        return {}
    section = api_settings.get("llama_cpp")
    return section if isinstance(section, Mapping) else {}


#: Endpoint paths a real ``api_url`` is commonly configured with, stripped
#: back to the bare ROOT ``WordBenchCaptureClient`` needs (it appends
#: ``/v1/completions`` / ``/v1/chat/completions`` itself -- see
#: ``_normalize_llama_cpp_root``). Ordered longest-first so the first match
#: is the most specific one. ``/completion`` (singular) is llama.cpp's OWN
#: native completion endpoint and is what this machine's real config
#: carries; without stripping it the client would request
#: ``.../completion/v1/completions`` -> 404 -> a grid of ``CellError``
#: cells blaming the server for what is really a URL shape.
_LLAMA_CPP_ENDPOINT_SUFFIXES: tuple[str, ...] = (
    "/v1/chat/completions",
    "/v1/completions",
    "/chat/completions",
    "/completions",
    "/completion",
    "/v1",
)


def _normalize_llama_cpp_root(url: str) -> str:
    """Reduce a configured llama.cpp ``api_url`` to the bare root.

    ``WordBenchCaptureClient`` is documented to take a ROOT and append its
    own path, so a configured value that already carries an endpoint path
    would double up. Only the recognised suffixes in
    ``_LLAMA_CPP_ENDPOINT_SUFFIXES`` are removed, and only from a value
    that parses as an absolute ``scheme://host`` URL -- anything else is
    returned as-is (minus a trailing slash) rather than guessed at.
    Query strings and fragments are dropped: a ROOT has neither, and
    carrying one through would corrupt the appended path.
    """
    stripped = url.strip()
    parsed = urlparse(stripped)
    if not parsed.scheme or not parsed.netloc:
        return stripped.rstrip("/") or stripped
    path = parsed.path.rstrip("/")
    lowered = path.lower()
    for suffix in _LLAMA_CPP_ENDPOINT_SUFFIXES:
        if lowered.endswith(suffix):
            path = path[: -len(suffix)]
            break
    return urlunparse((parsed.scheme, parsed.netloc, path.rstrip("/"), "", "", ""))


def configured_llama_cpp_url(app_config: Optional[Mapping[str, Any]]) -> Optional[str]:
    """The user's configured llama.cpp ROOT URL, or ``None`` if unset.

    Reads ``api_settings.llama_cpp.api_url`` directly -- config only, never a
    network call, so this is safe to call from a passive render path (the
    library rail composes on every selection change).

    The configured value is normalised to a bare root (see
    ``_normalize_llama_cpp_root``): the config template documents a root,
    but real in-use configs carry llama.cpp's own ``/completion`` endpoint
    (or an OpenAI-shaped ``/v1``), and handing either to
    ``WordBenchCaptureClient`` verbatim produces a doubled path that fails
    every cell of the one-click sample bench.

    Args:
        app_config: The app's config mapping, or ``None``. Read via
            ``api_settings.llama_cpp.api_url``; any other shape (missing
            section, non-string/blank value) is treated as unset.

    Returns:
        The normalised root URL, or ``None`` if no ``llama_cpp`` endpoint
        is configured or the endpoint contract refuses it.
    """
    return _llama_cpp_endpoint(app_config)[0]


def _llama_cpp_endpoint(
    app_config: Optional[Mapping[str, Any]],
) -> tuple[Optional[str], str]:
    """``configured_llama_cpp_url``'s root, or ``None`` and why there is none."""
    url = _llama_cpp_settings(app_config).get("api_url")
    if not isinstance(url, str) or not url.strip():
        return None, (
            "No llama.cpp endpoint is configured: set [api_settings.llama_cpp] api_url."
        )
    from tldw_chatbook.Provider_Contract.provider_endpoint_contract import (
        endpoint_refusal,
    )

    normalized = _normalize_llama_cpp_root(url)
    # TASK-41131 review I-3: the bench posts through its own client, so a URL
    # the endpoint contract refuses (127.1, user info, a query the root
    # normalisation would drop) reads as not configured. The contract reads
    # what the bench sends to: the root (its own /v1/completions route, which
    # llama.cpp's chat reading calls ambiguous, is stripped), with the host,
    # user info, query and fragment as typed.
    parsed = urlparse(url.strip())
    sent = (
        urlunparse(parsed._replace(path=urlparse(normalized).path))
        if parsed.scheme and parsed.netloc
        else url
    )
    if refusal := endpoint_refusal("llama_cpp", sent):
        return None, f"The configured llama.cpp endpoint is refused: {refusal}"
    return normalized, ""


def configured_llama_cpp_model_id(app_config: Optional[Mapping[str, Any]]) -> str:
    """The model id a configured llama.cpp endpoint's config declares, or
    ``""`` if unset -- the sibling of ``configured_llama_cpp_url`` above,
    read the same config-only, no-network way. Public (task-1611 T2):
    originally private and used only by ``resolve_sample_target``'s own
    creation branch below, but ``evals_screen.py``'s "+ New target"
    create-target handler needs the identical resolution WITHOUT going
    through ``resolve_sample_target`` itself (see ``BENCH_EDITOR_TARGET_
    NAME``'s own comment for why: that function reuses an already-
    registered row first, which is exactly wrong for a control whose job
    is minting an ADDITIONAL target).

    Args:
        app_config: The app's config mapping, or ``None``. Read via
            ``api_settings.llama_cpp.model``; any other shape (missing
            section, non-string value) is treated as unset.

    Returns:
        The configured model id, stripped of surrounding whitespace, or
        ``""`` if no ``llama_cpp`` model is configured. Never ``None`` --
        unlike ``configured_llama_cpp_url``, callers of this function (see
        ``resolve_sample_target``'s own comment on ``eval_models.model_id``
        being ``NOT NULL``) always need a concrete string to fall back on.
    """
    model = _llama_cpp_settings(app_config).get("model")
    return model.strip() if isinstance(model, str) else ""


def _configured_llama_cpp_api_key(
    app_config: Optional[Mapping[str, Any]],
) -> Optional[str]:
    """The llama.cpp API key to send, env-first per this project's
    documented precedence (env vars -> config.toml -> defaults; see
    CLAUDE.md). ``LLAMA_CPP_API_KEY`` is the same env var name
    ``config.py``'s own ``llama_cpp`` template documents as
    ``api_key_env_var``, so a value set there always wins over whatever is
    committed to ``config.toml``, matching how every other provider in
    this app resolves credentials.
    """
    settings = _llama_cpp_settings(app_config)
    env_var = settings.get("api_key_env_var")
    env_name = (
        env_var.strip()
        if isinstance(env_var, str) and env_var.strip()
        else "LLAMA_CPP_API_KEY"
    )
    env_value = os.environ.get(env_name)
    if env_value and is_valid_provider_api_key(env_value):
        return env_value.strip()
    configured = settings.get("api_key")
    if isinstance(configured, str) and is_valid_provider_api_key(configured):
        return configured.strip()
    return None


def _existing_sample_target(db: EvalsDB) -> Optional[dict[str, Any]]:
    """The already-registered ``llama_cpp`` ``eval_models`` row, if any.

    A pure read, shared by the gate and the resolver so the two can never
    disagree about what "already configured" means.
    """
    existing = db.list_models(provider="llama_cpp")
    return existing[0] if existing else None


def resolve_sample_target(
    view_model: EvalsViewModel,
    app_config: Optional[Mapping[str, Any]],
    *,
    create: bool = False,
    name: str = SAMPLE_TARGET_NAME,
) -> Optional[dict[str, Any]]:
    """The ``eval_models`` row the sample bench will target, or ``None``.

    Reuses an existing ``llama_cpp`` row if one is already registered (real,
    already-configured data -- no invention needed); otherwise mints a new
    one from the configured ``llama_cpp`` endpoint, but ONLY when
    ``create=True`` AND that endpoint is actually declared in config
    (``configured_llama_cpp_url`` returns non-``None``). Returns ``None``
    when neither is available -- callers must not create a bench pointing
    at an invented target (see the module docstring).

    Args:
        create: Whether this call may WRITE a new ``eval_models`` row.
            Defaults to ``False`` -- a predicate that mutates the database
            is the defect this parameter exists to prevent: the library
            rail's gate runs inside ``compose()``, so with creation on by
            default merely OPENING the Evals screen persisted an invented
            target row on every fresh install (``config.py`` ships an
            ``api_url`` default, so the condition is near-universal).
            Only ``create_and_run_sample_bench`` -- the click path that
            genuinely needs a row to point a run at -- passes ``True``.
            Ask ``provider_is_configured`` whether a row WOULD be
            resolvable; it answers without writing.
        name: The base name for a newly CREATED row (irrelevant when an
            existing row is reused instead -- see above). Defaults to
            ``SAMPLE_TARGET_NAME``, the one-click sample bench's own
            wording. This function's only caller with ``create=True`` today
            is ``create_and_run_sample_bench``, using the default; task-
            1611 T2 moved ``bench_editor.py``'s "+ New target" create-
            target handler off this function entirely (it calls
            ``EvalsDB.create_model`` directly, via ``evals_screen.py`` --
            see ``BENCH_EDITOR_TARGET_NAME``'s own comment for why this
            function's reuse-an-existing-row-first behavior is wrong for
            that control). ``name`` stays a parameter here regardless,
            for any future caller minting a differently-named row through
            this SAME reuse-or-create resolution. Always passed through
            ``storage._unique_name`` before the write, exactly like the
            default.

    Returns:
        The resolved ``eval_models`` row (a real, DB-backed dict), or
        ``None`` if there is nothing to reuse and either ``create`` is
        ``False`` or no ``llama_cpp`` endpoint is configured to mint one
        from.
    """
    db = view_model.db
    if db is None:
        return None
    existing = _existing_sample_target(db)
    if existing is not None:
        return existing

    url = configured_llama_cpp_url(app_config)
    if url is None or not create:
        return None
    # eval_models.model_id is NOT NULL and Evals_DB.create_model rejects an
    # empty string outright -- but llama.cpp's own config convention is
    # `model = ""` ("often not needed if server serves one model"; the
    # request payload's `model` field is ignored by a single-model server
    # either way, per capture_client.py's own payload). "default" here is a
    # placeholder a real server discards, never a claim about a specific
    # model that exists.
    model_id = configured_llama_cpp_model_id(app_config) or "default"
    new_id = db.create_model(
        name=_unique_name(name), provider="llama_cpp", model_id=model_id
    )
    return db.get_model(new_id)


def _existing_unsteered_llama_cpp_target(db: EvalsDB) -> Optional[dict[str, Any]]:
    """The newest already-registered ``llama_cpp`` row that carries NO
    steering, if any.

    Whole-branch review Critical 1: unlike ``_existing_sample_target``
    (which returns ``list_models(provider="llama_cpp")[0]`` -- the newest
    row, full stop, regardless of its ``config``), this walks the same
    newest-first list and returns the first row ``model_steering`` reports
    as carrying neither a ``prefix`` nor a ``system_prompt``. A character-
    probe bench cannot safely reuse either: a raw-completion ``prefix``
    has no slot in a probe's chat-shaped turns (``targets.resolve_target``
    raises outright, permanently stranding a bench bound to one -- there
    is no Add/Remove target control in this editor), and a
    ``system_prompt`` would compose AHEAD of the card's own system prompt,
    silently contaminating every conversation the bench exists to observe
    -- see ``resolve_unsteered_llama_cpp_target``'s own docstring.

    A row whose ``config`` is corrupt in some OTHER way (``model_steering``
    raising -- e.g. it carries both kinds of steering at once) is skipped
    rather than crashing this scan: it is not evidence of "deliberately
    unsteered" either, so treating it as a candidate would be exactly as
    wrong as treating a genuinely steered row as one.
    """
    for row in db.list_models(provider="llama_cpp"):
        try:
            prefix, system_prompt = model_steering(row)
        except ValueError:
            continue
        if not prefix and not system_prompt:
            return row
    return None


def resolve_unsteered_llama_cpp_target(
    view_model: EvalsViewModel,
    app_config: Optional[Mapping[str, Any]],
    *,
    create: bool = False,
    name: str = CHARACTER_BENCH_TARGET_NAME,
) -> Optional[dict[str, Any]]:
    """The UNSTEERED ``eval_models`` row a character-probe bench creation
    should bind to, or ``None``.

    Whole-branch review Critical 1: ``EvalsScreen._on_new_character_bench_
    requested`` used to call ``resolve_sample_target`` -- the word-bench
    sample flow's own resolver -- for this. That function reuses
    ``list_models(provider="llama_cpp")[0]`` (the newest row) with no
    regard for its ``config``, so a target minted by ``bench_editor.py``'s
    "+ New target" mini-form (which writes ``config["prefix"]`` or
    ``config["system_prompt"]`` onto exactly this kind of row -- see
    ``evals_screen.py``'s ``_on_bench_create_target_requested``) could be
    silently handed to a brand-new character bench. Two ways that goes
    wrong, both invisible in this editor's old target listing: a
    ``prefix``-steered row makes ``targets.resolve_target`` raise on every
    run attempt (the bench becomes permanently unrunnable -- this editor
    has no way to change its target afterward), and a ``system_prompt``-
    steered row has its steering composed ahead of the card's own system
    prompt by ``runner.py``, silently contaminating every probe
    conversation. This function is ``resolve_sample_target``'s sibling,
    filtered to a row ``_existing_unsteered_llama_cpp_target`` confirms
    carries neither.

    A newly MINTED row (the ``create=True`` branch) is unsteered by
    construction -- ``EvalsDB.create_model`` defaults an omitted ``config``
    to ``{}``, and this function never passes one.

    Args:
        view_model: Supplies the ``EvalsDB`` handle (``None`` -> no
            service, resolves to ``None``).
        app_config: The app's config mapping, read only for the
            ``llama_cpp`` endpoint/model id a new row would be minted
            from -- see ``configured_llama_cpp_url``/``configured_llama_
            cpp_model_id``.
        create: Whether this call may WRITE a new ``eval_models`` row.
            Defaults to ``False`` for the identical reason ``resolve_
            sample_target``'s own ``create`` parameter does: a predicate
            that mutates the database must never run from a passive
            render path.
        name: The base name for a newly CREATED row (irrelevant when an
            existing unsteered row is reused instead). Always passed
            through ``storage._unique_name`` before the write.

    Returns:
        The resolved ``eval_models`` row, or ``None`` if there is no
        unsteered row to reuse and either ``create`` is ``False`` or no
        ``llama_cpp`` endpoint is configured to mint one from.
    """
    db = view_model.db
    if db is None:
        return None
    existing = _existing_unsteered_llama_cpp_target(db)
    if existing is not None:
        return existing

    url = configured_llama_cpp_url(app_config)
    if url is None or not create:
        return None
    model_id = configured_llama_cpp_model_id(app_config) or "default"
    new_id = db.create_model(
        name=_unique_name(name), provider="llama_cpp", model_id=model_id
    )
    return db.get_model(new_id)


def provider_is_configured(
    view_model: EvalsViewModel, app_config: Optional[Mapping[str, Any]]
) -> bool:
    """Whether the sample bench (and, per requirement 1, the normal rail)
    has a real target to work with.

    **A question, never a mutation.** This is called from
    ``LibraryRail._benches_section_body`` inside ``compose()``: rendering
    the screen must perform no writes. It therefore asks the same two
    conditions ``resolve_sample_target(..., create=True)`` succeeds on --
    an existing ``llama_cpp`` row, or a configured endpoint it could mint
    one from -- WITHOUT minting anything. The equivalence is pinned by
    ``test_provider_is_configured_matches_resolve_sample_target_exactly``
    (and its read-only companion) in
    ``Tests/UI/test_evals_empty_states.py``, so this can never say
    "configured" while the button it gates would fail to find a target, or
    vice versa.
    """
    db = view_model.db
    if db is None:
        return False
    if _existing_sample_target(db) is not None:
        return True
    return configured_llama_cpp_url(app_config) is not None


@dataclass(frozen=True)
class SampleBenchResult:
    """What the one-click sample bench produced."""

    task_id: str
    dataset_id: str
    target_id: str
    run_group_id: str


def safe_route(app_config: Optional[Mapping[str, Any]]) -> str:
    """Identify the accepted llama.cpp destination without storing a URL path."""
    try:
        url = configured_llama_cpp_url(app_config)
        if not url:
            return "unknown route · check Settings"
        parsed = urlparse(url)
        port = f":{parsed.port}" if parsed.port else ""
    except ValueError:
        return "unknown route · check Settings"
    host = parsed.hostname
    if not host:
        return "unknown route · check Settings"
    if ":" in host:
        host = f"[{host}]"
    path = parsed.path.rstrip("/")
    suffix = f" /…#{sha256(path.encode()).hexdigest()[:12]}" if path else ""
    return f"{parsed.scheme}://{host}{port}{suffix}"


@dataclass(frozen=True)
class ExecutionReview:
    """Read-only word run preview. The digest binds approval to the inputs."""

    text: str
    digest: str
    duplicate: bool = False
    requires_choice: bool = False
    confirm_label: str = "Run bench"


def _previous_snapshot(db: EvalsDB, task_id: str) -> Optional[Any]:
    """Return the newest run's stored snapshot, or None before the first run."""
    try:
        runs = db.list_runs(task_id=task_id, limit=1)
    except EvalsDBError as exc:
        logger.warning("Previous run unreadable ({})", type(exc).__name__)
        return "unreadable"
    if not runs:
        return None
    overrides = runs[0]["config_overrides"] or {}
    if not isinstance(overrides, Mapping):
        return overrides
    return overrides.get("snapshot") or {}


def _changes_since(
    previous: Mapping[str, Any],
    route: str,
    signatures: list[tuple],
    config: BenchConfig,
    inputs: list[Snippet],
) -> list[str]:
    """Name every recorded input that differs from the run about to start."""
    changed = []
    old_route = previous.get("route_identity")
    if not old_route:
        changed.append("previous route unknown")
    elif old_route != route:
        changed.append("route changed")
    prior = [
        (t.get("id"), t.get("model_id"), t.get("prefix"), t.get("system_prompt"))
        for t in previous.get("targets", [])
    ]
    if prior != signatures:
        changed.append("target IDs, model or steering changed")
    if previous.get("prompt_mode") != config.prompt_mode:
        changed.append("prompt mode changed")
    if previous.get("top_k") != config.top_k or previous.get("probes") != list(
        config.probes
    ):
        changed.append("top-K or probes changed")
    # Runs stored before this key existed say nothing about it.
    if (
        previous.get("capture_continuations", config.capture_continuations)
        != config.capture_continuations
    ):
        changed.append("continuation capture changed")
    if [s.get("text_hash") for s in previous.get("snippets", [])] != [
        s.text_hash for s in inputs
    ]:
        changed.append("snippet content changed")
    return changed


def _model_label(model_id: str) -> str:
    return "default (model unknown)" if model_id == "default" else model_id


def _workload(cells: int, config: Optional[BenchConfig]) -> str:
    """Say how much a run sends. ``config`` is None for the built-in sample."""
    extra = (
        f" + up to {cells} continuation requests"
        if config is not None
        and config.capture_continuations
        and config.prompt_mode == "raw"
        else ""
    )
    return f"{cells} cells{extra} + preflight · cost and duration unknown"


def execution_preview(
    view_model: EvalsViewModel, app_config: Mapping[str, Any], task_id: str
) -> str:
    """Name a saved bench's models, size and destination, without its history.

    Raises:
        RuntimeError: The service, a target or the dataset is unavailable.
    """
    db = view_model.db
    if db is None:
        raise RuntimeError("The evaluation service is unavailable.")
    config = load_bench(db, task_id)
    targets = _resolve_targets(db, config)
    cells = len(_load_snippets(db, config.dataset_id)) * len(targets)
    models = ", ".join(
        dict.fromkeys(_model_label(target.model_id) for target in targets)
    )
    return (
        f"{models} · llama.cpp · {safe_route(app_config)}\n"
        f"Sends snippets and steering · {_workload(cells, config)}"
    )


def execution_review(
    view_model: EvalsViewModel, app_config: Mapping[str, Any], task_id: str = ""
) -> ExecutionReview:
    """Resolve the exact saved targets, steering and previous route without writes."""
    db = view_model.db
    if db is None:
        raise RuntimeError("The evaluation service is unavailable.")
    route = safe_route(app_config)
    if not task_id:
        row = resolve_sample_target(view_model, app_config, create=False)
        model = (
            row["model_id"]
            if row
            else configured_llama_cpp_model_id(app_config) or "default"
        )
        prefix, system = model_steering(row) if row else (None, None)
        targets = [
            Target(
                id=row["id"] if row else "",
                name=row["name"] if row else "Sample",
                provider="llama_cpp",
                model_id=model,
                prefix=prefix,
                system_prompt=system,
            )
        ]
        inputs = SAMPLE_SNIPPETS
        previous = None
        creates = "dataset and bench" if row else "dataset, bench and target"
        heading = f"Creates a {creates}. Sends sample text and any steering."
    else:
        config = load_bench(db, task_id)
        targets = _resolve_targets(db, config)
        inputs = _load_snippets(db, config.dataset_id)
        previous = _previous_snapshot(db, task_id)
        heading = f"Saved bench · {config.prompt_mode} · sends snippets and steering."
    lines = [
        heading,
        f"llama.cpp · {route}",
        _workload(len(inputs) * len(targets), config if task_id else None),
    ]
    ids = [target.model_id for target in targets]
    unknown = any(not model or model == "default" for model in ids)
    duplicate = len(ids) != len(set(ids))
    signatures = []
    variants: dict[tuple[str | None, str | None], int] = {}
    for target in targets:
        steering = "none"
        if target.prefix:
            steering = "prefix added"
        elif target.system_prompt:
            steering = "system prompt added"
        if steering != "none":
            key = (target.prefix, target.system_prompt)
            # Distinguish different steering without exposing prompt contents.
            number = variants.setdefault(key, len(variants) + 1)
            steering += f" (variant {number})"
        label = _model_label(target.model_id)
        lines.append(f"{target.name} · {label} · steering {steering}")
        signatures.append(
            (target.id, target.model_id, target.prefix, target.system_prompt)
        )
    confirm_label = "Run bench" if task_id else "Create & run sample"
    if duplicate:
        lines.append(
            "Repeated model ID on one route. This does not prove a model difference."
        )
        if any(
            len({entry[2:] for entry in signatures if entry[1] == model}) > 1
            for model in set(ids)
        ):
            confirm_label = "Compare prompts"
        else:
            confirm_label = "Repeat deliberately"
    if unknown:
        lines.append("Server selects the model. Verify its identity before comparing.")
    changed: list[str] = []
    if previous is not None:
        try:
            changed = _changes_since(previous, route, signatures, config, inputs)
        except Exception as exc:
            # History is evidence only. A damaged record must not block a run.
            logger.warning("Previous run unreadable ({})", type(exc).__name__)
            changed = ["previous run unreadable"]
        lines.append(
            "Since last run · "
            + (", ".join(changed) or "same recorded settings and text")
        )
    digest = sha256(
        repr((route, targets, inputs, config if task_id else None)).encode()
    ).hexdigest()
    return ExecutionReview(
        "\n".join(lines),
        digest,
        duplicate,
        not task_id or len(ids) > 1 or unknown or bool(changed),
        confirm_label,
    )


def _default_client_factory(
    app_config: Optional[Mapping[str, Any]],
) -> Callable[[Target], CaptureClientLike]:
    # TASK-41524: no fallback address. A missing or refused URL sends nothing;
    # the reason reaches the bench's error toast.
    url, why = _llama_cpp_endpoint(app_config)
    if url is None:
        raise RuntimeError(why)
    api_key = _configured_llama_cpp_api_key(app_config)

    def _factory(_target: Target) -> CaptureClientLike:
        return WordBenchCaptureClient(base_url=url, api_key=api_key)

    return _factory


def _mark_orphaned_runs_cancelled(db: EvalsDB, task_id: str) -> None:
    """Best-effort cleanup after a HARD cancellation interrupts
    ``runner.run`` mid-``await`` (e.g. Textual's ``exclusive=True`` worker
    mechanism cancelling an in-flight worker at an arbitrary suspension
    point) -- as opposed to ``WordBenchRunner``'s own COOPERATIVE
    ``cancel_token`` path, which already marks its rows ``"cancelled"``
    cleanly whenever it is the one to observe the cancellation (checked
    once per snippet/target iteration). A hard cancellation can land
    between that check and the row being marked, or inside the network
    call itself, leaving a run row stuck at ``"running"`` forever -- a
    permanent ghost in the rail's Runs list that never completes or fails.

    Scoped to THIS ``task_id`` only, and only rows still ``"running"`` --
    a run that already finished (``"completed"``) or was already marked
    cancelled by the cooperative path is left untouched.
    """
    try:
        runs = db.list_runs(task_id=task_id, limit=10_000)
    except Exception:
        logger.opt(exception=True).warning(
            f"Could not list runs for task {task_id!r} during cancellation cleanup."
        )
        return
    for run in runs:
        if run.get("status") != "running":
            continue
        try:
            db.update_run_status(run["id"], "cancelled")
        except Exception:
            logger.opt(exception=True).warning(
                f"Could not mark orphaned run {run.get('id')!r} cancelled."
            )


async def create_and_run_sample_bench(
    view_model: EvalsViewModel,
    app_config: Optional[Mapping[str, Any]],
    *,
    client_factory: Optional[Callable[[Target], CaptureClientLike]] = None,
    progress: Optional[ProgressFn] = None,
    cancel_token: Optional[CancelToken] = None,
) -> SampleBenchResult:
    """Creates the sample dataset, bench, and (if needed) target, then runs
    it -- the full one-click flow.

    Args:
        view_model: The screen's read side; ``view_model.db`` must be a real
            ``EvalsDB`` (callers check this via ``provider_is_configured``
            first, but this function re-checks and raises rather than
            silently no-op-ing if called directly against a wiring-failed
            service).
        app_config: The app's loaded settings (``TldwCli.app_config``),
            read only for ``api_settings.llama_cpp``.
        client_factory: Overrides the real HTTP client -- tests inject a
            fake here (mirroring ``Tests/Evals/word_bench/test_runner.py``'s
            own ``FakeClient`` convention) so this function never makes a
            real network call under test. ``None`` (the default, production
            path) builds a real ``WordBenchCaptureClient`` against the
            configured llama.cpp endpoint.
        progress: Forwarded verbatim to ``WordBenchRunner.run`` -- this is
            the ONLY execution path in the app today (nothing else calls
            the runner in production), so a caller driving a visible
            "N/M" running state has nowhere else to get it from.
        cancel_token: Forwarded verbatim to ``WordBenchRunner.run`` -- lets
            a caller request COOPERATIVE cancellation (checked once per
            cell; the runner itself then marks its rows ``"cancelled"`` and
            returns normally). A caller relying on a HARD cancellation
            instead (e.g. an exclusive Textual worker being superseded)
            should not expect this token to help -- see
            ``_mark_orphaned_runs_cancelled``, used below for that case.

    Returns:
        The created bench/dataset/target ids and the resulting run group id
        -- the run has already completed (or failed target-by-target; see
        ``WordBenchRunner.run``, which persists ``CellError`` rows rather
        than raising on an unreachable target) by the time this returns.

    Raises:
        RuntimeError: If the evaluation service is unavailable, or no
            target could be resolved (callers should have already checked
            ``provider_is_configured`` and hidden the offer in that case;
            this is a defensive re-check, not the primary gate). Also, with
            no ``client_factory``, when the llama.cpp endpoint is missing or
            refused (TASK-41524), before anything is written or sent.
        ValueError: Via ``storage.model_steering``, if the resolved target
            row's ``config`` is corrupt (both ``prefix`` and
            ``system_prompt`` set, or a non-mapping ``config``).
            ``resolve_sample_target`` REUSES an arbitrary existing
            ``llama_cpp`` ``eval_models`` row when one is already
            registered (see its own docstring) rather than always minting
            a fresh one, so this is reachable with a pre-existing corrupt
            row, not only through this function's own writes. NOT wrapped
            into a ``RuntimeError`` the way ``run_existing_bench`` wraps
            the equivalent case (task-1611) -- this function's only
            caller today (``evals_screen.py``'s sample-bench worker)
            already catches broad ``Exception`` around the whole call, so
            the un-wrapped type reaches the same user-facing toast either
            way.
        asyncio.CancelledError: If this coroutine itself is hard-cancelled
            (e.g. by Textual's ``exclusive=True`` worker mechanism) while
            ``runner.run`` is in flight. Re-raised after marking any
            already-created run rows for this bench ``"cancelled"`` (see
            ``_mark_orphaned_runs_cancelled``) -- never swallowed, since a
            caller (and Textual's own worker bookkeeping) needs to see the
            real cancellation.
    """
    db = view_model.db
    if db is None:
        raise RuntimeError("The evaluation service is unavailable.")

    # TASK-41524: resolved first, so an unusable endpoint writes nothing.
    factory = client_factory or _default_client_factory(app_config)
    # create=True: this IS the click path, the one place a real target row
    # may be persisted (see resolve_sample_target's own `create` docs --
    # the rail's render-time gate must never reach this).
    target_row = resolve_sample_target(view_model, app_config, create=True)
    if target_row is None:
        raise RuntimeError("No configured target is available for the sample bench.")

    dataset_id = db.create_dataset(
        name=_unique_name(SAMPLE_DATASET_NAME),
        format="custom",
        source_path=f"inline:{SAMPLE_DATASET_NAME}",
    )
    snippet_dicts = [
        {"id": str(uuid.uuid4()), "text": text, "group": group, "note": None}
        for text, group in SAMPLE_SNIPPETS
    ]
    import_snippets_into_dataset(db, dataset_id, snippet_dicts)

    prefix, system_prompt = model_steering(target_row)
    target = Target(
        id=target_row["id"],
        name=target_row["name"],
        provider=target_row["provider"],
        model_id=target_row["model_id"],
        prefix=prefix,
        system_prompt=system_prompt,
    )
    config = BenchConfig(
        name=_unique_name(SAMPLE_BENCH_NAME),
        prompt_mode="raw",
        top_k=SAMPLE_TOP_K,
        dataset_id=dataset_id,
        target_ids=(target.id,),
    )
    task_id = save_bench(db, config)

    snippets = [
        Snippet(id=s["id"], text=s["text"], group=s["group"]) for s in snippet_dicts
    ]
    runner = WordBenchRunner(db, factory, route_identity=safe_route(app_config))
    try:
        outcome = await runner.run(
            config,
            [target],
            snippets,
            task_id,
            progress=progress,
            cancel_token=cancel_token,
        )
    except asyncio.CancelledError:
        _mark_orphaned_runs_cancelled(db, task_id)
        raise

    return SampleBenchResult(
        task_id=task_id,
        dataset_id=dataset_id,
        target_id=target.id,
        run_group_id=outcome.group_id,
    )


@dataclass(frozen=True)
class RunBenchResult:
    """What running an existing bench produced."""

    task_id: str
    run_group_id: str


def _resolve_targets(db: EvalsDB, config: BenchConfig) -> list[Target]:
    """The bench's target columns, resolved from their ``eval_models`` rows.

    Uses the same lookup ``bench_editor.py``'s target table renders from
    (``db.get_model``) -- the row a deleted ``eval_models`` row leaves
    dangling there as ``"(deleted target <id>) — unresolvable"``. This
    function raises instead of rendering a placeholder: a run cannot
    proceed with a target it cannot resolve to real provider/model_id
    values.

    Each row's steering (``prefix``/``system_prompt``) is read via
    ``storage.model_steering`` -- see that function's docstring for the
    ``eval_models.config`` convention this relies on.

    Raises:
        RuntimeError: Naming the first ``target_id`` that no longer
            resolves to a live, non-deleted ``eval_models`` row.
        ValueError: Via ``storage.model_steering``, if a resolved row's
            stored ``config`` has both ``prefix`` and ``system_prompt``
            set -- a corrupt row this function does not attempt to repair.
    """
    targets: list[Target] = []
    for target_id in config.target_ids:
        model = db.get_model(target_id)
        if model is None:
            raise RuntimeError(
                f"Target {target_id!r} could not be resolved — its "
                "eval_models row is missing or was deleted."
            )
        prefix, system_prompt = model_steering(model)
        targets.append(
            Target(
                id=model["id"],
                name=model["name"],
                provider=model["provider"],
                model_id=model["model_id"],
                prefix=prefix,
                system_prompt=system_prompt,
            )
        )
    return targets


def _load_snippets(db: EvalsDB, dataset_id: str) -> list[Snippet]:
    """The bench's dataset snippets, via the same inline-storage reader
    ``snippet_editor.py``'s read path uses (``dataset_snippets``) rather
    than a second query against ``eval_datasets.metadata``.

    Raises:
        RuntimeError: If the dataset no longer exists, or exists but has
            no snippets to run against -- an empty grid is never a valid
            run.
    """
    dataset = db.get_dataset(dataset_id)
    if dataset is None:
        raise RuntimeError(f"Dataset {dataset_id!r} was not found.")
    raw_snippets = dataset_snippets(dataset)
    if not raw_snippets:
        name = dataset.get("name") or dataset_id
        raise RuntimeError(f"Dataset {name!r} has no snippets to run.")
    return [
        Snippet(
            id=str(snippet["id"]),
            text=str(snippet.get("text") or ""),
            group=snippet.get("group"),
            note=snippet.get("note"),
        )
        for snippet in raw_snippets
    ]


async def run_existing_bench(
    view_model: EvalsViewModel,
    app_config: Optional[Mapping[str, Any]],
    task_id: str,
    *,
    client_factory: Optional[Callable[[Target], CaptureClientLike]] = None,
    progress: Optional[ProgressFn] = None,
    cancel_token: Optional[CancelToken] = None,
) -> RunBenchResult:
    """Runs an already-saved bench -- the engine call behind the Run Bench
    button.

    Sibling of ``create_and_run_sample_bench``: that function creates a
    dataset, bench, and (if needed) target before running them; this one
    runs a bench that already exists (its dataset, target(s), and
    ``eval_tasks`` row were all created earlier, e.g. by a bench author
    using ``bench_editor.py``), resolving everything it needs from the
    database rather than building it fresh. Shares
    ``_default_client_factory`` and ``_mark_orphaned_runs_cancelled`` with
    that function, so both entry points behave identically in production
    and under a hard cancellation.

    Args:
        view_model: The screen's read side; ``view_model.db`` must be a
            real ``EvalsDB`` (callers should already know this from the
            screen being usable at all, but this function re-checks and
            raises rather than silently no-op-ing if called directly
            against a wiring-failed service).
        app_config: The app's loaded settings (``TldwCli.app_config``),
            read only for ``api_settings.llama_cpp`` when
            ``client_factory`` is not supplied.
        task_id: The bench's ``eval_tasks`` row id (``storage.save_bench``'s
            return value).
        client_factory: Overrides the real HTTP client -- tests inject a
            fake here, mirroring ``create_and_run_sample_bench``'s own
            parameter (and ``Tests/Evals/word_bench/test_runner.py``'s
            ``FakeClient`` convention) so this function never makes a real
            network call under test. ``None`` (the default, production
            path) builds a real ``WordBenchCaptureClient`` against the
            configured llama.cpp endpoint.
        progress: Forwarded verbatim to ``WordBenchRunner.run`` -- lets a
            caller drive a visible "N/M" running state.
        cancel_token: Forwarded verbatim to ``WordBenchRunner.run`` -- lets
            a caller request COOPERATIVE cancellation (checked once per
            cell; the runner itself then marks its rows ``"cancelled"`` and
            returns normally). A caller relying on a HARD cancellation
            instead (e.g. an exclusive Textual worker being superseded)
            should not expect this token to help -- see
            ``_mark_orphaned_runs_cancelled``, used below for that case,
            same as ``create_and_run_sample_bench``.

    Returns:
        The bench's task id and the resulting run group id -- the run has
        already completed (or failed target-by-target; see
        ``WordBenchRunner.run``, which persists ``CellError`` rows rather
        than raising on an unreachable target) by the time this returns.
        Each call creates a NEW run group: there is no cross-run cache, so
        re-running a bench after a failed attempt leaves the failed run
        group's rows untouched and produces a second, independent one.

    Raises:
        RuntimeError: If the evaluation service is unavailable, ``task_id``
            does not name an existing, readable bench, the bench has no
            targets configured (task-1482: a draft bench created via the
            rail's "+ New bench" starts with ``target_ids=()``), any of
            its targets no longer resolve to a live ``eval_models`` row,
            its dataset is missing or has no snippets, the llama.cpp
            endpoint is missing or refused (no ``client_factory``), a resolved target's
            stored steering is corrupt (task-1611: ``eval_models.config``
            sets both ``prefix`` and ``system_prompt`` -- see
            ``storage.model_steering``), or ``WordBenchRunner.run`` rejects
            the run because a target's steering does not match the bench's
            ``prompt_mode``. The latter two are plain ``ValueError``s at
            their source, re-raised here as a ``RuntimeError`` carrying the
            original message verbatim (naming the offending target/model
            id) so every failure this function can produce is the same
            exception type.
        asyncio.CancelledError: If this coroutine itself is hard-cancelled
            (e.g. by Textual's ``exclusive=True`` worker mechanism) while
            ``runner.run`` is in flight. Re-raised after marking any
            already-created run rows for this bench ``"cancelled"`` (see
            ``_mark_orphaned_runs_cancelled``) -- never swallowed, since a
            caller (and Textual's own worker bookkeeping) needs to see the
            real cancellation.
    """
    db = view_model.db
    if db is None:
        raise RuntimeError("The evaluation service is unavailable.")

    try:
        config = load_bench(db, task_id)
    except Exception as exc:
        # load_bench raises TypeError for a task_id with no matching row
        # (get_task returns None) and can raise KeyError for a task_id
        # that exists but isn't a word bench (its config_data lacks
        # prompt_mode/top_k) -- both are "this isn't a runnable bench",
        # collapsed here into one RuntimeError naming the id, mirroring
        # bench_editor.py's own broad `except Exception` around this same
        # call.
        raise RuntimeError(f"Bench {task_id!r} could not be read: {exc}") from exc

    if not config.target_ids:
        # task-1482 fix round 1: a draft bench created via the rail's
        # "+ New bench" (no targets wired on until the bench editor's
        # Task 6) must never reach `runner.run` with an empty target list
        # -- `create_run_group` loops over `targets`, so zero targets
        # silently produces a run group with ZERO `eval_runs` rows, which
        # then reads back as "this run could not be found" the moment
        # anything tries to select it. `_primary_action_state` already
        # blocks the button for this exact case, but this is the engine
        # seam itself: belt-and-suspenders for any other caller (a future
        # CLI/API entry point, a test driving this function directly)
        # that does not go through the UI gate.
        raise RuntimeError(f"Bench {config.name!r} has no targets to run.")

    try:
        # _resolve_targets can itself raise a bare ValueError (via
        # storage.model_steering, when a resolved target's stored config
        # sets both prefix and system_prompt), so it is inside this same
        # try/except ValueError alongside runner.run below -- both sources
        # get the identical RuntimeError treatment rather than one being
        # wrapped and the other leaking through unwrapped.
        targets = _resolve_targets(db, config)
        snippets = _load_snippets(db, config.dataset_id)

        factory = client_factory or _default_client_factory(app_config)
        runner = WordBenchRunner(db, factory, route_identity=safe_route(app_config))
        outcome = await runner.run(
            config,
            targets,
            snippets,
            task_id,
            progress=progress,
            cancel_token=cancel_token,
        )
    except asyncio.CancelledError:
        _mark_orphaned_runs_cancelled(db, task_id)
        raise
    except ValueError as exc:
        # WordBenchRunner.run raises a plain ValueError (naming the target
        # and the mode -- see its own docstring) when a resolved target's
        # steering does not match config.prompt_mode, and (via
        # storage.create_run_group) a second, different ValueError if
        # `targets` somehow carries a duplicate id. Every OTHER failure
        # this function can produce is already a RuntimeError (see the
        # docstring's own Raises section); re-raising this one as a
        # RuntimeError too, rather than letting the bare ValueError through,
        # means every caller of this function -- and the bench-run worker's
        # own `except Exception` toast in evals_screen.py -- only ever has
        # to reason about one exception shape from this seam.
        raise RuntimeError(str(exc)) from exc

    return RunBenchResult(task_id=task_id, run_group_id=outcome.group_id)
