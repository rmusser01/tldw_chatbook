"""Setup's entry decisions: the [first_run] flags, the resumable draft, and
the predicates that choose the startup action.

Pure transforms over the in-memory app config; no Textual and no I/O
(TASK-34100.20, the setup core of ADR-217). The draft is a bounded,
non-secret checkpoint of the wizard's per-step values, kept in
``[first_run]`` so setup can resume. ``UI/Wizards/setup_entry.py`` opens the
wizard; this module only decides whether and how setup is offered.
``tldw_chatbook.UI.Wizards.first_run_setup_state`` re-exports every name here
for its older importers.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from tldw_chatbook.Setup.tracks import (
    STEP_APPEARANCE,
    STEP_MODEL,
    STEP_NOTES,
    STEP_PROTECT,
    STEP_PROVIDER,
    STEP_RAG,
    STEP_SPEECH,
    STEP_SUMMARY,
    STEP_TOOLS,
    STEP_VOICE,
    STEP_WELCOME,
    TRACK_FULL,
    TRACK_QUICK,
    active_step_ids,
)

WIZARD_STATE_SECTION = "first_run"
SETUP_STARTED_KEY = "setup_started"
SETUP_COMPLETED_KEY = "setup_completed"
SETUP_DRAFT_VERSION = 1

DRAFT_VERSION_KEY = "draft_version"
DRAFT_TRACK_KEY = "draft_track"
DRAFT_ACTIVE_STEP_KEY = "active_step_id"
DRAFT_VALUES_KEY = "draft_values"
DRAFT_RESUME_ATTEMPTED_KEY = "resume_attempted"
SETUP_DRAFT_KEYS = (
    DRAFT_VERSION_KEY,
    DRAFT_TRACK_KEY,
    DRAFT_ACTIVE_STEP_KEY,
    DRAFT_VALUES_KEY,
    DRAFT_RESUME_ATTEMPTED_KEY,
)

_MAX_SETUP_DRAFT_FIELDS = 64
_MAX_SETUP_DRAFT_BYTES = 16 * 1024
_SECRET_FIELD_TOKENS = ("api_key", "credential", "password", "token", "secret")


def coerce_wizard_flag(raw: Any) -> bool:
    """Tolerantly parse a persisted wizard flag.

    Args:
        raw: Whatever the TOML loader produced for the key.

    Returns:
        True only for bool True, int 1, or the string "true" (case-insensitive).
    """
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int):
        return raw == 1
    if isinstance(raw, str):
        return raw.strip().lower() == "true"
    return False


#: How a provider became usable: its own stored key, an exported variable, or
#: (keyless providers only) an endpoint the user set up.
ProviderUse = Literal["stored", "environment", "endpoint"]


def _keyless_endpoint_is_the_users(
    app_config: Mapping[str, object], table_name: str, provider_key: str
) -> bool:
    """Whether a keyless provider's endpoint is the user's, not the template's.

    The any-provider question's keyless rule (the boot offer and the env-key
    notice). Reuses the two decisions dev already makes, so no second
    template rule exists: setup provenance, and the template-sample marker,
    which counts only while the table still holds the sample's values (owner
    ruling 2026-11-05, "Values decide").

    Provenance counts only as the explicit ``[provider_setup]
    confirmed.<key>`` record every provider save writes (setup, Settings,
    Console's Get started card). ``provider_setup_is_explicitly_configured``
    falls back to a value-vs-template comparison when the table is absent;
    that fallback is not consulted here, because an older template's own
    example address (llama.cpp's ``http://localhost:8080/completion``, which
    no migration rewrites) differs from today's template and would skip the
    offer (review r2, g08-r2-02). Such a profile is offered setup once, as
    dev offered it: the offer is conservative. The Summary's one-provider
    question does not use this rule (see ``has_usable_chat_provider``).
    """
    from tldw_chatbook.Chat.console_session_settings import (
        provider_holds_template_sample_values,
        provider_is_template_sample,
    )
    from tldw_chatbook.Chat.provider_setup_persistence import (
        provider_setup_is_explicitly_configured,
    )

    if not isinstance(app_config.get("provider_setup"), Mapping):
        return False  # no provenance record: never the legacy fallback
    try:
        if not provider_setup_is_explicitly_configured(app_config, table_name):
            return False
    except ValueError:  # a table persistence does not own: never the user's setup
        return False
    return not (
        provider_is_template_sample(app_config, provider_key)
        and provider_holds_template_sample_values(app_config, provider_key)
    )


def _chat_provider_use(
    app_config: Mapping[str, object],
    table_name: object,
    settings: object,
    environ: Mapping[str, str],
) -> tuple[ProviderUse, str | None] | None:
    """How one ``[api_settings.*]`` table makes its provider usable, if it does.

    Returns:
        ``(use, env_var)``, where ``env_var`` names the exported variable for
        an ``"environment"`` use and is None otherwise; None when the table
        does not make its provider usable.
    """
    if not isinstance(table_name, str) or not isinstance(settings, Mapping):
        return None
    from tldw_chatbook.Chat.provider_readiness import (
        provider_config_key,
        resolve_provider_credential,
    )
    from tldw_chatbook.provider_registry import KEYLESS_PROVIDER_KEYS

    provider_key = provider_config_key(table_name)
    credential, source, env_var = resolve_provider_credential(
        provider_key, settings, environ=environ
    )
    if credential is not None:
        if source is not None and source.startswith("env:"):
            return "environment", env_var
        return "stored", None
    if provider_key in KEYLESS_PROVIDER_KEYS and _keyless_endpoint_is_the_users(
        app_config, table_name, provider_key
    ):
        return "endpoint", None
    return None


def _chat_provider_uses(
    app_config: Mapping[str, object],
    environ: Mapping[str, str],
    provider: str | None = None,
) -> list[tuple[ProviderUse, str | None]]:
    """The per-table answers: how each usable table makes its provider usable.

    With ``provider`` (a keyed provider: ``has_usable_chat_provider`` asks
    readiness itself about a keyless one), only the first
    ``[api_settings.*]`` table whose ``provider_config_key`` equals that
    provider's is read, and its key is resolved with
    ``resolve_provider_credential``. That matches Console readiness
    (``get_provider_readiness``) for most keyed providers and is looser for
    six (code review, item 4; TASK-34100.20.3):

    - moonshot and zai: readiness requires the exact canonical table, treats
      a duplicate normalised spelling as invalid, and re-resolves the key
      through the provider's send resolver;
    - qwencloud: readiness merges an alias table under the canonical one;
    - azure, cloudflare and databricks: readiness also requires a base URL,
      so a key with none is usable here but not ready there.

    Dev's predicates were the same or looser, and setup asks for those
    three's URL above the key.
    """
    api_settings = app_config.get("api_settings")
    if not isinstance(api_settings, Mapping):
        return []
    if provider is None:
        tables = list(api_settings.items())
    else:
        from tldw_chatbook.Chat.provider_readiness import provider_config_key

        wanted = provider_config_key(provider) if isinstance(provider, str) else ""
        tables = [
            (name, settings)
            for name, settings in api_settings.items()
            if wanted and isinstance(name, str) and provider_config_key(name) == wanted
        ][:1]
    uses = (
        _chat_provider_use(app_config, name, settings, environ)
        for name, settings in tables
    )
    return [use for use in uses if use is not None]


def _keyless_provider_is_ready(
    app_config: Mapping[str, object], provider: str, environ: Mapping[str, str]
) -> bool | None:
    """Console readiness's own verdict for a keyless provider, else None.

    Calls ``get_provider_readiness``, the function Console asks, so the
    Summary and Console cannot drift. "Keyless" is readiness's own test
    (``provider_config_key(provider)`` in ``KEYLESS_PROVIDER_KEYS``, its
    ``_requires_api_key``), checked first so a keyed provider never reaches
    readiness here: Anthropic's subscription check reads a credential file,
    and this module does no I/O. For a keyless provider readiness reads only
    the config and the environment: ready unless its stored key is still
    encrypted or its settings are invalid, whatever the endpoint or the
    provenance record says.
    """
    from tldw_chatbook.Chat.provider_readiness import (
        get_provider_readiness,
        provider_config_key,
    )
    from tldw_chatbook.provider_registry import KEYLESS_PROVIDER_KEYS

    if provider_config_key(provider) not in KEYLESS_PROVIDER_KEYS:
        return None
    return get_provider_readiness(provider, app_config, environ=environ).ready is True


def has_usable_chat_provider(
    app_config: Mapping[str, object],
    environ: Mapping[str, str],
    *,
    provider: str | None = None,
) -> bool:
    """Whether a chat provider is usable (spec D7, §4.2).

    The one setup entry predicate. The boot offer (and, later, the
    dashboard-or-corridor choice) asks whether ANY provider is usable. The
    Summary step's Provider and Default model rows ask it about
    ``[chat_defaults]``' provider only (``provider=``), because those rows
    name that provider and Start chatting opens Console on it: a saved
    llama.cpp server must never tick the template's keyless OpenAI default
    (task-2724/TASK-1504, review r2 g08-r2-01).

    The two questions decide keyless providers differently on purpose:

    - Any provider (the offer is conservative): a provider counts when its
      credential resolves through the runtime's own resolver
      (``provider_readiness.resolve_provider_credential``: it honours
      ``credential_source`` and the provider's default variable name, and
      refuses placeholders and ``enc:`` ciphertext), or when it is keyless
      and its endpoint is the user's: the explicit ``[provider_setup]
      confirmed.<key>`` record says the user saved it, and it is not a
      template sample still holding the sample's values. Template values
      never count here. Every profile carries the template's
      ``[api_settings.*]`` tables, with about a dozen local endpoints and a
      placeholder Google key; counting those made a fresh install look
      configured, so the wizard was never offered (UAT incident behind the
      old ``any_provider_configured``), and an old template's address never
      skips the offer.
    - One provider (the Summary mirrors readiness): a keyless provider's
      answer is Console readiness's own verdict for it
      (``_keyless_provider_is_ready`` calls ``get_provider_readiness``), with
      no provenance or template rule of its own, so the Summary equals what
      Console will say (code review, items 1 and 1b). A keyed provider's
      answer is its credential, resolved as above; that is looser than
      readiness for six providers, which ``_chat_provider_uses`` lists.

    Walks the NESTED ``api_settings`` dict; do not use
    ``config.get_detected_api_providers()``, which matches
    ``"api_settings.<p>"`` as a top-level key and always returns [].

    Args:
        app_config: The live app configuration.
        environ: The environment the runtime resolves variables from.
        provider: Ask about this provider only (a key or display name, as
            ``[chat_defaults] provider`` spells it); None asks about any.

    Returns:
        True when any provider (or the named one) is usable.
    """
    if isinstance(provider, str):
        ready = _keyless_provider_is_ready(app_config, provider, environ)
        if ready is not None:
            return ready
    return bool(_chat_provider_uses(app_config, environ, provider))


def _wizard_flag(app_config: Mapping[str, object], key: str) -> bool:
    section = app_config.get(WIZARD_STATE_SECTION)
    if not isinstance(section, Mapping):
        return False
    return coerce_wizard_flag(section.get(key))


def should_offer_wizard(
    app_config: Mapping[str, object], environ: Mapping[str, str]
) -> bool:
    """Auto-offer once: no wizard state keys AND nothing configured."""
    if _wizard_flag(app_config, SETUP_STARTED_KEY):
        return False
    if _wizard_flag(app_config, SETUP_COMPLETED_KEY):
        return False
    return not has_usable_chat_provider(app_config, environ)


#: TASK-21147 (UAT E-1): one-time acknowledgement flag for env-key installs.
ENV_KEY_NOTICE_KEY = "env_key_notice_shown"


def env_keys_that_silenced_first_run(
    app_config: Mapping[str, object], environ: Mapping[str, str]
) -> tuple[str, ...]:
    """Env var names whose keys made a fresh install skip the wizard offer.

    TASK-21147 (UAT E-1): with a provider env var exported — the standard
    developer pattern — a fresh install boots straight to Console with no
    acknowledgement at all: no mention the key was found, no hint the
    setup wizard (voice, tools, key encryption) exists. This names the
    vars so the app can say so exactly once.

    TASK-34100.20: it reads providers exactly as ``has_usable_chat_provider``
    (the offer gate) does, so it names only variables a provider actually
    resolves, its default variable name included.

    Returns:
        The env var names (deduplicated, config order) to mention, or ()
        when no notice is due: setup was started/completed, the notice was
        already shown, something other than an exported variable made a
        provider usable (a stored key or a saved keyless endpoint: that user
        actively configured the app), or no env credential is present.
    """
    if _wizard_flag(app_config, SETUP_STARTED_KEY):
        return ()
    if _wizard_flag(app_config, SETUP_COMPLETED_KEY):
        return ()
    if _wizard_flag(app_config, ENV_KEY_NOTICE_KEY):
        return ()
    names: list[str] = []
    for use, env_var in _chat_provider_uses(app_config, environ):
        if use != "environment" or env_var is None:
            return ()
        names.append(env_var)
    return tuple(dict.fromkeys(names))


def should_show_resume_toast(
    app_config: Mapping[str, object], environ: Mapping[str, str]
) -> bool:
    """Started but never finished: point at Settings, never re-push."""
    return _wizard_flag(app_config, SETUP_STARTED_KEY) and not _wizard_flag(
        app_config, SETUP_COMPLETED_KEY
    )


_SETUP_DRAFT_FIELD_TYPES: Mapping[str, Mapping[str, type]] = {
    STEP_WELCOME: {"track": str},
    STEP_PROVIDER: {"provider_key": str, "provider_value": str},
    STEP_MODEL: {"model_id": str},
    STEP_VOICE: {
        "endpoint": str,
        "authentication_mode": str,
        "model_id": str,
        "voice_id": str,
        "response_format": str,
        "speed": float,
        "sample_text": str,
        "use_as_default": bool,
        "preset": str,
    },
    STEP_RAG: {"auto_retrieve": bool},
    STEP_SPEECH: {},
    STEP_TOOLS: {},
    STEP_APPEARANCE: {
        "theme": str,
        "startup": str,
        "reduce_motion": bool,
        "ascii_glyphs": bool,
    },
    STEP_PROTECT: {"encryption_enabled": bool},
    STEP_SUMMARY: {},
}


#: TASK-34100.13: steps that left the tracks, mapped to the step a draft
#: saved at them resumes on. Their values are dropped, not rejected, so an
#: upgrade mid-setup keeps every other choice.
_RETIRED_DRAFT_STEPS: Mapping[str, str] = {STEP_NOTES: STEP_APPEARANCE}

#: TASK-34100.13: draft fields whose control left a step (the RAG step's
#: embedding-model picker, the Appearance step's splash-card gallery).
_RETIRED_DRAFT_FIELDS: Mapping[str, frozenset[str]] = {
    STEP_RAG: frozenset({"embedding_model"}),
    STEP_APPEARANCE: frozenset({"splash_card"}),
}


def _without_retired_draft_parts(
    active_step_id: object, values: object
) -> tuple[object, object]:
    """Map a retired active step forward and drop retired steps and fields."""
    if isinstance(active_step_id, str):
        active_step_id = _RETIRED_DRAFT_STEPS.get(active_step_id, active_step_id)
    if not isinstance(values, Mapping):
        return active_step_id, values
    cleaned: dict[object, object] = {}
    for step_id, step_values in values.items():
        if step_id in _RETIRED_DRAFT_STEPS:
            continue
        retired = _RETIRED_DRAFT_FIELDS.get(step_id) if isinstance(step_id, str) else None
        if retired and isinstance(step_values, Mapping):
            step_values = {
                name: value for name, value in step_values.items() if name not in retired
            }
        cleaned[step_id] = step_values
    return active_step_id, cleaned


@dataclass(frozen=True, slots=True)
class SetupDraft:
    """Bounded, non-secret checkpoint for resuming first-run setup."""

    version: int
    track: str
    active_step_id: str
    values: Mapping[str, Mapping[str, object]]
    resume_attempted: bool = False


def _normalized_field_name(name: object) -> str:
    if not isinstance(name, str):
        return ""
    with_word_boundaries = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return re.sub(r"[^a-z0-9]+", "_", with_word_boundaries.casefold()).strip("_")


def _contains_secret_field_name(name: object) -> bool:
    normalized = _normalized_field_name(name)
    return any(token in normalized for token in _SECRET_FIELD_TOKENS)


def _canonical_setup_draft_size(payload: Mapping[str, object]) -> int | None:
    try:
        serialized = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError):
        return None
    return len(serialized.encode("utf-8"))


def _mapping_contains_secret_key(value: object, seen: set[int] | None = None) -> bool:
    """Inspect nested mapping keys before applying the scalar allowlist."""

    if not isinstance(value, Mapping):
        return False
    if seen is None:
        seen = set()
    identity = id(value)
    if identity in seen:
        return False
    seen.add(identity)
    for key, nested_value in value.items():
        if _contains_secret_field_name(key):
            return True
        if _mapping_contains_secret_key(nested_value, seen):
            return True
    return False


def _validated_setup_draft(
    *,
    version: object,
    track: object,
    active_step_id: object,
    values: object,
    resume_attempted: object,
) -> SetupDraft | None:
    if type(version) is not int or version != SETUP_DRAFT_VERSION:
        return None
    if track not in (TRACK_QUICK, TRACK_FULL):
        return None
    active_step_id, values = _without_retired_draft_parts(active_step_id, values)
    if not isinstance(active_step_id, str):
        return None
    allowed_steps = active_step_ids(str(track), key_entered=True)
    if active_step_id not in allowed_steps:
        return None
    if not isinstance(resume_attempted, bool) or not isinstance(values, Mapping):
        return None

    field_count = 0
    clean_values: dict[str, dict[str, object]] = {}
    for step_id, step_values in values.items():
        if not isinstance(step_id, str) or step_id not in _SETUP_DRAFT_FIELD_TYPES:
            return None
        if step_id not in allowed_steps or not isinstance(step_values, Mapping):
            return None
        allowed_fields = _SETUP_DRAFT_FIELD_TYPES[step_id]
        clean_step: dict[str, object] = {}
        for field_name, value in step_values.items():
            field_count += 1
            if field_count > _MAX_SETUP_DRAFT_FIELDS:
                return None
            if _contains_secret_field_name(field_name):
                return None
            if not isinstance(field_name, str) or field_name not in allowed_fields:
                return None
            if _mapping_contains_secret_key(value):
                return None
            expected_type = allowed_fields[field_name]
            if expected_type is bool:
                if not isinstance(value, bool):
                    return None
            elif not isinstance(value, expected_type) or isinstance(value, bool):
                return None
            if isinstance(value, float) and not math.isfinite(value):
                return None
            clean_step[field_name] = value
        clean_values[step_id] = clean_step

    payload = {
        DRAFT_VERSION_KEY: version,
        DRAFT_TRACK_KEY: track,
        DRAFT_ACTIVE_STEP_KEY: active_step_id,
        DRAFT_VALUES_KEY: clean_values,
        DRAFT_RESUME_ATTEMPTED_KEY: resume_attempted,
    }
    size = _canonical_setup_draft_size(payload)
    if size is None or size > _MAX_SETUP_DRAFT_BYTES:
        return None
    welcome_values = clean_values.get(STEP_WELCOME)
    if welcome_values is not None and welcome_values.get("track") != track:
        return None
    return SetupDraft(
        version=version,
        track=str(track),
        active_step_id=active_step_id,
        values=clean_values,
        resume_attempted=resume_attempted,
    )


def read_setup_draft(app_config: Mapping[str, object]) -> SetupDraft | None:
    """Parse a setup checkpoint defensively; malformed drafts fail closed."""

    try:
        first_run = app_config.get(WIZARD_STATE_SECTION)
        if not isinstance(first_run, Mapping):
            return None
        return _validated_setup_draft(
            version=first_run.get(DRAFT_VERSION_KEY),
            track=first_run.get(DRAFT_TRACK_KEY),
            active_step_id=first_run.get(DRAFT_ACTIVE_STEP_KEY),
            values=first_run.get(DRAFT_VALUES_KEY),
            resume_attempted=first_run.get(DRAFT_RESUME_ATTEMPTED_KEY, False),
        )
    except Exception:
        return None


def setup_draft_checkpoint(
    *,
    track: str,
    active_step_id: str,
    values: Mapping[str, Mapping[str, object]],
    resume_attempted: bool = False,
) -> SetupDraft:
    """Select allowlisted checkpoint fields from completed wizard-step data."""

    clean_values: dict[str, dict[str, object]] = {}
    allowed_steps = set(active_step_ids(track, key_entered=True))
    for step_id, allowed_fields in _SETUP_DRAFT_FIELD_TYPES.items():
        if step_id not in allowed_steps:
            continue
        raw_step = values.get(step_id)
        if not isinstance(raw_step, Mapping):
            continue
        clean_step: dict[str, object] = {}
        for field_name, expected_type in allowed_fields.items():
            value = raw_step.get(field_name)
            if expected_type is bool:
                valid = isinstance(value, bool)
            else:
                valid = isinstance(value, expected_type) and not isinstance(value, bool)
            if valid:
                clean_step[field_name] = value
        if clean_step:
            clean_values[step_id] = clean_step

    draft = _validated_setup_draft(
        version=SETUP_DRAFT_VERSION,
        track=track,
        active_step_id=active_step_id,
        values=clean_values,
        resume_attempted=resume_attempted,
    )
    if draft is None:
        raise ValueError("setup draft checkpoint is invalid")
    return draft


def build_setup_draft_mutation(
    draft: SetupDraft | None,
) -> tuple[dict[str, dict[str, object]], dict[str, tuple[str, ...]]]:
    """Build the isolated first-run set/delete mutation for a checkpoint."""

    if draft is None:
        return {}, {WIZARD_STATE_SECTION: SETUP_DRAFT_KEYS}
    if type(draft) is not SetupDraft:
        raise TypeError("setup draft mutation requires SetupDraft")
    validated = _validated_setup_draft(
        version=draft.version,
        track=draft.track,
        active_step_id=draft.active_step_id,
        values=draft.values,
        resume_attempted=draft.resume_attempted,
    )
    if validated is None:
        raise ValueError("setup draft is invalid")
    return {
        WIZARD_STATE_SECTION: {
            DRAFT_VERSION_KEY: validated.version,
            DRAFT_TRACK_KEY: validated.track,
            DRAFT_ACTIVE_STEP_KEY: validated.active_step_id,
            DRAFT_VALUES_KEY: {
                key: dict(value) for key, value in validated.values.items()
            },
            DRAFT_RESUME_ATTEMPTED_KEY: validated.resume_attempted,
        }
    }, {}


def setup_recovery_action(
    app_config: Mapping[str, object], environ: Mapping[str, str]
) -> Literal["offer", "prompt", "home", "none"]:
    """Choose the single startup action for setup or recovery."""

    if should_offer_wizard(app_config, environ):
        return "offer"
    if _wizard_flag(app_config, SETUP_COMPLETED_KEY):
        return "none"
    if not _wizard_flag(app_config, SETUP_STARTED_KEY):
        return "none"
    draft = read_setup_draft(app_config)
    if draft is None:
        return "none"
    return "home" if draft.resume_attempted else "prompt"
