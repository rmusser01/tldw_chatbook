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


def _is_real_provider_api_key(value: Any) -> bool:
    """Return the shared canonical provider-credential validity decision."""
    from tldw_chatbook.config import is_valid_provider_api_key

    return is_valid_provider_api_key(value)


def any_provider_configured(
    app_config: Mapping[str, object], environ: Mapping[str, str]
) -> bool:
    """Return True when any provider has a real, user-supplied credential.

    Walks the NESTED ``app_config["api_settings"]`` dict. Do not replace this
    with config.get_detected_api_providers(): that helper matches
    "api_settings.<p>" as a top-level key and always returns [].

    Deliberately does NOT check endpoint-URL keys (api_url, api_base_url,
    etc.). UAT incident: the shipped config.toml template (config.py's
    CONFIG_TOML_CONTENT) pre-populates roughly a dozen [api_settings.*]
    blocks with default local-server endpoint URLs -- llama.cpp
    http://localhost:8080, Ollama, vLLM, the HuggingFace router, and more --
    on EVERY fresh install, none of them entered by the user. Counting those
    template defaults as "configured" made a truly fresh install
    indistinguishable from an already-configured one, so the wizard never
    auto-offered in the real app (confirmed live via tmux UAT; every
    existing unit test used a synthetic config and missed it because none
    reproduced the template's baked-in endpoint defaults).

    Consequence accepted deliberately: a user who has hand-configured a
    local endpoint only (no API key at all) will still get exactly ONE
    auto-offer of the wizard. Skipping it persists ``setup_completed``, so
    it never re-offers -- the same one-time-then-never-again behavior the
    upgrader path already relies on.
    """
    api_settings = app_config.get("api_settings")
    if not isinstance(api_settings, Mapping):
        return False
    for settings in api_settings.values():
        if not isinstance(settings, Mapping):
            continue
        if _is_real_provider_api_key(settings.get("api_key")):
            return True
        env_var = settings.get("api_key_env_var")
        if (
            isinstance(env_var, str)
            and env_var.strip()
            and _is_real_provider_api_key(environ.get(env_var.strip()))
        ):
            return True
    return False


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
    return not any_provider_configured(app_config, environ)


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

    Returns:
        The env var names (deduplicated, config order) to mention, or ()
        when no notice is due: setup was started/completed, the notice was
        already shown, an INLINE config key exists (that user actively
        configured the app), or no env credential is present.
    """
    if _wizard_flag(app_config, SETUP_STARTED_KEY):
        return ()
    if _wizard_flag(app_config, SETUP_COMPLETED_KEY):
        return ()
    if _wizard_flag(app_config, ENV_KEY_NOTICE_KEY):
        return ()
    api_settings = app_config.get("api_settings")
    if not isinstance(api_settings, Mapping):
        return ()
    names: list[str] = []
    for settings in api_settings.values():
        if not isinstance(settings, Mapping):
            continue
        if _is_real_provider_api_key(settings.get("api_key")):
            return ()
        env_var = settings.get("api_key_env_var")
        if (
            isinstance(env_var, str)
            and env_var.strip()
            and _is_real_provider_api_key(environ.get(env_var.strip()))
        ):
            names.append(env_var.strip())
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
