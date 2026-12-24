"""Saved Kokoro voice mixes: file format, old-blend migration, resolution, picker choices.

Reads never write: the old ``{key: {voices: [[voice, weight]]}}`` file is converted in
memory the same way on every read, and only an explicit save writes the new format
(keeping the old entries verbatim under ``legacy_blends``). A file that can't be read
is never overwritten.
"""

import hashlib
import json
import re
import secrets
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from loguru import logger

from tldw_chatbook.TTS.kokoro_voice_mix import (
    MIX_ID_RE,
    MIX_NAME_MAX,
    STARTER_MIXES,
    STARTER_PREFIX,
    KokoroMixError,
    MixTerm,
    format_recipe,
    starter_by_id,
    validate_mix,
)
from tldw_chatbook.TTS.voice_blend_paths import (
    kokoro_ui_blend_file,
    write_kokoro_ui_blends,
    write_private_json,
)
from tldw_chatbook.Utils.input_validation import escape_markup

MIXES_FILE_FORMAT = "kokoro_voice_mixes"
MIXES_FILE_VERSION = 1
_MAX_FILE_BYTES = 1024 * 1024
_OWN_ID_RE = re.compile(r"^[0-9a-f]{12}$")
_BLEND_PREFIX = "blend:"
_UNTITLED = "Untitled blend"
_UNTITLED_MIX = "Untitled mix"


def _unreadable_message(error: str) -> str:
    return f"Kokoro voice mixes file can't be read: {error}"


class KokoroMixStoreError(RuntimeError):
    """The mixes file can't be saved (it was unreadable when loaded)."""


@dataclass(frozen=True)
class SavedMix:
    id: str
    name: str
    terms: tuple[MixTerm, ...]
    speed: float
    deleted: bool = False
    legacy_key: str | None = None

    @property
    def voice_id(self) -> str:
        return f"mix:{self.id}"

    @property
    def recipe(self) -> str:
        return format_recipe(self.terms)


@dataclass(frozen=True)
class MixStore:
    mixes: tuple[SavedMix, ...] = ()
    legacy_blends: Mapping[str, Any] | None = None
    error: str | None = None

    def active(self) -> tuple[SavedMix, ...]:
        return tuple(m for m in self.mixes if not m.deleted)

    def by_voice_id(self, voice_id: str) -> SavedMix | None:
        v = voice_id.lower()
        return next((m for m in self.mixes if m.voice_id == v), None)

    def by_legacy_key(self, key: str) -> SavedMix | None:
        """Find a migrated mix by old blend key: exact match first, then casefold."""
        exact = next((m for m in self.mixes if m.legacy_key == key), None)
        if exact is not None:
            return exact
        k = key.casefold()
        return next(
            (m for m in self.mixes if m.legacy_key is not None and m.legacy_key.casefold() == k),
            None,
        )


def new_mix_id() -> str:
    """Return a fresh saved-mix ID (12 lowercase hex characters)."""
    return secrets.token_hex(6)


def _fit_name(base: str, taken: set[str]) -> str:
    """First of base, "base (2)", ... whose casefold is not in ``taken``, within the cap."""
    n = 1
    while True:
        suffix = "" if n == 1 else f" ({n})"
        name = base[: MIX_NAME_MAX - len(suffix)].rstrip() + suffix
        if name.casefold() not in taken:
            return name
        n += 1


def unique_mix_name(store: MixStore, base: str) -> str:
    """Return the first of ``base``, ``"base (2)"``, ... unused by an active mix.

    Args:
        store: The store whose active mixes' names are taken.
        base: Wanted name; trimmed, and cut so the result fits the name cap.
            A blank base becomes "Untitled mix".

    Returns:
        A non-empty name no active mix uses (casefold).
    """
    return _fit_name(base.strip() or _UNTITLED_MIX, {m.name.casefold() for m in store.active()})


def _terms(voices: Any) -> tuple[MixTerm, ...]:
    return tuple(MixTerm(str(v), float(w)) for v, w in voices)


def _convert_legacy(raw: Mapping[str, Any]) -> tuple[SavedMix, ...]:
    mixes: list[SavedMix] = []
    taken: set[str] = set()
    for key, entry in raw.items():
        try:
            terms, speed = validate_mix(_terms(entry["voices"]), 1.0)
        except (KokoroMixError, TypeError, ValueError, OverflowError) as exc:
            logger.warning("Skipping old Kokoro blend {!r}: {}", key, exc)
            continue
        name = _fit_name(key.strip() or _UNTITLED, taken)
        taken.add(name.casefold())
        mixes.append(
            SavedMix(hashlib.sha1(key.encode()).hexdigest()[:12], name, terms, speed, legacy_key=key)
        )
    return tuple(mixes)


def _parse_v1(data: Mapping[str, Any]) -> MixStore:
    mixes = []
    if not isinstance(data["mixes"], list):
        raise ValueError("field 'mixes' is not a list")
    for m in data["mixes"]:
        if not isinstance(m, dict):
            raise ValueError("a mix entry is not an object")
        mix_id = str(m["id"]).lower()
        name = m["name"]
        legacy_key = m.get("legacy_key")
        deleted = m.get("deleted", False)
        if not _OWN_ID_RE.match(mix_id):
            raise ValueError(f"invalid mix id '{m['id']}'")
        if not isinstance(name, str) or not name.strip() or name != name.strip() or len(name) > MIX_NAME_MAX:
            raise ValueError(f"invalid mix name {name!r}")
        if legacy_key is not None and not isinstance(legacy_key, str):
            raise ValueError("legacy_key must be a string")
        if not isinstance(deleted, bool):
            raise ValueError("deleted must be true or false")
        terms, speed = validate_mix(
            tuple(MixTerm(str(v["id"]), float(v["weight"])) for v in m["voices"]), float(m["speed"])
        )
        mixes.append(
            SavedMix(
                mix_id, name, terms, speed, deleted, legacy_key,
            )
        )
    legacy = data.get("legacy_blends")
    return MixStore(tuple(mixes), legacy if isinstance(legacy, dict) else None)


def load_mix_store(path: Path | None = None) -> MixStore:
    """Read the mixes file (either format). Never writes.

    Args:
        path: File to read; ``None`` resolves the active profile's file on each call.

    Returns:
        The store. An unreadable file (bad JSON/shape, over 1 MiB, I/O error) gives an
        empty store with ``error`` set.
    """
    path = path or kokoro_ui_blend_file()
    try:
        if not path.exists():
            return MixStore()
        if path.stat().st_size > _MAX_FILE_BYTES:
            return MixStore(error="file exceeds the 1 MiB size limit")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("top level is not an object")
        if isinstance(data.get("format"), str):  # an old blend named "format" is a dict
            if data["format"] != MIXES_FILE_FORMAT or data.get("version") != MIXES_FILE_VERSION:
                raise ValueError("unknown format or version")
            return _parse_v1(data)
        if not all(isinstance(v, dict) and isinstance(v.get("voices"), list) for v in data.values()):
            raise ValueError("not a Kokoro blends file")
        return MixStore(_convert_legacy(data), data or None)
    except KeyError as exc:
        return MixStore(error=f"missing field {exc}")
    except (OSError, ValueError, TypeError, AttributeError, RecursionError, OverflowError) as exc:
        return MixStore(error=str(exc) or type(exc).__name__)


def save_mix_store(store: MixStore, path: Path | None = None) -> None:
    """Write the store in the v1 format (atomic, private).

    Args:
        store: Store to write, including any preserved ``legacy_blends``.
        path: Destination; ``None`` writes the active profile's file.

    Raises:
        KokoroMixStoreError: If the store was loaded from an unreadable file.
        PrivatePathError: If the destination can't be written safely.
    """
    if store.error:
        raise KokoroMixStoreError(_unreadable_message(store.error))
    payload: dict[str, Any] = {
        "format": MIXES_FILE_FORMAT,
        "version": MIXES_FILE_VERSION,
        "mixes": [
            {
                "id": m.id,
                "name": m.name,
                "speed": m.speed,
                "deleted": m.deleted,
                "voices": [{"id": t.voice_id, "weight": float(t.weight)} for t in m.terms],
                **({"legacy_key": m.legacy_key} if m.legacy_key is not None else {}),
            }
            for m in store.mixes
        ],
    }
    if store.legacy_blends is not None:
        payload["legacy_blends"] = store.legacy_blends
    if path is None:
        write_kokoro_ui_blends(payload)
    else:
        write_private_json(path, payload)


def upsert_mix(store: MixStore, mix: SavedMix) -> MixStore:
    """Add or replace a mix (matched by id) after validating it.

    A replacement without ``legacy_key`` keeps the stored mix's ``legacy_key``, so a
    renamed migrated mix still answers to its old ``blend:`` selection.

    Args:
        store: Store to update.
        mix: Mix to add or replace.

    Returns:
        A new store.

    Raises:
        KokoroMixError: If the id is not 12 lowercase hex characters, the voices or
            speed are invalid, the name is blank or over 80 characters, or an active
            mix already has the name (casefold).
    """
    if not _OWN_ID_RE.match(mix.id):
        raise KokoroMixError("Mix id must be 12 lowercase hex characters")
    terms, speed = validate_mix(mix.terms, mix.speed)
    name = mix.name.strip()
    if not name or len(name) > MIX_NAME_MAX:
        raise KokoroMixError(f"Mix name must be 1 to {MIX_NAME_MAX} characters")
    if not mix.deleted and any(
        m.id != mix.id and m.name.casefold() == name.casefold() for m in store.active()
    ):
        raise KokoroMixError(f"A mix named '{name}' already exists")
    mix = replace(mix, name=name, terms=terms, speed=speed)
    old = next((m for m in store.mixes if m.id == mix.id), None)
    if old is not None:
        if mix.legacy_key is None:
            mix = replace(mix, legacy_key=old.legacy_key)
        return replace(store, mixes=tuple(mix if m.id == mix.id else m for m in store.mixes))
    return replace(store, mixes=(*store.mixes, mix))


def soft_delete_mix(store: MixStore, mix_id: str) -> MixStore:
    """Mark a mix deleted. It leaves pickers but still resolves.

    Args:
        store: Store to update.
        mix_id: Bare mix id (without ``mix:``).

    Returns:
        A new store.
    """
    return replace(
        store, mixes=tuple(replace(m, deleted=True) if m.id == mix_id else m for m in store.mixes)
    )


def resolve_mix_voice(voice: str, store: MixStore | None = None) -> str:
    """Turn a ``mix:``/``blend:`` voice into a recipe string.

    Args:
        voice: ``mix:starter-<slug>``, ``mix:<id>`` or ``blend:<old key>``.
        store: Store to look in; ``None`` loads it (starters never read the file).

    Returns:
        The recipe, e.g. ``"af_nicole+af_aoede(0.2)"``.

    Raises:
        KokoroMixError: If the mix is not found, or the file can't be read.
    """
    voice = voice.strip()
    v = voice.lower()
    not_found = KokoroMixError(f"Voice mix not found: {voice}")
    if v.startswith(STARTER_PREFIX):
        starter = starter_by_id(v)
        if starter is None:
            raise not_found
        return starter.recipe
    is_blend = v.startswith(_BLEND_PREFIX)
    if not is_blend and not (v.startswith("mix:") and MIX_ID_RE.match(v)):
        raise not_found
    store = store if store is not None else load_mix_store()
    if store.error:
        raise KokoroMixError(_unreadable_message(store.error))
    found = store.by_legacy_key(voice[len(_BLEND_PREFIX):]) if is_blend else store.by_voice_id(v)
    if found is None:
        raise not_found
    return found.recipe


def kokoro_mix_choices(store: MixStore | None = None) -> list[tuple[str, str]]:
    """Starters then active saved mixes (by name) as ``(label, voice_id)``.

    Args:
        store: Store to list; ``None`` loads it.

    Returns:
        Picker entries; saved-mix labels are markup-escaped.
    """
    store = store if store is not None else load_mix_store()
    out = [(f"{s.name} · starter", f"{STARTER_PREFIX}{s.slug}") for s in STARTER_MIXES]
    saved = sorted(store.active(), key=lambda m: m.name.casefold())
    return out + [(f"{escape_markup(m.name)} · mix", m.voice_id) for m in saved]


def legacy_blend_selection(voice: object, store: MixStore | None = None) -> object:
    """Map a stored ``blend:<key>`` selection to its migrated ``mix:<id>``.

    Args:
        voice: Any stored voice value.
        store: Store to look in; ``None`` loads it (only for ``blend:`` values).

    Returns:
        The ``mix:<id>``, or ``voice`` unchanged if it isn't a known blend.
    """
    if not (isinstance(voice, str) and voice.strip().lower().startswith(_BLEND_PREFIX)):
        return voice
    store = store if store is not None else load_mix_store()
    found = store.by_legacy_key(voice.strip()[len(_BLEND_PREFIX):])
    return found.voice_id if found else voice
