"""Edit linked slide media within a single version of a saved Studio deck."""

from __future__ import annotations

import json

from ..Sync_Interop.research_studio_deck import (
    DeckAssets,
    MAX_IMAGES_PER_SLIDE,
    asset_bytes,
    media_extension,
    media_mime,
)
from ..Utils.path_validation import validate_filename
from ..Workspaces.research_studio import ResearchStudioStore, StudioArtifact


def _at(items: list, index: int) -> dict:
    if type(index) is not int or not 0 <= index < len(items):
        raise ValueError("Choose a slide or media entry in this presentation")
    return items[index]


def _links(slide: dict) -> list[dict]:
    meta = slide.get("metadata", {})
    images = meta.get("images", [])
    audio = meta.get("studio", {}).get("audio")
    return [*images, audio] if audio else images


def _remaining(deck: dict) -> DeckAssets:
    """Retire deleted bytes only when no other slide still references them."""
    original = deck.pop("assets", {})
    return DeckAssets(
        existing={
            link["asset_ref"]: original[link["asset_ref"]]
            for slide in deck["slides"]
            for link in _links(slide)
        }
    )


class DeckMedia:
    """A version-pinned view. All indexes are zero based and images precede narration."""

    def __init__(
        self, store: ResearchStudioStore, workspace_id: str, saved: StudioArtifact
    ) -> None:
        if (
            saved.workspace_id != workspace_id
            or saved.artifact_type != "slides"
            or not saved.file
            or saved.file["mime_type"] != "application/json"
        ):
            raise ValueError("Choose a saved Studio JSON presentation")
        self._store = store
        self._workspace_id = workspace_id
        self._saved = saved
        self._name = saved.file["display_name"]

    def _open(self) -> dict:
        # read_file verifies the entire file, including its links and asset digests.
        data = self._store.read_file(
            self._workspace_id, self._saved.id, expected_version=self._saved.version
        )
        return json.loads(data)

    def _save(self, deck: dict, assets: DeckAssets) -> StudioArtifact:
        return self._store.update(
            self._workspace_id,
            self._saved.id,
            expected_version=self._saved.version,
            file_name=self._name,
            file_bytes=assets.encode(deck),
        )

    def slides(self) -> list[dict]:
        """List slide titles and safe local export names without exposing encoded bytes."""
        deck = self._open()
        result = []
        for number, slide in enumerate(deck["slides"], 1):
            media = []
            for index, link in enumerate(_links(slide)):
                mime = deck["assets"][link["asset_ref"]]["mime"]
                kind = mime.split("/")[0]
                slot = f"image-{index + 1}" if kind == "image" else "audio"
                name = f"slide-{number}-{slot}.{media_extension(mime)}"
                media.append({"name": name, "kind": kind, "index": index})
            result.append(
                {"title": slide.get("title") or f"Slide {number}", "media": media}
            )
        return result

    def read(self, slide: int, index: int) -> bytes:
        """Read an original offline, checking that the displayed version is still current."""
        deck = self._open()
        ref = _at(_links(_at(deck["slides"], slide)), index)["asset_ref"]
        return asset_bytes(ref, deck["assets"][ref])

    def link(self, slide: int, *, file_name: str, file_bytes: bytes) -> StudioArtifact:
        """Append an image or replace just the narration on one slide."""
        mime = media_mime(validate_filename(file_name))
        deck = self._open()
        meta = _at(deck["slides"], slide).setdefault("metadata", {})
        if mime.startswith("audio/"):
            studio = meta.setdefault("studio", {})
            studio.pop("audio", None)
            assets = _remaining(deck)
            studio["audio"] = {"asset_ref": assets.add(mime, file_bytes)}
        else:
            images = meta.setdefault("images", [])
            if len(images) >= MAX_IMAGES_PER_SLIDE:
                raise ValueError("This slide already has ten images")
            assets = _remaining(deck)
            images.append({"asset_ref": assets.add(mime, file_bytes)})
        return self._save(deck, assets)

    def remove(self, slide: int, index: int) -> StudioArtifact:
        """Unlink one entry while preserving slide order, timing and all other media."""
        deck = self._open()
        item = _at(deck["slides"], slide)
        _at(_links(item), index)
        meta = item["metadata"]
        if index < len(meta.get("images", [])):
            del meta["images"][index]
            if not meta["images"]:
                del meta["images"]
        else:
            del meta["studio"]["audio"]
            if not meta["studio"]:
                del meta["studio"]
        if not meta:
            del item["metadata"]
        return self._save(deck, _remaining(deck))
