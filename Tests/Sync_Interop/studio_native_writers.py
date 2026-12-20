"""Seed the disposable companion through its specialist owners, without model calls.

Run only in the paired test's isolated server interpreter, after home startup.
"""

import asyncio
import hashlib
import json
import os
import subprocess  # nosec B404
from pathlib import Path


def write_studio_files(
    storage: Path,
    python: Path,
    env: dict,
    workspace: str,
    source: dict,
    drafts: dict,
    originals: dict,
) -> dict:
    """Use only the isolated server's snapshot, environment and data directories."""
    for kind, (_, data) in originals.items():
        (storage / kind).write_bytes(data)
    (storage / "studio-drafts.json").write_text(
        json.dumps(dict(workspace=workspace, source=source, drafts=drafts))
    )
    runtime = storage / "source"
    paths = os.pathsep.join(
        (str(runtime), str(runtime / "packages/tldw_profile_core/src"))
    )
    with (storage / "writers.log").open("w") as output:
        subprocess.run(  # nosec B603
            [str(python), "-B", str(Path(__file__).resolve())],
            cwd=storage,
            env={
                **env,
                "HOME": str(storage),
                "PYTHON_KEYRING_BACKEND": "keyring.backends.null.Keyring",
                "PYTHONPATH": paths,
            },
            check=True,
            stdout=output,
            stderr=output,
            timeout=120,
        )
    return json.loads((storage / "studio-ready.json").read_text())


async def _register_audio(owner: int, wav: bytes) -> dict:
    from tldw_Server_API.app.services.storage_quota_service import get_storage_service

    service = await get_storage_service()
    return await service.register_generated_file(
        user_id=owner,
        filename="talk.wav",
        storage_path="tts_audio/talk.wav",
        file_category="tts_audio",
        source_feature="tts",
        file_size_bytes=len(wav),
        mime_type="audio/wav",
        checksum=hashlib.sha256(wav).hexdigest(),
    )


def _link_media(library, directory: Path, deck: dict) -> None:
    """Persist private output records and point two slides at the same image."""
    directory.mkdir(parents=True, exist_ok=True)

    def write(kind, source, name, mime):
        data = Path(source).read_bytes()
        (directory / name).write_bytes(data)
        row = library.create_output_artifact(
            type_=kind,
            title="Owner-only title",
            format_=name.split(".")[-1],
            storage_path=name,
            metadata_json=json.dumps(
                {
                    "byte_size": len(data),
                    "content_type": mime,
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            ),
        )
        return f"output:{row.id}"

    image = write("generated_image", "infographic", "private-map.png", "image/png")
    audio = write("tts_audio", "audio_overview", "private-narration.wav", "audio/wav")
    first, second = deck["slides"]
    first["metadata"] = {
        "images": [{"asset_ref": image, "alt": "Trail map", "width": 1, "height": 1}],
        "studio": {
            "image": {"asset_ref": image, "status": "ready"},
            "transition": "cut",
        },
    }
    second["metadata"] = {
        "studio": {
            "image": {"asset_ref": image, "status": "ready"},
            "audio": {"asset_ref": audio, "status": "ready", "duration_ms": 6122},
            "timing_mode": "manual",
            "manual_duration_ms": 7500,
            "transition": "fade",
        }
    }


def main() -> None:
    assert Path(os.environ["USER_DB_BASE_DIR"]) == Path.cwd() / "users"
    from tldw_Server_API.app.core.DB_Management.Collections_DB import (
        CollectionsDatabase,
    )
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.Research_Workspace.output_jobs import (
        persist_research_workspace_output_bytes,
    )
    from tldw_Server_API.app.core.Slides.slides_db import SlidesDatabase

    inputs = json.loads(Path("studio-drafts.json").read_text())
    drafts, source = inputs["drafts"], inputs["source"]
    owner = 1
    deck = json.loads(Path("slides").read_bytes())
    if drafts.keys() == {"slides"}:
        with CollectionsDatabase.for_user(str(owner)) as library:
            _link_media(library, DatabasePaths.get_user_outputs_dir(owner), deck)
    else:
        # The stored TTS output has a storage ID and an owner-relative path.
        wav = Path("audio_overview").read_bytes()
        directory = DatabasePaths.get_user_outputs_dir(owner) / "tts_audio"
        directory.mkdir(exist_ok=True, parents=True)
        (directory / "talk.wav").write_bytes(wav)
        audio = asyncio.run(_register_audio(owner, wav))
        row = drafts["audio_overview"]
        row["version_metadata"]["workspaceClient"]["audioFormat"] = "wav"
        row["export_refs"] = [
            dict(
                sourceType="storage_file",
                fileId=audio["id"],
                format="wav",
                status="ready",
            )
        ]

        # Generated PNG and MP4 jobs use the output library and its workspace lineage.
        with CollectionsDatabase.for_user(str(owner)) as library:
            for job, (kind, ext, mime) in enumerate(
                (
                    ("infographic", "png", "image/png"),
                    ("video_overview", "mp4", "video/mp4"),
                ),
                1,
            ):
                row = drafts[kind]
                data = Path(kind).read_bytes()
                original = persist_research_workspace_output_bytes(
                    collections_db=library,
                    user_id=owner,
                    job_id=job,
                    artifact_type=kind,
                    title=row["title"],
                    content=data,
                    format_=ext,
                    content_type=mime,
                    workspace_id=inputs["workspace"],
                    workspace_artifact_id=row["id"],
                )
                row.update(
                    status="complete",
                    content=None,
                    content_type=mime,
                    version_metadata={},
                    source_lineage=dict(
                        selected_source_ids=[source["id"]],
                        usable_source_ids=[source["id"]],
                        skipped_source_ids=[],
                        media_ids=[source["media_id"]],
                        context_char_limit=4096,
                        context_truncated=False,
                    ),
                    export_refs=[
                        dict(
                            id=original.output_id,
                            fileId=original.output_id,
                            format=ext,
                            url=original.download_url,
                            status="ready",
                            content_type=mime,
                            bytes=len(data),
                        )
                    ],
                )
    # A slide card points to a specific version of a structured presentation.
    db = SlidesDatabase(
        str(DatabasePaths.get_slides_db_path(owner)), client_id=str(owner)
    )
    try:
        saved = db.create_presentation(
            presentation_id=None,
            title=deck["title"],
            description=deck["description"],
            theme=deck["theme"],
            marp_theme=None,
            settings=None,
            studio_data=None,
            slides=json.dumps(deck["slides"]),
            slides_text=deck["slides"][0]["content"],
            source_type="media",
            source_ref=str(source["media_id"]),
            source_query=None,
            custom_css=None,
        )
    finally:
        db.close_connection()
    drafts["slides"]["version_metadata"]["workspaceClient"].update(
        presentationId=saved.id, presentationVersion=saved.version
    )

    Path("studio-ready.json").write_text(json.dumps(drafts))


if __name__ == "__main__":
    main()
