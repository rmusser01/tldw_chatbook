"""Start the companion's installed application on a private loopback socket."""

import asyncio
import os
import shutil
import subprocess  # nosec B404
import sys
from itertools import chain
from pathlib import Path
from zipfile import ZipFile

import uvicorn


def snapshot_runtime(checkout: Path, destination: Path) -> None:
    """Keep source-relative server databases and logs inside the disposable home."""
    shipped = Path.cwd() / "runtime.zip"
    subprocess.run(  # nosec B603 B607
        [
            "git",
            "-C",
            str(checkout),
            "archive",
            "--format=zip",
            "-0",
            "-o",
            str(shipped),
            "HEAD",
            "--",
            "pyproject.toml",
            "tldw_Server_API/__init__.py",
            "tldw_Server_API/Config_Files",
            "tldw_Server_API/Databases/SQLite/Schema/sqlite_users.sql",
            "tldw_Server_API/app",
            "tldw_Server_API/cli",
            "packages/tldw_profile_core",
            "apps/mcp-unified/src",
        ],
        check=True,
    )
    with ZipFile(shipped) as archive:
        archive.extractall(destination)
    shipped.unlink()
    # Include the working tree's runtime edits so a paired change can be
    # qualified before either repository is committed.
    git = ["git", "-C", str(checkout)]
    changed = subprocess.check_output(
        git + ["diff", "--name-only", "-z", "HEAD", "--", "tldw_Server_API/app"]
    )
    new = subprocess.check_output(
        git
        + [
            "ls-files",
            "--others",
            "--exclude-standard",
            "-z",
            "--",
            "tldw_Server_API/app",
        ]
    )
    for path in (changed + new).split(b"\0"):
        if not path:
            continue
        name = Path(os.fsdecode(path))
        original, copy = checkout / name, destination / name
        if original.is_file():
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, copy)
        else:
            copy.unlink(missing_ok=True)


def use_runtime(destination: Path) -> None:
    sys.path[:0] = [
        str(destination),
        str(destination / "packages/tldw_profile_core/src"),
        str(destination / "apps/mcp-unified/src"),
    ]


def configure_home(config: Path, extra_routes: tuple[str, ...] = ()) -> None:
    """Start the normal application with only the routes needed by this home."""
    from tldw_Server_API.app.api.v1.router_registry import (
        iter_admin_router_specs,
        iter_content_router_specs,
        iter_core_router_specs,
    )

    routes = chain(
        iter_core_router_specs(), iter_content_router_specs(), iter_admin_router_specs()
    )
    disabled = {spec.route_key for spec in routes} - {
        "",
        "health",
        "auth",
        "reading",
        "prompts",
        "sync",
        *extra_routes,
    }
    config.write_text(
        "[API-Routes]\nstable_only = true\ndisable = "
        + ",".join(sorted(disabled))
        + "\n"
    )


class ReadingHome(uvicorn.Server):
    """Publish the actual loopback port after the ASGI lifespan has started."""

    async def startup(self, sockets=None):
        await super().startup(sockets=sockets)
        if self.started:
            port = self.servers[0].sockets[0].getsockname()[1]
            await asyncio.to_thread(
                Path("port").write_text, str(port), encoding="ascii"
            )


if __name__ == "__main__":
    routes = list(sys.argv[2:])
    port = 0
    if "--cold-home" in routes:
        routes.remove("--cold-home")
        port = int(os.environ["TEST_HOME_PORT"])
    runtime = Path.cwd() / "source"
    if not port:
        snapshot_runtime(Path(sys.argv[1]), runtime)
    use_runtime(runtime)
    if "--notes-ledger" in routes:
        from binary_companion_home import provision_notes_ledger

        routes.remove("--notes-ledger")
        if port:
            # Preserve the external authority across cold restores at the same URL.
            binding = Path.cwd().parent / (Path.cwd().name + "-ledger") / "binding"
            os.environ["SYNC_V2_NOTES_DELETION_BINDINGS"] = binding.read_text()
        else:
            provision_notes_ledger(Path.cwd())
            if "TEST_HOME_PORT" in os.environ:
                binding = Path.cwd().parent / (Path.cwd().name + "-ledger") / "binding"
                with open(
                    os.open(binding, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w"
                ) as f:
                    f.write(os.environ["SYNC_V2_NOTES_DELETION_BINDINGS"])
    configure_home(Path(os.environ["TLDW_CONFIG_FILE"]), tuple(routes))
    ReadingHome(
        uvicorn.Config(
            "tldw_Server_API.app.main:app",
            host="127.0.0.1",
            port=port,
            log_level="warning",
        )
    ).run()
