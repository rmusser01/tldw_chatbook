"""Construct-time runtime-import allowlist (TASK-22222, finding 22222).

The import guards (`test_app_import_weight.py`, the Packaging closure
guards) all measure `import tldw_chatbook.app`. A function-level import
inside `TldwCli.__init__` is invisible to every one of them: the 2026-08-24
holistic perf review found `_wire_character_persona_services` re-importing
`Persona_Visual.*` at construct -- harmless that day, but a module boundary
crossed with no guard watching, and the class of change that let the boot
regress ~11% while all import guards stayed green.

This guard constructs the real `TldwCli()` in a subprocess against a
scratch profile, diffs this repo's `sys.modules` around the construction
call, and pins the newly-imported set against an allowlist. The pinned
property: **a new function-level import on the construction path is a
reviewed decision** -- add the row here, with the owning feature named, in
the same commit. Shrinking the set (deferring one of these to first feature
use) is a free win: membership is `observed <= allowlist`, so removals
never fail.

The census is of the WARM (second) construct: the probe constructs once to
create/migrate the profile, then measures a fresh interpreter's construct
against it -- the recurring user experience. The FRESH construct
additionally pulls the entire `Chunking` engine (~34 modules) through the
media-DB v6->v7 migration, which is legitimate one-time work (same
rationale as `test_ui_ready_module_census.py`); the warm census asserts
that family stays OFF the recurring path.

Warm-construct inventory (measured 2026-08-25, this branch, base dev
f0e896122; 13 modules, stable across consecutive runs): the
Persona_Visual/visual_identity wiring, Persona_Buddy preferences,
Scheduling migration modules, the Subscriptions startup reconcile, and the
Video_Generation store family. See `ALLOWED_CONSTRUCT_IMPORTS`.
Re-measured 2026-11-29 (TASK-41041, base dev f25b733e25): 26 modules. Four
more (`Chat.prompt_history`, `Backup_Recovery.async_file_participants`,
`Notes.file_notes_replica`, `Widgets.emoji_picker`) were imported only to ask
whether a backup participant's source was theirs; `_raw_participant` now looks
them up in `sys.modules` instead.

Raising: when this fails, the message names the unlisted modules. Prefer
deferring the import to first feature use (the `Persona_Buddy.controller`
property pattern in app.py); if construction genuinely needs it, add the
row and the cause in the same commit and check whether the module drags a
heavy third-party closure (that cost lands on EVERY boot).

Documented blind spots (what a module diff cannot see):

* Residency, not time: work added inside an already-imported module's
  functions is invisible; only a construct-time probe sees it.
* Only `tldw_chatbook.*` is diffed: a construct-time import of a
  third-party package through an already-imported repo module (e.g. PIL via
  `Character_Chat.visual_identity`, finding 22217) shows up here only as
  its repo-side entry point. Third-party growth rides those rows unseen.
* Construction only: imports on the mount/first-paint legs are
  `test_ui_ready_module_census.py`'s territory, and `TLDW_TEST_MODE=1` is
  set (like every boot guard), so paths gated off test mode are not
  exercised.
* Warm construct only: fresh-profile/migration-time imports are a
  documented non-goal (the 22200 post-upgrade family), except that the
  `Chunking` absence assert below keeps the known-heaviest migration
  family from leaking onto the warm path.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

#: This repo's modules that `TldwCli()` construction may newly import on a
#: warm profile. Adding a row is the reviewed decision this guard forces.
ALLOWED_CONSTRUCT_IMPORTS: frozenset[str] = frozenset(
    {
        # Opening the profile's ChaChaNotes database needs all four on every
        # start: the installed migration history and the schema text it is
        # compared with, and the chat-capture and purged-note guards on each
        # connection. They import the standard library and path helpers only.
        "tldw_chatbook.DB.chachanotes_chat_capture",
        "tldw_chatbook.DB.chachanotes_history",
        "tldw_chatbook.DB.recovery_core_schema",
        "tldw_chatbook.Notes.notes_purge_restore",
        # ConsoleRuntime.__init__ reads the Canvas kill switch through it, to
        # latch a disabled Canvas for this run.
        "tldw_chatbook.Canvas.config_policy",
        # seed_builtin_content, when _open_profile_chachanotes opens the
        # profile's database (a parallel-init worker thread).
        "tldw_chatbook.Character_Chat.builtin_pixel_migu",
        # _wire_character_persona_services builds the local chat-dictionary
        # service (build_dictionary_service).
        "tldw_chatbook.Character_Chat.local_chat_dictionary_service",
        # ConsoleRuntime.__init__ builds NativePluginHookPreparation; the
        # Console screen imports it at module level too.
        "tldw_chatbook.Chat.console_preparation_reads",
        # _open_profile_chachanotes: every open checks the installed catalog
        # (installed_history, against recovery_core_schema), then a sync-era
        # store gets its replica triggers and the restore gate that keeps
        # purged notes unreadable. None can wait for first use (15616628ee).
        "tldw_chatbook.DB.chachanotes_chat_capture",
        "tldw_chatbook.DB.chachanotes_history",
        "tldw_chatbook.DB.recovery_core_schema",
        "tldw_chatbook.Notes.notes_purge_restore",
        # _wire_server_context_provider migrates the legacy config target
        # (upsert_legacy_config_target), which first checks through it that
        # the MCP target store is readable.
        "tldw_chatbook.MCP.recovery_activation",
        # Persona wiring (_wire_character_persona_services; the review's
        # original sighting -- reviewed and accepted as-is for now).
        # persona_visual_participants is Persona_Visual.repository's
        # module-level backup participant.
        "tldw_chatbook.Backup_Recovery.persona_visual_participants",
        "tldw_chatbook.Character_Chat.visual_identity",
        "tldw_chatbook.Persona_Buddy.preferences",
        "tldw_chatbook.Persona_Visual",
        "tldw_chatbook.Persona_Visual.contracts",
        "tldw_chatbook.Persona_Visual.repository",
        "tldw_chatbook.Persona_Visual.validation",
        # Scheduling DB migration registry (imported even when no migration
        # runs).
        "tldw_chatbook.Scheduling.db.migrations.v1_to_v2",
        "tldw_chatbook.Scheduling.db.migrations.v2_to_v3",
        # Subscriptions startup reconcile.
        "tldw_chatbook.Subscriptions.startup_reconcile",
        # build_file_notes_session_owner -> FileNotesGitService.__init__ finds
        # git with find_path_program, never the current directory (TASK-43260,
        # 318d1bdc27; the same construct-time lookup was shutil.which before).
        # Standard library only; already resident at UI-ready.
        "tldw_chatbook.Utils.path_programs",
        # build_default_tts_service binds the default clone-reference
        # materializer there.
        "tldw_chatbook.TTS.profile_source",
        # Video generation store wiring. generated_media_lifetime is
        # video_store's module-level backup participant; Media_Generation
        # holds the config machinery Video_Generation.config is built on.
        # config_machinery imports keyring at module level (the package's only
        # such import): with jaraco and more_itertools, 19 of the 26
        # third-party modules a warm construct newly loads, about 6 ms. Only
        # keyring_get uses it.
        "tldw_chatbook.Backup_Recovery.generated_media_lifetime",
        "tldw_chatbook.Media_Generation",
        "tldw_chatbook.Media_Generation.config_machinery",
        "tldw_chatbook.Video_Generation",
        "tldw_chatbook.Video_Generation.config",
        "tldw_chatbook.Video_Generation.video_formats",
        "tldw_chatbook.Video_Generation.video_store",
        # TldwCli.__init__ installs the Select exit gate before Textual's own
        # construct, so it covers every Select (TASK-41141).
        "tldw_chatbook.Utils.prune_safe_select",
        # ConsoleRuntime.bind_change_review_consent_service builds the native
        # initialization issuer from it.
        "tldw_chatbook.Workspaces.change_tracking",
        # Research source-association readiness adapters
        # (_wire_research_source_association). TASK-23023 made the
        # Research_Workspace facade lazy, so this function-level import --
        # which predates the task -- now resolves the two adapters at
        # construct instead of finding them pre-imported by the (heavier)
        # boot closure. The 26-model pydantic module `server_adapter` used
        # to drag (`tldw_api.notes_workspace_schemas`) is severed and must
        # NOT reappear here; `notes_workspace_limits` is its stdlib-only
        # replacement and `quick_notes`/`tldw_api.exceptions` are the
        # adapters' own light dependencies.
        "tldw_chatbook.Research_Workspace.local_adapter",
        "tldw_chatbook.Research_Workspace.quick_notes",
        "tldw_chatbook.Research_Workspace.server_adapter",
        "tldw_chatbook.tldw_api.exceptions",
        "tldw_chatbook.tldw_api.notes_workspace_limits",
        # The typed services bundle (ADR-250), published at the end of
        # composition by `_publish_application_services`. Standard library
        # only at module level; every service type is a TYPE_CHECKING import.
        "tldw_chatbook.app_services",
        # The message-pump fast path (TASK-40608), installed by
        # `TldwCli.__init__` through `install_dispatch_fastpath_guarded`. It
        # is imported there and not with the app because
        # `test_app_import_weight.py` holds `import tldw_chatbook.app` under
        # 688 package modules and dev reads 687. One module; it imports the
        # standard library and Textual, which is already loaded. Installing
        # it at the app's Load event instead would remove this row.
        "tldw_chatbook.Utils.textual_dispatch_fastpath",
    }
)

#: Known-heavy family that belongs to FRESH-profile migration only; if it
#: appears on a warm construct, a migration (or its import) leaked onto the
#: recurring boot path.
FORBIDDEN_ON_WARM_CONSTRUCT_PREFIXES = ("tldw_chatbook.Chunking",)

_PROBE_SCRIPT = """
import sys

import tldw_chatbook.app  # the closure the import guards already police

before = {m for m in sys.modules if m.startswith("tldw_chatbook")}
app = tldw_chatbook.app.TldwCli()
print("CONSTRUCTED", flush=True)
after = {m for m in sys.modules if m.startswith("tldw_chatbook")}
for m in sorted(after - before):
    print("NEW:" + m, flush=True)
"""


def _run_construct_probe(env: dict[str, str]) -> list[str]:
    result = subprocess.run(
        [sys.executable, "-c", _PROBE_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert result.returncode == 0, (
        f"app construct failed (rc={result.returncode}):\n{result.stderr[-4000:]}"
    )
    # Anti-vacuity: the sentinel proves construction ran to completion in
    # the probe; without it an early crash could report an empty diff.
    assert "CONSTRUCTED" in result.stdout, (
        f"construct sentinel missing:\n{result.stdout[-2000:]}"
    )
    return [
        line[len("NEW:") :]
        for line in result.stdout.splitlines()
        if line.startswith("NEW:")
    ]


@pytest.mark.integration
def test_construct_time_runtime_imports_stay_within_the_allowlist(
    tmp_path: Path,
) -> None:
    """`TldwCli()` on a warm profile imports only reviewed repo modules.

    Args:
        tmp_path: pytest fixture; isolated dir for the subprocess's profile.
    """
    home = tmp_path / "home"
    data = tmp_path / "data"
    config_dir = tmp_path / "config"
    for directory in (home, data, config_dir):
        directory.mkdir(mode=0o700)

    env = dict(os.environ)
    env.update(
        {
            "HOME": str(home),
            "USERPROFILE": str(home),
            "XDG_DATA_HOME": str(data),
            "XDG_CONFIG_HOME": str(config_dir),
            "TLDW_CONFIG_PATH": str(config_dir / "config.toml"),
            "TLDW_TEST_MODE": "1",
        }
    )
    env.pop("PYTEST_CURRENT_TEST", None)

    # First construct creates/migrates the profile (this is where the fresh
    # Chunking migration legitimately runs); the second, in a fresh
    # interpreter, is the recurring warm case the pin is against.
    _run_construct_probe(env)
    new_modules = _run_construct_probe(env)

    # Anti-vacuity: a warm construct that imports NOTHING would mean the
    # diff seam broke (or every row below was deferred at once -- in which
    # case retire this guard deliberately, don't let it idle green).
    assert new_modules, (
        "construct-time import census recorded no new modules at all; the "
        "probe's diff seam is not measuring construction."
    )

    unlisted = sorted(set(new_modules) - ALLOWED_CONSTRUCT_IMPORTS)
    assert not unlisted, (
        f"TldwCli.__init__ newly imported repo modules that are not on the "
        f"reviewed allowlist: {unlisted}. Function-level imports here are "
        "invisible to every import guard and their cost lands on every "
        "boot. Prefer deferring to first feature use; otherwise add the "
        "row with the owning feature named, in the same commit."
    )

    leaked = sorted(
        m
        for m in new_modules
        if any(
            m == p or m.startswith(p + ".")
            for p in FORBIDDEN_ON_WARM_CONSTRUCT_PREFIXES
        )
    )
    assert not leaked, (
        f"migration-only families imported on a WARM construct: {leaked}. "
        "The Chunking engine belongs to fresh-profile migration "
        "(media-DB v6->v7) only -- something moved it onto the recurring "
        "boot path."
    )
