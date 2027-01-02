# app_factory.py
# Description: The shared TldwCli test-app factory (task-1458).
#
# `_build_test_app` was born inside test_screen_navigation.py and ended up
# imported by 90+ test modules and called ~1,300 times per full run — a test
# module is the wrong home for suite-wide infrastructure, and its per-call
# `tempfile.mkdtemp` was never cleaned up (the 2026-07-30 audit found 324k
# leaked sandboxes totalling ~285GB on one dev machine). The factory now
# records its directories and constructor-owned database caches; the root
# conftest closes those caches before removing the directories after each test
# (`drain_created_dirs`).
#
# Deliberately NOT here: any form of app-instance caching or reuse across
# tests. That was tried, and it produced wedged compositors and dead message
# pumps (see the regression coverage in test_screen_navigation.py). Every
# caller gets a fresh TldwCli.

from __future__ import annotations

import shutil
import tempfile
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping
from unittest.mock import MagicMock, patch

from Tests.app_module_patches import patch_app_global
from tldw_chatbook.app import TldwCli
from tldw_chatbook.config import load_settings, save_setting_to_cli_config
from tldw_chatbook.runtime_policy import RuntimeSourceState
from tldw_chatbook.runtime_policy.bootstrap import RuntimePolicyContext
from tldw_chatbook.runtime_policy.source_state import RuntimeSourceStateStore

# Every user-data dir handed to a TldwCli built here; drained (rmtree'd) by the
# root conftest's autouse cleanup after each test.
_created_dirs: list[Path] = []

# Exact constructor-owned databases, retained until their explicit close.
# Destination harnesses never mount the wrapped TldwCli, and native storage
# admission retains cached handles until close; unlinking files or GC cannot
# replace that ownership boundary. Later test-injected replacements stay owned
# by the caller that supplied them.
_created_databases: list[Any] = []

# Exact constructor apps and lock handles; replacements remain caller-owned.
_created_apps: list[TldwCli] = []
_created_instance_locks: list[Any] = []

# Every still-running `get_subscriptions_db_path` patch started by
# `_build_test_app` (task-1631); stopped by the root conftest's autouse
# cleanup after each test. See `_build_test_app`'s own comment for why this
# one patch cannot simply live inside the function's `ExitStack` like the
# others.
_active_service_patches: list = []


def _deep_merge_into(target: dict, overrides: Mapping[str, Any]) -> dict:
    """Merge ``overrides`` into ``target`` in place, section by section."""
    for key, value in overrides.items():
        existing = target.get(key)
        if isinstance(value, Mapping) and isinstance(existing, dict):
            _deep_merge_into(existing, value)
        else:
            target[key] = deepcopy(value)
    return target


def build_test_app_config(
    *,
    first_run_setup_completed: bool = True,
    overrides: Mapping[str, Any] | None = None,
) -> dict:
    """Return the ``app_config`` a test-built ``TldwCli`` boots with.

    task-15270. This used to be a three-key synthetic dict, and that quietly
    hollowed out every mounted Console test. `ChatScreen`'s readiness/turn
    context seam (`_provider_readiness_app_config`) re-sources its config
    from `load_settings()` only when the snapshot it was handed *looks*
    disk-loaded -- it checks for the sections `load_settings()` always emits
    (`_CONSOLE_LIVE_CONFIG_MARKER_SECTIONS`: ``general``, ``logging``) and
    otherwise honours the snapshot verbatim, deliberately, so an injected
    test config is never overwritten by the developer's real one. The
    synthetic dict carried neither marker AND no `[chat_defaults]` /
    `[console]` section, so every
    `ConsoleSessionController._build_console_turn_execution_context` read
    defaults no matter what the test had persisted -- the mechanism behind
    the vacuous pass in `test_send_proceeds_when_auto_retrieve_fails`
    (task-15210), where a deliberately exploding retrieval backend was never
    once called.

    So do what the shipping app does: `app.py` assigns
    ``self.app_config = load_settings()``, which reads the selected profile's
    config file -- the same file `save_setting_to_cli_config` writes and
    `get_cli_setting` reads. One config, one truth, for the app snapshot and
    for every later refresh. The profile is selected once per process
    (ADR-126): the root conftest binds config to the session's bootstrap
    profile at import, so under a plain test's per-test ``TLDW_CONFIG_PATH``
    redirect this call raises ``RecoveryRequired("raw_source_selection_
    changed")`` (TASK-36381). A caller runs under ``@private_profile_test``
    (a fresh profile in a child process) or ``bootstrap_profile`` (the shared
    session profile, for tests that neither save config nor assign into
    ``app.app_config``: the dict below is the shared cache, see next).

    The dict is deliberately NOT deep-copied off `load_settings()`'s cache:
    production shares that object too (`load_settings` returns the cached
    dict by reference), so a test that mutates `app.app_config` sees the
    same follow-on behaviour it would see in the real app -- and a seam that
    refreshes via `load_settings()` gets back the very same object, synthetic
    overrides included. The one seam in that armour: a `save_setting_*` call
    made after the app is built invalidates the cache, so the next refresh
    re-reads the file and sees the sandbox's own `[tldw_api] base_url`
    (`http://127.0.0.1:8000`, the same endpoint spelled differently) rather
    than the override below.

    Args:
        first_run_setup_completed: When True (the default, see
            `_build_test_app`) mark the first-run wizard already completed so
            it does not auto-offer over the screen under test. When False the
            flag is removed, leaving a config that looks genuinely fresh.
        overrides: Extra config sections merged over the loaded config, for a
            caller that wants a value without persisting it. Prefer
            `save_setting_to_cli_config` for anything the app may re-read:
            these overrides live only in the snapshot, exactly like the old
            synthetic dict, so a seam that refreshes from disk will not see
            them.

    Returns:
        The app config dict, sourced from the selected profile's config file.
    """
    config = load_settings()
    _deep_merge_into(config, {"tldw_api": {"base_url": "http://localhost:8000"}})
    first_run = config.get("first_run")
    if not isinstance(first_run, dict):
        first_run = {}
        config["first_run"] = first_run
    if first_run_setup_completed:
        first_run["setup_completed"] = True
        # A completed setup is authoritative over load_settings()'s transient
        # annotation for a newly-created test sandbox.
        config.pop("_first_run", None)
    else:
        first_run.pop("setup_completed", None)
    if overrides:
        _deep_merge_into(config, overrides)
    return config


def persist_seeded_config(app, *sections: str) -> None:
    """Make the sandbox config file agree with sections seeded in memory.

    A test that seeds ``app.app_config["chat_defaults"] = ...`` (or passes
    ``config_overrides``) changes only the snapshot. The first config write
    after boot -- Console persists its rail state on mount -- swaps
    `load_settings()`'s cache, and every seam that re-reads it (provider
    readiness, and since TASK-33001.5 the convergence of an untouched chat to
    the saved defaults) then sees the file, not the seed. This writes each
    named dotted section exactly as the snapshot holds it, deleting keys the
    file has and the snapshot lacks, so disk and snapshot say the same thing.
    A deleted key still loads with its shipped template default (the loader
    merges the template under the file), so seed ``""`` to mean "none".

    Args:
        app: The test-built app whose ``app_config`` holds the seeds.
        *sections: Dotted section paths, e.g. ``"api_settings.llama_cpp"``.
    """
    import tomllib

    from tldw_chatbook.config import get_cli_config_path, save_settings_to_cli_config

    on_disk = tomllib.loads(get_cli_config_path().read_text(encoding="utf-8"))
    values: dict[str, dict] = {}
    deletes: dict[str, tuple[str, ...]] = {}
    for section in sections:
        seeded, stored = app.app_config, on_disk
        for part in section.split("."):
            seeded = seeded[part]
            stored = stored.get(part, {}) if isinstance(stored, Mapping) else {}
        values[section] = deepcopy(dict(seeded))
        deletes[section] = tuple(key for key in stored if key not in seeded)
    assert save_settings_to_cli_config(values, delete_keys=deletes)


def attach_chachanotes_db(
    app, *, client_id: str = "test-client", db_path: Path | str = ":memory:"
):
    """Give a factory-built app the durable ChaChaNotes DB a real send needs.

    TASK-21590. `_build_test_app` patches `_open_profile_chachanotes` to `None`,
    so a factory app boots with `chachanotes_db = None`. `ConsoleRuntime.
    ensure_chat_store` then builds the Console store with `persistence=None` --
    and since TASK-19900.3's review-fix commit `56db75386` a durable Console
    turn (any non-ephemeral manual or queued send) *fails closed* unless the
    persistence adapter exposes a callable ``commit_durable_turn``, which a
    `None` adapter cannot. That refusal returns a bare `ConsoleSubmitResult`
    instead of going through `_block`, so it writes no system row and raises no
    toast: 26 mounted send tests kept pressing Send and asserting against a
    transcript production had silently refused to write.

    Memory storage remains the default for older lightweight fixtures. Stock
    native capture needs a file-backed source; gateway-only callers selecting a
    file must disable agent runtime explicitly. File handles created here are
    factory-owned and retire before the per-test profile is removed.

    Attach BEFORE mounting: the store is built lazily on first use and caches
    its persistence adapter.

    Args:
        app: A `_build_test_app` product, not yet mounted.
        client_id: Client id recorded on the DB's rows.
        db_path: Memory storage by default, or the fixture's private database path.

    Returns:
        The `CharactersRAGDB` now assigned to ``app.chachanotes_db``.
    """
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    db = CharactersRAGDB(db_path, client_id)
    if not db.is_memory_db:
        _created_databases.append(db)
    swap_app_aliases(app, chachanotes_db=db)
    return db


def swap_app_aliases(app, **aliases) -> None:
    """Replace service aliases on a built app and re-publish ``app.services``.

    A migrated consumer reads ``app.services`` (ADR-250), which the app
    published at construction; assigning ``app.chachanotes_db = db`` alone
    leaves it on the old object (TASK-36947.3). Swap aliases through this
    helper, after any rewiring that reassigns them, so both agree.

    Args:
        app: A `_build_test_app` product.
        **aliases: App attribute names and their replacement objects.
    """
    for name, value in aliases.items():
        if not hasattr(app, name):  # a misspelt alias would swap nothing
            raise AttributeError(f"app has no alias {name!r}")
        setattr(app, name, value)
    app._publish_application_services()


def run_on_host(app: TldwCli, host: Any) -> None:
    """Mark a factory app running and route its marshal through its harness host.

    A Console harness mounts the real ``ChatScreen`` for ``app``, a never-run
    ``TldwCli``, inside ``host``, and every Console ensure hands ``app`` to the
    controller as ``controller.app``. The shipped app is running, so this
    marks ``app`` running and routes its ``call_from_thread`` onto the host's
    loop: the interrupt rounds' no-running-app guard (TASK-41637) then sees the
    harness as the shipped app (TASK-41948). Call it from the host's
    ``on_mount``. As in the shipped app, ``app`` stops reporting running when
    the host's shutdown starts, and its marshal keeps landing until that
    shutdown returns, so workers the shutdown drains can still finish.

    Args:
        app: The `_build_test_app` product whose ``ChatScreen`` ``host`` mounts.
        host: The running harness App.
    """
    app.call_from_thread = host.call_from_thread
    app._running = True
    shutdown = host._shutdown

    async def _shutdown() -> None:
        app._running = False
        try:
            await shutdown()
        finally:
            app.__dict__.pop("call_from_thread", None)

    host._shutdown = _shutdown


def set_runtime_source_state(app, state: RuntimeSourceState) -> None:
    """Commit ``state`` to a factory app's real runtime policy, as the app does.

    The context's ``state`` is read-only; a commit saves it to the sandboxed
    store and publishes the app's projection.
    """
    context = app.runtime_policy
    if not context.commit_state(state, expected_revision=context.snapshot()[1]):
        raise RuntimeError("runtime policy commit was rejected")


async def drain_created_runtimes() -> None:
    """Retire factory-app Console workers and TTS profile repositories.

    A harness never runs the factory app's own shutdown, which is what closes
    its TTS profile repository in the shipped app. An open repository keeps
    one of the process's four retained SQLite-helper slots, so without this
    the fifth Speech test on an xdist worker waited out admission and every
    later profile open on that worker failed with ``operation_failed``.

    Every runtime is disposed first. Each app then closes its voice-bundle
    service before its repository, the shipped shutdown's order. A failed
    close does not skip the apps after it; the first failure is raised once
    all of them have been tried.
    """
    from tldw_chatbook.Chat.console_runtime import dispose_console_runtime

    for app in _created_apps:
        await dispose_console_runtime(app)
    failures: list[Exception] = []
    for app in _created_apps:
        for close in (
            app._close_tts_voice_bundle_service,
            app._close_tts_profile_repository,
        ):
            try:
                await close()
            except Exception as error:  # try every owner; raise the first below
                failures.append(error)
    if failures:
        raise failures[0]


def drain_created_dirs() -> int:
    """Remove every user-data dir created since the last drain.

    Called by the root conftest's autouse cleanup fixture after each test, so
    a test that builds several apps leaks nothing. Close the exact eager
    database caches created by the factory first, even when the app was never
    mounted or a test subsequently replaced one of its database attributes.
    Other injected or lazy service owners keep their existing cleanup boundary.

    Returns:
        The number of directories removed.
    """
    while _created_databases:
        database = _created_databases[-1]
        database.close()
        _created_databases.pop()

    while _created_instance_locks:
        handle = _created_instance_locks[-1]
        # acquire_profile_instance_lock documents close as native OS release.
        handle.close()
        _created_instance_locks.pop()

    for app in _created_apps:
        # Building Console claims the shared test profile. An async test's
        # runtime was disposed above; a sync test's claim would outlive it and
        # refuse Console to every later test in this process.
        # A disposed runtime still here kept its claim on purpose: its work may
        # not have stopped.
        runtime = getattr(app, "console_runtime", None)
        owner = getattr(runtime, "_execution_owner", None)
        if owner is not None and not runtime._disposed:
            owner.close()
    _created_apps.clear()

    drained = 0
    while _created_dirs:
        path = _created_dirs.pop()
        shutil.rmtree(path, ignore_errors=True)
        drained += 1
    return drained


def drain_active_service_patches() -> int:
    """Stop every still-running service patch started by `_build_test_app`.

    Called by the root conftest's autouse cleanup fixture after each test
    (mirroring `drain_created_dirs`), so a patch that must outlive
    `_build_test_app`'s own call (task-1631: `get_subscriptions_db_path`)
    never leaks into the next test.

    Returns:
        The number of patches stopped.
    """
    drained = 0
    while _active_service_patches:
        patcher = _active_service_patches.pop()
        patcher.stop()
        drained += 1
    return drained


def _build_test_app(
    configured_default: str | None = None,
    *,
    first_run_setup_completed: bool = True,
    preserve_profile_admission: bool = False,
    config_overrides: Mapping[str, Any] | None = None,
    user_data_dir: Path | None = None,
) -> TldwCli:
    """Build a TldwCli instance with every real I/O seam faked out.

    Args:
        configured_default: Value returned for the ``general.default_tab``
            CLI setting, letting a test choose the app's initial route.
        config_overrides: Config sections merged over the sandbox config for
            this app's snapshot only -- see `build_test_app_config`, and
            prefer `save_setting_to_cli_config` for anything a refreshing
            seam must also see.
        user_data_dir: Existing private test profile directory. Factory-created
            handles still retire through exact-owner cleanup; the caller owns
            directory deletion. Defaults to a fresh factory-owned directory.
        preserve_profile_admission: Defaults to False, which clears
            ``library_new_profile_admission``. `app.py` sets that flag from
            `first_profile_created_this_session()`, and the per-test config
            sandbox creates a profile for every test -- so every factory-built
            app claimed to be a brand-new profile. The Library rail answers
            that claim by composing a compact starter rail (two rows plus
            "Explore all tools") and returning before the search input, the
            Browse/Create sections and the Details disclosure, which made
            rows like ``#library-row-browse-media`` unreachable for the many
            tests written before progressive disclosure existed.
            Three Library test modules had already hand-rolled exactly this
            clearing in local `_build_test_app` wrappers; this hoists it to
            the one factory they all go through. Cleared rather than pinning
            a lifecycle value, so the screen still derives its own state --
            an existing profile with no persisted lifecycle settles to
            Expanded, which is the product's own contract (see
            `test_library_real_existing_config_without_lifecycle_defaults_expanded`).
            Pass ``True`` for a test that is *about* new-profile admission.
        first_run_setup_completed: Defaults to True: task-11 added a
            first-run setup wizard that FirstRunSetupWizard.first_run_setup_state.
            should_offer_wizard() auto-offers (pushed on top of whatever the
            initial screen is) whenever it sees no configured provider and no
            wizard state -- which the synthetic config below otherwise looks
            exactly like. Every pre-existing caller of this builder predates
            the wizard and asserts against its target screen/route appearing
            directly, not a modal pushed on top of it, so setup is marked
            already-completed by default here -- mirroring how a real,
            already-configured user opts out of the offer. Pass ``False`` for
            a test that specifically wants to exercise the auto-offer itself
            (see test_product_maturity_phase1_first_run.py's
            test_fresh_config_auto_offers_wizard_over_initial_screen).

    Returns:
        A freshly constructed ``TldwCli`` whose config, DB paths, and service
        initialisers were all patched for the duration of ``__init__`` --
        except ``get_subscriptions_db_path``, which stays patched for the
        rest of the test (see the comment where it is started, below).
    """
    if user_data_dir is None:
        user_data_dir = Path(
            tempfile.mkdtemp(prefix="tldw-chatbook-test-")
            # `.resolve(strict=True)` is load-bearing, not tidiness: on macOS
            # mkdtemp returns /var/folders/..., /var is a symlink, and the
            # private-path guard refuses to traverse a symlinked component.
            # Without it every test on this harness dies with
            # `PrivatePathError: link_or_non_regular` before its first assertion.
        ).resolve(strict=True)
        _created_dirs.append(user_data_dir)
    else:
        user_data_dir = Path(user_data_dir).resolve(strict=True)
        if not user_data_dir.is_dir():
            raise NotADirectoryError(user_data_dir)

    # task-1631: started (not entered via the `with ExitStack()` below) and
    # left running -- `LocalWatchlistsService.db_factory` (wired inside
    # `TldwCli._wire_watchlists_and_notifications_services`) is a lambda that
    # re-resolves `get_subscriptions_db_path()` fresh on every call, not once
    # at construction, so any call made after this function returns -- i.e.
    # every call the running screen makes -- must still see this same patch,
    # not the real, unpatched fallback. The eager, init-time consumers
    # (`subscriptions_db` / `WatchlistProjection` / `watchlist_bundle_service`,
    # all built while this patch is live either way) and the lazy
    # `db_factory` therefore now agree on one on-disk file for the app's
    # whole life. `drain_active_service_patches` (called by the root
    # conftest's autouse teardown) stops it once the test ends.
    subscriptions_patcher = patch_app_global(
        "get_subscriptions_db_path",
        return_value=user_data_dir / "subscriptions.sqlite",
    )
    subscriptions_patcher.start()
    _active_service_patches.append(subscriptions_patcher)

    # TASK-40321: the real context type, over a store in this app's sandbox.
    # Console's stock skill read leaves the UI loop only for a real
    # `RuntimePolicyContext` (`UI/Console_Modules/skill.py`); a stand-in kept
    # every factory app's discovery on the loop. Tests change the state with
    # `set_runtime_source_state`, which commits like the shipped app.
    def fake_runtime_policy(app):
        context = RuntimePolicyContext(
            RuntimeSourceState(active_source="local", server_configured=True),
            RuntimeSourceStateStore(user_data_dir / "runtime_policy.json"),
            publish=app._publish_runtime_policy_projection,
        )
        app.runtime_policy = context
        app._publish_runtime_policy_projection(context.state)
        return context

    # NOTE (task-15270): this stays synthetic while `app_config` above is
    # now the real sandbox config, so the two can disagree -- but only for
    # `tldw_chatbook.app`'s own reads, and only during `__init__` (this patch
    # is scoped to the ExitStack below). Every other module's
    # `get_cli_setting` already reads the sandbox config file, i.e. the same
    # source as `app_config`. Making this one honest too is a separate,
    # larger change: `app.py` reads `splash_screen.enabled`,
    # `general.default_theme`, the scheduling toggles and ~25 more through
    # it, all of which ship enabled-by-default in the config template, so
    # every app-building test would start booting splash screens and
    # background schedulers.
    def fake_cli_setting(_section, _key=None, default=None):
        if (
            _section == "general"
            and _key == "default_tab"
            and configured_default is not None
        ):
            return configured_default
        return default

    fake_app_config = build_test_app_config(
        first_run_setup_completed=first_run_setup_completed,
        overrides=config_overrides,
    )

    with ExitStack() as stack:
        for ctx in (
            patch_app_global("load_settings", return_value=fake_app_config),
            patch_app_global("get_cli_setting", side_effect=fake_cli_setting),
            patch_app_global("_open_profile_chachanotes", return_value=None),
            # task-32059: `__init__` stamps `[library.rail_state] lifecycle
            # = "unknown"` for a profile this run created, and the sandbox
            # creates one per test. A factory app that goes on to CLEAR
            # `library_new_profile_admission` (below) is pretending to be a
            # returning profile, so the creation-time stamp must not reach
            # its config file either -- the screen's own CLI fallback would
            # read it back and skip the Expanded default.
            patch(
                "tldw_chatbook.app.save_setting_to_cli_config",
                side_effect=(
                    save_setting_to_cli_config
                    if preserve_profile_admission
                    else (lambda *args, **kwargs: True)
                ),
            ),
            patch(
                "tldw_chatbook.app.ServerNotesWorkspaceService.from_config",
                return_value=MagicMock(),
            ),
            patch(
                "tldw_chatbook.app_service_wiring.ServerCharacterPersonaService.from_config",
                return_value=MagicMock(),
            ),
            patch.object(
                TldwCli,
                "_init_notes_service",
                lambda self, _user: setattr(self, "notes_service", None),
            ),
            patch.object(
                TldwCli,
                "_init_prompts_service",
                lambda self: setattr(self, "prompts_service_initialized", False),
            ),
            patch.object(
                TldwCli,
                "_init_providers_models",
                lambda self: setattr(self, "providers_models", {}),
            ),
            patch.object(
                TldwCli,
                "_init_media_db",
                lambda self: (
                    setattr(self, "media_db", None),
                    setattr(self, "_media_types_for_ui", ["All Media"]),
                ),
            ),
            patch(
                "tldw_chatbook.app.load_runtime_policy_for_app",
                side_effect=fake_runtime_policy,
            ),
            patch(
                "tldw_chatbook.app_service_wiring.get_notifications_db_path",
                return_value=":memory:",
            ),
            patch(
                "tldw_chatbook.app_service_wiring.get_research_db_path",
                return_value=user_data_dir / "research.sqlite",
            ),
            patch(
                "tldw_chatbook.app_service_wiring.get_writing_db_path",
                return_value=user_data_dir / "writing.sqlite",
            ),
            # TASK-33665: this path calls config's own get_user_data_dir, which
            # the app-module patch below does not reach.
            patch(
                "tldw_chatbook.app_service_wiring.get_library_collections_db_path",
                return_value=user_data_dir / "library_collections.sqlite",
            ),
            patch_app_global(
                "get_user_data_dir",
                return_value=user_data_dir,
            ),
            # TASK-33665: read in `__init__`, opened lazily on first TTS use.
            patch_app_global(
                "get_tts_profiles_db_path",
                return_value=user_data_dir / "tts_profiles.sqlite",
            ),
            patch(
                "tldw_chatbook.Video_Generation.video_store.get_user_data_dir",
                return_value=user_data_dir,
            ),
            patch(
                "tldw_chatbook.Video_Generation.video_store.get_video_store_policy",
                return_value=SimpleNamespace(
                    retention="session",
                    retention_ttl_hours=24,
                    max_store_mb=2048,
                ),
            ),
            patch(
                "tldw_chatbook.app_service_wiring.get_workspaces_db_path",
                return_value=user_data_dir / "workspaces.sqlite",
            ),
            patch(
                "tldw_chatbook.app_service_wiring.get_scheduled_tasks_db_path",
                return_value=user_data_dir / "scheduled_tasks.sqlite",
            ),
        ):
            stack.enter_context(ctx)
        app = TldwCli()
        _created_apps.append(app)
        handle = app._instance_lock_status.handle
        if handle is not None:
            _created_instance_locks.append(handle)
        for database in (
            app.local_library_collections_db,
            app.local_workspace_db,
            app.subscriptions_db,
            getattr(app.evaluation_orchestrator, "db", None),
        ):
            if database is not None:
                _created_databases.append(database)
        # PR-3 Task 4: the Library RAG answer worker runs a real provider
        # call automatically once a rag-mode retrieval settles -- no button
        # of its own. `LibraryScreen._library_rag_answer_chat_kwargs` treats
        # a present-but-not-callable `library_rag_answer_chat` as "generation
        # disabled", so setting it to None here keeps every pilot that never
        # opted in off the network (the default, when the attribute is
        # absent entirely, is the real `chat_api_call` -- which is what the
        # shipping app must use). A test that wants generation assigns its
        # own fake callable.
        app.library_rag_answer_chat = None
        # See `preserve_profile_admission` above: the config sandbox creates a
        # profile per test, so this flag is True for every factory-built app
        # and the Library rail answers it with the compact starter rail.
        if not preserve_profile_admission:
            app.library_new_profile_admission = False
            # ...and drop the same stamp from the in-memory snapshot: the
            # patch above keeps it off disk, this keeps it out of the dict
            # `LibraryScreen` reads first.
            library_config = app.app_config.get("library")
            if isinstance(library_config, dict):
                rail_state = library_config.get("rail_state")
                if isinstance(rail_state, dict):
                    rail_state.pop("lifecycle", None)
        return app
