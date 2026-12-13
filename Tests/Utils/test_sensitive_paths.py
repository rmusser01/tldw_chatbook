from pathlib import Path

import pytest

from tldw_chatbook.Utils.sensitive_paths import (
    SensitiveExclusion,
    find_root_binding_conflict,
    is_sensitive_path,
    merge_sensitive_context,
    refuses_new_directory_chain,
    resolve_sensitive_context,
    sensitive_exclusions_under,
)

pytestmark = pytest.mark.bootstrap_profile


@pytest.mark.parametrize(
    "path",
    [
        "~/.ssh/id_rsa",
        "~/.aws/credentials",
        "~/.gnupg/secring.gpg",
    ],
)
def test_credential_and_app_state_paths_are_refused(path):
    """read_file carries only the ``reads`` risk tag, which floors to
    ``ask`` rather than blocking outright -- this denylist is the backstop
    that keeps a private key from ever reaching a persisted transcript that
    may be sent to any provider, independent of the permission gate.
    """
    assert is_sensitive_path(Path(path).expanduser())


def test_ordinary_paths_are_allowed(tmp_path):
    assert not is_sensitive_path(tmp_path / "notes.md")


def test_config_toml_is_refused_via_the_actually_used_path(monkeypatch):
    """Finding 3 (substrate review): the app's own config.toml location
    honors ``TLDW_CONFIG_PATH`` (``config._get_effective_config_path()``),
    so a hardcoded ``~/.config/tldw_cli/config.toml`` literal misses the
    file actually holding the user's API keys whenever that override is
    set -- as it always is throughout this project's own test suite (see
    ``Tests/conftest.py``'s autouse environment-isolation fixture). This
    derives the path the SAME way the app does, then re-derives it again
    after retargeting the override, so drift in either direction would
    fail this test.
    """
    from tldw_chatbook import config as app_config

    # The path already in effect via this test's isolated TLDW_CONFIG_PATH.
    assert is_sensitive_path(app_config._get_effective_config_path())


def test_config_toml_override_is_followed_when_retargeted(tmp_path, monkeypatch):
    """A DIFFERENT ``TLDW_CONFIG_PATH`` must be tracked on the very next
    call, not just the one already active for this test process -- proving
    resolution happens at call time, not from a value baked in earlier.
    """
    from tldw_chatbook import config as app_config

    retargeted = tmp_path / "elsewhere" / "config.toml"
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(retargeted))

    assert app_config._get_effective_config_path() == retargeted.resolve()
    assert is_sensitive_path(retargeted)


def _real_control_plane_service():
    """Build a real ``UnifiedMCPControlPlaneService`` wired to a real,
    default-path ``LocalMCPStore`` -- the same store shape ``app.py``
    constructs -- so ``.permission_store``/``.execution_log`` derive their
    paths through the actual production property, not a re-typed literal.

    Returns:
        A ``UnifiedMCPControlPlaneService`` with no server/target/context
        collaborators wired in (irrelevant to path derivation).
    """
    from types import SimpleNamespace

    from tldw_chatbook.MCP.local_store import LocalMCPStore
    from tldw_chatbook.MCP.unified_control_plane_service import (
        UnifiedMCPControlPlaneService,
    )

    # No explicit path: TASK-855 made this default derive from
    # get_user_data_dir(), the same directory app.py passes explicitly.
    store = LocalMCPStore()
    return UnifiedMCPControlPlaneService(
        local_service=SimpleNamespace(store=store),
        server_service=None,
        target_store=None,
        context_store=None,
    )


def test_mcp_permission_store_is_refused_via_the_actually_used_path():
    """Finding 1 (CRITICAL, substrate review): the permission store's real
    path was never ``~/.config/tldw_cli/mcp_permissions.json`` on any real
    install -- the app builds it under ``get_user_data_dir()``. Reads the
    path off the LIVE ``UnifiedMCPControlPlaneService.permission_store``
    property (the actual object the app constructs and consults) rather
    than re-typing its ``Path(store.path).with_name(...)`` derivation here:
    if ``permission_store``'s own logic ever changes (e.g. app.py nests
    ``local_mcp_store.json`` into a subdirectory), this test tracks it
    automatically instead of drifting alongside it the way a re-spelled
    literal would -- the original bug's exact failure mode.
    """
    service = _real_control_plane_service()

    permissions_path = service.permission_store.path

    assert is_sensitive_path(permissions_path)


def test_mcp_permission_store_companions_are_refused():
    """The execution-audit log and the local server-definitions store carry
    the same class of gate-relevant state as the permission store (server
    definitions + env, and the decision audit trail). Both paths are read
    off the live service/store objects under test, not re-spelled.
    """
    service = _real_control_plane_service()

    assert is_sensitive_path(service.local_service.store.path)
    assert is_sensitive_path(service.execution_log.path)


def test_matching_is_by_resolved_ancestry_not_substring(tmp_path):
    """`~/.sshfoo` is not `~/.ssh`."""
    assert not is_sensitive_path(Path("~/.sshfoo/file").expanduser())


def test_symlink_into_a_sensitive_dir_cannot_smuggle_a_path_past_the_check(
    tmp_path, monkeypatch
):
    """A symlink pointing INTO ``~/.ssh`` must still resolve as sensitive.

    An innocent-looking path is refused whenever following it lands inside a
    denylisted directory -- comparison happens after ``Path.resolve()``, not
    on the literal string the caller passed in.
    """
    monkeypatch.setenv("HOME", str(tmp_path))
    real_ssh = tmp_path / ".ssh"
    real_ssh.mkdir()
    (real_ssh / "id_rsa").write_text("fake-key-material")

    innocent_looking = tmp_path / "harmless.txt"
    innocent_looking.symlink_to(real_ssh / "id_rsa")

    assert is_sensitive_path(innocent_looking)


def test_this_apps_own_sqlite_dbs_are_refused():
    """Finding 2: the app's SQLite DBs live under
    ``config.get_user_data_dir()`` -- a SIBLING of ``~/.config/tldw_cli``
    (not beneath it) -- so the static ``_SENSITIVE_DIRS``/``_SENSITIVE_FILES``
    entries cannot express their location. Resolution goes through the
    app's own accessors (``config.get_*_db_path``), not a hardcoded path.

    `Tests/conftest.py`'s autouse environment-isolation fixture already
    redirects HOME (and hence ``get_user_data_dir()``) to a per-test tmp
    directory, so this does not touch the real user's data.
    """
    from tldw_chatbook import config as app_config

    for accessor_name in (
        "get_chachanotes_db_path",
        "get_prompts_db_path",
        "get_media_db_path",
    ):
        db_path = getattr(app_config, accessor_name)()
        assert is_sensitive_path(db_path), f"{accessor_name}() should be sensitive"


def test_ordinary_file_inside_the_default_sandbox_subdirectory_is_still_allowed():
    """Finding 2 (substrate review) denies files sitting DIRECTLY inside
    ``get_user_data_dir()``, but that must not blanket the whole tree:
    the default file-tool sandbox root nested inside it
    (``<user data dir>/tool_sandbox``) is a DIRECTORY, not a direct-child
    file, so an ordinary file placed inside IT stays reachable -- this is
    what keeps the shipped default sandbox usable at all.
    """
    from tldw_chatbook import config as app_config

    user_data_dir = app_config.get_user_data_dir()
    sandbox_root = user_data_dir / "tool_sandbox"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    nested = sandbox_root / "notes.md"

    assert not is_sensitive_path(nested)


def test_arbitrary_direct_child_file_of_user_data_dir_is_now_refused():
    """Finding 2 (substrate review): a live enumeration of
    ``get_user_data_dir()`` found several state files ALLOWED purely
    because nothing enumerated them by name (``agent_runs.db``,
    ``evals.db``, ``local_mcp_store.json``, ``tldw_cli_app.log``, ...).
    Rather than extend the enumeration (which will always trail whatever
    the app creates there next), any FILE sitting directly in the user
    data directory is refused -- proven here with a name that is
    deliberately NOT one of the enumerated DBs or MCP files, showing this
    is a rule, not a list.
    """
    from tldw_chatbook import config as app_config

    user_data_dir = app_config.get_user_data_dir()
    arbitrary_file = user_data_dir / "some_future_state_file.db"

    # Refused even before the file exists (a write_file target), and once
    # it does.
    assert is_sensitive_path(arbitrary_file)
    arbitrary_file.write_text("marker")
    assert is_sensitive_path(arbitrary_file)


@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal"])
def test_db_sidecar_files_are_refused(suffix):
    """Several of this app's DBs run WAL mode, which writes ``-wal``/``-shm``
    sidecars next to the ``.db`` file (``-journal`` under the default
    rollback-journal mode). Each carries the same class of recent data as
    the database itself, so exact-equality matching on the ``.db`` path
    alone left them unreached -- ``chachanotes.db-wal`` is not equal to
    ``chachanotes.db``. Under a sandbox root widened to contain the user
    data directory (the exact misconfiguration the DB denial guards
    against), an unfixed ``read_file`` could still recover recent rows from
    the sidecar even though the ``.db`` path itself was refused.
    """
    from tldw_chatbook import config as app_config

    db_path = app_config.get_chachanotes_db_path()
    sidecar = db_path.with_name(db_path.name + suffix)
    assert is_sensitive_path(sidecar)


def test_db_sidecar_matching_is_exact_not_a_loose_prefix(tmp_path, monkeypatch):
    """A file that merely *starts with* a DB's name is a different file.

    ``chachanotes.db.backup-2026`` and ``chachanotes.db2`` both begin with
    ``chachanotes.db`` but are not one of the three sidecar names this
    module constructs, and must stay allowed. Over-denying them would be
    harmless in itself, but it would signal the match is a loose prefix
    rather than the exact sidecar-name construction the design calls for.

    The DB accessor is monkeypatched to a ``tmp_path`` location OUTSIDE
    ``get_user_data_dir()`` so this stays a clean test of sidecar-name
    exactness alone -- inside the user data directory, Finding 2's
    direct-child-file rule would ALSO refuse these lookalikes (for an
    unrelated reason), which would mask a regression in the exact-match
    logic this test exists to pin.
    """
    from tldw_chatbook import config as app_config

    db_path = tmp_path / "elsewhere" / "tldw_chatbook_ChaChaNotes.db"
    monkeypatch.setattr(app_config, "get_chachanotes_db_path", lambda: db_path)

    lookalike_backup = db_path.with_name(db_path.name + ".backup-2026")
    lookalike_numbered = db_path.with_name(db_path.name + "2")

    assert not is_sensitive_path(lookalike_backup)
    assert not is_sensitive_path(lookalike_numbered)


def test_all_eleven_db_accessors_resolve_to_sensitive_paths():
    """Full coverage of dev's ``_DB_PATH_ACCESSOR_NAMES`` list -- every
    accessor `Utils.sensitive_paths` enumerates must itself be refused,
    not just the three ChaChaNotes/Prompts/Media DBs covered above.
    """
    from tldw_chatbook import config as app_config
    from tldw_chatbook.Utils.sensitive_paths import _DB_PATH_ACCESSOR_NAMES

    for accessor_name in _DB_PATH_ACCESSOR_NAMES:
        accessor = getattr(app_config, accessor_name)
        db_path = accessor()
        assert is_sensitive_path(db_path), f"{accessor_name}() should be sensitive"


def test_unresolvable_path_fails_closed(monkeypatch):
    """A path that cannot be resolved (e.g. ``Path.resolve`` raising) must
    be treated as sensitive rather than silently allowed."""
    import tldw_chatbook.Utils.sensitive_paths as sensitive_paths

    def _raise(_path_str):
        return None

    monkeypatch.setattr(sensitive_paths, "_resolved", _raise)
    assert is_sensitive_path(Path("/does/not/matter"))


def test_nul_byte_path_fails_closed_for_real():
    """TASK-847: the fail-closed guarantee must hold for a resolution
    failure of ANY kind, not just the ones ``_resolved`` used to catch.

    ``Path("bad\\x00path").resolve()`` raises ``ValueError`` (an embedded
    NUL byte), not ``OSError``/``RuntimeError`` -- narrowing ``_resolved``'s
    except clause to those two let this case escape ``is_sensitive_path``
    as an uncaught exception instead of the promised ``True``. Exercises
    the real (unmocked) resolution path end to end, unlike the
    monkeypatched test above, so a future narrowing of that except clause
    would be caught here even if it still covered ``OSError``/``RuntimeError``.
    """
    assert is_sensitive_path(Path("bad\x00path"))


def test_context_reuse_matches_fresh_resolution(tmp_path):
    """A caller-supplied ``SensitivePathContext`` must agree with the
    default (``context=None``) fresh-resolution path for the same candidate."""
    from tldw_chatbook.Utils.sensitive_paths import resolve_sensitive_context

    ctx = resolve_sensitive_context()
    ordinary = tmp_path / "notes.md"
    assert is_sensitive_path(ordinary, context=ctx) == is_sensitive_path(ordinary)

    from tldw_chatbook import config as app_config

    db_path = app_config.get_chachanotes_db_path()
    assert is_sensitive_path(db_path, context=ctx) == is_sensitive_path(db_path)


# ---------------------------------------------------------------------------
# TASK-848: the skill trust/grant store (audit CRITICAL-3).
# ---------------------------------------------------------------------------


def test_skill_trust_store_paths_are_refused_via_the_actually_used_accessors():
    """Audit CRITICAL-3 / TASK-848 AC#2 + AC#4.

    ``get_user_data_dir() / "skills"`` is one of the existing-directory
    exemptions the direct-child-file rule carves out, so everything nested
    under it -- including ``skills/trust/`` -- used to inherit that
    exemption with nothing refusing it specifically. Every path here is
    derived from the SAME functions ``app.py`` calls to build the live
    ``SkillTrustStore`` (``default_local_skills_store_dir`` +
    ``default_trust_store_dir``) and from ``SkillTrustStore``'s own
    ``manifest_path``/``snapshots_dir`` properties -- never a re-spelled
    ``skills/trust`` literal, so this can't silently drift back to
    matching nothing the way the MCP permission-store literal once did.
    """
    from tldw_chatbook import config as app_config
    from tldw_chatbook.Skills_Interop.local_skills_service import (
        default_local_skills_store_dir,
    )
    from tldw_chatbook.Skills_Interop.skill_trust_service import (
        _SCRIPT_GRANTS_FILENAME,
    )
    from tldw_chatbook.Skills_Interop.skill_trust_store import (
        MARKER_FILENAME,
        FileSkillTrustGenerationMarkerStore,
        SkillTrustStore,
        default_trust_store_dir,
    )

    user_data_dir = app_config.get_user_data_dir()
    local_skills_store_dir = default_local_skills_store_dir(user_data_dir)
    trust_store_dir = default_trust_store_dir(local_skills_store_dir)

    store = SkillTrustStore(
        store_dir=trust_store_dir,
        marker_store=FileSkillTrustGenerationMarkerStore(
            trust_store_dir / MARKER_FILENAME, store_dir=trust_store_dir
        ),
    )

    assert is_sensitive_path(store.manifest_path), "skill_trust_manifest.json"
    assert is_sensitive_path(store.store_dir / _SCRIPT_GRANTS_FILENAME), (
        "skill_script_grants.json (the plain, unauthenticated script-execution grant file)"
    )
    assert is_sensitive_path(store.store_dir / MARKER_FILENAME), (
        "generation_marker.json"
    )
    assert is_sensitive_path(store.snapshots_dir / "some-snapshot-id.json"), (
        "a file nested inside snapshots/"
    )


def test_skills_directory_itself_stays_reachable_outside_the_trust_carve_out():
    """The ``skills/`` container exemption must still hold for everything
    OTHER than the ``trust`` subtree -- this carve-out is deliberately
    narrow, not a blanket refusal of the whole ``skills`` directory.
    """
    from tldw_chatbook import config as app_config
    from tldw_chatbook.Skills_Interop.local_skills_service import (
        default_local_skills_store_dir,
    )

    local_skills_store_dir = default_local_skills_store_dir(
        app_config.get_user_data_dir()
    )
    sibling_skill_file = local_skills_store_dir / "skills" / "some-skill" / "SKILL.md"

    assert not is_sensitive_path(sibling_skill_file)


# ---------------------------------------------------------------------------
# TASK-848: config.toml's .bak/.tmp sidecars, and the effective config
# directory's direct-child-file rule more generally (audit CRITICAL-4).
# ---------------------------------------------------------------------------


def test_config_toml_bak_and_tmp_sidecars_are_refused():
    """Audit CRITICAL-4 / TASK-848 AC#3 + AC#4.

    ``UI/Screens/settings_screen.py``'s Advanced config save writes a
    full plaintext ``.bak`` backup before overwriting, plus a ``.tmp``
    during the atomic swap -- both byte-identical to the live config,
    API keys included. Derived from ``config._get_effective_config_path()``
    (the same accessor the app itself uses, honoring ``TLDW_CONFIG_PATH``),
    never a hardcoded ``~/.config/tldw_cli/config.toml`` literal.
    """
    from tldw_chatbook import config as app_config

    config_path = app_config._get_effective_config_path()
    bak = config_path.with_name(config_path.name + ".bak")
    tmp = config_path.with_name(config_path.name + ".tmp")

    assert is_sensitive_path(bak)
    assert is_sensitive_path(tmp)


def test_any_other_file_directly_in_the_effective_config_dir_is_refused():
    """TASK-848 AC#3: not just the two named sidecar suffixes -- ANY file
    sitting directly in the effective config directory is refused, the
    same generalization the user-data-dir rule already applies (a hand-made
    backup under an arbitrary name, e.g. ``config.toml.pre-lab-cleanup``,
    was found unprotected on the audit machine; an enumeration of specific
    suffixes would have missed it too).
    """
    from tldw_chatbook import config as app_config

    config_dir = app_config._get_effective_config_path().parent
    arbitrary_file = config_dir / "config.toml.pre-lab-cleanup"

    assert is_sensitive_path(arbitrary_file)


def test_existing_directory_directly_in_the_effective_config_dir_stays_reachable():
    """The direct-child-file rule must not blanket the whole effective
    config directory: an existing DIRECTORY placed directly inside it
    (mirroring the real ``feed_cache``/``themes``/``tokenizers``
    directories this app already writes there) stays reachable, the same
    directory/file distinction the user-data-dir rule already makes for
    ``tool_sandbox``.
    """
    from tldw_chatbook import config as app_config

    config_dir = app_config._get_effective_config_path().parent
    existing_subdir = config_dir / "themes"
    existing_subdir.mkdir(parents=True, exist_ok=True)
    nested_file = existing_subdir / "custom.css"

    assert not is_sensitive_path(nested_file)


# ---------------------------------------------------------------------------
# TASK-848 AC#1: vector-store and sibling-profile paths, under a widened
# sandbox root.
# ---------------------------------------------------------------------------


def test_chroma_vector_store_file_is_refused():
    """``chromadb`` is one of the existing-directory container exemptions
    (it must stay reachable so the file tools can list/traverse it), but
    ``chroma.sqlite3`` itself -- plaintext chunks of the same conversations
    and notes ``ChaChaNotes.db`` protects -- was never covered by any rule.
    Derived from the app's own
    ``RAG_Search.simplified.config.default_chroma_persist_directory()``
    accessor (which also honors ``RAG_PERSIST_DIR``/config overrides),
    never a hardcoded ``<user data dir>/chromadb`` literal.
    """
    from tldw_chatbook.RAG_Search.simplified.config import (
        default_chroma_persist_directory,
    )

    chroma_dir = default_chroma_persist_directory()
    chroma_dir.mkdir(parents=True, exist_ok=True)
    chroma_sqlite = chroma_dir / "chroma.sqlite3"

    assert is_sensitive_path(chroma_sqlite)

    # The container directory itself, and an existing per-collection
    # subdirectory nested inside it, must both stay reachable -- only a
    # same-level FILE is refused.
    assert not is_sensitive_path(chroma_dir)
    collection_dir = chroma_dir / "some-collection-uuid"
    collection_dir.mkdir(exist_ok=True)
    assert not is_sensitive_path(collection_dir)


def test_rag_profile_file_is_refused():
    """A RAG profile file dropped directly in ``rag_profiles/`` holds
    plaintext RAG/embedding-provider config -- refused via
    ``RAG_Search.config_profiles.default_rag_profiles_dir()``, the app's
    own accessor (also what ``ConfigProfileManager`` itself now calls for
    its default), never a re-spelled ``rag_profiles`` literal.
    """
    from tldw_chatbook.RAG_Search.config_profiles import default_rag_profiles_dir

    profiles_dir = default_rag_profiles_dir()
    profiles_dir.mkdir(parents=True, exist_ok=True)
    profile_file = profiles_dir / "my_custom_profile.json"

    assert is_sensitive_path(profile_file)
    assert not is_sensitive_path(profiles_dir)


# ---------------------------------------------------------------------------
# TASK-849: an agent-created directory must not shadow a not-yet-created
# state file.
# ---------------------------------------------------------------------------


def test_an_already_existing_directory_still_reads_as_an_ordinary_container():
    """Documents the deliberate boundary of this fix, so it isn't mistaken
    for a regression later: ``is_sensitive_path``'s "is this an existing
    directory" gate is UNCHANGED -- an ALREADY-EXISTING directory named
    ``search_history.db`` (e.g. one that predates this fix, or was created
    by some other means) still reads as an ordinary reachable container,
    exactly like ``tool_sandbox``/``chromadb``/etc. There is no way to
    distinguish "this existing directory is a legitimate container" from
    "this existing directory is an illegitimate collision" by name alone
    without reintroducing the enumeration this rule deliberately avoids
    (see the module docstring). The actual fix is at CREATION time instead
    -- see ``test_refuses_new_directory_chain_blocks_the_collision`` below
    and ``test_write_file_refuses_to_plant_a_directory_shadowing_a_state_file``
    in ``Tests/Tools/test_file_tool_sandbox.py`` for the reachable
    end-to-end path an agent could otherwise use to create one.
    """
    from tldw_chatbook import config as app_config

    user_data_dir = app_config.get_user_data_dir()
    user_data_dir.mkdir(parents=True, exist_ok=True)
    shadow_dir = user_data_dir / "search_history.db"
    shadow_dir.mkdir(parents=True, exist_ok=True)

    try:
        assert not is_sensitive_path(shadow_dir)
    finally:
        shadow_dir.rmdir()


def test_refuses_new_directory_chain_blocks_the_collision():
    """``refuses_new_directory_chain`` is the guard ``WriteFileTool``
    consults BEFORE calling ``Path.mkdir(parents=True)`` -- unlike
    ``is_sensitive_path`` on the shadow directory itself (which only helps
    once the collision already exists on disk), this must refuse it before
    it is ever created, walking every not-yet-existing ancestor.
    """
    from tldw_chatbook import config as app_config

    user_data_dir = app_config.get_user_data_dir()
    user_data_dir.mkdir(parents=True, exist_ok=True)

    # A brand-new, multi-level target: neither `search_history.db` nor
    # `sub` exists yet. The collision is at `search_history.db` (one level
    # deep), not at the leaf `sub` -- the walk must catch it there, not
    # only when the leaf itself happens to be the direct child.
    target = user_data_dir / "search_history.db" / "sub" / "note.txt"

    assert refuses_new_directory_chain(target.parent)
    assert not (user_data_dir / "search_history.db").exists()


# ---------------------------------------------------------------------------
# TASK-857: the folder-binding reachability gate (``find_root_binding_conflict``).
# ---------------------------------------------------------------------------


def test_find_root_binding_conflict_when_root_is_a_sensitive_dir():
    """``root`` resolving exactly to one of the fixed sensitive directories
    (e.g. ``~/.ssh``) must be reported -- ``is_sensitive_path`` alone would
    also catch this candidate, but the binding gate needs the conflicting
    path back, not just a bool, so it can name it in its own message.
    """
    ssh_dir = Path("~/.ssh").expanduser()
    ssh_dir.mkdir(parents=True, exist_ok=True)

    conflict = find_root_binding_conflict(ssh_dir.resolve())

    assert conflict == ssh_dir.resolve()


def test_find_root_binding_conflict_when_root_is_the_user_data_dir():
    """``root`` resolving exactly to ``get_user_data_dir()`` must be
    reported as itself (case (1): "root IS the protected path"), not as
    some unrelated descendant like the skill-trust subtree -- see the
    priority-ordering note in ``find_root_binding_conflict``'s docstring.
    """
    from tldw_chatbook import config as app_config

    user_data_dir = app_config.get_user_data_dir()
    user_data_dir.mkdir(parents=True, exist_ok=True)

    conflict = find_root_binding_conflict(user_data_dir)

    assert conflict == user_data_dir


def test_find_root_binding_conflict_when_root_is_nested_inside_a_container():
    """A subdirectory of ``get_user_data_dir()`` must be reported as a
    conflict too -- it doesn't look sensitive by name, but binding it would
    grant blanket, recursive reachability under an app-state directory.
    """
    from tldw_chatbook import config as app_config

    user_data_dir = app_config.get_user_data_dir()
    nested = user_data_dir / "some_subdir"
    nested.mkdir(parents=True, exist_ok=True)

    conflict = find_root_binding_conflict(nested)

    assert conflict == user_data_dir


def test_find_root_binding_conflict_when_root_contains_a_container():
    """The reverse direction: ``root`` itself doesn't look sensitive, but
    it is coarse enough to CONTAIN ``get_user_data_dir()`` as a descendant.
    """
    from tldw_chatbook import config as app_config

    user_data_dir = app_config.get_user_data_dir()
    user_data_dir.mkdir(parents=True, exist_ok=True)
    ancestor = user_data_dir.parent

    conflict = find_root_binding_conflict(ancestor)

    assert conflict == user_data_dir


def test_find_root_binding_conflict_is_none_for_an_ordinary_folder(tmp_path):
    """No regression on the common case: an ordinary project folder
    unrelated to any of this app's own state has no conflict."""
    ordinary = tmp_path / "ordinary-project"
    ordinary.mkdir()

    assert find_root_binding_conflict(ordinary) is None


def test_refuses_new_directory_chain_allows_existing_containers():
    """Existing container subdirectories under the user data dir (and any
    brand-new subdirectory nested inside one of them) must stay reachable
    -- the whole point of gating on "does this already exist", not a name.
    """
    from tldw_chatbook import config as app_config

    user_data_dir = app_config.get_user_data_dir()
    sandbox_root = user_data_dir / "tool_sandbox"
    sandbox_root.mkdir(parents=True, exist_ok=True)

    # The container itself already exists.
    assert not refuses_new_directory_chain(sandbox_root)

    # A brand-new subdirectory nested inside an EXISTING container is not
    # itself a direct child of the user data dir, so it must stay allowed.
    new_nested_dir = sandbox_root / "brand_new_subdir"
    assert not refuses_new_directory_chain(new_nested_dir)


# ---------------------------------------------------------------------------
# Workspace-binding exclusions (spec 2026-09-20): user-exclusion folding into
# SensitivePathContext via ``merge_sensitive_context`` (spec §2 injection
# point).
# ---------------------------------------------------------------------------


def test_merged_dir_refuses_path_and_children(tmp_path: Path):
    excluded = tmp_path / "secrets"
    base = resolve_sensitive_context()
    merged = merge_sensitive_context(base, extra_dirs=(excluded,))
    assert is_sensitive_path(excluded / "key.pem", context=merged)
    assert is_sensitive_path(excluded, context=merged)


def test_merged_file_refuses_exact_path_only(tmp_path: Path):
    excluded = tmp_path / "notes.txt"
    merged = merge_sensitive_context(
        resolve_sensitive_context(), extra_files=(excluded,)
    )
    assert is_sensitive_path(excluded, context=merged)
    assert not is_sensitive_path(tmp_path / "other.txt", context=merged)


def test_merge_feeds_exclusions_under_root(tmp_path: Path):
    root = tmp_path
    excluded_dir = root / "build"
    excluded_file = root / ".env.local"
    merged = merge_sensitive_context(
        resolve_sensitive_context(),
        extra_files=(excluded_file,),
        extra_dirs=(excluded_dir,),
    )
    entries = sensitive_exclusions_under(root, context=merged)
    assert SensitiveExclusion("subtree", "build") in entries
    assert SensitiveExclusion("file", ".env.local") in entries


def test_merge_dedupes_casefold(tmp_path: Path):
    excluded = tmp_path / "Secrets"
    merged = merge_sensitive_context(
        merge_sensitive_context(resolve_sensitive_context(), extra_dirs=(excluded,)),
        extra_dirs=(tmp_path / "secrets",),
    )
    assert merged.dirs.count(excluded.resolve()) == 1


def test_merge_preserves_base_entries():
    base = resolve_sensitive_context()
    merged = merge_sensitive_context(base)
    assert merged == base


def test_plugin_authority_artifacts_use_protected_production_accessor():
    from tldw_chatbook import config as app_config
    from tldw_chatbook.Plugins.authority_store import default_plugin_authority_dir
    from tldw_chatbook.Skills_Interop.local_skills_service import (
        default_local_skills_store_dir,
    )

    root = default_plugin_authority_dir(
        default_local_skills_store_dir(app_config.get_user_data_dir())
    )
    for relative in (
        "metadata.json",
        "generation_marker.json",
        "snapshots/digest.json",
        "intents/op.json",
        "certificates/op.json",
    ):
        assert is_sensitive_path(root / relative), relative
    assert is_sensitive_path(root.parent / "plugins-reset-archive" / "metadata.json")


# ---------------------------------------------------------------------------
# TASK-44940: the Raw CLI's run-log directory, once it exists. The direct-child
# rule exempts every EXISTING directory in the user data directory, so once the
# Raw CLI owner created ``.local-command-runs`` nothing refused it or the
# command text and output logged under it.
# ---------------------------------------------------------------------------

RAW_CLI_LOG_MARKER = "RAW-CLI-LOG-SECRET-44940"


@pytest.fixture
def raw_cli_run_log():
    """Write one Raw CLI run log the way the Raw CLI controller does.

    The owner creates its directory in the user data directory, then a
    ``RunLogWriter`` rooted there binds, appends and closes (see
    ``UI/Console_Modules/raw_cli.py``). This module's profile is shared, so
    the tree and anything planted beside it are removed afterwards.

    Yields:
        ``(container, run_dir)``.
    """
    import os
    import shutil

    from tldw_chatbook import config as app_config
    from tldw_chatbook.Agents.run_log import RunLogWriter
    from tldw_chatbook.Chat.console_raw_cli import (
        LOCAL_COMMAND_RUN_LOG_DIR,
        create_local_command_log_container,
    )

    root = app_config.get_user_data_dir()
    link = root / "linked-runs"
    assert root.resolve().is_relative_to(Path(os.environ["HOME"]).resolve())
    container = create_local_command_log_container(root)
    try:
        writer = RunLogWriter(root=root, dir_name=LOCAL_COMMAND_RUN_LOG_DIR)
        writer.bind("raw-cli-run")
        assert writer.is_active, "the Raw CLI writer must still bind its own directory"
        writer.append(
            run_id="raw-cli-run",
            kind="local_command",
            type="tool_result",
            content=RAW_CLI_LOG_MARKER,
            tool="raw_cli",
            status="done",
        )
        writer.write_manifest({"status": "done"})
        writer.close()
        assert writer.log_dir == container / "raw-cli-run"
        yield container, writer.log_dir
    finally:
        if link.is_symlink():
            link.unlink()
        shutil.rmtree(container)


def test_the_raw_cli_run_log_tree_is_refused_once_it_exists(raw_cli_run_log):
    from tldw_chatbook import config as app_config

    container, run_dir = raw_cli_run_log

    # One accessor, the owner's directory and the writer's dotted name agree.
    assert container == app_config.get_local_command_run_log_dir()
    assert container.is_dir()
    assert RAW_CLI_LOG_MARKER in (run_dir / "logs.0001.txt").read_text("utf-8")
    for path in (
        container,
        container / ".gitignore",
        run_dir,
        run_dir / "logs.0001.txt",
        run_dir / "MANIFEST",
        run_dir / "not-yet" / "deeper.txt",
    ):
        assert is_sensitive_path(path), path
    # The carve-out is this one directory, not the user data directory's
    # other containers.
    sandbox = app_config.get_user_data_dir() / "tool_sandbox"
    sandbox.mkdir(exist_ok=True)
    assert not is_sensitive_path(sandbox / "note.txt")


def test_every_consumer_of_the_rule_refuses_the_raw_cli_run_log_tree(raw_cli_run_log):
    from tldw_chatbook import config as app_config

    container, run_dir = raw_cli_run_log
    user_data_dir = app_config.get_user_data_dir()

    # git_* pathspecs, the workspace worker and the project-index scans.
    assert SensitiveExclusion(
        "subtree", f"{user_data_dir.name}/{container.name}"
    ) in sensitive_exclusions_under(user_data_dir.parent)
    assert SensitiveExclusion("subtree", "") in sensitive_exclusions_under(container)
    # Folder binding and notes sync name the directory itself.
    assert find_root_binding_conflict(run_dir) == container.resolve()
    # write_file/fs_mkdir's new-directory guard, though the container exists.
    assert refuses_new_directory_chain(container / "agent-planted" / "nested")


def test_the_writer_context_drops_only_the_raw_cli_directory(raw_cli_run_log):
    from tldw_chatbook import config as app_config
    from tldw_chatbook.Utils.sensitive_paths import app_private_run_log_context

    container, run_dir = raw_cli_run_log
    user_data_dir = app_config.get_user_data_dir()
    agent = resolve_sensitive_context()

    private = app_private_run_log_context(container, agent)

    assert private is not None
    assert container.resolve() in agent.dirs
    assert container.resolve() not in private.dirs
    assert is_sensitive_path(run_dir / "logs.0001.txt", context=agent)
    assert not is_sensitive_path(run_dir / "logs.0001.txt", context=private)
    # Outside the directory the two contexts decide every path the same way.
    for path in (
        Path("~/.ssh/id_rsa").expanduser(),
        app_config._get_effective_config_path(),
        app_config.get_chachanotes_db_path(),
        user_data_dir / "mcp_permissions.json",
        user_data_dir / "new-state.json",
        user_data_dir / "local-command-runs",
        user_data_dir / "tool_sandbox" / "note.txt",
        user_data_dir / "skills" / "trust" / "skill_script_grants.json",
    ):
        assert is_sensitive_path(path, context=private) == is_sensitive_path(
            path, context=agent
        ), path
    # Only the directory itself gets it: not a path inside it, a sibling, or
    # a link to it.
    link = user_data_dir / "linked-runs"
    link.symlink_to(container, target_is_directory=True)
    for base in (run_dir, user_data_dir / "tool_sandbox", link):
        assert app_private_run_log_context(base, agent) is None, base


def test_the_writer_still_cannot_create_the_raw_cli_directory_itself():
    """The owner creates the directory (TASK-44900); the writer's context does
    not lift the direct-child rule that refuses a new name there."""
    from tldw_chatbook import config as app_config
    from tldw_chatbook.Agents.run_log import RunLogWriter
    from tldw_chatbook.Chat.console_raw_cli import LOCAL_COMMAND_RUN_LOG_DIR
    from tldw_chatbook.Utils.sensitive_paths import app_private_run_log_context

    container = app_config.get_local_command_run_log_dir()
    assert not container.exists()

    private = app_private_run_log_context(container)
    assert private is not None
    assert is_sensitive_path(container, context=private)

    writer = RunLogWriter(
        root=app_config.get_user_data_dir(), dir_name=LOCAL_COMMAND_RUN_LOG_DIR
    )
    writer.bind("raw-cli-run")
    assert not writer.is_active
    assert not container.exists()


def test_an_app_private_writer_binds_only_the_protected_directory(
    raw_cli_run_log, tmp_path
):
    """The Raw CLI's writer fails closed anywhere the rule does not protect."""
    import stat

    from tldw_chatbook import config as app_config
    from tldw_chatbook.Agents.run_log import RunLogWriter
    from tldw_chatbook.Chat.console_raw_cli import LOCAL_COMMAND_RUN_LOG_DIR

    container, _run_dir = raw_cli_run_log
    protected = RunLogWriter(
        root=app_config.get_user_data_dir(),
        dir_name=LOCAL_COMMAND_RUN_LOG_DIR,
        app_private=True,
    )
    protected.bind("second-run")
    assert protected.is_active
    assert stat.S_IMODE((container / "second-run").stat().st_mode) == 0o700

    # Another profile's directory of the same name: no rule protects it.
    elsewhere = tmp_path / "other-profile" / container.name
    elsewhere.mkdir(parents=True, mode=0o700)
    refused = RunLogWriter(
        root=elsewhere.parent, dir_name=LOCAL_COMMAND_RUN_LOG_DIR, app_private=True
    )
    refused.bind("elsewhere-run")
    assert not refused.is_active
    assert list(elsewhere.iterdir()) == []
    # The same bind without the requirement writes there: it is what refuses.
    unprotected = RunLogWriter(
        root=elsewhere.parent, dir_name=LOCAL_COMMAND_RUN_LOG_DIR
    )
    unprotected.bind("elsewhere-run")
    assert unprotected.is_active
