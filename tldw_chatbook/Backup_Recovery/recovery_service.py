"""One app-owned worker composes existing local recovery engines."""

import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from dataclasses import replace as dc_replace
from pathlib import Path
from threading import Event, Lock, RLock
from types import MappingProxyType
from typing import TYPE_CHECKING
from uuid import uuid4

from tldw_chatbook.Utils.platform_files import os

from . import archive_reader
from .limits import ArchiveLimits
from .native_files import create_private_directory, pinned_directory
from .recovery_copies import hold_recovery_copy, list_recovery_copies
from .service_storage import default_control_root, ensure_storage

if TYPE_CHECKING:
    from .mobile_consolidation import MobileConsolidationPreview

__all__ = ["RecoveryService", "default_control_root", "issue_code"]


@dataclass(frozen=True)
class _RecoveredProfileSource:
    config: Path
    digest: str
    witnesses: bytes
    root: Path


@dataclass(frozen=True)
class _RecoveredProfileReview:
    source: _RecoveredProfileSource
    asset: object


def _recovered_profile_source(selected, lease):
    """Bind only the current selector's inert config and native generation."""
    import hashlib
    import json
    import tomllib

    from . import bootstrap
    from .generation_witnesses import _witnesses_now as _witnesses
    from .profile_paths import user_data_dir
    from .storage_admission import _read_recovery_file

    if bootstrap.effective_config_path() != selected:
        raise ValueError("recovered_review_changed")
    before = _witnesses(selected, lease)
    raw = _read_recovery_file("config", selected, max_bytes=16 * 1024**2)
    root = user_data_dir(tomllib.loads(raw.decode("utf-8"))) / "recovered_media"
    if before != _witnesses(selected, lease):
        raise ValueError("recovered_review_changed")
    return _RecoveredProfileSource(
        selected,
        hashlib.sha256(raw).hexdigest(),
        json.dumps(before, sort_keys=True, separators=(",", ":")).encode(),
        root,
    )


@contextmanager
def _selected_recovered_media(*, recheck_after=True):
    from . import bootstrap
    from .storage_admission import acquire_storage

    selected = bootstrap.effective_config_path()
    with acquire_storage(selected) as lease:
        source = _recovered_profile_source(selected, lease)
        yield source
        if recheck_after and source != _recovered_profile_source(selected, lease):
            raise ValueError("recovered_review_changed")


_OWNER_LABELS = {
    "config": "Profile settings",
    "config.history": "Previous settings",
    "db.chachanotes.primary": "Notes and chats",
    "chat.attachments": "Chat attachments",
    "db.agent_runs": "Agent history",
    "db.media.primary": "Media library",
    "db.prompts.primary": "Saved prompts",
    "notes.sync_bindings": "Note sync settings",
    "quiz.local": "Quizzes",
    "study.local": "Study progress",
    "external.files": "External files",
    "persona.assets": "Persona artwork",
    "persona.visual_identity_builtin": "Bundled persona artwork",
    "persona.visual_identity": "Reaction artwork",
    "persona.actor_packs": "Actor Pack persona artwork",
    "chat.dictionaries": "Chat dictionaries",
    "runtime.source_state": "Runtime settings",
    "eval.definitions": "Evaluation definitions",
    "mcp.targets": "MCP server settings",
    "notifications.client": "Notifications",
    "ui.state": "Interface preferences",
    "citations.records_choice": "Citation records setting",
    "db.evals": "Evaluation results",
    "db.workspaces": "Workspaces",
    "db.subscriptions": "Subscriptions",
    "db.scheduled_tasks": "Scheduled tasks",
    "plugins": "Plugins",
    "db.library_collections": "Library collections",
    "db.library_ingest_jobs": "Library imports",
    # TASK-41111: every other installed owner (an architecture pin keeps this
    # complete), and the credential material include-mode capture adds.
    "recovery.credentials": "Credentials",
    "actor_packs.import_staging": "Actor Pack import scratch files",
    "agents.history": "Agent run logs",
    "audio.history": "Audio history",
    "cache.model_catalog": "Model catalog cache",
    "calendar.local": "Calendar",
    "chat.dictionary_history": "Chat dictionary history",
    "chat.grammars": "Generation grammars",
    "chat.prompt_history": "Prompt history",
    "chat.prompts": "Prompt templates",
    "chat.rag_context": "Chat retrieval context",
    "chatbooks.archives": "Saved chatbooks",
    "chatbooks.registry": "Chatbook registry",
    "chunking.templates": "Chunking templates",
    "collections.archives": "Collection archives",
    "db.dreams": "Dreams",
    "db.guardian": "Guardian rules and alerts",
    "db.rag_indexing": "Retrieval indexing records",
    "db.workspace_project_index": "Workspace project index",
    "diagnostics.logs": "Diagnostic logs",
    "feedback": "Response feedback",
    "generation.assets": "Generated media",
    "generation.styles": "Image generation styles",
    "hooks.permissions": "Hook permissions",
    "kanban.local": "Kanban boards",
    "mcp.context": "MCP context",
    "mcp.history": "MCP execution history",
    "mcp.local": "MCP definitions",
    "mcp.permissions": "MCP permissions",
    "models.artifacts": "Model files",
    "notes.file_notes": "File notes",
    "notes.sync_state": "Note sync status",
    "notes.templates": "Note templates",
    "personal_context.interview_drafts": "Personal Context interview drafts",
    "personal_context.repository": "Personal Context profile",
    "personas": "Personas",
    "rag.definitions": "Retrieval definitions",
    "rag.projections": "Retrieval indexes",
    "recovered.media": "Recovered media",
    "research.local": "Research projects",
    "research.paste_staging": "Research paste scratch files",
    "runtime.chatbook_scratch": "Chatbook scratch files",
    "runtime.config_lock": "Settings lock file",
    "runtime.console_dispatch_locks": "Console reply locks",
    "runtime.crash_forensics": "Crash log",
    "runtime.event_state": "Event history",
    "runtime.instance_lock": "App instance lock",
    "runtime.scheduler_heartbeat": "Scheduler heartbeat",
    "runtime.sync_state": "Server sync state",
    "skills": "Skills",
    "subscriptions.assets": "Briefing audio",
    "tamagotchi.config": "Pet settings",
    "tokenizers.custom": "Custom tokenizers",
    "tts.profile_store": "Voice profiles",
    "tts.references": "Voice reference audio",
    "tts.voices": "Saved voices",
    "ui.emoji_recents": "Recent emoji",
    "ui.themes": "Themes",
    "workspaces.change_tracking": "Workspace change history",
    "writing.local": "Writing projects",
}


def owner_label(owner: str) -> str:
    """Name installed storage categories without trusting imported display text."""
    return _OWNER_LABELS.get(owner, "Other saved data")


# TASK-48505: Finish, Roll back and Replace's own undo can each meet either code.
# Short, so that the five-line status box shows all of it at 80x24.
_STRAY_SQLITE_LOG = (
    "Chatbook found a -wal or -journal file it did not record. Leave it in place. "
    "Close other programs that use the databases, then retry in Recovery copies. "
    "See the recovery guide."
)
_PENDING_RECOVERY_MESSAGES = {
    "rollback_sqlite_sidecar_present": _STRAY_SQLITE_LOG,
    "publication_sqlite_sidecar_present": _STRAY_SQLITE_LOG,
}
_ISSUE_MESSAGES = {
    **_PENDING_RECOVERY_MESSAGES,
    "mobile_materialization_limit": "This operation reached its bounded inspection limit. Keep the source and recovery files. If recovery is pending, review its status and explicitly choose the available recovery action; otherwise review the selected profile before starting a new operation.",
    "invalid_backup_groups": "Choose at least one available data group, with each group selected once, then review again.",
    "data_group_destination_missing": "Choose destinations for every saved part of the selected data groups, then review again.",
    "archive_group_unavailable": "Choose data groups present in this backup, or inspect another backup containing the groups you need.",
    "archive_group_dependency_unavailable": "Choose a backup containing all required linked data groups. Manual extraction remains available for individual saved files.",
    "required_target_group_unavailable": "Existing data links to a selected group. Choose a backup containing the linked groups, or restore to a separate profile.",
    "preserved_group_path_changed": "The selected Settings would move or disconnect an unselected data group. Keep its current storage locations or include the affected group, then review again.",
    "selected_absence_mapping_required": "The backup records empty group data that cannot be matched safely to this profile's files. Restore the selected groups into a separate profile.",
    "selected_absence_locator_changed": "Local Settings point this data group to a different location. Check its current storage path and review restore again.",
    "selected_absence_publication_conflict": "Selected profiles have conflicting saved states for the same group location. Choose separate restore destinations and review again.",
    "dependency_group_incomplete": "This selection would split linked saved data. Include the required data groups and review again.",
    "retained_config_changed": "Local Settings changed after review. Review the selected data groups again before restoring.",
    "retained_config_relation_required": "Choose an existing local profile for the selected data groups so its Settings can be preserved.",
    "invalid_backup_suffix": (
        "Use a new filename ending in .tldw-backup.zip for an unencrypted backup "
        "or .tldw-backup.zip.age for an encrypted backup, then review again."
    ),
    "rollback_dependency_selection_required": (
        "Select required safety-copy files, then review restore again. "
        "The before-replacement copy needs these preserved files to recover your current data."
    ),
    "credential_store_unavailable": (
        "This backup contains saved passwords, and Chatbook could not use a system "
        "keyring to put them in. Nothing was changed. Unlock the keyring, or set one "
        "up, then try again. A profile that was restored separately never uses the "
        "keyring: start your normal Chatbook to replace data. Without a keyring, "
        "restore into a separate profile, or leave out the data group that holds "
        "the passwords."
    ),
    "rollback_credential_store_unavailable": (
        "This recovery copy holds saved passwords, and Chatbook could not use a "
        "system keyring to put them back. Unlock the keyring, or start your normal "
        "Chatbook if this is a profile that was restored separately, then try the "
        "rollback again."
    ),
    "admission_timeout": "The application could not pause background work in time. Review the recovery status, let active work finish, then retry.",
    # TASK-49520: the private SQLite helper ran out of time on a loaded computer.
    "database_check_timeout": (
        "The computer was too busy: checking a database took too long, so this was "
        "stopped. Nothing you have saved was changed. Try again when the computer "
        "is less busy."
    ),
    "replacement_check_timeout": (
        "The computer was too busy: checking the restored data took too long, so "
        "Chatbook put your previous data back. When the computer is less busy, "
        "review it again and start again."
    ),
    "replacement_rolled_back": (
        "The restored data did not pass its last check, so Chatbook put your "
        "previous data back. Nothing you had saved was lost."
    ),
    # TASK-43700: the app refused to pause; the line above names what it is.
    "needs_user_save_discard": "Chatbook cannot pause while work may be unsaved. Save or discard it, or close any open dialog, then try again.",
    "speech_model_in_use": "Chatbook could not pause a speech model in use.",
    "capture_source_outside_scope": (
        "The backup stopped: a configuration or data file it selected is outside "
        "the storage Chatbook registered for this backup, so it could not be "
        "copied. To move your data now, carry config.toml and the data folder by "
        "hand, as the User Guide's \"Setting up another machine\" describes."
    ),
    "registered_storage_missing": (
        "The location shown above no longer exists, but Chatbook registered it "
        "for its storage (backups and restores register the folders they use). "
        "Backups, replacing stored data, later rollbacks and the next start "
        "stop until it is back. If it was a folder, create it again (an empty "
        "folder is enough), then review and try again."
    ),
    "restore_setup_parent_required": "Choose an existing private Files needing setup directory outside profile and recovery storage. Restored files will remain inactive there.",
    "isolated_destination_parent_overlaps_control": "Choose a folder beneath a separate private restore directory, outside recovery control storage.",
    # TASK-34100.16.1.2: tokenizers have one folder every profile shares.
    # Review r2 (cr2-N2): restore runs on Windows too, so the requirement is
    # stated for every platform and the POSIX command is labelled as such.
    "isolated_tokenizer_folder_required": (
        "This backup includes custom tokenizers. They restore into the folder all "
        "profiles share, ~/.config/tldw_cli/tokenizers (on Windows, "
        "%USERPROFILE%\\.config\\tldw_cli\\tokenizers), which must already exist, "
        "be empty, and be accessible only to your user account. Create that "
        "folder with access for your account only (if it holds tokenizers, move "
        "them elsewhere first), then review restore again. On macOS and Linux: "
        "mkdir -m 700 ~/.config/tldw_cli/tokenizers, or chmod 700 it if it is "
        "already there and empty."
    ),
    "private_destination_parent_required": "Choose a restore folder beneath a private directory owned by your user, with access limited to you.",
    "invalid_config_shape": "Choose a valid profile backup; these configuration tables cannot be restored. Manual extraction can recover the saved files.",
    "config_profile_unverified": "Choose a backup with a verified profile identity, or use manual extraction for its saved files.",
    "destination_exists": "Choose a new folder that does not already exist.",
    "destination_alias": "Choose a direct local folder path without symbolic links or aliases.",
    "invalid_destination": "Choose an absolute local folder path.",
    "destination_overlap": "Choose separate folders; profile destinations cannot contain each other.",
    "destination_collision": "Choose distinct destinations for independent saved content.",
    "archive_destination_alias": "Choose a restore folder outside the archive inspection folder.",
    "explicit_destination_required": "Choose a destination for each profile and external folder.",
    "profile_identity_required": "Enter a new display name and folder for every isolated profile.",
    "owner_relocation_unverified": "Review the destination choices. This saved content cannot use the selected folder layout; use manual extraction if its installed location is unavailable.",
    "shared_target_split": "Review the destinations: shared database content must stay together in one local profile.",
    "target_unverified": "Choose an existing local configuration whose stored-data locations can be verified.",
    "target_changed": "The selected destination changed. Review restore again.",
    "archive_unlock_failed": "Check the backup password and inspect again.",
    "insufficient_space": "Choose a location with more free space and review again.",
    "permission_denied": "Choose a local folder you can read and write.",
    "backup_operation_failed": "Review the selected file and local folders, then try again. Open the detailed recovery evidence if the problem continues.",
    "plugin_writers_active": (
        "Plugins are in use, so their files are not copied. Chatbook keeps plugins "
        "running from their first use, in Plugins or in a Console chat that uses "
        "one, until you quit: quit Chatbook, reopen it and back up before using "
        "plugins. If this remains after reopening, an earlier session left a plugin "
        "process recorded as running. To clear it, open Plugins and choose "
        "Authority… to unlock plugin authority (or recover it if already unlocked); "
        "if that session stopped unexpectedly, also review the plugin's reboot "
        "reconciliation. Then quit and reopen Chatbook and back up before using "
        "plugins. Either way, a partial backup without plugins is available now."
    ),
    "plugin_fetch_removal_required": (
        "Plugins were downloaded from a repository since this backup was made (a "
        "source refresh, an update check, an install or an update). Restoring "
        "Tools and skills removes those download folders, and they hold files a "
        "backup never includes. Review the restore on the Backup screen, which "
        "lists them and removes them when you confirm; or run tldw-cli "
        "recovery restore again with --remove-newer-plugin-downloads, which lists "
        "them and removes them when you type remove; or restore without the Tools "
        "and skills group."
    ),
    # TASK-40134: Personal Context, told before anything is written.
    "personal_context_first_link_in_progress": (
        "Personal Context is in the middle of linking to your home server, so it "
        "is not copied. Finish linking, or retry an interrupted link, in Settings "
        "> Personal Context, then back up again. A partial backup without Personal "
        "Context is available now."
    ),
    "personal_context_backup_key_excluded": (
        "Personal Context: database only. Its key is not in this backup, so the "
        "copy is readable only on this device, and only until Personal Context is "
        "linked or removed. To include the key, back up with credentials."
    ),
    # TASK-40135/40136: what a restore will do with Personal Context.
    "personal_context_restore_readable": (
        "Personal Context will be restored readable: its key goes into a new "
        "keyring account, and no existing keyring entry is changed."
    ),
    "personal_context_restore_locked:personal_context_key_not_in_backup": (
        "Personal Context will be restored but stay locked: this backup does not "
        "include its key, and this device does not have it. The data is kept."
    ),
    "personal_context_restore_locked:personal_context_keyring_unavailable": (
        "Personal Context will be restored but stay locked: a separately restored "
        "copy has no access to the system keyring. Its data and key are kept; "
        "restore with Replace to use it."
    ),
    "personal_context_restore_locked:personal_context_key_install_unavailable": (
        "Personal Context will be restored but stay locked: this device has no "
        "secure keyring to hold its key. The data is kept, and the key stays in "
        "the encrypted restore copy."
    ),
    "sync_identity_unavailable": (
        "The restored sync state could not be read, so nothing was cleared and "
        "server sync stays off. Open Restored profiles again later."
    ),
    "sync_identity_counts_changed": (
        "What the sync-identity review would clear changed after it was shown. "
        "Open Restored profiles again and review the new counts."
    ),
    "personal_context_key_check_unavailable": (
        "Personal Context was restored, but its key could not be checked (the "
        "keyring or the database did not answer). The data and the new keyring "
        "entry are kept; open Settings > Personal Context and choose Try again."
    ),
    "personal_context_restore_changed": (
        "What Personal Context's restore would do changed after the plan was "
        "shown (its key was added or removed on this device). Nothing was "
        "restored; review the restore again."
    ),
    "personal_context_key_account_in_use": (
        "The new keyring account for Personal Context's key is already in use, so "
        "nothing was restored and no keyring entry changed. Review the restore again."
    ),
    "personal_context_key_install_failed": (
        "Personal Context's key could not be stored in the keyring, so nothing was "
        "restored. Check the keyring, then review the restore again."
    ),
    "personal_context_validation_unavailable": (
        "Personal Context's copy in this backup could not be read, so the restore "
        "cannot say how it would end. Restore without the Personal Context group, "
        "or use another backup."
    ),
    "personal_context_keyring_read_failed": (
        "The keyring did not answer while Personal Context's key was read, so "
        "nothing was restored. Unlock the keyring, then review the restore again."
    ),
    "personal_context_key_unverified": (
        "Personal Context was restored but its key did not open it, so it stays "
        "locked and the new keyring entry was removed. The data is kept; restore "
        "again with Replace from the same backup."
    ),
    "credential_personal_context_link_keys_excluded": (
        "Personal Context's link keys are left out: the device wrapping key, staged "
        "integrity keys and dataset staging keys stay in this device's keyring."
    ),
    # TASK-34100.16.1.3: the credentials Replace needs reviewed, told at
    # Review restore before anything is written, one cause per code.
    "rollback_credential_review_required": (
        "Some credentials need your review, and nothing has been changed yet. "
        "Each one is listed with its cause above the plan, and the replacement "
        "goes ahead only once each is checked: check them, then choose Review "
        "restore again."
    ),
    "rollback_credential_review_changed": (
        "The credentials to review changed since you checked the list, and "
        "nothing has been changed yet. Check what is listed above the plan now, "
        "then choose Review restore again."
    ),
    "rollback_credential_review_unavailable": (
        "Credentials could not be checked before replacement. The safety copy "
        "checks them when you confirm, and stops before replacing anything if one "
        "needs your review."
    ),
}


# TASK-34100.16.1.3: the cause Review restore shows above each credential a
# Replace safety copy cannot keep, one per code prefix. Kept apart from
# _ISSUE_MESSAGES on purpose (code review item 1): that table is also
# issue_code's allowlist, and several of these codes are raised bare elsewhere
# (credential_processing_unavailable from exclude-mode publication, which an
# isolated restore with no safety copy reaches; credential_unlock_required
# from config decryption), where the safety-copy wording would be wrong.
_CREDENTIAL_ROW_CAUSES = MappingProxyType(
    {
        "credential_keychain_unavailable": (
            "No secure system keychain is available here, as is always so in a profile "
            "that was restored separately. So the safety copy cannot read or keep "
            "this value. The restore does not change the keychain entry itself; only "
            "a later rollback could not bring this value back."
        ),
        "credential_missing": (
            "Nothing is stored for it in the keychain, so there is nothing to keep."
        ),
        # Review r1: recovery mode cannot unlock settings encryption, and Review
        # reuses its findings while the plan is unchanged, so unlocking a keychain
        # does not shorten the list. Neither cause below promises a fix there.
        "credential_unreadable": (
            "It could not be read: the keychain refused it, or what is stored is not "
            "in the expected form or no longer matches the setting that refers to "
            "it. So the safety copy cannot keep it."
        ),
        "credential_unlock_required": (
            "It is encrypted with your settings password, which is not unlocked in "
            "this recovery session, so the safety copy cannot read it."
        ),
        "credential_manual_recovery_required": (
            "The safety copy keeps it encrypted, and the restore leaves its keychain "
            "entry as it is. A rollback does not write it back. Undoing an "
            "interrupted replacement stops if that entry has changed, is gone or "
            "cannot be read; a later rollback leaves the value in the archive."
        ),
        "credential_format_unreadable": (
            "A settings file could not be read for credentials. Its contents are "
            "kept; keychain values it refers to are not."
        ),
        "credential_skill_trust_manual_unlock_required": (
            "Skill trust keys live only in the keychain cache; after a rollback the "
            "trust store asks you to unlock it again."
        ),
        "credential_rag_definition_format_unsupported": (
            "A retrieval definition has a format the safety copy cannot check for "
            "credentials, so any it holds are not kept."
        ),
        # Code review item 2: an MCP target whose auth_reference names a kind
        # the safety copy does not handle.
        "credential_scope_unsupported": (
            "An MCP server setting refers to a kind of credential the safety copy "
            "does not support, so it is not kept."
        ),
        "credential_connection_format_unsupported": (
            "A connection file has a format the safety copy cannot check, so "
            "credentials it names are not kept."
        ),
        "credential_processing_unavailable": (
            "The safety copy could not check credentials, so none are kept."
        ),
    }
)


def credential_row_cause(code: str) -> str:
    """Review's wording for why one listed credential cannot be kept.

    Args:
        code: The issue code's prefix, such as ``credential_keychain_unavailable``.

    Returns:
        The row cause; an unknown code falls back to ``issue_message``.
    """
    return _CREDENTIAL_ROW_CAUSES.get(code) or issue_message(code)


def _verify_personal_context(service, operation, plan) -> None:
    """TASK-40135: a published repository opens with the key its account holds."""
    from tldw_chatbook.Personal_Context.recovery import verify_restored_keys

    issues = verify_restored_keys(plan)
    if issues:
        service._update(operation, issues=issues)


def retains_only_installed_keys(scopes, records, issues) -> bool:
    """TASK-41124: every credential a replace restore keeps in its encrypted
    archive is a Personal Context key the same restore installs, so none needs
    manual recovery. ``scopes`` is the staged descriptor's ``credential_scopes``,
    ``records`` the staged credential material, ``issues`` the plan's issues; a
    locked Personal Context line means that key is not installed."""
    import json

    kinds = {record["id"]: record["kind"] for record in records}
    retained = {
        kinds.get(key)
        for key, value in scopes.items()
        if json.loads(value)["action"] == "retain"
    }
    return retained == {"personal_context"} and not any(
        issue.startswith("personal_context_restore_locked:") for issue in issues
    )


def _retention_installs_keys(candidate, plan) -> bool:
    """Classify a staged candidate's retention review; unknown reads as manual.

    Reads only ``candidate.json`` and the staged credential material, pinned and
    private. Nothing is hashed to choose review copy (``publication._descriptor``
    would re-hash every staged file), and ``credentials._material`` would go
    through storage admission, where a candidate's work folder is not enrolled.
    """
    from .bootstrap import _read
    from .limits import RECOVERY_RECORD_BYTES

    try:
        with pinned_directory(candidate) as fd:
            descriptor = _read(fd, "candidate.json", max_bytes=RECOVERY_RECORD_BYTES)
            material = _read(fd, "credential-recovery.json", max_bytes=16 * 1024**2)
        if descriptor["archive_digest"] != plan.archive_digest or descriptor[
            "issues"
        ] != list(plan.issues):
            return False
        return retains_only_installed_keys(
            descriptor["credential_scopes"], material["records"], plan.issues
        )
    except Exception:  # noqa: BLE001 - a failed check never replaces the review
        return False


#: TASK-49520: the command line prints these in words, not only as a code.
BUSY_COMPUTER_CODES = ("database_check_timeout", "replacement_check_timeout")


def issue_message(code: str) -> str:
    """Explain bounded local failures without rendering arbitrary exception text."""
    if code == "password_required":
        return "Enter the backup password and inspect again."
    from .qualification import MINIMUM_SQLITE_VERSION, SQLITE_VERSION_UNSUPPORTED

    if code == SQLITE_VERSION_UNSUPPORTED:
        import sqlite3

        needed = ".".join(str(part) for part in MINIMUM_SQLITE_VERSION)
        return (
            f"Backup and restore need SQLite {needed} or newer, and this Python "
            f"uses SQLite {sqlite3.sqlite_version}. Run Chatbook with a Python "
            "that has a newer SQLite (the \"Local backup and recovery\" guide names "
            "some), then try again. The rest of Chatbook works as before."
        )
    return _ISSUE_MESSAGES.get(
        code, "Review the recovery status and selected local paths before trying again."
    )


def issue_code(error: Exception, *, kind: str = "") -> str:
    """Only fixed local codes cross into a view; arbitrary exception text stays out."""
    from tldw_chatbook.Backup_Recovery.limits import _TraceReadLimit
    from tldw_chatbook.DB.private_sqlite_process import HelperTimeoutError

    from .admission import AdmissionTimeout
    from .bootstrap import RecoveryRequired
    from .capture import CaptureReviewRequired
    from .crypto import CryptoError

    if isinstance(error, _TraceReadLimit):
        return "mobile_materialization_limit"
    if isinstance(error, AdmissionTimeout):
        return "admission_timeout"
    if isinstance(error, HelperTimeoutError):
        # TASK-49520. "Nothing was changed" holds: once a Replace or later rollback
        # has swapped data, replace() puts it back and raises
        # replacement_check_timeout, or the operation ends in recovery_required.
        return "database_check_timeout"
    if type(error) is RecoveryRequired and error.args in (
        ("needs_user_save_discard",),
        ("speech_model_in_use",),
    ):
        # TASK-43700: the live app refused to pause, for a reason the user
        # can act on; _start puts the app-owned detail in the result.
        return error.args[0]
    if (
        kind == "backup"
        and isinstance(error, RecoveryRequired)
        and error.args == ("capture_source_outside_scope",)
    ):
        # TASK-34100.16.1: its own code, not the generic failure. Its copy
        # claims no cause (five raise sites, no live reproduction), and its
        # remedy is Create backup's: later rollback's held scope raises it
        # too, where carrying files by hand is no remedy.
        return "capture_source_outside_scope"
    if isinstance(error, RecoveryRequired) and error.args == (
        "registered_storage_missing",
    ):
        # TASK-34100.16.1 review v5r2: a removed registered folder, named. Its
        # copy holds for every flow that resolves the registry (Create backup,
        # Replace restore, later rollback), and _start attaches the path.
        return "registered_storage_missing"
    if isinstance(error, InterruptedError):
        return "cancelled"
    if isinstance(error, CaptureReviewRequired):
        return "review_required"
    if isinstance(error, archive_reader.CompressionReviewRequired):
        return "compression_review_required"
    if isinstance(error, CryptoError):
        code = error.args[0] if error.args and type(error.args[0]) is str else None
        if code == "cancelled":
            return "cancelled"
        if code == "invalid_password":
            return "password_required"
        if code in {"helper_unavailable", "helper_integrity_mismatch"}:
            return "encryption_unavailable"
        return (
            "archive_unlock_failed"
            if kind.startswith("inspect")
            else "encryption_failed"
        )
    if isinstance(error, FileExistsError):
        return "destination_exists"
    if isinstance(error, PermissionError):
        return "permission_denied"
    if isinstance(error, ValueError) and error.args and type(error.args[0]) is str:
        code = error.args[0]
        if code == "credential_store_unavailable" and kind == "later_rollback":
            # It stages like a Replace, but has none of the choices named there.
            return "rollback_credential_store_unavailable"
        if code in _ISSUE_MESSAGES:
            return code
        if code.startswith("owner_relocation_unverified:"):
            return "owner_relocation_unverified"
        for prefix in ("required_target_group_unavailable", "preserved_group_path_changed"):
            if code.startswith(prefix + ":"):
                return prefix
    known = {
        "password_required",
        "insufficient_space",
        "scope_changed",
        "target_changed",
        "sealed_changed",
        "output_overlap",
        "invalid_backup_suffix",
        "path_collision",
        "encryption_password_required",
        "rollback_password_required",
        "recovery_copy_held",
        "recovery_copy_pending",
        "recovery_action_unavailable",
        "preview_required",
        "archive_plan_mismatch",
        "release_capability_unavailable",
        "recovery_operation_running",
        "recovered_review_changed",
        "recovered_asset_held",
    }
    from .qualification import SQLITE_VERSION_UNSUPPORTED

    known.add(SQLITE_VERSION_UNSUPPORTED)
    if (
        isinstance(error, ValueError)
        and len(error.args) == 1
        and type(error.args[0]) is str
        and error.args[0] in known
    ):
        return error.args[0]
    return "backup_operation_failed"


def _reviewed_plan_key(plan):
    """The plan digest Review's credential findings belong to.

    Acknowledgements are left out: they change nothing the safety copy can
    keep, and every Review after the first carries different ones (review r2,
    cr2-N3). Everything else in the digest (target fingerprint, paths,
    safety scope, groups) can, so any change there is a different plan.
    """
    from .publication import _plan_digest

    return _plan_digest(dc_replace(plan, acknowledged_credential_issues=()))


class RecoveryService:
    """Views observe this worker; closing a view never cancels its operation.

    Passwords belong only to queued/running call frames. Completed futures contain
    no results or exception tracebacks that could retain those frames.
    """

    issue_code = staticmethod(issue_code)
    issue_message = staticmethod(issue_message)

    def __init__(self, control_root):
        self.control_root = Path(control_root)
        if not self.control_root.is_absolute() or ".." in self.control_root.parts:
            raise ValueError("invalid_control_root")
        self._lock = RLock()
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="backup-recovery"
        )
        self._closed = False
        self._states = {}
        self._futures = {}
        self._cancellations = {}
        self._archives = {}
        self._workspaces = {}
        self._retained_workspaces = set()
        # Review-time credential findings (TASK-34100.16.1.3), keyed by
        # ``_reviewed_plan_key``.
        self._credential_reviews = {}
        # One credential pass at a time (code review item 5).
        self._credential_review_lock = Lock()

    def preview_mobile_consolidation(
        self, source_config: Path, target_config: Path
    ) -> "MobileConsolidationPreview":
        """Observe legacy sources selected through the existing local config boundary."""
        from .mobile_consolidation import preview_selected_mobile
        from .owner_registry import install_adapters

        install_adapters()
        return preview_selected_mobile(source_config, target_config)

    def _update(self, operation, **changes):
        with self._lock:
            current = dict(self._states[operation])
            if "result" in changes:
                changes["result"] = MappingProxyType(dict(changes["result"]))
            current.update(changes)
            self._states[operation] = MappingProxyType(current)

    def start_mobile_consolidation(
        self, preview, *, destination_confirmed, rollback_password
    ):
        """Import only an explicitly selected, freshly rechecked native destination."""
        from .mobile_consolidation import MobileConsolidationPreview
        from .mobile_consolidation_recovery import _start_mobile
        from .replacement import require_rollback_password

        if (
            type(preview) is not MobileConsolidationPreview
            or destination_confirmed is not True
        ):
            raise ValueError("mobile_destination_review_required")
        if any(
            issue != "mobile_destination_review_required" for issue in preview.issues
        ):
            raise ValueError("mobile_preview_refused")
        require_rollback_password(rollback_password)
        return self._start(
            "mobile_consolidation",
            lambda operation, cancel: _start_mobile(
                self, operation, cancel, preview, rollback_password
            ),
        )

    def _start(self, kind, function):
        from .capture import CaptureReviewRequired

        with self._lock:
            if self._closed:
                raise ValueError("recovery_service_closed")
            if any(not future.done() for future in self._futures.values()):
                raise ValueError("recovery_operation_running")
            operation = uuid4().hex
            cancel = Event()
            self._cancellations[operation] = cancel
            self._states[operation] = MappingProxyType(
                {
                    "operation_id": operation,
                    "kind": kind,
                    "state": "running",
                    "phase": "preparing",
                    "cancellation_requested": False,
                    "result": MappingProxyType({}),
                    "issues": (),
                    "review_issues": (),
                }
            )

            def run():
                try:
                    archive_reader._check(cancel)
                    function(operation, cancel)
                except InterruptedError:
                    self._failed(operation, "cancelled")
                except CaptureReviewRequired as error:
                    self._update(operation, review_issues=error.issues)
                    self._failed(operation, "review_required")
                except Exception as error:  # noqa: BLE001 - discard secret-bearing tracebacks after mapping a fixed code.
                    self._name_missing_storage(operation, error)
                    self._name_pause_refusal(operation, error)
                    self._failed(operation, issue_code(error, kind=kind))
                else:
                    self._update(operation, state="succeeded")

            self._futures[operation] = self._executor.submit(run)
            return operation

    def _name_missing_storage(self, operation, error):
        """Show a removed registered location above any operation's message.

        ``RegisteredStorageMissing`` comes from ``_capture_names``, which Create
        backup, Replace restore and later rollback all run. Its text stays the
        bounded code; the screen renders ``result["path"]`` above the issue.
        """
        from .capture_service import RegisteredStorageMissing

        if isinstance(error, RegisteredStorageMissing):
            with self._lock:
                result = dict(self._states[operation]["result"])
            self._update(operation, result={**result, "path": str(error.path)})

    def _name_pause_refusal(self, operation, error):
        """Keep what the live app named when it refused to pause (TASK-43700).

        ``needs_user_save_discard`` names the unsaved work and
        ``speech_model_in_use`` the busy speech holder, in app-owned copy
        (``pause_refusals``); the screen renders ``result["pause_refusal"]``
        above the issue.
        """
        detail = getattr(error, "detail", None)
        if issue_code(error) in {
            "needs_user_save_discard",
            "speech_model_in_use",
        } and isinstance(detail, str):
            with self._lock:
                result = dict(self._states[operation]["result"])
            self._update(operation, result={**result, "pause_refusal": detail})

    def _failed(self, operation, issue):
        with self._lock:
            recovery = self._states[operation]["phase"] == "recovery_required"
        self._update(
            operation,
            state="recovery_required"
            if recovery
            else ("cancelled" if issue == "cancelled" else "failed"),
            # Most messages do not fit a restore that is already under way.
            issues=("recovery_required",)
            if recovery and issue not in _PENDING_RECOVERY_MESSAGES
            else (issue,),
        )

    def _workspace(self, operation):
        work = ensure_storage(self.control_root) / ("inspection-" + operation)
        create_private_directory(work)
        info = os.stat(work, follow_symlinks=False)
        with self._lock:
            self._workspaces[operation] = work, (info.st_dev, info.st_ino)
        return work

    def _inspect(self, operation, cancel, source, password, limits):
        work = self._workspace(operation)
        self._update(operation, phase="inspecting")
        archive = archive_reader.acquire(
            source, work / "acquired", limits, password, cancel
        )
        archive_reader._check(cancel)
        with self._lock:
            self._archives[operation] = archive
        self._update(
            operation,
            phase="archive_verified",
            result={
                "path": str(source),
                "sha256": archive.digest,
                "archive_verified": True,
            },
        )

    def start_inspection(self, source: Path, *, password: bytes | None, limits=None):
        """Acquire and verify an explicit input on the app-owned worker."""
        source = Path(source)
        limits = limits or ArchiveLimits()
        return self._start(
            "inspect",
            lambda operation, cancel: self._inspect(
                operation,
                cancel,
                source,
                password,
                limits,
            ),
        )

    def start_copy_inspection(self, operation_id: str, *, password: bytes, limits=None):
        """Keep the native ciphertext hold through acquisition and cancellation."""
        limits = limits or ArchiveLimits()

        def inspect(operation, cancel):
            with hold_recovery_copy(self.control_root, operation_id) as entry:
                self._inspect(operation, cancel, entry.path, password, limits)

        return self._start("inspect_recovery_copy", inspect)

    def start_rollback_preview(
        self, operation_id, *, old_password, target, acknowledged_credential_issues=()
    ):
        """Authenticate a retained copy and expose its current replacement plan."""
        # TASK-42546: the plan reads the live databases first, which an old
        # SQLite cannot validate; refuse before that with the version.
        from .qualification import require_supported_sqlite

        require_supported_sqlite()

        def preview(operation, cancel):
            from .later_rollback import preview_rollback

            self._update(operation, phase="reviewing_rollback")
            plan = preview_rollback(
                operation_id,
                control_root=self.control_root,
                old_password=old_password,
                target=target,
                cancel=cancel,
                acknowledged_credential_issues=acknowledged_credential_issues,
            )
            self._update(
                operation, phase="rollback_review_ready", result={"plan": plan}
            )

        return self._start("preview_rollback", preview)

    def preview_rollback(self, operation_id, **choices):
        """Blocking convenience for CLI/view workers; the service owns native work."""
        operation = self.start_rollback_preview(operation_id, **choices)
        state = self.wait(operation)
        if state["state"] != "succeeded":
            if state["review_issues"]:
                from .capture import CaptureReviewRequired

                raise CaptureReviewRequired(state["review_issues"])
            raise ValueError(state["issues"][0])
        return state["result"]["plan"]

    def start_rollback(self, operation_id, plan, *, old_password, new_password):
        """Make a new verified safety copy before applying the selected old snapshot."""
        from .restore_plan import RestorePlan

        if (
            type(plan) is not RestorePlan
            or plan.local_snapshot is None
            or plan.local_snapshot.operation_id != operation_id
            or plan.local_snapshot.control_root != self.control_root
        ):
            raise ValueError("local_snapshot_source_changed")
        available, reason = self.replacement_capability(plan)
        if not available:
            raise ValueError(reason)

        def rollback(operation, cancel):
            from .recovery_copies import rollback as rollback_copy

            available, reason = self.replacement_capability(plan)
            if not available:
                raise ValueError(reason)
            self._update(operation, phase="replacing")
            try:
                journal_operation = rollback_copy(
                    operation_id,
                    control_root=self.control_root,
                    old_password=old_password,
                    new_password=new_password,
                    cancel=cancel,
                    approved_plan=plan,
                )
            except Exception:
                self._link_pending_candidate(operation, None, plan=plan)
                raise
            _verify_personal_context(self, operation, plan)  # TASK-41122
            self._update(
                operation,
                phase="restoration_validated",
                result={
                    "journal_operation_id": journal_operation,
                    "restoration_validated": True,
                },
            )

        return self._start("later_rollback", rollback)

    def inspection(self, operation_id):
        """Return the immutable acquired artifact for a subsequent local plan."""
        with self._lock:
            if self._closed or self._states[operation_id]["state"] != "succeeded":
                raise ValueError("archive_inspection_required")
            return self._archives[operation_id]

    def summary(self, operation_id):
        """Present inert verified metadata without exposing secret payloads/locators."""
        doc = archive_reader.verify_sealed(self.inspection(operation_id))
        group_details = {}
        files_by_id = {row.logical_id: row for row in doc.files}
        for group in doc.dependency_groups:
            files = [files_by_id[key] for key in group.members if key in files_by_id]
            labels = sorted({owner_label(row.owner_id) for row in files})
            group_details[group.group_id] = {
                "label": ", ".join(labels) if labels else "Empty saved folder",
                "file_count": len(files),
                "payload_bytes": sum(row.size for row in files),
                "sample_files": tuple(row.relative_path for row in files[:3]),
            }
        root_owners = {}
        for item in doc.files:
            root_owners.setdefault(item.root_id, set()).add(item.owner_id)
        roots = tuple(
            MappingProxyType(
                {
                    "logical_id": row.logical_id,
                    "synthetic": row.synthetic,
                    "owners": tuple(sorted(root_owners.get(row.logical_id, ()))),
                }
            )
            for row in doc.directories
            if row.parent_id is None
        )
        from .data_groups import BACKUP_GROUPS, group_for_owner
        from .destinations import destination_slots, requires_setup_destination
        from .restore_groups import available_group_ids, resolve_archive_groups

        available_groups = set(available_group_ids(doc))
        data_groups = []
        for group in BACKUP_GROUPS:
            if group.group_id not in available_groups:
                continue
            files = [row for row in doc.files if group_for_owner(row.owner_id) == group.group_id]
            try:
                required = resolve_archive_groups(doc, (group.group_id,)).required_groups
            except ValueError:
                # Inspection remains available for incomplete/legacy archives;
                # the restore planner still refuses unavailable dependencies.
                required = ()
            data_groups.append(MappingProxyType({
                "group_id": group.group_id, "label": group.label,
                "description": group.description, "file_count": len(files),
                "payload_bytes": sum(row.size for row in files), "required_groups": required,
            }))
        from .destinations import _deferred_owners
        from .owner_registry import install_adapters

        deferred = _deferred_owners({owner.owner_id: owner for owner in install_adapters()})
        represented = {row.logical_id for row in (*doc.files, *doc.directories)}
        setup_group_ids = tuple(sorted({
            group for row in (*doc.files, *doc.producer_inventory)
            if row.owner_id in deferred and row.logical_id in represented
            if (group := group_for_owner(row.owner_id)) is not None
        }))
        group_scope = None
        if doc.group_scope is not None:
            group_scope = MappingProxyType({
                **doc.group_scope.model_dump(),
                "required_groups": tuple(sorted(set(doc.group_scope.effective_groups)
                                                 - set(doc.group_scope.requested_groups or doc.group_scope.effective_groups))),
                "whole_profile": doc.group_scope.requested_groups is None,
            })

        return MappingProxyType(
            {
                "format_version": doc.format_version,
                "data_groups": tuple(data_groups),
                "group_scope": group_scope,
                "setup_group_ids": setup_group_ids,
                "producer_version": doc.producer_version,
                "captured_at": doc.captured_at,
                "profile_ids": doc.profile_ids,
                "consistency": doc.consistency,
                "credential_policy": doc.credential_policy,
                "file_count": len(doc.files),
                "payload_bytes": sum(row.size for row in doc.files),
                "owners": tuple(row.owner_id for row in doc.owners),
                "owner_labels": tuple(
                    dict.fromkeys(owner_label(row.owner_id) for row in doc.owners)
                ),
                "dependency_groups": tuple(
                    MappingProxyType(
                        {
                            "group_id": row.group_id,
                            **group_details[row.group_id],
                            "members": row.members,
                            "complete": row.complete,
                        }
                    )
                    for row in doc.dependency_groups
                    # Credential material is never offered for manual extraction.
                    if not any(
                        files_by_id.get(key) is not None
                        and files_by_id[key].owner_id == "recovery.credentials"
                        for key in row.members
                    )
                ),
                "required_capabilities": doc.required_capabilities,
                "exclusions": tuple(
                    (row.logical_id, row.reason) for row in doc.exclusions
                ),
                "report": doc.report.lines,
                "roots": roots,
                "destination_slots": destination_slots(doc),
                "setup_destination_required": requires_setup_destination(doc),
                "archive_verified": True,
            }
        )

    def restore_group_requirements(self, inspection_id, *, data_groups=None, target=None):
        """Resolve immutable display requirements before collecting destinations.

        The resulting scope grants no destination or publication authority; the
        restore planner resolves it again against its current target inventory.
        Legacy Everything keeps its existing whole-archive planning path.
        """
        from .qualification import require_supported_sqlite
        from .restore_groups import resolve_archive_groups

        # TASK-42546: the restore review's first step, so an old SQLite stops
        # it here rather than after a linked-group round.
        require_supported_sqlite()
        doc = archive_reader.verify_sealed(self.inspection(inspection_id))
        if data_groups is None and doc.group_scope is None:
            return None
        return resolve_archive_groups(doc, data_groups, target=target)

    def review_restore_credentials(self, inspection_id, plan, *, cancel=None, **choices):
        """List what a Replace safety copy cannot keep, before any journal.

        TASK-34100.16.1.3: runs the safety copy's own credential pass on
        private copies in this inspection's workspace, writing no journal,
        operation or pending record. Discovery and the owners' captures read
        the profile through private copies, so the pass should leave the
        target's fingerprint as it was; the plan is still reviewed again with
        the same ``choices`` and returned refreshed, and a plan that changed
        in any other way than its fingerprint is refused as
        ``target_changed``. The findings are kept for that refreshed plan, and
        ``start_restore`` refuses it until every one is acknowledged. The
        safety copy still refuses any omission the plan does not acknowledge.

        Review r2 (cr2-N3): the findings are reused, with no new pass, while
        the plan is unchanged apart from its acknowledgements, which change
        nothing the safety copy can keep. A changed target, selection or
        safety scope is a different plan and runs the pass again.

        Review r2 (vr2-N1): credentials a working keychain answered "nothing
        stored" for (``CredentialReview.settled``) are not listed; the
        returned plan acknowledges them itself, so the safety copy's credential
        check still holds and later rollback is unchanged.

        Returns:
            The refreshed plan and the ``CredentialReview``.
        """
        from .credential_review import CredentialReview, review_rollback_credentials

        # Code review item 5: one pass at a time. The pass copies every
        # credential-bearing original under a 60 s maintenance lease, so a
        # second pass alongside it would only wait for that lease. A caller that
        # arrives while the same plan is being checked waits, then reuses the
        # result from the cache; one whose review was already cancelled (the
        # screen voided it) runs nothing.
        with self._credential_review_lock:
            if cancel is not None and cancel.is_set():
                raise InterruptedError("cancelled")
            # Code review item 6, timing. Findings are keyed by the plan the
            # pass read, so a target that changed while the pass ran (its
            # refreshed fingerprint differs) is checked again on the next
            # Review instead of reusing the old content's findings. Two short
            # windows remain: start_restore looks findings up by the refreshed
            # plan, so in that case it finds none; and on a hit, a settled-only
            # re-preview can return a plan whose fingerprint moved without
            # re-caching. In recovery mode nothing else writes the profile, so
            # both windows are milliseconds wide, and in each the safety copy's
            # own credential check (after the journal) is still the backstop.
            key = _reviewed_plan_key(plan)
            # A keychain change alone does not change the plan either: a stop at
            # that check drops the findings (start_restore), so the Review after
            # the abort reads the keychain again.
            with self._lock:
                review = self._credential_reviews.get(key)
            ran = review is None
            if ran:
                with self._lock:
                    work, _ = self._workspaces[inspection_id]
                try:
                    review = review_rollback_credentials(
                        plan, staging_parent=work, cancel=cancel
                    )
                except InterruptedError:
                    raise
                except Exception as error:  # noqa: BLE001 - only a bounded code leaves
                    # The pass can fail where planning did not, such as when its
                    # private copy cannot be removed. Review goes on, and the
                    # safety copy's own check remains the backstop.
                    review = CredentialReview((), unavailable=self.issue_code(error))
            acknowledged = tuple(
                sorted({*plan.acknowledged_credential_issues, *review.settled})
            )
            refreshed = plan
            if ran or acknowledged != plan.acknowledged_credential_issues:
                refreshed = self.preview_restore(
                    inspection_id,
                    **{**choices, "acknowledged_credential_issues": acknowledged},
                )
                if (
                    dc_replace(
                        refreshed,
                        target_fingerprint=plan.target_fingerprint,
                        acknowledged_credential_issues=plan.acknowledged_credential_issues,
                    )
                    != plan
                ):
                    raise ValueError("target_changed")
            if ran and review.unavailable is None:
                with self._lock:
                    self._credential_reviews[key] = review
        return refreshed, review

    def preview_restore(self, inspection_id, **choices):
        from .destinations import (
            check_config_destinations,
            check_isolated_parents,
            resolve_destinations,
        )
        from .qualification import require_supported_sqlite
        from .restore_plan import plan_restore

        # TASK-42546: both modes read the live databases before any
        # capability check, and an old SQLite cannot validate them.
        require_supported_sqlite()
        if choices.get("setup_parent") is not None:
            from .destinations import check_setup_parent
            from .service_storage import work_root

            check_setup_parent(
                choices["setup_parent"],
                (self.control_root, work_root(self.control_root)),
            )
        archive = self.inspection(inspection_id)
        if "profile_bases" in choices:
            plan = resolve_destinations(archive, **choices)
        else:
            if "target_configs" in choices:
                from .destinations import retained_config_relations

                if choices.get("mode") != "replace" or "retained_configs" in choices:
                    raise ValueError("retained_config_relation_invalid")
                choices["retained_configs"] = retained_config_relations(
                    archive_reader.verify_sealed(archive), choices.get("target"),
                    choices.pop("target_configs"), choices.get("data_groups"),
                )
            plan = plan_restore(archive, **choices)
            check_config_destinations(archive, plan)
        if plan.mode == "isolated":
            check_isolated_parents(plan, self.control_root)
        return plan

    def start_extraction_preview(
        self, inspection_id, *, group_ids, destination, limits=None
    ):
        """Review manual byte extraction on the retained worker before publication."""
        from .inert_extraction import preview_inert_extraction
        from .service_storage import work_root

        archive = self.inspection(inspection_id)

        def preview(operation, cancel):
            self._update(operation, phase="reviewing_extraction")
            plan = preview_inert_extraction(
                archive,
                group_ids=group_ids,
                destination=Path(destination),
                limits=limits or ArchiveLimits(),
                cancel=cancel,
                protected_roots=(self.control_root, work_root(self.control_root)),
            )
            self._update(
                operation, phase="extraction_review_ready", result={"plan": plan}
            )

        return self._start("preview_extraction", preview)

    def start_extraction(self, inspection_id, plan):
        """Publish reviewed opaque files without installing or activating a profile."""
        from .inert_extraction import InertExtractionPlan, extract_inert
        from .service_storage import work_root

        archive = self.inspection(inspection_id)
        if type(plan) is not InertExtractionPlan or not {
            self.control_root,
            work_root(self.control_root),
        }.issubset(plan.protected_roots):
            raise ValueError("extraction_preview_required")

        def extract(operation, cancel):
            self._update(operation, phase="extracting_inert_files")
            result = extract_inert(archive, plan, cancel=cancel)
            self._update(
                operation,
                phase="inert_extracted",
                result={
                    "path": str(result.destination),
                    "report_path": str(result.report_path),
                    "archive_digest": result.archive_digest,
                    "group_ids": result.group_ids,
                    "inert_extracted": True,
                },
            )

        return self._start("extract_inert", extract)

    def start_restore(self, inspection_id, plan, *, rollback_password=None):
        from .restore_plan import RestorePlan

        archive = self.inspection(inspection_id)
        if type(plan) is not RestorePlan or plan.archive_digest != archive.digest:
            raise ValueError("archive_plan_mismatch")
        # TASK-42546: an isolated restore has no capability check of its own.
        from .qualification import require_supported_sqlite

        require_supported_sqlite()
        if plan.mode == "replace":
            from .replacement import require_rollback_password

            available, reason = self.replacement_capability(plan)
            if not available:
                raise ValueError(reason)
            require_rollback_password(rollback_password)
            with self._lock:
                reviewed = self._credential_reviews.get(_reviewed_plan_key(plan))
            # TASK-34100.16.1.3: acknowledgements that differ from what Review
            # found (an omission not acknowledged, or one it no longer lists)
            # are refused here, before any journal exists. The safety copy's
            # own check runs after it and refuses only the first kind.
            if reviewed is not None:
                from .credential_review import acknowledgement_issue

                disagreement = acknowledgement_issue(
                    reviewed.found, plan.acknowledged_credential_issues
                )
                if disagreement is not None:
                    raise ValueError(disagreement)
        elif plan.mode != "isolated":
            raise ValueError("invalid_restore_mode")

        def restore(operation, cancel):
            if plan.mode == "isolated":
                from .isolated_restore import restore_isolated

                self._update(operation, phase="restoring")
                try:
                    profile = restore_isolated(archive, plan, self.control_root, cancel)
                except Exception:
                    self._link_pending_candidate(operation, None, plan=plan)
                    raise
                result = {"profile_id": profile, "restoration_validated": True}
            else:
                from . import bootstrap
                from .capture import CaptureReviewRequired
                from .control_records import UNBOUND_NAMESPACE, admission_authority
                from .replacement import replace
                from .staging import stage_restore

                available, reason = self.replacement_capability(plan)
                if not available:
                    raise ValueError(reason)
                self._update(operation, phase="staging")
                with self._lock:
                    work, _ = self._workspaces[inspection_id]
                authority = admission_authority(bootstrap.default_bootstrap_root())
                names = (UNBOUND_NAMESPACE,)
                if plan.retained_configs or "settings" in plan.effective_groups:
                    from .capture_service import _capture_names
                    from .restore_plan import retained_config_names

                    names = tuple(sorted(set(_capture_names(
                        authority, plan.target,
                        include_absent_sqlite="settings" in plan.effective_groups,
                    )) | set(retained_config_names(plan))))
                with authority.maintenance(
                    names, 30, cancel=cancel
                ) as session:
                    candidate = stage_restore(
                        archive,
                        plan,
                        work / ("restore-" + operation),
                        cancel,
                        session=session,
                    )
                self._update(operation, phase="replacing")
                # Retain evidence only once replacement can create a journal.
                # Failed or cancelled staging leaves no durable handoff.
                with self._lock:
                    self._retained_workspaces.add(inspection_id)
                try:
                    journal_operation = replace(
                        plan,
                        candidate,
                        control_root=self.control_root,
                        rollback_password=rollback_password,
                        cancel=cancel,
                    )
                except Exception as error:
                    if isinstance(error, CaptureReviewRequired):
                        # The safety copy found something else than Review did.
                        with self._lock:
                            self._credential_reviews.pop(_reviewed_plan_key(plan), None)
                    self._link_pending_candidate(operation, candidate)
                    if getattr(error, "issues", None) == (
                        "credential_isolated_retention_required",
                    ) and _retention_installs_keys(candidate, plan):
                        # TASK-41124: the review says the restore installs it.
                        # Merged, so a result already recorded is kept (RLock).
                        with self._lock:
                            self._update(
                                operation,
                                result={
                                    **self._states[operation]["result"],
                                    "personal_context_keys_installed": True,
                                },
                            )
                    raise
                result = {
                    "journal_operation_id": journal_operation,
                    "restoration_validated": True,
                }
                _verify_personal_context(self, operation, plan)
            self._update(operation, phase="restoration_validated", result=result)

        return self._start("restore", restore)

    def _link_pending_candidate(self, operation, candidate, *, plan=None):
        from .publication import _plan_digest
        from .recovery_copies import _journal

        for pending in self.pending_operations():
            journal = _journal(self.control_root, pending["operation_id"])
            with journal._locked(exclusive=False) as parent:
                records = journal._records(parent)
            matched = records and (
                records[0].evidence.get("stage", {}).get("path") == str(candidate)
                if candidate is not None
                else records[0].evidence.get("plan_digest") == _plan_digest(plan)
            )
            if matched:
                self._update(
                    operation,
                    phase="recovery_required",
                    result={"journal_operation_id": journal.operation_id},
                )
                return

    def pending_operations(self):
        """Discover strict fixed pending records even during an activation pair write.

        This only offers recovery. Ordinary startup remains fenced, and the
        selected executor independently validates the exact operation and pair.
        """
        from . import bootstrap
        from .control_records import _Pending

        root = bootstrap.default_bootstrap_root()
        try:
            os.stat(root, follow_symlinks=False)
        except FileNotFoundError:
            return ()
        pending = []
        with pinned_directory(root) as parent:
            info = os.fstat(parent)
            if info.st_uid != os.geteuid() or info.st_mode & 0o077:
                raise ValueError("bootstrap_not_private")
            with os.scandir(parent) as entries:
                for index, entry in enumerate(entries):
                    if index >= bootstrap.MAX_RECORDS:
                        raise ValueError("too_many_records")
                    if not entry.name.startswith("pending-"):
                        continue
                    raw = bootstrap._read(parent, entry.name)
                    row = _Pending.model_validate(raw).model_dump()
                    if (
                        set(raw) != set(row)
                        or entry.name
                        != "pending-" + bootstrap._key(row["operation_id"]) + ".json"
                        or not bootstrap._strings(row["namespaces"])
                        or not bootstrap._paths(row["selectors"])
                        or not bootstrap._paths([row["control_root"]])
                    ):
                        raise ValueError("invalid_pending")
                    pending.append(row)
        return tuple(
            MappingProxyType(
                {
                    "operation_id": row["operation_id"],
                    "config_paths": tuple(row["selectors"]),
                }
            )
            for row in sorted(pending, key=lambda row: row["operation_id"])
            if Path(row["control_root"]) == self.control_root
        )

    def start_recovery(self, operation_id, *, action, rollback_password=None):
        """Resume an explicit durable operation through its existing executor."""
        state = self.status(operation_id)
        if action not in state["actions"]:
            raise ValueError("recovery_action_unavailable")

        def recover(operation, cancel):
            from tldw_chatbook.Backup_Recovery.models import _mobile_operation_budgets

            from .replacement import recover_replacement

            mobile_budgets = (
                _mobile_operation_budgets()
                if state["mode"] == "mobile_consolidation"
                else None
            )

            self._update(
                operation,
                phase="recovery_required",
                result={"journal_operation_id": operation_id},
            )
            if state["mode"] == "mobile_consolidation":
                from .mobile_consolidation_recovery import (
                    _finish_import,
                    _finish_terminal,
                )

                if action == "rollback":
                    from .mobile_rollback import _rollback_import

                    _rollback_import(
                        self,
                        operation_id,
                        rollback_password,
                        cancel,
                        _budgets=mobile_budgets,
                    )
                    outcome = "mobile_rolled_back"
                elif state["phase"] == "mobile_committed":
                    _finish_terminal(
                        self, operation_id, cancel, _budgets=mobile_budgets
                    )
                    outcome = "mobile_committed"
                else:
                    _finish_import(
                        self,
                        operation_id,
                        rollback_password,
                        cancel,
                        _budgets=mobile_budgets,
                    )
                    outcome = "mobile_committed"
            elif state["mode"] == "isolated":
                from . import bootstrap
                from .isolated_restore import _finish_isolated
                from .plan_records import load_plan
                from .recovery_copies import _journal

                journal = _journal(self.control_root, operation_id)
                plan = load_plan(journal)
                with journal._locked(exclusive=False) as parent:
                    records = journal._records(parent)
                prepared = next(
                    (row for row in records if row.event == "prepared"), None
                )
                if prepared is not None:
                    from .control_records import _recovery_pending
                    from .journal import _Prepared

                    association = _recovery_pending(
                        bootstrap.default_bootstrap_root(),
                        journal,
                        _Prepared.model_validate(prepared.evidence),
                    )
                    names = tuple(association.namespaces)
                else:
                    # Pair publication cannot precede prepared/installed evidence.
                    pending, _ = bootstrap._records(bootstrap.default_bootstrap_root())
                    association = next(
                        row for row in pending if row["operation_id"] == operation_id
                    )
                    if Path(association["control_root"]) != self.control_root:
                        raise ValueError("recovery_control_mismatch")
                    names = tuple(association["namespaces"])
                _finish_isolated(
                    Path(records[0].evidence["stage"]["path"]),
                    plan,
                    journal,
                    names,
                    operation_id,
                    cancel,
                )
                outcome = "committed"
            else:
                try:
                    outcome = recover_replacement(
                        operation_id,
                        control_root=self.control_root,
                        action=action,
                        rollback_password=rollback_password,
                        cancel=cancel,
                    )
                except ValueError as error:
                    if str(error) in {
                        "replacement_check_timeout",
                        "replacement_rolled_back",
                    }:  # raised once the previous data is back: nothing to recover
                        self._update(operation, phase="rolled_back")
                    raise
            if outcome == "committed" and state["mode"] != "isolated":
                from .plan_records import load_plan
                from .recovery_copies import _journal

                plan = load_plan(_journal(self.control_root, operation_id))
                _verify_personal_context(self, operation, plan)
            self._update(
                operation,
                phase=outcome,
                result={
                    "journal_operation_id": operation_id,
                    "restoration_validated": outcome == "committed",
                    "mobile_consolidated": outcome == "mobile_committed",
                    "rolled_back": outcome in {"rolled_back", "mobile_rolled_back"},
                    "aborted": outcome == "aborted",
                },
            )

        return self._start("recover", recover)

    def recovery_copies(self):
        return list_recovery_copies(self.control_root)

    def recovered_media_details(self, *, limit=20, offset=0):
        """Read current-profile catalog facts without starting the media owner."""
        from .recovered_media import list_recovered_media

        with _selected_recovered_media() as source:
            details = list_recovered_media(source.root, limit=limit, offset=offset)
            return MappingProxyType(
                {
                    "config": str(source.config),
                    "details": details,
                    "status": "absent" if details is None else "available",
                }
            )

    def review_recovered_media(self, asset_id):
        from .recovered_media import review_recovered_asset

        with _selected_recovered_media() as source:
            return _RecoveredProfileReview(
                source,
                review_recovered_asset(source.root, asset_id),
            )

    def start_recovered_media_action(self, review, *, action, user_selected):
        """Retain accepted checked owner work even when its view navigates away."""
        if type(review) is not _RecoveredProfileReview or user_selected is not True:
            raise ValueError("preview_required")
        if action not in {"delete", "cleanup"}:
            raise ValueError("recovery_action_unavailable")

        def mutate(operation, cancel):
            from .recovered_media import cleanup_reviewed_asset, delete_reviewed_asset

            # Once the checked owner commits, later selector edits cannot undo
            # that result. The accepted source lease remains held throughout.
            with _selected_recovered_media(recheck_after=False) as source:
                if source != review.source or review.asset.root != source.root:
                    raise ValueError("recovered_review_changed")
                archive_reader._check(cancel)
                self._update(operation, phase="updating_recovered_media")
                if action == "delete":
                    delete_reviewed_asset(review.asset)
                    changed = True
                else:
                    changed = cleanup_reviewed_asset(review.asset)
            self._update(
                operation,
                phase="recovered_media_updated",
                result={"asset_id": review.asset.asset.asset_id, "changed": changed},
            )

        return self._start("recovered_media", mutate)

    def delete_copy(self, operation_id, *, user_selected):
        from .recovery_copies import delete_recovery_copy

        return delete_recovery_copy(
            self.control_root, operation_id, user_selected=user_selected
        )

    def start_delete_copy(self, operation_id, *, user_selected):
        """Explicit deletion stays on the app-owned worker through native completion."""

        def delete(operation, cancel):
            archive_reader._check(cancel)
            self._update(operation, phase="deleting_recovery_copy")
            self.delete_copy(operation_id, user_selected=user_selected)
            self._update(
                operation,
                phase="recovery_copy_deleted",
                result={"deleted_operation_id": operation_id},
            )

        return self._start("delete_recovery_copy", delete)

    def current_requirements(self):
        """Present current paired owner state independently of historical copies."""
        from . import bootstrap
        from .activation import ActivationStore
        from .generation_witnesses import _witnesses_now as _witnesses
        from .storage_admission import acquire_storage

        selected = bootstrap.effective_config_path()
        unknown = {
            "config": str(selected),
            "operation_id": None,
            "generation": None,
            "required_owners": None,
            "pending_owners": None,
            "requirements_checked": False,
            "needs_setup": None,
            "status": "requirements_unavailable",
        }
        try:
            with acquire_storage(selected) as lease:
                witnesses = _witnesses(selected, lease)
                root, _ = lease.execution_context(selected)
                _, profiles, _ = bootstrap._control_records(root)
                profile = next(
                    (row for row in profiles if row["selector"] == str(selected)), None
                )
                witness = profile.get("activation") if profile else None
                if witness is None:
                    # No surviving selected-generation evidence is not a claim
                    # that every optional capability is configured or approved.
                    return MappingProxyType(
                        {**unknown, "status": "no_verified_generation"}
                    )
                if witness not in witnesses:
                    return MappingProxyType(unknown)
                required = tuple(witness["owners"])
                store = ActivationStore(Path(witness["store_root"]))
                pending = tuple(
                    owner
                    for owner in required
                    if not store.allowed(witness["generation"], owner)
                )
                checked = _witnesses(selected, lease)
                _, latest, _ = bootstrap._control_records(root)
                if (
                    bootstrap.effective_config_path() != selected
                    or checked != witnesses
                    or next(
                        (row for row in latest if row["selector"] == str(selected)),
                        None,
                    )
                    != profile
                ):
                    return MappingProxyType(unknown)
                return MappingProxyType(
                    {
                        "config": str(selected),
                        "operation_id": witness["operation_id"],
                        "generation": witness["generation"],
                        "required_owners": required,
                        "pending_owners": pending,
                        "requirements_checked": True,
                        "needs_setup": bool(pending),
                        "status": "requirements_checked",
                    }
                )
        except (OSError, ValueError, RuntimeError):
            return MappingProxyType(unknown)

    @contextmanager
    def _reviewed_generation(self, generation, owners, changed):
        """Hold the selected profile's lease and yield the activation store of
        the reviewed current generation, refusing with ``changed`` unless that
        generation is still current, requires ``owners`` and is a live paired
        witness. Approval is per generation, so it covers every profile that
        recovery restored."""
        from . import bootstrap
        from .activation import ActivationStore
        from .generation_witnesses import _witnesses_now as _witnesses
        from .storage_admission import acquire_storage

        selected = bootstrap.effective_config_path()
        with acquire_storage(selected) as lease:
            root, _ = lease.execution_context(selected)
            _, profiles, _ = bootstrap._control_records(root)
            witness = next(
                (
                    row.get("activation")
                    for row in profiles
                    if row["selector"] == str(selected)
                ),
                None,
            )
            if (
                witness is None
                or witness["generation"] != generation
                or not set(owners) <= set(witness["owners"])
                or witness not in _witnesses(selected, lease)
            ):
                raise ValueError(changed)
            yield ActivationStore(Path(witness["store_root"]))

    def approve_config(self, generation):
        """Approve only `config` for the reviewed current generation (TASK-40711).

        This turns model-catalog auto-refresh and workspace change tracking
        back on. It never approves `runtime.sync_state`: server sync waits for
        the sync-identity review (TASK-40139; owner ruling of 2026-11-12 in
        TASK-40137).
        """
        with self._reviewed_generation(
            generation, ("config",), "config_review_changed"
        ) as store:
            store.approve(generation, "config")

    def approve_models(self, generation):
        """Approve only `models.artifacts` for the reviewed current generation
        (TASK-41301; owner decision 2026-11-16, "Separate model-files review").

        The one approver of restored model files: local model downloads,
        installs and activation, speech start-up and a restored local embedding
        model (which also keeps its own exact-files receipt) all use it.
        """
        with self._reviewed_generation(
            generation, ("models.artifacts",), "models_review_changed"
        ) as store:
            store.approve(generation, "models.artifacts")

    def approve_speech(self, generation):
        """Approve only the restored voices and voice profiles (TASK-41119).

        Speech start-up also needs `config` and `models.artifacts`, which keep
        their own reviews; this approves neither.
        """
        with self._reviewed_generation(
            generation, ("tts.profile_store", "tts.voices"), "speech_review_changed"
        ) as store:
            store.approve(generation, "tts.profile_store")
            store.approve(generation, "tts.voices")

    @staticmethod
    def _sync_state_path():
        """The current profile's sync state database (`runtime.sync_state`)."""
        import tomllib

        from tldw_chatbook.runtime_policy.server_parity_state import (
            SYNC_STATE_DB_FILENAME,
        )

        from . import bootstrap
        from .profile_paths import user_data_dir
        from .storage_admission import _read_recovery_file, acquire_storage

        selected = bootstrap.effective_config_path()
        with acquire_storage(selected):
            raw = _read_recovery_file("config", selected, max_bytes=16 * 1024**2)
        return user_data_dir(tomllib.loads(raw.decode("utf-8"))) / SYNC_STATE_DB_FILENAME

    def sync_identity_review(self):
        """What the sync-identity review would clear, or None (TASK-40139).

        Raises:
            ValueError: ``sync_identity_unavailable`` when the sync state cannot
                be read; other failures keep their own code.
        """
        import sqlite3

        from tldw_chatbook.Sync_Interop.recovery import sync_identity_review

        try:
            return sync_identity_review(self._sync_state_path())
        except sqlite3.Error:
            raise ValueError("sync_identity_unavailable") from None

    def approve_sync_identity(self, shown):
        """Clear the restored sync identity the user saw counted, then approve
        `config` and `runtime.sync_state` together (owner ruling, TASK-40137)."""
        import sqlite3

        from tldw_chatbook.Sync_Interop.recovery import approve_sync_identity

        try:
            approve_sync_identity(self._sync_state_path(), shown=shown)
        except sqlite3.Error:
            raise ValueError("sync_identity_unavailable") from None

    def profiles(self):
        """Enumerate locally associated restored profiles and recheck launch evidence."""
        from . import bootstrap
        from .isolated_restore import profile_requirements
        from .journal import _Prepared
        from .recovery_copies import _journal

        _, bindings = bootstrap._records(bootstrap.default_bootstrap_root())
        operations = {
            row["activation"]["operation_id"]
            for row in bindings
            if row.get("activation", {}).get("store_root")
            == str(self.control_root / "activation")
        }
        profiles = {}
        for operation in sorted(operations):
            journal = _journal(self.control_root, operation)
            with journal._locked(exclusive=False) as parent:
                records = journal._records(parent)
            prepared = _Prepared.model_validate(
                next(row.evidence for row in records if row.event == "prepared")
            )
            for entry in prepared.isolated_profiles:
                try:
                    requirements = profile_requirements(
                        entry.profile_id, self.control_root
                    )
                except (OSError, ValueError, RuntimeError):
                    status = "recovery_required"
                    requirements = {
                        "generation": None,
                        "required_owners": None,
                        "pending_owners": None,
                        "requirements_checked": False,
                        "needs_setup": None,
                    }
                else:
                    status = "restoration_validated"
                profiles[entry.profile_id] = MappingProxyType(
                    {
                        "profile_id": entry.profile_id,
                        "config": entry.config,
                        "data": entry.data,
                        "status": status,
                        **requirements,
                    }
                )
        return tuple(profiles[key] for key in sorted(profiles))

    def start_open_profile(self, profile_id):
        """The view suspends its terminal while this fresh app owns it."""

        def launch(operation, cancel):
            from .isolated_restore import launch_profile, profile_requirements
            from .profile_open import _expected, opened_receipt

            archive_reader._check(cancel)
            self._update(operation, phase="opening_profile")
            attempt = uuid4().hex
            expected = _expected(profile_id, self.control_root, attempt)
            code = launch_profile(profile_id, self.control_root, launch_attempt=attempt)
            if code:
                raise ValueError("profile_process_failed")
            receipt = opened_receipt(profile_id, self.control_root, attempt)
            if receipt is not None and receipt != expected:
                raise ValueError("profile_open_generation_changed")
            self._update(
                operation,
                phase="opened_successfully" if receipt else "profile_process_exited",
                result={
                    "profile_id": profile_id,
                    "exit_code": code,
                    "opened_successfully": receipt is not None,
                    **profile_requirements(profile_id, self.control_root),
                },
            )

        return self._start("open_profile", launch)

    def preview_backup(self, config_paths, *, options, include_known_profiles=False):
        from .capture import _capture_options
        from .capture_service import preview_capture

        settings, _, _, _ = _capture_options(options)
        if settings["credential_mode"] == "rollback":
            raise ValueError("invalid_backup_credential_mode")
        return preview_capture(
            config_paths,
            options=settings,
            include_known_profiles=include_known_profiles,
        )

    def backup_capability(self, destination, *, options):
        """Return the installed Complete decision for normalized operation inputs."""
        from .capture import _capture_options
        from .profile_paths import lexical_path
        from .qualification import complete_capture_capability

        settings, _, _, _ = _capture_options(options)
        staging = settings.get("staging_parent", Path(tempfile.gettempdir()).resolve())
        return complete_capture_capability(
            staging_parent=staging,
            destination=lexical_path(destination),
            control_root=self.control_root,
        )

    def replacement_capability(self, plan):
        """Return the installed new-replacement decision for one reviewed plan."""
        from .qualification import replacement_capability

        return replacement_capability(plan, control_root=self.control_root)

    def preview_backup_details(
        self, config_paths, *, options, destination, include_known_profiles=False
    ):
        """Show current per-volume capture estimates; execution rechecks actual space."""
        from .capture import _capture_options
        from .capture_service import _validate_backup_suffix
        from .profile_paths import lexical_path
        from .qualification import require_supported_sqlite
        from .space import _MARGIN, _volume

        # TASK-42546: an old SQLite would list valid stores as unavailable.
        require_supported_sqlite()
        settings, selections, _, _ = _capture_options(options)
        destination = lexical_path(destination)
        _validate_backup_suffix(destination, encrypted=settings["encrypted"])
        inventory = self.preview_backup(
            config_paths,
            options=settings,
            include_known_profiles=include_known_profiles,
        )
        from .data_groups import BACKUP_GROUPS, resolve_inventory_groups

        group_scope = resolve_inventory_groups(inventory.items, selections.data_groups)
        estimate = sum(
            os.stat(item.path).st_size
            for item in inventory.items
            if item.path is not None and item.status == "included"
        )
        staging = settings.get("staging_parent", Path(tempfile.gettempdir()).resolve())
        volumes = {}
        for path, required in (
            (staging, estimate * 2),
            (lexical_path(destination), estimate * (5 if settings["encrypted"] else 3)),
        ):
            device, ancestor = _volume(path)
            prior, _ = volumes.get(device, (0, ancestor))
            volumes[device] = prior + required, ancestor
        capacity = []
        for required, ancestor in volumes.values():
            free = shutil.disk_usage(ancestor).free
            capacity.append(
                MappingProxyType(
                    {
                        "path": str(ancestor),
                        "required_bytes": required + _MARGIN,
                        "available_bytes": free,
                        "sufficient": free >= required + _MARGIN,
                    }
                )
            )
        return MappingProxyType(
            {
                "inventory": inventory,
                "data_groups": tuple(MappingProxyType({
                    "group_id": group.group_id, "label": group.label,
                    "description": group.description,
                }) for group in BACKUP_GROUPS),
                "requested_groups": group_scope.requested_groups,
                "effective_groups": group_scope.effective_groups,
                "required_groups": group_scope.required_groups,
                "whole_profile": selections.data_groups is None,
                "complete": inventory.complete
                and not any(
                    item.owner.startswith("external.") and item.status == "included"
                    for item in inventory.items
                ),
                "estimated_source_bytes": estimate,
                "capacity": tuple(capacity),
                "credential_mode": settings["credential_mode"],
                "credential_coverage": "checked_during_capture",
                "availability": self.backup_capability(destination, options=settings),
                "maintenance": "Writers pause while data is copied and resume before archive packaging.",
            }
        )

    def start_backup(
        self,
        config_paths,
        approved_scope,
        destination,
        *,
        options,
        password,
        include_known_profiles=False,
    ):
        """Capture coherently, resume writers, then verify and publish an archive."""
        from .capture import _capture_options
        from .capture_service import _validate_backup_suffix
        from .profile_paths import lexical_path

        settings, _, limits, _ = _capture_options(options)
        if settings["credential_mode"] == "rollback":
            raise ValueError("invalid_backup_credential_mode")
        if settings["encrypted"] != (password is not None) or password == b"":
            raise ValueError("encryption_password_required")
        config_paths, destination = tuple(config_paths), lexical_path(destination)
        _validate_backup_suffix(destination, encrypted=settings["encrypted"])
        available, reason = self.backup_capability(destination, options=settings)
        if not available:
            raise ValueError(reason)

        def backup(operation, cancel):
            from . import archive_reader, archive_writer, capture_service

            available, reason = self.backup_capability(destination, options=settings)
            if not available:
                raise ValueError(reason)
            self._update(operation, phase="capturing")
            captured = capture_service.capture(
                config_paths,
                approved_scope,
                destination,
                options=settings,
                cancel=cancel,
                include_known_profiles=include_known_profiles,
            )
            info = os.stat(captured.root, follow_symlinks=False)
            identity = info.st_dev, info.st_ino
            try:
                self._update(operation, phase="packaging")
                archive = archive_writer.write_archive(
                    captured, destination, password=password, cancel=cancel
                )
                complete = (
                    captured.inventory.complete
                    and archive_reader._manifest(
                        archive.manifest_bytes, limits, password is not None
                    ).consistency
                    == "coherent"
                )
                self._update(
                    operation,
                    phase="archive_verified",
                    result={
                        "path": str(archive.path),
                        "sha256": archive.digest,
                        "archive_verified": True,
                        "complete": complete,
                    },
                )
            finally:
                try:
                    self._discard_workspace(captured.root, identity)
                except OSError:
                    # A published archive remains visible if temporary cleanup fails.
                    self._update(
                        operation, issues=("private_staging_cleanup_required",)
                    )

        return self._start("backup", backup)

    @staticmethod
    def _discard_workspace(work, identity):
        with pinned_directory(work) as parent:
            info = os.fstat(parent)
            if (info.st_dev, info.st_ino) != identity:
                raise OSError("inspection_workspace_changed")
        shutil.rmtree(work)

    def current(self):
        """Return the latest operation snapshot when a view is reopened."""
        with self._lock:
            return next(reversed(self._states.values()), None)

    def status(self, operation_id):
        """An immutable snapshot remains valid after subsequent worker updates."""
        with self._lock:
            cached = self._states.get(operation_id)
        if cached is not None and not any(
            row["operation_id"] == operation_id for row in self.pending_operations()
        ):
            return cached
        from .recovery_copies import _journal

        journal = _journal(self.control_root, operation_id)
        with journal._locked(exclusive=False) as parent:
            records = journal._records(parent)
        if not records:
            raise ValueError("recovery_evidence_missing")
        phase = records[-1].event
        pending = any(
            row["operation_id"] == operation_id for row in self.pending_operations()
        )
        terminal = (
            phase
            in {
                "committed",
                "rolled_back",
                "prepublication_aborted",
                "mobile_committed",
                "mobile_rolled_back",
            }
            and not pending
        )
        events = {row.event for row in records}
        mode = next(
            (row.evidence["mode"] for row in records if row.event == "prepared"), None
        )
        if records[0].event == "mobile_prepared":
            mode = "mobile_consolidation"
        if mode is None:
            from .plan_records import load_plan

            mode = load_plan(journal).mode
        actions = ()
        if mode == "mobile_consolidation" and phase == "mobile_committed":
            actions = ("finish",)
        elif pending and mode == "mobile_consolidation":
            if "mobile_rollback_started" in events:
                actions = ("rollback",)
            else:
                actions = (
                    ("finish", "rollback")
                    if any(
                        row.event == "mobile_capture_verified"
                        and row.evidence["purpose"] == "canonical"
                        for row in records
                    )
                    else ("finish",)
                )
        elif pending and mode == "isolated":
            actions = ("finish",)
        elif (
            pending
            and mode == "replace"
            and events <= {"candidate_staged", "prepared", "prepublication_aborted"}
        ):
            # The executor re-proves untouched originals under native maintenance
            # before any terminal record or own-fence cleanup can occur.
            actions = ("abort",)
        elif pending and mode == "replace" and "rollback_verified" in events:
            actions = (
                ("finish",)
                if phase == "committed"
                else (
                    ("rollback",)
                    if "rollback_started" in events
                    else ("finish", "rollback")
                )
            )
        return MappingProxyType(
            {
                "operation_id": operation_id,
                "kind": "recovery",
                "mode": mode,
                "state": "succeeded" if terminal else "recovery_required",
                "phase": phase,
                "cancellation_requested": False,
                "actions": actions,
                "result": MappingProxyType(
                    {
                        "journal_operation_id": operation_id,
                        "restoration_validated": terminal and phase == "committed",
                        "mobile_consolidated": terminal and phase == "mobile_committed",
                        "rolled_back": terminal
                        and phase in {"rolled_back", "mobile_rolled_back"},
                        "aborted": terminal and phase == "prepublication_aborted",
                    }
                ),
                "issues": () if terminal else ("recovery_required",),
            }
        )

    def wait(self, operation_id, *, timeout=None):
        """For worker/CLI callers; views normally observe status without waiting."""
        with self._lock:
            future = self._futures[operation_id]
        future.result(timeout=timeout)
        return self.status(operation_id)

    def cancel(self, operation_id):
        """Request cancellation; native work owns when it is safe to stop."""
        with self._lock:
            if not self._futures[operation_id].done():
                self._cancellations[operation_id].set()
                self._update(operation_id, cancellation_requested=True)

    def close(self):
        """App shutdown waits for native work before discarding private inspection."""
        with self._lock:
            self._closed = True
            for operation, future in self._futures.items():
                if not future.done():
                    self.cancel(operation)
        self._executor.shutdown(wait=True)
        with self._lock:
            for operation, (work, identity) in self._workspaces.items():
                if operation not in self._retained_workspaces:
                    self._discard_workspace(work, identity)
            self._workspaces.clear()
            self._archives.clear()
            self._credential_reviews.clear()
