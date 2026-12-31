# Local backup and recovery

Chatbook's **Backup & Restore** screen opens from **F9 → Settings → Backup & Restore**, or **Ctrl+P → backup**. A backup is a local
recovery archive, separate from a Chatbook content export. It covers selected
Chatbook-owned data; it does not back up a remote tldw server, the operating
system, or the application installer.

Complete backup and replacement have separate availability checks. They require
a matching qualified platform, the Python encryption backend, and supported storage
locations. Backup and every restore also need the SQLite that your Python uses to be
3.41.0 or newer: an older one cannot check a backup's databases. With an older one,
reviewing a backup, a restore or a rollback stops at once with "Backup and restore
need SQLite 3.41.0 or newer, and this Python uses SQLite …", naming the version found.
Inspecting a backup and extracting its files without restoring still work, and so does
the rest of Chatbook. Check a Python with
`python -c "import sqlite3; print(sqlite3.sqlite_version)"`. A Python that uses
Debian 12's system SQLite, such as the `python:3.12-bookworm` image, has 3.40.1;
Ubuntu 24.04's Python 3.12 has 3.45.1; and Pythons installed with
`uv python install` ship their own SQLite instead of the system's (3.49.1 and 3.50.4
in the macOS builds checked), so check the version there too.
The screen shows availability alongside coverage and required space. Follow the
operation's actual review and refusal messages; platform support alone does not
establish that a particular selection can be captured or restored.

## Create a backup

1. Open **Backup & Restore** and choose **Create backup**. Review the listed profile configurations;
   add another configuration explicitly if it is not listed. The default selection
   is **Everything**, which includes known owned profile data. To save specific
   modules, select **Choose groups** and check the groups you want.
2. Choose a new output file. Use `.tldw-backup.zip` for a plaintext archive or
   `.tldw-backup.zip.age` for an encrypted archive.
3. Select optional external folders, model IDs, temporary media, or diagnostic
   history if wanted. These are explicit additions. Arbitrary documents, external
   files, and diagnostic history can contain secrets that managed-credential
   filtering does not recognize.
4. Choose encryption and enter the password twice. **Include supported
   credentials** requires encryption. Credentials are excluded by default;
   unavailable or unsupported credentials are shown for review.
5. Choose **Review**, inspect coverage and exclusions, then confirm the reviewed
   backup. Acknowledging partial coverage does not make a partial archive complete.

A backup fails, as **Failed: capturing**, while a screen holds unsaved work or
work whose state cannot be told yet, such as a save still running or an open
dialog with fields. The status names the unsaved work and asks you to save or
discard it. A Console draft, including text dictation just put into the
composer, reads "Unsaved work: Console drafts and attachments, Console
composer." A screen whose state Chatbook could not check is named on its own
("Could not check for unsaved work in: Console."). It does not wait for the
pause deadline, and the backup is not tried again: save or discard the work, or
close the dialog, and start a new backup. Settings counts an unsaved edit in any
of its categories, shown or not.

A backup also fails when a speech model is still in use, and the status says
what holds it and when to run Backup ("A meeting is still transcribing; run
Backup after it ends."). If hands-free voice has ended but Chatbook could not
confirm its voice process stopped, the model stays in use until Chatbook
restarts, and the status says to restart Chatbook, then run Backup. "The
application could not pause background work in time" is kept for other work
that did not finish in time.

Chatbook checks each database before it opens it, and gives each check a few
seconds. On a very busy computer that can be too short, and a backup, restore or
later rollback then stops with "The computer was too busy: checking a database
took too long". Nothing you have saved was changed, so try again when the
computer is less busy.

A **Replace** restore or a later rollback also checks the restored data once it
is in place. If that check runs out of time, Chatbook normally puts your previous
data back, and the message says so. Review the restore or rollback again before
you start it again.

If a check runs out of time at another point after the restore or rollback has
begun to write, the status says that recovery is required. This can happen before
anything was replaced, and also after the restored data is in place, for example
at the last check of a restore to an isolated profile. Open **Recovery copies**
and use an action it offers: Abort, Roll back or Finish. See
[Interrupted recovery and retained copies](#interrupted-recovery-and-retained-copies).

Groups contain whole data stores. Conversations, notes, and personas share a
database and are backed up together. Required linked groups appear in the review.
**Complete selected coverage** means the chosen groups and their required data
are included; the archive does not include the deliberately unselected groups.
Configuration needed to interpret selected data is included as support, even
when Settings is unselected. Changing the selection requires a new review.

Selected external files have per-file stability checks. Their presence makes the
archive **Partial**, even when every selected file is included. Review and explicitly
acknowledge Partial creation. Partial archives support validated isolated recovery
and file extraction; they cannot replace existing installation data.

**Plugins** belong to the **Tools and skills** group. A backup holds the plugin
folder: the plugin registry, installed package bytes, every plugin's saved data,
and each repository fetch's checked snapshot and fetch record, which recovery
needs to re-verify a plugin installed from a repository. Left out, and shown as
excluded in the review: the plugin runtime lock file, the plugin change list
(`authority-changes.json`, which a later restore keeps so recovery can name the
changes it undoes), every `reset-…` folder that setting plugin authority up
again after a reset sets plugin files aside in (after a restore: the restored
registry, downloads and package files; otherwise: downloads made under the old
authority; a later restore keeps it),
and everything else in each fetch folder, such as the copies of your git and SSH configuration the fetch used
(they can hold credential helpers), its git object store (`repository.git`) and
its working copy (`content/`). Each is one excluded entry; Chatbook does not look
inside it. Plugins in use are not copied: while a plugin process may still be
running, or Chatbook's plugin service is active, the review lists
`plugin_writers_active` with an explanation and shows the plugin folder as
unavailable. A partial backup then leaves plugins out, and a backup of groups
without **Tools and skills** is unaffected. Chatbook keeps its plugin service
running from the first plugin use, in Plugins or in a Console chat that uses a
plugin, until you quit. For a complete backup after using plugins, quit Chatbook,
reopen it and back up before using plugins. If the review still lists
`plugin_writers_active` after reopening, an earlier session left a plugin process
recorded as running: open **Plugins → Authority…** and unlock plugin authority
(or recover it if already unlocked); if that session stopped unexpectedly, also
review the plugin's reboot reconciliation. Then quit, reopen and back up before
using plugins.

Keep the password separately. Chatbook does not retain it, and a lost password
cannot be recovered. Encryption does not eliminate plaintext working files:
capture, decryption, validation, and restore use private local staging with
best-effort cleanup. Allow space for staging, extracted data, and retained recovery
copies in addition to the output archive.

Supported credentials means readable values handled by Chatbook's credential
owners. Environment variable names are setup hints, not exports of the process
environment. An unreadable encrypted value is not a usable credential backup.
Inspect the reported omissions and re-enter missing credentials after recovery.
A credential that was never saved, such as one for a server or image service you
have not set up, is not an omission and does not make the backup partial. One that
was saved there and later removed from the keyring looks the same, so it is not
listed either. If the keyring is locked or unavailable, as it always is in a
profile that was restored separately, Chatbook cannot tell, and lists every
credential it might hold.

## Inspect and restore separately

Choose **Inspect / restore**, select the archive, supply its password when needed,
and choose **Inspect**. Inspection verifies the archive before destination review.
Archive paths never authorize writes to those locations on your computer.

Restore defaults to every available group in the archive. Choose groups to
restore a subset, including from an older full backup. Review lists any linked
groups that must accompany the selection. Destination fields follow the selected
groups.

For **Restore as isolated profile**, choose one new local folder and name for each
profile, plus a destination for each included external folder. Chatbook derives
the configuration and database paths, keeping shared databases together.
Place new profile folders beneath an existing private restore directory that is
separate from Chatbook's recovery storage. Review identifies unsuitable parents
before you confirm.
Choose **Review restore**, read the affected data
and setup requirements, then **Confirm reviewed restore**. After successful
validation and publication, use **Restored profiles** to open the profile in a
separate process. Opening it does not switch the running application's storage.

For custom tokenizers, the default tokenizer directory may already exist only if
it is empty, owned by you, and private. An isolated restore refuses an occupied
tokenizer destination.

Pet settings (the optional footer pet) belong to **Settings** and restore into the
new profile's configuration folder, beside its `config.toml`. Each restored profile
gets its own pets, including from an older backup taken while every profile shared
one pet folder.

An isolated restore retains included credentials in an encrypted recovery copy;
they do not need a destination slot. The restored configuration is sanitized, and
credentials still require the applicable local setup before use.

These results mean different things:

| Result | Meaning |
| --- | --- |
| Verified archive | The archive passed inspection; no installation is implied. |
| Validated restore | The restored installation passed the applicable checks. |
| Opened profile | The separate application launch completed its local read checks. |
| Needs setup | Restored capabilities or missing assets still need local review. |

For manual file recovery, use **Review extraction** and **Confirm inert
extraction** with selected groups and a new directory. Group labels show file
counts and sizes; choose a group containing files to recover saved content.
Extracted files are inert
bytes: this does not register, migrate, or open a working profile.

## Replace existing stored data

Choose **Replace selected stored data** and identify the existing local profile
configuration. From the normal application, **Continue in recovery mode** closes
Chatbook before replacement review. While a screen holds unsaved work, as under
**Create a backup**, it only names that work and asks you to save or discard it
first. If it only found screens it could not check, it names them and asks you
to check them for unsaved work. Enter
passwords and inspect the archive again in the fresh recovery screen; approval
does not carry across the restart.

Recovery mode uses the same system keyring as normal Chatbook, so your system may
ask you to unlock it. Saved passwords from an encrypted backup go into new keyring
entries, and the safety copy keeps the passwords you have now. Replace never
changes or deletes a password or key that was there before. If the backup holds
saved passwords and no usable keyring can be reached, the restore stops and says
so, and nothing is changed. Then unlock or set up the keyring, or restore into a
separate profile. Rolling back from a recovery copy that holds passwords needs the
keyring too. A
profile that was restored separately never uses the keyring, and neither does
recovery mode when you open it from one.

Selected groups replace their current data; individual records are not merged.
Unselected groups are preserved. If **Settings** is unselected, existing local
settings determine the destinations and remain unchanged. If Settings is selected,
restore also checks that unselected data remains reachable at its current paths.

An empty selected data source replaces its current contents with that empty state;
the safety copy retains the removed data.

Pet settings are part of **Settings** and live in each profile's configuration
folder, beside `config.toml`, so Replace treats them like the profile's other
settings files. A backup's pets replace the profile's pets, and a backup from a
profile without pets removes them, at the default configuration location
(`~/.config/tldw_cli`) as in a configuration folder of its own. The pet's dated copies are its own rotating
backups, so a backup leaves them out and Replace leaves the profile's copies in
place. A backup made before this change holds dated copies; a restore skips
them and still restores the current pets. An older backup taken while every profile
shared one pet folder restores its pets into this profile. If that backup holds
several profiles, restore all of them together, as for any data they share. The old shared folder
(`~/.config/tldw_chatbook`, or `%APPDATA%\tldw_chatbook` on Windows) is never
changed or removed.

A backup keeps track of each single file it saves, such as a database or a
settings file beside `config.toml`. If such a file is later removed, by a
restore or by you, the app still starts and later backups and restores still
work, as long as the same folder that held it is still there. A folder that
was deleted and created again, for example by a sync tool, is not the same
folder. If that folder is gone, as when the drive it is on is not connected,
or has been replaced, the app stops with "Recovery required" instead of
carrying on without it. So does a removed file that sat at the top level of a
drive or in a folder another drive is mounted on. A file the app started
tracking in an earlier version still stops it once the file is removed.

If source and target locations cannot
be matched safely, replacement refuses. Restore into a separate profile to recover
that selection without guessing which existing files to remove.

When **Files needing setup** is shown, choose an existing private folder outside
profile and recovery storage. Chatbook places those inactive recovered files there
without mixing them into the running profile's configuration.

Review the exact restore, retirement, and preservation lists. Preserved items can
be selected explicitly for inclusion in the safety copy where the review offers
them. If review requires related safety-copy files, choose **Select required
safety-copy files**, then **Review restore** again. Other preserved additions are
optional. These selections preserve their current bytes for recovery; they do not
add them to the replacement payload.

Supply and confirm a password for the encrypted rollback copy, even if the incoming
archive is plaintext. Replacement first requires a verified recovery copy of the
affected existing data. It must refuse if that copy or the reviewed target cannot
be safely established.

If an attempt reports credential omissions, review each displayed issue. An
untouched prepared replacement may need **Recovery copies → Abort untouched
replacement** before returning to inspection, choosing the explicit omission
acknowledgements, and creating a fresh reviewed plan. Do not treat an omission as
covered by the credential-recovery guarantee.

A **Replace** restore keeps credentials it cannot install in an encrypted archive and
asks you to accept that retention before anything is replaced. When the only such
credential is a Personal Context key that the restore installs itself, the review
says so instead of asking for manual recovery; a copy of the key also stays in the
encrypted archive.

Target changes invalidate review. Re-inspect and review the actual current state
instead of trying to reuse a stale confirmation.

First-time replacement may refuse a configuration folder that contains recovery
controls or unrelated files. The verified custom-folder layout keeps profile data
under a private configuration folder, with recovery controls elsewhere. Its storage
binding includes future lock and temporary files created inside that folder.

## Interrupted recovery and retained copies

Use **Recovery copies** to inspect recorded operations and available recovery
actions. The permitted action depends on the operation's durable state. Abort is
available for an untouched replacement; once publication starts, recovery must
finish or roll back at a safe boundary. Keep the rollback password available.

Each copy's **Coverage** line names the kinds of saved data that the restore replaced,
for example "Skills". If it says "unknown until you inspect this copy", enter the copy's
password and choose **Inspect recovery copy** to see what it holds.

**Roll back interrupted replacement** refuses when Chatbook cannot read back the CalDAV
password it saved for the previous Calendar, and that calendar still has a non-empty
`-wal` file, for example after a crash. The password may have been changed or removed
since, or access to it declined. The app shows only a general recovery message.

1. Unlock the keyring, allow Chatbook to read it, and try again.
2. If it still refuses, choose **Finish recovery** if it is offered. The recovery copy
   of your previous data is kept. Do not open, move or rename anything beside the
   Calendar database. Files there can still belong to your previous Calendar, and
   **Finish recovery** may need them exactly as they are.
3. **Finish recovery** can refuse too if the backup being restored includes the same
   CalDAV password and the restore has not created its own new entry yet (see the
   paragraph on new keyring entries below). First save what the old entry holds now,
   because it can be a newer password. Then put the old content back and try again. The
   entry's service is `tldw_chatbook.calendar.caldav` and its account starts with
   `caldav:`. Its whole content must be exactly as it was when Replace started. That is
   more than the password, so this needs a saved copy of the entry.
4. If **Finish recovery** still refuses, open **Recovery copies** again. If the **Pending
   recovery** entry is gone, recovery has ended, normally by undoing the restore and
   bringing your previous data back.
5. If the entry is still there, keep all files as they are and ask for help on the
   [issue tracker](https://github.com/rmusser01/tldw_chatbook/issues). A file with the
   database's name plus `-wal`, `-shm` or `-journal` beside a restored database can make
   **Finish recovery** refuse or undo the restore. Do not move it yourself: at the wrong
   moment, moving it or putting it back can block recovery or change your Calendar.

Close every other program that uses Chatbook's databases before you choose either action.
Both refuse when a non-empty `-wal` or `-journal` file lies beside a restored database and
Chatbook did not record it with your previous data, for example because another program
opened that database while recovery was pending. SQLite would apply the file to your
previous database and change it. The app then says that it found a SQLite log it did not
record. **Finish recovery** also refuses when such a file lies
beside a previous database that has not been replaced yet, because it can hold your newest
changes; **Roll back interrupted replacement** normally keeps both. After a refusal your
previous data is still there, and so is the **Pending recovery** entry. If neither action
gets through, follow step 5.

Recovery copies remain until explicit deletion. Deleting a copy removes that
later-rollback option; the UI asks for acknowledgement and protects copies needed
by active recovery. There is no automatic retention cleanup in this version.

For each server or calendar password it installs, a **Replace** restore creates a new
keyring entry and leaves the old one alone. **Finish recovery** refuses if the old
entry was changed or removed after the restore started, but before the new one was
created. The app shows only a general recovery message. Save what the old entry holds
now, put it back as it was, and try again. You can also choose **Roll back interrupted
replacement**, unless that has already refused.

**Roll back interrupted replacement** also stops when a password saved for your previous
data was changed since the restore started and the keyring can be read but not changed.
Rollback then needs a new keyring entry for the previous password. The app shows only a
general recovery message. While **Finish recovery** is still offered, no file has been
moved back yet, and you can choose:

- To get your previous data back, let Chatbook change the keyring and choose
  **Roll back interrupted replacement** again.
- To keep the restored data instead, choose **Finish recovery**. The recovery copy of your
  previous data is kept. If the keyring took part of the change, an unused entry with a
  previous password can stay in it. Leave it there: entries in use have similar names.
  After this, do not open the profile with an older Chatbook version. It does not start
  with this recovery record, but it changes nothing, and this version still opens it.

If the restore stopped before it had saved its own passwords, **Finish recovery** refuses
too. It has not replaced any file by then. Let Chatbook change the keyring and choose
**Roll back interrupted replacement**.

Once rollback has begun to move files back, only the rollback can go on, so
**Finish recovery** is no longer offered. If another saved password, one that rollback has
not already given a new entry, changes after that, the rollback needs a keyring it can
change before it can end.

Later rollback replaces changes made since the selected copy while first
preserving those current changes in a new verified encrypted safety copy. Select
the copy and current profile configuration, enter the old copy's password, and
choose **Review later rollback**. Review any reported credential omissions. If
offered, use **Abort untouched replacement**, then explicitly acknowledge the
omissions and request a fresh review. Changing the selection or acknowledgements
invalidates the reviewed plan.

Confirm the reviewed consequences, re-enter the old password, and provide matching
passwords for the new safety copy before executing later rollback. A refused
review is not a completed rollback; retain the existing copy and operation records.

Files and databases the restore created where the profile had none are removed
again by later rollback (a database with its `-wal` and `-shm` files). The review
refuses instead, and leaves the file, when such a file was replaced after the
restore or sits beside a configuration file that another profile's configuration
now shares. Two kinds of created data are not removed yet, so the review refuses
when a restore created them: a Personal Context database, and Saved chatbook
archives the restore added to an existing chatbooks folder.

## Manage recovered media

Open **Restored profiles → Recovered media details** for the current profile.
The list shows each asset's catalog state, recorded size, references, and recovery
holds. Recorded sizes remain visible after deletion; they are not a measurement
of current disk usage.

Choose **Review asset details** to see every affected reference, including aliases
from earlier restores or other profiles. Confirm the review before choosing
**Delete reviewed asset**. Deletion removes the payload and retains its deletion
history. Recovery holds prevent deletion. **Clean up reviewed orphan** is available
only when the asset has no references or holds.

Changes to the selected profile, asset references, or recovery state require a new
review. Cancel dismisses an unaccepted review; leaving the screen after accepting
an action does not cancel the operation.

## Recovery when normal startup is unavailable

The installed command is `tldw-cli`. Its recovery commands run before normal
configuration loading and application services. For example:

```console
tldw-cli recovery inspect /absolute/path/archive.tldw-backup.zip
tldw-cli recovery inspect /absolute/path/archive.tldw-backup.zip.age --ask-password
tldw-cli recovery copies
tldw-cli recovery copies --inspect OPERATION_ID
tldw-cli recovery recover OPERATION_ID
tldw-cli recovery recover OPERATION_ID --rollback --ask-password
tldw-cli recovery profiles
tldw-cli recovery profiles --open PROFILE_ID
```

Use IDs returned by the commands. `recover` without an action inspects the recorded
operation; `--finish`, `--rollback`, or `--abort` requests its corresponding recovery
action. This is distinct from starting a later rollback of a completed replacement.
Add `--ask-password` to `--finish` or `--rollback` when the recorded recovery needs
its encrypted safety archive; without that flag no recovery password is requested.
Abort does not require that password flag.
The `restore` command accepts repeatable `--group` arguments, such as
`--group prompts --group library`; omitting them restores all available groups.
Use `tldw-cli recovery restore --help` or `extract --help` for explicit destination
and selection arguments. Passwords are entered at prompts, never as command-line
arguments. If a nondefault control root was used, supply its actual path with
`tldw-cli recovery --control-root /absolute/path ...`.

## Setup after restore and compatibility

Open **Restored profiles** to see the **Current profile** setup summary. It follows
the current recovery generation, including replacement and later rollback, separately
from the list of isolated profiles. Missing or damaged local evidence is reported as
unavailable; it is not treated as completed setup. Historical recovery copies retain
their own operation status.

Restored data can be inspected locally while execution and reconnection remain
inactive. Opening a profile or restarting does not approve provider connections,
sync, schedules, MCP, skill scripts, model processes, downloads, or automatic
refresh. Use the owning feature's explicit recovery review when available; one
feature's approval does not approve another. Unavailable review controls leave the
corresponding capability inactive.

Restored settings have their own review. Until you approve them, model-catalog
auto-refresh and workspace change tracking stay off: **Current profile** lists
**Profile settings** under **Needs setup**, followed by a **Settings review** note and
**Approve settings**. Approving records the review for the generation shown, which
covers every profile that recovery restored, and turns both back on: workspace change
tracking at once, model-catalog auto-refresh from the next start. Local model files
(downloading, installing, activating or using them) and speech start-up also need
these settings, but each needs its own review as well, so approving settings alone
does not turn them on. It approves nothing else, and it does not resume server
sync: sync calls stay refused (`sync_activation_required`) until the restored sync
identity is reviewed separately. If the current profile changed after the summary was
shown, approval is refused; open **Restored profiles** again and review the new
summary.

Restored voices and voice profiles have their own review as well. Until you approve
them, speech start-up stays off: **Current profile** lists **Voice profiles** and
**Saved voices** under **Needs setup**, followed by a **Speech review** note and
**Approve voices**. Approving records the review for the generation shown, which
covers every profile that recovery restored, and approves only those two. Speech
also needs the restored settings (**Approve settings**) and model files (**Approve
model files**) approved; it starts from the next start once all three are.

Restored model files have their own review too. Until you approve them, local model
files (downloading, installing, activating or using them), speech start-up and a
restored local embedding model stay off: **Current profile** lists
**Model files** under **Needs setup**, followed by a **Model files review** note
and **Approve model files**. Approving records the review for the generation shown,
which covers every profile that recovery restored, and approves only the model files.
A local embedding model for RAG also keeps its own review in **Settings →
Library/RAG** (below), which checks its exact files; RAG needs both.

Server sync has its own review too, beside **Approve settings**. A restore brings
back the old device's sync identity, so server sync (Notes, Chat and Personal
Context) stays off: otherwise it would act as the device the backup came from.
While a restored generation awaits it, **Current profile** shows a **Sync identity
review** that counts what it will clear: device ids, dataset bindings and cursors,
pull cursors, remote heads, Personal Context links, unsent changes and saved Prepare
results. **Clear sync identity and approve sync** clears all of them for every
server profile, then approves the profile settings and the sync state together.
Then prepare sync again: in Settings > Overview > **Advanced / Diagnostics**, choose
**Switch Source / Server**, then **Activate Server** with the same server. That
registers this device as a new one and downloads again (sync refuses to run until
then). Changes that were queued
but never sent are dropped from the queue (they stay in your local data). If the
counts changed after they were shown, nothing is cleared; open **Restored
profiles** again and review the new counts. If the sync state cannot be read, the
review says so and nothing changes. The old device stays registered on the server;
remove it there if it is lost.

Plugins restore only onto the profile and data folder they came from: their
registry and authority record those folder paths, so restoring them into a
separate profile, or after the profile's data folder moved, is refused with
`owner_relocation_unverified`. Choose groups without **Tools and skills** to
restore the rest of such a backup. Plugins downloaded from a
repository since the backup (a source refresh, an update check, an install or an
update) each leave a download folder the backup does not have, holding files a
backup never includes. **Review restore** lists those folders and the files that
removing them deletes, and offers **Remove newer plugin downloads**. Before you
press it, the review says what it does: it deletes each folder's git copy
(`repository.git`, `content`) and the copies of your git and SSH settings the
download made (`host-git-config`, `host-ssh-*`) now, with no safety copy, so a
rollback cannot bring them back; your own git configuration and `~/.ssh` are not
touched. Each folder's `snapshot` and its download record stay until you start
the restore, which moves them into the before-replacement safety copy with the
rest of your current data. Installed plugins keep working. The review then runs
again. `tldw-cli recovery restore` lists the same folders, files and warning,
then refuses (`plugin_fetch_removal_required`) unless you add
`--remove-newer-plugin-downloads`; with it, typing `remove` deletes them the same
way and the restore is reviewed again. (Uninstalling a plugin does not remove
these folders. Restoring without **Tools and skills** leaves them alone.) After a restore, plugins stay off until plugin
authority recovery completes: open **Plugins → Authority…** and unlock with the
plugin passphrase the backup was made with. With plugins unchanged since the
backup on the same computer, unlocking recovers them. On another computer at the
same paths, after the OS keyring was reset (the protected marker lives in the OS
keyring and is never in a backup), or after plugins changed since the backup,
the same passphrase opens **Recover plugins from this backup**, which lists what
recovery undoes before you confirm it. Restored folders with a new identity are
each reviewed on their own, and a lost passphrase falls back to a reset that keeps
saved data. See
[Managed plugin operations](Plugins/operations.md#after-restoring-a-backup).

Re-enter missing credentials, review external-folder bindings against their current
local contents, and explicitly rebuild derived indexes when required. Missing model
files are setup requirements; restore does not automatically download them. Historic
queued work and old permissions do not authorize replay.

Older chat-context sidecars retain their message relationships and historical
citation metadata. They keep the app's existing legacy provenance status.

Saved TTS reference audio is retained with its profile and recipe metadata. Loose
voice catalogs can still contain historical audio paths; their copied WAV files
need explicit setup before synthesis can use them.

Saved generated images return to the restored profile's image storage. Their files
can be read locally; generating new images still requires the applicable setup.

Saved RAG profiles can relocate known absolute index-directory settings when the
corresponding captured projection root is selected for restore. Missing or mismatched
roots are refused. Retained profiles, tracking records and index files still require
owner review and index validation before retrieval can use them.

For an existing local HF embedding model, use **Settings → Library/RAG** with the
active RAG profile selected and any draft changes saved or discarded:

1. Choose **Review local model**. Check the displayed model directory, file count,
   and recovery generations, then choose **Record review**. This records only the
   review of that model's exact files; it does not load or download a model or
   rebuild an index. The restored model files also need **Approve model files** in
   **Backup & Restore → Restored profiles**, in either order. If the folder is also
   part of another restored profile, the review names that profile's generation:
   its model files need their own **Approve model files** too, or RAG stays off.
2. Choose **Review recovery**, inspect the RAG owners, sources, and prerequisites,
   then choose **Approve RAG owners**. The review lists the owners it approves
   (Retrieval definitions, Retrieval indexes and Retrieval indexing records),
   and the message that follows names the ones it approved: "Approved RAG
   owners: …". Model permission and RAG permission are separate; neither
   approval completes index validation.
3. When the required local sources and model are available, choose
   **Reconcile / rebuild** and confirm that action. This explicitly rebuilds and
   verifies the index before recovered semantic retrieval can become available.

Changing the model or active settings invalidates the displayed review. Request a
fresh review rather than reusing an earlier confirmation.

The reviewed local-HF rebuild and retrieval route is qualified within the running
process. Reusing its saved projection after a fresh application launch remains
unavailable: a valid model-review receipt alone does not verify the saved vectors.
The app must retain that refusal until the projection prerequisites are met through
an explicit qualified reconciliation or rebuild. Restarting does not automatically
rebuild or approve the index; local source-content inspection remains available.

Archive format, owner schema, encryption, and native filesystem capabilities are checked
independently. A newer archive is not automatically compatible with an older app.
Unsupported formats may permit selected inert extraction without permitting an
installation restore. Keep a compatible application release with important archives;
do not use protocol-unaware older launchers against an interrupted recovery.

The implementation checks native protocol 2 capabilities on writable local APFS
on macOS, ext4 on Linux, and NTFS on Windows. Private ownership, containment,
exclusive publication, locking and persistence checks still apply to the actual
storage used by each operation. Missing capabilities produce a refusal.

The full installed backup, restore, replacement and retained-copy rollback flows
have passed on macOS, Linux and Windows. Native TTS reference backup, isolated
restore and fresh readback are also verified on all three platforms.
See the [cross-platform verification record](Development/backup-cross-platform-verification-2026-09-12.md)
for exact revisions, environments and results. Other filesystems and application
upgrade pairs have not been qualified.

Source, editable, wheel and source-distribution installs include the Python
encryption worker, which uses the existing PyCryptodome dependency. No Go
installation or separate encryption executable is required.
The evidence does not establish physical power-loss or device-detachment
recovery; retain recovery copies and operation records when resolving an interruption.

The controlling contracts are the [approved design](superpowers/specs/2026-09-07-complete-local-backup-restore-design.md),
the [Python encryption correction](superpowers/specs/2026-09-12-python-backup-encryption-design.md),
and [release qualification plan](superpowers/plans/2026-09-07-backup-recovery-06-release-evidence.md).
The [cross-platform correction](superpowers/specs/2026-09-12-cross-platform-backup-correction.md)
updates the platform operations without changing those recovery workflows.

## Legacy mobile history consolidation

Legacy `--serve` mobile sessions stored history under `<user_data_dir>/mobile`.
Shared Console ownership (ADR-244) consolidates that history into the canonical
profile stores before cutover. Always preview first:

```bash
python -m tldw_chatbook.Backup_Recovery consolidate-mobile \
  --source-config /absolute/source/config.toml \
  --target-config /absolute/target/config.toml --preview
```

Preview is read-only: it reports the physical legacy source, canonical
destination, record counts, identity conflicts, artifact dependencies, and
backup scope without mutating or creating databases. Normal backups include
recognized legacy stores and qualified referenced artifacts; unknown files,
unsupported schemas, missing dependencies, or unsafe aliases block capture.
Historical note file locators remain admitted database metadata without
capturing external files or activating Notes Sync.

### Pre-write refusals and imported history quarantine

Preflight refuses profiles containing histories that cannot be safely mapped
without forging native provenance:

- Populated detached traces whose deleted original conversation cannot be proved
  (empty detached traces and proved original conversations are supported).
- Calls recorded as `post_dispatch_promoted` through the Voice authorization path.
- Unresolved physical Git/worktree change-tracking snapshot dependencies (failed
  snapshots with recorded errors remain readable without opening Git).
- Unsupported populated legacy portrait, review-boundary, or prompt-mixin tables.

When a profile is refused, keep the original stores and recovery captures intact;
do not edit provenance flags or use an older binary to bypass validation.

After consolidation, imported automatic-work and execution authority remains
quarantined under immutable holds:

- Imported unfinished responses remain visible read-only; validated imported
  dispatch checkpoints support explicit `Discard` (retaining the user message so
  a fresh manual Send can follow) without releasing execution holds. Imported
  checkpoint-free continuations remain paused history.
- Explicit Goal `Remove payloads` can erase local private Goal bodies when
  complete committed receipts prove unsettled facts are imported history, while
  keeping accounting identity, tombstones, holds, and receipts intact.
- Imported linked notes appear on startup as paused candidates requiring explicit
  migration review (`import_review_required`) without activating file sync.

### Applying consolidation and recovering interrupted runs

Close all Chatbook instances using the source or target profile before applying.
For a brand-new canonical configuration, start Chatbook once with `--config` and
exit cleanly so required canonical owners exist before previewing.

```bash
python -m tldw_chatbook.Backup_Recovery consolidate-mobile \
  --source-config /absolute/source/config.toml \
  --target-config /absolute/target/config.toml --apply
python -m tldw_chatbook.Backup_Recovery recover OPERATION_ID
python -m tldw_chatbook.Backup_Recovery recover OPERATION_ID --finish --ask-password
```

Apply prints a fresh preview, asks you to type `consolidate`, and prompts for a
new encrypted rollback-archive password (keep it in case recovery is needed).
Pass the same `--control-root` before the subcommand when using a custom control
root. Pre-cutover rollback (`recover OPERATION_ID --rollback --ask-password`,
only when offered) restores the authenticated canonical pre-import snapshot,
retains displaced current objects, and leaves legacy source files untouched.
After committed cutover, restoring a retained canonical copy uses a fresh native
replacement review and Safety Copy.

Public start and recovery share a fixed 4 GiB cumulative materialization
allowance coupled to the native 16 MiB proof allowance, and ordinary post-cutover
checks (`require_mobile_cutover`) use a 64 MiB allowance with live read-only
SQLite transactions so concurrent `--serve` writes do not block cutover
verification. Preview and maintenance retain strict copy checks. See the
[qualification summary](superpowers/qa/2026-10-25-shared-console-mobile-supervision/README.md)
for verified software scope and release limits.
