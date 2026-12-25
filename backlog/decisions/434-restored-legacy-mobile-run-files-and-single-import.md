# ADR-434: Finding restored legacy run files, and importing legacy history once

Status: Accepted (implemented)
Date: 2026-12-24
Task: [TASK-48951](../tasks/task-48951%20-%20Use-restored-legacy-mobile-history-on-another-computer-without-a-second-import.md)
Amends: [ADR-244](244-shared-console-ownership-and-mobile-supervision.md), its legacy consolidation source discovery and one-time import rule
Preserves: [ADR-126](126-complete-local-backup-and-recovery.md)

## Context

A backup keeps the legacy `--serve` databases byte for byte at their own schema
version. Two parts of the consolidation relied on facts that a restore changes.

- **Run files.** `runs.db` names each run folder by the absolute path it had on the
  original computer (`change_snapshots.root`), and the workspace database does the
  same. A restore puts run files of a deferred owner into a review folder:
  `<profile>/inert/<id>`, or `<setup folder>/inert-<id>` for a replacement. The
  preview looked only at the old paths. It refused when a named folder was gone, and
  it silently left run files out when the old folder was one nobody had recorded.
- **One import.** The one-time claim of a consolidation is a control file beside the
  legacy folder, bound to that path. A backup leaves control files out, so a restored
  copy of a consolidated profile had the legacy history and no claim. Conflicting IDs
  get new ones, so a second import would copy every conversation.

## Decision

1. **The restore's own record says where the run files are.** Every committed restore
   already leaves private, receipt-bound evidence: the profile's activation record
   names the operation, and that operation keeps its verified restore plan and archive
   manifest. The preview, a normal backup and the consolidation read it. No new record,
   option or question is added, and the legacy databases are not written.
2. **The record applies only to the legacy `runs.db` that a restore put in place.**
   The plan must name that exact file as a restored legacy database. The newest such
   committed restore counts. A later replacement of other data and one that was undone
   are passed over, because they leave these run files in place. A later rollback is
   passed over together with the replacement it undid.
3. **For such a profile the restored folders replace the old paths**, even if a folder
   with the old path exists. A same-named folder on another computer is not the source.
   A restored folder counts as legacy input only when it holds a folder named after a
   run of the legacy `runs.db`; the current profile's own run files stay out.
4. **An incomplete restore is refused.** Every run-file item of that archived profile
   must have been unused, or both included in the archive and restored, and each
   restored folder and file must still be there. Other profiles in the same archive
   do not matter. Otherwise the existing
   `mobile_missing_file_dependency` stays.
5. **The import receipts decide whether history was already imported.** They are
   written in the same transaction as the imported rows and travel with the canonical
   databases, unlike the claim. A preview compares the legacy conversations, notes,
   workspaces and runs with the original IDs in the destination's receipts. One match
   refuses the import with `mobile_source_already_imported`. The built-in default
   workspace is not compared, because every profile has it. The claim keeps its role
   for an interrupted import, whose resumption does not run this check.
6. **An excluded citation key is refused only when it was used.** Every isolated
   restore replaces the citation key reference with a setup marker, and the rollback
   capture of a consolidation refused any such database. It now refuses only one with
   fingerprinted citation history, by the same proof that already allows an unused
   key to be missing. The import does not read the key.
7. **A running consolidation may read another operation's record.** The storage search
   inside a consolidation reads the profile's restore record, and so do the owners of
   evaluation and MCP files. While the consolidation held its own journal, reading any
   other journal was refused, so a restored profile could never finish. Reading is now
   allowed. Writing to another journal, or opening the held one a second time, is not.
8. **The accounted work limit is 16 GiB instead of 4 GiB.** Several owners read the
   restore record again in every storage search. The record of a replacement has more
   than a hundred entries, and a consolidation after one was measured at 8.6 GB. The
   limit counts work, not memory, and the 16 MiB proof limit is unchanged.

## Alternatives considered

- **Rewrite the paths in the restored legacy databases.** Rejected: they must stay
  byte-identical, and consolidation accepts only their exact old form.
- **Ask for the new folder in a reviewed relocation.** Rejected: the answer is already
  recorded and verified, and a hand-picked folder would need proof that it is the same
  data.
- **Restore run files to their old absolute paths.** Rejected: a restore must not write
  outside the folders the user chose, and the old path may belong to something else.
- **Put the claim in the backup.** Rejected: it is bound to a path, inode and local
  operation that mean nothing after a restore, and it would block a legitimate import
  after a rollback.
- **Look only at the profile's newest restore.** Rejected: any later replacement would
  hide the run files, partly without a visible refusal.
- **Share one parsed restore record between the owners.** Not done: it would change how
  four owners prove their evidence, and only saves time.
- **Compare the source fingerprint in the receipts.** Rejected: it covers path, inode
  and modification time, so a restored copy never matches.

## Consequences

- Legacy history restored on another computer can be previewed, backed up again and
  consolidated with its run files.
- Legacy or current chats with fingerprinted citation history still cannot be
  consolidated after an isolated restore. The refusal comes when the consolidation
  starts, not in the preview.
- One matching receipt refuses the whole source. History that an old version added to
  the legacy folder after the import therefore stays there, as the claim already
  required on the original computer. Two legacy profiles that share note IDs, for
  example through a server, cannot both be imported into one destination.
- Receipts disappear only together with the imported rows, when the databases from
  before the import are put back.
