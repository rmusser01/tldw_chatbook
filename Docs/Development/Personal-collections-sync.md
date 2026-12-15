# Personal collection sync

Chatbook and tldw_server can both create and edit named collections of mixed items. In Chatbook, open **Library → Collections → Personal collections**. On the server, open **Home → Workspace Hub → Personal collections**. Both editors can change names and descriptions, add, remove and reorder members, and archive or restore a collection. Two collections can share a name. A collection and each of its members have their own stable IDs.

## Link a Chatbook device

1. Activate the home server and enroll in personal Manual Sync in the Default workspace.
2. Open **Settings → Overview → Personal collections…** and confirm **Enable personal collections** on that device.
3. Choose **Automatic personal collection sync…** and confirm **Start** for recurring transfers. For a single exchange, open **Personal collections…** again and confirm **Sync personal collections**.

## Automatic personal collection sync

Automatic sync starts off on each installation. Once approved, Chatbook checks both ways after startup and every minute while it is open in Server mode on the enrolled home in the Default workspace. Changes made offline wait for a connected check. A busy library retries on a later check. Reopen **Automatic personal collection sync…** to see the last result in this session or choose **Stop**. A transfer already underway can finish. Stopping keeps the manual selection.

The timer exchanges editable collection names, descriptions, archive state and ordered members with their labels and references. Linked items have separate sync controls. Removing a member keeps the item in its own library. Legacy collections stay private until you explicitly review and import copies. The timer never imports or relinks them.

[Approval and ownership](../../backlog/decisions/395-automatic-personal-collections.md) · [Paired timer verification](../../Tests/Sync_Interop/test_automatic_personal_collections_live.py)

## First exchange and review

Each device selects this family independently of Reading List, Notes and Media. On first link both sides contribute their existing collections. An occupied collection ID or independent edits to the same collection appear under **Review personal collection changes…**. Compare the two complete versions, choose one and sync again. A change made while the comparison is open requires a fresh review. A retry after a lost response preserves any newer local edit.

Before replacing an acknowledged copy, Chatbook verifies that the home still has the device's last accepted version in that collection's history. If a restored home has an earlier version or has been edited since the restore on a different history, Settings shows both copies for review. If a complete scan finds that a previously accepted collection is missing, choose **Restore Chatbook copy on home** and sync again. Moving a Chatbook backup to a new profile preserves its editable collections and import history. The new installation must confirm enrollment before it can exchange them.

## Membership and legacy import

A member has a stored label, source type, creation date, and an optional reference to a portable Note, Media item, Chat conversation or Reading List bookmark. Membership order travels with the collection. Removing a member or archiving a collection preserves the referenced item. A receiving device can display the stored label even before it has the target.

In the Chatbook editor, **Review legacy import** previews the original folders and their membership. Confirm to copy the available folders, including archived ones. The original reader and complete JSON export remain available under **Legacy Collections data**. Known targets are linked only when the selected personal home already has a verified mapping. Missing and unknown targets retain their type, title and position. Legacy source IDs stay in the original library. A folder exceeding a format limit stays available in the legacy reader and export.

If a formerly missing target becomes available, activate the same personal home and open the import review again. The preview shows which links can now be added. Confirmation fills only surviving, unedited members, preserving any later changes to the collection's name or member order. A removed or edited member stays as the user left it. A change to an observed target or proposed collection edit invalidates an open review.

If the home saved several revisions while the importing device was offline, Chatbook cannot establish whether someone linked and then unlinked a member. It keeps those references as received. The editor still lets the user add a reference explicitly.

## Native product and wire format

The authenticated home resource is `/api/v1/personal-collections`. A list returns `{items,total}` with `limit` and `offset`. Each entry has `id`, `revision` and `record`. Create with `POST {record}`. Fetch one with `GET /{id}`. Save with `PUT /{id}` and `{expected_revision,record}`. A stale revision returns HTTP 409. Set the record's `archived` boolean to archive or restore.

The home advertises `personal_collections_v1`. Enrollment binds the authenticated account, personal dataset, registered device and current Collections database. Readiness, enable, scan and conditional item writes are under `/api/v1/sync/personal-collections`. Each accepted sync write and receipt commit together. The record preserves ordered members and exact authored text. It accepts up to 10,000 members and 8 MiB of canonical UTF-8 JSON per collection. [Wire format](../../tldw_chatbook/Sync_Interop/personal_collection_contract.py) · [Ownership and import decision](../../backlog/decisions/380-editable-personal-collections-and-reviewed-import.md)

The paired tests start a disposable authenticated server and file-backed Chatbook libraries. Set `TLDW_SYNC_SERVER_ROOT` to the matching server checkout and `TLDW_SYNC_SERVER_PYTHON` to its Python, then run `python -m pytest Tests/Sync_Interop/test_personal_collections_live.py Tests/Sync_Interop/test_automatic_personal_collections_live.py`. The automatic test waits for the real minute timer with Settings closed and checks native records again after restarting Chatbook. [Paired tests](../../Tests/Sync_Interop/test_personal_collections_live.py)
