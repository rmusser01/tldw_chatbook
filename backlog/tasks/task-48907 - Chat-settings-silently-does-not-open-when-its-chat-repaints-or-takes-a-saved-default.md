---
id: TASK-48907
title: >-
  Chat settings silently does not open when its chat repaints or takes a saved
  default
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 02:30'
updated_date: '2026-12-25 02:30'
labels:
  - console
  - settings
  - flake
priority: high
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`test_settings_save_reach.py::test_a_blank_chats_settings_draft_survives_its_own_credential_save[settings-elsewhere]` failed once in the required UI fast lane on PR 4364 (2026-12-24): opening Chat settings right after a save returned False. The rerun passed on the same commit. A failure there costs about 40 minutes and can evict pull requests from the merge queue.

The user sees the same thing as a key press that does nothing: Chat settings does not open and no message says why.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The path that returns False is shown under a forced condition, and the suspected paths that do not are named
- [x] #2 Chat settings opens while a reply streams into the chat, and when a Console sync refreshes the chat during the open
- [x] #3 Chat settings opens on the new values when its unused chat takes a newly saved default during the open
- [x] #4 The open is still refused when the user switches chat, the chat closes or is rebound, or the chat's settings change while a draft from Switch model is being opened
- [x] #5 The failing test passes unchanged under the forced conditions that made it fail
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace every way the open can return False, and force each suspect alone: a late first sync, another config save, and each lock held from another thread.
2. Pin the failing cases with tests on the real store, controller and screen method.
3. Fix the owner check of the explicit open. Leave the passive display memo as it is, since PR 4164 redesigns it.
4. Run the original test under the forced conditions, then the suites that use this path.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A product bug, fixed in the Console. The test was right and is unchanged.

**Cause.** Opening Chat settings captured a key for the chat, awaited several reads, and gave up without a word if the key had moved. Two harmless things moved it:
- **Repaints.** The key held the store's display revision, which only says "paint again". A Console sync's first roleplay refresh moves it twice even when nothing changed, and every streamed chunk moves it. So Ctrl+O did nothing for as long as a reply streamed.
- **A saved default.** An unused chat takes a newly saved default (D1) inside the open's own policy read, which moves the settings revision. The open then refused its own chat.

**Forced conditions**, on the real app test, one at a time:

| Condition during the open | Old | Fixed |
|---|---|---|
| the first sync's roleplay refresh arrives late | False | True |
| another writer saves a chat default | False | True |
| storage, config file or settings rebuild lock held 1.5 s by another thread | True | not rerun |

So a busy lock was not the cause: the five tries added on 2026-12-23 already cover it. With either of the first two forced, the original test now passes to its end.

**Fix.**
- `prepare_console_settings_context` compares the chat without its display revision and without the config source, and adds the message path, because a rolled-back message leaves the path with no payload change. If the same chat moved, it reads again, within the existing five tries. Once 15 s have passed it keeps the thinking policy it has instead of reading it again, because one such read may itself wait 30 s for a slow provider. A switched, closed or rebound chat is still refused.
- `_open_console_settings` prepares first and reads the chat's settings afterwards, so a default taken meanwhile is what the dialog shows. A draft handed over from Switch model is still refused when the chat's settings move during the open; its opener already tells the user.
- The context read may be kept when only a repaint happened under it, for this explicit open alone. The passive display memo keeps its exact rule.
- The dialog gets the inputs that were read. Looking them up again failed during a stream, because the estimate folds the pending text and moves the display revision once more. The first version of this fix opened a dialog stuck on "Loading context…"; the live check found it, and the tests now cover it.

**Evidence.** New tests in `test_console_settings_context_owner.py`: the six repaint cases and the new-default case failed on the old code and pass now. The Switch model case passed there too; it guards behaviour that must not change. Others pin the retry bounds, the path check, and that the passive display still refuses a repainted read. Live, two scratch profiles and a scripted server sending a word every 50 ms: on the old code five presses of Ctrl+O over about 300 words opened nothing; on the fixed code the first press opened the dialog.

**What is inferred.** The CI log does not say which change moved the key. The late sync fits best: the test opens settings as soon as the summary mounts, and the failing run got there quickly.

**Conflict to settle.** Draft PR 4164 (TASK-46217) redesigns the display memo and says the explicit open keeps refusing streamed text; three of its tests pin that. That was existing behaviour it chose to preserve. This task changes it on purpose, so those tests must change when 4164 is rebased.

**Known limits.**
- A message added to the chat, a reply finishing, or a settings change while the model list loads is still refused without a message, as an existing test requires. So is an open whose chat keeps moving through all five tries.
- The dialog's thinking policy can be one step old. If a reply's first continuation checkpoint is saved just after the policy read, or the chat changes during a policy read that runs past 15 s, the dialog can show "Auto" where the next open shows "Required". It is display only, and a dialog already open goes stale the same way.
- A config save during the open can likewise leave the policy or the inherited context values on the old config until the next open.
- Switch model's draft does not carry the settings revision it was made on, so a change between closing Switch model and the open starting is not noticed. That was already so.

**Files.** `UI/Console_Modules/console_spend_projection.py`, `UI/Console_Modules/context_spend.py`, `UI/Screens/chat_screen.py`, `Tests/UI/test_console_settings_context_owner.py`, `Tests/Chat/test_console_context_presentation_reads.py`.
<!-- SECTION:NOTES:END -->
