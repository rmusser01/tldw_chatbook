---
id: TASK-38725
title: "Settings image and video generation panels import nothing from UI/Screens"
status: Done
assignee:
- '@claude'
created_date: 2026-11-04 02:52
updated_date: '2026-11-28 20:34'
labels:
- follow-up
- architecture-review-2026-10-25
- settings
priority: low
references:
- tldw_chatbook/Widgets/settings_image_gen_panel.py
- tldw_chatbook/Widgets/settings_video_gen_panel.py
dependencies:
- TASK-36944.8
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-36944.8 removed every module-level import of UI/Screens from Widgets. `settings_image_gen_panel.py` and `settings_video_gen_panel.py` still do `from tldw_chatbook.UI.Screens import settings_screen as _owner` inside a function, which is the same upward coupling at call time. AC#1 of 36944.8 covered only module-level imports, so these two stayed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Neither panel imports tldw_chatbook.UI.Screens at any level; what it needs from the screen is passed in or moved to a non-Screens module
- [x] #2 The Widgets/UI.Screens guard in Tests/Architecture/test_layer_direction.py covers function-level imports, or the task notes say why it does not
- [x] #3 The image and video generation settings tests show no new failures against dev
<!-- AC:END -->

## Implementation Plan

1. Widen `test_layer_direction.py`'s Widgets -> UI.Screens guard to function-level imports (still skipping `if TYPE_CHECKING:`), and show it red at base on the three sites the triage found: both panels' `_draft_values_for_save` and `Widgets/Console/console_background_effect.py`'s `sync_console_transcript`.
2. Panels: read `BACKEND_IDS`/`*DraftValues` from their `UI/Settings_Modules` defaults modules (already imported at module level) and `Checkbox`/`Select`/`QueryError` from Textual, instead of through `settings_screen`.
3. `sync_console_transcript` is a ChatScreen method body (bound as `ChatScreen._sync_native_console_transcript`), not widget code: move it unchanged into `UI/Console_Modules/transcript.py`, which already owns `prepare_change_review_projection` and already lazily imports `chat_screen`; `chat_screen` imports it from there.
4. Run the image/video settings tests and the Console transcript-sync tests that touch the moved function, against dev.

## Implementation Notes

The panels and one more Widgets module no longer import `UI.Screens`, and the guard now covers function-level imports too.

- **Panels (AC#1).** `_draft_values_for_save` in `settings_image_gen_panel.py` and `settings_video_gen_panel.py` read `BACKEND_IDS`, `FIELD_SCHEMA` and `*DraftValues` from their `UI/Settings_Modules/settings_*_gen_defaults.py` modules, which both panels already imported at module level and which `settings_screen` re-imports the same objects from. `Checkbox`, `Select` and `QueryError` come from Textual, as they did through `settings_screen`. No test patched those names through `settings_screen`.
- **Guard (AC#2).** `test_widgets_import_nothing_from_ui_screens_at_module_level` is now `test_widgets_import_nothing_from_ui_screens`: it counts module-level and function-level imports and still skips `if TYPE_CHECKING:` imports and `import_module` calls. No lane, census or workflow names the old node id.
- **The third site.** The widened guard also flagged `Widgets/Console/console_background_effect.py:670`, `sync_console_transcript`'s function-level import of `chat_screen`. That function is a ChatScreen method body (`ChatScreen._sync_native_console_transcript = sync_console_transcript`), so it moved into `UI/Console_Modules/transcript.py` (its body is unchanged; its `screen` parameter is now annotated `Any`, and its function-level import of `prepare_change_review_projection` is gone because that function lives there). That module already owns `prepare_change_review_projection`, which the function calls, and already imports `chat_screen` lazily. `chat_screen` now imports it from there. The `__code__` pins in `test_console_poll_reconciliation.py` still hold, because they read the code object off `ChatScreen`, where the name is still bound. The function's lazy import of `chat_screen` is relocated, not removed: it is now `transcript.py`'s own, one of 39 lazy or typing imports of `chat_screen` in `UI/Console_Modules`. No new module; chat_screen.py's line count is unchanged.
- **Red/green.** At base the widened guard failed on three sites: `console_background_effect.py:670`, `settings_image_gen_panel.py:397`, `settings_video_gen_panel.py:383`. After the change, `Tests/Architecture/test_layer_direction.py` passes 5 of 5.
- **AC#3, against dev cf788f548e (macOS, run.sh, `-n 4`).**
  - Settings: `test_settings_image_gen_panel.py`, `test_settings_image_gen_defaults.py`, `test_settings_video_gen_defaults.py`, `test_settings_keyring_off_ui_thread.py`, `Tests/Packaging/test_settings_preimport_import_closure.py`, `Tests/Architecture/test_gen_defaults_coercion_coverage.py` and `Tests/Chat/test_console_generate_video.py` gave 199 passed and 20 failed. All 20 are in `test_console_generate_video.py`, 18 of them on `RecoveryRequired: raw_source_selection_changed`, and the same 20 fail at base.
  - Console transcript sync: 12 files around the moved function (poll reconciliation, projection off-loop, transcript region, native transcript, sync gate and others) gave 333 passed and 26 failed. The same 26 fail at base; 12 of them stop on `RecoveryRequired`.
  - Unmasked A/B: I put `@private_profile_test` on the failing tests in both worktrees, ran head then base, and reverted. Those 46 tests then gave 30 passed and 16 failed (2 generate-video, 12 native-transcript, 2 sync-gate) on each side, with the same ids and the same assertion lines.
- **Files:** `tldw_chatbook/Widgets/settings_image_gen_panel.py`, `tldw_chatbook/Widgets/settings_video_gen_panel.py`, `tldw_chatbook/Widgets/Console/console_background_effect.py`, `tldw_chatbook/UI/Console_Modules/transcript.py`, `tldw_chatbook/UI/Screens/chat_screen.py`, `Tests/Architecture/test_layer_direction.py`.
