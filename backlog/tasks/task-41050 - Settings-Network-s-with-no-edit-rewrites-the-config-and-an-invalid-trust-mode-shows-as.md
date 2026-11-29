---
id: TASK-41050
title: "Settings Network: s with no edit rewrites the config, and an invalid trust mode shows as Verify"
status: Done
assignee:
- '@claude'
created_date: 2026-11-15 02:03
updated_date: '2026-11-29 06:18'
labels:
- follow-up
- architecture-review-2026-10-25
- settings
- ux
priority: low
references:
- tldw_chatbook/UI/Settings_Modules/category_panels.py
- Docs/User_Guide/settings.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Three Network problems, re-read on dev ecad404bd4 (2026-11-15):
1. **`s` with no edit still writes the config.** `NetworkPanel.request_save` (`UI/Settings_Modules/category_panels.py`) writes `[network] ssl_verify` on every **s**, even with no staged edit. The other draft categories answer "No Settings changes to save." instead. Found by TASK-1378.1, where it predates the task.
2. **An invalid trust mode shows as Verify.** When `ssl_verify` in config is invalid, the trust-mode Select is seeded with "Verify". Choosing Verify then stages nothing, and **s** refuses, so the user must pick another mode and then Verify. TASK-1378.1's reviewers ruled to keep the refusal and left this behaviour as a follow-up.
3. **The guide's troubleshooting bullet is stale.** The bullet "s did nothing at all. That category is not one of the seven draft categories" (`Docs/User_Guide/settings.md:2028`) predates Network saving with **s**.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Pressing s on an unedited Network category writes nothing and says there is nothing to save
- [x] #2 With an invalid ssl_verify, the Select shows no valid mode as chosen, and choosing any mode once stages it
- [x] #3 The guide's troubleshooting bullet matches which categories s saves
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Tests first, in `Tests/UI/test_settings_state_line_unsaved_count.py` (a whole-file census entry): **s** on an unedited Network writes nothing and says so (valid and invalid config), and with an invalid `ssl_verify` the Select shows no mode and one keyboard pick of any mode is staged. Show them red.
2. `NetworkPanel.request_save`: return "No Settings changes to save." when `has_unsaved_changes` is False, as the other draft categories do.
3. `NetworkPanel.render`: an invalid mode gets a blank Select with a prompt instead of the "verify" seed. The card treats the prompt row as no mode: picking it puts the current mode back.
4. Rewrite the guide's troubleshooting bullet from `_category_action_supported(category, "save")`, and add the invalid-mode behaviour to Network's badge row.
5. Live check through vfa.sh before the commit.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**What changed**
- **s with no edit (AC 1):** `NetworkPanel.request_save` answers "No Settings changes to save." and returns when `has_unsaved_changes` is False, with a valid or an invalid saved value.
- **Invalid value (AC 2):** the Select shows its prompt, "Choose a mode", and no mode. The first pick of any mode, Verify included, is staged. While it is mounted the dropdown keeps the prompt row; choosing it puts the current mode back, because it is no mode.
- **Guide (AC 3):** the bullet is at `Docs/User_Guide/settings.md:2278` (the task said :2028). It now lists the categories `_category_action_supported(category, "save")` accepts: the nine in `GUIDED_SETTINGS_MUTATION_CATEGORIES` and Network. Network's badge row says what an unusable saved value looks like.

**A third change the criteria needed: `load_settings()` dropped `[network]`.** The live check found it: with `ssl_verify = "/nope/corp-ca.pem"` in the scratch config, Network still showed "Verify certificates". The panel reads `app_config`, which is `load_settings()`, and that dict never carried `[network]`. The tests hid it by writing the table into `app_config` directly. Two consequences:
- AC 2 could not be met in the app.
- AC 1 alone would have been a security regression: after a restart with verification saved off, Network showed Verify, and the only one-step way back was the **s** that AC 1 turns into a no-op.

`config.py` now carries the table. Only Settings reads `app_config["network"]`; every outbound client reads `[network] ssl_verify` through `get_cli_setting`, so no TLS behaviour changes. The four plain table copies share one comprehension because config.py is at its size ceiling (9263, unchanged). The `network` row left `PRE_EXISTING_DROPS` in `Tests/test_config_load_settings_table_guard.py`. **TASK-34000.53 owns that register and lists `network`; it was not edited.** Its owner should know the row is gone and that a test now covers a non-default `ssl_verify` read from disk.

**`markup=False` on the invalid-value row.** Carrying the table made that row reachable from a hand-edited config. It interpolates the raw value into a markup Static: "[network]" was not shown, and `ssl_verify = "[/x]"` raised `MarkupError` while opening Network.

**Red, then green** (`Tests/UI/test_settings_state_line_unsaved_count.py`, a whole-file census entry; `-n 4`, base c1eb4691ab)
- `test_network_s_with_no_edit_writes_nothing_and_says_so[valid|invalid]`: red `[{'network': {'ssl_verify': True}}] == []` and `[('ssl_verify value is invalid…', 'error')] == [('No Settings changes to save.', 'information')]`.
- `test_network_with_an_invalid_ssl_verify_shows_no_mode_and_one_pick_stages[verify|off|custom-ca]` (real keyboard picks, value read from disk): red `'verify' is None`, three times; red again with the panel fixed and `[network]` still dropped; red with `MarkupError` before `markup=False`.
- `test_network_opens_with_the_ssl_verify_saved_on_disk`: red `'verify' == 'off'`.
- `Tests/test_config_load_settings_table_guard.py`: 2 red with the register row removed and `[network]` still dropped.
- After: 33 passed and 12 passed.

**Covering runs** (`-n 4`): network defaults, unsaved-editors probe, action availability, footer hints, table guard and the state-line file: all passed. `Tests/test_config*.py` and `Tests/Config`: all passed. Red here and at base alike: 11 nodes in `Persona_Buddy/test_persona_buddy_config_projection.py`, `Video_Generation/test_config_projection.py` and `Chat/test_console_configuration_capture.py`; 2 in `Utils/test_tls_trust.py`; and `UI/test_settings_compact_fields.py`, whose two Network "paints every full policy" nodes pass under the bootstrap profile while its 4 resize nodes fail there at base too.

**Live check** (vfa.sh, scratch HOME, 235x52): **s** on an unedited Network left the config file's hash unchanged and showed the toast. With `ssl_verify = "/nope/corp-ca.pem"`, then `"/certs[/x]"`, the row named the value and the Select read "Choose a mode"; one pick of Verify marked the rail and **s** wrote `true`; the prompt row put the pick back. Saving "Disable verification" and restarting showed it selected with its warning, and one pick of Verify plus **s** wrote `true`.

**Left as it was:** after a good mode is saved, the "Config has an invalid…" row stays until the category is reopened, because a save does not rebuild the pane.

Files: `tldw_chatbook/UI/Settings_Modules/category_panels.py`, `tldw_chatbook/config.py`, `Tests/UI/test_settings_state_line_unsaved_count.py`, `Tests/test_config_load_settings_table_guard.py`, `Docs/User_Guide/settings.md`.
<!-- SECTION:NOTES:END -->
