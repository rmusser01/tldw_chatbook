---
id: TASK-47813
title: Fix the two Architecture reds PR 4198 left on dev
status: Done
assignee:
  - '@claude'
created_date: '2026-12-19 07:53'
updated_date: '2026-12-19 08:08'
labels:
  - architecture
  - dev-red
  - security
  - config
dependencies: []
references:
  - Tests/Architecture/test_backup_owner_inventory.py
  - Tests/Architecture/test_outbound_credential_ciphertext_screen.py
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PR #4198 (TASK-34100.43, config-read correctness) merged into dev at `26f040b520`. Two architecture guards are now red
on dev, and they fail the Architecture lane of every queued PR:

1. The persistence producer census (`test_every_persistence_source_symbol_has_reviewed_owner_row`) counts one
   `create_private_text` call in `config._load_cli_config_bootstrap_unlocked` against a reviewed row of two.
2. The outbound-credential census (`test_every_unscreened_secret_read_in_a_sending_module_is_reviewed`) flags a new
   module-level read of `OPENAI_API_KEY_fallback` in `TTS/backends/openai.py`, a module that sends requests, with no
   `enc:` ciphertext screen.

The first is an ownership question: did the bootstrap writer lose a private-file guarantee. The second is a security
question: can an encrypted config value now reach the wire as the OpenAI TTS key. Each needs an answer before its
census moves.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both census tests pass on this branch, and each was shown red at `036c80fd0b` (dev `26f040b520` plus TASK-47810)
- [x] #2 The bootstrap writer's remaining `create_private_text` call is shown to write the same file, with the same owner, cohort and private posture, in every case the removed call covered
- [x] #3 An `enc:` value in `[app_tts] OPENAI_API_KEY_fallback` is shown never to become the OpenAI TTS key, with a test that fails when the screen is removed
- [x] #4 No other read PR #4198 added sends a config secret without a screen
- [x] #5 `Tests/Architecture` and `Tests/Performance/test_screen_preimport_payload_budget.py` pass whole on this branch
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Show both reds at `036c80fd0b`.
2. Red 1: diff `_load_cli_config_bootstrap_unlocked` across #4198; compare the removed and the remaining call and the
   predicates around them; run the bootstrap creation tests. Move the census count only if nothing was lost.
3. Red 2: find what #4198 changed in `TTS/backends/openai.py`; trace the live fallback read to the request header;
   check `resolve_provider_api_key` refuses `enc:`; mutate the screen away and run the fallback tests. Fix the product
   if ciphertext can reach the wire, else add a reviewed census row.
4. Grep #4198's added product lines for other secret reads.
5. Whole `Tests/Architecture`, the light tier of the PR diff, and the gates.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Both reds are census rows that #4198's code changes left stale. Neither change lost a guarantee, so no product code
changed.

**Red 1, persistence census (`create_private_text` 2 -> 1).** #4198 merged the `except FileNotFoundError` and the
`except PrivatePathError` (`missing_parent`) branches of `_load_cli_config_bootstrap_unlocked` into one
`except (FileNotFoundError, PrivatePathError)`. The two calls it replaced were identical: `create_private_text(
config_path, CONFIG_TOML_CONTENT, application_owned_directory=application_directory)` followed by
`_report_config_path_posture`. The merged predicate re-raises exactly what the old `else: raise` did (a
`PrivatePathError` with no application directory or another reason), so the file is created in the same cases, by the
same call, for the same owner (the `config` participant, `Backup_Recovery.config_participants`), cohort `config` and
classification `unsupported`. The one new path is `keep_running` (a mid-run external-edit read), which returns the
running config and never creates the file; that is #4198's reviewed behaviour, pinned in
`Tests/test_config_external_edit_in_place.py`, and the next launch creates it as before. Creation stays 0600 in a 0700
directory: `Tests/test_config_private_bootstrap.py` (both creation branches and both refusal branches) passes.

**Red 2, outbound-credential census.** #4198 revived `[app_tts] OPENAI_API_KEY_fallback`: the old
`get_cli_setting("app_tts")` had no key and returned None, so the fallback had been dead since 2025-07. The flagged
read is not that one. It is `DEFAULT_APP_TTS_CONFIG["OPENAI_API_KEY_fallback"]` at module level, which reads the
shipped `"sk-..."` literal into `APP_TTS_FALLBACK_PLACEHOLDERS` so the backend can refuse it. It is compared, never
sent. The live read, in `OpenAITTSBackend.__init__`, passes `resolve_provider_api_key`, which returns None for `enc:`
ciphertext, and `Authorization` is only built from a non-empty key. So no `enc:` value reaches the wire, and the row is
classified `not-sent`. `Tests/TTS/test_openai_tts_app_tts_fallback.py::test_no_placeholder_becomes_the_api_key
[enc:still-encrypted]` already pins it: replacing the screen with a plain strip turns that case (and `<API_KEY_HERE>`)
red, 2 failed / 9 passed; restored, 11 passed. No new test was needed.

**Other #4198 reads.** Its added product lines read `[web_server]` host/port/title/debug and the `[splash_screen]`
keys, none sensitive; the only secret it touches is this TTS fallback. `test_get_cli_setting_call_shape.py` bans the
no-key section form, so no other dead section read is waiting to come alive.

**Evidence.** Red at `036c80fd0b`: 2 failed, the exact messages in the dispatch. Green: both census files 92 passed.
`RUN_NO_CONFIG_PATH=1 pytest -p no:xdist Tests/Architecture Tests/Performance/test_screen_preimport_payload_budget.py`:
1642 passed, 5 skipped, 0 failed. The TTS backend files, `test_ciphertext_never_sent_outside_chat.py`,
`test_config_private_bootstrap.py` and `test_config_external_edit_in_place.py` (`-n 4`): 393 passed, 1 skipped (no
`pydub`). The light tier of the PR diff from `26f040b520` (39 targets in 19 files, one process per file,
`--timeout=180`) passed: 587 passed, plus 2496 in the CI-contract run. Preflight (python3.12), `ruff --select F`,
`ruff_gate.py`, the markup census and the UI gate census all pass.

**Files:** `backlog/docs/backup-recovery-owner-inventory.md`, `Tests/Architecture/outbound_credential_reads.tsv`.
<!-- SECTION:NOTES:END -->
