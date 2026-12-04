---
id: TASK-41767
title: "config.py lazily imports Chat.console_provider_endpoints, and the layer-direction guard is red on dev"
status: Done
assignee:
- '@claude'
created_date: 2026-11-18 16:14
updated_date: '2026-11-28 20:44'
labels:
- follow-up
- architecture-review-2026-10-25
- architecture
- providers
priority: medium
references:
- tldw_chatbook/config.py
- tldw_chatbook/Chat/console_provider_endpoints.py
- Tests/Architecture/test_layer_direction.py
- Docs/Architecture/layer-map.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/Architecture/test_layer_direction.py::test_no_new_upward_import` fails serially at dev 908e9840aa (2026-11-18). It reports one new upward import: `tldw_chatbook/config.py:3803 tldw_chatbook.config -> tldw_chatbook.Chat.console_provider_endpoints (kernel -> domain, lazy)`.

The function-local import of `keep_legacy_custom_2_endpoint` sits where `config.py` merges the user's config over the defaults. It came in ee8e4fa346 (2026-11-16, the TASK-41145 ruling on the legacy Custom OpenAI API 2 endpoint) and reached dev with #3606 on 2026-11-17. `Docs/Architecture/layer-map.md` puts `config.py` in the kernel layer, and the test counts a function-level import too.

It is one of five Tests/Architecture failures on dev's own baseline after the media series merged (47a05413cb, 2026-11-18). So every architecture-review PR subtracts it by hand, and while it is red the guard cannot catch the next upward import.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 No kernel-layer module imports Chat.console_provider_endpoints, and layer_direction_allowlist.tsv gains no row for it
- [x] #2 The legacy Custom OpenAI API 2 endpoint keeps the behaviour the TASK-41145 ruling set, shown by its tests passing
- [x] #3 test_no_new_upward_import passes serially on dev
<!-- AC:END -->

## Implementation Notes

**Already fixed on dev, closed in the architecture-review follow-up burn-down (2026-11-28).** Evidence is from triage `fu-triage-T2.md` (dev 2df861ec7d), re-checked at dev cf788f548e. No code change.

- **Fix.** `def6c7793a` ("fix(config): keep the legacy Custom 2 endpoint bridge below Chat", merged with #3627 / TASK-41800 on 2026-11-18) moved `keep_legacy_custom_2_endpoint` into the kernel module `Utils/legacy_custom_2_endpoint.py`. `config.py:3999` imports it from there.
- **AC#1.** A grep of `console_provider_endpoints` over every kernel path in `layer-map.md` (`Utils Third_Party Metrics state runtime_policy __init__.py config.py Constants.py Logging_Config.py`) finds only two comments: `Utils/legacy_custom_2_endpoint.py:5` and `config.py:779`. No kernel module imports it. `layer_direction_allowlist.tsv` has no row for `console_provider_endpoints` or `legacy_custom_2`.
- **AC#2.** 11 of 11 passed (run.sh, `-n 4`):
  - three legacy Custom 2 tests in `Tests/Chat/test_local_server_discovery.py`;
  - `test_a_bridged_legacy_custom_2_endpoint_is_the_users_despite_the_marker` (`Tests/Chat/test_template_sample_upgrade.py`);
  - the custom_2 and legacy cases of `Tests/UI/test_settings_provider_save_scope.py`.
- **AC#3.** The coordinator's serial `Tests/Architecture` run at cf788f548e (`arch-base-p4.txt`) had no failures: 1509 passed, 5 skipped. `test_layer_direction.py` is among the passes.
