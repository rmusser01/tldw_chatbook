---
id: TASK-47887
title: Show what a file write will contain before approving it
status: Done
created_date: 2026-12-19 21:25
labels:
- console
- agents
- ux
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). The Write file approval's Details is a 3-line pager of raw JSON (captured_targets) with no size or content preview.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A write approval shows the target path, size, whether it creates or overwrites, and a scrollable preview of the content
- [x] #2 Raw arguments remain available in details
- [x] #3 Regression tests cover create and overwrite
- [x] #4 The approver can swap a write preview and its Details to the raw content with one key or button, and back; that choice is local to the card, never logged or kept, and resets when the round changes
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace what a Write file approval shows today: the header (action and path), plus Details (paged JSON of the captured arguments).
2. Provider: when the local fs_write gate is built (on the run's worker), record whether the target exists, as "create", "overwrite", or "" when unknown. Carry it on MCPPendingCall and in the card payload. The card does not read the disk.
3. Card: for an fs_write row, add a facts line (create/overwrite, line count, byte count) and a read-only, scrollable TextArea preview of the content, bounded at 64 KB. Details stays unchanged and keeps the raw arguments.
4. Tests: provider create/overwrite, and a painted card for create and overwrite. Raise the local_tool_provider size-ratchet row by the change's own lines, with a dated comment. Update the User Guide.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
What was there: a Write file row printed only "Write file · <path>" and the profile line (Widgets/Chat_Widgets/chat_approval_card.py:226-249 `_captured_row_header`). The ordinary row's args line is hidden for captured rows (chat_approval_card.py ~1546-1552), so the content was reachable only through Details, the paged raw JSON (UI/Console_Modules/approval_details.py `iter_redacted_details`). Nothing said whether the file already existed.

Changes:
- Agents/local_approval_state.py: new `write_disposition(path, root)`. It resolves the path through the existing `resolve_workspace_path` choke point (intent="write") and returns "overwrite" for an existing file, "create" for an absent one, and "" for a remote root, a refused path or a non-file. It is not in Tools/local_tool_impls.py because that module is concatenated into the remote worker bundle: putting it there turned test_remote_worker_bundle's rebuild check red.
- Agents/local_tool_provider.py `pending_gate_for`: stamps `write_disposition` on an fs_write gate, using the admitted root, or the provider root when there is no admission. This runs where the gate is built (the run's worker), so the card never stats. +5 lines. The size-ratchet row was raised 5,673 -> 5,678 with a dated comment (owner rule: raise by the change's own lines).
- Agents/mcp_tool_provider.py: `MCPPendingCall.write_disposition: str = ""`. Chat/approval_presentation.py `_build_approval_payload` adds it to each call entry.
- chat_approval_card.py `_write_preview_children`: for a tool_name == "fs_write" row with string content, it adds a facts line ("Creates a new file" / "Overwrites the existing file" / "Writes the file" · N lines · N bytes, plus a note when the preview is cut at 64 KB) and a read-only TextArea of the content. The preview applies Details' literal treatment, which escapes bidi and line-separator controls. A single fs_write row, or a row that holds a preview, is always rebuilt and never patched in place by `_update_mounted_single_row`, so a preview can never go stale. That guard is two plain checks, not one comma selector. The first draft used `row.query(".approval-row-full-command, .approval-row-write-preview")`, and with it Tests/UI/test_console_approval_compact_layout.py::test_approval_focus_enter_keeps_real_composer_draft failed 3 of 3 runs: eight Tabs no longer reached Allow once / Deny. It passed in each of three runs that lacked the selector: the card at HEAD, this card minus the guard, and the two-check form. The cause inside Textual's selector-list query was not traced.
- css/features/_console_approvals.tcss: `.approval-row-write-facts` (auto height) and `.approval-row-write-preview` (10 rows, min 3). The bundle was regenerated.
- Raw arguments: Details is untouched and still opens from the row.

Tests (red on the base: MCPPendingCall had no write_disposition):
- Tests/Agents/test_local_tool_provider.py::test_fs_write_gate_says_whether_it_creates_or_overwrites[False-create|True-overwrite]: the gate says create/overwrite, the file is untouched, and a read gate carries "".
- Tests/UI/test_approval_interaction.py::test_write_card_shows_size_disposition_and_content[create|overwrite] (in the PR-gate census): painted card with the shipping CSS. Facts line, preview text, read-only, at least 3 rows tall, Details opener present.

- Tests/Tools/test_admitted_root_consumer_census.py: pinned the display-only `.root` reads that TASK-47886 and this task add in local and virtual pending_gate_for (2 and 1). Both handle RemoteRoot. The census test is still red, as it is on the base, because of other stale sites (local_tool_dispatch, ordinary_tree, workflow_task_scope and others) that this task does not touch.

Tools/Agents suites (external_file_scan, remote_executor_loopback, remote_executor_ssh, wrong_file_hazard, workspace_file_roots, admitted_root_consumer_census, remote_worker_bundle, local_tool_provider), -n 3: 18 failed on the branch and 20 on the base sources. The same 18 node ids fail on both; the base's extra two are this task's new tests.

Docs: Docs/User_Guide/console/agent-runs-and-tools.md (approval card section).
Review fixes (2026-12-20, independent review of 833ac8d952..HEAD):
- Major 1, control characters passed through. The preview escaped only Cf/Zl/Zp/Cs, so ESC, CSI, OSC 52, NUL, DEL and C1 reached the terminal. It now escapes every Cc except newline and tab (`display_literal(..., keep="\n\t")`). The comment that claimed "same treatment as Details" is gone.
- Major 2, a lone surrogate wedged the card. `_bounded_text` and the byte count raised `UnicodeEncodeError` inside `set_batch`, after the round id was stored, so every later sync returned early. The facts line and the preview are now built on the run's worker in `approval_presentation._write_preview`, beside the disposition. Counts use `surrogatepass`, the preview escapes before it is cut at 64 KB on a character boundary, and the card only places two ready strings. `_bounded_text` escapes surrogates (the raw-shell command path too). `set_batch` now wraps `_render_batch` and forgets the round id if building fails, so the next sync rebuilds.
- Minor 4, disposition. `write_disposition(args, root)` returns `dry_run` for a dry run and `refused` when `expected_absent` meets an existing file. It runs in `_resolve_pending_gate` via `place_local_gate`, so invoke-time gates no longer say "Writes the file". A later fs_write in the same batch to a path an earlier one writes (same root alias, same path after normpath) says "Creates the file, or overwrites it if an earlier call here writes it first". A `ponytail:` note records that differently spelled paths (absolute against relative) are not matched.
- Minor 5, redaction. The preview is redacted with `redact_mapping`, as Details is.
- Tests (each fails with its fix reverted; the escape and redaction ones were also mutation-checked): `Tests/Chat/test_approval_display_controls.py` (controls, bidi and zero-width escapes; lone surrogate; 64 KB cut on 2- and 4-byte UTF-8; redaction; every disposition including the "Writes the file" fallback; the repeated path); `Tests/Agents/test_local_tool_provider.py` (dry_run and expected_absent dispositions; the invoke-time gate); `Tests/UI/test_approval_interaction.py` (a lone surrogate still offers the decision; a row that fails to build does not wedge the card).
- Size: `local_tool_provider.py` 5,673 -> 5,664 (exact), and the branch's +5 raise is gone. `chat_screen.py` is pinned at its exact 24,669.
Review-fix verification (2026-12-20, fix/console-ux-E-chrome on 3999c0b001 plus these fixes): 80 affected test files at `-n 3` gave 3,567 passed, 31 failed and 1 skipped. Of the 31: 22 are `test_console_parallel_runs` RecoveryRequired (no bootstrap marker, also red on base); 1 is the admitted-root census, whose remaining rows are in files the branch does not touch; 6 also fail on the pre-change sources (wrong_file_hazard x3, workspace_file_roots x2, probe_17500); 2 were load flakes that pass alone (workflow_task_scope, buddy). Size ratchets, serial: only the base rows for llm_screen.py and Model_Artifacts/service.py fail. ruff F, ruff_gate, the markup check and preflight pass.
Second review fixes (2026-12-20, focused review of 918e07299b):
- Major, the preview was redacted as one whole value. A single key-shaped token anywhere (a fake `sk-…` in a comment) turned the whole preview and Details into `***`, with nothing said, so a prompt-injected model could make the approver decide blind on a malicious Makefile or git hook. New `MCP/redaction.redact_text_spans` replaces each credential-shaped span of the full content before the cut. A private-key block is hidden from header to END (or to the end of the text), not just its header. The facts line adds "N secret(s) hidden". Details span-redacts each top-level string value first (`approval_details.iter_redacted_details`), so the two match. `_redact_value` sends a value through `urlsplit` whole only when the entire value is a URL. urlsplit drops tabs and line breaks, so a URL with an injected `\n` still counts; that case is pinned in `test_approval_details_privacy`, which caught a first, too-broad version. Text with other whitespace, such as YAML that starts with `name:`, has each `scheme://` URL inside it redacted on its own (`_redact_url_spans`), so a `?token=` is hidden and the lines are kept. `redact_text_spans` runs the same URL pass, so those URLs count toward "N secrets hidden".
- Minor, `_write_previews` puts a path in `seen` only for create, overwrite or unknown dispositions; dry runs and refused writes no longer count. A repeated `expected_absent` create reads "Creates the file; refused if an earlier call here creates it first".
- Minor, `set_batch` no longer re-raises a row failure. It logs only the error type and keeps the round-id reset, because `sync_task_resume_state` swallows only `QueryError`. A `QueryError` (an unmounted card) still propagates, so that caller reports the sync undone (pinned by `test_set_batch_does_not_half_apply_when_the_body_is_missing`). The new warning row is in `Docs/security/production-diagnostic-inventory.json`. It interpolates only `type(exc).__name__`.
- Minor, the preview folds CRLF to LF (a lone `\r` still shows). The 64 KB cut works per escaped character, so it never splits an escape.
- Tests (`Tests/Chat/test_approval_display_controls.py`): a fake key in a large Makefile leaves the rest readable with "1 secret hidden", in both the preview and Details; YAML keeps its lines with its `?token=` hidden; a secret across the 64 KB cut stays hidden (mutation-checked: redacting after the cut leaks `sk-ant-api`); CRLF folding; the escape-safe cut; dry-run, create and guarded repeats. `Tests/UI/test_approval_interaction.py::test_a_row_that_fails_to_build_does_not_wedge_the_card` now runs through the real caller, `ChatTaskCards.sync_state`: nothing escapes, only `RuntimeError` is logged (never the message), and the next sync rebuilds.
Security review fixes (2026-12-20, review of 328cf0e00d, 1 Critical, 3 Major, 3 Minor):
- Critical, a planted PEM header hid the code after it: the span-mode block pattern ended at `\Z` and accepted any body. In `redact_text_spans` a block is now hidden whole only when every line between BEGIN and END is base64 in whole quads, a PGP checksum, an allowlisted RFC 1421 or armor header with a plain value (no parentheses or quotes, so a Python annotation cannot pass), or blank. It ends at the first other line and never at `\Z`; otherwise only the BEGIN marker is hidden. Lines may be separated by literal `\n` escapes, as in a service-account JSON. The facts line adds "(N lines)".
- Major, spans shorter than their secrets: token matches now run to the end of their token. Userinfo is cut at the last `@` (a new span pattern; the first-`@` credential pattern is detection-only). A free-text assignment pattern (`<secret word>[:=]value`, the `_SECRET_KEY_RE` words plus `access_key`, with `token` excluding `tokens` and `tokenizer`) hides plain quoted, JSON and bare values. Values containing `$`, backticks, parentheses, pipes or brackets, and keys inside a URL authority, are left alone, so `TOKEN="$(curl…)"`, `password = os.environ[...]` and `x-access-token:` userinfo stay readable or are handled by the userinfo span.
- Major, `redact_mapping` regression: a value that starts like a URL but is not entirely one is now `***` when `_redact_url` would change it. That is how mapping and log callers behaved before. Span mode is used only by the write preview and by Details for top-level non-secret-key strings, which Details overrides after `redact_mapping`.
- Major, ReDoS: the token and credential-URI patterns use lookbehinds instead of `\b`, with possessive quantifiers. The URL-span pattern uses `(?<![a-z0-9+.-])`. Token tails are extended right to left, so no stretch of text is scanned twice. The preview redacts at most `WRITE_PREVIEW_REDACT_CHARS` (80 KB), and anything past that is reported as cut. On 64 KB adversarial input under 3-worker load, the old patterns took 45.6 s (credential URI on `a.`), 43.4 s (`sk-`), 19.5 s (`-AKIA`) and 4.8 s (JWT on `-eyJ`). Every free-text pattern now finishes in 0.1 s or less, and `redact_text_spans` and `redact_mapping` in about 0.1 s.
- Minor, a dead card: a row that fails to build now denies the round at once, with the reason "The approval card could not show this request.". The card title says so and its controls are disabled. A `QueryError` still goes to the caller. A finishing round is never denied.
- Minor, the count: it now counts merged spans, so a `ghp_` token inside credential userinfo counts once. A URL rewrite that overlaps a hidden span adds nothing.
- Unparseable URLs (`http://[;curl…`) are no longer hidden in span mode; they stay readable.
- A URL whose query value was already hidden by a span is rebuilt as the URL parser writes it (`%2A%2A%2A`), so Details still matches the captured target line (`test_complete_details_pages_redact_captured_nested_urls_and_preserve_originals` caught the `***` form). The renamed card test is updated in `scripts/ui_pr_gate_census.txt`.
- Tests: the reviewer's repros (`leak1.py`, `cmp_url.py`, `redos*.py`) are now tests in `Tests/Chat/test_approval_display_controls.py` and `Tests/MCP/test_redaction.py`. That covers the timing bound on 13 adversarial 64 KB inputs over every free-text pattern and the end-to-end functions; the regression through `redact_mapping`; PEM unterminated, fake-pair, real-block and escaped-newline cases; and span ends, assignments, code left readable, the merged count and the prefix bound. `test_a_row_that_fails_to_build_denies_the_round_with_a_reason` runs through `ChatTaskCards.sync_state`. Mutation checks: restoring the old PEM block regex, removing the token-tail extension, or removing the mapping fallback each turns its tests red.
Security re-review fixes (2026-12-20, review of 83cb1419de: 1 Critical, 3 Major, 3 Minor). The owner's call: the approver's sight of what a write does outranks hiding a secret.
- Reveal control: **ctrl+r** (`REVEAL_KEY` in `MCP/redaction.py`) or the **Show hidden** button under a preview that hid or cut something swaps every write preview of the round and Details to the raw content; **Hide again** swaps back. `_write_preview` adds `raw` (the same 64 KB prefix, unredacted, escaped the same way) only then. The state is a card attribute, reset when the round id changes, never in the saved presentation state, never logged. The Details controller re-requests the current page with `reveal=True`, which skips redaction and the cap. The facts line ends "N hidden (L lines) · press ctrl+r to show".
- Critical, real OpenSSH keys showed in full (ssh-keygen wraps at 70, not whole quads). The PEM grammar is gone. `_key_block_spans` hides a BEGIN..END block whole only when its body decodes to exactly one key: DER whose SEQUENCE length is the decoded length, `openssh-key-v1` whose fields parse to the end, OpenPGP packets that parse to the end, or whole cipher blocks under strict `Proc-Type`/`DEK-Info` headers. Lines may be any one width (the last may be shorter) and may carry string-literal quotes. Otherwise only the markers and base64 runs of 40 or more are hidden. PGP armor headers stay visible. This also closes Major 3 (the planted bash block now shows its code).
- Major 2, ReDoS: assignment keys and values are bounded to 256 and a bare value holds no `=`. Details redacts only the first 64 K characters of a text value, like the preview, and says how many more the raw view has. At load average ~60, best of three: `"token=" * N + "("` at 64 KB takes 0.016 s (was 4.3 s), the worst 64 KB case 0.05 s, and 1 MB through Details or the preview at most 0.13 s (Details was about 20 minutes).
- Major 4 and Minor 6, the secret-name rule hides only literal values: single-quoted always, double-quoted unless it runs `$(`, `${` or a backtick, and a bare value that is not an identifier, dotted name, hostname, number, URL, call or `$` expansion. A URL query value (`?token=`, `&token=`) is always a literal. The keys `pass`, `pwd`, `db_pass` and `passwd` count. A bare identifier (`pwd=hunter2`) and multi-line YAML/TOML values stay visible; the User Guide says so and the reveal covers them.
- Minor 5: `redact_text_spans(text, limit=)` reads `limit` plus 16 K and returns only output from the first `limit` original characters, so hidden blocks shrinking the text can no longer pull a later secret's head into the preview.
- Minor 7: the title says "so it was denied" only when a deny was posted; otherwise "Couldn't show this request. Deny it or ask again."
- Minor 7 also pins the round id whenever the card cannot show a round, so a re-sync of it keeps the notice instead of rebuilding on every poll. `Tests/Architecture/test_timer_path_static_update_inventory.py` had been red since this stream split `set_batch` into `_render_batch` (it was not in the earlier rounds' runs): its two card entries now name `_render_batch`, and `_deny_unshowable` and `_disable_batch_submit_controls` are classified.
- `Tests/UI/test_approval_details.py::test_paged_arguments_reconstruct_complete_redacted_capture` now expects the capped redacted content and checks that the raw view rebuilds all 1 MB.
- Tests: the reviewer's `r2_*.py` scripts are now tests. Keys are made at test time with `cryptography` (ed25519 and RSA rewrapped to 70, PKCS#8, encrypted EC), so no key material is checked in. Each fix was mutation-checked (14 mutations, each turns its test red).
- Verification (fix/console-ux-E-chrome on 83cb1419de plus these fixes, 2026-12-20): 82 affected files at `-n 3` gave 3,945 passed, 42 failed, 1 skipped. One failure was mine (the Details paging test above, updated). The rest are known base reds (`test_console_parallel_runs`, skill_script_confirm_card, ask_user_typed_answers, wrong_file_hazard, workspace_file_roots, probe_17500, console_task_panel, the admitted-root census, chat_create_confirm_card) or load flakes that pass when run alone (`test_mcp_workbench`, a workspace executor deadline test). The card, Details and redaction suites then gave 448 passed. Both size ratchets pass serially, as do ruff F, ruff_gate, the markup check and preflight.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
