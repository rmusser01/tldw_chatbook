---
id: task-32927
title: Shell metacharacter blacklist rejects legitimate user filenames
status: Done
assignee: []
labels:
  - bug
  - usability
created_date: '2026-09-23'
---

## Description

`Utils/path_validation.validate_path_simple` refuses any path containing
`|`, `;`, `&&`, `||`, `` ` ``, `$(` or `${`. Those are **command-injection**
guards, and they are all legal characters in a POSIX filename. A user who
selects a file called `Q3 P&L; final.txt` — which the OS creates happily — is
told the path "contains a dangerous pattern" and the operation fails before
the file is opened.

**They protect nothing here.** The repo contains **zero** `shell=True` and no
`os.system`; every validated path goes to `open()`/`stat()`, never to a shell.

PR #2823 fixed this for the two ingest boundaries by adding
`reject_shell_metacharacters=False` (default unchanged, so no other caller's
behaviour moved). The remaining callers still carry the defect:

- `UI/Evals/snippet_editor.py:629` — importing a user-chosen snippet file
- `UI/Evals/results_grid.py:889` — choosing an export destination

`config.py` and `app.py` also call it, but on app-owned paths rather than
user-selected ones, so they are lower priority.

## Acceptance Criteria

- [x] A file whose name contains `;`, `|`, `` ` ``, `&`, or `${` can be
      selected for snippet import and for results export
- [x] Traversal (`../..`), NUL bytes and `~` expansion are still refused on
      every one of those paths — verified by a test that is **seen red** with
      the guard removed
- [x] A decision is recorded on whether the shell patterns should remain in
      `validate_path_simple` at all, given there is no shell call site in the
      repo; if they stay, the reason is written down next to the list
- [x] The default value of `reject_shell_metacharacters` is not changed
      without auditing all five current call sites

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Closed 2026-12-11: already fixed on dev; no code change.** Duplicate of TASK-38227 (Done), fixed by `94b6cf0713` "fix(security): validate_path_simple admits legal file names with shell metacharacters". Owner ruling 2026-11-05 ("Allow by default", after the one shell sink was fixed by TASK-39040 / PR #3426): `reject_shell_metacharacters` defaults to False and stays an explicit opt-in; NUL, `../..`, `..\..`, `~/`, `~\` are still refused, each pinned in `Tests/Utils/test_security_enhancements.py` (`test_legal_names_with_shell_metacharacters_pass`, `test_shell_metacharacter_opt_in_still_refuses`, the kept-refusal tests; TASK-38227 mutated every new assertion). The default changed only after TASK-38227's sink audit of every caller (no validated path reaches a shell; no caller keeps the strict list), which is what AC#4 asked for. The snippet import and results export callers pass no opt-in.

Re-checked: private-profile runner on Windows, dev `82280a724f`, 2026-12-11: `Tests/Utils/test_security_enhancements.py` passed except `TestValidatePathSimple::test_valid_paths`, which compares `/tmp/test.txt` with Windows' `\tmp\test.txt` (a separator assertion unrelated to these criteria). All 4 open acceptance criteria are met by the change and tests named above.
<!-- SECTION:NOTES:END -->
