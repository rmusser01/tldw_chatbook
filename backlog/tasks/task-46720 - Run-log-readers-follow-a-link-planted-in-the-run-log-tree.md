---
id: TASK-46720
title: Run-log readers follow a link planted in the run-log tree
status: To Do
assignee: []
created_date: '2026-12-13 13:31'
labels:
  - agents
  - run-log
  - security
priority: low
dependencies:
  - TASK-44941
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-44941 stopped the run-log writer from creating or writing through a link: it now creates and opens its directories and files relative to directories it holds open, and a link swapped in leaves it inactive. The readers of the same tree still open it by path. `run_log_search.load_records` (behind the `search_run_log`, `run_log_stats` and `run_log_slice` tools, cross-run search and the Console's full-result viewer, `ConsoleAgentBridge.load_run_log_text`) globs `log_dir` and reads every `logs.*.txt` with `read_bytes()`, so it follows a linked run directory, log directory or segment. `run_log_paging` skips a linked segment (`is_file(follow_symlinks=False)`) but lists and opens it under a `log_dir` that may itself be a link, and `resolve_existing_log_dir` checks the run directory with `is_dir()`, which follows one.

Checked on TASK-44941's branch: a `logs.0001.txt` link in a run directory pointing at a file outside the root that holds one framed record makes `load_records` return that record. Anything that can write in the root can therefore put records from elsewhere in front of the model. A file without record framing yields no records, which keeps arbitrary file contents out.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Run-log readers open the log directory, the run directory and its segments without following a link, relative to a held directory where the platform allows
- [ ] #2 A linked log directory, run directory or segment yields no records from outside the root
- [ ] #3 Tests plant each link and show every reader returns nothing from outside the root
<!-- AC:END -->
