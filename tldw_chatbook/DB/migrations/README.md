# DB migrations

`.sql` steps for the SQLite schemas, applied by the `_migrate_from_vX_to_vY`
methods in the matching `DB/*.py` module. Filenames are
`<db>_v<from>_to_v<to>_<what>.sql`.

## Which schemas live here (and which do not)

Four of the eight versioned schemas do: `chachanotes` (`ChaChaNotes_DB.py`),
`workspaces` (`Workspace_DB.py`), subscriptions (`Subscriptions_DB.py`,
beginning with its v1-to-v2 briefing-provenance table rebuild), and Library
Collections (`Library_Collections_DB.py`, beginning with its v2-to-v3
extraction-lease columns). The other four — media (`Client_Media_DB_v2.py`),
agent runs, prompts, and library ingest jobs — keep each step as a module-level
SQL constant and run it from their own migration method. No `media_*.sql` has
ever existed here.

Evals (`Evals_DB.py`, versioned by `PRAGMA user_version`) is outside those
eight and follows the second group: its steps run from `_migrate_schema`. Its
v5-to-v6 step drops a column from five tables only where `table_info` still
shows it, which a static script cannot express.

That is a scope statement, not a backlog item, and it is written down because
reviewers keep reading "add `<db>_v<n>_to_v<n+1>.sql`" as repo-wide and filing
the media DB's inline steps as a violation (twice on TASK-21126 and
TASK-21593). What the rules below actually require of *every* schema is the
behaviour: one guarded transaction per step, re-enterable, rewinding the
version stamp on failure. `Client_Media_DB_v2._apply_migration_v8_to_v9` meets
it through `self.transaction()` + `_execute_transactional_script`, and
`Tests/DB/test_media_db_schema_v9.py::test_failed_v8_to_v9_rolls_back_and_
leaves_a_working_v8_db` proves the rollback. Moving one media step into this
directory would leave that module split across two conventions and buy
nothing; moving all of them is a separate change, and would have to carry the
packaging derivation in step 3 with it.

## Adding a migration

1. Bump `_CURRENT_SCHEMA_VERSION` in the owning DB module.
2. Add `<db>_v<n>_to_v<n+1>_<what>.sql` here **and** the
   `_migrate_from_v<n>_to_v<n+1>` step that runs it.
   The step takes the write lock first (`transaction(immediate=True)`) and then
   reads the version again: another copy of the app may be running the same step
   on the same file (TASK-69545). Do not use `executescript` in it, which commits
   and gives the lock away.
3. **Migration log lines name the database by `db_sha256=<fingerprint>`,
   never by its path.** A migration runs on the first boot after an upgrade,
   at the default log level, for every user — and a default-profile database
   path contains the OS username, so an INFO line interpolating
   `self.db_path_str` (the V46→V47 pair's original shape, TASK-21246, fixed
   by PR #2190) publishes the username to every log sink. The treatment:
   interpolate `self._db_diagnostic_ref` (`content_fingerprint` of the path —
   stable per database, no path disclosure) as `db_sha256=...`, and log
   exception payloads as `exception_type={type(exc).__name__}` only. This is
   not just convention: `scripts/check_persistent_diagnostic_inventory.py`
   treats any `*_path_str`/path-shaped value reaching a logger call as a
   path-privacy candidate, and a new one fails preflight and the
   derived-artifacts job — reintroducing a raw path at INFO goes red the
   same commit.
4. Packaging: **nothing to do** (TASK-19860). `pyproject.toml` matches
   `migrations/*.sql` and `MANIFEST.in` does `recursive-include
   tldw_chatbook/DB/migrations *.sql`, so a new script ships the moment it
   lands. Do not re-introduce a per-file list, and do not add a fifth one.

   The four hand-written lists this replaced (`MANIFEST.in`,
   `[tool.setuptools.package-data]`, `Packaging/check_manifest.py`, and
   `Tests/Packaging/test_installed_distribution.py`) agreed with each other
   and with nothing else: of the 32 files present they named 13, 11, 13 and
   13, and two files the schema runner actually reads —
   `chachanotes_v40_to_v41_persona_visual.sql` and
   `chachanotes_v45_to_v46_sync_log_retention.sql` — were in none of them, so
   a `pip install` walled at V40 with a `SchemaError` and the app did not
   start. Both checkers now *derive* the requirement (from the `.sql` files in
   the checkout, and from the `.sql` names the artifact's own
   `ChaChaNotes_DB.py` opens) and assert it against the built wheel and sdist.
5. **If the migration contains `CREATE TABLE`, add every new table name to
   `VALID_TABLES['chachanotes']` in `DB/sql_validation.py`, in the same
   commit.** See below — this is the step that keeps getting missed.
6. **If it contains `CREATE INDEX`, add the index to
   `EXPECTED_CHACHANOTES_INDEXES` in `Tests/ChaChaNotesDB/test_index_census.py`.**
7. **If it creates a table or adds a column (`CREATE TABLE`, `ALTER TABLE ...
   ADD COLUMN`), declare it in `EXPECTED_TABLE_COLUMNS` in
   `Tests/ChaChaNotesDB/expected_table_columns.py`.** Copy the column names
   from the migration's SQL, not from a live database: the literal exists to
   disagree with the chain. `test_historical_bootstrap.py` checks it, and an
   undeclared table fails every one of its cases.
8. **If it creates, drops or rewrites a trigger (including `DROP TRIGGER` +
   `CREATE TRIGGER` of an existing name), update `EXPECTED_CHACHANOTES_TRIGGERS`
   in `Tests/ChaChaNotesDB/test_trigger_census.py`.** A pin's digest is the
   sha256 of the `CREATE TRIGGER ... END` text, without the trailing `;`, with
   every run of whitespace collapsed to one space: `hashlib.sha256(" ".join(
   stmt.split()).encode()).hexdigest()`. The failing census prints
   ready-to-paste pins read from the live schema. Before pasting, recompute
   each digest from the statement in your `.sql` file; the two must match.
   A rewritten body changes its digest even when the name stays.

   Steps 7 and 8 were missing until TASK-41653/41655 (2026-11-18). Four
   migrations (v80->v81, v82->v84, v84->v85, v85->v86) followed steps 5-6 and
   skipped both literals. Every historical-bootstrap case went red, and so did
   the trigger census. Neither file ran on a CI lane, so nobody saw it for
   five weeks.
9. Run `./scripts/preflight.sh`. It checks 5 and reports exactly what to paste.
10. **Requalify the backup/restore policy for the new version.** The recovery
   layer pins each store's current version and an exact copy of its schema, and
   refuses to back up or restore a database that does not match
   (`unsupported_schema_version`). For ChaChaNotes that is three places:
   the version and catalog in `DB/recovery_core_schema.py` (capture the catalog
   from a fresh constructor; do not edit it by hand), the stamp check in
   `DB/recovery_operations.py`, and the one in
   `Backup_Recovery/sqlite_validation.py`. Preflight does not check this:
   run `Tests/Backup_Recovery/test_core_owners.py`, where
   `test_schema_policy_matches_installed_store` fails until they agree. A store
   that declares a restore-time migration (Evals, Prompts, agent runs) also
   needs that step permitted by the restore sandbox's authorizer and a test
   that migrates a real older database; the v76 step shipped without any of
   this and Qodo, not a test run, caught it (PR #3002).

## Editing a migration that has already shipped (TASK-22225)

Editing an applied step is not automatically forbidden, and "leave it alone,
fix it forward" is not automatically the safe choice. The question to answer is
**where do the two populations end up**:

* a database that has NOT yet reached the step sees the edited SQL;
* a database that already ran it never re-enters the step at all.

So an edit alone *guarantees* divergence, permanently — that is the real
hazard, not the edit itself. A forward step that brings the already-migrated
population to the edited step's outcome removes it, because both populations
reach the end of the chain inside the same `_initialize_schema` transaction.

v47→v48 seeded `console_conversation_library_policy` from
`SELECT id FROM conversations` with no `deleted` predicate: one insert per
conversation the profile had ever held, inside the boot version-bump
transaction, and a permanent row for every tombstone. The repair was **both**
halves — `WHERE deleted = 0` in the seed, and a v49→v50 step deleting every
policy row with no live conversation behind it. Fixing it only forward would
have made every not-yet-upgraded user pay the full O(all conversations) insert
and *then* the delete; editing only v48 would have left the already-upgraded
user carrying the rows forever.
`Tests/DB/test_chachanotes_v50_console_policy_tombstone_cleanup.py` asserts
the convergence directly (it replays the shipped seed verbatim under
`patch.object` and compares the two profiles row for row) rather than trusting
that the two paths agree.

Two things to establish before choosing a cleanup, in this order:

1. **What the bad rows actually DO today**, read from the consumers, not from
   the migration. Here they did nothing observable — the repository's read
   joins `conversations` and fail-closes on `deleted`, both writers refuse a
   deleted conversation, and the turn commit raises earlier — so the cleanup
   is a storage/boot-cost repair, not a correctness one, and the task could
   honestly have stopped at "documented as inert". Discovering that also
   supplied the *predicate*: delete exactly the set the read path already
   treats as absent.
2. **Whether the end state you are creating is a supported one.** Removing the
   rows is safe because "conversation with no policy row" is ordinary —
   `add_conversation` has never written one and the coordinator inserts
   revision one on demand — not because the rows looked unused.

A DML-only step needs no `VALID_TABLES` or index-census entry, but it still
belongs in a `.sql` file with a guarded version bump and
`_execute_migration_statements`, so a failure rewinds the deletes with the
stamp.

## A migration step may not require caller-supplied data (TASK-21441)

A step gets one connection and whatever is already in the database. It may
**not** make the upgrade conditional on an argument the constructor was
handed, because that turns "open the database" into "open the database from
inside the one application that knows how to build the argument".

v47→v48 did exactly that: it raised `SchemaError: Console library migration
seed is required for v47 upgrade.` unless the caller passed a
`ConsoleLibraryMigrationSeed`, exempting only a *fresh* database — so the
requirement bit precisely the upgrade case, and `CharactersRAGDB` stopped
being able to migrate itself. All twelve production construction sites thread
the seed, so the TUI never broke and no user saw an outage. Sixteen tests were
red, and the one that named the mechanism was
`Tests/Packaging/test_installed_distribution.py::test_installed_distribution_
migrates_v35_database_to_current`, which installs the wheel into an empty tree
and opens a v35 database the way any non-TUI consumer would. **That test is
the canary for this rule: if it ever goes red on a seed/argument requirement,
fix the step, not the test.**

If a step wants a value the caller can supply:

* give it a **default the step can justify from the schema or the config
  layer's own default**, and apply that default when the argument is absent
  (v47→v48 defaults automatic retrieval to off, which is both
  `config.load_console_library_migration_seed`'s fallback and what the
  fresh-database path has always written);
* prefer defaults that **fail safe** — an absent value must never grant more
  access than it withholds;
* still reject a **wrong-typed** argument. Absent is a legitimate state;
  malformed is a caller defect.

`Tests/DB/test_chachanotes_bare_open_self_migration.py` pins this: it opens a
genuinely historical database with nothing but a client id, and goes red the
moment any step in the chain needs something else.

**The one exception: v52→v53 needs a composed process (TASK-36949.6).** The
step rewrites every stored Safe exchange capture with the Console capture codec
(decode, compact the per-turn history copy, re-encode through the credential
sanitizer). That codec is Chat semantics, about 1.5k lines across three Chat
modules, and the DB layer may not import Chat, so the step reaches it through
the Safe-capture trimming port in `DB/transaction_observer.py`. It needs no
caller *data*, only an installed port, and only for a database that holds a
Safe capture: fresh databases and databases with no Safe captures (the
installed-wheel v35 canary among them) never touch the port.

* **Without the port** the step fails closed: `SchemaError` (from
  `SafeCaptureTrimmingNotInstalledError`), the whole upgrade rolls back, and
  the database stays at v52, unharmed, for a composed process to upgrade.
* **Who installs it:** every composition root (the three `app_entry` entry
  points, `tldw-serve`, the mobile service, the MCP server, the RAG backfill
  CLI). A library consumer composes by importing
  `tldw_chatbook.Chat.console_exchange_capture`, which installs it on import,
  or by calling its `install_safe_capture_trimming()`.
* **Do not "fix" it by skipping the trim** and advancing the version. The step
  runs once, so a skipped trim is never retried.

`test_a_bare_open_of_a_v52_safe_capture_fails_closed_and_stays_v52` in the
same bare-open module pins this outcome in a fresh, uncomposed interpreter.

## The writer writes the schema it is opened against (TASK-21441)

`CharactersRAGDB.add_message` used to name the newest schema's column list
unconditionally, which is an assertion about a schema it never checked. When
v48 added `messages.assistant_generation_state`, the shipped writer could no
longer populate a pre-v48 `messages` table — and that is how the repo builds
migration fixtures: `Tests/ChaChaNotesDB/historical_bootstrap.py` replays the
real migration chain to an older version and then seeds it with production
code, precisely so fixtures cannot drift from the schema (task-16840 retired
the hand-maintained rollback registry that could, and was, silently wrong).

`add_message` now builds its INSERT from `PRAGMA table_info(messages)`, read
once per instance, and drops a column the table lacks **only when its value is
`None`** — the `NULL` it would have received anyway. Anything else raises, so
the adaptive path cannot mask an incompletely migrated database. Adding a
nullable `messages` column therefore needs no fixture work. A writer for a
feature that *requires* the new column (e.g. `create_assistant_continuation`)
keeps its fixed column list and should: that data has nowhere to go in an
older schema.

## The table-allowlist trap (TASK-20971)

`VALID_TABLES` is a hand-maintained allowlist keyed by database. It is not
decoration: `validate_table_name()` rejects any name that is not in it, so
every generic CRUD helper routed through it raises unconditionally for a table
you forgot to list. TASK-864 was filed because `keyword_collections` was one of
38 tables missing from it, which made `update_keyword_collection()` raise for
everyone.

It has now gone stale three times, and the third time is the reason this
section exists:

| When | What |
| --- | --- |
| TASK-864 | 9 of ~47 tables listed. Added `Tests/DB/test_sql_validation.py::TestChachanotesValidTablesMatchesLiveSchema` as a pin. |
| TASK-19568, merged `aaec11812` 2026-08-22 00:16 -0700 | Pin had gone red; entry repaired. |
| TASK-19057, merged `2fe6ca20f` 2026-08-22 14:51 -0700 | v44→v45 added `actor_portable_identities` and `actor_pack_persona_intents`. Pin red again. **Fourteen and a half hours.** |

The instructive part is *why* TASK-19057 updated one hand-maintained literal
and not the other. It correctly added `idx_actor_pack_persona_intents_state` to
the index census, and it correctly bumped three schema-version pins under
`Tests/DB/`. Measured on that branch, those two literals were reachable by the
two things the author actually did:

* the index census lives in `Tests/ChaChaNotesDB/`, beside the migration test
  they wrote — running that directory turned it red; and
* the version pins contain the schema version number, which a grep for it
  finds.

`VALID_TABLES` is reachable by neither. It names no schema version, and
nothing else in `Tests/DB/test_sql_validation.py` mentions the feature. Its
guard survived by geography for years and stopped surviving the moment a
migration landed from a directory that did not happen to sit next to it.

So the pin is not the fix on its own — a guard that only reports to whoever
runs it reports after the merge. The authoring-time guard is:

```
python3 scripts/check_schema_table_allowlist.py     # also in ./scripts/preflight.sh
```

It statically scans the `CREATE TABLE` statements in
`migrations/chachanotes_*.sql` and in the SQL string literals of
`ChaChaNotes_DB.py`, requires each name to be in `VALID_TABLES['chachanotes']`
in both directions, and prints the lines to paste. Stdlib-only, no database
built, ~0.1 s, and it is a step in the required `derived-artifacts` CI job.

Its expectation comes from the migration SQL, never from `VALID_TABLES` — the
rule TASK-19045 established for the index census: a census that re-derives its
expectation from the artifact it checks is the identity function on exactly the
defect class it exists to catch. That is also why neither literal is
auto-generated, and why "just generate it from the schema" is the wrong repair.

`VALID_TABLES['media']` and `VALID_TABLES['prompts']` are drifted in both
directions and are **not** covered by this checker yet; TASK-19867 owns them.
