# ADR-371. Persist skipped Library imports

## Context

The app-owned import queue in ADR-014 records an unsupported local file as skipped. The version-seven SQLite constraint refused that terminal state, leaving the previous parsing row to become an interrupted failure on restart.

## Decision

Represent skipped as a terminal value of the existing ingest-job state column. Migrate version-seven stores in one SQLite transaction, preserving sequence, identities, local and server metadata, and retry and provenance fields. Apply the same exact migration to admitted restore candidates. Existing unfinished rows retain the established interruption behavior.

## Consequences

A skipped import keeps its reason and completion time across restart and remains ineligible for retry. Earlier versions did not retain enough information to identify unsupported files retrospectively. Inferring skips from a filename or treating them as completed imports would misrepresent genuine interrupted work.
