# ADR-397 — Scoped reads of the sync enrollment

Accepted December 11, 2026 for TASK-1602.24. Extends [the timer](387-background-database-notes.md) and the private SQLite and recovery rules in ADRs 125, 126 and 353.

## Context

The combined first pass with the POSIX app helper prepared 1,014 SQLite connections just to read the current profile, including the deletion poll. The same profile must be checked repeatedly because the user can stop sync, switch accounts or replace an enrollment while the worker runs.

## Decision

Within one automatic callback, allow the file-backed SyncStateRepository to open one query-only connection lazily for profile lookups. A worker thread has its own bounded scope. Keep the handle private to the repository and owning execution context. Close it on return, error or cancellation. Keep each read under a fresh repository operation. Execute the original SELECT each time, finish the statement before yielding control, and fail closed on a change to the file identity. No transaction or admission context spans a network await. The registered handle remains visible to recovery until closed.

Other readers and all writes retain their existing transaction ownership. Keep the ordinary private connection setup and checks, including when validation needs a one-shot helper. Preserve product locks, approval checks, deletion processing and timer order.

## Alternatives

A cached profile or long read transaction could hide a revocation. A process-wide connection pool would outlive the owning callback and complicate restore and thread retirement. Concurrent library dispatch could publish references before their dependencies. Changing the test helper mode alone would only change the benchmark.
