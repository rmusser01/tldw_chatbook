# ADR-373 Agent workers and pooled provider connections

Status: Accepted
Date: 2026-12-02
Related task: TASK-33274

## Context

A normal Console agent send creates a model loop, its driver and an HTTP connection pool for one turn. A tool timeout currently abandons the wait for a daemon worker. Durable traces also run operations on threads whose database handles can be retired between phases. A runtime optimization must retain the ownership, cancellation and shutdown guarantees of ADR-130 and recovery admission.

## Decision

The app-owned Console runtime owns the reusable workers for ordinary agent work. Each turn and tool retains a distinct execution-capacity reservation and fresh caller context. A worker can accept a new caller only after all of the previous caller's physical work has returned. A busy or unresolved worker never becomes an idle worker. A retired model worker closes its HTTP client on the loop that owns it. Native preparation with its own teardown receipts and independent fleet children retain their explicit lifecycle.

Each chat has at most one active user of a model loop. The bridge keeps one idle model driver and one idle tool worker. A loop with an active task, queued callback, external I/O registration, async generator or unfinished executor call takes the existing dedicated shutdown path. On an ordinary Capture On request, the trace reservation and first-response write can borrow the same handle on the model task. Dispatch and settlement that run on other native threads keep their own checked lifetimes.

The owner retains only bounded idle capacity. Teardown rejects new work and retires exact owner-created resources. SQLite leases, protocol decisions and authority remain tied to the original data profile and physical operation. No borrowed handle or operation from another worker may be retired on completion of a call.

## Alternatives

An unbounded executor would keep idle threads for every simultaneous send. Sharing an active model loop without per-request custody would allow a stop or cleanup on one chat to cancel another. Reusing an owned connection across arbitrary worker threads violates SQLite and transport affinity. The existing dedicated lifeline remains the fallback when cleanup cannot prove that a worker is idle.
