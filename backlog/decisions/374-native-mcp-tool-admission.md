# ADR-374. Native MCP admission during Console tool calls

Accepted on 2026-12-02 for TASK-33274, acceptance criterion 4. Extends ADR-126.

## Context

A connected Console tool call crosses the unified service, local service, client and transport. Each boundary reviews the current installed sources. Reading the governance store, acquiring recovery leases and appending the execution log stalled Textual's event loop. The live stdio and HTTP sessions, hook cancellation and dispatch observations belong to that loop.

## Decision

Give each executing tool call a task-owned native worker for its synchronous admission operations. Nested guards still enter their ordinary source review and hold their leases until their effect returns. The issuing task awaits each physical entry, write and exit. The event loop retains up to four idle threads for later calls. Concurrent calls receive independent native contexts and can start a child while the parent holds its lease. All corresponding exits run on the same worker. A new task with an inherited scope cannot reuse it. An explicitly isolated child obtains fresh admission.

Use the same worker for the stock store's governance and audit I/O. Keep session operations, live dispatch checks and injected loop-affine callbacks on their owning loop. A rejected review prevents dispatch. Cancellation drains any submitted admission, governance or audit operation before closing its leases. An already-running native tool body retains its own independent lease and keeps the existing interruptible-waiter contract.

While a hook dispatches, the transport task can compare its original agent storage paths with the paths held by its native worker. The worker retains the leases. A child task or a saved context used after the scope ends must establish its own observation.

## Alternatives

Moving the transport to a second event loop would change the owner of existing sessions and asyncio primitives. Ordinary independent executor submissions for guard entry and exit can run on different threads. Caching a prior allow decision would omit the current-generation review that ADR-126 requires.

## Verification

The MCP tests exercise an actual stdio peer, native source review, governance decisions, durable audit records and cancellation during admission. They distinguish the transport thread from the threads performing persisted reads and writes.
