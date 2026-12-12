# ADR-387 — Background exchange for enrolled Database Notes

Accepted December 11, 2026 for TASK-1602.17. Extends the manual-run approval in [ADR-377](377-production-sync-owner-transactions.md) for Database Notes only.

## Decision

After enabling Database Notes, a user can explicitly authorize recurring two-way transfers from Settings on that device. Existing enrollments stay manual. Save a separate local grant beside the native selection in sync profile metadata, bound to its opaque target digest. Do not change the enrollment revision, publication identity, cursor or domain set. A different owner, credential binding, device, enrollment, workspace, physical store or restore generation cannot inherit approval.

Use the deferred application worker that checks permanent deletions after launch and once a minute. Preserve independent deletion handling. With Chatbook open on the selected Server account and Default workspace, run a bounded native Database Notes pass even with an empty local queue. Check approval and target at dispatch. Share admission with manual runs. Skip busy ticks and retry interrupted work at the next tick using durable checkpoints. Leave collisions for review. Surface only safe outcomes to Settings. Stopping prevents new automatic runs. An admitted pass may finish. Manual sync remains available.

## Alternatives

A local edit trigger alone misses server-only changes. A daemon would outlive the application, its account and maintenance fences. Reusing enrollment as consent would silently change the behavior of existing installations. A second transfer engine would duplicate first link, purge handling and conflict rules.
