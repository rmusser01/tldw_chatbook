# ADR-370. Qualify incremental RAG progress by its vector collection

## Context

The same source database can feed several Chroma collections. Their names depend on the index profile, and a native collection can be recreated with the same name. The old item-level timestamp recorded a successful write without identifying the collection that received it. Ordinary Backfill also marked conversation rows after reading at most 500 messages.

## Decision

Retain item-level progress for compatibility and store collection-specific progress separately in the existing indexing-state database. A successful native collection write records its stable collection UUID and its source revision together in the same SQLite transaction as the compatibility summary. Query-only profile changes and a return to an existing collection reuse its progress. An entry made before collection identity was recorded establishes no progress for a native collection. The first Backfill therefore reads the full source again. Deleting one derived collection's document clears its progress independently, while explicit source-wide purge clears the source from every collection.

Ordinary and recovery Backfill use the application's owner-filtered conversation list. Read active messages in stable chronological pages without attachment blobs. Check collection-scoped source revisions before hydrating ordinary transcripts. A failed page or the transcript safety limit leaves the source eligible for retry and is reported. Recovery always observes full authoritative content directly.

## Consequences

A first run on an existing installation may repeat embedding work once. The embedding cache can satisfy matching chunks. Inferring collection readiness from a source-only receipt or startup timestamps could leave an empty or truncated collection permanently skipped. Authoritative readiness still requires the recovery owner's separate observation.
