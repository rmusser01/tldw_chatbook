# ADR-379 — Sync the contents of an enrolled Reading List

Accepted December 10, 2026 for TASK-45613 and companion TASK-16166.

Bookmarks already have portable identities, conditional heads and an explicit device selection. Add a separately confirmed content selection on the same bookmark owner, account, dataset, device and epoch. An existing bookmark selection keeps its original scope. Each highlight, saved search, Note link, Media reference or explicitly kept copy has its own portable identity, conditional head and durable retry receipt. Parent references use the existing bookmark mapping. The normal Collections readers and writers own applied data on both products.

Hold unsupported definitions and unresolved dependencies intact. A missing target never causes a Note or Media item to be invented. Present independent edits for a user decision tied to the exact local and remote versions. Transfer kept copies only from the native owner's explicit retention decision. Verify length and SHA-256 and respect the destination's quota before publishing bytes. Replaying a change must keep any newer native edit. Retiring a source record preserves the other library's copy. A cross-device permanent deletion needs its own confirmation and recoverable decision.

Embedding children in the bookmark would let an unrelated edit overwrite annotations, would publish bytes under older consent and would make a missing Note block an entire bookmark. Separate children use the established personal-home selection and preserve independent revisions. [Collections ownership](113-collections-capture-authority-and-legacy-boundary.md) · [Product contract](../../Docs/Development/Reading-List-sync.md)
