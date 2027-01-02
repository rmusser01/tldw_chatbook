# ADR-440 Remembered Console file reads

Accepted 2027-01-01 for TASK-45672. Extends ADR-174, ADR-300, ADR-325 and ADR-430.

Console may answer an ordinary Ask for local fs_read with an explicit saved decision.
The unit of consent is a direct file path and inclusive line interval within one
verified workspace binding, tool definition, permission profile and resolved
provider endpoint. Bind to the folder identity, never the file inode or content.
An open end includes future lines. Combine only gapless live coverage, keeping
each decision independently removable. Changing models alone leaves the scope intact.

Store private, expiring grants beside the local permission store, separate from
tool-wide policy and inherited argument rules. A broad session grant would allow
unrelated paths. Exact JSON matching would miss subranges and folder replacement.
Keep the store local and omit file contents, credentials and model identifiers.
The first implementation uses the design's default 30-day lifetime.

Only the individual native card can request persistence. Recheck captured scope,
permission floors, exclusions and the destination at dispatch. Uncertain scope
uses ordinary approval. A saved read also requires the pinned worker to open every
component without following links. Show its provenance separately from model
output. Removing consent affects future reads. No grant authorizes forwarding
history, summaries or files to another destination.

See [the design reference](../docs/task-45672-local-read-approval-decisions.md)
for the broader lifetime, history and transfer decisions.
