# Manual workflow definition exchange

The approved slice lets Workflows users bring private server definitions into
Chatbook and create private server definitions from saved Chatbook revisions.
[ADR-138](../../../backlog/decisions/138-portable-workflow-definitions-and-local-execution.md)
governs identity, conflicts and scope.

Server contract checked at `eac863246851aaa7b1a4ad7dde537e87d2a62016`.
The authenticated Workflows API lists summaries and returns the stored definition
under `definition` on the detail route. Create validates the definition and
stores the schema model's dump. The tenant's name/version pair is unique.
The create response identifies the row. Readback is a separate operation.
The definitions route accepts private visibility and preserves the open config,
inputs and metadata dictionaries.

- **Fetch from server** opens a picker scoped to the active connection, then
  shows the stored JSON for confirmation. Import uses the local authoring
  owner and reports identity conflicts. The local owner initializes portable
  identity for definitions that arrive without one.
- **Publish to server** reviews the immutable saved revision, server address
  and exact outgoing JSON. Validate the envelope using the checked server
  schema and refuse lossy conversion. Display defaults before confirming.
  Create once, then compare the stored definition to the reviewed payload.
- Use the runtime policy enforcer, configured server context and API client.
  Recheck the context at each network action. Network and response size
  bounds apply. Keep server error payloads out of status text.
- Verify using a source-pinned server contract, focused transport tests and
  mounted keyboard journeys at compact and wide sizes. Exercise collisions,
  stale authority, data preservation and readback failure.
