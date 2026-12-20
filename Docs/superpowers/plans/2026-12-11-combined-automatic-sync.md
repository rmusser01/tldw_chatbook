# TASK-1602.23 — Combined automatic library sync

ADR required: no
ADR path: N/A
Reason: Test the existing timer, device approvals and native owner contracts in ADRs 387, 388 and 392 through 396 together. No new storage, consent or sync policy.

1. Add an authenticated companion profile with all seven route families and one file-backed Chatbook installation. Enroll each family without manually exchanging data.
2. Exercise the production timer and read both products to verify IDs, links, definitions and bytes. Disconnect the client, change both libraries, restart, then check recovery, review isolation and a replay.
3. Run the paired test and focused regression and static checks. Document the scenario, verified results and limitations in the portable-content guide.
