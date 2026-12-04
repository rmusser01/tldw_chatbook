# ADR-372 Protect site credentials with the unlocked configuration session

Date 2026-12-02 · Task [TASK-44324](../tasks/task-44324%20-%20Give-credential-bearing-legacy-site-configurations-a-working-save-and-reopen-contract.md)

## Context

The shipped subscriptions scraper reads site-specific authentication, cookies and custom headers through SiteConfigManager. The service called the shared encryption primitive without the session password. Reloading a protected row could then look like an absent site.

## Decision

Use the current configuration session's password for the existing authenticated `enc:` format. Store individual string values in their existing JSON maps so backup and recovery can recognize protected fields. The established public HTTP header allowlist and the site's verbatim built-in preset headers remain available to an ordinary profile. Other custom header values require an unlocked session because they can carry credentials under service-specific names.

A failed unlock leaves the persisted row intact. Reading a protected row while locked raises an actionable error. A save that cannot authenticate the previous row returns the service's existing failure result. Read the row on access so a changed or locked session cannot use a stale, decrypted manager cache. The export surface omits protected values.

## Alternatives

A separate site password or keyring namespace would introduce a second credential lifecycle for the same profile. Retiring authentication would remove a contract used by the shipped scraping service. The configuration session already provides the necessary primitive and clears its derived-key cache on lock. [ADR-228](228-config-encryption-derived-key-memoization.md)
