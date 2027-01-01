# ACE Phase 1 — Security & Foundation Bundle

## Files Included
- `migrations/0001_foundation.sql` — Unified D1 schema for `ACE_DB` (`ace`)
- `migrations/0002_tenant_columns.sql` — Adds `user_id` and `expires_at` to existing `memories`
- `src/security/guard.js` — Server-side auth, tenant isolation, persistent emergency stop, SSRF guard, unified `getD1(env)`
- `tests/phase1_security.test.mjs` — Automated Phase 1 security tests

## Upload Steps (GitHub / Cloudflare)
1. Upload this ZIP's extracted folders (`migrations/`, `src/security/`, `tests/`) to your `Ramakrishna08645/Actleo-` repo.
2. In Cloudflare Dashboard -> D1 SQL Database -> `ace` -> Console:
   - Paste and execute `migrations/0001_foundation.sql`.
   - If you already had a `memories` table, run `migrations/0002_tenant_columns.sql` (skip any "duplicate column" message).
3. Verify `ACTLEO_ACCESS_TOKEN` is set in Workers & Pages -> `ace` -> Settings -> Variables and Secrets.
