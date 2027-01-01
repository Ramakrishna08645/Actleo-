import test from 'node:test';
import assert from 'node:assert/strict';
import {
  getD1, verifyIdentity, guardRequest,
  getEmergencyStopState, setEmergencyStopState,
  safeFetchUrl, sha256Hex, resetGuardStateForTests
} from '../src/security/guard.js';

function createMockD1() {
  const flags = new Map();
  const sessions = new Map();
  const audits = [];
  return {
    _flags: flags,
    _sessions: sessions,
    _audits: audits,
    prepare(sql) {
      let args = [];
      return {
        bind(...a) { args = a; return this; },
        async first() {
          if (sql.includes('FROM system_flags')) return flags.get('emergency_stop') || null;
          if (sql.includes('FROM sessions')) return sessions.get(args[0]) || null;
          return null;
        },
        async run() {
          if (sql.includes('INTO system_flags')) {
            flags.set('emergency_stop', { value: args[0], reason: args[1], updated_by: args[2], updated_at: args[3] });
          } else if (sql.includes('INTO audit_logs')) {
            audits.push({ id: args[0], user_id: args[1], event_type: args[2], status: args[3] });
          }
          return { success: true };
        }
      };
    }
  };
}

test('1. getD1 resolves ACE_DB first', () => {
  const db = createMockD1();
  assert.equal(getD1({ ACE_DB: db }), db);
});

test('2. Auth fails closed when token missing or invalid, succeeds with valid token', async () => {
  resetGuardStateForTests();
  const env = { ACE_DB: createMockD1(), ACTLEO_ACCESS_TOKEN: 'secret-token-123' };

  const badReq = new Request('https://ace.local/api/memory', { headers: { 'X-Ace-User-Id': 'victim' } });
  const badId = await verifyIdentity(badReq, env);
  assert.equal(badId.authenticated, false);

  const okReq = new Request('https://ace.local/api/memory', {
    headers: { Authorization: 'Bearer secret-token-123', 'X-Ace-User-Id': 'spoofed-user' }
  });
  const okId = await verifyIdentity(okReq, env);
  assert.equal(okId.authenticated, true);
  assert.equal(okId.userId, 'owner');
});

test('3. Session-based tenant isolation resolves exact server-side user_id', async () => {
  const db = createMockD1();
  const hash = await sha256Hex('user-b-session-tok');
  db._sessions.set(hash, { user_id: 'user_b', expires_at: new Date(Date.now() + 60_000).toISOString(), revoked: 0 });
  const env = { ACE_DB: db, ACTLEO_ACCESS_TOKEN: 'owner-secret' };

  const req = new Request('https://ace.local/api/memory', {
    headers: { Authorization: 'Bearer user-b-session-tok', 'X-Ace-User-Id': 'owner' }
  });
  const id = await verifyIdentity(req, env);
  assert.equal(id.authenticated, true);
  assert.equal(id.userId, 'user_b');
});

test('4. guardRequest allows GET without 405 and blocks when persistent emergency stop is active', async () => {
  resetGuardStateForTests();
  const db = createMockD1();
  const env = { ACE_DB: db, ACTLEO_ACCESS_TOKEN: 'tok' };

  const getReq = new Request('https://ace.local/api/security/emergency-stop', {
    method: 'GET',
    headers: { Authorization: 'Bearer tok' }
  });
  const g1 = await guardRequest(getReq, env, { allowedMethods: ['GET', 'POST'] });
  assert.equal(g1.errorResponse, undefined);

  await setEmergencyStopState(env, { active: true, reason: 'Audit test', actorUserId: 'owner' });
  const state = await getEmergencyStopState(env);
  assert.equal(state.active, true);

  const aiReq = new Request('https://ace.local/api/ai', {
    method: 'POST',
    headers: { Authorization: 'Bearer tok', 'Content-Type': 'application/json' },
    body: JSON.stringify({ message: 'hello' })
  });
  const g2 = await guardRequest(aiReq, env, { allowedMethods: ['POST'], blockOnEmergencyStop: true });
  assert.equal(g2.errorResponse.status, 503);
});

test('5. SSRF guard blocks localhost and 302 redirects to cloud metadata IP', async () => {
  const direct = await safeFetchUrl('http://127.0.0.1/admin');
  assert.equal(direct.ok, false);
  assert.equal(direct.status, 400);

  const mockFetch = async () => new Response(null, {
    status: 302,
    headers: { Location: 'http://169.254.169.254/latest/meta-data/' }
  });
  const redirected = await safeFetchUrl('https://example.com/redir', mockFetch);
  assert.equal(redirected.ok, false);
  assert.equal(redirected.status, 400);
});
