// ACE Phase 1 — Security, Server-Side Identity, Persistent Emergency Stop & SSRF Guard

const RATE_LIMIT_WINDOW_MS = 60_000;
const RATE_LIMIT_MAX_REQ = 25;
const DEFAULT_DAILY_LIMIT = 500;

const ipWindows = new Map();
let dailyCounter = { day: '', count: 0 };

export function getD1(env) {
  if (env?.ACE_DB && typeof env.ACE_DB.prepare === 'function') return env.ACE_DB;
  if (env?.ACTLEO_DB && typeof env.ACTLEO_DB.prepare === 'function') return env.ACTLEO_DB;
  if (env?.DB && typeof env.DB.prepare === 'function') return env.DB;
  return null;
}

export function securityHeaders(extra = {}) {
  return {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
    'X-Content-Type-Options': 'nosniff',
    'X-Frame-Options': 'DENY',
    'Referrer-Policy': 'no-referrer',
    ...extra
  };
}

export function jsonResponse(payload, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: securityHeaders(extraHeaders)
  });
}

export function constantTimeEqual(a, b) {
  if (typeof a !== 'string' || typeof b !== 'string') return false;
  const enc = new TextEncoder();
  const ab = enc.encode(a);
  const bb = enc.encode(b);
  if (ab.length !== bb.length) return false;
  let diff = 0;
  for (let i = 0; i < ab.length; i++) diff |= ab[i] ^ bb[i];
  return diff === 0;
}

export async function sha256Hex(input) {
  const buf = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(String(input || '')));
  return [...new Uint8Array(buf)].map(b => b.toString(16).padStart(2, '0')).join('');
}

export async function verifyIdentity(request, env) {
  const authHeader = request.headers.get('Authorization') || '';
  const bearer = authHeader.startsWith('Bearer ') ? authHeader.slice(7).trim() : '';
  const altToken = (request.headers.get('X-Actleo-Token') || request.headers.get('X-Ace-Token') || '').trim();
  const token = bearer || altToken;

  const masterToken = String(env?.ACTLEO_ACCESS_TOKEN || env?.ACE_ACCESS_TOKEN || '').trim();

  if (masterToken && token && constantTimeEqual(token, masterToken)) {
    return { authenticated: true, userId: 'owner', role: 'owner', method: 'access_token' };
  }

  const db = getD1(env);
  if (token && db) {
    try {
      const tokenHash = await sha256Hex(token);
      const row = await db
        .prepare('SELECT user_id, expires_at, revoked FROM sessions WHERE token_hash = ? LIMIT 1')
        .bind(tokenHash)
        .first();
      if (row && Number(row.revoked) === 0 && new Date(row.expires_at).getTime() > Date.now()) {
        return { authenticated: true, userId: row.user_id, role: 'user', method: 'session' };
      }
    } catch (_) {}
  }

  if (!masterToken && String(env?.ALLOW_DEV_NO_AUTH || '').toLowerCase() === 'true') {
    return { authenticated: true, userId: 'owner', role: 'owner', method: 'dev_bypass' };
  }

  return { authenticated: false, userId: null, role: null, method: 'none' };
}

export async function getEmergencyStopState(env) {
  const db = getD1(env);
  if (!db) return { active: false, reason: '', persistent: false };
  try {
    const row = await db
      .prepare("SELECT value, reason, updated_by, updated_at FROM system_flags WHERE key = 'emergency_stop' LIMIT 1")
      .first();
    if (!row) return { active: false, reason: '', persistent: true };
    return {
      active: row.value === '1' || row.value === 'true',
      reason: row.reason || '',
      updatedBy: row.updated_by || 'owner',
      updatedAt: row.updated_at || '',
      persistent: true
    };
  } catch (_) {
    return { active: false, reason: '', persistent: false };
  }
}

export async function setEmergencyStopState(env, { active, reason = '', actorUserId = 'owner' }) {
  const db = getD1(env);
  const now = new Date().toISOString();
  const cleanReason = active ? String(reason || 'Stopped by owner').slice(0, 200) : '';
  if (!db) {
    return { ok: false, error: 'D1 database (ACE_DB) is not bound; cannot persist emergency stop.' };
  }
  await db
    .prepare(
      `INSERT INTO system_flags (key, value, reason, updated_by, updated_at)
       VALUES ('emergency_stop', ?, ?, ?, ?)
       ON CONFLICT(key) DO UPDATE SET value=excluded.value, reason=excluded.reason, updated_by=excluded.updated_by, updated_at=excluded.updated_at`
    )
    .bind(active ? '1' : '0', cleanReason, actorUserId, now)
    .run();
  return { ok: true, active: Boolean(active), reason: cleanReason, updatedBy: actorUserId, updatedAt: now };
}

export async function recordAudit(env, { userId = 'owner', eventType, status, detail = '' }) {
  const db = getD1(env);
  const id = `aud_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
  const now = new Date().toISOString();
  const safeDetail = String(detail || '').slice(0, 240);
  if (!db) return { ok: false, persisted: false, id };
  try {
    await db
      .prepare('INSERT INTO audit_logs (id, user_id, event_type, status, detail, created_at) VALUES (?, ?, ?, ?, ?, ?)')
      .bind(id, userId, eventType, status, safeDetail, now)
      .run();
    return { ok: true, persisted: true, id };
  } catch (err) {
    console.error('[ACE_AUDIT_WRITE_ERROR]', err?.message || err);
    return { ok: false, persisted: false, id, error: err?.message || 'audit_write_failed' };
  }
}

function checkRateLimit(ip, now = Date.now()) {
  const key = ip || 'unknown';
  const prev = (ipWindows.get(key) || []).filter(ts => now - ts < RATE_LIMIT_WINDOW_MS);
  if (prev.length >= RATE_LIMIT_MAX_REQ) {
    ipWindows.set(key, prev);
    const retryAfter = Math.max(1, Math.ceil((RATE_LIMIT_WINDOW_MS - (now - prev[0])) / 1000));
    return { allowed: false, retryAfter };
  }
  prev.push(now);
  ipWindows.set(key, prev);
  return { allowed: true, remaining: RATE_LIMIT_MAX_REQ - prev.length };
}

function checkDailyBudget(env, now = Date.now()) {
  const day = new Date(now).toISOString().slice(0, 10);
  if (dailyCounter.day !== day) dailyCounter = { day, count: 0 };
  const limit = Number(env?.DAILY_REQUEST_LIMIT) > 0 ? Math.floor(Number(env.DAILY_REQUEST_LIMIT)) : DEFAULT_DAILY_LIMIT;
  if (dailyCounter.count >= limit) return { allowed: false, limit, used: dailyCounter.count };
  dailyCounter.count += 1;
  return { allowed: true, limit, used: dailyCounter.count };
}

export async function guardRequest(request, env, {
  allowedMethods = ['POST'],
  requireAuth = true,
  requireJson = null,
  maxBytes = 128 * 1024,
  countBudget = false,
  blockOnEmergencyStop = false
} = {}) {
  if (!allowedMethods.includes(request.method)) {
    return {
      errorResponse: jsonResponse(
        { ok: false, error: `Method not allowed. Use ${allowedMethods.join(', ')}.` },
        405,
        { Allow: allowedMethods.join(', ') }
      )
    };
  }

  const identity = requireAuth
    ? await verifyIdentity(request, env)
    : { authenticated: false, userId: 'anonymous', role: 'guest', method: 'public' };

  if (requireAuth && !identity.authenticated) {
    await recordAudit(env, { userId: 'anonymous', eventType: 'auth_rejected', status: 'blocked', detail: new URL(request.url).pathname });
    return { errorResponse: jsonResponse({ ok: false, error: 'Unauthorized: valid server access token or session required.' }, 401) };
  }

  if (blockOnEmergencyStop) {
    const stop = await getEmergencyStopState(env);
    if (stop.active) {
      return {
        errorResponse: jsonResponse(
          { ok: false, errorCategory: 'emergency_stop', error: `EMERGENCY_STOP_ACTIVE: ${stop.reason || 'Paused by owner'}` },
          503
        )
      };
    }
  }

  const clientIp = request.headers.get('CF-Connecting-IP') || request.headers.get('X-Forwarded-For') || 'local';
  const rl = checkRateLimit(clientIp);
  if (!rl.allowed) {
    return {
      errorResponse: jsonResponse(
        { ok: false, error: `Rate limit exceeded. Retry in ${rl.retryAfter}s.` },
        429,
        { 'Retry-After': String(rl.retryAfter) }
      )
    };
  }

  if (countBudget) {
    const budget = checkDailyBudget(env);
    if (!budget.allowed) {
      return {
        errorResponse: jsonResponse(
          { ok: false, error: `Daily request budget reached (${budget.used}/${budget.limit}).` },
          429
        )
      };
    }
  }

  const needsJson = requireJson !== null ? requireJson : ['POST', 'PATCH', 'PUT'].includes(request.method);
  if (!needsJson) {
    return { identity, payload: null, bodyBytes: 0, db: getD1(env) };
  }

  const ct = (request.headers.get('Content-Type') || '').toLowerCase();
  if (!ct.includes('application/json')) {
    return { errorResponse: jsonResponse({ ok: false, error: 'Content-Type must be application/json.' }, 415) };
  }

  const rawBody = await request.text();
  const bodyBytes = new TextEncoder().encode(rawBody).length;
  if (bodyBytes > maxBytes) {
    return { errorResponse: jsonResponse({ ok: false, error: 'Payload exceeds maximum allowed size.' }, 413) };
  }

  try {
    const payload = JSON.parse(rawBody);
    return { identity, payload, bodyBytes, db: getD1(env) };
  } catch (_) {
    return { errorResponse: jsonResponse({ ok: false, error: 'Invalid JSON request body.' }, 400) };
  }
}

export function isPrivateOrBlockedHost(hostname) {
  const h = String(hostname || '').toLowerCase().replace(/^\[|\]$/g, '');
  if (!h) return true;
  if (
    h === 'localhost' || h === '::1' || h === '0.0.0.0' ||
    h.endsWith('.local') || h.endsWith('.internal') ||
    h.includes('metadata.google') || h === 'metadata'
  ) return true;
  if (
    /^127\./.test(h) || /^10\./.test(h) || /^192\.168\./.test(h) ||
    /^169\.254\./.test(h) || /^0\./.test(h) ||
    /^172\.(1[6-9]|2\d|3[01])\./.test(h) ||
    /^100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\./.test(h) ||
    /^(fc|fd|fe8|fe9|fea|feb)/i.test(h)
  ) return true;
  return false;
}

export async function safeFetchUrl(rawUrl, fetchFn = fetch, { maxRedirects = 4, timeoutMs = 10_000 } = {}) {
  let currentUrl = String(rawUrl || '').trim();
  for (let hop = 0; hop <= maxRedirects; hop++) {
    let parsed;
    try {
      parsed = new URL(currentUrl);
    } catch (_) {
      return { ok: false, status: 400, error: 'Invalid URL format.' };
    }
    if (!['http:', 'https:'].includes(parsed.protocol)) {
      return { ok: false, status: 400, error: 'Only http and https URLs are allowed.' };
    }
    if (isPrivateOrBlockedHost(parsed.hostname)) {
      return { ok: false, status: 400, error: 'Blocked private, loopback, or metadata host.' };
    }

    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs);
    let res;
    try {
      res = await fetchFn(parsed.toString(), {
        method: 'GET',
        redirect: 'manual',
        headers: { 'User-Agent': 'AceWebReader/Phase1' },
        signal: ctrl.signal
      });
    } catch (err) {
      clearTimeout(timer);
      return { ok: false, status: 502, error: err?.name === 'AbortError' ? 'Request timed out.' : (err?.message || 'Fetch failed.') };
    }
    clearTimeout(timer);

    if ([301, 302, 303, 307, 308].includes(res.status)) {
      const loc = res.headers.get('Location');
      if (!loc) return { ok: false, status: 502, error: 'Redirect missing Location header.' };
      currentUrl = new URL(loc, parsed.toString()).toString();
      continue;
    }
    return { ok: true, response: res, finalUrl: parsed.toString() };
  }
  return { ok: false, status: 400, error: 'Too many redirects.' };
}

export function resetGuardStateForTests() {
  ipWindows.clear();
  dailyCounter = { day: '', count: 0 };
}
