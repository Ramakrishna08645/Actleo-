// ACE — All-In-One Single-File Cloudflare Worker (Zero External Imports)
// Upload this single file to src/worker.js on GitHub.
// Includes: Security/Auth/SSRF, Gemini + NVIDIA Router, 8-Type D1 Memory, 12 Agents, Research, Media, Tasks, Audit & Usage.

// ============================================================================
// 1. SECURITY, AUTH, PERSISTENT EMERGENCY STOP & SSRF GUARD
// ============================================================================
const RATE_LIMIT_WINDOW_MS = 60_000;
const RATE_LIMIT_MAX_REQ = 30;
const DEFAULT_DAILY_LIMIT = 500;
const ipWindows = new Map();
let dailyCounter = { day: '', count: 0 };

function getD1(env) {
  if (env?.ACE_DB && typeof env.ACE_DB.prepare === 'function') return env.ACE_DB;
  if (env?.ACTLEO_DB && typeof env.ACTLEO_DB.prepare === 'function') return env.ACTLEO_DB;
  if (env?.DB && typeof env.DB.prepare === 'function') return env.DB;
  return null;
}

function securityHeaders(extra = {}) {
  return {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
    'X-Content-Type-Options': 'nosniff',
    'X-Frame-Options': 'DENY',
    'Referrer-Policy': 'no-referrer',
    ...extra
  };
}

function jsonResponse(payload, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: securityHeaders(extraHeaders)
  });
}

function constantTimeEqual(a, b) {
  if (typeof a !== 'string' || typeof b !== 'string') return false;
  const enc = new TextEncoder();
  const ab = enc.encode(a);
  const bb = enc.encode(b);
  if (ab.length !== bb.length) return false;
  let diff = 0;
  for (let i = 0; i < ab.length; i++) diff |= ab[i] ^ bb[i];
  return diff === 0;
}

async function sha256Hex(input) {
  const buf = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(String(input || '')));
  return [...new Uint8Array(buf)].map(b => b.toString(16).padStart(2, '0')).join('');
}

async function verifyIdentity(request, env) {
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

async function getEmergencyStopState(env) {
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

async function setEmergencyStopState(env, { active, reason = '', actorUserId = 'owner' }) {
  const db = getD1(env);
  const now = new Date().toISOString();
  const cleanReason = active ? String(reason || 'Stopped by owner').slice(0, 200) : '';
  if (!db) return { ok: false, error: 'D1 database (ACE_DB) is not bound.' };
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

async function recordAudit(env, { userId = 'owner', eventType, status, detail = '' }) {
  const db = getD1(env);
  const id = `aud_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
  const now = new Date().toISOString();
  if (!db) return { ok: false, persisted: false, id };
  try {
    await db
      .prepare('INSERT INTO audit_logs (id, user_id, event_type, status, detail, created_at) VALUES (?, ?, ?, ?, ?, ?)')
      .bind(id, userId, eventType, status, String(detail || '').slice(0, 240), now)
      .run();
    return { ok: true, persisted: true, id };
  } catch (_) {
    return { ok: false, persisted: false, id };
  }
}

function checkRateLimit(ip, now = Date.now()) {
  const key = ip || 'unknown';
  const prev = (ipWindows.get(key) || []).filter(ts => now - ts < RATE_LIMIT_WINDOW_MS);
  if (prev.length >= RATE_LIMIT_MAX_REQ) {
    ipWindows.set(key, prev);
    return { allowed: false, retryAfter: Math.max(1, Math.ceil((RATE_LIMIT_WINDOW_MS - (now - prev[0])) / 1000)) };
  }
  prev.push(now);
  ipWindows.set(key, prev);
  return { allowed: true };
}

function checkDailyBudget(env, now = Date.now()) {
  const day = new Date(now).toISOString().slice(0, 10);
  if (dailyCounter.day !== day) dailyCounter = { day, count: 0 };
  const limit = Number(env?.DAILY_REQUEST_LIMIT) > 0 ? Math.floor(Number(env.DAILY_REQUEST_LIMIT)) : DEFAULT_DAILY_LIMIT;
  if (dailyCounter.count >= limit) return { allowed: false, limit, used: dailyCounter.count };
  dailyCounter.count += 1;
  return { allowed: true, limit, used: dailyCounter.count };
}

async function guardRequest(request, env, {
  allowedMethods = ['POST'],
  requireAuth = true,
  requireJson = null,
  maxBytes = 128 * 1024,
  countBudget = false,
  blockOnEmergencyStop = false
} = {}) {
  if (!allowedMethods.includes(request.method)) {
    return { errorResponse: jsonResponse({ ok: false, error: `Method not allowed. Use ${allowedMethods.join(', ')}.` }, 405, { Allow: allowedMethods.join(', ') }) };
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
      return { errorResponse: jsonResponse({ ok: false, errorCategory: 'emergency_stop', error: `EMERGENCY_STOP_ACTIVE: ${stop.reason || 'Paused by owner'}` }, 503) };
    }
  }

  const clientIp = request.headers.get('CF-Connecting-IP') || request.headers.get('X-Forwarded-For') || 'local';
  const rl = checkRateLimit(clientIp);
  if (!rl.allowed) {
    return { errorResponse: jsonResponse({ ok: false, error: `Rate limit exceeded. Retry in ${rl.retryAfter}s.` }, 429, { 'Retry-After': String(rl.retryAfter) }) };
  }

  if (countBudget) {
    const budget = checkDailyBudget(env);
    if (!budget.allowed) {
      return { errorResponse: jsonResponse({ ok: false, error: `Daily request budget reached (${budget.used}/${budget.limit}).` }, 429) };
    }
  }

  const needsJson = requireJson !== null ? requireJson : ['POST', 'PATCH', 'PUT'].includes(request.method);
  if (!needsJson) return { identity, payload: null, bodyBytes: 0, db: getD1(env) };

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
    return { identity, payload: JSON.parse(rawBody), bodyBytes, db: getD1(env) };
  } catch (_) {
    return { errorResponse: jsonResponse({ ok: false, error: 'Invalid JSON request body.' }, 400) };
  }
}

function isPrivateOrBlockedHost(hostname) {
  const h = String(hostname || '').toLowerCase().replace(/^\[|\]$/g, '');
  if (!h) return true;
  if (h === 'localhost' || h === '::1' || h === '0.0.0.0' || h.endsWith('.local') || h.endsWith('.internal') || h.includes('metadata.google') || h === 'metadata') return true;
  if (/^127\./.test(h) || /^10\./.test(h) || /^192\.168\./.test(h) || /^169\.254\./.test(h) || /^0\./.test(h) || /^172\.(1[6-9]|2\d|3[01])\./.test(h) || /^100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\./.test(h) || /^(fc|fd|fe8|fe9|fea|feb)/i.test(h)) return true;
  return false;
}

async function safeFetchUrl(rawUrl, fetchFn = fetch, { maxRedirects = 4, timeoutMs = 10_000 } = {}) {
  let currentUrl = String(rawUrl || '').trim();
  for (let hop = 0; hop <= maxRedirects; hop++) {
    let parsed;
    try { parsed = new URL(currentUrl); } catch (_) { return { ok: false, status: 400, error: 'Invalid URL format.' }; }
    if (!['http:', 'https:'].includes(parsed.protocol)) return { ok: false, status: 400, error: 'Only http and https URLs are allowed.' };
    if (isPrivateOrBlockedHost(parsed.hostname)) return { ok: false, status: 400, error: 'Blocked private, loopback, or metadata host.' };

    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs);
    let res;
    try {
      res = await fetchFn(parsed.toString(), { method: 'GET', redirect: 'manual', headers: { 'User-Agent': 'AceWebReader/1.0' }, signal: ctrl.signal });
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

// ============================================================================
// 2. AI PROVIDERS (GEMINI PRIMARY + NVIDIA NIM FALLBACK + LIVE PROBES)
// ============================================================================
const GEMINI_BASE = 'https://generativelanguage.googleapis.com/v1beta/models';
const FAST_MODELS = ['gemini-2.5-flash', 'gemini-2.0-flash'];
const DEEP_MODELS = ['gemini-2.5-pro', 'gemini-2.5-flash'];
const EMBED_MODEL = 'text-embedding-004';
const NVIDIA_URL = 'https://integrate.api.nvidia.com/v1/chat/completions';
const NVIDIA_MODEL = 'meta/llama-3.3-70b-instruct';

function sanitizeErrorText(text, env) {
  let out = String(text || 'Unknown error');
  for (const k of [env?.GEMINI_API_KEY, env?.NVIDIA_API_KEY, env?.ACTLEO_ACCESS_TOKEN, env?.ACE_ACCESS_TOKEN]) {
    if (k && out.includes(k)) out = out.split(k).join('[REDACTED]');
  }
  return out.slice(0, 400);
}

async function callGemini(env, { message, history = [], systemPrompt = '', image = null, attachment = null, tier = 'fast', maxOutputTokens = 2048 } = {}, fetchFn = fetch) {
  const apiKey = String(env?.GEMINI_API_KEY || '').trim();
  if (!apiKey) return { ok: false, error: 'GEMINI_API_KEY is not configured.', errorCategory: 'missing_key', attemptedModels: [] };

  const models = tier === 'deep' ? DEEP_MODELS : FAST_MODELS;
  const contents = [];
  for (const turn of history || []) {
    if (!turn?.text) continue;
    contents.push({ role: turn.role === 'user' ? 'user' : 'model', parts: [{ text: String(turn.text) }] });
  }
  const userParts = [];
  if (message) userParts.push({ text: String(message) });
  if (image?.base64) userParts.push({ inline_data: { mime_type: image.mime || 'image/jpeg', data: image.base64 } });
  if (attachment?.base64) userParts.push({ inline_data: { mime_type: attachment.mime || 'application/pdf', data: attachment.base64 } });
  contents.push({ role: 'user', parts: userParts });

  const body = { contents, generationConfig: { maxOutputTokens, temperature: tier === 'deep' ? 0.4 : 0.7 } };
  if (systemPrompt) body.systemInstruction = { parts: [{ text: String(systemPrompt) }] };

  const attemptedModels = [];
  let lastError = 'Gemini request failed.';
  let lastCategory = 'provider_error';

  for (const model of models) {
    try {
      const res = await fetchFn(`${GEMINI_BASE}/${model}:generateContent?key=${encodeURIComponent(apiKey)}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        lastError = data?.error?.message || `HTTP ${res.status}`;
        lastCategory = res.status === 429 ? 'rate_limit_429' : (res.status === 503 ? 'high_demand_503' : 'provider_error');
        attemptedModels.push({ model, status: res.status, error: lastError });
        continue;
      }
      const candidate = data?.candidates?.[0];
      const text = (candidate?.content?.parts || []).map(p => p.text || '').join('').trim();
      const u = data?.usageMetadata || {};
      return {
        ok: true,
        model,
        text,
        finishReason: candidate?.finishReason || 'STOP',
        usage: { promptTokens: Number(u.promptTokenCount) || 0, outputTokens: Number(u.candidatesTokenCount) || 0, totalTokens: Number(u.totalTokenCount) || 0 },
        attemptedModels
      };
    } catch (err) {
      lastError = err?.message || 'Network error';
      lastCategory = 'network_error';
      attemptedModels.push({ model, status: 0, error: lastError });
    }
  }
  return { ok: false, error: sanitizeErrorText(lastError, env), errorCategory: lastCategory, attemptedModels };
}

async function embedText(env, text, fetchFn = fetch) {
  const apiKey = String(env?.GEMINI_API_KEY || '').trim();
  const clean = String(text || '').trim().slice(0, 2000);
  if (!apiKey || !clean) return null;
  try {
    const res = await fetchFn(`${GEMINI_BASE}/${EMBED_MODEL}:embedContent?key=${encodeURIComponent(apiKey)}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ content: { parts: [{ text: clean }] } })
    });
    if (!res.ok) return null;
    const data = await res.json();
    return Array.isArray(data?.embedding?.values) ? data.embedding.values : null;
  } catch (_) {
    return null;
  }
}

async function callNvidia(env, { message, history = [], systemPrompt = '', tier = 'fast', maxOutputTokens = 2048 } = {}, fetchFn = fetch) {
  const apiKey = String(env?.NVIDIA_API_KEY || '').trim();
  if (!apiKey) return { ok: false, error: 'NVIDIA_API_KEY is not configured.', errorCategory: 'missing_key', attemptedModels: [] };

  const messages = [];
  if (systemPrompt) messages.push({ role: 'system', content: String(systemPrompt) });
  for (const turn of history || []) {
    if (!turn?.text) continue;
    messages.push({ role: turn.role === 'user' ? 'user' : 'assistant', content: String(turn.text) });
  }
  messages.push({ role: 'user', content: String(message || '') });

  try {
    const res = await fetchFn(NVIDIA_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${apiKey}` },
      body: JSON.stringify({ model: NVIDIA_MODEL, messages, max_tokens: maxOutputTokens, temperature: tier === 'deep' ? 0.35 : 0.7 })
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const errMsg = data?.error?.message || data?.detail || `HTTP ${res.status}`;
      return { ok: false, error: errMsg, errorCategory: res.status === 429 ? 'rate_limit_429' : 'provider_error', attemptedModels: [{ model: NVIDIA_MODEL, status: res.status, error: errMsg }] };
    }
    const choice = data?.choices?.[0];
    const u = data?.usage || {};
    return {
      ok: true,
      model: NVIDIA_MODEL,
      text: String(choice?.message?.content || '').trim(),
      finishReason: choice?.finish_reason || 'stop',
      usage: { promptTokens: Number(u.prompt_tokens) || 0, outputTokens: Number(u.completion_tokens) || 0, totalTokens: Number(u.total_tokens) || 0 },
      attemptedModels: []
    };
  } catch (err) {
    return { ok: false, error: err?.message || 'NVIDIA network error', errorCategory: 'network_error', attemptedModels: [{ model: NVIDIA_MODEL, status: 0, error: err?.message || 'network' }] };
  }
}

async function pingUrl(url, headers = {}, fetchFn = fetch) {
  const start = Date.now();
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 5000);
  try {
    const res = await fetchFn(url, { method: 'GET', headers, signal: ctrl.signal });
    return { online: res.ok, httpStatus: res.status, latencyMs: Date.now() - start, error: res.ok ? null : `HTTP ${res.status}` };
  } catch (err) {
    return { online: false, httpStatus: 0, latencyMs: Date.now() - start, error: err?.name === 'AbortError' ? 'Probe timed out' : (err?.message || 'Network error') };
  } finally {
    clearTimeout(timer);
  }
}

async function probeProviders(env, { live = false } = {}, fetchFn = fetch) {
  const gemKey = String(env?.GEMINI_API_KEY || '').trim();
  const nvKey = String(env?.NVIDIA_API_KEY || '').trim();
  const status = {
    gemini: { configured: Boolean(gemKey), verifiedLive: false, online: null, latencyMs: null, error: null },
    nvidia: { configured: Boolean(nvKey), verifiedLive: false, online: null, latencyMs: null, error: null }
  };
  if (!live) return status;
  const tasks = [];
  if (gemKey) tasks.push(pingUrl(`${GEMINI_BASE}?key=${encodeURIComponent(gemKey)}`, {}, fetchFn).then(r => { status.gemini = { configured: true, verifiedLive: true, ...r }; }));
  if (nvKey) tasks.push(pingUrl('https://integrate.api.nvidia.com/v1/models', { Authorization: `Bearer ${nvKey}` }, fetchFn).then(r => { status.nvidia = { configured: true, verifiedLive: true, ...r }; }));
  if (tasks.length) await Promise.all(tasks);
  return status;
}

async function recordProviderUsage(env, { userId = 'owner', provider, model = 'unknown', usage = null, latencyMs = 0, status = 'ok' }) {
  const db = getD1(env);
  if (!db) return;
  const id = `usg_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
  const p = Number(usage?.promptTokens) || 0;
  const o = Number(usage?.outputTokens) || 0;
  const t = Number(usage?.totalTokens) || (p + o);
  try {
    await db
      .prepare('INSERT INTO provider_usage (id, user_id, provider, model, prompt_tokens, output_tokens, total_tokens, latency_ms, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)')
      .bind(id, userId, provider, model, p, o, t, Math.round(latencyMs), status, new Date().toISOString())
      .run();
  } catch (_) {}
}

async function routeAiCall(env, params, { providerMode = 'auto', userId = 'owner', fetchFn = fetch } = {}) {
  const hasGemini = Boolean(String(env?.GEMINI_API_KEY || '').trim());
  const hasNvidia = Boolean(String(env?.NVIDIA_API_KEY || '').trim());
  const mode = (providerMode === 'gemini' || providerMode === 'nvidia') ? providerMode : 'auto';
  const hasBinaryDoc = Boolean(params?.attachment || params?.image);

  const order = mode === 'nvidia' && !hasBinaryDoc
    ? (hasGemini ? ['nvidia', 'gemini'] : ['nvidia'])
    : mode === 'gemini' ? ['gemini'] : (hasNvidia && !hasBinaryDoc ? ['gemini', 'nvidia'] : ['gemini']);

  const providerErrors = {};
  const attemptedModels = [];
  let lastCategory = 'provider_error';

  for (let i = 0; i < order.length; i++) {
    const prov = order[i];
    const start = Date.now();
    const res = prov === 'nvidia' ? await callNvidia(env, params, fetchFn) : await callGemini(env, params, fetchFn);
    const latencyMs = Date.now() - start;
    if (Array.isArray(res?.attemptedModels)) attemptedModels.push(...res.attemptedModels);
    if (res?.ok) {
      await recordProviderUsage(env, { userId, provider: prov, model: res.model || prov, usage: res.usage || null, latencyMs, status: i > 0 ? 'fallback_ok' : 'ok' });
      return { ...res, providerUsed: prov, latencyMs, fallbackUsed: i > 0, fallbackFrom: i > 0 ? order[0] : null, providerErrors, attemptedModels };
    }
    await recordProviderUsage(env, { userId, provider: prov, model: res?.attemptedModels?.[0]?.model || prov, usage: null, latencyMs, status: res?.errorCategory || 'failed' });
    providerErrors[prov] = res?.error || `${prov} request failed`;
    lastCategory = res?.errorCategory || lastCategory;
  }
  return { ok: false, error: order.length > 1 ? 'Both Gemini and NVIDIA failed.' : `${order[0]} failed.`, errorCategory: lastCategory, providerErrors, attemptedModels };
}

// ============================================================================
// 3. 8-TYPE PERSISTENT MEMORY ENGINE (D1: ACE_DB)
// ============================================================================
const MEMORY_CATEGORIES = ['short_term', 'long_term', 'episodic', 'semantic', 'procedural', 'user_preference', 'project', 'research'];
const CATEGORY_ALIASES = { preferences: 'user_preference', preference: 'user_preference', knowledge: 'semantic', tasks: 'procedural', workflow: 'procedural', feedback: 'episodic', history: 'episodic' };

function normalizeCategory(raw) {
  const key = String(raw || '').trim().toLowerCase();
  return MEMORY_CATEGORIES.includes(key) ? key : (CATEGORY_ALIASES[key] || 'semantic');
}

function tokenize(text) {
  return String(text || '').toLowerCase().replace(/[^a-z0-9\s]/g, ' ').split(/\s+/).filter(w => w.length > 2);
}

function cosineSimilarity(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length || !a.length) return 0;
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  const d = Math.sqrt(na) * Math.sqrt(nb);
  return d > 0 ? dot / d : 0;
}

function keywordScore(query, text) {
  const qToks = new Set(tokenize(query));
  if (!qToks.size) return 0;
  const tToks = tokenize(text);
  if (!tToks.length) return 0;
  let overlap = 0;
  for (const t of tToks) if (qToks.has(t)) overlap++;
  return overlap / Math.sqrt(tToks.length + 1);
}

function rankMemoriesHybrid(items, query, queryEmbedding = null, topK = 6) {
  return (items || [])
    .map((item, idx) => {
      const kw = keywordScore(query, `${item.category || ''} ${item.content || ''} ${item.tags || ''}`);
      let embVec = null;
      if (Array.isArray(item.embedding)) embVec = item.embedding;
      else if (typeof item.embedding === 'string' && item.embedding.startsWith('[')) { try { embVec = JSON.parse(item.embedding); } catch (_) {} }
      const sem = (queryEmbedding && embVec) ? Math.max(0, cosineSimilarity(queryEmbedding, embVec)) : 0;
      return { ...item, score: (sem * 0.65) + (kw * 0.30) + ((1 / (idx + 1)) * 0.05) };
    })
    .filter(x => x.score > 0.05 || !String(query || '').trim())
    .sort((a, b) => b.score - a.score)
    .slice(0, topK)
    .map(({ embedding, ...clean }) => clean);
}

function isDuplicateContent(existingItems, newContent) {
  const norm = String(newContent || '').toLowerCase().replace(/\s+/g, ' ').trim();
  if (!norm) return null;
  for (const item of existingItems || []) {
    const prev = String(item.content || '').toLowerCase().replace(/\s+/g, ' ').trim();
    if (prev === norm) return item;
    const a = new Set(tokenize(prev)), b = new Set(tokenize(norm));
    if (a.size >= 4 && b.size >= 4) {
      let inter = 0;
      for (const t of a) if (b.has(t)) inter++;
      if ((inter / (a.size + b.size - inter)) >= 0.88) return item;
    }
  }
  return null;
}

function detectConflict(existingItems, newContent) {
  const eq = String(newContent || '').trim().match(/^([a-z0-9_\-\s]{2,48})\s*(?:=|is|:)\s*(.+)$/i);
  if (!eq) return null;
  const subj = eq[1].toLowerCase().replace(/\s+/g, ' ').trim();
  const val = eq[2].toLowerCase().trim();
  for (const item of existingItems || []) {
    const peq = String(item.content || '').trim().match(/^([a-z0-9_\-\s]{2,48})\s*(?:=|is|:)\s*(.+)$/i);
    if (peq && peq[1].toLowerCase().replace(/\s+/g, ' ').trim() === subj && peq[2].toLowerCase().trim() !== val) {
      return { existing: item, reason: `Conflicting value for "${subj}"` };
    }
  }
  return null;
}

async function listMemories(env, { category = '', query = '', topK = 10, userId = 'owner' } = {}, fetchFn = fetch) {
  const db = getD1(env);
  if (!db) return { ok: true, storageMode: 'client_local', items: [] };
  const now = new Date().toISOString();
  const cleanCat = category ? normalizeCategory(category) : '';
  const stmt = cleanCat
    ? db.prepare('SELECT id, user_id, category, content, tags, version, embedding, expires_at, created_at, updated_at FROM memories WHERE user_id = ? AND deleted = 0 AND category = ? AND (expires_at IS NULL OR expires_at > ?) ORDER BY updated_at DESC LIMIT 200').bind(userId, cleanCat, now)
    : db.prepare('SELECT id, user_id, category, content, tags, version, embedding, expires_at, created_at, updated_at FROM memories WHERE user_id = ? AND deleted = 0 AND (expires_at IS NULL OR expires_at > ?) ORDER BY updated_at DESC LIMIT 200').bind(userId, now);
  const rows = (await stmt.all())?.results || [];
  if (!query) return { ok: true, storageMode: 'd1', count: rows.length, items: rows.slice(0, topK).map(({ embedding, ...c }) => c) };
  const qEmb = await embedText(env, query, fetchFn);
  const ranked = rankMemoriesHybrid(rows, query, qEmb, topK);
  return { ok: true, storageMode: 'd1', semanticUsed: Boolean(qEmb), count: ranked.length, items: ranked };
}

async function saveMemory(env, { category = 'semantic', content, tags = '', ttlHours = null, userId = 'owner', forceOverwrite = false }, fetchFn = fetch) {
  const cleanContent = String(content || '').trim().slice(0, 2000);
  if (!cleanContent) return { ok: false, status: 400, error: 'Memory content is required.' };
  const cleanCat = normalizeCategory(category);
  const db = getD1(env);
  if (!db) return { ok: false, status: 503, error: 'D1 database (ACE_DB) is not bound.' };

  const nowDate = new Date();
  const now = nowDate.toISOString();
  const effectiveTtl = ttlHours !== null && Number(ttlHours) > 0 ? Number(ttlHours) : (cleanCat === 'short_term' ? 24 : null);
  const expiresAt = effectiveTtl ? new Date(nowDate.getTime() + effectiveTtl * 3600_000).toISOString() : null;
  const existingRows = (await db.prepare('SELECT id, category, content, version FROM memories WHERE user_id = ? AND deleted = 0 AND category = ? AND (expires_at IS NULL OR expires_at > ?) ORDER BY updated_at DESC LIMIT 100').bind(userId, cleanCat, now).all())?.results || [];

  const dup = isDuplicateContent(existingRows, cleanContent);
  if (dup) {
    const emb = await embedText(env, cleanContent, fetchFn);
    const nextVer = (Number(dup.version) || 1) + 1;
    await db.prepare('INSERT INTO memory_versions (id, memory_id, user_id, version, content, category, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)').bind(`mver_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`, dup.id, userId, Number(dup.version) || 1, dup.content, dup.category, now).run();
    await db.prepare('UPDATE memories SET content = ?, tags = ?, version = ?, embedding = ?, expires_at = ?, updated_at = ? WHERE id = ? AND user_id = ?').bind(cleanContent, String(tags || '').slice(0, 200), nextVer, emb ? JSON.stringify(emb) : null, expiresAt, now, dup.id, userId).run();
    return { ok: true, storageMode: 'd1', deduplicated: true, verified: true, id: dup.id, version: nextVer, category: cleanCat };
  }

  if (!forceOverwrite) {
    const conflict = detectConflict(existingRows, cleanContent);
    if (conflict) {
      const conflictId = `mcnf_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
      await db.prepare('INSERT INTO memory_conflicts (id, user_id, existing_memory_id, incoming_content, status, created_at) VALUES (?, ?, ?, ?, ?, ?)').bind(conflictId, userId, conflict.existing.id, cleanContent, 'open', now).run();
      return { ok: true, storageMode: 'd1', conflictDetected: true, conflictId, reason: conflict.reason, existingMemory: conflict.existing, incomingContent: cleanContent };
    }
  }

  const id = `mem_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
  const emb = await embedText(env, cleanContent, fetchFn);
  await db.prepare('INSERT INTO memories (id, user_id, category, content, tags, version, embedding, expires_at, deleted, created_at, updated_at) VALUES (?, ?, ?, ?, ?, 1, ?, ?, 0, ?, ?)').bind(id, userId, cleanCat, cleanContent, String(tags || '').slice(0, 200), emb ? JSON.stringify(emb) : null, expiresAt, now, now).run();
  return { ok: true, storageMode: 'd1', verified: true, id, version: 1, category: cleanCat, expiresAt };
}

async function updateMemory(env, { id, content, category, userId = 'owner' }, fetchFn = fetch) {
  const cleanId = String(id || '').trim();
  const cleanContent = String(content || '').trim().slice(0, 2000);
  if (!cleanId || !cleanContent) return { ok: false, status: 400, error: 'id and content are required.' };
  const db = getD1(env);
  if (!db) return { ok: false, status: 503, error: 'D1 database (ACE_DB) is not bound.' };
  const prev = await db.prepare('SELECT id, version, category, content FROM memories WHERE id = ? AND user_id = ? AND deleted = 0').bind(cleanId, userId).first();
  if (!prev) return { ok: false, status: 404, error: 'Memory not found.' };
  const now = new Date().toISOString();
  const nextVer = (Number(prev.version) || 1) + 1;
  const nextCat = category ? normalizeCategory(category) : prev.category;
  const emb = await embedText(env, cleanContent, fetchFn);
  await db.prepare('INSERT INTO memory_versions (id, memory_id, user_id, version, content, category, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)').bind(`mver_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`, cleanId, userId, Number(prev.version) || 1, prev.content, prev.category, now).run();
  await db.prepare('UPDATE memories SET content = ?, category = ?, version = ?, embedding = ?, updated_at = ? WHERE id = ? AND user_id = ?').bind(cleanContent, nextCat, nextVer, emb ? JSON.stringify(emb) : null, now, cleanId, userId).run();
  return { ok: true, storageMode: 'd1', verified: true, id: cleanId, version: nextVer, category: nextCat };
}

async function deleteMemory(env, id, userId = 'owner') {
  const cleanId = String(id || '').trim();
  if (!cleanId) return { ok: false, status: 400, error: 'id is required.' };
  const db = getD1(env);
  if (!db) return { ok: false, status: 503, error: 'D1 database (ACE_DB) is not bound.' };
  await db.prepare('UPDATE memories SET deleted = 1, updated_at = ? WHERE id = ? AND user_id = ?').bind(new Date().toISOString(), cleanId, userId).run();
  return { ok: true, storageMode: 'd1', deletedId: cleanId };
}

async function getMemoryHistory(env, { id, userId = 'owner' }) {
  const db = getD1(env);
  if (!db) return { ok: false, status: 503, error: 'D1 database (ACE_DB) is not bound.' };
  const res = await db.prepare('SELECT id, memory_id, version, content, category, created_at FROM memory_versions WHERE memory_id = ? AND user_id = ? ORDER BY version DESC LIMIT 20').bind(String(id || '').trim(), userId).all();
  return { ok: true, versions: res?.results || [] };
}

async function listMemoryConflicts(env, { userId = 'owner' }) {
  const db = getD1(env);
  if (!db) return { ok: false, status: 503, error: 'D1 database (ACE_DB) is not bound.' };
  const res = await db.prepare("SELECT id, existing_memory_id, incoming_content, status, created_at FROM memory_conflicts WHERE user_id = ? AND status = 'open' ORDER BY created_at DESC LIMIT 30").bind(userId).all();
  return { ok: true, conflicts: res?.results || [] };
}

async function resolveMemoryConflict(env, { conflictId, resolution = 'use_new', mergedContent = '', userId = 'owner' }, fetchFn = fetch) {
  const db = getD1(env);
  if (!db) return { ok: false, status: 503, error: 'D1 database (ACE_DB) is not bound.' };
  const c = await db.prepare("SELECT id, existing_memory_id, incoming_content FROM memory_conflicts WHERE id = ? AND user_id = ? AND status = 'open'").bind(conflictId, userId).first();
  if (!c) return { ok: false, status: 404, error: 'Open conflict not found.' };
  let finalStatus = 'resolved_keep_old';
  if (resolution === 'use_new') {
    await updateMemory(env, { id: c.existing_memory_id, content: c.incoming_content, userId }, fetchFn);
    finalStatus = 'resolved_use_new';
  } else if (resolution === 'merge' && String(mergedContent || '').trim()) {
    await updateMemory(env, { id: c.existing_memory_id, content: mergedContent, userId }, fetchFn);
    finalStatus = 'merged';
  }
  await db.prepare('UPDATE memory_conflicts SET status = ?, resolved_at = ? WHERE id = ? AND user_id = ?').bind(finalStatus, new Date().toISOString(), conflictId, userId).run();
  return { ok: true, conflictId, status: finalStatus, memoryId: c.existing_memory_id };
}

// ============================================================================
// 4. 12 SPECIALIST AGENTS, RESEARCH, MEDIA & ORCHESTRATOR
// ============================================================================
const AGENT_REGISTRY = {
  general: { id: 'general', name: 'ACE Core Strategist', systemPrompt: 'You are ACE, a direct, logical, high-signal AI assistant. Be concise, accurate, and practical.' },
  research: { id: 'research', name: 'Scientific & Biotech Researcher', systemPrompt: 'You are a peer-reviewed scientific researcher specializing in biotechnology, molecular biology, and pharmacology. Cite verifiable evidence.' },
  coding: { id: 'coding', name: 'Full-Stack & Cloudflare Engineer', systemPrompt: 'You are a senior software engineer specializing in JavaScript, Cloudflare Workers, D1 SQL, and mobile-first PWAs.' },
  business: { id: 'business', name: 'Startup & Business Strategist', systemPrompt: 'You are a pragmatic startup strategist. Analyze unit economics, risks, distribution, and zero-cost MVP paths.' },
  career: { id: 'career', name: 'Career & Internship Advisor', systemPrompt: 'You are a career strategist helping with resumes, interviews, pharma/biotech roles, and scam-free remote opportunities.' },
  planner: { id: 'planner', name: 'Autonomous Task Planner', systemPrompt: 'You decompose complex goals into ordered, verifiable execution steps.' },
  tutor: { id: 'tutor', name: 'Professor & ELI10 Tutor', systemPrompt: 'Explain complex concepts clearly using simple analogies, structured notes, and concrete examples.' },
  media: { id: 'media', name: 'Creative & Visual Director', systemPrompt: 'Design crisp visual prompts, storyboards, and creative concepts.' },
  security: { id: 'security', name: 'Security & Audit Specialist', systemPrompt: 'Evaluate threats, auth boundaries, SSRF risks, and data privacy with zero assumptions.' },
  finance: { id: 'finance', name: 'Market & Financial Analyst', systemPrompt: 'Analyze budgets, cash flow, margins, and risk-adjusted financial decisions objectively.' },
  gaming: { id: 'gaming', name: 'Mobile Gaming & Mechanics Analyst', systemPrompt: 'Analyze game mechanics, HUD/sensitivity tuning, and 2D browser game architecture.' },
  critic: { id: 'critic', name: 'Verification & Red-Team Critic', systemPrompt: 'Challenge assumptions, spot logical flaws, and verify outputs before completion.' }
};

function selectAgent(message = '') {
  const m = String(message || '').toLowerCase();
  if (/\b(pubmed|biotech|molecular|dna|rna|protein|enzyme|pharma|clinical|paper|study)\b/.test(m)) return AGENT_REGISTRY.research;
  if (/\b(code|bug|worker|javascript|html|css|sql|d1|github|api|deploy|error)\b/.test(m)) return AGENT_REGISTRY.coding;
  if (/\b(startup|business|revenue|market|mvp|customer|pricing)\b/.test(m)) return AGENT_REGISTRY.business;
  if (/\b(job|internship|resume|cv|interview|linkedin|salary)\b/.test(m)) return AGENT_REGISTRY.career;
  if (/\b(plan|roadmap|schedule|task|milestone|workflow)\b/.test(m)) return AGENT_REGISTRY.planner;
  if (/\b(explain|teach|eli10|exam|syllabus|notes)\b/.test(m)) return AGENT_REGISTRY.tutor;
  if (/\b(image|draw|coloring|illustration|logo|poster)\b/.test(m)) return AGENT_REGISTRY.media;
  if (/\b(security|auth|token|ssrf|vulnerability|audit)\b/.test(m)) return AGENT_REGISTRY.security;
  if (/\b(budget|invest|profit|tax|inr|usd|stock)\b/.test(m)) return AGENT_REGISTRY.finance;
  if (/\b(free fire|headshot|sensitivity|hud|game|canvas)\b/.test(m)) return AGENT_REGISTRY.gaming;
  return AGENT_REGISTRY.general;
}

async function searchPeerReviewedLiterature(query, fetchFn = fetch) {
  const q = String(query || '').trim();
  if (!q) return { ok: false, error: 'Query is required.', sources: [], sourceCount: 0 };
  try {
    const res = await fetchFn(`https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=${encodeURIComponent(q)}&format=json&pageSize=6&resultType=core`, { headers: { Accept: 'application/json' } });
    if (!res.ok) return { ok: false, error: `EuropePMC HTTP ${res.status}`, sources: [], sourceCount: 0 };
    const data = await res.json();
    const sources = (data?.resultList?.result || []).map(item => ({
      title: item.title || 'Untitled',
      authors: item.authorString || '',
      journal: item.journalTitle || '',
      year: item.pubYear || '',
      pmid: item.pmid || '',
      doi: item.doi || '',
      url: item.pmid ? `https://pubmed.ncbi.nlm.nih.gov/${item.pmid}/` : (item.doi ? `https://doi.org/${item.doi}` : ''),
      abstract: String(item.abstractText || '').slice(0, 600)
    }));
    return { ok: true, query: q, sourceCount: sources.length, sources };
  } catch (err) {
    return { ok: false, error: err?.message || 'Literature search failed.', sources: [], sourceCount: 0 };
  }
}

async function generateFreeImage(env, { prompt, steps = 4 } = {}) {
  const cleanPrompt = String(prompt || '').trim().slice(0, 1000);
  if (!cleanPrompt) return { ok: false, status: 400, error: 'Prompt is required.' };
  if (!env?.AI || typeof env.AI.run !== 'function') return { ok: false, status: 503, error: 'Cloudflare Workers AI binding (AI) is not configured.' };
  try {
    const model = '@cf/black-forest-labs/flux-1-schnell';
    const result = await env.AI.run(model, { prompt: cleanPrompt, num_steps: Math.min(8, Math.max(1, Number(steps) || 4)) });
    if (result?.image) return { ok: true, model, mime: 'image/png', base64: result.image };
    return { ok: false, status: 502, error: 'Workers AI did not return an image.' };
  } catch (err) {
    return { ok: false, status: 502, error: err?.message || 'Image generation failed.' };
  }
}

async function runBrainOrchestration({ env, message, history = [], systemPrompt = '', image = null, attachment = null, tier = 'fast', providerMode = 'auto', autoResearch = true, userId = 'owner', fetchFn = fetch }) {
  const agent = selectAgent(message);
  let contextBlock = '';
  let researchSources = [];

  try {
    const memRes = await listMemories(env, { query: message, topK: 5, userId }, fetchFn);
    if (memRes?.ok && memRes.items?.length) {
      contextBlock += '\n[Relevant Memory]\n' + memRes.items.map(m => `- (${m.category}) ${m.content}`).join('\n');
    }
  } catch (_) {}

  if (autoResearch && agent.id === 'research') {
    const lit = await searchPeerReviewedLiterature(message, fetchFn);
    if (lit?.ok && lit.sources?.length) {
      researchSources = lit.sources;
      contextBlock += '\n[Peer-Reviewed Sources]\n' + lit.sources.map((s, i) => `[${i + 1}] ${s.title} (${s.year}) ${s.url}`).join('\n');
    }
  }

  const aiRes = await routeAiCall(env, {
    message,
    history,
    systemPrompt: [agent.systemPrompt, systemPrompt, contextBlock].filter(Boolean).join('\n\n'),
    image,
    attachment,
    tier
  }, { providerMode, userId, fetchFn });

  if (!aiRes?.ok) return { ok: false, domain: agent.id, error: aiRes?.error || 'AI provider failed.' };
  return {
    ok: true,
    domain: agent.id,
    agentName: agent.name,
    reply: aiRes.text,
    modelUsed: aiRes.model,
    providerUsed: aiRes.providerUsed || 'gemini',
    fallbackUsed: Boolean(aiRes.fallbackUsed),
    usage: aiRes.usage || null,
    sources: researchSources,
    finishReason: aiRes.finishReason || 'STOP'
  };
}

// ============================================================================
// 5. MAIN WORKER ROUTER & ENTRYPOINT
// ============================================================================
const MAX_TEXT_BODY_BYTES = 128 * 1024;
const MAX_MULTIMODAL_BODY_BYTES = 6 * 1024 * 1024;
const MAX_MESSAGE_CHARS = 16000;
const MAX_SYSTEM_CHARS = 8000;
const MAX_HISTORY_TURNS = 16;

function normalizeHistory(rawHistory) {
  if (!Array.isArray(rawHistory)) return [];
  const cleaned = [];
  for (const item of rawHistory.slice(-MAX_HISTORY_TURNS)) {
    if (!item || typeof item !== 'object') continue;
    const role = item.role === 'user' ? 'user' : 'model';
    const text = String(item.text || '').trim().slice(0, 2600);
    if (!text) continue;
    if (cleaned.length === 0 && role !== 'user') continue;
    if (cleaned.length > 0 && cleaned[cleaned.length - 1].role === role) cleaned[cleaned.length - 1].text += '\n' + text;
    else cleaned.push({ role, text });
  }
  return cleaned;
}

async function handleApiRequest(request, env, fetchFn = fetch) {
  const url = new URL(request.url);
  const db = getD1(env);

  if (url.pathname === '/api/health') {
    if (request.method !== 'GET') return jsonResponse({ ok: false, error: 'Use GET.' }, 405, { Allow: 'GET' });
    const live = url.searchParams.get('live') === '1';
    const providers = await probeProviders(env, { live }, fetchFn);
    const stop = await getEmergencyStopState(env);
    return jsonResponse({
      ok: true,
      service: 'ace-gateway',
      version: 'single-file-v1',
      providers,
      emergencyStop: stop,
      agentCount: Object.keys(AGENT_REGISTRY).length,
      storage: { d1Configured: Boolean(db), binding: env?.ACE_DB ? 'ACE_DB' : (env?.ACTLEO_DB ? 'ACTLEO_DB' : (env?.DB ? 'DB' : null)), memoryCategories: MEMORY_CATEGORIES },
      auth: { tokenRequired: Boolean(String(env?.ACTLEO_ACCESS_TOKEN || env?.ACE_ACCESS_TOKEN || '').trim()) }
    }, 200);
  }

  if (url.pathname === '/api/security/emergency-stop') {
    const g = await guardRequest(request, env, { allowedMethods: ['GET', 'POST'], requireAuth: true, requireJson: request.method === 'POST' });
    if (g.errorResponse) return g.errorResponse;
    if (request.method === 'GET') return jsonResponse({ ok: true, ...(await getEmergencyStopState(env)) }, 200);
    const res = await setEmergencyStopState(env, { active: Boolean(g.payload?.active), reason: g.payload?.reason || '', actorUserId: g.identity.userId });
    await recordAudit(env, { userId: g.identity.userId, eventType: 'emergency_stop', status: res.ok ? 'ok' : 'failed', detail: `active=${res.active}` });
    return jsonResponse(res, res.ok ? 200 : 500);
  }

  if (url.pathname === '/api/security/status') {
    const g = await guardRequest(request, env, { allowedMethods: ['GET'], requireAuth: true });
    if (g.errorResponse) return g.errorResponse;
    const stop = await getEmergencyStopState(env);
    return jsonResponse({
      ok: true,
      version: 'single-file-v1',
      userId: g.identity.userId,
      authMethod: g.identity.method,
      emergencyStop: stop,
      safeguards: { serverSideIdentity: true, d1Connected: Boolean(db), workersAiConnected: Boolean(env?.AI), ssrfRedirectProtection: true, persistentEmergencyStop: stop.persistent }
    }, 200);
  }

  if (url.pathname === '/api/ai') {
    const g = await guardRequest(request, env, { allowedMethods: ['POST'], requireAuth: true, maxBytes: MAX_MULTIMODAL_BODY_BYTES, countBudget: true, blockOnEmergencyStop: true });
    if (g.errorResponse) return g.errorResponse;
    const { payload, bodyBytes, identity } = g;

    if (payload?.action === 'continue') {
      const aiRes = await routeAiCall(env, {
        message: `Continue cleanly without repeating earlier text:\n\n${String(payload?.continuationContext || '').slice(-3000)}`,
        systemPrompt: String(payload?.systemPrompt || '').trim().slice(0, MAX_SYSTEM_CHARS),
        tier: payload?.tier === 'fast' ? 'fast' : 'deep'
      }, { providerMode: ['auto', 'gemini', 'nvidia'].includes(payload?.providerMode) ? payload.providerMode : 'auto', userId: identity.userId, fetchFn });
      return jsonResponse(aiRes.ok ? { ok: true, reply: aiRes.text, modelUsed: aiRes.model, completionStatus: aiRes.finishReason || 'STOP' } : { ok: false, error: sanitizeErrorText(aiRes.error, env) }, aiRes.ok ? 200 : 502);
    }

    const message = typeof payload?.message === 'string' ? payload.message.trim() : '';
    const hasImage = Boolean(payload?.image?.base64);
    const hasAttachment = Boolean(payload?.attachment?.base64);
    if (!hasImage && !hasAttachment && bodyBytes > MAX_TEXT_BODY_BYTES) return jsonResponse({ ok: false, error: 'Text payload exceeds 128 KB.' }, 413);
    if (!message && !hasImage && !hasAttachment) return jsonResponse({ ok: false, error: 'Message, image, or attachment required.' }, 400);
    if (message.length > MAX_MESSAGE_CHARS) return jsonResponse({ ok: false, error: `Message exceeds ${MAX_MESSAGE_CHARS} chars.` }, 400);

    const orch = await runBrainOrchestration({
      env,
      message: message || 'Analyze the attached file or image.',
      history: normalizeHistory(payload?.history),
      systemPrompt: String(payload?.systemPrompt || '').trim().slice(0, MAX_SYSTEM_CHARS),
      image: hasImage ? { mime: String(payload.image.mime || 'image/jpeg').toLowerCase(), base64: payload.image.base64 } : null,
      attachment: hasAttachment ? { mime: String(payload.attachment.mime || '').toLowerCase(), base64: payload.attachment.base64 } : null,
      tier: payload?.tier === 'deep' ? 'deep' : 'fast',
      providerMode: ['auto', 'gemini', 'nvidia'].includes(payload?.providerMode) ? payload.providerMode : 'auto',
      autoResearch: payload?.autoResearch !== false,
      userId: identity.userId,
      fetchFn
    });

    await recordAudit(env, { userId: identity.userId, eventType: 'ai_brain', status: orch.ok ? 'ok' : 'failed', detail: `${orch.domain || 'err'} | ${orch.modelUsed || orch.error || ''}` });
    return jsonResponse(orch.ok ? orch : { ...orch, error: sanitizeErrorText(orch.error, env) }, orch.ok ? 200 : 502);
  }

  if (url.pathname === '/api/research') {
    const g = await guardRequest(request, env, { allowedMethods: ['POST'], requireAuth: true, countBudget: true });
    if (g.errorResponse) return g.errorResponse;
    const result = await searchPeerReviewedLiterature(g.payload?.query, fetchFn);
    return jsonResponse(result, result.ok ? 200 : 502);
  }

  if (url.pathname === '/api/memory') {
    const g = await guardRequest(request, env, { allowedMethods: ['GET', 'POST', 'PATCH', 'DELETE'], requireAuth: true });
    if (g.errorResponse) return g.errorResponse;
    const userId = g.identity.userId;
    if (request.method === 'GET') return jsonResponse(await listMemories(env, { category: url.searchParams.get('category') || '', query: url.searchParams.get('q') || '', topK: Math.min(50, Math.max(1, Number(url.searchParams.get('limit')) || 12)), userId }, fetchFn), 200);
    if (request.method === 'POST') { const res = await saveMemory(env, { ...(g.payload || {}), userId }, fetchFn); return jsonResponse(res, res.status || (res.ok ? 200 : 400)); }
    if (request.method === 'PATCH') { const res = await updateMemory(env, { ...(g.payload || {}), userId }, fetchFn); return jsonResponse(res, res.status || (res.ok ? 200 : 400)); }
    if (request.method === 'DELETE') { const res = await deleteMemory(env, url.searchParams.get('id') || '', userId); return jsonResponse(res, res.status || (res.ok ? 200 : 400)); }
  }

  if (url.pathname === '/api/memory/history') {
    const g = await guardRequest(request, env, { allowedMethods: ['GET'], requireAuth: true });
    if (g.errorResponse) return g.errorResponse;
    return jsonResponse(await getMemoryHistory(env, { id: url.searchParams.get('id') || '', userId: g.identity.userId }), 200);
  }

  if (url.pathname === '/api/memory/conflicts') {
    const g = await guardRequest(request, env, { allowedMethods: ['GET', 'POST'], requireAuth: true, requireJson: request.method === 'POST' });
    if (g.errorResponse) return g.errorResponse;
    if (request.method === 'GET') return jsonResponse(await listMemoryConflicts(env, { userId: g.identity.userId }), 200);
    const res = await resolveMemoryConflict(env, { ...(g.payload || {}), userId: g.identity.userId }, fetchFn);
    return jsonResponse(res, res.status || (res.ok ? 200 : 400));
  }

  if (url.pathname === '/api/media/generate-image') {
    const g = await guardRequest(request, env, { allowedMethods: ['POST'], requireAuth: true, countBudget: true, blockOnEmergencyStop: true });
    if (g.errorResponse) return g.errorResponse;
    const res = await generateFreeImage(env, g.payload || {});
    return jsonResponse(res, res.status || (res.ok ? 200 : 502));
  }

  if (url.pathname === '/api/autonomy/plan') {
    const g = await guardRequest(request, env, { allowedMethods: ['POST'], requireAuth: true, countBudget: true, blockOnEmergencyStop: true });
    if (g.errorResponse) return g.errorResponse;
    const obj = String(g.payload?.objective || '').trim();
    if (!obj) return jsonResponse({ ok: false, error: 'objective is required.' }, 400);
    const aiRes = await routeAiCall(env, { message: `Create a concise, numbered execution plan (max 6 steps) with verification criteria for:\nObjective: ${obj}\nContext: ${String(g.payload?.context || '').slice(0, 1000)}`, tier: 'deep' }, { userId: g.identity.userId, fetchFn });
    return jsonResponse(aiRes.ok ? { ok: true, objective: obj, plan: aiRes.text, modelUsed: aiRes.model } : { ok: false, error: sanitizeErrorText(aiRes.error, env) }, aiRes.ok ? 200 : 502);
  }

  if (url.pathname === '/api/audit') {
    const g = await guardRequest(request, env, { allowedMethods: ['GET'], requireAuth: true });
    if (g.errorResponse) return g.errorResponse;
    if (!db) return jsonResponse({ ok: true, logs: [] }, 200);
    const res = await db.prepare('SELECT id, event_type, status, detail, created_at FROM audit_logs WHERE user_id = ? ORDER BY created_at DESC LIMIT 50').bind(g.identity.userId).all();
    return jsonResponse({ ok: true, logs: res?.results || [] }, 200);
  }

  if (url.pathname === '/api/usage') {
    const g = await guardRequest(request, env, { allowedMethods: ['GET'], requireAuth: true });
    if (g.errorResponse) return g.errorResponse;
    if (!db) return jsonResponse({ ok: true, usage: [] }, 200);
    const res = await db.prepare('SELECT provider, model, prompt_tokens, output_tokens, total_tokens, latency_ms, status, created_at FROM provider_usage WHERE user_id = ? ORDER BY created_at DESC LIMIT 50').bind(g.identity.userId).all();
    return jsonResponse({ ok: true, usage: res?.results || [] }, 200);
  }

  if (url.pathname === '/api/fetch-url') {
    const g = await guardRequest(request, env, { allowedMethods: ['POST'], requireAuth: true, maxBytes: 16 * 1024 });
    if (g.errorResponse) return g.errorResponse;
    const fetched = await safeFetchUrl(g.payload?.url, fetchFn);
    if (!fetched.ok) return jsonResponse({ ok: false, error: fetched.error }, fetched.status);
    if (!fetched.response.ok) return jsonResponse({ ok: false, error: `HTTP ${fetched.response.status}` }, 502);
    const rawHtml = (await fetched.response.text()).slice(0, 180000);
    const titleMatch = rawHtml.match(/<title[^>]*>([\s\S]*?)<\/title>/i);
    const title = titleMatch ? titleMatch[1].replace(/\s+/g, ' ').trim().slice(0, 160) : new URL(fetched.finalUrl).hostname;
    const text = rawHtml.replace(/<script[\s\S]*?<\/script>/gi, ' ').replace(/<style[\s\S]*?<\/style>/gi, ' ').replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim().slice(0, 7500);
    return jsonResponse({ ok: true, url: fetched.finalUrl, title, text }, 200);
  }

  if (url.pathname === '/api/tasks') {
    const VALID_STATES = ['QUEUED', 'PLANNING', 'RUNNING', 'AWAITING_APPROVAL', 'VERIFYING', 'COMPLETED', 'PAUSED', 'FAILED', 'CANCELLED'];
    const g = await guardRequest(request, env, { allowedMethods: ['GET', 'POST', 'PATCH', 'DELETE'], requireAuth: true, maxBytes: 32 * 1024 });
    if (g.errorResponse) return g.errorResponse;
    const userId = g.identity.userId;
    if (!db) return jsonResponse({ ok: false, error: 'D1 database (ACE_DB) is not bound.' }, 503);

    if (request.method === 'GET') {
      const res = await db.prepare('SELECT * FROM tasks WHERE user_id = ? ORDER BY updated_at DESC LIMIT 100').bind(userId).all();
      return jsonResponse({ ok: true, tasks: res?.results || [], validStates: VALID_STATES }, 200);
    }
    if (request.method === 'POST') {
      const p = g.payload || {};
      const title = String(p.title || '').trim().slice(0, 140);
      if (!title) return jsonResponse({ ok: false, error: 'Task title required.' }, 400);
      const id = 'TSK-' + Date.now().toString(36).toUpperCase();
      const status = VALID_STATES.includes(p.status) ? p.status : (p.requiresApproval ? 'AWAITING_APPROVAL' : 'QUEUED');
      const now = new Date().toISOString();
      await db.prepare('INSERT INTO tasks (id, user_id, idempotency_key, title, goal, status, depends_on, requires_approval, retries, log, result, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?)').bind(id, userId, p.idempotencyKey || null, title, String(p.goal || '').slice(0, 500), status, String(p.dependsOn || '').slice(0, 120), p.requiresApproval ? 1 : 0, JSON.stringify([{ ts: now, msg: `Created in ${status}` }]), '', now, now).run();
      return jsonResponse({ ok: true, task: { id, user_id: userId, title, status, created_at: now } }, 201);
    }
    if (request.method === 'PATCH') {
      const p = g.payload || {};
      const id = String(p.id || '').trim();
      const nextStatus = String(p.status || '').trim();
      if (!id || !VALID_STATES.includes(nextStatus)) return jsonResponse({ ok: false, error: 'Valid id and status required.' }, 400);
      if (nextStatus === 'COMPLETED' && !String(p.result || '').trim()) return jsonResponse({ ok: false, error: 'Verification required: result cannot be empty.' }, 400);
      const now = new Date().toISOString();
      await db.prepare('UPDATE tasks SET status = ?, result = COALESCE(?, result), updated_at = ? WHERE id = ? AND user_id = ?').bind(nextStatus, p.result ? String(p.result).slice(0, 800) : null, now, id, userId).run();
      return jsonResponse({ ok: true, id, status: nextStatus, updated_at: now }, 200);
    }
    if (request.method === 'DELETE') {
      const id = String(url.searchParams.get('id') || '').trim();
      if (!id) return jsonResponse({ ok: false, error: 'Task id required.' }, 400);
      await db.prepare('DELETE FROM tasks WHERE id = ? AND user_id = ?').bind(id, userId).run();
      return jsonResponse({ ok: true, deleted: id }, 200);
    }
  }

  return jsonResponse({ ok: false, error: 'Unknown API endpoint.' }, 404);
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    if (url.pathname.startsWith('/api/')) return handleApiRequest(request, env);
    if (env?.ASSETS && typeof env.ASSETS.fetch === 'function') return env.ASSETS.fetch(request);
    return new Response('ACE Worker online. Configure [assets] directory = "./public" in wrangler.toml.', {
      status: 200,
      headers: { 'Content-Type': 'text/plain; charset=utf-8' }
    });
  }
};
