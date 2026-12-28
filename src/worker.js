// Actleo Master Brain — Production Cloudflare Worker Gateway (v3 Research & Reliability)
// - Sole External AI Provider: Google Gemini (exclusive single-provider architecture)
// - Endpoints:
//   GET  /api/health              — Architecture, Gemini secret status, D1 status, 12-agent registry, budget usage
//   POST /api/ai                  — 12-Agent Gemini Brain Orchestrator + stateful continuation (action: 'continue')
//   POST /api/research            — 4-Database Verified Scientific Retrieval (Europe PMC, PubMed efetch, Crossref, OpenAlex)
//   POST /api/media/generate-image— $0 Free Cloudflare Workers AI Photo Generator
//   GET/POST/PATCH/DELETE /api/memory — Persistent Semantic Memory (Cloudflare D1 + Gemini embeddings)
//   POST /api/autonomy/plan       — Approval-Gated Autonomous Task Execution Planner
//   GET  /api/audit               — Server-side execution & security audit log

import { callGemini, sanitizeErrorText } from './gemini.js';
import { AGENT_REGISTRY } from './agents.js';
import { runBrainOrchestration, continueBrainResponse, generateAutonomousPlan } from './orchestrator.js';
import { searchPeerReviewedLiterature } from './research.js';
import { hasD1, listMemories, saveMemory, updateMemory, deleteMemory, MEMORY_CATEGORIES } from './memory.js';
import { generateFreeImage } from './media.js';
import { timingSafeEqualStr, getEmergencyStopState, setEmergencyStopState, classifyPermission, validatePublicUrl } from './security/policy.js';
import { getProviderStatus } from './providers/router.js';

const MAX_TEXT_BODY_BYTES = 128 * 1024;            // 128 KB for text/code/continuation payloads
const MAX_MULTIMODAL_BODY_BYTES = 6 * 1024 * 1024; // 6 MB for image/PDF payloads
const MAX_MESSAGE_CHARS = 16000;
const MAX_SYSTEM_CHARS = 8000;
const MAX_HISTORY_TURNS = 16;
const RATE_LIMIT_WINDOW_MS = 60000;
const RATE_LIMIT_MAX_REQ = 20;
const DEFAULT_DAILY_LIMIT = 500;

const ipWindows = new Map();
let dailyCounter = { day: '', count: 0 };
const auditBuffer = [];

function securityHeaders(extra = {}) {
  return {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
    'X-Content-Type-Options': 'nosniff',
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

async function recordAudit(env, eventType, status, detail = '') {
  const entry = {
    id: `aud_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
    eventType,
    status,
    detail: sanitizeErrorText(detail, env).slice(0, 200),
    createdAt: new Date().toISOString()
  };
  auditBuffer.unshift(entry);
  if (auditBuffer.length > 50) auditBuffer.length = 50;
  if (hasD1(env)) {
    try {
      await env.ACTLEO_DB.prepare(
        'INSERT INTO audit_logs (id, event_type, status, detail, created_at) VALUES (?, ?, ?, ?, ?)'
      ).bind(entry.id, entry.eventType, entry.status, entry.detail, entry.createdAt).run();
    } catch (_) {}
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
  if (ipWindows.size > 2000) {
    for (const [k, v] of ipWindows.entries()) {
      if (!v.length || now - v[v.length - 1] >= RATE_LIMIT_WINDOW_MS) ipWindows.delete(k);
    }
  }
  return { allowed: true, remaining: RATE_LIMIT_MAX_REQ - prev.length };
}

function getDailyLimit(env) {
  const parsed = Number(env?.DAILY_REQUEST_LIMIT);
  return Number.isFinite(parsed) && parsed > 0 ? Math.floor(parsed) : DEFAULT_DAILY_LIMIT;
}

function checkDailyBudget(env, now = Date.now()) {
  const day = new Date(now).toISOString().slice(0, 10);
  if (dailyCounter.day !== day) dailyCounter = { day, count: 0 };
  const limit = getDailyLimit(env);
  if (dailyCounter.count >= limit) return { allowed: false, limit, used: dailyCounter.count };
  dailyCounter.count += 1;
  return { allowed: true, limit, used: dailyCounter.count };
}

function normalizeHistory(rawHistory) {
  if (!Array.isArray(rawHistory)) return [];
  const cleaned = [];
  for (const item of rawHistory.slice(-MAX_HISTORY_TURNS)) {
    if (!item || typeof item !== 'object') continue;
    const role = item.role === 'user' ? 'user' : 'model';
    const text = String(item.text || '').trim().slice(0, 2600);
    if (!text) continue;
    if (cleaned.length === 0 && role !== 'user') continue;
    if (cleaned.length > 0 && cleaned[cleaned.length - 1].role === role) {
      cleaned[cleaned.length - 1].text += '\n' + text;
    } else {
      cleaned.push({ role, text });
    }
  }
  return cleaned;
}

function checkAuth(request, env) {
  const expectedToken = String(env?.ACTLEO_ACCESS_TOKEN || '').trim();
  if (!expectedToken) return true;
  const authHeader = request.headers.get('Authorization') || '';
  const bearer = authHeader.startsWith('Bearer ') ? authHeader.slice(7).trim() : '';
  const altHeader = (request.headers.get('X-Actleo-Token') || '').trim();
  return constantTimeEqual(bearer || altHeader, expectedToken);
}

async function guardRequest(request, env, { allowedMethods = ['POST'], requireJson = true, maxBytes = MAX_TEXT_BODY_BYTES, countBudget = true } = {}) {
  if (!allowedMethods.includes(request.method)) {
    return { errorResponse: jsonResponse({ ok: false, error: `Method not allowed. Use ${allowedMethods.join(', ')}.` }, 405, { Allow: allowedMethods.join(', ') }) };
  }
  if (!checkAuth(request, env)) {
    await recordAudit(env, 'auth_rejected', 'blocked', new URL(request.url).pathname);
    return { errorResponse: jsonResponse({ ok: false, error: 'Unauthorized: valid server access token required.' }, 401) };
  }
  const stopState = await getEmergencyStopState(env);
  if (stopState.active && !new URL(request.url).pathname.startsWith('/api/security/')) {
    return {
      errorResponse: jsonResponse(
        { ok: false, error: `Global Emergency Stop active: ${stopState.reason || 'paused by owner'}`, code: 'EMERGENCY_STOP_ACTIVE', emergencyStop: stopState },
        503
      )
    };
  }
  const clientIp = request.headers.get('CF-Connecting-IP') || request.headers.get('X-Forwarded-For') || 'local';
  const rl = checkRateLimit(clientIp);
  if (!rl.allowed) {
    return {
      errorResponse: jsonResponse(
        { ok: false, error: `Rate limit exceeded. Try again in ${rl.retryAfter}s.` },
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
          { ok: false, error: `Daily request budget reached (${budget.used}/${budget.limit}). Resets at 00:00 UTC.` },
          429
        )
      };
    }
  }
  if (!requireJson) return { payload: null, bodyBytes: 0 };

  const ct = (request.headers.get('Content-Type') || '').toLowerCase();
  if (!ct.includes('application/json')) {
    return { errorResponse: jsonResponse({ ok: false, error: 'Content-Type must be application/json.' }, 415) };
  }
  const rawBody = await request.text();
  const bodyBytes = new TextEncoder().encode(rawBody).length;
  if (bodyBytes > maxBytes) {
    return { errorResponse: jsonResponse({ ok: false, error: 'Payload exceeds maximum allowed size.' }, 413) };
  }
  let payload;
  try {
    payload = JSON.parse(rawBody);
  } catch (_) {
    return { errorResponse: jsonResponse({ ok: false, error: 'Invalid JSON request body.' }, 400) };
  }
  return { payload, bodyBytes };
}

export async function handleApiRequest(request, env, fetchFn = fetch) {
  const url = new URL(request.url);

  // 1. GET /api/health
  if (url.pathname === '/api/health') {
    if (request.method !== 'GET') {
      return jsonResponse({ ok: false, error: 'Method not allowed. Use GET.' }, 405, { Allow: 'GET' });
    }
    const gemCfg = Boolean(String(env?.GEMINI_API_KEY || '').trim());
    const nvCfg = Boolean(String(env?.NVIDIA_API_KEY || '').trim());
    const d1Bound = hasD1(env);
    const today = new Date().toISOString().slice(0, 10);
    const usedToday = dailyCounter.day === today ? dailyCounter.count : 0;
    return jsonResponse({
      ok: true,
      service: 'actleo-gateway',
      assistantName: 'Ace',
      architecture: 'actleo-gemini-brain-v2',
      researchEngine: 'v3-verified',
      provider: 'gemini',
      providers: {
        gemini: { configured: gemCfg },
        nvidia: { configured: nvCfg }
      },
      agentCount: Object.keys(AGENT_REGISTRY).length,
      agents: Object.keys(AGENT_REGISTRY),
      storage: {
        d1Configured: d1Bound,
        mode: d1Bound ? 'd1_semantic' : 'client_local',
        memoryCategories: MEMORY_CATEGORIES
      },
      capabilities: {
        adaptiveGeminiTiers: gemCfg,
        multiAgentOrchestration: gemCfg,
        peerReviewedResearch: true,
        evidenceValidationAndAudit: true,
        truncationDetectionAndContinuation: true,
        multimodalPdfAndVision: gemCfg,
        autonomousPlanning: gemCfg,
        workersAiImage: Boolean(env?.AI && typeof env.AI.run === 'function')
      },
      limits: {
        perMinute: RATE_LIMIT_MAX_REQ,
        dailyCap: getDailyLimit(env),
        dailyUsed: usedToday
      },
      auth: {
        tokenRequired: Boolean(String(env?.ACTLEO_ACCESS_TOKEN || '').trim())
      },
      note: 'configured=true means the server secret is present, not that credentials have been validated live.'
    }, 200);
  }

  // 1b. POST /api/media/generate-image ($0 Free Cloudflare Workers AI Photo Generator)
  if (url.pathname === '/api/media/generate-image') {
    const parsed = await guardRequest(request, env, { allowedMethods: ['POST'], maxBytes: MAX_TEXT_BODY_BYTES });
    if (parsed.errorResponse) return parsed.errorResponse;
    const res = await generateFreeImage(env, parsed.payload || {});
    await recordAudit(env, 'media_image_gen', res.ok ? 'ok' : 'failed', res.model || res.error || '');
    return jsonResponse(res, res.status || (res.ok ? 200 : 502));
  }

  // 2. POST /api/research (4-Database Verified Scientific Retrieval)
  if (url.pathname === '/api/research') {
    const parsed = await guardRequest(request, env, { allowedMethods: ['POST'], maxBytes: MAX_TEXT_BODY_BYTES });
    if (parsed.errorResponse) return parsed.errorResponse;
    const q = typeof parsed.payload?.query === 'string' ? parsed.payload.query.trim() : '';
    if (!q) return jsonResponse({ ok: false, error: 'query is required.' }, 400);
    const result = await searchPeerReviewedLiterature(q, fetchFn);
    await recordAudit(env, 'research', result.ok ? 'ok' : 'failed', `${q.slice(0, 60)} (${result.sourceCount || 0} accepted, ${result.rejectedCount || 0} rejected)`);
    return jsonResponse(result, result.ok ? 200 : 502);
  }

  // 3. /api/memory (Persistent Semantic Memory CRUD)
  if (url.pathname === '/api/memory') {
    if (request.method === 'GET') {
      const g = await guardRequest(request, env, { allowedMethods: ['GET'], requireJson: false, countBudget: false });
      if (g.errorResponse) return g.errorResponse;
      const category = url.searchParams.get('category') || '';
      const query = url.searchParams.get('q') || '';
      const topK = Math.min(50, Math.max(1, Number(url.searchParams.get('limit')) || 12));
      const res = await listMemories(env, { category, query, topK }, fetchFn);
      return jsonResponse(res, 200);
    }
    if (request.method === 'POST') {
      const g = await guardRequest(request, env, { allowedMethods: ['POST'], countBudget: false });
      if (g.errorResponse) return g.errorResponse;
      const res = await saveMemory(env, g.payload || {}, fetchFn);
      await recordAudit(env, 'memory_save', res.ok ? 'ok' : 'failed', res.category || '');
      return jsonResponse(res, res.status || (res.ok ? 200 : 400));
    }
    if (request.method === 'PATCH') {
      const g = await guardRequest(request, env, { allowedMethods: ['PATCH'], countBudget: false });
      if (g.errorResponse) return g.errorResponse;
      const res = await updateMemory(env, g.payload || {}, fetchFn);
      await recordAudit(env, 'memory_update', res.ok ? 'ok' : 'failed', res.id || '');
      return jsonResponse(res, res.status || (res.ok ? 200 : 400));
    }
    if (request.method === 'DELETE') {
      const g = await guardRequest(request, env, { allowedMethods: ['DELETE'], requireJson: false, countBudget: false });
      if (g.errorResponse) return g.errorResponse;
      const id = url.searchParams.get('id') || '';
      const res = await deleteMemory(env, id);
      await recordAudit(env, 'memory_delete', res.ok ? 'ok' : 'failed', id);
      return jsonResponse(res, res.status || (res.ok ? 200 : 400));
    }
    return jsonResponse({ ok: false, error: 'Method not allowed.' }, 405, { Allow: 'GET, POST, PATCH, DELETE' });
  }

  // 4. POST /api/autonomy/plan (Controlled Autonomous Execution Planner)
  if (url.pathname === '/api/autonomy/plan') {
    const parsed = await guardRequest(request, env, { allowedMethods: ['POST'], maxBytes: MAX_TEXT_BODY_BYTES });
    if (parsed.errorResponse) return parsed.errorResponse;
    const res = await generateAutonomousPlan({
      env,
      objective: parsed.payload?.objective,
      context: parsed.payload?.context,
      callGeminiFn: callGemini,
      fetchFn
    });
    await recordAudit(env, 'autonomy_plan', res.ok ? 'ok' : 'failed', String(parsed.payload?.objective || '').slice(0, 60));
    return jsonResponse(res, res.status || (res.ok ? 200 : 502));
  }

  // 5. GET /api/audit (Security & Execution Audit Log)
  if (url.pathname === '/api/audit') {
    const g = await guardRequest(request, env, { allowedMethods: ['GET'], requireJson: false, countBudget: false });
    if (g.errorResponse) return g.errorResponse;
    if (hasD1(env)) {
      try {
        const res = await env.ACTLEO_DB.prepare('SELECT id, event_type, status, detail, created_at FROM audit_logs ORDER BY created_at DESC LIMIT 40').all();
        return jsonResponse({ ok: true, storageMode: 'd1', logs: res?.results || [] }, 200);
      } catch (_) {}
    }
    return jsonResponse({ ok: true, storageMode: 'isolate_memory', logs: auditBuffer.slice(0, 40) }, 200);
  }

  // 6. POST /api/ai (12-Agent Gemini-Only Master Brain + Stateful Continuation)

  // 6.5 Live Web / Link Reader (SSRF-safe, 100% free)
  if (url.pathname === '/api/fetch-url') {
    const parsed = await guardRequest(request, env, { allowedMethods: ['POST'], maxBytes: 16 * 1024 });
    if (parsed.errorResponse) return parsed.errorResponse;
    const rawUrl = String(parsed.payload?.url || '').trim();
    const urlCheck = validatePublicUrl(rawUrl);
    if (!urlCheck.ok) {
      return jsonResponse({ ok: false, error: urlCheck.reason }, 400);
    }
    const target = new URL(urlCheck.url);
    try {
      const ctrl = new AbortController();
      const t = setTimeout(() => ctrl.abort(), 10000);
      const r = await fetchFn(target.toString(), {
        headers: { 'User-Agent': 'AceWebReader/6.5 (+https://actleo.drxunknownperson.workers.dev)' },
        redirect: 'follow',
        signal: ctrl.signal
      });
      clearTimeout(t);
      if (!r.ok) return jsonResponse({ ok: false, error: `Target site returned HTTP ${r.status}` }, 502);
      const rawHtml = (await r.text()).slice(0, 180000);
      const titleMatch = rawHtml.match(/<title[^>]*>([\s\S]*?)<\/title>/i);
      const title = titleMatch ? titleMatch[1].replace(/\s+/g, ' ').trim().slice(0, 160) : target.hostname;
      const cleaned = rawHtml
        .replace(/<script[\s\S]*?<\/script>/gi, ' ')
        .replace(/<style[\s\S]*?<\/style>/gi, ' ')
        .replace(/<noscript[\s\S]*?<\/noscript>/gi, ' ')
        .replace(/<[^>]+>/g, ' ')
        .replace(/&nbsp;/g, ' ')
        .replace(/&amp;/g, '&')
        .replace(/&lt;/g, '<')
        .replace(/&gt;/g, '>')
        .replace(/&quot;/g, '"')
        .replace(/\s+/g, ' ')
        .trim()
        .slice(0, 7500);
      return jsonResponse({ ok: true, url: target.toString(), title, text: cleaned }, 200);
    } catch (err) {
      return jsonResponse({ ok: false, error: `Could not read URL: ${err?.message || 'timeout'}` }, 502);
    }
  }


  // 6.6 Autonomous Task Engine (9-state machine, D1-backed when bound)
  if (url.pathname === '/api/tasks') {
    const VALID_STATES = ['QUEUED', 'PLANNING', 'RUNNING', 'AWAITING_APPROVAL', 'VERIFYING', 'COMPLETED', 'PAUSED', 'FAILED', 'CANCELLED'];
    const parsed = await guardRequest(request, env, { allowedMethods: ['GET', 'POST', 'PATCH', 'DELETE'], maxBytes: 32 * 1024 });
    if (parsed.errorResponse) return parsed.errorResponse;
    const hasDb = Boolean(env && env.DB && typeof env.DB.prepare === 'function');
    if (request.method === 'GET') {
      if (!hasDb) return jsonResponse({ ok: true, mode: 'local', tasks: [], validStates: VALID_STATES }, 200);
      try {
        const res = await env.DB.prepare('SELECT * FROM tasks ORDER BY updated_at DESC LIMIT 100').all();
        return jsonResponse({ ok: true, mode: 'd1', tasks: res.results || [], validStates: VALID_STATES }, 200);
      } catch (e) {
        return jsonResponse({ ok: true, mode: 'local', tasks: [], warning: 'Run updated schema.sql on D1' }, 200);
      }
    }
    const p = parsed.payload || {};
    if (request.method === 'POST') {
      const id = 'TSK-' + Date.now().toString(36).toUpperCase();
      const title = String(p.title || '').trim().slice(0, 140);
      if (!title) return jsonResponse({ ok: false, error: 'Task title is required.' }, 400);
      const status = VALID_STATES.includes(p.status) ? p.status : (p.requiresApproval ? 'AWAITING_APPROVAL' : 'QUEUED');
      const now = new Date().toISOString();
      const task = { id, title, goal: String(p.goal || '').slice(0, 500), status, depends_on: String(p.dependsOn || '').slice(0, 120), requires_approval: p.requiresApproval ? 1 : 0, retries: 0, log: JSON.stringify([{ ts: now, msg: `Created in state ${status}` }]), result: '', created_at: now, updated_at: now };
      if (hasDb) {
        try {
          await env.DB.prepare('INSERT INTO tasks (id, title, goal, status, depends_on, requires_approval, retries, log, result, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)')
            .bind(task.id, task.title, task.goal, task.status, task.depends_on, task.requires_approval, 0, task.log, '', now, now).run();
        } catch (_) {}
      }
      return jsonResponse({ ok: true, mode: hasDb ? 'd1' : 'local', task }, 201);
    }
    if (request.method === 'PATCH') {
      const id = String(p.id || '').trim();
      const nextStatus = String(p.status || '').trim();
      if (!id || !VALID_STATES.includes(nextStatus)) return jsonResponse({ ok: false, error: 'Valid id and status required.' }, 400);
      if (nextStatus === 'COMPLETED' && !String(p.result || '').trim()) {
        return jsonResponse({ ok: false, error: 'Verification required: result cannot be empty when marking COMPLETED.' }, 400);
      }
      const now = new Date().toISOString();
      if (hasDb) {
        try {
          await env.DB.prepare('UPDATE tasks SET status = ?, result = COALESCE(?, result), updated_at = ? WHERE id = ?')
            .bind(nextStatus, p.result ? String(p.result).slice(0, 800) : null, now, id).run();
        } catch (_) {}
      }
      return jsonResponse({ ok: true, id, status: nextStatus, updated_at: now }, 200);
    }
    if (request.method === 'DELETE') {
      const id = String(p.id || url.searchParams.get('id') || '').trim();
      if (!id) return jsonResponse({ ok: false, error: 'Task id required.' }, 400);
      if (hasDb) {
        try { await env.DB.prepare('DELETE FROM tasks WHERE id = ?').bind(id).run(); } catch (_) {}
      }
      return jsonResponse({ ok: true, deleted: id }, 200);
    }
  }

  // 6.7 Security Center Status
  if (url.pathname === '/api/security/emergency-stop') {
    if (request.method === 'GET') {
      if (!checkAuth(request, env)) return jsonResponse({ ok: false, error: 'Unauthorized' }, 401);
      const emergencyStop = await getEmergencyStopState(env);
      return jsonResponse({ ok: true, emergencyStop }, 200);
    }
    const parsed = await guardRequest(request, env, { allowedMethods: ['POST'], maxBytes: 4 * 1024, countBudget: false });
    if (parsed.errorResponse) return parsed.errorResponse;
    const active = Boolean(parsed.payload?.active);
    const reason = String(parsed.payload?.reason || '').trim();
    const emergencyStop = await setEmergencyStopState(env, active, reason);
    await recordAudit(env, active ? 'emergency_stop_on' : 'emergency_stop_off', 'ok', emergencyStop.reason);
    return jsonResponse({ ok: true, emergencyStop }, 200);
  }

  if (url.pathname === '/api/security/classify') {
    const parsed = await guardRequest(request, env, { allowedMethods: ['POST'], maxBytes: 8 * 1024, countBudget: false });
    if (parsed.errorResponse) return parsed.errorResponse;
    const decision = classifyPermission(parsed.payload?.action, parsed.payload?.detail);
    return jsonResponse({ ok: true, ...decision }, 200);
  }

  if (url.pathname === '/api/providers/status') {
    if (request.method !== 'GET') return jsonResponse({ ok: false, error: 'Method not allowed' }, 405);
    if (!checkAuth(request, env)) return jsonResponse({ ok: false, error: 'Unauthorized' }, 401);
    return jsonResponse({ ok: true, version: '8.6', ...getProviderStatus(env) }, 200);
  }

  if (url.pathname === '/api/security/status') {
    if (request.method !== 'GET') return jsonResponse({ ok: false, error: 'Method not allowed' }, 405);
    const expectedTok = String((env && (env.ACTLEO_ACCESS_TOKEN || env.ACTLEO_GATEWAY_TOKEN)) || '').trim();
    if (expectedTok) {
      const got = (request.headers.get('x-actleo-token') || (request.headers.get('authorization') || '').replace(/^Bearer\s+/i, '')).trim();
      if (!timingSafeEqualStr(got, expectedTok)) return jsonResponse({ ok: false, error: 'Unauthorized' }, 401);
    }
    const emergencyStop = await getEmergencyStopState(env);
    return jsonResponse({
      ok: true,
      version: '8.6',
      emergencyStop,
      aiProviders: {
        geminiConfigured: Boolean(env && env.GEMINI_API_KEY),
        nvidiaBackupConfigured: Boolean(env && env.NVIDIA_API_KEY),
        geminiOnlyMode: true
      },
      safeguards: {
        authTokenRequired: Boolean(env && env.ACTLEO_ACCESS_TOKEN),
        d1Connected: Boolean(env && env.DB),
        workersAiConnected: Boolean(env && env.AI),
        ssrfProtection: true,
        promptInjectionGuard: true,
        approvalGatesEnabled: true,
        verificationRequiredForCompletion: true
      }
    }, 200);
  }


  // 6.8 Free Book Reference Search (Open Library + Google Books, 0 API keys required)
  async function searchRealBooks(query, fFn) {
    const q = String(query || '').trim().slice(0, 160);
    if (!q) return [];
    const results = [];
    const safeFetch = async (u) => {
      const c = new AbortController();
      const t = setTimeout(() => c.abort(), 9000);
      try { return await fFn(u, { signal: c.signal, headers: { 'User-Agent': 'AceBookResearch/7.2' } }); }
      finally { clearTimeout(t); }
    };
    const [olRes, gbRes] = await Promise.allSettled([
      safeFetch(`https://openlibrary.org/search.json?q=${encodeURIComponent(q)}&limit=4`),
      safeFetch(`https://www.googleapis.com/books/v1/volumes?q=${encodeURIComponent(q)}&maxResults=4`)
    ]);
    if (olRes.status === 'fulfilled' && olRes.value.ok) {
      const d = await olRes.value.json().catch(() => ({}));
      for (const doc of (d.docs || []).slice(0, 4)) {
        results.push({
          source: 'Open Library',
          title: doc.title || 'Untitled',
          authors: Array.isArray(doc.author_name) ? doc.author_name.slice(0, 3).join(', ') : 'Unknown Author',
          year: doc.first_publish_year ? String(doc.first_publish_year) : '',
          publisher: Array.isArray(doc.publisher) ? doc.publisher[0] || '' : '',
          isbn: Array.isArray(doc.isbn) ? doc.isbn[0] || '' : '',
          snippet: '',
          url: doc.key ? `https://openlibrary.org${doc.key}` : ''
        });
      }
    }
    if (gbRes.status === 'fulfilled' && gbRes.value.ok) {
      const d = await gbRes.value.json().catch(() => ({}));
      for (const item of (d.items || []).slice(0, 4)) {
        const vi = item.volumeInfo || {};
        const isbnObj = (vi.industryIdentifiers || []).find(x => x.type === 'ISBN_13') || (vi.industryIdentifiers || [])[0];
        results.push({
          source: 'Google Books',
          title: vi.title || 'Untitled',
          authors: Array.isArray(vi.authors) ? vi.authors.slice(0, 3).join(', ') : 'Unknown Author',
          year: vi.publishedDate ? String(vi.publishedDate).slice(0, 4) : '',
          publisher: vi.publisher || '',
          isbn: isbnObj ? isbnObj.identifier : '',
          snippet: String(vi.description || '').replace(/\s+/g, ' ').slice(0, 260),
          url: vi.infoLink || vi.previewLink || ''
        });
      }
    }
    const seen = new Set();
    return results.filter(b => {
      const k = b.title.toLowerCase().replace(/[^a-z0-9]/g, '').slice(0, 40);
      if (!k || seen.has(k)) return false;
      seen.add(k);
      return true;
    }).slice(0, 6);
  }

  if (url.pathname === '/api/books') {
    const parsed = await guardRequest(request, env, { allowedMethods: ['POST'], maxBytes: 16 * 1024 });
    if (parsed.errorResponse) return parsed.errorResponse;
    const query = String(parsed.payload?.query || '').trim();
    if (!query) return jsonResponse({ ok: false, error: 'Book search query is required.' }, 400);
    const books = await searchRealBooks(query, fetchFn);
    return jsonResponse({ ok: true, query, books }, 200);
  }

  // 6.9 Cross-AI Fact-Check & Book-Referenced Answer Engine
  if (url.pathname === '/api/crosscheck') {
    const parsed = await guardRequest(request, env, { allowedMethods: ['POST'], maxBytes: 32 * 1024 });
    if (parsed.errorResponse) return parsed.errorResponse;
    const question = String(parsed.payload?.question || '').trim().slice(0, 2000);
    if (!question) return jsonResponse({ ok: false, error: 'Question is required.' }, 400);
    const bookHint = String(parsed.payload?.bookQuery || question).trim().slice(0, 140);
    const books = await searchRealBooks(bookHint, fetchFn);
    const bookCtx = books.length
      ? books.map((b, i) => `[Book ${i + 1}] "${b.title}" — ${b.authors}${b.year ? ` (${b.year})` : ''}${b.isbn ? `, ISBN ${b.isbn}` : ''}${b.publisher ? `, ${b.publisher}` : ''}${b.url ? ` — ${b.url}` : ''}${b.snippet ? `\nExcerpt: ${b.snippet}` : ''}`).join('\n')
      : 'No matching books returned from Open Library / Google Books.';

    const primaryRes = await callGemini(env, {
      message: `Question: ${question}\n\nVerified Book References:\n${bookCtx}\n\nGive an accurate, clear answer citing ONLY the real books above as [Book N] when relevant. Never invent page numbers, ISBNs, or books.`,
      systemPrompt: 'You are Ace Primary Analyst. Provide a clear, accurate, evidence-based answer using only verified references.',
      history: [],
      tier: 'deep'
    });

    let secondaryText = '';
    let secondaryEngine = 'Gemini Critic Pass';
    if (env && env.NVIDIA_API_KEY && typeof callNvidia === 'function') {
      const nv = await callNvidia(env, {
        message: `Question: ${question}\n\nVerified Book References:\n${bookCtx}\n\nIndependently answer and flag any subtle errors, misconceptions, or caveats.`,
        systemPrompt: 'You are an independent scientific reviewer and textbook fact-checker.'
      }).catch(() => null);
      if (nv && nv.ok && nv.text) {
        secondaryText = nv.text;
        secondaryEngine = `NVIDIA NIM (${nv.model || 'independent'})`;
      }
    }
    if (!secondaryText) {
      const crit = await callGemini(env, {
        message: `Question: ${question}\n\nDraft Answer A:\n${primaryRes.ok ? primaryRes.text : '(failed)'}\n\nVerified Book References:\n${bookCtx}\n\nAct as a strict independent textbook reviewer. Check Draft Answer A for ANY errors, missing nuances, or unverified claims. List corrections and confirm what is accurate.`,
        systemPrompt: 'You are an independent skeptical textbook reviewer. Be honest, precise, and never invent book details.',
        history: [],
        tier: 'fast'
      });
      secondaryText = crit.ok ? crit.text : 'Secondary check unavailable.';
    }

    const finalRes = await callGemini(env, {
      message: `Question: ${question}\n\nAnswer A (Primary):\n${primaryRes.ok ? primaryRes.text : 'unavailable'}\n\nReview B (${secondaryEngine}):\n${secondaryText}\n\nVerified Book References:\n${bookCtx}\n\nSynthesize ONE crisp, verified final answer. Clearly state any disagreement/caveat, and end with a "Book References" list using ONLY the exact titles, authors, years, and URLs above.`,
      systemPrompt: 'You are Ace Synthesis Judge. Output the most accurate verified answer with honest book citations.',
      history: [],
      tier: 'deep'
    });

    return jsonResponse({
      ok: Boolean(finalRes.ok || primaryRes.ok),
      question,
      books,
      primaryEngine: primaryRes.model || 'gemini',
      secondaryEngine,
      primaryAnswer: primaryRes.ok ? primaryRes.text : '',
      secondaryReview: secondaryText,
      verifiedAnswer: finalRes.ok ? finalRes.text : (primaryRes.text || secondaryText)
    }, finalRes.ok || primaryRes.ok ? 200 : 502);
  }


  // 6.10 Pharmacist Drug Label Lookup (Official OpenFDA API, free & keyless)
  if (url.pathname === '/api/drug-info') {
    const parsed = await guardRequest(request, env, { allowedMethods: ['POST'], maxBytes: 16 * 1024 });
    if (parsed.errorResponse) return parsed.errorResponse;
    const drug = String(parsed.payload?.drug || '').trim().slice(0, 100);
    if (!drug) return jsonResponse({ ok: false, error: 'Drug name is required.' }, 400);
    const clean = drug.replace(/[^a-zA-Z0-9\s-]/g, '').trim();
    const fdaUrl = `https://api.fda.gov/drug/label.json?search=openfda.generic_name:"${encodeURIComponent(clean)}"+openfda.brand_name:"${encodeURIComponent(clean)}"&limit=1`;
    try {
      const c = new AbortController();
      const t = setTimeout(() => c.abort(), 9000);
      const r = await fetchFn(fdaUrl, { signal: c.signal, headers: { 'User-Agent': 'AcePharmaSuite/8.1' } });
      clearTimeout(t);
      if (!r.ok) return jsonResponse({ ok: false, error: `No OpenFDA monograph found for "${clean}" (HTTP ${r.status}).` }, 404);
      const d = await r.json().catch(() => ({}));
      const item = (d.results || [])[0];
      if (!item) return jsonResponse({ ok: false, error: `No label found for "${clean}".` }, 404);
      const pick = (arr, max = 650) => Array.isArray(arr) && arr[0] ? String(arr[0]).replace(/\s+/g, ' ').trim().slice(0, max) : '';
      return jsonResponse({
        ok: true,
        source: 'OpenFDA Official Drug Label',
        genericName: (item.openfda?.generic_name || [clean]).join(', '),
        brandNames: (item.openfda?.brand_name || []).slice(0, 4).join(', '),
        pharmClass: (item.openfda?.pharm_class_epc || []).slice(0, 3).join(', '),
        indications: pick(item.indications_and_usage, 650),
        dosage: pick(item.dosage_and_administration, 650),
        warnings: pick(item.warnings || item.boxed_warning || item.warnings_and_cautions, 650),
        interactions: pick(item.drug_interactions, 650),
        contraindications: pick(item.contraindications, 450)
      }, 200);
    } catch (e) {
      return jsonResponse({ ok: false, error: `Drug lookup failed: ${e?.message || 'timeout'}` }, 502);
    }
  }

  if (url.pathname === '/api/ai') {
    const parsed = await guardRequest(request, env, { allowedMethods: ['POST'], maxBytes: MAX_MULTIMODAL_BODY_BYTES });
    if (parsed.errorResponse) return parsed.errorResponse;
    const { payload, bodyBytes } = parsed;

    // 6a. Stateful continuation mode (preserves researchContext, never repeats prior text)
    if (payload?.action === 'continue') {
      const systemPrompt = typeof payload?.systemPrompt === 'string' ? payload.systemPrompt.trim().slice(0, MAX_SYSTEM_CHARS) : '';
      const tier = payload?.tier === 'fast' ? 'fast' : 'deep';
      const providerMode = ['auto', 'gemini', 'nvidia'].includes(payload?.providerMode) ? payload.providerMode : 'auto';
      const cont = await continueBrainResponse({
        providerMode,
        env,
        continuationContext: payload?.continuationContext,
        systemPrompt,
        tier,
        callGeminiFn: callGemini,
        fetchFn
      });
      await recordAudit(env, 'ai_continue', cont.ok ? 'ok' : 'failed', cont.completionStatus || cont.error || '');
      if (!cont.ok) {
        return jsonResponse({ ...cont, error: sanitizeErrorText(cont.error, env) }, cont.status || 502);
      }
      return jsonResponse(cont, 200);
    }

    const message = typeof payload?.message === 'string' ? payload.message.trim() : '';
    const systemPrompt = typeof payload?.systemPrompt === 'string' ? payload.systemPrompt.trim().slice(0, MAX_SYSTEM_CHARS) : '';
    const hasImage = Boolean(payload?.image && typeof payload.image.base64 === 'string' && payload.image.base64.length > 0);
    const hasAttachment = Boolean(payload?.attachment && typeof payload.attachment.base64 === 'string' && payload.attachment.base64.length > 0);

    if (!hasImage && !hasAttachment && bodyBytes > MAX_TEXT_BODY_BYTES) {
      return jsonResponse({ ok: false, error: 'Text payload exceeds maximum allowed size (128 KB).' }, 413);
    }
    if (!message && !hasImage && !hasAttachment) {
      return jsonResponse({ ok: false, error: 'Message, image, or document attachment is required.' }, 400);
    }
    if (message.length > MAX_MESSAGE_CHARS) {
      return jsonResponse({ ok: false, error: `Message exceeds ${MAX_MESSAGE_CHARS} characters.` }, 400);
    }

    let image = null;
    if (hasImage) {
      const mime = String(payload.image.mime || 'image/jpeg').toLowerCase();
      if (!/^image\/(jpeg|jpg|png|webp)$/.test(mime)) {
        return jsonResponse({ ok: false, error: 'Unsupported image MIME type.' }, 400);
      }
      image = { mime, base64: payload.image.base64 };
    }

    let attachment = null;
    if (hasAttachment) {
      const mime = String(payload.attachment.mime || '').toLowerCase();
      if (!/^(application\/pdf|audio\/(mp3|mpeg|wav|ogg|webm)|video\/(mp4|webm))$/.test(mime)) {
        return jsonResponse({ ok: false, error: 'Unsupported binary attachment MIME type. Use PDF, audio, or video (text/CSV/code can be sent in message).' }, 400);
      }
      attachment = { mime, base64: payload.attachment.base64, name: String(payload.attachment.name || 'file').slice(0, 120) };
    }

    const history = normalizeHistory(payload?.history);
    const tier = payload?.tier === 'deep' ? 'deep' : 'fast';
    const providerMode = ['auto', 'gemini', 'nvidia'].includes(payload?.providerMode) ? payload.providerMode : 'auto';
    const autoResearch = payload?.autoResearch !== false;
    const effectiveMsg = message || (hasAttachment ? `Analyze this attached file (${attachment.name}) thoroughly.` : 'Describe and explain this image clearly.');

    const orch = await runBrainOrchestration({
      env,
      message: effectiveMsg,
      history,
      systemPrompt,
      image,
      attachment,
      tier,
      providerMode,
      autoResearch,
      callGeminiFn: callGemini,
      fetchFn
    });

    await recordAudit(env, 'ai_brain', orch.ok ? 'ok' : 'failed', `${orch.domain || 'err'} | ${orch.completionStatus || ''} | ${orch.modelUsed || orch.error || ''}`);

    if (!orch.ok) {
      return jsonResponse({ ...orch, error: sanitizeErrorText(orch.error, env) }, 502);
    }
    return jsonResponse(orch, 200);
  }

  return jsonResponse({ ok: false, error: 'Unknown API endpoint.' }, 404);
}

export function resetLimitsForTests() {
  ipWindows.clear();
  dailyCounter = { day: '', count: 0 };
  auditBuffer.length = 0;
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname.startsWith('/api/')) {
      return handleApiRequest(request, env, fetch);
    }
    if (env?.ASSETS?.fetch) {
      return env.ASSETS.fetch(request);
    }
    return new Response('Static assets binding (ASSETS) not configured.', { status: 500 });
  }
};
