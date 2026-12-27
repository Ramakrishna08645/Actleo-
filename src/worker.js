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
