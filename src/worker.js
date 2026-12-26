// Actleo Secure Backend Gateway (Phases 1–3)
// - Keeps Gemini & OpenAI API keys strictly in Cloudflare Worker secrets
// - Runs Dual-AI Independent Orchestration + Synthesis Review (/api/ai)
// - Runs Server-Side Peer-Reviewed Scientific Retrieval (/api/research)
// - Enforces validation, payload caps, timeouts, rate limiting, and optional Bearer auth

import { runDualOrchestration } from './orchestrator.js';
import { searchPeerReviewedLiterature } from './research.js';

const MAX_TEXT_BODY_BYTES = 64 * 1024;         // 64 KB for text requests
const MAX_VISION_BODY_BYTES = 6 * 1024 * 1024; // 6 MB for image requests
const MAX_MESSAGE_CHARS = 8000;
const MAX_SYSTEM_CHARS = 8000;
const MAX_HISTORY_TURNS = 16;
const PROVIDER_TIMEOUT_MS = 22000;
const RATE_LIMIT_WINDOW_MS = 60000;
const RATE_LIMIT_MAX_REQ = 20;

const ipWindows = new Map();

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

function sanitizeErrorText(msg, env) {
  let out = String(msg || 'Provider request failed');
  for (const secret of [env?.GEMINI_API_KEY, env?.OPENAI_API_KEY, env?.ACTLEO_ACCESS_TOKEN]) {
    if (secret && typeof secret === 'string' && secret.length > 4) {
      out = out.split(secret).join('[REDACTED]');
    }
  }
  return out.slice(0, 260);
}

function normalizeHistory(rawHistory) {
  if (!Array.isArray(rawHistory)) return [];
  const cleaned = [];
  for (const item of rawHistory.slice(-MAX_HISTORY_TURNS)) {
    if (!item || typeof item !== 'object') continue;
    const role = item.role === 'user' ? 'user' : 'model';
    const text = String(item.text || '').trim().slice(0, 1200);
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

async function fetchWithTimeout(url, options, timeoutMs = PROVIDER_TIMEOUT_MS, fetchFn = fetch) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    return await fetchFn(url, { ...options, signal: ctrl.signal });
  } finally {
    clearTimeout(timer);
  }
}

async function callGemini(env, { message, history, systemPrompt, image }, fetchFn = fetch) {
  const apiKey = String(env?.GEMINI_API_KEY || '').trim();
  if (!apiKey) return { ok: false, error: 'Gemini secret (GEMINI_API_KEY) is not configured on the server.' };

  const contents = history.map(h => ({ role: h.role, parts: [{ text: h.text }] }));
  if (contents.length > 0 && contents[contents.length - 1].role === 'user') contents.pop();
  const userParts = [{ text: message }];
  if (image && image.base64 && image.mime) {
    userParts.push({ inline_data: { mime_type: image.mime, data: image.base64 } });
  }
  contents.push({ role: 'user', parts: userParts });

  const models = ['gemini-3.5-flash-lite', 'gemini-3.5-flash', 'gemini-2.5-flash-lite'];

  let firstError = '';
  for (const model of models) {
    try {
      const r = await fetchWithTimeout(
        `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent?key=${encodeURIComponent(apiKey)}`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            ...(systemPrompt ? { system_instruction: { parts: [{ text: systemPrompt }] } } : {}),
            contents
          })
        },
        PROVIDER_TIMEOUT_MS,
        fetchFn
      );
      const data = await r.json().catch(() => ({}));
      if (!r.ok) {
        const err = sanitizeErrorText(data?.error?.message || `HTTP ${r.status}`, env);
        if (!firstError || (r.status !== 404 && /not found/i.test(firstError))) {
          firstError = `${model} (${r.status}): ${err}`;
        }
        if (r.status === 400 && /API key not valid/i.test(err)) break;
        continue;
      }
      const text = data?.candidates?.[0]?.content?.parts?.map(p => p.text || '').join('').trim();
      if (text) return { ok: true, provider: 'gemini', model, text };
      if (!firstError) firstError = `${model}: empty response`;
    } catch (err) {
      const msg = err?.name === 'AbortError' ? 'Request timed out' : sanitizeErrorText(err?.message, env);
      if (!firstError) firstError = `${model}: ${msg}`;
    }
  }
  return { ok: false, error: firstError || 'Gemini request failed.' };
}

async function callOpenAI(env, { message, history, systemPrompt, image }, fetchFn = fetch) {
  const apiKey = String(env?.OPENAI_API_KEY || '').trim();
  if (!apiKey) return { ok: false, error: 'OpenAI secret (OPENAI_API_KEY) is not configured on the server.' };

  const messages = [];
  if (systemPrompt) messages.push({ role: 'system', content: systemPrompt });
  for (const h of history) {
    messages.push({ role: h.role === 'user' ? 'user' : 'assistant', content: h.text });
  }
  if (image && image.base64 && image.mime) {
    messages.push({
      role: 'user',
      content: [
        { type: 'text', text: message },
        { type: 'image_url', image_url: { url: `data:${image.mime};base64,${image.base64}` } }
      ]
    });
  } else {
    messages.push({ role: 'user', content: message });
  }

  const model = 'gpt-4o-mini';
  try {
    const r = await fetchWithTimeout(
      'https://api.openai.com/v1/chat/completions',
      {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${apiKey}`
        },
        body: JSON.stringify({ model, messages })
      },
      PROVIDER_TIMEOUT_MS,
      fetchFn
    );
    const data = await r.json().catch(() => ({}));
    if (!r.ok) {
      const err = sanitizeErrorText(data?.error?.message || `HTTP ${r.status}`, env);
      return { ok: false, error: `${model} (${r.status}): ${err}` };
    }
    const text = data?.choices?.[0]?.message?.content?.trim();
    if (text) return { ok: true, provider: 'openai', model, text };
    return { ok: false, error: `${model}: empty response` };
  } catch (err) {
    const msg = err?.name === 'AbortError' ? 'Request timed out' : sanitizeErrorText(err?.message, env);
    return { ok: false, error: `${model}: ${msg}` };
  }
}

function checkAuth(request, env) {
  const expectedToken = String(env?.ACTLEO_ACCESS_TOKEN || '').trim();
  if (!expectedToken) return true;
  const authHeader = request.headers.get('Authorization') || '';
  const bearer = authHeader.startsWith('Bearer ') ? authHeader.slice(7).trim() : '';
  const altHeader = (request.headers.get('X-Actleo-Token') || '').trim();
  return constantTimeEqual(bearer || altHeader, expectedToken);
}

export async function handleApiRequest(request, env, fetchFn = fetch) {
  const url = new URL(request.url);

  // 1. GET /api/health
  if (url.pathname === '/api/health') {
    if (request.method !== 'GET') {
      return jsonResponse({ ok: false, error: 'Method not allowed. Use GET.' }, 405, { Allow: 'GET' });
    }
    const gemCfg = Boolean(String(env?.GEMINI_API_KEY || '').trim());
    const oaCfg = Boolean(String(env?.OPENAI_API_KEY || '').trim());
    return jsonResponse({
      ok: true,
      service: 'actleo-gateway',
      architecture: 'dual-ai-orchestrator-v2',
      providers: {
        gemini: { configured: gemCfg },
        openai: { configured: oaCfg }
      },
      capabilities: {
        dualAiSynthesis: gemCfg && oaCfg,
        peerReviewedResearch: true
      },
      auth: {
        tokenRequired: Boolean(String(env?.ACTLEO_ACCESS_TOKEN || '').trim())
      },
      note: 'configured=true means the server secret is present, not that provider credentials have been validated live.'
    }, 200);
  }

  // 2. POST /api/research (Phase 3 — Peer-reviewed literature retrieval)
  if (url.pathname === '/api/research') {
    if (request.method !== 'POST') {
      return jsonResponse({ ok: false, error: 'Method not allowed. Use POST.' }, 405, { Allow: 'POST' });
    }
    if (!checkAuth(request, env)) {
      return jsonResponse({ ok: false, error: 'Unauthorized: valid server access token required.' }, 401);
    }
    const clientIp = request.headers.get('CF-Connecting-IP') || request.headers.get('X-Forwarded-For') || 'local';
    const rl = checkRateLimit(clientIp);
    if (!rl.allowed) {
      return jsonResponse({ ok: false, error: `Rate limit exceeded. Try again in ${rl.retryAfter}s.` }, 429, { 'Retry-After': String(rl.retryAfter) });
    }
    const ct = (request.headers.get('Content-Type') || '').toLowerCase();
    if (!ct.includes('application/json')) {
      return jsonResponse({ ok: false, error: 'Content-Type must be application/json.' }, 415);
    }
    let payload;
    try { payload = JSON.parse(await request.text()); } catch (_) {
      return jsonResponse({ ok: false, error: 'Invalid JSON request body.' }, 400);
    }
    const q = typeof payload?.query === 'string' ? payload.query.trim() : '';
    if (!q) return jsonResponse({ ok: false, error: 'query is required.' }, 400);
    const result = await searchPeerReviewedLiterature(q, fetchFn);
    return jsonResponse(result, result.ok ? 200 : 502);
  }

  // 3. POST /api/ai (Phase 2 — Dual-AI Independent Orchestrator + Review/Synthesis)
  if (url.pathname === '/api/ai') {
    if (request.method !== 'POST') {
      return jsonResponse({ ok: false, error: 'Method not allowed. Use POST.' }, 405, { Allow: 'POST' });
    }
    if (!checkAuth(request, env)) {
      return jsonResponse({ ok: false, error: 'Unauthorized: valid server access token required.' }, 401);
    }
    const clientIp = request.headers.get('CF-Connecting-IP') || request.headers.get('X-Forwarded-For') || 'local';
    const rl = checkRateLimit(clientIp);
    if (!rl.allowed) {
      return jsonResponse(
        { ok: false, error: `Rate limit exceeded. Try again in ${rl.retryAfter}s.` },
        429,
        { 'Retry-After': String(rl.retryAfter) }
      );
    }
    const ct = (request.headers.get('Content-Type') || '').toLowerCase();
    if (!ct.includes('application/json')) {
      return jsonResponse({ ok: false, error: 'Content-Type must be application/json.' }, 415);
    }

    const rawBody = await request.text();
    const bodyBytes = new TextEncoder().encode(rawBody).length;
    if (bodyBytes > MAX_VISION_BODY_BYTES) {
      return jsonResponse({ ok: false, error: 'Payload exceeds maximum allowed size (6 MB).' }, 413);
    }

    let payload;
    try { payload = JSON.parse(rawBody); } catch (_) {
      return jsonResponse({ ok: false, error: 'Invalid JSON request body.' }, 400);
    }

    const message = typeof payload?.message === 'string' ? payload.message.trim() : '';
    const systemPrompt = typeof payload?.systemPrompt === 'string' ? payload.systemPrompt.trim().slice(0, MAX_SYSTEM_CHARS) : '';
    const hasImage = Boolean(payload?.image && typeof payload.image.base64 === 'string' && payload.image.base64.length > 0);
    if (!hasImage && bodyBytes > MAX_TEXT_BODY_BYTES) {
      return jsonResponse({ ok: false, error: 'Text payload exceeds maximum allowed size (64 KB).' }, 413);
    }
    if (!message && !hasImage) {
      return jsonResponse({ ok: false, error: 'Message (or image) is required.' }, 400);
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

    const history = normalizeHistory(payload?.history);
    const mode = ['dual', 'gemini', 'openai'].includes(payload?.mode) ? payload.mode : 'dual';
    const effectiveMsg = message || 'Describe and explain this image clearly.';

    const orch = await runDualOrchestration({
      env,
      message: effectiveMsg,
      history,
      systemPrompt,
      image,
      mode,
      callGemini,
      callOpenAI,
      fetchFn
    });

    if (!orch.ok) {
      return jsonResponse(orch, 502);
    }
    return jsonResponse(orch, 200);
  }

  return jsonResponse({ ok: false, error: 'Unknown API endpoint.' }, 404);
}

export function resetRateLimiterForTests() {
  ipWindows.clear();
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
