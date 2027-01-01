// ACE Phase 2 — Unified AI Provider Router (Gemini Primary | NVIDIA NIM Optional Fallback)
// - Live availability probes (never claims online based only on API key presence)
// - Persistent token & latency telemetry in D1 (provider_usage)
// - Automatic 503/429/timeout failover to NVIDIA NIM when configured
// - Zero OpenAI dependencies

import { callGemini } from '../gemini.js';
import { callNvidia } from '../nvidia.js';
import { getD1 } from '../security/guard.js';

const PROBE_TIMEOUT_MS = 5000;

async function pingUrl(url, headers = {}, fetchFn = fetch) {
  const start = Date.now();
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), PROBE_TIMEOUT_MS);
  try {
    const res = await fetchFn(url, { method: 'GET', headers, signal: ctrl.signal });
    const latencyMs = Date.now() - start;
    return {
      online: res.ok,
      httpStatus: res.status,
      latencyMs,
      error: res.ok ? null : `HTTP ${res.status}`
    };
  } catch (err) {
    return {
      online: false,
      httpStatus: 0,
      latencyMs: Date.now() - start,
      error: err?.name === 'AbortError' ? 'Probe timed out' : (err?.message || 'Network error')
    };
  } finally {
    clearTimeout(timer);
  }
}

export async function probeProviders(env, { live = false } = {}, fetchFn = fetch) {
  const gemKey = String(env?.GEMINI_API_KEY || '').trim();
  const nvKey = String(env?.NVIDIA_API_KEY || '').trim();

  const status = {
    gemini: { configured: Boolean(gemKey), verifiedLive: false, online: null, latencyMs: null, error: null },
    nvidia: { configured: Boolean(nvKey), verifiedLive: false, online: null, latencyMs: null, error: null }
  };

  if (!live) return status;

  const tasks = [];
  if (gemKey) {
    tasks.push(
      pingUrl(`https://generativelanguage.googleapis.com/v1beta/models?key=${encodeURIComponent(gemKey)}`, {}, fetchFn)
        .then(r => {
          status.gemini = { configured: true, verifiedLive: true, ...r };
        })
    );
  }
  if (nvKey) {
    tasks.push(
      pingUrl('https://integrate.api.nvidia.com/v1/models', { Authorization: `Bearer ${nvKey}` }, fetchFn)
        .then(r => {
          status.nvidia = { configured: true, verifiedLive: true, ...r };
        })
    );
  }
  if (tasks.length) await Promise.all(tasks);
  return status;
}

export async function recordProviderUsage(env, {
  userId = 'owner',
  provider,
  model = 'unknown',
  usage = null,
  latencyMs = 0,
  status = 'ok'
}) {
  const db = getD1(env);
  if (!db) return { ok: false, persisted: false };
  const id = `usg_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
  const now = new Date().toISOString();
  const promptTokens = Number(usage?.promptTokens) || 0;
  const outputTokens = Number(usage?.outputTokens) || 0;
  const totalTokens = Number(usage?.totalTokens) || (promptTokens + outputTokens);

  try {
    await db
      .prepare(
        `INSERT INTO provider_usage (id, user_id, provider, model, prompt_tokens, output_tokens, total_tokens, latency_ms, status, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .bind(id, userId, provider, model, promptTokens, outputTokens, totalTokens, Math.round(latencyMs), status, now)
      .run();
    return { ok: true, persisted: true, id };
  } catch (err) {
    console.error('[ACE_USAGE_LOG_ERROR]', err?.message || err);
    return { ok: false, persisted: false, error: err?.message || 'usage_write_failed' };
  }
}

export async function routeAiCall(env, params, {
  providerMode = 'auto',
  userId = 'owner',
  callGeminiFn = callGemini,
  callNvidiaFn = callNvidia,
  fetchFn = fetch
} = {}) {
  const hasGemini = Boolean(String(env?.GEMINI_API_KEY || '').trim());
  const hasNvidia = Boolean(String(env?.NVIDIA_API_KEY || '').trim());
  const mode = (providerMode === 'gemini' || providerMode === 'nvidia') ? providerMode : 'auto';
  const hasBinaryDoc = Boolean(params?.attachment);

  const order = mode === 'nvidia' && !hasBinaryDoc
    ? (hasGemini ? ['nvidia', 'gemini'] : ['nvidia'])
    : mode === 'gemini'
      ? ['gemini']
      : (hasNvidia && !hasBinaryDoc ? ['gemini', 'nvidia'] : ['gemini']);

  const providerErrors = {};
  const attemptedModels = [];
  let lastCategory = 'provider_error';

  for (let i = 0; i < order.length; i++) {
    const prov = order[i];
    const start = Date.now();
    const res = prov === 'nvidia'
      ? await callNvidiaFn(env, params, fetchFn)
      : await callGeminiFn(env, params, fetchFn);
    const latencyMs = Date.now() - start;

    if (Array.isArray(res?.attemptedModels)) attemptedModels.push(...res.attemptedModels);

    if (res?.ok) {
      await recordProviderUsage(env, {
        userId,
        provider: prov,
        model: res.model || prov,
        usage: res.usage || null,
        latencyMs,
        status: i > 0 ? 'fallback_ok' : 'ok'
      });
      return {
        ...res,
        providerUsed: prov,
        latencyMs,
        fallbackUsed: i > 0,
        fallbackFrom: i > 0 ? order[0] : null,
        providerErrors,
        attemptedModels
      };
    }

    await recordProviderUsage(env, {
      userId,
      provider: prov,
      model: res?.attemptedModels?.[0]?.model || prov,
      usage: null,
      latencyMs,
      status: res?.errorCategory || 'failed'
    });

    providerErrors[prov] = res?.error || `${prov} request failed`;
    lastCategory = res?.errorCategory || lastCategory;
  }

  return {
    ok: false,
    error: order.length > 1 ? 'Both Gemini and NVIDIA providers failed.' : `${order[0]} provider request failed.`,
    errorCategory: lastCategory,
    providerErrors,
    attemptedModels,
    fallbackUsed: order.length > 1
  };
}
