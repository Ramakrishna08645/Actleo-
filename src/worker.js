// ACE Phase 2+3 — Modular Cloudflare Worker Entrypoint (Flat src/ layout)
// Imports ./guard.js and ./router.js directly from src/ so mobile GitHub uploads work with zero subfolder errors.

import {
  getD1, jsonResponse, guardRequest, recordAudit,
  getEmergencyStopState, setEmergencyStopState, safeFetchUrl
} from './guard.js';
import { probeProviders, routeAiCall } from './router.js';
import { callGemini, sanitizeErrorText } from './gemini.js';
import { AGENT_REGISTRY } from './agents.js';
import { runBrainOrchestration, continueBrainResponse, generateAutonomousPlan } from './orchestrator.js';
import { searchPeerReviewedLiterature } from './research.js';
import {
  listMemories, saveMemory, updateMemory, deleteMemory,
  getMemoryHistory, listMemoryConflicts, resolveMemoryConflict,
  MEMORY_CATEGORIES
} from './memory.js';
import { generateFreeImage } from './media.js';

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
    if (cleaned.length > 0 && cleaned[cleaned.length - 1].role === role) {
      cleaned[cleaned.length - 1].text += '\n' + text;
    } else {
      cleaned.push({ role, text });
    }
  }
  return cleaned;
}

export async function handleApiRequest(request, env, fetchFn = fetch) {
  const url = new URL(request.url);
  const db = getD1(env);

  // 1. GET /api/health (?live=1 runs real provider availability probes)
  if (url.pathname === '/api/health') {
    if (request.method !== 'GET') {
      return jsonResponse({ ok: false, error: 'Method not allowed. Use GET.' }, 405, { Allow: 'GET' });
    }
    const live = url.searchParams.get('live') === '1';
    const providers = await probeProviders(env, { live }, fetchFn);
    const stop = await getEmergencyStopState(env);

    return jsonResponse({
      ok: true,
      service: 'ace-gateway',
      version: 'phase3-modular',
      providers,
      emergencyStop: stop,
      agentCount: Object.keys(AGENT_REGISTRY).length,
      storage: {
        d1Configured: Boolean(db),
        binding: env?.ACE_DB ? 'ACE_DB' : (env?.ACTLEO_DB ? 'ACTLEO_DB' : (env?.DB ? 'DB' : null)),
        memoryCategories: MEMORY_CATEGORIES
      },
      auth: {
        tokenRequired: Boolean(String(env?.ACTLEO_ACCESS_TOKEN || env?.ACE_ACCESS_TOKEN || '').trim())
      },
      note: live
        ? 'Live provider probes executed.'
        : 'Pass ?live=1 to verify live provider connectivity; configured=true only reflects secret presence.'
    }, 200);
  }

  // 2. GET/POST /api/security/emergency-stop (Persistent in D1 system_flags)
  if (url.pathname === '/api/security/emergency-stop') {
    const g = await guardRequest(request, env, {
      allowedMethods: ['GET', 'POST'],
      requireAuth: true,
      requireJson: request.method === 'POST'
    });
    if (g.errorResponse) return g.errorResponse;
    if (request.method === 'GET') {
      return jsonResponse({ ok: true, ...(await getEmergencyStopState(env)) }, 200);
    }
    const res = await setEmergencyStopState(env, {
      active: Boolean(g.payload?.active),
      reason: g.payload?.reason || '',
      actorUserId: g.identity.userId
    });
    await recordAudit(env, {
      userId: g.identity.userId,
      eventType: 'emergency_stop',
      status: res.ok ? 'ok' : 'failed',
      detail: `active=${res.active}`
    });
    return jsonResponse(res, res.ok ? 200 : 500);
  }

  // 3. GET /api/security/status
  if (url.pathname === '/api/security/status') {
    const g = await guardRequest(request, env, { allowedMethods: ['GET'], requireAuth: true });
    if (g.errorResponse) return g.errorResponse;
    const stop = await getEmergencyStopState(env);
    return jsonResponse({
      ok: true,
      version: 'phase3-modular',
      userId: g.identity.userId,
      authMethod: g.identity.method,
      emergencyStop: stop,
      safeguards: {
        serverSideIdentity: true,
        d1Connected: Boolean(db),
        workersAiConnected: Boolean(env?.AI),
        ssrfRedirectProtection: true,
        persistentEmergencyStop: stop.persistent
      }
    }, 200);
  }

  // 4. POST /api/ai
  if (url.pathname === '/api/ai') {
    const g = await guardRequest(request, env, {
      allowedMethods: ['POST'],
      requireAuth: true,
      maxBytes: MAX_MULTIMODAL_BODY_BYTES,
      countBudget: true,
      blockOnEmergencyStop: true
    });
    if (g.errorResponse) return g.errorResponse;
    const { payload, bodyBytes, identity } = g;

    if (payload?.action === 'continue') {
      const systemPrompt = typeof payload?.systemPrompt === 'string' ? payload.systemPrompt.trim().slice(0, MAX_SYSTEM_CHARS) : '';
      const tier = payload?.tier === 'fast' ? 'fast' : 'deep';
      const providerMode = ['auto', 'gemini', 'nvidia'].includes(payload?.providerMode) ? payload.providerMode : 'auto';
      const cont = await continueBrainResponse({
        env,
        continuationContext: payload?.continuationContext,
        systemPrompt,
        tier,
        providerMode,
        callGeminiFn: (e, p, f) => routeAiCall(e, p, { providerMode, userId: identity.userId, fetchFn: f }),
        fetchFn
      });
      await recordAudit(env, { userId: identity.userId, eventType: 'ai_continue', status: cont.ok ? 'ok' : 'failed', detail: cont.completionStatus || cont.error || '' });
      return jsonResponse(cont.ok ? cont : { ...cont, error: sanitizeErrorText(cont.error, env) }, cont.ok ? 200 : (cont.status || 502));
    }

    const message = typeof payload?.message === 'string' ? payload.message.trim() : '';
    const systemPrompt = typeof payload?.systemPrompt === 'string' ? payload.systemPrompt.trim().slice(0, MAX_SYSTEM_CHARS) : '';
    const hasImage = Boolean(payload?.image?.base64);
    const hasAttachment = Boolean(payload?.attachment?.base64);

    if (!hasImage && !hasAttachment && bodyBytes > MAX_TEXT_BODY_BYTES) {
      return jsonResponse({ ok: false, error: 'Text payload exceeds 128 KB limit.' }, 413);
    }
    if (!message && !hasImage && !hasAttachment) {
      return jsonResponse({ ok: false, error: 'Message, image, or attachment is required.' }, 400);
    }
    if (message.length > MAX_MESSAGE_CHARS) {
      return jsonResponse({ ok: false, error: `Message exceeds ${MAX_MESSAGE_CHARS} characters.` }, 400);
    }

    const history = normalizeHistory(payload?.history);
    const tier = payload?.tier === 'deep' ? 'deep' : 'fast';
    const providerMode = ['auto', 'gemini', 'nvidia'].includes(payload?.providerMode) ? payload.providerMode : 'auto';
    const autoResearch = payload?.autoResearch !== false;

    const orch = await runBrainOrchestration({
      env,
      message: message || 'Analyze the attached file or image.',
      history,
      systemPrompt,
      image: hasImage ? { mime: String(payload.image.mime || 'image/jpeg').toLowerCase(), base64: payload.image.base64 } : null,
      attachment: hasAttachment ? { mime: String(payload.attachment.mime || '').toLowerCase(), base64: payload.attachment.base64, name: String(payload.attachment.name || 'file').slice(0, 120) } : null,
      tier,
      providerMode,
      autoResearch,
      callGeminiFn: (e, p, f) => routeAiCall(e, p, { providerMode, userId: identity.userId, fetchFn: f }),
      fetchFn
    });

    await recordAudit(env, {
      userId: identity.userId,
      eventType: 'ai_brain',
      status: orch.ok ? 'ok' : 'failed',
      detail: `${orch.domain || 'err'} | ${orch.modelUsed || orch.error || ''}`
    });

    return jsonResponse(orch.ok ? orch : { ...orch, error: sanitizeErrorText(orch.error, env) }, orch.ok ? 200 : 502);
  }

  // 5. POST /api/research
  if (url.pathname === '/api/research') {
    const g = await guardRequest(request, env, { allowedMethods: ['POST'], requireAuth: true, countBudget: true });
    if (g.errorResponse) return g.errorResponse;
    const q = typeof g.payload?.query === 'string' ? g.payload.query.trim() : '';
    if (!q) return jsonResponse({ ok: false, error: 'query is required.' }, 400);
    const result = await searchPeerReviewedLiterature(q, fetchFn);
    await recordAudit(env, { userId: g.identity.userId, eventType: 'research', status: result.ok ? 'ok' : 'failed', detail: `${q.slice(0, 60)} (${result.sourceCount || 0} accepted)` });
    return jsonResponse(result, result.ok ? 200 : 502);
  }

  // 6. /api/memory (CRUD + history + conflict resolution)
  if (url.pathname === '/api/memory') {
    const g = await guardRequest(request, env, {
      allowedMethods: ['GET', 'POST', 'PATCH', 'DELETE'],
      requireAuth: true
    });
    if (g.errorResponse) return g.errorResponse;
    const userId = g.identity.userId;

    if (request.method === 'GET') {
      const category = url.searchParams.get('category') || '';
      const query = url.searchParams.get('q') || '';
      const topK = Math.min(50, Math.max(1, Number(url.searchParams.get('limit')) || 12));
      const res = await listMemories(env, { category, query, topK, userId }, fetchFn);
      return jsonResponse(res, res.status || 200);
    }
    if (request.method === 'POST') {
      const res = await saveMemory(env, { ...(g.payload || {}), userId }, fetchFn);
      await recordAudit(env, { userId, eventType: 'memory_save', status: res.ok ? 'ok' : 'failed', detail: res.id || res.conflictId || '' });
      return jsonResponse(res, res.status || (res.ok ? 200 : 400));
    }
    if (request.method === 'PATCH') {
      const res = await updateMemory(env, { ...(g.payload || {}), userId }, fetchFn);
      await recordAudit(env, { userId, eventType: 'memory_update', status: res.ok ? 'ok' : 'failed', detail: res.id || '' });
      return jsonResponse(res, res.status || (res.ok ? 200 : 400));
    }
    if (request.method === 'DELETE') {
      const id = url.searchParams.get('id') || '';
      const res = await deleteMemory(env, id, userId);
      await recordAudit(env, { userId, eventType: 'memory_delete', status: res.ok ? 'ok' : 'failed', detail: id });
      return jsonResponse(res, res.status || (res.ok ? 200 : 400));
    }
  }

  if (url.pathname === '/api/memory/history') {
    const g = await guardRequest(request, env, { allowedMethods: ['GET'], requireAuth: true });
    if (g.errorResponse) return g.errorResponse;
    const id = url.searchParams.get('id') || '';
    const res = await getMemoryHistory(env, { id, userId: g.identity.userId });
    return jsonResponse(res, res.status || 200);
  }

  if (url.pathname === '/api/memory/conflicts') {
    const g = await guardRequest(request, env, {
      allowedMethods: ['GET', 'POST'],
      requireAuth: true,
      requireJson: request.method === 'POST'
    });
    if (g.errorResponse) return g.errorResponse;
    if (request.method === 'GET') {
      const res = await listMemoryConflicts(env, { userId: g.identity.userId });
      return jsonResponse(res, res.status || 200);
    }
    const res = await resolveMemoryConflict(env, { ...(g.payload || {}), userId: g.identity.userId }, fetchFn);
    await recordAudit(env, { userId: g.identity.userId, eventType: 'memory_conflict_resolve', status: res.ok ? 'ok' : 'failed', detail: res.conflictId || '' });
    return jsonResponse(res, res.status || (res.ok ? 200 : 400));
  }

  // 7. POST /api/media/generate-image
  if (url.pathname === '/api/media/generate-image') {
    const g = await guardRequest(request, env, { allowedMethods: ['POST'], requireAuth: true, countBudget: true, blockOnEmergencyStop: true });
    if (g.errorResponse) return g.errorResponse;
    const res = await generateFreeImage(env, g.payload || {});
    await recordAudit(env, { userId: g.identity.userId, eventType: 'media_image_gen', status: res.ok ? 'ok' : 'failed', detail: res.model || res.error || '' });
    return jsonResponse(res, res.status || (res.ok ? 200 : 502));
  }

  // 8. POST /api/autonomy/plan
  if (url.pathname === '/api/autonomy/plan') {
    const g = await guardRequest(request, env, { allowedMethods: ['POST'], requireAuth: true, countBudget: true, blockOnEmergencyStop: true });
    if (g.errorResponse) return g.errorResponse;
    const res = await generateAutonomousPlan({
      env,
      objective: g.payload?.objective,
      context: g.payload?.context,
      callGeminiFn: callGemini,
      fetchFn
    });
    await recordAudit(env, { userId: g.identity.userId, eventType: 'autonomy_plan', status: res.ok ? 'ok' : 'failed', detail: String(g.payload?.objective || '').slice(0, 60) });
    return jsonResponse(res, res.status || (res.ok ? 200 : 502));
  }

  // 9. GET /api/audit & GET /api/usage
  if (url.pathname === '/api/audit') {
    const g = await guardRequest(request, env, { allowedMethods: ['GET'], requireAuth: true });
    if (g.errorResponse) return g.errorResponse;
    if (!db) return jsonResponse({ ok: true, storageMode: 'unbound', logs: [] }, 200);
    const res = await db
      .prepare('SELECT id, event_type, status, detail, created_at FROM audit_logs WHERE user_id = ? ORDER BY created_at DESC LIMIT 50')
      .bind(g.identity.userId)
      .all();
    return jsonResponse({ ok: true, storageMode: 'd1', logs: res?.results || [] }, 200);
  }

  if (url.pathname === '/api/usage') {
    const g = await guardRequest(request, env, { allowedMethods: ['GET'], requireAuth: true });
    if (g.errorResponse) return g.errorResponse;
    if (!db) return jsonResponse({ ok: true, storageMode: 'unbound', usage: [] }, 200);
    const res = await db
      .prepare('SELECT provider, model, prompt_tokens, output_tokens, total_tokens, latency_ms, status, created_at FROM provider_usage WHERE user_id = ? ORDER BY created_at DESC LIMIT 50')
      .bind(g.identity.userId)
      .all();
    return jsonResponse({ ok: true, storageMode: 'd1', usage: res?.results || [] }, 200);
  }

  // 10. POST /api/fetch-url (SSRF-safe)
  if (url.pathname === '/api/fetch-url') {
    const g = await guardRequest(request, env, { allowedMethods: ['POST'], requireAuth: true, maxBytes: 16 * 1024 });
    if (g.errorResponse) return g.errorResponse;
    const fetched = await safeFetchUrl(g.payload?.url, fetchFn);
    if (!fetched.ok) return jsonResponse({ ok: false, error: fetched.error }, fetched.status);
    const r = fetched.response;
    if (!r.ok) return jsonResponse({ ok: false, error: `Target site returned HTTP ${r.status}` }, 502);
    const rawHtml = (await r.text()).slice(0, 180000);
    const titleMatch = rawHtml.match(/<title[^>]*>([\s\S]*?)<\/title>/i);
    const title = titleMatch ? titleMatch[1].replace(/\s+/g, ' ').trim().slice(0, 160) : new URL(fetched.finalUrl).hostname;
    const text = rawHtml
      .replace(/<script[\s\S]*?<\/script>/gi, ' ')
      .replace(/<style[\s\S]*?<\/style>/gi, ' ')
      .replace(/<[^>]+>/g, ' ')
      .replace(/\s+/g, ' ')
      .trim()
      .slice(0, 7500);
    return jsonResponse({ ok: true, url: fetched.finalUrl, title, text }, 200);
  }

  // 11. /api/tasks
  if (url.pathname === '/api/tasks') {
    const VALID_STATES = ['QUEUED', 'PLANNING', 'RUNNING', 'AWAITING_APPROVAL', 'VERIFYING', 'COMPLETED', 'PAUSED', 'FAILED', 'CANCELLED'];
    const g = await guardRequest(request, env, {
      allowedMethods: ['GET', 'POST', 'PATCH', 'DELETE'],
      requireAuth: true,
      maxBytes: 32 * 1024
    });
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
      if (!title) return jsonResponse({ ok: false, error: 'Task title is required.' }, 400);
      const id = 'TSK-' + Date.now().toString(36).toUpperCase();
      const status = VALID_STATES.includes(p.status) ? p.status : (p.requiresApproval ? 'AWAITING_APPROVAL' : 'QUEUED');
      const now = new Date().toISOString();
      await db
        .prepare('INSERT INTO tasks (id, user_id, idempotency_key, title, goal, status, depends_on, requires_approval, retries, log, result, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?)')
        .bind(id, userId, p.idempotencyKey || null, title, String(p.goal || '').slice(0, 500), status, String(p.dependsOn || '').slice(0, 120), p.requiresApproval ? 1 : 0, JSON.stringify([{ ts: now, msg: `Created in ${status}` }]), '', now, now)
        .run();
      return jsonResponse({ ok: true, task: { id, user_id: userId, title, status, created_at: now } }, 201);
    }
    if (request.method === 'PATCH') {
      const p = g.payload || {};
      const id = String(p.id || '').trim();
      const nextStatus = String(p.status || '').trim();
      if (!id || !VALID_STATES.includes(nextStatus)) return jsonResponse({ ok: false, error: 'Valid id and status required.' }, 400);
      if (nextStatus === 'COMPLETED' && !String(p.result || '').trim()) {
        return jsonResponse({ ok: false, error: 'Verification required: result cannot be empty when marking COMPLETED.' }, 400);
      }
      const now = new Date().toISOString();
      await db
        .prepare('UPDATE tasks SET status = ?, result = COALESCE(?, result), updated_at = ? WHERE id = ? AND user_id = ?')
        .bind(nextStatus, p.result ? String(p.result).slice(0, 800) : null, now, id, userId)
        .run();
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
    if (url.pathname.startsWith('/api/')) {
      return handleApiRequest(request, env);
    }
    if (env?.ASSETS && typeof env.ASSETS.fetch === 'function') {
      return env.ASSETS.fetch(request);
    }
    return new Response('ACE Worker online. Configure [assets] directory = "./public" in wrangler.toml.', {
      status: 200,
      headers: { 'Content-Type': 'text/plain; charset=utf-8' }
    });
  }
};
