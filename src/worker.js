// ============================================================================
// ACE v5 — ALL-IN-ONE SINGLE-FILE CLOUDFLARE WORKER (worker.js)
// Includes: Gemini + NVIDIA NIM Dual Engine, 12 Agents, v3 Verified Research,
// D1 Semantic Memory, $0 Workers AI Photo Gen, Full Gaming Hub, ChatGPT Import,
// Smart Advance UI, Voice Control, Manifest & Service Worker.
// Upload ONLY this one file to: Ramakrishna08645/Actleo- -> src/worker.js
// ============================================================================

// --- MODULE: src/gemini.js ---
// Actleo Master Brain — Modular Google Gemini Client (Sole External AI Provider)
// - Adaptive model tiering ('fast' vs 'deep') with fast 503/429 cross-family failover
// - Explicit maxOutputTokens, finishReason tracking, and deterministic output completeness detection
// - Multimodal inputs (images & PDFs via inline_data) and Gemini text embeddings
// - Strict per-attempt timeout budgeting, secret redaction, and accurate error categorization

export const PROVIDER_TIMEOUT_MS = 22000;
const FALLBACK_ATTEMPT_TIMEOUT_MS = 14000;

export function sanitizeErrorText(msg, env) {
  let out = String(msg || 'Gemini request failed');
  for (const secret of [env?.GEMINI_API_KEY, env?.NVIDIA_API_KEY, env?.ACTLEO_ACCESS_TOKEN]) {
    if (secret && typeof secret === 'string' && secret.length > 4) {
      out = out.split(secret).join('[REDACTED]');
    }
  }
  return out.slice(0, 260);
}

export function detectOutputCompleteness(text, finishReason = 'STOP') {
  const raw = String(text || '').trim();
  const reason = String(finishReason || 'UNKNOWN').toUpperCase();
  const signals = [];

  if (!raw) {
    return {
      complete: false,
      completionStatus: 'incomplete_empty',
      finishReason: reason,
      signals: ['empty_output'],
      charCount: 0,
      estimatedTokens: 0
    };
  }

  if (reason === 'MAX_TOKENS' || reason === 'LENGTH') {
    signals.push(`finish_reason:${reason}`);
  } else if (reason === 'SAFETY' || reason === 'RECITATION' || reason === 'PROHIBITED_CONTENT' || reason === 'BLOCKLIST') {
    signals.push(`finish_reason:${reason}`);
  } else if (reason !== 'STOP' && reason !== 'UNKNOWN') {
    signals.push(`finish_reason:${reason}`);
  }

  // Unclosed markdown fenced code block
  const fenceMatches = raw.match(/```/g);
  if (fenceMatches && fenceMatches.length % 2 !== 0) {
    signals.push('unclosed_code_fence');
  }

  // Unclosed parentheses or brackets in the final 120 chars
  const tail = raw.slice(-120);
  const openParens = (tail.match(/\(/g) || []).length;
  const closeParens = (tail.match(/\)/g) || []).length;
  if (openParens > closeParens + 1) {
    signals.push('unclosed_parentheses');
  }

  // Dangling sentence / mid-clause cutoff check
  const lastLine = raw.split('\n').map(l => l.trim()).filter(Boolean).pop() || '';
  const endsWithTerminal = /[.!?…)"'\]}`|։。！？]$/.test(lastLine);
  const endsWithHeadingOrTable = /^#{1,6}\s+\S+/.test(lastLine) && lastLine.length < 70;
  const endsWithDanglingWord = /\b(and|or|but|because|however|therefore|which|that|with|from|into|of|to|in|for|the|a|an|as|by|on|at|while|although|whereas|including|such as)\s*$/i.test(lastLine);
  const endsWithMidPunctuation = /[,;:\-–—\/\\]$/.test(lastLine);

  if (endsWithMidPunctuation) {
    signals.push('dangling_punctuation');
  } else if (endsWithDanglingWord) {
    signals.push('dangling_conjunction_or_preposition');
  } else if (!endsWithTerminal && !endsWithHeadingOrTable && raw.length > 60) {
    signals.push('missing_terminal_punctuation');
  }

  const isSafetyStop = reason === 'SAFETY' || reason === 'RECITATION' || reason === 'PROHIBITED_CONTENT';
  const complete = signals.length === 0;
  const completionStatus = complete
    ? 'complete'
    : isSafetyStop
      ? 'incomplete_safety'
      : 'incomplete_truncated';

  return {
    complete,
    completionStatus,
    finishReason: reason,
    signals,
    charCount: raw.length,
    estimatedTokens: Math.ceil(raw.length / 4)
  };
}

async function fetchWithTimeout_gemini(url, options, timeoutMs = PROVIDER_TIMEOUT_MS, fetchFn = fetch) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    return await fetchFn(url, { ...options, signal: ctrl.signal });
  } finally {
    clearTimeout(timer);
  }
}

function classifyHttpError(status, message) {
  const m = String(message || '');
  if (status === 400 && /API key not valid|API_KEY_INVALID/i.test(m)) return 'invalid_api_key';
  if (status === 401 || status === 403) return 'auth_or_permission_error';
  if (status === 503 || /high demand|overloaded|unavailable/i.test(m)) return 'high_demand_503';
  if (status === 429 || /quota|rate limit|resource exhausted/i.test(m)) return 'rate_limit_429';
  if (/timed out|abort/i.test(m)) return 'timeout';
  return 'provider_error';
}

async function resolveModelCandidates(apiKey, tier = 'fast', fetchFn = fetch) {
  // Ordered to include high-availability stable Gemini families immediately after primary
  const defaults = tier === 'deep'
    ? ['gemini-2.5-flash', 'gemini-3.5-flash', 'gemini-2.5-pro', 'gemini-2.5-flash-lite', 'gemini-3.5-flash-lite']
    : ['gemini-2.5-flash-lite', 'gemini-2.5-flash', 'gemini-3.5-flash-lite', 'gemini-3.5-flash'];

  try {
    const lr = await fetchWithTimeout_gemini(
      `https://generativelanguage.googleapis.com/v1beta/models?key=${encodeURIComponent(apiKey)}`,
      { method: 'GET' },
      6000,
      fetchFn
    );
    if (!lr.ok) return defaults;
    const ld = await lr.json().catch(() => ({}));
    const found = (ld.models || [])
      .filter(m => Array.isArray(m.supportedGenerationMethods) && m.supportedGenerationMethods.includes('generateContent'))
      .map(m => String(m.name || '').replace(/^models\//, ''))
      .filter(n => /^gemini-/i.test(n) && !/embedding|imagen|veo|tts|audio|robotics|computer-use/i.test(n));

    if (!found.length) return defaults;

    const prioritized = tier === 'deep'
      ? [
          ...found.filter(n => /^gemini-2\.5-flash$/i.test(n)),
          ...found.filter(n => /3\.5-flash(?!-lite)/i.test(n)),
          ...found.filter(n => /2\.5-pro/i.test(n)),
          ...found.filter(n => /2\.5-flash-lite/i.test(n)),
          ...found.filter(n => /flash(?!-lite)/i.test(n)),
          ...found.filter(n => /flash-lite/i.test(n))
        ]
      : [
          ...found.filter(n => /^gemini-2\.5-flash-lite$/i.test(n)),
          ...found.filter(n => /^gemini-2\.5-flash$/i.test(n)),
          ...found.filter(n => /3\.5-flash-lite/i.test(n)),
          ...found.filter(n => /flash-lite/i.test(n)),
          ...found.filter(n => /flash(?!-lite)/i.test(n))
        ];

    return [...new Set([...prioritized.slice(0, 6), ...defaults])];
  } catch (_) {
    return defaults;
  }
}

export async function callGemini(env, {
  message,
  history = [],
  systemPrompt = '',
  image = null,
  attachment = null,
  tier = 'fast',
  temperature = null,
  maxOutputTokens = null
}, fetchFn = fetch) {
  const apiKey = String(env?.GEMINI_API_KEY || '').trim();
  if (!apiKey) {
    return {
      ok: false,
      error: 'Gemini secret (GEMINI_API_KEY) is not configured on the server.',
      errorCategory: 'missing_api_key',
      attemptedModels: []
    };
  }

  const contents = history.map(h => ({ role: h.role, parts: [{ text: h.text }] }));
  if (contents.length > 0 && contents[contents.length - 1].role === 'user') contents.pop();

  const userParts = [{ text: message }];
  if (image && image.base64 && image.mime) {
    userParts.push({ inline_data: { mime_type: image.mime, data: image.base64 } });
  }
  if (attachment && attachment.base64 && attachment.mime) {
    userParts.push({ inline_data: { mime_type: attachment.mime, data: attachment.base64 } });
  }
  contents.push({ role: 'user', parts: userParts });

  const models = await resolveModelCandidates(apiKey, tier, fetchFn);
  const attemptedModels = [];
  let firstError = '';
  let primaryCategory = 'provider_error';

  const resolvedMaxTokens = typeof maxOutputTokens === 'number' && maxOutputTokens > 0
    ? Math.floor(maxOutputTokens)
    : (tier === 'deep' ? 4096 : 2048);

  const generationConfig = {
    maxOutputTokens: resolvedMaxTokens,
    ...(typeof temperature === 'number' ? { temperature } : {})
  };

  for (let i = 0; i < models.length; i++) {
    const model = models[i];
    const timeoutMs = i === 0 ? PROVIDER_TIMEOUT_MS : FALLBACK_ATTEMPT_TIMEOUT_MS;
    try {
      const body = {
        ...(systemPrompt ? { system_instruction: { parts: [{ text: systemPrompt }] } } : {}),
        contents,
        generationConfig
      };
      const r = await fetchWithTimeout_gemini(
        `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent?key=${encodeURIComponent(apiKey)}`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body)
        },
        timeoutMs,
        fetchFn
      );
      const data = await r.json().catch(() => ({}));
      if (!r.ok) {
        const err = sanitizeErrorText(data?.error?.message || `HTTP ${r.status}`, env);
        const cat = classifyHttpError(r.status, err);
        attemptedModels.push({ model, status: r.status, category: cat, error: err });
        if (!firstError || (r.status !== 404 && /not found/i.test(firstError))) {
          firstError = `${model} (${r.status}): ${err}`;
          primaryCategory = cat;
        }
        if (cat === 'invalid_api_key') break;
        continue;
      }

      const candidate = data?.candidates?.[0] || {};
      const text = candidate?.content?.parts?.map(p => p.text || '').join('').trim() || '';
      const finishReason = candidate?.finishReason || 'STOP';

      if (text) {
        const completeness = detectOutputCompleteness(text, finishReason);
        attemptedModels.push({ model, status: 200, category: 'ok', finishReason });
        return {
          ok: true,
          provider: 'gemini',
          tier,
          model,
          text,
          finishReason,
          completeness,
          attemptedModels,
          usage: {
            promptTokens: data?.usageMetadata?.promptTokenCount ?? null,
            outputTokens: data?.usageMetadata?.candidatesTokenCount ?? null,
            totalTokens: data?.usageMetadata?.totalTokenCount ?? null
          }
        };
      }

      attemptedModels.push({ model, status: 200, category: 'empty_response', finishReason });
      if (!firstError) firstError = `${model}: empty response (${finishReason})`;
    } catch (err) {
      const msg = err?.name === 'AbortError' ? 'Request timed out' : sanitizeErrorText(err?.message, env);
      const cat = err?.name === 'AbortError' ? 'timeout' : 'network_error';
      attemptedModels.push({ model, status: 0, category: cat, error: msg });
      if (!firstError) {
        firstError = `${model}: ${msg}`;
        primaryCategory = cat;
      }
    }
  }

  return {
    ok: false,
    error: firstError || 'Gemini request failed.',
    errorCategory: primaryCategory,
    attemptedModels
  };
}

export async function embedText(env, text, fetchFn = fetch) {
  const apiKey = String(env?.GEMINI_API_KEY || '').trim();
  const clean = String(text || '').trim().slice(0, 2000);
  if (!apiKey || !clean) return null;

  for (const model of ['text-embedding-004', 'gemini-embedding-001']) {
    try {
      const r = await fetchWithTimeout_gemini(
        `https://generativelanguage.googleapis.com/v1beta/models/${model}:embedContent?key=${encodeURIComponent(apiKey)}`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ content: { parts: [{ text: clean }] } })
        },
        8000,
        fetchFn
      );
      if (!r.ok) continue;
      const d = await r.json().catch(() => ({}));
      const vec = d?.embedding?.values;
      if (Array.isArray(vec) && vec.length > 0) return vec;
    } catch (_) {}
  }
  return null;
}

// --- MODULE: src/nvidia.js ---
// Ace Master Brain — Modular NVIDIA NIM Client (build.nvidia.com Free Serverless API)
// - Plain fetch() against https://integrate.api.nvidia.com/v1/chat/completions (zero third-party SDKs)
// - Supports adaptive model tiering ('fast' vs 'deep') with cross-model failover
// - Tracks finish_reason and runs detectOutputCompleteness for truncation monitoring & continuation
// - Strict timeout budgeting, secret redaction, and accurate error categorization

const NVIDIA_BASE_URL = 'https://integrate.api.nvidia.com/v1/chat/completions';
const NVIDIA_PRIMARY_TIMEOUT_MS = 22000;
const NVIDIA_FALLBACK_TIMEOUT_MS = 14000;

async function fetchWithTimeout_nvidia(url, options, timeoutMs, fetchFn = fetch) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    return await fetchFn(url, { ...options, signal: ctrl.signal });
  } finally {
    clearTimeout(timer);
  }
}

function classifyNvidiaError(status, message) {
  const m = String(message || '');
  if (status === 401 || status === 403 || /invalid api key|unauthorized/i.test(m)) return 'invalid_api_key';
  if (status === 503 || /high demand|overloaded|unavailable/i.test(m)) return 'high_demand_503';
  if (status === 429 || /rate limit|too many requests|quota/i.test(m)) return 'rate_limit_429';
  if (/timed out|abort/i.test(m)) return 'timeout';
  return 'provider_error';
}

function mapFinishReason(raw) {
  const r = String(raw || 'stop').toLowerCase();
  if (r === 'length' || r === 'max_tokens') return 'MAX_TOKENS';
  if (r === 'content_filter') return 'SAFETY';
  if (r === 'stop') return 'STOP';
  return r.toUpperCase();
}

export async function callNvidia(env, {
  message,
  history = [],
  systemPrompt = '',
  image = null,
  tier = 'fast',
  temperature = 0.3,
  maxOutputTokens = null
}, fetchFn = fetch) {
  const apiKey = String(env?.NVIDIA_API_KEY || '').trim();
  if (!apiKey) {
    return {
      ok: false,
      error: 'NVIDIA secret (NVIDIA_API_KEY) is not configured on the server.',
      errorCategory: 'missing_api_key',
      attemptedModels: []
    };
  }

  const messages = [];
  if (systemPrompt) {
    messages.push({ role: 'system', content: systemPrompt });
  }
  for (const h of history) {
    if (!h?.text) continue;
    messages.push({
      role: h.role === 'user' ? 'user' : 'assistant',
      content: h.text
    });
  }
  if (messages.length > 0 && messages[messages.length - 1].role === 'user') {
    messages.pop();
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

  const models = image
    ? ['nvidia/nemotron-3.5-super-vl-120b-a12b', 'deepseek-ai/deepseek-v4.1-flash']
    : tier === 'deep'
      ? [
          'nvidia/nemotron-3.5-super-vl-120b-a12b',
          'nvidia/nemotron-3-ultra-550b-a55b',
          'deepseek-ai/deepseek-v4.1-flash',
          'meta/llama-3.3-70b-instruct'
        ]
      : [
          'nvidia/nemotron-3.5-lightning-30b-a3b',
          'nvidia/nemotron-3.5-super-vl-120b-a12b',
          'meta/llama-3.3-70b-instruct'
        ];

  const resolvedMaxTokens = typeof maxOutputTokens === 'number' && maxOutputTokens > 0
    ? Math.floor(maxOutputTokens)
    : (tier === 'deep' ? 4096 : 2048);

  const attemptedModels = [];
  let firstError = '';
  let primaryCategory = 'provider_error';

  for (let i = 0; i < models.length; i++) {
    const model = models[i];
    const timeoutMs = i === 0 ? NVIDIA_PRIMARY_TIMEOUT_MS : NVIDIA_FALLBACK_TIMEOUT_MS;
    try {
      const r = await fetchWithTimeout_nvidia(
        NVIDIA_BASE_URL,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            Authorization: `Bearer ${apiKey}`
          },
          body: JSON.stringify({
            model,
            messages,
            max_tokens: resolvedMaxTokens,
            temperature: typeof temperature === 'number' ? temperature : 0.3,
            stream: false
          })
        },
        timeoutMs,
        fetchFn
      );
      const data = await r.json().catch(() => ({}));
      if (!r.ok) {
        const rawErr = data?.error?.message || data?.detail || `HTTP ${r.status}`;
        const err = sanitizeErrorText(rawErr, env);
        const cat = classifyNvidiaError(r.status, err);
        attemptedModels.push({ model, status: r.status, category: cat, error: err });
        if (!firstError || (r.status !== 404 && /not found/i.test(firstError))) {
          firstError = `${model} (${r.status}): ${err}`;
          primaryCategory = cat;
        }
        if (cat === 'invalid_api_key') break;
        continue;
      }

      const choice = data?.choices?.[0] || {};
      const text = String(choice?.message?.content || '').trim();
      const finishReason = mapFinishReason(choice?.finish_reason || 'stop');

      if (text) {
        const completeness = detectOutputCompleteness(text, finishReason);
        attemptedModels.push({ model, status: 200, category: 'ok', finishReason });
        return {
          ok: true,
          provider: 'nvidia',
          tier,
          model,
          text,
          finishReason,
          completeness,
          attemptedModels,
          usage: {
            promptTokens: data?.usage?.prompt_tokens ?? null,
            outputTokens: data?.usage?.completion_tokens ?? null,
            totalTokens: data?.usage?.total_tokens ?? null
          }
        };
      }

      attemptedModels.push({ model, status: 200, category: 'empty_response', finishReason });
      if (!firstError) firstError = `${model}: empty response (${finishReason})`;
    } catch (err) {
      const msg = err?.name === 'AbortError' ? 'Request timed out' : sanitizeErrorText(err?.message, env);
      const cat = err?.name === 'AbortError' ? 'timeout' : 'network_error';
      attemptedModels.push({ model, status: 0, category: cat, error: msg });
      if (!firstError) {
        firstError = `${model}: ${msg}`;
        primaryCategory = cat;
      }
    }
  }

  return {
    ok: false,
    error: firstError || 'NVIDIA NIM request failed.',
    errorCategory: primaryCategory,
    attemptedModels
  };
}

// --- MODULE: src/memory.js ---
// Actleo Phase 5 — Persistent Semantic Memory Architecture
// Supports Cloudflare D1 (env.ACTLEO_DB) with 10 structured memory categories,
// versioning, duplicate detection, Gemini embeddings + cosine similarity semantic search,
// hybrid keyword fallback, correction, and deletion.
// Gracefully degrades to client-side localStorage when D1 is not yet bound.

export const MEMORY_CATEGORIES = [
  'short_term',
  'long_term',
  'semantic',
  'episodic',
  'preferences',
  'project',
  'research',
  'knowledge',
  'tasks',
  'feedback'
];

function tokenize(text) {
  return String(text || '')
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter(w => w.length > 2);
}

export function cosineSimilarity(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length || !a.length) return 0;
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 0 ? dot / denom : 0;
}

export function keywordScore(query, text) {
  const qToks = new Set(tokenize(query));
  if (!qToks.size) return 0;
  const tToks = tokenize(text);
  if (!tToks.length) return 0;
  let overlap = 0;
  for (const t of tToks) if (qToks.has(t)) overlap++;
  return overlap / Math.sqrt(tToks.length + 1);
}

export function rankMemoriesHybrid(items, query, queryEmbedding = null, topK = 6) {
  const scored = (items || []).map((item, idx) => {
    const kw = keywordScore(query, `${item.category || ''} ${item.content || ''} ${item.tags || ''}`);
    let embVec = null;
    if (Array.isArray(item.embedding)) embVec = item.embedding;
    else if (typeof item.embedding === 'string' && item.embedding.startsWith('[')) {
      try { embVec = JSON.parse(item.embedding); } catch (_) {}
    }
    const sem = (queryEmbedding && embVec) ? Math.max(0, cosineSimilarity(queryEmbedding, embVec)) : 0;
    const recency = 1 / (idx + 1);
    const score = (sem * 0.65) + (kw * 0.30) + (recency * 0.05);
    return { ...item, score };
  });

  return scored
    .filter(x => x.score > 0.05 || !String(query || '').trim())
    .sort((a, b) => b.score - a.score)
    .slice(0, topK)
    .map(({ embedding, ...clean }) => clean);
}

export function isDuplicateContent(existingItems, newContent) {
  const norm = String(newContent || '').toLowerCase().replace(/\s+/g, ' ').trim();
  if (!norm) return null;
  for (const item of existingItems || []) {
    const prev = String(item.content || '').toLowerCase().replace(/\s+/g, ' ').trim();
    if (prev === norm) return item;
    // Near-duplicate check (>= 88% token Jaccard overlap)
    const a = new Set(tokenize(prev));
    const b = new Set(tokenize(norm));
    if (a.size >= 4 && b.size >= 4) {
      let inter = 0;
      for (const t of a) if (b.has(t)) inter++;
      const union = a.size + b.size - inter;
      if (union > 0 && (inter / union) >= 0.88) return item;
    }
  }
  return null;
}

export function hasD1(env) {
  return Boolean(env?.ACTLEO_DB && typeof env.ACTLEO_DB.prepare === 'function');
}

export async function listMemories(env, { category = '', query = '', topK = 10 } = {}, fetchFn = fetch) {
  if (!hasD1(env)) {
    return { ok: true, storageMode: 'client_local', items: [], note: 'Cloudflare D1 (ACTLEO_DB) not bound yet; using browser localStorage.' };
  }
  const stmt = category && MEMORY_CATEGORIES.includes(category)
    ? env.ACTLEO_DB.prepare('SELECT id, category, content, tags, version, embedding, created_at, updated_at FROM memories WHERE deleted = 0 AND category = ? ORDER BY updated_at DESC LIMIT 200').bind(category)
    : env.ACTLEO_DB.prepare('SELECT id, category, content, tags, version, embedding, created_at, updated_at FROM memories WHERE deleted = 0 ORDER BY updated_at DESC LIMIT 200');
  const res = await stmt.all();
  const rows = res?.results || [];
  if (!query) {
    return {
      ok: true,
      storageMode: 'd1',
      items: rows.slice(0, topK).map(({ embedding, ...clean }) => clean)
    };
  }
  const qEmb = await embedText(env, query, fetchFn);
  const ranked = rankMemoriesHybrid(rows, query, qEmb, topK);
  return { ok: true, storageMode: 'd1', semanticUsed: Boolean(qEmb), items: ranked };
}

export async function saveMemory(env, { category = 'knowledge', content, tags = '' }, fetchFn = fetch) {
  const cleanContent = String(content || '').trim().slice(0, 2000);
  if (!cleanContent) return { ok: false, status: 400, error: 'Memory content is required.' };
  const cleanCat = MEMORY_CATEGORIES.includes(category) ? category : 'knowledge';
  const cleanTags = String(tags || '').trim().slice(0, 200);

  if (!hasD1(env)) {
    return {
      ok: true,
      storageMode: 'client_local',
      saved: false,
      note: 'D1 not bound; save locally in browser storage.'
    };
  }

  const existingRes = await env.ACTLEO_DB.prepare(
    'SELECT id, category, content, version FROM memories WHERE deleted = 0 AND category = ? ORDER BY updated_at DESC LIMIT 100'
  ).bind(cleanCat).all();
  const dup = isDuplicateContent(existingRes?.results || [], cleanContent);
  const now = new Date().toISOString();
  const emb = await embedText(env, cleanContent, fetchFn);
  const embJson = emb ? JSON.stringify(emb) : null;

  if (dup) {
    const nextVer = (Number(dup.version) || 1) + 1;
    await env.ACTLEO_DB.prepare(
      'UPDATE memories SET content = ?, tags = ?, version = ?, embedding = ?, updated_at = ? WHERE id = ?'
    ).bind(cleanContent, cleanTags, nextVer, embJson, now, dup.id).run();
    return { ok: true, storageMode: 'd1', deduplicated: true, id: dup.id, version: nextVer, category: cleanCat };
  }

  const id = `mem_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
  await env.ACTLEO_DB.prepare(
    'INSERT INTO memories (id, category, content, tags, version, embedding, deleted, created_at, updated_at) VALUES (?, ?, ?, ?, 1, ?, 0, ?, ?)'
  ).bind(id, cleanCat, cleanContent, cleanTags, embJson, now, now).run();
  return { ok: true, storageMode: 'd1', deduplicated: false, id, version: 1, category: cleanCat };
}

export async function updateMemory(env, { id, content, category }, fetchFn = fetch) {
  const cleanId = String(id || '').trim();
  const cleanContent = String(content || '').trim().slice(0, 2000);
  if (!cleanId || !cleanContent) return { ok: false, status: 400, error: 'id and content are required.' };
  if (!hasD1(env)) return { ok: false, status: 400, error: 'D1 database (ACTLEO_DB) is not bound.' };

  const prev = await env.ACTLEO_DB.prepare('SELECT id, version, category FROM memories WHERE id = ? AND deleted = 0').bind(cleanId).first();
  if (!prev) return { ok: false, status: 404, error: 'Memory not found.' };

  const nextVer = (Number(prev.version) || 1) + 1;
  const nextCat = MEMORY_CATEGORIES.includes(category) ? category : prev.category;
  const emb = await embedText(env, cleanContent, fetchFn);
  const now = new Date().toISOString();
  await env.ACTLEO_DB.prepare(
    'UPDATE memories SET content = ?, category = ?, version = ?, embedding = ?, updated_at = ? WHERE id = ?'
  ).bind(cleanContent, nextCat, nextVer, emb ? JSON.stringify(emb) : null, now, cleanId).run();
  return { ok: true, storageMode: 'd1', id: cleanId, version: nextVer, category: nextCat };
}

export async function deleteMemory(env, id) {
  const cleanId = String(id || '').trim();
  if (!cleanId) return { ok: false, status: 400, error: 'id is required.' };
  if (!hasD1(env)) return { ok: false, status: 400, error: 'D1 database (ACTLEO_DB) is not bound.' };
  const now = new Date().toISOString();
  await env.ACTLEO_DB.prepare('UPDATE memories SET deleted = 1, updated_at = ? WHERE id = ?').bind(now, cleanId).run();
  return { ok: true, storageMode: 'd1', deletedId: cleanId };
}

// --- MODULE: src/media.js ---
// Actleo Creative Studio — $0 Free AI Photo Generator (Cloudflare Workers AI)
// Uses Cloudflare's built-in [ai] binding (free daily neurons allowance, no credit card).
// Models: @cf/black-forest-labs/flux-1-schnell (fast, high quality) with SDXL fallback.

function bytesToBase64(uint8) {
  let bin = '';
  const chunkSize = 0x8000;
  for (let i = 0; i < uint8.length; i += chunkSize) {
    bin += String.fromCharCode(...uint8.subarray(i, i + chunkSize));
  }
  return btoa(bin);
}

async function normalizeImageOutput(raw) {
  if (!raw) return null;
  if (typeof raw === 'object' && typeof raw.image === 'string' && raw.image.length > 32) {
    return { mime: 'image/jpeg', base64: raw.image };
  }
  if (raw instanceof Uint8Array) {
    return { mime: 'image/png', base64: bytesToBase64(raw) };
  }
  if (raw instanceof ArrayBuffer) {
    return { mime: 'image/png', base64: bytesToBase64(new Uint8Array(raw)) };
  }
  if (typeof ReadableStream !== 'undefined' && raw instanceof ReadableStream) {
    const ab = await new Response(raw).arrayBuffer();
    return { mime: 'image/png', base64: bytesToBase64(new Uint8Array(ab)) };
  }
  if (raw instanceof Response) {
    const ct = raw.headers.get('content-type') || 'image/png';
    const ab = await raw.arrayBuffer();
    return { mime: ct.split(';')[0], base64: bytesToBase64(new Uint8Array(ab)) };
  }
  return null;
}

export async function generateFreeImage(env, { prompt, steps = 4 }) {
  const cleanPrompt = String(prompt || '').trim().slice(0, 600);
  if (!cleanPrompt) {
    return { ok: false, status: 400, error: 'Prompt is required to generate an image.' };
  }
  if (!env?.AI || typeof env.AI.run !== 'function') {
    return {
      ok: false,
      status: 400,
      error: 'Cloudflare Workers AI binding (AI) is not enabled yet. Upload the updated wrangler.toml (with [ai] binding = "AI") and redeploy.'
    };
  }

  const safeSteps = Math.min(8, Math.max(2, Number(steps) || 4));
  const candidates = [
    { model: '@cf/black-forest-labs/flux-1-schnell', args: { prompt: cleanPrompt, steps: safeSteps } },
    { model: '@cf/stabilityai/stable-diffusion-xl-base-1.0', args: { prompt: cleanPrompt } }
  ];

  let lastErr = '';
  for (const c of candidates) {
    try {
      const out = await env.AI.run(c.model, c.args);
      const img = await normalizeImageOutput(out);
      if (img && img.base64) {
        return {
          ok: true,
          status: 200,
          provider: 'cloudflare-workers-ai',
          model: c.model,
          mime: img.mime,
          base64: img.base64
        };
      }
      lastErr = `${c.model}: empty image output`;
    } catch (err) {
      lastErr = `${c.model}: ${String(err?.message || 'generation failed').slice(0, 180)}`;
    }
  }

  return { ok: false, status: 502, error: lastErr || 'Image generation failed.' };
}

// --- MODULE: src/research.js ---
// Actleo Master Brain — Verified Scientific Literature Retrieval Engine (v3)
// Integrates: Europe PMC (metadata + Open Access fullTextXML), PubMed E-utilities (esearch + esummary + efetch XML abstracts),
// Crossref (JATS abstracts + retraction/preprint checks), and OpenAlex (abstract_inverted_index reconstruction).
// - Scientific query planning with biological terminology, synonym expansion, and conversational filler removal
// - Multi-factor relevance scoring & domain rejection (drops off-topic keyword collisions & retracted works)
// - Honest per-database Tool Execution Ledger recording searched, retrieved, opened, verified, rejected, and failed sources
// - Strictly excludes Wikipedia, random blogs, and social media as scientific proof

const RESEARCH_TIMEOUT_MS = 10000;
const FULLTEXT_TIMEOUT_MS = 6500;
const MAX_FULLTEXT_FETCH = 2;

const STOPWORDS = new Set([
  'a', 'an', 'the', 'and', 'or', 'but', 'if', 'then', 'else', 'when', 'where', 'why', 'how', 'what', 'which', 'who',
  'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'can', 'could',
  'should', 'would', 'will', 'shall', 'may', 'might', 'must', 'about', 'into', 'over', 'after', 'before', 'between',
  'under', 'through', 'during', 'without', 'within', 'along', 'across', 'behind', 'beyond', 'plus', 'except', 'for',
  'from', 'with', 'that', 'this', 'these', 'those', 'their', 'there', 'here', 'such', 'than', 'also', 'very', 'more',
  'most', 'some', 'many', 'much', 'few', 'other', 'each', 'every', 'both', 'either', 'neither', 'explain', 'describe',
  'tell', 'give', 'show', 'find', 'search', 'list', 'compare', 'contrast', 'evaluate', 'analyze', 'analyse', 'review',
  'summarize', 'summarise', 'discuss', 'please', 'help', 'need', 'want', 'using', 'used', 'use', 'based', 'study',
  'studies', 'paper', 'papers', 'research', 'article', 'articles', 'literature', 'peer', 'reviewed', 'journal',
  'recent', 'latest', 'current', 'new', 'novel', 'effect', 'effects', 'role', 'mechanism', 'mechanisms', 'impact'
]);

const BIOTECH_SYNONYMS = [
  { re: /\bcrispr(?:-?cas9?)?\b/i, synonyms: ['CRISPR-Cas9', 'Cas9 endonuclease', 'genome editing'] },
  { re: /\boff[- ]?target\b/i, synonyms: ['off-target cleavage', 'guide RNA specificity'] },
  { re: /\bbase edit(?:ing|or)?\b/i, synonyms: ['cytosine base editor', 'adenine base editor'] },
  { re: /\bprime edit(?:ing|or)?\b/i, synonyms: ['prime editing', 'pegRNA'] },
  { re: /\bmrna vaccine\b|\bmrna\b.*\blnp\b|\blipid nanoparticle/i, synonyms: ['mRNA vaccine', 'lipid nanoparticle', 'LNP immunogenicity'] },
  { re: /\bcar[- ]?t\b/i, synonyms: ['chimeric antigen receptor T-cell', 'CAR-T'] },
  { re: /\bcytokine release syndrome\b|\bcrs\b/i, synonyms: ['cytokine release syndrome', 'IL-6', 'tocilizumab'] },
  { re: /\bphage therapy\b|\bbacteriophage\b/i, synonyms: ['bacteriophage therapy', 'antibiotic resistance'] },
  { re: /\bpseudomonas aeruginosa\b/i, synonyms: ['Pseudomonas aeruginosa', 'multidrug-resistant'] },
  { re: /\bpcr\b|\bqpcr\b|\brt-?pcr\b/i, synonyms: ['polymerase chain reaction', 'quantitative PCR'] },
  { re: /\benzyme kinetics\b|\bmichaelis[- ]?menten\b|\bamylase\b/i, synonyms: ['Michaelis-Menten kinetics', 'catalytic efficiency', 'enzyme immobilization'] },
  { re: /\belisa\b/i, synonyms: ['enzyme-linked immunosorbent assay'] },
  { re: /\bmonoclonal antibod/i, synonyms: ['monoclonal antibody', 'mAb'] },
  { re: /\bfermentation\b|\bbioprocess|\bbioreactor\b/i, synonyms: ['bioreactor fermentation', 'fed-batch bioprocess'] },
  { re: /\bgene therapy\b|\baav\b|\blentivir/i, synonyms: ['adeno-associated virus', 'gene delivery vector'] }
];

const BIOLOGICAL_DOMAIN_TERMS = /\b(biotech|biotechnology|biology|biological|molecular|cellular|genomic|genetics|gene|dna|rna|mrna|protein|peptide|enzyme|cataly|kinetic|kinetics|substrate|crispr|cas9|cas12|grna|pegrna|editing|pcr|elisa|assay|bacteria|bacterial|microbi|virus|viral|phage|bacteriophage|pathogen|antibiotic|antimicrobial|biofilm|immune|immunolog|antibody|antigen|cytokine|car-?t|t-?cell|lymphocyte|macrophage|vaccine|nanoparticle|lnp|liposome|plasmid|vector|transfect|transduc|aav|lentivirus|clinical|in vivo|in vitro|patient|therapy|therapeutic|drug|pharma|pharmac|toxic|oncolog|tumor|cancer|cell line|ferment|bioreactor|metabol|pathway|receptor|ligand|sequenc|transcriptom|proteom|histolog|pathology|biochem|amylase|polymerase|endonuclease|knockout|knock-in)\b/i;

const NON_BIOLOGICAL_COLLISION_RE = /\b(photovoltaic|solar cell|perovskite|lithium[- ]ion|battery cell|fuel cell|5g cellular|cellular network|wireless network|antenna|vector graphics|scalable vector|svg|support vector machine|word2vec|cultural heritage|popular culture|organizational culture|corporate culture|financial market|stock market|cryptocurrency|blockchain|real estate|bridge construction|concrete beam|aerospace|turbomachinery)\b/i;

async function fetchWithTimeout_research(url, timeoutMs = RESEARCH_TIMEOUT_MS, fetchFn = fetch, accept = 'application/json') {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    return await fetchFn(url, {
      signal: ctrl.signal,
      headers: {
        Accept: accept,
        'User-Agent': 'ActleoScientificResearch/3.0 (mailto:actleo-research@example.org)'
      }
    });
  } finally {
    clearTimeout(timer);
  }
}

function decodeXmlEntities(str) {
  return String(str || '')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&amp;/g, '&')
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'")
    .replace(/&#(\d+);/g, (_, n) => String.fromCharCode(Number(n)))
    .replace(/&#x([0-9a-f]+);/gi, (_, h) => String.fromCharCode(parseInt(h, 16)));
}

export function cleanText(raw, maxLen = 1800) {
  return decodeXmlEntities(String(raw || ''))
    .replace(/<[^>]+>/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, maxLen);
}

export function reconstructOpenAlexAbstract(invertedIndex, maxLen = 1800) {
  if (!invertedIndex || typeof invertedIndex !== 'object') return '';
  const positioned = [];
  for (const [word, positions] of Object.entries(invertedIndex)) {
    if (!Array.isArray(positions)) continue;
    for (const pos of positions) {
      if (Number.isInteger(pos) && pos >= 0 && pos < 2000) {
        positioned[pos] = word;
      }
    }
  }
  return positioned.filter(Boolean).join(' ').replace(/\s+/g, ' ').trim().slice(0, maxLen);
}

export function parsePubMedEfetchXml(xmlText) {
  const byPmid = new Map();
  const xml = String(xmlText || '');
  const articleRe = /<PubmedArticle\b[\s\S]*?<\/PubmedArticle>/gi;
  let match;
  while ((match = articleRe.exec(xml)) !== null) {
    const block = match[0];
    const pmidMatch = block.match(/<PMID[^>]*>(\d+)<\/PMID>/i);
    if (!pmidMatch) continue;
    const pmid = pmidMatch[1];

    const absParts = [];
    const absRe = /<AbstractText([^>]*)>([\s\S]*?)<\/AbstractText>/gi;
    let am;
    while ((am = absRe.exec(block)) !== null) {
      const labelMatch = am[1].match(/Label="([^"]+)"/i);
      const body = cleanText(am[2], 1200);
      if (body) absParts.push(labelMatch ? `${labelMatch[1]}: ${body}` : body);
    }

    const pubTypes = [];
    const ptRe = /<PublicationType[^>]*>([\s\S]*?)<\/PublicationType>/gi;
    let ptm;
    while ((ptm = ptRe.exec(block)) !== null) {
      const pt = cleanText(ptm[1], 80);
      if (pt) pubTypes.push(pt);
    }

    const pmcMatch = block.match(/<ArticleId\s+IdType="pmc"[^>]*>(PMC\d+)<\/ArticleId>/i);
    const isRetracted = pubTypes.some(t => /retracted publication|retraction/i.test(t));

    byPmid.set(pmid, {
      abstract: absParts.join(' ').slice(0, 1800),
      pubTypes,
      pmcid: pmcMatch ? pmcMatch[1] : null,
      isRetracted
    });
  }
  return byPmid;
}

export function extractFullTextExcerpts(fullTextXml, maxLen = 1600) {
  const xml = String(fullTextXml || '');
  if (!xml) return '';
  const sections = [];
  const secRe = /<sec\b[^>]*>([\s\S]*?)<\/sec>/gi;
  let m;
  while ((m = secRe.exec(xml)) !== null) {
    const secXml = m[1];
    const titleMatch = secXml.match(/<title[^>]*>([\s\S]*?)<\/title>/i);
    const title = titleMatch ? cleanText(titleMatch[1], 80) : '';
    if (/result|finding|discussion|conclusion|limitation|method/i.test(title)) {
      const body = cleanText(secXml.replace(/<title[^>]*>[\s\S]*?<\/title>/i, ''), 650);
      if (body.length > 60) {
        sections.push(`${title}: ${body}`);
      }
    }
    if (sections.join(' | ').length >= maxLen) break;
  }
  if (sections.length) return sections.join(' | ').slice(0, maxLen);
  // Fallback: extract body paragraphs
  const bodyMatch = xml.match(/<body[^>]*>([\s\S]*?)<\/body>/i);
  if (bodyMatch) return cleanText(bodyMatch[1], maxLen);
  return '';
}

function tokenizeTerms(text) {
  const raw = String(text || '')
    .toLowerCase()
    .replace(/[^a-z0-9\-\s]/g, ' ')
    .split(/\s+/)
    .filter(Boolean);
  const out = [];
  for (const w of raw) {
    if (w.includes('-')) {
      for (const part of w.split('-')) {
        if (part.length >= 3 && !STOPWORDS.has(part)) out.push(part);
      }
    } else if (w.length >= 3 && !STOPWORDS.has(w)) {
      out.push(w);
    }
  }
  return out;
}

export function buildScientificQueryPlan(rawQuery) {
  const original = String(rawQuery || '').trim().slice(0, 400);
  const tokens = tokenizeTerms(original);
  const uniqueTerms = [...new Set(tokens)];

  // Preserve compound scientific phrases & high-signal terms
  const matchedSynonyms = [];
  for (const entry of BIOTECH_SYNONYMS) {
    if (entry.re.test(original)) {
      for (const syn of entry.synonyms) {
        if (!matchedSynonyms.includes(syn)) matchedSynonyms.push(syn);
      }
    }
  }

  const isBiologicalQuery = BIOLOGICAL_DOMAIN_TERMS.test(original) || matchedSynonyms.length > 0;
  const coreTerms = uniqueTerms.slice(0, 8);
  const phraseQuery = coreTerms.join(' ') || original.slice(0, 120);

  // Build focused query for PubMed/Europe PMC (combine top core terms + up to 2 synonyms)
  let structuredQuery = phraseQuery;
  if (matchedSynonyms.length > 0) {
    const topSyn = matchedSynonyms.slice(0, 2).map(s => `"${s}"`).join(' OR ');
    const anchorTerms = coreTerms.slice(0, 4).join(' AND ');
    structuredQuery = anchorTerms ? `(${anchorTerms}) OR (${topSyn})` : topSyn;
  } else if (coreTerms.length >= 2) {
    structuredQuery = coreTerms.slice(0, 5).join(' AND ');
  }

  const expansionTokens = new Set([
    ...coreTerms,
    ...tokenizeTerms(matchedSynonyms.join(' '))
  ]);

  return {
    originalQuery: original,
    coreTerms,
    synonymsAdded: matchedSynonyms.slice(0, 4),
    isBiologicalQuery,
    phraseQuery: phraseQuery.slice(0, 180),
    structuredQuery: structuredQuery.slice(0, 260),
    allSearchTerms: [...expansionTokens]
  };
}

export function scorePaperRelevance(record, queryPlan) {
  const title = String(record.title || '').toLowerCase();
  const abstract = String(record.abstractText || '').toLowerCase();
  const journal = String(record.journal || '').toLowerCase();
  const fullText = String(record.fullTextExcerpt || '').toLowerCase();
  const combined = `${title} ${abstract} ${journal} ${fullText}`;

  if (record.isRetracted || /\bretracted\b|\bretraction of\b|\bwithdrawn\b/i.test(title)) {
    return { relevant: false, score: 0, reason: 'retracted_or_withdrawn' };
  }

  const strictBioAnchor = /\b(biotech|biotechnology|biology|biological|molecular|genomic|genetics|dna|rna|mrna|protein|peptide|enzyme|crispr|cas9|cas12|pcr|elisa|bacteria|microbi|virus|viral|phage|bacteriophage|pathogen|antibiotic|biofilm|immunolog|antibody|antigen|cytokine|car-?t|t-?cell|lymphocyte|vaccine|nanoparticle|lnp|plasmid|transfect|aav|lentivirus|clinical|in vivo|in vitro|patient|therapy|therapeutic|pharma|oncolog|tumor|cancer|bioreactor|biochem|amylase|polymerase|endonuclease)\b/i;
  if (queryPlan.isBiologicalQuery && NON_BIOLOGICAL_COLLISION_RE.test(combined) && !strictBioAnchor.test(`${abstract} ${journal}`)) {
    return { relevant: false, score: 0.05, reason: 'non_biological_domain_collision' };
  }

  const core = queryPlan.coreTerms.length ? queryPlan.coreTerms : tokenizeTerms(queryPlan.originalQuery);
  const expanded = queryPlan.allSearchTerms.length ? queryPlan.allSearchTerms : core;

  let coreTitleHits = 0;
  let coreAbstractHits = 0;
  let expandedHits = 0;
  const matchedTerms = [];

  for (const term of core) {
    const inTitle = title.includes(term);
    const inBody = abstract.includes(term) || fullText.includes(term);
    if (inTitle) { coreTitleHits++; matchedTerms.push(term); }
    else if (inBody) { coreAbstractHits++; matchedTerms.push(term); }
  }
  for (const term of expanded) {
    if (combined.includes(term)) expandedHits++;
  }

  const coreCoverage = core.length ? (coreTitleHits + coreAbstractHits) / core.length : 0;
  const expandedCoverage = expanded.length ? expandedHits / expanded.length : 0;
  const hasBiologicalContext = BIOLOGICAL_DOMAIN_TERMS.test(combined);

  // Reject single-generic-keyword title collision with no supporting biological context
  if (queryPlan.isBiologicalQuery && !hasBiologicalContext) {
    return { relevant: false, score: 0.1, reason: 'missing_biological_context' };
  }

  let score = (coreCoverage * 0.55) + (expandedCoverage * 0.25) + (coreTitleHits > 0 ? 0.1 : 0) + (record.hasRealAbstract ? 0.1 : 0);
  if (core.length >= 2 && (coreTitleHits + coreAbstractHits) < 2 && expandedHits < 2) {
    // Only 1 weak keyword match on a multi-concept query -> likely off-topic
    score = Math.min(score, 0.22);
  }

  score = Number(Math.min(1, Math.max(0, score)).toFixed(3));
  const minThreshold = core.length >= 2 ? 0.34 : 0.28;

  if (score < minThreshold) {
    return {
      relevant: false,
      score,
      matchedTerms: [...new Set(matchedTerms)],
      reason: `low_relevance_score (${score} < ${minThreshold})`
    };
  }

  return {
    relevant: true,
    score,
    matchedTerms: [...new Set(matchedTerms)],
    reason: 'accepted'
  };
}

export async function searchPeerReviewedLiterature(query, fetchFn = fetch) {
  const q = String(query || '').trim().slice(0, 400);
  if (!q) {
    return {
      ok: false,
      error: 'Query is required.',
      sources: [],
      rejectedSources: [],
      toolExecutionLog: [],
      databasesQueried: [],
      databasesSucceeded: [],
      databasesFailed: []
    };
  }

  const queryPlan = buildScientificQueryPlan(q);
  const candidates = [];
  const seenKeys = new Set();
  const providerErrors = {};
  const toolExecutionLog = [];

  const addCandidate = (rec) => {
    const key = rec.doi
      ? `doi:${rec.doi.toLowerCase()}`
      : rec.pmid
        ? `pmid:${rec.pmid}`
        : `t:${String(rec.title || '').toLowerCase().replace(/[^a-z0-9]/g, '').slice(0, 60)}`;
    if (seenKeys.has(key)) {
      // Merge richer abstract/pmcid into existing candidate if available
      const existing = candidates.find(c => c._dedupKey === key);
      if (existing) {
        if (!existing.hasRealAbstract && rec.hasRealAbstract) {
          existing.abstractText = rec.abstractText;
          existing.abstractSnippet = rec.abstractSnippet;
          existing.hasRealAbstract = true;
        }
        if (!existing.pmcid && rec.pmcid) existing.pmcid = rec.pmcid;
        if (!existing.pmid && rec.pmid) existing.pmid = rec.pmid;
        if (!existing.doi && rec.doi) existing.doi = rec.doi;
        if (rec.isOpenAccess) existing.isOpenAccess = true;
      }
      return false;
    }
    seenKeys.add(key);
    candidates.push({ ...rec, _dedupKey: key });
    return true;
  };

  // Run Europe PMC, PubMed (esearch+esummary+efetch), Crossref, and OpenAlex in parallel
  await Promise.all([
    // 1. Europe PMC
    (async () => {
      const start = Date.now();
      const entry = {
        database: 'Europe PMC',
        executed: true,
        querySent: queryPlan.structuredQuery,
        status: 'ok',
        httpStatus: null,
        latencyMs: 0,
        rawRetrieved: 0,
        abstractsRetrieved: 0,
        fullTextOpened: 0,
        accepted: 0,
        rejected: 0,
        error: null
      };
      try {
        const url = `https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=${encodeURIComponent(queryPlan.structuredQuery)}&format=json&pageSize=6&resultType=core`;
        const r = await fetchWithTimeout_research(url, RESEARCH_TIMEOUT_MS, fetchFn);
        entry.httpStatus = r.status;
        if (!r.ok) {
          entry.status = 'error';
          entry.error = `Europe PMC returned HTTP ${r.status}`;
          providerErrors.europePmc = entry.error;
        } else {
          const data = await r.json().catch(() => ({}));
          const rows = data?.resultList?.result || [];
          entry.rawRetrieved = rows.length;
          if (!rows.length) entry.status = 'empty';
          for (const p of rows) {
            const doi = p.doi ? String(p.doi).trim() : null;
            const pmid = p.pmid ? String(p.pmid).trim() : null;
            const pmcid = p.pmcid ? String(p.pmcid).trim() : null;
            const abs = cleanText(p.abstractText, 1800);
            const hasRealAbstract = abs.length >= 40;
            if (hasRealAbstract) entry.abstractsRetrieved++;
            const pubTypeStr = Array.isArray(p.pubTypeList?.pubType) ? p.pubTypeList.pubType.join(', ') : String(p.pubType || '');
            const isPreprint = /preprint/i.test(pubTypeStr) || String(p.source || '').toUpperCase() === 'PPR';
            const isRetracted = /retracted|retraction/i.test(pubTypeStr) || /\bretracted\b/i.test(String(p.title || ''));
            addCandidate({
              database: 'Europe PMC',
              evidenceClass: isPreprint ? 'preprint_not_peer_reviewed' : (hasRealAbstract ? 'peer_reviewed_verified' : 'metadata_only_no_abstract'),
              title: cleanText(p.title, 300) || 'Untitled record',
              authors: cleanText(p.authorString, 220) || 'Authors on publisher page',
              journal: cleanText(p.journalTitle || p.source || 'Peer-reviewed journal', 140),
              year: p.pubYear ? String(p.pubYear) : 'n.d.',
              doi,
              pmid,
              pmcid,
              isOpenAccess: String(p.isOpenAccess || '').toUpperCase() === 'Y' && Boolean(pmcid),
              isPreprint,
              isRetracted,
              verifiedIdentifier: Boolean(doi || pmid || pmcid),
              url: doi ? `https://doi.org/${doi}` : (pmid ? `https://pubmed.ncbi.nlm.nih.gov/${pmid}/` : (pmcid ? `https://europepmc.org/article/PMC/${pmcid}` : '')),
              hasRealAbstract,
              abstractText: abs,
              abstractSnippet: abs ? abs.slice(0, 420) : 'Abstract not returned by Europe PMC.',
              fullTextOpened: false,
              fullTextExcerpt: ''
            });
          }
        }
      } catch (err) {
        entry.status = err?.name === 'AbortError' ? 'timeout' : 'error';
        entry.error = err?.name === 'AbortError' ? 'Europe PMC request timed out' : (err?.message || 'Europe PMC request failed');
        providerErrors.europePmc = entry.error;
      } finally {
        entry.latencyMs = Date.now() - start;
        toolExecutionLog.push(entry);
      }
    })(),

    // 2. PubMed E-utilities (esearch + esummary + efetch XML for full abstracts)
    (async () => {
      const start = Date.now();
      const entry = {
        database: 'PubMed',
        executed: true,
        querySent: queryPlan.structuredQuery,
        status: 'ok',
        httpStatus: null,
        latencyMs: 0,
        rawRetrieved: 0,
        abstractsRetrieved: 0,
        fullTextOpened: 0,
        accepted: 0,
        rejected: 0,
        error: null
      };
      try {
        const esUrl = `https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&term=${encodeURIComponent(queryPlan.structuredQuery)}&retmode=json&retmax=5&sort=relevance`;
        const es = await fetchWithTimeout_research(esUrl, RESEARCH_TIMEOUT_MS, fetchFn);
        entry.httpStatus = es.status;
        if (!es.ok) {
          entry.status = 'error';
          entry.error = `PubMed esearch returned HTTP ${es.status}`;
          providerErrors.pubmed = entry.error;
        } else {
          const esData = await es.json().catch(() => ({}));
          const ids = esData?.esearchresult?.idlist || [];
          entry.rawRetrieved = ids.length;
          if (!ids.length) {
            entry.status = 'empty';
          } else {
            const idParam = encodeURIComponent(ids.join(','));
            const [sumRes, efetchRes] = await Promise.all([
              fetchWithTimeout_research(`https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id=${idParam}&retmode=json`, RESEARCH_TIMEOUT_MS, fetchFn),
              fetchWithTimeout_research(`https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=${idParam}&retmode=xml`, RESEARCH_TIMEOUT_MS, fetchFn, 'application/xml, text/xml')
                .catch(() => null)
            ]);
            const sumData = sumRes?.ok ? await sumRes.json().catch(() => ({})) : {};
            const efetchXml = efetchRes?.ok ? await efetchRes.text().catch(() => '') : '';
            const efetchMap = parsePubMedEfetchXml(efetchXml);

            for (const id of ids) {
              const item = sumData?.result?.[id];
              const ef = efetchMap.get(String(id));
              if (!item && !ef) continue;
              const doiObj = (item?.articleids || []).find(a => a.idtype === 'doi');
              const doi = doiObj?.value ? String(doiObj.value).trim() : null;
              const authors = Array.isArray(item?.authors)
                ? item.authors.slice(0, 4).map(a => a.name).join(', ')
                : 'Authors on PubMed';
              const abs = ef?.abstract || '';
              const hasRealAbstract = abs.length >= 40;
              if (hasRealAbstract) entry.abstractsRetrieved++;
              const isPreprint = (ef?.pubTypes || []).some(t => /preprint/i.test(t));
              const isRetracted = Boolean(ef?.isRetracted);
              addCandidate({
                database: 'PubMed',
                evidenceClass: isPreprint ? 'preprint_not_peer_reviewed' : (hasRealAbstract ? 'peer_reviewed_verified' : 'metadata_only_no_abstract'),
                title: cleanText(item?.title, 300) || `PubMed record ${id}`,
                authors,
                journal: cleanText(item?.fulljournalname || item?.source || 'PubMed Indexed Journal', 140),
                year: String(item?.pubdate || '').slice(0, 4) || 'n.d.',
                doi,
                pmid: String(id),
                pmcid: ef?.pmcid || null,
                isOpenAccess: Boolean(ef?.pmcid),
                isPreprint,
                isRetracted,
                verifiedIdentifier: true,
                url: `https://pubmed.ncbi.nlm.nih.gov/${id}/`,
                hasRealAbstract,
                abstractText: abs,
                abstractSnippet: abs ? abs.slice(0, 420) : `Abstract unavailable from PubMed efetch for PMID ${id}.`,
                fullTextOpened: false,
                fullTextExcerpt: ''
              });
            }
          }
        }
      } catch (err) {
        entry.status = err?.name === 'AbortError' ? 'timeout' : 'error';
        entry.error = err?.name === 'AbortError' ? 'PubMed request timed out' : (err?.message || 'PubMed request failed');
        providerErrors.pubmed = entry.error;
      } finally {
        entry.latencyMs = Date.now() - start;
        toolExecutionLog.push(entry);
      }
    })(),

    // 3. Crossref
    (async () => {
      const start = Date.now();
      const entry = {
        database: 'Crossref',
        executed: true,
        querySent: queryPlan.phraseQuery,
        status: 'ok',
        httpStatus: null,
        latencyMs: 0,
        rawRetrieved: 0,
        abstractsRetrieved: 0,
        fullTextOpened: 0,
        accepted: 0,
        rejected: 0,
        error: null
      };
      try {
        const crUrl = `https://api.crossref.org/works?query=${encodeURIComponent(queryPlan.phraseQuery)}&rows=5`;
        const cr = await fetchWithTimeout_research(crUrl, RESEARCH_TIMEOUT_MS, fetchFn);
        entry.httpStatus = cr.status;
        if (!cr.ok) {
          entry.status = 'error';
          entry.error = `Crossref returned HTTP ${cr.status}`;
          providerErrors.crossref = entry.error;
        } else {
          const cd = await cr.json().catch(() => ({}));
          const items = cd?.message?.items || [];
          entry.rawRetrieved = items.length;
          if (!items.length) entry.status = 'empty';
          for (const it of items) {
            const doi = it.DOI ? String(it.DOI).trim() : null;
            const title = Array.isArray(it.title) ? it.title[0] : (it.title || 'Untitled record');
            const journal = Array.isArray(it['container-title']) ? it['container-title'][0] : 'Crossref Scholarly Record';
            const year = it.published?.['date-parts']?.[0]?.[0] ? String(it.published['date-parts'][0][0]) : 'n.d.';
            const authors = Array.isArray(it.author)
              ? it.author.slice(0, 4).map(a => [a.given, a.family].filter(Boolean).join(' ')).join(', ')
              : 'Authors on publisher page';
            const abs = cleanText(it.abstract, 1800);
            const hasRealAbstract = abs.length >= 40;
            if (hasRealAbstract) entry.abstractsRetrieved++;
            const isPreprint = String(it.type || '').toLowerCase() === 'posted-content';
            const isRetracted = Boolean(it['update-to']?.some(u => /retract/i.test(String(u.type || '')))) || /\bretracted\b/i.test(String(title));
            addCandidate({
              database: 'Crossref',
              evidenceClass: isPreprint ? 'preprint_not_peer_reviewed' : (hasRealAbstract ? 'peer_reviewed_verified' : 'metadata_only_no_abstract'),
              title: cleanText(title, 300),
              authors,
              journal: cleanText(journal, 140),
              year,
              doi,
              pmid: null,
              pmcid: null,
              isOpenAccess: false,
              isPreprint,
              isRetracted,
              verifiedIdentifier: Boolean(doi),
              url: doi ? `https://doi.org/${doi}` : (it.URL || ''),
              hasRealAbstract,
              abstractText: abs,
              abstractSnippet: abs ? abs.slice(0, 420) : 'Abstract not indexed in Crossref metadata.',
              fullTextOpened: false,
              fullTextExcerpt: ''
            });
          }
        }
      } catch (err) {
        entry.status = err?.name === 'AbortError' ? 'timeout' : 'error';
        entry.error = err?.name === 'AbortError' ? 'Crossref request timed out' : (err?.message || 'Crossref request failed');
        providerErrors.crossref = entry.error;
      } finally {
        entry.latencyMs = Date.now() - start;
        toolExecutionLog.push(entry);
      }
    })(),

    // 4. OpenAlex (with abstract_inverted_index reconstruction)
    (async () => {
      const start = Date.now();
      const entry = {
        database: 'OpenAlex',
        executed: true,
        querySent: queryPlan.phraseQuery,
        status: 'ok',
        httpStatus: null,
        latencyMs: 0,
        rawRetrieved: 0,
        abstractsRetrieved: 0,
        fullTextOpened: 0,
        accepted: 0,
        rejected: 0,
        error: null
      };
      try {
        const oaUrl = `https://api.openalex.org/works?search=${encodeURIComponent(queryPlan.phraseQuery)}&per-page=5`;
        const oa = await fetchWithTimeout_research(oaUrl, RESEARCH_TIMEOUT_MS, fetchFn);
        entry.httpStatus = oa.status;
        if (!oa.ok) {
          entry.status = 'error';
          entry.error = `OpenAlex returned HTTP ${oa.status}`;
          providerErrors.openAlex = entry.error;
        } else {
          const od = await oa.json().catch(() => ({}));
          const rows = od?.results || [];
          entry.rawRetrieved = rows.length;
          if (!rows.length) entry.status = 'empty';
          for (const w of rows) {
            const doi = w.doi ? String(w.doi).replace(/^https?:\/\/doi\.org\//i, '').trim() : null;
            const authors = Array.isArray(w.authorships)
              ? w.authorships.slice(0, 4).map(a => a?.author?.display_name).filter(Boolean).join(', ')
              : 'Authors on OpenAlex';
            const abs = reconstructOpenAlexAbstract(w.abstract_inverted_index, 1800);
            const hasRealAbstract = abs.length >= 40;
            if (hasRealAbstract) entry.abstractsRetrieved++;
            const isPreprint = String(w.type || '').toLowerCase() === 'preprint';
            const isRetracted = Boolean(w.is_retracted);
            addCandidate({
              database: 'OpenAlex',
              evidenceClass: isPreprint ? 'preprint_not_peer_reviewed' : (hasRealAbstract ? 'peer_reviewed_verified' : 'metadata_only_no_abstract'),
              title: cleanText(w.display_name || w.title, 300) || 'Untitled record',
              authors: authors || 'Authors on OpenAlex',
              journal: cleanText(w?.primary_location?.source?.display_name || 'OpenAlex Indexed Source', 140),
              year: w.publication_year ? String(w.publication_year) : 'n.d.',
              doi,
              pmid: w?.ids?.pmid ? String(w.ids.pmid).replace(/^https?:\/\/pubmed\.ncbi\.nlm\.nih\.gov\//i, '').replace(/\/$/, '') : null,
              pmcid: w?.ids?.pmcid ? String(w.ids.pmcid).replace(/^https?:\/\/.*\/(PMC\d+)\/?$/i, '$1') : null,
              isOpenAccess: Boolean(w?.open_access?.is_oa),
              isPreprint,
              isRetracted,
              verifiedIdentifier: Boolean(doi || w?.ids?.pmid),
              url: doi ? `https://doi.org/${doi}` : (w.id || ''),
              hasRealAbstract,
              abstractText: abs,
              abstractSnippet: abs ? abs.slice(0, 420) : `Abstract unavailable in OpenAlex (cited by ${w.cited_by_count ?? 0}).`,
              fullTextOpened: false,
              fullTextExcerpt: ''
            });
          }
        }
      } catch (err) {
        entry.status = err?.name === 'AbortError' ? 'timeout' : 'error';
        entry.error = err?.name === 'AbortError' ? 'OpenAlex request timed out' : (err?.message || 'OpenAlex request failed');
        providerErrors.openAlex = entry.error;
      } finally {
        entry.latencyMs = Date.now() - start;
        toolExecutionLog.push(entry);
      }
    })()
  ]);

  // Score & filter all candidates for scientific relevance
  const accepted = [];
  const rejectedSources = [];
  const logByDb = new Map(toolExecutionLog.map(e => [e.database, e]));

  for (const cand of candidates) {
    const rel = scorePaperRelevance(cand, queryPlan);
    const dbLog = logByDb.get(cand.database);
    if (!rel.relevant) {
      if (dbLog) dbLog.rejected += 1;
      rejectedSources.push({
        database: cand.database,
        title: cand.title,
        year: cand.year,
        doi: cand.doi,
        pmid: cand.pmid,
        relevanceScore: rel.score,
        reason: rel.reason
      });
    } else {
      if (dbLog) dbLog.accepted += 1;
      const cleanRec = { ...cand, relevanceScore: rel.score, matchedTerms: rel.matchedTerms };
      delete cleanRec._dedupKey;
      accepted.push(cleanRec);
    }
  }

  // Rank accepted sources: relevance score first, then real abstract, then peer-reviewed over preprint, then verified identifier
  accepted.sort((a, b) => {
    if (b.relevanceScore !== a.relevanceScore) return b.relevanceScore - a.relevanceScore;
    if (b.hasRealAbstract !== a.hasRealAbstract) return Number(b.hasRealAbstract) - Number(a.hasRealAbstract);
    if (a.isPreprint !== b.isPreprint) return Number(a.isPreprint) - Number(b.isPreprint);
    return Number(b.verifiedIdentifier) - Number(a.verifiedIdentifier);
  });

  const topSources = accepted.slice(0, 6);

  // Open & extract full text from Europe PMC for up to MAX_FULLTEXT_FETCH top open-access PMC articles
  const oaCandidates = topSources.filter(s => s.pmcid && /^PMC\d+$/i.test(s.pmcid)).slice(0, MAX_FULLTEXT_FETCH);
  if (oaCandidates.length) {
    await Promise.all(oaCandidates.map(async (src) => {
      try {
        const ftRes = await fetchWithTimeout_research(
          `https://www.ebi.ac.uk/europepmc/webservices/rest/${encodeURIComponent(src.pmcid)}/fullTextXML`,
          FULLTEXT_TIMEOUT_MS,
          fetchFn,
          'application/xml, text/xml'
        );
        if (!ftRes.ok) return;
        const xml = await ftRes.text().catch(() => '');
        const excerpt = extractFullTextExcerpts(xml, 1600);
        if (excerpt.length >= 80) {
          src.fullTextOpened = true;
          src.fullTextExcerpt = excerpt;
          const dbLog = logByDb.get(src.database) || logByDb.get('Europe PMC');
          if (dbLog) dbLog.fullTextOpened += 1;
        }
      } catch (_) {}
    }));
  }

  // Assign stable citation IDs S1..Sn
  const finalSources = topSources.map((s, idx) => ({
    sourceId: `S${idx + 1}`,
    ...s
  }));

  const dbOrder = ['Europe PMC', 'PubMed', 'Crossref', 'OpenAlex'];
  toolExecutionLog.sort((a, b) => dbOrder.indexOf(a.database) - dbOrder.indexOf(b.database));
  const databasesQueried = toolExecutionLog.filter(e => e.executed).map(e => e.database);
  const databasesSucceeded = toolExecutionLog.filter(e => e.status === 'ok' || e.status === 'empty').map(e => e.database);
  const databasesFailed = toolExecutionLog.filter(e => e.status === 'error' || e.status === 'timeout').map(e => ({
    database: e.database,
    status: e.status,
    error: e.error
  }));

  const allFailed = databasesSucceeded.length === 0 && databasesFailed.length > 0;

  return {
    ok: !allFailed,
    query: q,
    queryPlan,
    databasesQueried,
    databasesSucceeded,
    databasesFailed,
    sourceCount: finalSources.length,
    rejectedCount: rejectedSources.length,
    abstractsRetrievedCount: finalSources.filter(s => s.hasRealAbstract).length,
    fullTextOpenedCount: finalSources.filter(s => s.fullTextOpened).length,
    sources: finalSources,
    rejectedSources: rejectedSources.slice(0, 12),
    providerErrors,
    toolExecutionLog,
    epistemicNote: allFailed
      ? `All scientific databases failed or timed out (${databasesFailed.map(d => `${d.database}: ${d.error}`).join('; ')}). No external literature could be verified.`
      : finalSources.length
        ? `Verified ${finalSources.length} relevant record(s) across ${databasesSucceeded.join(', ')} (${finalSources.filter(s => s.hasRealAbstract).length} with abstracts, ${finalSources.filter(s => s.fullTextOpened).length} with open-access full text; ${rejectedSources.length} off-topic/retracted records rejected).`
        : `Searched ${databasesSucceeded.join(', ')} and found 0 relevant peer-reviewed records (${rejectedSources.length} unrelated candidate(s) rejected). Do not treat unverified AI text as established scientific fact.`
  };
}

// --- MODULE: src/agents.js ---
// Actleo Phase 2–7 — 12 Specialized Gemini-Powered Internal Agents (v3 Evidence-Grounded)
// Modular workflows powered strictly by Google Gemini (not separate foundation models).

export const AGENT_REGISTRY = {
  central_orchestrator: {
    id: 'central_orchestrator',
    name: 'Central Intelligence Orchestrator',
    responsibility: 'Classify task complexity, select minimal required agents & Gemini tier, enforce cost/budget discipline.',
    tools: ['complexity_classifier', 'budget_guard'],
    evaluationCriteria: ['minimal_necessary_calls', 'accurate_domain_routing']
  },
  advanced_reasoning: {
    id: 'advanced_reasoning',
    name: 'Advanced Reasoning Agent',
    responsibility: 'Multi-step problem decomposition, causal analysis, hypothesis generation, decision & risk analysis.',
    tools: ['knowledge_retrieval'],
    evaluationCriteria: ['logical_coherence', 'explicit_assumptions', 'justified_conclusion']
  },
  critical_thinking: {
    id: 'critical_thinking',
    name: 'Critical Thinking Agent',
    responsibility: 'Challenge flawed premises, detect contradictions, identify edge cases; never blindly agree.',
    tools: ['contradiction_check'],
    evaluationCriteria: ['premise_scrutiny', 'non_sycophancy', 'risk_identification']
  },
  scientific_research: {
    id: 'scientific_research',
    name: 'Scientific Research Agent',
    responsibility: 'Synthesize peer-reviewed literature across biotech, molecular biology, medicine, physics, chemistry, and AI; validate claim support and identify gaps.',
    tools: ['europe_pmc', 'pubmed', 'crossref', 'openalex'],
    evaluationCriteria: ['zero_fabricated_citations', 'verified_doi_pmid', 'claim_source_alignment', 'evidence_separation']
  },
  knowledge_retrieval: {
    id: 'knowledge_retrieval',
    name: 'Knowledge Retrieval Agent',
    responsibility: 'Retrieve relevant persistent memories via semantic/hybrid ranking rather than dumping full storage.',
    tools: ['d1_memory', 'semantic_ranker'],
    evaluationCriteria: ['high_precision_recall', 'token_efficiency']
  },
  coding_engineering: {
    id: 'coding_engineering',
    name: 'Coding & Engineering Agent',
    responsibility: 'Architecture design, code generation, debugging, refactoring, test generation, and static security review.',
    tools: ['code_review_checklist'],
    evaluationCriteria: ['syntax_correctness', 'security_hygiene', 'testability']
  },
  mathematical_analysis: {
    id: 'mathematical_analysis',
    name: 'Mathematical Analysis Agent',
    responsibility: 'Stepwise derivations, dimensional/unit analysis, biotech stoichiometry/kinetics, and numerical sanity checks.',
    tools: ['unit_verification'],
    evaluationCriteria: ['algebraic_accuracy', 'unit_consistency', 'boundary_checks']
  },
  strategic_planning: {
    id: 'strategic_planning',
    name: 'Strategic Planning Agent',
    responsibility: 'Decompose goals into milestones, dependencies, trade-offs, and prioritized next actions.',
    tools: ['plan_structurer'],
    evaluationCriteria: ['actionability', 'dependency_clarity', 'feasibility']
  },
  verification: {
    id: 'verification',
    name: 'Verification Agent',
    responsibility: 'Audit draft outputs against retrieved abstracts/full texts, verify claim support, block fabricated citations, and flag unknowns.',
    tools: ['citation_verifier', 'claim_support_auditor'],
    evaluationCriteria: ['hallucination_suppression', 'epistemic_calibration']
  },
  memory_management: {
    id: 'memory_management',
    name: 'Memory Management Agent',
    responsibility: 'Extract durable user preferences, facts, and corrections with versioning & deduplication (distinct from weight training).',
    tools: ['d1_memory'],
    evaluationCriteria: ['no_duplicates', 'accurate_corrections', 'privacy_compliance']
  },
  autonomous_execution: {
    id: 'autonomous_execution',
    name: 'Autonomous Execution Agent',
    responsibility: 'Execute controlled OBJECTIVE -> PLAN -> RESEARCH -> TOOL -> EXECUTE -> VERIFY -> RECOVER loops with mandatory approval gates.',
    tools: ['approval_gate', 'execution_log'],
    evaluationCriteria: ['approval_enforcement', 'honest_failure_reporting', 'error_recovery']
  },
  final_response: {
    id: 'final_response',
    name: 'Final Response Agent',
    responsibility: 'Deliver complete, verified answers in English/Tanglish/Tamil with clear evidence levels and honest uncertainty.',
    tools: ['language_formatter', 'completeness_monitor'],
    evaluationCriteria: ['clarity', 'completeness', 'honest_uncertainty']
  }
};

export function classifyTask(message, { hasImage = false, hasAttachment = false, requestedTier = 'fast' } = {}) {
  const m = String(message || '').trim();
  const lower = m.toLowerCase();

  const isGreeting = /^(hi|hello|hey|yo|vanakkam|gm|good morning|good night|thanks|thank you|ok|okay|bye|super|nice)\b[\s!?.]*$/i.test(m) && !hasImage && !hasAttachment;
  if (isGreeting) {
    return {
      domain: 'trivial',
      complexity: 'low',
      tier: 'fast',
      needsResearch: false,
      needsVerification: false,
      agents: ['central_orchestrator', 'final_response']
    };
  }

  const isResearch = /\b(biotech|biotechnology|crispr|cas9|base edit|prime edit|pcr|qpcr|elisa|dna|rna|mrna|lnp|nanoparticle|protein|enzyme|amylase|kinetics|michaelis|microbiology|genetics|pharma|molecular|cell|bacteria|pseudomonas|phage|bacteriophage|antibiotic|biofilm|virus|car-?t|cytokine|immunogenicity|pubmed|doi|paper|journal|peer[- ]reviewed|clinical trial|study|literature|hypothesis|experiment|assay|drug|vaccine|medicine|pathology|bioreactor|fermentation|gene therapy|aav)\b/i.test(lower);
  const isCoding = /\b(code|bug|debug|refactor|javascript|python|java|html|css|sql|api|worker|algorithm|regex|function|class|test|security review|architecture|github|docker|linux|script|error|exception|typescript|react|node)\b/i.test(lower);
  const isMath = /\b(calculate|equation|derive|integral|derivative|matrix|probability|statistics|p-value|molarity|dilution|stoichiometry|solve|formula|theorem|proof|percentage|ratio|anova|t-test|regression|km|vmax)\b/i.test(lower);
  const isAutonomous = /\b(execute plan|autonomous|step[- ]by[- ]step plan|workflow|roadmap|action plan|build a plan|subtasks|project plan|automate)\b/i.test(lower);
  const isComplex = m.length > 220 || requestedTier === 'deep' || /\b(compare|evaluate|critique|analyze|trade[- ]?off|why does|strategy|verify|contradiction|pros and cons|design)\b/i.test(lower);

  const agents = ['central_orchestrator', 'knowledge_retrieval'];
  let domain = 'standard';

  if (isResearch) {
    domain = 'research';
    agents.push('scientific_research', 'advanced_reasoning', 'critical_thinking');
  } else if (isCoding) {
    domain = 'coding';
    agents.push('coding_engineering', 'critical_thinking');
  } else if (isMath) {
    domain = 'math';
    agents.push('mathematical_analysis', 'advanced_reasoning');
  } else if (isAutonomous) {
    domain = 'autonomous';
    agents.push('strategic_planning', 'autonomous_execution', 'critical_thinking');
  } else if (isComplex || hasImage || hasAttachment) {
    domain = 'reasoning';
    agents.push('advanced_reasoning', 'critical_thinking');
  }

  const complexity = (isComplex || isResearch || isAutonomous || requestedTier === 'deep') ? 'high' : 'medium';
  const needsVerification = complexity === 'high' && (requestedTier === 'deep' || isResearch || isMath || isAutonomous);
  if (needsVerification) agents.push('verification');
  agents.push('final_response');

  return {
    domain,
    complexity,
    tier: (requestedTier === 'deep' || complexity === 'high') ? 'deep' : 'fast',
    needsResearch: isResearch,
    needsVerification,
    agents: [...new Set(agents)]
  };
}

export function buildAgentSystemPrompt(classification, baseSystemPrompt = '', researchSources = [], memoryItems = [], researchMeta = null) {
  const lines = [];
  if (baseSystemPrompt) lines.push(baseSystemPrompt);

  lines.push(
    'ACTLEO MASTER BRAIN — EPISTEMIC & RELIABILITY DIRECTIVES:',
    '- Do NOT expose private internal chain-of-thought. Finish every sentence cleanly and never leave a response mid-thought.',
    '- Clearly distinguish: (1) Established Findings (supported by retrieved peer-reviewed sources), (2) Preliminary / Preprint Evidence, (3) Hypotheses / Mechanisms, and (4) Unknowns / Evidence Gaps.',
    '- NEVER invent scientific papers, authors, DOIs, PMIDs, experimental statistics, or citations.',
    '- Challenge flawed assumptions constructively; never blindly agree with the user or prior unverified claims.',
    '- Never claim a database or tool succeeded if its execution report indicates failure or zero hits.'
  );

  if (classification.domain === 'research') {
    lines.push(
      'SCIENTIFIC RESEARCH AGENT MODE:',
      '- Attach the exact retrieved source tag ([S1], [S2], ...) immediately after EVERY empirical claim it supports.',
      '- Cite ONLY source tags, DOIs, and PMIDs explicitly listed in VERIFIED RETRIEVED EVIDENCE below.',
      '- Check whether each source abstract/full-text excerpt actually supports the claim before citing it; flag preprints as preliminary.'
    );
  } else if (classification.domain === 'coding') {
    lines.push('CODING & ENGINEERING AGENT MODE: Deliver clean, maintainable, secure code; flag security risks, edge cases, and suggest concrete tests.');
  } else if (classification.domain === 'math') {
    lines.push('MATHEMATICAL ANALYSIS AGENT MODE: Show clear formula setup, check units/dimensions at every step, verify arithmetic, and state boundary assumptions.');
  } else if (classification.domain === 'autonomous') {
    lines.push('AUTONOMOUS EXECUTION & STRATEGIC PLANNING MODE: Structure the plan as OBJECTIVE -> SUBTASKS & DEPENDENCIES -> TOOLS/RESEARCH -> APPROVAL GATES -> VERIFICATION -> NEXT LOGICAL ACTION. Flag any consequential action as [APPROVAL REQUIRED].');
  } else if (classification.domain === 'reasoning') {
    lines.push('ADVANCED REASONING & CRITICAL THINKING MODE: Break down the problem, surface hidden assumptions, weigh alternatives/risks, and give a justified recommendation.');
  }

  if (memoryItems.length) {
    lines.push(
      'RETRIEVED PERSISTENT MEMORY (relevant context only):',
      ...memoryItems.slice(0, 6).map((m, i) => `${i + 1}. [${m.category || 'knowledge'}] ${m.content}`)
    );
  }

  if (researchSources.length) {
    lines.push(
      'VERIFIED RETRIEVED EVIDENCE (cite ONLY using [S1]..[Sn] and their exact DOI/PMID):',
      ...researchSources.slice(0, 6).map((s, i) => {
        const sid = s.sourceId || `S${i + 1}`;
        const abs = s.abstractText ? s.abstractText.slice(0, 1200) : (s.abstractSnippet || 'Abstract unavailable.');
        const ft = s.fullTextOpened && s.fullTextExcerpt ? ` | Open-Access Full-Text Excerpt: ${s.fullTextExcerpt.slice(0, 800)}` : '';
        return `[${sid}] ${s.title} (${s.journal}, ${s.year}) | Authors: ${s.authors} | DB: ${s.database} | Class: ${s.evidenceClass || 'peer_reviewed_verified'} | Relevance: ${s.relevanceScore ?? 'n/a'}${s.doi ? ' | DOI: ' + s.doi : ''}${s.pmid ? ' | PMID: ' + s.pmid : ''}${s.pmcid ? ' | PMCID: ' + s.pmcid : ''} | Abstract: ${abs}${ft}`;
      })
    );
  } else if (classification.needsResearch) {
    const failedInfo = Array.isArray(researchMeta?.databasesFailed) && researchMeta.databasesFailed.length
      ? ` Failed/unavailable databases: ${researchMeta.databasesFailed.map(d => `${d.database} (${d.error})`).join('; ')}.`
      : '';
    const rejectedInfo = researchMeta?.rejectedCount
      ? ` ${researchMeta.rejectedCount} unrelated/retracted candidate record(s) were rejected.`
      : '';
    lines.push(
      'VERIFIED RETRIEVED EVIDENCE: NONE (0 relevant peer-reviewed records passed verification).' + failedInfo + rejectedInfo,
      'MANDATORY ZERO-EVIDENCE RULE: Explicitly state at the start that no relevant peer-reviewed papers were retrieved for this query. Do NOT invent DOIs, PMIDs, or paper titles. Label any general textbook background clearly as "General Background (Unverified by Live Literature Retrieval)".'
    );
  }

  return lines.join('\n');
}

// --- MODULE: src/orchestrator.js ---
// Actleo Phases 2–9 — Central Intelligence Orchestrator (v3 Evidence-Verified & Continuation-Safe)
// - Scientific query planning + 4-DB verified retrieval with honest toolExecutionLog
// - Deterministic citation/DOI/PMID audit blocking fabricated references
// - Non-truncating structured claim-support verification using full abstracts & full-text excerpts
// - Output completeness monitoring (never labels truncated responses as complete)
// - Stateful non-repeating continuation preserving full researchContext





async function invokeDualEngine(env, params, { providerMode = 'auto', callGeminiFn, callNvidiaFn = callNvidia, fetchFn = fetch }) {
  const hasGemini = Boolean(String(env?.GEMINI_API_KEY || '').trim());
  const hasNvidia = Boolean(String(env?.NVIDIA_API_KEY || '').trim());
  const mode = (providerMode === 'gemini' || providerMode === 'nvidia') ? providerMode : 'auto';
  const hasBinaryDoc = Boolean(params?.attachment);

  // PDF/audio/video binary attachments go to Gemini first; text & image work on both Gemini and NVIDIA
  const order = mode === 'nvidia' && !hasBinaryDoc
    ? (hasGemini ? ['nvidia', 'gemini'] : ['nvidia'])
    : mode === 'gemini'
      ? ['gemini']
      : (hasNvidia && !hasBinaryDoc ? ['gemini', 'nvidia'] : ['gemini']);

  const providerErrors = {};
  const attemptedModels = [];
  let lastCategory = 'provider_error';
  let fallbackUsed = false;

  for (let i = 0; i < order.length; i++) {
    const prov = order[i];
    const res = prov === 'nvidia'
      ? await callNvidiaFn(env, params, fetchFn)
      : await callGeminiFn(env, params, fetchFn);

    if (Array.isArray(res?.attemptedModels)) attemptedModels.push(...res.attemptedModels);
    if (res?.ok) {
      return {
        ...res,
        providerUsed: prov,
        fallbackUsed: i > 0,
        fallbackFrom: i > 0 ? order[0] : null,
        providerErrors,
        attemptedModels
      };
    }
    providerErrors[prov] = res?.error || `${prov} request failed`;
    lastCategory = res?.errorCategory || lastCategory;
    if (i > 0) fallbackUsed = true;
  }

  return {
    ok: false,
    error: order.length > 1 ? 'Both Gemini and NVIDIA providers failed.' : `${order[0]} provider request failed.`,
    errorCategory: lastCategory,
    providerErrors,
    attemptedModels,
    fallbackUsed
  };
}

function parseJsonObject(rawText) {
  const s = String(rawText || '').trim();
  const fenced = s.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const candidate = fenced ? fenced[1].trim() : s;
  const start = candidate.indexOf('{');
  const end = candidate.lastIndexOf('}');
  if (start === -1 || end === -1 || end <= start) return null;
  try {
    return JSON.parse(candidate.slice(start, end + 1));
  } catch (_) {
    return null;
  }
}

export function auditEvidenceAndCitations(replyText, acceptedSources = []) {
  let sanitizedReply = String(replyText || '');
  const validSourceIds = new Set(acceptedSources.map((s, i) => (s.sourceId || `S${i + 1}`).toUpperCase()));
  const validDois = new Set(acceptedSources.map(s => s.doi ? s.doi.toLowerCase().replace(/[.,;)\]]+$/, '') : '').filter(Boolean));
  const validPmids = new Set(acceptedSources.map(s => s.pmid ? String(s.pmid).trim() : '').filter(Boolean));

  const verifiedCitations = [];
  const fabricatedCitations = [];
  const citedSourceIds = new Set();

  // 1. Check [S1], [S2], ... inline source tags
  const tagRe = /\[(S\d+)\]/gi;
  let m;
  while ((m = tagRe.exec(sanitizedReply)) !== null) {
    const id = m[1].toUpperCase();
    if (validSourceIds.has(id)) {
      citedSourceIds.add(id);
      if (!verifiedCitations.includes(id)) verifiedCitations.push(id);
    } else {
      if (!fabricatedCitations.includes(id)) fabricatedCitations.push(id);
    }
  }
  for (const badId of fabricatedCitations) {
    if (/^S\d+$/i.test(badId)) {
      sanitizedReply = sanitizedReply.replace(new RegExp(`\\[${badId}\\]`, 'gi'), '[UNVERIFIED CITATION REMOVED]');
    }
  }

  // 2. Check DOIs mentioned in reply
  const doiRe = /\b(10\.\d{4,9}\/[^\s,;)\]"'<>]+)/gi;
  const badDois = [];
  while ((m = doiRe.exec(sanitizedReply)) !== null) {
    const rawDoi = m[1].replace(/[.,;)\]]+$/, '');
    const norm = rawDoi.toLowerCase();
    if (validDois.has(norm)) {
      if (!verifiedCitations.includes(`DOI:${rawDoi}`)) verifiedCitations.push(`DOI:${rawDoi}`);
    } else {
      if (!fabricatedCitations.includes(`DOI:${rawDoi}`)) fabricatedCitations.push(`DOI:${rawDoi}`);
      if (!badDois.includes(rawDoi)) badDois.push(rawDoi);
    }
  }
  for (const badDoi of badDois) {
    sanitizedReply = sanitizedReply.split(badDoi).join('[UNVERIFIED DOI REMOVED]');
  }

  // 3. Check PMIDs mentioned in reply
  const pmidRe = /\bPMID\s*[:#]?\s*(\d{6,9})\b/gi;
  const badPmids = [];
  while ((m = pmidRe.exec(sanitizedReply)) !== null) {
    const pmid = m[1];
    if (validPmids.has(pmid)) {
      if (!verifiedCitations.includes(`PMID:${pmid}`)) verifiedCitations.push(`PMID:${pmid}`);
    } else {
      if (!fabricatedCitations.includes(`PMID:${pmid}`)) fabricatedCitations.push(`PMID:${pmid}`);
      if (!badPmids.includes(pmid)) badPmids.push(pmid);
    }
  }
  for (const badPmid of badPmids) {
    sanitizedReply = sanitizedReply.replace(new RegExp(`\\bPMID\\s*[:#]?\\s*${badPmid}\\b`, 'gi'), '[UNVERIFIED PMID REMOVED]');
  }

  const totalChecked = verifiedCitations.length + fabricatedCitations.length;
  const citationAccuracy = totalChecked > 0
    ? Number((verifiedCitations.length / totalChecked).toFixed(3))
    : (acceptedSources.length === 0 ? 1 : 0);

  return {
    sanitizedReply,
    verifiedCitations,
    fabricatedCitations,
    hasFabricatedCitations: fabricatedCitations.length > 0,
    citedSourceIds: [...citedSourceIds],
    totalSourcesAvailable: acceptedSources.length,
    citationAccuracy
  };
}

export function deduplicateContinuationOverlap(previousText, continuationText) {
  const prev = String(previousText || '').trim();
  const cont = String(continuationText || '').trim();
  if (!prev || !cont) return cont;

  const prevTail = prev.slice(-450);
  // 1. Exact suffix/prefix character overlap (longest match >= 18 chars)
  const maxCheck = Math.min(prevTail.length, cont.length, 320);
  for (let len = maxCheck; len >= 18; len--) {
    const suffix = prevTail.slice(-len);
    const prefix = cont.slice(0, len);
    if (suffix.toLowerCase() === prefix.toLowerCase()) {
      return cont.slice(len).replace(/^[\s,;:]+/, '').trim();
    }
  }

  // 2. Sentence-level overlap: drop leading sentences in continuation that already appeared in previousText
  const prevNorm = prev.toLowerCase().replace(/\s+/g, ' ');
  const sentences = cont.match(/[^.!?\n]+[.!?\n]*/g) || [cont];
  let dropCount = 0;
  for (let i = 0; i < Math.min(sentences.length, 4); i++) {
    const sNorm = sentences[i].trim().toLowerCase().replace(/\s+/g, ' ');
    if (sNorm.length >= 24 && prevNorm.includes(sNorm)) {
      dropCount = i + 1;
    } else {
      break;
    }
  }
  if (dropCount > 0 && dropCount < sentences.length) {
    return sentences.slice(dropCount).join('').trim();
  }

  return cont;
}

function buildEvidenceVerificationPrompt(userMessage, draftReply, researchSources = []) {
  const sourceLines = researchSources.length
    ? researchSources.map((s, i) => {
        const sid = s.sourceId || `S${i + 1}`;
        const abs = s.abstractText ? s.abstractText.slice(0, 900) : (s.abstractSnippet || 'No abstract');
        const ft = s.fullTextOpened && s.fullTextExcerpt ? ` | FullText: ${s.fullTextExcerpt.slice(0, 500)}` : '';
        return `[${sid}] ${s.title} (${s.year}) | Class:${s.evidenceClass} | DOI:${s.doi || 'none'} | PMID:${s.pmid || 'none'} | Abstract: ${abs}${ft}`;
      }).join('\n')
    : 'No external peer-reviewed sources were retrieved for this query.';

  return [
    'You are ACTLEO\'s Evidence & Claim-Support Verification Agent.',
    'Audit the draft answer against the RETRIEVED SOURCES below. Do NOT rewrite the full answer.',
    'Check:',
    '1. Does each cited source abstract/full-text actually support the specific claim attached to it?',
    '2. Are there any unsupported empirical claims, overgeneralizations, or fabricated numbers/citations?',
    '3. Are Established Findings, Preliminary Evidence, Hypotheses, and Unknowns clearly separated?',
    'Return ONLY compact valid JSON with these exact keys:',
    '{"verified":true|false,"supportedClaimCount":0,"unsupportedClaims":["..."],"criticalChecks":["..."],"uncertainties":["..."]}',
    '',
    `USER REQUEST:\n${userMessage.slice(0, 1500)}`,
    '',
    `RETRIEVED SOURCES (WITH ABSTRACTS):\n${sourceLines}`,
    '',
    `DRAFT ANSWER:\n${draftReply.slice(0, 10000)}`
  ].join('\n');
}

function serializeSourcesForResponse(sources = []) {
  return sources.map((s, i) => ({
    sourceId: s.sourceId || `S${i + 1}`,
    database: s.database,
    evidenceClass: s.evidenceClass || 'peer_reviewed_verified',
    title: s.title,
    authors: s.authors,
    journal: s.journal,
    year: s.year,
    doi: s.doi || null,
    pmid: s.pmid || null,
    pmcid: s.pmcid || null,
    url: s.url || '',
    relevanceScore: s.relevanceScore ?? null,
    hasRealAbstract: Boolean(s.hasRealAbstract),
    fullTextOpened: Boolean(s.fullTextOpened),
    abstractSnippet: s.abstractSnippet || ''
  }));
}

function buildCompactResearchContext(originalQuestion, researchResult, partialReply) {
  return {
    originalQuestion: String(originalQuestion || '').slice(0, 1500),
    queryPlan: researchResult?.queryPlan || null,
    sources: (researchResult?.sources || []).slice(0, 6).map((s, i) => ({
      sourceId: s.sourceId || `S${i + 1}`,
      database: s.database,
      evidenceClass: s.evidenceClass,
      title: s.title,
      authors: s.authors,
      journal: s.journal,
      year: s.year,
      doi: s.doi || null,
      pmid: s.pmid || null,
      pmcid: s.pmcid || null,
      url: s.url || '',
      relevanceScore: s.relevanceScore ?? null,
      hasRealAbstract: Boolean(s.hasRealAbstract),
      fullTextOpened: Boolean(s.fullTextOpened),
      abstractText: String(s.abstractText || s.abstractSnippet || '').slice(0, 1000),
      fullTextExcerpt: String(s.fullTextExcerpt || '').slice(0, 500)
    })),
    toolExecutionLog: researchResult?.toolExecutionLog || [],
    databasesFailed: researchResult?.databasesFailed || [],
    rejectedCount: researchResult?.rejectedCount || 0,
    partialReplyTail: String(partialReply || '').slice(-1200),
    alreadyCoveredChars: String(partialReply || '').length
  };
}

export async function runBrainOrchestration({
  env,
  message,
  history = [],
  systemPrompt = '',
  image = null,
  attachment = null,
  tier = 'fast',
  providerMode = 'auto',
  autoResearch = true,
  callGeminiFn,
  callNvidiaFn = callNvidia,
  fetchFn = fetch
}) {
  const classification = classifyTask(message, {
    hasImage: Boolean(image),
    hasAttachment: Boolean(attachment),
    requestedTier: tier
  });

  // 1. Knowledge Retrieval + Scientific Research (in parallel when needed)
  let researchResult = null;
  let researchSources = [];
  let memoryItems = [];
  const parallelTasks = [];

  if (autoResearch && classification.needsResearch) {
    parallelTasks.push(
      searchPeerReviewedLiterature(message, fetchFn)
        .then(r => {
          researchResult = r;
          if (Array.isArray(r?.sources)) researchSources = r.sources;
        })
        .catch(err => {
          researchResult = {
            ok: false,
            error: err?.message || 'Research pipeline failed',
            sources: [],
            rejectedSources: [],
            rejectedCount: 0,
            databasesQueried: [],
            databasesSucceeded: [],
            databasesFailed: [{ database: 'ResearchPipeline', status: 'error', error: err?.message || 'Execution error' }],
            providerErrors: { research: err?.message || 'Execution error' },
            toolExecutionLog: []
          };
        })
    );
  }
  if (classification.domain !== 'trivial' && hasD1(env)) {
    parallelTasks.push(
      listMemories(env, { query: message, topK: 5 }, fetchFn)
        .then(r => { if (r?.ok && Array.isArray(r.items)) memoryItems = r.items; })
        .catch(() => {})
    );
  }
  if (parallelTasks.length) await Promise.all(parallelTasks);

  // 2. Primary Specialized Agent Call (Google Gemini)
  const fullSystemPrompt = buildAgentSystemPrompt(classification, systemPrompt, researchSources, memoryItems, researchResult);
  const primary = await invokeDualEngine(
    env,
    {
      message,
      history,
      systemPrompt: fullSystemPrompt,
      image,
      attachment,
      tier: classification.tier,
      maxOutputTokens: classification.tier === 'deep' ? 4096 : 2048
    },
    { providerMode, callGeminiFn, callNvidiaFn, fetchFn }
  );

  if (!primary.ok) {
    return {
      ok: false,
      error: primary.error || 'AI provider request failed.',
      errorCategory: primary.errorCategory || 'provider_error',
      attemptedModels: primary.attemptedModels || [],
      providerErrors: {
        ...(primary.providerErrors || { gemini: primary.error }),
        ...(researchResult?.providerErrors || {})
      },
      toolExecutionLog: researchResult?.toolExecutionLog || []
    };
  }

  let finalReply = primary.text;
  let criticalChecks = [];
  let uncertainties = [];
  let unsupportedClaims = [];
  let verificationRan = false;
  let totalCalls = 1;

  // 3. Deterministic Citation & Fabricated-DOI Audit (always runs on research queries)
  const citationAudit = classification.needsResearch
    ? auditEvidenceAndCitations(finalReply, researchSources)
    : {
        sanitizedReply: finalReply,
        verifiedCitations: [],
        fabricatedCitations: [],
        hasFabricatedCitations: false,
        citedSourceIds: [],
        totalSourcesAvailable: 0,
        citationAccuracy: null
      };

  if (citationAudit.hasFabricatedCitations) {
    finalReply = citationAudit.sanitizedReply;
    criticalChecks.push(`Removed unverified/fabricated citation(s) not present in retrieved sources: ${citationAudit.fabricatedCitations.join(', ')}.`);
  }

  // 4. Non-Truncating Structured Evidence Verification Pass (compact JSON — never re-emits full essay)
  const completeness = primary.completeness || detectOutputCompleteness(finalReply, primary.finishReason || 'STOP');

  if (classification.needsVerification && finalReply.length > 20) {
    const verifyRes = await invokeDualEngine(
      env,
      {
        message: buildEvidenceVerificationPrompt(message, finalReply, researchSources),
        history: [],
        systemPrompt: 'You are a strict scientific, logical, and evidence verifier. Output compact JSON only.',
        tier: 'fast',
        temperature: 0.1,
        maxOutputTokens: 900
      },
      { providerMode, callGeminiFn, callNvidiaFn, fetchFn }
    );
    totalCalls += 1;
    if (verifyRes.ok) {
      const parsed = parseJsonObject(verifyRes.text);
      if (parsed && typeof parsed === 'object') {
        verificationRan = true;
        if (Array.isArray(parsed.criticalChecks)) {
          criticalChecks.push(...parsed.criticalChecks.map(String).filter(Boolean).slice(0, 4));
        }
        if (Array.isArray(parsed.uncertainties)) {
          uncertainties.push(...parsed.uncertainties.map(String).filter(Boolean).slice(0, 4));
        }
        if (Array.isArray(parsed.unsupportedClaims)) {
          unsupportedClaims = parsed.unsupportedClaims.map(String).filter(Boolean).slice(0, 4);
        }
        // Backward compatibility: only apply refinedReply if explicitly returned AND not shorter/truncated
        if (typeof parsed.refinedReply === 'string' && parsed.refinedReply.trim().length >= Math.floor(finalReply.length * 0.7)) {
          const reAudit = classification.needsResearch
            ? auditEvidenceAndCitations(parsed.refinedReply.trim(), researchSources)
            : { sanitizedReply: parsed.refinedReply.trim() };
          finalReply = reAudit.sanitizedReply;
        }
      }
    }
  }

  // Re-evaluate completeness on finalReply (NEVER label an incomplete response as complete)
  const finalCompleteness = detectOutputCompleteness(finalReply, primary.finishReason || 'STOP');
  const warnings = [];
  if (primary.fallbackUsed && primary.fallbackFrom) {
    warnings.push(`Primary engine (${primary.fallbackFrom}) was temporarily unavailable; answered automatically using ${primary.providerUsed} (${primary.model}).`);
  }
  if (!finalCompleteness.complete) {
    warnings.push(`Response appears incomplete (${finalCompleteness.completionStatus}: ${finalCompleteness.signals.join(', ')}). Use Continue to finish without repeating previous text.`);
  }
  if (researchResult?.databasesFailed?.length) {
    warnings.push(`Some scientific databases were unavailable: ${researchResult.databasesFailed.map(d => `${d.database} (${d.error})`).join('; ')}.`);
  }

  const evidenceAudit = {
    verifiedCitations: citationAudit.verifiedCitations,
    fabricatedCitations: citationAudit.fabricatedCitations,
    hasFabricatedCitations: citationAudit.hasFabricatedCitations,
    citedSourceIds: citationAudit.citedSourceIds,
    citationAccuracy: citationAudit.citationAccuracy,
    unsupportedClaims,
    rejectedCandidateCount: researchResult?.rejectedCount || 0,
    abstractsRetrievedCount: researchResult?.abstractsRetrievedCount || 0,
    fullTextOpenedCount: researchResult?.fullTextOpenedCount || 0
  };

  const researchContext = (classification.needsResearch || !finalCompleteness.complete)
    ? buildCompactResearchContext(message, researchResult, finalReply)
    : null;

  return {
    ok: true,
    architecture: 'actleo-gemini-brain-v2',
    researchEngine: 'v3-verified',
    providerUsed: primary.providerUsed || 'gemini',
    fallbackUsed: Boolean(primary.fallbackUsed),
    modelUsed: primary.model,
    tierUsed: classification.tier,
    domain: classification.domain,
    complexity: classification.complexity,
    agentsUsed: classification.agents.map(id => AGENT_REGISTRY[id]?.name || id),
    geminiCallsUsed: totalCalls,
    verificationRan,
    reply: finalReply,
    isComplete: finalCompleteness.complete,
    completionStatus: finalCompleteness.completionStatus,
    finishReason: finalCompleteness.finishReason,
    truncationSignals: finalCompleteness.signals,
    responseMetrics: {
      charCount: finalCompleteness.charCount,
      estimatedTokens: finalCompleteness.estimatedTokens,
      outputTokens: primary.usage?.outputTokens ?? null
    },
    criticalChecks: [...new Set(criticalChecks)].slice(0, 6),
    uncertainties: [...new Set(uncertainties)].slice(0, 6),
    evidenceAudit,
    retrievedSources: serializeSourcesForResponse(researchSources),
    rejectedSources: (researchResult?.rejectedSources || []).slice(0, 8),
    toolExecutionLog: researchResult?.toolExecutionLog || [],
    researchContext,
    retrievedMemoryCount: memoryItems.length,
    usage: primary.usage || null,
    warnings,
    providerErrors: researchResult?.providerErrors || {}
  };
}

export async function continueBrainResponse({
  env,
  continuationContext,
  systemPrompt = '',
  tier = 'deep',
  providerMode = 'auto',
  callGeminiFn,
  callNvidiaFn = callNvidia,
  fetchFn = fetch
}) {
  const ctx = continuationContext && typeof continuationContext === 'object' ? continuationContext : {};
  const originalQuestion = String(ctx.originalQuestion || '').trim();
  const partialReply = String(ctx.partialReply || ctx.partialReplyTail || '').trim();
  const sources = Array.isArray(ctx.sources) ? ctx.sources : [];

  if (!partialReply) {
    return { ok: false, status: 400, error: 'continuationContext.partialReply (or partialReplyTail) is required.' };
  }

  const classification = {
    domain: sources.length ? 'research' : 'reasoning',
    complexity: 'high',
    tier: tier === 'fast' ? 'fast' : 'deep',
    needsResearch: sources.length > 0,
    needsVerification: false,
    agents: ['central_orchestrator', 'scientific_research', 'final_response']
  };

  const fullSystemPrompt = buildAgentSystemPrompt(classification, systemPrompt, sources, [], {
    databasesFailed: ctx.databasesFailed || [],
    rejectedCount: ctx.rejectedCount || 0
  });

  const contPrompt = [
    'CONTINUATION TASK (STRICT NON-REPETITION):',
    'Continue the incomplete response below starting IMMEDIATELY from the exact cutoff point.',
    'RULES:',
    '1. Do NOT repeat the opening, headings, or any sentences already written.',
    '2. Preserve exact scientific accuracy and cite ONLY [S1]..[Sn] from VERIFIED RETRIEVED EVIDENCE.',
    '3. Complete the remaining sections cleanly and end with proper terminal punctuation.',
    '',
    originalQuestion ? `ORIGINAL QUESTION:\n${originalQuestion.slice(0, 1200)}` : '',
    '',
    `ALREADY WRITTEN (ENDING AT CUTOFF):\n${partialReply.slice(-2400)}`
  ].filter(Boolean).join('\n');

  const res = await invokeDualEngine(
    env,
    {
      message: contPrompt,
      history: [],
      systemPrompt: fullSystemPrompt,
      tier: classification.tier,
      maxOutputTokens: 3072
    },
    { providerMode, callGeminiFn, callNvidiaFn, fetchFn }
  );

  if (!res.ok) {
    return {
      ok: false,
      status: 502,
      error: 'Gemini continuation request failed.',
      errorCategory: res.errorCategory || 'provider_error',
      attemptedModels: res.attemptedModels || [],
      providerErrors: { gemini: res.error }
    };
  }

  const deduped = deduplicateContinuationOverlap(partialReply, res.text);
  const citationAudit = sources.length
    ? auditEvidenceAndCitations(deduped, sources)
    : {
        sanitizedReply: deduped,
        verifiedCitations: [],
        fabricatedCitations: [],
        hasFabricatedCitations: false,
        citedSourceIds: [],
        totalSourcesAvailable: 0,
        citationAccuracy: null
      };

  const finalChunk = citationAudit.sanitizedReply;
  const completeness = detectOutputCompleteness(finalChunk, res.finishReason || 'STOP');
  const combinedTail = `${partialReply.slice(-1200)}\n${finalChunk}`.slice(-1200);

  return {
    ok: true,
    architecture: 'actleo-gemini-brain-v2',
    researchEngine: 'v3-verified',
    isContinuation: true,
    providerUsed: res.providerUsed || 'gemini',
    modelUsed: res.model,
    tierUsed: classification.tier,
    reply: finalChunk,
    isComplete: completeness.complete,
    completionStatus: completeness.completionStatus,
    finishReason: completeness.finishReason,
    truncationSignals: completeness.signals,
    responseMetrics: {
      charCount: completeness.charCount,
      estimatedTokens: completeness.estimatedTokens,
      outputTokens: res.usage?.outputTokens ?? null
    },
    evidenceAudit: {
      verifiedCitations: citationAudit.verifiedCitations,
      fabricatedCitations: citationAudit.fabricatedCitations,
      hasFabricatedCitations: citationAudit.hasFabricatedCitations,
      citedSourceIds: citationAudit.citedSourceIds,
      citationAccuracy: citationAudit.citationAccuracy,
      unsupportedClaims: []
    },
    retrievedSources: serializeSourcesForResponse(sources),
    toolExecutionLog: ctx.toolExecutionLog || [],
    researchContext: {
      ...ctx,
      partialReplyTail: combinedTail,
      alreadyCoveredChars: (ctx.alreadyCoveredChars || partialReply.length) + finalChunk.length
    },
    warnings: completeness.complete ? [] : [`Continuation still incomplete (${completeness.completionStatus}). Tap Continue again.`],
    providerErrors: {}
  };
}

export async function generateAutonomousPlan({ env, objective, context = '', callGeminiFn, fetchFn = fetch }) {
  const cleanObj = String(objective || '').trim().slice(0, 1500);
  if (!cleanObj) return { ok: false, status: 400, error: 'objective is required.' };

  const prompt = [
    'Create a controlled autonomous execution plan following:',
    'OBJECTIVE -> ANALYSIS -> SUBTASKS & DEPENDENCIES -> TOOLS -> APPROVAL GATES -> VERIFICATION -> RECOVERY -> NEXT ACTION.',
    'Mandatory rule: Any step involving spending money, publishing content, sending external messages, deleting data, or production edits MUST set "requiresApproval": true.',
    'Return ONLY valid JSON:',
    '{"objective":"...","analysis":"...","steps":[{"id":1,"title":"...","tool":"...","dependsOn":[],"requiresApproval":false,"verification":"...","recovery":"..."}],"nextAction":"..."}',
    '',
    `OBJECTIVE: ${cleanObj}`,
    context ? `CONTEXT: ${String(context).slice(0, 1500)}` : ''
  ].filter(Boolean).join('\n');

  const res = await callGeminiFn(
    env,
    {
      message: prompt,
      history: [],
      systemPrompt: 'You are ACTLEO\'s Strategic Planning & Autonomous Execution Agent. Output strict JSON only.',
      tier: 'deep',
      temperature: 0.2,
      maxOutputTokens: 2048
    },
    fetchFn
  );

  if (!res.ok) {
    return { ok: false, status: 502, error: res.error, errorCategory: res.errorCategory || 'provider_error' };
  }

  const parsed = parseJsonObject(res.text);
  if (!parsed || !Array.isArray(parsed.steps)) {
    return {
      ok: true,
      status: 200,
      modelUsed: res.model,
      plan: {
        objective: cleanObj,
        analysis: 'Structured JSON parse fallback; inspect raw plan below.',
        steps: [{ id: 1, title: res.text.slice(0, 600), tool: 'manual_review', dependsOn: [], requiresApproval: true, verification: 'User review', recovery: 'Adjust objective' }],
        nextAction: 'Review and approve step 1.'
      }
    };
  }

  const riskyRe = /\b(pay|spend|buy|purchase|publish|post|send|email|whatsapp|sms|delete|remove|drop|deploy|production|transfer|upi|bank)\b/i;
  const safeSteps = parsed.steps.slice(0, 12).map((st, idx) => ({
    id: Number(st.id) || (idx + 1),
    title: String(st.title || `Step ${idx + 1}`).slice(0, 240),
    tool: String(st.tool || 'analysis').slice(0, 60),
    dependsOn: Array.isArray(st.dependsOn) ? st.dependsOn : [],
    requiresApproval: Boolean(st.requiresApproval) || riskyRe.test(`${st.title || ''} ${st.tool || ''}`),
    verification: String(st.verification || 'Verify output against objective').slice(0, 200),
    recovery: String(st.recovery || 'Report failure and request user guidance').slice(0, 200)
  }));

  return {
    ok: true,
    status: 200,
    modelUsed: res.model,
    plan: {
      objective: String(parsed.objective || cleanObj),
      analysis: String(parsed.analysis || ''),
      steps: safeSteps,
      nextAction: String(parsed.nextAction || 'Approve the first actionable step.')
    }
  };
}

// --- MODULE: src/worker.js ---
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


// --- EMBEDDED ACE v5 FRONTEND ASSETS ---
const EMBEDDED_INDEX_HTML = "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n  <meta charset=\"UTF-8\" />\n  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no\" />\n  <meta name=\"theme-color\" content=\"#050b14\" />\n  <meta name=\"mobile-web-app-capable\" content=\"yes\" />\n  <meta name=\"apple-mobile-web-app-capable\" content=\"yes\" />\n  <meta name=\"apple-mobile-web-app-status-bar-style\" content=\"black-translucent\" />\n  <meta name=\"apple-mobile-web-app-title\" content=\"Actleo\" />\n  <title>Ace \u2014 Personal AI Companion</title>\n  <link rel=\"manifest\" href=\"/manifest.json\" />\n  <link rel=\"icon\" type=\"image/png\" sizes=\"192x192\" href=\"/icon-192.png\" />\n  <link rel=\"apple-touch-icon\" href=\"/icon-192.png\" />\n  <script src=\"https://cdn.tailwindcss.com/3.4.17\"></script>\n  <script src=\"https://unpkg.com/lucide@0.460.0/dist/umd/lucide.min.js\"></script>\n  <script src=\"https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js\"></script>\n  <style>\n    :root {\n      --bg: #050b14;\n      --surface: rgba(13, 23, 38, 0.78);\n      --surface-solid: #0d1726;\n      --border: rgba(56, 189, 248, 0.16);\n      --accent: #38bdf8;\n      --cyan: #22d3ee;\n    }\n\n    * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }\n\n    html, body {\n      margin: 0;\n      padding: 0;\n      height: 100%;\n      background-color: var(--bg);\n      color: #f0f9ff;\n      font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;\n      background-image:\n        radial-gradient(circle at 50% 0%, rgba(34, 211, 238, 0.11) 0%, transparent 52%),\n        radial-gradient(circle at 85% 90%, rgba(168, 85, 247, 0.08) 0%, transparent 45%);\n      overflow: hidden;\n    }\n\n    .glass {\n      background: var(--surface);\n      border: 1px solid var(--border);\n      backdrop-filter: blur(16px);\n      -webkit-backdrop-filter: blur(16px);\n    }\n\n    .nav-item {\n      color: #64748b;\n      transition: color 0.18s ease, transform 0.18s ease;\n    }\n    .nav-item.active {\n      color: #22d3ee;\n    }\n    .nav-item.active .nav-pill {\n      background: rgba(34, 211, 238, 0.14);\n    }\n\n    .orb-glow {\n      box-shadow: 0 0 32px rgba(34, 211, 238, 0.28), inset 0 0 20px rgba(34, 211, 238, 0.18);\n    }\n    .orb-glow.speaking {\n      box-shadow: 0 0 42px rgba(56, 189, 248, 0.55), inset 0 0 24px rgba(56, 189, 248, 0.3);\n    }\n    .orb-glow.listening {\n      box-shadow: 0 0 42px rgba(16, 185, 129, 0.55), inset 0 0 24px rgba(16, 185, 129, 0.3);\n    }\n\n    .scroll-clean::-webkit-scrollbar { width: 5px; height: 5px; }\n    .scroll-clean::-webkit-scrollbar-track { background: transparent; }\n    .scroll-clean::-webkit-scrollbar-thumb { background: rgba(56, 189, 248, 0.22); border-radius: 9999px; }\n  </style>\n</head>\n<body class=\"antialiased\">\n  <div class=\"h-full max-w-4xl mx-auto flex flex-col\">\n\n    <!-- MINIMAL TOP APP BAR -->\n    <header class=\"shrink-0 px-4 py-3 flex items-center justify-between border-b border-sky-400/10 bg-slate-950/60 backdrop-blur-md\">\n      <div class=\"flex items-center gap-2.5\">\n        <div class=\"w-8 h-8 rounded-full bg-cyan-500/15 border border-cyan-400/50 flex items-center justify-center\">\n          <div id=\"headerDot\" class=\"w-3 h-3 rounded-full bg-cyan-400 shadow-[0_0_12px_#22d3ee]\"></div>\n        </div>\n        <div>\n          <div class=\"flex items-center gap-2\">\n            <span class=\"text-sm font-semibold tracking-wider text-white\">Ace</span>\n            <span id=\"brainChip\" class=\"hidden\"></span>\n          </div>\n          <p id=\"headerSubtitle\" class=\"text-[11px] text-slate-400 leading-none mt-0.5\">Online</p>\n        </div>\n      </div>\n\n      <div class=\"flex items-center gap-1.5\">\n        <button id=\"installAppBtn\" type=\"button\" class=\"hidden items-center gap-1 px-2.5 py-1.5 rounded-full bg-cyan-400 text-slate-950 text-xs font-semibold hover:bg-cyan-300 transition cursor-pointer\">\n          <i data-lucide=\"smartphone\" class=\"w-3.5 h-3.5\"></i>\n          <span>Install</span>\n        </button>\n\n        <button id=\"backToAceBtn\" type=\"button\" class=\"hidden items-center gap-1 px-2.5 py-1.5 rounded-full bg-cyan-400/20 border border-cyan-300/40 text-cyan-200 text-xs font-semibold hover:bg-cyan-400/30 transition cursor-pointer\" title=\"Back to Ace\">\u2190 Ace</button>\n        <button id=\"smartAdvanceBtn\" type=\"button\" class=\"px-2.5 py-1.5 rounded-full glass text-xs font-semibold text-cyan-200 hover:border-cyan-400/50 transition cursor-pointer\" title=\"Open Smart Advance Menu\">\u26a1 Smart</button>\n        <button id=\"langToggleBtn\" type=\"button\" class=\"px-2.5 py-1.5 rounded-full glass text-xs font-medium text-sky-200 hover:border-cyan-400/40 transition cursor-pointer\" title=\"Switch English / Tamil\">\n          <span id=\"langToggleLabel\">EN</span>\n        </button>\n\n        <button id=\"voiceToggleBtn\" type=\"button\" class=\"p-2 rounded-full glass text-cyan-300 hover:border-cyan-400/40 transition cursor-pointer\" title=\"Toggle Voice Output\">\n          <i data-lucide=\"volume-2\" class=\"w-4 h-4\" id=\"voiceIcon\"></i>\n        </button>\n\n        <button id=\"openSettingsBtn\" type=\"button\" class=\"p-2 rounded-full glass text-slate-300 hover:text-cyan-300 hover:border-cyan-400/40 transition cursor-pointer\" title=\"Settings & Phone Install\">\n          <i data-lucide=\"settings-2\" class=\"w-4 h-4\"></i>\n        </button>\n      </div>\n    </header>\n\n    <!-- MAIN SCROLLABLE APP VIEWS -->\n    <main class=\"flex-1 overflow-hidden relative flex flex-col\">\n      <!-- FLOATING FOCUS TIMER PILL (Hidden until active) -->\n      <div id=\"timerBanner\" class=\"hidden shrink-0 mx-4 mt-2 px-3.5 py-2 rounded-2xl glass border border-cyan-400/35 flex items-center justify-between gap-2 z-20\">\n        <div class=\"flex items-center gap-2\">\n          <span class=\"w-2 h-2 rounded-full bg-cyan-400 animate-pulse\"></span>\n          <span id=\"timerLabel\" class=\"text-xs font-semibold text-white\">Focus Timer</span>\n          <span id=\"timerClock\" class=\"text-sm font-bold text-cyan-300 tabular-nums\">25:00</span>\n        </div>\n        <div class=\"flex items-center gap-1.5\">\n          <button id=\"timerPauseBtn\" type=\"button\" class=\"px-2.5 py-1 rounded-lg bg-slate-800 text-slate-200 text-[11px] font-medium cursor-pointer\">Pause</button>\n          <button id=\"timerStopBtn\" type=\"button\" class=\"px-2.5 py-1 rounded-lg bg-rose-500/20 text-rose-200 text-[11px] font-medium cursor-pointer\">Stop</button>\n        </div>\n      </div>\n\n      <!-- VIEW 1: ASSISTANT (HOME \u2014 GROK-STYLE PURE 3D STAGE + ON-DEMAND CHAT) -->\n      <section id=\"view-home\" class=\"app-view flex-1 flex flex-col overflow-hidden relative\">\n        <!-- Centered 3D Companion Stage (expands full-height when chat is hidden, compacts smoothly when chatting) -->\n        <div id=\"stageWrapper\" class=\"flex-1 flex flex-col items-center justify-center px-4 transition-all duration-300\">\n          <div id=\"arcOrbBtn\" role=\"button\" tabindex=\"0\" class=\"relative w-64 h-64 flex items-center justify-center cursor-pointer select-none transition-all duration-300\" title=\"Tap or drag Actleo to interact\">\n            <canvas id=\"arcOrbCanvas\" class=\"w-full h-full block\"></canvas>\n          </div>\n\n          <div class=\"flex flex-col items-center text-center mt-1\">\n            <div id=\"orbStatusTitle\" class=\"text-sm font-semibold text-cyan-200 tracking-wide\">Actleo</div>\n            <div id=\"orbStatusSub\" class=\"text-xs text-slate-400 mt-0.5\">Tap Talk or type below</div>\n          </div>\n\n          <div class=\"mt-4 flex items-center justify-center gap-2\">\n            <button id=\"petTalkBtn\" type=\"button\" class=\"px-5 py-2.5 rounded-full text-xs font-semibold bg-gradient-to-r from-cyan-400 to-indigo-400 text-slate-950 hover:opacity-95 shadow-[0_0_24px_rgba(34,211,238,0.35)] cursor-pointer flex items-center gap-1.5\">\n              <i data-lucide=\"mic\" class=\"w-4 h-4\"></i>\n              <span>Talk to Ace</span>\n            </button>\n            <button id=\"handsFreeBtn\" type=\"button\" class=\"px-3.5 py-2.5 rounded-full glass text-xs font-medium text-sky-200 hover:border-cyan-400/50 transition cursor-pointer\" title=\"Auto-listen after Actleo speaks\">\n              Hands-Free: Off\n            </button>\n            <button id=\"stopSpeechBtn\" type=\"button\" class=\"hidden px-3.5 py-2.5 rounded-full bg-rose-500/20 border border-rose-400/40 text-rose-200 text-xs font-medium cursor-pointer\">\n              Stop Voice\n            </button>\n            <button id=\"toggleChatBtn\" type=\"button\" class=\"hidden px-3.5 py-2.5 rounded-full glass text-xs text-sky-200 hover:border-cyan-400/50 cursor-pointer\">\n              Hide Chat\n            </button>\n          </div>\n        </div>\n\n        <!-- Grok-Style Chat Drawer (hidden initially; slides in automatically once you speak or send a message!) -->\n        <div id=\"chatDrawer\" class=\"hidden flex-1 min-h-0 flex-col border-t border-sky-400/15 bg-slate-950/55 backdrop-blur-md\">\n          <div id=\"chatFeed\" class=\"flex-1 overflow-y-auto px-4 py-3 space-y-3 scroll-clean\"></div>\n        </div>\n\n        <!-- Clean Pill Input Bar with Photo Vision -->\n        <form id=\"chatForm\" class=\"shrink-0 px-4 pb-3 pt-2 bg-slate-950/40 space-y-2\">\n          <div id=\"imgPreviewBar\" class=\"hidden items-center justify-between gap-2 px-3 py-1.5 rounded-xl bg-slate-900/95 border border-cyan-400/30\">\n            <div class=\"flex items-center gap-2 min-w-0\">\n              <img id=\"imgPreviewThumb\" alt=\"Attached\" class=\"w-9 h-9 rounded-lg object-cover border border-sky-400/30 shrink-0\" />\n              <span class=\"text-xs text-cyan-200 truncate\">Photo ready \u2014 ask Actleo about it</span>\n            </div>\n            <button id=\"clearImgBtn\" type=\"button\" class=\"px-2 py-1 rounded-lg bg-slate-800 text-slate-300 text-xs cursor-pointer\">\u00d7</button>\n          </div>\n          <input id=\"cameraInput\" type=\"file\" accept=\"image/*\" class=\"hidden\" />\n          <input id=\"docUploadInput\" type=\"file\" accept=\".pdf,.txt,.md,.csv,.json,.js,.py,.html,.css,.sql,.xml,application/pdf,text/plain,text/csv\" class=\"hidden\" />\n          <div id=\"docPreviewBar\" class=\"hidden items-center justify-between gap-2 px-3 py-1.5 rounded-xl bg-slate-900/90 border border-cyan-400/30 text-[11px] text-cyan-200 mb-1.5\">\n            <span id=\"docPreviewName\" class=\"truncate\">Attached file</span>\n            <button id=\"clearDocBtn\" type=\"button\" class=\"text-slate-400 hover:text-white text-xs cursor-pointer\">Remove</button>\n          </div>\n          <div class=\"flex items-center gap-1.5 rounded-2xl bg-slate-900/95 border border-sky-400/25 px-2.5 py-1.5 focus-within:border-cyan-400/70 transition\">\n            <button id=\"cameraBtn\" type=\"button\" class=\"p-2 rounded-xl text-cyan-300 hover:bg-cyan-500/15 transition cursor-pointer\" title=\"Snap or upload photo for Actleo Vision\">\n              <i data-lucide=\"camera\" class=\"w-4 h-4\"></i>\n            </button>\n            <button id=\"docUploadBtn\" type=\"button\" class=\"p-2 rounded-xl text-sky-300 hover:bg-sky-500/15 transition cursor-pointer\" title=\"Attach PDF, CSV, TXT, or code file\">\n              <i data-lucide=\"paperclip\" class=\"w-4 h-4\"></i>\n            </button>\n            <input id=\"chatInput\" type=\"text\" autocomplete=\"off\" placeholder=\"Ask Ace anything...\" class=\"flex-1 min-w-0 bg-transparent py-2 text-sm text-white placeholder-slate-400 focus:outline-none\" />\n            <button id=\"micInputBtn\" type=\"button\" class=\"p-2 rounded-xl text-cyan-300 hover:bg-cyan-500/15 transition cursor-pointer\" title=\"Voice Input\">\n              <i data-lucide=\"mic\" class=\"w-4 h-4\"></i>\n            </button>\n            <button type=\"submit\" class=\"px-3.5 py-2 rounded-xl bg-cyan-400 text-slate-950 font-semibold text-xs hover:bg-cyan-300 transition cursor-pointer flex items-center gap-1\">\n              <span>Send</span>\n              <i data-lucide=\"arrow-up\" class=\"w-3.5 h-3.5\"></i>\n            </button>\n          </div>\n        </form>\n      </section>\n\n            <!-- VIEW 2: NEURAL BRAIN & TRAINING -->\n      <section id=\"view-brain\" class=\"app-view hidden flex-1 overflow-y-auto px-4 py-4 space-y-4 scroll-clean\">\n        <!-- Secure Server-Side AI Gateway Card (Phase 1) -->\n        <div class=\"glass rounded-2xl p-4 space-y-3\">\n          <div class=\"flex items-center justify-between gap-2\">\n            <div>\n              <h2 class=\"text-sm font-semibold text-white\">Secure AI Backend Gateway</h2>\n              <p class=\"text-xs text-slate-400\">API keys live only in Cloudflare Worker secrets \u2014 never in browser storage.</p>\n            </div>\n            <span id=\"llmStatusPill\" class=\"text-[11px] px-2.5 py-0.5 rounded-full bg-slate-800 text-slate-300\">Checking...</span>\n          </div>\n          <div class=\"grid grid-cols-2 gap-2 text-xs\">\n            <div class=\"rounded-xl bg-slate-950/80 border border-sky-400/15 px-3 py-2 flex items-center justify-between\">\n              <span class=\"text-slate-300\">Gemini Secret</span>\n              <span id=\"geminiHealthPill\" class=\"text-[11px] font-semibold text-slate-400\">Checking</span>\n            </div>\n            <div class=\"rounded-xl bg-slate-950/80 border border-sky-400/15 px-3 py-2 flex items-center justify-between\">\n              <span class=\"text-slate-300\">Gemini Brain</span>\n              <span id=\"brainTierPill\" class=\"text-[11px] font-semibold text-cyan-300\">Fast Tier</span>\n            </div>\n          </div>\n          <form id=\"gatewayTokenForm\" class=\"flex flex-col sm:flex-row gap-2\">\n            <input id=\"gatewayTokenInput\" type=\"password\" autocomplete=\"off\" placeholder=\"Optional Server Access Token (saved on this device)\" class=\"flex-1 rounded-xl bg-slate-950/90 border border-sky-400/25 px-3 py-2 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-cyan-400\" />\n            <div class=\"flex gap-2\">\n              <button type=\"submit\" class=\"flex-1 sm:flex-none px-3.5 py-2 rounded-xl bg-cyan-400 text-slate-950 font-semibold text-xs hover:bg-cyan-300 cursor-pointer\">Apply</button>\n              <button type=\"button\" id=\"checkHealthBtn\" class=\"px-3 py-2 rounded-xl bg-slate-800 border border-sky-400/25 text-sky-200 text-xs font-semibold hover:border-cyan-400 cursor-pointer\">Health</button>\n              <button type=\"button\" id=\"testKeyBtn\" class=\"px-3 py-2 rounded-xl bg-emerald-500/20 border border-emerald-400/40 text-emerald-200 text-xs font-semibold hover:bg-emerald-500/30 cursor-pointer\">Test Live</button>\n            </div>\n          </form>\n          <p id=\"apiDiagText\" class=\"text-[11px] text-slate-400 hidden\"></p>\n          <div class=\"pt-2 border-t border-sky-400/15 flex items-center justify-between gap-2\">\n            <div>\n              <p class=\"text-xs font-semibold text-cyan-300\">AI Engine (Gemini + NVIDIA NIM)</p>\n              <p class=\"text-[11px] text-slate-400\">Auto fails over to NVIDIA NIM if Gemini hits 503/429.</p>\n            </div>\n            <select id=\"providerModeSelect\" class=\"rounded-xl bg-slate-950/90 border border-sky-400/30 px-2.5 py-1.5 text-xs text-cyan-200 focus:outline-none focus:border-cyan-400 cursor-pointer\">\n              <option value=\"auto\">Auto (Gemini + NVIDIA)</option>\n              <option value=\"gemini\">Gemini Only</option>\n              <option value=\"nvidia\">NVIDIA NIM</option>\n            </select>\n          </div>\n          <div class=\"pt-2 border-t border-sky-400/15 flex items-center justify-between gap-2\">\n            <div>\n              <p class=\"text-xs font-semibold text-emerald-300\">Biotech Research &amp; Coding Pro Mode</p>\n              <p class=\"text-[11px] text-slate-400\">Peer-reviewed science, Socratic tutor, Java/Python/CS &amp; create-on-order.</p>\n            </div>\n            <button type=\"button\" id=\"biotechModeBtn\" class=\"px-3 py-1.5 rounded-full bg-emerald-500/20 border border-emerald-400/40 text-emerald-200 text-xs font-semibold cursor-pointer\">ON</button>\n          </div>\n        </div>\n\n        <!-- Context Rules, Memory Retrieval & Gemini Brain Mode Card (No Fake Training) -->\n        <div class=\"glass rounded-2xl p-4 space-y-3\">\n          <div class=\"flex items-center justify-between gap-2 flex-wrap\">\n            <div>\n              <div class=\"flex items-center gap-2\">\n                <h2 class=\"text-sm font-semibold text-white\">Custom Rules &amp; Brain Mode</h2>\n                <span id=\"masterBadge\" class=\"text-[10px] px-2 py-0.5 rounded-full bg-cyan-400/20 border border-cyan-300/40 text-cyan-200 font-semibold\">Gemini Brain</span>\n              </div>\n              <p id=\"trainMetaText\" class=\"text-xs text-slate-400\">Stored rules &amp; memories are retrieved by relevance (does not modify AI model weights).</p>\n            </div>\n            <div class=\"flex items-center gap-2\">\n              <button id=\"masterUnlockBtn\" type=\"button\" class=\"px-3 py-1.5 rounded-xl bg-cyan-400/20 border border-cyan-300/40 text-cyan-200 font-semibold text-xs hover:bg-cyan-400/30 cursor-pointer\">Deep Mode: ON</button>\n              <button id=\"runTrainBtn\" type=\"button\" class=\"px-3.5 py-1.5 rounded-xl bg-emerald-400 text-slate-950 font-semibold text-xs hover:bg-emerald-300 cursor-pointer\">Audit Memory</button>\n              <button id=\"exportMemoryBtn\" type=\"button\" class=\"px-3 py-1.5 rounded-xl bg-slate-800 border border-sky-400/25 text-sky-200 font-semibold text-xs hover:border-cyan-400 cursor-pointer\">Backup JSON</button>\n            </div>\n          </div>\n          <div class=\"rounded-xl bg-slate-950/75 border border-sky-400/15 px-3 py-2 text-[11px] text-slate-300 flex items-center justify-between gap-2\">\n            <span id=\"trainStageText\">Structured memory active (6 buckets \u2022 relevance retrieval)</span>\n            <span id=\"trainPctText\" class=\"text-cyan-300 font-semibold\">Verified</span>\n          </div>\n          <form id=\"teachForm\" class=\"grid grid-cols-1 sm:grid-cols-12 gap-2 pt-1\">\n            <input id=\"teachTrigger\" type=\"text\" placeholder=\"When I ask (e.g., my project)\" class=\"sm:col-span-5 rounded-xl bg-slate-950/90 border border-sky-400/20 px-3 py-2 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-cyan-400\" />\n            <input id=\"teachAnswer\" type=\"text\" placeholder=\"Ace replies...\" class=\"sm:col-span-5 rounded-xl bg-slate-950/90 border border-sky-400/20 px-3 py-2 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-cyan-400\" />\n            <button type=\"submit\" class=\"sm:col-span-2 py-2 rounded-xl bg-purple-500/25 border border-purple-400/40 text-purple-200 font-semibold text-xs hover:bg-purple-500/35 cursor-pointer\">Teach</button>\n          </form>\n          <div id=\"trainedList\" class=\"space-y-1.5\"></div>\n          <div class=\"pt-3 mt-2 border-t border-sky-400/15 space-y-2\">\n            <div class=\"flex items-center justify-between gap-2 flex-wrap\">\n              <div>\n                <p class=\"text-xs font-semibold text-cyan-300\">Import Memory from ChatGPT</p>\n                <p class=\"text-[11px] text-slate-400\">Paste your ChatGPT memory bullet list or load a .txt / .json file.</p>\n              </div>\n              <div class=\"flex items-center gap-1.5\">\n                <button id=\"copyChatgptPromptBtn\" type=\"button\" class=\"px-2.5 py-1 rounded-lg bg-slate-800 border border-sky-400/25 text-[11px] text-sky-200 hover:border-cyan-400 cursor-pointer\">Copy Prompt</button>\n                <label class=\"px-2.5 py-1 rounded-lg bg-slate-800 border border-sky-400/25 text-[11px] text-cyan-200 hover:border-cyan-400 cursor-pointer\">\n                  Load File\n                  <input id=\"chatgptImportFile\" type=\"file\" accept=\".txt,.md,.json\" class=\"hidden\" />\n                </label>\n              </div>\n            </div>\n            <textarea id=\"chatgptImportText\" rows=\"3\" placeholder=\"Paste bullet points from ChatGPT here (one memory per line)...\" class=\"w-full rounded-xl bg-slate-950/90 border border-sky-400/20 px-3 py-2 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-cyan-400\"></textarea>\n            <div class=\"flex items-center justify-between gap-2\">\n              <span id=\"chatgptImportStatus\" class=\"text-[11px] text-slate-400\">Duplicates are automatically skipped.</span>\n              <button id=\"chatgptImportBtn\" type=\"button\" class=\"px-3.5 py-1.5 rounded-xl bg-cyan-400 text-slate-950 font-semibold text-xs hover:bg-cyan-300 cursor-pointer\">Import into Ace</button>\n            </div>\n          </div>\n        </div>\n\n        <!-- Long-Term Memory Vault -->\n        <div class=\"glass rounded-2xl p-4 space-y-3\">\n          <div class=\"flex items-center justify-between\">\n            <h2 class=\"text-sm font-semibold text-white\">Long-Term Memory</h2>\n            <span id=\"memCountText\" class=\"text-xs text-cyan-300\">1 stored</span>\n          </div>\n          <form id=\"memoryForm\" class=\"flex gap-2\">\n            <input id=\"memoryInput\" type=\"text\" placeholder=\"Add a preference, goal, or fact to remember...\" class=\"flex-1 rounded-xl bg-slate-950/90 border border-sky-400/20 px-3 py-2 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-cyan-400\" />\n            <button type=\"submit\" class=\"px-3.5 py-2 rounded-xl bg-cyan-500/20 border border-cyan-400/40 text-cyan-200 font-semibold text-xs hover:bg-cyan-500/30 cursor-pointer\">Save</button>\n          </form>\n          <div id=\"memoryList\" class=\"space-y-2\"></div>\n        </div>\n\n        <!-- Preferences, Deep Research & Probability Predictor -->\n        <div class=\"glass rounded-2xl p-4 space-y-3\">\n          <div class=\"flex items-center justify-between gap-2\">\n            <div>\n              <h2 class=\"text-sm font-semibold text-white\">Preferences &amp; Outcome Predictor</h2>\n              <p class=\"text-[11px] text-slate-400\">Uses your preferences, deep research, statistics &amp; probability to predict results.</p>\n            </div>\n            <button type=\"button\" id=\"predictModeBtn\" class=\"px-3 py-1 rounded-full bg-violet-500/20 border border-violet-400/40 text-violet-200 text-xs font-semibold cursor-pointer\">ON</button>\n          </div>\n          <form id=\"prefForm\" class=\"flex gap-2\">\n            <input id=\"prefInput\" type=\"text\" placeholder=\"Add preference (e.g., low budget, Python first, wet-lab focus)...\" class=\"flex-1 rounded-xl bg-slate-950/90 border border-sky-400/20 px-3 py-2 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-violet-400\" />\n            <button type=\"submit\" class=\"px-3.5 py-2 rounded-xl bg-violet-500/25 border border-violet-400/40 text-violet-200 font-semibold text-xs hover:bg-violet-500/35 cursor-pointer\">Add</button>\n          </form>\n          <div id=\"prefList\" class=\"flex flex-wrap gap-1.5\"></div>\n          <form id=\"predictForm\" class=\"flex flex-col sm:flex-row gap-2 pt-2 border-t border-sky-400/15\">\n            <input id=\"predictTopicInput\" type=\"text\" placeholder=\"Predict outcome (e.g., enzyme assay at pH 7, project success rate)...\" class=\"flex-1 rounded-xl bg-slate-950/90 border border-sky-400/25 px-3 py-2 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-cyan-400\" />\n            <button type=\"submit\" id=\"runPredictBtn\" class=\"px-4 py-2 rounded-xl bg-gradient-to-r from-violet-400 to-cyan-400 text-slate-950 font-semibold text-xs hover:opacity-90 cursor-pointer whitespace-nowrap\">Deep Predict</button>\n          </form>\n        </div>\n      </section>\n\n      <!-- VIEW 3: WEB SEARCH & POSSIBILITIES -->\n      <section id=\"view-search\" class=\"app-view hidden flex-1 overflow-y-auto px-4 py-4 space-y-4 scroll-clean\">\n        <div class=\"glass rounded-2xl p-4 space-y-3\">\n          <div class=\"flex items-center justify-between gap-2\">\n            <h2 class=\"text-sm font-semibold text-white\">Peer-Reviewed Scientific Search</h2>\n            <span class=\"text-[10px] px-2 py-0.5 rounded-full bg-emerald-500/15 border border-emerald-400/30 text-emerald-300\">No Wikipedia</span>\n          </div>\n          <form id=\"searchForm\" class=\"flex gap-2\">\n            <input id=\"searchInput\" type=\"text\" placeholder=\"Search PubMed / Europe PMC / Crossref papers...\" class=\"flex-1 rounded-xl bg-slate-950/90 border border-sky-400/25 px-3.5 py-2 text-sm text-white placeholder-slate-500 focus:outline-none focus:border-cyan-400\" />\n            <button type=\"submit\" class=\"px-4 py-2 rounded-xl bg-cyan-400 text-slate-950 font-semibold text-xs hover:bg-cyan-300 cursor-pointer\">Scan</button>\n          </form>\n          <div class=\"flex flex-wrap gap-1.5\">\n            <button type=\"button\" data-eng=\"pubmed\" class=\"eng-btn text-xs px-3 py-1 rounded-full bg-slate-900 border border-emerald-400/25 text-emerald-200 hover:border-emerald-400 cursor-pointer\">PubMed \u2197</button>\n            <button type=\"button\" data-eng=\"epmc\" class=\"eng-btn text-xs px-3 py-1 rounded-full bg-slate-900 border border-emerald-400/25 text-emerald-200 hover:border-emerald-400 cursor-pointer\">Europe PMC \u2197</button>\n            <button type=\"button\" data-eng=\"scholar\" class=\"eng-btn text-xs px-3 py-1 rounded-full bg-slate-900 border border-sky-400/20 text-sky-200 hover:border-cyan-400 cursor-pointer\">Scholar \u2197</button>\n            <button type=\"button\" data-eng=\"ncbi\" class=\"eng-btn text-xs px-3 py-1 rounded-full bg-slate-900 border border-sky-400/20 text-sky-200 hover:border-cyan-400 cursor-pointer\">NCBI \u2197</button>\n            <button type=\"button\" data-eng=\"cochrane\" class=\"eng-btn text-xs px-3 py-1 rounded-full bg-slate-900 border border-sky-400/20 text-sky-200 hover:border-cyan-400 cursor-pointer\">Cochrane \u2197</button>\n            <button type=\"button\" data-eng=\"sciencedirect\" class=\"eng-btn text-xs px-3 py-1 rounded-full bg-slate-900 border border-sky-400/20 text-sky-200 hover:border-cyan-400 cursor-pointer\">ScienceDirect \u2197</button>\n          </div>\n        </div>\n\n        <div class=\"space-y-3\">\n          <div class=\"flex items-center justify-between px-1\">\n            <h3 class=\"text-xs font-semibold uppercase tracking-wider text-slate-400\">Ranked Possibilities</h3>\n            <button id=\"speakPossBtn\" type=\"button\" class=\"text-xs text-cyan-300 hover:text-cyan-200 cursor-pointer\">\ud83d\udd0a Read Aloud</button>\n          </div>\n          <div id=\"possList\" class=\"space-y-2.5\"></div>\n        </div>\n\n        <div class=\"space-y-3\">\n          <div class=\"flex items-center justify-between px-1\">\n            <h3 class=\"text-xs font-semibold uppercase tracking-wider text-slate-400\">Live Web Intel</h3>\n            <span id=\"webStatusText\" class=\"text-[11px] text-cyan-300\">Ready</span>\n          </div>\n          <div id=\"webIntelList\" class=\"space-y-2.5\"></div>\n        </div>\n      </section>\n\n      <!-- VIEW 4: CREATIVE STUDIO & AI HUB -->\n      <section id=\"view-ai\" class=\"app-view hidden flex-1 overflow-y-auto px-4 py-4 space-y-4 scroll-clean\">\n        <!-- ACTLEO CREATIVE STUDIO ($0 Free Tier: Photo Gen, Photo Editor, Video Editor, Video Gen) -->\n        <div class=\"glass rounded-2xl p-4 space-y-3 border border-cyan-400/30\">\n          <div class=\"flex items-center justify-between gap-2\">\n            <div>\n              <h2 class=\"text-sm font-semibold text-white\">Ace Creative Studio ($0)</h2>\n              <p class=\"text-[11px] text-slate-400\">Free AI Photo Gen (Workers AI), Photo Editor, Video Editor &amp; Motion Video Gen.</p>\n            </div>\n            <span class=\"px-2 py-0.5 rounded-full bg-emerald-500/15 border border-emerald-400/30 text-emerald-300 text-[10px] font-semibold\">4 Tools</span>\n          </div>\n\n          <!-- Studio Sub-Tabs -->\n          <div class=\"grid grid-cols-4 gap-1.5\">\n            <button type=\"button\" data-studio-tab=\"genImg\" class=\"studio-tab-btn px-2 py-1.5 rounded-xl bg-cyan-400 text-slate-950 font-semibold text-[11px] cursor-pointer\">Photo Gen</button>\n            <button type=\"button\" data-studio-tab=\"editImg\" class=\"studio-tab-btn px-2 py-1.5 rounded-xl bg-slate-900 border border-sky-400/20 text-slate-300 font-medium text-[11px] cursor-pointer\">Photo Edit</button>\n            <button type=\"button\" data-studio-tab=\"editVid\" class=\"studio-tab-btn px-2 py-1.5 rounded-xl bg-slate-900 border border-sky-400/20 text-slate-300 font-medium text-[11px] cursor-pointer\">Video Edit</button>\n            <button type=\"button\" data-studio-tab=\"genVid\" class=\"studio-tab-btn px-2 py-1.5 rounded-xl bg-slate-900 border border-sky-400/20 text-slate-300 font-medium text-[11px] cursor-pointer\">Video Gen</button>\n          </div>\n\n          <!-- TAB 1: AI PHOTO GENERATOR (Cloudflare Workers AI Free Tier) -->\n          <div id=\"studioPane-genImg\" class=\"studio-pane space-y-2.5\">\n            <textarea id=\"imgGenPrompt\" rows=\"2\" placeholder=\"Describe the photo to generate (e.g., futuristic glowing DNA helix in a modern biotech lab, cinematic lighting)...\" class=\"w-full rounded-xl bg-slate-950/90 border border-sky-400/20 px-3 py-2 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-cyan-400\"></textarea>\n            <div class=\"flex gap-2\">\n              <button id=\"imgGenRunBtn\" type=\"button\" class=\"flex-1 px-3 py-2 rounded-xl bg-cyan-400 text-slate-950 font-semibold text-xs hover:bg-cyan-300 cursor-pointer\">Generate Photo (Free)</button>\n            </div>\n            <div id=\"imgGenStatus\" class=\"text-[11px] text-slate-400\"></div>\n            <div id=\"imgGenResultWrap\" class=\"hidden space-y-2\">\n              <img id=\"imgGenPreview\" alt=\"Generated AI Photo\" class=\"w-full rounded-xl border border-cyan-400/30 bg-slate-950\" />\n              <div class=\"flex flex-wrap gap-2\">\n                <button id=\"imgGenDownloadBtn\" type=\"button\" class=\"px-3 py-1.5 rounded-xl bg-emerald-400 text-slate-950 font-semibold text-xs cursor-pointer\">Download</button>\n                <button id=\"imgGenToEditorBtn\" type=\"button\" class=\"px-3 py-1.5 rounded-xl bg-slate-800 border border-sky-400/30 text-cyan-200 text-xs font-medium cursor-pointer\">Open in Photo Editor</button>\n                <button id=\"imgGenToVidBtn\" type=\"button\" class=\"px-3 py-1.5 rounded-xl bg-slate-800 border border-violet-400/30 text-violet-200 text-xs font-medium cursor-pointer\">Animate to Video</button>\n              </div>\n            </div>\n          </div>\n\n          <!-- TAB 2: PHOTO EDITOR (HTML5 Canvas) -->\n          <div id=\"studioPane-editImg\" class=\"studio-pane hidden space-y-2.5\">\n            <input id=\"photoEditFile\" type=\"file\" accept=\"image/*\" class=\"hidden\" />\n            <div class=\"flex flex-wrap gap-2\">\n              <button id=\"photoEditUploadBtn\" type=\"button\" class=\"px-3 py-1.5 rounded-xl bg-cyan-400 text-slate-950 font-semibold text-xs cursor-pointer\">Choose Photo</button>\n              <button id=\"photoRotateBtn\" type=\"button\" class=\"px-2.5 py-1.5 rounded-xl bg-slate-800 text-slate-200 text-xs cursor-pointer\">Rotate 90\u00b0</button>\n              <button id=\"photoFlipBtn\" type=\"button\" class=\"px-2.5 py-1.5 rounded-xl bg-slate-800 text-slate-200 text-xs cursor-pointer\">Flip</button>\n              <button id=\"photoResetBtn\" type=\"button\" class=\"px-2.5 py-1.5 rounded-xl bg-slate-800 text-slate-300 text-xs cursor-pointer\">Reset</button>\n            </div>\n            <canvas id=\"photoEditCanvas\" class=\"w-full max-h-64 object-contain rounded-xl bg-slate-950 border border-sky-400/20\"></canvas>\n            <div class=\"grid grid-cols-2 gap-2 text-[11px] text-slate-300\">\n              <label class=\"space-y-1\">Brightness <input id=\"peBright\" type=\"range\" min=\"40\" max=\"180\" value=\"100\" class=\"w-full accent-cyan-400\" /></label>\n              <label class=\"space-y-1\">Contrast <input id=\"peContrast\" type=\"range\" min=\"40\" max=\"180\" value=\"100\" class=\"w-full accent-cyan-400\" /></label>\n              <label class=\"space-y-1\">Saturation <input id=\"peSat\" type=\"range\" min=\"0\" max=\"200\" value=\"100\" class=\"w-full accent-cyan-400\" /></label>\n              <label class=\"space-y-1\">Blur <input id=\"peBlur\" type=\"range\" min=\"0\" max=\"8\" value=\"0\" class=\"w-full accent-cyan-400\" /></label>\n            </div>\n            <div class=\"flex flex-wrap gap-1.5\">\n              <button type=\"button\" data-pe-preset=\"none\" class=\"pe-preset-btn px-2.5 py-1 rounded-lg bg-slate-800 text-[11px] text-slate-200 cursor-pointer\">Normal</button>\n              <button type=\"button\" data-pe-preset=\"bw\" class=\"pe-preset-btn px-2.5 py-1 rounded-lg bg-slate-800 text-[11px] text-slate-200 cursor-pointer\">B&amp;W</button>\n              <button type=\"button\" data-pe-preset=\"vintage\" class=\"pe-preset-btn px-2.5 py-1 rounded-lg bg-slate-800 text-[11px] text-slate-200 cursor-pointer\">Vintage</button>\n              <button type=\"button\" data-pe-preset=\"vivid\" class=\"pe-preset-btn px-2.5 py-1 rounded-lg bg-slate-800 text-[11px] text-slate-200 cursor-pointer\">Vivid</button>\n            </div>\n            <input id=\"peOverlayText\" type=\"text\" placeholder=\"Optional caption / text overlay on photo...\" class=\"w-full rounded-xl bg-slate-950/90 border border-sky-400/20 px-3 py-1.5 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-cyan-400\" />\n            <div class=\"flex flex-wrap gap-2\">\n              <button id=\"photoDownloadBtn\" type=\"button\" class=\"px-3 py-1.5 rounded-xl bg-emerald-400 text-slate-950 font-semibold text-xs cursor-pointer\">Download PNG</button>\n              <button id=\"photoAskVisionBtn\" type=\"button\" class=\"px-3 py-1.5 rounded-xl bg-slate-800 border border-cyan-400/30 text-cyan-200 text-xs font-medium cursor-pointer\">Ask Ace Vision</button>\n            </div>\n          </div>\n\n          <!-- TAB 3: VIDEO EDITOR (Trim, Speed, Filter, Mute, Snapshot, Export WebM) -->\n          <div id=\"studioPane-editVid\" class=\"studio-pane hidden space-y-2.5\">\n            <input id=\"videoEditFile\" type=\"file\" accept=\"video/*\" class=\"hidden\" />\n            <div class=\"flex flex-wrap gap-2 items-center\">\n              <button id=\"videoEditUploadBtn\" type=\"button\" class=\"px-3 py-1.5 rounded-xl bg-cyan-400 text-slate-950 font-semibold text-xs cursor-pointer\">Choose Video</button>\n              <span id=\"videoEditInfo\" class=\"text-[11px] text-slate-400\">No video loaded</span>\n            </div>\n            <video id=\"videoEditPlayer\" controls playsinline class=\"w-full max-h-56 rounded-xl bg-slate-950 border border-sky-400/20\"></video>\n            <div class=\"grid grid-cols-2 gap-2 text-[11px] text-slate-300\">\n              <label class=\"space-y-1\">Start (sec) <input id=\"veStart\" type=\"number\" min=\"0\" step=\"0.5\" value=\"0\" class=\"w-full rounded-lg bg-slate-950 border border-sky-400/20 px-2 py-1 text-xs text-white\" /></label>\n              <label class=\"space-y-1\">End (sec) <input id=\"veEnd\" type=\"number\" min=\"0\" step=\"0.5\" value=\"10\" class=\"w-full rounded-lg bg-slate-950 border border-sky-400/20 px-2 py-1 text-xs text-white\" /></label>\n              <label class=\"space-y-1\">Speed\n                <select id=\"veSpeed\" class=\"w-full rounded-lg bg-slate-950 border border-sky-400/20 px-2 py-1 text-xs text-white\">\n                  <option value=\"0.5\">0.5x Slow</option>\n                  <option value=\"1\" selected>1x Normal</option>\n                  <option value=\"1.5\">1.5x Fast</option>\n                  <option value=\"2\">2x Speed</option>\n                </select>\n              </label>\n              <label class=\"space-y-1\">Filter\n                <select id=\"veFilter\" class=\"w-full rounded-lg bg-slate-950 border border-sky-400/20 px-2 py-1 text-xs text-white\">\n                  <option value=\"none\">Normal</option>\n                  <option value=\"grayscale(100%)\">Black &amp; White</option>\n                  <option value=\"sepia(80%) contrast(105%)\">Warm Vintage</option>\n                  <option value=\"saturate(165%) contrast(115%)\">Vivid</option>\n                  <option value=\"contrast(140%) brightness(105%)\">High Contrast</option>\n                </select>\n              </label>\n            </div>\n            <label class=\"flex items-center gap-2 text-xs text-slate-300\">\n              <input id=\"veMute\" type=\"checkbox\" class=\"accent-cyan-400\" /> Mute audio in preview\n            </label>\n            <div class=\"flex flex-wrap gap-2\">\n              <button id=\"veSnapshotBtn\" type=\"button\" class=\"px-3 py-1.5 rounded-xl bg-slate-800 border border-sky-400/30 text-cyan-200 text-xs font-medium cursor-pointer\">Capture Frame PNG</button>\n              <button id=\"veExportBtn\" type=\"button\" class=\"px-3 py-1.5 rounded-xl bg-emerald-400 text-slate-950 font-semibold text-xs cursor-pointer\">Export Edited Clip (WebM)</button>\n            </div>\n            <div id=\"veStatus\" class=\"text-[11px] text-slate-400\"></div>\n          </div>\n\n          <!-- TAB 4: PHOTO-TO-VIDEO MOTION GENERATOR ($0 In-Browser Engine) -->\n          <div id=\"studioPane-genVid\" class=\"studio-pane hidden space-y-2.5\">\n            <input id=\"vidGenPhotosInput\" type=\"file\" accept=\"image/*\" multiple class=\"hidden\" />\n            <div class=\"flex flex-wrap gap-2 items-center\">\n              <button id=\"vidGenPickPhotosBtn\" type=\"button\" class=\"px-3 py-1.5 rounded-xl bg-cyan-400 text-slate-950 font-semibold text-xs cursor-pointer\">+ Add Photos (1\u20135)</button>\n              <button id=\"vidGenClearBtn\" type=\"button\" class=\"px-2.5 py-1.5 rounded-xl bg-slate-800 text-slate-300 text-xs cursor-pointer\">Clear</button>\n              <span id=\"vidGenCount\" class=\"text-[11px] text-slate-400\">0 photo(s) queued</span>\n            </div>\n            <input id=\"vidGenCaption\" type=\"text\" placeholder=\"Optional video title / caption overlay...\" class=\"w-full rounded-xl bg-slate-950/90 border border-sky-400/20 px-3 py-1.5 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-cyan-400\" />\n            <div class=\"grid grid-cols-2 gap-2 text-[11px] text-slate-300\">\n              <label class=\"space-y-1\">Motion Style\n                <select id=\"vidGenMotion\" class=\"w-full rounded-lg bg-slate-950 border border-sky-400/20 px-2 py-1 text-xs text-white\">\n                  <option value=\"zoomIn\">Cinematic Zoom In</option>\n                  <option value=\"zoomOut\">Zoom Out</option>\n                  <option value=\"panRight\">Smooth Pan</option>\n                </select>\n              </label>\n              <label class=\"space-y-1\">Seconds per Photo\n                <select id=\"vidGenSec\" class=\"w-full rounded-lg bg-slate-950 border border-sky-400/20 px-2 py-1 text-xs text-white\">\n                  <option value=\"2.5\">2.5s</option>\n                  <option value=\"4\" selected>4s</option>\n                  <option value=\"6\">6s</option>\n                </select>\n              </label>\n            </div>\n            <button id=\"vidGenRenderBtn\" type=\"button\" class=\"w-full px-3 py-2 rounded-xl bg-violet-400 text-slate-950 font-semibold text-xs hover:bg-violet-300 cursor-pointer\">Generate Motion Video (Free WebM)</button>\n            <div id=\"vidGenStatus\" class=\"text-[11px] text-slate-400\"></div>\n            <div id=\"vidGenOutWrap\" class=\"hidden space-y-2\">\n              <video id=\"vidGenPreview\" controls playsinline class=\"w-full max-h-56 rounded-xl bg-slate-950 border border-violet-400/30\"></video>\n              <a id=\"vidGenDownloadLink\" download=\"actleo-generated-video.webm\" class=\"inline-block px-3 py-1.5 rounded-xl bg-emerald-400 text-slate-950 font-semibold text-xs\">Download Video (.webm)</a>\n            </div>\n          </div>\n        </div>\n        <div class=\"glass rounded-2xl p-4 space-y-3\">\n          <div class=\"flex items-center justify-between\">\n            <div>\n              <h2 class=\"text-sm font-semibold text-white\">Connected AI Platforms</h2>\n              <p class=\"text-xs text-slate-400\">Type one prompt and launch it across any AI tool.</p>\n            </div>\n            <button id=\"openAddToolBtn\" type=\"button\" class=\"px-3 py-1.5 rounded-xl bg-cyan-400 text-slate-950 font-semibold text-xs hover:bg-cyan-300 cursor-pointer\">+ Add Tool</button>\n          </div>\n          <div class=\"flex gap-2\">\n            <input id=\"broadcastInput\" type=\"text\" placeholder=\"Prompt to copy &amp; send to any AI...\" class=\"flex-1 rounded-xl bg-slate-950/90 border border-sky-400/20 px-3 py-2 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-cyan-400\" />\n            <button id=\"copyPromptBtn\" type=\"button\" class=\"px-3 py-2 rounded-xl bg-slate-800 text-cyan-200 text-xs font-medium hover:bg-slate-700 cursor-pointer\">Copy</button>\n          </div>\n        </div>\n\n        <div id=\"platformsGrid\" class=\"grid grid-cols-1 sm:grid-cols-2 gap-3\"></div>\n      </section>\n\n      <!-- VIEW 5: ORDERS & TASKS -->\n      <section id=\"view-tasks\" class=\"app-view hidden flex-1 overflow-y-auto px-4 py-4 space-y-4 scroll-clean\">\n        <!-- Controlled Autonomous Planner (Phase 6) -->\n        <div class=\"glass rounded-2xl p-4 space-y-3 border border-cyan-400/25\">\n          <div class=\"flex items-center justify-between gap-2\">\n            <div>\n              <h2 class=\"text-sm font-semibold text-white\">Controlled Autonomous Planner</h2>\n              <p class=\"text-[11px] text-slate-400\">Decomposes complex goals with dependencies, verification &amp; mandatory approval gates.</p>\n            </div>\n            <span class=\"px-2 py-0.5 rounded-full bg-cyan-500/15 border border-cyan-400/30 text-cyan-200 text-[10px] font-semibold\">Gemini Agent</span>\n          </div>\n          <div class=\"flex gap-2\">\n            <input id=\"autonomyObjectiveInput\" type=\"text\" placeholder=\"Enter a goal (e.g., Plan PCR primer validation &amp; literature review)...\" class=\"flex-1 rounded-xl bg-slate-950/90 border border-sky-400/20 px-3 py-2 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-cyan-400\" />\n            <button id=\"runAutonomyPlanBtn\" type=\"button\" class=\"px-3.5 py-2 rounded-xl bg-cyan-400 text-slate-950 font-semibold text-xs hover:bg-cyan-300 cursor-pointer\">Plan</button>\n          </div>\n          <div id=\"autonomyPlanOutput\" class=\"hidden rounded-xl bg-slate-950/90 border border-slate-700/70 p-3 text-xs text-slate-200 space-y-2 max-h-64 overflow-y-auto scroll-clean\"></div>\n        </div>\n        <!-- Biotech Research Project Tracker (15-Step Engine) -->\n        <div class=\"glass rounded-2xl p-4 space-y-3\">\n          <div class=\"flex items-center justify-between gap-2\">\n            <div>\n              <h2 class=\"text-sm font-semibold text-white\">Biotech Research Project (15-Step)</h2>\n              <p class=\"text-[11px] text-slate-400\">Saves your project and actively runs the next digital research step.</p>\n            </div>\n            <span id=\"biotechStepBadge\" class=\"text-[11px] px-2.5 py-0.5 rounded-full bg-emerald-500/20 text-emerald-300 font-semibold\">Step 1/15</span>\n          </div>\n          <div class=\"space-y-2\">\n            <input id=\"biotechTitleInput\" type=\"text\" placeholder=\"Project Title (e.g., Enzyme kinetics of plant amylase)\" class=\"w-full rounded-xl bg-slate-950/90 border border-sky-400/20 px-3 py-2 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-emerald-400\" />\n            <input id=\"biotechHypInput\" type=\"text\" placeholder=\"Hypothesis or Research Gap...\" class=\"w-full rounded-xl bg-slate-950/90 border border-sky-400/20 px-3 py-2 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-emerald-400\" />\n            <div class=\"flex flex-col sm:flex-row gap-2\">\n              <select id=\"biotechStepSelect\" class=\"flex-1 rounded-xl bg-slate-950/90 border border-sky-400/20 px-3 py-2 text-xs text-white focus:outline-none focus:border-emerald-400\">\n                <option value=\"1\">Step 1 \u2014 Research Objective</option>\n                <option value=\"2\">Step 2 \u2014 Literature Investigation</option>\n                <option value=\"3\">Step 3 \u2014 Established Knowledge</option>\n                <option value=\"4\">Step 4 \u2014 Research Gaps</option>\n                <option value=\"5\">Step 5 \u2014 Research Questions</option>\n                <option value=\"6\">Step 6 \u2014 Testable Hypotheses</option>\n                <option value=\"7\">Step 7 \u2014 Scientific Feasibility</option>\n                <option value=\"8\">Step 8 \u2014 Materials, Equipment &amp; Budget</option>\n                <option value=\"9\">Step 9 \u2014 Experimental Methodology</option>\n                <option value=\"10\">Step 10 \u2014 Controls, Variables &amp; Observations</option>\n                <option value=\"11\">Step 11 \u2014 Lab Safety &amp; Ethics Review</option>\n                <option value=\"12\">Step 12 \u2014 Execution Schedule</option>\n                <option value=\"13\">Step 13 \u2014 Digital Research Tasks</option>\n                <option value=\"14\">Step 14 \u2014 Experimental Data Analysis</option>\n                <option value=\"15\">Step 15 \u2014 Next Research Action</option>\n              </select>\n              <button type=\"button\" id=\"biotechRunStepBtn\" class=\"px-4 py-2 rounded-xl bg-emerald-400 text-slate-950 font-semibold text-xs hover:bg-emerald-300 cursor-pointer whitespace-nowrap\">Save &amp; Run Next Step</button>\n            </div>\n          </div>\n        </div>\n\n        <!-- Tasks -->\n        <div class=\"glass rounded-2xl p-4 space-y-3\">\n          <div class=\"flex items-center justify-between\">\n            <h2 class=\"text-sm font-semibold text-white\">Assistant Tasks</h2>\n            <button id=\"speakTasksBtn\" type=\"button\" class=\"text-xs text-cyan-300 hover:text-cyan-200 cursor-pointer\">\ud83d\udd0a Read Tasks</button>\n          </div>\n          <form id=\"taskForm\" class=\"flex gap-2\">\n            <input id=\"taskInput\" type=\"text\" placeholder=\"Add a new task or reminder...\" class=\"flex-1 rounded-xl bg-slate-950/90 border border-sky-400/20 px-3 py-2 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-cyan-400\" />\n            <button type=\"submit\" class=\"px-3.5 py-2 rounded-xl bg-emerald-400 text-slate-950 font-semibold text-xs hover:bg-emerald-300 cursor-pointer\">Add</button>\n          </form>\n          <div id=\"tasksList\" class=\"space-y-2\"></div>\n        </div>\n\n        <!-- Quick Focus Timer & Daily Briefing -->\n        <div class=\"glass rounded-2xl p-4 space-y-3\">\n          <div class=\"flex items-center justify-between\">\n            <h2 class=\"text-sm font-semibold text-white\">Focus Timer &amp; Daily Briefing</h2>\n            <button id=\"runBriefingBtn\" type=\"button\" class=\"px-3 py-1 rounded-full bg-cyan-500/15 border border-cyan-400/35 text-cyan-200 text-xs font-medium cursor-pointer\">\u2600 Daily Briefing</button>\n          </div>\n          <div class=\"grid grid-cols-3 gap-2\">\n            <button type=\"button\" data-timer-min=\"5\" class=\"quick-timer-btn px-3 py-2 rounded-xl bg-slate-950/90 border border-sky-400/20 text-xs font-semibold text-cyan-200 hover:border-cyan-400/50 cursor-pointer\">\u23f1 5 min</button>\n            <button type=\"button\" data-timer-min=\"15\" class=\"quick-timer-btn px-3 py-2 rounded-xl bg-slate-950/90 border border-sky-400/20 text-xs font-semibold text-cyan-200 hover:border-cyan-400/50 cursor-pointer\">\u23f1 15 min</button>\n            <button type=\"button\" data-timer-min=\"25\" class=\"quick-timer-btn px-3 py-2 rounded-xl bg-slate-950/90 border border-sky-400/20 text-xs font-semibold text-cyan-200 hover:border-cyan-400/50 cursor-pointer\">\u23f1 25 min</button>\n          </div>\n        </div>\n\n        <!-- Smart Voice Notes & Auto-Summary -->\n        <div class=\"glass rounded-2xl p-4 space-y-3\">\n          <div class=\"flex items-center justify-between\">\n            <h2 class=\"text-sm font-semibold text-white\">Voice Notes</h2>\n            <button id=\"summarizeNotesBtn\" type=\"button\" class=\"px-3 py-1 rounded-full bg-indigo-500/20 border border-indigo-400/40 text-indigo-200 text-xs font-medium cursor-pointer\">\u2728 Summarize</button>\n          </div>\n          <form id=\"noteForm\" class=\"flex gap-2\">\n            <input id=\"noteInput\" type=\"text\" placeholder=\"Save a quick note or idea...\" class=\"flex-1 rounded-xl bg-slate-950/90 border border-sky-400/20 px-3 py-2 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-cyan-400\" />\n            <button type=\"submit\" class=\"px-3.5 py-2 rounded-xl bg-cyan-400 text-slate-950 font-semibold text-xs hover:bg-cyan-300 cursor-pointer\">Save</button>\n          </form>\n          <div id=\"notesList\" class=\"space-y-2\"></div>\n        </div>\n\n        <!-- Immutable Command Ledger -->\n        <div class=\"glass rounded-2xl p-4 space-y-3\">\n          <div class=\"flex items-center justify-between\">\n            <div>\n              <h2 class=\"text-sm font-semibold text-white\">Immutable Order Ledger</h2>\n              <p class=\"text-xs text-slate-400\">Your exact commands are never overwritten.</p>\n            </div>\n            <span id=\"orderCountPill\" class=\"text-xs px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-300\">0 orders</span>\n          </div>\n          <div id=\"ordersList\" class=\"space-y-2\"></div>\n        </div>\n      </section>\n\n      <!-- GAME ASSISTANT HUB (FULL GAMING TOOL) -->\n      <section id=\"view-game\" class=\"app-view hidden h-full overflow-y-auto scroll-clean px-4 py-4 space-y-4 pb-8\">\n        <!-- Header & Mid-Match Voice Mode -->\n        <div class=\"glass rounded-2xl p-4 space-y-3\">\n          <div class=\"flex items-center justify-between gap-2 flex-wrap\">\n            <div>\n              <h2 class=\"text-sm font-semibold text-white\">\ud83c\udfae Ace Game Hub</h2>\n              <p class=\"text-[11px] text-slate-400\">Diagnostics, Aim Warmup, Sensitivity Tuner, Match Tracker &amp; Voice Coach</p>\n            </div>\n            <button id=\"gameVoiceModeToggle\" type=\"button\" class=\"px-3 py-1.5 rounded-xl bg-slate-800 border border-sky-400/25 text-xs font-semibold text-sky-200 hover:border-cyan-400 cursor-pointer\">Mid-Match Voice: OFF</button>\n          </div>\n          <!-- Pre-Match Live Diagnostics -->\n          <div class=\"grid grid-cols-3 gap-2\">\n            <button id=\"gamePingBtn\" type=\"button\" class=\"rounded-xl bg-slate-950/80 border border-sky-400/20 px-2.5 py-2 text-left hover:border-cyan-400 cursor-pointer\">\n              <div class=\"text-[10px] text-slate-400\">Network Ping</div>\n              <div id=\"gamePingVal\" class=\"text-xs font-semibold text-cyan-300 mt-0.5\">Tap to test</div>\n            </button>\n            <button id=\"gameHzBtn\" type=\"button\" class=\"rounded-xl bg-slate-950/80 border border-sky-400/20 px-2.5 py-2 text-left hover:border-cyan-400 cursor-pointer\">\n              <div class=\"text-[10px] text-slate-400\">Display Hz</div>\n              <div id=\"gameHzVal\" class=\"text-xs font-semibold text-emerald-300 mt-0.5\">Tap to check</div>\n            </button>\n            <div class=\"rounded-xl bg-slate-950/80 border border-sky-400/20 px-2 py-2 flex flex-col justify-between\">\n              <div class=\"text-[10px] text-slate-400\">Stereo Audio</div>\n              <div class=\"flex items-center gap-1 mt-0.5\">\n                <button id=\"gameAudioLeftBtn\" type=\"button\" class=\"flex-1 py-0.5 rounded bg-cyan-500/20 text-[10px] text-cyan-200 font-semibold cursor-pointer\">L</button>\n                <button id=\"gameAudioCenterBtn\" type=\"button\" class=\"flex-1 py-0.5 rounded bg-sky-500/20 text-[10px] text-sky-200 font-semibold cursor-pointer\">C</button>\n                <button id=\"gameAudioRightBtn\" type=\"button\" class=\"flex-1 py-0.5 rounded bg-purple-500/20 text-[10px] text-purple-200 font-semibold cursor-pointer\">R</button>\n              </div>\n            </div>\n          </div>\n        </div>\n\n        <!-- 20-Second Aim & Reaction Warmup Trainer -->\n        <div class=\"glass rounded-2xl p-4 space-y-2.5\">\n          <div class=\"flex items-center justify-between gap-2\">\n            <div>\n              <h3 class=\"text-xs font-semibold text-white\">\ud83c\udfaf Aim &amp; Reaction Warmup (20s)</h3>\n              <p id=\"gameAimStats\" class=\"text-[11px] text-slate-400\">Tap Start to measure reaction speed (ms) &amp; accuracy.</p>\n            </div>\n            <button id=\"gameAimStartBtn\" type=\"button\" class=\"px-3 py-1.5 rounded-xl bg-cyan-400 text-slate-950 font-semibold text-xs hover:bg-cyan-300 cursor-pointer\">Start Drill</button>\n          </div>\n          <div id=\"gameAimArena\" class=\"relative w-full h-44 rounded-xl bg-slate-950/90 border border-cyan-400/25 overflow-hidden select-none touch-none\">\n            <div id=\"gameAimHint\" class=\"absolute inset-0 flex items-center justify-center text-xs text-slate-500\">Targets will appear here</div>\n            <button id=\"gameAimTarget\" type=\"button\" class=\"hidden absolute w-11 h-11 rounded-full bg-gradient-to-br from-cyan-300 to-emerald-400 shadow-[0_0_18px_#22d3ee] border-2 border-white cursor-pointer\"></button>\n          </div>\n        </div>\n\n        <!-- Sensitivity Profile Saver & Auto-Tuner Wizard -->\n        <div class=\"glass rounded-2xl p-4 space-y-3\">\n          <div class=\"flex items-center justify-between gap-2\">\n            <div>\n              <h3 class=\"text-xs font-semibold text-white\">\ud83c\udf9b Sensitivity Profiles &amp; Auto-Tuner</h3>\n              <p class=\"text-[11px] text-slate-400\">Save presets &amp; auto-calibrate drag headshots.</p>\n            </div>\n          </div>\n          <div class=\"grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs\">\n            <label class=\"bg-slate-950/80 border border-sky-400/15 rounded-xl p-2\"><span class=\"text-[10px] text-slate-400\">General</span><input id=\"sensGeneral\" type=\"number\" min=\"0\" max=\"200\" value=\"185\" class=\"w-full bg-transparent text-white font-semibold focus:outline-none\" /></label>\n            <label class=\"bg-slate-950/80 border border-sky-400/15 rounded-xl p-2\"><span class=\"text-[10px] text-slate-400\">Red Dot</span><input id=\"sensRedDot\" type=\"number\" min=\"0\" max=\"200\" value=\"175\" class=\"w-full bg-transparent text-white font-semibold focus:outline-none\" /></label>\n            <label class=\"bg-slate-950/80 border border-sky-400/15 rounded-xl p-2\"><span class=\"text-[10px] text-slate-400\">2x Scope</span><input id=\"sens2x\" type=\"number\" min=\"0\" max=\"200\" value=\"165\" class=\"w-full bg-transparent text-white font-semibold focus:outline-none\" /></label>\n            <label class=\"bg-slate-950/80 border border-sky-400/15 rounded-xl p-2\"><span class=\"text-[10px] text-slate-400\">4x Scope</span><input id=\"sens4x\" type=\"number\" min=\"0\" max=\"200\" value=\"155\" class=\"w-full bg-transparent text-white font-semibold focus:outline-none\" /></label>\n            <label class=\"bg-slate-950/80 border border-sky-400/15 rounded-xl p-2\"><span class=\"text-[10px] text-slate-400\">Sniper</span><input id=\"sensSniper\" type=\"number\" min=\"0\" max=\"200\" value=\"110\" class=\"w-full bg-transparent text-white font-semibold focus:outline-none\" /></label>\n            <label class=\"bg-slate-950/80 border border-sky-400/15 rounded-xl p-2\"><span class=\"text-[10px] text-slate-400\">Free Look</span><input id=\"sensFreeLook\" type=\"number\" min=\"0\" max=\"200\" value=\"140\" class=\"w-full bg-transparent text-white font-semibold focus:outline-none\" /></label>\n            <label class=\"bg-slate-950/80 border border-sky-400/15 rounded-xl p-2\"><span class=\"text-[10px] text-slate-400\">DPI</span><input id=\"sensDpi\" type=\"number\" min=\"200\" max=\"1440\" value=\"480\" class=\"w-full bg-transparent text-white font-semibold focus:outline-none\" /></label>\n            <label class=\"bg-slate-950/80 border border-sky-400/15 rounded-xl p-2\"><span class=\"text-[10px] text-slate-400\">Fire Btn %</span><input id=\"sensFireBtn\" type=\"number\" min=\"20\" max=\"100\" value=\"52\" class=\"w-full bg-transparent text-white font-semibold focus:outline-none\" /></label>\n          </div>\n          <!-- 1-Tap Auto-Tuner -->\n          <div class=\"flex flex-wrap gap-1.5\">\n            <button id=\"tuneOverHeadBtn\" type=\"button\" class=\"px-2.5 py-1 rounded-lg bg-amber-500/20 border border-amber-400/35 text-[11px] text-amber-200 cursor-pointer\">\u2191 Over Head (-4)</button>\n            <button id=\"tuneStuckChestBtn\" type=\"button\" class=\"px-2.5 py-1 rounded-lg bg-emerald-500/20 border border-emerald-400/35 text-[11px] text-emerald-200 cursor-pointer\">\u2193 Stuck on Chest (+5)</button>\n            <button id=\"tuneSlowTurnBtn\" type=\"button\" class=\"px-2.5 py-1 rounded-lg bg-cyan-500/20 border border-cyan-400/35 text-[11px] text-cyan-200 cursor-pointer\">\u21bb Slow Turn (+6)</button>\n          </div>\n          <div class=\"flex gap-2\">\n            <input id=\"sensPresetName\" type=\"text\" placeholder=\"Preset name (e.g., Ranked OneTap)\" class=\"flex-1 rounded-xl bg-slate-950/90 border border-sky-400/20 px-3 py-1.5 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-cyan-400\" />\n            <button id=\"sensSaveBtn\" type=\"button\" class=\"px-3.5 py-1.5 rounded-xl bg-cyan-400 text-slate-950 font-semibold text-xs cursor-pointer\">Save Preset</button>\n          </div>\n          <div id=\"sensPresetsList\" class=\"space-y-1.5\"></div>\n        </div>\n\n        <!-- Match K/D & Daily Rank-Push Tracker -->\n        <div class=\"glass rounded-2xl p-4 space-y-3\">\n          <div class=\"flex items-center justify-between gap-2\">\n            <div>\n              <h3 class=\"text-xs font-semibold text-white\">\ud83c\udfc6 Match Stats &amp; Rank-Push Goal</h3>\n              <p id=\"matchSummaryText\" class=\"text-[11px] text-slate-400\">0 matches \u2022 0 wins \u2022 Avg 0.0 kills</p>\n            </div>\n            <div class=\"flex items-center gap-1.5 text-[11px]\">\n              <span class=\"text-slate-400\">Goal:</span>\n              <input id=\"rankGoalInput\" type=\"number\" min=\"1\" max=\"50\" value=\"3\" class=\"w-11 rounded-lg bg-slate-950 border border-sky-400/25 px-1.5 py-0.5 text-center text-cyan-300 font-semibold\" />\n              <span class=\"text-slate-400\">wins</span>\n            </div>\n          </div>\n          <div class=\"w-full h-2 rounded-full bg-slate-900 overflow-hidden\">\n            <div id=\"rankGoalBar\" class=\"h-full bg-gradient-to-r from-cyan-400 to-emerald-400 transition-all\" style=\"width: 0%\"></div>\n          </div>\n          <div class=\"flex gap-2\">\n            <input id=\"matchKills\" type=\"number\" min=\"0\" max=\"99\" placeholder=\"Kills\" class=\"w-20 rounded-xl bg-slate-950/90 border border-sky-400/20 px-2.5 py-1.5 text-xs text-white\" />\n            <select id=\"matchResult\" class=\"flex-1 rounded-xl bg-slate-950/90 border border-sky-400/20 px-2.5 py-1.5 text-xs text-cyan-200\">\n              <option value=\"win\">Win / Booyah</option>\n              <option value=\"top5\">Top 5</option>\n              <option value=\"loss\">Loss</option>\n            </select>\n            <button id=\"matchLogBtn\" type=\"button\" class=\"px-3.5 py-1.5 rounded-xl bg-emerald-400 text-slate-950 font-semibold text-xs cursor-pointer\">Log</button>\n          </div>\n          <div id=\"matchLogList\" class=\"space-y-1 max-h-28 overflow-y-auto scroll-clean\"></div>\n        </div>\n\n        <!-- Timers, Session Thermal Guard, Squad Combos & AI Coach -->\n        <div class=\"glass rounded-2xl p-4 space-y-3\">\n          <h3 class=\"text-xs font-semibold text-white\">\u23f1 Timers, Session Guard &amp; Quick Coach</h3>\n          <div class=\"grid grid-cols-1 sm:grid-cols-2 gap-2\">\n            <div class=\"rounded-xl bg-slate-950/80 border border-sky-400/15 p-2.5 space-y-1.5\">\n              <div class=\"flex items-center justify-between\">\n                <span class=\"text-[11px] text-slate-300 font-medium\">Zone / Cooldown Timer</span>\n                <span id=\"gameTimerDisplay\" class=\"text-xs font-mono font-semibold text-cyan-300\">00:00</span>\n              </div>\n              <div class=\"flex gap-1.5\">\n                <select id=\"gameTimerSelect\" class=\"flex-1 rounded-lg bg-slate-900 border border-sky-400/20 px-2 py-1 text-[11px] text-white\">\n                  <option value=\"60\">1 min</option>\n                  <option value=\"90\">90 sec</option>\n                  <option value=\"120\" selected>2 min</option>\n                  <option value=\"180\">3 min</option>\n                </select>\n                <button id=\"gameTimerStartBtn\" type=\"button\" class=\"px-2.5 py-1 rounded-lg bg-cyan-400 text-slate-950 font-semibold text-[11px] cursor-pointer\">Start</button>\n                <button id=\"gameTimerStopBtn\" type=\"button\" class=\"px-2 py-1 rounded-lg bg-slate-800 text-slate-300 text-[11px] cursor-pointer\">Stop</button>\n              </div>\n            </div>\n            <div class=\"rounded-xl bg-slate-950/80 border border-sky-400/15 p-2.5 space-y-1.5\">\n              <div class=\"flex items-center justify-between\">\n                <span class=\"text-[11px] text-slate-300 font-medium\">Session Thermal Guard</span>\n                <span id=\"sessionElapsedText\" class=\"text-xs font-mono text-emerald-300\">0m</span>\n              </div>\n              <div class=\"flex gap-1.5\">\n                <button id=\"sessionStartBtn\" type=\"button\" class=\"flex-1 py-1 rounded-lg bg-emerald-500/20 border border-emerald-400/35 text-emerald-200 text-[11px] font-semibold cursor-pointer\">Start Session</button>\n                <button id=\"tiltResetBtn\" type=\"button\" class=\"flex-1 py-1 rounded-lg bg-purple-500/20 border border-purple-400/35 text-purple-200 text-[11px] font-semibold cursor-pointer\">Tilt Reset</button>\n              </div>\n            </div>\n          </div>\n\n          <!-- Squad Combo & Loadout Vault -->\n          <div class=\"space-y-1.5 pt-1 border-t border-sky-400/15\">\n            <div class=\"text-[11px] font-semibold text-cyan-300\">Squad Combo &amp; Custom Room Vault</div>\n            <div class=\"flex gap-2\">\n              <input id=\"comboName\" type=\"text\" placeholder=\"Role / Room (e.g., CS Rusher)\" class=\"w-36 rounded-xl bg-slate-950/90 border border-sky-400/20 px-2.5 py-1.5 text-xs text-white\" />\n              <input id=\"comboDetails\" type=\"text\" placeholder=\"Skills / Guns / Room ID...\" class=\"flex-1 rounded-xl bg-slate-950/90 border border-sky-400/20 px-2.5 py-1.5 text-xs text-white\" />\n              <button id=\"comboSaveBtn\" type=\"button\" class=\"px-3 py-1.5 rounded-xl bg-cyan-400 text-slate-950 font-semibold text-xs cursor-pointer\">Save</button>\n            </div>\n            <div id=\"comboList\" class=\"space-y-1\"></div>\n          </div>\n\n          <!-- 1-Tap AI Coach Prompts -->\n          <div class=\"flex flex-wrap gap-1.5 pt-1 border-t border-sky-400/15\">\n            <button type=\"button\" data-game-prompt=\"Give me the top 3 current Clash Squad & Battle Royale meta gun + skill combos in short bullet points.\" class=\"game-quick-btn px-2.5 py-1 rounded-lg bg-slate-800 border border-sky-400/25 text-[11px] text-sky-200 cursor-pointer\">\u26a1 Meta Combos</button>\n            <button type=\"button\" data-game-prompt=\"Give me a 2-minute drag headshot & gloo-wall warmup drill for mobile shooters.\" class=\"game-quick-btn px-2.5 py-1 rounded-lg bg-slate-800 border border-sky-400/25 text-[11px] text-sky-200 cursor-pointer\">\ud83c\udfaf Headshot Drill</button>\n            <button type=\"button\" data-game-prompt=\"Compare MP40 vs M1887 for close-range rush in 3 short lines.\" class=\"game-quick-btn px-2.5 py-1 rounded-lg bg-slate-800 border border-sky-400/25 text-[11px] text-sky-200 cursor-pointer\">\ud83d\udd2b Compare Guns</button>\n            <button id=\"gameThumbStudioBtn\" type=\"button\" class=\"px-2.5 py-1 rounded-lg bg-purple-500/20 border border-purple-400/35 text-[11px] text-purple-200 cursor-pointer\">\ud83c\udfa8 Gaming Thumbnail</button>\n          </div>\n        </div>\n      </section>\n    </main>\n\n    <!-- NATIVE-STYLE BOTTOM NAVIGATION BAR -->\n    <nav id=\"bottomNavBar\" class=\"hidden shrink-0 px-2 py-2 border-t border-sky-400/15 bg-slate-950/90 backdrop-blur-lg grid-cols-6 gap-1\">\n      <button type=\"button\" data-view=\"home\" class=\"nav-item active flex flex-col items-center justify-center py-1 rounded-xl cursor-pointer\">\n        <span class=\"nav-pill px-3 py-1 rounded-full\"><i data-lucide=\"sparkles\" class=\"w-4 h-4\"></i></span>\n        <span class=\"text-[10px] font-medium mt-0.5\">Assistant</span>\n      </button>\n      <button type=\"button\" data-view=\"brain\" class=\"nav-item flex flex-col items-center justify-center py-1 rounded-xl cursor-pointer\">\n        <span class=\"nav-pill px-3 py-1 rounded-full\"><i data-lucide=\"brain-circuit\" class=\"w-4 h-4\"></i></span>\n        <span class=\"text-[10px] font-medium mt-0.5\">Brain</span>\n      </button>\n      <button type=\"button\" data-view=\"search\" class=\"nav-item flex flex-col items-center justify-center py-1 rounded-xl cursor-pointer\">\n        <span class=\"nav-pill px-3 py-1 rounded-full\"><i data-lucide=\"globe\" class=\"w-4 h-4\"></i></span>\n        <span class=\"text-[10px] font-medium mt-0.5\">Search</span>\n      </button>\n      <button type=\"button\" data-view=\"ai\" class=\"nav-item flex flex-col items-center justify-center py-1 rounded-xl cursor-pointer\">\n        <span class=\"nav-pill px-3 py-1 rounded-full\"><i data-lucide=\"blocks\" class=\"w-4 h-4\"></i></span>\n        <span class=\"text-[10px] font-medium mt-0.5\">AI Hub</span>\n      </button>\n      <button type=\"button\" data-view=\"tasks\" class=\"nav-item flex flex-col items-center justify-center py-1 rounded-xl cursor-pointer\">\n        <span class=\"nav-pill px-3 py-1 rounded-full\"><i data-lucide=\"check-circle-2\" class=\"w-4 h-4\"></i></span>\n        <span class=\"text-[10px] font-medium mt-0.5\">Tasks</span>\n      </button>\n      <button type=\"button\" data-view=\"game\" class=\"nav-item flex flex-col items-center justify-center py-1 rounded-xl cursor-pointer\">\n        <span class=\"nav-pill px-3 py-1 rounded-full\"><i data-lucide=\"gamepad-2\" class=\"w-4 h-4\"></i></span>\n        <span class=\"text-[10px] font-medium mt-0.5\">Game</span>\n      </button>\n    </nav>\n  </div>\n\n  <!-- SETTINGS & INSTALL MODAL -->\n  <div id=\"settingsModal\" class=\"fixed inset-0 z-50 hidden items-center justify-center bg-slate-950/80 backdrop-blur-sm p-4\">\n    <div class=\"glass rounded-2xl w-full max-w-md max-h-[88vh] overflow-y-auto scroll-clean p-5 space-y-4\">\n      <div class=\"flex items-center justify-between border-b border-sky-400/15 pb-3\">\n        <h3 class=\"text-sm font-semibold text-white\">Ace Settings &amp; Phone App</h3>\n        <button type=\"button\" id=\"closeSettingsBtn\" class=\"text-slate-400 hover:text-white cursor-pointer\"><i data-lucide=\"x\" class=\"w-5 h-5\"></i></button>\n      </div>\n\n      <div class=\"space-y-3\">\n        <div class=\"flex items-center justify-between\">\n          <div>\n            <div class=\"text-xs font-medium text-white\">No-Overwrite Command Lock</div>\n            <div class=\"text-[11px] text-slate-400\">Preserve your exact wording immutably</div>\n          </div>\n          <button id=\"lockSwitchBtn\" type=\"button\" class=\"px-3 py-1 rounded-full text-xs font-semibold bg-amber-500/20 text-amber-300 border border-amber-400/40 cursor-pointer\">LOCKED</button>\n        </div>\n\n        <!-- 3D Companion Glow Theme -->\n        <div class=\"space-y-2\">\n          <div class=\"text-xs font-medium text-white\">3D Glow Theme</div>\n          <div class=\"grid grid-cols-5 gap-1.5\">\n            <button type=\"button\" data-glow=\"cyan\" class=\"glow-btn px-2 py-1.5 rounded-xl border text-[11px] font-semibold cursor-pointer\">Cyan</button>\n            <button type=\"button\" data-glow=\"violet\" class=\"glow-btn px-2 py-1.5 rounded-xl border text-[11px] font-semibold cursor-pointer\">Violet</button>\n            <button type=\"button\" data-glow=\"emerald\" class=\"glow-btn px-2 py-1.5 rounded-xl border text-[11px] font-semibold cursor-pointer\">Green</button>\n            <button type=\"button\" data-glow=\"gold\" class=\"glow-btn px-2 py-1.5 rounded-xl border text-[11px] font-semibold cursor-pointer\">Gold</button>\n            <button type=\"button\" data-glow=\"pink\" class=\"glow-btn px-2 py-1.5 rounded-xl border text-[11px] font-semibold cursor-pointer\">Pink</button>\n          </div>\n        </div>\n\n        <!-- Voice Persona: Male / Female / Cute -->\n        <div class=\"space-y-2\">\n          <div class=\"text-xs font-medium text-white\">Voice Style</div>\n          <div class=\"grid grid-cols-3 gap-2\">\n            <button type=\"button\" data-vstyle=\"male\" class=\"vstyle-btn px-3 py-2 rounded-xl border text-xs font-semibold transition cursor-pointer\">Male</button>\n            <button type=\"button\" data-vstyle=\"female\" class=\"vstyle-btn px-3 py-2 rounded-xl border text-xs font-semibold transition cursor-pointer\">Female</button>\n            <button type=\"button\" data-vstyle=\"cute\" class=\"vstyle-btn px-3 py-2 rounded-xl border text-xs font-semibold transition cursor-pointer\">Cute</button>\n          </div>\n        </div>\n\n        <!-- Voice Script / Speaking Personality -->\n        <div class=\"space-y-2\">\n          <label for=\"voiceScriptSelect\" class=\"block text-xs font-medium text-white\">Voice Script &amp; Tone</label>\n          <select id=\"voiceScriptSelect\" class=\"w-full rounded-xl bg-slate-950 border border-sky-400/25 px-3 py-2 text-xs text-white focus:outline-none\">\n            <option value=\"friendly\">Friendly Companion \u2014 warm, natural &amp; helpful</option>\n            <option value=\"sharp\">Calm &amp; Sharp \u2014 smart, crisp &amp; strategic</option>\n            <option value=\"cute\">Cute &amp; Playful \u2014 cheerful, sweet &amp; energetic</option>\n            <option value=\"direct\">Short &amp; Direct \u2014 ultra-concise 1\u20132 sentence answers</option>\n          </select>\n          <textarea id=\"customScriptInput\" rows=\"2\" placeholder=\"Custom voice script (e.g., Call me Boss, speak warmly and keep replies simple)\" class=\"w-full rounded-xl bg-slate-950 border border-sky-400/25 px-3 py-2 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-cyan-400 resize-none\"></textarea>\n        </div>\n\n        <div>\n          <label for=\"voiceSelect\" class=\"block text-xs text-slate-300 mb-1\">System Voice (Optional Override)</label>\n          <select id=\"voiceSelect\" class=\"w-full rounded-xl bg-slate-950 border border-sky-400/25 px-3 py-2 text-xs text-white focus:outline-none\"></select>\n        </div>\n\n        <div class=\"grid grid-cols-2 gap-3\">\n          <div>\n            <div class=\"flex justify-between text-[11px] text-slate-300 mb-1\"><span>Speed</span><span id=\"rateVal\">1.0x</span></div>\n            <input id=\"rateRange\" type=\"range\" min=\"0.7\" max=\"1.4\" step=\"0.05\" value=\"1.0\" class=\"w-full accent-cyan-400\" />\n          </div>\n          <div>\n            <div class=\"flex justify-between text-[11px] text-slate-300 mb-1\"><span>Pitch</span><span id=\"pitchVal\">0.95</span></div>\n            <input id=\"pitchRange\" type=\"range\" min=\"0.6\" max=\"1.3\" step=\"0.05\" value=\"0.95\" class=\"w-full accent-cyan-400\" />\n          </div>\n        </div>\n\n        <!-- Phone Control & Banking Restriction Guard -->\n        <div class=\"rounded-xl bg-slate-950/85 border border-rose-400/30 p-3 space-y-2.5\">\n          <div class=\"flex items-center justify-between\">\n            <div class=\"text-xs font-semibold text-rose-300\">Banking &amp; UPI Restriction Guard</div>\n            <span class=\"px-2 py-0.5 rounded-full text-[10px] font-semibold bg-emerald-500/20 text-emerald-300 border border-emerald-400/40\">ALWAYS ON</span>\n          </div>\n          <p class=\"text-[11px] text-slate-300 leading-relaxed\">\n            Actleo automatically blocks voice &amp; text control for banking, UPI, and payment apps (GPay, PhonePe, Paytm, BHIM, YONO SBI, HDFC, ICICI, Axis, Kotak, Cred, NetBanking).\n          </p>\n          <form id=\"blockAppForm\" class=\"flex gap-1.5\">\n            <input id=\"blockAppInput\" type=\"text\" placeholder=\"Add another restricted app (e.g., Gallery)\" class=\"flex-1 rounded-lg bg-slate-900 border border-sky-400/20 px-2.5 py-1.5 text-[11px] text-white placeholder-slate-500 focus:outline-none focus:border-rose-400\" />\n            <button type=\"submit\" class=\"px-2.5 py-1.5 rounded-lg bg-rose-500/25 border border-rose-400/40 text-rose-200 text-[11px] font-semibold cursor-pointer\">Block</button>\n          </form>\n          <div id=\"blockedAppsList\" class=\"flex flex-wrap gap-1.5\"></div>\n        </div>\n\n        <!-- Owner PIN / Passphrase Lock for Phone Actions -->\n        <div class=\"rounded-xl bg-slate-950/85 border border-sky-400/20 p-3 space-y-2\">\n          <div class=\"flex items-center justify-between\">\n            <div>\n              <div class=\"text-xs font-semibold text-white\">Owner PIN / Passphrase Lock</div>\n              <div class=\"text-[10px] text-slate-400\">Require your PIN before launching phone apps or calls</div>\n            </div>\n            <span id=\"pinStatusBadge\" class=\"px-2 py-0.5 rounded-full text-[10px] font-semibold bg-slate-800 text-slate-400\">OFF</span>\n          </div>\n          <form id=\"ownerPinForm\" class=\"flex gap-1.5\">\n            <input id=\"ownerPinInput\" type=\"password\" autocomplete=\"off\" placeholder=\"Set PIN or secret word (e.g., 2468)\" class=\"flex-1 rounded-lg bg-slate-900 border border-sky-400/20 px-2.5 py-1.5 text-[11px] text-white placeholder-slate-500 focus:outline-none focus:border-cyan-400\" />\n            <button type=\"submit\" class=\"px-2.5 py-1.5 rounded-lg bg-cyan-400 text-slate-950 text-[11px] font-semibold cursor-pointer\">Save</button>\n            <button id=\"clearPinBtn\" type=\"button\" class=\"px-2 py-1.5 rounded-lg bg-slate-800 text-slate-300 text-[11px] cursor-pointer\">Off</button>\n          </form>\n        </div>\n\n        <div class=\"rounded-xl bg-slate-950/80 border border-cyan-400/20 p-3 space-y-1.5\">\n          <div class=\"text-xs font-semibold text-cyan-300\">Install on Android Home Screen</div>\n          <p class=\"text-[11px] text-slate-300 leading-relaxed\">\n            When hosted on an HTTPS link (such as Netlify Drop or GitHub Pages), Chrome shows an <strong>Install App</strong> prompt so Actleo runs full-screen with its own Android app icon and native microphone access.\n          </p>\n        </div>\n\n        <div class=\"flex items-center justify-between pt-1\">\n          <button id=\"testVoiceBtn\" type=\"button\" class=\"px-3.5 py-2 rounded-xl bg-cyan-500/15 border border-cyan-400/40 text-cyan-200 text-xs font-medium cursor-pointer\">\ud83d\udd0a Test Voice</button>\n          <button id=\"saveHtmlBtn\" type=\"button\" class=\"px-3.5 py-2 rounded-xl bg-emerald-400 text-slate-950 text-xs font-semibold cursor-pointer\">Save App File</button>\n        </div>\n      </div>\n    </div>\n  </div>\n\n  <!-- ADD CUSTOM AI TOOL MODAL -->\n  <div id=\"addToolModal\" class=\"fixed inset-0 z-50 hidden items-center justify-center bg-slate-950/80 backdrop-blur-sm p-4\">\n    <div class=\"glass rounded-2xl w-full max-w-md p-5 space-y-4\">\n      <div class=\"flex items-center justify-between border-b border-sky-400/15 pb-3\">\n        <h3 class=\"text-sm font-semibold text-white\">Connect AI Tool</h3>\n        <button type=\"button\" id=\"closeAddToolBtn\" class=\"text-slate-400 hover:text-white cursor-pointer\"><i data-lucide=\"x\" class=\"w-5 h-5\"></i></button>\n      </div>\n      <form id=\"addToolForm\" class=\"space-y-3\">\n        <input id=\"toolName\" type=\"text\" required placeholder=\"Tool name (e.g., DeepSeek, Grok)\" class=\"w-full rounded-xl bg-slate-950 border border-sky-400/25 px-3 py-2 text-xs text-white focus:outline-none focus:border-cyan-400\" />\n        <input id=\"toolUrl\" type=\"url\" required placeholder=\"https://...\" class=\"w-full rounded-xl bg-slate-950 border border-sky-400/25 px-3 py-2 text-xs text-white focus:outline-none focus:border-cyan-400\" />\n        <input id=\"toolDesc\" type=\"text\" required placeholder=\"Short description\" class=\"w-full rounded-xl bg-slate-950 border border-sky-400/25 px-3 py-2 text-xs text-white focus:outline-none focus:border-cyan-400\" />\n        <div class=\"flex justify-end gap-2\">\n          <button type=\"button\" id=\"cancelAddToolBtn\" class=\"px-3.5 py-2 rounded-xl bg-slate-800 text-slate-300 text-xs cursor-pointer\">Cancel</button>\n          <button type=\"submit\" class=\"px-4 py-2 rounded-xl bg-cyan-400 text-slate-950 font-semibold text-xs cursor-pointer\">Connect</button>\n        </div>\n      </form>\n    </div>\n  </div>\n\n  <!-- OWNER PIN VERIFICATION MODAL -->\n  <div id=\"pinModal\" class=\"fixed inset-0 z-50 hidden items-center justify-center bg-slate-950/85 backdrop-blur-sm p-4\">\n    <div class=\"glass rounded-2xl w-full max-w-xs p-5 space-y-3.5\">\n      <div class=\"flex items-center justify-between border-b border-sky-400/15 pb-2.5\">\n        <h3 class=\"text-sm font-semibold text-white\">Owner Verification</h3>\n        <button type=\"button\" id=\"closePinModalBtn\" class=\"text-slate-400 hover:text-white cursor-pointer\"><i data-lucide=\"x\" class=\"w-4 h-4\"></i></button>\n      </div>\n      <p id=\"pinModalDesc\" class=\"text-xs text-slate-300\">Enter your Owner PIN to run this phone action.</p>\n      <form id=\"pinVerifyForm\" class=\"space-y-3\">\n        <input id=\"pinVerifyInput\" type=\"password\" autocomplete=\"off\" required placeholder=\"Enter PIN or passphrase\" class=\"w-full rounded-xl bg-slate-950 border border-sky-400/30 px-3 py-2 text-xs text-white focus:outline-none focus:border-cyan-400\" />\n        <div class=\"flex justify-end gap-2\">\n          <button type=\"button\" id=\"cancelPinModalBtn\" class=\"px-3 py-1.5 rounded-xl bg-slate-800 text-slate-300 text-xs cursor-pointer\">Cancel</button>\n          <button type=\"submit\" class=\"px-4 py-1.5 rounded-xl bg-cyan-400 text-slate-950 font-semibold text-xs cursor-pointer\">Unlock</button>\n        </div>\n      </form>\n    </div>\n  </div>\n\n  <!-- TOAST -->\n  <div id=\"toastRoot\" class=\"fixed top-16 left-1/2 -translate-x-1/2 z-50 flex flex-col gap-2 pointer-events-none\"></div>\n\n  <script>\n    (function () {\n      'use strict';\n\n      const STORE_KEY = 'actleo_neat_pwa_v1';\n      function loadSaved() {\n        try {\n          const obj = JSON.parse(localStorage.getItem(STORE_KEY) || 'null');\n          if (obj && typeof obj === \"object\") {\n            delete obj.apiKey;\n            for (const k of Object.keys(obj)) { if (/key$/i.test(k)) delete obj[k]; }\n            localStorage.setItem(STORE_KEY, JSON.stringify(obj));\n          }\n          return obj;\n        } catch (_) { return null; }\n      }\n      function persist() {\n        try {\n          localStorage.setItem(STORE_KEY, JSON.stringify({\n            lock: state.lock,\n            voiceOn: state.voiceOn,\n            lang: state.lang,\n            petType: state.petType,\n            rate: state.rate,\n            pitch: state.pitch,\n            voiceURI: state.voiceURI,\n            mastery: state.mastery,\n            trained: state.trained,\n            memories: state.memories,\n            tasks: state.tasks,\n            orders: state.orders,\n            platforms: state.platforms,\n            blockedApps: state.blockedApps,\n            ownerPin: state.ownerPin,\n            voiceStyle: state.voiceStyle,\n            voiceScript: state.voiceScript,\n            customScript: state.customScript,\n            glowTheme: state.glowTheme,\n            notes: state.notes,\n            biotechMode: state.biotechMode,\n            biotechProject: state.biotechProject,\n            preferences: state.preferences,\n            predictMode: state.predictMode,\n            masterUnlocked: state.masterUnlocked,\n            references: state.references,\n            executionLog: state.executionLog\n          }));\n        } catch (_) {}\n      }\n\n      const DEFAULT_PLATFORMS = [\n        { id: 'gemini', name: 'Google Gemini', desc: 'Multimodal AI assistant & planner', url: 'https://gemini.google.com/app', qUrl: 'https://gemini.google.com/app', on: true },\n        { id: 'chatgpt', name: 'ChatGPT', desc: 'Conversational AI & drafting', url: 'https://chatgpt.com/', qUrl: 'https://chatgpt.com/?q={q}', on: true },\n        { id: 'claude', name: 'Claude', desc: 'Deep writing & coding analysis', url: 'https://claude.ai/new', qUrl: 'https://claude.ai/new?q={q}', on: true },\n        { id: 'perplexity', name: 'Perplexity AI', desc: 'Real-time cited web research', url: 'https://www.perplexity.ai/', qUrl: 'https://www.perplexity.ai/search?q={q}', on: true },\n        { id: 'copilot', name: 'GitHub Copilot', desc: 'Software engineering & debugging', url: 'https://github.com/copilot', qUrl: 'https://github.com/copilot', on: true },\n        { id: 'notebooklm', name: 'NotebookLM', desc: 'Source-grounded research & audio', url: 'https://notebooklm.google.com/', qUrl: 'https://notebooklm.google.com/', on: true }\n      ];\n\n      const PRETRAINED = [\n        { domain: 'Career', kw: ['resume', 'cv', 'internship', 'job', 'interview', 'salary', 'career'], ans: 'Lead every resume bullet with measurable impact (what you built + the result), tailor skills to the role, and prepare 3 real stories showing how you solved tough problems.' },\n        { domain: 'Business', kw: ['startup', 'business', 'idea', 'saas', 'pricing', 'market', 'customers'], ans: 'Talk to 10 potential customers before building, prove they will pay for the solution, and launch a simple version in 2 weeks to test real demand.' },\n        { domain: 'Finance', kw: ['budget', 'saving', 'invest', 'debt', 'expense', 'income'], ans: 'Keep a 3 to 6 month emergency fund first, clear high-interest debt quickly, and automate monthly savings before spending.' },\n        { domain: 'AI & Tech', kw: ['ai', 'machine learning', 'llm', 'rag', 'neural', 'model', 'prompt', 'chatbot'], ans: 'Use clear instructions plus real context for accurate answers, test changes on a fixed set of questions, and keep prompts concise.' },\n        { domain: 'Coding', kw: ['code', 'app', 'python', 'javascript', 'html', 'api', 'bug', 'debug', 'website'], ans: 'Break the problem into small testable pieces, reproduce the bug first, check console errors, and keep your code clean and modular.' },\n        { domain: 'Study', kw: ['study', 'exam', 'learn', 'memorize', 'notes', 'revision', 'college', 'school'], ans: 'Test yourself without looking at notes (active recall), review after 1, 3, and 7 days, and explain the topic out loud in simple words.' },\n        { domain: 'Productivity', kw: ['focus', 'procrastinate', 'routine', 'habit', 'morning', 'schedule', 'time management'], ans: 'Pick your single most important task first, work in a 25-minute distraction-free block, and remove phone notifications until it is done.' },\n        { domain: 'Writing', kw: ['email', 'letter', 'write', 'message', 'reply', 'draft', 'caption'], ans: 'Start with the main point in the first sentence, keep paragraphs short, and end with one clear next step.' },\n        { domain: 'Communication', kw: ['speak', 'confidence', 'presentation', 'speech', 'english', 'public speaking'], ans: 'Slow down your pace, pause for one second between key points, and focus on helping the listener rather than memorizing every word.' },\n        { domain: 'Decision Making', kw: ['decide', 'choice', 'confused', 'option', 'should i', 'compare'], ans: 'Write down the top 2 options, compare worst-case risk vs. best-case upside over the next 6 months, and pick the one that keeps more doors open.' },\n        { domain: 'Wellness', kw: ['sleep', 'tired', 'stress', 'workout', 'exercise', 'water', 'health'], ans: 'Protect 7 to 8 hours of consistent sleep, drink water first thing in the morning, and take a 20-minute walk to reset focus and energy.' },\n        { domain: 'Creative Ideas', kw: ['creative', 'youtube', 'content', 'video', 'story', 'design', 'brand'], ans: 'Hook attention in the first 3 seconds with a bold question or visual, deliver one clear takeaway, and keep your style consistent.' },\n        { domain: 'Travel', kw: ['trip', 'travel', 'itinerary', 'vacation', 'pack', 'hotel', 'flight'], ans: 'Group nearby places by day to cut travel time, book key transport early, and leave 20% of each day unscheduled for rest and discovery.' },\n        { domain: 'Tamil & Tanglish', kw: ['tamil', 'tanglish', 'thanglish', 'translate', 'meaning', 'vanakkam', 'epdi'], ans: 'Tap EN / TN / TA at the top right anytime \u2014 I can speak in Simple English, Tanglish, or Tamil!' },\n        { domain: 'Mathematics', kw: ['math', 'formula', 'algebra', 'calculus', 'percentage', 'probability', 'equation'], ans: 'Break equations step by step: find the unknown, check units, and test your final answer back in the formula.' },\n        { domain: 'Science & Physics', kw: ['physics', 'chemistry', 'biology', 'science', 'gravity', 'energy', 'atom'], ans: 'Link every topic to a real-life example first, then connect the rule and units so it stays easy to remember.' },\n        { domain: 'Interview Mastery', kw: ['interview', 'hr round', 'tell me about yourself', 'weakness', 'strength'], ans: 'Use STAR (Situation, Task, Action, Result) in under 90 seconds, and end every answer with a clear result.' },\n        { domain: 'Negotiation & Sales', kw: ['negotiate', 'sell', 'pitch', 'client', 'deal', 'persuade'], ans: 'Listen first to find what they really need, talk about the value you give, and always keep a backup plan.' },\n        { domain: 'Personal Brand', kw: ['linkedin', 'portfolio', 'followers', 'personal brand', 'networking'], ans: 'Share one useful tip or project each week, keep your profile simple, and connect genuinely with people.' },\n        { domain: 'System Design', kw: ['architecture', 'database', 'scale', 'server', 'cloud', 'security', 'deploy'], ans: 'Start simple, measure what slows down before changing it, protect passwords and keys, and back up your work.' },\n        { domain: 'Java Programming', kw: ['java', 'jvm', 'spring', 'oop', 'class', 'interface', 'arraylist', 'hashmap', 'maven', 'gradle'], ans: 'Keep classes clean and single-purpose, use interfaces for flexibility, handle exceptions clearly, and prefer Streams or Collections over raw arrays.' },\n        { domain: 'Python Programming', kw: ['python', 'pandas', 'numpy', 'flask', 'fastapi', 'django', 'pip', 'venv', 'script'], ans: 'Use virtual environments, write clean functions with type hints, use list comprehensions and Pandas/NumPy for data work, and test edge cases early.' },\n        { domain: 'C, C++ & Systems', kw: ['c++', 'cpp', 'pointer', 'memory', 'stl', 'compiler', 'linux', 'operating system', 'network', 'tcp'], ans: 'Manage memory safely with smart pointers and RAII in C++, watch buffer bounds, and understand CPU cache, processes, and sockets.' },\n        { domain: 'Web & SQL Full-Stack', kw: ['javascript', 'html', 'css', 'react', 'node', 'sql', 'mysql', 'postgres', 'mongodb', 'api', 'rest'], ans: 'Build semantic HTML, responsive CSS, clean async/await JS, indexed SQL queries with parameterized inputs, and clear REST API contracts.' },\n        { domain: 'DSA & Algorithms', kw: ['dsa', 'algorithm', 'data structure', 'tree', 'graph', 'dynamic programming', 'recursion', 'sorting', 'leetcode', 'big o'], ans: 'Identify the pattern first (two pointers, sliding window, BFS/DFS, or DP), check time and space complexity, and dry-run on small inputs.' },\n        { domain: 'Bioinformatics & ML', kw: ['bioinformatics', 'biopython', 'fasta', 'blast', 'sequence', 'alignment', 'protein', 'genomics', 'machine learning', 'pytorch'], ans: 'Use Biopython and NCBI/EBI APIs for sequence parsing, validate models with proper train/test splits, and document dataset versions for reproducibility.' },\n        { domain: 'Biotechnology Research', kw: ['biotech', 'biotechnology', 'pcr', 'dna', 'rna', 'enzyme', 'microbiology', 'genetics', 'immunology', 'cell culture', 'hypothesis', 'pubmed'], ans: 'Ground every claim in peer-reviewed journals (PubMed, Europe PMC, Crossref) and standard textbooks, define positive and negative controls clearly, and follow lab safety and institutional supervision.' },\n        { domain: 'Deep Learning & LLMs', kw: ['llm', 'transformer', 'neural network', 'deep learning', 'fine tune', 'rag', 'embeddings', 'diffusion', 'agent', 'prompt engineering'], ans: 'Start with strong retrieval (RAG) and clear evaluation benchmarks before fine-tuning, track latency and hallucinations, and validate outputs on real test cases.' },\n        { domain: 'AI Engineering & MLOps', kw: ['mlops', 'dataset', 'overfitting', 'gradient', 'loss function', 'accuracy', 'f1 score', 'tensorflow', 'huggingface', 'gpu'], ans: 'Clean your dataset first, split train/validation/test cleanly without leakage, log every experiment, and monitor model drift after deployment.' },\n        { domain: 'Friendly Companion EQ', kw: ['bored', 'tired', 'stressed', 'sad', 'lonely', 'motivate', 'friend', 'macha', 'bro', 'chill'], ans: 'Hey, take a breather \u2014 you are doing better than you think! Tell me what is on your mind and we will figure it out together step by step.' },\n        { domain: 'Statistics & Probability', kw: ['statistics', 'probability', 'bayes', 'bayesian', 'p-value', 'anova', 't-test', 'regression', 'variance', 'confidence interval', 'standard deviation', 'distribution'], ans: 'Check sample size, distribution, and variance first; report confidence intervals and effect sizes alongside p-values, and update priors with Bayesian probability rather than guessing.' },\n        { domain: 'Deep Research & Forecasting', kw: ['predict', 'prediction', 'forecast', 'deep research', 'odds', 'chance', 'likelihood', 'scenario', 'expected value', 'risk', 'sensitivity'], ans: 'Combine base rates from peer-reviewed studies with your constraints, model Best / Expected / Worst scenarios with percentage ranges, and identify the top variables that can flip the outcome.' },\n        { domain: 'Easy Lab & Biotech Techniques', kw: ['technique', 'pcr', 'electrophoresis', 'elisa', 'western blot', 'chromatography', 'spectrophotometer', 'centrifuge', 'titration', 'autoclave', 'pipette', 'aseptic'], ans: 'Break every lab technique into 4 easy parts: (1) simple everyday analogy of what it separates or measures, (2) short step-by-step flow and why each step matters, (3) positive/negative controls and common mistakes, and (4) 1 quick check question.' }\n      ];\n\n      const saved = loadSaved();\n      const state = {\n        view: 'home',\n        mode: 'standby',\n        chatVisible: false,\n        lock: saved?.lock ?? true,\n        voiceOn: saved?.voiceOn ?? true,\n        lang: saved?.lang ?? 'en',\n        petType: saved?.petType ?? 'dog',\n        petHappyUntil: 0,\n        petPointer: { x: 0, y: 0, active: false },\n        rate: saved?.rate ?? 1.0,\n        pitch: saved?.pitch ?? 0.95,\n        voiceURI: saved?.voiceURI ?? '',\n        gatewayHealth: { checked: false, reachable: false, geminiConfigured: false, tokenRequired: false, dailyCap: 500, dailyUsed: 0 },\n        gatewayToken: (() => { try { return localStorage.getItem('actleo_gw_token') || ''; } catch (_) { return ''; } })(),\n        mastery: 100.0,\n        trained: saved?.trained ?? [],\n        memories: saved?.memories?.length ? saved.memories : [{ id: 'm1', text: 'Never overwrite user commands.' }],\n        tasks: saved?.tasks?.length ? saved.tasks : [{ id: 't1', text: 'Test speaking reply by tapping \ud83d\udd0a Speak', done: false }],\n        orders: saved?.orders ?? [],\n        platforms: saved?.platforms?.length ? saved.platforms : DEFAULT_PLATFORMS,\n        blockedApps: Array.isArray(saved?.blockedApps) ? saved.blockedApps : [],\n        ownerPin: saved?.ownerPin ?? '',\n        voiceStyle: saved?.voiceStyle ?? 'female',\n        voiceScript: saved?.voiceScript ?? 'friendly',\n        customScript: saved?.customScript ?? '',\n        glowTheme: saved?.glowTheme ?? 'cyan',\n        notes: Array.isArray(saved?.notes) ? saved.notes : [],\n        biotechMode: saved?.biotechMode ?? true,\n        biotechProject: saved?.biotechProject ?? { title: '', hypothesis: '', step: 1 },\n        preferences: Array.isArray(saved?.preferences) ? saved.preferences : [],\n        predictMode: saved?.predictMode ?? true,\n        masterUnlocked: saved?.masterUnlocked ?? true,\n        references: Array.isArray(saved?.references) ? saved.references : [],\n        executionLog: Array.isArray(saved?.executionLog) ? saved.executionLog : [],\n        handsFree: false,\n        mood: 'normal',\n        moodUntil: 0,\n        pendingImage: null,\n        pendingAction: null,\n        feed: [],\n        lastQuery: 'Artificial Intelligence 2026',\n        poss: [],\n        intel: []\n      };\n\n      // ---------- PWA INSTALL HOOK ----------\n      let deferredInstallPrompt = null;\n      window.addEventListener('beforeinstallprompt', (e) => {\n        e.preventDefault();\n        deferredInstallPrompt = e;\n        const btn = document.getElementById('installAppBtn');\n        if (btn) { btn.classList.remove('hidden'); btn.classList.add('flex'); }\n      });\n\n      function toast(msg) {\n        const root = document.getElementById('toastRoot');\n        const el = document.createElement('div');\n        el.className = 'px-4 py-2 rounded-full bg-slate-900/95 border border-cyan-400/40 text-xs text-cyan-100 shadow-xl transition-opacity duration-300';\n        el.textContent = msg;\n        root.appendChild(el);\n        setTimeout(() => { el.style.opacity = '0'; setTimeout(() => el.remove(), 300); }, 2500);\n      }\n\n      function esc(s) {\n        return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/\"/g, '&quot;');\n      }\n\n      function copyStr(text) {\n        if (navigator.clipboard && navigator.clipboard.writeText) {\n          navigator.clipboard.writeText(text).then(() => toast('Copied to clipboard')).catch(() => fallbackCopy(text));\n        } else fallbackCopy(text);\n      }\n      function fallbackCopy(text) {\n        const ta = document.createElement('textarea');\n        ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';\n        document.body.appendChild(ta); ta.select();\n        try { document.execCommand('copy'); toast('Copied to clipboard'); } catch (_) {}\n        ta.remove();\n      }\n\n      // ---------- VOICE SYNTHESIS & RECOGNITION ----------\n      let voices = [];\n      function loadVoices() {\n        if (!('speechSynthesis' in window)) return;\n        voices = window.speechSynthesis.getVoices() || [];\n        const sel = document.getElementById('voiceSelect');\n        if (!sel) return;\n        sel.innerHTML = '';\n        if (!voices.length) {\n          const o = document.createElement('option');\n          o.value = ''; o.textContent = 'Default System Voice';\n          sel.appendChild(o);\n          return;\n        }\n        if (!state.voiceURI) {\n          const pref = voices.find(v => /en-GB/i.test(v.lang)) || voices.find(v => /en-/i.test(v.lang)) || voices[0];\n          if (pref) state.voiceURI = pref.voiceURI;\n        }\n        voices.forEach(v => {\n          const o = document.createElement('option');\n          o.value = v.voiceURI;\n          o.textContent = `${v.name} (${v.lang})`;\n          if (v.voiceURI === state.voiceURI) o.selected = true;\n          sel.appendChild(o);\n        });\n      }\n\n      function setMode(m) {\n        state.mode = m;\n        const orb = document.getElementById('arcOrbBtn');\n        const title = document.getElementById('orbStatusTitle');\n        if (!orb || !title) return;\n        orb.classList.remove('speaking', 'listening');\n        if (m === 'speaking') { title.textContent = 'Ace is speaking...'; }\n        else if (m === 'listening') { title.textContent = 'Ace is listening...'; }\n        else if (m === 'processing') { title.textContent = 'Ace is thinking...'; }\n        else { title.textContent = 'Actleo is online'; }\n      }\n\n      const VOICE_PRESETS = {\n        male:   { rate: 0.96, pitch: 0.78, rx: /male|david|daniel|alex|james|mark|rishi|george|arthur|gbd|iol|ene|tpd/i },\n        female: { rate: 1.02, pitch: 1.12, rx: /female|samantha|victoria|karen|zira|veena|susan|aria|jenny|gba|sfg|ena|tpc/i },\n        cute:   { rate: 1.12, pitch: 1.52, rx: /female|samantha|zira|aria|jenny|veena|gba|sfg|ena/i }\n      };\n\n      function pickVoiceForStyle(hasTamil) {\n        if (!voices.length) voices = window.speechSynthesis.getVoices() || [];\n        if (hasTamil) return voices.find(x => /ta-IN|ta/i.test(x.lang)) || voices[0];\n        if (state.voiceURI) {\n          const manual = voices.find(x => x.voiceURI === state.voiceURI);\n          if (manual) return manual;\n        }\n        const preset = VOICE_PRESETS[state.voiceStyle] || VOICE_PRESETS.female;\n        const enVoices = voices.filter(x => /^en/i.test(x.lang));\n        return enVoices.find(x => preset.rx.test(x.name + ' ' + x.voiceURI)) || enVoices[0] || voices[0];\n      }\n\n      function applyVoicePreset(style, preview = false) {\n        const p = VOICE_PRESETS[style] || VOICE_PRESETS.female;\n        state.voiceStyle = style;\n        state.rate = p.rate;\n        state.pitch = p.pitch;\n        state.voiceURI = '';\n        persist();\n        syncControls();\n        renderVoiceStyleUI();\n        if (preview) {\n          const prevOn = state.voiceOn;\n          state.voiceOn = true;\n          const samples = {\n            male: 'Hey, I am Actleo in male voice. Ready when you are.',\n            female: 'Hi! I am Actleo in female voice. How can I help you today?',\n            cute: 'Hehe! Hi! I am Actleo in cute voice! Ready for our next adventure!'\n          };\n          speak(samples[style] || samples.female);\n          state.voiceOn = prevOn;\n        }\n      }\n\n      function renderVoiceStyleUI() {\n        document.querySelectorAll('.vstyle-btn').forEach(btn => {\n          const active = btn.getAttribute('data-vstyle') === state.voiceStyle;\n          btn.className = active\n            ? 'vstyle-btn px-3 py-2 rounded-xl border border-cyan-400 bg-cyan-400/20 text-cyan-200 text-xs font-semibold transition cursor-pointer'\n            : 'vstyle-btn px-3 py-2 rounded-xl border border-sky-400/20 bg-slate-950 text-slate-300 text-xs font-semibold hover:border-cyan-400/40 transition cursor-pointer';\n        });\n        const vs = document.getElementById('voiceScriptSelect');\n        if (vs) vs.value = state.voiceScript || 'friendly';\n        const cs = document.getElementById('customScriptInput');\n        if (cs) cs.value = state.customScript || '';\n      }\n\n      let speechJobId = 0;\n\n      function cleanForSpeech(text) {\n        return String(text || '')\n          .replace(/\\[Verified Peer-Reviewed Sources\\][\\s\\S]*$/i, '')\n          .replace(/```[\\s\\S]*?```/g, ' I have written the code for you in chat. ')\n          .replace(/https?:\\/\\/\\S+/g, '')\n          .replace(/\\[([^\\]]+)\\]\\([^)]+\\)/g, '$1')\n          .replace(/[*_`#\u2022~>|]/g, '')\n          .replace(/\\bORD-\\d+\\b/g, '')\n          .replace(/\\s+/g, ' ')\n          .trim()\n          .slice(0, 4000);\n      }\n\n      function chunkSpeechText(text, maxLen = 190) {\n        const sentences = text.match(/[^.!?\\u0964\\n]+[.!?\\u0964]?/g) || [text];\n        const chunks = [];\n        let cur = '';\n        for (const raw of sentences) {\n          const s = raw.trim();\n          if (!s) continue;\n          if ((cur + ' ' + s).trim().length <= maxLen) {\n            cur = (cur ? cur + ' ' : '') + s;\n          } else {\n            if (cur) chunks.push(cur);\n            if (s.length <= maxLen) {\n              cur = s;\n            } else {\n              const words = s.split(/\\s+/);\n              cur = '';\n              for (const w of words) {\n                if ((cur + ' ' + w).trim().length <= maxLen) cur = (cur ? cur + ' ' : '') + w;\n                else { if (cur) chunks.push(cur); cur = w; }\n              }\n            }\n          }\n        }\n        if (cur) chunks.push(cur);\n        return chunks;\n      }\n\n      function speak(text) {\n        if (!state.voiceOn || !text || !('speechSynthesis' in window)) return;\n        try {\n          const clean = cleanForSpeech(text);\n          if (!clean) return;\n          const myJob = ++speechJobId;\n          const busy = window.speechSynthesis.speaking || window.speechSynthesis.pending;\n          if (busy) window.speechSynthesis.cancel();\n          if (window.speechSynthesis.paused) window.speechSynthesis.resume();\n\n          const chunks = chunkSpeechText(clean, 190);\n          if (!chunks.length) return;\n          const hasTamil = /[\\u0B80-\\u0BFF]/.test(clean) || state.lang === 'ta';\n          const v = pickVoiceForStyle(hasTamil);\n          let idx = 0;\n\n          const finishSpeech = () => {\n            if (myJob !== speechJobId) return;\n            setMode('standby');\n            document.getElementById('stopSpeechBtn').classList.add('hidden');\n            if (state.handsFree && state.view === 'home' && !listening) {\n              setTimeout(() => { if (state.handsFree && !listening && myJob === speechJobId) toggleMic(); }, 550);\n            }\n          };\n\n          const speakNext = () => {\n            if (myJob !== speechJobId) return;\n            if (idx >= chunks.length) { finishSpeech(); return; }\n            const u = new SpeechSynthesisUtterance(chunks[idx++]);\n            if (v) u.voice = v;\n            u.lang = hasTamil ? 'ta-IN' : (v?.lang || 'en-US');\n            u.rate = Number(state.rate) || 1.0;\n            u.pitch = Number(state.pitch) || 1.0;\n            u.onstart = () => {\n              if (myJob !== speechJobId) return;\n              setMode('speaking');\n              document.getElementById('stopSpeechBtn').classList.remove('hidden');\n            };\n            u.onend = () => {\n              if (myJob !== speechJobId) return;\n              if (idx < chunks.length) setTimeout(speakNext, 40);\n              else finishSpeech();\n            };\n            u.onerror = () => {\n              if (myJob !== speechJobId) return;\n              setMode('standby');\n              document.getElementById('stopSpeechBtn').classList.add('hidden');\n            };\n            try { window.speechSynthesis.speak(u); } catch (_) { finishSpeech(); }\n          };\n\n          setTimeout(speakNext, busy ? 80 : 10);\n        } catch (_) {}\n      }\n\n      function stopSpeak() {\n        speechJobId++;\n        if ('speechSynthesis' in window) window.speechSynthesis.cancel();\n        setMode('standby');\n        document.getElementById('stopSpeechBtn').classList.add('hidden');\n      }\n\n      const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;\n      let rec = null, listening = false;\n      function toggleMic() {\n        if (!SpeechRec) {\n          toast('Use your Android keyboard \ud83c\udfa4 mic to speak!');\n          speak('Use your keyboard microphone icon to speak your order, and I will reply aloud.');\n          document.getElementById('chatInput').focus();\n          return;\n        }\n        if (listening && rec) { rec.stop(); return; }\n        stopSpeak();\n        rec = new SpeechRec();\n        rec.lang = state.lang === 'ta' ? 'ta-IN' : 'en-US';\n        rec.interimResults = true;\n        rec.onstart = () => { listening = true; setMode('listening'); };\n        let handledFinal = false;\n        rec.onresult = (e) => {\n          let txt = '', fin = false;\n          for (let i = e.resultIndex; i < e.results.length; i++) {\n            txt += e.results[i][0].transcript;\n            if (e.results[i].isFinal) fin = true;\n          }\n          document.getElementById('chatInput').value = txt;\n          if (fin && txt.trim() && !handledFinal) {\n            handledFinal = true;\n            try { rec.stop(); } catch (_) {}\n            document.getElementById('chatInput').value = '';\n            handleOrder(txt.trim(), 'VOICE');\n          }\n        };\n        rec.onerror = (ev) => {\n          listening = false; setMode('standby');\n          const code = ev?.error || '';\n          if (code === 'no-speech' || code === 'aborted') {\n            if (state.handsFree && state.view === 'home') {\n              setTimeout(() => { if (state.handsFree && !listening) toggleMic(); }, 700);\n            }\n            return;\n          }\n          if (code === 'not-allowed' || code === 'service-not-allowed') {\n            toast('Allow Microphone permission in Chrome site settings (or use keyboard \ud83c\udfa4).');\n            document.getElementById('chatInput').focus();\n          }\n        };\n        rec.onend = () => { listening = false; if (state.mode === 'listening') setMode('standby'); };\n        try { rec.start(); } catch (_) { listening = false; setMode('standby'); }\n      }\n\n      // ---------- INTERACTIVE ANIMATED ROBOT PET COMPANION ----------\n      let petAudioCtx = null;\n      function playPetChirp(kind) {\n        try {\n          const AC = window.AudioContext || window.webkitAudioContext;\n          if (!AC) return;\n          if (!petAudioCtx) petAudioCtx = new AC();\n          if (petAudioCtx.state === 'suspended') petAudioCtx.resume();\n          const osc = petAudioCtx.createOscillator();\n          const g = petAudioCtx.createGain();\n          osc.connect(g); g.connect(petAudioCtx.destination);\n          const now = petAudioCtx.currentTime;\n          osc.type = kind === 'cat' ? 'sine' : 'triangle';\n          osc.frequency.setValueAtTime(kind === 'cat' ? 680 : 480, now);\n          osc.frequency.exponentialRampToValueAtTime(kind === 'cat' ? 1040 : 780, now + 0.12);\n          g.gain.setValueAtTime(0.06, now);\n          g.gain.exponentialRampToValueAtTime(0.001, now + 0.18);\n          osc.start(now); osc.stop(now + 0.19);\n        } catch (_) {}\n      }\n\n      const petParticles = [];\n      function spawnPetSparks(count = 6) {\n        for (let i = 0; i < count; i++) {\n          petParticles.push({\n            x: 80 + (Math.random() - 0.5) * 44,\n            y: 66 + (Math.random() - 0.5) * 24,\n            vx: (Math.random() - 0.5) * 1.4,\n            vy: -0.9 - Math.random() * 1.1,\n            life: 1.0,\n            heart: i % 2 === 0\n          });\n        }\n      }\n\n      function initOrbCanvas() {\n        const canvas = document.getElementById('arcOrbCanvas');\n        if (!canvas || !window.THREE) return;\n\n        let renderer;\n        try {\n          renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });\n        } catch (_) {\n          return;\n        }\n        renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));\n        renderer.setSize(256, 256, false);\n        renderer.outputEncoding = THREE.sRGBEncoding;\n\n        const scene = new THREE.Scene();\n        const camera = new THREE.PerspectiveCamera(34, 1, 0.1, 100);\n        camera.position.set(0, 0.35, 5.4);\n        camera.lookAt(0, 0.05, 0);\n\n        // Studio soft lighting for rich 3D glossy white ceramic depth\n        scene.add(new THREE.AmbientLight(0x94a3b8, 0.72));\n        const keyLight = new THREE.DirectionalLight(0xffffff, 0.95);\n        keyLight.position.set(3.5, 5.2, 4.5);\n        scene.add(keyLight);\n        const rimCyan = new THREE.PointLight(0x22d3ee, 1.3, 12);\n        rimCyan.position.set(-3.2, 1.5, 2.5);\n        scene.add(rimCyan);\n        const rimViolet = new THREE.PointLight(0xa855f7, 1.1, 12);\n        rimViolet.position.set(3.2, -0.8, 2.2);\n        scene.add(rimViolet);\n\n        // Materials matching reference image: pearlescent white shell, glossy black visor, glowing cyan-violet rings\n        const whiteMat = new THREE.MeshPhysicalMaterial({\n          color: 0xf8fafc,\n          roughness: 0.22,\n          metalness: 0.06,\n          clearcoat: 0.85,\n          clearcoatRoughness: 0.14\n        });\n        const visorMat = new THREE.MeshPhysicalMaterial({\n          color: 0x050811,\n          roughness: 0.08,\n          metalness: 0.18,\n          clearcoat: 1.0,\n          clearcoatRoughness: 0.05\n        });\n        const glowCyanMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8 });\n        const glowVioletMat = new THREE.MeshBasicMaterial({ color: 0xa78bfa });\n\n        // Dynamic canvas texture for the glossy black visor with glowing cyan-to-violet curved eyes!\n        const faceCanvas = document.createElement('canvas');\n        faceCanvas.width = 256;\n        faceCanvas.height = 192;\n        const fctx = faceCanvas.getContext('2d');\n        const faceTex = new THREE.CanvasTexture(faceCanvas);\n\n        function drawFace(happy, blink, listening, speaking, t) {\n          fctx.clearRect(0, 0, 256, 192);\n          fctx.fillStyle = '#040711';\n          fctx.fillRect(0, 0, 256, 192);\n\n          // Glossy curved highlight on top-right of visor\n          const gloss = fctx.createRadialGradient(190, 42, 6, 175, 50, 75);\n          gloss.addColorStop(0, 'rgba(255,255,255,0.22)');\n          gloss.addColorStop(1, 'rgba(255,255,255,0)');\n          fctx.fillStyle = gloss;\n          fctx.fillRect(0, 0, 256, 192);\n\n          const THEMES = {\n            cyan:    { c1: '#38bdf8', c2: '#a855f7' },\n            violet:  { c1: '#c084fc', c2: '#38bdf8' },\n            emerald: { c1: '#34d399', c2: '#22d3ee' },\n            gold:    { c1: '#fbbf24', c2: '#fb923c' },\n            pink:    { c1: '#f472b6', c2: '#c084fc' }\n          };\n          const th = THEMES[state.glowTheme] || THEMES.cyan;\n          const activeMood = Date.now() < state.moodUntil ? state.mood : (state.mode === 'processing' ? 'thinking' : 'normal');\n\n          const grad = fctx.createLinearGradient(60, 60, 196, 140);\n          if (activeMood === 'alert') {\n            grad.addColorStop(0, '#fb7185');\n            grad.addColorStop(1, '#f43f5e');\n          } else if (listening) {\n            grad.addColorStop(0, '#34d399');\n            grad.addColorStop(1, '#22d3ee');\n          } else {\n            grad.addColorStop(0, th.c1);\n            grad.addColorStop(1, th.c2);\n          }\n\n          fctx.strokeStyle = grad;\n          fctx.fillStyle = grad;\n          fctx.lineWidth = 14;\n          fctx.lineCap = 'round';\n          fctx.shadowColor = activeMood === 'alert' ? '#f43f5e' : (listening ? '#34d399' : th.c1);\n          fctx.shadowBlur = 16;\n\n          if (activeMood === 'heart') {\n            [86, 170].forEach(cx => {\n              fctx.beginPath();\n              fctx.moveTo(cx, 112);\n              fctx.bezierCurveTo(cx - 24, 92, cx - 22, 68, cx, 82);\n              fctx.bezierCurveTo(cx + 22, 68, cx + 24, 92, cx, 112);\n              fctx.fill();\n            });\n          } else if (activeMood === 'thinking') {\n            for (let i = 0; i < 3; i++) {\n              const r = 8 + Math.sin(t * 6 - i * 1.1) * 4;\n              fctx.beginPath();\n              fctx.arc(88 + i * 40, 96, Math.max(4, r), 0, Math.PI * 2);\n              fctx.fill();\n            }\n          } else if (activeMood === 'wink') {\n            fctx.beginPath();\n            fctx.arc(86, 102, 22, Math.PI * 1.12, Math.PI * 1.88);\n            fctx.stroke();\n            fctx.beginPath();\n            fctx.moveTo(150, 96); fctx.lineTo(192, 96);\n            fctx.stroke();\n          } else if (activeMood === 'alert') {\n            fctx.beginPath();\n            fctx.moveTo(68, 84); fctx.lineTo(104, 102);\n            fctx.moveTo(188, 84); fctx.lineTo(152, 102);\n            fctx.stroke();\n          } else if (blink) {\n            fctx.beginPath();\n            fctx.moveTo(64, 96); fctx.lineTo(106, 96);\n            fctx.moveTo(150, 96); fctx.lineTo(192, 96);\n            fctx.stroke();\n          } else {\n            // Iconic happy curved arch eyes (matching reference 13622.jpg!)\n            const lift = happy ? -6 : Math.sin(t * 2.2) * 2;\n            const rEye = listening ? 24 : 22;\n            fctx.beginPath();\n            fctx.arc(88, 102 + lift, rEye, Math.PI * 1.12, Math.PI * 1.88);\n            fctx.stroke();\n            fctx.beginPath();\n            fctx.arc(168, 102 + lift, rEye, Math.PI * 1.12, Math.PI * 1.88);\n            fctx.stroke();\n          }\n\n          // Speaking voice waveform bar at bottom of visor\n          if (speaking) {\n            const amp = 6 + Math.abs(Math.sin(t * 11)) * 12;\n            fctx.fillRect(102, 142 - amp / 2, 52, amp);\n          }\n\n          faceTex.needsUpdate = true;\n        }\n\n        const robot = new THREE.Group();\n        scene.add(robot);\n\n        // --- BODY (Chubby cute glossy white 3D torso) ---\n        const bodyGeo = new THREE.SphereGeometry(0.68, 36, 36);\n        bodyGeo.scale(0.95, 1.02, 0.92);\n        const body = new THREE.Mesh(bodyGeo, whiteMat);\n        body.position.set(0, -0.52, 0);\n        robot.add(body);\n\n        // Glowing cyan-violet neck collar ring\n        const collar = new THREE.Mesh(new THREE.TorusGeometry(0.42, 0.055, 16, 48), glowCyanMat);\n        collar.rotation.x = Math.PI / 2;\n        collar.position.set(0, 0.07, 0);\n        robot.add(collar);\n\n        // --- HEAD GROUP (Big adorable rounded 3D head + glossy black visor + cute 3D robot dog ears) ---\n        const headGroup = new THREE.Group();\n        headGroup.position.set(0, 0.72, 0);\n        robot.add(headGroup);\n\n        const headGeo = new THREE.SphereGeometry(0.84, 40, 40);\n        headGeo.scale(1.06, 0.96, 0.98);\n        const headMesh = new THREE.Mesh(headGeo, whiteMat);\n        headGroup.add(headMesh);\n\n        // Curved glossy black glass visor facing +Z (straight toward viewer!)\n        const visorGeo = new THREE.SphereGeometry(0.79, 40, 32, Math.PI * 0.18, Math.PI * 0.64, Math.PI * 0.26, Math.PI * 0.48);\n        const visorMatTex = new THREE.MeshPhysicalMaterial({\n          map: faceTex,\n          emissiveMap: faceTex,\n          emissive: new THREE.Color(0xffffff),\n          emissiveIntensity: 0.9,\n          roughness: 0.08,\n          metalness: 0.1,\n          clearcoat: 1.0,\n          clearcoatRoughness: 0.04\n        });\n        const visor = new THREE.Mesh(visorGeo, visorMatTex);\n        visor.position.set(0, 0.01, 0.12);\n        headGroup.add(visor);\n\n        // Side glowing ear-pods (matching reference 13622.jpg) + cute articulated 3D floppy cyber-dog ears!\n        const leftEarGroup = new THREE.Group();\n        leftEarGroup.position.set(-0.88, 0.02, -0.02);\n        headGroup.add(leftEarGroup);\n\n        const earPodL = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.24, 0.1, 32), visorMat);\n        earPodL.rotation.z = Math.PI / 2;\n        leftEarGroup.add(earPodL);\n        const earRingL = new THREE.Mesh(new THREE.TorusGeometry(0.20, 0.035, 14, 32), glowCyanMat);\n        earRingL.rotation.y = Math.PI / 2;\n        earRingL.position.x = -0.05;\n        leftEarGroup.add(earRingL);\n        const dogFlapL = new THREE.Mesh(new THREE.SphereGeometry(0.24, 24, 24), whiteMat);\n        dogFlapL.scale.set(0.55, 1.45, 0.85);\n        dogFlapL.position.set(-0.14, -0.22, 0.02);\n        dogFlapL.rotation.z = 0.22;\n        leftEarGroup.add(dogFlapL);\n\n        const rightEarGroup = new THREE.Group();\n        rightEarGroup.position.set(0.88, 0.02, -0.02);\n        headGroup.add(rightEarGroup);\n\n        const earPodR = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.24, 0.1, 32), visorMat);\n        earPodR.rotation.z = Math.PI / 2;\n        rightEarGroup.add(earPodR);\n        const earRingR = new THREE.Mesh(new THREE.TorusGeometry(0.20, 0.035, 14, 32), glowVioletMat);\n        earRingR.rotation.y = Math.PI / 2;\n        earRingR.position.x = 0.05;\n        rightEarGroup.add(earRingR);\n        const dogFlapR = new THREE.Mesh(new THREE.SphereGeometry(0.24, 24, 24), whiteMat);\n        dogFlapR.scale.set(0.55, 1.45, 0.85);\n        dogFlapR.position.set(0.14, -0.22, 0.02);\n        dogFlapR.rotation.z = -0.22;\n        rightEarGroup.add(dogFlapR);\n\n        // --- ARMS (Right arm waves hello just like reference 13622.jpg!) ---\n        const armGeo = new THREE.SphereGeometry(0.22, 24, 24);\n        armGeo.scale(0.8, 1.7, 0.85);\n\n        const leftArm = new THREE.Group();\n        leftArm.position.set(-0.68, -0.34, 0.05);\n        const leftArmMesh = new THREE.Mesh(armGeo, whiteMat);\n        leftArmMesh.position.set(-0.08, -0.18, 0);\n        leftArmMesh.rotation.z = -0.32;\n        leftArm.add(leftArmMesh);\n        robot.add(leftArm);\n\n        const rightArm = new THREE.Group();\n        rightArm.position.set(0.68, -0.26, 0.08);\n        const rightArmMesh = new THREE.Mesh(armGeo, whiteMat);\n        rightArmMesh.position.set(0.18, 0.12, 0.08);\n        rightArmMesh.rotation.z = -0.88;\n        rightArm.add(rightArmMesh);\n        const cuffRing = new THREE.Mesh(new THREE.TorusGeometry(0.11, 0.028, 12, 24), glowCyanMat);\n        cuffRing.position.set(0.41, 0.28, 0.14);\n        cuffRing.rotation.y = Math.PI / 2.2;\n        rightArm.add(cuffRing);\n        robot.add(rightArm);\n\n        // --- FEET WITH GLOWING CYAN STRIPS ---\n        const footGeo = new THREE.SphereGeometry(0.24, 24, 24);\n        footGeo.scale(0.95, 0.9, 1.15);\n        const footL = new THREE.Mesh(footGeo, whiteMat);\n        footL.position.set(-0.30, -1.16, 0.04);\n        robot.add(footL);\n        const toeGlowL = new THREE.Mesh(new THREE.TorusGeometry(0.10, 0.022, 10, 24), glowCyanMat);\n        toeGlowL.rotation.x = Math.PI / 2;\n        toeGlowL.position.set(-0.30, -1.24, 0.16);\n        robot.add(toeGlowL);\n\n        const footR = new THREE.Mesh(footGeo, whiteMat);\n        footR.position.set(0.30, -1.16, 0.04);\n        robot.add(footR);\n        const toeGlowR = new THREE.Mesh(new THREE.TorusGeometry(0.10, 0.022, 10, 24), glowCyanMat);\n        toeGlowR.rotation.x = Math.PI / 2;\n        toeGlowR.position.set(0.30, -1.24, 0.16);\n        robot.add(toeGlowR);\n\n        // --- CUTE WAGGING 3D ROBOT DOG TAIL ---\n        const tailGroup = new THREE.Group();\n        tailGroup.position.set(0, -0.78, -0.58);\n        const tailMesh = new THREE.Mesh(new THREE.ConeGeometry(0.12, 0.56, 20), whiteMat);\n        tailMesh.position.set(0, 0.22, -0.14);\n        tailMesh.rotation.x = -0.65;\n        tailGroup.add(tailMesh);\n        const tailTip = new THREE.Mesh(new THREE.SphereGeometry(0.08, 16, 16), glowCyanMat);\n        tailTip.position.set(0, 0.44, -0.32);\n        tailGroup.add(tailTip);\n        robot.add(tailGroup);\n\n        // Soft glowing hover shadow under feet\n        const shadowRing = new THREE.Mesh(\n          new THREE.RingGeometry(0.35, 0.72, 40),\n          new THREE.MeshBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.16, side: THREE.DoubleSide })\n        );\n        shadowRing.rotation.x = -Math.PI / 2;\n        shadowRing.position.set(0, -1.36, 0);\n        scene.add(shadowRing);\n\n        let t = 0;\n        function animate() {\n          t += 0.04;\n          const happy = Date.now() < state.petHappyUntil;\n          const listening = state.mode === 'listening';\n          const speaking = state.mode === 'speaking';\n          const blink = !happy && !listening && (Math.sin(t * 0.55) > 0.975);\n\n          drawFace(happy, blink, listening, speaking, t);\n\n          // Gentle floating & breathing\n          robot.position.y = Math.sin(t * (happy || speaking ? 3.4 : 1.5)) * (happy || speaking ? 0.07 : 0.045);\n\n          // Smooth eye/head tracking toward pointer or gentle idle sway\n          const targetRotY = state.petPointer.active ? state.petPointer.x * 0.55 : Math.sin(t * 0.7) * 0.16;\n          const targetRotX = state.petPointer.active ? state.petPointer.y * 0.28 : (listening ? -0.12 : 0.04);\n          headGroup.rotation.y += (targetRotY - headGroup.rotation.y) * 0.12;\n          headGroup.rotation.x += (targetRotX - headGroup.rotation.x) * 0.12;\n          robot.rotation.y += (targetRotY * 0.4 - robot.rotation.y) * 0.08;\n\n          // Waving arm animation (waves enthusiastically when happy or speaking!)\n          rightArm.rotation.z = Math.sin(t * (happy ? 8.5 : speaking ? 5.5 : 2.2)) * (happy ? 0.28 : 0.12);\n\n          // Wagging 3D dog tail\n          tailGroup.rotation.z = Math.sin(t * (happy ? 12 : speaking ? 7 : 3.2)) * (happy ? 0.55 : 0.25);\n\n          // Perky dog ears\n          const earLift = listening ? 0.25 : happy ? 0.18 : Math.sin(t * 1.4) * 0.05;\n          leftEarGroup.rotation.z = -earLift;\n          rightEarGroup.rotation.z = earLift;\n\n          const THEME_HEX = { cyan: [0x22d3ee, 0xa78bfa], violet: [0xc084fc, 0x6366f1], emerald: [0x34d399, 0x22d3ee], gold: [0xfbbf24, 0xf97316], pink: [0xf472b6, 0xc084fc] };\n          const [th1, th2] = THEME_HEX[state.glowTheme] || THEME_HEX.cyan;\n          const alertOn = Date.now() < state.moodUntil && state.mood === 'alert';\n          glowCyanMat.color.setHex(alertOn ? 0xf43f5e : listening ? 0x34d399 : th1);\n          glowVioletMat.color.setHex(alertOn ? 0xfb7185 : th2);\n          rimCyan.color.setHex(alertOn ? 0xf43f5e : th1);\n          shadowRing.material.color.setHex(alertOn ? 0xf43f5e : th1);\n\n          renderer.render(scene, camera);\n          requestAnimationFrame(animate);\n        }\n        animate();\n      }\n\n      // ---------- PEER-REVIEWED EVIDENCE ASSESSMENT (NO HARDCODED PERCENTAGES) ----------\n      function computePossibilities(q, snippet, sourceCount = 0) {\n        return [\n          {\n            title: 'Retrieved Peer-Reviewed Evidence',\n            badge: sourceCount > 0 ? `${sourceCount} paper(s) retrieved` : 'Unverified (0 papers)',\n            desc: snippet ? snippet.slice(0, 180) : `Query \"${q}\" on PubMed / Europe PMC to retrieve primary peer-reviewed literature.`,\n            url: `https://pubmed.ncbi.nlm.nih.gov/?term=${encodeURIComponent(q)}`,\n            cta: 'Verify on PubMed'\n          },\n          {\n            title: 'Methodology & Controls Check',\n            badge: 'Verification Step',\n            desc: `Inspect sample size, positive/negative controls, statistical tests, and limitations in the full paper before drawing conclusions on \"${q}\".`,\n            url: `https://europepmc.org/search?query=${encodeURIComponent(q)}`,\n            cta: 'Open Europe PMC'\n          },\n          {\n            title: 'Uncertainty & Independent Replication',\n            badge: 'Epistemic Check',\n            desc: `Check independent replication studies and systematic reviews rather than relying on a single study or AI interpretation.`,\n            url: `https://scholar.google.com/scholar?q=${encodeURIComponent(q)}`,\n            cta: 'Check Scholar'\n          }\n        ];\n      }\n\n      async function fetchWithTimeout(url, ms = 3000) {\n        const ctrl = new AbortController();\n        const t = setTimeout(() => ctrl.abort(), ms);\n        try { const r = await fetch(url, { signal: ctrl.signal }); clearTimeout(t); return r; }\n        catch (e) { clearTimeout(t); throw e; }\n      }\n\n      async function scanWeb(query) {\n        const q = (query || '').trim();\n        if (!q) return;\n        state.lastQuery = q;\n        document.getElementById('searchInput').value = q;\n        document.getElementById('webStatusText').textContent = 'Scanning peer-reviewed papers...';\n        const intel = [];\n        let snippet = '';\n        // Phase 3: Prefer server-side /api/research gateway when reachable\n        if (state.gatewayHealth?.reachable) {\n          try {\n            const headers = { 'Content-Type': 'application/json' };\n            if (state.gatewayToken) headers['Authorization'] = `Bearer ${state.gatewayToken}`;\n            const sr = await fetch('/api/research', { method: 'POST', headers, body: JSON.stringify({ query: q }) });\n            if (sr.ok) {\n              const sd = await sr.json();\n              (sd.sources || []).forEach((s, idx) => {\n                if (idx === 0 && s.abstractSnippet) snippet = s.abstractSnippet;\n                intel.push({\n                  src: `${s.database} \u2022 ${s.journal} (${s.year})`,\n                  title: s.title,\n                  text: s.abstractSnippet,\n                  url: s.url,\n                  doi: s.doi || null\n                });\n              });\n              if (sd.sources?.length) {\n                sd.sources.slice(0, 3).forEach(s => {\n                  if (!state.references.some(r => r.url === s.url)) {\n                    state.references.unshift({ id: 'ref-' + Date.now() + '-' + Math.random().toString(36).slice(2, 5), title: s.title, journal: s.journal, year: s.year, doi: s.doi, url: s.url });\n                  }\n                });\n                state.references = state.references.slice(0, 25);\n                persist();\n              }\n            }\n          } catch (_) {}\n        }\n        if (!intel.length) try {\n          const r = await fetchWithTimeout(`https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=${encodeURIComponent(q)}&format=json&pageSize=4&resultType=core`, 5000);\n          if (r.ok) {\n            const d = await r.json();\n            const list = d?.resultList?.result || [];\n            list.forEach((p, idx) => {\n              const journal = p.journalTitle || p.source || 'Europe PMC';\n              const year = p.pubYear || '';\n              const abs = (p.abstractText || '').replace(/<[^>]+>/g, '').slice(0, 260);\n              const url = p.doi ? `https://doi.org/${p.doi}` : (p.pmid ? `https://pubmed.ncbi.nlm.nih.gov/${p.pmid}/` : `https://europepmc.org/search?query=${encodeURIComponent(q)}`);\n              if (idx === 0 && abs) snippet = abs;\n              intel.push({\n                src: `Europe PMC \u2022 ${journal}${year ? ' (' + year + ')' : ''}`,\n                title: p.title || q,\n                text: abs || `Peer-reviewed article (${p.authorString || 'Authors listed on journal page'}).`,\n                url\n              });\n            });\n          }\n        } catch (_) {}\n        if (intel.length < 2) {\n          try {\n            const cr = await fetchWithTimeout(`https://api.crossref.org/works?query=${encodeURIComponent(q)}&rows=3`, 4500);\n            if (cr.ok) {\n              const cd = await cr.json();\n              const items = cd?.message?.items || [];\n              items.forEach(it => {\n                const title = Array.isArray(it.title) ? it.title[0] : (it.title || q);\n                const journal = Array.isArray(it['container-title']) ? it['container-title'][0] : 'Crossref Journal';\n                const yr = it.published?.['date-parts']?.[0]?.[0] || '';\n                const url = it.DOI ? `https://doi.org/${it.DOI}` : (it.URL || `https://scholar.google.com/scholar?q=${encodeURIComponent(q)}`);\n                intel.push({\n                  src: `Crossref \u2022 ${journal}${yr ? ' (' + yr + ')' : ''}`,\n                  title,\n                  text: it.DOI ? `DOI: ${it.DOI} \u2014 Open to verify methodology, sample size, and controls.` : 'Peer-reviewed publication record.',\n                  url\n                });\n              });\n            }\n          } catch (_) {}\n        }\n        if (!intel.length) {\n          intel.push({ src: 'PubMed', title: `Peer-reviewed search for \"${q}\"`, text: 'Tap Open to inspect peer-reviewed studies directly on PubMed.', url: `https://pubmed.ncbi.nlm.nih.gov/?term=${encodeURIComponent(q)}` });\n        }\n        state.intel = intel;\n        state.poss = computePossibilities(q, snippet, intel.filter(x => x.src !== 'PubMed').length);\n        document.getElementById('webStatusText').textContent = `${intel.length} peer-reviewed source(s)`;\n        renderSearch();\n      }\n\n      // ---------- SECURE BACKEND GATEWAY CLIENT (PHASE 1) ----------\n      async function checkGatewayHealth(showToast = false) {\n        try {\n          const r = await fetchWithTimeout('/api/health', 6000);\n          if (!r.ok) throw new Error(`HTTP ${r.status}`);\n          const d = await r.json();\n          state.gatewayHealth = {\n            checked: true,\n            reachable: true,\n            geminiConfigured: Boolean(d?.providers?.gemini?.configured),\n            nvidiaConfigured: Boolean(d?.providers?.nvidia?.configured),\n            dailyCap: Number(d?.limits?.dailyCap) || 500,\n            dailyUsed: Number(d?.limits?.dailyUsed) || 0,\n            tokenRequired: Boolean(d?.auth?.tokenRequired)\n          };\n          renderBrain();\n          if (showToast) toast('Gateway health updated');\n          return state.gatewayHealth;\n        } catch (_) {\n          state.gatewayHealth = { checked: true, reachable: false, geminiConfigured: false, nvidiaConfigured: false, tokenRequired: false, dailyCap: 500, dailyUsed: 0 };\n          renderBrain();\n          if (showToast) toast('Backend gateway not reachable on this host');\n          return state.gatewayHealth;\n        }\n      }\n\n      // ---------- PHASE 4: STRUCTURED MEMORY RELEVANCE RETRIEVAL ----------\n      function tokenizeText(s) {\n        return String(s || '').toLowerCase().replace(/[^a-z0-9\\s]/g, ' ').split(/\\s+/).filter(w => w.length > 2);\n      }\n      function retrieveRelevantMemory(query, topK = 6) {\n        const qTokens = new Set(tokenizeText(query));\n        const pool = [\n          ...(state.memories || []).map((m, i) => ({ bucket: 'knowledge', text: m.text, recency: 1 / (i + 1) })),\n          ...(state.references || []).map((r, i) => ({ bucket: 'reference', text: `${r.title} (${r.journal}, ${r.year}${r.doi ? ', DOI: ' + r.doi : ''})`, recency: 1 / (i + 1) })),\n          ...(state.tasks || []).filter(t => !t.done).map((t, i) => ({ bucket: 'task', text: t.text, recency: 1 / (i + 1) })),\n          ...(state.notes || []).map((n, i) => ({ bucket: 'note', text: n.text, recency: 1 / (i + 1) }))\n        ];\n        if (!qTokens.size) return pool.slice(0, Math.min(3, topK));\n        const scored = pool.map(item => {\n          const toks = tokenizeText(item.text);\n          let overlap = 0;\n          for (const t of toks) if (qTokens.has(t)) overlap++;\n          const score = overlap > 0 ? (overlap / Math.sqrt(toks.length + 1)) + item.recency * 0.15 : 0;\n          return { ...item, score };\n        }).filter(x => x.score > 0).sort((a, b) => b.score - a.score);\n        return scored.slice(0, topK);\n      }\n\n      // ---------- PHASE 5: APPROVAL GATE & EXECUTION LOG ----------\n      let pendingApprovalResolve = null;\n      function logExecution(action, status, detail = '') {\n        state.executionLog.unshift({\n          id: 'log-' + Date.now(),\n          action,\n          status,\n          detail,\n          time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })\n        });\n        state.executionLog = state.executionLog.slice(0, 40);\n        persist();\n      }\n      function requestApproval(description) {\n        return new Promise((resolve) => {\n          const modal = document.getElementById('approvalModal');\n          const descEl = document.getElementById('approvalModalDesc');\n          if (!modal || !descEl) { resolve(true); return; }\n          descEl.textContent = description;\n          pendingApprovalResolve = resolve;\n          modal.classList.remove('hidden');\n          modal.classList.add('flex');\n        });\n      }\n\n      async function askGeminiLive(order, imageObj = null) {\n        const toneMap = {\n          friendly: 'Warm, lively, genuine best friend. Talk naturally and casually like a real close friend chatting with you \u2014 supportive, witty, easygoing, and never robotic or stiff \u2014 while still being a sharp AI expert whenever asked.',\n          sharp: 'Calm, sharp, strategic advisor and friend. Be clear, logical, and insightful.',\n          cute: 'Cheerful, sweet, playful best friend with upbeat energy (still genuinely smart and helpful).',\n          direct: 'Ultra-concise and direct friend. Answer in 1 to 3 crisp sentences.'\n        };\n        const taughtContext = (state.trained || []).slice(0, 15).map(p => `If asked \"${p.trigger}\" -> \"${p.answer}\"`).join('; ');\n        const proj = state.biotechProject || { title: '', hypothesis: '', step: 1 };\n        const biotechPrompt = state.biotechMode ? [\n          `BIOTECHNOLOGY RESEARCH & STUDY PARTNER (ABRI): Act as an evidence-first biotechnology research partner, literature analyst, personal tutor, and critical-thinking engine.`,\n          `Only trust peer-reviewed scientific literature (PubMed, Europe PMC, NCBI, Crossref, Cochrane, Nature, Science, Springer, ScienceDirect) and standard textbooks (Molecular Biology, Microbiology, Genetics, Biochemistry, Immunology, Cell Biology, Biotechnology). Never rely on Wikipedia, random blogs, or unverified social media as scientific evidence.`,\n          `Classify scientific claims clearly as Established, Supported, Preliminary, Contested, Unsupported, or Refuted with evidence, limitations, and uncertainties. Never invent DOIs, journal names, authors, or page numbers.`,\n          `Do not stop at passive suggestions: actively execute the next feasible digital research step and state the next action clearly. Challenge weak hypotheses or missing controls honestly. When tutoring, explain simply from foundations to lab applications and ask 1 checkpoint question at a time.`,\n          `Always follow standard laboratory safety, biosafety, and institutional ethics guidelines; flag any lab work that requires trained supervision or institutional approval.`,\n          proj.title ? `Active Biotech Project: \"${proj.title}\" (Step ${proj.step}/15${proj.hypothesis ? ', Hypothesis/Gap: ' + proj.hypothesis : ''}).` : ''\n        ].filter(Boolean).join(' ') : '';\n        const codingPrompt = `COMPUTER SCIENCE & CREATION ON ORDER: You are also an expert in Java, Python, C, C++, JavaScript, HTML/CSS, SQL, DSA, System Design, AI/ML, and Bioinformatics coding. Whenever the user asks you to create code, scripts, study guides, project plans, or documents, produce complete, ready-to-use output immediately.`;\n        const gameModePrompt = state.gameModeOn\n          ? 'GAME ASSISTANT MID-MATCH MODE: The user is gaming right now. Reply in 1 to 2 ultra-short, high-impact tactical sentences with zero fluff so you do not talk over footsteps.'\n          : '';\n        const easyTeacherPrompt = `EASY & SIMPLE TECHNIQUE TEACHER: Whenever the user asks to learn or understand any technique (biotech lab methods like PCR, Gel Electrophoresis, ELISA, Chromatography, Spectrophotometry, Cloning, Cell Culture, or any coding/stats/study technique), always teach it in super simple, friendly words with zero confusing jargon: (1) start with a 1-line real-life analogy so it clicks fast, (2) explain the steps simply (what happens and why), (3) point out key controls and common beginner mistakes, (4) give 1 real-world example, and (5) end with 1 quick, easy check question before moving on.`;\n        const sys = [\n          `You are Ace, the user's personal AI companion.`,\n          state.masterUnlocked ? `MASTER MODE UNLOCKED: Combine multidisciplinary reasoning across biotech research, statistics & probability, coding, and everyday help. Never invent citations or claim certainty when evidence is missing.` : '',\n          `Voice & Tone: ${toneMap[state.voiceScript] || toneMap.friendly}`,\n          state.customScript ? `User's Custom Voice Script: ${state.customScript}` : '',\n          biotechPrompt,\n          codingPrompt,\n          gameModePrompt,\n          easyTeacherPrompt,\n          `SECURITY RULE: Strictly refuse to open, access, control, or transact in any banking, UPI, payment, or restricted apps (${state.blockedApps.join(', ') || 'all banking & UPI apps'}).`,\n          `Language: ${state.lang === 'ta' ? 'Reply in natural, easy Tamil.' : state.lang === 'tn' ? 'Reply in friendly Tanglish (simple Tamil written in English letters mixed with simple English).' : 'Reply in super simple, everyday English with no hard jargon (or Tanglish if the user writes in Tanglish).'}`,\n          state.preferences.length ? `User Preferences: ${state.preferences.map(p => p.text).join('; ')}` : '',\n          state.predictMode ? `DEEP RESEARCH, STATISTICS & PROBABILITY: When forecasting outcomes, give calibrated probability ranges (Best / Expected / Worst case \u2014 never claim 100% certainty), state assumptions and key variables, and recommend the next step.` : '',\n          (() => {\n            const rel = retrieveRelevantMemory(order || '', 6);\n            return rel.length ? `Relevant Retrieved Context (by relevance, not raw dump): ${rel.map(x => `[${x.bucket}] ${x.text}`).join(' | ')}` : '';\n          })(),\n          taughtContext ? `Custom Rules (stored in memory, not model weights): ${taughtContext}` : ''\n        ].filter(Boolean).join(' ');\n\n        const history = state.feed.slice(-11, -1).map(m => ({\n          role: m.role === 'user' ? 'user' : 'model',\n          text: String(m.text || '').trim().slice(0, 600)\n        })).filter(m => m.text);\n\n        state.lastApiError = '';\n        state.lastApiErrorCategory = '';\n        state.lastResponseMeta = null;\n        const headers = { 'Content-Type': 'application/json' };\n        if (state.gatewayToken) headers['Authorization'] = `Bearer ${state.gatewayToken}`;\n\n        const ctrl = new AbortController();\n        const t = setTimeout(() => ctrl.abort(), 65000);\n        try {\n          const r = await fetch('/api/ai', {\n            method: 'POST',\n            headers,\n            body: JSON.stringify({\n              message: (order || 'Describe and explain this photo in simple words.').trim(),\n              history,\n              systemPrompt: sys,\n              image: (imageObj && imageObj.base64) ? { mime: imageObj.mime || 'image/jpeg', base64: imageObj.base64 } : null,\n              attachment: state.pendingAttachment && state.pendingAttachment.base64 ? { mime: state.pendingAttachment.mime, base64: state.pendingAttachment.base64, name: state.pendingAttachment.name } : null,\n              tier: state.masterUnlocked ? 'deep' : 'fast',\n              providerMode: state.providerMode || 'auto'\n            }),\n            signal: ctrl.signal\n          });\n          clearTimeout(t);\n          const d = await r.json().catch(() => ({}));\n          if (!r.ok || !d.ok) {\n            const errDetails = d?.providerErrors ? Object.entries(d.providerErrors).map(([k, v]) => `${k}: ${v}`).join(' | ') : '';\n            state.lastApiErrorCategory = d?.errorCategory || (r.status === 503 ? 'high_demand_503' : (r.status === 429 ? 'rate_limit_429' : 'provider_error'));\n            state.lastApiError = [d?.error || `HTTP ${r.status}`, errDetails].filter(Boolean).join(' \u2014 ');\n            return null;\n          }\n          const sections = [];\n          const realWarnings = Array.isArray(d.warnings)\n            ? d.warnings.filter(w => !/Single-provider mode.*was not requested/i.test(String(w)))\n            : [];\n          if (realWarnings.length) {\n            sections.push(`[System Notice]\\n${realWarnings.join(' ')}`);\n          }\n          sections.push(String(d.reply || '').trim());\n          if (state.pendingAttachment) {\n            state.pendingAttachment = null;\n            const dbar = document.getElementById('docPreviewBar');\n            if (dbar) { dbar.classList.add('hidden'); dbar.classList.remove('flex'); }\n          }\n          if (Array.isArray(d.toolExecutionLog) && d.toolExecutionLog.length) {\n            const okDbs = d.toolExecutionLog.filter(e => e.status === 'ok' || e.status === 'empty').map(e => e.database);\n            const failDbs = d.toolExecutionLog.filter(e => e.status === 'error' || e.status === 'timeout').map(e => `${e.database} (${e.error || e.status})`);\n            const audit = d.evidenceAudit || {};\n            const summaryParts = [\n              `Searched: ${okDbs.length ? okDbs.join(', ') : 'none succeeded'}`,\n              `Verified: ${(d.retrievedSources || []).length} (${audit.abstractsRetrievedCount || 0} abstracts, ${audit.fullTextOpenedCount || 0} open-access full text)`,\n              `Rejected off-topic/retracted: ${audit.rejectedCandidateCount || 0}`\n            ];\n            if (failDbs.length) summaryParts.push(`Unavailable: ${failDbs.join('; ')}`);\n            sections.push(`[Literature Tool Audit]\\n${summaryParts.join(' | ')}`);\n          }\n          if (Array.isArray(d.retrievedSources) && d.retrievedSources.length) {\n            sections.push(`[Verified Literature Sources]\\n${d.retrievedSources.slice(0, 6).map((s, i) => `[${s.sourceId || ('S' + (i + 1))}] ${s.title} (${s.year})${s.evidenceClass === 'preprint_not_peer_reviewed' ? ' [Preprint]' : ''}${s.doi ? ' \u2014 DOI: ' + s.doi : (s.pmid ? ' \u2014 PMID: ' + s.pmid : '')}`).join('\\n')}`);\n          }\n          if (Array.isArray(d.criticalChecks) && d.criticalChecks.length) {\n            sections.push(`[Evidence Verification Notes]\\n- ${d.criticalChecks.join('\\n- ')}`);\n          }\n          if (Array.isArray(d.uncertainties) && d.uncertainties.length) {\n            sections.push(`[Uncertainties / Evidence Gaps]\\n- ${d.uncertainties.join('\\n- ')}`);\n          }\n          state.lastResponseMeta = {\n            isComplete: d.isComplete !== false,\n            completionStatus: d.completionStatus || 'complete',\n            researchContext: d.researchContext || null\n          };\n          return sections.filter(Boolean).join('\\n\\n') || null;\n        } catch (err) {\n          clearTimeout(t);\n          state.lastApiErrorCategory = err?.name === 'AbortError' ? 'timeout' : 'network_error';\n          state.lastApiError = err?.name === 'AbortError' ? 'Gateway request timed out (65s)' : (err?.message || 'Backend gateway unreachable');\n          return null;\n        }\n      }\n\n      async function continueGeminiLive(msgId) {\n        const msg = state.feed.find(m => m.id === msgId);\n        const ctx = msg?.meta?.researchContext || state.pendingContinuation?.researchContext;\n        if (!msg || !ctx) { toast('No incomplete response to continue'); return; }\n        setMode('processing');\n        const headers = { 'Content-Type': 'application/json' };\n        if (state.gatewayToken) headers['Authorization'] = `Bearer ${state.gatewayToken}`;\n        const ctrl = new AbortController();\n        const t = setTimeout(() => ctrl.abort(), 65000);\n        try {\n          const r = await fetch('/api/ai', {\n            method: 'POST',\n            headers,\n            body: JSON.stringify({\n              action: 'continue',\n              continuationContext: { ...ctx, partialReply: msg.text },\n              tier: state.masterUnlocked ? 'deep' : 'fast',\n              providerMode: state.providerMode || 'auto'\n            }),\n            signal: ctrl.signal\n          });\n          clearTimeout(t);\n          const d = await r.json().catch(() => ({}));\n          setMode('standby');\n          if (!r.ok || !d.ok) {\n            toast(d?.error || 'Continuation failed \u2014 try again');\n            return;\n          }\n          const chunk = String(d.reply || '').trim();\n          if (chunk) {\n            msg.text = `${msg.text.trim()}\\n\\n${chunk}`;\n          }\n          msg.meta.incomplete = d.isComplete === false;\n          msg.meta.completionStatus = d.completionStatus || 'complete';\n          msg.meta.researchContext = d.researchContext || ctx;\n          if (!msg.meta.incomplete) state.pendingContinuation = null;\n          renderFeed();\n          if (chunk) speak(chunk);\n        } catch (err) {\n          clearTimeout(t);\n          setMode('standby');\n          toast(err?.name === 'AbortError' ? 'Continuation timed out' : 'Continuation failed');\n        }\n      }\n\n      // ---------- CORE COMMAND HANDLER (0ms INSTANT REPLY + SPEAK) ----------\n      function setChatVisible(show) {\n        state.chatVisible = show;\n        const drawer = document.getElementById('chatDrawer');\n        const stage = document.getElementById('stageWrapper');\n        const orb = document.getElementById('arcOrbBtn');\n        const toggleBtn = document.getElementById('toggleChatBtn');\n        if (!drawer || !stage || !orb) return;\n        if (show) {\n          drawer.classList.remove('hidden');\n          drawer.classList.add('flex');\n          stage.classList.remove('flex-1', 'justify-center');\n          stage.classList.add('shrink-0', 'pt-2', 'pb-2');\n          orb.classList.remove('w-64', 'h-64');\n          orb.classList.add('w-36', 'h-36');\n          if (toggleBtn) {\n            toggleBtn.classList.remove('hidden');\n            toggleBtn.textContent = 'Hide Chat';\n          }\n        } else {\n          drawer.classList.add('hidden');\n          drawer.classList.remove('flex');\n          stage.classList.remove('shrink-0', 'pt-2', 'pb-2');\n          stage.classList.add('flex-1', 'justify-center');\n          orb.classList.remove('w-36', 'h-36');\n          orb.classList.add('w-64', 'h-64');\n          if (toggleBtn) {\n            toggleBtn.classList.toggle('hidden', state.feed.length === 0);\n            toggleBtn.textContent = 'Show Chat';\n          }\n        }\n      }\n\n      function pushMsg(role, text, meta = {}) {\n        state.feed.push({\n          id: 'm-' + Date.now() + '-' + Math.random().toString(36).slice(2, 5),\n          role, text, meta,\n          time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })\n        });\n        if (!state.chatVisible) setChatVisible(true);\n        renderFeed();\n      }\n\n      function matchUserTaught(q) {\n        const low = q.toLowerCase();\n        for (const p of state.trained) {\n          if (p.trigger && low.includes(p.trigger.toLowerCase())) return p.answer;\n        }\n        return null;\n      }\n\n      function matchTrained(q) {\n        const taught = matchUserTaught(q);\n        if (taught) return { tag: '', text: taught };\n        const low = q.toLowerCase();\n        let best = null, bestScore = 0;\n        for (const d of PRETRAINED) {\n          const score = d.kw.reduce((acc, k) => acc + (low.includes(k) ? 1 : 0), 0);\n          if (score > bestScore) { bestScore = score; best = d; }\n        }\n        return best ? { tag: '', text: best.ans } : null;\n      }\n\n      function runTraining(fromChat) {\n        const summary = `${state.memories.length} memories \u2022 ${state.preferences.length} preferences \u2022 ${state.references.length} peer-reviewed refs \u2022 ${state.trained.length} custom rules \u2022 ${state.tasks.filter(t => !t.done).length} open tasks`;\n        const stageEl = document.getElementById('trainStageText');\n        const pctEl = document.getElementById('trainPctText');\n        if (stageEl) stageEl.textContent = summary;\n        if (pctEl) pctEl.textContent = state.masterUnlocked ? 'Deep Tier' : 'Fast Tier';\n        logExecution('Context & Memory Audit', 'completed', summary);\n        renderBrain();\n        const honestMsg = `Memory audit complete (${summary}). Note: stored items are retrieved into prompt context by relevance \u2014 they do not modify AI model weights.`;\n        if (fromChat) {\n          pushMsg('jarvis', honestMsg, {});\n          speak('Memory audit complete. Stored notes and rules are retrieved by relevance into context.');\n        } else {\n          toast('Memory audit complete');\n        }\n      }\n\n      const CORE_BANKING_TERMS = [\n        'gpay', 'google pay', 'phonepe', 'phone pe', 'paytm', 'bhim', 'upi',\n        'yono', 'sbi', 'hdfc', 'icici', 'axis bank', 'kotak', 'canara bank',\n        'indian bank', 'iob', 'union bank', 'bob world', 'netbanking', 'net banking',\n        'mobile banking', 'banking app', 'bank app', 'cred', 'groww', 'zerodha',\n        'upstox', 'angel one', 'paypal', 'send money', 'transfer money', 'pay money',\n        'bank transfer', 'bank balance', 'bank account', 'atm pin', 'cvv'\n      ];\n\n      function checkRestricted(low) {\n        for (const term of CORE_BANKING_TERMS) {\n          if (low.includes(term)) return term.toUpperCase();\n        }\n        if (/\\b(open|launch|use|pay|send|transfer|check|login|log in|access)\\b/i.test(low) && /\\b(bank|banking|wallet|payment|finance)\\b/i.test(low)) {\n          return 'BANKING / PAYMENT APP';\n        }\n        for (const custom of (state.blockedApps || [])) {\n          const c = String(custom || '').trim().toLowerCase();\n          if (c && low.includes(c)) return custom;\n        }\n        return null;\n      }\n\n      function parsePhoneAction(rawText) {\n        const cleaned = state.ownerPin\n          ? rawText.replace(new RegExp(state.ownerPin.replace(/[.*+?^${}()|[\\]\\\\]/g, '\\\\$&'), 'gi'), '').trim()\n          : rawText.trim();\n        const low = cleaned.toLowerCase();\n\n        // Call a phone number\n        const callM = cleaned.match(/^(?:call|dial|phone)\\s+([+\\d][\\d\\s\\-()]{5,})/i);\n        if (callM) {\n          const num = callM[1].replace(/[\\s\\-()]/g, '');\n          return { label: `Call ${callM[1].trim()}`, url: `tel:${num}`, direct: true, spoken: `Opening phone dialer for ${callM[1].trim()}.` };\n        }\n        // Send SMS\n        const smsM = cleaned.match(/^(?:sms|text|message)\\s+([+\\d][\\d\\s\\-()]{5,})(?:\\s+(.+))?$/i);\n        if (smsM) {\n          const num = smsM[1].replace(/[\\s\\-()]/g, '');\n          const body = smsM[2] ? `?body=${encodeURIComponent(smsM[2].trim())}` : '';\n          return { label: `Text ${smsM[1].trim()}`, url: `sms:${num}${body}`, direct: true, spoken: `Opening SMS to ${smsM[1].trim()}.` };\n        }\n        // Email\n        const mailM = cleaned.match(/^(?:email|mail)\\s+([\\w.+-]+@[\\w.-]+\\.[a-z]{2,})/i);\n        if (mailM) {\n          return { label: `Email ${mailM[1]}`, url: `mailto:${mailM[1]}`, direct: true, spoken: `Opening email composer for ${mailM[1]}.` };\n        }\n        // Play on YouTube\n        const ytPlay = cleaned.match(/^(?:play|watch)\\s+(.+?)(?:\\s+on\\s+youtube)?$/i);\n        if (ytPlay && /youtube/i.test(low)) {\n          const q = ytPlay[1].replace(/\\s+on\\s+youtube$/i, '').trim();\n          return { label: `YouTube: ${q}`, url: `https://www.youtube.com/results?search_query=${encodeURIComponent(q)}`, spoken: `Opening YouTube for ${q}.` };\n        }\n        // Navigate / Directions in Google Maps\n        const mapM = cleaned.match(/^(?:navigate to|directions to|take me to|route to|open maps for)\\s+(.+)/i);\n        if (mapM) {\n          const dest = mapM[1].trim();\n          return { label: `Maps: ${dest}`, url: `https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(dest)}`, spoken: `Opening Google Maps for ${dest}.` };\n        }\n        // Open common safe Android apps\n        const openM = low.match(/^(?:open|launch|start)\\s+(.+)/i);\n        if (openM) {\n          const target = openM[1].trim();\n          const APP_MAP = [\n            { keys: ['youtube', 'yt'], name: 'YouTube', url: 'https://m.youtube.com/' },\n            { keys: ['whatsapp', 'whats app'], name: 'WhatsApp', url: 'https://api.whatsapp.com/' },\n            { keys: ['maps', 'google maps'], name: 'Google Maps', url: 'https://maps.google.com/' },\n            { keys: ['gmail', 'email', 'mail'], name: 'Gmail', url: 'https://mail.google.com/' },\n            { keys: ['instagram', 'insta'], name: 'Instagram', url: 'https://www.instagram.com/' },\n            { keys: ['spotify', 'music'], name: 'Spotify', url: 'https://open.spotify.com/' },\n            { keys: ['telegram'], name: 'Telegram', url: 'https://t.me/' },\n            { keys: ['calendar', 'google calendar'], name: 'Google Calendar', url: 'https://calendar.google.com/' },\n            { keys: ['google', 'chrome', 'browser'], name: 'Google', url: 'https://www.google.com/' },\n            { keys: ['translate', 'google translate'], name: 'Google Translate', url: 'https://translate.google.com/' },\n            { keys: ['twitter', 'x'], name: 'X', url: 'https://x.com/' }\n          ];\n          for (const app of APP_MAP) {\n            if (app.keys.some(k => target === k || target.startsWith(k + ' '))) {\n              return { label: `Open ${app.name}`, url: app.url, spoken: `Opening ${app.name}.` };\n            }\n          }\n        }\n        return null;\n      }\n\n      function executePhoneAction(action) {\n        const msg = `${action.spoken} Tap below if Android didn't switch automatically.`;\n        pushMsg('jarvis', msg, { tag: 'Phone Action', url: action.url, urlLabel: `${action.label} \u2197` });\n        speak(action.spoken);\n        try {\n          if (action.direct) { window.location.href = action.url; }\n          else { window.open(action.url, '_blank', 'noopener,noreferrer'); }\n        } catch (_) {}\n      }\n\n      function setMood(mood, ms = 4500) {\n        state.mood = mood;\n        state.moodUntil = Date.now() + ms;\n      }\n\n      function renderGlowUI() {\n        document.querySelectorAll('.glow-btn').forEach(btn => {\n          const active = btn.getAttribute('data-glow') === state.glowTheme;\n          btn.className = active\n            ? 'glow-btn px-2 py-1.5 rounded-xl border border-cyan-400 bg-cyan-400/20 text-cyan-200 text-[11px] font-semibold cursor-pointer'\n            : 'glow-btn px-2 py-1.5 rounded-xl border border-sky-400/20 bg-slate-950 text-slate-300 text-[11px] font-semibold cursor-pointer';\n        });\n      }\n\n      // ---------- FOCUS TIMER WITH AUDIO CHIME ----------\n      let timerInt = null, timerRem = 0, timerPaused = false;\n      function playChime() {\n        try {\n          const AC = window.AudioContext || window.webkitAudioContext;\n          if (!AC) return;\n          const ctx = new AC();\n          [523.25, 659.25, 783.99].forEach((freq, idx) => {\n            const osc = ctx.createOscillator(), g = ctx.createGain();\n            osc.connect(g); g.connect(ctx.destination);\n            osc.type = 'sine';\n            const t0 = ctx.currentTime + idx * 0.16;\n            osc.frequency.setValueAtTime(freq, t0);\n            g.gain.setValueAtTime(0.08, t0);\n            g.gain.exponentialRampToValueAtTime(0.001, t0 + 0.35);\n            osc.start(t0); osc.stop(t0 + 0.36);\n          });\n        } catch (_) {}\n      }\n      function updateTimerDisplay() {\n        const m = Math.floor(timerRem / 60), s = timerRem % 60;\n        const el = document.getElementById('timerClock');\n        if (el) el.textContent = `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;\n      }\n      function stopTimer() {\n        if (timerInt) { clearInterval(timerInt); timerInt = null; }\n        timerRem = 0; timerPaused = false;\n        const b = document.getElementById('timerBanner');\n        if (b) { b.classList.add('hidden'); b.classList.remove('flex'); }\n      }\n      function startFocusTimer(seconds, label = 'Focus Timer') {\n        stopTimer();\n        timerRem = Math.max(5, Math.round(seconds));\n        timerPaused = false;\n        const b = document.getElementById('timerBanner');\n        const lbl = document.getElementById('timerLabel');\n        const pb = document.getElementById('timerPauseBtn');\n        if (lbl) lbl.textContent = label;\n        if (pb) pb.textContent = 'Pause';\n        if (b) { b.classList.remove('hidden'); b.classList.add('flex'); }\n        updateTimerDisplay();\n        timerInt = setInterval(() => {\n          if (timerPaused) return;\n          timerRem--;\n          updateTimerDisplay();\n          if (timerRem <= 0) {\n            stopTimer();\n            playChime();\n            setMood('heart', 6000);\n            const msg = state.lang === 'tn'\n              ? `${label} mudinjiduchu! Super-a finish pannita!`\n              : `${label} finished! Great job!`;\n            pushMsg('jarvis', msg, {});\n            speak(msg);\n          }\n        }, 1000);\n      }\n\n      // ---------- DAILY BRIEFING ----------\n      async function runDailyBriefing() {\n        const now = new Date();\n        const dateStr = now.toLocaleDateString([], { weekday: 'long', month: 'long', day: 'numeric' });\n        const timeStr = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });\n        const openTasks = state.tasks.filter(t => !t.done);\n        let weatherStr = '';\n        try {\n          const wr = await fetchWithTimeout('https://api.open-meteo.com/v1/forecast?latitude=11.6643&longitude=78.1460&current=temperature_2m&timezone=auto', 2500);\n          if (wr.ok) {\n            const wd = await wr.json();\n            if (wd?.current?.temperature_2m !== undefined) {\n              weatherStr = ` Temperature is ${Math.round(wd.current.temperature_2m)}\u00b0C.`;\n            }\n          }\n        } catch (_) {}\n        const taskPart = openTasks.length\n          ? `You have ${openTasks.length} pending task${openTasks.length > 1 ? 's' : ''}: ${openTasks.slice(0, 3).map(t => t.text).join('; ')}.`\n          : 'Your task list is clear today.';\n        const notePart = state.notes.length ? ` You also have ${state.notes.length} saved voice note${state.notes.length > 1 ? 's' : ''}.` : '';\n        const msg = state.lang === 'tn'\n          ? `Good morning! Innaiku ${dateStr}, time ${timeStr}.${weatherStr} ${openTasks.length ? openTasks.length + ' task pending iruku.' : 'Tasks ellam clear!'} First important work-a 25 minutes focus panni start pannunga!`\n          : `Good morning! It is ${timeStr} on ${dateStr}.${weatherStr} ${taskPart}${notePart} Start with your #1 task for 25 focused minutes.`;\n        setMood('wink', 5000);\n        pushMsg('jarvis', msg, {});\n        speak(msg);\n      }\n\n      // ---------- SMART VOICE NOTES ----------\n      function renderNotes() {\n        const nl = document.getElementById('notesList');\n        if (!nl) return;\n        nl.innerHTML = '';\n        if (!state.notes.length) {\n          nl.innerHTML = '<div class=\"text-xs text-slate-500\">No notes yet. Say \"Note: ...\" or type above.</div>';\n          return;\n        }\n        state.notes.forEach(n => {\n          const d = document.createElement('div');\n          d.className = 'rounded-xl bg-slate-950/75 border border-sky-400/15 px-3 py-2 flex items-start justify-between gap-2 text-xs';\n          d.innerHTML = `<div><div class=\"text-slate-100\">${esc(n.text)}</div><div class=\"text-[10px] text-slate-500 mt-0.5\">${esc(n.time)}</div></div><button type=\"button\" data-del-note=\"${esc(n.id)}\" class=\"text-rose-400 text-[11px] cursor-pointer shrink-0\">Delete</button>`;\n          nl.appendChild(d);\n        });\n      }\n\n      async function summarizeAllNotes() {\n        if (!state.notes.length) { toast('Add a note first'); return; }\n        const joined = state.notes.map((n, i) => `${i + 1}. ${n.text}`).join('\\n');\n        switchView('home');\n        if (state.gatewayHealth.reachable) {\n          setMode('processing');\n          const sum = await askGeminiLive(`Summarize these personal notes into short, simple bullet points:\\n${joined}`);\n          setMode('standby');\n          if (sum) { pushMsg('jarvis', sum, {}); speak(sum); return; }\n        }\n        const localSum = 'Notes Summary:\\n' + state.notes.slice(0, 6).map(n => `\u2022 ${n.text}`).join('\\n');\n        pushMsg('jarvis', localSum, {});\n        speak(`Here is your summary of ${state.notes.length} notes. ` + state.notes.slice(0, 3).map(n => n.text).join('. '));\n      }\n\n      function renderSecuritySettings() {\n        const list = document.getElementById('blockedAppsList');\n        if (list) {\n          list.innerHTML = '';\n          const corePill = document.createElement('span');\n          corePill.className = 'px-2 py-0.5 rounded-full text-[10px] bg-rose-500/15 border border-rose-400/30 text-rose-200';\n          corePill.textContent = '\ud83d\udd12 All Banking & UPI Apps';\n          list.appendChild(corePill);\n          (state.blockedApps || []).forEach((appName) => {\n            const chip = document.createElement('span');\n            chip.className = 'inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] bg-slate-900 border border-rose-400/30 text-slate-200';\n            chip.innerHTML = `<span>${esc(appName)}</span><button type=\"button\" data-unblock=\"${esc(appName)}\" class=\"text-rose-300 hover:text-rose-200 cursor-pointer\">\u00d7</button>`;\n            list.appendChild(chip);\n          });\n        }\n        const badge = document.getElementById('pinStatusBadge');\n        if (badge) {\n          badge.textContent = state.ownerPin ? 'LOCKED' : 'OFF';\n          badge.className = state.ownerPin\n            ? 'px-2 py-0.5 rounded-full text-[10px] font-semibold bg-cyan-500/20 text-cyan-300 border border-cyan-400/40'\n            : 'px-2 py-0.5 rounded-full text-[10px] font-semibold bg-slate-800 text-slate-400';\n        }\n      }\n\n      async function handleOrder(raw, src = 'TEXT') {\n        let text = String(raw || '').trim();\n        if (!text) return;\n\n        // Ace Wake-Word Detection (\"Hey Ace ...\" / \"Ace ...\")\n        const wakeOnly = /^(hey\\s+ace|ok\\s+ace|okay\\s+ace|yo\\s+ace|ace)[!.,?\\s]*$/i.test(text);\n        if (wakeOnly) {\n          const wakeReply = state.lang === 'tn' ? 'Sollu macha! Ace ready-aa irukken.' : 'Yes! Ace is listening \u2014 tell me what to do.';\n          pushMsg('jarvis', wakeReply, { tag: 'Voice Control' });\n          speak(wakeReply);\n          return;\n        }\n        text = text.replace(/^(hey\\s+ace|ok\\s+ace|okay\\s+ace|yo\\s+ace|ace)[,:\\s]+/i, '').trim() || text;\n\n        const oid = `ORD-${String(state.orders.length + 1).padStart(3, '0')}`;\n        state.orders.unshift({ id: oid, text, src, time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) });\n        persist(); renderTasksAndOrders();\n\n        pushMsg('user', text, { oid });\n        const low = text.trim().toLowerCase();\n\n        // Instant Ace Voice Control Commands (0ms local execution)\n        if (/^(stop speaking|stop voice|be quiet|quiet|shut up|mute voice|mute)$/i.test(low)) {\n          stopSpeaking();\n          state.voiceOn = false;\n          pushMsg('jarvis', 'Voice muted.', { tag: 'Voice Control' });\n          return;\n        }\n        if (/^(unmute voice|unmute|voice on|start speaking)$/i.test(low)) {\n          state.voiceOn = true;\n          const r = 'Voice is back on!';\n          pushMsg('jarvis', r, { tag: 'Voice Control' });\n          speak(r);\n          return;\n        }\n        if (/^(clear chat|reset chat|clean chat)$/i.test(low)) {\n          state.feed = [];\n          state.pendingContinuation = null;\n          renderFeed();\n          const r = 'Chat cleared.';\n          pushMsg('jarvis', r, { tag: 'Voice Control' });\n          speak(r);\n          return;\n        }\n        if (/^(switch to|use|change language to)\\s+(tamil|tanglish|english)$/i.test(low)) {\n          const targetLang = low.includes('tanglish') ? 'tn' : low.includes('tamil') ? 'ta' : 'en';\n          state.lang = targetLang;\n          persist();\n          const lbl = document.getElementById('langToggleBtn');\n          if (lbl) lbl.textContent = targetLang.toUpperCase();\n          const r = targetLang === 'tn' ? 'Tanglish mode on panniten!' : targetLang === 'ta' ? '\u0ba4\u0bae\u0bbf\u0bb4\u0bcd \u0baa\u0baf\u0ba9\u0bcd\u0bae\u0bc1\u0bb1\u0bc8 \u0b87\u0baf\u0b95\u0bcd\u0b95\u0baa\u0bcd\u0baa\u0b9f\u0bcd\u0b9f\u0ba4\u0bc1!' : 'Switched to English.';\n          pushMsg('jarvis', r, { tag: 'Voice Control' });\n          speak(r);\n          return;\n        }\n        if (/^(switch to|use)\\s+(nvidia|gemini|auto)(\\s+mode|\\s+engine|\\s+api)?$/i.test(low)) {\n          const mode = low.includes('nvidia') ? 'nvidia' : low.includes('gemini') ? 'gemini' : 'auto';\n          state.providerMode = mode;\n          try { localStorage.setItem('ace_provider_mode', mode); } catch (_) {}\n          const pmEl = document.getElementById('providerModeSelect');\n          if (pmEl) pmEl.value = mode;\n          const r = `Switched AI engine to ${mode.toUpperCase()}.`;\n          pushMsg('jarvis', r, { tag: 'Voice Control' });\n          speak(r);\n          return;\n        }\n        if (/^(open|show)\\s+(smart advance|smart menu|menu|tabs|nav|navigation)$/i.test(low)) {\n          toggleSmartAdvance(true);\n          const r = 'Smart Advance menu opened.';\n          pushMsg('jarvis', r, { tag: 'Voice Control' });\n          speak(r);\n          return;\n        }\n        if (/^(hide|close)\\s+(smart advance|smart menu|menu|tabs|nav|navigation)$/i.test(low)) {\n          toggleSmartAdvance(false);\n          const r = 'Smart Advance menu hidden.';\n          pushMsg('jarvis', r, { tag: 'Voice Control' });\n          speak(r);\n          return;\n        }\n        if (/^(back to ace|go home|close tab)$/i.test(low)) {\n          switchView('home');\n          const r = 'Back on Ace.';\n          pushMsg('jarvis', r, { tag: 'Voice Control' });\n          speak(r);\n          return;\n        }\n        if (/^(open|go to|show)\\s+(game|game mode|game hub|gaming|gaming tool)$/i.test(low)) {\n          switchView('game');\n          const r = 'Opened Ace Game Hub.';\n          pushMsg('jarvis', r, { tag: 'Voice Control' });\n          speak(r);\n          return;\n        }\n        if (/^(game mode|mid-match voice)\\s+(on|off)$/i.test(low)) {\n          state.gameModeOn = /on$/i.test(low);\n          try { localStorage.setItem('ace_game_mode', state.gameModeOn ? '1' : '0'); } catch (_) {}\n          if (typeof syncGameHubUI === 'function') syncGameHubUI();\n          const r = state.gameModeOn ? 'Game Mode ON \u2014 short tactical voice callouts active.' : 'Game Mode OFF.';\n          pushMsg('jarvis', r, { tag: 'Voice Control' });\n          speak(r);\n          return;\n        }\n        const logMatchRe = text.match(/^(?:log\\s+match|match\\s+log)\\s+(\\d+)\\s*kills?(?:\\s+(win|booyah|top\\s*5|loss))?/i);\n        if (logMatchRe && typeof logGameMatch === 'function') {\n          const kills = Number(logMatchRe[1]) || 0;\n          const resRaw = (logMatchRe[2] || 'win').toLowerCase();\n          const result = /loss/.test(resRaw) ? 'loss' : /top/.test(resRaw) ? 'top5' : 'win';\n          logGameMatch(kills, result);\n          const r = `Logged match: ${kills} kills (${result.toUpperCase()}).`;\n          pushMsg('jarvis', r, { tag: 'Game Hub' });\n          speak(r);\n          return;\n        }\n        const timerRe = text.match(/^(?:start\\s+)?(\\d+)\\s*(sec|second|seconds|min|minute|minutes)\\s*(?:zone\\s+)?timer/i);\n        if (timerRe && typeof startGameTimer === 'function') {\n          const n = Number(timerRe[1]) || 60;\n          const secs = /min/i.test(timerRe[2]) ? n * 60 : n;\n          startGameTimer(Math.min(1800, Math.max(5, secs)));\n          const r = `Started ${n} ${timerRe[2]} game timer.`;\n          pushMsg('jarvis', r, { tag: 'Game Hub' });\n          speak(r);\n          return;\n        }\n        if (/^(tilt reset|reset focus|focus reset)$/i.test(low) && typeof runTiltReset === 'function') {\n          runTiltReset();\n          return;\n        }\n        if (/^(open|go to|show)\\s+(home|assistant|brain|search|ai hub|studio|creative studio|tasks)$/i.test(low)) {\n          const v = /brain/.test(low) ? 'brain' : /search/.test(low) ? 'search' : /(ai hub|studio)/.test(low) ? 'ai' : /tasks/.test(low) ? 'tasks' : 'home';\n          switchView(v);\n          const r = `Opened ${v === 'ai' ? 'AI Hub' : v.charAt(0).toUpperCase() + v.slice(1)}.`;\n          pushMsg('jarvis', r, { tag: 'Voice Control' });\n          speak(r);\n          return;\n        }\n        if (/^(open|show)\\s+(photo generator|photo editor|video editor|video generator)$/i.test(low)) {\n          switchView('ai');\n          const tabKey = /photo generator/.test(low) ? 'img-gen' : /photo editor/.test(low) ? 'photo-edit' : /video editor/.test(low) ? 'video-edit' : 'vid-gen';\n          const btn = document.querySelector(`[data-studio-tab=\"${tabKey}\"]`);\n          if (btn) btn.click();\n          const r = `Opened ${text.replace(/^(open|show)\\s+/i, '')}.`;\n          pushMsg('jarvis', r, { tag: 'Voice Control' });\n          speak(r);\n          return;\n        }\n        const genPhotoMatch = text.match(/^(?:generate|create|make)\\s+(?:a\\s+)?(?:photo|image|picture)\\s+(?:of\\s+)?(.+)$/i);\n        if (genPhotoMatch && genPhotoMatch[1]) {\n          switchView('ai');\n          const tabBtn = document.querySelector('[data-studio-tab=\"img-gen\"]');\n          if (tabBtn) tabBtn.click();\n          const promptEl = document.getElementById('imgGenPrompt');\n          const runBtn = document.getElementById('imgGenRunBtn');\n          if (promptEl && runBtn) {\n            promptEl.value = genPhotoMatch[1].trim();\n            runBtn.click();\n            const r = `Generating photo for: ${genPhotoMatch[1].trim()}`;\n            pushMsg('jarvis', r, { tag: 'Voice Control' });\n            speak(r);\n            return;\n          }\n        }\n        const addTaskMatch = text.match(/^(?:add|create|new)\\s+task\\s+(.+)$/i);\n        if (addTaskMatch && addTaskMatch[1]) {\n          state.tasks.unshift({ id: 't-' + Date.now(), text: addTaskMatch[1].trim(), done: false });\n          persist(); renderTasksAndOrders();\n          const r = `Added task: ${addTaskMatch[1].trim()}`;\n          pushMsg('jarvis', r, { tag: 'Voice Control' });\n          speak(r);\n          return;\n        }\n\n        // 0. Hard-Locked Banking, UPI & Restricted App Guard\n        const blockedHit = checkRestricted(low);\n        if (blockedHit) {\n          setMood('alert', 5500);\n          const r = state.lang === 'ta'\n            ? `\u0baa\u0bbe\u0ba4\u0bc1\u0b95\u0bbe\u0baa\u0bcd\u0baa\u0bc1\u0b95\u0bcd\u0b95\u0bbe\u0b95 \u0ba4\u0b9f\u0bc1\u0b95\u0bcd\u0b95\u0baa\u0bcd\u0baa\u0b9f\u0bcd\u0b9f\u0ba4\u0bc1: \u0bb5\u0b99\u0bcd\u0b95\u0bbf, UPI \u0bae\u0bb1\u0bcd\u0bb1\u0bc1\u0bae\u0bcd \u0b95\u0b9f\u0bcd\u0b9f\u0bc1\u0baa\u0bcd\u0baa\u0b9f\u0bc1\u0ba4\u0bcd\u0ba4\u0baa\u0bcd\u0baa\u0b9f\u0bcd\u0b9f \u0b9a\u0bc6\u0baf\u0bb2\u0bbf\u0b95\u0bb3\u0bc8 (${blockedHit}) Actleo \u0baa\u0baf\u0ba9\u0bcd\u0baa\u0b9f\u0bc1\u0ba4\u0bcd\u0ba4\u0bbe\u0ba4\u0bc1.`\n            : state.lang === 'tn'\n              ? `Safety-kaga block panniten: banking, UPI, payment apps (${blockedHit}) Actleo use pannadhu.`\n              : `Blocked for your safety: banking, UPI, and restricted apps (${blockedHit}) cannot be controlled by Actleo.`;\n          pushMsg('jarvis', r, { tag: 'Security Blocked' });\n          speak(r);\n          return;\n        }\n\n        // Cute heart mood on warm/praise words\n        if (/\\b(love you|thank you|thanks|awesome|good boy|good job|cute|super|mass|semma)\\b/i.test(low)) {\n          setMood('heart', 5500);\n          playPetChirp('dog');\n        }\n\n        // 0.2 Photo Vision\n        if (state.pendingImage) {\n          const imgObj = state.pendingImage;\n          state.pendingImage = null;\n          const bar = document.getElementById('imgPreviewBar');\n          if (bar) { bar.classList.add('hidden'); bar.classList.remove('flex'); }\n          if (!state.apiKey) {\n            const r = 'Photo received! Paste your free Gemini API key in the Brain tab so Actleo can see and explain photos.';\n            pushMsg('jarvis', r, {}); speak(r); return;\n          }\n          setMode('processing');\n          const visionReply = await askGeminiLive(text, imgObj);\n          setMode('standby');\n          const finalReply = visionReply || 'I could not read that photo right now. Please try again with a clear photo.';\n          pushMsg('jarvis', finalReply, {});\n          speak(finalReply);\n          return;\n        }\n\n        // 0.3 Voice Focus Timer\n        const tMatch = low.match(/(?:start|set)\\s+(?:a\\s+)?(?:focus\\s+|study\\s+)?timer(?:\\s+for)?\\s+(\\d+)\\s*(sec|second|seconds|min|minute|minutes|hr|hour|hours)/i)\n          || low.match(/timer\\s+(\\d+)\\s*(sec|second|seconds|min|minute|minutes|hr|hour|hours)/i);\n        if (tMatch) {\n          const n = parseInt(tMatch[1], 10);\n          const unit = tMatch[2].toLowerCase();\n          const secs = unit.startsWith('h') ? n * 3600 : unit.startsWith('m') ? n * 60 : n;\n          startFocusTimer(secs, `${n} ${unit} Timer`);\n          const r = state.lang === 'tn'\n            ? `${n} ${unit} timer start panniten! Time mudinjadhum solren.`\n            : `Started your ${n} ${unit} timer. I will chime when time is up.`;\n          pushMsg('jarvis', r, {}); speak(r); return;\n        }\n\n        // 0.4 Daily Briefing\n        if (/^(good morning|daily briefing|brief me|morning briefing)/i.test(low)) {\n          await runDailyBriefing();\n          return;\n        }\n\n        // 0.45 Voice Notes\n        if (/^(?:take a note|save note|note:)/i.test(low)) {\n          const body = text.replace(/^(?:take a note|save note|note:)\\s*/i, '').trim();\n          if (body) {\n            state.notes.unshift({ id: 'n-' + Date.now(), text: body, time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) });\n            persist(); renderNotes();\n            const r = state.lang === 'tn' ? `Note save panniten: \"${body}\".` : `Saved to your notes: \"${body}\".`;\n            pushMsg('jarvis', r, {}); speak(r); return;\n          }\n        }\n        if (/^(summarize notes|summarize my notes)/i.test(low)) {\n          await summarizeAllNotes();\n          return;\n        }\n\n        // 0.5 Safe Voice Phone Action Launcher (with optional Owner PIN check)\n        const phoneAction = parsePhoneAction(text);\n        if (phoneAction) {\n          if (state.ownerPin && !low.includes(state.ownerPin.toLowerCase())) {\n            state.pendingAction = phoneAction;\n            const pm = document.getElementById('pinModal');\n            const desc = document.getElementById('pinModalDesc');\n            const inp = document.getElementById('pinVerifyInput');\n            if (desc) desc.textContent = `Enter your Owner PIN to run: ${phoneAction.label}`;\n            if (inp) inp.value = '';\n            if (pm) { pm.classList.remove('hidden'); pm.classList.add('flex'); }\n            const r = `Owner PIN required before running \"${phoneAction.label}\".`;\n            pushMsg('jarvis', r, { tag: 'PIN Required' });\n            speak('Please enter your owner PIN to continue.');\n            return;\n          }\n          executePhoneAction(phoneAction);\n          return;\n        }\n\n        // 1. Training\n        if (/^(run training|train brain|train actleo|train ai)/i.test(low)) { runTraining(true); return; }\n\n        // 2. Teach inline (\"Train: X => Y\")\n        if (/^(train|teach)\\s*:/i.test(low) && text.includes('=>')) {\n          const [tr, ...rest] = text.replace(/^(train|teach)\\s*:/i, '').split('=>');\n          const trig = tr.trim(), ans = rest.join('=>').trim();\n          if (trig && ans) {\n            state.trained.unshift({ id: 'tp-' + Date.now(), trigger: trig, answer: ans });\n            persist(); renderBrain();\n            const r = `Learned! Whenever you ask about \"${trig}\", I'll use your trained response.`;\n            pushMsg('jarvis', r, { tag: 'Learned' }); speak(r); return;\n          }\n        }\n\n        // 3. Remember memory\n        if (/^(remember|memorize)\\s+/i.test(low)) {\n          const mem = text.replace(/^(remember that|remember|memorize)\\s+/i, '').trim();\n          state.memories.unshift({ id: 'm-' + Date.now(), text: mem });\n          persist(); renderBrain();\n          const r = `Saved to long-term memory: \"${mem}\".`;\n          pushMsg('jarvis', r, { tag: 'Memory' }); speak(r); return;\n        }\n\n        // 4. Add task\n        if (/^(add task|remind me|task:)/i.test(low)) {\n          const t = text.replace(/^(add task|remind me to|remind me|task:)\\s*/i, '').trim();\n          state.tasks.unshift({ id: 't-' + Date.now(), text: t, done: false });\n          persist(); renderTasksAndOrders();\n          const r = `Added to your task list: \"${t}\".`;\n          pushMsg('jarvis', r, { tag: 'Task Added' }); speak(r); return;\n        }\n\n        // 5. Time / Math\n        if (/\\b(what time|current time|today'?s date)\\b/i.test(low)) {\n          const r = `It's ${new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })} on ${new Date().toLocaleDateString([], { weekday: 'long', month: 'long', day: 'numeric' })}.`;\n          pushMsg('jarvis', r, { tag: 'Time' }); speak(r); return;\n        }\n        const mCand = low.replace(/^(calculate|solve|what is)\\s+/i, '').trim();\n        if (/^[\\d\\s()+\\-*/.^%]+$/.test(mCand) && /[+\\-*/^%]/.test(mCand)) {\n          try {\n            const v = Function('\"use strict\"; return (' + mCand.replace(/\\^/g, '**').replace(/(\\d+)%/g, '($1/100)') + ');')();\n            if (typeof v === 'number' && Number.isFinite(v)) {\n              const r = `${mCand} = ${Number.isInteger(v) ? v : Number(v.toFixed(4))}`;\n              pushMsg('jarvis', r, { tag: 'Math' }); speak(`The result is ${r}.`); return;\n            }\n          } catch (_) {}\n        }\n\n        // 6. User-taught custom Q&A (always respected)\n        const userHit = matchUserTaught(text);\n        if (userHit) {\n          pushMsg('jarvis', userHit, {});\n          speak(userHit);\n          return;\n        }\n\n        // 6.9 Automatic non-repeating continuation when user types \"continue\"\n        if (state.pendingContinuation && /^(continue|go on|finish|resume|complete it)$/i.test(low)) {\n          await continueGeminiLive(state.pendingContinuation.msgId);\n          return;\n        }\n\n        // 7. Always-Online Live Gemini Brain (speaks like a real friend \u2014 never silently drops to offline!)\n        if (state.gatewayHealth.reachable && !/^search\\s+/i.test(low)) {\n          setMode('processing');\n          const live = await askGeminiLive(text);\n          setMode('standby');\n          if (live) {\n            const rm = state.lastResponseMeta || { isComplete: true, completionStatus: 'complete', researchContext: null };\n            const msgMeta = {\n              tag: 'Gemini Live',\n              incomplete: !rm.isComplete,\n              completionStatus: rm.completionStatus,\n              researchContext: rm.researchContext\n            };\n            pushMsg('jarvis', live, msgMeta);\n            const lastMsg = state.feed[state.feed.length - 1];\n            state.pendingContinuation = (!rm.isComplete && lastMsg && rm.researchContext)\n              ? { msgId: lastMsg.id, researchContext: rm.researchContext }\n              : null;\n            speak(live);\n            return;\n          }\n          const cat = state.lastApiErrorCategory || '';\n          const offlineWarn = !navigator.onLine\n            ? (state.lang === 'tn' ? 'Hey macha, internet off-la irukku! Net on pannitu kelu, naan online-la pesuren.' : 'Hey, your internet looks offline right now. Turn on internet and ask me again \u2014 I stay online for you!')\n            : cat === 'high_demand_503'\n              ? `Gemini servers are temporarily busy with high demand (HTTP 503). Your API key is fine \u2014 wait a few seconds and try again. (${state.lastApiError})`\n              : cat === 'rate_limit_429'\n                ? `Gemini rate limit reached (HTTP 429). Wait a short moment and try again. (${state.lastApiError})`\n                : cat === 'timeout'\n                  ? `Request timed out waiting for literature/Gemini response. Please try again. (${state.lastApiError})`\n                  : (state.lang === 'tn'\n                      ? `Hey, Gemini connect aagala (${state.lastApiError || 'check API key'}). Brain tab-la Test button tap panni check pannu!`\n                      : `Hey, Gemini could not connect (${state.lastApiError || 'check API key'}). Open the Brain tab and tap Test to check your key.`);\n          pushMsg('jarvis', offlineWarn, {});\n          speak(offlineWarn);\n          return;\n        }\n\n        // 8. Offline-only fallbacks (only when no Gemini API key is connected yet)\n        if (/^(verify|fact check|is it true)/i.test(low)) {\n          const wrong = /\\b(100%|guaranteed|zero risk|always predicts)\\b/i.test(low);\n          const verdict = wrong ? 'WRONG' : 'UNCERTAIN';\n          const r = wrong\n            ? 'VERDICT: WRONG. No system can guarantee 100% accuracy or zero risk in complex real-world environments. Use evidence-based probability ranges instead.'\n            : 'VERDICT: UNCERTAIN. Connect your Gemini key in Brain for full live AI analysis, or check the Search tab.';\n          pushMsg('jarvis', r, { tag: `Truth: ${verdict}` }); speak(r);\n          scanWeb(text.replace(/^(verify|fact check|is it true)\\s*:?\\s*/i, ''));\n          return;\n        }\n\n        if (/^(solve|plan|roadmap)/i.test(low)) {\n          const topic = text.replace(/^(solve|plan|roadmap)\\s*:?\\s*/i, '').trim() || text;\n          const r = `Structured Plan for \"${topic}\":\\n1. Define exact success metric and constraints.\\n2. Challenge hidden cost or time assumptions.\\n3. Compare Lean MVP vs. Full Architecture.\\n4. Execute Phase 1 (7-day validation sprint), measure results, and iterate.`;\n          pushMsg('jarvis', r, { tag: '10-Step Solver' });\n          speak(`Structured plan ready for ${topic}. Start with a seven-day validation sprint to test your core assumption.`);\n          return;\n        }\n\n        if (state.lang === 'ta' && /^(hi|hello|vanakkam|\u0bb5\u0ba3\u0b95\u0bcd\u0b95\u0bae\u0bcd)/i.test(low)) {\n          const r = '\u0bb5\u0ba3\u0b95\u0bcd\u0b95\u0bae\u0bcd \u0ba8\u0ba3\u0bcd\u0baa\u0bbe! \u0ba8\u0bbe\u0ba9\u0bcd Actleo. \u0b8e\u0baa\u0bcd\u0baa\u0b9f\u0bbf \u0b87\u0bb0\u0bc1\u0b95\u0bcd\u0b95\u0bc0\u0b99\u0bcd\u0b95?';\n          pushMsg('jarvis', r, {}); speak(r); return;\n        }\n\n        if (/^(hi|hello|hey|how are you|good morning|good evening|good night)$/i.test(low)) {\n          const greets = {\n            friendly: \"Hey friend! I'm Actleo. Connect your Gemini key in Brain so we can chat live online anytime!\",\n            sharp: \"Actleo ready. What are we working on?\",\n            cute: \"Hi there! Actleo is here and happy to help! What's up?\",\n            direct: \"Actleo here. How can I help?\"\n          };\n          const r = greets[state.voiceScript] || greets.friendly;\n          pushMsg('jarvis', r, {}); speak(r); return;\n        }\n\n        // 11. Trained Domain Knowledge\n        if (!/^search\\s+/i.test(low)) {\n          const hit = matchTrained(text);\n          if (hit) {\n            pushMsg('jarvis', hit.text, { tag: hit.tag });\n            speak(hit.text);\n            return;\n          }\n        }\n\n        // 12. Default Instant Web Search & Possibilities\n        const q = text.replace(/^(search for|search|find|google)\\s+/i, '').trim() || text;\n        state.poss = computePossibilities(q, '');\n        renderSearch();\n        const r = `Scanning live web sources and ranked possibilities for \"${q}\". Tap Search below or open Google directly.`;\n        pushMsg('jarvis', r, { tag: 'Web Search', url: `https://www.google.com/search?q=${encodeURIComponent(q)}`, urlLabel: 'Open Google \u2197' });\n        speak(r);\n        scanWeb(q);\n      }\n\n      // ---------- RENDERERS ----------\n      function renderFeed() {\n        const el = document.getElementById('chatFeed');\n        el.innerHTML = '';\n        state.feed.forEach(m => {\n          const wrap = document.createElement('div');\n          if (m.role === 'user') {\n            wrap.className = 'flex justify-end';\n            wrap.innerHTML = `<div class=\"max-w-[85%] rounded-2xl rounded-br-sm bg-cyan-400 text-slate-950 px-3.5 py-2.5 text-sm font-medium shadow-md\">${esc(m.text)}</div>`;\n          } else {\n            wrap.className = 'flex justify-start';\n            wrap.innerHTML = `\n              <div class=\"max-w-[90%] rounded-2xl rounded-bl-sm glass px-3.5 py-2.5 space-y-1.5\">\n                <div class=\"flex items-center justify-between gap-3\">\n                  <span class=\"text-[10px] font-semibold tracking-wide ${m.meta.tag === 'Security Blocked' ? 'text-rose-300' : 'text-cyan-300'}\">${esc(m.meta.tag === 'Security Blocked' ? '\ud83d\udd12 Security Blocked' : 'Ace')}</span>\n                  <div class=\"flex items-center gap-2\">\n                    <button type=\"button\" data-copy-msg=\"${esc(m.id)}\" title=\"Copy\" class=\"cpy-btn text-[11px] text-slate-300 hover:text-cyan-300 cursor-pointer\">\ud83d\udccb</button>\n                    <button type=\"button\" data-dl-msg=\"${esc(m.id)}\" title=\"Download\" class=\"dl-btn text-[11px] text-slate-300 hover:text-emerald-300 cursor-pointer\">\u2b07</button>\n                    <button type=\"button\" data-speak=\"${esc(m.id)}\" title=\"Speak\" class=\"spk-btn text-[11px] text-cyan-300 hover:text-white cursor-pointer\">\ud83d\udd0a</button>\n                    <span class=\"text-[10px] text-slate-500\">${esc(m.time)}</span>\n                  </div>\n                </div>\n                <p class=\"text-sm text-slate-100 leading-relaxed whitespace-pre-wrap\">${esc(m.text)}</p>\n                ${m.meta.incomplete ? `<div class=\"pt-1 flex items-center justify-between gap-2 border-t border-amber-400/30\"><span class=\"text-[11px] text-amber-300 font-medium\">\u26a0 Incomplete (${esc(m.meta.completionStatus || 'truncated')})</span><button type=\"button\" data-continue-msg=\"${esc(m.id)}\" class=\"cont-btn px-2.5 py-1 rounded-lg bg-amber-400/20 border border-amber-300/40 text-amber-200 text-[11px] font-semibold hover:bg-amber-400/30 cursor-pointer\">Continue \u25b8</button></div>` : ''}\n                ${m.meta.url ? `<a href=\"${esc(m.meta.url)}\" target=\"_blank\" rel=\"noopener noreferrer\" class=\"inline-block text-xs text-cyan-300 underline pt-0.5\">${esc(m.meta.urlLabel || 'Open \u2197')}</a>` : ''}\n              </div>`;\n          }\n          el.appendChild(wrap);\n        });\n        el.scrollTop = el.scrollHeight;\n      }\n\n      function renderBrain() {\n        const gh = state.gatewayHealth || {};\n        const anyConfigured = Boolean(gh.reachable && gh.geminiConfigured);\n        const dot = document.getElementById('headerDot');\n        if (dot) dot.className = anyConfigured\n          ? 'w-3 h-3 rounded-full bg-emerald-400 shadow-[0_0_12px_#34d399]'\n          : 'w-3 h-3 rounded-full bg-cyan-400 shadow-[0_0_12px_#22d3ee]';\n        const sub = document.getElementById('headerSubtitle');\n        if (sub) sub.textContent = anyConfigured ? 'Secure Gateway' : 'Local Mode';\n        const mb = document.getElementById('masterBadge');\n        const mBtn = document.getElementById('masterUnlockBtn');\n        if (mb) mb.classList.toggle('hidden', !state.masterUnlocked);\n        if (mBtn) {\n          mBtn.textContent = state.masterUnlocked ? 'Deep Mode: ON' : 'Deep Mode: OFF';\n          mBtn.className = state.masterUnlocked\n            ? 'px-3 py-1.5 rounded-xl bg-cyan-400/20 border border-cyan-300/40 text-cyan-200 font-semibold text-xs hover:bg-cyan-400/30 cursor-pointer'\n            : 'px-3 py-1.5 rounded-xl bg-slate-800 border border-slate-700 text-slate-300 font-semibold text-xs hover:border-cyan-300 cursor-pointer';\n        }\n        const pill = document.getElementById('llmStatusPill');\n        if (pill) {\n          pill.textContent = !gh.checked ? 'Checking...' : (anyConfigured ? 'Gateway Ready' : (gh.reachable ? 'Secrets Missing' : 'Offline / Static'));\n          pill.className = anyConfigured ? 'text-[11px] px-2.5 py-0.5 rounded-full bg-emerald-500/20 text-emerald-300' : 'text-[11px] px-2.5 py-0.5 rounded-full bg-slate-800 text-slate-300';\n        }\n        const gPill = document.getElementById('geminiHealthPill');\n        if (gPill) {\n          gPill.textContent = !gh.checked ? 'Checking' : (gh.geminiConfigured ? 'Configured' : 'Not Set');\n          gPill.className = gh.geminiConfigured ? 'text-[11px] font-semibold text-emerald-300' : 'text-[11px] font-semibold text-slate-400';\n        }\n        const oPill = document.getElementById('brainTierPill');\n        if (oPill) {\n          oPill.textContent = state.masterUnlocked ? 'Deep Tier' : 'Fast Tier';\n          oPill.className = state.masterUnlocked ? 'text-[11px] font-semibold text-cyan-300' : 'text-[11px] font-semibold text-emerald-300';\n        }\n        const tInp = document.getElementById('gatewayTokenInput');\n        if (tInp && state.gatewayToken && document.activeElement !== tInp) tInp.value = state.gatewayToken;\n        const bBtn = document.getElementById('biotechModeBtn');\n        if (bBtn) {\n          bBtn.textContent = state.biotechMode ? 'ON' : 'OFF';\n          bBtn.className = state.biotechMode\n            ? 'px-3 py-1.5 rounded-full bg-emerald-500/20 border border-emerald-400/40 text-emerald-200 text-xs font-semibold cursor-pointer'\n            : 'px-3 py-1.5 rounded-full bg-slate-800 border border-slate-700 text-slate-400 text-xs font-semibold cursor-pointer';\n        }\n        document.getElementById('trainMetaText').textContent = `${state.trained.length} custom rules \u2022 ${state.references.length} saved papers (retrieved by relevance; weights unchanged)`;\n        document.getElementById('trainPctText').textContent = state.masterUnlocked ? 'Deep Tier' : 'Fast Tier';\n        document.getElementById('memCountText').textContent = `${state.memories.length} stored`;\n\n        const tl = document.getElementById('trainedList');\n        tl.innerHTML = '';\n        state.trained.forEach(p => {\n          const d = document.createElement('div');\n          d.className = 'rounded-xl bg-slate-950/75 border border-sky-400/15 px-3 py-2 flex items-center justify-between gap-2 text-xs';\n          d.innerHTML = `<div><span class=\"text-cyan-300 font-medium\">${esc(p.trigger)}:</span> <span class=\"text-slate-200\">${esc(p.answer)}</span></div><button type=\"button\" data-del-tr=\"${esc(p.id)}\" class=\"del-tr text-rose-400 text-[11px] cursor-pointer\">Delete</button>`;\n          tl.appendChild(d);\n        });\n\n        const pBtn = document.getElementById('predictModeBtn');\n        if (pBtn) {\n          pBtn.textContent = state.predictMode ? 'ON' : 'OFF';\n          pBtn.className = state.predictMode\n            ? 'px-3 py-1 rounded-full bg-violet-500/20 border border-violet-400/40 text-violet-200 text-xs font-semibold cursor-pointer'\n            : 'px-3 py-1 rounded-full bg-slate-800 border border-slate-700 text-slate-400 text-xs font-semibold cursor-pointer';\n        }\n        const pl = document.getElementById('prefList');\n        if (pl) {\n          pl.innerHTML = '';\n          if (!state.preferences.length) {\n            pl.innerHTML = '<span class=\"text-[11px] text-slate-500\">No preferences saved yet \u2014 add your study, budget, or research preferences above.</span>';\n          } else {\n            state.preferences.forEach(pr => {\n              const chip = document.createElement('span');\n              chip.className = 'inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-violet-500/15 border border-violet-400/30 text-[11px] text-violet-200';\n              chip.innerHTML = `<span>${esc(pr.text)}</span><button type=\"button\" data-del-pref=\"${esc(pr.id)}\" class=\"del-pref text-rose-300 hover:text-rose-200 cursor-pointer\">\u00d7</button>`;\n              pl.appendChild(chip);\n            });\n          }\n        }\n\n        const ml = document.getElementById('memoryList');\n        ml.innerHTML = '';\n        state.memories.forEach(m => {\n          const d = document.createElement('div');\n          d.className = 'rounded-xl bg-slate-950/75 border border-sky-400/15 px-3 py-2 flex items-center justify-between gap-2 text-xs';\n          d.innerHTML = `<span class=\"text-slate-200\">${esc(m.text)}</span><button type=\"button\" data-del-mem=\"${esc(m.id)}\" class=\"del-mem text-rose-400 text-[11px] cursor-pointer\">Delete</button>`;\n          ml.appendChild(d);\n        });\n      }\n\n      function renderSearch() {\n        const pl = document.getElementById('possList');\n        pl.innerHTML = '';\n        state.poss.forEach((p, i) => {\n          const c = document.createElement('div');\n          c.className = 'glass rounded-2xl p-3.5 space-y-2';\n          c.innerHTML = `\n            <div class=\"flex items-center justify-between gap-2\">\n              <span class=\"text-sm font-semibold text-white\">${i + 1}. ${esc(p.title)}</span>\n              <span class=\"text-[11px] px-2 py-0.5 rounded-full bg-cyan-500/15 border border-cyan-400/30 text-cyan-200\">${esc(p.badge || 'Check')}</span>\n            </div>\n            <p class=\"text-xs text-slate-300 leading-relaxed\">${esc(p.desc)}</p>\n            <a href=\"${esc(p.url)}\" target=\"_blank\" rel=\"noopener noreferrer\" class=\"inline-block text-xs text-cyan-300 font-medium hover:underline\">${esc(p.cta)} \u2197</a>`;\n          pl.appendChild(c);\n        });\n\n        const il = document.getElementById('webIntelList');\n        il.innerHTML = '';\n        state.intel.forEach(item => {\n          const c = document.createElement('div');\n          c.className = 'glass rounded-2xl p-3.5 space-y-1';\n          c.innerHTML = `\n            <div class=\"flex items-center justify-between text-[11px]\"><span class=\"text-cyan-300 font-medium\">${esc(item.src)}</span><a href=\"${esc(item.url)}\" target=\"_blank\" rel=\"noopener noreferrer\" class=\"text-slate-300 hover:text-cyan-300\">Open \u2197</a></div>\n            <div class=\"text-sm font-medium text-white\">${esc(item.title)}</div>\n            <p class=\"text-xs text-slate-300 leading-relaxed\">${esc(item.text)}</p>`;\n          il.appendChild(c);\n        });\n      }\n\n      function renderPlatforms() {\n        const g = document.getElementById('platformsGrid');\n        g.innerHTML = '';\n        state.platforms.forEach(p => {\n          const c = document.createElement('div');\n          c.className = 'glass rounded-2xl p-4 flex flex-col justify-between gap-3';\n          c.innerHTML = `\n            <div>\n              <div class=\"flex items-center justify-between\">\n                <span class=\"text-sm font-semibold text-white\">${esc(p.name)}</span>\n                <span class=\"w-2 h-2 rounded-full ${p.on ? 'bg-emerald-400' : 'bg-slate-600'}\"></span>\n              </div>\n              <p class=\"text-xs text-slate-400 mt-1\">${esc(p.desc)}</p>\n            </div>\n            <button type=\"button\" data-open-p=\"${esc(p.id)}\" class=\"open-p w-full py-2 rounded-xl bg-cyan-500/15 border border-cyan-400/35 text-cyan-200 text-xs font-medium hover:bg-cyan-500/25 cursor-pointer\">Launch \u2197</button>`;\n          g.appendChild(c);\n        });\n      }\n\n      function renderTasksAndOrders() {\n        const bp = state.biotechProject || { title: '', hypothesis: '', step: 1 };\n        const bt = document.getElementById('biotechTitleInput');\n        const bh = document.getElementById('biotechHypInput');\n        const bs = document.getElementById('biotechStepSelect');\n        const bb = document.getElementById('biotechStepBadge');\n        if (bt && document.activeElement !== bt) bt.value = bp.title || '';\n        if (bh && document.activeElement !== bh) bh.value = bp.hypothesis || '';\n        if (bs) bs.value = String(bp.step || 1);\n        if (bb) bb.textContent = `Step ${bp.step || 1}/15`;\n\n        const tl = document.getElementById('tasksList');\n        tl.innerHTML = '';\n        state.tasks.forEach(t => {\n          const r = document.createElement('div');\n          r.className = 'rounded-xl bg-slate-950/75 border border-sky-400/15 px-3 py-2 flex items-center justify-between gap-2';\n          r.innerHTML = `<label class=\"flex items-center gap-2.5 flex-1 cursor-pointer\"><input type=\"checkbox\" data-chk-t=\"${esc(t.id)}\" class=\"chk-t accent-emerald-400 w-4 h-4\" ${t.done ? 'checked' : ''} /><span class=\"text-xs ${t.done ? 'line-through text-slate-500' : 'text-slate-100'}\">${esc(t.text)}</span></label><button type=\"button\" data-del-t=\"${esc(t.id)}\" class=\"del-t text-[11px] text-rose-400 cursor-pointer\">Del</button>`;\n          tl.appendChild(r);\n        });\n\n        document.getElementById('orderCountPill').textContent = `${state.orders.length} orders`;\n        const ol = document.getElementById('ordersList');\n        ol.innerHTML = '';\n        if (!state.orders.length) {\n          ol.innerHTML = '<p class=\"text-xs text-slate-500 text-center py-3\">No orders logged yet.</p>';\n        } else {\n          state.orders.slice(0, 20).forEach(o => {\n            const r = document.createElement('div');\n            r.className = 'rounded-xl bg-slate-950/75 border border-amber-400/20 px-3 py-2 text-xs space-y-0.5';\n            r.innerHTML = `<div class=\"flex justify-between text-[10px] text-amber-300\"><span>${esc(o.id)} \u2022 ${esc(o.src)}</span><span class=\"text-slate-500\">${esc(o.time)}</span></div><div class=\"text-slate-100\">\"${esc(o.text)}\"</div>`;\n            ol.appendChild(r);\n          });\n        }\n      }\n\n      function toggleSmartAdvance(forceState) {\n        const nav = document.getElementById('bottomNavBar');\n        const btn = document.getElementById('smartAdvanceBtn');\n        if (!nav) return false;\n        const shouldOpen = typeof forceState === 'boolean' ? forceState : nav.classList.contains('hidden');\n        nav.classList.toggle('hidden', !shouldOpen);\n        nav.classList.toggle('grid', shouldOpen);\n        if (btn) {\n          btn.className = shouldOpen\n            ? 'px-2.5 py-1.5 rounded-full bg-cyan-400 text-slate-950 text-xs font-semibold transition cursor-pointer'\n            : 'px-2.5 py-1.5 rounded-full glass text-xs font-semibold text-cyan-200 hover:border-cyan-400/50 transition cursor-pointer';\n        }\n        return shouldOpen;\n      }\n\n      function switchView(v) {\n        const backBtn = document.getElementById('backToAceBtn');\n        if (backBtn) {\n          backBtn.classList.toggle('hidden', v === 'home');\n          backBtn.classList.toggle('inline-flex', v !== 'home');\n        }\n        if (v === 'home') toggleSmartAdvance(false);\n        state.view = v;\n        document.querySelectorAll('.app-view').forEach(el => {\n          const active = el.id === `view-${v}`;\n          el.classList.toggle('hidden', !active);\n          if (v === 'home') el.classList.toggle('flex', active);\n        });\n        document.querySelectorAll('.nav-item').forEach(btn => btn.classList.toggle('active', btn.dataset.view === v));\n      }\n\n      function syncControls() {\n        document.getElementById('langToggleLabel').textContent = state.lang === 'ta' ? '\u0ba4\u0bae\u0bbf\u0bb4\u0bcd' : state.lang === 'tn' ? 'TN' : 'EN';\n        document.getElementById('voiceToggleBtn').style.opacity = state.voiceOn ? '1' : '0.45';\n        document.getElementById('lockSwitchBtn').textContent = state.lock ? 'LOCKED' : 'UNLOCKED';\n        document.getElementById('headerSubtitle').textContent = state.lock ? 'Ready \u2022 No-Overwrite Locked' : 'Ready \u2022 Lock Off';\n        document.getElementById('rateRange').value = state.rate;\n        document.getElementById('rateVal').textContent = `${state.rate}x`;\n        document.getElementById('pitchRange').value = state.pitch;\n        document.getElementById('pitchVal').textContent = `${state.pitch}`;\n      }\n\n      function bind() {\n        document.querySelectorAll('.nav-item').forEach(b => b.addEventListener('click', () => switchView(b.dataset.view)));\n        const petStage = document.getElementById('arcOrbBtn');\n        const petReact = () => {\n          state.petHappyUntil = Date.now() + 2400;\n          playPetChirp('dog');\n          const sub = document.getElementById('orbStatusSub');\n          if (sub) sub.textContent = 'Actleo is waving & ready for your order!';\n        };\n        petStage.addEventListener('click', petReact);\n        petStage.addEventListener('pointermove', (e) => {\n          const r = petStage.getBoundingClientRect();\n          state.petPointer = { x: ((e.clientX - r.left) / r.width - 0.5) * 2, y: ((e.clientY - r.top) / r.height - 0.5) * 2, active: true };\n          if (e.buttons === 1) state.petHappyUntil = Date.now() + 1200;\n        });\n        petStage.addEventListener('pointerleave', () => { state.petPointer.active = false; });\n        document.getElementById('petTalkBtn').addEventListener('click', toggleMic);\n        document.getElementById('micInputBtn').addEventListener('click', toggleMic);\n        document.getElementById('stopSpeechBtn').addEventListener('click', stopSpeak);\n\n        document.getElementById('chatForm').addEventListener('submit', (e) => {\n          e.preventDefault();\n          const inp = document.getElementById('chatInput');\n          const val = inp.value.trim();\n          if (!val && !state.pendingImage) return;\n          inp.value = '';\n          handleOrder(val || 'Explain what is in this photo in simple words', state.pendingImage ? 'VISION' : 'TEXT');\n        });\n\n        document.getElementById('toggleChatBtn').addEventListener('click', () => {\n          setChatVisible(!state.chatVisible);\n        });\n\n        document.getElementById('chatFeed').addEventListener('click', (e) => {\n          const cpy = e.target.closest('.cpy-btn');\n          if (cpy) {\n            const m = state.feed.find(x => x.id === cpy.dataset.copyMsg);\n            if (m) copyStr(m.text);\n            return;\n          }\n          const dl = e.target.closest('.dl-btn');\n          if (dl) {\n            const m = state.feed.find(x => x.id === dl.dataset.dlMsg);\n            if (m) {\n              const blob = new Blob([m.text], { type: 'text/plain;charset=utf-8' });\n              const u = URL.createObjectURL(blob);\n              const a = document.createElement('a');\n              a.href = u;\n              a.download = `actleo_output_${Date.now()}.txt`;\n              a.click();\n              URL.revokeObjectURL(u);\n              toast('Downloaded file');\n            }\n            return;\n          }\n          const cont = e.target.closest('.cont-btn');\n          if (cont) {\n            const cid = cont.getAttribute('data-continue-msg');\n            if (cid) continueGeminiLive(cid);\n            return;\n          }\n          const b = e.target.closest('.spk-btn');\n          if (!b) return;\n          const m = state.feed.find(x => x.id === b.dataset.speak);\n          if (m) { const prev = state.voiceOn; state.voiceOn = true; speak(m.text); state.voiceOn = prev; }\n        });\n\n        const saBtn = document.getElementById('smartAdvanceBtn');\n        if (saBtn) saBtn.addEventListener('click', () => toggleSmartAdvance());\n        const btaBtn = document.getElementById('backToAceBtn');\n        if (btaBtn) btaBtn.addEventListener('click', () => switchView('home'));\n        document.getElementById('langToggleBtn').addEventListener('click', () => {\n          const order = ['en', 'tn', 'ta'];\n          state.lang = order[(order.indexOf(state.lang) + 1) % order.length];\n          persist(); syncControls();\n          const names = { en: 'Simple English', tn: 'Tanglish (TN)', ta: 'Tamil (\u0ba4\u0bae\u0bbf\u0bb4\u0bcd)' };\n          toast(`Language: ${names[state.lang]}`);\n        });\n\n        document.getElementById('voiceToggleBtn').addEventListener('click', () => {\n          state.voiceOn = !state.voiceOn;\n          if (!state.voiceOn) stopSpeak();\n          persist(); syncControls();\n          toast(state.voiceOn ? 'Voice output ON' : 'Voice output muted');\n        });\n\n        document.getElementById('installAppBtn').addEventListener('click', async () => {\n          if (!deferredInstallPrompt) return;\n          deferredInstallPrompt.prompt();\n          await deferredInstallPrompt.userChoice;\n          deferredInstallPrompt = null;\n          document.getElementById('installAppBtn').classList.add('hidden');\n        });\n\n        // Settings modal\n        const sm = document.getElementById('settingsModal');\n        const closeSm = () => { sm.classList.add('hidden'); sm.classList.remove('flex'); };\n        document.getElementById('openSettingsBtn').addEventListener('click', () => { loadVoices(); syncControls(); renderVoiceStyleUI(); renderGlowUI(); renderSecuritySettings(); sm.classList.remove('hidden'); sm.classList.add('flex'); });\n        document.querySelectorAll('.vstyle-btn').forEach(btn => {\n          btn.addEventListener('click', () => applyVoicePreset(btn.getAttribute('data-vstyle'), true));\n        });\n        document.querySelectorAll('.glow-btn').forEach(btn => {\n          btn.addEventListener('click', () => {\n            state.glowTheme = btn.getAttribute('data-glow');\n            persist(); renderGlowUI(); setMood('wink', 2500); toast(`Glow: ${state.glowTheme}`);\n          });\n        });\n\n        // Hands-Free continuous conversation toggle\n        const hfBtn = document.getElementById('handsFreeBtn');\n        hfBtn.addEventListener('click', () => {\n          state.handsFree = !state.handsFree;\n          hfBtn.textContent = state.handsFree ? 'Hands-Free: On' : 'Hands-Free: Off';\n          hfBtn.className = state.handsFree\n            ? 'px-3.5 py-2.5 rounded-full bg-emerald-500/20 border border-emerald-400/50 text-emerald-200 text-xs font-semibold transition cursor-pointer'\n            : 'px-3.5 py-2.5 rounded-full glass text-xs font-medium text-sky-200 hover:border-cyan-400/50 transition cursor-pointer';\n          if (state.handsFree) { toast('Hands-Free voice chat ON'); if (!listening) toggleMic(); }\n          else { toast('Hands-Free OFF'); }\n        });\n\n        // Camera / Photo Vision\n        const camInput = document.getElementById('cameraInput');\n        document.getElementById('cameraBtn').addEventListener('click', () => camInput.click());\n        document.getElementById('clearImgBtn').addEventListener('click', () => {\n          state.pendingImage = null;\n          const bar = document.getElementById('imgPreviewBar');\n          if (bar) { bar.classList.add('hidden'); bar.classList.remove('flex'); }\n        });\n        camInput.addEventListener('change', (e) => {\n          const file = e.target.files && e.target.files[0];\n          if (!file) return;\n          const reader = new FileReader();\n          reader.onload = () => {\n            const img = new Image();\n            img.onload = () => {\n              const maxD = 1024;\n              const scale = Math.min(1, maxD / Math.max(img.width, img.height));\n              const c = document.createElement('canvas');\n              c.width = Math.round(img.width * scale);\n              c.height = Math.round(img.height * scale);\n              c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);\n              const dataUrl = c.toDataURL('image/jpeg', 0.82);\n              state.pendingImage = { mime: 'image/jpeg', base64: dataUrl.split(',')[1], dataUrl };\n              const thumb = document.getElementById('imgPreviewThumb');\n              const bar = document.getElementById('imgPreviewBar');\n              if (thumb) thumb.src = dataUrl;\n              if (bar) { bar.classList.remove('hidden'); bar.classList.add('flex'); }\n              document.getElementById('chatInput').focus();\n            };\n            img.src = reader.result;\n          };\n          reader.readAsDataURL(file);\n          camInput.value = '';\n        });\n\n        // Timer banner & quick buttons\n        document.getElementById('timerPauseBtn').addEventListener('click', () => {\n          timerPaused = !timerPaused;\n          document.getElementById('timerPauseBtn').textContent = timerPaused ? 'Resume' : 'Pause';\n        });\n        document.getElementById('timerStopBtn').addEventListener('click', () => { stopTimer(); toast('Timer stopped'); });\n        document.querySelectorAll('.quick-timer-btn').forEach(btn => {\n          btn.addEventListener('click', () => {\n            const m = parseInt(btn.getAttribute('data-timer-min'), 10);\n            startFocusTimer(m * 60, `${m}m Focus`);\n            toast(`Started ${m}-minute timer`);\n          });\n        });\n        document.getElementById('runBriefingBtn').addEventListener('click', () => { switchView('home'); runDailyBriefing(); });\n\n        // Smart Voice Notes\n        document.getElementById('noteForm').addEventListener('submit', (e) => {\n          e.preventDefault();\n          const inp = document.getElementById('noteInput');\n          const v = inp.value.trim(); if (!v) return;\n          state.notes.unshift({ id: 'n-' + Date.now(), text: v, time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) });\n          inp.value = ''; persist(); renderNotes(); toast('Note saved');\n        });\n        document.getElementById('notesList').addEventListener('click', (e) => {\n          const b = e.target.closest('[data-del-note]'); if (!b) return;\n          state.notes = state.notes.filter(x => x.id !== b.getAttribute('data-del-note'));\n          persist(); renderNotes();\n        });\n        document.getElementById('summarizeNotesBtn').addEventListener('click', summarizeAllNotes);\n        document.getElementById('voiceScriptSelect').addEventListener('change', (e) => {\n          state.voiceScript = e.target.value; persist(); toast('Voice script updated');\n        });\n        document.getElementById('customScriptInput').addEventListener('input', (e) => {\n          state.customScript = e.target.value; persist();\n        });\n\n        // Banking & Custom Restricted Apps Guard\n        document.getElementById('blockAppForm').addEventListener('submit', (e) => {\n          e.preventDefault();\n          const inp = document.getElementById('blockAppInput');\n          const val = inp.value.trim();\n          if (!val) return;\n          if (!state.blockedApps.some(x => x.toLowerCase() === val.toLowerCase())) {\n            state.blockedApps.push(val);\n            persist(); renderSecuritySettings(); toast(`Blocked \"${val}\"`);\n          }\n          inp.value = '';\n        });\n        document.getElementById('blockedAppsList').addEventListener('click', (e) => {\n          const btn = e.target.closest('[data-unblock]');\n          if (!btn) return;\n          const target = btn.getAttribute('data-unblock');\n          state.blockedApps = state.blockedApps.filter(x => x !== target);\n          persist(); renderSecuritySettings(); toast(`Removed \"${target}\"`);\n        });\n\n        // Owner PIN Lock\n        document.getElementById('ownerPinForm').addEventListener('submit', (e) => {\n          e.preventDefault();\n          const inp = document.getElementById('ownerPinInput');\n          const val = inp.value.trim();\n          if (!val) return;\n          state.ownerPin = val;\n          inp.value = '';\n          persist(); renderSecuritySettings(); toast('Owner PIN Lock enabled');\n        });\n        document.getElementById('clearPinBtn').addEventListener('click', () => {\n          state.ownerPin = '';\n          persist(); renderSecuritySettings(); toast('Owner PIN Lock turned off');\n        });\n\n        // Owner PIN Verification Modal\n        const pm = document.getElementById('pinModal');\n        const closePm = () => { pm.classList.add('hidden'); pm.classList.remove('flex'); state.pendingAction = null; };\n        document.getElementById('closePinModalBtn').addEventListener('click', closePm);\n        document.getElementById('cancelPinModalBtn').addEventListener('click', closePm);\n        document.getElementById('pinVerifyForm').addEventListener('submit', (e) => {\n          e.preventDefault();\n          const entered = document.getElementById('pinVerifyInput').value.trim();\n          if (entered.toLowerCase() === state.ownerPin.toLowerCase()) {\n            const act = state.pendingAction;\n            closePm();\n            if (act) executePhoneAction(act);\n          } else {\n            toast('Incorrect Owner PIN');\n            speak('Incorrect owner PIN. Action cancelled.');\n          }\n        });\n        document.getElementById('closeSettingsBtn').addEventListener('click', closeSm);\n        document.getElementById('lockSwitchBtn').addEventListener('click', () => { state.lock = !state.lock; persist(); syncControls(); });\n        document.getElementById('voiceSelect').addEventListener('change', (e) => { state.voiceURI = e.target.value; persist(); });\n        document.getElementById('rateRange').addEventListener('input', (e) => { state.rate = parseFloat(e.target.value); syncControls(); persist(); });\n        document.getElementById('pitchRange').addEventListener('input', (e) => { state.pitch = parseFloat(e.target.value); syncControls(); persist(); });\n        document.getElementById('testVoiceBtn').addEventListener('click', () => { const p = state.voiceOn; state.voiceOn = true; speak('Actleo voice system is online and ready.'); state.voiceOn = p; });\n        document.getElementById('saveHtmlBtn').addEventListener('click', () => {\n          const blob = new Blob(['<!DOCTYPE html>\\n' + document.documentElement.outerHTML], { type: 'text/html' });\n          const u = URL.createObjectURL(blob);\n          const a = document.createElement('a'); a.href = u; a.download = 'index.html'; a.click(); URL.revokeObjectURL(u);\n          toast('Saved index.html');\n        });\n\n        // Brain tab \u2014 Secure Backend Gateway controls\n        document.getElementById('gatewayTokenForm').addEventListener('submit', (e) => {\n          e.preventDefault();\n          const tok = document.getElementById('gatewayTokenInput').value.trim();\n          state.gatewayToken = tok;\n          try { if (tok) localStorage.setItem('actleo_gw_token', tok); else localStorage.removeItem('actleo_gw_token'); } catch (_) {}\n          toast(tok ? 'Access token saved permanently on this device' : 'Saved token cleared');\n        });\n        const pmSel = document.getElementById('providerModeSelect');\n        state.providerMode = localStorage.getItem('ace_provider_mode') || 'auto';\n        if (pmSel) {\n          pmSel.value = state.providerMode;\n          pmSel.addEventListener('change', () => {\n            state.providerMode = pmSel.value || 'auto';\n            try { localStorage.setItem('ace_provider_mode', state.providerMode); } catch (_) {}\n            toast(`AI Engine: ${state.providerMode.toUpperCase()}`);\n          });\n        }\n        document.getElementById('checkHealthBtn').addEventListener('click', async () => {\n          const diag = document.getElementById('apiDiagText');\n          if (diag) { diag.classList.remove('hidden'); diag.className = 'text-[11px] text-cyan-300'; diag.textContent = 'Checking /api/health...'; }\n          const gh = await checkGatewayHealth(true);\n          if (diag) {\n            diag.className = gh.reachable ? 'text-[11px] text-emerald-300' : 'text-[11px] text-rose-300';\n            diag.textContent = gh.reachable\n              ? `Gateway reachable (Gemini + NVIDIA). Gemini: ${gh.geminiConfigured ? 'yes' : 'no'} | NVIDIA: ${gh.nvidiaConfigured ? 'yes' : 'no'} | Engine: ${state.providerMode || 'auto'} | Usage: ${gh.dailyUsed}/${gh.dailyCap}.`\n              : 'Gateway /api/health not reachable. Deploy with Cloudflare Worker (wrangler deploy).';\n          }\n        });\n        document.getElementById('testKeyBtn').addEventListener('click', async () => {\n          const diag = document.getElementById('apiDiagText');\n          if (diag) { diag.classList.remove('hidden'); diag.className = 'text-[11px] text-cyan-300'; diag.textContent = 'Testing /api/ai live call...'; }\n          const reply = await askGeminiLive('Reply in 5 words: Gateway test OK.');\n          if (reply) {\n            if (diag) { diag.className = 'text-[11px] text-emerald-300'; diag.textContent = `\u2713 Live Gateway OK: \"${reply.slice(0, 90)}\"`; }\n            toast('Live AI gateway working');\n          } else {\n            if (diag) { diag.className = 'text-[11px] text-rose-300'; diag.textContent = `\u2715 Failed: ${state.lastApiError || 'Backend gateway or provider failed'}`; }\n            toast('Gateway test failed \u2014 see details');\n          }\n        });\n        document.getElementById('biotechModeBtn').addEventListener('click', () => {\n          state.biotechMode = !state.biotechMode; persist(); renderBrain();\n          toast(state.biotechMode ? 'Biotech Research & Coding Pro ON' : 'Biotech Research Mode OFF');\n        });\n        document.getElementById('runTrainBtn').addEventListener('click', () => runTraining(false));\n        document.getElementById('masterUnlockBtn').addEventListener('click', () => {\n          state.masterUnlocked = !state.masterUnlocked;\n          if (state.masterUnlocked) state.mastery = 100.0;\n          persist(); renderBrain();\n          logExecution('Toggle Gemini Brain Tier', 'approved', state.masterUnlocked ? 'deep' : 'fast'); toast(state.masterUnlocked ? 'Gemini Deep Mode ON' : 'Gemini Fast Mode ON');\n        });\n        document.getElementById('teachForm').addEventListener('submit', (e) => {\n          e.preventDefault();\n          const t = document.getElementById('teachTrigger').value.trim();\n          const a = document.getElementById('teachAnswer').value.trim();\n          if (!t || !a) return;\n          state.trained.unshift({ id: 'tp-' + Date.now(), trigger: t, answer: a });\n          document.getElementById('teachTrigger').value = '';\n          document.getElementById('teachAnswer').value = '';\n          persist(); renderBrain(); toast(`Trained \"${t}\"`);\n        });\n        document.getElementById('trainedList').addEventListener('click', (e) => {\n          const b = e.target.closest('.del-tr'); if (!b) return;\n          state.trained = state.trained.filter(x => x.id !== b.dataset.delTr); persist(); renderBrain();\n        });\n        document.getElementById('memoryForm').addEventListener('submit', (e) => {\n          e.preventDefault();\n          const inp = document.getElementById('memoryInput');\n          if (!inp.value.trim()) return;\n          state.memories.unshift({ id: 'm-' + Date.now(), text: inp.value.trim() });\n          inp.value = ''; persist(); renderBrain(); toast('Saved to memory');\n        });\n        document.getElementById('approvalConfirmBtn').addEventListener('click', () => {\n          const m = document.getElementById('approvalModal');\n          if (m) { m.classList.add('hidden'); m.classList.remove('flex'); }\n          if (pendingApprovalResolve) { const r = pendingApprovalResolve; pendingApprovalResolve = null; r(true); }\n        });\n        document.getElementById('approvalDenyBtn').addEventListener('click', () => {\n          const m = document.getElementById('approvalModal');\n          if (m) { m.classList.add('hidden'); m.classList.remove('flex'); }\n          if (pendingApprovalResolve) { const r = pendingApprovalResolve; pendingApprovalResolve = null; r(false); }\n        });\n        document.getElementById('memoryList').addEventListener('click', async (e) => {\n          const b = e.target.closest('.del-mem'); if (!b) return;\n          const ok = await requestApproval('Delete this saved memory item permanently?');\n          logExecution('Delete Memory', ok ? 'approved' : 'cancelled', b.dataset.delMem);\n          if (!ok) return;\n          state.memories = state.memories.filter(x => x.id !== b.dataset.delMem); persist(); renderBrain();\n        });\n        document.getElementById('predictModeBtn').addEventListener('click', () => {\n          state.predictMode = !state.predictMode; persist(); renderBrain();\n          toast(state.predictMode ? 'Deep Research & Probability Predictor ON' : 'Outcome Predictor OFF');\n        });\n        document.getElementById('prefForm').addEventListener('submit', (e) => {\n          e.preventDefault();\n          const inp = document.getElementById('prefInput');\n          const v = inp.value.trim();\n          if (!v) return;\n          state.preferences.unshift({ id: 'pf-' + Date.now(), text: v });\n          inp.value = ''; persist(); renderBrain(); toast('Preference saved to AI Brain');\n        });\n        document.getElementById('prefList').addEventListener('click', (e) => {\n          const b = e.target.closest('.del-pref'); if (!b) return;\n          state.preferences = state.preferences.filter(x => x.id !== b.dataset.delPref); persist(); renderBrain();\n        });\n        document.getElementById('predictForm').addEventListener('submit', (e) => {\n          e.preventDefault();\n          const inp = document.getElementById('predictTopicInput');\n          const topic = inp.value.trim();\n          if (!topic) { toast('Enter a topic or experiment to predict'); return; }\n          inp.value = '';\n          scanWeb(topic);\n          switchView('home');\n          const prompt = `Deep Research & Statistical Prediction for: \"${topic}\". Use peer-reviewed base rates, statistics & probability (Bayesian likelihood, confidence range, Best/Expected/Worst scenarios, key variables), tailor your suggestion to my saved preferences, and tell me the next action.`;\n          handleOrder(prompt, 'Deep Predictor');\n        });\n\n        // Search tab\n        document.getElementById('searchForm').addEventListener('submit', (e) => {\n          e.preventDefault();\n          const q = document.getElementById('searchInput').value.trim();\n          if (q) scanWeb(q);\n        });\n        document.querySelectorAll('.eng-btn').forEach(b => b.addEventListener('click', () => {\n          const q = document.getElementById('searchInput').value.trim() || state.lastQuery;\n          const map = {\n            pubmed: `https://pubmed.ncbi.nlm.nih.gov/?term=${encodeURIComponent(q)}`,\n            epmc: `https://europepmc.org/search?query=${encodeURIComponent(q)}`,\n            scholar: `https://scholar.google.com/scholar?q=${encodeURIComponent(q)}`,\n            ncbi: `https://www.ncbi.nlm.nih.gov/search/all/?term=${encodeURIComponent(q)}`,\n            cochrane: `https://www.cochranelibrary.com/search?searchBy=6&searchText=${encodeURIComponent(q)}`,\n            sciencedirect: `https://www.sciencedirect.com/search?qs=${encodeURIComponent(q)}`\n          };\n          window.open(map[b.dataset.eng], '_blank', 'noopener,noreferrer');\n        }));\n        document.getElementById('speakPossBtn').addEventListener('click', () => {\n          if (state.poss.length) speak(state.poss.map((p, i) => `Option ${i + 1}: ${p.title}, ${p.pct} percent.`).join(' '));\n        });\n\n        // Ace Creative Studio (Photo Gen, Photo Editor, Video Editor, Motion Video Gen)\n        function switchStudioTab(tabKey) {\n          document.querySelectorAll('.studio-pane').forEach(p => p.classList.add('hidden'));\n          const activePane = document.getElementById('studioPane-' + tabKey);\n          if (activePane) activePane.classList.remove('hidden');\n          document.querySelectorAll('.studio-tab-btn').forEach(b => {\n            const on = b.dataset.studioTab === tabKey;\n            b.className = on\n              ? 'studio-tab-btn px-2 py-1.5 rounded-xl bg-cyan-400 text-slate-950 font-semibold text-[11px] cursor-pointer'\n              : 'studio-tab-btn px-2 py-1.5 rounded-xl bg-slate-900 border border-sky-400/20 text-slate-300 font-medium text-[11px] cursor-pointer';\n          });\n        }\n        document.querySelectorAll('.studio-tab-btn').forEach(b => {\n          b.addEventListener('click', () => switchStudioTab(b.dataset.studioTab));\n        });\n\n        // --- 1. AI PHOTO GENERATOR (Cloudflare Workers AI $0 Free Tier) ---\n        let lastGenImgDataUrl = '';\n        document.getElementById('imgGenRunBtn').addEventListener('click', async () => {\n          const prompt = (document.getElementById('imgGenPrompt')?.value || '').trim();\n          const st = document.getElementById('imgGenStatus');\n          const wrap = document.getElementById('imgGenResultWrap');\n          const prev = document.getElementById('imgGenPreview');\n          if (!prompt) { toast('Describe the image first'); return; }\n          st.textContent = 'Generating image via Cloudflare Workers AI...';\n          wrap.classList.add('hidden');\n          try {\n            const headers = { 'Content-Type': 'application/json' };\n            if (state.gatewayToken) headers['Authorization'] = `Bearer ${state.gatewayToken}`;\n            const r = await fetch('/api/media/generate-image', { method: 'POST', headers, body: JSON.stringify({ prompt, steps: 4 }) });\n            const d = await r.json().catch(() => ({}));\n            if (!r.ok || !d.ok || !d.base64) {\n              st.textContent = `\u2717 ${d.error || 'Image generation failed (HTTP ' + r.status + ')'}`;\n              logExecution('Creative Studio: Photo Gen', 'failed', d.error || String(r.status));\n              return;\n            }\n            lastGenImgDataUrl = `data:${d.mime || 'image/jpeg'};base64,${d.base64}`;\n            prev.src = lastGenImgDataUrl;\n            wrap.classList.remove('hidden');\n            st.textContent = `\u2713 Generated with ${d.model} ($0 Workers AI)`;\n            logExecution('Creative Studio: Photo Gen', 'completed', prompt.slice(0, 50));\n          } catch (err) {\n            st.textContent = `\u2717 ${err?.message || 'Network error'}`;\n          }\n        });\n        document.getElementById('imgGenDownloadBtn').addEventListener('click', () => {\n          if (!lastGenImgDataUrl) return;\n          const a = document.createElement('a');\n          a.href = lastGenImgDataUrl;\n          a.download = `actleo-ai-photo-${Date.now()}.png`;\n          a.click();\n        });\n\n        // --- 2. PHOTO EDITOR (HTML5 Canvas) ---\n        const peCanvas = document.getElementById('photoEditCanvas');\n        const peCtx = peCanvas.getContext('2d');\n        const peState = { img: null, rot: 0, flip: 1, preset: 'none' };\n\n        function renderPhotoEditor() {\n          if (!peState.img) return;\n          const img = peState.img;\n          const swapped = (Math.abs(peState.rot) % 180) === 90;\n          const maxW = 1080;\n          const baseW = swapped ? img.height : img.width;\n          const baseH = swapped ? img.width : img.height;\n          const scale = Math.min(1, maxW / Math.max(baseW, baseH));\n          peCanvas.width = Math.round(baseW * scale);\n          peCanvas.height = Math.round(baseH * scale);\n\n          const br = document.getElementById('peBright').value;\n          const ct = document.getElementById('peContrast').value;\n          const sat = document.getElementById('peSat').value;\n          const bl = document.getElementById('peBlur').value;\n          let extra = '';\n          if (peState.preset === 'bw') extra = ' grayscale(100%)';\n          else if (peState.preset === 'vintage') extra = ' sepia(75%)';\n          else if (peState.preset === 'vivid') extra = ' saturate(150%) contrast(115%)';\n\n          peCtx.save();\n          peCtx.clearRect(0, 0, peCanvas.width, peCanvas.height);\n          peCtx.filter = `brightness(${br}%) contrast(${ct}%) saturate(${sat}%) blur(${bl}px)${extra}`;\n          peCtx.translate(peCanvas.width / 2, peCanvas.height / 2);\n          peCtx.rotate((peState.rot * Math.PI) / 180);\n          peCtx.scale(peState.flip, 1);\n          const drawW = Math.round(img.width * scale);\n          const drawH = Math.round(img.height * scale);\n          peCtx.drawImage(img, -drawW / 2, -drawH / 2, drawW, drawH);\n          peCtx.restore();\n\n          const overlay = (document.getElementById('peOverlayText')?.value || '').trim();\n          if (overlay) {\n            const fontSize = Math.max(20, Math.round(peCanvas.width * 0.055));\n            peCtx.font = `700 ${fontSize}px system-ui, sans-serif`;\n            peCtx.textAlign = 'center';\n            peCtx.lineWidth = Math.max(3, Math.round(fontSize * 0.12));\n            peCtx.strokeStyle = 'rgba(0,0,0,0.75)';\n            peCtx.fillStyle = '#ffffff';\n            peCtx.strokeText(overlay, peCanvas.width / 2, peCanvas.height - fontSize * 0.8);\n            peCtx.fillText(overlay, peCanvas.width / 2, peCanvas.height - fontSize * 0.8);\n          }\n        }\n\n        function loadPhotoIntoEditor(srcUrl) {\n          const im = new Image();\n          im.onload = () => {\n            peState.img = im; peState.rot = 0; peState.flip = 1; peState.preset = 'none';\n            renderPhotoEditor();\n          };\n          im.src = srcUrl;\n        }\n\n        const peFile = document.getElementById('photoEditFile');\n        document.getElementById('photoEditUploadBtn').addEventListener('click', () => peFile.click());\n        peFile.addEventListener('change', (e) => {\n          const f = e.target.files && e.target.files[0]; if (!f) return;\n          const r = new FileReader();\n          r.onload = () => loadPhotoIntoEditor(r.result);\n          r.readAsDataURL(f);\n          peFile.value = '';\n        });\n        ['peBright', 'peContrast', 'peSat', 'peBlur', 'peOverlayText'].forEach(id => {\n          document.getElementById(id).addEventListener('input', renderPhotoEditor);\n        });\n        document.querySelectorAll('.pe-preset-btn').forEach(b => {\n          b.addEventListener('click', () => { peState.preset = b.dataset.pePreset; renderPhotoEditor(); });\n        });\n        document.getElementById('photoRotateBtn').addEventListener('click', () => { peState.rot = (peState.rot + 90) % 360; renderPhotoEditor(); });\n        document.getElementById('photoFlipBtn').addEventListener('click', () => { peState.flip *= -1; renderPhotoEditor(); });\n        document.getElementById('photoResetBtn').addEventListener('click', () => {\n          document.getElementById('peBright').value = 100;\n          document.getElementById('peContrast').value = 100;\n          document.getElementById('peSat').value = 100;\n          document.getElementById('peBlur').value = 0;\n          document.getElementById('peOverlayText').value = '';\n          peState.rot = 0; peState.flip = 1; peState.preset = 'none';\n          renderPhotoEditor();\n        });\n        document.getElementById('photoDownloadBtn').addEventListener('click', () => {\n          if (!peState.img) { toast('Load a photo first'); return; }\n          const a = document.createElement('a');\n          a.href = peCanvas.toDataURL('image/png');\n          a.download = `actleo-edited-photo-${Date.now()}.png`;\n          a.click();\n          logExecution('Creative Studio: Photo Download', 'completed');\n        });\n        document.getElementById('photoAskVisionBtn').addEventListener('click', () => {\n          if (!peState.img) { toast('Load a photo first'); return; }\n          const dataUrl = peCanvas.toDataURL('image/jpeg', 0.84);\n          state.pendingImage = { mime: 'image/jpeg', base64: dataUrl.split(',')[1], dataUrl };\n          const thumb = document.getElementById('imgPreviewThumb');\n          const bar = document.getElementById('imgPreviewBar');\n          if (thumb) thumb.src = dataUrl;\n          if (bar) { bar.classList.remove('hidden'); bar.classList.add('flex'); }\n          switchView('home');\n          handleOrder('Review this edited photo and suggest concrete lighting, framing, or color improvements.', 'Photo Studio');\n        });\n        document.getElementById('imgGenToEditorBtn').addEventListener('click', () => {\n          if (!lastGenImgDataUrl) return;\n          loadPhotoIntoEditor(lastGenImgDataUrl);\n          switchStudioTab('editImg');\n        });\n\n        // --- 3. VIDEO EDITOR (Trim, Speed, Filter, Mute, Snapshot, WebM Export) ---\n        const veFile = document.getElementById('videoEditFile');\n        const veVideo = document.getElementById('videoEditPlayer');\n        document.getElementById('videoEditUploadBtn').addEventListener('click', () => veFile.click());\n        veFile.addEventListener('change', (e) => {\n          const f = e.target.files && e.target.files[0]; if (!f) return;\n          const url = URL.createObjectURL(f);\n          veVideo.src = url;\n          veVideo.onloadedmetadata = () => {\n            document.getElementById('veStart').value = 0;\n            document.getElementById('veEnd').value = Math.max(1, Math.round(veVideo.duration * 10) / 10);\n            document.getElementById('videoEditInfo').textContent = `${f.name} (${veVideo.duration.toFixed(1)}s)`;\n          };\n          veFile.value = '';\n        });\n        document.getElementById('veSpeed').addEventListener('change', (e) => { veVideo.playbackRate = Number(e.target.value) || 1; });\n        document.getElementById('veFilter').addEventListener('change', (e) => { veVideo.style.filter = e.target.value || 'none'; });\n        document.getElementById('veMute').addEventListener('change', (e) => { veVideo.muted = Boolean(e.target.checked); });\n        document.getElementById('veSnapshotBtn').addEventListener('click', () => {\n          if (!veVideo.videoWidth) { toast('Load a video first'); return; }\n          const c = document.createElement('canvas');\n          c.width = veVideo.videoWidth; c.height = veVideo.videoHeight;\n          const ctx = c.getContext('2d');\n          ctx.filter = document.getElementById('veFilter').value || 'none';\n          ctx.drawImage(veVideo, 0, 0, c.width, c.height);\n          const a = document.createElement('a');\n          a.href = c.toDataURL('image/png');\n          a.download = `actleo-video-frame-${Date.now()}.png`;\n          a.click();\n          toast('Frame captured');\n        });\n        document.getElementById('veExportBtn').addEventListener('click', async () => {\n          const st = document.getElementById('veStatus');\n          if (!veVideo.videoWidth) { toast('Load a video first'); return; }\n          if (typeof MediaRecorder === 'undefined') { st.textContent = 'MediaRecorder not supported in this browser.'; return; }\n          const start = Math.max(0, Number(document.getElementById('veStart').value) || 0);\n          const end = Math.min(veVideo.duration || 10, Math.max(start + 0.5, Number(document.getElementById('veEnd').value) || veVideo.duration));\n          const speed = Number(document.getElementById('veSpeed').value) || 1;\n          const filt = document.getElementById('veFilter').value || 'none';\n\n          const c = document.createElement('canvas');\n          const scale = Math.min(1, 720 / Math.max(veVideo.videoWidth, veVideo.videoHeight));\n          c.width = Math.round(veVideo.videoWidth * scale);\n          c.height = Math.round(veVideo.videoHeight * scale);\n          const ctx = c.getContext('2d');\n\n          const stream = c.captureStream(24);\n          const chunks = [];\n          const rec = new MediaRecorder(stream, { mimeType: MediaRecorder.isTypeSupported('video/webm;codecs=vp8') ? 'video/webm;codecs=vp8' : 'video/webm' });\n          rec.ondataavailable = (ev) => { if (ev.data.size) chunks.push(ev.data); };\n          rec.onstop = () => {\n            const blob = new Blob(chunks, { type: 'video/webm' });\n            const url = URL.createObjectURL(blob);\n            const a = document.createElement('a');\n            a.href = url; a.download = `actleo-edited-video-${Date.now()}.webm`; a.click();\n            st.textContent = `\u2713 Exported edited clip (${(blob.size / 1024).toFixed(0)} KB).`;\n            logExecution('Creative Studio: Video Export', 'completed', `${(end - start).toFixed(1)}s`);\n          };\n\n          st.textContent = `Rendering ${(end - start).toFixed(1)}s edited clip...`;\n          veVideo.currentTime = start;\n          veVideo.playbackRate = speed;\n          veVideo.muted = true;\n          await veVideo.play();\n          rec.start();\n          const drawLoop = () => {\n            if (veVideo.paused || veVideo.ended || veVideo.currentTime >= end) {\n              veVideo.pause();\n              if (rec.state === 'recording') rec.stop();\n              return;\n            }\n            ctx.filter = filt;\n            ctx.drawImage(veVideo, 0, 0, c.width, c.height);\n            requestAnimationFrame(drawLoop);\n          };\n          drawLoop();\n        });\n\n        // --- 4. PHOTO-TO-VIDEO MOTION GENERATOR ($0 In-Browser Canvas + MediaRecorder) ---\n        const vidGenPhotos = [];\n        const vgInput = document.getElementById('vidGenPhotosInput');\n        const updateVgCount = () => { document.getElementById('vidGenCount').textContent = `${vidGenPhotos.length} photo(s) queued`; };\n        document.getElementById('vidGenPickPhotosBtn').addEventListener('click', () => vgInput.click());\n        document.getElementById('vidGenClearBtn').addEventListener('click', () => { vidGenPhotos.length = 0; updateVgCount(); });\n        vgInput.addEventListener('change', (e) => {\n          const files = Array.from(e.target.files || []).slice(0, 5 - vidGenPhotos.length);\n          files.forEach(f => {\n            const r = new FileReader();\n            r.onload = () => {\n              const im = new Image();\n              im.onload = () => { vidGenPhotos.push(im); updateVgCount(); };\n              im.src = r.result;\n            };\n            r.readAsDataURL(f);\n          });\n          vgInput.value = '';\n        });\n        document.getElementById('imgGenToVidBtn').addEventListener('click', () => {\n          if (!lastGenImgDataUrl) return;\n          const im = new Image();\n          im.onload = () => { vidGenPhotos.push(im); updateVgCount(); switchStudioTab('genVid'); toast('Added AI photo to Video Gen'); };\n          im.src = lastGenImgDataUrl;\n        });\n\n        document.getElementById('vidGenRenderBtn').addEventListener('click', async () => {\n          const st = document.getElementById('vidGenStatus');\n          if (!vidGenPhotos.length) { toast('Add at least 1 photo first'); return; }\n          if (typeof MediaRecorder === 'undefined') { st.textContent = 'MediaRecorder not supported in this browser.'; return; }\n\n          const motion = document.getElementById('vidGenMotion').value || 'zoomIn';\n          const secPerImg = Number(document.getElementById('vidGenSec').value) || 4;\n          const caption = (document.getElementById('vidGenCaption').value || '').trim();\n          const c = document.createElement('canvas');\n          c.width = 720; c.height = 720;\n          const ctx = c.getContext('2d');\n          const stream = c.captureStream(24);\n          const chunks = [];\n          const rec = new MediaRecorder(stream, { mimeType: MediaRecorder.isTypeSupported('video/webm;codecs=vp8') ? 'video/webm;codecs=vp8' : 'video/webm' });\n          rec.ondataavailable = (ev) => { if (ev.data.size) chunks.push(ev.data); };\n          rec.onstop = () => {\n            const blob = new Blob(chunks, { type: 'video/webm' });\n            const url = URL.createObjectURL(blob);\n            document.getElementById('vidGenPreview').src = url;\n            document.getElementById('vidGenDownloadLink').href = url;\n            document.getElementById('vidGenOutWrap').classList.remove('hidden');\n            st.textContent = `\u2713 Video generated (${(blob.size / 1024).toFixed(0)} KB WebM).`;\n            logExecution('Creative Studio: Motion Video Gen', 'completed', `${vidGenPhotos.length} photos`);\n          };\n\n          const totalMs = vidGenPhotos.length * secPerImg * 1000;\n          st.textContent = `Rendering ${(totalMs / 1000).toFixed(1)}s motion video...`;\n          rec.start();\n          const startTs = performance.now();\n          const renderFrame = (now) => {\n            const elapsed = now - startTs;\n            if (elapsed >= totalMs) {\n              if (rec.state === 'recording') rec.stop();\n              return;\n            }\n            const idx = Math.min(vidGenPhotos.length - 1, Math.floor(elapsed / (secPerImg * 1000)));\n            const progress = (elapsed % (secPerImg * 1000)) / (secPerImg * 1000);\n            const img = vidGenPhotos[idx];\n            ctx.fillStyle = '#020617';\n            ctx.fillRect(0, 0, c.width, c.height);\n\n            const coverScale = Math.max(c.width / img.width, c.height / img.height);\n            let zoom = 1.0, dx = 0;\n            if (motion === 'zoomIn') zoom = 1.0 + progress * 0.16;\n            else if (motion === 'zoomOut') zoom = 1.16 - progress * 0.16;\n            else if (motion === 'panRight') { zoom = 1.14; dx = (progress - 0.5) * 60; }\n\n            const dw = img.width * coverScale * zoom;\n            const dh = img.height * coverScale * zoom;\n            ctx.drawImage(img, (c.width - dw) / 2 + dx, (c.height - dh) / 2, dw, dh);\n\n            if (caption) {\n              ctx.fillStyle = 'rgba(2, 6, 23, 0.65)';\n              ctx.fillRect(0, c.height - 86, c.width, 86);\n              ctx.font = '700 30px system-ui, sans-serif';\n              ctx.textAlign = 'center';\n              ctx.fillStyle = '#ffffff';\n              ctx.fillText(caption.slice(0, 48), c.width / 2, c.height - 34);\n            }\n            requestAnimationFrame(renderFrame);\n          };\n          requestAnimationFrame(renderFrame);\n        });\n\n        // AI Hub tab\n        document.getElementById('copyPromptBtn').addEventListener('click', () => {\n          const v = document.getElementById('broadcastInput').value.trim();\n          if (v) copyStr(v);\n        });\n        document.getElementById('platformsGrid').addEventListener('click', (e) => {\n          const b = e.target.closest('.open-p'); if (!b) return;\n          const p = state.platforms.find(x => x.id === b.dataset.openP); if (!p) return;\n          const pr = document.getElementById('broadcastInput').value.trim();\n          if (pr) copyStr(pr);\n          const url = (pr && p.qUrl && p.qUrl.includes('{q}')) ? p.qUrl.replace('{q}', encodeURIComponent(pr)) : p.url;\n          window.open(url, '_blank', 'noopener,noreferrer');\n        });\n        const atm = document.getElementById('addToolModal');\n        const closeAtm = () => { atm.classList.add('hidden'); atm.classList.remove('flex'); };\n        document.getElementById('openAddToolBtn').addEventListener('click', () => { atm.classList.remove('hidden'); atm.classList.add('flex'); });\n        document.getElementById('closeAddToolBtn').addEventListener('click', closeAtm);\n        document.getElementById('cancelAddToolBtn').addEventListener('click', closeAtm);\n        document.getElementById('addToolForm').addEventListener('submit', (e) => {\n          e.preventDefault();\n          state.platforms.unshift({\n            id: 'c-' + Date.now(),\n            name: document.getElementById('toolName').value.trim(),\n            url: document.getElementById('toolUrl').value.trim(),\n            qUrl: document.getElementById('toolUrl').value.trim(),\n            desc: document.getElementById('toolDesc').value.trim(),\n            on: true\n          });\n          persist(); renderPlatforms(); e.target.reset(); closeAtm(); toast('AI tool added');\n        });\n\n        // Multimodal Document Upload (PDF / TXT / CSV / Code)\n        const docInput = document.getElementById('docUploadInput');\n        document.getElementById('docUploadBtn').addEventListener('click', () => docInput.click());\n        document.getElementById('clearDocBtn').addEventListener('click', () => {\n          state.pendingAttachment = null;\n          const bar = document.getElementById('docPreviewBar');\n          if (bar) { bar.classList.add('hidden'); bar.classList.remove('flex'); }\n        });\n        docInput.addEventListener('change', (e) => {\n          const file = e.target.files && e.target.files[0];\n          if (!file) return;\n          if (file.size > 5 * 1024 * 1024) { toast('File too large (max 5 MB)'); docInput.value = ''; return; }\n          const bar = document.getElementById('docPreviewBar');\n          const nameEl = document.getElementById('docPreviewName');\n          const isPdf = file.type === 'application/pdf' || /\\.pdf$/i.test(file.name);\n          const reader = new FileReader();\n          reader.onload = () => {\n            if (isPdf) {\n              const b64 = String(reader.result || '').split(',')[1] || '';\n              state.pendingAttachment = { mime: 'application/pdf', base64: b64, name: file.name };\n            } else {\n              const txt = String(reader.result || '').slice(0, 12000);\n              const inp = document.getElementById('chatInput');\n              if (inp) inp.value = `[Attached ${file.name}]\\n${txt}\\n\\n` + inp.value;\n              state.pendingAttachment = null;\n            }\n            if (nameEl) nameEl.textContent = `Attached: ${file.name}`;\n            if (bar && isPdf) { bar.classList.remove('hidden'); bar.classList.add('flex'); }\n            toast(`Loaded ${file.name}`);\n            document.getElementById('chatInput').focus();\n          };\n          if (isPdf) reader.readAsDataURL(file);\n          else reader.readAsText(file);\n          docInput.value = '';\n        });\n\n        // Import Memory from ChatGPT (Paste bullet list or load .txt/.json)\n        function categorizeImportedMemory(line) {\n          const l = line.toLowerCase();\n          if (/\\b(prefer|tone|style|concise|tanglish|tamil|english|reply|format|avoid)\\b/.test(l)) return 'preferences';\n          if (/\\b(biotech|crispr|pcr|enzyme|lab|research|pharma|biology|paper|study)\\b/.test(l)) return 'research';\n          if (/\\b(project|app|ace|actleo|nutro|github|worker|build|game|book)\\b/.test(l)) return 'projects';\n          if (/\\b(name is|student|live in|location|phone|oneplus|college|degree|b\\.tech)\\b/.test(l)) return 'profile';\n          return 'knowledge';\n        }\n        function parseImportedMemoryLines(raw) {\n          const text = String(raw || '').trim();\n          if (!text) return [];\n          // Try JSON first (Ace backup JSON or array of strings/objects)\n          if (text.startsWith('{') || text.startsWith('[')) {\n            try {\n              const parsed = JSON.parse(text);\n              const list = Array.isArray(parsed)\n                ? parsed\n                : (Array.isArray(parsed.memories) ? parsed.memories : (Array.isArray(parsed.items) ? parsed.items : []));\n              const extracted = [];\n              for (const item of list) {\n                if (typeof item === 'string' && item.trim().length >= 4) extracted.push(item.trim());\n                else if (item && typeof item === 'object') {\n                  const val = item.text || item.content || item.memory || item.title;\n                  if (typeof val === 'string' && val.trim().length >= 4) extracted.push(val.trim());\n                }\n              }\n              if (extracted.length) return extracted.slice(0, 120);\n            } catch (_) {}\n          }\n          // Plain text / Markdown bullet list\n          return text\n            .split(/\\r?\\n/)\n            .map(line => line\n              .replace(/^\\s*(?:[-*\u2022\u2013\u2014]|\\d+[.)])\\s+/, '')\n              .replace(/\\*\\*(.*?)\\*\\*/g, '$1')\n              .replace(/^#+\\s+/, '')\n              .trim()\n            )\n            .filter(line => line.length >= 6 && !/^(here are|sure|below are|saved memories|personal details|preferences|goals|projects):?$/i.test(line))\n            .slice(0, 120);\n        }\n        const copyCgBtn = document.getElementById('copyChatgptPromptBtn');\n        if (copyCgBtn) {\n          copyCgBtn.addEventListener('click', async () => {\n            const promptTxt = 'List all of my saved memories, personal details, preferences, goals, and ongoing projects as simple bullet points, one fact per line.';\n            try {\n              await navigator.clipboard.writeText(promptTxt);\n              toast('Copied prompt \u2014 paste it in ChatGPT!');\n            } catch (_) {\n              const box = document.getElementById('chatgptImportText');\n              if (box) { box.value = promptTxt; box.select(); }\n              toast('Prompt placed in box \u2014 copy it to ChatGPT');\n            }\n          });\n        }\n        const cgFile = document.getElementById('chatgptImportFile');\n        if (cgFile) {\n          cgFile.addEventListener('change', () => {\n            const f = cgFile.files && cgFile.files[0];\n            if (!f) return;\n            const rd = new FileReader();\n            rd.onload = () => {\n              const box = document.getElementById('chatgptImportText');\n              if (box) box.value = String(rd.result || '');\n              toast(`Loaded ${f.name} \u2014 tap Import into Ace`);\n            };\n            rd.readAsText(f);\n            cgFile.value = '';\n          });\n        }\n        const cgBtn = document.getElementById('chatgptImportBtn');\n        if (cgBtn) {\n          cgBtn.addEventListener('click', async () => {\n            const box = document.getElementById('chatgptImportText');\n            const st = document.getElementById('chatgptImportStatus');\n            const lines = parseImportedMemoryLines(box ? box.value : '');\n            if (!lines.length) {\n              if (st) { st.className = 'text-[11px] text-amber-300'; st.textContent = 'Paste at least one memory line first.'; }\n              return;\n            }\n            const existing = new Set((state.memories || []).map(m => String(m.text || m.content || '').trim().toLowerCase()));\n            let added = 0;\n            let skipped = 0;\n            const newlyAdded = [];\n            for (const line of lines) {\n              const norm = line.toLowerCase();\n              if (existing.has(norm)) { skipped++; continue; }\n              existing.add(norm);\n              const cat = categorizeImportedMemory(line);\n              const rec = {\n                id: 'imp-' + Date.now() + '-' + Math.random().toString(36).slice(2, 6),\n                text: line.slice(0, 420),\n                category: cat,\n                source: 'chatgpt_import',\n                time: new Date().toLocaleDateString()\n              };\n              state.memories.unshift(rec);\n              newlyAdded.push(rec);\n              added++;\n            }\n            persist();\n            renderBrain();\n            runTraining(false);\n            if (box && added > 0) box.value = '';\n            if (st) {\n              st.className = added > 0 ? 'text-[11px] text-emerald-300' : 'text-[11px] text-amber-300';\n              st.textContent = added > 0\n                ? `\u2713 Imported ${added} memories into Ace (${skipped} duplicates skipped).`\n                : `All ${skipped} line(s) were already in Ace memory.`;\n            }\n            toast(added > 0 ? `Imported ${added} memories!` : 'No new memories to import');\n            // Background sync to Cloudflare D1 /api/memory if gateway is reachable\n            if (added > 0 && state.gatewayHealth?.reachable) {\n              const headers = { 'Content-Type': 'application/json' };\n              if (state.gatewayToken) headers['Authorization'] = `Bearer ${state.gatewayToken}`;\n              for (const rec of newlyAdded.slice(0, 25)) {\n                fetch('/api/memory', {\n                  method: 'POST',\n                  headers,\n                  body: JSON.stringify({ category: rec.category, content: rec.text, tags: ['chatgpt_import'] })\n                }).catch(() => {});\n              }\n            }\n          });\n        }\n\n        // ---------- FULL GAMING TOOL (ACE GAME HUB) ----------\n        state.gameModeOn = localStorage.getItem('ace_game_mode') === '1';\n        let gameData = { presets: [], matches: [], combos: [], rankGoal: 3, bestAimScore: 0 };\n        try {\n          const savedG = JSON.parse(localStorage.getItem('ace_game_hub_v1') || 'null');\n          if (savedG && typeof savedG === 'object') gameData = { ...gameData, ...savedG };\n        } catch (_) {}\n        function saveGameData() {\n          try { localStorage.setItem('ace_game_hub_v1', JSON.stringify(gameData)); } catch (_) {}\n        }\n        function playStereoBeep(panVal = 0, freq = 660, dur = 0.18) {\n          try {\n            const Ctx = window.AudioContext || window.webkitAudioContext;\n            if (!Ctx) return;\n            const ctx = new Ctx();\n            const osc = ctx.createOscillator();\n            const gain = ctx.createGain();\n            osc.type = 'sine';\n            osc.frequency.value = freq;\n            gain.gain.setValueAtTime(0.22, ctx.currentTime);\n            gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + dur);\n            if (typeof ctx.createStereoPanner === 'function') {\n              const panner = ctx.createStereoPanner();\n              panner.pan.value = panVal;\n              osc.connect(gain).connect(panner).connect(ctx.destination);\n            } else {\n              osc.connect(gain).connect(ctx.destination);\n            }\n            osc.start();\n            osc.stop(ctx.currentTime + dur);\n          } catch (_) {}\n        }\n        function syncGameHubUI() {\n          const vt = document.getElementById('gameVoiceModeToggle');\n          if (vt) {\n            vt.textContent = state.gameModeOn ? 'Mid-Match Voice: ON' : 'Mid-Match Voice: OFF';\n            vt.className = state.gameModeOn\n              ? 'px-3 py-1.5 rounded-xl bg-emerald-400 text-slate-950 text-xs font-semibold cursor-pointer'\n              : 'px-3 py-1.5 rounded-xl bg-slate-800 border border-sky-400/25 text-xs font-semibold text-sky-200 hover:border-cyan-400 cursor-pointer';\n          }\n          // Render sensitivity presets\n          const pl = document.getElementById('sensPresetsList');\n          if (pl) {\n            pl.innerHTML = gameData.presets.slice(0, 6).map((pr, idx) =>\n              `<div class=\"flex items-center justify-between gap-2 rounded-xl bg-slate-950/75 border border-sky-400/15 px-2.5 py-1.5 text-[11px]\">\n                <span class=\"text-slate-100 truncate\"><strong>${esc(pr.name)}</strong> \u2022 Gen ${pr.gen} / RD ${pr.rd} / DPI ${pr.dpi}</span>\n                <div class=\"flex gap-1.5 shrink-0\">\n                  <button type=\"button\" data-load-sens=\"${idx}\" class=\"text-cyan-300 font-semibold cursor-pointer\">Load</button>\n                  <button type=\"button\" data-del-sens=\"${idx}\" class=\"text-rose-400 cursor-pointer\">\u2715</button>\n                </div>\n              </div>`\n            ).join('');\n          }\n          // Render match stats & rank-push bar\n          const matches = gameData.matches || [];\n          const wins = matches.filter(m => m.result === 'win').length;\n          const totalKills = matches.reduce((s, m) => s + (Number(m.kills) || 0), 0);\n          const avgK = matches.length ? (totalKills / matches.length).toFixed(1) : '0.0';\n          const ms = document.getElementById('matchSummaryText');\n          if (ms) ms.textContent = `${matches.length} matches \u2022 ${wins} wins (${matches.length ? Math.round((wins / matches.length) * 100) : 0}%) \u2022 Avg ${avgK} kills`;\n          const goal = Math.max(1, Number(gameData.rankGoal) || 3);\n          const rgIn = document.getElementById('rankGoalInput');\n          if (rgIn) rgIn.value = goal;\n          const bar = document.getElementById('rankGoalBar');\n          if (bar) bar.style.width = `${Math.min(100, Math.round((wins / goal) * 100))}%`;\n          const ml = document.getElementById('matchLogList');\n          if (ml) {\n            ml.innerHTML = matches.slice(0, 8).map(m =>\n              `<div class=\"flex items-center justify-between text-[11px] bg-slate-950/70 rounded-lg px-2.5 py-1\"><span class=\"text-slate-200\">${m.kills} kills \u2022 <strong class=\"${m.result === 'win' ? 'text-emerald-300' : 'text-amber-300'}\">${esc(m.result.toUpperCase())}</strong></span><span class=\"text-slate-500\">${esc(m.time)}</span></div>`\n            ).join('');\n          }\n          // Render combos\n          const cl = document.getElementById('comboList');\n          if (cl) {\n            cl.innerHTML = (gameData.combos || []).slice(0, 6).map((c, idx) =>\n              `<div class=\"flex items-center justify-between gap-2 rounded-xl bg-slate-950/75 border border-sky-400/15 px-2.5 py-1.5 text-[11px]\">\n                <span class=\"text-slate-200 truncate\"><strong class=\"text-cyan-300\">${esc(c.name)}:</strong> ${esc(c.details)}</span>\n                <button type=\"button\" data-del-combo=\"${idx}\" class=\"text-rose-400 shrink-0 cursor-pointer\">\u2715</button>\n              </div>`\n            ).join('');\n          }\n        }\n        function logGameMatch(kills, result) {\n          gameData.matches.unshift({ kills: Number(kills) || 0, result: result || 'win', time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) });\n          gameData.matches = gameData.matches.slice(0, 50);\n          saveGameData();\n          syncGameHubUI();\n        }\n        let gameTimerInterval = null;\n        let gameTimerRemain = 0;\n        function startGameTimer(seconds) {\n          if (gameTimerInterval) clearInterval(gameTimerInterval);\n          gameTimerRemain = seconds;\n          const disp = document.getElementById('gameTimerDisplay');\n          const tick = () => {\n            const m = String(Math.floor(gameTimerRemain / 60)).padStart(2, '0');\n            const s = String(gameTimerRemain % 60).padStart(2, '0');\n            if (disp) disp.textContent = `${m}:${s}`;\n            if (gameTimerRemain <= 0) {\n              clearInterval(gameTimerInterval);\n              gameTimerInterval = null;\n              playStereoBeep(0, 880, 0.35);\n              toast('Game timer finished!');\n              speak('Timer finished! Move now.');\n              return;\n            }\n            gameTimerRemain--;\n          };\n          tick();\n          gameTimerInterval = setInterval(tick, 1000);\n        }\n        function runTiltReset() {\n          const best = (gameData.matches || []).reduce((mx, m) => Math.max(mx, Number(m.kills) || 0), 0);\n          const msg = `Deep breath for 4 seconds in, 4 seconds out. Drop the last match \u2014 your best logged game is ${best} kills. Play cover, reset angles, and lock in.`;\n          pushMsg('jarvis', msg, { tag: 'Game Hub' });\n          speak(msg);\n          toast('Focus reset active');\n        }\n        const gvt = document.getElementById('gameVoiceModeToggle');\n        if (gvt) gvt.addEventListener('click', () => {\n          state.gameModeOn = !state.gameModeOn;\n          try { localStorage.setItem('ace_game_mode', state.gameModeOn ? '1' : '0'); } catch (_) {}\n          syncGameHubUI();\n          toast(state.gameModeOn ? 'Mid-Match Voice ON' : 'Mid-Match Voice OFF');\n        });\n        // Live Ping Tester\n        const pingBtn = document.getElementById('gamePingBtn');\n        if (pingBtn) pingBtn.addEventListener('click', async () => {\n          const val = document.getElementById('gamePingVal');\n          if (val) val.textContent = 'Testing...';\n          const times = [];\n          for (let i = 0; i < 3; i++) {\n            const t0 = performance.now();\n            try { await fetch('/api/health?ping=' + Date.now(), { cache: 'no-store' }); } catch (_) {}\n            times.push(Math.round(performance.now() - t0));\n          }\n          const avg = Math.round(times.reduce((a, b) => a + b, 0) / times.length);\n          const jitter = Math.max(...times) - Math.min(...times);\n          const label = avg < 80 ? 'Great' : avg < 160 ? 'OK' : 'Lag Risk';\n          if (val) val.textContent = `${avg}ms (\u00b1${jitter}ms) ${label}`;\n        });\n        // Live Display Hz Checker\n        const hzBtn = document.getElementById('gameHzBtn');\n        if (hzBtn) hzBtn.addEventListener('click', () => {\n          const val = document.getElementById('gameHzVal');\n          if (val) val.textContent = 'Measuring...';\n          let frames = 0;\n          const start = performance.now();\n          function step(now) {\n            frames++;\n            if (now - start < 1200) requestAnimationFrame(step);\n            else {\n              const hz = Math.round((frames * 1000) / (now - start));\n              if (val) val.textContent = `~${hz} Hz`;\n            }\n          }\n          requestAnimationFrame(step);\n        });\n        // Stereo Earphone Check\n        const alBtn = document.getElementById('gameAudioLeftBtn');\n        const acBtn = document.getElementById('gameAudioCenterBtn');\n        const arBtn = document.getElementById('gameAudioRightBtn');\n        if (alBtn) alBtn.addEventListener('click', () => { playStereoBeep(-1, 520); toast('Left Ear'); });\n        if (acBtn) acBtn.addEventListener('click', () => { playStereoBeep(0, 660); toast('Center'); });\n        if (arBtn) arBtn.addEventListener('click', () => { playStereoBeep(1, 780); toast('Right Ear'); });\n        // 20-Second Aim & Reaction Warmup\n        let aimRunning = false, aimHits = 0, aimMisses = 0, aimSpawnTime = 0, aimReactions = [], aimEndTimer = null;\n        function spawnAimTarget() {\n          const arena = document.getElementById('gameAimArena');\n          const tgt = document.getElementById('gameAimTarget');\n          if (!arena || !tgt) return;\n          const maxX = Math.max(10, arena.clientWidth - 52);\n          const maxY = Math.max(10, arena.clientHeight - 52);\n          tgt.style.left = `${Math.floor(Math.random() * maxX)}px`;\n          tgt.style.top = `${Math.floor(Math.random() * maxY)}px`;\n          tgt.classList.remove('hidden');\n          aimSpawnTime = performance.now();\n        }\n        const aimStartBtn = document.getElementById('gameAimStartBtn');\n        const aimArena = document.getElementById('gameAimArena');\n        const aimTarget = document.getElementById('gameAimTarget');\n        if (aimStartBtn) aimStartBtn.addEventListener('click', () => {\n          if (aimRunning) return;\n          aimRunning = true; aimHits = 0; aimMisses = 0; aimReactions = [];\n          const hint = document.getElementById('gameAimHint');\n          if (hint) hint.classList.add('hidden');\n          aimStartBtn.textContent = 'Running...';\n          spawnAimTarget();\n          aimEndTimer = setTimeout(() => {\n            aimRunning = false;\n            if (aimTarget) aimTarget.classList.add('hidden');\n            if (hint) { hint.classList.remove('hidden'); hint.textContent = `Done! ${aimHits} hits`; }\n            aimStartBtn.textContent = 'Start Drill';\n            const avgMs = aimReactions.length ? Math.round(aimReactions.reduce((a, b) => a + b, 0) / aimReactions.length) : 0;\n            const acc = (aimHits + aimMisses) ? Math.round((aimHits / (aimHits + aimMisses)) * 100) : 0;\n            if (aimHits > (gameData.bestAimScore || 0)) { gameData.bestAimScore = aimHits; saveGameData(); }\n            const st = document.getElementById('gameAimStats');\n            if (st) st.textContent = `Hits: ${aimHits} (Best ${gameData.bestAimScore}) \u2022 Acc: ${acc}% \u2022 Avg: ${avgMs}ms`;\n          }, 20000);\n        });\n        if (aimTarget) aimTarget.addEventListener('pointerdown', (e) => {\n          e.stopPropagation();\n          if (!aimRunning) return;\n          aimHits++;\n          aimReactions.push(Math.round(performance.now() - aimSpawnTime));\n          playStereoBeep(0, 880, 0.06);\n          spawnAimTarget();\n        });\n        if (aimArena) aimArena.addEventListener('pointerdown', () => {\n          if (aimRunning) aimMisses++;\n        });\n        // Sensitivity Auto-Tuner & Presets\n        function bumpSens(id, delta, max = 200) {\n          const el = document.getElementById(id);\n          if (!el) return;\n          el.value = Math.max(0, Math.min(max, (Number(el.value) || 100) + delta));\n        }\n        const toh = document.getElementById('tuneOverHeadBtn');\n        const tsc = document.getElementById('tuneStuckChestBtn');\n        const tst = document.getElementById('tuneSlowTurnBtn');\n        if (toh) toh.addEventListener('click', () => { bumpSens('sensGeneral', -4); bumpSens('sensRedDot', -3); toast('Reduced General -4, Red Dot -3'); });\n        if (tsc) tsc.addEventListener('click', () => { bumpSens('sensGeneral', 5); bumpSens('sensRedDot', 4); toast('Boosted General +5, Red Dot +4'); });\n        if (tst) tst.addEventListener('click', () => { bumpSens('sensGeneral', 6); toast('Boosted General +6 for faster turns'); });\n        const sensSaveBtn = document.getElementById('sensSaveBtn');\n        if (sensSaveBtn) sensSaveBtn.addEventListener('click', () => {\n          const name = (document.getElementById('sensPresetName')?.value || '').trim() || `Preset ${gameData.presets.length + 1}`;\n          gameData.presets.unshift({\n            name,\n            gen: Number(document.getElementById('sensGeneral')?.value) || 185,\n            rd: Number(document.getElementById('sensRedDot')?.value) || 175,\n            s2: Number(document.getElementById('sens2x')?.value) || 165,\n            s4: Number(document.getElementById('sens4x')?.value) || 155,\n            sn: Number(document.getElementById('sensSniper')?.value) || 110,\n            fl: Number(document.getElementById('sensFreeLook')?.value) || 140,\n            dpi: Number(document.getElementById('sensDpi')?.value) || 480,\n            fb: Number(document.getElementById('sensFireBtn')?.value) || 52\n          });\n          saveGameData(); syncGameHubUI();\n          if (document.getElementById('sensPresetName')) document.getElementById('sensPresetName').value = '';\n          toast(`Saved \"${name}\"`);\n        });\n        const sensList = document.getElementById('sensPresetsList');\n        if (sensList) sensList.addEventListener('click', (e) => {\n          const l = e.target.closest('[data-load-sens]');\n          if (l) {\n            const pr = gameData.presets[Number(l.dataset.loadSens)];\n            if (pr) {\n              document.getElementById('sensGeneral').value = pr.gen;\n              document.getElementById('sensRedDot').value = pr.rd;\n              document.getElementById('sens2x').value = pr.s2;\n              document.getElementById('sens4x').value = pr.s4;\n              document.getElementById('sensSniper').value = pr.sn;\n              document.getElementById('sensFreeLook').value = pr.fl;\n              document.getElementById('sensDpi').value = pr.dpi;\n              document.getElementById('sensFireBtn').value = pr.fb;\n              toast(`Loaded \"${pr.name}\"`);\n            }\n            return;\n          }\n          const d = e.target.closest('[data-del-sens]');\n          if (d) {\n            gameData.presets.splice(Number(d.dataset.delSens), 1);\n            saveGameData(); syncGameHubUI();\n          }\n        });\n        // Match Logger & Goal\n        const mLogBtn = document.getElementById('matchLogBtn');\n        if (mLogBtn) mLogBtn.addEventListener('click', () => {\n          const k = Number(document.getElementById('matchKills')?.value) || 0;\n          const r = document.getElementById('matchResult')?.value || 'win';\n          logGameMatch(k, r);\n          if (document.getElementById('matchKills')) document.getElementById('matchKills').value = '';\n          toast('Match logged!');\n        });\n        const rgInput = document.getElementById('rankGoalInput');\n        if (rgInput) rgInput.addEventListener('change', () => {\n          gameData.rankGoal = Math.max(1, Number(rgInput.value) || 3);\n          saveGameData(); syncGameHubUI();\n        });\n        // Timers, Session Guard & Tilt Reset\n        const gtStart = document.getElementById('gameTimerStartBtn');\n        const gtStop = document.getElementById('gameTimerStopBtn');\n        if (gtStart) gtStart.addEventListener('click', () => startGameTimer(Number(document.getElementById('gameTimerSelect')?.value) || 120));\n        if (gtStop) gtStop.addEventListener('click', () => { if (gameTimerInterval) clearInterval(gameTimerInterval); gameTimerInterval = null; if (document.getElementById('gameTimerDisplay')) document.getElementById('gameTimerDisplay').textContent = '00:00'; });\n        let sessionInterval = null, sessionMins = 0;\n        const sessBtn = document.getElementById('sessionStartBtn');\n        if (sessBtn) sessBtn.addEventListener('click', () => {\n          if (sessionInterval) {\n            clearInterval(sessionInterval); sessionInterval = null;\n            sessBtn.textContent = 'Start Session';\n            toast('Session stopped');\n            return;\n          }\n          sessionMins = 0;\n          sessBtn.textContent = 'Stop Session';\n          const el = document.getElementById('sessionElapsedText');\n          if (el) el.textContent = '0m';\n          sessionInterval = setInterval(() => {\n            sessionMins++;\n            if (el) el.textContent = `${sessionMins}m`;\n            if (sessionMins > 0 && sessionMins % 45 === 0) {\n              speak(`You have played for ${sessionMins} minutes. Take a quick break to cool your phone.`);\n              toast('45m thermal guard reminder');\n            }\n          }, 60000);\n          toast('Session thermal guard started');\n        });\n        const trBtn = document.getElementById('tiltResetBtn');\n        if (trBtn) trBtn.addEventListener('click', runTiltReset);\n        // Combos & Quick AI Coach Prompts\n        const cSave = document.getElementById('comboSaveBtn');\n        if (cSave) cSave.addEventListener('click', () => {\n          const name = (document.getElementById('comboName')?.value || '').trim();\n          const details = (document.getElementById('comboDetails')?.value || '').trim();\n          if (!name || !details) { toast('Enter role & combo details'); return; }\n          gameData.combos.unshift({ name, details });\n          saveGameData(); syncGameHubUI();\n          document.getElementById('comboName').value = '';\n          document.getElementById('comboDetails').value = '';\n          toast('Combo saved');\n        });\n        const cList = document.getElementById('comboList');\n        if (cList) cList.addEventListener('click', (e) => {\n          const d = e.target.closest('[data-del-combo]');\n          if (d) { gameData.combos.splice(Number(d.dataset.delCombo), 1); saveGameData(); syncGameHubUI(); }\n        });\n        document.querySelectorAll('.game-quick-btn').forEach(btn => {\n          btn.addEventListener('click', () => {\n            switchView('home');\n            handleOrder(btn.getAttribute('data-game-prompt') || '', 'GAME');\n          });\n        });\n        const thumbBtn = document.getElementById('gameThumbStudioBtn');\n        if (thumbBtn) thumbBtn.addEventListener('click', () => {\n          switchView('ai');\n          const tBtn = document.querySelector('[data-studio-tab=\"img-gen\"]');\n          if (tBtn) tBtn.click();\n          const pEl = document.getElementById('imgGenPrompt');\n          if (pEl) pEl.value = 'Epic neon esports mobile shooter gaming YouTube thumbnail, glowing cyber warrior, dramatic lighting, ultra sharp';\n          toast('Gaming thumbnail prompt ready \u2014 tap Generate!');\n        });\n        syncGameHubUI();\n\n        // Backup / Export Memory JSON\n        document.getElementById('exportMemoryBtn').addEventListener('click', () => {\n          const backup = {\n            exportedAt: new Date().toISOString(),\n            memories: state.memories || [],\n            references: state.references || [],\n            tasks: state.tasks || [],\n            notes: state.notes || [],\n            executionLog: state.executionLog || []\n          };\n          const blob = new Blob([JSON.stringify(backup, null, 2)], { type: 'application/json' });\n          const url = URL.createObjectURL(blob);\n          const a = document.createElement('a');\n          a.href = url;\n          a.download = `actleo-memory-backup-${new Date().toISOString().slice(0, 10)}.json`;\n          a.click();\n          setTimeout(() => URL.revokeObjectURL(url), 1000);\n          logExecution('Export Memory Backup', 'completed', `${backup.memories.length} memories`);\n          toast('Memory backup downloaded');\n        });\n\n        // Controlled Autonomous Planner\n        document.getElementById('runAutonomyPlanBtn').addEventListener('click', async () => {\n          const inp = document.getElementById('autonomyObjectiveInput');\n          const out = document.getElementById('autonomyPlanOutput');\n          const obj = (inp?.value || '').trim();\n          if (!obj) { toast('Enter a goal first'); return; }\n          out.classList.remove('hidden');\n          out.textContent = 'Planning controlled execution steps via Gemini...';\n          try {\n            const headers = { 'Content-Type': 'application/json' };\n            if (state.gatewayToken) headers['Authorization'] = `Bearer ${state.gatewayToken}`;\n            const r = await fetch('/api/autonomy/plan', { method: 'POST', headers, body: JSON.stringify({ objective: obj }) });\n            const d = await r.json().catch(() => ({}));\n            if (!r.ok || !d.ok) {\n              out.textContent = `Plan failed: ${d.error || 'HTTP ' + r.status}`;\n              logExecution('Autonomous Plan', 'failed', d.error || String(r.status));\n              return;\n            }\n            const plan = d.plan;\n            out.innerHTML = '';\n            const head = document.createElement('div');\n            head.className = 'text-cyan-200 font-semibold';\n            head.textContent = `Objective: ${plan.objective}`;\n            out.appendChild(head);\n            (plan.steps || []).forEach(st => {\n              const row = document.createElement('div');\n              row.className = 'p-2 rounded-lg bg-slate-900/90 border border-slate-700/60 space-y-1';\n              const badge = st.requiresApproval ? ' [APPROVAL REQUIRED]' : '';\n              row.textContent = `${st.id}. ${st.title}${badge} \u2014 Tool: ${st.tool} | Verify: ${st.verification}`;\n              out.appendChild(row);\n            });\n            const nxt = document.createElement('div');\n            nxt.className = 'text-emerald-300 font-medium pt-1';\n            nxt.textContent = `Next Action: ${plan.nextAction}`;\n            out.appendChild(nxt);\n            logExecution('Autonomous Plan', 'completed', `${(plan.steps || []).length} steps`);\n          } catch (err) {\n            out.textContent = `Error: ${err?.message || 'Gateway unreachable'}`;\n          }\n        });\n\n        // Tasks tab\n        document.getElementById('taskForm').addEventListener('submit', (e) => {\n          e.preventDefault();\n          const inp = document.getElementById('taskInput');\n          if (!inp.value.trim()) return;\n          state.tasks.unshift({ id: 't-' + Date.now(), text: inp.value.trim(), done: false });\n          inp.value = ''; persist(); renderTasksAndOrders();\n        });\n        document.getElementById('tasksList').addEventListener('change', (e) => {\n          const cb = e.target.closest('.chk-t'); if (!cb) return;\n          const t = state.tasks.find(x => x.id === cb.dataset.chkT);\n          if (t) { t.done = cb.checked; persist(); renderTasksAndOrders(); }\n        });\n        document.getElementById('tasksList').addEventListener('click', (e) => {\n          const b = e.target.closest('.del-t'); if (!b) return;\n          state.tasks = state.tasks.filter(x => x.id !== b.dataset.delT); persist(); renderTasksAndOrders();\n        });\n        document.getElementById('speakTasksBtn').addEventListener('click', () => {\n          const p = state.tasks.filter(t => !t.done);\n          speak(p.length ? `You have ${p.length} tasks. ${p.map((x, i) => `${i + 1}: ${x.text}`).join('. ')}` : 'All tasks are completed.');\n        });\n        document.getElementById('biotechRunStepBtn').addEventListener('click', () => {\n          const title = document.getElementById('biotechTitleInput').value.trim();\n          const hyp = document.getElementById('biotechHypInput').value.trim();\n          const stepEl = document.getElementById('biotechStepSelect');\n          const stepNum = Number(stepEl.value) || 1;\n          const stepLabel = stepEl.options[stepEl.selectedIndex]?.text || `Step ${stepNum}`;\n          if (!title) { toast('Enter a project title first'); return; }\n          state.biotechProject = { title, hypothesis: hyp, step: stepNum };\n          persist();\n          renderTasksAndOrders();\n          scanWeb(title);\n          switchView('home');\n          const prompt = `Biotech Project \"${title}\"${hyp ? ' | Hypothesis/Gap: ' + hyp : ''}. Execute ${stepLabel} using peer-reviewed evidence, list key checks/controls, and tell me the exact next digital step.`;\n          handleOrder(prompt, 'Biotech Engine');\n        });\n      }\n\n      let booted = false;\n      function boot() {\n        if (booted) return; booted = true;\n        if (window.lucide) window.lucide.createIcons();\n        syncControls(); renderBrain(); checkGatewayHealth(false); renderVoiceStyleUI(); renderGlowUI(); renderNotes(); renderPlatforms(); renderTasksAndOrders(); initOrbCanvas(); bind();\n        if ('speechSynthesis' in window) { loadVoices(); window.speechSynthesis.onvoiceschanged = loadVoices; }\n        setChatVisible(false);\n        state.poss = computePossibilities(state.lastQuery, '');\n        state.intel = [{ src: 'Europe PMC / PubMed', title: `Peer-reviewed literature for \"${state.lastQuery}\"`, text: 'Enter any biotech or science topic above to scan peer-reviewed papers from Europe PMC and Crossref.', url: `https://pubmed.ncbi.nlm.nih.gov/?term=${encodeURIComponent(state.lastQuery)}` }];\n        renderSearch();\n      }\n      if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);\n      else boot();\n    })();\n  </script>\n  <!-- Approval Gate Modal (Phase 5 \u2014 Explicit Confirmation for Consequential Actions) -->\n  <div id=\"approvalModal\" class=\"fixed inset-0 z-50 hidden items-center justify-center bg-slate-950/80 backdrop-blur-sm p-4\">\n    <div class=\"glass rounded-2xl p-5 w-full max-w-sm space-y-3 border border-amber-400/35\">\n      <div class=\"flex items-center gap-2\">\n        <span class=\"text-amber-300 text-sm font-semibold\">Approval Required</span>\n      </div>\n      <p id=\"approvalModalDesc\" class=\"text-xs text-slate-200 leading-relaxed\">Confirm this action before Actleo executes it.</p>\n      <div class=\"flex justify-end gap-2 pt-1\">\n        <button type=\"button\" id=\"approvalDenyBtn\" class=\"px-3.5 py-1.5 rounded-xl bg-slate-800 text-slate-300 text-xs font-medium hover:text-white cursor-pointer\">Cancel</button>\n        <button type=\"button\" id=\"approvalConfirmBtn\" class=\"px-4 py-1.5 rounded-xl bg-amber-400 text-slate-950 text-xs font-semibold hover:bg-amber-300 cursor-pointer\">Approve</button>\n      </div>\n    </div>\n  </div>\n\n  <script>\n    if ('serviceWorker' in navigator) {\n      window.addEventListener('load', () => {\n        navigator.serviceWorker.register('/sw.js', { scope: '/' }).catch(() => {});\n      });\n    }\n  </script>\n</body>\n</html>\n";
const EMBEDDED_MANIFEST_JSON = "{\n  \"name\": \"Ace \u2014 Personal AI Companion\",\n  \"short_name\": \"Ace\",\n  \"description\": \"Ace personal voice-controlled AI companion with verified scientific research, Gemini + NVIDIA NIM dual engine, and Creative Studio.\",\n  \"start_url\": \"/\",\n  \"scope\": \"/\",\n  \"display\": \"standalone\",\n  \"orientation\": \"portrait\",\n  \"background_color\": \"#050a18\",\n  \"theme_color\": \"#06b6d4\",\n  \"icons\": [\n    {\n      \"src\": \"/icon-192.png\",\n      \"sizes\": \"192x192\",\n      \"type\": \"image/png\",\n      \"purpose\": \"any maskable\"\n    },\n    {\n      \"src\": \"/icon-512.png\",\n      \"sizes\": \"512x512\",\n      \"type\": \"image/png\",\n      \"purpose\": \"any maskable\"\n    }\n  ]\n}";
const EMBEDDED_SW_JS = "const CACHE = 'ace-pwa-v27';\nself.addEventListener('install', (e) => {\n  e.waitUntil(\n    caches.open(CACHE).then((c) => c.addAll(['/', '/manifest.json', '/icon-192.png', '/icon-512.png'])).catch(() => {})\n  );\n  self.skipWaiting();\n});\nself.addEventListener('activate', (e) => {\n  e.waitUntil(\n    caches.keys().then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))\n      .then(() => self.clients.claim())\n  );\n});\nself.addEventListener('fetch', (e) => {\n  if (e.request.method !== 'GET') return;\n  const url = new URL(e.request.url);\n  if (url.origin !== self.location.origin || url.pathname.startsWith('/api/')) return;\n  e.respondWith(\n    fetch(e.request).then((res) => {\n      if (res && res.ok && res.type === 'basic') {\n        const clone = res.clone();\n        caches.open(CACHE).then((c) => c.put(e.request, clone)).catch(() => {});\n      }\n      return res;\n    }).catch(() => caches.match(e.request).then((m) => m || caches.match('/')))\n  );\n});\n";

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname.startsWith('/api/')) {
      return handleApiRequest(request, env, fetch);
    }
    if (request.method === 'GET' || request.method === 'HEAD') {
      if (url.pathname === '/' || url.pathname === '/index.html') {
        return new Response(request.method === 'HEAD' ? null : EMBEDDED_INDEX_HTML, {
          status: 200,
          headers: { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-cache' }
        });
      }
      if (url.pathname === '/manifest.json') {
        return new Response(request.method === 'HEAD' ? null : EMBEDDED_MANIFEST_JSON, {
          status: 200,
          headers: { 'Content-Type': 'application/manifest+json; charset=utf-8', 'Cache-Control': 'no-cache' }
        });
      }
      if (url.pathname === '/sw.js') {
        return new Response(request.method === 'HEAD' ? null : EMBEDDED_SW_JS, {
          status: 200,
          headers: { 'Content-Type': 'application/javascript; charset=utf-8', 'Cache-Control': 'no-cache' }
        });
      }
    }
    if (env?.ASSETS?.fetch) {
      return env.ASSETS.fetch(request);
    }
    return new Response('Not found', { status: 404 });
  }
};
