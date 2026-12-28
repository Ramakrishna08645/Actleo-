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

async function fetchWithTimeout(url, options, timeoutMs = PROVIDER_TIMEOUT_MS, fetchFn = fetch) {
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

const DEPRECATED_GEMINI_RE = /^gemini-(1\.|2\.0|2\.5-flash$|2\.5-pro$|3\.5-flash$|3\.7-flash$)/i;

async function resolveModelCandidates(apiKey, tier = 'fast', fetchFn = fetch) {
  // Prioritize active Free-Tier-compatible Gemini 3.5+ / 3.8 models (gemini-2.5-flash is deprecated for new users)
  const defaults = tier === 'deep'
    ? ['gemini-3.5-flash-lite', 'gemini-3.8-flash', 'gemini-3.6-flash', 'gemini-3.1-flash-lite', 'gemini-3-flash-preview']
    : ['gemini-3.5-flash-lite', 'gemini-3.1-flash-lite', 'gemini-3.8-flash', 'gemini-3.6-flash'];

  try {
    const lr = await fetchWithTimeout(
      `https://generativelanguage.googleapis.com/v1beta/models?key=${encodeURIComponent(apiKey)}`,
      { method: 'GET' },
      5000,
      fetchFn
    );
    if (!lr.ok) return defaults;
    const ld = await lr.json().catch(() => ({}));
    const found = (ld.models || [])
      .filter(m => Array.isArray(m.supportedGenerationMethods) && m.supportedGenerationMethods.includes('generateContent'))
      .map(m => String(m.name || '').replace(/^models\//, ''))
      .filter(n => /^gemini-/i.test(n) && !DEPRECATED_GEMINI_RE.test(n) && !/embedding|imagen|veo|tts|audio|robotics|computer-use|live|transcribe|decision/i.test(n));

    if (!found.length) return defaults;

    const prioritized = tier === 'deep'
      ? [
          ...found.filter(n => /^gemini-3\.5-flash-lite$/i.test(n)),
          ...found.filter(n => /^gemini-3\.8-flash$/i.test(n)),
          ...found.filter(n => /^gemini-3\.6-flash$/i.test(n)),
          ...found.filter(n => /^gemini-3\.1-flash-lite$/i.test(n)),
          ...found.filter(n => /flash-lite/i.test(n)),
          ...found.filter(n => /flash(?!-lite)/i.test(n))
        ]
      : [
          ...found.filter(n => /^gemini-3\.5-flash-lite$/i.test(n)),
          ...found.filter(n => /^gemini-3\.1-flash-lite$/i.test(n)),
          ...found.filter(n => /^gemini-3\.8-flash$/i.test(n)),
          ...found.filter(n => /flash-lite/i.test(n)),
          ...found.filter(n => /flash(?!-lite)/i.test(n))
        ];

    return [...new Set([...prioritized, ...defaults])].slice(0, 5);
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
      const r = await fetchWithTimeout(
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
        if (!firstError || (r.status !== 404 && /\(404\)|not found|no longer available/i.test(firstError))) {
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
      const r = await fetchWithTimeout(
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
