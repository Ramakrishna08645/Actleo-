// Actleo Master Brain — Modular Google Gemini Client (Sole External AI Provider)
// - Supports adaptive model tiering ('fast' vs 'deep') via ListModels discovery
// - Supports multimodal inputs (images & PDFs via inline_data)
// - Supports Gemini text embeddings for semantic memory retrieval
// - Enforces strict timeouts, secret redaction, and token usage accounting

export const PROVIDER_TIMEOUT_MS = 24000;

export function sanitizeErrorText(msg, env) {
  let out = String(msg || 'Gemini request failed');
  for (const secret of [env?.GEMINI_API_KEY, env?.ACTLEO_ACCESS_TOKEN]) {
    if (secret && typeof secret === 'string' && secret.length > 4) {
      out = out.split(secret).join('[REDACTED]');
    }
  }
  return out.slice(0, 260);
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

async function resolveModelCandidates(apiKey, tier = 'fast', fetchFn = fetch) {
  const defaults = tier === 'deep'
    ? ['gemini-3.5-flash', 'gemini-2.5-pro', 'gemini-3.5-flash-lite', 'gemini-2.5-flash']
    : ['gemini-3.5-flash-lite', 'gemini-3.5-flash', 'gemini-2.5-flash-lite', 'gemini-2.5-flash'];

  try {
    const lr = await fetchWithTimeout(
      `https://generativelanguage.googleapis.com/v1beta/models?key=${encodeURIComponent(apiKey)}`,
      { method: 'GET' },
      8000,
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
          ...found.filter(n => /3\.5-flash(?!-lite)/i.test(n)),
          ...found.filter(n => /pro/i.test(n)),
          ...found.filter(n => /flash(?!-lite)/i.test(n)),
          ...found.filter(n => /flash-lite/i.test(n))
        ]
      : [
          ...found.filter(n => /3\.5-flash-lite/i.test(n)),
          ...found.filter(n => /flash-lite/i.test(n) && !/3\.5-flash-lite/i.test(n)),
          ...found.filter(n => /flash(?!-lite)/i.test(n)),
          ...found.filter(n => !/flash/i.test(n))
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
  temperature = null
}, fetchFn = fetch) {
  const apiKey = String(env?.GEMINI_API_KEY || '').trim();
  if (!apiKey) {
    return { ok: false, error: 'Gemini secret (GEMINI_API_KEY) is not configured on the server.' };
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
  let firstError = '';

  for (const model of models) {
    try {
      const body = {
        ...(systemPrompt ? { system_instruction: { parts: [{ text: systemPrompt }] } } : {}),
        contents,
        ...(typeof temperature === 'number' ? { generationConfig: { temperature } } : {})
      };
      const r = await fetchWithTimeout(
        `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent?key=${encodeURIComponent(apiKey)}`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body)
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
      if (text) {
        return {
          ok: true,
          provider: 'gemini',
          tier,
          model,
          text,
          usage: {
            promptTokens: data?.usageMetadata?.promptTokenCount ?? null,
            outputTokens: data?.usageMetadata?.candidatesTokenCount ?? null,
            totalTokens: data?.usageMetadata?.totalTokenCount ?? null
          }
        };
      }
      if (!firstError) firstError = `${model}: empty response`;
    } catch (err) {
      const msg = err?.name === 'AbortError' ? 'Request timed out' : sanitizeErrorText(err?.message, env);
      if (!firstError) firstError = `${model}: ${msg}`;
    }
  }

  return { ok: false, error: firstError || 'Gemini request failed.' };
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
