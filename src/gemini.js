// ACE — Google Gemini Provider (Primary AI + Embeddings)

const GEMINI_BASE = 'https://generativelanguage.googleapis.com/v1beta/models';
const FAST_MODELS = ['gemini-2.5-flash', 'gemini-2.0-flash'];
const DEEP_MODELS = ['gemini-2.5-pro', 'gemini-2.5-flash'];
const EMBED_MODEL = 'text-embedding-004';

export function sanitizeErrorText(text, env) {
  let out = String(text || 'Unknown error');
  const keys = [env?.GEMINI_API_KEY, env?.NVIDIA_API_KEY, env?.ACTLEO_ACCESS_TOKEN, env?.ACE_ACCESS_TOKEN].filter(Boolean);
  for (const k of keys) {
    if (k && out.includes(k)) out = out.split(k).join('[REDACTED]');
  }
  return out.slice(0, 400);
}

export async function callGemini(env, {
  message,
  history = [],
  systemPrompt = '',
  image = null,
  attachment = null,
  tier = 'fast',
  maxOutputTokens = 2048
} = {}, fetchFn = fetch) {
  const apiKey = String(env?.GEMINI_API_KEY || '').trim();
  if (!apiKey) {
    return { ok: false, error: 'GEMINI_API_KEY is not configured.', errorCategory: 'missing_key', attemptedModels: [] };
  }

  const models = tier === 'deep' ? DEEP_MODELS : FAST_MODELS;
  const contents = [];

  for (const turn of history || []) {
    if (!turn?.text) continue;
    contents.push({
      role: turn.role === 'user' ? 'user' : 'model',
      parts: [{ text: String(turn.text) }]
    });
  }

  const userParts = [];
  if (message) userParts.push({ text: String(message) });
  if (image?.base64) {
    userParts.push({ inline_data: { mime_type: image.mime || 'image/jpeg', data: image.base64 } });
  }
  if (attachment?.base64) {
    userParts.push({ inline_data: { mime_type: attachment.mime || 'application/pdf', data: attachment.base64 } });
  }
  contents.push({ role: 'user', parts: userParts });

  const body = {
    contents,
    generationConfig: {
      maxOutputTokens,
      temperature: tier === 'deep' ? 0.4 : 0.7
    }
  };
  if (systemPrompt) {
    body.systemInstruction = { parts: [{ text: String(systemPrompt) }] };
  }

  const attemptedModels = [];
  let lastError = 'Gemini request failed.';
  let lastCategory = 'provider_error';

  for (const model of models) {
    const url = `${GEMINI_BASE}/${model}:generateContent?key=${encodeURIComponent(apiKey)}`;
    try {
      const res = await fetchFn(url, {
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
      const finishReason = candidate?.finishReason || 'STOP';
      const usageMeta = data?.usageMetadata || {};

      return {
        ok: true,
        model,
        text,
        finishReason,
        usage: {
          promptTokens: Number(usageMeta.promptTokenCount) || 0,
          outputTokens: Number(usageMeta.candidatesTokenCount) || 0,
          totalTokens: Number(usageMeta.totalTokenCount) || 0
        },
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

export async function embedText(env, text, fetchFn = fetch) {
  const apiKey = String(env?.GEMINI_API_KEY || '').trim();
  const clean = String(text || '').trim().slice(0, 2000);
  if (!apiKey || !clean) return null;
  try {
    const url = `${GEMINI_BASE}/${EMBED_MODEL}:embedContent?key=${encodeURIComponent(apiKey)}`;
    const res = await fetchFn(url, {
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
