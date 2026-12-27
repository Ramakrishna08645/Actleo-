// Ace Master Brain — Modular NVIDIA NIM Client (build.nvidia.com Free Serverless API)
// - Plain fetch() against https://integrate.api.nvidia.com/v1/chat/completions (zero third-party SDKs)
// - Supports adaptive model tiering ('fast' vs 'deep') with cross-model failover
// - Tracks finish_reason and runs detectOutputCompleteness for truncation monitoring & continuation
// - Strict timeout budgeting, secret redaction, and accurate error categorization

import { detectOutputCompleteness, sanitizeErrorText } from './gemini.js';

const NVIDIA_BASE_URL = 'https://integrate.api.nvidia.com/v1/chat/completions';
const NVIDIA_PRIMARY_TIMEOUT_MS = 22000;
const NVIDIA_FALLBACK_TIMEOUT_MS = 14000;

async function fetchWithTimeout(url, options, timeoutMs, fetchFn = fetch) {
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
      const r = await fetchWithTimeout(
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
