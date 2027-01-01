// ACE — NVIDIA NIM Fallback Provider (Zero OpenAI Dependencies)

const NVIDIA_URL = 'https://integrate.api.nvidia.com/v1/chat/completions';
const NVIDIA_MODEL = 'meta/llama-3.3-70b-instruct';

export async function callNvidia(env, {
  message,
  history = [],
  systemPrompt = '',
  tier = 'fast',
  maxOutputTokens = 2048
} = {}, fetchFn = fetch) {
  const apiKey = String(env?.NVIDIA_API_KEY || '').trim();
  if (!apiKey) {
    return { ok: false, error: 'NVIDIA_API_KEY is not configured.', errorCategory: 'missing_key', attemptedModels: [] };
  }

  const messages = [];
  if (systemPrompt) messages.push({ role: 'system', content: String(systemPrompt) });
  for (const turn of history || []) {
    if (!turn?.text) continue;
    messages.push({ role: turn.role === 'user' ? 'user' : 'assistant', content: String(turn.text) });
  }
  messages.push({ role: 'user', content: String(message || '') });

  try {
    const res = await fetchFn(NVIDIA_URL, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${apiKey}`
      },
      body: JSON.stringify({
        model: NVIDIA_MODEL,
        messages,
        max_tokens: maxOutputTokens,
        temperature: tier === 'deep' ? 0.35 : 0.7
      })
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const errMsg = data?.error?.message || data?.detail || `HTTP ${res.status}`;
      return {
        ok: false,
        error: errMsg,
        errorCategory: res.status === 429 ? 'rate_limit_429' : 'provider_error',
        attemptedModels: [{ model: NVIDIA_MODEL, status: res.status, error: errMsg }]
      };
    }

    const choice = data?.choices?.[0];
    const text = String(choice?.message?.content || '').trim();
    const u = data?.usage || {};
    return {
      ok: true,
      model: NVIDIA_MODEL,
      text,
      finishReason: choice?.finish_reason || 'stop',
      usage: {
        promptTokens: Number(u.prompt_tokens) || 0,
        outputTokens: Number(u.completion_tokens) || 0,
        totalTokens: Number(u.total_tokens) || 0
      },
      attemptedModels: []
    };
  } catch (err) {
    return {
      ok: false,
      error: err?.message || 'NVIDIA network error',
      errorCategory: 'network_error',
      attemptedModels: [{ model: NVIDIA_MODEL, status: 0, error: err?.message || 'network' }]
    };
  }
}
