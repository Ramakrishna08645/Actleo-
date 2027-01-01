// ACE — Free Image Generation via Cloudflare Workers AI ($0)

const DEFAULT_MODEL = '@cf/black-forest-labs/flux-1-schnell';

export async function generateFreeImage(env, { prompt, steps = 4 } = {}) {
  const cleanPrompt = String(prompt || '').trim().slice(0, 1000);
  if (!cleanPrompt) return { ok: false, status: 400, error: 'Prompt is required.' };
  if (!env?.AI || typeof env.AI.run !== 'function') {
    return { ok: false, status: 503, error: 'Cloudflare Workers AI binding (AI) is not configured.' };
  }
  try {
    const result = await env.AI.run(DEFAULT_MODEL, { prompt: cleanPrompt, num_steps: Math.min(8, Math.max(1, Number(steps) || 4)) });
    if (result?.image) {
      return { ok: true, model: DEFAULT_MODEL, mime: 'image/png', base64: result.image };
    }
    return { ok: false, status: 502, error: 'Workers AI did not return an image.' };
  } catch (err) {
    return { ok: false, status: 502, error: err?.message || 'Image generation failed.' };
  }
}
