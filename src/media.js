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
