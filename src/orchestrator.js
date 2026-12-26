// Actleo Phase 2 — Dual-AI Independent Orchestrator & Synthesis Reviewer
// Runs Google Gemini and OpenAI independently in parallel on the exact same prompt & context,
// then runs a separate Review & Synthesis stage to compare reasoning, flag disagreements,
// surface uncertainty, and never equate model agreement with scientific truth.

const DUAL_GROUNDING_ADDENDUM = [
  'EPISTEMIC & RESEARCH INTEGRITY RULES:',
  '1. Explicitly distinguish: (a) Verified/retrieved evidence, (b) AI-generated interpretation, (c) Hypothesis, and (d) Unknown/unverified information.',
  '2. Never invent citations, DOIs, paper titles, authors, page numbers, or experimental results.',
  '3. State key assumptions, uncertainty, and missing evidence honestly.',
  '4. Never treat Wikipedia or unverified social media posts as sufficient scientific proof.'
].join(' ');

function buildReviewPrompt(userMessage, geminiDraft, openaiDraft) {
  return [
    'You are the independent Review & Synthesis stage for Actleo.',
    'Two independent AI models (Model A: Google Gemini, Model B: OpenAI) answered the same user request.',
    'Your job:',
    '1. Compare both answers for factual consistency, methodological rigor, and reasoning quality.',
    '2. Remember: Agreement between two AI models does NOT prove a claim is scientifically true.',
    '3. If the models disagree on any substantive point, clearly explain the disagreement and why.',
    '4. Separate retrieved/established facts from AI interpretation, hypotheses, and unresolved uncertainty.',
    '5. Never invent citations, DOIs, or study results not already verified.',
    '6. Produce ONE clear, helpful, honest final answer in the user\'s preferred language/style.',
    'Return ONLY valid JSON with these exact keys:',
    '{"agreementStatus":"agree"|"partial_disagreement"|"disagree","disagreements":["..."],"uncertainties":["..."],"finalReply":"..."}',
    '',
    `USER REQUEST:\n${userMessage}`,
    '',
    `MODEL A (Google Gemini) INDEPENDENT ANSWER:\n${geminiDraft.slice(0, 3500)}`,
    '',
    `MODEL B (OpenAI) INDEPENDENT ANSWER:\n${openaiDraft.slice(0, 3500)}`
  ].join('\n');
}

function parseReviewJson(rawText) {
  const s = String(rawText || '').trim();
  const fenced = s.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const candidate = fenced ? fenced[1].trim() : s;
  const start = candidate.indexOf('{');
  const end = candidate.lastIndexOf('}');
  if (start === -1 || end === -1 || end <= start) return null;
  try {
    const obj = JSON.parse(candidate.slice(start, end + 1));
    if (typeof obj?.finalReply === 'string' && obj.finalReply.trim()) {
      return {
        agreementStatus: ['agree', 'partial_disagreement', 'disagree'].includes(obj.agreementStatus)
          ? obj.agreementStatus
          : 'partial_disagreement',
        disagreements: Array.isArray(obj.disagreements) ? obj.disagreements.map(String).filter(Boolean).slice(0, 5) : [],
        uncertainties: Array.isArray(obj.uncertainties) ? obj.uncertainties.map(String).filter(Boolean).slice(0, 5) : [],
        finalReply: obj.finalReply.trim()
      };
    }
  } catch (_) {}
  return null;
}

export async function runDualOrchestration({
  env,
  message,
  history,
  systemPrompt,
  image,
  mode = 'dual',
  callGemini,
  callOpenAI,
  fetchFn = fetch
}) {
  const groundedSystem = [systemPrompt, DUAL_GROUNDING_ADDENDUM].filter(Boolean).join('\n\n');
  const payload = { message, history, systemPrompt: groundedSystem, image };

  // Single-provider explicit override (e.g., for testing or single-provider mode)
  if (mode === 'gemini') {
    const g = await callGemini(env, payload, fetchFn);
    if (g.ok) {
      return {
        ok: true,
        modeUsed: 'single-gemini',
        providerUsed: 'gemini',
        modelUsed: g.model,
        reply: g.text,
        agreementStatus: 'single_provider',
        disagreements: [],
        uncertainties: [],
        warnings: ['Single-provider mode (Gemini only); independent second opinion was not requested.'],
        providerErrors: {}
      };
    }
    return { ok: false, error: 'Gemini provider failed.', providerErrors: { gemini: g.error } };
  }

  if (mode === 'openai') {
    const o = await callOpenAI(env, payload, fetchFn);
    if (o.ok) {
      return {
        ok: true,
        modeUsed: 'single-openai',
        providerUsed: 'openai',
        modelUsed: o.model,
        reply: o.text,
        agreementStatus: 'single_provider',
        disagreements: [],
        uncertainties: [],
        warnings: ['Single-provider mode (OpenAI only); independent second opinion was not requested.'],
        providerErrors: {}
      };
    }
    return { ok: false, error: 'OpenAI provider failed.', providerErrors: { openai: o.error } };
  }

  // Dual-AI Independent Parallel Execution (Default)
  const [gemRes, oaRes] = await Promise.all([
    callGemini(env, payload, fetchFn),
    callOpenAI(env, payload, fetchFn)
  ]);

  const providerErrors = {};
  const warnings = [];
  if (!gemRes.ok) providerErrors.gemini = gemRes.error;
  if (!oaRes.ok) providerErrors.openai = oaRes.error;

  // Case 1: Both failed
  if (!gemRes.ok && !oaRes.ok) {
    return {
      ok: false,
      error: 'Both AI providers (Gemini and OpenAI) failed.',
      providerErrors
    };
  }

  // Case 2: Only one succeeded — report failure honestly with warning
  if (gemRes.ok && !oaRes.ok) {
    warnings.push(`Secondary provider (OpenAI) failed (${oaRes.error}). Returning Google Gemini's answer without independent second-model review.`);
    return {
      ok: true,
      modeUsed: 'fallback-gemini',
      providerUsed: 'gemini',
      modelUsed: gemRes.model,
      reply: gemRes.text,
      agreementStatus: 'single_provider_fallback',
      disagreements: [],
      uncertainties: ['Independent secondary provider (OpenAI) was unavailable for cross-review.'],
      warnings,
      providerErrors,
      independentAnswers: { gemini: { model: gemRes.model, text: gemRes.text } }
    };
  }

  if (!gemRes.ok && oaRes.ok) {
    warnings.push(`Primary provider (Gemini) failed (${gemRes.error}). Returning OpenAI's answer without independent Gemini review.`);
    return {
      ok: true,
      modeUsed: 'fallback-openai',
      providerUsed: 'openai',
      modelUsed: oaRes.model,
      reply: oaRes.text,
      agreementStatus: 'single_provider_fallback',
      disagreements: [],
      uncertainties: ['Primary provider (Google Gemini) was unavailable for cross-review.'],
      warnings,
      providerErrors,
      independentAnswers: { openai: { model: oaRes.model, text: oaRes.text } }
    };
  }

  // Case 3: Both succeeded — run separate Review & Synthesis stage
  const reviewPrompt = buildReviewPrompt(message, gemRes.text, oaRes.text);
  let reviewRes = await callGemini(env, {
    message: reviewPrompt,
    history: [],
    systemPrompt: 'You are a strict, neutral scientific and technical synthesis reviewer. Output valid JSON only.',
    image: null
  }, fetchFn);

  if (!reviewRes.ok) {
    reviewRes = await callOpenAI(env, {
      message: reviewPrompt,
      history: [],
      systemPrompt: 'You are a strict, neutral scientific and technical synthesis reviewer. Output valid JSON only.',
      image: null
    }, fetchFn);
  }

  const parsed = reviewRes.ok ? parseReviewJson(reviewRes.text) : null;
  if (parsed) {
    return {
      ok: true,
      modeUsed: 'dual-synthesized',
      providerUsed: 'gemini+openai',
      modelUsed: `${gemRes.model} + ${oaRes.model} (reviewed by ${reviewRes.model})`,
      reply: parsed.finalReply,
      agreementStatus: parsed.agreementStatus,
      disagreements: parsed.disagreements,
      uncertainties: parsed.uncertainties,
      warnings,
      providerErrors,
      independentAnswers: {
        gemini: { model: gemRes.model, text: gemRes.text },
        openai: { model: oaRes.model, text: oaRes.text }
      }
    };
  }

  // If the review stage itself failed or returned non-JSON, report both answers transparently
  warnings.push('Review/synthesis stage could not parse structured comparison; presenting both independent answers directly.');
  return {
    ok: true,
    modeUsed: 'dual-raw',
    providerUsed: 'gemini+openai',
    modelUsed: `${gemRes.model} + ${oaRes.model}`,
    reply: `Google Gemini (${gemRes.model}):\n${gemRes.text}\n\nOpenAI (${oaRes.model}):\n${oaRes.text}`,
    agreementStatus: 'unreviewed',
    disagreements: [],
    uncertainties: ['Synthesis review unavailable; inspect both independent answers above.'],
    warnings,
    providerErrors,
    independentAnswers: {
      gemini: { model: gemRes.model, text: gemRes.text },
      openai: { model: oaRes.model, text: oaRes.text }
    }
  };
}
