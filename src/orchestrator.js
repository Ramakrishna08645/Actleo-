// Actleo Phases 2–9 — Central Intelligence Orchestrator (Gemini-Only)
// Coordinates the 12 specialized Gemini internal agent workflows:
// - Minimal-call complexity routing (1 fast call for trivial chat; auto-research + verification for complex/scientific tasks)
// - Integrates Europe PMC, PubMed, Crossref, and OpenAlex for verified scientific evidence
// - Integrates D1 semantic memory retrieval when bound
// - Runs a Verification & Critical Thinking audit pass on deep/high-complexity queries
// - Builds approval-gated autonomous execution plans

import { AGENT_REGISTRY, classifyTask, buildAgentSystemPrompt } from './agents.js';
import { searchPeerReviewedLiterature } from './research.js';
import { listMemories, hasD1 } from './memory.js';

function buildVerificationPrompt(userMessage, draftReply, researchSources = []) {
  const sourceLines = researchSources.length
    ? researchSources.map((s, i) => `[${i + 1}] ${s.title} (${s.year}) DOI:${s.doi || 'none'} PMID:${s.pmid || 'none'}`).join('\n')
    : 'No external peer-reviewed sources were retrieved for this query.';

  return [
    'You are ACTLEO\'s Critical Thinking & Verification Agent.',
    'Audit the draft answer below for:',
    '1. Unverified or fabricated citations, DOIs, PMIDs, or experimental numbers not present in RETRIEVED SOURCES.',
    '2. Hidden flaws, contradictions, mathematical/unit errors, or blind agreement with a flawed user premise.',
    '3. Clear separation between verified evidence, AI interpretation, hypothesis, and unknown information.',
    'Do NOT expose private chain-of-thought. Return ONLY valid JSON with these exact keys:',
    '{"verified":true|false,"criticalChecks":["..."],"uncertainties":["..."],"refinedReply":"..."}',
    '',
    `USER REQUEST:\n${userMessage.slice(0, 2000)}`,
    '',
    `RETRIEVED SOURCES:\n${sourceLines}`,
    '',
    `DRAFT ANSWER:\n${draftReply.slice(0, 4000)}`
  ].join('\n');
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

export async function runBrainOrchestration({
  env,
  message,
  history = [],
  systemPrompt = '',
  image = null,
  attachment = null,
  tier = 'fast',
  autoResearch = true,
  callGeminiFn,
  fetchFn = fetch
}) {
  const classification = classifyTask(message, {
    hasImage: Boolean(image),
    hasAttachment: Boolean(attachment),
    requestedTier: tier
  });

  // 1. Knowledge Retrieval + Scientific Research (in parallel when needed, zero wasted calls on trivial chat)
  let researchSources = [];
  let memoryItems = [];
  const parallelTasks = [];

  if (autoResearch && classification.needsResearch) {
    parallelTasks.push(
      searchPeerReviewedLiterature(message, fetchFn)
        .then(r => { if (r?.ok && Array.isArray(r.sources)) researchSources = r.sources; })
        .catch(() => {})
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
  const fullSystemPrompt = buildAgentSystemPrompt(classification, systemPrompt, researchSources, memoryItems);
  const primary = await callGeminiFn(
    env,
    {
      message,
      history,
      systemPrompt: fullSystemPrompt,
      image,
      attachment,
      tier: classification.tier
    },
    fetchFn
  );

  if (!primary.ok) {
    return {
      ok: false,
      error: 'Gemini provider request failed.',
      providerErrors: { gemini: primary.error }
    };
  }

  let finalReply = primary.text;
  let criticalChecks = [];
  let uncertainties = [];
  let verificationRan = false;
  let totalCalls = 1;

  // 3. Optional Critical Thinking & Verification Pass (only for high-complexity / deep tasks to avoid wasted calls)
  if (classification.needsVerification && primary.text.length > 20) {
    const verifyRes = await callGeminiFn(
      env,
      {
        message: buildVerificationPrompt(message, primary.text, researchSources),
        history: [],
        systemPrompt: 'You are a strict scientific, logical, and engineering verifier. Output valid JSON only.',
        tier: 'fast',
        temperature: 0.1
      },
      fetchFn
    );
    totalCalls += 1;
    if (verifyRes.ok) {
      const parsed = parseJsonObject(verifyRes.text);
      if (parsed && typeof parsed.refinedReply === 'string' && parsed.refinedReply.trim()) {
        finalReply = parsed.refinedReply.trim();
        criticalChecks = Array.isArray(parsed.criticalChecks) ? parsed.criticalChecks.map(String).filter(Boolean).slice(0, 4) : [];
        uncertainties = Array.isArray(parsed.uncertainties) ? parsed.uncertainties.map(String).filter(Boolean).slice(0, 4) : [];
        verificationRan = true;
      }
    }
  }

  return {
    ok: true,
    architecture: 'actleo-gemini-brain-v2',
    providerUsed: 'gemini',
    modelUsed: primary.model,
    tierUsed: classification.tier,
    domain: classification.domain,
    complexity: classification.complexity,
    agentsUsed: classification.agents.map(id => AGENT_REGISTRY[id]?.name || id),
    geminiCallsUsed: totalCalls,
    verificationRan,
    reply: finalReply,
    criticalChecks,
    uncertainties,
    retrievedSources: researchSources.map(s => ({
      database: s.database,
      title: s.title,
      year: s.year,
      doi: s.doi,
      pmid: s.pmid,
      url: s.url
    })),
    retrievedMemoryCount: memoryItems.length,
    usage: primary.usage || null,
    warnings: [],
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
      temperature: 0.2
    },
    fetchFn
  );

  if (!res.ok) {
    return { ok: false, status: 502, error: res.error };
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

  // Enforce mandatory approval safety gate on any risky keyword even if model forgot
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
