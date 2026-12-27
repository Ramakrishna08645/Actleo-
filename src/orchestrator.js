// Actleo Phases 2–9 — Central Intelligence Orchestrator (v3 Evidence-Verified & Continuation-Safe)
// - Scientific query planning + 4-DB verified retrieval with honest toolExecutionLog
// - Deterministic citation/DOI/PMID audit blocking fabricated references
// - Non-truncating structured claim-support verification using full abstracts & full-text excerpts
// - Output completeness monitoring (never labels truncated responses as complete)
// - Stateful non-repeating continuation preserving full researchContext

import { AGENT_REGISTRY, classifyTask, buildAgentSystemPrompt } from './agents.js';
import { searchPeerReviewedLiterature } from './research.js';
import { listMemories, hasD1 } from './memory.js';
import { detectOutputCompleteness } from './gemini.js';
import { callNvidia } from './nvidia.js';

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
