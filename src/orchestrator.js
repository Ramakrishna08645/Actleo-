// ACE — Central Orchestrator (THINK -> PLAN -> EXECUTE -> VERIFY -> COMPLETE)

import { selectAgent } from './agents.js';
import { searchPeerReviewedLiterature } from './research.js';
import { listMemories } from './memory.js';

export async function runBrainOrchestration({
  env,
  message,
  history = [],
  systemPrompt = '',
  image = null,
  attachment = null,
  tier = 'fast',
  autoResearch = true,
  userId = 'owner',
  callGeminiFn,
  fetchFn = fetch
}) {
  const agent = selectAgent(message);
  let contextBlock = '';
  let researchSources = [];

  // 1. Recall relevant tenant memories
  try {
    const memRes = await listMemories(env, { query: message, topK: 5, userId }, fetchFn);
    if (memRes?.ok && memRes.items?.length) {
      contextBlock += '\n[Relevant Memory]\n' + memRes.items.map(m => `- (${m.category}) ${m.content}`).join('\n');
    }
  } catch (_) {}

  // 2. Optional peer-reviewed research for scientific queries
  if (autoResearch && agent.id === 'research') {
    const lit = await searchPeerReviewedLiterature(message, fetchFn);
    if (lit?.ok && lit.sources?.length) {
      researchSources = lit.sources;
      contextBlock += '\n[Peer-Reviewed Sources]\n' + lit.sources.map((s, i) => `[${i + 1}] ${s.title} (${s.year}) ${s.url}`).join('\n');
    }
  }

  const finalSystem = [agent.systemPrompt, systemPrompt, contextBlock].filter(Boolean).join('\n\n');

  // 3. Execute via routed AI provider
  const aiRes = await callGeminiFn(env, {
    message,
    history,
    systemPrompt: finalSystem,
    image,
    attachment,
    tier
  }, fetchFn);

  if (!aiRes?.ok) {
    return { ok: false, domain: agent.id, error: aiRes?.error || 'AI provider failed.' };
  }

  return {
    ok: true,
    domain: agent.id,
    agentName: agent.name,
    reply: aiRes.text,
    modelUsed: aiRes.model,
    providerUsed: aiRes.providerUsed || 'gemini',
    fallbackUsed: Boolean(aiRes.fallbackUsed),
    usage: aiRes.usage || null,
    sources: researchSources,
    finishReason: aiRes.finishReason || 'STOP'
  };
}

export async function continueBrainResponse({
  env,
  continuationContext = '',
  systemPrompt = '',
  tier = 'deep',
  callGeminiFn,
  fetchFn = fetch
}) {
  const aiRes = await callGeminiFn(env, {
    message: `Continue cleanly from where you left off without repeating earlier text:\n\n${String(continuationContext || '').slice(-3000)}`,
    systemPrompt,
    tier
  }, fetchFn);

  if (!aiRes?.ok) return { ok: false, status: 502, error: aiRes?.error || 'Continuation failed.' };
  return { ok: true, reply: aiRes.text, modelUsed: aiRes.model, completionStatus: aiRes.finishReason || 'STOP' };
}

export async function generateAutonomousPlan({ env, objective, context = '', callGeminiFn, fetchFn = fetch }) {
  const cleanObj = String(objective || '').trim();
  if (!cleanObj) return { ok: false, status: 400, error: 'objective is required.' };
  const prompt = `Create a concise, numbered execution plan (max 6 steps) with verification criteria for:\nObjective: ${cleanObj}\nContext: ${String(context || '').slice(0, 1000)}`;
  const aiRes = await callGeminiFn(env, { message: prompt, tier: 'deep' }, fetchFn);
  if (!aiRes?.ok) return { ok: false, status: 502, error: aiRes?.error || 'Plan generation failed.' };
  return { ok: true, objective: cleanObj, plan: aiRes.text, modelUsed: aiRes.model };
}
