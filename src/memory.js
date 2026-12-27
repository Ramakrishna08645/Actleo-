// Actleo Phase 5 — Persistent Semantic Memory Architecture
// Supports Cloudflare D1 (env.ACTLEO_DB) with 10 structured memory categories,
// versioning, duplicate detection, Gemini embeddings + cosine similarity semantic search,
// hybrid keyword fallback, correction, and deletion.
// Gracefully degrades to client-side localStorage when D1 is not yet bound.

import { embedText } from './gemini.js';

export const MEMORY_CATEGORIES = [
  'short_term',
  'long_term',
  'semantic',
  'episodic',
  'preferences',
  'project',
  'research',
  'knowledge',
  'tasks',
  'feedback'
];

function tokenize(text) {
  return String(text || '')
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter(w => w.length > 2);
}

export function cosineSimilarity(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length || !a.length) return 0;
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 0 ? dot / denom : 0;
}

export function keywordScore(query, text) {
  const qToks = new Set(tokenize(query));
  if (!qToks.size) return 0;
  const tToks = tokenize(text);
  if (!tToks.length) return 0;
  let overlap = 0;
  for (const t of tToks) if (qToks.has(t)) overlap++;
  return overlap / Math.sqrt(tToks.length + 1);
}

export function rankMemoriesHybrid(items, query, queryEmbedding = null, topK = 6) {
  const scored = (items || []).map((item, idx) => {
    const kw = keywordScore(query, `${item.category || ''} ${item.content || ''} ${item.tags || ''}`);
    let embVec = null;
    if (Array.isArray(item.embedding)) embVec = item.embedding;
    else if (typeof item.embedding === 'string' && item.embedding.startsWith('[')) {
      try { embVec = JSON.parse(item.embedding); } catch (_) {}
    }
    const sem = (queryEmbedding && embVec) ? Math.max(0, cosineSimilarity(queryEmbedding, embVec)) : 0;
    const recency = 1 / (idx + 1);
    const score = (sem * 0.65) + (kw * 0.30) + (recency * 0.05);
    return { ...item, score };
  });

  return scored
    .filter(x => x.score > 0.05 || !String(query || '').trim())
    .sort((a, b) => b.score - a.score)
    .slice(0, topK)
    .map(({ embedding, ...clean }) => clean);
}

export function isDuplicateContent(existingItems, newContent) {
  const norm = String(newContent || '').toLowerCase().replace(/\s+/g, ' ').trim();
  if (!norm) return null;
  for (const item of existingItems || []) {
    const prev = String(item.content || '').toLowerCase().replace(/\s+/g, ' ').trim();
    if (prev === norm) return item;
    // Near-duplicate check (>= 88% token Jaccard overlap)
    const a = new Set(tokenize(prev));
    const b = new Set(tokenize(norm));
    if (a.size >= 4 && b.size >= 4) {
      let inter = 0;
      for (const t of a) if (b.has(t)) inter++;
      const union = a.size + b.size - inter;
      if (union > 0 && (inter / union) >= 0.88) return item;
    }
  }
  return null;
}

export function hasD1(env) {
  return Boolean(env?.ACTLEO_DB && typeof env.ACTLEO_DB.prepare === 'function');
}

export async function listMemories(env, { category = '', query = '', topK = 10 } = {}, fetchFn = fetch) {
  if (!hasD1(env)) {
    return { ok: true, storageMode: 'client_local', items: [], note: 'Cloudflare D1 (ACTLEO_DB) not bound yet; using browser localStorage.' };
  }
  const stmt = category && MEMORY_CATEGORIES.includes(category)
    ? env.ACTLEO_DB.prepare('SELECT id, category, content, tags, version, embedding, created_at, updated_at FROM memories WHERE deleted = 0 AND category = ? ORDER BY updated_at DESC LIMIT 200').bind(category)
    : env.ACTLEO_DB.prepare('SELECT id, category, content, tags, version, embedding, created_at, updated_at FROM memories WHERE deleted = 0 ORDER BY updated_at DESC LIMIT 200');
  const res = await stmt.all();
  const rows = res?.results || [];
  if (!query) {
    return {
      ok: true,
      storageMode: 'd1',
      items: rows.slice(0, topK).map(({ embedding, ...clean }) => clean)
    };
  }
  const qEmb = await embedText(env, query, fetchFn);
  const ranked = rankMemoriesHybrid(rows, query, qEmb, topK);
  return { ok: true, storageMode: 'd1', semanticUsed: Boolean(qEmb), items: ranked };
}

export async function saveMemory(env, { category = 'knowledge', content, tags = '' }, fetchFn = fetch) {
  const cleanContent = String(content || '').trim().slice(0, 2000);
  if (!cleanContent) return { ok: false, status: 400, error: 'Memory content is required.' };
  const cleanCat = MEMORY_CATEGORIES.includes(category) ? category : 'knowledge';
  const cleanTags = String(tags || '').trim().slice(0, 200);

  if (!hasD1(env)) {
    return {
      ok: true,
      storageMode: 'client_local',
      saved: false,
      note: 'D1 not bound; save locally in browser storage.'
    };
  }

  const existingRes = await env.ACTLEO_DB.prepare(
    'SELECT id, category, content, version FROM memories WHERE deleted = 0 AND category = ? ORDER BY updated_at DESC LIMIT 100'
  ).bind(cleanCat).all();
  const dup = isDuplicateContent(existingRes?.results || [], cleanContent);
  const now = new Date().toISOString();
  const emb = await embedText(env, cleanContent, fetchFn);
  const embJson = emb ? JSON.stringify(emb) : null;

  if (dup) {
    const nextVer = (Number(dup.version) || 1) + 1;
    await env.ACTLEO_DB.prepare(
      'UPDATE memories SET content = ?, tags = ?, version = ?, embedding = ?, updated_at = ? WHERE id = ?'
    ).bind(cleanContent, cleanTags, nextVer, embJson, now, dup.id).run();
    return { ok: true, storageMode: 'd1', deduplicated: true, id: dup.id, version: nextVer, category: cleanCat };
  }

  const id = `mem_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
  await env.ACTLEO_DB.prepare(
    'INSERT INTO memories (id, category, content, tags, version, embedding, deleted, created_at, updated_at) VALUES (?, ?, ?, ?, 1, ?, 0, ?, ?)'
  ).bind(id, cleanCat, cleanContent, cleanTags, embJson, now, now).run();
  return { ok: true, storageMode: 'd1', deduplicated: false, id, version: 1, category: cleanCat };
}

export async function updateMemory(env, { id, content, category }, fetchFn = fetch) {
  const cleanId = String(id || '').trim();
  const cleanContent = String(content || '').trim().slice(0, 2000);
  if (!cleanId || !cleanContent) return { ok: false, status: 400, error: 'id and content are required.' };
  if (!hasD1(env)) return { ok: false, status: 400, error: 'D1 database (ACTLEO_DB) is not bound.' };

  const prev = await env.ACTLEO_DB.prepare('SELECT id, version, category FROM memories WHERE id = ? AND deleted = 0').bind(cleanId).first();
  if (!prev) return { ok: false, status: 404, error: 'Memory not found.' };

  const nextVer = (Number(prev.version) || 1) + 1;
  const nextCat = MEMORY_CATEGORIES.includes(category) ? category : prev.category;
  const emb = await embedText(env, cleanContent, fetchFn);
  const now = new Date().toISOString();
  await env.ACTLEO_DB.prepare(
    'UPDATE memories SET content = ?, category = ?, version = ?, embedding = ?, updated_at = ? WHERE id = ?'
  ).bind(cleanContent, nextCat, nextVer, emb ? JSON.stringify(emb) : null, now, cleanId).run();
  return { ok: true, storageMode: 'd1', id: cleanId, version: nextVer, category: nextCat };
}

export async function deleteMemory(env, id) {
  const cleanId = String(id || '').trim();
  if (!cleanId) return { ok: false, status: 400, error: 'id is required.' };
  if (!hasD1(env)) return { ok: false, status: 400, error: 'D1 database (ACTLEO_DB) is not bound.' };
  const now = new Date().toISOString();
  await env.ACTLEO_DB.prepare('UPDATE memories SET deleted = 1, updated_at = ? WHERE id = ?').bind(now, cleanId).run();
  return { ok: true, storageMode: 'd1', deletedId: cleanId };
}
