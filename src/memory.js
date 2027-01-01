// ACE Phase 3 — 8-Type Persistent Memory Engine (Cloudflare D1: ACE_DB)
// Flat src/ imports for easy GitHub mobile uploads.

import { embedText } from './gemini.js';
import { getD1 } from './guard.js';

export const MEMORY_CATEGORIES = [
  'short_term',
  'long_term',
  'episodic',
  'semantic',
  'procedural',
  'user_preference',
  'project',
  'research'
];

const CATEGORY_ALIASES = {
  preferences: 'user_preference',
  preference: 'user_preference',
  knowledge: 'semantic',
  tasks: 'procedural',
  workflow: 'procedural',
  feedback: 'episodic',
  history: 'episodic'
};

export function normalizeCategory(raw) {
  const key = String(raw || '').trim().toLowerCase();
  if (MEMORY_CATEGORIES.includes(key)) return key;
  if (CATEGORY_ALIASES[key]) return CATEGORY_ALIASES[key];
  return 'semantic';
}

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

function extractKeySubject(text) {
  const s = String(text || '').trim();
  const eqMatch = s.match(/^([a-z0-9_\-\s]{2,48})\s*(?:=|is|:)\s*(.+)$/i);
  if (eqMatch) {
    return { subject: eqMatch[1].toLowerCase().replace(/\s+/g, ' ').trim(), value: eqMatch[2].toLowerCase().trim() };
  }
  return null;
}

export function detectConflict(existingItems, newContent) {
  const incomingKV = extractKeySubject(newContent);
  const incomingNeg = /\b(not|never|no longer|don't|do not|dislike|stopped)\b/i.test(newContent);
  const incomingToks = new Set(tokenize(newContent));

  for (const item of existingItems || []) {
    const prevText = String(item.content || '');
    const prevKV = extractKeySubject(prevText);
    if (incomingKV && prevKV && incomingKV.subject === prevKV.subject && incomingKV.value !== prevKV.value) {
      return { existing: item, reason: `Conflicting value for "${incomingKV.subject}"` };
    }

    const prevNeg = /\b(not|never|no longer|don't|do not|dislike|stopped)\b/i.test(prevText);
    if (incomingNeg !== prevNeg && incomingToks.size >= 3) {
      const prevToks = new Set(tokenize(prevText));
      let inter = 0;
      for (const t of incomingToks) if (prevToks.has(t)) inter++;
      const union = incomingToks.size + prevToks.size - inter;
      if (union > 0 && (inter / union) >= 0.5) {
        return { existing: item, reason: 'Polarity/negation contradiction on similar statement' };
      }
    }
  }
  return null;
}

export function hasD1(env) {
  return Boolean(getD1(env));
}

export async function listMemories(env, { category = '', query = '', topK = 10, userId = 'owner' } = {}, fetchFn = fetch) {
  const db = getD1(env);
  if (!db) {
    return { ok: true, storageMode: 'client_local', items: [], note: 'D1 (ACE_DB) not bound.' };
  }
  const now = new Date().toISOString();
  const cleanCat = category ? normalizeCategory(category) : '';

  const stmt = cleanCat
    ? db.prepare(
        `SELECT id, user_id, category, content, tags, version, embedding, expires_at, created_at, updated_at
         FROM memories
         WHERE user_id = ? AND deleted = 0 AND category = ? AND (expires_at IS NULL OR expires_at > ?)
         ORDER BY updated_at DESC LIMIT 200`
      ).bind(userId, cleanCat, now)
    : db.prepare(
        `SELECT id, user_id, category, content, tags, version, embedding, expires_at, created_at, updated_at
         FROM memories
         WHERE user_id = ? AND deleted = 0 AND (expires_at IS NULL OR expires_at > ?)
         ORDER BY updated_at DESC LIMIT 200`
      ).bind(userId, now);

  const res = await stmt.all();
  const rows = res?.results || [];
  if (!query) {
    return {
      ok: true,
      storageMode: 'd1',
      count: rows.length,
      items: rows.slice(0, topK).map(({ embedding, ...clean }) => clean)
    };
  }
  const qEmb = await embedText(env, query, fetchFn);
  const ranked = rankMemoriesHybrid(rows, query, qEmb, topK);
  return { ok: true, storageMode: 'd1', semanticUsed: Boolean(qEmb), count: ranked.length, items: ranked };
}

export async function saveMemory(env, {
  category = 'semantic',
  content,
  tags = '',
  ttlHours = null,
  userId = 'owner',
  forceOverwrite = false
}, fetchFn = fetch) {
  const cleanContent = String(content || '').trim().slice(0, 2000);
  if (!cleanContent) return { ok: false, status: 400, error: 'Memory content is required.' };
  const cleanCat = normalizeCategory(category);
  const cleanTags = String(tags || '').trim().slice(0, 200);

  const db = getD1(env);
  if (!db) {
    return { ok: false, status: 503, storageMode: 'unbound', error: 'D1 database (ACE_DB) is not bound.' };
  }

  const nowDate = new Date();
  const now = nowDate.toISOString();
  const effectiveTtl = ttlHours !== null && Number(ttlHours) > 0
    ? Number(ttlHours)
    : (cleanCat === 'short_term' ? 24 : null);
  const expiresAt = effectiveTtl ? new Date(nowDate.getTime() + effectiveTtl * 3600_000).toISOString() : null;

  const existingRes = await db
    .prepare(
      `SELECT id, category, content, version FROM memories
       WHERE user_id = ? AND deleted = 0 AND category = ? AND (expires_at IS NULL OR expires_at > ?)
       ORDER BY updated_at DESC LIMIT 100`
    )
    .bind(userId, cleanCat, now)
    .all();
  const existingRows = existingRes?.results || [];

  const dup = isDuplicateContent(existingRows, cleanContent);
  if (dup) {
    const emb = await embedText(env, cleanContent, fetchFn);
    const nextVer = (Number(dup.version) || 1) + 1;
    await db
      .prepare('INSERT INTO memory_versions (id, memory_id, user_id, version, content, category, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)')
      .bind(`mver_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`, dup.id, userId, Number(dup.version) || 1, dup.content, dup.category, now)
      .run();
    await db
      .prepare('UPDATE memories SET content = ?, tags = ?, version = ?, embedding = ?, expires_at = ?, updated_at = ? WHERE id = ? AND user_id = ?')
      .bind(cleanContent, cleanTags, nextVer, emb ? JSON.stringify(emb) : null, expiresAt, now, dup.id, userId)
      .run();
    return { ok: true, storageMode: 'd1', deduplicated: true, verified: true, id: dup.id, version: nextVer, category: cleanCat };
  }

  if (!forceOverwrite) {
    const conflict = detectConflict(existingRows, cleanContent);
    if (conflict) {
      const conflictId = `mcnf_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
      await db
        .prepare('INSERT INTO memory_conflicts (id, user_id, existing_memory_id, incoming_content, status, created_at) VALUES (?, ?, ?, ?, ?, ?)')
        .bind(conflictId, userId, conflict.existing.id, cleanContent, 'open', now)
        .run();
      return {
        ok: true,
        storageMode: 'd1',
        conflictDetected: true,
        conflictId,
        reason: conflict.reason,
        existingMemory: conflict.existing,
        incomingContent: cleanContent
      };
    }
  }

  const id = `mem_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
  const emb = await embedText(env, cleanContent, fetchFn);
  await db
    .prepare(
      `INSERT INTO memories (id, user_id, category, content, tags, version, embedding, expires_at, deleted, created_at, updated_at)
       VALUES (?, ?, ?, ?, ?, 1, ?, ?, 0, ?, ?)`
    )
    .bind(id, userId, cleanCat, cleanContent, cleanTags, emb ? JSON.stringify(emb) : null, expiresAt, now, now)
    .run();

  const check = await db
    .prepare('SELECT id, category, content, version, expires_at FROM memories WHERE id = ? AND user_id = ? AND deleted = 0')
    .bind(id, userId)
    .first();

  if (!check) {
    return { ok: false, status: 500, verified: false, error: 'Memory write could not be verified in D1.' };
  }
  return { ok: true, storageMode: 'd1', verified: true, deduplicated: false, id, version: 1, category: cleanCat, expiresAt };
}

export async function updateMemory(env, { id, content, category, userId = 'owner' }, fetchFn = fetch) {
  const cleanId = String(id || '').trim();
  const cleanContent = String(content || '').trim().slice(0, 2000);
  if (!cleanId || !cleanContent) return { ok: false, status: 400, error: 'id and content are required.' };
  const db = getD1(env);
  if (!db) return { ok: false, status: 503, error: 'D1 database (ACE_DB) is not bound.' };

  const prev = await db
    .prepare('SELECT id, version, category, content FROM memories WHERE id = ? AND user_id = ? AND deleted = 0')
    .bind(cleanId, userId)
    .first();
  if (!prev) return { ok: false, status: 404, error: 'Memory not found.' };

  const now = new Date().toISOString();
  const nextVer = (Number(prev.version) || 1) + 1;
  const nextCat = category ? normalizeCategory(category) : prev.category;
  const emb = await embedText(env, cleanContent, fetchFn);

  await db
    .prepare('INSERT INTO memory_versions (id, memory_id, user_id, version, content, category, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)')
    .bind(`mver_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`, cleanId, userId, Number(prev.version) || 1, prev.content, prev.category, now)
    .run();

  await db
    .prepare('UPDATE memories SET content = ?, category = ?, version = ?, embedding = ?, updated_at = ? WHERE id = ? AND user_id = ?')
    .bind(cleanContent, nextCat, nextVer, emb ? JSON.stringify(emb) : null, now, cleanId, userId)
    .run();

  return { ok: true, storageMode: 'd1', verified: true, id: cleanId, version: nextVer, category: nextCat };
}

export async function deleteMemory(env, id, userId = 'owner') {
  const cleanId = String(id || '').trim();
  if (!cleanId) return { ok: false, status: 400, error: 'id is required.' };
  const db = getD1(env);
  if (!db) return { ok: false, status: 503, error: 'D1 database (ACE_DB) is not bound.' };

  const now = new Date().toISOString();
  await db
    .prepare('UPDATE memories SET deleted = 1, updated_at = ? WHERE id = ? AND user_id = ?')
    .bind(now, cleanId, userId)
    .run();

  const stillActive = await db
    .prepare('SELECT id FROM memories WHERE id = ? AND user_id = ? AND deleted = 0')
    .bind(cleanId, userId)
    .first();

  return { ok: !stillActive, storageMode: 'd1', verified: !stillActive, deletedId: cleanId };
}

export async function getMemoryHistory(env, { id, userId = 'owner' }) {
  const db = getD1(env);
  if (!db) return { ok: false, status: 503, error: 'D1 database (ACE_DB) is not bound.' };
  const res = await db
    .prepare('SELECT id, memory_id, version, content, category, created_at FROM memory_versions WHERE memory_id = ? AND user_id = ? ORDER BY version DESC LIMIT 20')
    .bind(String(id || '').trim(), userId)
    .all();
  return { ok: true, versions: res?.results || [] };
}

export async function listMemoryConflicts(env, { userId = 'owner' }) {
  const db = getD1(env);
  if (!db) return { ok: false, status: 503, error: 'D1 database (ACE_DB) is not bound.' };
  const res = await db
    .prepare("SELECT id, existing_memory_id, incoming_content, status, created_at FROM memory_conflicts WHERE user_id = ? AND status = 'open' ORDER BY created_at DESC LIMIT 30")
    .bind(userId)
    .all();
  return { ok: true, conflicts: res?.results || [] };
}

export async function resolveMemoryConflict(env, { conflictId, resolution = 'use_new', mergedContent = '', userId = 'owner' }, fetchFn = fetch) {
  const db = getD1(env);
  if (!db) return { ok: false, status: 503, error: 'D1 database (ACE_DB) is not bound.' };

  const c = await db
    .prepare("SELECT id, existing_memory_id, incoming_content, status FROM memory_conflicts WHERE id = ? AND user_id = ? AND status = 'open'")
    .bind(conflictId, userId)
    .first();
  if (!c) return { ok: false, status: 404, error: 'Open conflict not found.' };

  const now = new Date().toISOString();
  let finalStatus = 'resolved_keep_old';

  if (resolution === 'use_new') {
    await updateMemory(env, { id: c.existing_memory_id, content: c.incoming_content, userId }, fetchFn);
    finalStatus = 'resolved_use_new';
  } else if (resolution === 'merge' && String(mergedContent || '').trim()) {
    await updateMemory(env, { id: c.existing_memory_id, content: mergedContent, userId }, fetchFn);
    finalStatus = 'merged';
  }

  await db
    .prepare('UPDATE memory_conflicts SET status = ?, resolved_at = ? WHERE id = ? AND user_id = ?')
    .bind(finalStatus, now, conflictId, userId)
    .run();

  return { ok: true, conflictId, status: finalStatus, memoryId: c.existing_memory_id };
}
