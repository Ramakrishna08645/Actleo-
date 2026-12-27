-- Actleo Master Brain — Cloudflare D1 Free Tier Database Schema
-- Run once after creating D1 database:
--   npx wrangler d1 create actleo-db
--   npx wrangler d1 execute actleo-db --remote --file=./schema.sql

CREATE TABLE IF NOT EXISTS memories (
  id TEXT PRIMARY KEY,
  category TEXT NOT NULL,
  content TEXT NOT NULL,
  tags TEXT DEFAULT '',
  version INTEGER NOT NULL DEFAULT 1,
  embedding TEXT,
  deleted INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memories_category ON memories(category, deleted, updated_at);

CREATE TABLE IF NOT EXISTS audit_logs (
  id TEXT PRIMARY KEY,
  event_type TEXT NOT NULL,
  status TEXT NOT NULL,
  detail TEXT DEFAULT '',
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_logs(created_at DESC);
