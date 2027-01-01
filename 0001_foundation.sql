-- ACE Phase 1 — Unified Foundation Schema (Cloudflare D1: ACE_DB)
-- Safe to run on existing databases (IF NOT EXISTS preserves all existing rows).

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
  id TEXT PRIMARY KEY,
  handle TEXT UNIQUE NOT NULL,
  role TEXT NOT NULL DEFAULT 'user',
  created_at TEXT NOT NULL
);

INSERT OR IGNORE INTO users (id, handle, role, created_at)
VALUES ('owner', 'owner', 'owner', datetime('now'));

CREATE TABLE IF NOT EXISTS sessions (
  token_hash TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  device_label TEXT DEFAULT '',
  expires_at TEXT NOT NULL,
  revoked INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id, revoked, expires_at);

CREATE TABLE IF NOT EXISTS system_flags (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL,
  reason TEXT DEFAULT '',
  updated_by TEXT NOT NULL DEFAULT 'owner',
  updated_at TEXT NOT NULL
);

INSERT OR IGNORE INTO system_flags (key, value, reason, updated_by, updated_at)
VALUES ('emergency_stop', '0', '', 'system', datetime('now'));

CREATE TABLE IF NOT EXISTS memories (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL DEFAULT 'owner',
  category TEXT NOT NULL,
  content TEXT NOT NULL,
  tags TEXT DEFAULT '',
  version INTEGER NOT NULL DEFAULT 1,
  embedding TEXT,
  expires_at TEXT DEFAULT NULL,
  deleted INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memories_tenant ON memories(user_id, category, deleted, updated_at);

CREATE TABLE IF NOT EXISTS memory_versions (
  id TEXT PRIMARY KEY,
  memory_id TEXT NOT NULL,
  user_id TEXT NOT NULL DEFAULT 'owner',
  version INTEGER NOT NULL,
  content TEXT NOT NULL,
  category TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memver_lookup ON memory_versions(memory_id, version DESC);

CREATE TABLE IF NOT EXISTS memory_conflicts (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL DEFAULT 'owner',
  existing_memory_id TEXT NOT NULL,
  incoming_content TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'open',
  created_at TEXT NOT NULL,
  resolved_at TEXT DEFAULT NULL
);

CREATE TABLE IF NOT EXISTS audit_logs (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL DEFAULT 'owner',
  event_type TEXT NOT NULL,
  status TEXT NOT NULL,
  detail TEXT DEFAULT '',
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_tenant ON audit_logs(user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS tasks (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL DEFAULT 'owner',
  idempotency_key TEXT UNIQUE,
  title TEXT NOT NULL,
  goal TEXT DEFAULT '',
  status TEXT NOT NULL DEFAULT 'QUEUED',
  depends_on TEXT DEFAULT '',
  requires_approval INTEGER NOT NULL DEFAULT 0,
  retries INTEGER NOT NULL DEFAULT 0,
  log TEXT DEFAULT '[]',
  result TEXT DEFAULT '',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tasks_tenant ON tasks(user_id, status, updated_at DESC);

CREATE TABLE IF NOT EXISTS task_checkpoints (
  id TEXT PRIMARY KEY,
  task_id TEXT NOT NULL,
  user_id TEXT NOT NULL DEFAULT 'owner',
  step_index INTEGER NOT NULL,
  state_json TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS approvals (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL DEFAULT 'owner',
  action_type TEXT NOT NULL,
  summary TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'PENDING',
  decided_by TEXT DEFAULT NULL,
  created_at TEXT NOT NULL,
  decided_at TEXT DEFAULT NULL
);
CREATE INDEX IF NOT EXISTS idx_approvals_tenant ON approvals(user_id, status, created_at DESC);

CREATE TABLE IF NOT EXISTS provider_usage (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL DEFAULT 'owner',
  provider TEXT NOT NULL,
  model TEXT NOT NULL,
  prompt_tokens INTEGER DEFAULT 0,
  output_tokens INTEGER DEFAULT 0,
  total_tokens INTEGER DEFAULT 0,
  latency_ms INTEGER DEFAULT 0,
  status TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_usage_day ON provider_usage(created_at DESC, provider);

CREATE TABLE IF NOT EXISTS daily_market_briefs (
  brief_date TEXT PRIMARY KEY,
  usd_inr REAL,
  brief_text TEXT NOT NULL,
  sources_json TEXT DEFAULT '[]',
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS market_journal (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL DEFAULT 'owner',
  asset_type TEXT NOT NULL,
  side TEXT NOT NULL,
  label TEXT NOT NULL,
  qty REAL NOT NULL,
  price REAL NOT NULL,
  notes TEXT DEFAULT '',
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS biotech_watchdog_runs (
  run_date TEXT PRIMARY KEY,
  topic TEXT NOT NULL,
  summary_text TEXT NOT NULL,
  papers_json TEXT DEFAULT '[]',
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ff_updates (
  update_date TEXT PRIMARY KEY,
  summary_text TEXT NOT NULL,
  items_json TEXT DEFAULT '[]',
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ff_bugs (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL DEFAULT 'owner',
  title TEXT NOT NULL,
  category TEXT NOT NULL,
  severity TEXT NOT NULL,
  device TEXT DEFAULT 'OnePlus 12R',
  patch_version TEXT DEFAULT '',
  status TEXT NOT NULL DEFAULT 'open',
  notes TEXT DEFAULT '',
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS job_applications (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL DEFAULT 'owner',
  company TEXT NOT NULL,
  role TEXT NOT NULL,
  platform TEXT DEFAULT 'LinkedIn',
  location TEXT DEFAULT '',
  url TEXT DEFAULT '',
  status TEXT NOT NULL DEFAULT 'Saved',
  notes TEXT DEFAULT '',
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS org_runs (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL DEFAULT 'owner',
  idea TEXT NOT NULL,
  budget TEXT DEFAULT '',
  plan_text TEXT NOT NULL,
  approval_status TEXT NOT NULL DEFAULT 'pending',
  retro_text TEXT DEFAULT '',
  created_at TEXT NOT NULL
);
