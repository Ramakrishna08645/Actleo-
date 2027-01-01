-- Run ONLY if your existing remote ACE_DB was created before Phase 1.
-- Skip any line that reports "duplicate column name".
ALTER TABLE memories ADD COLUMN user_id TEXT NOT NULL DEFAULT 'owner';
ALTER TABLE memories ADD COLUMN expires_at TEXT DEFAULT NULL;
