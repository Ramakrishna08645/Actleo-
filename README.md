# ACTLEO — Complete Gemini-Only Master Brain (v2)

## Architecture Summary
- **Sole External AI Provider:** Google Gemini (`src/gemini.js`) — 0 OpenAI dependencies or references.
- **12 Specialized Internal Gemini Agents (`src/agents.js` + `src/orchestrator.js`):** Central Orchestrator, Advanced Reasoning, Critical Thinking, Scientific Research, Knowledge Retrieval, Coding & Engineering, Mathematical Analysis, Strategic Planning, Verification, Memory Management, Autonomous Execution, and Final Response.
- **4-Database Scientific Research Engine (`src/research.js`):** Europe PMC, PubMed E-utilities, Crossref, and OpenAlex (auto-invoked for scientific queries; excludes Wikipedia/social media as scientific proof).
- **Persistent Semantic Memory (`src/memory.js` + `schema.sql`):** 10 memory categories, Gemini embeddings + hybrid cosine/keyword ranking, versioning, duplicate detection, and Cloudflare D1 Free Tier support (gracefully falls back to browser `localStorage` if D1 is not bound yet).
- **Controlled Autonomy & Multimodal UI (`public/index.html`):** Preserves ACTLEO's 3D companion, voice (`EN`/`TN`/`TA`), Hands-Free mode, permanent device access token, PDF/TXT/CSV/code uploads, JSON memory backup, and approval-gated autonomous planner.

## Deployment ($0 Free Tier)
1. Upload updated `wrangler.toml`, `schema.sql`, `src/` (`worker.js`, `gemini.js`, `agents.js`, `orchestrator.js`, `research.js`, `memory.js`), and `public/` (`index.html`, `sw.js`) to your `Ramakrishna08645/Actleo-` GitHub repo.
2. In Cloudflare Workers **Settings → Runtime → Variables and secrets**, keep:
   - `GEMINI_API_KEY` (Secret)
   - `ACTLEO_ACCESS_TOKEN` (Secret)
   - Optional: delete `OPENAI_API_KEY` (no longer used).
   - Optional: `DAILY_REQUEST_LIMIT` (Variable, default `500`).
3. *(Optional for Cloud Semantic Memory)* Create a free Cloudflare D1 database (`actleo-db`), run `schema.sql`, and bind it as `ACTLEO_DB` in Cloudflare Workers **Settings → Bindings**.

## Rollback Instructions
- Full pre-upgrade backup is saved in `backups/pre_phase1/`. Restore any file from that folder or revert the commit in GitHub (`Ramakrishna08645/Actleo-`) and Cloudflare will automatically redeploy the previous build.
