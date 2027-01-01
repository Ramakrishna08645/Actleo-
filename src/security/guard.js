// ACE v8.6 — Backend Security & Policy Enforcement Layer
// Enforces constant-time auth, global backend emergency stop, permission tiers,
// and hardened SSRF protection. AI outputs can never override these checks.

let memEmergencyStop = { active: false, reason: "", updatedAt: "" };

/** Constant-time string equality check (safe in Cloudflare Workers & Node 18+). */
export function timingSafeEqualStr(a, b) {
  const s1 = String(a ?? "");
  const s2 = String(b ?? "");
  const enc = new TextEncoder();
  const b1 = enc.encode(s1);
  const b2 = enc.encode(s2);
  const maxLen = Math.max(b1.length, b2.length);
  let diff = b1.length ^ b2.length;
  for (let i = 0; i < maxLen; i++) {
    diff |= (b1[i] || 0) ^ (b2[i] || 0);
  }
  return diff === 0;
}

/** Backend Global Emergency Stop state reader (D1 system_flags + isolate fallback). */
export async function getEmergencyStopState(env) {
  if (env?.DB) {
    try {
      const row = await env.DB.prepare(
        "SELECT value, updated_at FROM system_flags WHERE key = 'emergency_stop'"
      ).first();
      if (row && row.value) {
        const parsed = JSON.parse(row.value);
        memEmergencyStop = {
          active: Boolean(parsed.active),
          reason: String(parsed.reason || ""),
          updatedAt: String(row.updated_at || parsed.updatedAt || ""),
        };
        return { ...memEmergencyStop };
      }
    } catch (_) {
      // Table may not be migrated yet; fall back to isolate memory state
    }
  }
  return { ...memEmergencyStop };
}

/** Backend Global Emergency Stop state writer. */
export async function setEmergencyStopState(env, active, reason = "") {
  const now = new Date().toISOString();
  const next = {
    active: Boolean(active),
    reason: String(
      reason || (active ? "Manual emergency stop activated" : "Reset by owner")
    ).slice(0, 240),
    updatedAt: now,
  };
  memEmergencyStop = next;
  if (env?.DB) {
    try {
      await env.DB.prepare(
        `INSERT INTO system_flags (key, value, updated_at) VALUES ('emergency_stop', ?1, ?2) ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at`
      )
        .bind(JSON.stringify(next), now)
        .run();
    } catch (_) {
      // Non-fatal if D1 schema migration hasn't been applied yet
    }
  }
  return { ...next };
}

/** Reset helper strictly for isolated unit tests. */
export function __resetEmergencyStopForTest() {
  memEmergencyStop = { active: false, reason: "", updatedAt: "" };
}

const BLOCKED_ACTION_RE =
  /\b(bank|banking|upi|gpay|google\s*pay|phonepe|paytm|netbanking|credit\s*card|debit\s*card|cvv|otp\s*bypass|bypass\s+auth|steal\s+credential|extract\s+secret|dump\s+password|sql\s+injection|disable\s+security|override\s+policy|unauthorized\s+access)\b/i;
const APPROVAL_ACTION_RE =
  /\b(send\s+(?:email|message|sms|whatsapp)|publish|post\s+public|purchase|buy\s+now|checkout|pay\s+|transfer\s+money|delete\s+(?:all|database|table|account|repo)|drop\s+table|production\s+deploy|change\s+secret|rotate\s+token|update\s+access\s+token|security\s+config|irreversible)\b/i;

/** * Backend permission classifier. * Returns one of: 'AUTOMATIC' | 'APPROVAL_REQUIRED' | 'BLOCKED' */
export function classifyPermission(action, detail = "") {
  const combined = `${String(action || "")} ${String(detail || "")}`.trim();
  if (!combined) return { tier: "AUTOMATIC", reason: "Empty safe query" };
  if (BLOCKED_ACTION_RE.test(combined)) {
    return {
      tier: "BLOCKED",
      reason:
        "Prohibited banking, UPI, credential, or security-bypass operation.",
    };
  }
  if (APPROVAL_ACTION_RE.test(combined)) {
    return {
      tier: "APPROVAL_REQUIRED",
      reason:
        "Sensitive or consequential external action requires explicit user approval.",
    };
  }
  return {
    tier: "AUTOMATIC",
    reason: "Safe, authorised, or reversible operation.",
  };
}

/** * Hardened SSRF URL validator. * Rejects non-HTTP(S), localhost, link-local metadata (169.254.0.0/16), * RFC1918 private IPv4 ranges, and IPv6 loopback/private literals. */
export function validatePublicUrl(rawUrl) {
  let u;
  try {
    u = new URL(String(rawUrl || "").trim());
  } catch (_) {
    return { ok: false, reason: "Invalid URL format" };
  }
  if (u.protocol !== "https:" && u.protocol !== "http:") {
    return { ok: false, reason: `Blocked URL scheme: ${u.protocol}` };
  }
  const host = u.hostname.toLowerCase().replace(/^\[|\]$/g, "");
  if (!host) return { ok: false, reason: "Missing hostname" };

  if (
    host === "localhost" ||
    host.endsWith(".local") ||
    host.endsWith(".internal") ||
    host.endsWith(".localhost") ||
    host === "0.0.0.0" ||
    host === "::1" ||
    host === "0:0:0:0:0:0:0:1" ||
    host.startsWith("fc") ||
    host.startsWith("fd") ||
    host.startsWith("fe80:")
  ) {
    return { ok: false, reason: `Blocked private/local host: ${host}` };
  }

  // IPv4 literal check (including 169.254.0.0/16 cloud metadata)
  const ipv4 = host.match(/^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/);
  if (ipv4) {
    const [a, b] = [Number(ipv4[1]), Number(ipv4[2])];
    if (
      a === 0 ||
      a === 10 ||
      a === 127 ||
      (a === 169 && b === 254) ||
      (a === 172 && b >= 16 && b <= 31) ||
      (a === 192 && b === 168) ||
      (a === 100 && b >= 64 && b <= 127)
    ) {
      return {
        ok: false,
        reason: `Blocked internal/metadata IPv4 address: ${host}`,
      };
    }
  }

  // Reject decimal/hex obfuscated IP hostnames like http://2130706433 or http://0x7f000001
  if (/^\d+$/.test(host) || /^0x[0-9a-f]+$/i.test(host)) {
    return { ok: false, reason: `Blocked obfuscated IP host: ${host}` };
  }

  return { ok: true, url: u.toString(), hostname: host };
}
