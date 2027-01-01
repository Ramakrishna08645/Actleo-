// ACE v8.6 — Hybrid AI Provider Router & Capability Registry
// Primary: Google Gemini | Optional: Local HTTP runtime (jarvis serve) | Optional: NVIDIA NIM
// Zero OpenAI dependencies. Never silently routes sensitive-local payloads externally.

export const PROVIDER_CAPABILITIES = {
  gemini: {
    id: "gemini",
    label: "Google Gemini",
    role: "primary",
    isLocal: false,
    supportsText: true,
    supportsMultimodal: true,
    supportsEmbeddings: true,
    supportsReasoning: true,
    requiresKeyEnv: "GEMINI_API_KEY",
  },
  local: {
    id: "local",
    label: "Local Model Host (OpenJarvis / Ollama)",
    role: "optional_secondary",
    isLocal: true,
    supportsText: true,
    supportsMultimodal: false,
    supportsEmbeddings: false,
    supportsReasoning: false,
    requiresKeyEnv: null,
  },
  nvidia: {
    id: "nvidia",
    label: "NVIDIA NIM (Optional Remote Failover)",
    role: "optional_failover",
    isLocal: false,
    supportsText: true,
    supportsMultimodal: false,
    supportsEmbeddings: false,
    supportsReasoning: true,
    requiresKeyEnv: "NVIDIA_API_KEY",
  },
};

/** * Returns non-secret provider availability status for UI & /api/providers/status. */
export function getProviderStatus(env, opts = {}) {
  const hasGemini = Boolean(
    env?.GEMINI_API_KEY && String(env.GEMINI_API_KEY).trim().length > 10
  );
  const hasNvidia = Boolean(
    env?.NVIDIA_API_KEY && String(env.NVIDIA_API_KEY).trim().length > 10
  );
  const localUrl = String(
    opts.localUrl || env?.ACE_LOCAL_MODEL_URL || ""
  ).trim();
  const hasLocal = Boolean(localUrl && /^https?:\/\//i.test(localUrl));
  const localOptIn = Boolean(opts.localOptIn);

  return {
    architecture: "hybrid-gemini-primary",
    openaiDependencies: false,
    providers: [
      {
        ...PROVIDER_CAPABILITIES.gemini,
        configured: hasGemini,
        active: hasGemini,
      },
      {
        ...PROVIDER_CAPABILITIES.local,
        configured: hasLocal,
        active: hasLocal && localOptIn,
      },
      {
        ...PROVIDER_CAPABILITIES.nvidia,
        configured: hasNvidia,
        active: hasNvidia,
      },
    ],
  };
}

/** * Privacy-aware provider routing chain. * Never silently sends `sensitiveLocal: true` requests to an external cloud provider. */
export function selectProviderChain({ env, providerMode = "auto", hasImage = false, hasAttachment = false, sensitiveLocal = false, localUrl = "", localOptIn = false, } = {}) {
  const mode = String(providerMode || "auto").toLowerCase();
  const hasGemini = Boolean(
    env?.GEMINI_API_KEY && String(env.GEMINI_API_KEY).trim().length > 10
  );
  const hasNvidia = Boolean(
    env?.NVIDIA_API_KEY && String(env.NVIDIA_API_KEY).trim().length > 10
  );
  const canLocal = Boolean(
    localOptIn && (localUrl || env?.ACE_LOCAL_MODEL_URL)
  );

  // Strict privacy lock: sensitive local documents never leak to external providers
  if (sensitiveLocal) {
    if (canLocal && !hasImage && !hasAttachment) {
      return {
        chain: ["local"],
        privacyLocked: true,
        reason: "Sensitive local task restricted to authorised local host.",
      };
    }
    return {
      chain: [],
      privacyLocked: true,
      reason:
        "Sensitive local data cannot be sent to external providers without explicit opt-out or a capable local host.",
    };
  }

  if (hasImage || hasAttachment) {
    return {
      chain: hasGemini ? ["gemini"] : [],
      privacyLocked: false,
      reason: hasGemini
        ? "Multimodal input routed to Gemini."
        : "No configured multimodal provider available.",
    };
  }

  if (mode === "local") {
    return {
      chain: canLocal ? ["local"] : [],
      privacyLocked: true,
      reason: canLocal
        ? "Explicit local-only mode."
        : "Local model host is not configured or opted in.",
    };
  }
  if (mode === "gemini") {
    return {
      chain: hasGemini ? ["gemini"] : [],
      privacyLocked: false,
      reason: "Explicit Gemini-only mode.",
    };
  }
  if (mode === "nvidia") {
    return {
      chain: hasNvidia ? ["nvidia"] : [],
      privacyLocked: false,
      reason: "Explicit optional NVIDIA NIM mode.",
    };
  }

  // Auto mode: Gemini primary -> optional NVIDIA failover -> optional local fallback
  const chain = [];
  if (hasGemini) chain.push("gemini");
  if (hasNvidia) chain.push("nvidia");
  if (canLocal) chain.push("local");
  return {
    chain,
    privacyLocked: false,
    reason: chain.length
      ? `Auto chain: ${chain.join(" -> ")}`
      : "No AI providers configured.",
  };
}
