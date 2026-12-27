// Actleo Phase 2–7 — 12 Specialized Gemini-Powered Internal Agents (v3 Evidence-Grounded)
// Modular workflows powered strictly by Google Gemini (not separate foundation models).

export const AGENT_REGISTRY = {
  central_orchestrator: {
    id: 'central_orchestrator',
    name: 'Central Intelligence Orchestrator',
    responsibility: 'Classify task complexity, select minimal required agents & Gemini tier, enforce cost/budget discipline.',
    tools: ['complexity_classifier', 'budget_guard'],
    evaluationCriteria: ['minimal_necessary_calls', 'accurate_domain_routing']
  },
  advanced_reasoning: {
    id: 'advanced_reasoning',
    name: 'Advanced Reasoning Agent',
    responsibility: 'Multi-step problem decomposition, causal analysis, hypothesis generation, decision & risk analysis.',
    tools: ['knowledge_retrieval'],
    evaluationCriteria: ['logical_coherence', 'explicit_assumptions', 'justified_conclusion']
  },
  critical_thinking: {
    id: 'critical_thinking',
    name: 'Critical Thinking Agent',
    responsibility: 'Challenge flawed premises, detect contradictions, identify edge cases; never blindly agree.',
    tools: ['contradiction_check'],
    evaluationCriteria: ['premise_scrutiny', 'non_sycophancy', 'risk_identification']
  },
  scientific_research: {
    id: 'scientific_research',
    name: 'Scientific Research Agent',
    responsibility: 'Synthesize peer-reviewed literature across biotech, molecular biology, medicine, physics, chemistry, and AI; validate claim support and identify gaps.',
    tools: ['europe_pmc', 'pubmed', 'crossref', 'openalex'],
    evaluationCriteria: ['zero_fabricated_citations', 'verified_doi_pmid', 'claim_source_alignment', 'evidence_separation']
  },
  knowledge_retrieval: {
    id: 'knowledge_retrieval',
    name: 'Knowledge Retrieval Agent',
    responsibility: 'Retrieve relevant persistent memories via semantic/hybrid ranking rather than dumping full storage.',
    tools: ['d1_memory', 'semantic_ranker'],
    evaluationCriteria: ['high_precision_recall', 'token_efficiency']
  },
  coding_engineering: {
    id: 'coding_engineering',
    name: 'Coding & Engineering Agent',
    responsibility: 'Architecture design, code generation, debugging, refactoring, test generation, and static security review.',
    tools: ['code_review_checklist'],
    evaluationCriteria: ['syntax_correctness', 'security_hygiene', 'testability']
  },
  mathematical_analysis: {
    id: 'mathematical_analysis',
    name: 'Mathematical Analysis Agent',
    responsibility: 'Stepwise derivations, dimensional/unit analysis, biotech stoichiometry/kinetics, and numerical sanity checks.',
    tools: ['unit_verification'],
    evaluationCriteria: ['algebraic_accuracy', 'unit_consistency', 'boundary_checks']
  },
  strategic_planning: {
    id: 'strategic_planning',
    name: 'Strategic Planning Agent',
    responsibility: 'Decompose goals into milestones, dependencies, trade-offs, and prioritized next actions.',
    tools: ['plan_structurer'],
    evaluationCriteria: ['actionability', 'dependency_clarity', 'feasibility']
  },
  verification: {
    id: 'verification',
    name: 'Verification Agent',
    responsibility: 'Audit draft outputs against retrieved abstracts/full texts, verify claim support, block fabricated citations, and flag unknowns.',
    tools: ['citation_verifier', 'claim_support_auditor'],
    evaluationCriteria: ['hallucination_suppression', 'epistemic_calibration']
  },
  memory_management: {
    id: 'memory_management',
    name: 'Memory Management Agent',
    responsibility: 'Extract durable user preferences, facts, and corrections with versioning & deduplication (distinct from weight training).',
    tools: ['d1_memory'],
    evaluationCriteria: ['no_duplicates', 'accurate_corrections', 'privacy_compliance']
  },
  autonomous_execution: {
    id: 'autonomous_execution',
    name: 'Autonomous Execution Agent',
    responsibility: 'Execute controlled OBJECTIVE -> PLAN -> RESEARCH -> TOOL -> EXECUTE -> VERIFY -> RECOVER loops with mandatory approval gates.',
    tools: ['approval_gate', 'execution_log'],
    evaluationCriteria: ['approval_enforcement', 'honest_failure_reporting', 'error_recovery']
  },
  final_response: {
    id: 'final_response',
    name: 'Final Response Agent',
    responsibility: 'Deliver complete, verified answers in English/Tanglish/Tamil with clear evidence levels and honest uncertainty.',
    tools: ['language_formatter', 'completeness_monitor'],
    evaluationCriteria: ['clarity', 'completeness', 'honest_uncertainty']
  }
};

export function classifyTask(message, { hasImage = false, hasAttachment = false, requestedTier = 'fast' } = {}) {
  const m = String(message || '').trim();
  const lower = m.toLowerCase();

  const isGreeting = /^(hi|hello|hey|yo|vanakkam|gm|good morning|good night|thanks|thank you|ok|okay|bye|super|nice)\b[\s!?.]*$/i.test(m) && !hasImage && !hasAttachment;
  if (isGreeting) {
    return {
      domain: 'trivial',
      complexity: 'low',
      tier: 'fast',
      needsResearch: false,
      needsVerification: false,
      agents: ['central_orchestrator', 'final_response']
    };
  }

  const isResearch = /\b(biotech|biotechnology|crispr|cas9|base edit|prime edit|pcr|qpcr|elisa|dna|rna|mrna|lnp|nanoparticle|protein|enzyme|amylase|kinetics|michaelis|microbiology|genetics|pharma|molecular|cell|bacteria|pseudomonas|phage|bacteriophage|antibiotic|biofilm|virus|car-?t|cytokine|immunogenicity|pubmed|doi|paper|journal|peer[- ]reviewed|clinical trial|study|literature|hypothesis|experiment|assay|drug|vaccine|medicine|pathology|bioreactor|fermentation|gene therapy|aav)\b/i.test(lower);
  const isCoding = /\b(code|bug|debug|refactor|javascript|python|java|html|css|sql|api|worker|algorithm|regex|function|class|test|security review|architecture|github|docker|linux|script|error|exception|typescript|react|node)\b/i.test(lower);
  const isMath = /\b(calculate|equation|derive|integral|derivative|matrix|probability|statistics|p-value|molarity|dilution|stoichiometry|solve|formula|theorem|proof|percentage|ratio|anova|t-test|regression|km|vmax)\b/i.test(lower);
  const isAutonomous = /\b(execute plan|autonomous|step[- ]by[- ]step plan|workflow|roadmap|action plan|build a plan|subtasks|project plan|automate)\b/i.test(lower);
  const isComplex = m.length > 220 || requestedTier === 'deep' || /\b(compare|evaluate|critique|analyze|trade[- ]?off|why does|strategy|verify|contradiction|pros and cons|design)\b/i.test(lower);

  const agents = ['central_orchestrator', 'knowledge_retrieval'];
  let domain = 'standard';

  if (isResearch) {
    domain = 'research';
    agents.push('scientific_research', 'advanced_reasoning', 'critical_thinking');
  } else if (isCoding) {
    domain = 'coding';
    agents.push('coding_engineering', 'critical_thinking');
  } else if (isMath) {
    domain = 'math';
    agents.push('mathematical_analysis', 'advanced_reasoning');
  } else if (isAutonomous) {
    domain = 'autonomous';
    agents.push('strategic_planning', 'autonomous_execution', 'critical_thinking');
  } else if (isComplex || hasImage || hasAttachment) {
    domain = 'reasoning';
    agents.push('advanced_reasoning', 'critical_thinking');
  }

  const complexity = (isComplex || isResearch || isAutonomous || requestedTier === 'deep') ? 'high' : 'medium';
  const needsVerification = complexity === 'high' && (requestedTier === 'deep' || isResearch || isMath || isAutonomous);
  if (needsVerification) agents.push('verification');
  agents.push('final_response');

  return {
    domain,
    complexity,
    tier: (requestedTier === 'deep' || complexity === 'high') ? 'deep' : 'fast',
    needsResearch: isResearch,
    needsVerification,
    agents: [...new Set(agents)]
  };
}

export function buildAgentSystemPrompt(classification, baseSystemPrompt = '', researchSources = [], memoryItems = [], researchMeta = null) {
  const lines = [];
  if (baseSystemPrompt) lines.push(baseSystemPrompt);

  lines.push(
    'ACTLEO MASTER BRAIN — EPISTEMIC & RELIABILITY DIRECTIVES:',
    '- Do NOT expose private internal chain-of-thought. Finish every sentence cleanly and never leave a response mid-thought.',
    '- Clearly distinguish: (1) Established Findings (supported by retrieved peer-reviewed sources), (2) Preliminary / Preprint Evidence, (3) Hypotheses / Mechanisms, and (4) Unknowns / Evidence Gaps.',
    '- NEVER invent scientific papers, authors, DOIs, PMIDs, experimental statistics, or citations.',
    '- Challenge flawed assumptions constructively; never blindly agree with the user or prior unverified claims.',
    '- Never claim a database or tool succeeded if its execution report indicates failure or zero hits.'
  );

  if (classification.domain === 'research') {
    lines.push(
      'SCIENTIFIC RESEARCH AGENT MODE:',
      '- Attach the exact retrieved source tag ([S1], [S2], ...) immediately after EVERY empirical claim it supports.',
      '- Cite ONLY source tags, DOIs, and PMIDs explicitly listed in VERIFIED RETRIEVED EVIDENCE below.',
      '- Check whether each source abstract/full-text excerpt actually supports the claim before citing it; flag preprints as preliminary.'
    );
  } else if (classification.domain === 'coding') {
    lines.push('CODING & ENGINEERING AGENT MODE: Deliver clean, maintainable, secure code; flag security risks, edge cases, and suggest concrete tests.');
  } else if (classification.domain === 'math') {
    lines.push('MATHEMATICAL ANALYSIS AGENT MODE: Show clear formula setup, check units/dimensions at every step, verify arithmetic, and state boundary assumptions.');
  } else if (classification.domain === 'autonomous') {
    lines.push('AUTONOMOUS EXECUTION & STRATEGIC PLANNING MODE: Structure the plan as OBJECTIVE -> SUBTASKS & DEPENDENCIES -> TOOLS/RESEARCH -> APPROVAL GATES -> VERIFICATION -> NEXT LOGICAL ACTION. Flag any consequential action as [APPROVAL REQUIRED].');
  } else if (classification.domain === 'reasoning') {
    lines.push('ADVANCED REASONING & CRITICAL THINKING MODE: Break down the problem, surface hidden assumptions, weigh alternatives/risks, and give a justified recommendation.');
  }

  if (memoryItems.length) {
    lines.push(
      'RETRIEVED PERSISTENT MEMORY (relevant context only):',
      ...memoryItems.slice(0, 6).map((m, i) => `${i + 1}. [${m.category || 'knowledge'}] ${m.content}`)
    );
  }

  if (researchSources.length) {
    lines.push(
      'VERIFIED RETRIEVED EVIDENCE (cite ONLY using [S1]..[Sn] and their exact DOI/PMID):',
      ...researchSources.slice(0, 6).map((s, i) => {
        const sid = s.sourceId || `S${i + 1}`;
        const abs = s.abstractText ? s.abstractText.slice(0, 1200) : (s.abstractSnippet || 'Abstract unavailable.');
        const ft = s.fullTextOpened && s.fullTextExcerpt ? ` | Open-Access Full-Text Excerpt: ${s.fullTextExcerpt.slice(0, 800)}` : '';
        return `[${sid}] ${s.title} (${s.journal}, ${s.year}) | Authors: ${s.authors} | DB: ${s.database} | Class: ${s.evidenceClass || 'peer_reviewed_verified'} | Relevance: ${s.relevanceScore ?? 'n/a'}${s.doi ? ' | DOI: ' + s.doi : ''}${s.pmid ? ' | PMID: ' + s.pmid : ''}${s.pmcid ? ' | PMCID: ' + s.pmcid : ''} | Abstract: ${abs}${ft}`;
      })
    );
  } else if (classification.needsResearch) {
    const failedInfo = Array.isArray(researchMeta?.databasesFailed) && researchMeta.databasesFailed.length
      ? ` Failed/unavailable databases: ${researchMeta.databasesFailed.map(d => `${d.database} (${d.error})`).join('; ')}.`
      : '';
    const rejectedInfo = researchMeta?.rejectedCount
      ? ` ${researchMeta.rejectedCount} unrelated/retracted candidate record(s) were rejected.`
      : '';
    lines.push(
      'VERIFIED RETRIEVED EVIDENCE: NONE (0 relevant peer-reviewed records passed verification).' + failedInfo + rejectedInfo,
      'MANDATORY ZERO-EVIDENCE RULE: Explicitly state at the start that no relevant peer-reviewed papers were retrieved for this query. Do NOT invent DOIs, PMIDs, or paper titles. Label any general textbook background clearly as "General Background (Unverified by Live Literature Retrieval)".'
    );
  }

  return lines.join('\n');
}
