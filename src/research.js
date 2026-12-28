// Actleo Master Brain — Verified Scientific Literature Retrieval Engine (v3)
// Integrates: Europe PMC (metadata + Open Access fullTextXML), PubMed E-utilities (esearch + esummary + efetch XML abstracts),
// Crossref (JATS abstracts + retraction/preprint checks), and OpenAlex (abstract_inverted_index reconstruction).
// - Scientific query planning with biological terminology, synonym expansion, and conversational filler removal
// - Multi-factor relevance scoring & domain rejection (drops off-topic keyword collisions & retracted works)
// - Honest per-database Tool Execution Ledger recording searched, retrieved, opened, verified, rejected, and failed sources
// - Strictly excludes Wikipedia, random blogs, and social media as scientific proof

const RESEARCH_TIMEOUT_MS = 10000;
const FULLTEXT_TIMEOUT_MS = 6500;
const MAX_FULLTEXT_FETCH = 2;

const STOPWORDS = new Set([
  'a', 'an', 'the', 'and', 'or', 'but', 'if', 'then', 'else', 'when', 'where', 'why', 'how', 'what', 'which', 'who',
  'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'can', 'could',
  'should', 'would', 'will', 'shall', 'may', 'might', 'must', 'about', 'into', 'over', 'after', 'before', 'between',
  'under', 'through', 'during', 'without', 'within', 'along', 'across', 'behind', 'beyond', 'plus', 'except', 'for',
  'from', 'with', 'that', 'this', 'these', 'those', 'their', 'there', 'here', 'such', 'than', 'also', 'very', 'more',
  'most', 'some', 'many', 'much', 'few', 'other', 'each', 'every', 'both', 'either', 'neither', 'explain', 'describe',
  'tell', 'give', 'show', 'find', 'search', 'list', 'compare', 'contrast', 'evaluate', 'analyze', 'analyse', 'review',
  'summarize', 'summarise', 'discuss', 'please', 'help', 'need', 'want', 'using', 'used', 'use', 'based', 'study',
  'studies', 'paper', 'papers', 'research', 'article', 'articles', 'literature', 'peer', 'reviewed', 'journal',
  'recent', 'latest', 'current', 'new', 'novel', 'effect', 'effects', 'role', 'mechanism', 'mechanisms', 'impact'
]);

const BIOTECH_SYNONYMS = [
  { re: /\bcrispr(?:-?cas9?)?\b/i, synonyms: ['CRISPR-Cas9', 'Cas9 endonuclease', 'genome editing'] },
  { re: /\boff[- ]?target\b/i, synonyms: ['off-target cleavage', 'guide RNA specificity'] },
  { re: /\bbase edit(?:ing|or)?\b/i, synonyms: ['cytosine base editor', 'adenine base editor'] },
  { re: /\bprime edit(?:ing|or)?\b/i, synonyms: ['prime editing', 'pegRNA'] },
  { re: /\bmrna vaccine\b|\bmrna\b.*\blnp\b|\blipid nanoparticle/i, synonyms: ['mRNA vaccine', 'lipid nanoparticle', 'LNP immunogenicity'] },
  { re: /\bcar[- ]?t\b/i, synonyms: ['chimeric antigen receptor T-cell', 'CAR-T'] },
  { re: /\bcytokine release syndrome\b|\bcrs\b/i, synonyms: ['cytokine release syndrome', 'IL-6', 'tocilizumab'] },
  { re: /\bphage therapy\b|\bbacteriophage\b/i, synonyms: ['bacteriophage therapy', 'antibiotic resistance'] },
  { re: /\bpseudomonas aeruginosa\b/i, synonyms: ['Pseudomonas aeruginosa', 'multidrug-resistant'] },
  { re: /\bpcr\b|\bqpcr\b|\brt-?pcr\b/i, synonyms: ['polymerase chain reaction', 'quantitative PCR'] },
  { re: /\benzyme kinetics\b|\bmichaelis[- ]?menten\b|\bamylase\b/i, synonyms: ['Michaelis-Menten kinetics', 'catalytic efficiency', 'enzyme immobilization'] },
  { re: /\belisa\b/i, synonyms: ['enzyme-linked immunosorbent assay'] },
  { re: /\bmonoclonal antibod/i, synonyms: ['monoclonal antibody', 'mAb'] },
  { re: /\bfermentation\b|\bbioprocess|\bbioreactor\b/i, synonyms: ['bioreactor fermentation', 'fed-batch bioprocess'] },
  { re: /\bgene therapy\b|\baav\b|\blentivir/i, synonyms: ['adeno-associated virus', 'gene delivery vector'] }
];

const BIOLOGICAL_DOMAIN_TERMS = /\b(biotech|biotechnology|biology|biological|molecular|cellular|genomic|genetics|gene|dna|rna|mrna|protein|peptide|enzyme|cataly|kinetic|kinetics|substrate|crispr|cas9|cas12|grna|pegrna|editing|pcr|elisa|assay|bacteria|bacterial|microbi|virus|viral|phage|bacteriophage|pathogen|antibiotic|antimicrobial|biofilm|immune|immunolog|antibody|antigen|cytokine|car-?t|t-?cell|lymphocyte|macrophage|vaccine|nanoparticle|lnp|liposome|plasmid|vector|transfect|transduc|aav|lentivirus|clinical|in vivo|in vitro|patient|therapy|therapeutic|drug|pharma|pharmac|toxic|oncolog|tumor|cancer|cell line|ferment|bioreactor|metabol|pathway|receptor|ligand|sequenc|transcriptom|proteom|histolog|pathology|biochem|amylase|polymerase|endonuclease|knockout|knock-in)\b/i;

const NON_BIOLOGICAL_COLLISION_RE = /\b(photovoltaic|solar cell|perovskite|lithium[- ]ion|battery cell|fuel cell|5g cellular|cellular network|wireless network|antenna|vector graphics|scalable vector|svg|support vector machine|word2vec|cultural heritage|popular culture|organizational culture|corporate culture|financial market|stock market|cryptocurrency|blockchain|real estate|bridge construction|concrete beam|aerospace|turbomachinery)\b/i;

async function fetchWithTimeout(url, timeoutMs = RESEARCH_TIMEOUT_MS, fetchFn = fetch, accept = 'application/json') {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    return await fetchFn(url, {
      signal: ctrl.signal,
      headers: {
        Accept: accept,
        'User-Agent': 'ActleoScientificResearch/3.0 (mailto:actleo-research@example.org)'
      }
    });
  } finally {
    clearTimeout(timer);
  }
}

function decodeXmlEntities(str) {
  return String(str || '')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&amp;/g, '&')
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'")
    .replace(/&#(\d+);/g, (_, n) => String.fromCharCode(Number(n)))
    .replace(/&#x([0-9a-f]+);/gi, (_, h) => String.fromCharCode(parseInt(h, 16)));
}

export function cleanText(raw, maxLen = 1800) {
  return decodeXmlEntities(String(raw || ''))
    .replace(/<[^>]+>/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, maxLen);
}

export function reconstructOpenAlexAbstract(invertedIndex, maxLen = 1800) {
  if (!invertedIndex || typeof invertedIndex !== 'object') return '';
  const positioned = [];
  for (const [word, positions] of Object.entries(invertedIndex)) {
    if (!Array.isArray(positions)) continue;
    for (const pos of positions) {
      if (Number.isInteger(pos) && pos >= 0 && pos < 2000) {
        positioned[pos] = word;
      }
    }
  }
  return positioned.filter(Boolean).join(' ').replace(/\s+/g, ' ').trim().slice(0, maxLen);
}

export function parsePubMedEfetchXml(xmlText) {
  const byPmid = new Map();
  const xml = String(xmlText || '');
  const articleRe = /<PubmedArticle\b[\s\S]*?<\/PubmedArticle>/gi;
  let match;
  while ((match = articleRe.exec(xml)) !== null) {
    const block = match[0];
    const pmidMatch = block.match(/<PMID[^>]*>(\d+)<\/PMID>/i);
    if (!pmidMatch) continue;
    const pmid = pmidMatch[1];

    const absParts = [];
    const absRe = /<AbstractText([^>]*)>([\s\S]*?)<\/AbstractText>/gi;
    let am;
    while ((am = absRe.exec(block)) !== null) {
      const labelMatch = am[1].match(/Label="([^"]+)"/i);
      const body = cleanText(am[2], 1200);
      if (body) absParts.push(labelMatch ? `${labelMatch[1]}: ${body}` : body);
    }

    const pubTypes = [];
    const ptRe = /<PublicationType[^>]*>([\s\S]*?)<\/PublicationType>/gi;
    let ptm;
    while ((ptm = ptRe.exec(block)) !== null) {
      const pt = cleanText(ptm[1], 80);
      if (pt) pubTypes.push(pt);
    }

    const pmcMatch = block.match(/<ArticleId\s+IdType="pmc"[^>]*>(PMC\d+)<\/ArticleId>/i);
    const isRetracted = pubTypes.some(t => /retracted publication|retraction/i.test(t));

    byPmid.set(pmid, {
      abstract: absParts.join(' ').slice(0, 1800),
      pubTypes,
      pmcid: pmcMatch ? pmcMatch[1] : null,
      isRetracted
    });
  }
  return byPmid;
}

export function extractFullTextExcerpts(fullTextXml, maxLen = 1600) {
  const xml = String(fullTextXml || '');
  if (!xml) return '';
  const sections = [];
  const secRe = /<sec\b[^>]*>([\s\S]*?)<\/sec>/gi;
  let m;
  while ((m = secRe.exec(xml)) !== null) {
    const secXml = m[1];
    const titleMatch = secXml.match(/<title[^>]*>([\s\S]*?)<\/title>/i);
    const title = titleMatch ? cleanText(titleMatch[1], 80) : '';
    if (/result|finding|discussion|conclusion|limitation|method/i.test(title)) {
      const body = cleanText(secXml.replace(/<title[^>]*>[\s\S]*?<\/title>/i, ''), 650);
      if (body.length > 60) {
        sections.push(`${title}: ${body}`);
      }
    }
    if (sections.join(' | ').length >= maxLen) break;
  }
  if (sections.length) return sections.join(' | ').slice(0, maxLen);
  // Fallback: extract body paragraphs
  const bodyMatch = xml.match(/<body[^>]*>([\s\S]*?)<\/body>/i);
  if (bodyMatch) return cleanText(bodyMatch[1], maxLen);
  return '';
}

function tokenizeTerms(text) {
  const raw = String(text || '')
    .toLowerCase()
    .replace(/[^a-z0-9\-\s]/g, ' ')
    .split(/\s+/)
    .filter(Boolean);
  const out = [];
  for (const w of raw) {
    if (w.includes('-')) {
      for (const part of w.split('-')) {
        if (part.length >= 3 && !STOPWORDS.has(part)) out.push(part);
      }
    } else if (w.length >= 3 && !STOPWORDS.has(w)) {
      out.push(w);
    }
  }
  return out;
}

export function buildScientificQueryPlan(rawQuery) {
  const original = String(rawQuery || '').trim().slice(0, 400);
  const tokens = tokenizeTerms(original);
  const uniqueTerms = [...new Set(tokens)];

  // Preserve compound scientific phrases & high-signal terms
  const matchedSynonyms = [];
  for (const entry of BIOTECH_SYNONYMS) {
    if (entry.re.test(original)) {
      for (const syn of entry.synonyms) {
        if (!matchedSynonyms.includes(syn)) matchedSynonyms.push(syn);
      }
    }
  }

  const isBiologicalQuery = BIOLOGICAL_DOMAIN_TERMS.test(original) || matchedSynonyms.length > 0;
  const coreTerms = uniqueTerms.slice(0, 8);
  const phraseQuery = coreTerms.join(' ') || original.slice(0, 120);

  // Build focused query for PubMed/Europe PMC (combine top core terms + up to 2 synonyms)
  let structuredQuery = phraseQuery;
  if (matchedSynonyms.length > 0) {
    const topSyn = matchedSynonyms.slice(0, 2).map(s => `"${s}"`).join(' OR ');
    const anchorTerms = coreTerms.slice(0, 4).join(' AND ');
    structuredQuery = anchorTerms ? `(${anchorTerms}) OR (${topSyn})` : topSyn;
  } else if (coreTerms.length >= 2) {
    structuredQuery = coreTerms.slice(0, 5).join(' AND ');
  }

  const expansionTokens = new Set([
    ...coreTerms,
    ...tokenizeTerms(matchedSynonyms.join(' '))
  ]);

  return {
    originalQuery: original,
    coreTerms,
    synonymsAdded: matchedSynonyms.slice(0, 4),
    isBiologicalQuery,
    phraseQuery: phraseQuery.slice(0, 180),
    structuredQuery: structuredQuery.slice(0, 260),
    allSearchTerms: [...expansionTokens]
  };
}

export function scorePaperRelevance(record, queryPlan) {
  const title = String(record.title || '').toLowerCase();
  const abstract = String(record.abstractText || '').toLowerCase();
  const journal = String(record.journal || '').toLowerCase();
  const fullText = String(record.fullTextExcerpt || '').toLowerCase();
  const combined = `${title} ${abstract} ${journal} ${fullText}`;

  if (record.isRetracted || /\bretracted\b|\bretraction of\b|\bwithdrawn\b/i.test(title)) {
    return { relevant: false, score: 0, reason: 'retracted_or_withdrawn' };
  }

  const strictBioAnchor = /\b(biotech|biotechnology|biology|biological|molecular|genomic|genetics|dna|rna|mrna|protein|peptide|enzyme|crispr|cas9|cas12|pcr|elisa|bacteria|microbi|virus|viral|phage|bacteriophage|pathogen|antibiotic|biofilm|immunolog|antibody|antigen|cytokine|car-?t|t-?cell|lymphocyte|vaccine|nanoparticle|lnp|plasmid|transfect|aav|lentivirus|clinical|in vivo|in vitro|patient|therapy|therapeutic|pharma|oncolog|tumor|cancer|bioreactor|biochem|amylase|polymerase|endonuclease)\b/i;
  if (queryPlan.isBiologicalQuery && NON_BIOLOGICAL_COLLISION_RE.test(combined) && !strictBioAnchor.test(`${abstract} ${journal}`)) {
    return { relevant: false, score: 0.05, reason: 'non_biological_domain_collision' };
  }

  const core = queryPlan.coreTerms.length ? queryPlan.coreTerms : tokenizeTerms(queryPlan.originalQuery);
  const expanded = queryPlan.allSearchTerms.length ? queryPlan.allSearchTerms : core;

  let coreTitleHits = 0;
  let coreAbstractHits = 0;
  let expandedHits = 0;
  const matchedTerms = [];

  for (const term of core) {
    const inTitle = title.includes(term);
    const inBody = abstract.includes(term) || fullText.includes(term);
    if (inTitle) { coreTitleHits++; matchedTerms.push(term); }
    else if (inBody) { coreAbstractHits++; matchedTerms.push(term); }
  }
  for (const term of expanded) {
    if (combined.includes(term)) expandedHits++;
  }

  const coreCoverage = core.length ? (coreTitleHits + coreAbstractHits) / core.length : 0;
  const expandedCoverage = expanded.length ? expandedHits / expanded.length : 0;
  const hasBiologicalContext = BIOLOGICAL_DOMAIN_TERMS.test(combined);

  // Reject single-generic-keyword title collision with no supporting biological context
  if (queryPlan.isBiologicalQuery && !hasBiologicalContext) {
    return { relevant: false, score: 0.1, reason: 'missing_biological_context' };
  }

  let score = (coreCoverage * 0.55) + (expandedCoverage * 0.25) + (coreTitleHits > 0 ? 0.1 : 0) + (record.hasRealAbstract ? 0.1 : 0);
  if (core.length >= 2 && (coreTitleHits + coreAbstractHits) < 2 && expandedHits < 2) {
    // Only 1 weak keyword match on a multi-concept query -> likely off-topic
    score = Math.min(score, 0.22);
  }

  score = Number(Math.min(1, Math.max(0, score)).toFixed(3));
  const minThreshold = core.length >= 2 ? 0.34 : 0.28;

  if (score < minThreshold) {
    return {
      relevant: false,
      score,
      matchedTerms: [...new Set(matchedTerms)],
      reason: `low_relevance_score (${score} < ${minThreshold})`
    };
  }

  return {
    relevant: true,
    score,
    matchedTerms: [...new Set(matchedTerms)],
    reason: 'accepted'
  };
}

export async function searchPeerReviewedLiterature(query, fetchFn = fetch) {
  const q = String(query || '').trim().slice(0, 400);
  if (!q) {
    return {
      ok: false,
      error: 'Query is required.',
      sources: [],
      rejectedSources: [],
      toolExecutionLog: [],
      databasesQueried: [],
      databasesSucceeded: [],
      databasesFailed: []
    };
  }

  const queryPlan = buildScientificQueryPlan(q);
  const candidates = [];
  const seenKeys = new Set();
  const providerErrors = {};
  const toolExecutionLog = [];

  const addCandidate = (rec) => {
    const key = rec.doi
      ? `doi:${rec.doi.toLowerCase()}`
      : rec.pmid
        ? `pmid:${rec.pmid}`
        : `t:${String(rec.title || '').toLowerCase().replace(/[^a-z0-9]/g, '').slice(0, 60)}`;
    if (seenKeys.has(key)) {
      // Merge richer abstract/pmcid into existing candidate if available
      const existing = candidates.find(c => c._dedupKey === key);
      if (existing) {
        if (!existing.hasRealAbstract && rec.hasRealAbstract) {
          existing.abstractText = rec.abstractText;
          existing.abstractSnippet = rec.abstractSnippet;
          existing.hasRealAbstract = true;
        }
        if (!existing.pmcid && rec.pmcid) existing.pmcid = rec.pmcid;
        if (!existing.pmid && rec.pmid) existing.pmid = rec.pmid;
        if (!existing.doi && rec.doi) existing.doi = rec.doi;
        if (rec.isOpenAccess) existing.isOpenAccess = true;
      }
      return false;
    }
    seenKeys.add(key);
    candidates.push({ ...rec, _dedupKey: key });
    return true;
  };

  // Run Europe PMC, PubMed (esearch+esummary+efetch), Crossref, and OpenAlex in parallel
  await Promise.all([
    // 1. Europe PMC
    (async () => {
      const start = Date.now();
      const entry = {
        database: 'Europe PMC',
        executed: true,
        querySent: queryPlan.structuredQuery,
        status: 'ok',
        httpStatus: null,
        latencyMs: 0,
        rawRetrieved: 0,
        abstractsRetrieved: 0,
        fullTextOpened: 0,
        accepted: 0,
        rejected: 0,
        error: null
      };
      try {
        const url = `https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=${encodeURIComponent(queryPlan.structuredQuery)}&format=json&pageSize=6&resultType=core`;
        const r = await fetchWithTimeout(url, RESEARCH_TIMEOUT_MS, fetchFn);
        entry.httpStatus = r.status;
        if (!r.ok) {
          entry.status = 'error';
          entry.error = `Europe PMC returned HTTP ${r.status}`;
          providerErrors.europePmc = entry.error;
        } else {
          const data = await r.json().catch(() => ({}));
          const rows = data?.resultList?.result || [];
          entry.rawRetrieved = rows.length;
          if (!rows.length) entry.status = 'empty';
          for (const p of rows) {
            const doi = p.doi ? String(p.doi).trim() : null;
            const pmid = p.pmid ? String(p.pmid).trim() : null;
            const pmcid = p.pmcid ? String(p.pmcid).trim() : null;
            const abs = cleanText(p.abstractText, 1800);
            const hasRealAbstract = abs.length >= 40;
            if (hasRealAbstract) entry.abstractsRetrieved++;
            const pubTypeStr = Array.isArray(p.pubTypeList?.pubType) ? p.pubTypeList.pubType.join(', ') : String(p.pubType || '');
            const isPreprint = /preprint/i.test(pubTypeStr) || String(p.source || '').toUpperCase() === 'PPR';
            const isRetracted = /retracted|retraction/i.test(pubTypeStr) || /\bretracted\b/i.test(String(p.title || ''));
            addCandidate({
              database: 'Europe PMC',
              evidenceClass: isPreprint ? 'preprint_not_peer_reviewed' : (hasRealAbstract ? 'peer_reviewed_verified' : 'metadata_only_no_abstract'),
              title: cleanText(p.title, 300) || 'Untitled record',
              authors: cleanText(p.authorString, 220) || 'Authors on publisher page',
              journal: cleanText(p.journalTitle || p.source || 'Peer-reviewed journal', 140),
              year: p.pubYear ? String(p.pubYear) : 'n.d.',
              doi,
              pmid,
              pmcid,
              isOpenAccess: String(p.isOpenAccess || '').toUpperCase() === 'Y' && Boolean(pmcid),
              isPreprint,
              isRetracted,
              verifiedIdentifier: Boolean(doi || pmid || pmcid),
              url: doi ? `https://doi.org/${doi}` : (pmid ? `https://pubmed.ncbi.nlm.nih.gov/${pmid}/` : (pmcid ? `https://europepmc.org/article/PMC/${pmcid}` : '')),
              hasRealAbstract,
              abstractText: abs,
              abstractSnippet: abs ? abs.slice(0, 420) : 'Abstract not returned by Europe PMC.',
              fullTextOpened: false,
              fullTextExcerpt: ''
            });
          }
        }
      } catch (err) {
        entry.status = err?.name === 'AbortError' ? 'timeout' : 'error';
        entry.error = err?.name === 'AbortError' ? 'Europe PMC request timed out' : (err?.message || 'Europe PMC request failed');
        providerErrors.europePmc = entry.error;
      } finally {
        entry.latencyMs = Date.now() - start;
        toolExecutionLog.push(entry);
      }
    })(),

    // 2. PubMed E-utilities (esearch + esummary + efetch XML for full abstracts)
    (async () => {
      const start = Date.now();
      const entry = {
        database: 'PubMed',
        executed: true,
        querySent: queryPlan.structuredQuery,
        status: 'ok',
        httpStatus: null,
        latencyMs: 0,
        rawRetrieved: 0,
        abstractsRetrieved: 0,
        fullTextOpened: 0,
        accepted: 0,
        rejected: 0,
        error: null
      };
      try {
        const esUrl = `https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&term=${encodeURIComponent(queryPlan.structuredQuery)}&retmode=json&retmax=5&sort=relevance`;
        const es = await fetchWithTimeout(esUrl, RESEARCH_TIMEOUT_MS, fetchFn);
        entry.httpStatus = es.status;
        if (!es.ok) {
          entry.status = 'error';
          entry.error = `PubMed esearch returned HTTP ${es.status}`;
          providerErrors.pubmed = entry.error;
        } else {
          const esData = await es.json().catch(() => ({}));
          const ids = esData?.esearchresult?.idlist || [];
          entry.rawRetrieved = ids.length;
          if (!ids.length) {
            entry.status = 'empty';
          } else {
            const idParam = encodeURIComponent(ids.join(','));
            const [sumRes, efetchRes] = await Promise.all([
              fetchWithTimeout(`https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id=${idParam}&retmode=json`, RESEARCH_TIMEOUT_MS, fetchFn),
              fetchWithTimeout(`https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=${idParam}&retmode=xml`, RESEARCH_TIMEOUT_MS, fetchFn, 'application/xml, text/xml')
                .catch(() => null)
            ]);
            const sumData = sumRes?.ok ? await sumRes.json().catch(() => ({})) : {};
            const efetchXml = efetchRes?.ok ? await efetchRes.text().catch(() => '') : '';
            const efetchMap = parsePubMedEfetchXml(efetchXml);

            for (const id of ids) {
              const item = sumData?.result?.[id];
              const ef = efetchMap.get(String(id));
              if (!item && !ef) continue;
              const doiObj = (item?.articleids || []).find(a => a.idtype === 'doi');
              const doi = doiObj?.value ? String(doiObj.value).trim() : null;
              const authors = Array.isArray(item?.authors)
                ? item.authors.slice(0, 4).map(a => a.name).join(', ')
                : 'Authors on PubMed';
              const abs = ef?.abstract || '';
              const hasRealAbstract = abs.length >= 40;
              if (hasRealAbstract) entry.abstractsRetrieved++;
              const isPreprint = (ef?.pubTypes || []).some(t => /preprint/i.test(t));
              const isRetracted = Boolean(ef?.isRetracted);
              addCandidate({
                database: 'PubMed',
                evidenceClass: isPreprint ? 'preprint_not_peer_reviewed' : (hasRealAbstract ? 'peer_reviewed_verified' : 'metadata_only_no_abstract'),
                title: cleanText(item?.title, 300) || `PubMed record ${id}`,
                authors,
                journal: cleanText(item?.fulljournalname || item?.source || 'PubMed Indexed Journal', 140),
                year: String(item?.pubdate || '').slice(0, 4) || 'n.d.',
                doi,
                pmid: String(id),
                pmcid: ef?.pmcid || null,
                isOpenAccess: Boolean(ef?.pmcid),
                isPreprint,
                isRetracted,
                verifiedIdentifier: true,
                url: `https://pubmed.ncbi.nlm.nih.gov/${id}/`,
                hasRealAbstract,
                abstractText: abs,
                abstractSnippet: abs ? abs.slice(0, 420) : `Abstract unavailable from PubMed efetch for PMID ${id}.`,
                fullTextOpened: false,
                fullTextExcerpt: ''
              });
            }
          }
        }
      } catch (err) {
        entry.status = err?.name === 'AbortError' ? 'timeout' : 'error';
        entry.error = err?.name === 'AbortError' ? 'PubMed request timed out' : (err?.message || 'PubMed request failed');
        providerErrors.pubmed = entry.error;
      } finally {
        entry.latencyMs = Date.now() - start;
        toolExecutionLog.push(entry);
      }
    })(),

    // 3. Crossref
    (async () => {
      const start = Date.now();
      const entry = {
        database: 'Crossref',
        executed: true,
        querySent: queryPlan.phraseQuery,
        status: 'ok',
        httpStatus: null,
        latencyMs: 0,
        rawRetrieved: 0,
        abstractsRetrieved: 0,
        fullTextOpened: 0,
        accepted: 0,
        rejected: 0,
        error: null
      };
      try {
        const crUrl = `https://api.crossref.org/works?query=${encodeURIComponent(queryPlan.phraseQuery)}&rows=5`;
        const cr = await fetchWithTimeout(crUrl, RESEARCH_TIMEOUT_MS, fetchFn);
        entry.httpStatus = cr.status;
        if (!cr.ok) {
          entry.status = 'error';
          entry.error = `Crossref returned HTTP ${cr.status}`;
          providerErrors.crossref = entry.error;
        } else {
          const cd = await cr.json().catch(() => ({}));
          const items = cd?.message?.items || [];
          entry.rawRetrieved = items.length;
          if (!items.length) entry.status = 'empty';
          for (const it of items) {
            const doi = it.DOI ? String(it.DOI).trim() : null;
            const title = Array.isArray(it.title) ? it.title[0] : (it.title || 'Untitled record');
            const journal = Array.isArray(it['container-title']) ? it['container-title'][0] : 'Crossref Scholarly Record';
            const year = it.published?.['date-parts']?.[0]?.[0] ? String(it.published['date-parts'][0][0]) : 'n.d.';
            const authors = Array.isArray(it.author)
              ? it.author.slice(0, 4).map(a => [a.given, a.family].filter(Boolean).join(' ')).join(', ')
              : 'Authors on publisher page';
            const abs = cleanText(it.abstract, 1800);
            const hasRealAbstract = abs.length >= 40;
            if (hasRealAbstract) entry.abstractsRetrieved++;
            const isPreprint = String(it.type || '').toLowerCase() === 'posted-content';
            const isRetracted = Boolean(it['update-to']?.some(u => /retract/i.test(String(u.type || '')))) || /\bretracted\b/i.test(String(title));
            addCandidate({
              database: 'Crossref',
              evidenceClass: isPreprint ? 'preprint_not_peer_reviewed' : (hasRealAbstract ? 'peer_reviewed_verified' : 'metadata_only_no_abstract'),
              title: cleanText(title, 300),
              authors,
              journal: cleanText(journal, 140),
              year,
              doi,
              pmid: null,
              pmcid: null,
              isOpenAccess: false,
              isPreprint,
              isRetracted,
              verifiedIdentifier: Boolean(doi),
              url: doi ? `https://doi.org/${doi}` : (it.URL || ''),
              hasRealAbstract,
              abstractText: abs,
              abstractSnippet: abs ? abs.slice(0, 420) : 'Abstract not indexed in Crossref metadata.',
              fullTextOpened: false,
              fullTextExcerpt: ''
            });
          }
        }
      } catch (err) {
        entry.status = err?.name === 'AbortError' ? 'timeout' : 'error';
        entry.error = err?.name === 'AbortError' ? 'Crossref request timed out' : (err?.message || 'Crossref request failed');
        providerErrors.crossref = entry.error;
      } finally {
        entry.latencyMs = Date.now() - start;
        toolExecutionLog.push(entry);
      }
    })(),

    // 4. OpenAlex (with abstract_inverted_index reconstruction)
    (async () => {
      const start = Date.now();
      const entry = {
        database: 'OpenAlex',
        executed: true,
        querySent: queryPlan.phraseQuery,
        status: 'ok',
        httpStatus: null,
        latencyMs: 0,
        rawRetrieved: 0,
        abstractsRetrieved: 0,
        fullTextOpened: 0,
        accepted: 0,
        rejected: 0,
        error: null
      };
      try {
        const oaUrl = `https://api.openalex.org/works?search=${encodeURIComponent(queryPlan.phraseQuery)}&per-page=5&mailto=ace-research@actleo.app`;
        const oa = await fetchWithTimeout(oaUrl, RESEARCH_TIMEOUT_MS, fetchFn);
        entry.httpStatus = oa.status;
        if (!oa.ok) {
          entry.status = 'error';
          entry.error = `OpenAlex returned HTTP ${oa.status}`;
          providerErrors.openAlex = entry.error;
        } else {
          const od = await oa.json().catch(() => ({}));
          const rows = od?.results || [];
          entry.rawRetrieved = rows.length;
          if (!rows.length) entry.status = 'empty';
          for (const w of rows) {
            const doi = w.doi ? String(w.doi).replace(/^https?:\/\/doi\.org\//i, '').trim() : null;
            const authors = Array.isArray(w.authorships)
              ? w.authorships.slice(0, 4).map(a => a?.author?.display_name).filter(Boolean).join(', ')
              : 'Authors on OpenAlex';
            const abs = reconstructOpenAlexAbstract(w.abstract_inverted_index, 1800);
            const hasRealAbstract = abs.length >= 40;
            if (hasRealAbstract) entry.abstractsRetrieved++;
            const isPreprint = String(w.type || '').toLowerCase() === 'preprint';
            const isRetracted = Boolean(w.is_retracted);
            addCandidate({
              database: 'OpenAlex',
              evidenceClass: isPreprint ? 'preprint_not_peer_reviewed' : (hasRealAbstract ? 'peer_reviewed_verified' : 'metadata_only_no_abstract'),
              title: cleanText(w.display_name || w.title, 300) || 'Untitled record',
              authors: authors || 'Authors on OpenAlex',
              journal: cleanText(w?.primary_location?.source?.display_name || 'OpenAlex Indexed Source', 140),
              year: w.publication_year ? String(w.publication_year) : 'n.d.',
              doi,
              pmid: w?.ids?.pmid ? String(w.ids.pmid).replace(/^https?:\/\/pubmed\.ncbi\.nlm\.nih\.gov\//i, '').replace(/\/$/, '') : null,
              pmcid: w?.ids?.pmcid ? String(w.ids.pmcid).replace(/^https?:\/\/.*\/(PMC\d+)\/?$/i, '$1') : null,
              isOpenAccess: Boolean(w?.open_access?.is_oa),
              isPreprint,
              isRetracted,
              verifiedIdentifier: Boolean(doi || w?.ids?.pmid),
              url: doi ? `https://doi.org/${doi}` : (w.id || ''),
              hasRealAbstract,
              abstractText: abs,
              abstractSnippet: abs ? abs.slice(0, 420) : `Abstract unavailable in OpenAlex (cited by ${w.cited_by_count ?? 0}).`,
              fullTextOpened: false,
              fullTextExcerpt: ''
            });
          }
        }
      } catch (err) {
        entry.status = err?.name === 'AbortError' ? 'timeout' : 'error';
        entry.error = err?.name === 'AbortError' ? 'OpenAlex request timed out' : (err?.message || 'OpenAlex request failed');
        providerErrors.openAlex = entry.error;
      } finally {
        entry.latencyMs = Date.now() - start;
        toolExecutionLog.push(entry);
      }
    })()
  ]);

  // Score & filter all candidates for scientific relevance
  const accepted = [];
  const rejectedSources = [];
  const logByDb = new Map(toolExecutionLog.map(e => [e.database, e]));

  for (const cand of candidates) {
    const rel = scorePaperRelevance(cand, queryPlan);
    const dbLog = logByDb.get(cand.database);
    if (!rel.relevant) {
      if (dbLog) dbLog.rejected += 1;
      rejectedSources.push({
        database: cand.database,
        title: cand.title,
        year: cand.year,
        doi: cand.doi,
        pmid: cand.pmid,
        relevanceScore: rel.score,
        reason: rel.reason
      });
    } else {
      if (dbLog) dbLog.accepted += 1;
      const cleanRec = { ...cand, relevanceScore: rel.score, matchedTerms: rel.matchedTerms };
      delete cleanRec._dedupKey;
      accepted.push(cleanRec);
    }
  }

  // Rank accepted sources: relevance score first, then real abstract, then peer-reviewed over preprint, then verified identifier
  accepted.sort((a, b) => {
    if (b.relevanceScore !== a.relevanceScore) return b.relevanceScore - a.relevanceScore;
    if (b.hasRealAbstract !== a.hasRealAbstract) return Number(b.hasRealAbstract) - Number(a.hasRealAbstract);
    if (a.isPreprint !== b.isPreprint) return Number(a.isPreprint) - Number(b.isPreprint);
    return Number(b.verifiedIdentifier) - Number(a.verifiedIdentifier);
  });

  const topSources = accepted.slice(0, 6);

  // Open & extract full text from Europe PMC for up to MAX_FULLTEXT_FETCH top open-access PMC articles
  const oaCandidates = topSources.filter(s => s.pmcid && /^PMC\d+$/i.test(s.pmcid)).slice(0, MAX_FULLTEXT_FETCH);
  if (oaCandidates.length) {
    await Promise.all(oaCandidates.map(async (src) => {
      try {
        const ftRes = await fetchWithTimeout(
          `https://www.ebi.ac.uk/europepmc/webservices/rest/${encodeURIComponent(src.pmcid)}/fullTextXML`,
          FULLTEXT_TIMEOUT_MS,
          fetchFn,
          'application/xml, text/xml'
        );
        if (!ftRes.ok) return;
        const xml = await ftRes.text().catch(() => '');
        const excerpt = extractFullTextExcerpts(xml, 1600);
        if (excerpt.length >= 80) {
          src.fullTextOpened = true;
          src.fullTextExcerpt = excerpt;
          const dbLog = logByDb.get(src.database) || logByDb.get('Europe PMC');
          if (dbLog) dbLog.fullTextOpened += 1;
        }
      } catch (_) {}
    }));
  }

  // Assign stable citation IDs S1..Sn
  const finalSources = topSources.map((s, idx) => ({
    sourceId: `S${idx + 1}`,
    ...s
  }));

  const dbOrder = ['Europe PMC', 'PubMed', 'Crossref', 'OpenAlex'];
  toolExecutionLog.sort((a, b) => dbOrder.indexOf(a.database) - dbOrder.indexOf(b.database));
  const databasesQueried = toolExecutionLog.filter(e => e.executed).map(e => e.database);
  const databasesSucceeded = toolExecutionLog.filter(e => e.status === 'ok' || e.status === 'empty').map(e => e.database);
  const databasesFailed = toolExecutionLog.filter(e => e.status === 'error' || e.status === 'timeout').map(e => ({
    database: e.database,
    status: e.status,
    error: e.error
  }));

  const allFailed = databasesSucceeded.length === 0 && databasesFailed.length > 0;

  return {
    ok: !allFailed,
    query: q,
    queryPlan,
    databasesQueried,
    databasesSucceeded,
    databasesFailed,
    sourceCount: finalSources.length,
    rejectedCount: rejectedSources.length,
    abstractsRetrievedCount: finalSources.filter(s => s.hasRealAbstract).length,
    fullTextOpenedCount: finalSources.filter(s => s.fullTextOpened).length,
    sources: finalSources,
    rejectedSources: rejectedSources.slice(0, 12),
    providerErrors,
    toolExecutionLog,
    epistemicNote: allFailed
      ? `All scientific databases failed or timed out (${databasesFailed.map(d => `${d.database}: ${d.error}`).join('; ')}). No external literature could be verified.`
      : finalSources.length
        ? `Verified ${finalSources.length} relevant record(s) across ${databasesSucceeded.join(', ')} (${finalSources.filter(s => s.hasRealAbstract).length} with abstracts, ${finalSources.filter(s => s.fullTextOpened).length} with open-access full text; ${rejectedSources.length} off-topic/retracted records rejected).`
        : `Searched ${databasesSucceeded.join(', ')} and found 0 relevant peer-reviewed records (${rejectedSources.length} unrelated candidate(s) rejected). Do not treat unverified AI text as established scientific fact.`
  };
}
