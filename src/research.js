// Actleo Phase 3 — Peer-Reviewed Scientific Literature Retrieval
// Prioritizes primary peer-reviewed literature (Europe PMC / PubMed & Crossref).
// Explicitly excludes Wikipedia, random blogs, and social media as scientific proof.

const RESEARCH_TIMEOUT_MS = 10000;

async function fetchWithTimeout(url, timeoutMs = RESEARCH_TIMEOUT_MS, fetchFn = fetch) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    return await fetchFn(url, { signal: ctrl.signal, headers: { Accept: 'application/json' } });
  } finally {
    clearTimeout(timer);
  }
}

export async function searchPeerReviewedLiterature(query, fetchFn = fetch) {
  const q = String(query || '').trim().slice(0, 300);
  if (!q) return { ok: false, error: 'Query is required.', sources: [] };

  const sources = [];
  const providerErrors = {};

  // 1. Europe PMC (indexes PubMed, PMC, peer-reviewed life sciences & biotech)
  try {
    const r = await fetchWithTimeout(
      `https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=${encodeURIComponent(q)}&format=json&pageSize=5&resultType=core`,
      RESEARCH_TIMEOUT_MS,
      fetchFn
    );
    if (r.ok) {
      const data = await r.json();
      const items = data?.resultList?.result || [];
      for (const p of items) {
        const doi = p.doi ? String(p.doi).trim() : null;
        const pmid = p.pmid ? String(p.pmid).trim() : null;
        const url = doi
          ? `https://doi.org/${doi}`
          : (pmid ? `https://pubmed.ncbi.nlm.nih.gov/${pmid}/` : `https://europepmc.org/search?query=${encodeURIComponent(q)}`);
        const abstractSnippet = String(p.abstractText || '').replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim().slice(0, 320);
        sources.push({
          database: 'Europe PMC',
          evidenceClass: 'retrieved_peer_reviewed',
          title: String(p.title || '').trim() || 'Untitled record',
          authors: String(p.authorString || '').trim() || 'Authors on publisher page',
          journal: String(p.journalTitle || p.source || 'Peer-reviewed journal').trim(),
          year: p.pubYear ? String(p.pubYear) : 'n.d.',
          doi,
          pmid,
          url,
          abstractSnippet: abstractSnippet || 'Abstract not included in index response; open source URL to inspect full methodology.'
        });
      }
    } else {
      providerErrors.europePmc = `HTTP ${r.status}`;
    }
  } catch (err) {
    providerErrors.europePmc = err?.name === 'AbortError' ? 'Timed out' : (err?.message || 'Request failed');
  }

  // 2. Crossref (DOI-backed peer-reviewed scholarly metadata)
  if (sources.length < 4) {
    try {
      const cr = await fetchWithTimeout(
        `https://api.crossref.org/works?query=${encodeURIComponent(q)}&rows=4`,
        RESEARCH_TIMEOUT_MS,
        fetchFn
      );
      if (cr.ok) {
        const cd = await cr.json();
        const items = cd?.message?.items || [];
        const seenDois = new Set(sources.map(s => (s.doi || '').toLowerCase()).filter(Boolean));
        for (const it of items) {
          const doi = it.DOI ? String(it.DOI).trim() : null;
          if (doi && seenDois.has(doi.toLowerCase())) continue;
          if (doi) seenDois.add(doi.toLowerCase());
          const title = Array.isArray(it.title) ? it.title[0] : (it.title || 'Untitled record');
          const journal = Array.isArray(it['container-title']) ? it['container-title'][0] : 'Crossref Scholarly Record';
          const year = it.published?.['date-parts']?.[0]?.[0] ? String(it.published['date-parts'][0][0]) : 'n.d.';
          const authors = Array.isArray(it.author)
            ? it.author.slice(0, 4).map(a => [a.given, a.family].filter(Boolean).join(' ')).join(', ')
            : 'Authors on publisher page';
          sources.push({
            database: 'Crossref',
            evidenceClass: 'retrieved_peer_reviewed',
            title: String(title).trim(),
            authors,
            journal: String(journal).trim(),
            year,
            doi,
            pmid: null,
            url: doi ? `https://doi.org/${doi}` : (it.URL || `https://scholar.google.com/scholar?q=${encodeURIComponent(q)}`),
            abstractSnippet: doi
              ? `DOI ${doi} — Inspect full paper for sample size, controls, and statistical methods.`
              : 'Scholarly publication metadata record.'
          });
        }
      } else {
        providerErrors.crossref = `HTTP ${cr.status}`;
      }
    } catch (err) {
      providerErrors.crossref = err?.name === 'AbortError' ? 'Timed out' : (err?.message || 'Request failed');
    }
  }

  return {
    ok: true,
    query: q,
    sourceCount: sources.length,
    sources: sources.slice(0, 6),
    providerErrors,
    epistemicNote: sources.length
      ? 'Retrieved metadata from peer-reviewed indexes (Europe PMC / Crossref). Read the primary paper to verify controls, sample size, and limitations.'
      : 'No peer-reviewed records returned for this query. Do not treat unverified AI text as established scientific fact.'
  };
}
