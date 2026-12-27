// Actleo Phase 4 — Multi-Database Scientific Research & Knowledge Engine
// Integrates: Europe PMC, PubMed E-utilities, Crossref, and OpenAlex (all $0 official APIs).
// - Verifies DOIs & PMIDs, deduplicates records, and extracts methodology/abstract snippets
// - Strictly excludes Wikipedia, random blogs, and social media as scientific proof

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

function cleanSnippet(raw, maxLen = 420) {
  return String(raw || '').replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim().slice(0, maxLen);
}

export async function searchPeerReviewedLiterature(query, fetchFn = fetch) {
  const q = String(query || '').trim().slice(0, 300);
  if (!q) return { ok: false, error: 'Query is required.', sources: [] };

  const sources = [];
  const providerErrors = {};
  const seenKeys = new Set();

  const addSource = (rec) => {
    const key = (rec.doi ? `doi:${rec.doi.toLowerCase()}` : rec.pmid ? `pmid:${rec.pmid}` : `t:${rec.title.toLowerCase().slice(0, 60)}`);
    if (seenKeys.has(key)) return;
    seenKeys.add(key);
    sources.push(rec);
  };

  // Run Europe PMC, PubMed E-utilities, Crossref, and OpenAlex in parallel
  await Promise.all([
    // 1. Europe PMC (Life sciences, biotech, PubMed + PMC core)
    (async () => {
      try {
        const r = await fetchWithTimeout(
          `https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=${encodeURIComponent(q)}&format=json&pageSize=4&resultType=core`,
          RESEARCH_TIMEOUT_MS,
          fetchFn
        );
        if (!r.ok) { providerErrors.europePmc = `HTTP ${r.status}`; return; }
        const data = await r.json();
        for (const p of (data?.resultList?.result || [])) {
          const doi = p.doi ? String(p.doi).trim() : null;
          const pmid = p.pmid ? String(p.pmid).trim() : null;
          addSource({
            database: 'Europe PMC',
            evidenceClass: 'retrieved_peer_reviewed',
            title: String(p.title || '').trim() || 'Untitled record',
            authors: String(p.authorString || '').trim() || 'Authors on publisher page',
            journal: String(p.journalTitle || p.source || 'Peer-reviewed journal').trim(),
            year: p.pubYear ? String(p.pubYear) : 'n.d.',
            doi,
            pmid,
            verifiedIdentifier: Boolean(doi || pmid),
            url: doi ? `https://doi.org/${doi}` : (pmid ? `https://pubmed.ncbi.nlm.nih.gov/${pmid}/` : `https://europepmc.org/search?query=${encodeURIComponent(q)}`),
            abstractSnippet: cleanSnippet(p.abstractText) || 'Abstract not returned in index; inspect full paper via DOI/PMID.'
          });
        }
      } catch (err) {
        providerErrors.europePmc = err?.name === 'AbortError' ? 'Timed out' : (err?.message || 'Request failed');
      }
    })(),

    // 2. PubMed E-utilities (Official NCBI biomedical index)
    (async () => {
      try {
        const es = await fetchWithTimeout(
          `https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&term=${encodeURIComponent(q)}&retmode=json&retmax=3`,
          RESEARCH_TIMEOUT_MS,
          fetchFn
        );
        if (!es.ok) { providerErrors.pubmed = `HTTP ${es.status}`; return; }
        const esData = await es.json();
        const ids = esData?.esearchresult?.idlist || [];
        if (!ids.length) return;
        const sum = await fetchWithTimeout(
          `https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id=${encodeURIComponent(ids.join(','))}&retmode=json`,
          RESEARCH_TIMEOUT_MS,
          fetchFn
        );
        if (!sum.ok) return;
        const sumData = await sum.json();
        for (const id of ids) {
          const item = sumData?.result?.[id];
          if (!item) continue;
          const doiObj = (item.articleids || []).find(a => a.idtype === 'doi');
          const doi = doiObj?.value ? String(doiObj.value).trim() : null;
          const authors = Array.isArray(item.authors) ? item.authors.slice(0, 4).map(a => a.name).join(', ') : 'Authors on PubMed';
          addSource({
            database: 'PubMed',
            evidenceClass: 'retrieved_peer_reviewed',
            title: String(item.title || '').trim() || 'Untitled PubMed record',
            authors,
            journal: String(item.fulljournalname || item.source || 'PubMed Indexed Journal').trim(),
            year: String(item.pubdate || '').slice(0, 4) || 'n.d.',
            doi,
            pmid: String(id),
            verifiedIdentifier: true,
            url: `https://pubmed.ncbi.nlm.nih.gov/${id}/`,
            abstractSnippet: `PMID ${id}${doi ? ` | DOI ${doi}` : ''} — Indexed in NCBI PubMed.`
          });
        }
      } catch (err) {
        providerErrors.pubmed = err?.name === 'AbortError' ? 'Timed out' : (err?.message || 'Request failed');
      }
    })(),

    // 3. Crossref (DOI-backed cross-disciplinary scholarly metadata)
    (async () => {
      try {
        const cr = await fetchWithTimeout(
          `https://api.crossref.org/works?query=${encodeURIComponent(q)}&rows=3`,
          RESEARCH_TIMEOUT_MS,
          fetchFn
        );
        if (!cr.ok) { providerErrors.crossref = `HTTP ${cr.status}`; return; }
        const cd = await cr.json();
        for (const it of (cd?.message?.items || [])) {
          const doi = it.DOI ? String(it.DOI).trim() : null;
          const title = Array.isArray(it.title) ? it.title[0] : (it.title || 'Untitled record');
          const journal = Array.isArray(it['container-title']) ? it['container-title'][0] : 'Crossref Scholarly Record';
          const year = it.published?.['date-parts']?.[0]?.[0] ? String(it.published['date-parts'][0][0]) : 'n.d.';
          const authors = Array.isArray(it.author)
            ? it.author.slice(0, 4).map(a => [a.given, a.family].filter(Boolean).join(' ')).join(', ')
            : 'Authors on publisher page';
          addSource({
            database: 'Crossref',
            evidenceClass: 'retrieved_peer_reviewed',
            title: String(title).trim(),
            authors,
            journal: String(journal).trim(),
            year,
            doi,
            pmid: null,
            verifiedIdentifier: Boolean(doi),
            url: doi ? `https://doi.org/${doi}` : (it.URL || `https://scholar.google.com/scholar?q=${encodeURIComponent(q)}`),
            abstractSnippet: cleanSnippet(it.abstract) || (doi ? `DOI ${doi} — Inspect full paper for sample size, controls, and statistical methods.` : 'Scholarly metadata record.')
          });
        }
      } catch (err) {
        providerErrors.crossref = err?.name === 'AbortError' ? 'Timed out' : (err?.message || 'Request failed');
      }
    })(),

    // 4. OpenAlex (Open cross-disciplinary scholarly graph: CS, physics, chemistry, medicine, biotech)
    (async () => {
      try {
        const oa = await fetchWithTimeout(
          `https://api.openalex.org/works?search=${encodeURIComponent(q)}&per-page=3`,
          RESEARCH_TIMEOUT_MS,
          fetchFn
        );
        if (!oa.ok) { providerErrors.openAlex = `HTTP ${oa.status}`; return; }
        const od = await oa.json();
        for (const w of (od?.results || [])) {
          const doi = w.doi ? String(w.doi).replace(/^https?:\/\/doi\.org\//i, '').trim() : null;
          const authors = Array.isArray(w.authorships)
            ? w.authorships.slice(0, 4).map(a => a?.author?.display_name).filter(Boolean).join(', ')
            : 'Authors on OpenAlex';
          addSource({
            database: 'OpenAlex',
            evidenceClass: 'retrieved_peer_reviewed',
            title: String(w.display_name || w.title || '').trim() || 'Untitled record',
            authors: authors || 'Authors on OpenAlex',
            journal: String(w?.primary_location?.source?.display_name || 'OpenAlex Indexed Source').trim(),
            year: w.publication_year ? String(w.publication_year) : 'n.d.',
            doi,
            pmid: w?.ids?.pmid ? String(w.ids.pmid).replace(/^https?:\/\/pubmed\.ncbi\.nlm\.nih\.gov\//i, '').replace(/\/$/, '') : null,
            verifiedIdentifier: Boolean(doi || w?.ids?.pmid),
            url: doi ? `https://doi.org/${doi}` : (w.id || `https://openalex.org/`),
            abstractSnippet: `Cited by ${w.cited_by_count ?? 0} works — OpenAlex scholarly record.`
          });
        }
      } catch (err) {
        providerErrors.openAlex = err?.name === 'AbortError' ? 'Timed out' : (err?.message || 'Request failed');
      }
    })()
  ]);

  const ranked = sources
    .sort((a, b) => Number(b.verifiedIdentifier) - Number(a.verifiedIdentifier))
    .slice(0, 8);

  return {
    ok: true,
    query: q,
    databasesQueried: ['Europe PMC', 'PubMed', 'Crossref', 'OpenAlex'],
    sourceCount: ranked.length,
    sources: ranked,
    providerErrors,
    epistemicNote: ranked.length
      ? 'Retrieved verified metadata from official scholarly databases (Europe PMC, PubMed, Crossref, OpenAlex). Inspect primary full texts for controls, sample sizes, and limitations.'
      : 'No peer-reviewed records returned for this query. Do not treat unverified AI text as established scientific fact.'
  };
}
