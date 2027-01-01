// ACE — Peer-Reviewed Literature Search (PubMed + Europe PMC)

export async function searchPeerReviewedLiterature(query, fetchFn = fetch) {
  const q = String(query || '').trim();
  if (!q) return { ok: false, error: 'Query is required.', sources: [], sourceCount: 0 };

  try {
    const url = `https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=${encodeURIComponent(q)}&format=json&pageSize=6&resultType=core`;
    const res = await fetchFn(url, { headers: { Accept: 'application/json' } });
    if (!res.ok) return { ok: false, error: `EuropePMC HTTP ${res.status}`, sources: [], sourceCount: 0 };
    const data = await res.json();
    const list = data?.resultList?.result || [];
    const sources = list.map(item => ({
      title: item.title || 'Untitled',
      authors: item.authorString || '',
      journal: item.journalTitle || '',
      year: item.pubYear || '',
      pmid: item.pmid || '',
      doi: item.doi || '',
      url: item.pmid ? `https://pubmed.ncbi.nlm.nih.gov/${item.pmid}/` : (item.doi ? `https://doi.org/${item.doi}` : ''),
      abstract: String(item.abstractText || '').slice(0, 600)
    }));
    return { ok: true, query: q, sourceCount: sources.length, sources };
  } catch (err) {
    return { ok: false, error: err?.message || 'Literature search failed.', sources: [], sourceCount: 0 };
  }
}
