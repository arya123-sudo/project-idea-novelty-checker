// Project Idea Novelty Checker — static (GitHub Pages) version.
// Evidence base: LIVE research papers + GitHub, searched from the browser,
// PLUS a clearly-labelled department sample corpus (dept_data.json, 36
// projects with precomputed embeddings) shown in its own section. The
// sample stands in until the department provides its real project archive;
// swapping in the real archive is a data-file change only. The headline
// novelty score is computed from the live sources, exactly as before.
// Scoring mirrors the FastAPI server: query text = "{title}. {abstract}",
// L2-normalised MiniLM embeddings, cosine = dot product,
// novelty = round(100*(1-max_similarity),1) clamped, duplicate threshold
// 0.55, same verdict bands and explanation wording pattern.
import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2';

// Single-threaded WASM is the most compatible mode for phone browsers and
// in-app webviews (multi-threaded WASM needs cross-origin isolation, which
// GitHub Pages does not provide for SharedArrayBuffer in every browser).
if (env.backends?.onnx?.wasm) env.backends.onnx.wasm.numThreads = 1;

const DUPLICATE_THRESHOLD = 0.55; // operating point from the 60-pair evaluation
const STOPWORDS = new Set("a an the of for to in on and or with using use used based system systems application app project model models data user users time one two new also can will helps help early many much different inside within among across via per".split(" "));

const $ = id => document.getElementById(id);
let extractor = null;  // transformers.js pipeline
const DIM = 384;

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function sharedTerms(queryText, matchText, n = 6) {
  // Port of app/main.py shared_terms()
  const words = t => (t.toLowerCase().match(/[a-z]{3,}/g) || []).filter(w => !STOPWORDS.has(w));
  const q = new Set(words(queryText));
  const seen = new Set(); const out = [];
  for (const w of words(matchText)) {
    if (!seen.has(w)) { seen.add(w); if (q.has(w)) out.push(w); }
  }
  return out.slice(0, n);
}

function verdictFor(score) {
  if (score >= 70) return "Highly Novel";
  if (score >= 45) return "Moderately Novel — differentiate clearly from the closest matches";
  return "Low Novelty — very similar work already exists";
}

const sleep = ms => new Promise(r => setTimeout(r, ms));

async function loadModel(onStatus) {
  // No-op when the model is already loaded (e.g. background preload done).
  if (extractor) return;
  // One attempt in flight at a time: if preload and a click race, both
  // callers share the same promise instead of downloading twice.
  if (loadModel._inFlight) return loadModel._inFlight;
  const run = (async () => {
    $('modelbar').style.display = 'block';
    // The ~25 MB model download is the most common first-load failure on
    // mobile networks / in-app webviews, so try up to 3 times with
    // increasing delays and say so in the status line each time.
    const delays = [0, 1000, 3000];
    let lastErr = null;
    for (let i = 0; i < delays.length; i++) {
      if (delays[i]) await sleep(delays[i]);
      onStatus(i === 0
        ? 'Downloading + loading the MiniLM model in your browser (first check only, ~25 MB)…'
        : `Model download failed, retrying (${i + 1}/3)…`);
      try {
        extractor = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2', { quantized: true });
        $('modelbar').style.display = 'none';
        return;
      } catch (e) {
        lastErr = e;
        console.error('Model load attempt', i + 1, 'failed:', e);
      }
    }
    $('modelbar').style.display = 'none';
    throw new Error('Could not download the MiniLM model — check your connection and try again');
  })();
  loadModel._inFlight = run;
  try { await run; } finally { loadModel._inFlight = null; }
}

// Load the model in the background as soon as the page loads, so it is
// usually already ready when the user taps Check Novelty. A preload
// failure must NOT alert — just say so in the status line and let the
// click handler retry.
function preloadModel() {
  const status = t => { const el = $('status'); if (el) el.textContent = t; };
  status('Loading the model in the background…');
  loadModel(status).then(() => {
    status('Model ready — enter a title and abstract and tap Check Novelty.');
  }).catch(() => {
    status("Model didn't load yet — it will retry when you tap Check Novelty.");
  });
}
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', preloadModel);
else preloadModel();

async function embed(text) {
  const out = await extractor(text, { pooling: 'mean', normalize: true });
  return out.data; // Float32Array(384), L2-normalised
}

async function embedBatch(texts) {
  // One batched pass; returns array of Float32Array(384), L2-normalised.
  if (!texts.length) return [];
  const out = await extractor(texts, { pooling: 'mean', normalize: true });
  const vecs = [];
  for (let i = 0; i < texts.length; i++) vecs.push(out.data.slice(i * DIM, (i + 1) * DIM));
  return vecs;
}

function cosine(qv, v) {
  let s = 0; for (let j = 0; j < DIM; j++) s += qv[j] * v[j];
  return s;
}

async function rerank(candidates, qv, keep = 3) {
  // Embed every candidate ("{title}. {abstract}", title alone when no
  // abstract) and keep the top-`keep` by cosine — same as the server flow.
  const pool = candidates.filter(c => c.title);
  if (!pool.length) return [];
  const vecs = await embedBatch(pool.map(c => c.abstract ? `${c.title}. ${c.abstract}` : c.title));
  return pool.map((c, i) => ({ ...c, similarity: Math.round(cosine(qv, vecs[i]) * 10000) / 10000 }))
    .sort((a, b) => b.similarity - a.similarity).slice(0, keep);
}

// ---- Department sample corpus (own section, fail-soft) ----
// Loaded once from dept_data.json (same folder). If it fails to load, the
// department section simply stays hidden — it must never break the check.
let deptCorpus = null;
async function loadDeptCorpus() {
  if (deptCorpus) return deptCorpus;
  const r = await fetch('dept_data.json');
  if (!r.ok) throw new Error('dept corpus HTTP ' + r.status);
  const rows = await r.json();
  deptCorpus = rows.filter(x => x.title && Array.isArray(x.embedding));
  return deptCorpus;
}

async function departmentMatches(queryText, qv) {
  const rows = await loadDeptCorpus();
  return rows.map(x => ({
    title: x.title, abstract: x.abstract || '', year: x.year ?? null,
    similarity: Math.round(cosine(qv, x.embedding) * 10000) / 10000,
    shared_terms: sharedTerms(queryText, `${x.title}. ${x.abstract || ''}`),
  })).sort((a, b) => b.similarity - a.similarity);
}

function renderDepartment(dept) {
  const box = $('dept');
  if (!box || !dept.length) { if (box) box.classList.add('hidden'); return; }
  const top = dept[0];
  const pct = Math.round(top.similarity * 100);
  const thr = Math.round(DUPLICATE_THRESHOLD * 100);
  $('dept-verdict').innerHTML = top.similarity >= DUPLICATE_THRESHOLD
    ? `Closest department project: <b>“${esc(top.title)}”</b> at <b>${pct}%</b> similarity — <b style="color:#e74c3c">above the ${thr}% duplicate threshold</b>. Against the department's own past projects, this idea would read as already done here.`
    : `Closest department project: <b>“${esc(top.title)}”</b> at <b>${pct}%</b> similarity — <b style="color:#2ecc71">below the ${thr}% duplicate threshold</b>. No near-duplicate in the department sample; differentiate against this match.`;
  $('dept-matches').innerHTML = dept.slice(0, 3).map(m => `
    <div class="match"><span class="sim" style="color:${m.similarity >= 0.7 ? '#e74c3c' : m.similarity >= 0.45 ? '#f5b942' : '#2ecc71'}">${Math.round(m.similarity * 100)}% similar</span>
    <span class="src">Department${m.year ? ' · ' + esc(m.year) : ''}</span><b>${esc(m.title)}</b>
    <div class="abs">${esc((m.abstract || '').slice(0, 220))}</div>
    ${(m.shared_terms && m.shared_terms.length) ? `<div style="margin-top:4px">${m.shared_terms.map(t => `<span class="chip">${esc(t)}</span>`).join('')}</div>` : ''}</div>`).join('');
  box.classList.remove('hidden');
}

function keywords(title, n = 6) {
  return (title.toLowerCase().match(/[a-z]{3,}/g) || []).filter(w => !STOPWORDS.has(w)).slice(0, n);
}

// ---- Live sources. Each returns raw candidates and fails soft. ----

async function fetchOpenAlex(title) {
  try {
    const q = encodeURIComponent(title);
    const r = await fetch(`https://api.openalex.org/works?search=${q}&per-page=10`);
    if (!r.ok) return [];
    const d = await r.json();
    return (d.results || []).map(w => {
      let abstract = '';
      const inv = w.abstract_inverted_index;
      if (inv) {
        const words = [];
        for (const [word, positions] of Object.entries(inv))
          for (const p of positions) words[p] = word;
        abstract = words.join(' ');
      }
      return {
        source: 'OpenAlex', title: w.title || w.display_name || '', abstract,
        year: w.publication_year ?? null,
        venue: w.primary_location?.source?.display_name || null,
        url: w.doi || w.primary_location?.landing_page_url || w.id || null,
      };
    });
  } catch (e) { return []; }
}

async function fetchSemanticScholar(title) {
  try {
    const q = encodeURIComponent(title);
    const r = await fetch(`https://api.semanticscholar.org/graph/v1/paper/search?query=${q}&limit=10&fields=title,abstract,year,venue,url,externalIds`);
    if (!r.ok) return [];
    const d = await r.json();
    return (d.data || []).map(p => ({
      source: 'Semantic Scholar', title: p.title || '', abstract: p.abstract || '',
      year: p.year ?? null, venue: p.venue || null, url: p.url || null,
    }));
  } catch (e) { return []; }
}

async function fetchCrossref(title, abstract) {
  // Crossref indexes IEEE-venue papers (IEEE Xplore's own API needs a paid
  // key), so this is the channel through which IEEE papers surface.
  try {
    const q = encodeURIComponent(`${title} ${(abstract || '').slice(0, 200)}`);
    const r = await fetch(`https://api.crossref.org/works?query.bibliographic=${q}&rows=10&select=title,abstract,container-title,URL,DOI,published,issued`);
    if (!r.ok) return [];
    const d = await r.json();
    return (d.message?.items || []).map(it => ({
      source: 'Crossref (incl. IEEE venues)',
      title: (it.title && it.title[0]) || '',
      abstract: (it.abstract || '').replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim(),
      year: it.published?.['date-parts']?.[0]?.[0] ?? it.issued?.['date-parts']?.[0]?.[0] ?? null,
      venue: (it['container-title'] && it['container-title'][0]) || null,
      url: it.URL || (it.DOI ? `https://doi.org/${it.DOI}` : null),
    }));
  } catch (e) { return []; }
}

async function fetchArxiv(title) {
  // arXiv's API may be blocked by CORS in some browsers — fail soft silently.
  try {
    const kws = keywords(title);
    if (!kws.length) return [];
    const q = encodeURIComponent(kws.map(k => `all:${k}`).join(' AND '));
    const r = await fetch(`https://export.arxiv.org/api/query?search_query=${q}&start=0&max_results=8`);
    if (!r.ok) return [];
    const xml = new DOMParser().parseFromString(await r.text(), 'text/xml');
    const entries = xml.getElementsByTagName('entry');
    const out = [];
    for (const e of entries) {
      const get = tag => e.getElementsByTagName(tag)[0]?.textContent?.trim().replace(/\s+/g, ' ') || '';
      const idUrl = get('id');
      const published = get('published');
      out.push({
        source: 'arXiv', title: get('title'), abstract: get('summary'),
        year: published ? new Date(published).getFullYear() : null,
        venue: null, url: idUrl || null,
      });
    }
    return out;
  } catch (e) { return []; }
}

async function fetchGithub(title) {
  try {
    const q = encodeURIComponent(title);
    const r = await fetch(`https://api.github.com/search/repositories?q=${q}&per_page=10`,
      { headers: { 'Accept': 'application/vnd.github+json' } });
    if (!r.ok) return [];
    const d = await r.json();
    return (d.items || []).filter(x => x.description || x.name).map(it => ({
      source: 'GitHub', title: it.full_name, abstract: it.description || '',
      year: it.created_at ? new Date(it.created_at).getFullYear() : null,
      venue: null, url: it.html_url,
    }));
  } catch (e) { return []; }
}

$('go').onclick = async () => {
  const title = $('title').value.trim(), abstract = $('abstract').value.trim();
  if (!title || !abstract) { alert('Enter both a title and an abstract.'); return; }
  $('go').disabled = true;
  const errEl0 = $('err');
  if (errEl0) { errEl0.textContent = ''; errEl0.classList.add('hidden'); }
  const status = t => { $('status').textContent = t; };
  let failed = false;
  try {
    await loadModel(status);
    status('Embedding your idea…');
    const queryText = `${title}. ${abstract}`;
    const qv = await embed(queryText);

    const sources = [
      ['OpenAlex', () => fetchOpenAlex(title)],
      ['Semantic Scholar', () => fetchSemanticScholar(title)],
      ['Crossref (incl. IEEE venues)', () => fetchCrossref(title, abstract)],
      ['arXiv', () => fetchArxiv(title)],
    ];
    if ($('ext').checked) sources.push(['GitHub', () => fetchGithub(title)]);

    status('Searching department projects + live papers + GitHub…');
    const fetched = await Promise.all(sources.map(async ([name, fn]) => {
      try { return await fn(); } catch (e) { return []; }
    }));
    status('Ranking closest matches…');
    let matches = [];
    for (const cands of fetched) {
      // One source's ranking must never sink the whole check — skip its
      // candidates and keep the rest.
      try { matches = matches.concat(await rerank(cands, qv, 3)); }
      catch (e) { console.error('Rerank failed for one source, skipping it:', e); }
    }
    matches.sort((a, b) => b.similarity - a.similarity);
    for (const m of matches) m.shared_terms = sharedTerms(queryText, `${m.title}. ${m.abstract || ''}`);

    const maxSim = matches.length ? matches[0].similarity : 0.0;
    const score = Math.round(Math.max(0, Math.min(100, (1 - maxSim) * 100)) * 10) / 10;
    const top = matches[0];
    let explanation;
    if (top && maxSim >= DUPLICATE_THRESHOLD) {
      explanation = `Closest prior work: “${top.title}” (${top.source}) at ${Math.round(maxSim * 100)}% similarity — above the ${Math.round(DUPLICATE_THRESHOLD * 100)}% duplicate threshold set by our 60-pair evaluation. As submitted, this idea would read as a repeat of that work.`;
    } else if (top) {
      explanation = `No near-duplicate found. The closest prior work is “${top.title}” (${top.source}) at ${Math.round(maxSim * 100)}% similarity, below the ${Math.round(DUPLICATE_THRESHOLD * 100)}% duplicate threshold. Differentiation should be argued against this match.`;
    } else {
      explanation = "No prior work retrieved from any source.";
    }

    $('score').textContent = score;
    $('verdict').textContent = verdictFor(score);
    const col = score >= 70 ? '#2ecc71' : score >= 45 ? '#f5b942' : '#e74c3c';
    $('fill').style.width = score + '%'; $('fill').style.background = col; $('score').style.color = col;
    $('explain').textContent = 'Why this verdict: ' + explanation;
    $('matches').innerHTML = matches.slice(0, 12).map(m => `
      <div class="match"><span class="sim" style="color:${m.similarity >= 0.7 ? '#e74c3c' : m.similarity >= 0.45 ? '#f5b942' : '#2ecc71'}">${Math.round(m.similarity * 100)}% similar</span>
      <span class="src">${esc(m.source)}${m.year ? ' · ' + esc(m.year) : ''}${m.venue ? ' · ' + esc(m.venue) : ''}</span><b>${m.url ? `<a href="${esc(m.url)}" target="_blank" rel="noopener">${esc(m.title)}</a>` : esc(m.title)}</b>
      <div class="abs">${esc((m.abstract || '').slice(0, 220))}</div>
      ${(m.shared_terms && m.shared_terms.length) ? `<div style="margin-top:4px">${m.shared_terms.map(t => `<span class="chip">${esc(t)}</span>`).join('')}</div>` : ''}</div>`).join('') || '<p>No matches found.</p>';
    $('result').classList.remove('hidden');
    // Department section: separate reading, never allowed to sink the check.
    try { renderDepartment(await departmentMatches(queryText, qv)); }
    catch (e) { console.error('Department section failed, hiding it:', e); const b = $('dept'); if (b) b.classList.add('hidden'); }
  } catch (e) {
    failed = true;
    console.error(e);
    const modelMissing = !extractor;
    const msg = (e && e.message) ? e.message : String(e);
    const detail = modelMissing
      ? `${msg}. The model download failed — open this page in Chrome (not inside WhatsApp, Instagram or another app), use stable Wi-Fi, then tap Check Novelty again.`
      : `${msg}. The search/ranking step failed — please tap Check Novelty again to retry.`;
    // Show the failure IN THE PAGE (status + a visible error line under
    // the button) as well as in the alert — the old alert-only message
    // vanished with nothing left on screen.
    status('Error: ' + detail);
    const errEl = $('err');
    if (errEl) { errEl.textContent = detail; errEl.classList.remove('hidden'); }
    alert('Something went wrong: ' + detail);
  }
  $('go').disabled = false; if (!failed) status('');
};
