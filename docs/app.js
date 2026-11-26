// Project Idea Novelty Checker — static (GitHub Pages) version.
// Mirrors the FastAPI server's scoring exactly for the department corpus:
//   query text = "{title}. {abstract}", L2-normalised MiniLM embeddings,
//   cosine = dot product, novelty = round(100*(1-max_similarity),1) clamped,
//   duplicate threshold 0.55, same verdict / explanation wording.
import { pipeline } from 'https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2';

const DUPLICATE_THRESHOLD = 0.55; // operating point from the 60-pair evaluation
const STOPWORDS = new Set("a an the of for to in on and or with using use used based system systems application app project model models data user users time one two new also can will helps help early many much different inside within among across via per".split(" "));

const $ = id => document.getElementById(id);
let deptData = null;   // [{title, abstract, year, embedding:[384]}]
let deptVecs = null;   // Float32Array flat, 36 x 384
let extractor = null;  // transformers.js pipeline
const DIM = 384;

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

async function loadDept() {
  if (deptData) return;
  const r = await fetch('dept_data.json');
  deptData = await r.json();
  deptVecs = new Float32Array(deptData.length * DIM);
  deptData.forEach((p, i) => deptVecs.set(p.embedding, i * DIM));
}

async function loadModel(onStatus) {
  if (extractor) return;
  $('modelbar').style.display = 'block';
  onStatus('Downloading + loading the MiniLM model in your browser (first check only, ~25 MB)…');
  extractor = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2', { quantized: true });
  $('modelbar').style.display = 'none';
}

async function embed(text) {
  const out = await extractor(text, { pooling: 'mean', normalize: true });
  return out.data; // Float32Array(384), L2-normalised
}

function deptSims(qv) {
  const sims = new Array(deptData.length);
  for (let i = 0; i < deptData.length; i++) {
    let s = 0; const off = i * DIM;
    for (let j = 0; j < DIM; j++) s += qv[j] * deptVecs[off + j];
    sims[i] = s;
  }
  return sims;
}

function density(sims) {
  // Port of DeptIndex.density() in app/indexer.py
  const k = 5;
  const order = sims.map((s, i) => [s, i]).sort((a, b) => b[0] - a[0]);
  const top = order.slice(0, k);
  const local = top.reduce((a, [s]) => a + s, 0) / (top.length || 1);
  const neigh = top.map(([, i]) => {
    const off = i * DIM;
    const s = deptData.map((_, j) => {
      let d = 0; const o2 = j * DIM;
      for (let t = 0; t < DIM; t++) d += deptVecs[off + t] * deptVecs[o2 + t];
      return j === i ? -1.0 : d;
    });
    s.sort((a, b) => a - b);
    const topk = s.slice(-k);
    return topk.reduce((a, v) => a + v, 0) / (topk.length || 1);
  });
  const neighbour = neigh.length ? neigh.reduce((a, v) => a + v, 0) / neigh.length : 0;
  return {
    local_crowding: Math.round(local * 10000) / 10000,
    neighbour_density: Math.round(neighbour * 10000) / 10000,
    crowdedness_score: Math.round(Math.max(0, Math.min(100, (1 - local) * 100)) * 10) / 10,
  };
}

async function githubMatches(title, qv) {
  // Bonus: live GitHub repo search (CORS-open API), embedded with the same
  // model, re-ranked by cosine — top 3, like the server. Fails soft.
  try {
    const q = encodeURIComponent(title);
    const r = await fetch(`https://api.github.com/search/repositories?q=${q}&per_page=10`,
      { headers: { 'Accept': 'application/vnd.github+json' } });
    if (!r.ok) return [];
    const d = await r.json();
    const items = (d.items || []).filter(x => x.description || x.name);
    if (!items.length) return [];
    const vecs = [];
    for (const it of items) vecs.push(await embed(`${it.name}. ${it.description || ''}`));
    return items.map((it, idx) => {
      let s = 0; for (let j = 0; j < DIM; j++) s += qv[j] * vecs[idx][j];
      return { source: 'GitHub', title: it.full_name, abstract: it.description || '',
               year: it.created_at ? new Date(it.created_at).getFullYear() : null,
               url: it.html_url, similarity: Math.round(s * 10000) / 10000 };
    }).sort((a, b) => b.similarity - a.similarity).slice(0, 3);
  } catch (e) { return []; }
}

$('go').onclick = async () => {
  const title = $('title').value.trim(), abstract = $('abstract').value.trim();
  if (!title || !abstract) { alert('Enter both a title and an abstract.'); return; }
  $('go').disabled = true;
  const status = t => { $('status').textContent = t; };
  try {
    status('Loading department corpus…');
    await loadDept();
    await loadModel(status);
    status('Embedding your idea…');
    const queryText = `${title}. ${abstract}`;
    const qv = await embed(queryText);
    const sims = deptSims(qv);
    const order = sims.map((s, i) => [s, i]).sort((a, b) => b[0] - a[0]);
    let matches = order.slice(0, 5).map(([s, i]) => ({
      source: 'Department', title: deptData[i].title, abstract: deptData[i].abstract,
      year: deptData[i].year ?? null, url: null, similarity: Math.round(s * 10000) / 10000,
    }));
    if ($('ext').checked) {
      status('Searching GitHub live…');
      matches = matches.concat(await githubMatches(title, qv));
    }
    matches.sort((a, b) => b.similarity - a.similarity);
    for (const m of matches) m.shared_terms = sharedTerms(queryText, `${m.title}. ${m.abstract || ''}`);

    const maxSim = matches.length ? matches[0].similarity : 0.0;
    const score = Math.round(Math.max(0, Math.min(100, (1 - maxSim) * 100)) * 10) / 10;
    const dens = density(sims);
    const top = matches[0];
    let explanation;
    if (top && maxSim >= DUPLICATE_THRESHOLD) {
      explanation = `Closest prior work: “${top.title}” (${top.source}) at ${Math.round(maxSim * 100)}% similarity — above the ${Math.round(DUPLICATE_THRESHOLD * 100)}% duplicate threshold set by our 60-pair evaluation. As submitted, this idea would read as a repeat of that work.`;
    } else if (top) {
      explanation = `No near-duplicate found. The closest prior work is “${top.title}” (${top.source}) at ${Math.round(maxSim * 100)}% similarity, below the ${Math.round(DUPLICATE_THRESHOLD * 100)}% duplicate threshold. Differentiation should be argued against this match.`;
    } else {
      explanation = "No prior work retrieved from any source.";
    }
    if (dens.local_crowding >= 0.35) {
      explanation += ` Note: the topic area itself is crowded — average similarity to the 5 nearest department projects is ${Math.round(dens.local_crowding * 100)}%, so the proposal must state its difference explicitly.`;
    }

    $('score').textContent = score;
    $('verdict').textContent = verdictFor(score);
    const col = score >= 70 ? '#2ecc71' : score >= 45 ? '#f5b942' : '#e74c3c';
    $('fill').style.width = score + '%'; $('fill').style.background = col; $('score').style.color = col;
    $('explain').textContent = 'Why this verdict: ' + explanation;
    $('density').textContent = `Topic crowdedness check — uncrowdedness score ${dens.crowdedness_score}/100 (avg similarity to 5 nearest department projects: ${Math.round((dens.local_crowding || 0) * 100)}%). High crowding means the area is heavily worked even without one exact duplicate.`;
    $('matches').innerHTML = matches.map(m => `
      <div class="match"><span class="sim" style="color:${m.similarity >= 0.7 ? '#e74c3c' : m.similarity >= 0.45 ? '#f5b942' : '#2ecc71'}">${Math.round(m.similarity * 100)}% similar</span>
      <span class="src">${m.source}${m.year ? ' · ' + m.year : ''}</span><b>${m.url ? `<a href="${m.url}" target="_blank" rel="noopener">${m.title}</a>` : m.title}</b>
      <div class="abs">${(m.abstract || '').slice(0, 220)}</div>
      ${(m.shared_terms && m.shared_terms.length) ? `<div style="margin-top:4px">${m.shared_terms.map(t => `<span class="chip">${t}</span>`).join('')}</div>` : ''}</div>`).join('') || '<p>No matches found.</p>';
    $('result').classList.remove('hidden');
  } catch (e) {
    console.error(e);
    alert('Something went wrong loading the model or corpus — check your connection and try again.');
  }
  $('go').disabled = false; status('');
};
