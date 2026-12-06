"""Live multi-source retrieval for Prototype v2.

Open sources that need no key: OpenAlex, Semantic Scholar, Crossref
(IEEE-venue papers surface here with their venue names), arXiv, GitHub.
IEEE Xplore / Elsevier direct APIs require approved institutional keys --
they are NOT faked here; Crossref/OpenAlex metadata covers their venues.
Every fetcher fails soft: a dead source never breaks a check.
"""
import re
import requests

TIMEOUT = 12
HEADERS = {"User-Agent": "novelty-checker-v2/1.0 (student mini-project)"}


def _clean(t):
    return re.sub(r"\s+", " ", (t or "")).strip()


def _norm_title(t):
    return re.sub(r"[^a-z0-9 ]", "", (t or "").lower()).strip()


def fetch_openalex(query, limit=10):
    r = requests.get("https://api.openalex.org/works",
                     params={"search": query, "per-page": limit},
                     headers=HEADERS, timeout=TIMEOUT)
    r.raise_for_status()
    out = []
    for w in r.json().get("results", []):
        inv = w.get("abstract_inverted_index") or {}
        words = {}
        for word, pos in inv.items():
            for p in pos:
                words[p] = word
        abstract = " ".join(words[i] for i in sorted(words))
        venue = ((w.get("primary_location") or {}).get("source") or {}).get("display_name", "")
        out.append({"title": _clean(w.get("display_name")), "abstract": _clean(abstract),
                    "year": w.get("publication_year"), "source": "OpenAlex",
                    "venue": venue, "url": w.get("doi") or w.get("id", "")})
    return [o for o in out if o["title"]]


def fetch_semantic_scholar(query, limit=10):
    r = requests.get("https://api.semanticscholar.org/graph/v1/paper/search",
                     params={"query": query, "limit": limit,
                             "fields": "title,abstract,year,url,venue"},
                     headers=HEADERS, timeout=TIMEOUT)
    r.raise_for_status()
    return [{"title": _clean(p.get("title")), "abstract": _clean(p.get("abstract")),
             "year": p.get("year"), "source": "Semantic Scholar",
             "venue": p.get("venue", ""), "url": p.get("url", "")}
            for p in r.json().get("data", []) if p.get("title")]


def fetch_crossref(query, limit=10):
    r = requests.get("https://api.crossref.org/works",
                     params={"query": query, "rows": limit,
                             "select": "title,abstract,container-title,issued,URL,DOI"},
                     headers=HEADERS, timeout=TIMEOUT)
    r.raise_for_status()
    out = []
    for it in r.json().get("message", {}).get("items", []):
        title = (it.get("title") or [""])[0]
        venue = (it.get("container-title") or [""])[0]
        year = None
        try:
            year = it["issued"]["date-parts"][0][0]
        except Exception:
            pass
        abstract = re.sub(r"<[^>]+>", " ", it.get("abstract", ""))
        out.append({"title": _clean(title), "abstract": _clean(abstract),
                    "year": year, "source": "Crossref", "venue": venue,
                    "url": it.get("URL", "")})
    return [o for o in out if o["title"]]


def fetch_arxiv(query, limit=8):
    import xml.etree.ElementTree as ET
    r = requests.get("http://export.arxiv.org/api/query",
                     params={"search_query": f"all:{query}", "max_results": limit,
                             "sortBy": "relevance"},
                     headers=HEADERS, timeout=TIMEOUT)
    r.raise_for_status()
    ns = {"a": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(r.text)
    out = []
    for e in root.findall("a:entry", ns):
        title = e.findtext("a:title", "", ns)
        summary = e.findtext("a:summary", "", ns)
        link = e.findtext("a:id", "", ns)
        published = e.findtext("a:published", "", ns)
        out.append({"title": _clean(title), "abstract": _clean(summary),
                    "year": int(published[:4]) if published else None,
                    "source": "arXiv", "venue": "arXiv", "url": link})
    return [o for o in out if o["title"]]


def fetch_github(query, limit=8):
    r = requests.get("https://api.github.com/search/repositories",
                     params={"q": query, "per_page": limit, "sort": "stars"},
                     headers=HEADERS, timeout=TIMEOUT)
    r.raise_for_status()
    return [{"title": _clean(it.get("full_name")),
             "abstract": _clean(it.get("description")),
             "year": int(it["created_at"][:4]) if it.get("created_at") else None,
             "source": "GitHub", "venue": f"★{it.get('stargazers_count', 0)}",
             "url": it.get("html_url", "")}
            for it in r.json().get("items", []) if it.get("full_name")]


FETCHERS = {"OpenAlex": fetch_openalex, "Semantic Scholar": fetch_semantic_scholar,
            "Crossref": fetch_crossref, "arXiv": fetch_arxiv, "GitHub": fetch_github}


def fetch_all(query):
    """Returns (docs, sources_ok, sources_failed). Dedupes by title."""
    docs, ok, failed = [], [], []
    seen = set()
    for name, fn in FETCHERS.items():
        try:
            got = fn(query)
            ok.append(name)
            for d in got:
                key = _norm_title(d["title"])
                if key and key not in seen:
                    seen.add(key)
                    docs.append(d)
        except Exception:
            failed.append(name)
    return docs, ok, failed
