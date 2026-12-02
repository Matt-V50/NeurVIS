"""Fetch the official NeurIPS paper list (titles, authors, sessions) and abstracts.

Titles, authors and sessions come from the neurips.cc virtual-site data, which
tracks camera-ready titles:
  https://neurips.cc/static/virtual/data/neurips-{year}-orals-posters.json

Abstracts are filled from, in order:
  1. the cache in data/papers.json (kept while the title is unchanged)
  2. papercopilot/paperlists on GitHub (matched by OpenReview id)
  3. the OpenReview API          https://api2.openreview.net/notes?id={forum}
  4. the neurips.cc poster page  https://neurips.cc/virtual/{year}/poster/{id}
     and event API               https://neurips.cc/api/miniconf/events/{id}?format=json
  5. OpenAlex, then Semantic Scholar, matched by exact (normalised) title
Sources 3-4 refuse many cloud IPs (e.g. GitHub Actions); running this script
from a normal connection fills everything from the official sources.
A source that keeps failing is switched off, and the whole step has a time
budget; papers still missing an abstract are retried on the next run.

usage: python pipeline/fetch.py [--year 2026] [--out data/papers.json] [--workers 8] [--budget 45]
"""
import argparse, html, json, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse

from difflib import SequenceMatcher
from urllib.parse import quote

import requests

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) NeurIPSVisualizator/1.0 (+https://github.com/Matt-V50/NeurIPSVisualizator)"}
_fail, _dead, _lock = {}, set(), threading.Lock()


def get(url, tries=3, timeout=30, key=None):
    host = key or urlparse(url).netloc
    if host in _dead:
        return None
    for k in range(tries):
        try:
            r = requests.get(url, headers=UA, timeout=timeout)
            if r.status_code == 200:
                with _lock:
                    _fail[host] = 0
                return r
            if r.status_code in (404, 410):
                return None
            if r.status_code == 429:
                time.sleep(min(30, float(r.headers.get("Retry-After", 2 ** (k + 1)))))
                continue
            if r.status_code in (401, 403):
                break
        except requests.RequestException:
            pass
        time.sleep(2 ** k)
    with _lock:
        _fail[host] = _fail.get(host, 0) + 1
        if _fail[host] >= 25 and host not in _dead:
            _dead.add(host)
            print(f"  giving up on {host} after repeated failures", flush=True)
    return None


def status_of(decision, eventtype):
    d = (decision or "").lower()
    if "oral" in d or eventtype == "Oral":
        return "Oral"
    if "spotlight" in d:
        return "Spotlight"
    return "Poster"


def forum_id(url):
    m = re.search(r"id=([A-Za-z0-9_\-]+)", url or "")
    return m.group(1) if m else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--out", default="data/papers.json")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--budget", type=float, default=45, help="minutes for per-paper requests")
    a = ap.parse_args()

    url = f"https://neurips.cc/static/virtual/data/neurips-{a.year}-orals-posters.json"
    r = get(url, timeout=180)
    if r is None:
        sys.exit(f"could not download {url}")
    events = r.json()
    events = events.get("results", events)
    print(f"{len(events)} events in official list", flush=True)

    # one record per paper: poster events carry the paper; oral events only upgrade status
    papers, oral_forums = {}, set()
    for e in events:
        fid = forum_id(e.get("paper_url"))
        if e.get("eventtype") == "Oral":
            if fid:
                oral_forums.add(fid)
            continue
        if e.get("eventtype") != "Poster":
            continue
        key = fid or f"ev{e['id']}"
        sess = (e.get("session") or "").strip()
        if key in papers:  # same paper presented at more than one site
            p = papers[key]
            if sess and sess not in p["sessions"]:
                p["sessions"].append(sess)
            continue
        authors = e.get("authors") or []
        papers[key] = {
            "id": e["id"],
            "forum": fid,
            "title": (e.get("name") or "").strip(),
            "authors": [x.get("fullname", "") for x in authors],
            "affs": [x.get("institution", "") or "" for x in authors],
            "topic": e.get("topic") or "",
            "status": status_of(e.get("decision"), e.get("eventtype")),
            "sessions": [sess] if sess else [],
            "code": e.get("url") or "",
            "pdf": e.get("paper_pdf_url") or "",
        }
    for k, p in papers.items():
        if p["forum"] in oral_forums:
            p["status"] = "Oral"
    print(f"{len(papers)} unique papers")

    old = {}
    if os.path.exists(a.out):
        for p in json.load(open(a.out)):
            old[p["id"]] = p
    todo = []
    for p in papers.values():
        o = old.get(p["id"])
        if o and o.get("abstract") and o.get("title") == p["title"]:
            p["abstract"] = o["abstract"]
        else:
            todo.append(p)
    print(f"{len(todo)} papers need an abstract ({len(papers) - len(todo)} cached)", flush=True)

    # 2. papercopilot
    if todo:
        r = get(f"https://raw.githubusercontent.com/papercopilot/paperlists/main/nips/nips{a.year}.json", timeout=120)
        if r is not None:
            pc = {x.get("id"): x.get("abstract", "") for x in r.json()}
            for p in todo:
                if pc.get(p["forum"]):
                    p["abstract"] = pc[p["forum"]].strip()
            todo = [p for p in todo if not p.get("abstract")]
            print(f"after papercopilot: {len(todo)} missing", flush=True)

    t_end = time.time() + a.budget * 60

    def openreview(p):
        if not p["forum"] or time.time() > t_end:
            return None
        r = get(f"https://api2.openreview.net/notes?id={p['forum']}")
        try:
            n = r.json()["notes"][0]["content"]
            return (n.get("abstract") or {}).get("value", "").strip()
        except Exception:
            return None

    def miniconf(p):
        if time.time() > t_end:
            return None
        r = get(f"https://neurips.cc/api/miniconf/events/{p['id']}?format=json")
        try:
            return (r.json().get("abstract") or "").strip()
        except Exception:
            return None

    def page(p):
        if time.time() > t_end:
            return None
        r = get(f"https://neurips.cc/virtual/{a.year}/poster/{p['id']}", key="neurips.cc/virtual")
        if r is None:
            return None
        m = re.search(r'class="abstract-text-inner">(.*?)</div>', r.text, re.S)
        if not m:
            return None
        txt = re.sub(r"<[^>]+>", " ", m.group(1))
        return re.sub(r"\s+", " ", html.unescape(txt)).strip()

    norm = lambda t: re.sub(r"[^a-z0-9]+", "", (t or "").lower())
    same = lambda a, b: norm(a) == norm(b) or SequenceMatcher(None, norm(a), norm(b)).ratio() >= 0.95

    def openalex(p):
        if time.time() > t_end:
            return None
        q = re.sub(r"[$\\{}^_:,]", " ", p["title"])
        r = get(f"https://api.openalex.org/works?search={quote(q)}&per-page=5"
                "&select=title,abstract_inverted_index&mailto=neurips-visualizator@users.noreply.github.com")
        try:
            for w in r.json()["results"]:
                inv = w.get("abstract_inverted_index")
                if inv and same(w.get("title"), p["title"]):
                    pos = sorted((i, word) for word, ii in inv.items() for i in ii)
                    return " ".join(word for _, word in pos).strip()
        except Exception:
            return None

    s2_lock = threading.Lock()

    def s2(p):
        if time.time() > t_end:
            return None
        with s2_lock:  # unauthenticated limit: about 1 request per second
            time.sleep(1.1)
        r = get(f"https://api.semanticscholar.org/graph/v1/paper/search/match?query={quote(p['title'])}&fields=title,abstract")
        try:
            d = r.json()["data"][0]
            if d.get("abstract") and same(d.get("title"), p["title"]):
                return d["abstract"].strip()
        except Exception:
            return None

    for name, fn in (("OpenReview", openreview), ("neurips.cc page", page), ("neurips.cc API", miniconf), ("OpenAlex", openalex), ("Semantic Scholar", s2)):
        if not todo:
            break
        done, t0 = 0, time.time()
        with ThreadPoolExecutor(a.workers) as ex:
            futs = {ex.submit(fn, p): p for p in todo}
            for fut in as_completed(futs):
                ab = fut.result()
                if ab:
                    futs[fut]["abstract"] = ab
                done += 1
                if done % 250 == 0:
                    print(f"  {name}: {done}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
        todo = [p for p in todo if not p.get("abstract")]
        print(f"after {name}: {len(todo)} missing", flush=True)

    out = sorted(papers.values(), key=lambda p: p["id"])
    for p in out:
        p.setdefault("abstract", "")
    missing = sum(1 for p in out if not p["abstract"])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        f.write("[\n" + ",\n".join(json.dumps(p, ensure_ascii=False, separators=(",", ":")) for p in out) + "\n]\n")
    print(f"wrote {len(out)} papers to {a.out}; {missing} without abstract")


if __name__ == "__main__":
    main()
