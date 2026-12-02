"""Fetch the official NeurIPS paper list (titles, authors, sessions) and abstracts.

Source: neurips.cc virtual-site data, which tracks camera-ready titles.
  list      https://neurips.cc/static/virtual/data/neurips-{year}-orals-posters.json
  abstract  https://neurips.cc/api/miniconf/events/{id}?format=json

Abstracts are cached in data/papers.json and only re-fetched for new papers
or papers whose title changed.

usage: python pipeline/fetch.py [--year 2026] [--out data/papers.json] [--workers 8]
"""
import argparse, json, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

UA = {"User-Agent": "NeurIPSVisualizator/1.0 (+https://github.com/Matt-V50/NeurIPSVisualizator)"}


def get(url, tries=5, timeout=60):
    for k in range(tries):
        try:
            r = requests.get(url, headers=UA, timeout=timeout)
            if r.status_code == 200:
                return r
            if r.status_code in (404, 410):
                return None
        except requests.RequestException:
            pass
        time.sleep(2 ** k)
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
    a = ap.parse_args()

    url = f"https://neurips.cc/static/virtual/data/neurips-{a.year}-orals-posters.json"
    r = get(url, timeout=180)
    if r is None:
        sys.exit(f"could not download {url}")
    events = r.json()
    events = events.get("results", events)
    print(f"{len(events)} events in official list")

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
    print(f"fetching {len(todo)} abstracts ({len(papers) - len(todo)} cached)")

    def one(p):
        r = get(f"https://neurips.cc/api/miniconf/events/{p['id']}?format=json")
        if r is None:
            return p, None
        try:
            return p, r.json()
        except ValueError:
            return p, None

    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for fut in as_completed([ex.submit(one, p) for p in todo]):
            p, j = fut.result()
            if j:
                p["abstract"] = (j.get("abstract") or "").strip()
                if j.get("name"):
                    p["title"] = j["name"].strip()
            done += 1
            if done % 500 == 0:
                print(f"  {done}/{len(todo)}", flush=True)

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
