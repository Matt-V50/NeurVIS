"""Precompute everything the web page needs, so the browser does no math.

Outputs (web/data/)
  meta.json     clusters (bilingual names, keywords, label positions), areas, build info
  points.json   columnar arrays: titles, cluster, status, site, area, ids, 4 layouts, 8 neighbours
  details.json  authors, affiliations, abstract, sessions, links (loaded after first paint)

Layouts
  u   2D UMAP (cosine)
  x   2D PCA
  su  spherical UMAP (output_metric="haversine", mapped to the unit sphere)
  sp  first 3 principal components, normalised onto the unit sphere

usage: python pipeline/build.py [--k 40]
"""
import argparse, datetime, json, os, re
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
import umap

EXTRA_STOP = """propose proposed proposes method methods approach approaches result results show shows shown
paper work novel new existing state art performance improve improves improved improving significant
significantly demonstrate demonstrates experiments experimental extensive based using use used uses
framework achieve achieves achieving challenge challenges key task tasks problem problems
previous prior study studies introduce introduces outperforms outperform code available github
effective effectively efficient efficiently provide provides various different large wide range
furthermore moreover however address addresses addressing benchmark benchmarks datasets dataset
model models learning data training method's leading recent remains remain critical crucial""".split()


def scale2(P):
    P = P - np.median(P, 0)
    r = np.percentile(np.abs(P), 99.0)
    return np.clip(P / r, -1.25, 1.25)


def to_int(a, s=1e4):
    return np.round(np.asarray(a) * s).astype(int).ravel().tolist()


def keywords(texts, labels, K, top=8):
    clean = [re.sub(r"\$[^$]*\$", " ", t) for t in texts]
    vec = TfidfVectorizer(stop_words=list(ENGLISH_STOP_WORDS.union(EXTRA_STOP)), ngram_range=(1, 2),
                          min_df=4, max_df=0.3, sublinear_tf=True,
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]+\b")
    X = vec.fit_transform(clean)
    vocab = np.array(vec.get_feature_names_out())
    Xb = (X > 0).astype(np.float32)
    df_all = np.asarray(Xb.mean(0)).ravel() + 1e-6
    out = []
    for k in range(K):
        m = labels == k
        tf = np.asarray(X[m].mean(0)).ravel()
        dfk = np.asarray(Xb[m].mean(0)).ravel()
        score = tf * np.log1p(dfk / df_all)
        kw = []
        for i in np.argsort(-score):
            w = vocab[i]
            if any(w in t or t in w for t in kw):
                continue
            kw.append(w)
            if len(kw) == top:
                break
        out.append(kw)
    return out


def match_names(kws, names_path):
    """Reuse hand-written bilingual names when a cluster's keywords still match."""
    entries = json.load(open(names_path)) if os.path.exists(names_path) else []
    used, res = set(), []
    for kw in kws:
        s = set(kw)
        best, bj = None, 0.0
        for j, e in enumerate(entries):
            if j in used:
                continue
            ej = len(s & set(e["keys"])) / len(s | set(e["keys"]))
            if ej > bj:
                best, bj = j, ej
        if best is not None and bj >= 0.25:
            used.add(best)
            res.append((entries[best]["en"], entries[best]["zh"], False))
        else:
            auto = " · ".join(kw[:3])
            res.append((auto, auto, True))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--papers", default="data/papers.json")
    ap.add_argument("--emb", default="data/embeddings.npy")
    ap.add_argument("--names", default="pipeline/cluster_names.json")
    ap.add_argument("--out", default="web/data")
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--model", default=os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5"))
    a = ap.parse_args()

    papers = json.load(open(a.papers))
    Z = np.load(a.emb)
    n = len(papers)
    assert Z.shape[0] == n, "embeddings out of date: rerun embed.py"
    texts = [p["title"] + ". " + p["title"] + ". " + p.get("abstract", "") for p in papers]

    # clusters, largest first
    km = KMeans(a.k, n_init=10, random_state=0).fit(Z)
    order = np.argsort(-np.bincount(km.labels_, minlength=a.k))
    remap = np.empty(a.k, int)
    remap[order] = np.arange(a.k)
    lab = remap[km.labels_]
    kws = keywords(texts, lab, a.k)
    names = match_names(kws, a.names)

    # layouts
    pca = PCA(3, random_state=0).fit(Z)
    P3 = pca.transform(Z)
    L = {
        "x": scale2(P3[:, :2]),
        "sp": P3 / np.linalg.norm(P3, axis=1, keepdims=True),
    }
    L["u"] = scale2(umap.UMAP(n_components=2, n_neighbors=20, min_dist=0.08, metric="cosine",
                              random_state=0).fit_transform(Z))
    S = umap.UMAP(n_components=2, n_neighbors=20, min_dist=0.08, metric="cosine",
                  output_metric="haversine", random_state=0).fit_transform(Z)
    L["su"] = np.stack([np.sin(S[:, 0]) * np.cos(S[:, 1]), np.sin(S[:, 0]) * np.sin(S[:, 1]),
                        np.cos(S[:, 0])], 1)

    # 8 nearest neighbours in embedding space
    nb = np.zeros((n, 8), int)
    for s in range(0, n, 1024):
        sim = Z[s:s + 1024] @ Z.T
        for r in range(sim.shape[0]):
            sim[r, s + r] = -9
        idx = np.argpartition(-sim, 8, axis=1)[:, :8]
        part = np.take_along_axis(sim, idx, 1)
        nb[s:s + 1024] = np.take_along_axis(idx, np.argsort(-part, 1), 1)

    # cluster label anchors per layout
    clusters = []
    for k in range(a.k):
        m = lab == k
        anchors = {}
        for key in ("u", "x"):
            anchors[key] = np.round(np.median(L[key][m], 0), 4).tolist()
        for key in ("su", "sp"):
            v = L[key][m].mean(0)
            anchors[key] = np.round(v / (np.linalg.norm(v) + 1e-9), 4).tolist()
        en, zh, auto = names[k]
        clusters.append({"en": en, "zh": zh, "auto": auto, "kw": kws[k], "n": int(m.sum()), "at": anchors})

    areas = sorted({p["topic"].split("->")[0].strip() for p in papers if p.get("topic")})
    area_ix = {x: i for i, x in enumerate(areas)}
    SITES = ["Sydney", "Atlanta", "Paris"]

    def site_mask(p):
        m = 0
        for s in p.get("sessions", []):
            for i, name in enumerate(SITES):
                if s.startswith(name):
                    m |= 1 << i
        return m

    st = {"Oral": 2, "Spotlight": 1, "Poster": 0}
    points = {
        "n": n,
        "t": [p["title"] for p in papers],
        "c": lab.tolist(),
        "s": [st[p["status"]] for p in papers],
        "v": [site_mask(p) for p in papers],
        "a": [area_ix.get(p["topic"].split("->")[0].strip(), -1) if p.get("topic") else -1 for p in papers],
        "id": [p["id"] for p in papers],
        "f": [p.get("forum", "") for p in papers],
        "L": {k: to_int(v) for k, v in L.items()},
        "nb": nb.ravel().tolist(),
    }

    def uniq(xs):
        seen, out = set(), []
        for x in xs:
            x = (x or "").strip()
            if x and x not in seen:
                seen.add(x)
                out.append(x)
        return out

    details = [[", ".join(p["authors"]), " · ".join(uniq(p["affs"])), p.get("abstract", ""),
                " / ".join(p.get("sessions", [])), p.get("topic", ""), p.get("code", ""), p.get("pdf", "")]
               for p in papers]

    meta = {
        "year": a.year, "n": n, "built": datetime.date.today().isoformat(), "model": a.model,
        "source": f"https://neurips.cc/static/virtual/data/neurips-{a.year}-orals-posters.json",
        "evr": np.round(pca.explained_variance_ratio_, 4).tolist(),
        "clusters": clusters, "areas": areas, "sites": SITES,
    }
    os.makedirs(a.out, exist_ok=True)
    for name, obj in (("meta", meta), ("points", points), ("details", details)):
        with open(os.path.join(a.out, name + ".json"), "w") as f:
            json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
        print(name, os.path.getsize(os.path.join(a.out, name + ".json")) // 1024, "KB")
    for k, c in enumerate(clusters):
        print(f"{k:2d} {c['n']:4d} {'*' if c['auto'] else ' '} {c['en']:<34} {' '.join(c['kw'])}")


if __name__ == "__main__":
    main()
