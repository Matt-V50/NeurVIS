"""Embed title + abstract of every paper.

Backends
  st     sentence-transformers model (default BAAI/bge-small-en-v1.5)
  tfidf  TF-IDF + LSA, no download needed (offline fallback)

Embeddings are cached per text hash in data/cache/, so a rebuild only embeds
new or changed papers.

usage: python pipeline/embed.py [--backend st|tfidf] [--model NAME]
"""
import argparse, hashlib, json, os, re
import numpy as np


def text_of(p):
    t = p["title"].strip()
    return f"{t}. {p.get('abstract', '').strip()}"


def tfidf(texts, dim=256):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    clean = [re.sub(r"\$[^$]*\$", " ", t) for t in texts]
    X = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=3, max_df=0.4,
                        sublinear_tf=True).fit_transform(clean)
    return TruncatedSVD(dim, random_state=0).fit_transform(X).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--papers", default="data/papers.json")
    ap.add_argument("--out", default="data/embeddings.npy")
    ap.add_argument("--backend", default="st", choices=["st", "tfidf"])
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()

    papers = json.load(open(a.papers))
    texts = [text_of(p) for p in papers]

    if a.backend == "tfidf":
        E = tfidf(texts)
    else:
        from sentence_transformers import SentenceTransformer
        os.makedirs("data/cache", exist_ok=True)
        cache_path = "data/cache/emb-" + re.sub(r"[^A-Za-z0-9]+", "_", a.model) + ".npz"
        cache = {}
        if os.path.exists(cache_path):
            z = np.load(cache_path)
            cache = dict(zip(z["keys"].tolist(), z["vecs"]))
        keys = [hashlib.sha1(t.encode()).hexdigest() for t in texts]
        need = [i for i, k in enumerate(keys) if k not in cache]
        print(f"{len(need)} to embed, {len(texts) - len(need)} cached")
        if need:
            m = SentenceTransformer(a.model, device="cpu")
            m.max_seq_length = 512
            V = m.encode([texts[i] for i in need], batch_size=a.batch, show_progress_bar=True,
                         normalize_embeddings=True, convert_to_numpy=True)
            for i, v in zip(need, V):
                cache[keys[i]] = v.astype(np.float32)
            np.savez(cache_path, keys=np.array(list(cache.keys())), vecs=np.stack(list(cache.values())))
        E = np.stack([cache[k] for k in keys])

    E = E / np.linalg.norm(E, axis=1, keepdims=True).clip(1e-9)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.save(a.out, E.astype(np.float32))
    print("embeddings", E.shape, "->", a.out)


if __name__ == "__main__":
    main()
