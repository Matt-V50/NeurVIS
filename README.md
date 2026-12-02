# NeurIPS Visualizator

An interactive map of every NeurIPS 2026 paper. Papers are embedded from their title and abstract and grouped into topics. They are laid out two ways:

| Layout | What it is |
| --- | --- |
| UMAP 2D | cosine UMAP of the embeddings |
| Sphere UMAP | UMAP with a haversine output metric, so the layout lives on the unit sphere |

PCA layouts were dropped: with 40 topics, the first principal components explain only about 13% of the variance, so topics overlap heavily.

Click any dot to read its abstract, with links to the NeurIPS page, OpenReview, the PDF and the code. Lines connect it to its 8 nearest papers in embedding space. You can filter by type (Oral, Spotlight or Poster), venue (Sydney, Atlanta or Paris) and area, and search titles, authors and abstracts. The interface is in English or Chinese, with light or dark themes.

## How it works

```
pipeline/fetch.py   official list from neurips.cc (camera-ready titles, sessions) + abstracts  → data/papers.json
pipeline/embed.py   sentence-transformers (BAAI/bge-small-en-v1.5), cached per text hash       → data/embeddings.npy
pipeline/build.py   k-means topics, c-TF-IDF keywords, UMAP and spherical UMAP layouts,
                    8-NN, label anchors — everything precomputed                              → web/data/*.json
web/                static page: a canvas renderer with no chart library and no math at runtime
```

The `Build data and deploy` GitHub Action runs the whole pipeline. It runs weekly and on demand, commits the refreshed data, and deploys `web/` to GitHub Pages once Pages is enabled with **Source: GitHub Actions**.

Topic names live in `pipeline/cluster_names.json` as `{keys, en, zh}`. A rebuild keeps a hand-written name whenever the topic's keywords still overlap with `keys`. Otherwise it falls back to keywords.

### Run locally

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python pipeline/fetch.py && python pipeline/embed.py && python pipeline/build.py
cd web && python -m http.server 8000
```

To skip the model download, use `python pipeline/embed.py --backend tfidf`.

---

# NeurIPS 论文地图

NeurIPS 2026 全部论文的交互式地图。每篇论文用标题和摘要做语义嵌入，再聚类成主题，提供两种布局：2D UMAP 和球面 UMAP（haversine 输出度量，点真正分布在单位球面上）。PCA 布局已去掉：40 个主题下，前几个主成分只能解释约 13% 的方差，主题会严重重叠。

点任意一个点，可以看到摘要和链接（NeurIPS 页面、OpenReview、PDF、代码）。连线指向嵌入空间里最相近的 8 篇论文。可以按类型（Oral / Spotlight / Poster）、会场（悉尼 / 亚特兰大 / 巴黎）和领域筛选，也能搜标题、作者和摘要。界面支持中英文，默认英文；主题支持亮色和暗色，默认亮色。

所有坐标、近邻和标签位置都在 `pipeline/build.py` 里预先算好，浏览器只负责画图。GitHub Action 每周自动从 neurips.cc 拉取最新数据，包括 camera-ready 标题。主题的中英文名称在 `pipeline/cluster_names.json` 里维护。
