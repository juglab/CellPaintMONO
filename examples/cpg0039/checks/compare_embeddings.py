"""Compare the t-SNE / UMAP coordinates in the authors' saved notebook outputs with ours.

The plotly figures in both notebooks carry the point coordinates. For each figure cell, points
are matched by (trace name, point order); ours are aligned to theirs with a similarity transform
(scipy Procrustes), because UMAP/t-SNE coordinates depend on the machine. Reports the Procrustes
disparity and the Spearman correlation of all pairwise distances (1.0 = same picture).
Usage: python compare_embeddings.py <authors' notebook> <our notebook>
"""
import json, re, sys
import numpy as np
from scipy.spatial import procrustes
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr


def figs(path):
    nb = json.load(open(path))
    out = []
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        for o in c.get("outputs", []):
            d = o.get("data", {})
            fig = d.get("application/vnd.plotly.v1+json")
            if fig is None and "text/html" in d:
                m = re.search(r"Plotly\.newPlot\(\s*\"[^\"]+\",\s*(\[.*?\]),\s*\{", "".join(d["text/html"]), re.S)
                fig = {"data": json.loads(m.group(1))} if m else None
            if fig:
                pts = {}
                for tr in fig["data"]:
                    xs = [tr.get(k) for k in ("x", "y", "z") if tr.get(k) is not None]
                    if xs and all(isinstance(v, list) for v in xs):
                        pts[tr.get("name", "")] = np.array(xs, dtype=float).T
                out.append((src.splitlines()[0][:70], pts))
    return out


a, b = figs(sys.argv[1]), figs(sys.argv[2])
print(f"{len(a)} figures (authors), {len(b)} (ours)")
for (sa, pa), (sb, pb) in zip(a, b):
    names = [n for n in pa if n in pb and len(pa[n]) == len(pb[n])]
    if not names:
        print("  no matching traces:", sa); continue
    A = np.vstack([pa[n] for n in names]); B = np.vstack([pb[n] for n in names])
    if A.std() == 0 or len(A) < 4:
        continue
    _, _, disp = procrustes(A, B)
    rho = spearmanr(pdist(A), pdist(B)).correlation
    print(f"  {sa:70s} points {len(A):4d}  procrustes disparity {disp:.4f}  distance rank corr {rho:.4f}")
