"""Compare the data in the authors' saved Plotly figures with the re-run working copies (cpg0029).

Traces are paired in order; numeric x / y / marker.size are compared sorted, since row order can
differ. PNG outputs are only counted.

Run: python compare_figures.py notebook.ipynb ...
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def arr(v):
    if isinstance(v, dict) and "bdata" in v:
        return np.frombuffer(base64.b64decode(v["bdata"]), dtype=v["dtype"]).astype(float)
    try:
        a = np.array(v, dtype=float)
        return a if a.ndim == 1 else None
    except (TypeError, ValueError):
        return None


def figs(path):
    nb = json.loads(Path(path).read_text())
    out, png = [], 0
    for i, c in enumerate(nb["cells"]):
        for o in c.get("outputs", []):
            d = o.get("data", {})
            if "application/vnd.plotly.v1+json" in d:
                out.append((i, d["application/vnd.plotly.v1+json"]["data"]))
            if "image/png" in d:
                png += 1
    return out, png


def main(names):
    for name in names:
        rel = name if name.startswith("repo_root/") else f"notebooks/{name}"
        orig = HERE / "original_notebooks" / rel.replace("repo_root/", "")
        ours = HERE / name
        fo, po = figs(orig)
        fu, pu = figs(ours)
        print(f"## {name}: plotly figures orig {len(fo)} / ours {len(fu)}; PNG orig {po} / ours {pu}")
        for (ci, to), (cu, tu) in zip(fo, fu):
            worst, n_cmp, n_skip = 0.0, 0, 0
            for a, b in zip(to, tu):
                for key in ("x", "y"):
                    xa, xb = arr(a.get(key)), arr(b.get(key))
                    if xa is None or xb is None:
                        n_skip += 1
                        continue
                    if len(xa) != len(xb):
                        print(f"   cell {ci}->{cu} trace {a.get('name')} {key}: length {len(xa)} vs {len(xb)}")
                        continue
                    d = np.nanmax(np.abs(np.sort(xa) - np.sort(xb))) if len(xa) else 0.0
                    worst, n_cmp = max(worst, d), n_cmp + 1
                ma, mb = arr((a.get("marker") or {}).get("size")), arr((b.get("marker") or {}).get("size"))
                if ma is not None and mb is not None and len(ma) == len(mb) and len(ma) > 1:
                    worst, n_cmp = max(worst, np.nanmax(np.abs(np.sort(ma) - np.sort(mb)))), n_cmp + 1
            print(f"   cell {ci}->{cu}: traces {len(to)}/{len(tu)}, numeric arrays compared {n_cmp}, "
                  f"non-numeric skipped {n_skip}, max abs diff {worst:.3g}")


if __name__ == "__main__":
    main(sys.argv[1:])
