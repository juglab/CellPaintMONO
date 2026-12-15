"""Compare text outputs of the authors' executed notebook (commit 56845c7) with our executed working copy."""
import json, sys, re
EX="/home/diya.srivastava/Desktop/repos/CellPaintMONO/examples/cpg0000"
def texts(nb):
    out=[]
    for c in nb["cells"]:
        if c["cell_type"]!="code": continue
        src="".join(c["source"])
        if src.startswith("# CellPaintMONO: paths") or src.startswith("# CellPaintMONO: added"): continue
        t=[]
        for o in c.get("outputs",[]):
            if o.get("output_type")=="stream" and o.get("name")=="stdout": t.append("".join(o["text"]))
            elif "data" in o and "text/plain" in o["data"] and "image/png" not in o["data"]: t.append("".join(o["data"]["text/plain"]))
            elif o.get("output_type")=="error": t.append("ERROR "+o["ename"])
        out.append(("\n".join(t)).strip())
    return out
for name, sub in [a.split(":") for a in sys.argv[1:]]:
    a=texts(json.load(open(f"{EX}/original_notebooks/{sub}/{name}")))
    b=texts(json.load(open(f"{EX}/{name}")))
    same=sum(x==y for x,y in zip(a,b)); nonempty=sum(1 for x in a if x)
    print(f"== {name}: code cells {len(a)} vs {len(b)}; cells with text output (published) {nonempty}; identical text {same}/{len(a)}")
    for i,(x,y) in enumerate(zip(a,b)):
        if x!=y:
            print(f"  cell {i} differs:\n   PUB: {x[:600]!r}\n   OUR: {y[:600]!r}")
