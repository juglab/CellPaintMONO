"""Compare the printed outputs of each rerun working copy with the authors' stored outputs.

For every code cell, the text the authors' notebook printed (stdout and the cell's result,
not stderr warnings) is compared with what our run printed. Prints one line per notebook and
the differing cells. Usage: python compare_cell_outputs.py [notebook ...]
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ORIG = HERE / "original_notebooks"


def texts(cell):
    out = []
    for o in cell.get("outputs", []):
        if o["output_type"] == "stream" and o.get("name") == "stdout":
            out.append("".join(o["text"]))
        elif o["output_type"] in ("execute_result", "display_data"):
            t = o.get("data", {}).get("text/plain")
            if t and not "".join(t).startswith("<Figure"):
                out.append("".join(t))
        elif o["output_type"] == "error":
            out.append(f"ERROR {o['ename']}: {o['evalue']}")
    s = "\n".join(out)
    s = re.sub(r"<ipython-input-[^>]*>|/tmp/ipykernel_\d+/\d+\.py", "<in>", s)
    return s.strip()


def compare(rel):
    a = json.loads((ORIG / rel).read_text())["cells"]
    b = json.loads((HERE / rel).read_text())["cells"]
    assert len(a) == len(b), rel
    n_out = same = 0
    diffs, errors = [], []
    for i, (ca, cb) in enumerate(zip(a, b)):
        if ca["cell_type"] != "code":
            continue
        ta, tb = texts(ca), texts(cb)
        if tb.startswith("ERROR") or "\nERROR " in tb:
            errors.append((i, tb[tb.find("ERROR"):][:200]))
        if not ta and not tb:
            continue
        n_out += 1
        if ta == tb:
            same += 1
        else:
            diffs.append((i, ta, tb))
    return n_out, same, diffs, errors


if __name__ == "__main__":
    nbs = sys.argv[1:] or sorted(p.relative_to(HERE).as_posix() for p in HERE.rglob("*.ipynb")
                                 if "original_notebooks" not in p.parts and ".figures_tmp" not in p.parts)
    for rel in nbs:
        n_out, same, diffs, errors = compare(rel)
        print(f"== {rel}: {same}/{n_out} cells with text output identical; {len(errors)} cells with errors")
        for i, e in errors:
            print(f"   [{i}] {e}")
        for i, ta, tb in diffs:
            print(f"   [{i}] DIFF\n      authors: {ta[:600]!r}\n      ours:    {tb[:600]!r}")
