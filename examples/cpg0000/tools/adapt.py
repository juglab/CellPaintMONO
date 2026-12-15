"""Make working copies of the authors' notebooks: only path changes, each marked '# CellPaintMONO:'."""
import json, re, sys, copy
from pathlib import Path

EX = Path("/home/diya.srivastava/Desktop/repos/CellPaintMONO/examples/cpg0000")
ORIG = EX / "original_notebooks"
TAG = "# CellPaintMONO:"

NOTEBOOKS = {  # original -> sub-folder whose input/ it reads
    "benchmark/0.create-experiment-metadata.ipynb": "benchmark",
    "benchmark/1.0.calculate-map-cp.ipynb": "benchmark",
    "benchmark/1.1.calculate-map-cp-orf-same.ipynb": "benchmark",
    "benchmark/1.2.calculate-map-cp-orf-different.ipynb": "benchmark",
    "benchmark/1.3.rename-output-columns.ipynb": "benchmark",
    "benchmark/2.generate-map-figure.ipynb": "benchmark",
    "benchmark/3.generate-umap-figure.ipynb": "benchmark",
    "benchmark/4.visualize-similarities.ipynb": "benchmark",
    "benchmark/5.analyze-polypharmacology.ipynb": "benchmark",
    "benchmark/6.perform-t-tests.ipynb": "benchmark",
    "benchmark/7.create-tables.ipynb": "benchmark",
    "benchmark/8.create-main-umap.ipynb": "benchmark",
    "benchmark/9.count-datapoints.ipynb": "benchmark",
    "benchmark/10.analyze-brd4.ipynb": "benchmark",
    "benchmark/11.analyze-compounds-targeting-brd4.ipynb": "benchmark",
    "visualization/0.visualize_platemap.ipynb": "visualization",
    "visualization/1.visualize_clinical_phase.ipynb": "visualization",
}

HEADER = '''# CellPaintMONO: paths. This cell is added; every other change to the authors' code is a line marked "# CellPaintMONO:".
# REPO: the authors' clone at 56845c7 (read-only). Its profiles are the published Git LFS files (sha256 checked).
# OUT: where this run writes the tables the authors wrote to output/. Figures are shown inline only, not saved.
import os
REPO = "/project/cell_paint_mono/2024_Chandrasekaran_NatureMethods"
OUT = "/project/cell_paint_mono/downstream_reproduction/cpg0000/original_full"
os.makedirs(f"{OUT}/output/for_paper", exist_ok=True)'''


def adapt_source(src, sub, log):
    lines = src.split("\n")
    out = []
    depth = 0  # >0 while inside a commented-out figure-saving statement
    for line in lines:
        if depth > 0:
            depth += line.count("(") - line.count(")")
            out.append("# " + line)
            continue
        if re.search(r"\.write_image\(|plt\.savefig\(", line):
            depth = line.count("(") - line.count(")")
            ind = len(line) - len(line.lstrip())
            out.append(" " * ind + f"{TAG} figure files not written (figures stay inline until approved)")
            out.append("# " + line)
            log.append("figure save commented out")
            continue
        new = line
        new = re.sub(r"""(?<![\w{])f?(["'])\.\./metadata/""", r"f\1{REPO}/metadata/", new)
        new = re.sub(r"""(?<![\w{/])f?(["'])input/""", rf"f\1{{REPO}}/{sub}/input/", new)
        new = re.sub(r"""(?<![\w{/])f?(["'])output/""", r"f\1{OUT}/output/", new)
        new = new.replace('_.split("/")[3]', '_.split("/")[-2]')
        if new != line:
            what = "batch name from path: [3] -> [-2] (same element)" if "[-2]" in new else "path"
            new = new + f"  {TAG} {what}"
            log.append(what)
        out.append(new)
    assert depth == 0
    return "\n".join(out)


EXTRA = {  # cells appended at the end (print only, for REPRODUCTION_CHECK.md)
    "benchmark/4.visualize-similarities.ipynb": f"""{TAG} added cell: prints the percentages drawn on the Fig. 5b and 5a violins (no change to the analysis)
print(threshold_percent.to_markdown(index=False))
print(threshold_percent_orf_crispr.to_markdown(index=False))""",
}


def main(only=None):
    for rel, sub in NOTEBOOKS.items():
        if only and Path(rel).name not in only:
            continue
        nb = json.load(open(ORIG / rel))
        log = []
        for c in nb["cells"]:
            if c["cell_type"] != "code":
                continue
            src = "".join(c["source"])
            new = adapt_source(src, sub, log)
            if new != src:
                c["source"] = new.splitlines(keepends=True)
            c["outputs"] = []
            c["execution_count"] = None
        hdr = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
               "source": HEADER.splitlines(keepends=True)}
        if "id" in nb["cells"][0]:
            hdr["id"] = "cellpaintmono-paths"
        nb["cells"].insert(0, hdr)
        if rel in EXTRA:
            ex = dict(hdr, source=EXTRA[rel].splitlines(keepends=True))
            if "id" in ex:
                ex["id"] = "cellpaintmono-print"
            nb["cells"].append(ex)
        dst = EX / Path(rel).name
        json.dump(nb, open(dst, "w"), indent=1, ensure_ascii=False)
        open(dst, "a").write("\n")
        from collections import Counter
        print(dst.name, dict(Counter(log)))

    if only:
        return
    # utils.py: only the profiles path
    u = (ORIG / "benchmark/utils.py").read_text()
    old = 'path = os.path.join("../profiles", f"{exp}", f"{plate}", f"*_{filetype}")'
    assert u.count(old) == 1
    u = u.replace(old, 'path = os.path.join("/project/cell_paint_mono/2024_Chandrasekaran_NatureMethods/profiles", f"{exp}", f"{plate}", f"*_{filetype}")  ' + TAG + ' path (was "../profiles")')
    (EX / "utils.py").write_text(u)
    print("utils.py done")

main(sys.argv[1:] or None)
