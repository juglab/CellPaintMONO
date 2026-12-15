"""Make the working copies of the authors' cpg0029 notebooks (task A3).

Only the hard-coded data paths change, each marked with a ``# CellPaintMONO:`` comment; rules in
REPRODUCTION_CHECK.md, "Path changes". ``Aggregate_Result`` becomes ``Aggregate_result``: the
authors' function writes the lower-case name and Linux, unlike their systems, is case-sensitive.

Run:  python make_working_copies.py [notebook ...]
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORIG = HERE / "original_notebooks"
OUT = "/project/cell_paint_mono/downstream_reproduction/cpg0029/original_full"
REPO = "/project/cell_paint_mono/2022_09_07_New_phenotypic_dye_testing_CDoT_Broad_Analysis"
GALLERY = "/project/cell_paint_mono/cpg0029-chroma-pilot/workspace/profiles"
PLATE_DIR = {
    "BR00122250": "2023_05_15_Batch1/BR00122250",
    "BR00122246": "2023_05_15_Batch1/BR00122246",
    "BR00122247": "2023_05_17_Batch2/BR00122247",
    "BR00122248": "2023_05_17_Batch3/BR00122248",
    "BR00122249": "2023_08_02_Batch5/BR00122249",
    "BR00122248_4h": "2023_08_15_Batch6/BR00122248",  # 4 h file is named BR00122248_normalized_negcon in EarlyTimePointProfiles
    "BR00122248_24h": "2023_08_15_Batch6/BR00122248_24h",
    "BR00122249_4h": "2024_02_02_Batch8/BR00122249_4h",
    "BR00122249_24h": "2024_02_02_Batch8/BR00122249_24h",
}

# notebook (relative to original_notebooks/) -> base output folder
NOTEBOOKS = {
    "notebooks/PhenotypicActivity.ipynb": OUT,
    "notebooks/PhenotypicDistinctiveness.ipynb": OUT,
    "notebooks/PhenotypicDistinctiveness_siscpds_noteliminated_supplementary.ipynb": OUT,
    "notebooks/mAP_of_individual_compounds.ipynb": OUT,
    "notebooks/mAP_of_individual_compounds_PhenotypicDistinctiveness.ipynb": OUT,
    "notebooks/FractionRetreived.ipynb": OUT,
    "notebooks/ComparisonOfDyeSets.ipynb": OUT,
    "notebooks/ComparisonOfDyeSets_supplementary.ipynb": OUT,
    "notebooks/Cellcounts_supplementary.ipynb": OUT,
    "notebooks/Subset.ipynb": OUT + "/subset_nb",
    "notebooks/PhenotypicActivity_EarlyTimePoint.ipynb": OUT,
    "notebooks/PhenotypicDistinctiveness_EarlyTimePoint.ipynb": OUT,
    "notebooks/mAP_of_individual_compounds_EarlyTimePoint.ipynb": OUT,
    "notebooks/mAP_of_individual_compounds_EarlyTimePoint_PhenotypicDistinctiveness.ipynb": OUT,
    "Analysis_redo.ipynb": OUT + "/analysis_redo",
    "EarlyTimepointResults.ipynb": OUT + "/repo_root_notebooks",
    "Figures_for_the_poster.ipynb": OUT + "/repo_root_notebooks",
}

PATH_RE = re.compile(r"""(['"])([^'"\n]*?\.csv(?:\.gz)?)\1""")


def new_path(old: str, nb: str, base: str, line: str) -> str:
    p = old.replace("\\\\", "/").replace("\\", "/")
    bn = p.rsplit("/", 1)[-1]
    writes = "to_csv" in line
    if bn == "LC00009948_MoA_Common_Names.csv":
        return f"{REPO}/copairs_csv/LC00009948_MoA_Common_Names.csv"
    # un-filtered normalised profiles: read straight from the Gallery
    m = re.fullmatch(r"(BR\d{8})(_4h|_24h)?_normalized_negcon\.csv(\.gz)?", bn)
    if m and not writes:
        plate, tp = m.group(1), m.group(2) or ""
        early = "EarlyTimePointProfiles" in p
        key = plate + (tp or ("_4h" if (early and plate == "BR00122248") else ""))
        if nb == "Analysis_redo.ipynb" and not early:
            # Analysis_redo writes PCA outputs next to these files: read the copy in its folder
            return f"{base}/UpdatedCopairsVersion/{bn}"
        return f"{GALLERY}/{PLATE_DIR[key]}/{plate}{tp}_normalized_negcon.csv.gz"
    bn = bn.replace("Aggregate_Result", "Aggregate_result")
    # files the early-time-point notebooks read but Analysis_redo makes: use the published copy
    if bn == "BR00122249_normalized_negcon_wo_phasefeatures.csv" and nb != "Analysis_redo.ipynb":
        return f"{REPO}/copairs_csv/UpdatedCopairsVersion/{bn}"
    # FractionRetreived reads the phenotypic-activity aggregates made by Analysis_redo
    if nb == "notebooks/FractionRetreived.ipynb" and "wrt_Control_woNAN" in bn:
        return f"{OUT}/analysis_redo/UpdatedCopairsVersion/{bn}"
    # early-time-point notebooks read wrt_Treatment / wrt_Control results made by Analysis_redo
    if nb.startswith("notebooks/") and "EarlyTimePoint" in nb and re.search(r"_mAP_wrt_(Treatment|Control)\.csv$", bn):
        return f"{OUT}/analysis_redo/UpdatedCopairsVersion/EarlyTimePointProfiles/{bn}"
    sub = "UpdatedCopairsVersion/EarlyTimePointProfiles" if "EarlyTimePointProfiles" in p else "UpdatedCopairsVersion"
    if nb in ("EarlyTimepointResults.ipynb", "Figures_for_the_poster.ipynb") and (
        bn.startswith(("BR00122248_normalized_negcon", "BR00122248_24h", "BR00122249_4h", "BR00122249_24h", "saguaro_48h"))
    ):
        sub = "UpdatedCopairsVersion/EarlyTimePointProfiles"
    return f"{base}/{sub}/{bn}"


def convert(nb_rel: str, base: str) -> tuple[Path, int]:
    src = ORIG / nb_rel
    dst = HERE / ("repo_root" if "/" not in nb_rel else "") / Path(nb_rel).name
    dst.parent.mkdir(exist_ok=True)
    nb = json.loads(src.read_text())
    n = 0
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        lines = "".join(cell["source"]).split("\n")
        out = []
        for line in lines:
            changed = []

            def repl(m):
                old = m.group(2)
                if "/" not in old and "\\" not in old:
                    return m.group(0)  # bare file name (none expected); leave
                new = new_path(old, nb_rel, base, line)
                changed.append(old)
                return f"{m.group(1)}{new}{m.group(1)}"

            line2 = PATH_RE.sub(repl, line)
            if changed:
                n += len(changed)
                line2 += "  # CellPaintMONO: data path changed (was " + "; ".join(
                    c.replace("\\\\", "\\") for c in changed) + ")"
            out.append(line2)
        text = "\n".join(out)
        cell["source"] = [l + "\n" for l in text.split("\n")[:-1]] + [text.split("\n")[-1]]
        cell["outputs"] = []
        cell["execution_count"] = None
    dst.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    return dst, n


def convert_utils(src_rel: str, dst: Path) -> int:
    text = (ORIG / src_rel).read_text()
    n = 0
    out = []
    for line in text.split("\n"):
        if "LC00009948_MoA_Common_Names.csv" in line:
            new = f"{REPO}/copairs_csv/LC00009948_MoA_Common_Names.csv"
            line2 = PATH_RE.sub(lambda m: f"{m.group(1)}{new}{m.group(1)}", line)
            line2 += "  # CellPaintMONO: data path changed (was " + PATH_RE.search(line).group(2).replace("\\\\", "\\") + ")"
            out.append(line2)
            n += 1
        else:
            out.append(line)
    dst.parent.mkdir(exist_ok=True)
    dst.write_text("\n".join(out))
    return n


if __name__ == "__main__":
    print("utils.py", convert_utils("notebooks/utils.py", HERE / "utils.py"))
    print("repo_root/utils.py", convert_utils("utils.py", HERE / "repo_root" / "utils.py"))
    only = sys.argv[1:]  # optional: only these notebooks (keys of NOTEBOOKS)
    for rel, base in NOTEBOOKS.items():
        if only and rel not in only:
            continue
        dst, n = convert(rel, base)
        print(dst.relative_to(HERE), n)
