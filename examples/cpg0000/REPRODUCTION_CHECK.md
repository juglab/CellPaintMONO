# cpg0000: reproduction of the authors' analysis on the published profiles (task A3)

Run 2026-12-13. Input: the published per-well profiles at commit 56845c7 (sha256 of all 357 files of
`2020_11_04_CPJUMP1` checked against the Git LFS pointers). "Published" values below are the committed
files (`git show 56845c7:benchmark/output/...`) and the numbers printed in the paper's figures.
Our tables: `/project/cell_paint_mono/downstream_reproduction/cpg0000/original_full/output/`; run log and
per-notebook logs: `.../original_full/logs/`.

## What was changed in the working copies

Only paths and figure saving; every changed line ends in `# CellPaintMONO:`.

- A first cell defines `REPO` (the authors' clone, read-only) and `OUT` (our output folder).
- `"../metadata/..."` → `f"{REPO}/metadata/..."`, `"input/..."` → `f"{REPO}/benchmark/input/..."`
  (`visualization/input` for the two visualization notebooks), `"output/..."` → `f"{OUT}/output/..."`.
- `0.create-experiment-metadata`: the batch name is taken from the path with `_.split("/")[-2]` instead of
  `[3]`; with the absolute path, `[3]` would be the wrong element. `[-2]` is the same folder.
- `fig.write_image(...)` and `plt.savefig(...)` are commented out (figures stay inline until approved).
- `utils.py` (copy next to the notebooks): `load_data` reads from the absolute profiles folder instead of `../profiles`.
- `4.visualize-similarities`: one cell added at the end that prints the percentages drawn on the Fig. 5
  violins (the authors compute them but only draw them).
- Not adapted or run: `12.visualize-brd4` (downloads raw images from S3 to make a montage; no profile analysis),
  `old_notebooks_v1/`, `old_notebooks_v2/` (not part of the paper).

Environment: copairs @ 880f22a and all other versions the authors pinned (see `environment.yml`).
Notebooks 0, 1.0–1.3, 2, 4, 5, 6, 7, 9, 10, 11 and visualization/1 ran in the existing env `analysis`;
`cpm-cpg0000` is its exact clone plus two version fixes (matplotlib-inline 0.1.6, setuptools 75.8.0) that
only the matplotlib/UMAP notebooks (visualization/0, 3, 8) need; those ran in `cpm-cpg0000`.

Run time: 1.0 took 11 min for all 40 primary plates with `null_size` 100,000 (1.1: 1 min, 1.2: 1 min),
so no plate subset was needed.

## Results

Why p values differ at all: `utils.run_pipeline` draws the 100,000 random average-precision scores with
`seed=None` (copairs 880f22a `random_ap`), so every run gives slightly different p and q values. mAP itself
has no randomness. A reagent with q close to 0.05 can fall on either side, and the later steps (matching,
compound–gene matching) only use reagents with q < 0.05, so those flips spread into them.

| Figure / number | Published | Ours | Verdict |
|---|---|---|---|
| `experiment-metadata.tsv` (plate list) | file at 56845c7 | byte-identical | **PASS** |
| **Fig. 4a** mAP per reagent (`Figure_4a_source.csv`, 3,084 rows) | | all 3,084 values identical (exact equality); same rows and columns | **PASS** |
| Fig. 4a p / q values | | max \|Δq\| 0.019; q < 0.05 status agrees for 3,079 of 3,084 (5 reagents with q between 0.0487 and 0.0516 flip) | **DIFF**, permutation noise |
| Fig. 4a fraction retrieved (12 values) | CSV: 0.761, 0.682, 0.056, 0.954, 0.679, 0.044 (A549 compound short, CRISPR short, ORF short, compound long, CRISPR long, ORF long); 0.775, 0.669, 0.369, 0.660, 0.475, 0.200 (U2OS, same order) | 0.758, 0.679, 0.056, 0.954, 0.682, 0.044; 0.771, 0.669, 0.369, 0.660, 0.479, 0.200 | **DIFF**, at most 0.004 (permutation noise); 7 of 12 identical |
| Fig. 4a fraction retrieved as printed in the paper figure | A549 0.761, 0.682, **0.05**, 0.954, 0.679, **0.05**; U2OS 0.775, 0.669, 0.369, **0.663**, **0.482**, 0.2 | as above | the paper figure itself differs from the repo CSV (0.056/0.044 vs 0.05; 0.660 vs 0.663; 0.475 vs 0.482): it comes from another run. Ours is as close to both as they are to each other |
| **Fig. 4b** sister matching mAP (`Figure_4b_source.csv`) | 1,557 rows | 1,552 rows. Identical mAP for 5 of 8 groups (compound A549 long, compound U2OS long, CRISPR A549 long, CRISPR U2OS short and long); the 3 groups that lost a borderline reagent (compound A549 short, compound U2OS short, CRISPR A549 short) differ by at most 0.020 | **DIFF**, follows from the 5 q flips above |
| Fig. 4b fraction retrieved | CSV: compound A549 short 0.142, long 0.169, U2OS short 0.043, long 0.251; CRISPR A549 short 0.110, long 0.123, U2OS short 0.068, long 0.171. Paper figure: 0.133, 0.169, 0.043, 0.246; 0.11, 0.123, 0.068, 0.167 | 0.137, 0.169, 0.044, 0.254; 0.111, 0.123, 0.068, 0.171 | **DIFF**, at most 0.005 vs CSV, 0.008 vs paper figure |
| Paper text: "only ~5–25% of [compounds] match their sister compounds", "only 7–17% of the CRISPR reagents" | 5–25 %, 7–17 % | compounds 4.4–25.4 %, CRISPR 6.8–17.1 % | **PASS** (same rounded ranges) |
| **Fig. 4c** compound–gene matching mAP (`Figure_4c_source.csv`) | 1,162 rows | 1,165 rows; identical mAP for the 7 of 16 groups whose input sets did not change; others differ by at most 0.125 (small groups) | **DIFF**, follows from the q flips |
| Fig. 4c fraction retrieved (16 values) | CSV and paper figure agree except compound_A549_short–CRISPR_short: CSV 0.015, paper figure 0.008 | 15 of 16 identical to the CSV; compound_A549_short–CRISPR_short 0.008 (= paper figure) | **PASS** vs paper figure, 1 DIFF vs CSV |
| **Extended Data Fig. 1** ORF same / different well position (`Extended_data_figure_1_source.csv`) | 2,560 rows; fr 0.247, 0.234, 0.425, 0.241 (same) and 0.019, 0.025, 0.237, 0.113 (different) | all 2,560 mAP identical; all 8 fr identical; q < 0.05 status agrees 2,560 / 2,560 | **PASS** |
| **Fig. 5b** cosine compound vs CRISPR/ORF of its target (`Figure_5b_source.csv`, 7,456 rows) | | same rows; max \|Δcosine\| 7.8e-16 (float rounding) | **PASS** |
| Fig. 5b percentages beyond the null 5th / 95th percentile | A549 CRISPR 4.24 / 8.26 %, A549 ORF 3.81 / 7.99 %, U2OS CRISPR 3.70 / 9.76 %, U2OS ORF 3.76 / 9.33 %; n = 1,864 | identical (4.24 / 8.26, 3.81 / 7.99, 3.70 / 9.76, 3.76 / 9.33); n = 1,864 | **PASS** |
| Fig. 5b Fisher's exact tests (Supp. Table 4, `cosine_similarities_threshold_pvalue.csv`) | | identical (exact equality) | **PASS** |
| **Fig. 5a** cosine ORF vs CRISPR of the same gene (`Figure_5a_source.csv`, 1,280 rows) | | max \|Δcosine\| 6.1e-16 | **PASS** |
| Fig. 5a percentages | A549 3.92 / 8.21 %, U2OS 3.73 / 9.28 %; n = 3,728 | identical; n = 3,728 | **PASS** |
| Fig. 5a Fisher's exact tests (Supp. Table 3) | | identical | **PASS** |
| `compound_genetic_perturbation_cosine_similarity.csv` and the strongest-match lists (Supp. Tables 5, 6, printed by notebook 7) | | identical (max 7.8e-16) | **PASS** |
| Supplementary t tests (notebooks 6, 7), replicate retrieval (`replicability_pvalue.csv`) | 12 values | identical | **PASS** |
| Supplementary t tests, sister matching and compound–gene matching (`matching_pvalue.csv`, `gene_compound_matching_pvalue.csv`, `crispr_orf_pvalue.csv`) | | differ (e.g. compound_long–ORF_long A549: published 13.67, ours 14.97); all "<0.05" calls agree except one row that is not significant in both (0.12 vs 0.09) | **DIFF**. Cause found: the published t-test tables are **older than** the published mAP tables. Recomputing the authors' t-test from the published `cellprofiler_*_map.csv` gives our value exactly where the mAP rows are unchanged (14.968 for that row); 3 of 8 matching groups and 9 of 16 compound–gene groups of the published t-test table do not match the published mAP table |
| Supp. Table 2 data-point counts (notebook 9) | printed in the authors' executed notebook | replicate retrieval identical; matching counts differ by 1–6 | **DIFF**: the printed counts in the authors' notebook are also older than the committed mAP tables (e.g. compound_long_U2OS 285 printed vs 279 rows in the committed table; ours 279) |
| Extended Data Fig. 2 (notebooks 10, 11; BRD4) | printed tables | identical mAP; −log10 p values differ slightly (e.g. 4.095 vs 4.073) | **PASS** for mAP; p values permutation noise |
| **Fig. 2** UMAP (`Figure_2_source.csv`) | 2,799 points | same 2,799 points (same metadata, as a multiset; the authors shuffle the rows with an unseeded `sample(frac=1)`), but different coordinates: Procrustes disparity of plate × perturbation-type centroids 0.25, of gene centroids 0.52 | **DIFF**: the layout is not reproduced. Same input and `random_state=157`, so the cause is the UMAP/numba/pynndescent build (only umap-learn 0.5.3 is pinned; numba 0.63.1, pynndescent 0.5.13 here). Expected (plan, gap 10) |
| **Extended Data Figs. 5–10** UMAPs (`Extended_data_figures_5-10_data_source.csv`) | 10,817 points | same points, different coordinates (disparity 0.19 at plate level, 0.66 at gene level) | **DIFF**, same cause |
| Extended Data Fig. 4 (plate maps, clinical phase), polypharmacology figures (notebook 5) | figures; notebook 5 prints counts | ran without error; printed text identical | **PASS** (metadata only). Note: `visualization/0` calls `plt.close()` after saving, so its plate maps are not shown inline (as in the authors' notebook) |

## Sources that disagree (recorded, not resolved)

1. Paper figure labels vs repo CSVs (Fig. 4a/4b fraction retrieved): differ in the 3rd decimal; both are
   single runs of the unseeded permutation test.
2. Published t-test tables and the counts printed in notebook 9 were made from an earlier version of the
   mAP tables than the committed `cellprofiler_*_map.csv` (git history: t-tests re-run in 4cc4aac, then
   2f5c177 "Fix error with crispr reagents without a sister guide" the same day).
3. The clone's working tree has regenerated `Figure_5a_source.csv`, `Figure_5b_source.csv` (2026-03-31) and
   `cellprofiler_*` tables; `claude/.../published_Chandrasekaran2024/figure_source_tables` links to that
   working tree, not to the committed files. Values differ only in the last float digit for 5a/5b, but the
   regenerated `cellprofiler_*` tables also carry other permutation draws.
4. `benchmark/output/cosine_similarities_n_1_threshold_pvalue.csv` is committed but no current notebook
   writes it.
5. The paper's code-availability commit is 6ba3fcd; the clone is at 56845c7 (only notebook 7 and the
   UMAP outputs changed in between).
6. The plan (C2) says feature selection is "across the 20 plates per cell line"; the published files have
   the same 904 features on all 51 plates of the batch, i.e. one selection over the whole batch.

## Summary

Everything without randomness reproduces exactly: plate metadata, every replicate-retrieval mAP, the ORF
well-position analysis, all cosine similarities, the Fig. 5 percentages and Fisher tests. The permutation
p values differ by run, which moves 5 of 3,084 reagents across q = 0.05 and changes fraction retrieved by
at most 0.004 (Fig. 4a) and 0.008 (Fig. 4b, 4c). The UMAP layouts (Fig. 2, Extended Data 5–10) do not
reproduce. To make p values repeatable in later runs, a seed would have to be passed into copairs, which
the authors' code does not do; we have not changed this.
