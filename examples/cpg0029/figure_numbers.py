"""Paper numbers recomputed from the A3 re-run outputs (cpg0029), for REPRODUCTION_CHECK.md.

Run: conda run -n cpm-cpg0029 python figure_numbers.py
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

OUT = "/project/cell_paint_mono/downstream_reproduction/cpg0029/original_full"
REPO = "/project/cell_paint_mono/2022_09_07_New_phenotypic_dye_testing_CDoT_Broad_Analysis"
U = f"{OUT}/UpdatedCopairsVersion"
E = f"{U}/EarlyTimePointProfiles"
DYE = {"BR00122250": "Standard CP", "BR00122246": "CP + MitoBrilliant", "BR00122247": "CP + Phenovue phalloidin 400LS",
       "BR00122248": "Standard CP (exposed to ChromaLive)", "BR00122249": "ChromaLive + Hoechst"}


def agg(plate, kind, base=U):
    stem = f"{plate}_normalized_feature_select_negcon_batch" + ("_wo_phasefeatures" if plate == "BR00122249" else "")
    return pd.read_csv(f"{base}/{stem}_Aggregate_result_NegconNorm_mAP_{kind}.csv", index_col=0)


print("== Fig 4A / 5A: median mAP per dye set (all rows of the aggregate file, as the violin uses them)")
for kind in ["PhenotypicActivity", "Distinctiveness", "Distinctiveness_not_excluding_siscpds"]:
    for p, n in DYE.items():
        a = agg(p, kind)
        trt = a[a.Metadata_broad_sample != "control"]
        print(f"  {kind:40s} {n:38s} rows {len(a):3d} median {a.mean_average_precision.median():.4f} "
              f"(compounds only {trt.mean_average_precision.median():.4f}); below_corrected_p {int(a.below_corrected_p.sum())}")

print("== Supp Fig 3: fraction retrieved (authors' different_threshold_metric: count(corrected p < t) / 90 * 100)")
for kind, base, pub in [("wrt_Control_woNAN", f"{OUT}/analysis_redo/UpdatedCopairsVersion", "fraction_retreived.csv"),
                        ("PhenotypicActivity", U, None),
                        ("Distinctiveness", U, "fraction_retrieved_trmt.csv")]:
    rows = {}
    for p, n in DYE.items():
        a = agg(p, kind, base)
        rows[n] = {t: (a.corrected_p_value < t).sum() / 90 * 100 for t in [0.05, 0.01, 0.005, 0.001]}
    ours = pd.DataFrame(rows)
    print(f"  {kind}:\n{ours.round(2).to_string()}")
    if pub:
        pubdf = pd.read_csv(f"{REPO}/{pub}", index_col=0)
        print(f"  published {pub}: max abs diff {np.abs(ours.values - pubdf.values).max():.3g}")

print("== Fig 8 / Supp Fig 7: r^2 of OLS (y = other dye set, x = Standard CP), per-compound mAP")
for kind in ["PhenotypicActivity", "Distinctiveness"]:
    base = agg("BR00122250", kind)[["Metadata_broad_sample", "mean_average_precision"]]
    for p in ["BR00122246", "BR00122247", "BR00122249", "BR00122248"]:
        o = agg(p, kind)[["Metadata_broad_sample", "mean_average_precision"]]
        m = base.merge(o, on="Metadata_broad_sample")
        m = m[m.Metadata_broad_sample != "control"]  # the figures merge with the MoA table, which drops DMSO
        fit = sm.OLS(m.mean_average_precision_y, sm.add_constant(m.mean_average_precision_x)).fit()
        print(f"  {kind:20s} Standard CP vs {DYE[p]:38s} n={len(m)} r2={fit.rsquared:.3f}")

print("== Fig 4B / 5B legend: per-well cell count min / max over the 5 plates; Supp Table 2")
cc = pd.read_csv(f"{U}/cell_counts_all.csv")
vals = cc.drop(columns="Metadata_Well")
print(f"  min {vals.min().min()} max {vals.max().max()} (paper legend: 40 / 4882)")
st2 = pd.read_csv(f"{REPO}/Supplemental_Table_2.csv")
m = st2.merge(cc, on="Metadata_Well", suffixes=("_pub", "_ours"))
d = max(np.nanmax(np.abs(m[c + "_pub"] - m[c + "_ours"])) for c in st2.columns[1:])
print(f"  Supp Table 2: rows pub {len(st2)}, ours {len(cc)}, matched {len(m)}, max abs diff {d}")

print("== Fig 6A: median activity mAP, early time points (paper: ChromaLive 0.41 at 4 h, 0.53 at 24 h, 0.64 at 48 h)")
for stem, n in [("BR00122248_normalized_negcon_wo_phasefeatures", "ChromaLive+DRAQ7+Cas3/7 4 h"),
                ("BR00122248_24h_normalized_negcon_wo_phasefeatures", "ChromaLive+DRAQ7+Cas3/7 24 h"),
                ("BR00122249_4h_normalized_negcon_wo_phasefeatures", "ChromaLive 4 h"),
                ("BR00122249_24h_normalized_negcon_wo_phasefeatures", "ChromaLive 24 h"),
                ("saguaro_48h_fixedcell_negconnorm_woDNAandphasefeat", "ChromaLive 48 h (no DNA)")]:
    for kind in ["PhenotypicActivity_earlytimepoint", "Distinctiveness_earlytimepoint"]:
        try:
            a = pd.read_csv(f"{E}/{stem}_Aggregate_result_NegconNorm_mAP_{kind}.csv", index_col=0)
            print(f"  {kind:35s} {n:30s} median {a.mean_average_precision.median():.4f}")
        except FileNotFoundError as e:
            print(f"  {kind:35s} {n:30s} missing")
