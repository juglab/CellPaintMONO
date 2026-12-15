from scipy.spatial import procrustes
for f,keys in [("for_paper/Figure_2_source.csv",["Plate","Modality","Pert"]),("for_paper/Figure_2_source.csv",["Modality","Gene"]),
               ("for_paper/Extended_data_figures_5-10_data_source.csv",["Plate","Modality","Pert"]),("for_paper/Extended_data_figures_5-10_data_source.csv",["Cell","time","Modality","Gene"])]:
    a=head(f); b=ours(f); xy=["umap 1","umap 2"]
    g=a.groupby(keys)[xy].mean().join(b.groupby(keys)[xy].mean(),rsuffix="_o",how="inner")
    print(f, keys, "groups", len(g), "Procrustes disparity %.4f"%procrustes(g[xy].values, g[[x+"_o" for x in xy]].values)[2])
