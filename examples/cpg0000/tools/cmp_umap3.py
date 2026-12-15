from scipy.spatial import procrustes
for f in ["for_paper/Figure_2_source.csv","for_paper/Extended_data_figures_5-10_data_source.csv"]:
    a=head(f); b=ours(f); xy=["umap 1","umap 2"]; meta=[c for c in a.columns if c not in xy]
    print("\n###",f,a.shape,b.shape)
    for c in meta:
        ne=(a[c].astype(str)!=b[c].astype(str)).sum()
        if ne: print("  column",c,"differs in",ne,"rows; value counts pub/our equal:", a[c].value_counts().sort_index().equals(b[c].value_counts().sort_index()))
    same_meta=(a[meta].astype(str)==b[meta].astype(str)).all(1)
    print("  rows with identical metadata in same position:", same_meta.sum())
    A=a.loc[same_meta,xy].values; B=b.loc[same_meta,xy].values
    print("  coords (those rows): max |diff| %.3g; Procrustes disparity %.3g"%(abs(A-B).max(), procrustes(A,B)[2]))
