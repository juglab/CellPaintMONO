from scipy.spatial import procrustes
import numpy as np
for f in ["for_paper/Figure_2_source.csv","for_paper/Extended_data_figures_5-10_data_source.csv"]:
    a=head(f); b=ours(f); xy=["umap 1","umap 2"]
    meta=[c for c in a.columns if c not in xy+["Size"]]
    if "Size" in a: 
        a["Size"]=a.Size.round(9); b["Size"]=b.Size.round(9); meta=meta+["Size"]
    ka=a[meta].astype(str).agg("|".join,axis=1); kb=b[meta].astype(str).agg("|".join,axis=1)
    print("\n###",f,a.shape,b.shape,"same multiset of metadata rows:", sorted(ka)==sorted(kb))
    ga=a.groupby(ka)[xy].mean(); gb=b.groupby(kb)[xy].mean(); g=ga.join(gb,rsuffix="_o",how="inner")
    A=g[xy].values; B=g[[x+"_o" for x in xy]].values
    print("  groups (identical metadata):",len(g)," max |diff| of group means %.3g"%abs(A-B).max(), " Procrustes disparity %.4f"%procrustes(A,B)[2])
    # exact row multiset of coordinates?
    ca=np.sort(a[xy].round(5).values,axis=0); cb=np.sort(b[xy].round(5).values,axis=0)
    print("  sorted coordinate columns identical (5 dp):", np.array_equal(ca,cb))
