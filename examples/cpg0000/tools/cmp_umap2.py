from scipy.spatial import procrustes
f="for_paper/Figure_2_source.csv"
a=head(f); b=ours(f); xy=["umap 1","umap 2"]; meta=[c for c in a.columns if c not in xy]
print(a.shape,b.shape, list(a.columns)==list(b.columns), "meta equal:", a[meta].astype(str).equals(b[meta].astype(str)))
d=(a[xy]-b[xy]).abs(); print("max diff", d.values.max(), "mean", d.values.mean())
print("procrustes", procrustes(a[xy].values,b[xy].values)[2])
