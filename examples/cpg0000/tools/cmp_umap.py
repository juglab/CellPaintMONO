from scipy.spatial import procrustes
for f in ["for_paper/Figure_2_source.csv","for_paper/Extended_data_figures_5-10_data_source.csv"]:
    a=head(f); b=ours(f)
    xy=[c for c in a.columns if "umap" in c.lower() or c in ("x","y")]
    meta=[c for c in a.columns if c not in xy]
    print("\n###",f,a.shape,b.shape,"cols equal",list(a.columns)==list(b.columns),"xy",xy)
    print("  metadata columns identical row by row:", a[meta].astype(str).equals(b[meta].astype(str)))
    A=a[xy].values; B=b[xy].values
    d=abs(A-B)
    print("  coords max |diff| %.3g, mean %.3g; exactly equal rows %d of %d"%(d.max(), d.mean(), (d.max(1)==0).sum(), len(d)))
    _,_,disp=procrustes(A,B); print("  Procrustes disparity (0 = same shape up to rotation/scale): %.3g"%disp)
