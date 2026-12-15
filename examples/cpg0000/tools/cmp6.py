for f,k in [("replicability_pvalue.csv",["Modality","Cell","time"]),("matching_pvalue.csv",["Modality","Cell","time"]),("gene_compound_matching_pvalue.csv",None),("crispr_orf_pvalue.csv",None)]:
    a=head(f); b=ours(f)
    print("\n###",f,a.shape,b.shape, list(a.columns)==list(b.columns))
    if k is None: k=[c for c in a.columns if c not in ("statistic","pvalue")]
    m=a.merge(b,on=k,suffixes=("_pub","_our"))
    m["dstat"]=(m.statistic_pub-m.statistic_our).abs()
    print(m[k+["statistic_pub","statistic_our","pvalue_pub","pvalue_our"]].to_string(index=False))
