import scipy.stats as sps, numpy as np
# recompute the authors' one-sample t statistics from the PUBLISHED map tables, compare with the PUBLISHED p-value tables
for mapf,pf,keys in [("cellprofiler_replicability_map.csv","replicability_pvalue.csv",["Modality","Cell","time"]),
                     ("cellprofiler_matching_map.csv","matching_pvalue.csv",["Modality","Cell","time"]),
                     ("cellprofiler_gene_compound_matching_map.csv","gene_compound_matching_pvalue.csv",["Modality1","Modality2","Cell"])]:
    m=head(mapf); p=head(pf)
    r=m.groupby(keys).mean_average_precision.apply(lambda v: sps.ttest_1samp(v.values,0).statistic).reset_index(name="t_from_pub_map")
    x=p.merge(r,on=keys); d=(x.statistic-x.t_from_pub_map).abs()
    print(pf, "groups", len(x), "matching published table (|diff|<1e-9):", (d<1e-9).sum(), "max diff", round(d.max(),4))
    if (d>1e-9).any(): print(x[d>1e-9][keys+["statistic","t_from_pub_map"]].to_string(index=False))
