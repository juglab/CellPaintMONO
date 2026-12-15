import scipy.stats as sps
for src,df in [("pub",head("cellprofiler_gene_compound_matching_map.csv")),("our",ours("cellprofiler_gene_compound_matching_map.csv"))]:
    g=df.query('Modality1=="compound_long" and Modality2=="orf_long" and Cell=="A549"')
    print(src, len(g), sps.ttest_1samp(g.mean_average_precision.values,0).statistic)
    g=df.query('Modality1=="compound_long" and Modality2=="crispr_long" and Cell=="A549"')
    print(src, len(g), sps.ttest_1samp(g.mean_average_precision.values,0).statistic)
a=head("cellprofiler_replicability_map.csv")
for d,g in a.groupby(["Modality","Cell","time"]):
    pass
