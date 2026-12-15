num=["mean_average_precision","nlog10pvalue","corrected_p_value","nlog10correctedpvalue"]
fl=["above_p_threshold","above_corrected_p_threshold"]
cmp("for_paper/Figure_4a_source.csv", ["Description","Metadata_broad_sample"], num, fl)
cmp("cellprofiler_replicability_map.csv", ["Description","Metadata_broad_sample"], num, fl)
m=cmp("for_paper/Figure_4b_source.csv", ["Description","Metadata_matching_target"], num, fl)
cmp("for_paper/Figure_4c_source.csv", ["Description","Metadata_matching_target"], num, fl)
cmp("for_paper/Extended_data_figure_1_source.csv", ["Description","Metadata_broad_sample","Metadata_Well","Modality"] , num, fl)
for f in ["cellprofiler_replicability_fr.csv","cellprofiler_matching_fr.csv","cellprofiler_gene_compound_matching_fr.csv","cellprofiler_replicability_orf_same_fr.csv","cellprofiler_replicability_orf_different_fr.csv"]:
    a=head(f); b=ours(f); m=a.merge(b,on="Description",suffixes=("_pub","_our"))
    m["diff"]=m.fr_our-m.fr_pub
    print("\n###", f, "rows", len(a), len(b)); print(m[["Description","fr_pub","fr_our","diff"]].to_string(index=False))
