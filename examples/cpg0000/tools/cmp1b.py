a=head("cellprofiler_replicability_map.csv"); b=ours("cellprofiler_replicability_map.csv")
m=a.merge(b,on=["Description","Metadata_broad_sample"])
fl=m[m.above_corrected_p_threshold_x!=m.above_corrected_p_threshold_y]
print("replicability flips (q<0.05 status):"); print(fl[["Description","Metadata_broad_sample","corrected_p_value_x","corrected_p_value_y"]].to_string(index=False))
for f,k in [("for_paper/Figure_4b_source.csv","Metadata_matching_target"),("for_paper/Figure_4c_source.csv","Metadata_matching_target")]:
    a=head(f); b=ours(f); m=a.merge(b,on=["Description",k],how="outer",indicator=True)
    m["d"]=(m.mean_average_precision_x-m.mean_average_precision_y).abs()
    g=m.groupby("Description").agg(rows_pub=("mean_average_precision_x","count"),rows_our=("mean_average_precision_y","count"),n_map_diff=("d",lambda s:(s>1e-9).sum()),max_diff=("d","max"))
    print("\n",f); print(g.to_string())
