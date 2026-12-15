k5b=["level_0","level_1","Cell","Genetic_Perturbation","Modality_1_timepoint","Modality_2_timepoint"]
cmp("for_paper/Figure_5b_source.csv", k5b, ["cosine_sim"], ["Metadata_matching_target","Metadata_broad_sample"])
cmp("for_paper/Figure_5a_source.csv", ["level_0","level_1","Cell","ORF_time","CRISPR_time"], ["cosine_sim"], ["Metadata_matching_target","Metadata_broad_sample"])
cmp("compound_genetic_perturbation_cosine_similarity.csv", ["Cell","Genetic_Perturbation","Modality_1_timepoint","Modality_2_timepoint","Metadata_broad_sample","Metadata_matching_target"], ["cosine_sim"])
cmp("cosine_similarities_threshold_pvalue.csv", ["cell","genetic_perturbation"], ["fishers_exact_statistic","fishers_exact_pvalue"])
cmp("cosine_similarities_orf_crispr_threshold_pvalue.csv", ["cell"], ["fishers_exact_statistic","fishers_exact_pvalue"])
