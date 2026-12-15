# Source

Copied unchanged from jump-cellpainting/2024_Chandrasekaran_NatureMethods @ 56845c7,
folder `config_files/` (licence BSD-3-Clause, see that repository's LICENSE). These are the
Broad profiling-recipe (@ 3427898) configs the authors ran on batch 2020_11_04_CPJUMP1.

The three modality configs differ only in `annotate.external.file`; the feature-selection
config differs from them only in its `perform` flags. Feature selection runs at `level: batch`
over all 51 plates listed in `config_compounds_crispr_orf_feature_select.yml`.
