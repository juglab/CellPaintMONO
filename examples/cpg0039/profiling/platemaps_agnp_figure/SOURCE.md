# AgNP platemaps with the authors' figure labels

Written from the metadata columns of the published Fig 3 file
`profiles/2021_10_08_AgNPViability/2_FeatSelect_negconNonTrAndAgNP.csv` (one file per plate, all 60
wells). They differ from the deposited `metadata/platemaps/2021_10_08_AgNPViability/platemap_agnp{1,2}.txt`
in `control_type`: the figure file marks as `negcon` the Non-treated wells **and** the lowest dose of
each nanoparticle (12 wells per plate; the deposited platemaps mark 6). That is the normalisation
reference of the published file (its name says "negconNonTrAndAgNP"), so the subsets use these labels.
Checked: the published file is remade from the backend per-well files with these labels (338 of 339
features identical, values to 5e-13; the one difference is a tie between two identical columns).
