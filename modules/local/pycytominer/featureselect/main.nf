/*
 * One feature-selection section over all plates of one batch (level `batch` or `plate`).
 * Also writes which features each operation removes (*_dropped.csv).
 */
process PYCYTOMINER_FEATURESELECT {
    tag "${meta.id}"
    label 'process_medium'
    label 'pycytominer'

    conda "${moduleDir}/environment.yml"

    input:
    tuple val(meta), path(profiles, stageAs: 'input/*', arity: '1..*')
    path config

    output:
    tuple val(meta), path("out/*.csv.gz")     , emit: profiles
    tuple val(meta), path("out/*_dropped.csv"), emit: dropped
    path 'versions.yml'                       , emit: versions

    script:
    def section = meta.section
    def suffix = section.startsWith('feature_select_') ? (section - 'feature_select_') : ''
    """
    pycytominer_step.py feature_select \\
        --config ${config} \\
        --section ${section} \\
        --batch ${meta.batch} \\
        --profiles ${profiles.join(' ')} \\
        --suffix '${suffix}' \\
        --outdir out \\
        --process "${task.process}"
    echo "    container: ${task.container ?: 'none'}" >> versions.yml
    """

    stub:
    """
    mkdir -p out
    for f in ${profiles.join(' ')}; do cp \$f out/\$(basename \$f .csv.gz)_feature_select.csv.gz; done
    echo feature,rule > out/${meta.batch}_dropped.csv
    printf '"%s":\\n    pycytominer: stub\\n' "${task.process}" > versions.yml
    """
}
