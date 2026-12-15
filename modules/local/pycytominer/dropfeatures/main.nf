/*
 * Drop features by name pattern (config key `drop_features`) and write the dropped names.
 */
process PYCYTOMINER_DROPFEATURES {
    tag "${meta.id}"
    label 'process_single'
    label 'pycytominer'

    conda "${moduleDir}/environment.yml"

    input:
    tuple val(meta), path(profiles, stageAs: 'input/*')
    path config

    output:
    tuple val(meta), path("*.csv.gz")     , emit: profiles
    tuple val(meta), path("*_dropped.csv"), emit: dropped
    path 'versions.yml'                   , emit: versions

    script:
    """
    pycytominer_step.py drop_features \\
        --config ${config} \\
        --profiles ${profiles} \\
        --output ${profiles.name} \\
        --process "${task.process}"
    echo "    container: ${task.container ?: 'none'}" >> versions.yml
    """

    stub:
    """
    cp ${profiles} ${profiles.name}
    echo feature,rule > ${profiles.name - '.csv.gz'}_dropped.csv
    printf '"%s":\\n    pycytominer: stub\\n' "${task.process}" > versions.yml
    """
}
