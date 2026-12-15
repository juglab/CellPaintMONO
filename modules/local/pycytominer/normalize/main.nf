/*
 * One normalisation section (meta.section); output <plate>_normalized[_<suffix>].csv.gz.
 */
process PYCYTOMINER_NORMALIZE {
    tag "${meta.id}"
    label 'process_single'
    label 'pycytominer'

    conda "${moduleDir}/environment.yml"

    input:
    tuple val(meta), path(profiles)
    path config

    output:
    tuple val(meta), path("${meta.plate}_normalized*.csv.gz"), emit: profiles
    path 'versions.yml'                                      , emit: versions

    script:
    def section = meta.section
    def suffix = section.startsWith('normalize_') ? "_${section - 'normalize_'}" : ''
    """
    pycytominer_step.py normalize \\
        --config ${config} \\
        --section ${section} \\
        --profiles ${profiles} \\
        --output ${meta.plate}_normalized${suffix}.csv.gz \\
        --process "${task.process}"
    echo "    container: ${task.container ?: 'none'}" >> versions.yml
    """

    stub:
    def section = meta.section
    def suffix = section.startsWith('normalize_') ? "_${section - 'normalize_'}" : ''
    """
    cp ${profiles} ${meta.plate}_normalized${suffix}.csv.gz
    printf '"%s":\\n    pycytominer: stub\\n' "${task.process}" > versions.yml
    """
}
