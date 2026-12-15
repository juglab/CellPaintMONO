process PYCYTOMINER_ANNOTATE {
    tag "${meta.id}"
    label 'process_single'
    label 'pycytominer'

    conda "${moduleDir}/environment.yml"

    input:
    tuple val(meta), path(profiles), path(platemap), path(external)
    path config

    output:
    tuple val(meta), path("${meta.plate}_augmented.csv.gz"), emit: profiles
    path 'versions.yml'                                    , emit: versions

    script:
    def external_arg = external ? "--external ${external}" : ''
    """
    pycytominer_step.py annotate \\
        --config ${config} \\
        --profiles ${profiles} \\
        --platemap ${platemap} \\
        ${external_arg} \\
        --output ${meta.plate}_augmented.csv.gz \\
        --process "${task.process}"
    echo "    container: ${task.container ?: 'none'}" >> versions.yml
    """

    stub:
    """
    cp ${profiles} ${meta.plate}_augmented.csv.gz
    printf '"%s":\\n    pycytominer: stub\\n' "${task.process}" > versions.yml
    """
}
