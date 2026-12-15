process PYCYTOMINER_AGGREGATE {
    tag "${meta.id}"
    label 'process_medium'
    label 'pycytominer'

    conda "${moduleDir}/environment.yml"

    input:
    tuple val(meta), path(sqlite)
    path config

    output:
    tuple val(meta), path("${meta.plate}.csv.gz"), emit: profiles
    path 'versions.yml'                          , emit: versions

    script:
    """
    pycytominer_step.py aggregate \\
        --config ${config} \\
        --sqlite ${sqlite} \\
        --output ${meta.plate}.csv.gz \\
        --process "${task.process}"
    echo "    container: ${task.container ?: 'none'}" >> versions.yml
    """

    stub:
    """
    echo "Metadata_Plate,Metadata_Well" | gzip > ${meta.plate}.csv.gz
    printf '"%s":\\n    pycytominer: stub\\n' "${task.process}" > versions.yml
    """
}
