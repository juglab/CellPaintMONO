process CYTOMINER_INGEST {
    tag "${meta.id}"
    label 'process_medium'
    label 'pycytominer'

    conda "${moduleDir}/environment.yml"

    input:
    tuple val(meta), path(merged, stageAs: 'merged'), path(exclude)
    val compartments

    output:
    tuple val(meta), path("${meta.plate}.sqlite"), emit: sqlite
    path 'versions.yml'                          , emit: versions

    script:
    def exclude_arg = exclude ? "--exclude ${exclude}" : ''
    """
    cytominer_ingest.py \\
        --merged merged \\
        --compartments ${compartments.join(',')} \\
        --plate ${meta.plate} \\
        ${exclude_arg} \\
        --output ${meta.plate}.sqlite

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python -c 'import sys; print(sys.version.split()[0])')
        pandas: \$(python -c 'import pandas; print(pandas.__version__)')
        container: ${task.container ?: 'none'}
    END_VERSIONS
    """

    stub:
    """
    touch ${meta.plate}.sqlite
    printf '"%s":\\n    python: stub\\n' "${task.process}" > versions.yml
    """
}
