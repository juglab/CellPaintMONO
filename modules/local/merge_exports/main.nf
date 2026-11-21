include { uvRun; uvVersions } from '../utils'

process MERGE_EXPORTS {
    tag "${meta.id}"
    label 'process_single'
    label 'uv'

    input:
    tuple val(meta), path(exports, stageAs: 'exports/fov_*')

    output:
    tuple val(meta), path("${meta.series}"), emit: merged
    path 'versions.yml'                    , emit: versions

    script:
    """
    ${uvRun(projectDir)} python -m cellpaintmono.workflow.merge_exports \\
        --output ${meta.series} \\
        ${exports.join(' ')}

    ${uvVersions(task.process, projectDir)}
    """

    stub:
    """
    mkdir -p ${meta.series}
    cp exports/fov_1/*.csv ${meta.series}/
    printf '"%s":\\n    cellpaintmono: stub\\n' "${task.process}" > versions.yml
    """
}
