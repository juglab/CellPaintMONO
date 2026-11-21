include { uvRun; uvVersions } from '../utils'

process COMPARE_EXPORTS {
    tag "${meta.id}"
    label 'process_single'
    label 'uv'

    input:
    tuple val(meta), path(test, stageAs: 'test'), path(test_illum, stageAs: 'test_illum/*'), path(reference, stageAs: 'reference'), path(reference_illum, stageAs: 'reference_illum/*')

    output:
    tuple val(meta), path('comparison'), emit: results
    path 'versions.yml'                , emit: versions

    script:
    def args = task.ext.args ?: ''
    def illum = reference_illum ? "--test_illum ${test_illum.join(' ')} --reference_illum ${reference_illum.join(' ')}" : ''
    """
    ${uvRun(projectDir)} python -m cellpaintmono.workflow.compare_exports exports \\
        --test test \\
        --reference reference \\
        --output comparison \\
        ${illum} ${args}

    ${uvVersions(task.process, projectDir)}
    """

    stub:
    """
    mkdir -p comparison
    echo '{"passed": true}' > comparison/summary.json
    printf '"%s":\\n    cellpaintmono: stub\\n' "${task.process}" > versions.yml
    """
}
