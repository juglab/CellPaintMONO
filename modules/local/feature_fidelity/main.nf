include { uvRun; uvVersions } from '../utils'

process FEATURE_FIDELITY {
    tag "${meta.id}"
    label 'process_medium'
    label 'uv'

    input:
    tuple val(meta), path(reference, stageAs: 'reference'), path(test, stageAs: 'test')
    val channels

    output:
    tuple val(meta), path('fidelity'), emit: results
    path 'versions.yml'              , emit: versions

    script:
    def worked_example = meta.worked_example_image ? "worked_example_image: ${meta.worked_example_image}" : ''
    """
    printf '%b\\n' '${[
        "reference_dir: reference",
        "test_dir: test",
        "output_dir: fidelity",
        "reference_label: ${meta.reference_label}",
        "test_label: ${meta.test_label}",
        "channels: [${channels.join(', ')}]",
        worked_example,
    ].join('\\n')}' > fidelity.yaml
    ${uvRun(projectDir)} python '${projectDir}/scripts/fidelity/run_all.py' --config fidelity.yaml
    cp fidelity.yaml fidelity/

    ${uvVersions(task.process, projectDir)}
    """

    stub:
    """
    mkdir -p fidelity/tables fidelity/figures
    touch fidelity/tables/feature_group_summary.csv
    printf '"%s":\\n    cellpaintmono: stub\\n' "${task.process}" > versions.yml
    """
}
