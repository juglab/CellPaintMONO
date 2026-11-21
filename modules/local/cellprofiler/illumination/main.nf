include { fovTable; cellprofilerEnv } from '../../utils'

process CELLPROFILER_ILLUMINATION {
    tag "${meta.id}"
    label 'process_medium'
    label 'cellprofiler'

    input:
    tuple val(meta), val(fovs), path(images, stageAs: 'images/*')
    path cppipe
    val channels

    output:
    tuple val(meta), path('illum/*.npy'), emit: illum
    path 'load_data.csv'                , emit: load_data
    path 'versions.yml'                 , emit: versions

    script:
    def args = task.ext.args ?: ''
    """
    ${cellprofilerEnv()}
    printf '%b\\n' '${fovTable(fovs, channels)}' > fovs.csv
    make_load_data.py \\
        --fovs fovs.csv \\
        --channels ${channels.join(',')} \\
        --image_dir images \\
        --output load_data.csv
    mkdir -p illum
    cellprofiler -c -r ${args} \\
        -p ${cppipe} \\
        -o illum \\
        --data-file load_data.csv

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        cellprofiler: \$(cellprofiler --version 2>/dev/null | tail -n 1)
    END_VERSIONS
    """

    stub:
    """
    mkdir -p illum
    for channel in ${channels.join(' ')}; do touch illum/${meta.plate}_Illum\${channel}.npy; done
    touch load_data.csv
    printf '"%s":\\n    cellprofiler: stub\\n' "${task.process}" > versions.yml
    """
}
