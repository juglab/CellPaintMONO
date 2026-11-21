include { fovTable; cellprofilerEnv } from '../../utils'

process CELLPROFILER_ANALYSIS {
    tag "${meta.id}"
    label 'process_medium'
    label 'cellprofiler'

    input:
    tuple val(meta), path(images, stageAs: 'images/*'), path(illum, stageAs: 'illum/*')
    path cppipe
    val channels

    output:
    tuple val(meta), path('analysis'), emit: exports
    path 'versions.yml'              , emit: versions

    script:
    def args = task.ext.args ?: ''
    """
    ${cellprofilerEnv()}
    printf '%b\\n' '${fovTable([meta], channels)}' > fovs.csv
    make_load_data.py \\
        --fovs fovs.csv \\
        --channels ${channels.join(',')} \\
        --image_dir images \\
        --illum_dir illum \\
        --output load_data.csv
    mkdir -p analysis
    cellprofiler -c -r ${args} \\
        -p ${cppipe} \\
        -o analysis \\
        --data-file load_data.csv
    cp load_data.csv analysis/load_data.csv

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        cellprofiler: \$(cellprofiler --version 2>/dev/null | tail -n 1)
    END_VERSIONS
    """

    stub:
    """
    mkdir -p analysis
    printf 'ImageNumber,Metadata_Plate,Metadata_Well,Metadata_Site,Count_Nuclei,Count_Cells,Count_Cytoplasm\\n1,%s,%s,%s,1,1,1\\n' \\
        "${meta.plate}" "${meta.well}" "${meta.site}" > analysis/Image.csv
    printf 'ImageNumber,ObjectNumber\\n1,1\\n' > analysis/Nuclei.csv
    printf 'ImageNumber,ObjectNumber,Parent_Nuclei\\n1,1,1\\n' > analysis/Cells.csv
    printf 'ImageNumber,ObjectNumber,Parent_Nuclei,Parent_Cells\\n1,1,1,1\\n' > analysis/Cytoplasm.csv
    printf '"%s":\\n    cellprofiler: stub\\n' "${task.process}" > versions.yml
    """
}
