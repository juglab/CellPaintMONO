#!/usr/bin/env nextflow
/*
 * CellPaintMONO: headless CellProfiler extraction followed by CellPaintMONO analysis.
 * Usage and inputs: docs/workflow.md
 */

nextflow.enable.dsl = 2

include { validateParameters; paramsSummaryLog; samplesheetToList } from 'plugin/nf-schema'
include { CELLPROFILER_ILLUMINATION } from './modules/local/cellprofiler/illumination'
include { CELLPROFILER_ANALYSIS     } from './modules/local/cellprofiler/analysis'
include { MERGE_EXPORTS             } from './modules/local/merge_exports'
include { FEATURE_FIDELITY          } from './modules/local/feature_fidelity'
include { COMPARE_EXPORTS           } from './modules/local/compare_exports'
include { PROFILING                 } from './subworkflows/local/profiling'

workflow {
    validateParameters()
    log.info paramsSummaryLog(workflow)

    def channels = pipelineChannels()
    def ch_versions = channel.empty()
    def ch_merged = channel.empty()

    if (!params.input && !params.profiling_input) {
        error "Give --input (images) and/or --profiling_input (profiling samplesheet)."
    }

    if (params.input) {
    ch_fovs = channel
        .fromList(samplesheetToList(params.input, "${projectDir}/assets/schema_input.json"))
        .map { row -> fovFromRow(row, channels) }

    ch_plates = ch_fovs
        .map { meta, images ->
            [[id: "${meta.series}__${meta.plate}", series: meta.series, batch: meta.batch, plate: meta.plate], meta, images]
        }
        .groupTuple()
        .map { plate, metas, images -> [plate, metas, images.flatten()] }

    CELLPROFILER_ILLUMINATION(ch_plates, file(params.illumination_cppipe, checkIfExists: true), channels)
    ch_versions = ch_versions.mix(CELLPROFILER_ILLUMINATION.out.versions)

    ch_analysis_input = ch_fovs
        .map { meta, images -> [[meta.series, meta.plate], meta, images] }
        .combine(
            CELLPROFILER_ILLUMINATION.out.illum.map { plate, illum -> [[plate.series, plate.plate], illum] },
            by: 0
        )
        .map { _key, meta, images, illum -> [meta, images, illum] }

    CELLPROFILER_ANALYSIS(ch_analysis_input, file(params.analysis_cppipe, checkIfExists: true), channels)
    ch_versions = ch_versions.mix(CELLPROFILER_ANALYSIS.out.versions)

    ch_series_exports = CELLPROFILER_ANALYSIS.out.exports
        .map { meta, export -> [meta.series, export] }
        .groupTuple()
        .map { series, exports -> [[id: series, series: series], exports] }

    MERGE_EXPORTS(ch_series_exports)
    ch_versions = ch_versions.mix(MERGE_EXPORTS.out.versions)
    ch_merged = MERGE_EXPORTS.out.merged

    if (params.reference_series && params.test_series) {
        ch_reference = MERGE_EXPORTS.out.merged.filter { meta, _dir -> meta.series == params.reference_series }
        ch_test = MERGE_EXPORTS.out.merged.filter { meta, _dir -> meta.series == params.test_series }
        ch_fidelity_input = ch_reference
            .combine(ch_test)
            .map { ref_meta, ref_dir, test_meta, test_dir ->
                def meta = [
                    id                  : "${ref_meta.series}_vs_${test_meta.series}",
                    reference_label     : params.reference_label ?: ref_meta.series,
                    test_label          : params.test_label ?: test_meta.series,
                    worked_example_image: params.worked_example_image,
                ]
                [meta, ref_dir, test_dir]
            }
        FEATURE_FIDELITY(ch_fidelity_input, channels)
        ch_versions = ch_versions.mix(FEATURE_FIDELITY.out.versions)
    }

    if (params.reference_exports) {
        ch_gui = channel
            .fromList(samplesheetToList(params.reference_exports, "${projectDir}/assets/schema_reference_exports.json"))
            .map { series, export_dir, illum_dir ->
                def illum = illum_dir ? files("${illum_dir}/*.npy", checkIfExists: true) : []
                [series, export_dir, illum]
            }
        ch_series_illum = CELLPROFILER_ILLUMINATION.out.illum
            .map { plate, illum -> [plate.series, illum] }
            .groupTuple()
            .map { series, illum -> [series, illum.flatten()] }
        ch_compare_input = MERGE_EXPORTS.out.merged
            .map { meta, merged -> [meta.series, merged] }
            .join(ch_series_illum)
            .join(ch_gui)
            .map { series, merged, illum, gui_dir, gui_illum ->
                [[id: series, series: series], merged, illum, gui_dir, gui_illum]
            }
        COMPARE_EXPORTS(ch_compare_input)
        ch_versions = ch_versions.mix(COMPARE_EXPORTS.out.versions)
    }
    }

    if (params.profiling_input) {
        if (workflow.containerEngine && !params.pycytominer_container) {
            error "Profiling needs --pycytominer_container: the image with the pycytominer version of the paper (containers/pycytominer-*.def)."
        }
        // Rows: [series, batch, plate, merged, platemap, external, exclude, config].
        // Rows without `merged` take this run's MERGE_EXPORTS output of their series.
        ch_rows = channel
            .fromList(samplesheetToList(params.profiling_input, "${projectDir}/assets/schema_profiling_input.json"))
            .map { series, batch, plate, merged, platemap, external, exclude, config ->
                [[id: "${series}__${batch}__${plate}", series: series, batch: batch, plate: plate], merged, exclude ?: [], platemap ?: [], external ?: [], config]
            }
        ch_given = ch_rows.filter { row -> row[1] }
        ch_from_run = ch_rows
            .filter { row -> !row[1] }
            .map { row -> [row[0].series, row] }
            .combine(ch_merged.map { meta, dir -> [meta.series, dir] }, by: 0)
            .map { _series, row, dir -> [row[0], dir] + row[2..5] }
        PROFILING(ch_given.mix(ch_from_run), params.profiling_compartments.tokenize(','))
        ch_versions = ch_versions.mix(PROFILING.out.versions)
    }

    ch_versions
        .map { versions -> versions.text.trim() }
        .unique()
        .collectFile(name: 'software_versions.yml', storeDir: "${params.outdir}/pipeline_info", sort: true, newLine: true)

    workflow.onComplete = {
        writeRunRecord()
    }
}

/*
 * Channel names used by the image names (Orig<channel>, Illum<channel>) of the
 * cellprofiler_pipelines/ bundle, in samplesheet column order.
 */
def pipelineChannels() {
    return ['DNA', 'ER', 'RNA', 'AGP', 'Mito']
}

/*
 * One field of view: meta map and the channel images, in CHANNELS order.
 */
def fovFromRow(row, channels) {
    def (series, batch, plate, well, site) = row[0..4]
    def images = row[5..-1].collect { name -> resolveImage(name) }
    def meta = [
        id    : "${series}__${plate}_${well}_s${site}",
        series: series,
        batch : batch,
        plate : plate,
        well  : well,
        site  : site.toString(),
        files : [channels, images.collect { image -> image.name }].transpose().collectEntries(),
    ]
    return [meta, images]
}

def resolveImage(name) {
    def path = params.image_root && !name.startsWith('/') ? "${params.image_root}/${name}" : name
    return file(path, checkIfExists: true)
}

/*
 * Provenance of the run, written next to the outputs.
 */
def writeRunRecord() {
    def pipelines = [params.illumination_cppipe, params.analysis_cppipe].collectEntries { path ->
        [path, file(path).bytes.digest('SHA-256')]
    }
    def gitCommit = ['git', '-C', projectDir.toString(), 'rev-parse', 'HEAD'].execute().text.trim()
    def gitDirty = ['git', '-C', projectDir.toString(), 'status', '--porcelain'].execute().text.trim() as boolean
    def record = [
        success          : workflow.success,
        run_name         : workflow.runName,
        session_id       : workflow.sessionId.toString(),
        start            : workflow.start.toString(),
        complete         : workflow.complete.toString(),
        command_line     : workflow.commandLine,
        profile          : workflow.profile,
        nextflow_version : nextflow.version.toString(),
        container_engine : workflow.containerEngine,
        container_images : containerImages("${params.outdir}/pipeline_info/software_versions.yml"),
        git_commit       : gitCommit,
        git_dirty        : gitDirty,
        pipeline_sha256  : pipelines,
        params           : params,
    ]
    def outdir = file("${params.outdir}/pipeline_info")
    outdir.mkdirs()
    file("${outdir}/run_record.json").text = groovy.json.JsonOutput.prettyPrint(groovy.json.JsonOutput.toJson(record))
}

/*
 * Container images reported by the tasks, with the cached image file and SHA-256 for
 * Singularity/Apptainer (`workflow.container` is resolved before the engine is known).
 */
def containerImages(versionsPath) {
    def versions = file(versionsPath)
    if (!versions.exists()) {
        return []
    }
    def images = versions.readLines()
        .collect { line -> line.trim().split(': ', 2) }
        .findAll { parts -> parts.size() == 2 && parts[0] == 'container' }
        .collect { parts -> parts[1] }
        .unique()
    def cacheDir = imageCacheDir()
    return images.collect { image ->
        def local = cacheDir && image.contains('://') ? file("${cacheDir}/${singularityImageName(image)}") : null
        def present = local?.exists()
        [
            image : image,
            file  : present ? local.toString() : null,
            sha256: present ? ['sha256sum', local.toString()].execute().text.tokenize(' ')[0] : null,
        ]
    }
}

/*
 * Folder where Nextflow keeps the Singularity or Apptainer images of this run.
 */
def imageCacheDir() {
    def engine = workflow.containerEngine
    if (!(engine in ['singularity', 'apptainer'])) {
        return null
    }
    def configured = workflow.session.config.navigate("${engine}.cacheDir")
    def env = System.getenv("NXF_${engine.toUpperCase()}_CACHEDIR")
    return configured ?: env ?: "${workflow.workDir}/singularity"
}

/*
 * File name Nextflow gives a downloaded Singularity or Apptainer image.
 */
def singularityImageName(url) {
    def name = url.replaceFirst(/^[a-z]+:\/\//, '').replace(':', '-').replace('/', '-')
    return name.endsWith('.img') || name.endsWith('.sif') ? name : "${name}.img"
}
