/*
 * PROFILING: per-cell CellProfiler measurements -> per-well profiles, following a paper's
 * profiling-recipe config (configs/profiling/README.md).
 *
 * Input, one item per plate:
 *   [meta(id, series, batch, plate), merged_dir, exclude_csv or [], platemap, external or [], config]
 *
 * aggregate -> annotate -> normalize / normalize_negcon -> [drop_features] ->
 * feature_select / feature_select_negcon (over the whole batch). aggregate always runs,
 * annotate unless `perform: false`, later steps only with `perform: true`.
 */

include { CYTOMINER_INGEST          } from '../../../modules/local/cytominer/ingest'
include { PYCYTOMINER_AGGREGATE     } from '../../../modules/local/pycytominer/aggregate'
include { PYCYTOMINER_ANNOTATE      } from '../../../modules/local/pycytominer/annotate'
include { PYCYTOMINER_NORMALIZE     } from '../../../modules/local/pycytominer/normalize'
include { PYCYTOMINER_DROPFEATURES  } from '../../../modules/local/pycytominer/dropfeatures'
include { PYCYTOMINER_FEATURESELECT } from '../../../modules/local/pycytominer/featureselect'

workflow PROFILING {
    take:
    ch_plates     // [meta, merged, exclude, platemap, external, config]
    compartments  // list of compartment names, as the merged CSV names

    main:
    ch_versions = channel.empty()

    // One config per run (checked here); `based_on:` files are merged so each task stages one file.
    def config = ch_plates.first().map { row -> resolveProfilingConfig(row[5]) }
    def config_path = config.map { cfg -> writeResolvedConfig(cfg) }

    CYTOMINER_INGEST(ch_plates.map { meta, merged, exclude, _pm, _ext, _cfg -> [meta, merged, exclude] }, compartments)
    ch_versions = ch_versions.mix(CYTOMINER_INGEST.out.versions)

    PYCYTOMINER_AGGREGATE(CYTOMINER_INGEST.out.sqlite, config_path)
    ch_versions = ch_versions.mix(PYCYTOMINER_AGGREGATE.out.versions)

    // annotate.perform: false passes the aggregated profiles on unchanged.
    def ch_annotate_on = config.map { cfg -> cfg.annotate?.perform != false }
    ch_annotate_in = PYCYTOMINER_AGGREGATE.out.profiles
        .join(ch_plates.map { meta, _m, _e, platemap, external, _c -> [meta, platemap, external] })
        .combine(ch_annotate_on)
        .filter { row -> row[-1] }
        .map { row -> row[0..-2] }
    PYCYTOMINER_ANNOTATE(ch_annotate_in, config_path)
    ch_versions = ch_versions.mix(PYCYTOMINER_ANNOTATE.out.versions)
    ch_annotated = PYCYTOMINER_ANNOTATE.out.profiles.mix(
        PYCYTOMINER_AGGREGATE.out.profiles.combine(ch_annotate_on).filter { _meta, _prof, on -> !on }.map { meta, prof, _on -> [meta, prof] }
    )

    // One normalisation per performed section (normalize, normalize_negcon).
    ch_sections = config.flatMap { cfg ->
        ['normalize', 'normalize_negcon'].findAll { name -> cfg[name]?.perform }
    }
    PYCYTOMINER_NORMALIZE(
        ch_annotated.combine(ch_sections).map { meta, prof, section -> [meta + [section: section], prof] },
        config_path,
    )
    ch_versions = ch_versions.mix(PYCYTOMINER_NORMALIZE.out.versions)
    ch_normalized = PYCYTOMINER_NORMALIZE.out.profiles

    ch_drop = config.map { cfg -> cfg.drop_features?.perform as boolean }
    PYCYTOMINER_DROPFEATURES(
        ch_normalized.combine(ch_drop).filter { _meta, _prof, drop -> drop }.map { meta, prof, _drop -> [meta, prof] },
        config_path,
    )
    ch_versions = ch_versions.mix(PYCYTOMINER_DROPFEATURES.out.versions)
    ch_for_selection = ch_normalized
        .combine(ch_drop).filter { _meta, _prof, drop -> !drop }.map { meta, prof, _drop -> [meta, prof] }
        .mix(PYCYTOMINER_DROPFEATURES.out.profiles)

    // Per batch: normalize -> feature_select, normalize_negcon -> feature_select_negcon.
    ch_batches = ch_for_selection
        .map { meta, prof ->
            def fs_section = meta.section == 'normalize' ? 'feature_select' : 'feature_select_' + (meta.section - 'normalize_')
            [[id: "${meta.series}__${meta.batch}__${fs_section}", series: meta.series, batch: meta.batch, section: fs_section], prof]
        }
        .groupTuple()
        .map { meta, profs -> [meta, profs.sort { prof -> prof.name }] }
        .combine(config)
        .filter { meta, _profs, cfg -> cfg[meta.section]?.perform }
        .map { meta, profs, _cfg -> [meta, profs] }
    PYCYTOMINER_FEATURESELECT(ch_batches, config_path)
    ch_versions = ch_versions.mix(PYCYTOMINER_FEATURESELECT.out.versions)

    emit:
    aggregated = PYCYTOMINER_AGGREGATE.out.profiles
    annotated  = ch_annotated
    normalized = ch_for_selection
    selected   = PYCYTOMINER_FEATURESELECT.out.profiles
    dropped    = PYCYTOMINER_FEATURESELECT.out.dropped
    versions   = ch_versions
}

/*
 * Write a resolved config to the work directory (one file per distinct content).
 */
def writeResolvedConfig(Map cfg) {
    def options = new org.yaml.snakeyaml.DumperOptions()
    options.defaultFlowStyle = org.yaml.snakeyaml.DumperOptions.FlowStyle.BLOCK
    def text = new org.yaml.snakeyaml.Yaml(options).dump(cfg)
    def dir = file("${workflow.workDir}/profiling_configs")
    dir.mkdirs()
    def out = dir.resolve("profiling_config_${text.md5()}.yml")
    if (!out.exists()) {
        out.text = text
    }
    return out
}

/*
 * The first YAML document of a recipe config, with `based_on:` files merged in
 * (same rule as bin/pycytominer_step.py load_config).
 */
def resolveProfilingConfig(path) {
    def file = path instanceof Path ? path : java.nio.file.Paths.get(path.toString())
    def docs = new org.yaml.snakeyaml.Yaml().loadAll(file.text).findAll { doc -> doc }
    def pipeline = new LinkedHashMap(docs[0] as Map)
    def bases = pipeline.remove('based_on') ?: []
    if (bases instanceof String) {
        bases = [bases]
    }
    def merged = [:]
    bases.each { base ->
        def basePath = base.startsWith('/') ? java.nio.file.Paths.get(base) : file.toAbsolutePath().parent.resolve(base)
        merged = deepMerge(merged, resolveProfilingConfig(basePath))
    }
    return deepMerge(merged, pipeline)
}

def deepMerge(Map base, Map overlay) {
    def merged = new LinkedHashMap(base)
    overlay.each { key, value ->
        merged[key] = (value instanceof Map && merged[key] instanceof Map) ? deepMerge(merged[key] as Map, value as Map) : value
    }
    return merged
}
