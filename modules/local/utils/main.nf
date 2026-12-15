/*
 * Helpers shared by the process wrappers.
 */

/*
 * CSV of the fields of view staged in one task, read by bin/make_load_data.py.
 * Rows are joined with a literal backslash-n for `printf '%b'`.
 */
def fovTable(fovs, channels) {
    def header = (['batch', 'plate', 'well', 'site'] + channels).join(',')
    def rows = fovs.collect { fov ->
        ([fov.batch, fov.plate, fov.well, fov.site] + channels.collect { channel -> fov.files[channel] }).join(',')
    }
    return ([header] + rows).join('\\n')
}

/*
 * Environment for CellProfiler tasks.
 * JAVA_HOME: the image skips conda activation, so libjvm.so is not found otherwise.
 * HOME: task-local, for writable caches and no user CellProfiler preferences.
 * TMPDIR: the cluster's job folder may not be mounted in the container.
 * PYTHONNOUSERSITE: ~/.local packages must not shadow the image's.
 * NPY_DISABLE_CPU_FEATURES: AVX-512 sorting orders ties differently, which changes
 * Location_MaxIntensity_* and RadialDistribution centres between nodes.
 */
def cellprofilerEnv() {
    return [
        'export JAVA_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v java)")")")"',
        'export HOME="$PWD/.home"',
        'export TMPDIR="$PWD/.tmp"',
        'export PYTHONNOUSERSITE=1',
        'export NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_KNL AVX512_KNM AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR"',
        'mkdir -p "$HOME" "$TMPDIR"',
    ].join('\n    ')
}

/*
 * versions.yml of a CellProfiler task: the version CellProfiler reports and the
 * container image.
 */
def cellprofilerVersions(process, container) {
    return [
        'cat <<END_VERSIONS > versions.yml',
        "\"${process}\":",
        '    cellprofiler: $(cellprofiler --version 2>/dev/null | tail -n 1)',
        "    container: ${container}",
        'END_VERSIONS',
    ].join('\n')
}

/*
 * Runs a command in the repository's uv environment (create it first with `uv sync --locked`).
 * Tasks never sync it themselves: concurrent syncs of the shared .venv break running imports.
 */
def uvRun(project) {
    return "uv lock --check --project '${project}' && uv run --no-sync --project '${project}'"
}

/*
 * Writes versions.yml with the package, Python, uv and lockfile checksum.
 */
def uvVersions(process, project) {
    def run = uvRun(project)
    return [
        'cat <<END_VERSIONS > versions.yml',
        "\"${process}\":",
        "    cellpaintmono: \$(${run} python -c 'import importlib.metadata as m; print(m.version(\"cellpaintmono\"))')",
        "    python: \$(${run} python -c 'import platform; print(platform.python_version())')",
        "    uv: \$(uv --version | cut -d ' ' -f 2)",
        "    uv_lock_sha256: \$(sha256sum '${project}/uv.lock' | cut -d ' ' -f 1)",
        'END_VERSIONS',
    ].join('\n')
}
