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
 * JAVA_HOME: the biocontainers image does not run conda activation scripts, so it is
 * unset and libjvm.so is not found. HOME: a task-local home keeps CellProfiler and
 * scikit-image caches writable and ignores the user's CellProfiler preferences.
 * TMPDIR: clusters may point it to a job folder (e.g. /localscratch/<job>) that is
 * not mounted in the container. PYTHONNOUSERSITE: packages in the user's
 * ~/.local must not shadow those of the image.
 * NPY_DISABLE_CPU_FEATURES: NumPy 1.26 sorts with AVX-512 code where the CPU has
 * it, which orders equal values differently. CellProfiler breaks ties by sort
 * order in Location_MaxIntensity_* and in the centers of RadialDistribution, so
 * without this these measurements depend on the node a task runs on.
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
 * Runs a command in the repository's uv environment, which must be created
 * beforehand with `uv sync --locked`. Fails if uv.lock does not match
 * pyproject.toml. Tasks never sync the environment themselves: concurrent syncs
 * of one shared .venv can reinstall the package while another task imports it.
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
