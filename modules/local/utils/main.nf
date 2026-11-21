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
 */
def cellprofilerEnv() {
    return [
        'export JAVA_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v java)")")")"',
        'export HOME="$PWD/.home"',
        'mkdir -p "$HOME"',
    ].join('\n    ')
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
