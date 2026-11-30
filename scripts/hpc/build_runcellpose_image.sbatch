#!/bin/bash -l
#SBATCH --job-name=build-runcellpose
#SBATCH --partition=cpuq
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=build_runcellpose_%j.log
#
# Build the CellProfiler 4.2.5 + RunCellpose Apptainer image (containers/
# cellprofiler-4.2.5-runcellpose.def) without root, offline (wheels pre-downloaded to
# /project/cell_paint_mono/containers/build/cellprofiler-4.2.5-runcellpose/wheels).
#
#   cd /project/cell_paint_mono/containers/build/cellprofiler-4.2.5-runcellpose
#   sbatch ~/Desktop/repos/CellPaintMONO/scripts/hpc/build_runcellpose_image.sbatch
#
# Tries `apptainer build --fakeroot`; if the node has no fakeroot setup for the user, retries
# with --ignore-fakeroot-command (root-mapped user namespace; enough for pip installs).

set -euo pipefail
repo=${CELLPAINTMONO_REPO:-$HOME/Desktop/repos/CellPaintMONO}
def=$repo/containers/cellprofiler-4.2.5-runcellpose.def
out=${OUT_SIF:-/project/cell_paint_mono/containers/apptainer/cellprofiler-4.2.5-runcellpose-ec1a85e.sif}

module load apptainer/1.1.9
# Unpack on node-local disk, not /tmp (small) or NFS.
build_tmp=${TMPDIR:-/localscratch/$USER}/apptainer_build_${SLURM_JOB_ID:-$$}
mkdir -p "$build_tmp"
export APPTAINER_TMPDIR=$build_tmp APPTAINER_CACHEDIR=$build_tmp/cache
trap 'rm -rf "$build_tmp"' EXIT

echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}  start: $(date -Is)"
apptainer --version
echo "definition: $def ($(git -C "$repo" rev-parse --short HEAD))"
echo "output: $out"

if ! apptainer build --fakeroot "$out.tmp" "$def"; then
    echo "== plain --fakeroot failed; retrying with --ignore-fakeroot-command"
    rm -f "$out.tmp"
    apptainer build --fakeroot --ignore-fakeroot-command "$out.tmp" "$def"
fi
mv "$out.tmp" "$out"

echo "== image test"
apptainer test "$out"
apptainer exec "$out" cat /opt/build/pip_freeze.txt
apptainer exec "$out" cellprofiler --version 2>/dev/null | tail -n 1
sha256sum "$out"
echo "done: $(date -Is)"
