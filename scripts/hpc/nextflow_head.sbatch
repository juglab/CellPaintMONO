#!/bin/bash -l
#SBATCH --job-name=cellpaintmono-nf
#SBATCH --partition=cpuq
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=3-00:00:00
#SBATCH --output=nextflow_head_%j.log
#
# Nextflow head job of the CellPaintMONO workflow on Slurm. Nextflow submits every
# task as its own Slurm job (`-profile ...,slurm`). Submit from the run folder,
# which holds the Nextflow cache (.nextflow/) and the default work folder; every
# argument is passed to `nextflow run`:
#
#   cd /project/cell_paint_mono/cellpaintmono/workflow_tests/<run>
#   sbatch ~/Desktop/repos/CellPaintMONO/scripts/hpc/nextflow_head.sbatch \
#       -profile test_orf10,apptainer,slurm --outdir results
#
# Resume a cancelled or failed run by submitting again from the same folder with
# -resume added. `scancel <job>` stops Nextflow, which cancels its task jobs.
#
# Environment overrides: CELLPAINTMONO_REPO, NXF_VER, NF_JAVA_MODULE,
# NF_ENGINE_MODULE (default: apptainer/1.1.9 if the profile names apptainer,
# otherwise singularityce/3.10.3).

repo=${CELLPAINTMONO_REPO:-$HOME/Desktop/repos/CellPaintMONO}

case " $* " in
    *apptainer*) engine_module=${NF_ENGINE_MODULE:-apptainer/1.1.9} ;;
    *)           engine_module=${NF_ENGINE_MODULE:-singularityce/3.10.3} ;;
esac
module load "${NF_JAVA_MODULE:-openjdk/17.0.8.1_1}" "$engine_module" || exit 1

set -euo pipefail

# nextflow and uv live in ~/.local/bin; the uv analysis tasks inherit this PATH.
export PATH="$HOME/.local/bin:$PATH"
export NXF_VER=${NXF_VER:-25.10.4}
export NXF_ANSI_LOG=false
export NXF_OPTS=${NXF_OPTS:--Xms512m -Xmx4g}

echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}  start: $(date -Is)"
echo "run folder: $PWD"
echo "repo: $repo ($(git -C "$repo" rev-parse --short HEAD))"
echo "modules: ${LOADEDMODULES:-}"
java -version 2>&1 | head -n 1
command -v singularity >/dev/null && singularity --version
command -v apptainer >/dev/null && apptainer --version
uv --version

# Fail here, not in the first analysis task, if the uv environment is missing.
uv run --no-sync --project "$repo" python -c 'import cellpaintmono'

exec nextflow run "$repo/main.nf" "$@"
