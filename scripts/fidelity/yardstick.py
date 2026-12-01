"""Compute one part of the well-to-well yardstick (reference cells only).

The yardstick depends only on the reference run, so it is computed once and
shared by every test run compared with that reference (`yardstick_dir` in the
config). It is split into `yardstick_parts` parts that can run as a Slurm array;
the analysis (`run_all.py`) reads the saved parts and computes any missing one.

Usage:
    python scripts/fidelity/yardstick.py --config configs/fidelity/<exp>.yaml --part 1
"""

from cellpaintmono.fidelity.cli import yardstick_main

if __name__ == "__main__":
    yardstick_main()
