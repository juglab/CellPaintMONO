"""Step 7: replicate wells against all other wells of their group, per feature.

Needs the perturbation of each well: `replicate_metadata` in the config, or a
`replicate_column` in `Image.csv`.

Usage:
    python scripts/fidelity/07_replicates.py --config configs/fidelity/<exp>.yaml
"""

from cellpaintmono.fidelity.cli import main

if __name__ == "__main__":
    main(["replicates"])
