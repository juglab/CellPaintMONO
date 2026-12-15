"""Step 7: replicate wells against all other wells of their group (needs replicate metadata).

Usage:
    python scripts/fidelity/07_replicates.py --config configs/fidelity/<exp>.yaml
"""

from cellpaintmono.fidelity.cli import main

if __name__ == "__main__":
    main(["replicates"])
