"""Compute one part of the well-to-well yardstick, shared by every test run with the same reference.

Usage:
    python scripts/fidelity/yardstick.py --config configs/fidelity/<exp>.yaml --part 1
"""

from cellpaintmono.fidelity.cli import yardstick_main

if __name__ == "__main__":
    yardstick_main()
