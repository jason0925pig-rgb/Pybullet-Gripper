"""Reproduce the historical PR2 rectangular block experiment."""

import argparse
from pathlib import Path

from run_independent_test import PR2CuboidHand
from .run_pr2_experiment import collect, compare


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output.resolve()
    output.mkdir(parents=True)
    compare(output, collect(output, PR2CuboidHand), test_seed=9302)
