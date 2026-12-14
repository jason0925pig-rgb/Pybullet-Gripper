"""Current PR2 cube collector. The original simulator is pinned by legacy manifests."""

import argparse
import runpy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
LegacyHand = runpy.run_path(str(ROOT / "version1_gripper"))["PR2Hand"]


class PR2Hand(LegacyHand):
    GRASP_ENDPOINT = 0.32

    def __init__(self, *args, endpoint_m=GRASP_ENDPOINT, **kwargs):
        super().__init__(*args, **kwargs)
        if not np.isfinite(endpoint_m) or endpoint_m <= 0:
            raise ValueError("The grasp endpoint must be positive and finite.")
        self.endpoint_m = float(endpoint_m)

    def grasp_target(self, pos, ori):
        direction = np.asarray(pos) - self.BOX_POS
        return self.BOX_POS + self.endpoint_m * direction / np.linalg.norm(direction)

    def run_demo(self, n_samples=100, output_dir="output/grasp_demo", max_attempts=None):
        import json

        data = super().run_demo(n_samples, output_dir, max_attempts)
        path = Path(output_dir) / "config.json"
        config = json.loads(path.read_text())
        config["endpoint_m"] = self.endpoint_m
        path.write_text(json.dumps(config, indent=2) + "\n")
        return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--endpoint", type=float, default=PR2Hand.GRASP_ENDPOINT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-attempts", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    hand = PR2Hand(gui=not args.direct, seed=args.seed, endpoint_m=args.endpoint)
    if len(hand.run_demo(args.samples, args.output, args.max_attempts)) != args.samples:
        parser.exit(1, "Incomplete collection.\n")
