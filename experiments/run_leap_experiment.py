"""Compatibility entry point for historical LEAP experiments."""

from leap_gripper import LeapHand
from .run_cylinder_experiment import main, run_cylinder_experiment


def run_experiment_for_leap(output, reuse_raw=False, *, hand_class=LeapHand):
    return run_cylinder_experiment(output, reuse_raw, hand_class=hand_class)


if __name__ == "__main__":
    main(default_hand=LeapHand)
