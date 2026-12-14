# Grasp data collection

## Choose a collector

| Pair | Entry point | Required implementation files |
| --- | --- | --- |
| PR2 / cube | `pr2_gripper.PR2Hand` | `version1_gripper` (no extension) |
| LEAP / cylinder | `leap_gripper.LeapHand` | `version1_gripper`, `leap_hand/`, `grasp_cylinder.urdf` |

The ML collectors load the extensionless `version1_gripper` by path.
Keep it separate from `version1_gripper.py`. That Python file and
`version2_gripper.py` are standalone PR2 implementations. `model2.py`
contains a separate LEAP implementation. None of these three scripts
is an entry point for the current ML batches.

For the next step, see the [ML API handoff](docs/ML_API.md#simulation-handoff).

## PR2 and cube

Use `pr2_gripper.py` for new runs. Its independent `endpoint_m` value defaults
to 0.32 m. Sampling still uses `r_min=0.33` and `r_max=0.60` in metres.
Historical PR2 configurations without `endpoint_m` use their recorded `r_min`.

The collector preserves the original hemisphere approach sampling, PR2 finger
commands, inward approach and vertical lift. It does not change `main.py` or the
GUI mock data generator. Run it with a Python environment containing NumPy,
pandas and PyBullet; pandas is already required by the coursework.

### Run

From this repository:

```bash
python pr2_gripper.py --direct --samples 20 --seed 42 --output output/pr2_cube_demo_recheck
```

Omit `--direct` to inspect motions in the PyBullet viewer. A viewer run deliberately sleeps
between steps; DIRECT runs use the same physics timestep without that sleep.
`--max-attempts` bounds all generated candidates, including rejected/error attempts
(default: 20 times the requested number of valid trials). An incomplete collection
prints a warning and still saves its valid records. Use a different output directory
for each run: files in a reused directory are overwritten, not appended.

### Execution and feature measurement

1. Reset the cube and gripper poses, velocities and finger states; command fingers open.
2. Reject initial candidates too close to the cube or touching the floor.
3. Step for one simulated second to prepare the scene.
4. Approach the configured endpoint (0.32 m by default), then settle for 0.25 simulated seconds.
5. Read both actual base poses **before finger closure**, at the same simulation step.
6. Compute `inverse(object_pose) * gripper_pose`; convert its orientation to Euler angles.
7. Close for 1.5 seconds, lift over 480 steps, and evaluate the post-lift hold.

Features use PyBullet base center-of-mass frames, not a fingertip or grasp-center
frame. Positions are in meters; Euler angles are roll, pitch, yaw in radians.
A change to the reference frame or measurement time requires matching changes in
training and inference. Planned approach coordinates and final grasp targets are
world-frame commands, not measured classifier inputs.

The sampling distribution is uniform in the original upper hemisphere shell.
The final radius is controlled separately by `endpoint_m`. Rejection changes the distribution of accepted trials.

## Binary ground truth

The old accumulated-contact labels 0/0.5/1 are replaced by a continuous post-lift
check. A valid trial succeeds only if all conditions hold from the end of lifting
through a 3.1-second observation window:

- Cube center is at least 0.10 m above its settled pre-approach height.
- The cube is not in contact with the floor.
- The gripper and cube remain in contact.
- Cube translation relative to the gripper changes by at most 0.02 m.
- Cube rotation relative to the gripper changes by at most 0.35 radians.

Slip is measured relative to the pose at lift completion. Any observed violation
ends the evaluation with success=0 and a reason. Otherwise success=1. These
thresholds are configurable constructor parameters and are engineering choices,
not coursework-specified tolerances. The minimum lift and contact conditions
reject clear failures; bounded relative motion is an operational stability proxy,
not a force-closure proof. Inspect successful, failed and borderline trials in GUI
before relying on large-scale labels. One-step contact interruptions count as failure.

Runtime errors are separate from physical failures and have no training label.
The same label evaluator must be used during independent test experiments.

## Output contract

- `grasps.csv`: valid trials only, columns `x,y,z,roll,pitch,yaw,success`.
  The six pose values are measured before closure; success is binary and last.
- `attempts.csv`: all finished candidate attempts, including rejection and errors.
  Contains attempt ID, gripper/object identifiers, planned approach pose, final
  grasp target for completed trials, measured features, outcome and diagnostics.
  Filtering to `run_status == "completed"` preserves the order of `grasps.csv`.
- `config.json`: seed, timestep, sampling limits, label thresholds, reference frame,
  units and measurement time.

`run_demo()` returns the same seven-column pandas DataFrame that it exports.
`run_trial()` assumes connection, reset and initial collision screening have already
been performed by its caller. `evaluate_hold()` replaces the old `get_label()`:
calling it advances the simulation while evaluating a new post-lift window.

The collector does not fabricate balanced labels or discard failures to force 1:1.
Retain raw records, then prepare a balanced development dataset separately; do not
rebalance an independent test set by cherry-picking outcomes. The independent test runner predicts from
the settled pose immediately before finger closure.

## Validation

```bash
python -m unittest discover -s tests -v
```

Tests cover stable hold, floor support, insufficient lift, loss of contact, relative
slip and later dropping using controlled observations; a real DIRECT world checks
relative transforms in a rotated reference frame, bounded rejection, and error
records/connection cleanup. Run the collector itself for an end-to-end physics check.

## LEAP and cylinder

```bash
python leap_gripper.py --direct --samples 2600 --seed 51001 --output output/leap_data_recheck
```

Pass `leap_data_recheck` to `prepare_training_data` after collection finishes.
The hand approaches from a radius of 0.10–0.25 m with its tool center
targeting the cylinder center. Reject initial collisions and targets where
the open hand intersects the floor. After settling, record the six relative
pose values, close for 2 seconds, lift by 0.15 m and evaluate the 3.1 s hold.

Use one representative per near-pose group (1 mm, 1 degree) before sampling
1,000 successes and 1,000 failures. The test set retains the natural class ratio.
This protocol uses the standalone LEAP collector, without a KUKA reachability filter.

## Archived WSG-50 and cylinder

The archived cylinder collector is `WSGHand` in `wsg_gripper_v2.py`. It uses
PyBullet's `gripper/wsg50_one_motor_gripper_new_free_base.sdf`, drives sliders
4 and 6 directly with a 1.0 N limit each, and targets a tool center 0.24 m
along local +Z. The cylinder is 60 mm in diameter, 80 mm tall and 144 g.
The collector applies the cylinder URDF diagonal inertia before stepping.
After one second of settling, both sliders must be within 1 mm of zero.
Attempts marked `rejected_opening_error` are excluded from training and testing.
The same protocol applies during independent evaluation. Version 1 uses the
original `wsg_gripper.py` and remains available for historical tests.
Keep `leap_gripper.py` available for shared sampling and collision checks.
The cylinder mass is an estimate based on constant density. See the
[historical pilot](experiments/README.md#historical-leap-hand-pilot) for its origin.

To run the standalone cylinder study through independent testing, use a fresh directory.

```bash
python -m experiments.run_cylinder_experiment --output output/wsg50_cylinder_v2_recheck
```
