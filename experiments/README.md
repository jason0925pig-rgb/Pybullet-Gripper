# Offline experiments

Run commands from the repository root with the project environment active.
Use a fresh output directory each time. The GUI prototype is separate from these experiments.

| Study | Entry point or command |
| --- | --- |
| Current six-model comparison | `python -m experiments.benchmark_models --current --output output/integration_v2_recheck` |
| Cuboid comparison | `python -m experiments.run_pr2_cuboid --output output/cuboid_recheck` |
| Target offsets (historical WSG-50) | `python -m experiments.evaluate_wsg_offsets --output output/offsets_recheck` |
| LEAP angle and geometry studies | [Commands and findings](../docs/ML_EXPERIMENT_REPORT.md#leap-angle-encoding-follow-up) |

Omit `--pair` to run PR2/cube and LEAP/cylinder. With `--current`, collect
500 PR2 and 2,600 LEAP trials before balancing. Omit `--current` to use
the bundled prepared datasets and rerun training and independent testing.
Use a new output folder for each command.
Each selected pair runs three classifiers on the same 100 independent trials.
The terminal summary shows the selected model settings, sample counts, test
seed and prediction accuracies. Physical grasp success counts stable lifts
across the shared test trials. Full metrics are saved in `comparison.csv`
inside the requested output directory.

```bash
python -m experiments.benchmark_models --current --pair pr2 --output output/pr2_recheck
python -m experiments.benchmark_models --current --pair leap --output output/leap_pair_recheck
```

The current [results](../output/integration_v2/comparison.csv) keep the original PR2 reference.
Historical model files can require their original Python import paths.
Keep the root-level compatibility modules and frozen data in place.

## Historical PR2 replay

**Replay 10 historical model predictions (0.33 m).** This loads the saved logistic regression
model and repeats the recorded seed-9001 test. The terminal shows the predicted
and actual outcome for each grasp. Expect 10 valid attempts and 8 correct
predictions in the tested environment. Use a fresh output directory if you
repeat the command.

```bash
python run_independent_test.py --cohort output/dev_pr2_cube_v1_manifest.json --search output/cv_pr2_cube_v1_seed42 --samples 10 --seed 9001 --output output/quick_prediction_recheck
```

Open `output/quick_prediction_recheck/test_predictions.csv` for each pose and
its prediction. See `test_summary.json` in the same directory for accuracy.

## PR2 cube workflow

The approach radius spans 0.33 to 0.60 m. The final base-to-cube distance
defaults to 0.32 m and can be set independently with `pr2_gripper.py --endpoint`.
The first command collects, trains and tests the current cube configuration.
The second repeats the sampling comparison and the seed-10433 confirmation
(100 pre-closure predictions per shape and endpoint, four conditions).

```bash
python -m experiments.run_pr2_experiment --output output/pr2_cube_v2_recheck
python -m experiments.evaluate_pr2_sampling --output output/pr2_sampling_recheck
```

The confirmation table is `confirmation_seed10433.csv` in the comparison
directory. The extensionless `version1_gripper` also supplies the current PR2 base class.

## First-round ML workflow (historical)

The original CLI scripts remain at the repository root for reproducibility.

```mermaid
flowchart TD
    collect["version1_gripper — Sample and simulate grasps"]
    prepare["prepare_dataset.py — Verify and balance the records"]
    baseline["train_baseline.py — Freeze the split and train baselines"]
    tune["tune_models.py — Compare settings and save selected models"]
    validate["evaluate_selected.py — Score a saved model on validation rows"]
    test["run_independent_test.py — Predict and execute new grasps"]

    collect -->|"Labeled poses"| prepare
    prepare -->|"Balanced data"| baseline
    baseline -->|"Frozen split"| tune
    tune --> validate
    tune --> test
```

`run_independent_test.py` reuses the simulator in `version1_gripper`.
It predicts before finger closure and scores the prediction after the lift.

For the **historical PR2 experiment**, see the
[balanced dataset](../output/dev_pr2_cube_v1_balanced240/development.csv) and the
[comparison results](../output/independent_comparison_pr2_cube_v1_seed9002/test_summary.json).
Read the training scripts when you need to retrain, check the split, or change
the model settings.

## Supporting ML files

These scripts explain or extend the first-round experiments. The raw-pose
workflow above can run without reproducing these experiments.

| File | When to open it |
| --- | --- |
| [diagnose_models.py](../diagnose_models.py) | Check which poses the models misclassified. This module also provides shared experiment settings for the analysis scripts and pipeline training. |
| [plot_learning_curves.py](../plot_learning_curves.py) | Check how scores changed with the number of training samples. |
| [compare_pose_features.py](../compare_pose_features.py), [train_pose_pipeline.py](../train_pose_pipeline.py) | Reproduce the raw-angle vs. sin/cos experiment or train a new sin/cos pipeline. The saved sin/cos model uses `encode_angles` from the comparison module at prediction time. |

## WSG-50 and cylinder

WSG-50 is an explicit historical option. Reproduce the 1 N benchmark with
`python -m experiments.benchmark_models --current --pair wsg --output output/wsg_recheck`.
Without `--current`, `--pair wsg` uses the earlier 1.5 N dataset.

Run the archived cylinder experiment in a fresh directory. It collects 700 valid
grasps, balances the dataset, trains and validates a classifier, then runs 30
independent tests. The second command tests the historical 1.5 N reference model across
nine force and mass settings.

```bash
python -m experiments.run_cylinder_experiment --output output/wsg50_cylinder_v2_recheck
python -m experiments.evaluate_wsg_robustness --output output/wsg50_robustness_recheck
```

For newly trained models use the [GUI API](../docs/ML_API.md).
For historical LEAP experiments use `python -m experiments.run_cylinder_experiment --leap --output output/leap_recheck`. See the [collection guide](../ML_DATA_COLLECTION.md).

## Historical LEAP Hand pilot

`leap_gripper.py` adapts the joint commands, palm-facing orientation, tool-center
offset, floor clearance checks and lift motion from `model2.py` on main
(`e22d294`). The URDF and eight STL dependencies in `leap_hand/` come from that
commit's archive. The approach keeps the original 240 movement steps and adds
the shared 0.25-second settle before measuring. The collector measures both
bodies before closing and runs the shared 3.1-second stability test after lifting.
The audit distinguishes an initial collision from a floor collision at the
grasp target.

The original LEAP cylinder file was missing. The included `grasp_cylinder.urdf`
is a pilot substitute with the intended dimensions (0.03 m radius, 0.08 m height).
Its mass is 0.144 kg, obtained by scaling the Seminar 2 cylinder's mass by the
volume ratio at constant density. The inertia is for a centered solid cylinder.
The original `cylinder.urdf` is the separate Seminar 2 asset. The assumed mass limits comparisons with other physical setups.

The pilot writes `grasps.csv`, `attempts.csv` and `config.json`. Keep these trials
separate from the frozen PR2/cube datasets and models. The historical LEAP model and datasets
remain available for replay with the original collection settings.

### Pilot review before formal collection

Replaying seed 42 at 0.144 kg reproduced all 20 original labels and measured
poses. Rendered checkpoints showed a steady lift on attempt 1 and the
cylinder left near the ground on attempt 35. Attempt 11 stayed elevated,
but exceeded the relative rotation limit after 2.58 seconds of holding.
The audit records this limit violation as `excessive_slip`.

On the same 20 accepted candidates, halving or doubling the mass and
scaling inertia proportionally changed individual labels:

| Cylinder mass | Successful grasps | Labels changed from the 0.144 kg run |
| --- | ---: | ---: |
| 0.072 kg | 10/20 | 10/20 |
| 0.144 kg | 14/20 | 0/20 |
| 0.288 kg | 11/20 | 7/20 |

These are sensitivity checks, with no change to the asset used by the
collector. They describe the LEAP pilot only.
