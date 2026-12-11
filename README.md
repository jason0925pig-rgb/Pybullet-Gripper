# PyBullet Gripper — demo_0

This branch collects simulated grasps and trains separate classifiers for
PR2/cube and LEAP/cylinder. Each classifier uses the measured pose before
finger closure to predict whether the object will remain stable after lifting.
`main.py` opens the PyQt mock interface.

**See the result first.** The [30-grasp comparison](output/independent_comparison_pr2_cube_v1_seed9002/test_predictions.csv)
shows what each saved classifier predicted and what happened in the simulator.
The [experiment report](docs/ML_EXPERIMENT_REPORT.md) explains the scores and
how to reproduce them.

## ML API for the GUI

Import the three functions from [ml_api.py](ml_api.py). This example uses
the prepared LEAP dataset and assumes the user selects Decision Tree.

```python
from ml_api import list_models, train_model, test_model

options = list_models()
model_ids = {option["display_name"]: option["model_id"] for option in options}
training = train_model("leap_cylinder_v1/balanced", model_ids["Decision Tree"])
print(f"Validation accuracy: {training['validation_accuracy']:.1%}")

model_run_id = training["model_run_id"]
testing = test_model(model_run_id, n_trials=10)
print(f"Independent test accuracy: {testing['accuracy']:.1%}")
for trial in testing["trials"]:
    print(trial["attempt_id"], trial["prediction"], trial["actual_success"], trial["correct"])
```

| GUI action | Pass | Use the return value |
| --- | --- | --- |
| Populate the model selector | Call `list_models()` with no arguments. | Each option has a `display_name` to show and a `model_id` to pass to training. |
| Train | Pass the prepared dataset directory relative to `output/` and the selected `model_id`. | The dictionary contains `model_run_id`, `dataset_id`, `model_id`, the selected `candidate`, gripper/object `pairing`, row counts (`training_rows`, `validation_rows`) and scores (`cv_accuracy`, `validation_accuracy`). |
| Test | Pass the saved `model_run_id` and an integer `n_trials` of at least 10. | The dictionary contains `model_run_id`, test `seed`, result directory `output`, overall prediction `accuracy` and one entry per valid grasp in `trials`. Labels are 0 for failure and 1 for success. |

Store the returned `model_run_id` in the GUI controller when training succeeds.
The Test button uses that ID to reload the exact fitted model and select its
gripper/object pair, even if the user has trained several Decision Trees.
Both training and testing are synchronous. Call them from a worker thread
to keep the PyQt window responsive.

## Quick start

Run these commands from the repository directory with your Python environment
active. The tested environment uses Python 3.9, PyBullet 3.2.5, NumPy 2.0.2,
pandas 2.3.1, scikit-learn 1.6.1 and joblib 1.5.1. Plotting uses Matplotlib
3.9.4 and the optional GUI uses PyQt6.

**Inspect the data used for the ML experiments.**

```bash
python inspect_dataset.py output/dev_pr2_cube_v1_balanced240/development.csv
```

Expect 240 rows, six pose features, and 120 samples per class. Label `0`
means failure and `1` means success.

**Run a small simulation.** This collects five valid attempts and writes
`grasps.csv` (poses and labels) and `attempts.csv` (including rejected
candidates) to the chosen directory. Pick a fresh directory for each run.
See the [simulation and pose data guide](ML_DATA_COLLECTION.md) for details.

```bash
python version1_gripper --direct --samples 5 --seed 42 --output output/quick_start_recheck
```

**Replay 10 model predictions.** This loads the saved logistic regression
model and repeats the recorded seed-9001 test. The terminal shows the predicted
and actual outcome for each grasp. Expect 10 valid attempts and 8 correct
predictions in the tested environment. Use a fresh output directory if you
repeat the command.

```bash
python run_independent_test.py --samples 10 --seed 9001 --output output/quick_prediction_recheck
```

Open `output/quick_prediction_recheck/test_predictions.csv` for each pose and
its prediction. See `test_summary.json` in the same directory for accuracy.

## First-round ML workflow

Start here if you are onboarding to the ML work. The arrows show how the
main scripts pass data and saved models through the command-line demo.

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

If your task is to **use the current results**, start with the
[balanced dataset](output/dev_pr2_cube_v1_balanced240/development.csv) and the
[comparison results](output/independent_comparison_pr2_cube_v1_seed9002/test_summary.json).
Read the training scripts when you need to retrain, check the split, or change
the model settings.

## Supporting ML files

These scripts explain or extend the first-round experiments. The raw-pose
workflow above can run without reproducing these experiments.

| File | When to open it |
| --- | --- |
| [diagnose_models.py](diagnose_models.py) | Check which poses the models misclassified. This module also provides shared experiment settings for the analysis scripts and pipeline training. |
| [plot_learning_curves.py](plot_learning_curves.py) | Check how scores changed with the number of training samples. |
| [compare_pose_features.py](compare_pose_features.py), [train_pose_pipeline.py](train_pose_pipeline.py) | Reproduce the raw-angle vs. sin/cos experiment or train a new sin/cos pipeline. The saved sin/cos model uses `encode_angles` from the comparison module at prediction time. |

## LEAP Hand pilot

[leap_gripper.py](leap_gripper.py) collects LEAP/cylinder trials with the same
six measured pose features and binary label as the PR2 collector.
Run the pilot into a fresh directory:

```bash
python leap_gripper.py --direct --samples 20 --seed 42 --output output/leap_cylinder_recheck
python inspect_dataset.py output/leap_cylinder_recheck/grasps.csv
```

See the [LEAP pilot notes](ML_DATA_COLLECTION.md#leap-hand-pilot) for the asset
source, physics assumptions and the scope of the current validation.

## Shared checks and other team files

| File or folder | Role |
| --- | --- |
| [inspect_dataset.py](inspect_dataset.py), [artifact_paths.py](artifact_paths.py) | Shared checks for pose CSVs, experiment paths and file hashes. |
| [tests/](tests/) | Automated checks for the simulator and ML workflow. Run with `python -m unittest discover -s tests`. |
| [output/](output/) | Recorded data, saved models and experiment results. Follow the [experiment report](docs/ML_EXPERIMENT_REPORT.md) to find the files for a specific run. |
| [record_grasp_demo.py](record_grasp_demo.py) | Records simulated grasps for visual review. |
| [main.py](main.py), [login.ui](login.ui), [main_window.ui](main_window.ui) | The separate PyQt mock interface. Start here for GUI work. |
| [Coursework brief](OOP%20-%20Final%20CW%20Description2026.pdf) | The full assignment, including GUI integration and coverage beyond PR2/cube. |
