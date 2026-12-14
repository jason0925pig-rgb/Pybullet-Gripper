# PyBullet Gripper — demo_0

This branch collects simulated grasps and trains separate classifiers for
PR2/cube (0.32 m endpoint) and WSG-50/cylinder. Each classifier uses the measured pose before
finger closure to predict whether the object will remain stable after lifting.
`main.py` opens the PyQt mock interface.

## Runtime map

GUI developers only need [ml_api.py](ml_api.py). For simulation output formats,
see the [collection guide](ML_DATA_COLLECTION.md).

```mermaid
flowchart LR
    A["PR2 or WSG-50 v2"] --> B["Raw batch"]
    B --> C["prepare_training_data"]
    C -->|dataset_id| D["train_model"]
    E["list_models"] -->|model_id| D
    D -->|model_run_id| F["test_model"]
    F --> G["Independent grasps and accuracy"]
```

| Module | Responsibility |
| --- | --- |
| [prepare_dataset.py](prepare_dataset.py) | Verify batch provenance, balance labels and load the saved dataset. |
| [ml_training.py](ml_training.py) | Split data, build classifiers, compare candidates and score predictions. |
| [run_independent_test.py](run_independent_test.py) | Reload a fitted model and predict before finger closure on new trials. |
| [experiments/](experiments/README.md) | Offline comparisons, diagnostics and historical replay instructions. |

## Current six-model benchmark

[Results](output/integration_v1/comparison.csv) · [Protocol and limitations](docs/ML_EXPERIMENT_REPORT.md)

Run both collectors, balance each dataset, train the three GUI choices and
test each trio on the same 100 fresh grasps. Use a new directory under `output/`.

```bash
python -m experiments.benchmark_models --current --output output/integration_recheck
```

## ML API for the GUI

### Simulation handoff

Use `PR2Hand` from `pr2_gripper` for the cube or `WSGHand` from
`wsg_gripper_v2` for the cylinder. Call `run_demo(n_samples=..., output_dir=...)`
with a fresh folder under `output/` and record the seed. Wait for the call to
return before passing the folder ID (relative to `output/`) to ML.

- Keep `config.json`, `attempts.csv` and `grasps.csv` together from one run.
  The controller should pass the directory ID without rewriting the files.
- Each completed grasp contributes one row in attempt order, with columns
  `x,y,z,roll,pitch,yaw,success`. Measure the gripper relative to the object
  after approach settling and before closure (meters and radians). Only the
  last column comes from the lift test.
- The bundled PR2 and WSG batches contain 500 and 700 completed grasps,
  respectively. A fresh batch needs at least 120 of each label. If short,
  show the reported counts and collect a larger batch with a new seed.

### Controller workflow

The example uses the bundled WSG batch. To skip preparation, pass
`integration_v1/pr2/balanced` or `integration_v1/wsg/balanced` to `train_model`.

```python
from ml_api import list_models, prepare_training_data, train_model, test_model

options = list_models()
model_ids = {option["display_name"]: option["model_id"] for option in options}
prepared = prepare_training_data("integration_v1/wsg")
training = train_model(prepared["dataset_id"], model_ids["Random Forest"])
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
| Prepare | Pass one raw batch ID relative to `output/`. | Use `dataset_id` for training. Show `pairing`, `source_rows`, `selected_rows` and `class_counts`. The current experiment samples 120 successes and 120 failures. Display the `ValueError` message if either class is short. |
| Train | Pass the prepared dataset directory relative to `output/` and the selected `model_id`. | The dictionary contains `model_run_id`, `dataset_id`, `model_id`, the selected `candidate`, gripper/object `pairing`, row counts (`training_rows`, `validation_rows`) and scores (`cv_accuracy`, `validation_accuracy`). |
| Test | Pass the saved `model_run_id` and an integer `n_trials` of at least 10. | The dictionary contains `model_run_id`, test `seed`, result directory `output`, overall prediction `accuracy` and one entry per valid grasp in `trials`. Labels are 0 for failure and 1 for success. |

Run IDs refer to local files in `output/ml_runs/`. After cloning, train locally
to get a usable ID. IDs in archived reports identify the original runs only.
Store the returned `model_run_id` in the GUI controller when training succeeds.
The Test button uses that ID to reload the exact fitted model and select its
gripper/object pair, even if the user has trained several models.
Preparation, training and testing are synchronous. Call them from a worker thread
to keep the PyQt window responsive. Serialize simulation jobs and update widgets
via signals on the GUI thread. Clear the active run and disable Test when
the dataset, pairing or algorithm changes, on logout, or when retraining starts.
Enable Test only after a successful fit or explicit selection of a saved run.
Ignore late worker results if the user or selection has changed.

Run `python -m unittest discover -s tests -p test_ml_api.py` from the repository
root to verify the handoff without launching the GUI. Tests use temporary runs.

### Read saved results

The controller first obtains IDs the signed-in user may access from the
application's storage layer. The ML functions below read local artifacts by
ID. They do not provide authentication, ownership checks or user listings.
Use the IDs from the previous example, or restore them from storage.

```python
from ml_api import get_dataset_details, get_model_details, get_test_history

model = get_model_details(model_run_id)
dataset = get_dataset_details(model["dataset_id"])
print(dataset["pairing"], dataset["class_counts"], dataset["feature_columns"])
print(model["candidate"], model["classifier_params"], model["validation_accuracy"])

for test in get_test_history(model_run_id):
    print(test["test_id"], test["n_trials"], test["accuracy"],
          test["physical_grasp_success_rate"])
```

| Query | Return value |
| --- | --- |
| `get_dataset_details(dataset_id)` | Verified prepared dataset ID, pairing, source and selected row counts, label counts and ordered input columns. |
| `get_model_details(model_run_id)` | Training response plus UTC `trained_at` and `classifier_params`. These fields are `None` for older runs. The estimator file is checked without loading it. |
| `get_test_history(model_run_id)` | Completed tests sorted by test ID, not by time. Each entry includes run and test IDs, seed, output path, trial count, accuracy, success precision/recall/F1, confusion counts and physical grasp success rate. An untested run returns `[]`. |

Keep the three identifiers distinct. `model_id` selects an algorithm,
`model_run_id` identifies one fit, and `test_id` identifies one evaluation.
Handle missing local files (`FileNotFoundError`) separately from invalid IDs
or inconsistent records (`ValueError`). Use a worker for disk reads and hash checks.

## Quick start

Run these commands from the repository directory with your Python environment
active. The tested environment uses Python 3.9, PyBullet 3.2.5, NumPy 2.0.2,
pandas 2.3.1, scikit-learn 1.6.1 and joblib 1.5.1. Plotting uses Matplotlib
3.9.4 and the optional GUI uses PyQt6.

**Inspect the data used for the ML experiments.**

```bash
python inspect_dataset.py output/integration_v1/pr2/balanced/development.csv
```

Expect 240 rows, six pose features, and 120 samples per class. Label `0`
means failure and `1` means success.

**Run a small simulation.** This collects five valid attempts and writes
`grasps.csv` (poses and labels) and `attempts.csv` (including rejected
candidates) to the chosen directory. Pick a fresh directory for each run.
See the [simulation and pose data guide](ML_DATA_COLLECTION.md) for details.

```bash
python pr2_gripper.py --direct --samples 5 --seed 42 --output output/quick_start_recheck
```

## Shared checks and other team files

| File or folder | Role |
| --- | --- |
| [inspect_dataset.py](inspect_dataset.py), [artifact_paths.py](artifact_paths.py) | Shared checks for pose CSVs, experiment paths and file hashes. |
| [tests/](tests/) | Automated checks for the simulator and ML workflow. Run with `python -m unittest discover -s tests`. |
| [output/](output/) | Recorded data, saved models and experiment results. Follow the [experiment report](docs/ML_EXPERIMENT_REPORT.md) to find the files for a specific run. |
| [record_grasp_demo.py](record_grasp_demo.py) | Records simulated grasps for visual review. |
| [main.py](main.py), [login.ui](login.ui), [main_window.ui](main_window.ui) | The separate PyQt mock interface. Start here for GUI work. |
| [Coursework brief](OOP%20-%20Final%20CW%20Description2026.pdf) | The full assignment, including GUI integration and coverage beyond PR2/cube. |
