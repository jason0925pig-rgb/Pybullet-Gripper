# ML API for the GUI

[Project setup](../README.md#installation) · [Public functions](../ml_api.py) · [Collector contract](../ML_DATA_COLLECTION.md#output-contract)

These calls work independently of the PyQt prototype. Run both Python examples
in order in the same session from the repository root.

## Simulation handoff

Use `PR2Hand` from `pr2_gripper` for the cube or `LeapHand` from
`leap_gripper` for the cylinder. Call `run_demo(n_samples=..., output_dir=...)`
with a fresh folder under `output/` and record the seed. Wait for the call to
return before passing the folder ID (relative to `output/`) to ML.

- Keep `config.json`, `attempts.csv` and `grasps.csv` together from one run.
  The controller should pass the directory ID without rewriting the files.
- Each completed grasp contributes one row in attempt order, with columns
  `x,y,z,roll,pitch,yaw,success`. Measure the gripper relative to the object
  after approach settling and before closure (meters and radians). Only the
  last column comes from the lift test.
- PR2 requires 120 samples per label. LEAP requires 1,000 per label after
  taking the first row in each near-pose group. If short, collect a larger
  batch. The two reference runs used 500 and 2,600 valid trials respectively.
  These counts do not guarantee a balanced sample for every seed.

## Controller workflow

Populate the selector using the returned pairing, including when reopening
a dataset with `get_dataset_details()`. Calling `list_models()` without a pairing
keeps the original PR2 choices for older callers.

| Pairing | Prepared dataset ID | Model IDs |
| --- | --- | --- |
| `PR2/cube_small` | `integration_v1/pr2/balanced` | `logistic_regression`, `decision_tree`, `random_forest` |
| `LEAP/grasp_cylinder` | `integration_v2/leap/balanced` | `decision_tree`, `random_forest`, `svm` |

The example prepares the bundled LEAP batch. For a faster start use the
prepared dataset ID above directly in `train_model`. Archived WSG-50 runs
remain accessible with their original pairing and model IDs.

```python
from ml_api import list_models, prepare_training_data, train_model, test_model

prepared = prepare_training_data("integration_v2/leap")
options = list_models(prepared["pairing"])
model_ids = {option["display_name"]: option["model_id"] for option in options}
training = train_model(prepared["dataset_id"], model_ids["RBF SVM"])
print(f"Validation accuracy: {training['validation_accuracy']:.1%}")

model_run_id = training["model_run_id"]
testing = test_model(model_run_id, n_trials=10)
print(f"Independent test accuracy: {testing['accuracy']:.1%}")
for trial in testing["trials"]:
    print(trial["attempt_id"], trial["prediction"], trial["actual_success"], trial["correct"])
```

| GUI action | Pass | Use the return value |
| --- | --- | --- |
| Populate the model selector | Pass the dataset pairing to `list_models(pairing)`. | Each option has a `display_name` to show and a `model_id` to pass to training. |
| Prepare | Pass one raw batch ID relative to `output/`. | Use `dataset_id` for training. Show `pairing`, `source_rows`, `selected_rows` and `class_counts`. Display the `ValueError` message if either class is short. |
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

## Read saved results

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

The returned test `output` path is relative to the repository root. Dataset
and raw batch IDs are relative to `output/`. Prediction accuracy measures
agreement with the observed labels. Physical success rate counts stable
grasps, regardless of the prediction.

## Verify the integration

The API tests exercise both pairings, switching models, reading a previous
run, invalid requests and batches with too few examples.

Run `python -m unittest discover -s tests -p test_ml_api.py` from the repository
root to verify the handoff without launching the GUI. Tests use temporary runs.
