# PyBullet Gripper

Predict whether a simulated grasp will remain stable after lifting. PyBullet
measures the gripper pose relative to the object before the fingers close.
The lift test supplies the label. Each gripper and object pair has its own
training data and fitted models.

## Development status

| Component | What works today |
| --- | --- |
| PyQt6 interface | Demo login, navigation and randomly generated grasp records. |
| Simulation | PR2 with a cube and LEAP with a cylinder produce real PyBullet trials. |
| Machine learning | Prepare data, train a classifier, test fresh grasps and read local results through the Python API. |
| Integration pending | Connect the GUI to simulation and ML, enforce user ownership and display real records and reports. |

## Installation

Run commands from the repository root. The versions below match the development
environment (Python 3.9). Create a virtual environment with that interpreter.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.0.2 pandas==2.3.1 scikit-learn==1.6.1 joblib==1.5.1 pybullet==3.2.5 matplotlib==3.9.4
```

On Windows PowerShell, replace the activation command with
`./.venv/Scripts/Activate.ps1`. For the GUI prototype also install PyQt6.

```bash
python -m pip install PyQt6==6.7.1
```

## Quick start

Choose any of the following three paths. They run independently.

### Explore the GUI prototype

```bash
python main.py
```

Sign in with the local demo account `student` and password `1234`.
Start a simulation to preview the interface. These random examples stay
separate from the real training data. The login is for demonstration only.

### Collect five PyBullet grasps

```bash
python pr2_gripper.py --direct --samples 5 --seed 42 --output output/quick_start_recheck
```

Inspect `grasps.csv` for poses and outcomes, `attempts.csv` for diagnostics
and `config.json` for settings. Pick a fresh output folder for each run to
avoid overwriting files. Omit `--direct` to open the PyBullet viewer.
Five grasps demonstrate collection. Use the bundled data below for training.

| Pair | Balanced rows | Train / validation | Available models |
| --- | ---: | ---: | --- |
| PR2 / cube | 240 | 192 / 48 | Logistic regression, decision tree, random forest |
| LEAP / cylinder | 2,000 | 1,600 / 400 | Decision tree, random forest, RBF SVM |

Each dataset has equal numbers of successful and unsuccessful grasps.
WSG-50 remains available for [historical comparisons](experiments/README.md#wsg-50-and-cylinder).

### Train and test with bundled data

Run this example in Python from the repository root. It trains a decision tree
on the prepared PR2 dataset and executes ten fresh PyBullet trials.

```python
from ml_api import train_model, test_model

training = train_model("integration_v1/pr2/balanced", "decision_tree")
result = test_model(training["model_run_id"], n_trials=10)
print(f"Validation accuracy: {training['validation_accuracy']:.1%}")
print(f"Independent test accuracy: {result['accuracy']:.1%}")
print(result["output"])
```

For LEAP, replace the training call with
`train_model("integration_v2/leap/balanced", "svm")`. Use its returned run ID
for the test. To compare all six models using the bundled datasets, run:

```bash
python -m experiments.benchmark_models --output output/paired_recheck
```

Accuracy counts correct predictions of both success and failure. The ten
trials use a fresh seed, so the score can vary. Runs are saved locally under
`output/ml_runs/`. See the [ML API guide](docs/ML_API.md) for model selection,
preparing a new batch and retrieving history.

## Architecture

Solid arrows show the working data flow. Dashed arrows show planned GUI
integration. The controller role is still being developed.

```mermaid
flowchart LR
    UI["PyQt6 view"] -.-> C["Controller (planned)"]
    C -.-> S["PyBullet collectors"]
    C -.-> A["ML API"]
    S --> B["Raw batch"]
    B --> A
    A --> D["Balanced dataset"]
    D --> T["Training and validation"]
    T --> M["Saved model"]
    M --> I["Independent PyBullet trials"]
    I --> R["Predictions and observed labels"]
    R -.-> UI
```

| Start here | Responsibility |
| --- | --- |
| [main.py](main.py), [login.ui](login.ui), [main_window.ui](main_window.ui) | GUI prototype and event handlers. |
| [pr2_gripper.py](pr2_gripper.py), [leap_gripper.py](leap_gripper.py) | Collect trials for the two supported pairs. |
| [ml_api.py](ml_api.py) | Public entry points for the controller. |
| [prepare_dataset.py](prepare_dataset.py), [ml_training.py](ml_training.py) | Validate records, balance labels, split data and select model settings. |
| [run_independent_test.py](run_independent_test.py) | Reload the fitted model, predict before closure and compare with lift outcomes. |
| [experiments/](experiments/README.md), [output/](output/) | Offline studies and saved artifacts. |

## Testing and results

```bash
python -m unittest discover -s tests
python inspect_dataset.py output/integration_v1/pr2/balanced/development.csv
```

The tests include real headless simulation and ML API calls. GUI interaction
still needs manual testing. The inspection command should show 240 rows,
six pose features and 120 examples of each label (0 = failure, 1 = success).

- [Collection guide](ML_DATA_COLLECTION.md) — simulator entry points, measurement timing and file formats.
- [ML API guide](docs/ML_API.md) — inputs, return values, run IDs and error handling.
- [Experiment report](docs/ML_EXPERIMENT_REPORT.md) — validation and independent test results for each pair.
- [Offline experiments](experiments/README.md) — reproduce the [six-model benchmark](output/integration_v2/comparison.csv) or replay historical studies.
- [Coursework brief](OOP%20-%20Final%20CW%20Description2026.pdf) — application requirements.
