"""Public ML calls for prepared grasp datasets stored under output/."""

import json
import secrets
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4

import joblib
import pandas as pd

from artifact_paths import ROOT, artifact_key, sha256
from prepare_dataset import prepare_dataset
from run_independent_test import run_test
from train_baseline import FEATURE_COLUMNS, evaluate, load_development, make_split
from tune_models import candidates, compare_candidates

OUTPUT = ROOT / "output"
RUNS = OUTPUT / "ml_runs"
MODELS = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
}


def list_models() -> list:
    """Return model IDs and display names for the model selector."""
    return [{"model_id": key, "display_name": value} for key, value in MODELS.items()]


def _output_directory(identifier: str) -> Path:
    directory = (OUTPUT / identifier).resolve()
    if not identifier or Path(identifier).is_absolute() or not directory.is_relative_to(OUTPUT):
        raise ValueError("Expected a directory ID relative to output/.")
    return directory


def _register_batch(source: Path, folder: Path) -> Path:
    """Snapshot a finished collector batch so later runs can reuse the source path."""
    names = ("config.json", "grasps.csv", "attempts.csv")
    for name in names:
        path = source / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Expected a regular collector file: {name}")
        shutil.copyfile(path, folder / name)
    config = json.loads((folder / "config.json").read_text())
    audit = pd.read_csv(folder / "attempts.csv")
    required = {"run_status", "attempt_id", "gripper", "object", "success", *FEATURE_COLUMNS}
    if not required.issubset(audit) or audit.attempt_id.duplicated().any():
        raise ValueError("Invalid attempt log or duplicate attempt IDs.")
    if audit.run_status.eq("error").any():
        raise ValueError("Simulation errors found in attempts.csv. Check the batch before training.")
    completed = audit.loc[audit.run_status.eq("completed")]
    if completed.empty or len(completed) != config.get("n_samples"):
        raise ValueError("Expected a complete simulation batch.")
    gripper = completed.gripper.iloc[0]
    obj = completed.object.iloc[0]
    supported = {("PR2", "cube_small"): "pr2_gripper.py",
                 ("WSG-50", "grasp_cylinder"): "wsg_gripper_v2.py"}
    if ((gripper, obj) not in supported or not completed.gripper.eq(gripper).all()
            or not completed.object.eq(obj).all() or config.get("object") != f"{obj}.urdf"):
        raise ValueError("Expected one PR2/cube or WSG-50/cylinder batch.")
    if gripper == "PR2":
        from pr2_gripper import PR2Hand
        hand = PR2Hand(gui=False, endpoint_m=config.get("endpoint_m", config.get("r_min")))
    else:
        from wsg_gripper_v2 import WSGHand
        hand = WSGHand()
    expected = {"gripper": hand.urdf_path, "dt": hand.dt, "r_min": hand.R_MIN,
                "r_max": hand.R_MAX, "lift_height": hand.LIFT_H, "min_lift": hand.min_lift,
                "hold_seconds": hand.hold_seconds, "slip_tolerance": hand.slip_tolerance,
                "rotation_tolerance": hand.rotation_tolerance, "position_units": "meters",
                "angle_units": "radians", "euler_order": "roll,pitch,yaw",
                "feature_frame": "gripper base COM relative to object base COM",
                "measurement_time": "after approach settling, before finger closure"}
    if gripper == "WSG-50":
        expected.update(hand.settings())
    if "seed" not in config or any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("Collection settings differ from the independent test protocol.")
    counts = {str(i): int(completed.success.eq(i).sum()) for i in (0, 1)}
    if sum(counts.values()) != len(completed):
        raise ValueError("Completed grasps require binary labels.")
    run_id = f"batch_{folder.name}"
    provenance = completed[["attempt_id"]].copy()
    provenance.insert(0, "run_id", run_id)
    provenance["training_row_number"] = range(1, len(completed) + 1)
    provenance.to_csv(folder / "provenance.csv", index=False)
    pairing = f"{gripper}/{obj}"
    collector = supported[gripper, obj]
    batch = folder / "collection_manifest.json"
    batch.write_text(json.dumps({
        "run_id": run_id, "pairing": pairing, "completed_trials": len(completed),
        "collector_sha256": sha256(collector),
        "hashes": {name: sha256(folder / name) for name in (*names, "provenance.csv")},
    }, indent=2))
    assets = ["version1_gripper", collector]
    if gripper == "WSG-50":
        assets.extend(["wsg_gripper.py", "leap_gripper.py", "grasp_cylinder.urdf"])
    cohort = folder / "cohort_manifest.json"
    cohort.write_text(json.dumps({
        "pairing": pairing, "completed_trials": len(completed), "class_counts": counts,
        "asset_hashes": {name: sha256(name) for name in assets},
        "runs": [{"run_id": run_id, "manifest": artifact_key(batch),
                  "manifest_sha256": sha256(batch)}],
    }, indent=2))
    return cohort


def prepare_training_data(raw_data_id: str) -> dict:
    """Validate one simulation batch and return a balanced dataset ID for training."""
    source = _output_directory(raw_data_id)
    folder = RUNS / "datasets" / uuid4().hex
    folder.mkdir(parents=True)
    try:
        cohort = _register_batch(source, folder)
        counts = json.loads(cohort.read_text())["class_counts"]
        per_class = 120
        if min(counts.values()) < per_class:
            missing = {key: max(0, per_class - n) for key, n in counts.items()}
            raise ValueError(f"Need {per_class} per class. Missing successes: {missing['1']}, "
                             f"missing failures: {missing['0']}.")
        dataset = folder / "balanced"
        _, _, info = prepare_dataset(cohort, dataset, per_class=per_class)
        return {"dataset_id": dataset.relative_to(OUTPUT).as_posix(),
                "pairing": info["pairing"], "source_rows": info["source_rows"],
                "selected_rows": info["selected_rows"], "class_counts": info["class_counts"]}
    except Exception:
        shutil.rmtree(folder)
        raise


def train_model(dataset_id: str, model_id: str) -> dict:
    """Train one family on a prepared dataset identified relative to output/."""
    directory = _output_directory(dataset_id)
    if model_id not in MODELS:
        raise ValueError(f"Unknown model: {model_id}")
    X, y, provenance, manifest, fingerprints = load_development(directory)
    # Existing prepared datasets identify the cohort through hashed JSON sources.
    cohorts = []
    for name in manifest["source_hashes"]:
        if name.endswith(".json"):
            source = json.loads((ROOT / name).read_text())
            if "runs" in source and source.get("pairing") == manifest["pairing"]:
                cohorts.append(name)
    if len(cohorts) != 1:
        raise ValueError("Expected one matching source cohort for independent testing.")
    train, held = make_split(y, provenance)
    # Preserve dataset order inside each partition, as in the offline search.
    train.sort()
    train_X, train_y = X.iloc[train], y.iloc[train]
    search = {"model_family": model_id, "pairing": manifest["pairing"]}
    _, ranking, _, _ = compare_candidates(
        train_X, train_y, provenance.iloc[train], **search)
    candidate = ranking.iloc[0].candidate
    estimator = candidates(**search)[candidate].fit(train_X, train_y)
    scores = evaluate(y.iloc[held], estimator.predict(X.iloc[held]))
    run_id = uuid4().hex
    run = RUNS / run_id
    result = {"model_run_id": run_id, "dataset_id": dataset_id, "model_id": model_id,
              "candidate": candidate, "pairing": manifest["pairing"],
              "training_rows": len(train), "validation_rows": len(held),
              "validation_accuracy": scores["accuracy"],
              "cv_accuracy": float(ranking.iloc[0].mean_accuracy)}
    RUNS.mkdir(parents=True, exist_ok=True)
    # Publish the model and manifest together after both writes succeed.
    with TemporaryDirectory(dir=RUNS) as temporary:
        staged = Path(temporary) / run_id
        staged.mkdir()
        path = staged / "selected_training_model.joblib"
        joblib.dump({"estimator": estimator, "candidate": candidate,
                     "pairing": manifest["pairing"], "feature_columns": FEATURE_COLUMNS}, path)
        metadata = {**result, "selected_candidate": candidate, "cohort": cohorts[0],
                    "source_hashes": fingerprints, "output_hashes": {path.name: sha256(path)}}
        (staged / "search_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
        staged.rename(run)
    return result


def test_model(model_run_id: str, n_trials: int) -> dict:
    """Execute fresh grasps with a saved run and return JSON-compatible results."""
    if UUID(model_run_id).hex != model_run_id:
        raise ValueError("Invalid model run ID.")
    if type(n_trials) is not int or n_trials < 10:
        raise ValueError("Request at least ten independent grasp trials.")
    run = RUNS / model_run_id
    metadata = json.loads((run / "search_manifest.json").read_text())
    output = run / "tests" / uuid4().hex
    seed = (1 << 32) + secrets.randbits(48)
    rows, summary = run_test(output, samples=n_trials, seed=seed,
                             max_attempts=20 * n_trials, search_dir=run,
                             cohort_manifest=ROOT / metadata["cohort"])
    trials = rows[["attempt_id", "prediction", "success", "correct"]].rename(
        columns={"success": "actual_success"})
    return {"model_run_id": model_run_id, "seed": seed, "output": artifact_key(output),
            "accuracy": summary["prediction_metrics"]["accuracy"],
            "trials": trials.to_dict("records")}
