"""Public ML calls for prepared grasp datasets stored under output/."""

import json
import secrets
import shutil
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4

import joblib
import pandas as pd

from artifact_paths import ROOT, artifact_key, sha256
from inspect_dataset import FEATURE_COLUMNS
from ml_training import candidates, compare_candidates, evaluate, make_split
from prepare_dataset import load_development, prepare_dataset
from run_independent_test import run_test

OUTPUT = ROOT / "output"
RUNS = OUTPUT / "ml_runs"
LEAP_PAIR = "LEAP/grasp_cylinder"
PER_CLASS = {"PR2/cube_small": 120, LEAP_PAIR: 1000, "WSG-50/grasp_cylinder": 120}
MODELS = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "svm": "RBF SVM",
}


def list_models(pairing: str = "PR2/cube_small") -> list:
    """Return choices for the dataset pairing. No argument keeps the PR2 menu."""
    if not isinstance(pairing, str) or pairing not in PER_CLASS:
        raise ValueError(f"Unsupported pairing: {pairing}")
    if pairing == LEAP_PAIR:
        ids = ("decision_tree", "random_forest", "svm")
    else:
        ids = ("logistic_regression", "decision_tree", "random_forest")
    return [{"model_id": key, "display_name": MODELS[key]} for key in ids]


def _output_directory(identifier: str) -> Path:
    if not isinstance(identifier, str) or not identifier.strip():
        raise ValueError("Expected a directory ID relative to output/.")
    directory = (OUTPUT / identifier).resolve()
    if Path(identifier).is_absolute() or not directory.is_relative_to(OUTPUT):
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
                 ("LEAP", "grasp_cylinder"): "leap_gripper.py",
                 ("WSG-50", "grasp_cylinder"): "wsg_gripper_v2.py"}
    if ((gripper, obj) not in supported or not completed.gripper.eq(gripper).all()
            or not completed.object.eq(obj).all() or config.get("object") != f"{obj}.urdf"):
        raise ValueError("Expected one PR2/cube, LEAP/cylinder or archived WSG-50/cylinder batch.")
    if gripper == "PR2":
        from pr2_gripper import PR2Hand
        hand = PR2Hand(gui=False, endpoint_m=config.get("endpoint_m", config.get("r_min")))
    elif gripper == "LEAP":
        from leap_gripper import LeapHand
        hand = LeapHand(gui=False)
        # The collector records an absolute URDF path on the collecting machine.
        urdf = str(config.get("gripper", "")).replace("\\", "/")
        if Path(urdf).parts[-2:] != ("leap_hand", "robot.urdf"):
            raise ValueError("Expected the LEAP hand URDF.")
        config["gripper"] = "leap_hand/robot.urdf"
        (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    else:
        from wsg_gripper_v2 import WSGHand
        hand = WSGHand()
    gripper_path = artifact_key(hand.urdf_path) if gripper == "LEAP" else hand.urdf_path
    expected = {"gripper": gripper_path, "dt": hand.dt, "r_min": hand.R_MIN,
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
    elif gripper == "LEAP":
        assets.append("grasp_cylinder.urdf")
        assets.extend(artifact_key(path) for path in sorted((ROOT / "leap_hand").iterdir())
                      if path.suffix.lower() in {".urdf", ".stl"})
    cohort = folder / "cohort_manifest.json"
    cohort.write_text(json.dumps({
        "pairing": pairing, "completed_trials": len(completed), "class_counts": counts,
        "asset_hashes": {name: sha256(name) for name in assets},
        "runs": [{"run_id": run_id, "manifest": artifact_key(batch),
                  "manifest_sha256": sha256(batch)}],
    }, indent=2))
    return cohort


def _prepare_batch(cohort: Path, dataset: Path) -> tuple:
    """Apply the same pairing-specific balance policy in the API and benchmark."""
    batch = json.loads(cohort.read_text())
    counts = batch["class_counts"]
    per_class = PER_CLASS[batch["pairing"]]
    if min(counts.values()) < per_class:
        missing = {key: max(0, per_class - n) for key, n in counts.items()}
        raise ValueError(f"Need {per_class} per class. Missing successes: {missing['1']}, "
                         f"missing failures: {missing['0']}.")
    return prepare_dataset(
        cohort, dataset, per_class=per_class, unique_poses=batch["pairing"] == LEAP_PAIR
    )


def prepare_training_data(raw_data_id: str) -> dict:
    """Validate one simulation batch and return a balanced dataset ID for training."""
    source = _output_directory(raw_data_id)
    folder = RUNS / "datasets" / uuid4().hex
    folder.mkdir(parents=True)
    try:
        cohort = _register_batch(source, folder)
        dataset = folder / "balanced"
        _, _, info = _prepare_batch(cohort, dataset)
        return {"dataset_id": dataset.relative_to(OUTPUT).as_posix(),
                "pairing": info["pairing"], "source_rows": info["source_rows"],
                "selected_rows": info["selected_rows"], "class_counts": info["class_counts"]}
    except Exception:
        shutil.rmtree(folder)
        raise


def get_dataset_details(dataset_id: str) -> dict:
    """Verify a prepared dataset and report its actual class counts and pose columns."""
    X, y, _, manifest, _ = load_development(_output_directory(dataset_id))
    counts = {str(label): int(count) for label, count in y.value_counts().items()}
    if counts != manifest["class_counts"]:
        raise ValueError("Dataset class counts disagree with the manifest.")
    return {"dataset_id": dataset_id, "pairing": manifest["pairing"],
            "source_rows": manifest["source_rows"], "selected_rows": len(y),
            "class_counts": counts, "feature_columns": list(X.columns)}


def train_model(dataset_id: str, model_id: str) -> dict:
    """Train one family on a prepared dataset identified relative to output/."""
    directory = _output_directory(dataset_id)
    if model_id not in MODELS:
        raise ValueError(f"Unknown model: {model_id}")
    X, y, provenance, manifest, fingerprints = load_development(directory)
    pairing = manifest["pairing"]
    if model_id not in {option["model_id"] for option in list_models(pairing)}:
        raise ValueError(f"Model {model_id} is unavailable for {pairing}.")
    if pairing == LEAP_PAIR and not y.value_counts().eq(PER_CLASS[pairing]).all():
        raise ValueError("LEAP requires 1,000 samples per class. Prepare a new batch.")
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
    estimator = candidates(**search)[candidate]
    if model_id == "svm":
        # Only the final estimator needs calibrated probabilities for run_test.
        estimator.set_params(classifier__probability=True)
    estimator.fit(train_X, train_y)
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
        classifier = getattr(estimator, "named_steps", {}).get("classifier", estimator)
        metadata = {**result, "selected_candidate": candidate, "cohort": cohorts[0],
                    "trained_at": datetime.now(timezone.utc).isoformat(),
                    "classifier_params": classifier.get_params(deep=False),
                    "source_hashes": fingerprints, "output_hashes": {path.name: sha256(path)}}
        (staged / "search_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
        staged.rename(run)
    return result


def _read_run(model_run_id: str) -> tuple[Path, dict]:
    """Resolve one local run and check that its manifest belongs to it."""
    if not isinstance(model_run_id, str) or UUID(model_run_id).hex != model_run_id:
        raise ValueError("Invalid model run ID.")
    run = RUNS / model_run_id
    metadata = json.loads((run / "search_manifest.json").read_text())
    if metadata.get("model_run_id") != model_run_id:
        raise ValueError("Model run ID differs from the saved manifest.")
    return run, metadata


def get_model_details(model_run_id: str) -> dict:
    """Return the saved training results without deserializing the estimator."""
    run, metadata = _read_run(model_run_id)
    path = run / "selected_training_model.joblib"
    if sha256(path) != metadata["output_hashes"][path.name]:
        raise ValueError("Saved model hash mismatch.")
    fields = ("model_run_id", "dataset_id", "pairing", "model_id", "candidate",
              "training_rows", "validation_rows", "cv_accuracy", "validation_accuracy")
    return {**{key: metadata[key] for key in fields},
            "trained_at": metadata.get("trained_at"),
            "classifier_params": metadata.get("classifier_params")}


def get_test_history(model_run_id: str) -> list:
    """Read completed test summaries for one run, excluding unfinished simulations."""
    run, metadata = _read_run(model_run_id)
    manifest_hash = sha256(run / "search_manifest.json")
    model_hash = metadata["output_hashes"]["selected_training_model.joblib"]
    history = []
    for path in (run / "tests").glob("*/test_summary.json"):
        summary = json.loads(path.read_text())
        if not summary["completed_requested_test"]:
            continue
        protocol_path = path.parent / "test_protocol.json"
        protocol = json.loads(protocol_path.read_text())
        if (summary["output_hashes"][protocol_path.name] != sha256(protocol_path)
                or protocol["search_manifest_sha256"] != manifest_hash
                or protocol["model_sha256"] != model_hash
                or protocol["candidate"] != metadata["candidate"]
                or protocol["requested_samples"] != summary["valid_test_attempts"]):
            raise ValueError(f"Inconsistent test records for {path.parent.name}.")
        history.append({
            "model_run_id": model_run_id, "test_id": path.parent.name,
            "seed": protocol["seed"], "n_trials": summary["valid_test_attempts"],
            "output": artifact_key(path.parent),
            "physical_grasp_success_rate": summary["physical_grasp_success_rate"],
            **summary["prediction_metrics"],
        })
    return sorted(history, key=lambda row: row["test_id"])


def test_model(model_run_id: str, n_trials: int) -> dict:
    """Execute fresh grasps with a saved run and return JSON-compatible results."""
    if type(n_trials) is not int or n_trials < 10:
        raise ValueError("Request at least ten independent grasp trials.")
    run, metadata = _read_run(model_run_id)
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
