"""Predict at the measured pre-closure pose, then execute every valid test grasp."""

import argparse
import json
from pathlib import Path
from typing import Iterable, Union

import joblib
import numpy as np
import pandas as pd
import pybullet as p

from artifact_paths import ROOT, artifact_key, sha256
from inspect_dataset import FEATURE_COLUMNS
from ml_training import evaluate
from prepare_dataset import load_cohort
from pr2_gripper import PR2Hand

COLLECTOR_PATH = ROOT / "version1_gripper"
DEFAULT_SEARCH_DIR = ROOT / "output/cv_pr2_cube_v1_seed42"
DEFAULT_COHORT = ROOT / "output/dev_pr2_cube_v1_manifest.json"
DEVELOPMENT_SEEDS = {42, 1001, 1002, 1003, 1004}


class PR2CuboidHand(PR2Hand):
    """Use the equal-volume cuboid with the original PR2 motion and height."""

    OBJECT_URDF = str(ROOT / "pr2_cuboid.urdf")

    def __init__(self, *args, endpoint_m=0.33, **kwargs):
        super().__init__(*args, endpoint_m=endpoint_m, **kwargs)


def load_frozen_model(
    search_dir: Union[str, Path], pairing: str = "PR2/cube_small",
    *, cohort_manifest: Union[str, Path, None] = None,
) -> tuple[dict, dict[str, str]]:
    """Load a local fitted model after verifying its artifacts and pose contract."""
    search_dir = Path(search_dir).resolve()
    manifest_path = search_dir / "search_manifest.json"
    frozen = json.loads(manifest_path.read_text())
    model_path = search_dir / "selected_training_model.joblib"
    if sha256(model_path) != frozen["output_hashes"][model_path.name]:
        raise ValueError("The frozen model hash has changed.")
    for path, digest in frozen["source_hashes"].items():
        if sha256(path) != digest:
            raise ValueError(f"A frozen development source has changed: {path}")
    if cohort_manifest is not None:
        cohort_key = artifact_key(cohort_manifest)
        if frozen["source_hashes"].get(cohort_key) != sha256(cohort_manifest):
            raise ValueError("The frozen model was not trained using the specified cohort.")
    # Only load the trusted local model created by the earlier CV experiment.
    bundle = joblib.load(model_path)
    if bundle["feature_columns"] != FEATURE_COLUMNS or bundle["pairing"] != pairing:
        raise ValueError("The model does not match the measured-pose test contract.")
    if bundle["candidate"] != frozen["selected_candidate"]:
        raise ValueError("The candidate differs from the frozen search.")
    model = bundle["estimator"]
    try:
        labels = set(model.classes_)
    except (AttributeError, IndexError, TypeError) as exc:
        raise ValueError("The frozen model must predict labels 0 and 1 and their probabilities.") from exc
    if (
        labels != {0, 1}
        or not callable(getattr(model, "predict", None))
        or not callable(getattr(model, "predict_proba", None))
    ):
        raise ValueError("The frozen model must predict labels 0 and 1 and their probabilities.")
    hashes = {artifact_key(manifest_path): sha256(manifest_path),
              artifact_key(model_path): frozen["output_hashes"][model_path.name]}
    # The serialized pipeline calls this module at inference time.
    name = "compare_pose_features.py"
    digest = frozen.get("dependency_code_hashes", {}).get(name)
    if digest is not None and bundle.get("representation") == "sincos_inside_pipeline":
        path = ROOT / name
        if sha256(path) != digest:
            raise ValueError(f"Frozen model code has changed: {path}")
        hashes[artifact_key(path)] = digest
    return bundle, hashes


def _predict_models(
    features: dict[str, float],
    models: dict,
    columns: dict[str, tuple[str, str]],
) -> dict[str, Union[int, float]]:
    """Predict one measured pose and keep the output column order stable."""
    pose = pd.DataFrame([features], columns=FEATURE_COLUMNS)
    if not np.isfinite(pose.to_numpy()).all():
        raise ValueError("Measured test features are not finite.")
    predictions = {}
    for name, model in models.items():
        prediction_column, probability_column = columns[name]
        success_index = int(np.flatnonzero(model.classes_ == 1)[0])
        predictions[prediction_column] = int(model.predict(pose)[0])
        predictions[probability_column] = float(model.predict_proba(pose)[0, success_index])
    return predictions


def run_test(
    output_dir: Union[str, Path],
    samples: int = 10,
    seed: int = 9001,
    max_attempts: int = 200,
    search_dir: Union[str, Path] = DEFAULT_SEARCH_DIR,
    *,
    comparison_dirs: Iterable[Union[str, Path]] = (),
    cohort_manifest: Union[str, Path] = DEFAULT_COHORT,
) -> tuple[pd.DataFrame, dict]:
    """Execute sampled grasps and return paired predictions and test metrics."""
    if samples < 10 or max_attempts < samples:
        raise ValueError("At least ten valid tests and an adequate attempt limit are required.")
    cohort_path = Path(cohort_manifest).resolve()
    cohort = json.loads(cohort_path.read_text())
    pairing = cohort["pairing"]
    if pairing == "PR2/cube_small":
        collector = PR2Hand
        collector_path = COLLECTOR_PATH
    elif pairing == "PR2/pr2_cuboid":
        collector = PR2CuboidHand
        collector_path = COLLECTOR_PATH
    elif pairing == "LEAP/grasp_cylinder":
        from leap_gripper import LeapHand

        collector = LeapHand
        collector_path = ROOT / "leap_gripper.py"
    elif pairing == "WSG-50/grasp_cylinder":
        from wsg_gripper import WSGHand

        collector = WSGHand
        collector_path = ROOT / "wsg_gripper.py"
    else:
        raise ValueError(f"Unsupported test pairing: {pairing}")
    configs = [
        json.loads(((ROOT / run["manifest"]).parent / "config.json").read_text())
        for run in cohort["runs"]
    ]
    used_seeds = {config["seed"] for config in configs} | {42}
    if pairing == "PR2/cube_small":
        used_seeds |= DEVELOPMENT_SEEDS
    if seed in used_seeds:
        raise ValueError("Use a new test seed, not a pilot or development seed.")
    search_dir = Path(search_dir).resolve()
    source, source_hashes, _ = load_cohort(cohort_path)
    bundle, model_hashes = load_frozen_model(search_dir, pairing, cohort_manifest=cohort_path)
    primary = bundle["candidate"]
    models = {primary: bundle["estimator"]}
    for directory in comparison_dirs:
        extra, hashes = load_frozen_model(directory, pairing, cohort_manifest=cohort_path)
        name = extra["candidate"]
        if name in models:
            raise ValueError(f"Repeated test candidate: {name}")
        models[name] = extra["estimator"]
        model_hashes.update(hashes)
    columns = {name: ("prediction", "success_probability") if name == primary else
               (f"{name}_prediction", f"{name}_success_probability") for name in models}
    reference_config = configs[0]
    if pairing == "WSG-50/grasp_cylinder" and "wsg_protocol" in reference_config:
        from wsg_gripper_v2 import WSGHand as VerifiedWSGHand

        if any(reference_config.get(k) != v for k, v in VerifiedWSGHand.settings().items()):
            raise ValueError("Incompatible WSG-50 collection settings.")
        collector = VerifiedWSGHand
        collector_path = ROOT / "wsg_gripper_v2.py"
    options = {}
    if pairing.startswith("PR2/"):
        # Historical PR2 collectors used the inner sampling radius as the endpoint.
        options["endpoint_m"] = reference_config.get("endpoint_m", reference_config.get("r_min", 0.33))
        if "endpoint_m" in reference_config:
            collector_path = ROOT / "pr2_gripper.py"
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    protocol = {"role": "independent_new_pose_simulation_test", "seed": seed,
                "requested_samples": samples, "max_attempts": max_attempts,
                "prediction_time": "after approach settling, before closure",
                "execute_predicted_failures": True, "candidate": bundle["candidate"],
                "model_sha256": model_hashes[artifact_key(Path(search_dir) / "selected_training_model.joblib")],
                "search_manifest_sha256": model_hashes[artifact_key(Path(search_dir) / "search_manifest.json")],
                "candidates": list(models), "prediction_columns": columns,
                "frozen_model_artifact_hashes": model_hashes,
                "collector_sha256": sha256(collector_path),
                "training_reference_config": reference_config,
                "config_note": "same physical/sampling/measurement/label defaults; new seed and count"}
    if pairing != "PR2/cube_small":
        protocol["pairing"] = pairing
    (output / "test_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    records, attempts = [], []
    hand = collector(gui=False, seed=seed, **options)
    with (output / "events.jsonl").open("w") as events:
        def log(event):
            events.write(json.dumps(event) + "\n")
            events.flush()

        try:
            hand.connect()
            for attempt_id in range(1, max_attempts + 1):
                pos, (yaw, roll, pitch) = hand.sample_pose()
                ori = p.getQuaternionFromEuler([roll, pitch, yaw])
                audit = {"attempt_id": attempt_id, "planned_approach_x": float(pos[0]),
                         "planned_approach_y": float(pos[1]), "planned_approach_z": float(pos[2]),
                         "planned_roll": float(roll), "planned_pitch": float(pitch),
                         "planned_yaw": float(yaw)}
                pending = {}

                def predict(features: dict[str, float]) -> None:
                    predictions = _predict_models(features, models, columns)
                    pending.update(features)
                    pending.update(predictions)
                    # This line is flushed before run_trial issues its first close command.
                    log({"event": "prediction_before_closure", "attempt_id": attempt_id, **pending})

                try:
                    hand.reset_trial(pos, ori)
                    rejection = hand.rejection_status(pos, ori)
                    if rejection:
                        audit["run_status"] = rejection
                    else:
                        result = hand.run_trial(pos, ori, on_pose_measured=predict)
                        np.testing.assert_allclose([pending[k] for k in FEATURE_COLUMNS],
                                                   [result[k] for k in FEATURE_COLUMNS])
                        record = {"attempt_id": attempt_id, **result}
                        for model_columns in columns.values():
                            record.update({key: pending[key] for key in model_columns})
                        record["correct"] = record["prediction"] == record["success"]
                        records.append(record)
                        audit.update(record, run_status="completed")
                        log({"event": "outcome_after_lift", "attempt_id": attempt_id,
                             "success": result["success"], "prediction": pending["prediction"]})
                        print(f"Test {len(records)}/{samples}: predicted={record['prediction']} "
                              f"actual={record['success']} correct={record['correct']}", flush=True)
                except (p.error, ValueError, RuntimeError) as exc:
                    audit.update(pending, run_status="error", error=str(exc))
                attempts.append(audit)
                if len(records) >= samples:
                    break
        finally:
            hand.disconnect()
            pd.DataFrame(records).to_csv(output / "test_predictions.csv", index=False)
            pd.DataFrame(attempts).to_csv(output / "attempts.csv", index=False)
    complete = len(records) == samples
    results = pd.DataFrame(records)
    metrics = evaluate(results.success, results.prediction) if records else None
    overlap = (len(results.merge(source[FEATURE_COLUMNS], on=FEATURE_COLUMNS)) if records else 0)
    for path, digest in source_hashes.items():
        if sha256(path) != digest:
            raise ValueError("A development source changed during testing.")
    for path, digest in model_hashes.items():
        if sha256(path) != digest:
            raise ValueError(f"A frozen model artifact changed during testing: {path}")
    summary = {"completed_requested_test": complete, "valid_test_attempts": len(records),
               "candidate_status_counts": pd.DataFrame(attempts).run_status.value_counts().to_dict(),
               "prediction_metrics": metrics,
               "metrics_by_candidate": {name: evaluate(results.success, results[prediction_column])
                                        for name, (prediction_column, _) in columns.items()} if records else {},
               "physical_grasp_success_rate": float(results.success.mean()) if records else None,
               "exact_measured_feature_overlap_with_development_cohort": overlap,
               "fit_performed": False, "threshold_or_parameters_changed": False,
               "warning": f"small test set; only {'PR2/cube' if pairing == 'PR2/cube_small' else pairing} "
                          "and measured pre-closure prediction",
               "source_hashes": source_hashes,
               "output_hashes": {f.name: sha256(f) for f in output.iterdir() if f.is_file()}}
    (output / "test_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["prediction_metrics"], indent=2))
    if not complete:
        raise RuntimeError("Attempt limit reached before the requested test count.")
    return results, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/pr2_cube_v2_test")
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--seed", type=int, default=9001)
    parser.add_argument("--search", type=Path)
    parser.add_argument("--compare", type=Path, action="append", default=[])
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--max-attempts", type=int, default=200)
    args = parser.parse_args()
    if args.search is None and args.cohort is None and not args.compare:
        current = ROOT / "output/pr2_cube_v2"
        args.search = current / "sincos_forest_depth_2"
        args.cohort = current / "cohort_manifest.json"
    run_test(args.output, args.samples, args.seed, args.max_attempts,
             search_dir=args.search or DEFAULT_SEARCH_DIR,
             comparison_dirs=args.compare, cohort_manifest=args.cohort or DEFAULT_COHORT)
