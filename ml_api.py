"""Public ML calls for prepared grasp datasets stored under output/."""

import json
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4

import joblib

from artifact_paths import ROOT, artifact_key, sha256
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


def train_model(dataset_id: str, model_id: str) -> dict:
    """Train one family on a prepared dataset identified relative to output/."""
    directory = (OUTPUT / dataset_id).resolve()
    if Path(dataset_id).is_absolute() or not directory.is_relative_to(OUTPUT):
        raise ValueError("Expected a dataset directory relative to output/.")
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
    _, ranking, _, _ = compare_candidates(
        train_X, train_y, provenance.iloc[train], model_family=model_id)
    candidate = ranking.iloc[0].candidate
    estimator = candidates(model_family=model_id)[candidate].fit(train_X, train_y)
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
