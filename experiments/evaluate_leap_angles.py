"""Evaluate LEAP Euler-angle encoding and test it only if the CV gate passes."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from artifact_paths import ROOT, artifact_key, sha256
from compare_pose_features import encode_angles
from run_independent_test import run_test
from inspect_dataset import FEATURE_COLUMNS
from ml_training import candidates, evaluate
from prepare_dataset import load_development


DEVELOPMENT = ROOT / "output/leap_cylinder_v1"
CV_SEED = 42
TEST_SEED = 9202
TEST_SAMPLES = 100


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def load_training(development):
    """Verify the original split and join physical outcomes for diagnostics only."""
    X, y, provenance, dataset, hashes = load_development(development / "balanced")
    baseline = development / "baseline/experiment.json"
    split_path = baseline.with_name("split_provenance.csv")
    metadata = json.loads(baseline.read_text())
    if sha256(split_path) != metadata["output_hashes"][split_path.name]:
        raise ValueError("The frozen split has changed.")
    hashes.update({artifact_key(path): sha256(path) for path in (baseline, split_path)})
    split = pd.read_csv(split_path)
    pd.testing.assert_frame_equal(split[provenance.columns], provenance)
    np.testing.assert_array_equal(split.success, y)
    train = split.split.eq("training")
    if dataset["pairing"] != "LEAP/grasp_cylinder" or train.sum() != 192:
        raise ValueError("Expected the original 192 LEAP training rows.")
    if set(split.loc[train, "pose_group_id"]) & set(split.loc[~train, "pose_group_id"]):
        raise ValueError("Pose groups cross the frozen split.")
    cohort = json.loads((development / "cohort_manifest.json").read_text())
    audits = []
    for run in cohort["runs"]:
        folder = (ROOT / run["manifest"]).parent
        audit = pd.read_csv(folder / "attempts.csv").query("run_status == 'completed'")
        audits.append(audit[["attempt_id", "failure_reason"]].assign(run_id=run["run_id"]))
    rows = provenance.loc[train].merge(pd.concat(audits), on=["run_id", "attempt_id"],
                                       how="left", validate="one_to_one", indicator=True)
    if not rows["_merge"].eq("both").all():
        raise ValueError("Training rows must match their simulator audit records.")
    return X.loc[train].reset_index(drop=True), y.loc[train].reset_index(drop=True), rows, hashes


def compare_encodings(X, y, rows, models):
    """Score the same held-out rows for both representations."""
    splitter = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=CV_SEED)
    splits = [("repeated_cv", index // 5 + 1, index % 5 + 1, train, held)
              for index, (train, held) in enumerate(splitter.split(X, y))]
    for batch in sorted(rows.run_id.unique()):
        held = rows.run_id.eq(batch)
        splits.append(("leave_batch_out", 0, batch, np.flatnonzero(~held), np.flatnonzero(held)))
    scores, predictions = [], []
    for protocol, repeat, fold, train, held in splits:
        if set(rows.iloc[train].pose_group_id) & set(rows.iloc[held].pose_group_id):
            raise ValueError("Pose groups cross a comparison fold.")
        for name, model in models.items():
            predicted = clone(model).fit(X.iloc[train], y.iloc[train]).predict(X.iloc[held])
            keys = {"protocol": protocol, "repeat": repeat, "fold": fold, "encoding": name}
            observed = rows.iloc[held][["dataset_row_number", "run_id", "attempt_id",
                                        "failure_reason"]].copy()
            observed = observed.assign(**keys, actual=y.iloc[held].to_numpy(), prediction=predicted)
            slip = observed.failure_reason.eq("excessive_slip")
            scores.append({**keys, "rows": len(held), **evaluate(y.iloc[held], predicted),
                           "slip_rows": int(slip.sum()),
                           "slip_false_positives": int((slip & observed.prediction.eq(1)).sum())})
            predictions.append(observed)
    return pd.DataFrame(scores), pd.concat(predictions, ignore_index=True)


def run_confirmation(output, development, X, y, models, hashes):
    """Freeze both models, then predict each new grasp before executing it."""
    searches = []
    for encoding, model in models.items():
        folder = output / encoding
        folder.mkdir()
        model.fit(X, y)
        name = f"leap_{encoding}_forest_depth_3"
        bundle = {"estimator": model, "candidate": name, "feature_columns": FEATURE_COLUMNS,
                  "pairing": "LEAP/grasp_cylinder", "representation":
                  "sincos_inside_pipeline" if encoding == "sincos" else "raw_euler"}
        path = folder / "selected_training_model.joblib"
        joblib.dump(bundle, path)
        write_json(folder / "search_manifest.json", {
            "selected_candidate": name,
            "source_hashes": {**hashes, artifact_key(output / "screening.json"):
                              sha256(output / "screening.json")},
            "dependency_code_hashes": {"compare_pose_features.py": sha256("compare_pose_features.py")},
            "output_hashes": {path.name: sha256(path)},
        })
        searches.append(folder)
    rows, summary = run_test(output / "independent", samples=TEST_SAMPLES, seed=TEST_SEED,
                             max_attempts=2000, search_dir=searches[0], comparison_dirs=searches[1:],
                             cohort_manifest=development / "cohort_manifest.json")
    if summary["exact_measured_feature_overlap_with_development_cohort"]:
        raise ValueError("Independent measured poses overlap the development cohort.")
    raw_correct = rows.prediction.eq(rows.success)
    encoded_column = "leap_sincos_forest_depth_3_prediction"
    encoded_correct = rows[encoded_column].eq(rows.success)
    raw_balanced = balanced_accuracy_score(rows.success, rows.prediction)
    encoded_balanced = balanced_accuracy_score(rows.success, rows[encoded_column])
    improved = encoded_correct.mean() > raw_correct.mean() and encoded_balanced >= raw_balanced
    write_json(output / "confirmation.json", {
        "class_counts": {str(k): int(v) for k, v in rows.success.value_counts().items()},
        "accuracy": {"raw": float(raw_correct.mean()), "sincos": float(encoded_correct.mean())},
        "balanced_accuracy": {"raw": raw_balanced, "sincos": encoded_balanced},
        "corrected_errors": int((~raw_correct & encoded_correct).sum()),
        "new_errors": int((raw_correct & ~encoded_correct).sum()),
        "decision": "encoding_improved" if improved else "retain_raw",
    })


def run(output, development=DEVELOPMENT):
    X, y, rows, hashes = load_training(development)
    forest = candidates(CV_SEED, "random_forest")["forest_depth_3"]
    models = {
        "raw": forest,
        "sincos": Pipeline([("angles", FunctionTransformer(encode_angles)),
                            ("forest", clone(forest))]),
    }
    scores, predictions = compare_encodings(X, y, rows, models)
    means = scores.groupby(["protocol", "encoding"]).accuracy.mean().unstack()
    cv_delta = float(means.loc["repeated_cv", "sincos"] - means.loc["repeated_cv", "raw"])
    batch_delta = float(means.loc["leave_batch_out", "sincos"] - means.loc["leave_batch_out", "raw"])
    passed = cv_delta >= 0.03 and batch_delta >= 0
    output.mkdir(parents=True, exist_ok=False)
    scores.to_csv(output / "fold_scores.csv", index=False)
    predictions.to_csv(output / "held_out_predictions.csv", index=False)
    write_json(output / "screening.json", {
        "training_rows": len(X), "cv_seed": CV_SEED,
        "cv_accuracy": means.loc["repeated_cv"].to_dict(),
        "leave_batch_out_accuracy": means.loc["leave_batch_out"].to_dict(),
        "cv_accuracy_delta": cv_delta, "leave_batch_out_delta": batch_delta,
        "cv_minimum_delta": 0.03, "leave_batch_out_minimum_delta": 0.0,
        "confirmation_required": passed, "confirmation_seed": TEST_SEED,
        "confirmation_samples": TEST_SAMPLES, "source_hashes": hashes,
    })
    print(means.to_string(), flush=True)
    if passed:
        run_confirmation(output, development, X, y, models, hashes)
    else:
        print("Screening gate did not pass. Keep the raw baseline.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.output)
