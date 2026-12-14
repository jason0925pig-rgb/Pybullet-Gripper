"""Compare fixed model configurations by five-fold CV on frozen training rows only."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from artifact_paths import ROOT, artifact_key, sha256
from inspect_dataset import FEATURE_COLUMNS
from ml_training import candidates, compare_candidates
from prepare_dataset import load_development


def run_search(dataset_dir, baseline_dir, output_dir, seed=42, model_family="all"):
    """Preserve the outer validation set; refit the CV choice on training rows only."""
    X, y, provenance, data_manifest, fingerprints = load_development(dataset_dir)
    baseline = Path(baseline_dir)
    baseline_manifest = baseline / "experiment.json"
    experiment = json.loads(baseline_manifest.read_text())
    split_path = baseline / "split_provenance.csv"
    if sha256(split_path) != experiment["output_hashes"]["split_provenance.csv"]:
        raise ValueError("The frozen baseline split has changed.")
    for name, digest in experiment["source_hashes"].items():
        if sha256(name) != digest or fingerprints.get(artifact_key(ROOT / name)) != digest:
            raise ValueError("The baseline was produced from different source artifacts.")
    split = pd.read_csv(split_path)
    if len(split) != len(provenance) or not split.split.isin(["training", "validation"]).all():
        raise ValueError("The outer split does not cover the prepared dataset.")
    pd.testing.assert_frame_equal(split[provenance.columns], provenance)
    np.testing.assert_array_equal(split.success, y)
    train_indices = np.flatnonzero(split.split.to_numpy() == "training")
    held_out_indices = np.flatnonzero(split.split.to_numpy() == "validation")
    if not len(train_indices) or not len(held_out_indices):
        raise ValueError("Both frozen partitions must be non-empty.")
    training_provenance = provenance.iloc[train_indices].reset_index(drop=True)
    if set(training_provenance.pose_group_id) & set(provenance.iloc[held_out_indices].pose_group_id):
        raise ValueError("Pose groups cross the frozen outer split.")
    # Never evaluate or predict the held-out rows during this search.
    train_X = X.iloc[train_indices].reset_index(drop=True)
    train_y = y.iloc[train_indices].reset_index(drop=True)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    scores, summary, assignment, predictions = compare_candidates(
        train_X, train_y, training_provenance, seed, model_family, pairing=data_manifest["pairing"])
    best_name = summary.iloc[0].candidate
    models = candidates(seed, model_family, pairing=data_manifest["pairing"])
    selected = clone(models[best_name])
    selected.fit(train_X, train_y)
    bundle = {"estimator": selected, "candidate": best_name,
              "feature_columns": FEATURE_COLUMNS, "pairing": data_manifest["pairing"],
              "feature_contract": "measured gripper-in-object base COM pose before closure; meters/radians",
              "role": "CV_selected_refit_on_frozen_training_only"}
    joblib.dump(bundle, output / "selected_training_model.joblib")
    reloaded = joblib.load(output / "selected_training_model.joblib")
    np.testing.assert_array_equal(selected.predict(train_X), reloaded["estimator"].predict(train_X))
    scores.to_csv(output / "fold_scores.csv", index=False)
    summary.to_csv(output / "cv_summary.csv", index=False)
    assignment.to_csv(output / "fold_provenance.csv", index=False)
    predictions.to_csv(output / "cv_predictions.csv", index=False)
    fingerprints[artifact_key(baseline_manifest)] = sha256(baseline_manifest)
    fingerprints[artifact_key(split_path)] = experiment["output_hashes"]["split_provenance.csv"]
    if any(sha256(path) != digest for path, digest in fingerprints.items()):
        raise ValueError("An input artifact changed during search.")
    metadata = {"search_seed": seed, "folds": 5, "training_rows": len(train_X),
                "excluded_outer_validation_rows": len(held_out_indices),
                "outer_validation_evaluated": False, "independent_test_performed": False,
                "selection_rule": "highest mean CV accuracy; exact ties use fixed declaration order",
                "model_family": model_family,
                "candidate_order": list(models), "selected_candidate": best_name,
                "selected_mean_cv_accuracy": float(summary.iloc[0].mean_accuracy),
                "std_definition": "population standard deviation of five fold accuracies, ddof=0",
                "warning": "selection CV score is not an unbiased final performance estimate",
                "refit_scope": "original training partition only; not all 240 rows",
                "save_reload_predictions_verified": True, "pairing": data_manifest["pairing"],
                "source_hashes": fingerprints, "script_sha256": sha256(__file__),
                "packages": experiment["packages"],
                "output_hashes": {str(p.relative_to(output)): sha256(p)
                                  for p in output.iterdir() if p.is_file()}}
    (output / "search_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(summary.to_string(index=False))
    print(f"\nCV-selected candidate: {best_name}; refit on {len(train_X)} training rows only.")
    print(f"Outer validation rows excluded from search: {len(held_out_indices)}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "output/dev_pr2_cube_v1_balanced240")
    parser.add_argument("--baseline", type=Path, default=ROOT / "output/baseline_pr2_cube_v1_seed42")
    parser.add_argument("--output", type=Path, default=ROOT / "output/cv_pr2_cube_v1_seed42")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--family", choices=["all", "logistic_regression", "decision_tree", "random_forest"],
                        default="all", help="'all' preserves the original six-model comparison")
    args = parser.parse_args()
    run_search(args.dataset, args.baseline, args.output, args.seed, args.family)
