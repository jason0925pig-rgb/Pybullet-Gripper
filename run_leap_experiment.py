"""Collect, train and independently test LEAP with the current cylinder asset."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from artifact_paths import ROOT, artifact_key, sha256
from evaluate_selected import evaluate_selected
from leap_gripper import LeapHand
from prepare_dataset import prepare_dataset
from run_independent_test import run_test
from train_baseline import run_experiment
from tune_models import run_search


PAIRING = "LEAP/grasp_cylinder"
DEVELOPMENT_SEEDS = (2001, 2002)
SAMPLES_PER_BATCH = 250
TEST_SEED = 9201


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def register_cohort(output, asset_hashes):
    """Record batch hashes and map completed trials back to training rows."""
    runs, tables = [], []
    for seed in DEVELOPMENT_SEEDS:
        batch = output / f"batch_{seed}"
        config = json.loads((batch / "config.json").read_text())
        audit = pd.read_csv(batch / "attempts.csv")
        completed = audit.loc[audit.run_status.eq("completed")]
        if (
            config["seed"] != seed
            or len(completed) != SAMPLES_PER_BATCH
            or audit.run_status.eq("error").any()
            or not completed.gripper.eq("LEAP").all()
            or not completed.object.eq("grasp_cylinder").all()
        ):
            raise ValueError(f"Incomplete or incompatible LEAP batch: {batch}")
        run_id = f"dev_leap_cylinder_v1_seed{seed}"
        provenance = pd.DataFrame({
            "run_id": run_id, "attempt_id": completed.attempt_id.to_numpy(),
            "training_row_number": np.arange(1, len(completed) + 1),
        })
        provenance.to_csv(batch / "provenance.csv", index=False)
        manifest = batch / "collection_manifest.json"
        write_json(manifest, {
            "run_id": run_id, "pairing": PAIRING, "completed_trials": len(completed),
            "collector_sha256": asset_hashes["leap_gripper.py"],
            "hashes": {name: sha256(batch / name) for name in
                       ["config.json", "grasps.csv", "attempts.csv", "provenance.csv"]},
        })
        runs.append({
            "run_id": run_id, "manifest": artifact_key(manifest),
            "manifest_sha256": sha256(manifest),
        })
        tables.append(completed)
    labels = pd.concat(tables, ignore_index=True).success
    manifest = output / "cohort_manifest.json"
    write_json(manifest, {
        "pairing": PAIRING, "runs": runs, "completed_trials": len(labels),
        "class_counts": {str(int(k)): int(v) for k, v in labels.value_counts().items()},
        "asset_hashes": asset_hashes,
    })
    return manifest


def run_experiment_for_leap(output, reuse_raw=False):
    output = Path(output).resolve()
    # Reuse mode registers pre-collected batches without overwriting an experiment.
    if reuse_raw:
        if (output / "cohort_manifest.json").exists():
            raise FileExistsError("The LEAP cohort has already been registered.")
    else:
        output.mkdir(parents=True, exist_ok=False)
    asset_paths = [ROOT / name for name in
                   ["leap_gripper.py", "version1_gripper", "grasp_cylinder.urdf"]]
    asset_paths.extend(sorted((ROOT / "leap_hand").glob("*")))
    asset_hashes = {artifact_key(path): sha256(path) for path in asset_paths if path.is_file()}
    if not reuse_raw:
        for seed in DEVELOPMENT_SEEDS:
            hand = LeapHand(gui=False, seed=seed)
            hand.run_demo(SAMPLES_PER_BATCH, output / f"batch_{seed}", max_attempts=2500)
    cohort = register_cohort(output, asset_hashes)
    dataset, baseline = output / "balanced", output / "baseline"
    prepare_dataset(cohort, dataset, per_class=120)
    run_experiment(dataset, baseline)
    searches = [
        (output / "cv_linear_tree", "all"),
        (output / "cv_forest", "random_forest"),
    ]
    best_scores = []
    for directory, family in searches:
        summary = run_search(dataset, baseline, directory, model_family=family)
        best_scores.append(float(summary.iloc[0].mean_accuracy))
    # Select on training CV only. Ties retain the original linear/tree search.
    best_search = searches[int(best_scores[1] > best_scores[0])][0]
    write_json(output / "selection.json", {
        "pairing": PAIRING, "selection_rule": "highest training-only mean CV accuracy",
        "search": artifact_key(best_search), "cv_mean_accuracy": best_scores,
        "test_seed": TEST_SEED, "test_samples": 30,
    })
    evaluate_selected(dataset, baseline, best_search, output / "validation")
    run_test(output / "independent", samples=30, seed=TEST_SEED, max_attempts=600,
             search_dir=best_search, cohort_manifest=cohort)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse-raw", action="store_true")
    args = parser.parse_args()
    run_experiment_for_leap(args.output, args.reuse_raw)
