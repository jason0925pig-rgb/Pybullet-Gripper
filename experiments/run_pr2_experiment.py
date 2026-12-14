"""Compare the four frozen PR2 model configurations on a cube or rectangular block."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from artifact_paths import ROOT, artifact_key, sha256
from inspect_dataset import FEATURE_COLUMNS
from ml_training import candidates, evaluate
from prepare_dataset import load_development, prepare_dataset
from run_independent_test import PR2CuboidHand, PR2Hand, run_test
from train_baseline import run_experiment
from train_pose_pipeline import make_pose_pipeline


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def collect(output, hand_class=PR2Hand):
    object_name = Path(hand_class.OBJECT_URDF).stem
    assets = ["version1_gripper", "pr2_gripper.py"]
    if hand_class is PR2CuboidHand:
        assets.append("pr2_cuboid.urdf")
    runs = []
    labels = []
    for seed in range(1001, 1011):
        folder = output / f"batch_{seed}"
        data = hand_class(gui=False, seed=seed).run_demo(100, folder)
        audit = pd.read_csv(folder / "attempts.csv")
        if len(data) != 100 or audit.run_status.eq("error").any():
            raise RuntimeError(f"Incomplete batch {seed}")
        run_id = f"{object_name}_{seed}"
        completed = audit.loc[audit.run_status.eq("completed"), ["attempt_id"]].copy()
        completed.insert(0, "run_id", run_id)
        completed["training_row_number"] = range(1, 101)
        completed.to_csv(folder / "provenance.csv", index=False)
        manifest = folder / "collection_manifest.json"
        save(manifest, {"run_id": run_id, "pairing": f"PR2/{object_name}", "completed_trials": 100,
                        "collector_sha256": sha256("pr2_gripper.py"),
                        "hashes": {p.name: sha256(p) for p in folder.iterdir() if p.is_file()}})
        runs.append({"run_id": run_id, "manifest": artifact_key(manifest),
                     "manifest_sha256": sha256(manifest)})
        labels.extend(data.success)
        if len(labels) >= 400 and min(sum(labels), len(labels) - sum(labels)) >= 120:
            break
    cohort = output / "cohort_manifest.json"
    save(cohort, {"pairing": f"PR2/{object_name}", "runs": runs, "completed_trials": len(labels),
                  "class_counts": {str(i): labels.count(i) for i in (0, 1)},
                  "asset_hashes": {n: sha256(n) for n in assets}})
    return cohort


def compare(output, cohort, test_seed=10434):
    pairing = json.loads(cohort.read_text())["pairing"]
    dataset = output / "balanced"
    prepare_dataset(cohort, dataset, per_class=120)
    baseline = output / "baseline"
    run_experiment(dataset, baseline)
    X, y, _, _, hashes = load_development(dataset)
    split = baseline / "split_provenance.csv"
    hashes[artifact_key(split)] = sha256(split)
    train = pd.read_csv(split).split.eq("training")
    models = {
        "logistic_C_10": candidates()["logistic_C_10"],
        "tree_depth_3": candidates()["tree_depth_3"],
        "forest_depth_2": candidates(model_family="random_forest")["forest_depth_2"],
        "sincos_forest_depth_2": make_pose_pipeline(),
    }
    validation = []
    folders = []
    for name, model in models.items():
        folder = output / name
        folder.mkdir()
        folders.append(folder)
        model.fit(X[train], y[train])
        validation.append({"model": name, **evaluate(y[~train], model.predict(X[~train]))})
        path = folder / "selected_training_model.joblib"
        representation = "sincos_inside_pipeline" if name.startswith("sincos") else "raw_euler"
        joblib.dump({"candidate": name, "estimator": model, "pairing": pairing,
                     "feature_columns": FEATURE_COLUMNS, "representation": representation}, path)
        save(folder / "search_manifest.json", {
            "selected_candidate": name, "source_hashes": hashes,
            "selection_rule": "fixed PR2 cube configuration",
            "dependency_code_hashes": {"compare_pose_features.py": sha256("compare_pose_features.py")},
            "output_hashes": {path.name: sha256(path)}})
    pd.DataFrame(validation).to_csv(output / "validation.csv", index=False)
    run_test(output / "independent", samples=100, seed=test_seed, max_attempts=2000,
             search_dir=folders[0], comparison_dirs=folders[1:], cohort_manifest=cohort)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output.resolve()
    output.mkdir(parents=True)
    compare(output, collect(output))
