"""Compare all GUI classifiers on paired, independently simulated grasps."""

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from ml_api import (
    OUTPUT, RUNS, _prepare_batch, _register_batch, list_models, train_model,
)
from ml_training import evaluate, make_split
from prepare_dataset import load_development
from run_independent_test import load_frozen_model, run_test


DEFAULT_PAIRS = ("pr2", "leap")


def benchmark(dataset, seed, folder):
    source = OUTPUT / dataset
    folder.mkdir(parents=True, exist_ok=True)
    cohort = source / "cohort_manifest.json"
    X, y, provenance, manifest, _ = load_development(source / "balanced")
    _, held = make_split(y, provenance)
    split_path = source / "baseline/split_provenance.csv"
    if (source / "baseline").exists():
        split = pd.read_csv(split_path)
        if set(held) != set(split.index[split.split.eq("validation")]):
            raise ValueError("Validation partition differs from the original split.")
    else:
        split = provenance.assign(success=y)
        split["split"] = "training"
        split.loc[held, "split"] = "validation"
        split.to_csv(folder / "split.csv", index=False)
    runs = []
    models = []
    for option in list_models(manifest["pairing"]):
        model_id = option["model_id"]
        result = train_model(f"{dataset}/balanced", model_id)
        directory = folder / model_id
        shutil.copytree(RUNS / result["model_run_id"], directory)
        bundle, _ = load_frozen_model(directory, manifest["pairing"], cohort_manifest=cohort)
        scores = evaluate(y.iloc[held], bundle["estimator"].predict(X.iloc[held]))
        if scores["accuracy"] != result["validation_accuracy"]:
            raise ValueError("Validation score changed after reload.")
        runs.append({**result, **{f"validation_{k}": v for k, v in scores.items()}})
        models.append(directory)
    trials, summary = run_test(folder / "independent", samples=100, seed=seed,
                               max_attempts=2000, search_dir=models[0],
                               comparison_dirs=models[1:], cohort_manifest=cohort)
    if summary["exact_measured_feature_overlap_with_development_cohort"]:
        raise ValueError("Test poses overlap development data.")
    for row in runs:
        scores = summary["metrics_by_candidate"][row["candidate"]]
        row.update(test_seed=seed, actual_successes=int(trials.success.sum()),
                   **{f"test_{k}": v for k, v in scores.items()})
    return runs


def benchmark_current(output, pair=None):
    """Collect fresh versioned batches or finish a previously collected raw pair."""
    from leap_gripper import LeapHand
    from pr2_gripper import PR2Hand
    from wsg_gripper_v2 import WSGHand

    selected = DEFAULT_PAIRS if pair is None else (pair,)
    results = []
    for name, hand, count, seed in [
        ("pr2", PR2Hand, 500, 14201),
        ("leap", LeapHand, 2600, 51001),
        ("wsg", WSGHand, 700, 14202),
    ]:
        if name not in selected:
            continue
        raw = output / f"{name}_raw"
        if not raw.exists():
            hand(gui=False, seed=seed).run_demo(count, raw)
        config = json.loads((raw / "config.json").read_text())
        if config.get("seed") != seed or config.get("n_samples") != count:
            raise ValueError(f"Unexpected collection seed or sample count in {raw}.")
        source = output / name
        source.mkdir()
        cohort = _register_batch(raw, source)
        expected = f"{hand.GRIPPER_NAME}/{Path(hand.OBJECT_URDF).stem}"
        if json.loads(cohort.read_text())["pairing"] != expected:
            raise ValueError(f"Expected {expected} in {raw}.")
        _prepare_batch(cohort, source / "balanced")
        dataset = source.relative_to(OUTPUT).as_posix()
        results.extend(benchmark(dataset, seed + 10, source))
    return results


def print_summary(results: pd.DataFrame) -> None:
    """Report prediction accuracy and the shared physical outcomes separately."""
    columns = {
        "candidate": "Selected model",
        "cv_accuracy": "5-fold CV",
        "validation_accuracy": "Validation",
        "test_accuracy": "Test",
    }
    formats = {label: "{:.2%}".format for key, label in columns.items() if key != "candidate"}
    for pairing, group in results.groupby("pairing", sort=False):
        first = group.iloc[0]
        total = sum(first[key] for key in ("test_tn", "test_fp", "test_fn", "test_tp"))
        successes = first["actual_successes"]
        print(f"\n{pairing} | Prediction accuracy")
        print(f"Training: {first['training_rows']} | Validation: {first['validation_rows']} "
              f"| Independent test: {total} | Seed: {first['test_seed']}")
        table = group[list(columns)].rename(columns=columns)
        print(table.to_string(index=False, formatters=formats))
        print(f"Physical grasp success: {successes}/{total} ({successes / total:.2%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--current", action="store_true",
                        help="Collect fresh data instead of using the bundled datasets")
    parser.add_argument(
        "--pair", choices=("pr2", "leap", "wsg"),
        help="Default: PR2 and LEAP. Select wsg explicitly for the archived pairing.",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if args.current and not output.is_relative_to(OUTPUT):
        parser.error("--current requires a fresh directory under output/")
    output.mkdir(parents=True)
    if args.current:
        results = benchmark_current(output, args.pair)
    else:
        results = []
        selected = DEFAULT_PAIRS if args.pair is None else (args.pair,)
        for name, dataset, seed in [
            ("pr2", "integration_v1/pr2", 14211),
            ("leap", "integration_v2/leap", 51011),
            ("wsg", "wsg50_cylinder_v1", 14022),
        ]:
            if name not in selected:
                continue
            results.extend(benchmark(dataset, seed, output / name))
    comparison = pd.DataFrame(results)
    csv_path = output / "comparison.csv"
    comparison.to_csv(csv_path, index=False)
    print_summary(comparison)
    print(f"\nFull results: {csv_path}")
