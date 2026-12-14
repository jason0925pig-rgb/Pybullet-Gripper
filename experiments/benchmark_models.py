"""Compare all GUI classifiers on paired, independently simulated grasps."""

import argparse
import shutil
from pathlib import Path

import pandas as pd

from ml_api import OUTPUT, RUNS, _register_batch, list_models, train_model
from ml_training import evaluate, make_split
from prepare_dataset import load_development, prepare_dataset
from run_independent_test import load_frozen_model, run_test


def benchmark(dataset, seed, folder):
    source = OUTPUT / dataset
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
        split.to_csv(source / "split.csv", index=False)
    runs = []
    models = []
    for option in list_models():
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
    from pr2_gripper import PR2Hand
    from wsg_gripper_v2 import WSGHand

    results = []
    for name, hand, count, seed in [
        ("pr2", PR2Hand, 500, 14201), ("wsg", WSGHand, 700, 14202)
    ]:
        if pair is not None and name != pair:
            continue
        raw = output / f"{name}_raw"
        if not raw.exists():
            hand(gui=False, seed=seed).run_demo(count, raw)
        source = output / name
        source.mkdir()
        cohort = _register_batch(raw, source)
        prepare_dataset(cohort, source / "balanced", per_class=120)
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
    parser.add_argument("--current", action="store_true", help="Collect fresh data for the selected pairs")
    parser.add_argument(
        "--pair", choices=("pr2", "wsg"),
        help="Limit the benchmark to PR2/cube or WSG-50/cylinder (default: both)",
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
        for name, dataset, seed in [
            ("pr2", "pr2_cube_v2", 14021), ("wsg", "wsg50_cylinder_v1", 14022)
        ]:
            if args.pair is not None and name != args.pair:
                continue
            results.extend(benchmark(dataset, seed, output / dataset))
    comparison = pd.DataFrame(results)
    csv_path = output / "comparison.csv"
    comparison.to_csv(csv_path, index=False)
    print_summary(comparison)
    print(f"\nFull results: {csv_path}")
