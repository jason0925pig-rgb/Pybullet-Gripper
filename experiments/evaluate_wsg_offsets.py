"""Compare per-axis target offsets without changing the production WSG sampler."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pybullet as p

from ml_api import list_models
from inspect_dataset import FEATURE_COLUMNS
from ml_training import candidates, compare_candidates, evaluate, make_split
from wsg_gripper import WSGHand


class OffsetHand(WSGHand):
    """Use the same offset for collision screening and execution."""

    def grasp_target(self, pos, ori):
        return super().grasp_target(pos, ori) + self.offset


def collect(mm, seed, models=None):
    hand = OffsetHand(seed=seed)
    # Separate stream keeps approach samples identical across offset settings.
    rng = np.random.default_rng(seed + 100000)
    rows = []
    counts = [0, 0]
    try:
        hand.connect()
        for attempt in range(1, 20001):
            hand.offset = rng.uniform(-1, 1, 3) * mm / 1000
            pos, (yaw, roll, pitch) = hand.sample_pose()
            ori = p.getQuaternionFromEuler([roll, pitch, yaw])
            hand.reset_trial(pos, ori)
            if hand.rejection_status(pos, ori):
                continue
            predictions = {}

            def predict(features):
                pose = pd.DataFrame([features], columns=FEATURE_COLUMNS)
                for name, model in models.items():
                    predictions[name] = int(model.predict(pose)[0])

            row = hand.run_trial(pos, ori, on_pose_measured=predict if models else None)
            row.update(predictions)
            row.update(zip(["dx", "dy", "dz"], hand.offset))
            row.update(attempt=attempt, seed=seed)
            rows.append(row)
            counts[int(row["success"])] += 1
            if models and len(rows) == 100:
                break
            if not models and len(rows) >= 500 and min(counts) >= 120:
                break
        else:
            raise RuntimeError(f"Insufficient valid grasps at {mm} mm: {counts}")
    finally:
        hand.disconnect()
    return pd.DataFrame(rows)


def run(setting):
    output, mm = setting
    folder = output / f"{mm}mm"
    folder.mkdir()
    raw = collect(mm, 14101)
    raw.to_csv(folder / "collection.csv", index=False)
    data = raw.groupby("success").sample(n=120, random_state=42).sort_index().reset_index(drop=True)
    X, y = data[FEATURE_COLUMNS], data.success
    if X.duplicated().any():
        raise ValueError("Duplicate development pose")
    provenance = pd.DataFrame({"pose_group_id": data.attempt})
    train, held = map(np.sort, make_split(y, provenance))
    data["split"] = "training"
    data.loc[held, "split"] = "validation"
    data.to_csv(folder / "split.csv", index=False)
    models = {}
    results = []
    for option in list_models():
        family = option["model_id"]
        config = dict(model_family=family, pairing="WSG-50/grasp_cylinder")
        _, ranking, _, _ = compare_candidates(
            X.iloc[train], y.iloc[train], provenance.iloc[train], **config)
        best = ranking.iloc[0]
        model = candidates(**config)[best.candidate].fit(X.iloc[train], y.iloc[train])
        models[family] = model
        results.append(dict(offset_mm=mm, model=family, candidate=best.candidate,
                            cv=best.mean_accuracy, validation=model.score(X.iloc[held], y.iloc[held])))
    test = collect(mm, 14102, models)
    if len(test.merge(raw, on=FEATURE_COLUMNS)) or test.duplicated(FEATURE_COLUMNS).any():
        raise ValueError("Repeated test pose")
    test.to_csv(folder / "test.csv", index=False)
    for row in results:
        row.update(actual_successes=test.success.sum(),
                   **evaluate(test.success, test[row["model"]]))
    print(mm, len(raw), test.success.sum(), flush=True)
    return pd.DataFrame(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        table = pd.concat(pool.map(run, [(output, mm) for mm in (0, 5, 10, 15)]))
    table.to_csv(output / "comparison.csv", index=False)
