"""Compare PR2 endpoint distances and angle filters on shared candidate streams."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pybullet as p
from sklearn.model_selection import train_test_split

from run_independent_test import FEATURE_COLUMNS, PR2CuboidHand, PR2Hand
from train_pose_pipeline import make_pose_pipeline

TRAIN_SEED = 10431
TEST_SEED = 10432
CONFIRM_SEED = 10433


def simulate(task, model=None):
    shape, radius, seed, count = task
    hand_type = PR2Hand if shape == "cube" else PR2CuboidHand
    hand = hand_type(gui=False, seed=seed, endpoint_m=radius)
    records = []
    try:
        hand.connect()
        for attempt in range(count):
            pos, (yaw, roll, pitch) = hand.sample_pose()
            ori = p.getQuaternionFromEuler([roll, pitch, yaw])
            hand.reset_trial(pos, ori)
            if hand.rejection_status(pos, ori):
                continue
            if model is not None:
                prediction = []

                def predict(features):
                    pose = pd.DataFrame([features], columns=FEATURE_COLUMNS)
                    prediction.append(int(model.predict(pose)[0]))

                record = hand.run_trial(pos, ori, on_pose_measured=predict)
                predicted, = prediction
                record.update(attempt_id=attempt + 1, seed=seed,
                              object_name=Path(hand.OBJECT_URDF).stem,
                              endpoint_m=radius, prediction=predicted)
                records.append(record)
                if len(records) == 100:
                    break
                continue
            record = hand.run_trial(pos, ori)
            record.update(attempt=attempt, seed=seed, endpoint_m=radius,
                          object_name=Path(hand.OBJECT_URDF).stem,
                          restricted=bool(pitch >= np.deg2rad(20) and abs(np.sin(roll)) <= 0.67))
            records.append(record)
    finally:
        hand.disconnect()
    print(hand_type.__name__, radius, seed, len(records), flush=True)
    return pd.DataFrame(records)


def compare(data, output):
    confirmations = []
    scores = []
    predictions = []
    for (name, radius), group in data.groupby(["object_name", "endpoint_m"]):
        for restricted in (False, True):
            subset = group[group.restricted] if restricted else group
            dev = subset[subset.seed == TRAIN_SEED]
            test = subset[subset.seed == TEST_SEED].head(100)
            row = dict(object_name=name, endpoint_m=radius, restricted=restricted,
                       valid=len(dev), grasp_rate=dev.success.mean(), test_count=len(test))
            scores.append(row)
            if min(dev.success.value_counts().reindex([0, 1], fill_value=0)) < 120 or len(test) < 100:
                continue
            balanced = dev.groupby("success").sample(n=120, random_state=20261124)
            train, held = train_test_split(balanced, stratify=balanced.success,
                                           random_state=42, test_size=0.2)
            if len(test.merge(balanced, on=FEATURE_COLUMNS)):
                raise ValueError("Repeated test pose.")
            model = make_pose_pipeline().fit(train[FEATURE_COLUMNS], train.success)
            if not restricted and radius in (0.32, 0.33):
                shape = "cube" if name == "cube_small" else "cuboid"
                fresh = simulate((shape, radius, CONFIRM_SEED, 1000), model)
                if len(fresh) != 100 or len(fresh.merge(group, on=FEATURE_COLUMNS)):
                    raise ValueError("Incomplete or overlapping confirmation sample.")
                if confirmations:
                    pd.testing.assert_series_equal(fresh.attempt_id, confirmations[0].attempt_id)
                confirmations.append(fresh)
            predicted = model.predict(test[FEATURE_COLUMNS])
            predictions.append(test.assign(restricted_policy=restricted, prediction=predicted))
            row.update(validation=model.score(held[FEATURE_COLUMNS], held.success),
                       correct=int((predicted == test.success).sum()),
                       positives=int(test.success.sum()),
                       fp=int((predicted > test.success).sum()),
                       fn=int((predicted < test.success).sum()))
    if len(confirmations) != 4:
        raise ValueError("All four confirmation conditions are required.")
    confirmed = pd.concat(confirmations).sort_values(
        ["object_name", "endpoint_m", "attempt_id"], ascending=[True, False, True])
    confirmed.to_csv(output / f"confirmation_seed{CONFIRM_SEED}.csv", index=False)
    table = pd.DataFrame(scores)
    table.to_csv(output / "comparison.csv", index=False)
    pd.concat(predictions).to_csv(output / "predictions.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    out.mkdir(parents=True)
    tasks = [(hand, radius, seed, count)
             for seed, count in [(TRAIN_SEED, 1100), (TEST_SEED, 400)]
             for hand in ("cube", "cuboid") for radius in (.33, .32, .34)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        data = pd.concat(pool.map(simulate, tasks), ignore_index=True)
    data.to_csv(out / "trials.csv", index=False)
    compare(data, out)
