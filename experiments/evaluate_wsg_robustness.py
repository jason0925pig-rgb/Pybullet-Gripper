"""Replay paired WSG-50 trials with one physical parameter varied at a time."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pybullet as p

from artifact_paths import ROOT, sha256
from prepare_dataset import load_cohort
from run_independent_test import FEATURE_COLUMNS, load_frozen_model
from wsg_gripper import WSGHand

SOURCE = ROOT / "output/wsg50_cylinder_v1"
COHORT = SOURCE / "cohort_manifest.json"
SEED = 9301
COUNT = 100


def simulate(setting):
    force, mass = setting
    bundle, hashes = load_frozen_model(
        SOURCE / "cv_forest", "WSG-50/grasp_cylinder", cohort_manifest=COHORT)
    model = bundle["estimator"]
    hand = WSGHand(seed=SEED)
    hand.JOINT_FORCE = force
    records = []
    try:
        hand.connect()
        cid = hand.client_id
        initial = p.getDynamicsInfo(hand.box_id, -1, physicsClientId=cid)
        # At fixed dimensions, the inertia tensor scales linearly with mass.
        inertia = np.asarray(initial[2]) * (mass / initial[0])
        if mass != initial[0]:
            p.changeDynamics(hand.box_id, -1, mass=mass, localInertiaDiagonal=inertia.tolist(),
                             physicsClientId=cid)
        actual = p.getDynamicsInfo(hand.box_id, -1, physicsClientId=cid)
        np.testing.assert_allclose([actual[0], *actual[2]], [mass, *inertia])
        for attempt in range(1, 2001):
            pos, (yaw, roll, pitch) = hand.sample_pose()
            ori = p.getQuaternionFromEuler([roll, pitch, yaw])
            hand.reset_trial(pos, ori)
            if hand.rejection_status(pos, ori):
                continue
            predictions = []

            def predict(features):
                predictions.append(int(model.predict(pd.DataFrame([features], columns=FEATURE_COLUMNS))[0]))

            record = hand.run_trial(pos, ori, on_pose_measured=predict)
            prediction, = predictions
            records.append(dict(record, attempt_id=attempt, prediction=prediction,
                                force_n=force, mass_kg=mass, seed=SEED))
            if len(records) == COUNT:
                break
    finally:
        hand.disconnect()
    if len(records) != COUNT or any(sha256(k) != v for k, v in hashes.items()):
        raise RuntimeError("Incomplete trials or modified model artifacts.")
    return pd.DataFrame(records)


def run(output):
    if output.exists():
        raise FileExistsError(output)
    source, _, _ = load_cohort(COHORT)
    settings = [(1.5, .144)]
    settings.extend((force, .144) for force in (1.2, 1.35, 1.65, 1.8))
    settings.extend((1.5, mass) for mass in (.1152, .1296, .1584, .1728))
    with ProcessPoolExecutor(max_workers=3) as pool:
        groups = list(pool.map(simulate, settings))
    base = groups[0]
    summary = []
    for rows in groups:
        pd.testing.assert_series_equal(base.attempt_id, rows.attempt_id)
        if len(rows.merge(source, on=FEATURE_COLUMNS)):
            raise ValueError("Development pose repeated.")
        delta = (rows[FEATURE_COLUMNS] - base[FEATURE_COLUMNS]).abs()
        summary.append(dict(force_n=rows.force_n.iloc[0], mass_kg=rows.mass_kg.iloc[0],
                            successes=rows.success.sum(), correct=rows.prediction.eq(rows.success).sum(),
                            fp=(rows.prediction > rows.success).sum(),
                            fn=(rows.prediction < rows.success).sum(),
                            changed_labels=rows.success.ne(base.success).sum(),
                            changed_predictions=rows.prediction.ne(base.prediction).sum(),
                            max_position_delta_m=delta.iloc[:, :3].max().max(),
                            max_angle_delta_rad=delta.iloc[:, 3:].max().max()))
    output.mkdir(parents=True)
    pd.concat(groups).to_csv(output / "trials.csv", index=False)
    table = pd.DataFrame(summary)
    table.to_csv(output / "comparison.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
