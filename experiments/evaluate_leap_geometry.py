"""Compare measured pre-closure clearances with the existing LEAP pose inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pybullet as p

from artifact_paths import ROOT, sha256
from .evaluate_leap_angles import CV_SEED, DEVELOPMENT, compare_encodings, load_training, write_json
from leap_gripper import LeapHand
from inspect_dataset import FEATURE_COLUMNS
from ml_training import candidates


CLEARANCE_LINKS = {
    "index_clearance_m": "fingertip",
    "middle_clearance_m": "fingertip_2",
    "ring_clearance_m": "fingertip_3",
    "thumb_clearance_m": "thumb_fingertip",
    "palm_clearance_m": "palm_lower",
}


def measure_clearances(hand):
    """Read signed collision-surface distances at the current open-hand pose."""
    client = hand.client_id
    link_indices = {p.getBodyInfo(hand.gripper_id, physicsClientId=client)[0].decode(): -1}
    for index in range(hand.num_joints):
        info = p.getJointInfo(hand.gripper_id, index, physicsClientId=client)
        link_indices[info[12].decode()] = index
    distances = {}
    for feature, link in CLEARANCE_LINKS.items():
        points = p.getClosestPoints(
            hand.gripper_id, hand.box_id, 0.5,
            linkIndexA=link_indices[link], linkIndexB=-1, physicsClientId=client,
        )
        if not points:
            raise ValueError(f"No cylinder clearance reported for {link}.")
        distances[feature] = min(float(point[8]) for point in points)
    if not np.isfinite(list(distances.values())).all():
        raise ValueError("Non-finite cylinder clearances.")
    return distances


def replay_clearances(development, training_rows):
    """Replay frozen candidates and record clearances only for training rows."""
    cohort = json.loads((development / "cohort_manifest.json").read_text())
    measured = []
    for run in cohort["runs"]:
        run_id = run["run_id"]
        ids = set(training_rows.loc[training_rows.run_id.eq(run_id), "attempt_id"])
        folder = (ROOT / run["manifest"]).parent
        audit = pd.read_csv(folder / "attempts.csv")
        config = json.loads((folder / "config.json").read_text())
        hand = LeapHand(gui=False, seed=config["seed"])
        try:
            hand.connect()
            for saved in audit.to_dict("records"):
                pos, (yaw, roll, pitch) = hand.sample_pose()
                ori = p.getQuaternionFromEuler([roll, pitch, yaw])
                expected_command = [saved[f"planned_approach_{axis}"] for axis in "xyz"]
                expected_command += [saved[f"planned_{angle}"] for angle in ("roll", "pitch", "yaw")]
                np.testing.assert_allclose([*pos, roll, pitch, yaw], expected_command,
                                           rtol=0, atol=1e-12)
                hand.reset_trial(pos, ori)
                rejection = hand.rejection_status(pos, ori)
                if (rejection or "completed") != saved["run_status"]:
                    raise ValueError(f"Replay changed candidate status: {run_id}/{saved['attempt_id']}")
                if rejection:
                    continue
                clearance = {}

                def observe(_):
                    clearance.update(measure_clearances(hand))

                callback = observe if saved["attempt_id"] in ids else None
                result = hand.run_trial(pos, ori, on_pose_measured=callback)
                np.testing.assert_allclose([result[field] for field in FEATURE_COLUMNS],
                                           [saved[field] for field in FEATURE_COLUMNS],
                                           rtol=0, atol=1e-9)
                reason = saved["failure_reason"] if pd.notna(saved["failure_reason"]) else ""
                if result["success"] != saved["success"] or result["failure_reason"] != reason:
                    raise ValueError(f"Replay changed outcome: {run_id}/{saved['attempt_id']}")
                if callback is not None:
                    measured.append({"run_id": run_id, "attempt_id": saved["attempt_id"],
                                     **clearance})
        finally:
            hand.disconnect()
        print(f"Verified {run_id}; measured {len(ids)} training poses.", flush=True)
    keys = ["run_id", "attempt_id"]
    aligned = training_rows[keys].merge(pd.DataFrame(measured), on=keys, how="left",
                                        validate="one_to_one")
    if not np.isfinite(aligned[list(CLEARANCE_LINKS)].to_numpy()).all():
        raise ValueError("Missing measured geometry for a training row.")
    return aligned


def run(output, development=DEVELOPMENT):
    if output.exists():
        raise FileExistsError(output)
    X, y, rows, hashes = load_training(development)
    geometry = replay_clearances(development, rows)
    augmented = X.join(geometry[list(CLEARANCE_LINKS)])
    # The raw forest considers sqrt(6) = 2 features at a split. Hold that
    # number fixed after adding features to isolate the input comparison.
    forest = candidates(CV_SEED, "random_forest")["forest_depth_3"].set_params(max_features=2)
    frames, predictions = [], []
    for name, features in [("raw_pose", X), ("pose_plus_clearance", augmented)]:
        scores, held = compare_encodings(features, y, rows, {name: forest})
        frames.append(scores)
        predictions.append(held)
    scores = pd.concat(frames, ignore_index=True)
    held = pd.concat(predictions, ignore_index=True)
    means = scores.groupby(["protocol", "encoding"]).agg(
        mean_accuracy=("accuracy", "mean"),
        slip_predictions=("slip_rows", "sum"),
        slip_false_positives=("slip_false_positives", "sum"),
        other_false_positives=("fp", "sum"),
        true_positives=("tp", "sum"),
        false_negatives=("fn", "sum"),
    )
    means["other_false_positives"] -= means["slip_false_positives"]
    pose_keys = ["protocol", "repeat", "fold", "dataset_row_number", "run_id", "attempt_id"]
    raw = held.loc[held.encoding.eq("raw_pose")].reset_index(drop=True)
    enhanced = held.loc[held.encoding.eq("pose_plus_clearance")].reset_index(drop=True)
    pd.testing.assert_frame_equal(raw[pose_keys + ["actual"]], enhanced[pose_keys + ["actual"]])
    paired = raw.drop(columns=["encoding", "prediction"]).assign(
        raw_prediction=raw.prediction, geometry_prediction=enhanced.prediction)
    if any(sha256(path) != digest for path, digest in hashes.items()):
        raise ValueError("A frozen experiment artifact changed.")
    output.mkdir(parents=True, exist_ok=False)
    geometry.insert(0, "dataset_row_number", rows.dataset_row_number)
    geometry.to_csv(output / "preclosure_clearances.csv", index=False)
    scores.to_csv(output / "fold_scores.csv", index=False)
    paired.to_csv(output / "paired_predictions.csv", index=False)
    means.to_csv(output / "comparison.csv")
    write_json(output / "manifest.json", {
        "role": "training_only_geometry_ablation", "training_rows": len(X), "cv_seed": CV_SEED,
        "pairing": "LEAP/grasp_cylinder", "clearance_links": CLEARANCE_LINKS,
        "max_features_per_split": 2, "max_radius_m": 0.5,
        "source_hashes": hashes,
        "output_hashes": {path.name: sha256(path) for path in sorted(output.glob("*.csv"))},
    })
    print(means.to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.output)
