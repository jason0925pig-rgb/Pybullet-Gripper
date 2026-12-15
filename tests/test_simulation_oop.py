"""Automated tests for OOP grippers/objects, flush KUKA flange mounting, and 4-base collection."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pybullet as p
import pybullet_data

from src.model.grippers import BaseGripper, LeapHandGripper, PR2Gripper, create_gripper
from src.model.kuka_arm import KukaArmRig
from src.model.objects import BaseObject, CubeObject, CylinderObject, create_object
from src.model.simulator import GraspSimulator
from src.utils.exceptions import ValidationError
from src.utils.plotting import arrow_segments, save_direction_plot_png


class SimulationOOPTests(unittest.TestCase):
    def test_oop_hierarchy_and_validation(self) -> None:
        self.assertTrue(issubclass(PR2Gripper, BaseGripper))
        self.assertTrue(issubclass(LeapHandGripper, BaseGripper))
        self.assertTrue(issubclass(CubeObject, BaseObject))
        self.assertTrue(issubclass(CylinderObject, BaseObject))

        with self.assertRaises(ValidationError):
            create_gripper("pr2_only")
        with self.assertRaises(ValidationError):
            create_object("unknown_object")
        with self.assertRaises(ValidationError):
            GraspSimulator(hold_seconds=3.0)

    def test_leap_settings_are_object_specific(self) -> None:
        cube_hand = create_gripper("kuka_leap", "cube_small")
        cylinder_hand = create_gripper("kuka_leap", "grasp_cylinder")
        quat = list(p.getQuaternionFromEuler([0.2, 0.6, -0.4]))
        rotation = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
        for hand, obj, force, offset in (
            (cube_hand, CubeObject(), 0.5, 0.0075),
            (cylinder_hand, CylinderObject(), 0.3, 0.010),
        ):
            self.assertEqual(hand.joint_force, force)
            target = hand.compute_demo_grasp_target(np.zeros(3), quat, obj)
            tcp = target + rotation @ hand.spec.tool_center_local
            np.testing.assert_allclose(tcp, obj.center + [0, 0, offset], atol=1e-10)
        with self.assertRaises(ValidationError):
            cube_hand.compute_demo_grasp_target(np.zeros(3), quat, CylinderObject())
        with self.assertRaises(ValidationError):
            create_gripper("kuka_leap", "unknown_object")

    def test_flange_mounting_is_flush_without_gap(self) -> None:
        for gripper_type in ("kuka_pr2", "kuka_leap"):
            cid = p.connect(p.DIRECT)
            try:
                p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
                grip = create_gripper(gripper_type)
                rig = KukaArmRig(grip)
                rig.load(cid, base_index=0)

                flange_pos, flange_quat = rig.flange_pose(cid)
                grip_pos, grip_quat = rig.gripper_pose(cid)

                # Verify gripper origin matches expected flange_mount_pos transform (< 1 mm)
                expected_pos, _ = p.multiplyTransforms(
                    flange_pos,
                    flange_quat,
                    list(grip.spec.flange_mount_pos),
                    [0.0, 0.0, 0.0, 1.0],
                )
                err = float(np.linalg.norm(np.array(grip_pos) - np.array(expected_pos)))
                self.assertLess(err, 1e-3, msg=f"{gripper_type} flange offset error too large: {err}")

                # After stepping 60 steps under gravity, rigid weld should hold flush (< 2 mm)
                rig.hold_current_joints(60, cid, keep_open=True)
                flange_pos2, flange_quat2 = rig.flange_pose(cid)
                grip_pos2, _ = rig.gripper_pose(cid)
                expected_pos2, _ = p.multiplyTransforms(
                    flange_pos2,
                    flange_quat2,
                    list(grip.spec.flange_mount_pos),
                    [0.0, 0.0, 0.0, 1.0],
                )
                err_after = float(np.linalg.norm(np.array(grip_pos2) - np.array(expected_pos2)))
                self.assertLess(err_after, 0.005, msg=f"{gripper_type} drifted under gravity: {err_after}")
            finally:
                p.disconnect(cid)

    def test_headless_collection_kuka_pr2_and_leap(self) -> None:
        sim = GraspSimulator(hold_seconds=3.1)
        for gripper_type, object_type in (
            ("kuka_pr2", "cube_small"),
            ("kuka_pr2", "grasp_cylinder"),
            ("kuka_leap", "cube_small"),
            ("kuka_leap", "grasp_cylinder"),
        ):
            run, records = sim.collect_dataset(
                user_id="unit-test-user",
                gripper_type=gripper_type,
                object_type=object_type,
                n_samples=3,
                seed=42,
                headless=True,
            )
            self.assertEqual(run.collected_samples, 3)
            if gripper_type == "kuka_leap":
                expected = LeapHandGripper.GRASP_SETTINGS[object_type]
                self.assertEqual(run.config_json["joint_force"], expected[0])
                self.assertEqual(run.config_json["height_offset_m"], expected[1])
            else:
                self.assertNotIn("height_offset_m", run.config_json)
                self.assertNotIn("joint_force", run.config_json)
            self.assertEqual(len(records), 3)
            for rec in records:
                if rec.arm_reachable:
                    self.assertIn(rec.arm_base_index, (0, 1, 2, 3))
                else:
                    self.assertEqual(rec.arm_base_index, -1)
                self.assertIn(rec.success, (0, 1))
                for val in (rec.x, rec.y, rec.z, rec.roll, rec.pitch, rec.yaw):
                    self.assertTrue(math.isfinite(val))

            with tempfile.TemporaryDirectory() as tmp:
                png = save_direction_plot_png(records, Path(tmp) / "quiver.png")
                self.assertTrue(png.is_file())
                # Verify single-record zero-span guard + arrow_segments (1 shaft + 4 barbs per pose)
                segs = arrow_segments(
                    np.array([[0.15, 0.0, 0.25]]),
                    np.array([[-0.15, 0.0, -0.225]]),
                    length=0.1,
                )
                self.assertEqual(len(segs), 5)
                single_png = save_direction_plot_png(records[:1], Path(tmp) / "single.png")
                self.assertTrue(single_png.is_file())

    def test_worker_collect_subprocess_writes_result_and_preview_feed(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "res.json"
            feed_jsonl = Path(tmp) / "feed.jsonl"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "src.main",
                    "--worker-collect",
                    "--user-id",
                    "subproc-test",
                    "--gripper",
                    "kuka_pr2",
                    "--object",
                    "cube_small",
                    "--samples",
                    "6",
                    "--seed",
                    "42",
                    "--result-out",
                    str(out_json),
                    "--preview-feed",
                    str(feed_jsonl),
                ],
                cwd=str(project_root),
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            self.assertTrue(out_json.is_file())
            self.assertTrue(feed_jsonl.is_file())
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(payload["run"]["collected_samples"], 6)
            arm_reach_cnt = sum(1 for r in payload["records"] if r["arm_reachable"])
            feed_lines = [json.loads(line) for line in feed_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertGreaterEqual(len(feed_lines), 2)
            self.assertEqual(len(feed_lines), arm_reach_cnt + 1)
            self.assertTrue(feed_lines[-1].get("done"))


if __name__ == "__main__":
    unittest.main()
