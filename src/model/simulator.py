"""PyBullet grasping simulator combining demo_0 data collection with KUKA arm reachability."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np
import pybullet as p
import pybullet_data

from src.model.entities import GraspRecord, SimulationRun, new_uuid, utc_now_iso
from src.model.grippers import BaseGripper, create_gripper
from src.model.kuka_arm import KukaArmRig
from src.model.objects import BaseObject, create_object
from src.utils.exceptions import SimulationError, ValidationError
from src.utils.transforms import quaternion_angle_distance, relative_pose, relative_pose_rpy


ProgressCallback = Callable[[int, int, int, int, str], None]
CancelCheck = Callable[[], bool]
TrialCallback = Callable[[int, np.ndarray, np.ndarray, list[float], int], None]


class GraspSimulator:
    """Runs teammate demo_0 collection in DIRECT mode + KUKA 4-base reachability & 3D GUI preview."""

    DT = 1.0 / 240.0
    LIFT_STEPS = 480
    ARM_APPROACH_WP = 6
    ARM_APPROACH_STEPS_PER_WP = 30
    ARM_LIFT_WP = 8
    ARM_LIFT_STEPS_PER_WP = 30

    def __init__(
        self,
        hold_seconds: float = 3.1,
        min_lift: float = 0.10,
        slip_tolerance: float = 0.02,
        rotation_tolerance: float = 0.35,
    ) -> None:
        if hold_seconds <= 3.0:
            raise ValidationError("Coursework requires post-lift hold duration > 3.0 seconds.")
        self.hold_seconds = hold_seconds
        self.min_lift = min_lift
        self.slip_tolerance = slip_tolerance
        self.rotation_tolerance = rotation_tolerance

    @staticmethod
    def _connect(gui: bool) -> int:
        mode = p.GUI if gui else p.DIRECT
        cid = p.connect(mode)
        if cid < 0 and gui:
            cid = p.connect(p.DIRECT)
        if cid < 0:
            raise SimulationError("Unable to initialize PyBullet physics server.")
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=cid)
        p.setTimeStep(GraspSimulator.DT, physicsClientId=cid)
        p.setRealTimeSimulation(0, physicsClientId=cid)
        return cid

    @staticmethod
    def _disconnect(cid: int | None) -> None:
        if cid is not None and p.isConnected(cid):
            p.disconnect(cid)

    # ------------------------------------------------------------------
    # Standalone demo_0 Physics Helpers (exact teammate behavior)
    # ------------------------------------------------------------------
    def _demo_evaluate_hold(
        self,
        gripper: BaseGripper,
        obj: BaseObject,
        plane_id: int,
        initial_obj_z: float,
        client_id: int,
        sleep_dt: float,
        cancel_check: CancelCheck | None = None,
    ) -> tuple[int, str]:
        assert gripper.body_id is not None and obj.body_id is not None

        obj_pos_0, obj_quat_0 = p.getBasePositionAndOrientation(obj.body_id, physicsClientId=client_id)
        grip_pos_0, grip_quat_0 = p.getBasePositionAndOrientation(gripper.body_id, physicsClientId=client_id)
        ref_rel_pos, ref_rel_quat = relative_pose(grip_pos_0, grip_quat_0, obj_pos_0, obj_quat_0)

        failure = ""
        total_steps = math.ceil(self.hold_seconds / self.DT) + 1
        for idx in range(total_steps):
            if not p.isConnected(client_id):
                return 0, "viewer_closed"
            if cancel_check is not None and cancel_check():
                return 0, "preview_ended"
            if idx:
                gripper.close_fingers(client_id)
                p.stepSimulation(physicsClientId=client_id)
                if sleep_dt > 0.0:
                    time.sleep(sleep_dt)

            obj_pos, obj_quat = p.getBasePositionAndOrientation(obj.body_id, physicsClientId=client_id)
            grip_pos, grip_quat = p.getBasePositionAndOrientation(gripper.body_id, physicsClientId=client_id)
            rel_pos, rel_quat = relative_pose(grip_pos, grip_quat, obj_pos, obj_quat)
            slip = float(np.linalg.norm(np.array(rel_pos) - np.array(ref_rel_pos)))
            rotation = quaternion_angle_distance(rel_quat, ref_rel_quat)

            if obj_pos[2] - initial_obj_z < self.min_lift:
                failure = "insufficient_lift"
            elif p.getContactPoints(obj.body_id, plane_id, physicsClientId=client_id):
                failure = "floor_contact"
            elif not p.getContactPoints(gripper.body_id, obj.body_id, physicsClientId=client_id):
                failure = "lost_gripper_contact"
            elif slip > self.slip_tolerance or rotation > self.rotation_tolerance:
                failure = "excessive_slip"

            if failure:
                break

        return int(not failure), failure

    def _run_demo_trial(
        self,
        gripper: BaseGripper,
        obj: BaseObject,
        plane_id: int,
        constraint_id: int,
        approach_pos: np.ndarray,
        ori_quat: list[float],
        client_id: int,
        sleep_dt: float,
        pre_closure_callback: Callable[[tuple[float, float, float, float, float, float]], None] | None = None,
    ) -> tuple[tuple[float, float, float, float, float, float], np.ndarray, int, str]:
        assert gripper.body_id is not None and obj.body_id is not None

        def step_n(count: int) -> None:
            for _ in range(count):
                p.stepSimulation(physicsClientId=client_id)
                if sleep_dt > 0.0:
                    time.sleep(sleep_dt)

        # 1. Prepare 1.0s
        step_n(math.ceil(1.0 / self.DT))
        initial_obj_z = float(p.getBasePositionAndOrientation(obj.body_id, physicsClientId=client_id)[0][2])

        # 2. Approach linearly with fingers open
        start_pos = np.asarray(approach_pos, dtype=np.float64)
        grasp_pos = gripper.compute_demo_grasp_target(start_pos, ori_quat, obj)
        for target in np.linspace(start_pos, grasp_pos, gripper.spec.demo_approach_steps):
            gripper.open_fingers(client_id)
            p.changeConstraint(
                constraint_id,
                target.tolist(),
                jointChildFrameOrientation=ori_quat,
                maxForce=gripper.spec.demo_constraint_force,
                physicsClientId=client_id,
            )
            p.stepSimulation(physicsClientId=client_id)
            if sleep_dt > 0.0:
                time.sleep(sleep_dt)

        # 3. Settle 0.25s and measure relative pose BEFORE finger closure
        step_n(math.ceil(0.25 / self.DT))
        grip_pos, grip_quat = p.getBasePositionAndOrientation(gripper.body_id, physicsClientId=client_id)
        obj_pos, obj_quat = p.getBasePositionAndOrientation(obj.body_id, physicsClientId=client_id)
        rel_features = relative_pose_rpy(obj_pos, obj_quat, grip_pos, grip_quat)
        if pre_closure_callback is not None:
            pre_closure_callback(rel_features)

        # 4. Close fingers
        gripper.close_fingers(client_id)
        step_n(math.ceil(gripper.spec.close_seconds / self.DT))

        # 5. Lift vertically over 480 steps
        end_pos = grasp_pos + np.array([0.0, 0.0, gripper.spec.lift_height], dtype=np.float64)
        for target in np.linspace(grasp_pos, end_pos, self.LIFT_STEPS):
            gripper.close_fingers(client_id)
            p.changeConstraint(
                constraint_id,
                target.tolist(),
                jointChildFrameOrientation=ori_quat,
                maxForce=gripper.spec.demo_constraint_force,
                physicsClientId=client_id,
            )
            p.stepSimulation(physicsClientId=client_id)
            if sleep_dt > 0.0:
                time.sleep(sleep_dt)

        success, reason = self._demo_evaluate_hold(
            gripper, obj, plane_id, initial_obj_z, client_id, sleep_dt
        )
        return rel_features, grasp_pos, success, reason

    # ------------------------------------------------------------------
    # KUKA Arm Execution Helpers (for Live Preview & Reachable Replay)
    # ------------------------------------------------------------------
    @staticmethod
    def _drive_arm_waypoints(
        rig: KukaArmRig,
        start_pos: np.ndarray,
        end_pos: np.ndarray,
        quat: list[float],
        waypoints: int,
        steps_per_wp: int,
        client_id: int,
        sleep_dt: float,
        keep_open: bool,
        cancel_check: CancelCheck | None = None,
    ) -> None:
        for idx in range(1, waypoints + 1):
            if not p.isConnected(client_id):
                return
            if cancel_check is not None and cancel_check():
                return
            alpha = idx / float(waypoints)
            pos = (1.0 - alpha) * start_pos + alpha * end_pos
            rig.drive_to_gripper_pose(
                pos,
                quat,
                client_id,
                steps=steps_per_wp,
                sleep_dt=sleep_dt,
                keep_open=keep_open,
            )

    def _execute_kuka_visual_trial(
        self,
        rig: KukaArmRig,
        obj: BaseObject,
        plane_id: int,
        base_index: int,
        approach_pos: np.ndarray,
        grasp_pos: np.ndarray,
        quat: list[float],
        client_id: int,
        sleep_dt: float,
        cancel_check: CancelCheck | None = None,
    ) -> tuple[int, str]:
        assert rig.gripper_id is not None and obj.body_id is not None

        obj.reset(client_id)
        rig.set_base_candidate(base_index, client_id)

        q_app, _, _ = rig.solve_ik_for_gripper(approach_pos, quat, client_id)
        rig.apply_joint_positions_instant(q_app, client_id)
        rig.hold_current_joints(24, client_id, sleep_dt=sleep_dt, keep_open=True)

        initial_obj_z = float(p.getBasePositionAndOrientation(obj.body_id, physicsClientId=client_id)[0][2])

        self._drive_arm_waypoints(
            rig,
            approach_pos,
            grasp_pos,
            quat,
            waypoints=self.ARM_APPROACH_WP,
            steps_per_wp=self.ARM_APPROACH_STEPS_PER_WP,
            client_id=client_id,
            sleep_dt=sleep_dt,
            keep_open=True,
            cancel_check=cancel_check,
        )
        if cancel_check is not None and cancel_check():
            return 0, "preview_ended"

        rig.hold_current_joints(36, client_id, sleep_dt=sleep_dt, keep_open=True)
        close_steps = int(round(rig.gripper.spec.close_seconds / self.DT))
        rig.hold_current_joints(close_steps, client_id, sleep_dt=sleep_dt, keep_open=False)
        if cancel_check is not None and cancel_check():
            return 0, "preview_ended"

        lift_target = grasp_pos + np.array([0.0, 0.0, rig.gripper.spec.lift_height], dtype=np.float64)
        self._drive_arm_waypoints(
            rig,
            grasp_pos,
            lift_target,
            quat,
            waypoints=self.ARM_LIFT_WP,
            steps_per_wp=self.ARM_LIFT_STEPS_PER_WP,
            client_id=client_id,
            sleep_dt=sleep_dt,
            keep_open=False,
            cancel_check=cancel_check,
        )
        return self._demo_evaluate_hold(
            rig.gripper,
            obj,
            plane_id,
            initial_obj_z,
            client_id,
            sleep_dt,
            cancel_check=cancel_check,
        )

    # ------------------------------------------------------------------
    # Public Collection, Live Preview, and Replay APIs
    # ------------------------------------------------------------------
    def collect_dataset(
        self,
        user_id: str,
        gripper_type: str,
        object_type: str,
        n_samples: int,
        seed: int | None = 42,
        headless: bool = True,
        max_attempts: int | None = None,
        progress_callback: ProgressCallback | None = None,
        cancel_check: CancelCheck | None = None,
        trial_callback: TrialCallback | None = None,
        on_pre_closure_features: Callable[[tuple[float, float, float, float, float, float]], None] | None = None,
    ) -> tuple[SimulationRun, list[GraspRecord]]:
        """Collect `n_samples` trials via teammate demo_0 logic and tag KUKA arm reachability."""
        if n_samples <= 0:
            raise ValidationError("Number of grasp samples must be greater than 0.")
        gripper: BaseGripper = create_gripper(gripper_type)
        obj: BaseObject = create_object(object_type)

        # Secondary gripper & object instances for parallel KUKA reachability check
        kuka_gripper: BaseGripper = create_gripper(gripper_type)
        kuka_obj: BaseObject = create_object(object_type)

        limit = max_attempts or max(n_samples * 20, 40)
        rng = np.random.default_rng(seed)
        run_id = new_uuid()
        sleep_dt = 0.0 if headless else self.DT

        records: list[GraspRecord] = []
        rejected_count = 0
        cid_demo: int | None = None
        cid_kuka: int | None = None

        try:
            # 1. Exact demo_0 standalone collector world
            cid_demo = self._connect(gui=not headless)
            if not headless:
                p.resetDebugVisualizerCamera(
                    cameraDistance=1.2,
                    cameraYaw=45.0,
                    cameraPitch=-30.0,
                    cameraTargetPosition=[0.0, 0.0, 0.3],
                    physicsClientId=cid_demo,
                )
            plane_demo = p.loadURDF("plane.urdf", physicsClientId=cid_demo)
            init_pos = list(gripper.spec.demo_init_pos)
            init_ori = list(p.getQuaternionFromEuler(list(gripper.spec.demo_init_euler)))
            grip_id = gripper.load(init_pos, init_ori, cid_demo)
            obj_id = obj.load(cid_demo)
            constraint_id = p.createConstraint(
                grip_id,
                -1,
                -1,
                -1,
                p.JOINT_FIXED,
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                init_pos,
                childFrameOrientation=init_ori,
                physicsClientId=cid_demo,
            )

            def reset_demo_trial(pos_arr: np.ndarray, ori_q: list[float]) -> None:
                p.changeConstraint(
                    constraint_id,
                    list(pos_arr),
                    jointChildFrameOrientation=ori_q,
                    maxForce=gripper.spec.demo_constraint_force,
                    physicsClientId=cid_demo,
                )
                p.resetBasePositionAndOrientation(grip_id, list(pos_arr), ori_q, physicsClientId=cid_demo)
                p.resetBaseVelocity(grip_id, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], physicsClientId=cid_demo)
                gripper.reset_open(cid_demo)
                gripper.open_fingers(cid_demo)
                obj.reset(cid_demo)

            # 2. Separate headless KUKA world used purely to check which trials fit in KUKA workspace
            cid_kuka = self._connect(gui=False)
            plane_kuka = p.loadURDF("plane.urdf", physicsClientId=cid_kuka)
            kuka_obj_id = kuka_obj.load(cid_kuka)
            rig = KukaArmRig(kuka_gripper)
            rig.load(cid_kuka, base_index=0)

            for attempt in range(1, limit + 1):
                if cancel_check is not None and cancel_check():
                    break
                if len(records) >= n_samples:
                    break

                pos, ori = gripper.sample_demo_pose(rng, obj)
                reset_demo_trial(pos, ori)
                rejection = gripper.demo_rejection_status(
                    plane_demo, obj_id, pos, ori, obj, reset_demo_trial, cid_demo
                )
                if rejection is not None:
                    rejected_count += 1
                    if progress_callback is not None:
                        progress_callback(
                            len(records),
                            n_samples,
                            sum(r.success for r in records),
                            rejected_count,
                            f"Attempt {attempt}: skipped ({rejection})",
                        )
                    continue

                rel_pose, grasp_pos, success, fail_reason = self._run_demo_trial(
                    gripper,
                    obj,
                    plane_demo,
                    constraint_id,
                    pos,
                    ori,
                    cid_demo,
                    sleep_dt,
                    pre_closure_callback=on_pre_closure_features,
                )

                # Check if this valid demo_0 pose lies within 4-base KUKA arm reach
                kuka_obj.reset(cid_kuka)
                base_idx, _ = rig.select_best_base(pos, grasp_pos, ori, plane_kuka, kuka_obj_id, cid_kuka)
                arm_reachable = base_idx is not None
                stored_base = int(base_idx) if base_idx is not None else -1

                app_euler = p.getEulerFromQuaternion(ori)
                rec = GraspRecord(
                    id=new_uuid(),
                    run_id=run_id,
                    user_id=user_id,
                    gripper_type=gripper.gripper_type,
                    object_type=obj.object_type,
                    arm_base_index=stored_base,
                    arm_reachable=arm_reachable,
                    x=rel_pose[0],
                    y=rel_pose[1],
                    z=rel_pose[2],
                    roll=rel_pose[3],
                    pitch=rel_pose[4],
                    yaw=rel_pose[5],
                    approach_x=float(pos[0]),
                    approach_y=float(pos[1]),
                    approach_z=float(pos[2]),
                    approach_roll=float(app_euler[0]),
                    approach_pitch=float(app_euler[1]),
                    approach_yaw=float(app_euler[2]),
                    success=success,
                    failure_reason=fail_reason,
                    created_at=utc_now_iso(),
                )
                records.append(rec)

                # Stream only arm-reachable poses to the live KUKA 3D GUI preview window
                if arm_reachable and trial_callback is not None and base_idx is not None:
                    trial_callback(base_idx, pos, grasp_pos, ori, success)

                if progress_callback is not None:
                    status_label = "SUCCESS" if success else f"FAIL ({fail_reason})"
                    arm_tag = f"KUKA base {stored_base}" if arm_reachable else "out of arm reach"
                    progress_callback(
                        len(records),
                        n_samples,
                        sum(r.success for r in records),
                        rejected_count,
                        f"Collected {len(records)}/{n_samples} ({arm_tag}): {status_label}",
                    )
        except p.error as exc:
            raise SimulationError(f"PyBullet simulation failed: {exc}") from exc
        finally:
            self._disconnect(cid_kuka)
            self._disconnect(cid_demo)

        arm_count = sum(1 for r in records if r.arm_reachable)
        run = SimulationRun(
            id=run_id,
            user_id=user_id,
            gripper_type=gripper.gripper_type,
            object_type=obj.object_type,
            requested_samples=n_samples,
            collected_samples=len(records),
            success_count=sum(r.success for r in records),
            rejected_count=rejected_count,
            seed=seed,
            headless=headless,
            config_json={
                "collector": "demo_0_compatible",
                "hold_seconds": self.hold_seconds,
                "min_lift": self.min_lift,
                "slip_tolerance": self.slip_tolerance,
                "rotation_tolerance": self.rotation_tolerance,
                "arm_reachable_count": arm_count,
                "num_candidate_arm_bases": 4,
                "feature_frame": "gripper base relative to object base before finger closure",
            },
            created_at=utc_now_iso(),
        )
        return run, records

    def evaluate_with_predictor(
        self,
        user_id: str,
        gripper_type: str,
        object_type: str,
        n_trials: int,
        seed: int,
        predict_fn: Callable[[tuple[float, float, float, float, float, float]], tuple[int, float]],
        progress_callback: ProgressCallback | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> list[dict[str, Any]]:
        """Run unseen PyBullet trials, calling predict_fn pre-closure before evaluating physical hold."""
        pre_closure_preds: list[tuple[int, float]] = []

        def on_features(features: tuple[float, float, float, float, float, float]) -> None:
            pre_closure_preds.append(predict_fn(features))

        _, records = self.collect_dataset(
            user_id=user_id,
            gripper_type=gripper_type,
            object_type=object_type,
            n_samples=n_trials,
            seed=seed,
            headless=True,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
            on_pre_closure_features=on_features,
        )
        trials: list[dict[str, Any]] = []
        for idx, (rec, (pred, prob)) in enumerate(zip(records, pre_closure_preds), start=1):
            trials.append(
                {
                    "trial_no": idx,
                    "attempt_id": rec.id,
                    "prediction": int(pred),
                    "probability": float(prob),
                    "actual_success": int(rec.success),
                    "correct": int(pred) == int(rec.success),
                    "failure_reason": rec.failure_reason or "stable_hold",
                    "arm_reachable": rec.arm_reachable,
                    "arm_base_index": rec.arm_base_index,
                    "x": rec.x,
                    "y": rec.y,
                    "z": rec.z,
                    "roll": rec.roll,
                    "pitch": rec.pitch,
                    "yaw": rec.yaw,
                }
            )
        return trials

    def replay_record(self, record: GraspRecord, auto_close_seconds: float = 1.5) -> tuple[int, str]:
        """Replay a saved grasp in a PyBullet GUI window (with KUKA arm if reachable)."""
        gripper = create_gripper(record.gripper_type)
        obj = create_object(record.object_type)
        cid: int | None = None
        try:
            cid = self._connect(gui=True)
            p.resetDebugVisualizerCamera(
                cameraDistance=1.05,
                cameraYaw=48.0,
                cameraPitch=-25.0,
                cameraTargetPosition=[0.0, 0.0, 0.16],
                physicsClientId=cid,
            )
            plane_id = p.loadURDF("plane.urdf", physicsClientId=cid)
            obj.load(cid)

            if any(abs(v) > 1e-6 for v in (record.approach_x, record.approach_y, record.approach_z)):
                approach_pos = np.array(
                    [record.approach_x, record.approach_y, record.approach_z], dtype=np.float64
                )
                ori_quat = list(
                    p.getQuaternionFromEuler(
                        [record.approach_roll, record.approach_pitch, record.approach_yaw]
                    )
                )
                grasp_pos = gripper.compute_demo_grasp_target(approach_pos, ori_quat, obj)
            else:
                obj_pos, obj_quat = obj.center.tolist(), [0.0, 0.0, 0.0, 1.0]
                rel_quat = list(p.getQuaternionFromEuler([record.roll, record.pitch, record.yaw]))
                gp, gq = p.multiplyTransforms(obj_pos, obj_quat, [record.x, record.y, record.z], rel_quat)
                grasp_pos = np.array(gp, dtype=np.float64)
                ori_quat = list(gq)
                approach_pos = grasp_pos + np.array([0.0, 0.0, 0.18], dtype=np.float64)

            if record.arm_reachable and record.arm_base_index >= 0:
                rig = KukaArmRig(gripper)
                rig.load(cid, base_index=record.arm_base_index)
                success, reason = self._execute_kuka_visual_trial(
                    rig,
                    obj,
                    plane_id,
                    record.arm_base_index,
                    approach_pos,
                    grasp_pos,
                    ori_quat,
                    cid,
                    sleep_dt=self.DT,
                )
            else:
                grip_id = gripper.load(approach_pos.tolist(), ori_quat, cid)
                constraint_id = p.createConstraint(
                    grip_id,
                    -1,
                    -1,
                    -1,
                    p.JOINT_FIXED,
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                    approach_pos.tolist(),
                    childFrameOrientation=ori_quat,
                    physicsClientId=cid,
                )
                _, _, success, reason = self._run_demo_trial(
                    gripper,
                    obj,
                    plane_id,
                    constraint_id,
                    approach_pos,
                    ori_quat,
                    cid,
                    sleep_dt=self.DT,
                )

            end_wait_steps = int(max(0.0, auto_close_seconds) / self.DT)
            for _ in range(end_wait_steps):
                if not p.isConnected(cid):
                    break
                p.stepSimulation(physicsClientId=cid)
                time.sleep(self.DT)
            return success, reason
        except p.error as exc:
            raise SimulationError(f"PyBullet replay failed: {exc}") from exc
        finally:
            self._disconnect(cid)

    def run_live_preview_loop(
        self,
        gripper_type: str,
        object_type: str,
        feed_path: Path,
    ) -> None:
        """Show a live PyBullet KUKA GUI preview of arm-reachable samples while collecting."""
        gripper = create_gripper(gripper_type)
        obj = create_object(object_type)
        feed = Path(feed_path)
        cid: int | None = None

        def is_feed_done() -> bool:
            if not feed.is_file():
                return False
            try:
                lines = feed.read_text(encoding="utf-8").splitlines()
            except OSError:
                return False
            for raw in reversed(lines):
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    item = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if item.get("done"):
                    return True
            return False

        try:
            cid = self._connect(gui=True)
            p.resetDebugVisualizerCamera(
                cameraDistance=1.10,
                cameraYaw=48.0,
                cameraPitch=-26.0,
                cameraTargetPosition=[0.0, 0.0, 0.16],
                physicsClientId=cid,
            )
            plane_id = p.loadURDF("plane.urdf", physicsClientId=cid)
            obj.load(cid)
            rig = KukaArmRig(gripper)
            rig.load(cid, base_index=0)

            seen_count = 0
            while p.isConnected(cid):
                if is_feed_done():
                    break

                trials: list[dict] = []
                if feed.is_file():
                    try:
                        for raw in feed.read_text(encoding="utf-8").splitlines():
                            raw = raw.strip()
                            if not raw:
                                continue
                            item = json.loads(raw)
                            if item.get("done"):
                                return
                            if "arm_base_index" in item and int(item["arm_base_index"]) >= 0:
                                trials.append(item)
                    except (OSError, json.JSONDecodeError):
                        pass

                if len(trials) > seen_count:
                    latest = trials[-1]
                    seen_count = len(trials)
                    self._execute_kuka_visual_trial(
                        rig,
                        obj,
                        plane_id,
                        int(latest["arm_base_index"]),
                        np.array(latest["approach_pos"], dtype=np.float64),
                        np.array(latest["grasp_pos"], dtype=np.float64),
                        list(latest["quat"]),
                        cid,
                        sleep_dt=self.DT,
                        cancel_check=is_feed_done,
                    )
                else:
                    p.stepSimulation(physicsClientId=cid)
                    time.sleep(1.0 / 60.0)
        except p.error:
            pass
        finally:
            self._disconnect(cid)
