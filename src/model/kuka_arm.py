"""KUKA iiwa 7-DOF arm integration with flush flange mounting and 4-base reachability."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pybullet as p

from src.model.grippers import BaseGripper
from src.utils.transforms import (
    matrix_to_pose,
    pose_to_matrix,
    quaternion_angle_distance,
    quat_to_matrix,
)


@dataclass(frozen=True)
class ArmBaseCandidate:
    """One fixed candidate mounting position/yaw for the KUKA iiwa base."""

    index: int
    position: tuple[float, float, float]
    yaw: float

    @property
    def orientation(self) -> list[float]:
        return list(p.getQuaternionFromEuler([0.0, 0.0, self.yaw]))


# Four symmetric bases around the object at radius 0.60 m facing the object center.
DEFAULT_BASE_CANDIDATES: tuple[ArmBaseCandidate, ...] = (
    ArmBaseCandidate(index=0, position=(-0.60, 0.0, 0.0), yaw=0.0),
    ArmBaseCandidate(index=1, position=(0.60, 0.0, 0.0), yaw=math.pi),
    ArmBaseCandidate(index=2, position=(0.0, -0.60, 0.0), yaw=math.pi / 2.0),
    ArmBaseCandidate(index=3, position=(0.0, 0.60, 0.0), yaw=-math.pi / 2.0),
)


class KukaArmRig:
    """Manages a 7-DOF KUKA iiwa arm rigidly bolted to a BaseGripper."""

    FLANGE_LINK_NAME = "lbr_iiwa_link_7"
    HOME_JOINTS = (0.0, 0.45, 0.0, -1.35, 0.0, 1.15, 0.0)

    def __init__(
        self,
        gripper: BaseGripper,
        base_candidates: tuple[ArmBaseCandidate, ...] = DEFAULT_BASE_CANDIDATES,
    ) -> None:
        self.gripper = gripper
        self.base_candidates = base_candidates
        self.arm_id: int | None = None
        self.gripper_id: int | None = None
        self.flange_link_index: int = 6
        self.movable_joints: list[int] = []
        self.lower_limits: list[float] = []
        self.upper_limits: list[float] = []
        self.joint_ranges: list[float] = []
        self.weld_constraint_id: int | None = None
        self.active_base_index: int = 0
        self.t_flange_to_gripper: np.ndarray = np.eye(4, dtype=np.float64)

    def load(self, client_id: int, base_index: int = 0) -> None:
        """Load the KUKA iiwa arm and bolt the gripper flush onto its flange."""
        candidate = self.base_candidates[base_index]
        self.active_base_index = candidate.index

        self.arm_id = p.loadURDF(
            "kuka_iiwa/model.urdf",
            list(candidate.position),
            candidate.orientation,
            useFixedBase=True,
            physicsClientId=client_id,
        )
        self.flange_link_index = self._find_flange_link(client_id)
        self.movable_joints = []
        self.lower_limits = []
        self.upper_limits = []
        self.joint_ranges = []
        for j in range(p.getNumJoints(self.arm_id, physicsClientId=client_id)):
            info = p.getJointInfo(self.arm_id, j, physicsClientId=client_id)
            if info[2] != p.JOINT_FIXED:
                self.movable_joints.append(j)
                lo, hi = float(info[8]), float(info[9])
                if hi <= lo:
                    lo, hi = -math.pi, math.pi
                self.lower_limits.append(lo)
                self.upper_limits.append(hi)
                self.joint_ranges.append(hi - lo)
        self.reset_arm_home(client_id)

        # Compute exact relative transform T_flange_to_gripper from gripper spec
        mount_quat = p.getQuaternionFromEuler(list(self.gripper.spec.flange_mount_euler))
        self.t_flange_to_gripper = pose_to_matrix(self.gripper.spec.flange_mount_pos, mount_quat)

        flange_pos, flange_quat = self.flange_pose(client_id)
        t_world_flange = pose_to_matrix(flange_pos, flange_quat)
        grip_pos, grip_quat = matrix_to_pose(t_world_flange @ self.t_flange_to_gripper)

        self.gripper_id = self.gripper.load(grip_pos.tolist(), grip_quat, client_id)
        self._weld_gripper_to_flange(client_id, mount_quat)
        self._disable_arm_gripper_collision(client_id)

    def _find_flange_link(self, client_id: int) -> int:
        assert self.arm_id is not None
        num_joints = p.getNumJoints(self.arm_id, physicsClientId=client_id)
        for idx in range(num_joints):
            info = p.getJointInfo(self.arm_id, idx, physicsClientId=client_id)
            if info[12].decode("utf-8") == self.FLANGE_LINK_NAME:
                return idx
        return num_joints - 1

    def _weld_gripper_to_flange(self, client_id: int, mount_quat: tuple[float, ...]) -> None:
        assert self.arm_id is not None and self.gripper_id is not None
        # PyBullet fixed constraint parentFramePosition is relative to parent link COM frame.
        parent_com = np.array(
            p.getDynamicsInfo(self.arm_id, self.flange_link_index, physicsClientId=client_id)[3],
            dtype=np.float64,
        )
        # Child link -1 (base frame) has its COM offset reported at index -1.
        child_com = np.array(
            p.getDynamicsInfo(self.gripper_id, -1, physicsClientId=client_id)[3],
            dtype=np.float64,
        )
        parent_frame_pos = (np.array(self.gripper.spec.flange_mount_pos, dtype=np.float64) - parent_com).tolist()
        child_frame_pos = (-child_com).tolist()

        self.weld_constraint_id = p.createConstraint(
            parentBodyUniqueId=self.arm_id,
            parentLinkIndex=self.flange_link_index,
            childBodyUniqueId=self.gripper_id,
            childLinkIndex=-1,
            jointType=p.JOINT_FIXED,
            jointAxis=[0.0, 0.0, 0.0],
            parentFramePosition=parent_frame_pos,
            childFramePosition=child_frame_pos,
            parentFrameOrientation=list(mount_quat),
            childFrameOrientation=[0.0, 0.0, 0.0, 1.0],
            physicsClientId=client_id,
        )
        p.changeConstraint(self.weld_constraint_id, maxForce=2500.0, physicsClientId=client_id)

    def _disable_arm_gripper_collision(self, client_id: int) -> None:
        assert self.arm_id is not None and self.gripper_id is not None
        bit_arm = 1 << 2
        bit_grip = 1 << 3
        all_bits = 0x7FFFFFFF
        for link in range(-1, p.getNumJoints(self.arm_id, physicsClientId=client_id)):
            p.setCollisionFilterGroupMask(
                self.arm_id, link, bit_arm, all_bits & ~bit_grip, physicsClientId=client_id
            )
        for link in range(-1, p.getNumJoints(self.gripper_id, physicsClientId=client_id)):
            p.setCollisionFilterGroupMask(
                self.gripper_id, link, bit_grip, all_bits & ~bit_arm, physicsClientId=client_id
            )

    def flange_pose(self, client_id: int) -> tuple[list[float], list[float]]:
        assert self.arm_id is not None
        state = p.getLinkState(self.arm_id, self.flange_link_index, physicsClientId=client_id)
        return list(state[4]), list(state[5])

    def gripper_pose(self, client_id: int) -> tuple[list[float], list[float]]:
        assert self.gripper_id is not None
        pos, quat = p.getBasePositionAndOrientation(self.gripper_id, physicsClientId=client_id)
        return list(pos), list(quat)

    def reset_arm_home(self, client_id: int) -> None:
        assert self.arm_id is not None
        for j, q in zip(self.movable_joints, self.HOME_JOINTS):
            p.resetJointState(self.arm_id, j, q, targetVelocity=0.0, physicsClientId=client_id)

    def set_base_candidate(self, base_index: int, client_id: int) -> None:
        """Relocate the fixed KUKA base to candidate `base_index` and sync gripper pose."""
        assert self.arm_id is not None and self.gripper_id is not None
        candidate = self.base_candidates[base_index]
        self.active_base_index = candidate.index

        p.resetBasePositionAndOrientation(
            self.arm_id,
            list(candidate.position),
            candidate.orientation,
            physicsClientId=client_id,
        )
        self.reset_arm_home(client_id)
        self.sync_gripper_to_flange(client_id)

    def sync_gripper_to_flange(self, client_id: int) -> None:
        """Snap gripper body to match current KUKA flange + relative mount transform."""
        assert self.gripper_id is not None
        flange_pos, flange_quat = self.flange_pose(client_id)
        t_world_flange = pose_to_matrix(flange_pos, flange_quat)
        grip_pos, grip_quat = matrix_to_pose(t_world_flange @ self.t_flange_to_gripper)
        p.resetBasePositionAndOrientation(
            self.gripper_id, grip_pos.tolist(), grip_quat, physicsClientId=client_id
        )
        p.resetBaseVelocity(self.gripper_id, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], physicsClientId=client_id)
        self.gripper.reset_open(client_id)

    def solve_ik_for_gripper(
        self,
        gripper_pos: np.ndarray | list[float],
        gripper_quat: list[float],
        client_id: int,
    ) -> tuple[list[float], np.ndarray, list[float]]:
        """Solve KUKA joint angles so the attached gripper reaches `(gripper_pos, gripper_quat)`."""
        assert self.arm_id is not None
        t_world_grip = pose_to_matrix(gripper_pos, gripper_quat)
        t_world_flange = t_world_grip @ np.linalg.inv(self.t_flange_to_gripper)
        flange_target_pos, flange_target_quat = matrix_to_pose(t_world_flange)

        joints = p.calculateInverseKinematics(
            self.arm_id,
            self.flange_link_index,
            flange_target_pos.tolist(),
            flange_target_quat,
            lowerLimits=self.lower_limits,
            upperLimits=self.upper_limits,
            jointRanges=self.joint_ranges,
            restPoses=list(self.HOME_JOINTS),
            maxNumIterations=300,
            residualThreshold=1e-5,
            physicsClientId=client_id,
        )
        return list(joints[: len(self.movable_joints)]), flange_target_pos, flange_target_quat

    def apply_joint_positions_instant(self, joint_angles: list[float], client_id: int) -> None:
        """Reset arm joints to solved IK posture and snap attached gripper coaxially."""
        assert self.arm_id is not None
        for j, q in zip(self.movable_joints, joint_angles):
            p.resetJointState(self.arm_id, j, q, targetVelocity=0.0, physicsClientId=client_id)
        self.sync_gripper_to_flange(client_id)

    def drive_to_gripper_pose(
        self,
        gripper_pos: np.ndarray | list[float],
        gripper_quat: list[float],
        client_id: int,
        steps: int,
        sleep_dt: float = 0.0,
        force: float = 400.0,
        keep_open: bool | None = None,
        step_callback=None,
    ) -> None:
        """Command KUKA joints via position control toward the target gripper pose."""
        assert self.arm_id is not None
        joint_targets, _, _ = self.solve_ik_for_gripper(gripper_pos, gripper_quat, client_id)
        p.setJointMotorControlArray(
            self.arm_id,
            self.movable_joints,
            p.POSITION_CONTROL,
            targetPositions=joint_targets,
            forces=[force] * len(self.movable_joints),
            positionGains=[0.4] * len(self.movable_joints),
            physicsClientId=client_id,
        )
        for _ in range(steps):
            if keep_open is True:
                self.gripper.open_fingers(client_id)
            elif keep_open is False:
                self.gripper.close_fingers(client_id)
            p.stepSimulation(physicsClientId=client_id)
            if step_callback is not None:
                step_callback()
            if sleep_dt > 0.0:
                import time

                time.sleep(sleep_dt)

    def hold_current_joints(
        self,
        steps: int,
        client_id: int,
        sleep_dt: float = 0.0,
        force: float = 400.0,
        keep_open: bool | None = None,
    ) -> None:
        """Hold current KUKA joint targets while stepping simulation."""
        assert self.arm_id is not None
        current_q = [
            p.getJointState(self.arm_id, j, physicsClientId=client_id)[0]
            for j in self.movable_joints
        ]
        p.setJointMotorControlArray(
            self.arm_id,
            self.movable_joints,
            p.POSITION_CONTROL,
            targetPositions=current_q,
            forces=[force] * len(self.movable_joints),
            physicsClientId=client_id,
        )
        for _ in range(steps):
            if keep_open is True:
                self.gripper.open_fingers(client_id)
            elif keep_open is False:
                self.gripper.close_fingers(client_id)
            p.stepSimulation(physicsClientId=client_id)
            if sleep_dt > 0.0:
                import time

                time.sleep(sleep_dt)

    def _moving_arm_hits_floor(self, plane_id: int, margin: float, client_id: int) -> bool:
        """Check whether moving arm links (index >= 1, excluding base pedestal) hit floor."""
        assert self.arm_id is not None
        contacts = p.getClosestPoints(self.arm_id, plane_id, margin, physicsClientId=client_id)
        return any(pt[3] >= 1 for pt in contacts)

    def check_pose_reachable(
        self,
        base_index: int,
        approach_pos: np.ndarray,
        grasp_pos: np.ndarray,
        gripper_quat: list[float],
        plane_id: int,
        object_id: int,
        client_id: int,
        pos_tol: float = 0.015,
        ori_tol: float = 0.12,
    ) -> tuple[bool, float, str]:
        """Verify whether `base_index` can reach approach & grasp poses collision-free."""
        assert self.arm_id is not None and self.gripper_id is not None
        self.set_base_candidate(base_index, client_id)

        # 1. Check approach pose IK + clearance against floor and object
        q_app, flange_app_tgt, flange_app_q = self.solve_ik_for_gripper(approach_pos, gripper_quat, client_id)
        self.apply_joint_positions_instant(q_app, client_id)
        flange_app_act, flange_app_act_q = self.flange_pose(client_id)
        app_pos_err = float(np.linalg.norm(np.array(flange_app_act) - flange_app_tgt))
        app_ori_err = quaternion_angle_distance(flange_app_act_q, flange_app_q)
        if app_pos_err > pos_tol or app_ori_err > ori_tol:
            return False, app_pos_err, "approach_ik_unreachable"

        p.performCollisionDetection(physicsClientId=client_id)
        if self._moving_arm_hits_floor(plane_id, 0.002, client_id):
            return False, app_pos_err, "arm_floor_collision"
        if p.getClosestPoints(self.gripper_id, plane_id, 0.002, physicsClientId=client_id):
            return False, app_pos_err, "gripper_floor_collision"
        if p.getClosestPoints(self.gripper_id, object_id, 0.003, physicsClientId=client_id):
            return False, app_pos_err, "initial_object_collision"
        if p.getClosestPoints(self.arm_id, object_id, 0.003, physicsClientId=client_id):
            return False, app_pos_err, "arm_object_collision"

        # 2. Check grasp pose IK + floor clearance (arm must not hit floor)
        q_grasp, flange_grasp_tgt, flange_grasp_q = self.solve_ik_for_gripper(grasp_pos, gripper_quat, client_id)
        self.apply_joint_positions_instant(q_grasp, client_id)
        flange_grasp_act, flange_grasp_act_q = self.flange_pose(client_id)
        grasp_pos_err = float(np.linalg.norm(np.array(flange_grasp_act) - flange_grasp_tgt))
        grasp_ori_err = quaternion_angle_distance(flange_grasp_act_q, flange_grasp_q)
        if grasp_pos_err > pos_tol or grasp_ori_err > ori_tol:
            return False, grasp_pos_err, "grasp_ik_unreachable"

        p.performCollisionDetection(physicsClientId=client_id)
        if self._moving_arm_hits_floor(plane_id, 0.001, client_id):
            return False, grasp_pos_err, "grasp_arm_floor_collision"
        if p.getClosestPoints(self.gripper_id, plane_id, 0.0, physicsClientId=client_id):
            return False, grasp_pos_err, "grasp_gripper_floor_collision"

        total_err = app_pos_err + grasp_pos_err
        return True, total_err, ""

    def select_best_base(
        self,
        approach_pos: np.ndarray,
        grasp_pos: np.ndarray,
        gripper_quat: list[float],
        plane_id: int,
        object_id: int,
        client_id: int,
    ) -> tuple[int | None, str]:
        """Evaluate the 4 candidate fixed arm bases and pick the best reachable one."""
        # Prefer bases whose XY direction aligns with the approach vector (same side as approach)
        ranked = sorted(
            self.base_candidates,
            key=lambda c: float(
                np.dot(np.array(c.position[:2]), np.array(approach_pos[:2]))
            ),
            reverse=True,
        )
        best_idx: int | None = None
        best_err = float("inf")
        last_reason = "no_reachable_base"
        for cand in ranked:
            ok, err, reason = self.check_pose_reachable(
                cand.index,
                approach_pos,
                grasp_pos,
                gripper_quat,
                plane_id,
                object_id,
                client_id,
            )
            if ok and err < best_err:
                best_err = err
                best_idx = cand.index
            elif reason:
                last_reason = reason
        return best_idx, ("" if best_idx is not None else last_reason)
