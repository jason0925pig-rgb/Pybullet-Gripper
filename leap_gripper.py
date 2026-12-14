"""Collect LEAP/cylinder trials with the existing measured-pose data contract."""

import argparse
import runpy
from pathlib import Path

import numpy as np
import pybullet as p


ROOT = Path(__file__).resolve().parent
PR2Hand = runpy.run_path(str(ROOT / "version1_gripper"))["PR2Hand"]


class LeapHand(PR2Hand):
    """Use the LEAP motion from main with the shared collection and hold checks."""

    GRIPPER_NAME = "LEAP"
    OBJECT_URDF = str(ROOT / "grasp_cylinder.urdf")
    INITIAL_POSITION = [0, 0, 0.4]
    INITIAL_EULER = [0, 0, 0]
    CONSTRAINT_FORCE = 500
    APPROACH_STEPS = 240
    CLOSE_SECONDS = 2.0
    BOX_POS = np.array([0.0, 0.0, 0.04])
    R_MIN = 0.10
    R_MAX = 0.25
    LIFT_H = 0.15
    MIN_COS_T = 0.3
    TOOL_CENTER = np.array([0.035, -0.037, -0.085])
    JOINT_FORCE = 0.95
    OPEN_JOINT_POSITIONS = [0.0] * 16
    CLOSE_JOINT_POSITIONS = [
        0.0, 1.0, 1.0, 1.0,
        0.0, 1.0, 1.0, 1.0,
        0.0, 1.0, 1.0, 1.0,
        1.68, 0.43, 1.70, -0.94,
    ]

    def __init__(self, gui=True, seed=None):
        super().__init__(urdf_path=str(ROOT / "leap_hand/robot.urdf"), gui=gui, seed=seed)
        self.joint_indices = []

    def connect(self):
        if self.client_id is None:
            self.joint_indices = []
        super().connect()

    def reset_joints(self):
        if not self.joint_indices:
            index_by_name = {
                p.getJointInfo(self.gripper_id, index, physicsClientId=self.client_id)[1].decode(): index
                for index in range(self.num_joints)
            }
            self.joint_indices = [index_by_name[str(index)] for index in range(16)]
        for index, angle in zip(self.joint_indices, self.OPEN_JOINT_POSITIONS):
            p.resetJointState(self.gripper_id, index, angle, targetVelocity=0,
                              physicsClientId=self.client_id)

    def set_joints(self, positions):
        p.setJointMotorControlArray(
            self.gripper_id, self.joint_indices, p.POSITION_CONTROL,
            targetPositions=positions, forces=[self.JOINT_FORCE] * 16,
            physicsClientId=self.client_id,
        )

    def open_gripper(self):
        self.set_joints(self.OPEN_JOINT_POSITIONS)

    def grasp(self):
        self.set_joints(self.CLOSE_JOINT_POSITIONS)

    def sample_pose(self):
        """Sample an upper-shell approach with the palm facing the cylinder."""
        radius = self.rng.uniform(self.R_MIN ** 3, self.R_MAX ** 3) ** (1.0 / 3.0)
        phi = self.rng.uniform(0, 2 * np.pi)
        cos_theta = self.rng.uniform(self.MIN_COS_T, 1)
        sin_theta = np.sqrt(1 - cos_theta ** 2)
        normal = np.array([sin_theta * np.cos(phi), sin_theta * np.sin(phi), cos_theta])
        reference = [0, 0, 1] if abs(normal[2]) < 0.9 else [1, 0, 0]
        tangent = np.cross(reference, normal)
        tangent /= np.linalg.norm(tangent)
        spin = self.rng.uniform(-np.pi, np.pi)
        x_axis = np.cos(spin) * tangent + np.sin(spin) * np.cross(normal, tangent)
        rotation = np.column_stack([x_axis, np.cross(normal, x_axis), normal])
        roll = np.arctan2(rotation[2, 1], rotation[2, 2])
        pitch = np.arcsin(np.clip(-rotation[2, 0], -1, 1))
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        position = self.BOX_POS + radius * normal - rotation @ self.TOOL_CENTER
        return position, (yaw, roll, pitch)

    def grasp_target(self, pos, ori):
        rotation = np.asarray(p.getMatrixFromQuaternion(ori)).reshape(3, 3)
        return self.BOX_POS - rotation @ self.TOOL_CENTER

    def rejection_status(self, pos, ori):
        if self.is_overlapping(margin=0.005):
            return "rejected_initial_collision"
        try:
            self.reset_trial(self.grasp_target(pos, ori), ori)
            p.performCollisionDetection(physicsClientId=self.client_id)
            if p.getClosestPoints(self.gripper_id, self.plane_id, 0.0,
                                  physicsClientId=self.client_id):
                return "rejected_grasp_floor_collision"
        finally:
            self.reset_trial(pos, ori)
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", action="store_true", help="Run without a GUI window.")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="output/leap_cylinder_recheck")
    parser.add_argument("--max-attempts", type=int)
    args = parser.parse_args()
    hand = LeapHand(gui=not args.direct, seed=args.seed)
    data = hand.run_demo(args.samples, args.output, args.max_attempts)
    if len(data) != args.samples:
        parser.exit(1, "The attempt limit was reached before collecting the requested samples.\n")
