"""OOP gripper/hand hierarchy for standalone grasp collection and KUKA arm mounting."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math

import numpy as np
import pybullet as p

from src.model.objects import BaseObject
from src.utils.config import LEAP_URDF_PATH
from src.utils.exceptions import ValidationError
from src.utils.transforms import quat_to_matrix


@dataclass(frozen=True)
class GripperSpec:
    """Immutable physical and mounting specification for an end-effector."""

    gripper_type: str
    display_name: str
    urdf_path: str
    approach_axis_local: str
    flange_mount_pos: tuple[float, float, float]
    flange_mount_euler: tuple[float, float, float]
    tool_center_local: tuple[float, float, float]
    demo_init_pos: tuple[float, float, float]
    demo_init_euler: tuple[float, float, float]
    demo_r_min: float
    demo_r_max: float
    demo_min_cos_t: float
    demo_constraint_force: float
    demo_approach_steps: int
    lift_height: float
    close_seconds: float
    lateral_friction: float = 1.0


class BaseGripper(ABC):
    """Abstract base class for robot end-effectors."""

    spec: GripperSpec

    def __init__(self) -> None:
        self.body_id: int | None = None
        self.num_joints: int = 0

    @property
    def gripper_type(self) -> str:
        return self.spec.gripper_type

    @property
    def display_name(self) -> str:
        return self.spec.display_name

    def load(self, pos: list[float], orn: list[float], client_id: int) -> int:
        """Load the gripper URDF at (pos, orn) and configure friction."""
        self.body_id = p.loadURDF(
            self.spec.urdf_path,
            pos,
            orn,
            useFixedBase=False,
            physicsClientId=client_id,
        )
        self.num_joints = p.getNumJoints(self.body_id, physicsClientId=client_id)
        for link_idx in range(-1, self.num_joints):
            p.changeDynamics(
                self.body_id,
                link_idx,
                lateralFriction=self.spec.lateral_friction,
                physicsClientId=client_id,
            )
        self._after_load(client_id)
        self.reset_open(client_id)
        return self.body_id

    def _after_load(self, client_id: int) -> None:
        """Optional hook for joint index discovery after URDF load."""

    @abstractmethod
    def reset_open(self, client_id: int) -> None:
        """Instantly reset finger joints to the open posture with zero velocity."""

    @abstractmethod
    def open_fingers(self, client_id: int) -> None:
        """Command finger motors to open."""

    @abstractmethod
    def close_fingers(self, client_id: int) -> None:
        """Command finger motors to close around the target object."""

    @abstractmethod
    def sample_demo_pose(
        self,
        rng: np.random.Generator,
        target_obj: BaseObject,
    ) -> tuple[np.ndarray, list[float]]:
        """Sample candidate approach pose for the gripper."""

    @abstractmethod
    def compute_demo_grasp_target(
        self,
        approach_pos: np.ndarray,
        ori_quat: list[float],
        target_obj: BaseObject,
    ) -> np.ndarray:
        """Return the final grasp target position for linear approach."""

    @abstractmethod
    def demo_rejection_status(
        self,
        plane_id: int,
        object_id: int,
        approach_pos: np.ndarray,
        ori_quat: list[float],
        target_obj: BaseObject,
        reset_fn,
        client_id: int,
    ) -> str | None:
        """Check initial floor and object overlap before running a trial."""


class PR2Gripper(BaseGripper):
    """PR2 parallel gripper with KUKA flange mount specification."""

    GRASP_JOINTS = (0, 2)
    OPEN_JOINT_POSITIONS = (0.550569, 0.0, 0.549657, 0.0)
    CLOSE_TARGET = 0.0
    OPEN_TARGET = 0.54
    JOINT_FORCE = 40.0

    spec = GripperSpec(
        gripper_type="kuka_pr2",
        display_name="KUKA iiwa + PR2 Gripper",
        urdf_path="pr2_gripper.urdf",
        approach_axis_local="+x",
        flange_mount_pos=(0.0, 0.0, 0.047),
        flange_mount_euler=(0.0, -math.pi / 2.0, 0.0),
        tool_center_local=(0.316, 0.0, 0.0),
        demo_init_pos=(0.0, 0.0, 0.6),
        demo_init_euler=(0.0, math.pi / 2.0, 0.0),
        demo_r_min=0.315,
        demo_r_max=0.60,
        demo_min_cos_t=0.0,
        demo_constraint_force=50.0,
        demo_approach_steps=200,
        lift_height=0.27,
        close_seconds=1.5,
    )

    def reset_open(self, client_id: int) -> None:
        if self.body_id is None:
            return
        for idx, pos in enumerate(self.OPEN_JOINT_POSITIONS):
            p.resetJointState(
                self.body_id,
                idx,
                pos,
                targetVelocity=0.0,
                physicsClientId=client_id,
            )

    def open_fingers(self, client_id: int) -> None:
        if self.body_id is None:
            return
        for joint in self.GRASP_JOINTS:
            p.setJointMotorControl2(
                self.body_id,
                joint,
                p.POSITION_CONTROL,
                targetPosition=self.OPEN_TARGET,
                maxVelocity=1.0,
                force=self.JOINT_FORCE,
                physicsClientId=client_id,
            )

    def close_fingers(self, client_id: int) -> None:
        if self.body_id is None:
            return
        for joint in self.GRASP_JOINTS:
            p.setJointMotorControl2(
                self.body_id,
                joint,
                p.POSITION_CONTROL,
                targetPosition=self.CLOSE_TARGET,
                maxVelocity=1.0,
                force=self.JOINT_FORCE,
                physicsClientId=client_id,
            )

    def sample_demo_pose(
        self,
        rng: np.random.Generator,
        target_obj: BaseObject,
    ) -> tuple[np.ndarray, list[float]]:
        r = float(rng.uniform(self.spec.demo_r_min ** 3, self.spec.demo_r_max ** 3) ** (1.0 / 3.0))
        phi = float(rng.uniform(0.0, 2.0 * math.pi))
        cos_t = float(rng.uniform(self.spec.demo_min_cos_t, 1.0))
        sin_t = math.sqrt(max(0.0, 1.0 - cos_t * cos_t))
        direction = np.array([sin_t * math.cos(phi), sin_t * math.sin(phi), cos_t], dtype=np.float64)
        pos = target_obj.center + r * direction
        d = -direction
        yaw = math.atan2(d[1], d[0])
        pitch = math.atan2(-d[2], math.hypot(d[0], d[1]))
        roll = float(rng.uniform(-math.pi, math.pi))
        ori_quat = list(p.getQuaternionFromEuler([roll, pitch, yaw]))
        return pos, ori_quat

    def compute_demo_grasp_target(
        self,
        approach_pos: np.ndarray,
        ori_quat: list[float],
        target_obj: BaseObject,
    ) -> np.ndarray:
        direction = np.asarray(approach_pos, dtype=np.float64) - target_obj.center
        norm = float(np.linalg.norm(direction)) or 1.0
        return target_obj.center + direction / norm * self.spec.demo_r_min

    def demo_rejection_status(
        self,
        plane_id: int,
        object_id: int,
        approach_pos: np.ndarray,
        ori_quat: list[float],
        target_obj: BaseObject,
        reset_fn,
        client_id: int,
    ) -> str | None:
        assert self.body_id is not None
        p.performCollisionDetection(physicsClientId=client_id)
        if (
            p.getClosestPoints(self.body_id, object_id, 0.01, physicsClientId=client_id)
            or p.getClosestPoints(self.body_id, plane_id, 0.0, physicsClientId=client_id)
        ):
            return "rejected_initial_collision"
        return None


class LeapHandGripper(BaseGripper):
    """16-DOF LEAP Hand with KUKA flange mount specification."""

    JOINT_NAMES = [str(i) for i in range(16)]
    OPEN_POSE = [0.0] * 16
    CLOSE_POSE = [
        0.0, 1.0, 1.0, 1.0,
        0.0, 1.0, 1.0, 1.0,
        0.0, 1.0, 1.0, 1.0,
        1.68, 0.43, 1.70, -0.94,
    ]
    # Motor torque limit (N m) and world-Z grasp offset (m).
    GRASP_SETTINGS = {
        "cube_small": (0.5, 0.0075),
        "grasp_cylinder": (0.3, 0.010),
    }

    spec = GripperSpec(
        gripper_type="kuka_leap",
        display_name="KUKA iiwa + LEAP Hand",
        urdf_path=str(LEAP_URDF_PATH),
        approach_axis_local="-z",
        flange_mount_pos=(0.048, -0.037, 0.063),
        flange_mount_euler=(math.pi, 0.0, 0.0),
        tool_center_local=(0.035, -0.037, -0.085),
        demo_init_pos=(0.0, 0.0, 0.4),
        demo_init_euler=(0.0, 0.0, 0.0),
        demo_r_min=0.10,
        demo_r_max=0.25,
        demo_min_cos_t=0.3,
        demo_constraint_force=500.0,
        demo_approach_steps=240,
        lift_height=0.15,
        close_seconds=2.0,
    )

    def __init__(self, object_type: str = "cube_small") -> None:
        super().__init__()
        if object_type not in self.GRASP_SETTINGS:
            raise ValidationError(f"Unsupported LEAP object '{object_type}'.")
        self.object_type = object_type
        self.joint_force, self.height_offset_m = self.GRASP_SETTINGS[object_type]
        self.joint_indices: list[int] = []

    def _after_load(self, client_id: int) -> None:
        assert self.body_id is not None
        name_to_idx = {
            p.getJointInfo(self.body_id, idx, physicsClientId=client_id)[1].decode("utf-8"): idx
            for idx in range(self.num_joints)
        }
        self.joint_indices = [name_to_idx[name] for name in self.JOINT_NAMES]

    def reset_open(self, client_id: int) -> None:
        if self.body_id is None:
            return
        for idx, pos in zip(self.joint_indices, self.OPEN_POSE):
            p.resetJointState(
                self.body_id,
                idx,
                pos,
                targetVelocity=0.0,
                physicsClientId=client_id,
            )

    def _set_joints(self, target_pose: list[float], client_id: int) -> None:
        if self.body_id is None:
            return
        p.setJointMotorControlArray(
            self.body_id,
            self.joint_indices,
            p.POSITION_CONTROL,
            targetPositions=list(target_pose),
            forces=[self.joint_force] * len(self.joint_indices),
            physicsClientId=client_id,
        )

    def open_fingers(self, client_id: int) -> None:
        self._set_joints(self.OPEN_POSE, client_id)

    def close_fingers(self, client_id: int) -> None:
        self._set_joints(self.CLOSE_POSE, client_id)

    def sample_demo_pose(
        self,
        rng: np.random.Generator,
        target_obj: BaseObject,
    ) -> tuple[np.ndarray, list[float]]:
        radius = float(rng.uniform(self.spec.demo_r_min ** 3, self.spec.demo_r_max ** 3) ** (1.0 / 3.0))
        phi = float(rng.uniform(0.0, 2.0 * math.pi))
        cos_theta = float(rng.uniform(self.spec.demo_min_cos_t, 1.0))
        sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
        normal = np.array([sin_theta * math.cos(phi), sin_theta * math.sin(phi), cos_theta], dtype=np.float64)
        reference = np.array([0.0, 0.0, 1.0]) if abs(normal[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        tangent = np.cross(reference, normal)
        tangent /= np.linalg.norm(tangent)
        spin = float(rng.uniform(-math.pi, math.pi))
        x_axis = math.cos(spin) * tangent + math.sin(spin) * np.cross(normal, tangent)
        rotation = np.column_stack([x_axis, np.cross(normal, x_axis), normal])
        roll = math.atan2(rotation[2, 1], rotation[2, 2])
        pitch = math.asin(float(np.clip(-rotation[2, 0], -1.0, 1.0)))
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        tcp = np.array(self.spec.tool_center_local, dtype=np.float64)
        pos = target_obj.center + radius * normal - rotation @ tcp
        ori_quat = list(p.getQuaternionFromEuler([roll, pitch, yaw]))
        return pos, ori_quat

    def compute_demo_grasp_target(
        self,
        approach_pos: np.ndarray,
        ori_quat: list[float],
        target_obj: BaseObject,
    ) -> np.ndarray:
        rotation = quat_to_matrix(ori_quat)
        tcp = np.array(self.spec.tool_center_local, dtype=np.float64)
        if target_obj.object_type != self.object_type:
            raise ValidationError("LEAP settings do not match the target object.")
        return target_obj.center - rotation @ tcp + np.array([0.0, 0.0, self.height_offset_m])

    def demo_rejection_status(
        self,
        plane_id: int,
        object_id: int,
        approach_pos: np.ndarray,
        ori_quat: list[float],
        target_obj: BaseObject,
        reset_fn,
        client_id: int,
    ) -> str | None:
        assert self.body_id is not None
        p.performCollisionDetection(physicsClientId=client_id)
        if (
            p.getClosestPoints(self.body_id, object_id, 0.005, physicsClientId=client_id)
            or p.getClosestPoints(self.body_id, plane_id, 0.0, physicsClientId=client_id)
        ):
            return "rejected_initial_collision"
        try:
            grasp_pos = self.compute_demo_grasp_target(approach_pos, ori_quat, target_obj)
            reset_fn(grasp_pos, ori_quat)
            p.performCollisionDetection(physicsClientId=client_id)
            if p.getClosestPoints(self.body_id, plane_id, 0.0, physicsClientId=client_id):
                return "rejected_grasp_floor_collision"
        finally:
            reset_fn(approach_pos, ori_quat)
        return None


GRIPPER_REGISTRY: dict[str, type[BaseGripper]] = {
    PR2Gripper.spec.gripper_type: PR2Gripper,
    LeapHandGripper.spec.gripper_type: LeapHandGripper,
}


def create_gripper(gripper_type: str, object_type: str = "cube_small") -> BaseGripper:
    """Instantiate a concrete BaseGripper from its identifier."""
    cls = GRIPPER_REGISTRY.get(gripper_type)
    if cls is None:
        supported = ", ".join(sorted(GRIPPER_REGISTRY))
        raise ValidationError(f"Unsupported gripper type '{gripper_type}'. Supported: {supported}")
    if cls is LeapHandGripper:
        return LeapHandGripper(object_type)
    return cls()
