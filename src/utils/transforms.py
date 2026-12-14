"""3D rigid-body transform and orientation helpers."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pybullet as p


def quat_to_matrix(quat: Iterable[float]) -> np.ndarray:
    """Convert PyBullet quaternion (x, y, z, w) into a 3x3 rotation matrix."""
    x, y, z, w = (float(v) for v in quat)
    norm = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def matrix_to_quat(rot: np.ndarray) -> list[float]:
    """Convert a 3x3 rotation matrix into a PyBullet quaternion (x, y, z, w)."""
    m = np.asarray(rot, dtype=np.float64)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    return [float(x), float(y), float(z), float(w)]


def pose_to_matrix(pos: Iterable[float], quat: Iterable[float]) -> np.ndarray:
    """Build a 4x4 homogeneous transform matrix from position and quaternion."""
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = quat_to_matrix(quat)
    mat[:3, 3] = np.asarray(list(pos), dtype=np.float64)
    return mat


def matrix_to_pose(mat: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Extract (position, quaternion) from a 4x4 homogeneous transform matrix."""
    arr = np.asarray(mat, dtype=np.float64)
    return arr[:3, 3].copy(), matrix_to_quat(arr[:3, :3])


def relative_pose(
    reference_pos: Iterable[float],
    reference_quat: Iterable[float],
    target_pos: Iterable[float],
    target_quat: Iterable[float],
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Compute target pose expressed in the reference frame (inv(ref) * target)."""
    inv_ref_pos, inv_ref_quat = p.invertTransform(list(reference_pos), list(reference_quat))
    rel_pos, rel_quat = p.multiplyTransforms(
        inv_ref_pos, inv_ref_quat, list(target_pos), list(target_quat)
    )
    return tuple(float(v) for v in rel_pos), tuple(float(v) for v in rel_quat)


def relative_pose_rpy(
    reference_pos: Iterable[float],
    reference_quat: Iterable[float],
    target_pos: Iterable[float],
    target_quat: Iterable[float],
) -> tuple[float, float, float, float, float, float]:
    """Return (x, y, z, roll, pitch, yaw) of target in the reference frame."""
    rel_pos, rel_quat = relative_pose(reference_pos, reference_quat, target_pos, target_quat)
    roll, pitch, yaw = p.getEulerFromQuaternion(rel_quat)
    return (
        float(rel_pos[0]),
        float(rel_pos[1]),
        float(rel_pos[2]),
        float(roll),
        float(pitch),
        float(yaw),
    )


def quaternion_angle_distance(q1: Iterable[float], q2: Iterable[float]) -> float:
    """Return the shortest angular distance in radians between two quaternions."""
    a = np.asarray(list(q1), dtype=np.float64)
    b = np.asarray(list(q2), dtype=np.float64)
    a /= np.linalg.norm(a) or 1.0
    b /= np.linalg.norm(b) or 1.0
    dot = float(np.clip(abs(np.dot(a, b)), 0.0, 1.0))
    return float(2.0 * math.acos(dot))


def rotation_from_approach_axis(
    approach_outward_dir: Iterable[float],
    roll_about_axis: float,
    local_approach_axis: str = "+x",
) -> np.ndarray:
    """Build a 3x3 world rotation matrix aligning a gripper axis toward the object.

    `approach_outward_dir` points from the object center toward the gripper start.
    The gripper approaches along `-approach_outward_dir`.
    """
    outward = np.asarray(list(approach_outward_dir), dtype=np.float64)
    outward /= np.linalg.norm(outward) or 1.0
    inward = -outward

    ref = np.array([0.0, 0.0, 1.0]) if abs(inward[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(ref, inward)
    u /= np.linalg.norm(u)
    v = np.cross(inward, u)

    tangent_y = math.cos(roll_about_axis) * u + math.sin(roll_about_axis) * v
    tangent_z = np.cross(inward, tangent_y)

    if local_approach_axis == "+x":
        return np.column_stack([inward, tangent_y, tangent_z])
    if local_approach_axis == "-z":
        # Local -z points inward toward object => local +z = outward
        return np.column_stack([tangent_y, np.cross(outward, tangent_y), outward])
    raise ValueError(f"Unsupported local_approach_axis: {local_approach_axis}")
