"""Matplotlib 3D quiver visualization matching '3D Gripper Direction Visualization'."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np

from src.model.entities import GraspRecord


def _approach_vector_from_rpy(roll: float, pitch: float, yaw: float, gripper_type: str) -> np.ndarray:
    """Compute unit approach direction vector in world/object frame from Euler RPY."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    # Rotation matrix R = Rz(yaw) @ Ry(pitch) @ Rx(roll)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rot = rz @ ry @ rx

    if "leap" in gripper_type.lower():
        local_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    else:
        local_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    vec = rot @ local_dir
    norm = float(np.linalg.norm(vec)) or 1.0
    return vec / norm


def plot_grasp_directions_3d(
    ax,
    records: Iterable[GraspRecord],
    title: str = "3D Gripper Direction Visualization",
    arrow_length: float = 0.08,
    use_approach_origin: bool = True,
) -> None:
    """Render 3D green/red quiver arrows showing sampled gripper poses and directions."""
    items = list(records)
    ax.clear()

    if not items:
        ax.text2D(
            0.5,
            0.5,
            "Run simulation to plot\n3D Gripper Direction Visualization",
            transform=ax.transAxes,
            ha="center",
            va="center",
            color="#64748b",
        )
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title(title, fontsize=11)
        return

    for label, color, name in ((1, "#008000", "Success"), (0, "#dc2626", "Failure")):
        subset = [r for r in items if int(r.success) == label]
        if not subset:
            continue
        xs, ys, zs, us, vs, ws = [], [], [], [], [], []
        for r in subset:
            has_app = any(abs(v) > 1e-6 for v in (r.approach_x, r.approach_y, r.approach_z))
            if use_approach_origin and has_app:
                xs.append(r.approach_x)
                ys.append(r.approach_y)
                zs.append(r.approach_z)
                vec = _approach_vector_from_rpy(
                    r.approach_roll, r.approach_pitch, r.approach_yaw, r.gripper_type
                )
            else:
                xs.append(r.x)
                ys.append(r.y)
                zs.append(r.z)
                vec = _approach_vector_from_rpy(r.roll, r.pitch, r.yaw, r.gripper_type)
            us.append(float(vec[0]))
            vs.append(float(vec[1]))
            ws.append(float(vec[2]))

        ax.quiver(
            xs,
            ys,
            zs,
            us,
            vs,
            ws,
            length=arrow_length,
            normalize=True,
            color=color,
            linewidth=1.4,
            arrow_length_ratio=0.35,
            label=f"{name} ({len(subset)})",
        )

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(title, fontsize=11)
    ax.legend(loc="upper right", fontsize=8)


def save_direction_plot_png(records: Iterable[GraspRecord], output_path: Path, title: str = "3D Gripper Direction Visualization") -> Path:
    """Save a standalone high-resolution 3D quiver arrow plot PNG for the report."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(6.5, 5.8), dpi=180)
    ax = fig.add_subplot(111, projection="3d")
    plot_grasp_directions_3d(ax, records, title=title)
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out
