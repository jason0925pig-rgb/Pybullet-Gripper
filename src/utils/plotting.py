"""Matplotlib 3D quiver visualization matching teammate Dylan_show_visualise.py."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from src.model.entities import GraspRecord


BOX_POS = np.array([0.0, 0.0, 0.025], dtype=np.float64)
CYLINDER_POS = np.array([0.0, 0.0, 0.04], dtype=np.float64)


def _target_center_for_record(record: GraspRecord, *, use_world_target: bool) -> np.ndarray:
    if not use_world_target:
        return np.zeros(3, dtype=np.float64)
    if "cylinder" in (record.object_type or "").lower():
        return CYLINDER_POS
    return BOX_POS


def plot_grasp_directions_3d(
    ax,
    records: Iterable[GraspRecord],
    title: str = "3D Gripper Direction Visualization",
    arrow_length: float = 0.15,
    use_approach_origin: bool = True,
) -> None:
    """Render 3D green/red quiver arrows pointing from gripper poses toward the target object."""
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

    for label, color, name in ((1, "green", "Success"), (0, "red", "Failure")):
        subset = [r for r in items if int(r.success) == label]
        if not subset:
            continue
        xs, ys, zs, us, vs, ws = [], [], [], [], [], []
        for r in subset:
            has_app = any(abs(v) > 1e-6 for v in (r.approach_x, r.approach_y, r.approach_z))
            use_world = use_approach_origin and has_app
            px, py, pz = (
                (r.approach_x, r.approach_y, r.approach_z)
                if use_world
                else (r.x, r.y, r.z)
            )
            target = _target_center_for_record(r, use_world_target=use_world)
            xs.append(px)
            ys.append(py)
            zs.append(pz)
            # Teammate Dylan_show_visualise.py: vector pointing from gripper pose toward object center.
            us.append(float(target[0] - px))
            vs.append(float(target[1] - py))
            ws.append(float(target[2] - pz))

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
