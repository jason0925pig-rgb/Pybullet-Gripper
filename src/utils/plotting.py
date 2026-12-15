"""Matplotlib 3D arrow visualization matching teammate Dylan_show_visualise_leap.py."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from mpl_toolkits.mplot3d.art3d import Line3DCollection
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


def arrow_segments(
    starts: np.ndarray,
    dirs: np.ndarray,
    length: float = 0.1,
    head_ratio: float = 0.3,
    half_angle_deg: float = 10.0,
    n_barbs: int = 4,
) -> list[list[np.ndarray]]:
    """Build crisp 3D shaft + barbed-head segments matching Dylan_show_visualise_leap.py."""
    angle = np.deg2rad(half_angle_deg)
    head_len = head_ratio * length
    segs: list[list[np.ndarray]] = []
    for start, raw_dir in zip(starts, dirs):
        norm = float(np.linalg.norm(raw_dir))
        if norm < 1e-9:
            continue
        d = raw_dir / norm
        ref = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(d, ref)
        u /= max(float(np.linalg.norm(u)), 1e-9)
        v = np.cross(d, u)
        tip = start + d * length
        segs.append([start, tip])
        for k in range(n_barbs):
            theta = 2.0 * np.pi * k / n_barbs
            side = np.cos(theta) * u + np.sin(theta) * v
            segs.append([tip, tip - head_len * (np.cos(angle) * d - np.sin(angle) * side)])
    return segs


def plot_grasp_directions_3d(
    ax,
    records: Iterable[GraspRecord],
    title: str = "3D Gripper Direction Visualization",
    arrow_length: float = 0.1,
    head_ratio: float = 0.3,
    half_angle_deg: float = 10.0,
    linewidth: float = 0.5,
    use_approach_origin: bool = True,
) -> None:
    """Render 3D red/green barbed arrows pointing from gripper poses toward object center."""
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

    all_starts: list[np.ndarray] = []
    all_tips: list[np.ndarray] = []
    targets: list[np.ndarray] = []

    # Draw Failure (red) first so Success (green) renders cleanly on top.
    for label, color, name in ((0, "red", "Failure"), (1, "green", "Success")):
        subset = [r for r in items if int(r.success) == label]
        if not subset:
            continue
        starts_list: list[np.ndarray] = []
        dirs_list: list[np.ndarray] = []
        for r in subset:
            has_app = any(abs(v) > 1e-6 for v in (r.approach_x, r.approach_y, r.approach_z))
            use_world = use_approach_origin and has_app
            start = np.array(
                (r.approach_x, r.approach_y, r.approach_z) if use_world else (r.x, r.y, r.z),
                dtype=np.float64,
            )
            target = _target_center_for_record(r, use_world_target=use_world)
            vec = target - start
            norm = max(float(np.linalg.norm(vec)), 1e-9)
            unit_dir = vec / norm
            starts_list.append(start)
            dirs_list.append(unit_dir)
            targets.append(target)

        starts_arr = np.asarray(starts_list, dtype=np.float64)
        dirs_arr = np.asarray(dirs_list, dtype=np.float64)
        all_starts.append(starts_arr)
        all_tips.append(starts_arr + dirs_arr * arrow_length)

        segs = arrow_segments(
            starts_arr,
            dirs_arr,
            length=arrow_length,
            head_ratio=head_ratio,
            half_angle_deg=half_angle_deg,
        )
        if segs:
            ax.add_collection3d(Line3DCollection(segs, colors=color, linewidths=linewidth))
        # Proxy line so legend always displays Success/Failure counts clearly.
        ax.plot([], [], [], color=color, linewidth=1.6, label=f"{name} ({len(subset)})")

    center_pt = targets[0] if targets else BOX_POS
    ax.scatter(*center_pt, color="k", s=25)

    bounds_pts = np.vstack([*all_starts, *all_tips, center_pt[None, :]])
    lo = bounds_pts.min(axis=0)
    hi = bounds_pts.max(axis=0)
    span = np.maximum(hi - lo, 0.05)
    pad = 0.05 * span
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
    ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    z_low = max(0.0, float(lo[2] - pad[2])) if float(lo[2]) >= 0.0 else float(lo[2] - pad[2])
    ax.set_zlim(z_low, hi[2] + pad[2])
    ax.set_box_aspect(span + 2.0 * pad)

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
