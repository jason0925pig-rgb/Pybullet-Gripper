"""可视化 leap_hand 抓取采样结果

默认画法(和你给的配置一致):
  起点 = 表里的 (x, y, z)
  方向 = 起点 -> BOX_POS (归一化),只取方向
  绿色 = label 1,红色 = label 0,只取前 --count 行(默认 100)

输入支持: table.xlsx / grasp_samples.csv / 终端打印的文本(x: .. | y: .. | ...)

用法:
    python show_leap.py                          # 默认读 table.xlsx
    python show_leap.py grasp_samples.csv        # 读 csv
    python show_leap.py --count 0                # 0 = 全部样本
    python show_leap.py --len 0.15 --head 0.2    # 箭头调大(0.15 即你原来的长度)
    python show_leap.py --tcp                    # 改成: 起点=TCP, 方向=手心法线(用到姿态角)
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- 配置 ----
BOX_POS = np.array([0.0, 0.0, 0.025])            # 圆柱中心
CYL_HEIGHT = 2 * BOX_POS[2]
CYL_RADIUS = 0.03
G_LOCAL = np.array([0.035, -0.037, -0.085])      # 仅 --tcp 模式用: TCP 在手局部系的位置
COLS = ["x", "y", "z", "yaw", "roll", "pitch", "label"]


def euler_to_rot(roll, pitch, yaw):
    """R = Rz(yaw) @ Ry(pitch) @ Rx(roll),与 p.getQuaternionFromEuler([roll,pitch,yaw]) 一致"""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def load_samples(path):
    """返回 (N,7) 数组,列: x y z yaw roll pitch label"""
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)[COLS].to_numpy(dtype=float)
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                if "|" in line:                       # 终端打印格式
                    r = [float(t.split(":")[1]) for t in line.split("|")]
                else:                                 # csv 格式
                    r = [float(t) for t in line.split(",")]
            except (ValueError, IndexError):
                continue                              # 表头 / 被截断的行跳过
            if len(r) == 7:
                rows.append(r)
    if not rows:
        raise SystemExit(f"{path} 里没读到有效数据")
    return np.array(rows)


def arrow_segments(starts, dirs, length, head_ratio, half_angle_deg, n_barbs=4):
    """每个箭头 = 1 根杆 + n_barbs 根箭头翼。
    length 总长(米); head_ratio 翼长/总长; half_angle_deg 翼与杆的夹角(越小越尖)"""
    a = np.deg2rad(half_angle_deg)
    h = head_ratio * length
    segs = []
    for p, d in zip(starts, dirs):
        d = d / np.linalg.norm(d)
        ref = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])
        u = np.cross(d, ref); u /= np.linalg.norm(u)
        v = np.cross(d, u)
        tip = p + d * length
        segs.append([p, tip])
        for k in range(n_barbs):
            t = 2 * np.pi * k / n_barbs
            side = np.cos(t) * u + np.sin(t) * v
            segs.append([tip, tip - h * (np.cos(a) * d - np.sin(a) * side)])
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?", default=os.path.join(HERE, "table.xlsx"))
    ap.add_argument("--count", type=int, default=100, help="只画前 N 个样本,0=全部,默认 100")
    ap.add_argument("--len", type=float, default=0.1, help="箭头总长(米),默认 0.03")
    ap.add_argument("--head", type=float, default=0.3, help="箭头翼长/总长,默认 0.3")
    ap.add_argument("--angle", type=float, default=10, help="箭头翼半角(度),越小越尖,默认 10")
    ap.add_argument("--lw", type=float, default=0.5, help="线宽,默认 1.0")
    ap.add_argument("--only", type=int, choices=[0, 1], default=None, help="只显示某个 label")
    ap.add_argument("--tcp", action="store_true", help="起点=TCP,方向=手心法线(用姿态角)")
    ap.add_argument("--cyl", action="store_true", help="画出圆柱")
    ap.add_argument("--save", default=None, help="保存图片路径(不填则弹窗显示)")
    args = ap.parse_args()

    d = load_samples(args.file)
    if args.count > 0:
        d = d[:args.count]
    n_ok = int(np.sum(d[:, 6] == 1))
    print(f"画 {len(d)} 个样本: 成功 {n_ok}, 失败 {len(d) - n_ok}, "
          f"成功率 {n_ok / len(d):.1%}")
    if args.only is not None:
        d = d[d[:, 6] == args.only]

    if args.tcp:
        starts, dirs = [], []
        for x, y, z, yaw, roll, pitch, _ in d:
            R = euler_to_rot(roll, pitch, yaw)
            starts.append(np.array([x, y, z]) + R @ G_LOCAL)
            dirs.append(-R[:, 2])
        starts, dirs = np.array(starts), np.array(dirs)
    else:
        starts = d[:, :3]
        dirs = BOX_POS - starts
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    ok = d[:, 6] == 1

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    for mask, color in ((~ok, "red"), (ok, "green")):          # 先红后绿
        if mask.any():
            segs = arrow_segments(starts[mask], dirs[mask], args.len, args.head, args.angle)
            ax.add_collection3d(Line3DCollection(segs, colors=color, linewidths=args.lw))

    ax.scatter(*BOX_POS, color="k", s=25)
    if args.cyl:
        th, zz = np.meshgrid(np.linspace(0, 2 * np.pi, 24), [0.0, CYL_HEIGHT])
        ax.plot_surface(CYL_RADIUS * np.cos(th), CYL_RADIUS * np.sin(th), zz,
                        color="gray", alpha=0.4, linewidth=0)

    allp = np.vstack([starts, starts + dirs * args.len, BOX_POS[None]])
    lo, hi = allp.min(0), allp.max(0)
    pad = 0.05 * (hi - lo)
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
    ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    ax.set_zlim(max(0.0, lo[2] - pad[2]), hi[2] + pad[2])
    ax.set_box_aspect(hi - lo + 2 * pad)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("3D Gripper Direction Visualization")

    if args.save:
        plt.savefig(args.save, dpi=150, bbox_inches="tight")
        print("已保存:", args.save)
    else:
        plt.show()


if __name__ == "__main__":
    main()
