#需配合文件夹leap_hand食用

import csv
import os
import time

import numpy as np
import pybullet as p
import pybullet_data

HERE = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------
# 姿态工具:手的局部坐标系 -> 世界系
#   LEAP 手(robot.urdf 的 palm_lower 坐标系):
#     手指在 q=0 时朝 +x 伸直,弯曲时朝 -z 卷
#     => 手心法线(接近物体的方向)= 局部 -z
#     三根手指沿局部 y 排开
#   这里让局部 +z 指向"采样点方向",即手心 (-z) 对着圆柱
# ------------------------------------------------------------
def make_rotation(direction, roll):
    """局部 +z = direction(圆柱 -> 手 的单位向量),绕该轴再转 roll。返回 3x3 矩阵。"""
    z = np.asarray(direction, dtype=float)
    z = z / np.linalg.norm(z)
    ref = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(ref, z)
    u /= np.linalg.norm(u)
    v = np.cross(z, u)
    x = np.cos(roll) * u + np.sin(roll) * v
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def rot_to_euler(R):
    """旋转矩阵 -> (roll, pitch, yaw),与 p.getQuaternionFromEuler([roll, pitch, yaw]) 互逆
    (R = Rz(yaw) @ Ry(pitch) @ Rx(roll))。"""
    pitch = np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))
    roll = np.arctan2(R[2, 1], R[2, 2])
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return roll, pitch, yaw


class LeapHand:
    # ---- 模型文件 ----
    HAND_URDF = os.path.join(HERE, "leap_hand", "robot.urdf")
    CYL_URDF = os.path.join(HERE, "grasp_cylinder.urdf")
    USE_SELF_COLLISION = False      # 开了之后相邻连杆可能抖动,默认关

    # ---- 16 个关节(URDF 里关节名就是 "0".."15") ----
    #  0/4/8  : 食指/中指/无名指 侧摆(abduction)
    #  1/5/9  : MCP 屈曲   2/6/10 : PIP   3/7/11 : DIP
    #  12~15  : 拇指
    JOINT_NAMES = [str(i) for i in range(16)]
    OPEN_POSE = [0.0] * 16          # 全 0 = 手掌摊平,拇指外展
    CLOSE_POSE = [
        0.0, 1.0, 1.0, 1.0,         # 食指
        0.0, 1.0, 1.0, 1.0,         # 中指
        0.0, 1.0, 1.0, 1.0,         # 无名指
        1.68, 0.43, 1.70, -0.94,    # 拇指(几何搜出来的对掌姿态,碰到圆柱会被挡住)
    ]
    JOINT_FORCE = 0.95              # URDF 里 effort = 0.95 N·m
    CLOSE_TIME = 2.0

    # ---- 圆柱(要和 grasp_cylinder.urdf 一致) ----
    CYL_HEIGHT = 0.08
    CYL_RADIUS = 0.03
    BOX_POS = np.array([0.0, 0.0, CYL_HEIGHT / 2])   # 圆柱中心

    # ---- 抓取点(TCP)在手局部坐标系里的位置 ----
    # 抓取时让圆柱中心落在这里:手掌下方 8.5cm、三指中间
    G_LOCAL = np.array([0.035, -0.037, -0.085])

    # ---- 随机云参数 ----
    S_MIN = 0.10                    # TCP 距圆柱中心的最近/最远起始距离
    S_MAX = 0.25
    LIFT_H = 0.15
    CONTACT_T = 3.0
    MIN_COS_T = 0.3                 # 采样方向与竖直的夹角下限(太水平手会撞地)
    REJECT_GROUND_AT_GRASP = True   # 抓取位姿下手碰到地面 -> 重新采样

    def __init__(self, gui=True):
        self.hand_id = None
        self.box_id = None
        self.plane_id = None
        self.hand_base_constraint = None
        self.joint_idx = []
        self.num_joints = 0
        self.gui = gui
        self.dt = 1.0 / 240.0
        self.touched = False
        self.contact_time = 0.0
        self.max_contact_time = 0.0

    # -------------------------------
    # Finger Control
    # -------------------------------
    def _set_pose(self, pose):
        p.setJointMotorControlArray(
            self.hand_id, self.joint_idx, p.POSITION_CONTROL,
            targetPositions=list(pose),
            forces=[self.JOINT_FORCE] * len(self.joint_idx),
        )

    def open_gripper(self):
        self._set_pose(self.OPEN_POSE)

    def grasp(self):
        self._set_pose(self.CLOSE_POSE)

    # -------------------------------
    # Setup
    # -------------------------------
    def connect(self):
        if self.gui:
            cid = p.connect(p.SHARED_MEMORY)
            if cid < 0:
                p.connect(p.GUI)
        else:
            p.connect(p.DIRECT)

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.resetDebugVisualizerCamera(
            cameraDistance=0.9, cameraYaw=45, cameraPitch=-30,
            cameraTargetPosition=[0, 0, 0.15]
        )

        p.setGravity(0, 0, -9.81)
        p.setTimeStep(self.dt)
        self.plane_id = p.loadURDF("plane.urdf")

        init_pos = [0, 0, 0.4]
        init_ori = p.getQuaternionFromEuler([0, 0, 0])
        flags = p.URDF_USE_SELF_COLLISION if self.USE_SELF_COLLISION else 0
        self.hand_id = p.loadURDF(
            self.HAND_URDF, init_pos, init_ori,
            useFixedBase=False, flags=flags
        )
        self.num_joints = p.getNumJoints(self.hand_id)

        # 关节名 -> pybullet index(不依赖加载顺序)
        name2idx = {}
        for i in range(self.num_joints):
            info = p.getJointInfo(self.hand_id, i)
            name2idx[info[1].decode()] = i
            print(i, info[1].decode(), "type =", info[2],
                  "lower =", info[8], "upper =", info[9])
        self.joint_idx = [name2idx[n] for n in self.JOINT_NAMES]

        self.box_id = p.loadURDF(self.CYL_URDF, self.BOX_POS.tolist())

        p.changeDynamics(self.box_id, -1, lateralFriction=1.0)
        for j in range(-1, self.num_joints):
            p.changeDynamics(self.hand_id, j, lateralFriction=1.0)

        p.setRealTimeSimulation(0)

        self.hand_base_constraint = p.createConstraint(
            self.hand_id, -1, -1, -1,
            p.JOINT_FIXED, [0, 0, 0], [0, 0, 0], init_pos,
            childFrameOrientation=init_ori
        )
        p.changeConstraint(
            self.hand_base_constraint, init_pos,
            jointChildFrameOrientation=init_ori, maxForce=500
        )
        print("Hand loaded with ID:", self.hand_id)

    # -------------------------------
    # Random Pose Cloud
    # -------------------------------
    def sample_pose(self):
        """在圆柱上半球壳内随机取 TCP 起点,手心对准圆柱。
        返回 手原点位置 pos, (yaw, roll, pitch), 方向 direction, 起始距离 s"""
        s = np.random.uniform(self.S_MIN ** 3, self.S_MAX ** 3) ** (1.0 / 3.0)
        phi = np.random.uniform(0, 2 * np.pi)
        cos_t = np.random.uniform(self.MIN_COS_T, 1)
        sin_t = np.sqrt(1 - cos_t ** 2)
        direction = np.array([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t])

        roll_about_axis = np.random.uniform(-np.pi, np.pi)   # 绕手心法线自转
        R = make_rotation(direction, roll_about_axis)
        roll, pitch, yaw = rot_to_euler(R)

        tcp = self.BOX_POS + s * direction
        pos = tcp - R @ self.G_LOCAL            # 手原点(palm_lower)的位置
        return pos, (yaw, roll, pitch), direction, s

    def reset_trial(self, pos, ori):
        p.changeConstraint(
            self.hand_base_constraint, pos,
            jointChildFrameOrientation=ori, maxForce=500
        )
        p.resetBasePositionAndOrientation(self.hand_id, pos, ori)
        p.resetBaseVelocity(self.hand_id, [0, 0, 0], [0, 0, 0])
        for ji, jp in zip(self.joint_idx, self.OPEN_POSE):
            p.resetJointState(self.hand_id, ji, jp, targetVelocity=0)

        p.resetBasePositionAndOrientation(self.box_id, self.BOX_POS.tolist(), [0, 0, 0, 1])
        p.resetBaseVelocity(self.box_id, [0, 0, 0], [0, 0, 0])

        self.touched = False
        self.contact_time = 0.0
        self.max_contact_time = 0.0

    def hit_plane(self):
        p.performCollisionDetection()
        return len(p.getClosestPoints(self.hand_id, self.plane_id, 0.0)) > 0

    def hit_box(self, margin=0.005):
        p.performCollisionDetection()
        return len(p.getClosestPoints(self.hand_id, self.box_id, margin)) > 0

    def step_sim(self):
        p.stepSimulation()
        if self.gui:
            time.sleep(self.dt)

        contacts = p.getContactPoints(bodyA=self.hand_id, bodyB=self.box_id)
        if len(contacts) > 0:
            self.touched = True
            self.contact_time += self.dt
            self.max_contact_time = max(self.max_contact_time, self.contact_time)
        else:
            self.contact_time = 0.0

    def get_label(self):
        if self.max_contact_time > self.CONTACT_T:
            return 1
        return 0

    # -------------------------------
    # Demo Script
    # -------------------------------
    def run_demo(self, n_samples=100, csv_path="grasp_samples.csv"):
        self.connect()

        if self.gui:
            p.addUserDebugLine([0, 0, 0], [0.1, 0, 0], [1, 0, 0], 1, 0)
            p.addUserDebugLine([0, 0, 0], [0, 0.1, 0], [0, 1, 0], 1, 0)
            p.addUserDebugLine([0, 0, 0], [0, 0, 0.1], [0, 0, 1], 1, 0)

        time.sleep(0.5)

        # CSV 列顺序 = 打印顺序: x | y | z | yaw | roll | pitch | label
        # (x,y,z,yaw,roll,pitch 是手 palm_lower 坐标系原点的位姿)
        csv_file = open(csv_path, "w", newline="", encoding="utf-8")
        writer = csv.writer(csv_file)
        writer.writerow(["x", "y", "z", "yaw", "roll", "pitch", "label"])
        csv_file.flush()

        try:
            count = 0
            while count < n_samples:
                pos, (yaw, roll, pitch), direction, s0 = self.sample_pose()
                hand_ori = p.getQuaternionFromEuler([roll, pitch, yaw])
                R = np.array(p.getMatrixFromQuaternion(hand_ori)).reshape(3, 3)

                def hand_pos_at(s):
                    return self.BOX_POS + s * direction - R @ self.G_LOCAL

                # 起点处与圆柱/地面重叠 -> 重采样
                self.reset_trial(pos, hand_ori)
                if self.hit_plane() or self.hit_box():
                    continue

                # 抓取位姿下手碰到地面 -> 这是不可行位姿,重采样
                if self.REJECT_GROUND_AT_GRASP:
                    self.reset_trial(hand_pos_at(0.0), hand_ori)
                    if self.hit_plane():
                        continue
                    self.reset_trial(pos, hand_ori)

                # Step 1: 张开
                self.open_gripper()
                for _ in range(int(1.0 / self.dt)):
                    self.step_sim()

                # Step 2: 沿对准方向把 TCP 移到圆柱中心
                for s in np.linspace(s0, 0.0, 240):
                    self.open_gripper()
                    p.changeConstraint(
                        self.hand_base_constraint, hand_pos_at(s),
                        jointChildFrameOrientation=hand_ori, maxForce=500
                    )
                    self.step_sim()

                # Step 3: 闭合
                self.grasp()
                for _ in range(int(self.CLOSE_TIME / self.dt)):
                    self.step_sim()

                # Step 4: 竖直上抬
                grasp_pos = hand_pos_at(0.0)
                end_pos = grasp_pos + np.array([0, 0, self.LIFT_H])
                for interp_pos in np.linspace(grasp_pos, end_pos, 480):
                    self.grasp()
                    p.changeConstraint(
                        self.hand_base_constraint, interp_pos,
                        jointChildFrameOrientation=hand_ori, maxForce=500
                    )
                    self.step_sim()

                for _ in range(int(1.0 / self.dt)):
                    self.step_sim()

                label = self.get_label()
                print(
                    f"x: {pos[0]:.4f} | y: {pos[1]:.4f} | z: {pos[2]:.4f} | "
                    f"yaw: {yaw:.4f} | roll: {roll:.4f} | pitch: {pitch:.4f} | "
                    f"label: {label}"
                )
                writer.writerow([
                    f"{pos[0]:.4f}", f"{pos[1]:.4f}", f"{pos[2]:.4f}",
                    f"{yaw:.4f}", f"{roll:.4f}", f"{pitch:.4f}", label
                ])
                csv_file.flush()
                count += 1
        finally:
            csv_file.close()
            p.disconnect()


if __name__ == "__main__":
    hand = LeapHand(gui=False)   # 先 gui=True 看一眼抓取过程,确认没问题再改 False 批量采
    hand.run_demo(n_samples=100, csv_path="grasp_samples.csv")
