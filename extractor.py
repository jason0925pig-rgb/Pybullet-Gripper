import csv
import time
import numpy as np
import pybullet as p
import pybullet_data


class GripperHand:
    # ---- 夹爪关节配置(换了 simple_parallel_gripper.urdf 后,必须按它的关节核对!)----
    GRASP_JOINTS = [0, 1]                      # left_finger_slide, right_finger_slide
    OPEN_POS = 0.04                            # 张开(prismatic 上限 0.04 m)
    CLOSE_POS = 0.0                            # 闭合
    INIT_JOINTS = [0.04, 0.04]                 # 初始张开
    GRASP_FORCE = 10
    GRASP_VEL = 1

    # ---- 圆柱参数(要和 grasp_cylinder.urdf 里的 length / radius 一致)----
    CYL_URDF = "grasp_cylinder.urdf"
    CYL_HEIGHT = 0.08                          # 圆柱高度
    CYL_RADIUS = 0.025                         # 圆柱半径
    # URDF 原点在圆柱几何中心 -> z = 高度/2;如果原点在底面,改成 0
    BOX_POS = np.array([0, 0, CYL_HEIGHT / 2])  # 圆柱中心 = 半球球心

    # ---- 随机云参数 ----
    R_MIN = 0.075                 # 抓取时 palm 原点到圆柱中心的距离(指长 0.02~0.10,中心落在指中部)
    R_MAX = 0.30
    LIFT_H = 0.15
    CONTACT_T = 3.0

    def __init__(self, urdf_path="simple_parallel_gripper.urdf", gui=True):
        self.urdf_path = urdf_path
        self.gripper_id = None
        self.hand_base_constraint = None
        self.num_joints = 0
        self.open = True
        self.box_id = None          # 现在是圆柱,变量名保留
        self.plane_id = None
        self.gui = gui
        self.dt = 1.0 / 240.0
        self.touched = False
        self.contact_time = 0.0
        self.max_contact_time = 0.0

    # -------------------------------
    # Finger Control
    # -------------------------------
    def grasp(self):
        for i in self.GRASP_JOINTS:
            p.setJointMotorControl2(
                self.gripper_id, i, p.POSITION_CONTROL,
                targetPosition=self.CLOSE_POS,
                maxVelocity=self.GRASP_VEL, force=self.GRASP_FORCE
            )
        self.open = False

    def open_gripper(self):
        for i in self.GRASP_JOINTS:
            p.setJointMotorControl2(
                self.gripper_id, i, p.POSITION_CONTROL,
                targetPosition=self.OPEN_POS,
                maxVelocity=self.GRASP_VEL, force=self.GRASP_FORCE
            )
        self.open = True

    # -------------------------------
    # Setup and Initialization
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
            cameraDistance=0.7, cameraYaw=45, cameraPitch=-30,
            cameraTargetPosition=[0, 0, 0.1]
        )

        init_pos = [0, 0, 0.3]
        init_ori = p.getQuaternionFromEuler([0, np.pi / 2, 0])

        p.setGravity(0, 0, -9.81)
        p.setTimeStep(self.dt)
        self.plane_id = p.loadURDF("plane.urdf")

        self.gripper_id = p.loadURDF(
            self.urdf_path, init_pos, init_ori,
            globalScaling=1, useFixedBase=False
        )
        self.num_joints = p.getNumJoints(self.gripper_id)

        for i in range(self.num_joints):
            info = p.getJointInfo(self.gripper_id, i)
            print(i, info[1].decode(), "type =", info[2],
                  "lower =", info[8], "upper =", info[9])

        for i, pos in enumerate(self.INIT_JOINTS[:self.num_joints]):
            p.resetJointState(self.gripper_id, i, pos)

        # 圆柱(自定义 URDF,用本地路径加载)
        self.box_id = p.loadURDF(
            self.CYL_URDF,
            self.BOX_POS.tolist(),
            globalScaling=1
        )

        p.changeDynamics(self.box_id, -1, lateralFriction=1.0)
        for j in range(-1, self.num_joints):
            p.changeDynamics(self.gripper_id, j, lateralFriction=1.0)

        p.setRealTimeSimulation(0)

        self.hand_base_constraint = p.createConstraint(
            self.gripper_id, -1, -1, -1,
            p.JOINT_FIXED, [0, 0, 0], [0, 0, 0], init_pos,
            childFrameOrientation=init_ori
        )
        p.changeConstraint(
            self.hand_base_constraint, init_pos,
            jointChildFrameOrientation=init_ori, maxForce=50
        )
        print("Gripper loaded with ID:", self.gripper_id)

    # -------------------------------
    # Random Pose Cloud
    # -------------------------------
    def sample_pose(self):
        """在圆柱上半球壳 (R_MIN~R_MAX) 内随机取点,姿态对准圆柱中心。"""
        r = np.random.uniform(self.R_MIN ** 3, self.R_MAX ** 3) ** (1.0 / 3.0)
        phi = np.random.uniform(0, 2 * np.pi)
        cos_t = np.random.uniform(0, 1)
        sin_t = np.sqrt(1 - cos_t ** 2)
        direction = np.array([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t])
        pos = self.BOX_POS + r * direction

        # 夹爪接近轴 = 局部 +x(新 URDF 已按此设计),手指沿局部 y 开合
        d = -direction
        yaw = np.arctan2(d[1], d[0])
        pitch = np.arctan2(-d[2], np.hypot(d[0], d[1]))
        roll = np.random.uniform(-np.pi, np.pi)
        return pos, (yaw, roll, pitch)

    def reset_trial(self, pos, ori):
        p.changeConstraint(
            self.hand_base_constraint, pos,
            jointChildFrameOrientation=ori, maxForce=50
        )
        p.resetBasePositionAndOrientation(self.gripper_id, pos, ori)
        p.resetBaseVelocity(self.gripper_id, [0, 0, 0], [0, 0, 0])
        for i, jp in enumerate(self.INIT_JOINTS[:self.num_joints]):
            p.resetJointState(self.gripper_id, i, jp, targetVelocity=0)

        p.resetBasePositionAndOrientation(self.box_id, self.BOX_POS.tolist(), [0, 0, 0, 1])
        p.resetBaseVelocity(self.box_id, [0, 0, 0], [0, 0, 0])

        self.touched = False
        self.contact_time = 0.0
        self.max_contact_time = 0.0

    def is_overlapping(self, margin=0.01):
        p.performCollisionDetection()
        hit_box = p.getClosestPoints(self.gripper_id, self.box_id, margin)
        hit_plane = p.getClosestPoints(self.gripper_id, self.plane_id, 0.0)
        return len(hit_box) > 0 or len(hit_plane) > 0

    def step_sim(self):
        p.stepSimulation()
        if self.gui:
            time.sleep(self.dt)

        contacts = p.getContactPoints(bodyA=self.gripper_id, bodyB=self.box_id)
        if len(contacts) > 0:
            self.touched = True
            self.contact_time += self.dt
            self.max_contact_time = max(self.max_contact_time, self.contact_time)
        else:
            self.contact_time = 0.0

    def get_label(self):
        if self.max_contact_time > self.CONTACT_T:
            return 1
        if self.touched:
            return 0.5
        return 0

    # -------------------------------
    # Demo Script
    # -------------------------------
    def run_demo(self, n_samples=100, csv_path="grasp_samples.csv"):
        self.connect()

        # CSV 列顺序 = 打印顺序: x | y | z | yaw | roll | pitch | label
        csv_file = open(csv_path, "w", newline="", encoding="utf-8")
        writer = csv.writer(csv_file)
        writer.writerow(["x", "y", "z", "yaw", "roll", "pitch", "label"])
        csv_file.flush()

        if self.gui:
            p.addUserDebugLine([0, 0, 0], [0.5, 0, 0], [1, 0, 0], 1, 0)
            p.addUserDebugLine([0, 0, 0], [0, 0.5, 0], [0, 1, 0], 1, 0)
            p.addUserDebugLine([0, 0, 0], [0, 0, 0.5], [0, 0, 1], 1, 0)

        time.sleep(0.5)

        count = 0
        while count < n_samples:
            pos, (yaw, roll, pitch) = self.sample_pose()
            hand_ori = p.getQuaternionFromEuler([roll, pitch, yaw])

            self.reset_trial(pos, hand_ori)
            if self.is_overlapping():
                continue

            # Step 1: Open
            self.open_gripper()
            for _ in range(int(1.0 / self.dt)):
                self.step_sim()

            # Step 2: 沿对准方向靠近到 R_MIN
            start_pos = np.array(pos)
            r = np.linalg.norm(start_pos - self.BOX_POS)
            grasp_pos = self.BOX_POS + (start_pos - self.BOX_POS) / r * self.R_MIN
            for interp_pos in np.linspace(start_pos, grasp_pos, 200):
                self.open_gripper()
                p.changeConstraint(
                    self.hand_base_constraint, interp_pos,
                    jointChildFrameOrientation=hand_ori, maxForce=50
                )
                self.step_sim()

            # Step 3: Close
            self.grasp()
            for _ in range(int(1.5 / self.dt)):
                self.step_sim()

            # Step 4: Lift
            end_pos = grasp_pos + np.array([0, 0, self.LIFT_H])
            for interp_pos in np.linspace(grasp_pos, end_pos, 480):
                self.grasp()
                p.changeConstraint(
                    self.hand_base_constraint, interp_pos,
                    jointChildFrameOrientation=hand_ori, maxForce=50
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
            csv_file.flush()   # 每条立刻写盘,Ctrl+C 中断也不会丢数据
            count += 1

        csv_file.close()
        p.disconnect()


if __name__ == "__main__":
    hand = GripperHand(urdf_path="simple_parallel_gripper.urdf", gui=False)
    hand.run_demo(n_samples=100, csv_path="grasp_samples.csv")
