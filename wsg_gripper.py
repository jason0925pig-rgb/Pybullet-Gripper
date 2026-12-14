"""WSG-50 cylinder pilot using the LEAP approach distribution and hold test."""

import numpy as np
import pybullet as p
import pybullet_data

from leap_gripper import LeapHand, PR2Hand


class WSGHand(LeapHand):
    GRIPPER_NAME = "WSG-50"
    SDF = "gripper/wsg50_one_motor_gripper_new_free_base.sdf"
    TOOL_CENTER = np.array([0., 0., 0.24])
    JOINT_FORCE = 1.5

    def __init__(self, gui=False, seed=None):
        PR2Hand.__init__(self, urdf_path=self.SDF, gui=gui, seed=seed)

    def connect(self):
        """Load the free-base SDF in a dedicated physics world."""
        if self.client_id is not None:
            raise RuntimeError("Already connected.")
        self.client_id = cid = p.connect(p.GUI if self.gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
        p.setGravity(0, 0, -9.81, physicsClientId=cid)
        p.setTimeStep(self.dt, physicsClientId=cid)
        self.plane_id = p.loadURDF("plane.urdf", physicsClientId=cid)
        self.gripper_id, = p.loadSDF(self.SDF, physicsClientId=cid)
        self.num_joints = p.getNumJoints(self.gripper_id, physicsClientId=cid)
        self.box_id = p.loadURDF(self.OBJECT_URDF, self.BOX_POS.tolist(), physicsClientId=cid)
        p.changeDynamics(self.box_id, -1, lateralFriction=1., physicsClientId=cid)
        for j in range(-1, self.num_joints):
            p.changeDynamics(self.gripper_id, j, lateralFriction=1., physicsClientId=cid)
        self.hand_base_constraint = p.createConstraint(
            self.gripper_id, -1, -1, -1, p.JOINT_FIXED, [0]*3, [0]*3,
            self.INITIAL_POSITION, physicsClientId=cid)
        self.reset_trial(self.INITIAL_POSITION, [0, 0, 0, 1])

    def reset_joints(self):
        for j in (1, 2, 3, 4, 6):
            p.resetJointState(self.gripper_id, j, 0, physicsClientId=self.client_id)

    def set_joints(self, travel):
        # Drive both opposing sliders directly, with equal travel in metres.
        p.setJointMotorControlArray(self.gripper_id, [4, 6], p.POSITION_CONTROL,
                                    targetPositions=[travel]*2, forces=[self.JOINT_FORCE]*2,
                                    physicsClientId=self.client_id)

    def open_gripper(self):
        self.set_joints(0.)

    def grasp(self):
        self.set_joints(0.045)

    def sample_pose(self):
        # WSG fingers extend along local +Z, opposite to the LEAP approach axis.
        pos, (yaw, roll, pitch) = super().sample_pose()
        ori = p.getQuaternionFromEuler([roll, pitch, yaw])
        axis = np.array(p.getMatrixFromQuaternion(ori)).reshape(3, 3)[:, 2]
        return pos + 2 * self.TOOL_CENTER[2] * axis, (yaw, roll + np.pi, pitch)
