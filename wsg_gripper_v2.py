"""WSG-50 cylinder collector with a verified opening and URDF inertia."""

import json
from pathlib import Path
from xml.etree import ElementTree

import pybullet as p

from wsg_gripper import WSGHand as LegacyWSGHand


class WSGHand(LegacyWSGHand):
    JOINT_FORCE = 1.0
    OPENING_TOLERANCE = 0.001

    @classmethod
    def settings(cls):
        return {"wsg_protocol": 2, "joint_force_n": cls.JOINT_FORCE,
                "opening_tolerance_m": cls.OPENING_TOLERANCE, "inertia_source": "urdf"}

    def connect(self):
        super().connect()
        # The fixed cylinder's principal axes coincide with the link axes.
        inertia = ElementTree.parse(self.OBJECT_URDF).find("link/inertial/inertia")
        diagonal = [float(inertia.attrib[key]) for key in ("ixx", "iyy", "izz")]
        p.changeDynamics(self.box_id, -1, localInertiaDiagonal=diagonal,
                         physicsClientId=self.client_id)

    def reset_trial(self, pos, ori):
        self._opening_settled = False
        super().reset_trial(pos, ori)

    def rejection_status(self, pos, ori):
        reason = super().rejection_status(pos, ori)
        if reason:
            return reason
        super().wait(1.0)
        joints = p.getJointStates(self.gripper_id, [4, 6], physicsClientId=self.client_id)
        if any(abs(state[0]) > self.OPENING_TOLERANCE for state in joints):
            return "rejected_opening_error"
        self._opening_settled = True
        return None

    def wait(self, seconds):
        # The pinned base run_trial starts with the same one-second settling period.
        if self._opening_settled and seconds == 1.0:
            self._opening_settled = False
            return
        super().wait(seconds)

    def run_demo(self, n_samples=100, output_dir="output/grasp_demo", max_attempts=None):
        data = super().run_demo(n_samples, output_dir, max_attempts)
        config = Path(output_dir) / "config.json"
        settings = json.loads(config.read_text())
        settings.update(self.settings())
        config.write_text(json.dumps(settings, indent=2) + "\n")
        return data
