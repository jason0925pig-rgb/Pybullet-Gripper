"""OOP object hierarchy for PyBullet grasping simulation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pybullet as p

from src.utils.config import CUBE_URDF_NAME, CYLINDER_URDF_PATH
from src.utils.exceptions import ValidationError


@dataclass(frozen=True)
class ObjectSpec:
    """Immutable physical metadata describing a graspable object."""

    object_type: str
    display_name: str
    urdf_path: str
    center_position: tuple[float, float, float]
    half_height: float
    bounding_radius: float
    lateral_friction: float = 1.0


class BaseObject(ABC):
    """Abstract base class for graspable objects in PyBullet."""

    spec: ObjectSpec

    def __init__(self) -> None:
        self.body_id: int | None = None

    @property
    def object_type(self) -> str:
        return self.spec.object_type

    @property
    def display_name(self) -> str:
        return self.spec.display_name

    @property
    def center(self) -> np.ndarray:
        return np.array(self.spec.center_position, dtype=np.float64)

    def load(self, client_id: int) -> int:
        """Load the object URDF onto the floor plane and apply surface friction."""
        self.body_id = p.loadURDF(
            self.spec.urdf_path,
            list(self.spec.center_position),
            [0.0, 0.0, 0.0, 1.0],
            globalScaling=1.0,
            physicsClientId=client_id,
        )
        p.changeDynamics(
            self.body_id,
            -1,
            lateralFriction=self.spec.lateral_friction,
            physicsClientId=client_id,
        )
        return self.body_id

    def reset(self, client_id: int) -> None:
        """Reset the object pose and zero its linear/angular velocities."""
        if self.body_id is None:
            raise RuntimeError("Object must be loaded before calling reset().")
        p.resetBasePositionAndOrientation(
            self.body_id,
            list(self.spec.center_position),
            [0.0, 0.0, 0.0, 1.0],
            physicsClientId=client_id,
        )
        p.resetBaseVelocity(
            self.body_id,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            physicsClientId=client_id,
        )


class CubeObject(BaseObject):
    """Standard 5 cm PyBullet small cube."""

    spec = ObjectSpec(
        object_type="cube_small",
        display_name="Cube (cube_small)",
        urdf_path=CUBE_URDF_NAME,
        center_position=(0.0, 0.0, 0.025),
        half_height=0.025,
        bounding_radius=0.044,
    )


class CylinderObject(BaseObject):
    """Green cylinder asset (radius 3 cm, height 8 cm, mass 0.144 kg)."""

    spec = ObjectSpec(
        object_type="grasp_cylinder",
        display_name="Cylinder (grasp_cylinder)",
        urdf_path=str(CYLINDER_URDF_PATH),
        center_position=(0.0, 0.0, 0.04),
        half_height=0.04,
        bounding_radius=0.05,
    )


OBJECT_REGISTRY: dict[str, type[BaseObject]] = {
    CubeObject.spec.object_type: CubeObject,
    CylinderObject.spec.object_type: CylinderObject,
}


def create_object(object_type: str) -> BaseObject:
    """Instantiate a concrete BaseObject from its identifier."""
    cls = OBJECT_REGISTRY.get(object_type)
    if cls is None:
        supported = ", ".join(sorted(OBJECT_REGISTRY))
        raise ValidationError(f"Unsupported object type '{object_type}'. Supported: {supported}")
    return cls()
