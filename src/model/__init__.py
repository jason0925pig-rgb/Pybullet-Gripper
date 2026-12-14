"""Model layer package exposing entities, storage, auth, and simulation."""

from src.model.auth_service import AuthService
from src.model.database import LocalDatabase
from src.model.entities import (
    ActivityLog,
    AuthSession,
    GraspRecord,
    MLModelRecord,
    SimulationRun,
    UserProfile,
)
from src.model.grippers import BaseGripper, LeapHandGripper, PR2Gripper, create_gripper
from src.model.kuka_arm import KukaArmRig
from src.model.ml_interface import BaseGraspClassifier, MLTrainingResult
from src.model.objects import BaseObject, CubeObject, CylinderObject, create_object
from src.model.simulator import GraspSimulator
from src.model.supabase_client import SupabaseClient
from src.model.sync_repository import SyncRepository, SyncResult

__all__ = [
    "ActivityLog",
    "AuthService",
    "AuthSession",
    "BaseGraspClassifier",
    "BaseGripper",
    "BaseObject",
    "CubeObject",
    "CylinderObject",
    "GraspRecord",
    "GraspSimulator",
    "KukaArmRig",
    "LeapHandGripper",
    "LocalDatabase",
    "MLModelRecord",
    "MLTrainingResult",
    "PR2Gripper",
    "SimulationRun",
    "SupabaseClient",
    "SyncRepository",
    "SyncResult",
    "UserProfile",
    "create_gripper",
    "create_object",
]
