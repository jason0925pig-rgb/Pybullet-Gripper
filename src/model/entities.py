"""Domain entities for GraspLab MVC layers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any
import uuid


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def new_uuid() -> str:
    """Return a canonical UUIDv4 string."""
    return str(uuid.uuid4())


@dataclass(frozen=True)
class UserProfile:
    """Authenticated user identity and role."""

    id: str
    email: str
    display_name: str
    role: str = "user"
    created_at: str = field(default_factory=utc_now_iso)

    @property
    def is_admin(self) -> bool:
        """Return True if user holds administrator privileges."""
        return self.role.lower() == "admin"


@dataclass
class AuthSession:
    """Active user session holding optional Supabase JWT tokens."""

    user: UserProfile
    access_token: str = ""
    refresh_token: str = ""
    offline: bool = False
    recovery_mode: bool = False


@dataclass
class SimulationRun:
    """Metadata summarizing one PyBullet data-collection run."""

    id: str
    user_id: str
    gripper_type: str
    object_type: str
    requested_samples: int
    collected_samples: int
    success_count: int
    rejected_count: int
    seed: int | None
    headless: bool
    config_json: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)
    synced: int = 0
    owner_email: str = ""


@dataclass
class GraspRecord:
    """Single grasp trial record with relative 6D pose features and binary label."""

    id: str
    run_id: str
    user_id: str
    gripper_type: str
    object_type: str
    arm_base_index: int
    x: float
    y: float
    z: float
    roll: float
    pitch: float
    yaw: float
    success: int
    arm_reachable: bool = False
    approach_x: float = 0.0
    approach_y: float = 0.0
    approach_z: float = 0.0
    approach_roll: float = 0.0
    approach_pitch: float = 0.0
    approach_yaw: float = 0.0
    failure_reason: str = ""
    created_at: str = field(default_factory=utc_now_iso)
    synced: int = 0
    owner_email: str = ""

    def to_feature_dict(self) -> dict[str, Any]:
        """Return the 6D feature + binary label dictionary for DataFrame export."""
        return {
            "x": self.x,
            "y": self.y,
            "z": self.z,
            "roll": self.roll,
            "pitch": self.pitch,
            "yaw": self.yaw,
            "success": self.success,
        }

    def to_supabase_payload(self) -> dict[str, Any]:
        """Serialize record for Supabase PostgREST insertion."""
        data = asdict(self)
        data.pop("synced", None)
        data.pop("owner_email", None)
        return data


@dataclass
class ActivityLog:
    """Audit log entry for user and system operations."""

    id: str
    user_id: str | None
    user_email: str
    action: str
    details: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)
    synced: int = 0


@dataclass
class MLModelRecord:
    """Trained ML model metadata placeholder for teammate ML pipeline integration."""

    id: str
    user_id: str
    model_name: str
    algorithm: str
    gripper_type: str = "all"
    object_type: str = "all"
    train_samples: int = 0
    validation_accuracy: float | None = None
    metrics_json: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)
    synced: int = 0
    owner_email: str = ""
