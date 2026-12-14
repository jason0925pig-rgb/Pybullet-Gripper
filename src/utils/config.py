"""Application configuration and workspace asset path resolution."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
URDF_DIR = PROJECT_ROOT / "urdf"
LEAP_URDF_PATH = URDF_DIR / "grippers" / "leap_hand" / "robot.urdf"
CYLINDER_URDF_PATH = URDF_DIR / "objects" / "grasp_cylinder.urdf"
CUBE_URDF_NAME = "cube_small.urdf"


def _parse_env_file(env_path: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE pairs from a .env file."""
    values: dict[str, str] = {}
    if not env_path.is_file():
        return values
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


# Client-safe public Supabase project endpoint and Publishable Key (no service_role secret).
# Server-side authorization and cross-user isolation are enforced via Supabase Auth + RLS policies.
DEFAULT_SUPABASE_URL = "https://ikdnzwunemfijivwkzsa.supabase.co"
DEFAULT_SUPABASE_PUBLISHABLE_KEY = "sb_publishable_VoP1cTQtuz1iuts9CmLWmA_nyNxcqcD"

DEFAULT_ADMIN_EMAILS = (
    "jason0925pig@gmail.com",
    "yudong.zhao.25@ucl.ac.uk",
    "yunhe.xia.25@ucl.ac.uk",
    "zcabjz0@ucl.ac.uk",
)


@dataclass(frozen=True)
class AppConfig:
    """Resolved runtime configuration for GraspLab."""

    project_root: Path
    db_path: Path
    supabase_url: str
    supabase_key: str
    admin_email: str
    recovery_user: str
    recovery_password: str
    admin_emails: tuple[str, ...] = ()

    @property
    def supabase_enabled(self) -> bool:
        """Return True when valid Supabase URL and public key are configured."""
        return bool(
            self.supabase_url
            and self.supabase_key
            and "your-project-ref" not in self.supabase_url
            and "your-publishable" not in self.supabase_key
        )

    def is_admin_email(self, email: str) -> bool:
        """Check whether an email is configured in the fallback admin whitelist."""
        cleaned = email.strip().lower()
        allowed = {e.lower() for e in (self.admin_email, *self.admin_emails) if e}
        return cleaned in allowed


def load_config(project_root: Path | None = None, db_path_override: Path | None = None) -> AppConfig:
    """Load application configuration from environment variables and .env."""
    root = (project_root or PROJECT_ROOT).resolve()
    file_env = _parse_env_file(root / ".env")

    def get(name: str, default: str = "") -> str:
        return os.environ.get(name, file_env.get(name, default)).strip()

    raw_db = str(db_path_override) if db_path_override else get("GRASPLAB_DB_PATH", "data/grasplab.db")
    db_path = Path(raw_db)
    if not db_path.is_absolute():
        db_path = (root / db_path).resolve()

    raw_admins = get("ADMIN_EMAILS", ",".join(DEFAULT_ADMIN_EMAILS))
    parsed_admins = tuple(e.strip().lower() for e in raw_admins.split(",") if e.strip())

    return AppConfig(
        project_root=root,
        db_path=db_path,
        supabase_url=get("SUPABASE_URL", DEFAULT_SUPABASE_URL),
        supabase_key=get("SUPABASE_KEY", DEFAULT_SUPABASE_PUBLISHABLE_KEY),
        admin_email=get("ADMIN_EMAIL", "jason0925pig@gmail.com").lower(),
        recovery_user=get("GRASPLAB_RECOVERY_USER", ""),
        recovery_password=get("GRASPLAB_RECOVERY_PASSWORD", ""),
        admin_emails=parsed_admins,
    )
