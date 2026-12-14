"""Domain exceptions for clean MVC error propagation."""


class GraspLabError(Exception):
    """Base exception for all application-level errors."""


class ValidationError(GraspLabError):
    """Raised when user inputs or simulation parameters fail validation."""


class AuthenticationError(GraspLabError):
    """Raised when login, registration, or session verification fails."""


class PermissionDeniedError(GraspLabError):
    """Raised when a user attempts an unauthorized action."""


class StorageError(GraspLabError):
    """Raised when local SQLite or cloud Supabase persistence fails."""


class SimulationError(GraspLabError):
    """Raised when PyBullet setup, kinematics, or execution fails."""
