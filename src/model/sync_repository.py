"""Dual-storage repository synchronizing SQLite local data with Supabase cloud."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.model.database import LocalDatabase
from src.model.entities import (
    ActivityLog,
    AuthSession,
    GraspRecord,
    MLModelRecord,
    SimulationRun,
    UserProfile,
    new_uuid,
)
from src.model.supabase_client import SupabaseClient
from src.utils.config import AppConfig
from src.utils.exceptions import PermissionDeniedError, StorageError


@dataclass
class SyncResult:
    """Summary of a bidirectional SQLite <-> Supabase sync operation."""

    pushed_runs: int = 0
    pushed_grasps: int = 0
    pushed_logs: int = 0
    pushed_models: int = 0
    pulled_runs: int = 0
    pulled_grasps: int = 0
    pulled_logs: int = 0
    pulled_models: int = 0
    warning: str = ""


class SyncRepository:
    """Coordinates local SQLite persistence and Supabase cloud sharing with RBAC."""

    def __init__(
        self,
        config: AppConfig,
        local_db: LocalDatabase,
        supabase_client: SupabaseClient | None = None,
    ) -> None:
        self.config = config
        self.local_db = local_db
        if supabase_client is not None:
            self.supabase = supabase_client
        elif config.supabase_enabled:
            self.supabase = SupabaseClient(config.supabase_url, config.supabase_key)
        else:
            self.supabase = None

    @staticmethod
    def _resolve_scope_user_id(session: AuthSession, scope: str) -> str | None:
        if scope == "all":
            if not session.user.is_admin:
                raise PermissionDeniedError("Only administrators can view all users' records.")
            return None
        return session.user.id

    def save_simulation_results(
        self,
        session: AuthSession,
        run: SimulationRun,
        records: list[GraspRecord],
    ) -> str:
        """Persist simulation run and grasp records locally and push to Supabase if online."""
        if run.user_id != session.user.id:
            raise PermissionDeniedError("Cannot save simulation records for another user.")

        self.local_db.upsert_user(session.user)
        self.local_db.upsert_run(run, synced=0)
        self.local_db.upsert_grasp_records(records, synced=0)

        log = ActivityLog(
            id=new_uuid(),
            user_id=session.user.id,
            user_email=session.user.email,
            action="simulation_completed",
            details={
                "run_id": run.id,
                "gripper_type": run.gripper_type,
                "object_type": run.object_type,
                "collected_samples": run.collected_samples,
                "success_count": run.success_count,
                "rejected_count": run.rejected_count,
            },
        )
        self.local_db.insert_activity_log(log, synced=0)

        if self.supabase is None or session.offline or not session.access_token:
            return "Saved locally to SQLite (offline mode)."

        try:
            self._push_run_bundle(session.access_token, run, records, log)
            return "Saved locally to SQLite and synced to Supabase."
        except StorageError as exc:
            return f"Saved locally to SQLite (Supabase sync pending: {exc})."

    def save_ml_model(
        self,
        session: AuthSession,
        model: MLModelRecord,
        *,
        log_action: str = "ml_model_trained",
        log_details: dict[str, Any] | None = None,
    ) -> str:
        """Persist trained/updated MLModelRecord to SQLite and push to Supabase when online."""
        if model.user_id != session.user.id and not session.user.is_admin:
            raise PermissionDeniedError("Cannot modify ML models owned by another user.")

        self.local_db.upsert_user(session.user)
        self.local_db.upsert_ml_model(model, synced=0)

        log = ActivityLog(
            id=new_uuid(),
            user_id=session.user.id,
            user_email=session.user.email,
            action=log_action,
            details=log_details
            or {
                "model_id": model.id,
                "model_name": model.model_name,
                "algorithm": model.algorithm,
                "pairing": f"{model.gripper_type}/{model.object_type}",
                "train_samples": model.train_samples,
                "validation_accuracy": model.validation_accuracy,
            },
        )
        self.local_db.insert_activity_log(log, synced=0)

        if self.supabase is None or session.offline or not session.access_token:
            return "Model saved locally to SQLite (offline mode)."

        try:
            self.supabase.upsert(
                "ml_models",
                session.access_token,
                [
                    {
                        "id": model.id,
                        "user_id": model.user_id,
                        "model_name": model.model_name,
                        "algorithm": model.algorithm,
                        "gripper_type": model.gripper_type,
                        "object_type": model.object_type,
                        "train_samples": model.train_samples,
                        "validation_accuracy": model.validation_accuracy,
                        "metrics_json": model.metrics_json,
                        "created_at": model.created_at,
                    }
                ],
            )
            self.local_db.mark_synced("ml_models", [model.id])
            self.supabase.upsert(
                "activity_logs",
                session.access_token,
                [
                    {
                        "id": log.id,
                        "user_id": log.user_id,
                        "user_email": log.user_email,
                        "action": log.action,
                        "details": log.details,
                        "created_at": log.created_at,
                    }
                ],
            )
            self.local_db.mark_synced("activity_logs", [log.id])
            return "Model saved locally to SQLite and synced to Supabase."
        except StorageError as exc:
            return f"Model saved locally to SQLite (Supabase sync pending: {exc})."

    def _push_run_bundle(
        self,
        access_token: str,
        run: SimulationRun,
        records: list[GraspRecord],
        log: ActivityLog | None = None,
    ) -> None:
        assert self.supabase is not None
        self.supabase.upsert(
            "simulation_runs",
            access_token,
            [
                {
                    "id": run.id,
                    "user_id": run.user_id,
                    "gripper_type": run.gripper_type,
                    "object_type": run.object_type,
                    "requested_samples": run.requested_samples,
                    "collected_samples": run.collected_samples,
                    "success_count": run.success_count,
                    "rejected_count": run.rejected_count,
                    "seed": run.seed,
                    "headless": run.headless,
                    "config_json": run.config_json,
                    "created_at": run.created_at,
                }
            ],
        )
        self.local_db.mark_synced("simulation_runs", [run.id])

        # Batch PostgREST upserts in chunks of 100
        for idx in range(0, len(records), 100):
            batch = records[idx : idx + 100]
            self.supabase.upsert(
                "grasp_records",
                access_token,
                [rec.to_supabase_payload() for rec in batch],
            )
            self.local_db.mark_synced("grasp_records", [rec.id for rec in batch])

        if log is not None:
            self.supabase.upsert(
                "activity_logs",
                access_token,
                [
                    {
                        "id": log.id,
                        "user_id": log.user_id,
                        "user_email": log.user_email,
                        "action": log.action,
                        "details": log.details,
                        "created_at": log.created_at,
                    }
                ],
            )
            self.local_db.mark_synced("activity_logs", [log.id])

    def sync_with_cloud(self, session: AuthSession) -> SyncResult:
        """Push pending local SQLite records and pull remote Supabase records."""
        result = SyncResult()
        if self.supabase is None or session.offline or not session.access_token:
            result.warning = "Offline mode or Supabase unavailable."
            return result

        token = session.access_token
        uid = session.user.id

        # 1. Push local unsynced items belonging to current user
        unsynced_runs = self.local_db.get_unsynced_runs(uid)
        if unsynced_runs:
            self.supabase.upsert(
                "simulation_runs",
                token,
                [
                    {
                        "id": r.id,
                        "user_id": r.user_id,
                        "gripper_type": r.gripper_type,
                        "object_type": r.object_type,
                        "requested_samples": r.requested_samples,
                        "collected_samples": r.collected_samples,
                        "success_count": r.success_count,
                        "rejected_count": r.rejected_count,
                        "seed": r.seed,
                        "headless": r.headless,
                        "config_json": r.config_json,
                        "created_at": r.created_at,
                    }
                    for r in unsynced_runs
                ],
            )
            self.local_db.mark_synced("simulation_runs", [r.id for r in unsynced_runs])
            result.pushed_runs = len(unsynced_runs)

        unsynced_grasps = self.local_db.get_unsynced_grasps(uid)
        for idx in range(0, len(unsynced_grasps), 100):
            batch = unsynced_grasps[idx : idx + 100]
            self.supabase.upsert(
                "grasp_records",
                token,
                [rec.to_supabase_payload() for rec in batch],
            )
            self.local_db.mark_synced("grasp_records", [rec.id for rec in batch])
            result.pushed_grasps += len(batch)

        unsynced_logs = self.local_db.get_unsynced_logs(uid)
        if unsynced_logs:
            self.supabase.upsert(
                "activity_logs",
                token,
                [
                    {
                        "id": log.id,
                        "user_id": log.user_id,
                        "user_email": log.user_email,
                        "action": log.action,
                        "details": log.details,
                        "created_at": log.created_at,
                    }
                    for log in unsynced_logs
                ],
            )
            self.local_db.mark_synced("activity_logs", [log.id for log in unsynced_logs])
            result.pushed_logs = len(unsynced_logs)

        unsynced_models = self.local_db.get_unsynced_ml_models(uid)
        if unsynced_models:
            self.supabase.upsert(
                "ml_models",
                token,
                [
                    {
                        "id": m.id,
                        "user_id": m.user_id,
                        "model_name": m.model_name,
                        "algorithm": m.algorithm,
                        "gripper_type": m.gripper_type,
                        "object_type": m.object_type,
                        "train_samples": m.train_samples,
                        "validation_accuracy": m.validation_accuracy,
                        "metrics_json": m.metrics_json,
                        "created_at": m.created_at,
                    }
                    for m in unsynced_models
                ],
            )
            self.local_db.mark_synced("ml_models", [m.id for m in unsynced_models])
            result.pushed_models = len(unsynced_models)

        # 2. Pull profiles (admin gets all profiles, user gets own profile)
        profile_rows = self.supabase.select(
            "profiles",
            token,
            params={"select": "id,email,display_name,role,created_at"},
        )
        for row in profile_rows:
            self.local_db.upsert_user(
                UserProfile(
                    id=str(row["id"]),
                    email=str(row["email"]).lower(),
                    display_name=str(row.get("display_name") or ""),
                    role=str(row.get("role") or "user"),
                    created_at=str(row.get("created_at") or ""),
                )
            )

        # 3. Pull runs, grasps, logs, and ml_models (RLS scopes to own or all for admin)
        run_rows = self.supabase.select(
            "simulation_runs", token, params={"order": "created_at.desc", "limit": "500"}
        )
        for row in run_rows:
            self.local_db.upsert_run(
                SimulationRun(
                    id=str(row["id"]),
                    user_id=str(row["user_id"]),
                    gripper_type=str(row["gripper_type"]),
                    object_type=str(row["object_type"]),
                    requested_samples=int(row["requested_samples"]),
                    collected_samples=int(row["collected_samples"]),
                    success_count=int(row["success_count"]),
                    rejected_count=int(row["rejected_count"]),
                    seed=row.get("seed"),
                    headless=bool(row.get("headless", True)),
                    config_json=dict(row.get("config_json") or {}),
                    created_at=str(row["created_at"]),
                    synced=1,
                ),
                synced=1,
            )
        result.pulled_runs = len(run_rows)

        grasp_rows = self.supabase.select(
            "grasp_records", token, params={"order": "created_at.desc", "limit": "5000"}
        )
        pulled_grasps = [
            GraspRecord(
                id=str(row["id"]),
                run_id=str(row.get("run_id") or ""),
                user_id=str(row["user_id"]),
                gripper_type=str(row["gripper_type"]),
                object_type=str(row["object_type"]),
                arm_base_index=int(row["arm_base_index"]),
                arm_reachable=bool(row.get("arm_reachable", int(row["arm_base_index"]) >= 0)),
                x=float(row["x"]),
                y=float(row["y"]),
                z=float(row["z"]),
                roll=float(row["roll"]),
                pitch=float(row["pitch"]),
                yaw=float(row["yaw"]),
                approach_x=float(row.get("approach_x") or 0.0),
                approach_y=float(row.get("approach_y") or 0.0),
                approach_z=float(row.get("approach_z") or 0.0),
                approach_roll=float(row.get("approach_roll") or 0.0),
                approach_pitch=float(row.get("approach_pitch") or 0.0),
                approach_yaw=float(row.get("approach_yaw") or 0.0),
                success=int(row["success"]),
                failure_reason=str(row.get("failure_reason") or ""),
                created_at=str(row["created_at"]),
                synced=1,
            )
            for row in grasp_rows
        ]
        self.local_db.upsert_grasp_records(pulled_grasps, synced=1)
        result.pulled_grasps = len(pulled_grasps)

        log_rows = self.supabase.select(
            "activity_logs", token, params={"order": "created_at.desc", "limit": "300"}
        )
        for row in log_rows:
            self.local_db.insert_activity_log(
                ActivityLog(
                    id=str(row["id"]),
                    user_id=str(row["user_id"]) if row.get("user_id") else None,
                    user_email=str(row.get("user_email") or ""),
                    action=str(row["action"]),
                    details=dict(row.get("details") or {}),
                    created_at=str(row["created_at"]),
                    synced=1,
                ),
                synced=1,
            )
        result.pulled_logs = len(log_rows)

        model_rows = self.supabase.select(
            "ml_models", token, params={"order": "created_at.desc", "limit": "200"}
        )
        for row in model_rows:
            self.local_db.upsert_ml_model(
                MLModelRecord(
                    id=str(row["id"]),
                    user_id=str(row["user_id"]),
                    model_name=str(row["model_name"]),
                    algorithm=str(row["algorithm"]),
                    gripper_type=str(row.get("gripper_type") or "all"),
                    object_type=str(row.get("object_type") or "all"),
                    train_samples=int(row.get("train_samples") or 0),
                    validation_accuracy=row.get("validation_accuracy"),
                    metrics_json=dict(row.get("metrics_json") or {}),
                    created_at=str(row["created_at"]),
                    synced=1,
                ),
                synced=1,
            )
        result.pulled_models = len(model_rows)

        return result

    # ------------------------------------------------------------------
    # Queries & Exports
    # ------------------------------------------------------------------
    def get_grasp_records(
        self,
        session: AuthSession,
        scope: str = "mine",
        result_filter: int | None = None,
        gripper_type: str | None = None,
        object_type: str | None = None,
        limit: int | None = None,
    ) -> list[GraspRecord]:
        target_uid = self._resolve_scope_user_id(session, scope)
        return self.local_db.list_grasp_records(
            user_id=target_uid,
            result_filter=result_filter,
            gripper_type=gripper_type,
            object_type=object_type,
            limit=limit,
        )

    def get_simulation_runs(self, session: AuthSession, scope: str = "mine") -> list[SimulationRun]:
        target_uid = self._resolve_scope_user_id(session, scope)
        return self.local_db.list_runs(user_id=target_uid)

    def get_activity_logs(self, session: AuthSession, scope: str = "mine", limit: int = 200) -> list[ActivityLog]:
        target_uid = self._resolve_scope_user_id(session, scope)
        return self.local_db.list_activity_logs(user_id=target_uid, limit=limit)

    def get_ml_models(self, session: AuthSession, scope: str = "mine") -> list[MLModelRecord]:
        target_uid = self._resolve_scope_user_id(session, scope)
        return self.local_db.list_ml_models(user_id=target_uid)

    def get_all_users(self, session: AuthSession) -> list[UserProfile]:
        if not session.user.is_admin:
            raise PermissionDeniedError("Only administrators can list all registered users.")
        return self.local_db.list_users()

    def build_summary_report(self, session: AuthSession, scope: str = "mine") -> dict[str, Any]:
        """Generate structured statistics for Dashboard and Reports views."""
        grasps = self.get_grasp_records(session, scope=scope)
        runs = self.get_simulation_runs(session, scope=scope)
        models = self.get_ml_models(session, scope=scope)
        logs = self.get_activity_logs(session, scope=scope, limit=50)

        total = len(grasps)
        successes = sum(1 for g in grasps if g.success == 1)
        by_pair: dict[str, dict[str, int]] = {}
        for g in grasps:
            key = f"{g.gripper_type} + {g.object_type}"
            bucket = by_pair.setdefault(key, {"total": 0, "success": 0})
            bucket["total"] += 1
            bucket["success"] += g.success

        latest_acc = None
        for m in models:
            if m.validation_accuracy is not None:
                latest_acc = m.validation_accuracy
                break

        return {
            "total_grasps": total,
            "successful_grasps": successes,
            "failed_grasps": total - successes,
            "success_rate": (successes / total * 100.0) if total else None,
            "total_runs": len(runs),
            "trained_models": len(models),
            "latest_validation_accuracy": latest_acc,
            "breakdown_by_pair": by_pair,
            "recent_logs": logs[:10],
        }

    def export_grasps_dataframe(
        self,
        session: AuthSession,
        scope: str = "mine",
        gripper_type: str | None = None,
        object_type: str | None = None,
    ) -> pd.DataFrame:
        """Return a 7-column pandas DataFrame (6D pose features + binary success)."""
        records = self.get_grasp_records(
            session,
            scope=scope,
            gripper_type=gripper_type,
            object_type=object_type,
        )
        columns = ["x", "y", "z", "roll", "pitch", "yaw", "success"]
        if not records:
            return pd.DataFrame(columns=columns)
        return pd.DataFrame([r.to_feature_dict() for r in records], columns=columns)

    def export_grasps_csv(
        self,
        session: AuthSession,
        output_path: Path,
        scope: str = "mine",
        include_metadata: bool = False,
    ) -> Path:
        """Export user-scoped (or admin global) grasps from SQLite to a CSV file."""
        records = self.get_grasp_records(session, scope=scope)
        if include_metadata:
            rows = [
                {
                    "id": r.id,
                    "owner_email": r.owner_email,
                    "gripper_type": r.gripper_type,
                    "object_type": r.object_type,
                    "arm_reachable": r.arm_reachable,
                    "arm_base_index": r.arm_base_index,
                    "x": r.x,
                    "y": r.y,
                    "z": r.z,
                    "roll": r.roll,
                    "pitch": r.pitch,
                    "yaw": r.yaw,
                    "success": r.success,
                    "failure_reason": r.failure_reason,
                    "created_at": r.created_at,
                }
                for r in records
            ]
            df = pd.DataFrame(rows)
        else:
            df = self.export_grasps_dataframe(session, scope=scope)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        return out
