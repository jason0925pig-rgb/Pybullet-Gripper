"""Main MVC Controller coordinating Model services and View callbacks."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import pandas as pd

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
from src.model.grippers import GRIPPER_REGISTRY
from src.model.ml_service import GraspMLService
from src.model.objects import OBJECT_REGISTRY
from src.model.simulator import CancelCheck, GraspSimulator, ProgressCallback
from src.model.sync_repository import (
    SyncRepository,
    SyncResult,
    format_log_summary,
    infer_log_metadata,
)
from src.utils.config import AppConfig, load_config
from src.utils.exceptions import AuthenticationError, PermissionDeniedError, StorageError, ValidationError


class AppController:
    """Intermediary between PyQt6 Views and Model/Persistence/PyBullet layers."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or load_config()
        self.local_db = LocalDatabase(self.config.db_path)
        self.auth_service = AuthService(self.config, self.local_db)
        self.repository = SyncRepository(self.config, self.local_db)
        self.simulator = GraspSimulator()
        self.ml_service = GraspMLService(self.config, self.simulator)
        self.session: AuthSession | None = None

    def _require_session(self) -> AuthSession:
        if self.session is None:
            raise AuthenticationError("You must be signed in to perform this action.")
        return self.session

    # ------------------------------------------------------------------
    # Authentication & Session Lifecycle
    # ------------------------------------------------------------------
    def register(self, email: str, password: str, display_name: str = "") -> tuple[AuthSession, str]:
        """Register a new email+password account in Supabase and cache locally."""
        session = self.auth_service.register(email, password, display_name)
        self.session = session
        sync_note = self._safe_sync_note(session)
        return session, sync_note

    def login(self, email: str, password: str) -> tuple[AuthSession, str]:
        """Sign in with email+password (Supabase primary, SQLite cache fallback)."""
        session = self.auth_service.login(email, password)
        self.session = session
        sync_note = self._safe_sync_note(session)
        return session, sync_note

    def login_recovery(self, identifier: str, password: str) -> tuple[AuthSession, str]:
        """Sign into administrator recovery mode (--recovery CLI)."""
        session = self.auth_service.login_recovery(identifier, password)
        self.session = session
        sync_note = self._safe_sync_note(session)
        return session, sync_note

    def _safe_sync_note(self, session: AuthSession) -> str:
        if session.offline:
            return "Offline mode (local SQLite)."
        try:
            res = self.repository.sync_with_cloud(session)
            return (
                f"Cloud synced (pushed {res.pushed_grasps} grasps, "
                f"pulled {res.pulled_grasps} grasps)."
            )
        except StorageError as exc:
            self.record_system_error("Sync", exc, action="initial_sync_failed")
            return f"Connected to Supabase (initial sync warning: {exc})."

    def record_system_error(
        self,
        module: str,
        error: Exception | str,
        *,
        action: str = "system_error",
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Best-effort MVC error logging hook used by Controller and background GUI workers."""
        try:
            user_email = self.session.user.email if self.session is not None else "anonymous"
            self.repository.log_error(
                self.session,
                module=module,
                action=action,
                error=error,
                user_email=user_email,
                extra=extra,
            )
        except Exception:
            pass

    def sync_now(self) -> SyncResult:
        """Manually synchronize local SQLite and remote Supabase."""
        session = self._require_session()
        try:
            result = self.repository.sync_with_cloud(session)
            if result.warning:
                self.repository.record_log_event(
                    session,
                    action="sync_skipped",
                    module="Sync",
                    level="WARNING",
                    details={"message": result.warning},
                )
            else:
                self.repository.record_log_event(
                    session,
                    action="sync_completed",
                    module="Sync",
                    level="INFO",
                    details={
                        "pushed_runs": result.pushed_runs,
                        "pushed_grasps": result.pushed_grasps,
                        "pushed_models": result.pushed_models,
                        "pulled_runs": result.pulled_runs,
                        "pulled_grasps": result.pulled_grasps,
                        "pulled_models": result.pulled_models,
                    },
                )
            return result
        except Exception as exc:
            self.record_system_error("Sync", exc, action="sync_failed")
            raise

    def logout(self) -> None:
        """Sign out and clear active session."""
        if self.session is not None:
            self.auth_service.logout(self.session)
            self.session = None

    # ------------------------------------------------------------------
    # Simulation & Replay
    # ------------------------------------------------------------------
    @staticmethod
    def available_grippers() -> list[tuple[str, str]]:
        """Return [(gripper_type, display_name), ...] — KUKA arm combos only."""
        return [(key, cls.spec.display_name) for key, cls in GRIPPER_REGISTRY.items()]

    @staticmethod
    def available_objects() -> list[tuple[str, str]]:
        """Return [(object_type, display_name), ...]."""
        return [(key, cls.spec.display_name) for key, cls in OBJECT_REGISTRY.items()]

    def run_simulation(
        self,
        gripper_type: str,
        object_type: str,
        n_samples: int,
        seed: int | None = None,
        progress_callback: ProgressCallback | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> tuple[SimulationRun, list[GraspRecord], str]:
        """Validate inputs, run headless PyBullet KUKA collection, and persist results."""
        session = self._require_session()
        try:
            if gripper_type not in GRIPPER_REGISTRY:
                raise ValidationError("Please select a valid KUKA + Gripper configuration.")
            if object_type not in OBJECT_REGISTRY:
                raise ValidationError("Please select a valid target object.")
            if not (1 <= int(n_samples) <= 10000):
                raise ValidationError("Sample count must be between 1 and 10,000.")

            run, records = self.simulator.collect_dataset(
                user_id=session.user.id,
                gripper_type=gripper_type,
                object_type=object_type,
                n_samples=int(n_samples),
                seed=seed,
                headless=True,
                progress_callback=progress_callback,
                cancel_check=cancel_check,
            )
            persist_msg = self.repository.save_simulation_results(session, run, records)
            return run, records, persist_msg
        except Exception as exc:
            self.record_system_error(
                "Simulation",
                exc,
                action="simulation_failed",
                extra={"gripper_type": gripper_type, "object_type": object_type, "n_samples": n_samples},
            )
            raise

    def replay_record(self, record: GraspRecord) -> tuple[int, str]:
        """Launch a 3D PyBullet GUI replay for a specific recorded grasp."""
        session = self._require_session()
        try:
            if not session.user.is_admin and record.user_id != session.user.id:
                raise PermissionDeniedError("You can only replay your own grasp records.")
            return self.simulator.replay_record(record)
        except Exception as exc:
            self.record_system_error(
                "Replay",
                exc,
                action="replay_failed",
                extra={"record_id": record.id, "gripper_type": record.gripper_type},
            )
            raise

    # ------------------------------------------------------------------
    # Dataset, Reports, Admin & ML Hooks
    # ------------------------------------------------------------------
    def get_grasp_records(
        self,
        scope: str = "mine",
        result_filter: int | None = None,
        gripper_type: str | None = None,
        object_type: str | None = None,
        limit: int | None = None,
    ) -> list[GraspRecord]:
        session = self._require_session()
        return self.repository.get_grasp_records(
            session,
            scope=scope,
            result_filter=result_filter,
            gripper_type=gripper_type,
            object_type=object_type,
            limit=limit,
        )

    def get_dashboard_summary(self, scope: str = "mine") -> dict[str, Any]:
        session = self._require_session()
        return self.repository.build_summary_report(session, scope=scope)

    def export_dataset_csv(
        self,
        output_path: Path,
        scope: str = "mine",
        include_metadata: bool = False,
    ) -> Path:
        session = self._require_session()
        try:
            return self.repository.export_grasps_csv(
                session,
                output_path=output_path,
                scope=scope,
                include_metadata=include_metadata,
            )
        except Exception as exc:
            self.record_system_error(
                "Dataset",
                exc,
                action="export_failed",
                extra={"scope": scope, "output_path": str(output_path)},
            )
            raise

    def get_ml_training_dataframe(
        self,
        gripper_type: str | None = None,
        object_type: str | None = None,
    ) -> pd.DataFrame:
        """Provide clean 7-column DataFrame hook for teammate's ML module."""
        session = self._require_session()
        return self.repository.export_grasps_dataframe(
            session,
            scope="mine",
            gripper_type=gripper_type,
            object_type=object_type,
        )

    def get_ml_models(self, scope: str = "mine") -> list[MLModelRecord]:
        session = self._require_session()
        return self.repository.get_ml_models(session, scope=scope)

    def available_ml_algorithms(self) -> list[tuple[str, str]]:
        """Return [(model_id, display_name)] for ML classifier selection."""
        return self.ml_service.list_algorithms()

    def available_ml_datasets(self) -> list[tuple[str, str]]:
        """Return SQLite dataset selector options."""
        return self.ml_service.list_datasets()

    def available_ml_runs(self, dataset_key: str) -> list[SimulationRun]:
        """Return the signed-in user's simulation runs matching the selected dataset pairing."""
        session = self._require_session()
        g_type, o_type = self.ml_service.parse_dataset_key(dataset_key)
        return self.repository.get_simulation_runs(
            session,
            scope="mine",
            gripper_type=g_type,
            object_type=o_type,
            ascending=True,
        )

    def get_ml_dataset_summary(
        self,
        dataset_key: str,
        run_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Inspect sample readiness and class balance in SQLite for the chosen pairing/runs."""
        session = self._require_session()
        g_type, o_type = self.ml_service.parse_dataset_key(dataset_key)
        df = self.repository.export_grasps_dataframe(
            session,
            scope="mine",
            gripper_type=g_type,
            object_type=o_type,
            run_ids=run_ids,
        )
        return self.ml_service.inspect_dataset(dataset_key, sqlite_df=df)

    def has_local_ml_checkpoint(self, model: MLModelRecord) -> bool:
        """Return True if trained estimator weights exist locally on disk."""
        return self.ml_service.has_local_checkpoint(model)

    def train_ml_model(
        self,
        dataset_key: str,
        algorithm_id: str,
        seed: int = 42,
        run_ids: Sequence[str] | None = None,
        custom_model_name: str | None = None,
    ) -> tuple[MLModelRecord, str]:
        """Train an ML grasp classifier on balanced SQLite grasp records from selected runs."""
        session = self._require_session()
        try:
            g_type, o_type = self.ml_service.parse_dataset_key(dataset_key)
            df = self.repository.export_grasps_dataframe(
                session,
                scope="mine",
                gripper_type=g_type,
                object_type=o_type,
                run_ids=run_ids,
            )
            model = self.ml_service.train_from_sqlite(
                session.user.id,
                df=df,
                algorithm_id=algorithm_id,
                gripper_type=g_type,
                object_type=o_type,
                seed=seed,
            )
            clean_custom = " ".join((custom_model_name or "").split())[:80]
            if clean_custom:
                model.model_name = clean_custom
            if run_ids is not None:
                model.metrics_json = {
                    **(model.metrics_json or {}),
                    "selected_run_ids": [str(r) for r in run_ids],
                }

            sync_note = self.repository.save_ml_model(session, model, log_action="ml_model_trained")
            return model, sync_note
        except Exception as exc:
            self.record_system_error(
                "ML",
                exc,
                action="ml_training_failed",
                extra={"dataset_key": dataset_key, "algorithm_id": algorithm_id},
            )
            raise

    def rename_ml_model(self, model_id: str, new_name: str) -> tuple[MLModelRecord, str]:
        """Update a trained ML model's display name in SQLite and sync to Supabase."""
        session = self._require_session()
        try:
            model = self.local_db.get_ml_model_by_id(model_id)
            if model is None:
                raise ValidationError("Selected ML model was not found in SQLite.")
            if not session.user.is_admin and model.user_id != session.user.id:
                raise PermissionDeniedError("You can only rename your own trained models.")
            cleaned_name = " ".join(str(new_name).split())[:80]
            if not cleaned_name:
                raise ValidationError("Model name cannot be empty.")

            updated = MLModelRecord(
                id=model.id,
                user_id=model.user_id,
                model_name=cleaned_name,
                algorithm=model.algorithm,
                gripper_type=model.gripper_type,
                object_type=model.object_type,
                train_samples=model.train_samples,
                validation_accuracy=model.validation_accuracy,
                metrics_json=dict(model.metrics_json or {}),
                created_at=model.created_at,
                synced=0,
                owner_email=model.owner_email,
            )
            sync_note = self.repository.save_ml_model(
                session,
                updated,
                log_action="ml_model_renamed",
                log_details={
                    "level": "INFO",
                    "module": "ML",
                    "model_id": updated.id,
                    "previous_name": model.model_name,
                    "model_name": cleaned_name,
                },
            )
            return updated, sync_note
        except Exception as exc:
            self.record_system_error(
                "ML",
                exc,
                action="ml_rename_failed",
                extra={"model_id": model_id},
            )
            raise

    def test_ml_model(self, model_id: str, n_trials: int = 10) -> tuple[dict[str, Any], str]:
        """Evaluate a trained ML model on >= 10 unseen PyBullet grasps."""
        session = self._require_session()
        try:
            model = self.local_db.get_ml_model_by_id(model_id)
            if model is None:
                raise ValidationError("Selected ML model was not found in SQLite.")
            if not session.user.is_admin and model.user_id != session.user.id:
                raise PermissionDeniedError("You can only test your own trained models.")

            updated_model, result = self.ml_service.test_model_record(model, n_trials=int(n_trials))
            sync_note = self.repository.save_ml_model(
                session,
                updated_model,
                log_action="ml_model_tested",
                log_details={
                    "model_id": updated_model.id,
                    "model_name": updated_model.model_name,
                    "n_trials": result["n_trials"],
                    "accuracy": result["accuracy"],
                    "physical_grasp_success_rate": result["physical_grasp_success_rate"],
                    "seed": result["seed"],
                },
            )
            return result, sync_note
        except Exception as exc:
            self.record_system_error(
                "ML",
                exc,
                action="ml_testing_failed",
                extra={"model_id": model_id, "n_trials": n_trials},
            )
            raise

    def save_ml_test_summary(self, model_id: str, updated_meta: dict[str, Any], test_result: dict[str, Any]) -> str:
        """Persist updated test history produced by an isolated --worker-ml-test subprocess."""
        session = self._require_session()
        try:
            model = self.local_db.get_ml_model_by_id(model_id)
            if model is None:
                raise ValidationError("Selected ML model was not found in SQLite.")
            if not session.user.is_admin and model.user_id != session.user.id:
                raise PermissionDeniedError("You can only update your own trained models.")

            updated = MLModelRecord(
                id=model.id,
                user_id=model.user_id,
                model_name=model.model_name,
                algorithm=model.algorithm,
                gripper_type=model.gripper_type,
                object_type=model.object_type,
                train_samples=model.train_samples,
                validation_accuracy=model.validation_accuracy,
                metrics_json=updated_meta,
                created_at=model.created_at,
                synced=0,
                owner_email=model.owner_email,
            )
            return self.repository.save_ml_model(
                session,
                updated,
                log_action="ml_model_tested",
                log_details={
                    "model_id": updated.id,
                    "model_name": updated.model_name,
                    "n_trials": test_result["n_trials"],
                    "accuracy": test_result["accuracy"],
                    "physical_grasp_success_rate": test_result["physical_grasp_success_rate"],
                    "seed": test_result["seed"],
                },
            )
        except Exception as exc:
            self.record_system_error(
                "ML",
                exc,
                action="ml_testing_failed",
                extra={"model_id": model_id},
            )
            raise

    def get_activity_logs(self, scope: str = "mine", limit: int = 200) -> list[ActivityLog]:
        session = self._require_session()
        return self.repository.get_activity_logs(session, scope=scope, limit=limit)

    def get_system_logs(
        self,
        scope: str = "mine",
        level_filter: str | None = None,
        limit: int = 200,
    ) -> list[ActivityLog]:
        """Return activity and error logs filtered by optional severity level."""
        session = self._require_session()
        return self.repository.get_system_logs(
            session,
            scope=scope,
            level_filter=level_filter,
            limit=limit,
        )

    @staticmethod
    def describe_log(log: ActivityLog) -> tuple[str, str, str]:
        """Return (level, module, summary_text) for rendering activity/system log entries."""
        level, module = infer_log_metadata(log.action, log.details)
        summary = format_log_summary(log.details)
        return level, module, summary

    def get_admin_overview(self) -> dict[str, Any]:
        """Return cross-user datasets, runs, logs, and profiles for Admin Console."""
        session = self._require_session()
        if not session.user.is_admin:
            raise PermissionDeniedError("Administrator access required.")
        users: list[UserProfile] = self.repository.get_all_users(session)
        runs = self.repository.get_simulation_runs(session, scope="all")
        grasps = self.repository.get_grasp_records(session, scope="all", limit=1000)
        logs = self.repository.get_activity_logs(session, scope="all", limit=200)
        summary = self.repository.build_summary_report(session, scope="all")
        return {
            "users": users,
            "runs": runs,
            "grasps": grasps,
            "logs": logs,
            "summary": summary,
        }
