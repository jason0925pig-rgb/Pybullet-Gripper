"""Main MVC Controller coordinating Model services and View callbacks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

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
from src.model.sync_repository import SyncRepository, SyncResult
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
            return f"Connected to Supabase (initial sync warning: {exc})."

    def sync_now(self) -> SyncResult:
        """Manually synchronize local SQLite and remote Supabase."""
        session = self._require_session()
        return self.repository.sync_with_cloud(session)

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

    def replay_record(self, record: GraspRecord) -> tuple[int, str]:
        """Launch a 3D PyBullet GUI replay for a specific recorded grasp."""
        session = self._require_session()
        if not session.user.is_admin and record.user_id != session.user.id:
            raise PermissionDeniedError("You can only replay your own grasp records.")
        return self.simulator.replay_record(record)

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
        return self.repository.export_grasps_csv(
            session,
            output_path=output_path,
            scope=scope,
            include_metadata=include_metadata,
        )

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
        """Return [(model_id, display_name)] matching ml_api.list_models()."""
        return self.ml_service.list_algorithms()

    def available_ml_datasets(self) -> list[tuple[str, str]]:
        """Return dataset selector options combining SQLite pairs and ml_api reference cohorts."""
        return self.ml_service.list_datasets()

    def get_ml_dataset_summary(self, dataset_key: str) -> dict[str, Any]:
        """Inspect sample readiness and class balance for the chosen dataset option."""
        session = self._require_session()
        mode, g_or_id, o_type = self.ml_service.parse_dataset_key(dataset_key)
        if mode == "sqlite":
            df = self.repository.export_grasps_dataframe(
                session,
                scope="mine",
                gripper_type=g_or_id,
                object_type=o_type,
            )
            return self.ml_service.inspect_dataset(dataset_key, sqlite_df=df)
        return self.ml_service.inspect_dataset(dataset_key)

    def has_local_ml_checkpoint(self, model: MLModelRecord) -> bool:
        """Return True if trained estimator weights exist locally on disk."""
        return self.ml_service.has_local_checkpoint(model)

    def train_ml_model(
        self,
        dataset_key: str,
        algorithm_id: str,
        seed: int = 42,
    ) -> tuple[MLModelRecord, str]:
        """Train an ML grasp classifier on SQLite records or a verified ml_api cohort."""
        session = self._require_session()
        mode, g_or_id, o_type = self.ml_service.parse_dataset_key(dataset_key)
        if mode == "ml_api":
            assert g_or_id is not None
            model = self.ml_service.train_from_ml_api(session.user.id, g_or_id, algorithm_id)
        else:
            recs = self.repository.get_grasp_records(
                session,
                scope="mine",
                gripper_type=g_or_id,
                object_type=o_type,
            )
            df = self.repository.export_grasps_dataframe(
                session,
                scope="mine",
                gripper_type=g_or_id,
                object_type=o_type,
            )
            resolved_g, resolved_o = g_or_id, o_type
            if (resolved_g is None or resolved_o is None) and recs:
                pair_counts: dict[tuple[str, str], int] = {}
                for rec in recs:
                    pair = (rec.gripper_type, rec.object_type)
                    pair_counts[pair] = pair_counts.get(pair, 0) + 1
                resolved_g, resolved_o = max(pair_counts, key=lambda k: pair_counts[k])
            model = self.ml_service.train_from_sqlite(
                session.user.id,
                df=df,
                algorithm_id=algorithm_id,
                gripper_type=resolved_g,
                object_type=resolved_o,
                seed=seed,
            )

        sync_note = self.repository.save_ml_model(session, model, log_action="ml_model_trained")
        return model, sync_note

    def test_ml_model(self, model_id: str, n_trials: int = 10) -> tuple[dict[str, Any], str]:
        """Evaluate a trained ML model on >= 10 unseen PyBullet grasps."""
        session = self._require_session()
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

    def save_ml_test_summary(self, model_id: str, updated_meta: dict[str, Any], test_result: dict[str, Any]) -> str:
        """Persist updated test history produced by an isolated --worker-ml-test subprocess."""
        session = self._require_session()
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

    def get_activity_logs(self, scope: str = "mine", limit: int = 200) -> list[ActivityLog]:
        session = self._require_session()
        return self.repository.get_activity_logs(session, scope=scope, limit=limit)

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
