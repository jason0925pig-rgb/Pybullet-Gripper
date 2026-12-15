"""Local SQLite storage manager for offline persistence and Supabase sync cache."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import hmac
import json
from pathlib import Path
import secrets
import sqlite3
from typing import Any, Iterator, Sequence

from src.model.entities import (
    ActivityLog,
    GraspRecord,
    MLModelRecord,
    SimulationRun,
    UserProfile,
    utc_now_iso,
)
from src.utils.exceptions import StorageError


_PBKDF2_ITERATIONS = 120_000


def hash_password(password: str, salt_hex: str | None = None) -> tuple[str, str]:
    """Hash a password with PBKDF2-HMAC-SHA256 and a random per-user salt."""
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    return digest.hex(), salt.hex()


def verify_password(password: str, expected_hash: str, salt_hex: str) -> bool:
    """Verify a password against a stored PBKDF2 hash in constant time."""
    if not expected_hash or not salt_hex:
        return False
    candidate, _ = hash_password(password, salt_hex=salt_hex)
    return hmac.compare_digest(candidate, expected_hash)


class LocalDatabase:
    """SQLite persistence layer storing user profiles, runs, grasps, logs, and ML metadata."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise StorageError(f"SQLite database error: {exc}") from exc
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users_cache (
                    id TEXT PRIMARY KEY,
                    email TEXT NOT NULL UNIQUE,
                    display_name TEXT NOT NULL DEFAULT '',
                    role TEXT NOT NULL DEFAULT 'user',
                    password_hash TEXT NOT NULL DEFAULT '',
                    salt TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    last_login_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS simulation_runs (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    gripper_type TEXT NOT NULL,
                    object_type TEXT NOT NULL,
                    requested_samples INTEGER NOT NULL,
                    collected_samples INTEGER NOT NULL,
                    success_count INTEGER NOT NULL,
                    rejected_count INTEGER NOT NULL,
                    seed INTEGER,
                    headless INTEGER NOT NULL DEFAULT 1,
                    config_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    synced INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (user_id) REFERENCES users_cache(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS grasp_records (
                    id TEXT PRIMARY KEY,
                    run_id TEXT,
                    user_id TEXT NOT NULL,
                    gripper_type TEXT NOT NULL,
                    object_type TEXT NOT NULL,
                    arm_base_index INTEGER NOT NULL,
                    arm_reachable INTEGER NOT NULL DEFAULT 0,
                    x REAL NOT NULL,
                    y REAL NOT NULL,
                    z REAL NOT NULL,
                    roll REAL NOT NULL,
                    pitch REAL NOT NULL,
                    yaw REAL NOT NULL,
                    approach_x REAL DEFAULT 0.0,
                    approach_y REAL DEFAULT 0.0,
                    approach_z REAL DEFAULT 0.0,
                    approach_roll REAL DEFAULT 0.0,
                    approach_pitch REAL DEFAULT 0.0,
                    approach_yaw REAL DEFAULT 0.0,
                    success INTEGER NOT NULL,
                    failure_reason TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    synced INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (run_id) REFERENCES simulation_runs(id) ON DELETE CASCADE,
                    FOREIGN KEY (user_id) REFERENCES users_cache(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS activity_logs (
                    id TEXT PRIMARY KEY,
                    user_id TEXT,
                    user_email TEXT NOT NULL DEFAULT '',
                    action TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    synced INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS ml_models (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    algorithm TEXT NOT NULL,
                    gripper_type TEXT NOT NULL DEFAULT 'all',
                    object_type TEXT NOT NULL DEFAULT 'all',
                    train_samples INTEGER NOT NULL DEFAULT 0,
                    validation_accuracy REAL,
                    metrics_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    synced INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (user_id) REFERENCES users_cache(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_local_grasps_user
                    ON grasp_records(user_id, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_local_runs_user
                    ON simulation_runs(user_id, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_local_logs_user
                    ON activity_logs(user_id, created_at DESC);
                """
            )
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(grasp_records)").fetchall()
            }
            if "arm_reachable" not in cols:
                conn.execute(
                    "ALTER TABLE grasp_records ADD COLUMN arm_reachable INTEGER NOT NULL DEFAULT 0;"
                )

    # ------------------------------------------------------------------
    # Users cache
    # ------------------------------------------------------------------
    def upsert_user(self, profile: UserProfile, password: str | None = None) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT password_hash, salt FROM users_cache WHERE id = ?",
                (profile.id,),
            ).fetchone()
            pw_hash = existing["password_hash"] if existing else ""
            salt = existing["salt"] if existing else ""
            if password is not None:
                pw_hash, salt = hash_password(password)
            conn.execute(
                """
                INSERT INTO users_cache
                    (id, email, display_name, role, password_hash, salt, created_at, last_login_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    email = excluded.email,
                    display_name = excluded.display_name,
                    role = excluded.role,
                    password_hash = CASE WHEN excluded.password_hash <> '' THEN excluded.password_hash ELSE users_cache.password_hash END,
                    salt = CASE WHEN excluded.salt <> '' THEN excluded.salt ELSE users_cache.salt END,
                    last_login_at = excluded.last_login_at
                """,
                (
                    profile.id,
                    profile.email.lower(),
                    profile.display_name,
                    profile.role,
                    pw_hash,
                    salt,
                    profile.created_at or now,
                    now,
                ),
            )

    def authenticate_offline(self, email: str, password: str) -> UserProfile | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users_cache WHERE lower(email) = lower(?)",
                (email.strip(),),
            ).fetchone()
        if row is None:
            return None
        if not verify_password(password, row["password_hash"], row["salt"]):
            return None
        return UserProfile(
            id=row["id"],
            email=row["email"],
            display_name=row["display_name"],
            role=row["role"],
            created_at=row["created_at"],
        )

    def list_users(self) -> list[UserProfile]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, email, display_name, role, created_at FROM users_cache ORDER BY created_at DESC"
            ).fetchall()
        return [
            UserProfile(
                id=row["id"],
                email=row["email"],
                display_name=row["display_name"],
                role=row["role"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Simulation runs & Grasp records
    # ------------------------------------------------------------------
    def upsert_run(self, run: SimulationRun, synced: int | None = None) -> None:
        flag = run.synced if synced is None else synced
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO simulation_runs
                    (id, user_id, gripper_type, object_type, requested_samples,
                     collected_samples, success_count, rejected_count, seed,
                     headless, config_json, created_at, synced)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    collected_samples = excluded.collected_samples,
                    success_count = excluded.success_count,
                    rejected_count = excluded.rejected_count,
                    synced = MAX(simulation_runs.synced, excluded.synced)
                """,
                (
                    run.id,
                    run.user_id,
                    run.gripper_type,
                    run.object_type,
                    run.requested_samples,
                    run.collected_samples,
                    run.success_count,
                    run.rejected_count,
                    run.seed,
                    int(bool(run.headless)),
                    json.dumps(run.config_json),
                    run.created_at,
                    flag,
                ),
            )

    def upsert_grasp_records(self, records: list[GraspRecord], synced: int | None = None) -> None:
        if not records:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO grasp_records
                    (id, run_id, user_id, gripper_type, object_type, arm_base_index,
                     arm_reachable, x, y, z, roll, pitch, yaw,
                     approach_x, approach_y, approach_z,
                     approach_roll, approach_pitch, approach_yaw,
                     success, failure_reason, created_at, synced)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    synced = MAX(grasp_records.synced, excluded.synced)
                """,
                [
                    (
                        rec.id,
                        rec.run_id,
                        rec.user_id,
                        rec.gripper_type,
                        rec.object_type,
                        rec.arm_base_index,
                        int(bool(rec.arm_reachable)),
                        rec.x,
                        rec.y,
                        rec.z,
                        rec.roll,
                        rec.pitch,
                        rec.yaw,
                        rec.approach_x,
                        rec.approach_y,
                        rec.approach_z,
                        rec.approach_roll,
                        rec.approach_pitch,
                        rec.approach_yaw,
                        int(rec.success),
                        rec.failure_reason,
                        rec.created_at,
                        rec.synced if synced is None else synced,
                    )
                    for rec in records
                ],
            )

    def list_runs(
        self,
        user_id: str | None = None,
        gripper_type: str | None = None,
        object_type: str | None = None,
        ascending: bool = False,
    ) -> list[SimulationRun]:
        clauses: list[str] = []
        params: list[Any] = []
        if user_id is not None:
            clauses.append("r.user_id = ?")
            params.append(user_id)
        if gripper_type and gripper_type.lower() != "all":
            clauses.append("r.gripper_type = ?")
            params.append(gripper_type)
        if object_type and object_type.lower() != "all":
            clauses.append("r.object_type = ?")
            params.append(object_type)

        sql = """
            SELECT r.*, COALESCE(u.email, '') AS owner_email
            FROM simulation_runs r
            LEFT JOIN users_cache u ON r.user_id = u.id
        """
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        order = "ASC" if ascending else "DESC"
        sql += f" ORDER BY r.created_at {order}"
        with self._connect() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [
            SimulationRun(
                id=row["id"],
                user_id=row["user_id"],
                gripper_type=row["gripper_type"],
                object_type=row["object_type"],
                requested_samples=row["requested_samples"],
                collected_samples=row["collected_samples"],
                success_count=row["success_count"],
                rejected_count=row["rejected_count"],
                seed=row["seed"],
                headless=bool(row["headless"]),
                config_json=json.loads(row["config_json"] or "{}"),
                created_at=row["created_at"],
                synced=row["synced"],
                owner_email=row["owner_email"],
            )
            for row in rows
        ]

    def list_grasp_records(
        self,
        user_id: str | None = None,
        result_filter: int | None = None,
        gripper_type: str | None = None,
        object_type: str | None = None,
        run_ids: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> list[GraspRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if user_id is not None:
            clauses.append("g.user_id = ?")
            params.append(user_id)
        if result_filter is not None:
            clauses.append("g.success = ?")
            params.append(int(result_filter))
        if gripper_type and gripper_type.lower() != "all":
            clauses.append("g.gripper_type = ?")
            params.append(gripper_type)
        if object_type and object_type.lower() != "all":
            clauses.append("g.object_type = ?")
            params.append(object_type)
        if run_ids is not None:
            clean_ids = [str(rid) for rid in run_ids if rid]
            if not clean_ids:
                return []
            placeholders = ",".join("?" for _ in clean_ids)
            clauses.append(f"g.run_id IN ({placeholders})")
            params.extend(clean_ids)

        sql = """
            SELECT g.*, COALESCE(u.email, '') AS owner_email
            FROM grasp_records g
            LEFT JOIN users_cache u ON g.user_id = u.id
        """
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY g.created_at DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))

        with self._connect() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [self._row_to_grasp(row) for row in rows]

    def get_grasp_record_by_id(self, record_id: str) -> GraspRecord | None:
        """Look up a single grasp record by UUID for 3D GUI replay."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT g.*, COALESCE(u.email, '') AS owner_email
                FROM grasp_records g
                LEFT JOIN users_cache u ON g.user_id = u.id
                WHERE g.id = ?
                """,
                (record_id,),
            ).fetchone()
        return self._row_to_grasp(row) if row is not None else None

    @staticmethod
    def _row_to_grasp(row: sqlite3.Row) -> GraspRecord:
        return GraspRecord(
            id=row["id"],
            run_id=row["run_id"] or "",
            user_id=row["user_id"],
            gripper_type=row["gripper_type"],
            object_type=row["object_type"],
            arm_base_index=row["arm_base_index"],
            arm_reachable=bool(row["arm_reachable"]),
            x=float(row["x"]),
            y=float(row["y"]),
            z=float(row["z"]),
            roll=float(row["roll"]),
            pitch=float(row["pitch"]),
            yaw=float(row["yaw"]),
            approach_x=float(row["approach_x"] or 0.0),
            approach_y=float(row["approach_y"] or 0.0),
            approach_z=float(row["approach_z"] or 0.0),
            approach_roll=float(row["approach_roll"] or 0.0),
            approach_pitch=float(row["approach_pitch"] or 0.0),
            approach_yaw=float(row["approach_yaw"] or 0.0),
            success=int(row["success"]),
            failure_reason=row["failure_reason"] or "",
            created_at=row["created_at"],
            synced=int(row["synced"]),
            owner_email=row["owner_email"],
        )

    # ------------------------------------------------------------------
    # Activity logs & ML model metadata
    # ------------------------------------------------------------------
    def insert_activity_log(self, log: ActivityLog, synced: int | None = None) -> None:
        flag = log.synced if synced is None else synced
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO activity_logs
                    (id, user_id, user_email, action, details_json, created_at, synced)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    synced = MAX(activity_logs.synced, excluded.synced)
                """,
                (
                    log.id,
                    log.user_id,
                    log.user_email,
                    log.action,
                    json.dumps(log.details),
                    log.created_at,
                    flag,
                ),
            )

    def list_activity_logs(self, user_id: str | None = None, limit: int = 200) -> list[ActivityLog]:
        sql = "SELECT * FROM activity_logs"
        params: list[Any] = []
        if user_id is not None:
            sql += " WHERE user_id = ?"
            params.append(user_id)
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [
            ActivityLog(
                id=row["id"],
                user_id=row["user_id"],
                user_email=row["user_email"],
                action=row["action"],
                details=json.loads(row["details_json"] or "{}"),
                created_at=row["created_at"],
                synced=int(row["synced"]),
            )
            for row in rows
        ]

    def list_ml_models(self, user_id: str | None = None) -> list[MLModelRecord]:
        sql = """
            SELECT m.*, COALESCE(u.email, '') AS owner_email
            FROM ml_models m
            LEFT JOIN users_cache u ON m.user_id = u.id
        """
        params: tuple[Any, ...] = ()
        if user_id is not None:
            sql += " WHERE m.user_id = ?"
            params = (user_id,)
        sql += " ORDER BY m.created_at DESC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            MLModelRecord(
                id=row["id"],
                user_id=row["user_id"],
                model_name=row["model_name"],
                algorithm=row["algorithm"],
                gripper_type=row["gripper_type"],
                object_type=row["object_type"],
                train_samples=int(row["train_samples"]),
                validation_accuracy=row["validation_accuracy"],
                metrics_json=json.loads(row["metrics_json"] or "{}"),
                created_at=row["created_at"],
                synced=int(row["synced"]),
                owner_email=row["owner_email"],
            )
            for row in rows
        ]

    def upsert_ml_model(self, model: MLModelRecord, synced: int | None = None) -> None:
        flag = model.synced if synced is None else synced
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO ml_models
                    (id, user_id, model_name, algorithm, gripper_type, object_type,
                     train_samples, validation_accuracy, metrics_json, created_at, synced)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    model_name = excluded.model_name,
                    validation_accuracy = excluded.validation_accuracy,
                    metrics_json = excluded.metrics_json,
                    synced = excluded.synced
                """,
                (
                    model.id,
                    model.user_id,
                    model.model_name,
                    model.algorithm,
                    model.gripper_type,
                    model.object_type,
                    model.train_samples,
                    model.validation_accuracy,
                    json.dumps(model.metrics_json),
                    model.created_at,
                    flag,
                ),
            )

    def get_ml_model_by_id(self, model_id: str) -> MLModelRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT m.*, COALESCE(u.email, '') AS owner_email
                FROM ml_models m
                LEFT JOIN users_cache u ON m.user_id = u.id
                WHERE m.id = ?
                """,
                (model_id,),
            ).fetchone()
        if row is None:
            return None
        return MLModelRecord(
            id=row["id"],
            user_id=row["user_id"],
            model_name=row["model_name"],
            algorithm=row["algorithm"],
            gripper_type=row["gripper_type"],
            object_type=row["object_type"],
            train_samples=int(row["train_samples"]),
            validation_accuracy=row["validation_accuracy"],
            metrics_json=json.loads(row["metrics_json"] or "{}"),
            created_at=row["created_at"],
            synced=int(row["synced"]),
            owner_email=row["owner_email"],
        )

    def get_unsynced_ml_models(self, user_id: str) -> list[MLModelRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM ml_models WHERE user_id = ? AND synced = 0 ORDER BY created_at ASC",
                (user_id,),
            ).fetchall()
        return [
            MLModelRecord(
                id=row["id"],
                user_id=row["user_id"],
                model_name=row["model_name"],
                algorithm=row["algorithm"],
                gripper_type=row["gripper_type"],
                object_type=row["object_type"],
                train_samples=int(row["train_samples"]),
                validation_accuracy=row["validation_accuracy"],
                metrics_json=json.loads(row["metrics_json"] or "{}"),
                created_at=row["created_at"],
                synced=0,
            )
            for row in rows
        ]

    def get_unsynced_runs(self, user_id: str) -> list[SimulationRun]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM simulation_runs WHERE user_id = ? AND synced = 0 ORDER BY created_at ASC",
                (user_id,),
            ).fetchall()
        return [
            SimulationRun(
                id=row["id"],
                user_id=row["user_id"],
                gripper_type=row["gripper_type"],
                object_type=row["object_type"],
                requested_samples=row["requested_samples"],
                collected_samples=row["collected_samples"],
                success_count=row["success_count"],
                rejected_count=row["rejected_count"],
                seed=row["seed"],
                headless=bool(row["headless"]),
                config_json=json.loads(row["config_json"] or "{}"),
                created_at=row["created_at"],
                synced=0,
            )
            for row in rows
        ]

    def get_unsynced_grasps(self, user_id: str) -> list[GraspRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM grasp_records WHERE user_id = ? AND synced = 0 ORDER BY created_at ASC",
                (user_id,),
            ).fetchall()
        return [
            GraspRecord(
                id=row["id"],
                run_id=row["run_id"] or "",
                user_id=row["user_id"],
                gripper_type=row["gripper_type"],
                object_type=row["object_type"],
                arm_base_index=row["arm_base_index"],
                arm_reachable=bool(row["arm_reachable"]),
                x=float(row["x"]),
                y=float(row["y"]),
                z=float(row["z"]),
                roll=float(row["roll"]),
                pitch=float(row["pitch"]),
                yaw=float(row["yaw"]),
                approach_x=float(row["approach_x"] or 0.0),
                approach_y=float(row["approach_y"] or 0.0),
                approach_z=float(row["approach_z"] or 0.0),
                approach_roll=float(row["approach_roll"] or 0.0),
                approach_pitch=float(row["approach_pitch"] or 0.0),
                approach_yaw=float(row["approach_yaw"] or 0.0),
                success=int(row["success"]),
                failure_reason=row["failure_reason"] or "",
                created_at=row["created_at"],
                synced=0,
            )
            for row in rows
        ]

    def get_unsynced_logs(self, user_id: str) -> list[ActivityLog]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM activity_logs WHERE user_id = ? AND synced = 0 ORDER BY created_at ASC",
                (user_id,),
            ).fetchall()
        return [
            ActivityLog(
                id=row["id"],
                user_id=row["user_id"],
                user_email=row["user_email"],
                action=row["action"],
                details=json.loads(row["details_json"] or "{}"),
                created_at=row["created_at"],
                synced=0,
            )
            for row in rows
        ]

    def mark_synced(self, table: str, ids: list[str]) -> None:
        if table not in {"simulation_runs", "grasp_records", "activity_logs", "ml_models"} or not ids:
            return
        placeholders = ",".join("?" for _ in ids)
        with self._connect() as conn:
            conn.execute(f"UPDATE {table} SET synced = 1 WHERE id IN ({placeholders})", tuple(ids))
