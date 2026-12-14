"""Tests for SQLite persistence, RBAC permissions, sync repository, and MVC controller."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.controller.app_controller import AppController
from src.model.entities import AuthSession, GraspRecord, SimulationRun, UserProfile, new_uuid
from src.model.sync_repository import sanitize_log_details, sanitize_log_text
from src.utils.config import AppConfig
from src.utils.exceptions import AuthenticationError, PermissionDeniedError, StorageError, ValidationError


class FakeSupabaseClient:
    """In-memory stub simulating Supabase Auth + PostgREST with RLS behavior."""

    def __init__(self, admin_email: str) -> None:
        self.admin_email = admin_email.lower()
        self.users: dict[str, dict] = {}
        self.tokens: dict[str, str] = {}
        self.tables: dict[str, list[dict]] = {
            "profiles": [],
            "simulation_runs": [],
            "grasp_records": [],
            "activity_logs": [],
            "ml_models": [],
        }

    def sign_up(self, email: str, password: str, display_name: str = "") -> dict:
        key = email.lower()
        if key in self.users:
            raise AuthenticationError("User already registered")
        uid = new_uuid()
        role = "admin" if key == self.admin_email else "user"
        token = f"tok-{uid}"
        self.users[key] = {"id": uid, "password": password, "role": role}
        self.tokens[token] = uid
        self.tables["profiles"].append(
            {
                "id": uid,
                "email": key,
                "display_name": display_name or key.split("@")[0],
                "role": role,
                "created_at": "2026-12-14T14:00:00+00:00",
            }
        )
        return {
            "access_token": token,
            "refresh_token": f"ref-{uid}",
            "user": {"id": uid, "email": key, "user_metadata": {"display_name": display_name}},
        }

    def sign_in_with_password(self, email: str, password: str) -> dict:
        key = email.lower()
        u = self.users.get(key)
        if not u or u["password"] != password:
            raise AuthenticationError("Invalid login credentials")
        token = f"tok-{u['id']}"
        self.tokens[token] = u["id"]
        return {
            "access_token": token,
            "refresh_token": f"ref-{u['id']}",
            "user": {"id": u["id"], "email": key, "user_metadata": {}},
        }

    def sign_out(self, access_token: str) -> None:
        self.tokens.pop(access_token, None)

    def _caller(self, access_token: str) -> tuple[str, bool]:
        uid = self.tokens[access_token]
        prof = next(p for p in self.tables["profiles"] if p["id"] == uid)
        return uid, prof["role"] == "admin"

    def select(self, table: str, access_token: str, params: dict | None = None) -> list[dict]:
        uid, is_admin = self._caller(access_token)
        rows = self.tables[table]
        if not is_admin:
            id_key = "id" if table == "profiles" else "user_id"
            rows = [r for r in rows if r.get(id_key) == uid]
        if params:
            for key, val in params.items():
                if isinstance(val, str) and val.startswith("eq."):
                    target = val[3:]
                    rows = [r for r in rows if str(r.get(key)) == target]
        return [dict(r) for r in rows]

    def upsert(self, table: str, access_token: str, rows: list[dict], on_conflict: str = "id") -> list[dict]:
        uid, _ = self._caller(access_token)
        existing_by_id = {r["id"]: r for r in self.tables[table]}
        for row in rows:
            if row.get("user_id") and row["user_id"] != uid:
                raise PermissionDeniedError("RLS check failed")
            existing_by_id[row["id"]] = dict(row)
        self.tables[table] = list(existing_by_id.values())
        return rows


class StorageAndMVCTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.cfg = AppConfig(
            project_root=root,
            db_path=root / "data" / "test.db",
            supabase_url="https://example.supabase.co",
            supabase_key="test-key",
            admin_email="jason0925pig@gmail.com",
            recovery_user="",
            recovery_password="",
        )
        self.stub = FakeSupabaseClient(self.cfg.admin_email)
        self.ctrl = self._make_controller(self.cfg.db_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _make_controller(self, db_path: Path) -> AppController:
        cfg = AppConfig(
            project_root=self.cfg.project_root,
            db_path=db_path,
            supabase_url=self.cfg.supabase_url,
            supabase_key=self.cfg.supabase_key,
            admin_email=self.cfg.admin_email,
            recovery_user="",
            recovery_password="",
        )
        ctrl = AppController(config=cfg)
        ctrl.auth_service.supabase = self.stub  # type: ignore[assignment]
        ctrl.repository.supabase = self.stub  # type: ignore[assignment]
        return ctrl

    def test_registration_isolation_cross_device_sync_and_admin_access(self) -> None:
        # 1. Register regular user and save a grasp record
        sess_user, _ = self.ctrl.register("alice@ucl.ac.uk", "secret123", "Alice")
        self.assertFalse(sess_user.user.is_admin)

        run = SimulationRun(
            id=new_uuid(),
            user_id=sess_user.user.id,
            gripper_type="kuka_pr2",
            object_type="cube_small",
            requested_samples=1,
            collected_samples=1,
            success_count=1,
            rejected_count=0,
            seed=42,
            headless=True,
        )
        rec = GraspRecord(
            id=new_uuid(),
            run_id=run.id,
            user_id=sess_user.user.id,
            gripper_type="kuka_pr2",
            object_type="cube_small",
            arm_base_index=2,
            x=0.01,
            y=-0.02,
            z=0.31,
            roll=0.1,
            pitch=-0.2,
            yaw=0.5,
            success=1,
        )
        self.ctrl.repository.save_simulation_results(sess_user, run, [rec])

        # Regular user cannot call admin overview
        with self.assertRaises(PermissionDeniedError):
            self.ctrl.get_admin_overview()

        # 2. Cross-device login: brand new empty SQLite DB on device 2
        device2 = self._make_controller(Path(self.tmp.name) / "device2" / "grasplab.db")
        sess_user2, _ = device2.login("alice@ucl.ac.uk", "secret123")
        pulled = device2.get_grasp_records(scope="mine")
        self.assertEqual(len(pulled), 1)
        self.assertEqual(pulled[0].arm_base_index, 2)

        df = device2.get_ml_training_dataframe()
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(list(df.columns), ["x", "y", "z", "roll", "pitch", "yaw", "success"])
        self.assertEqual(len(df), 1)

        csv_out = device2.export_dataset_csv(Path(self.tmp.name) / "export.csv")
        self.assertTrue(csv_out.is_file())

        # 3. Register admin account (jason0925pig@gmail.com) on fresh DB -> sees Alice's data
        admin_ctrl = self._make_controller(Path(self.tmp.name) / "admin_dev" / "admin.db")
        sess_admin, _ = admin_ctrl.register("jason0925pig@gmail.com", "AdminPass123", "Jason")
        self.assertTrue(sess_admin.user.is_admin)
        overview = admin_ctrl.get_admin_overview()
        self.assertEqual(len(overview["users"]), 2)
        self.assertEqual(len(overview["grasps"]), 1)
        self.assertEqual(overview["grasps"][0].id, rec.id)

    def test_offline_login_fallback_and_validation(self) -> None:
        self.ctrl.register("bob@ucl.ac.uk", "bobpass123", "Bob")
        self.ctrl.logout()

        # Simulate network outage
        def fail_network(*_args, **_kwargs):
            raise AuthenticationError("Network error contacting Supabase Auth: offline")

        self.stub.sign_in_with_password = fail_network  # type: ignore[method-assign]
        sess, note = self.ctrl.login("bob@ucl.ac.uk", "bobpass123")
        self.assertTrue(sess.offline)
        self.assertIn("Offline", note)

        with self.assertRaises(ValidationError):
            self.ctrl.run_simulation("invalid_gripper", "cube_small", 5)

    def test_multi_admin_email_whitelist(self) -> None:
        from src.utils.config import load_config

        cfg = load_config()
        for email in (
            "jason0925pig@gmail.com",
            "yudong.zhao.25@ucl.ac.uk",
            "yunhe.xia.25@ucl.ac.uk",
            "zcabjz0@ucl.ac.uk",
        ):
            self.assertTrue(cfg.is_admin_email(email))
        self.assertFalse(cfg.is_admin_email("ordinary.student@ucl.ac.uk"))

    def test_load_config_defaults_and_env_override(self) -> None:
        from src.utils.config import load_config

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = load_config(project_root=root)
            self.assertTrue(cfg.supabase_enabled)
            self.assertIn(".supabase.co", cfg.supabase_url)
            self.assertTrue(cfg.supabase_key.startswith("sb_publishable_"))

            # Setting empty values in .env cleanly disables cloud sync for offline override
            (root / ".env").write_text("SUPABASE_URL=\nSUPABASE_KEY=\n", encoding="utf-8")
            offline_cfg = load_config(project_root=root)
            self.assertFalse(offline_cfg.supabase_enabled)

    def test_error_logging_sanitization_and_mvc_filtering(self) -> None:
        # 1. Secret sanitizer redacts tokens, passwords, and API keys
        raw_msg = "Auth header Bearer mytoken123 failed password=TopSecret99 sb_secret_abcDEF123"
        sanitized = sanitize_log_text(raw_msg)
        self.assertNotIn("mytoken123", sanitized)
        self.assertNotIn("TopSecret99", sanitized)
        self.assertNotIn("sb_secret_abcDEF123", sanitized)
        cleaned_dict = sanitize_log_details({"password": "hidden", "note": "apikey=secret123"})
        self.assertNotIn("password", cleaned_dict)
        self.assertNotIn("secret123", str(cleaned_dict["note"]))

        # 2. Failed login logs auth_failed locally without leaking the attempted password
        with self.assertRaises(AuthenticationError):
            self.ctrl.login("intruder@ucl.ac.uk", "SuperSecretPassword!")

        # 3. Signed-in user runtime errors across Simulation, ML, Sync, and Replay
        self.ctrl.register("alice@ucl.ac.uk", "alicepass123", "Alice")
        with self.assertRaises(ValidationError):
            self.ctrl.run_simulation("bad_gripper", "cube_small", 5)
        with self.assertRaises(ValidationError):
            self.ctrl.train_ml_model("sqlite:kuka_pr2:cube_small", "random_forest")

        def broken_sync(_session):
            raise StorageError("Supabase PostgREST HTTP 500 Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.abc.def")

        self.ctrl.repository.sync_with_cloud = broken_sync  # type: ignore[method-assign]
        with self.assertRaises(StorageError):
            self.ctrl.sync_now()

        self.ctrl.record_system_error(
            "Replay",
            "Replay subprocess failed sb_secret_xyz987",
            action="replay_failed",
        )

        # Normal user cannot inspect global logs
        with self.assertRaises(PermissionDeniedError):
            self.ctrl.get_system_logs(scope="all")

        user_errors = self.ctrl.get_system_logs(scope="mine", level_filter="ERROR")
        user_actions = {log.action for log in user_errors}
        self.assertTrue({"simulation_failed", "ml_training_failed", "sync_failed", "replay_failed"} <= user_actions)
        self.assertNotIn("auth_failed", user_actions)
        for log in user_errors:
            level, module, summary = self.ctrl.describe_log(log)
            self.assertEqual(level, "ERROR")
            self.assertIn(module, {"Simulation", "ML", "Sync", "Replay"})
            self.assertNotIn("eyJhbGciOiJIUzI1NiJ9", summary)
            self.assertNotIn("sb_secret_xyz987", summary)

        # 4. Admin can inspect cross-user and pre-login auth_failed logs on the shared local DB
        self.ctrl.logout()
        self.ctrl.register("jason0925pig@gmail.com", "AdminPass123", "Jason")
        all_errors = self.ctrl.get_system_logs(scope="all", level_filter="ERROR")
        all_actions = {log.action for log in all_errors}
        self.assertIn("auth_failed", all_actions)
        auth_fail_logs = [log for log in all_errors if log.action == "auth_failed"]
        self.assertEqual(auth_fail_logs[0].user_email, "intruder@ucl.ac.uk")
        self.assertNotIn("SuperSecretPassword!", str(auth_fail_logs[0].details))

    def test_mainwindow_system_and_error_reports_and_admin_table(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtWidgets import QApplication
        from src.view.main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        with self.assertRaises(AuthenticationError):
            self.ctrl.login("intruder@ucl.ac.uk", "BadPassword123")
        self.ctrl.register("jason0925pig@gmail.com", "AdminPass123", "Jason")
        self.ctrl.record_system_error("Simulation", "Simulated worker failure", action="simulation_failed")

        win = MainWindow(self.ctrl)
        try:
            items = [win.rep_type_combo.itemText(i) for i in range(win.rep_type_combo.count())]
            self.assertIn("System Logs", items)
            self.assertIn("Error Logs Only", items)

            win.rep_type_combo.setCurrentText("System Logs")
            win._generate_report()
            sys_txt = win.rep_text.toPlainText()
            self.assertIn("[ERROR] [Simulation]", sys_txt)
            self.assertIn("[INFO] [Auth]", sys_txt)

            win.rep_type_combo.setCurrentText("Error Logs Only")
            win._generate_report()
            err_txt = win.rep_text.toPlainText()
            self.assertIn("simulation_failed", err_txt)
            self.assertIn("auth_failed", err_txt)
            self.assertNotIn("[INFO]", err_txt)

            win.refresh_admin_console()
            self.assertEqual(win.admin_logs_table.columnCount(), 6)
            headers = [
                win.admin_logs_table.horizontalHeaderItem(i).text()
                for i in range(win.admin_logs_table.columnCount())
            ]
            self.assertEqual(headers, ["Time (UTC)", "Level", "Module", "User Email", "Action", "Details"])
            self.assertGreaterEqual(win.admin_logs_table.rowCount(), 3)
        finally:
            win.close()
            app.processEvents()


if __name__ == "__main__":
    unittest.main()
