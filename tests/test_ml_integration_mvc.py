"""End-to-end tests integrating teammate ml_api / ml_training with MVC, SQLite, and PyBullet."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from src.controller.app_controller import AppController
from src.main import main as cli_main
from src.model.entities import AuthSession, GraspRecord, SimulationRun, UserProfile, new_uuid
from src.utils.config import AppConfig, PROJECT_ROOT
from src.utils.exceptions import ValidationError


class MLIntegrationMVCTests(unittest.TestCase):
    def _make_controller(self, tmp_dir: str) -> AppController:
        cfg = AppConfig(
            project_root=PROJECT_ROOT,
            db_path=Path(tmp_dir) / "ml_mvc.db",
            supabase_url="",
            supabase_key="",
            admin_email="jason0925pig@gmail.com",
            recovery_user="",
            recovery_password="",
        )
        return AppController(config=cfg)

    def _seed_balanced_sqlite_records(self, ctrl: AppController, user: UserProfile, n_per_class: int = 20) -> None:
        ctrl.local_db.upsert_user(user)
        run = SimulationRun(
            id=new_uuid(),
            user_id=user.id,
            gripper_type="kuka_pr2",
            object_type="cube_small",
            requested_samples=n_per_class * 2,
            collected_samples=n_per_class * 2,
            success_count=n_per_class,
            rejected_count=5,
            seed=42,
            headless=True,
        )
        rng = np.random.default_rng(7)
        records: list[GraspRecord] = []
        for cls_label in (0, 1):
            z_center = 0.22 if cls_label == 0 else 0.04
            for i in range(n_per_class):
                records.append(
                    GraspRecord(
                        id=new_uuid(),
                        run_id=run.id,
                        user_id=user.id,
                        gripper_type="kuka_pr2",
                        object_type="cube_small",
                        arm_base_index=i % 4,
                        arm_reachable=True,
                        x=float(rng.uniform(-0.15, 0.15)),
                        y=float(rng.uniform(-0.15, 0.15)),
                        z=float(z_center + rng.normal(0.0, 0.015)),
                        roll=float(rng.uniform(-0.5, 0.5)),
                        pitch=float(rng.uniform(-0.5, 0.5)),
                        yaw=float(rng.uniform(-1.5, 1.5)),
                        success=cls_label,
                        failure_reason="" if cls_label == 1 else "insufficient_lift",
                    )
                )
        ctrl.local_db.upsert_run(run)
        ctrl.local_db.upsert_grasp_records(records)

    def test_insufficient_sqlite_data_raises_validation_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = self._make_controller(tmp)
            u = UserProfile(id="u_short", email="short@ucl.ac.uk", display_name="Short", role="user")
            ctrl.session = AuthSession(user=u, offline=True)
            self._seed_balanced_sqlite_records(ctrl, u, n_per_class=4)

            with self.assertRaisesRegex(ValidationError, "at least 10 successful and 10 failed"):
                ctrl.train_ml_model("sqlite:kuka_pr2:cube_small", "random_forest")

    def test_sqlite_train_and_unseen_pre_closure_test(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = self._make_controller(tmp)
            u = UserProfile(id="u_ml", email="ml@ucl.ac.uk", display_name="MLUser", role="user")
            ctrl.session = AuthSession(user=u, offline=True)
            self._seed_balanced_sqlite_records(ctrl, u, n_per_class=20)

            summary_info = ctrl.get_ml_dataset_summary("sqlite:kuka_pr2:cube_small")
            self.assertTrue(summary_info["ready"])
            self.assertEqual(summary_info["total_rows"], 40)

            model, note = ctrl.train_ml_model("sqlite:kuka_pr2:cube_small", "random_forest")
            self.assertIn("SQLite", note)
            self.assertTrue(ctrl.has_local_ml_checkpoint(model))
            self.assertIsNotNone(model.validation_accuracy)
            self.assertEqual(len(ctrl.get_ml_models(scope="mine")), 1)

            result, test_note = ctrl.test_ml_model(model.id, n_trials=10)
            self.assertIn("SQLite", test_note)
            self.assertEqual(len(result["trials"]), 10)
            self.assertTrue(0.0 <= result["accuracy"] <= 1.0)
            for t in result["trials"]:
                self.assertIn(t["prediction"], (0, 1))
                self.assertIn(t["actual_success"], (0, 1))
                self.assertEqual(t["correct"], t["prediction"] == t["actual_success"])

            updated = ctrl.local_db.get_ml_model_by_id(model.id)
            assert updated is not None
            self.assertEqual(len(updated.metrics_json["test_history"]), 1)

    def test_ml_api_cohort_train_and_worker_cli_test(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = self._make_controller(tmp)
            u = UserProfile(id="u_ref", email="ref@ucl.ac.uk", display_name="RefUser", role="user")
            ctrl.local_db.upsert_user(u)
            ctrl.session = AuthSession(user=u, offline=True)

            model, _ = ctrl.train_ml_model("ml_api:integration_v1/pr2/balanced", "decision_tree")
            ml_run_id = str(model.metrics_json["ml_api_run_id"])
            try:
                self.assertTrue(ctrl.has_local_ml_checkpoint(model))
                self.assertGreater(model.validation_accuracy or 0.0, 0.5)

                out_json = Path(tmp) / "worker_test_out.json"
                with contextlib.redirect_stdout(io.StringIO()):
                    rc = cli_main(
                        [
                            "--worker-ml-test",
                            "--model-id",
                            model.id,
                            "--trials",
                            "10",
                            "--db-path",
                            str(ctrl.config.db_path),
                            "--result-out",
                            str(out_json),
                        ]
                    )
                self.assertEqual(rc, 0)
                payload = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertEqual(len(payload["result"]["trials"]), 10)
                ctrl.save_ml_test_summary(model.id, payload["metrics_json"], payload["result"])
                logs = ctrl.get_activity_logs(scope="mine", limit=20)
                self.assertTrue(any(log.action == "ml_model_tested" for log in logs))
            finally:
                shutil.rmtree(PROJECT_ROOT / "output" / "ml_runs" / ml_run_id, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
