"""End-to-end MVC tests for SQLite ML training (LR, Decision Tree, Random Forest) and unseen PyBullet testing."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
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

    def _seed_balanced_sqlite_records(
        self,
        ctrl: AppController,
        user: UserProfile,
        n_per_class: int = 120,
        gripper_type: str = "kuka_pr2",
        object_type: str = "cube_small",
    ) -> None:
        ctrl.local_db.upsert_user(user)
        run = SimulationRun(
            id=new_uuid(),
            user_id=user.id,
            gripper_type=gripper_type,
            object_type=object_type,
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
                        gripper_type=gripper_type,
                        object_type=object_type,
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
            self._seed_balanced_sqlite_records(ctrl, u, n_per_class=119)

            datasets = ctrl.available_ml_datasets()
            self.assertEqual(len(datasets), 4)
            self.assertNotIn("sqlite:all", [k for k, _ in datasets])
            with self.assertRaises(ValidationError):
                ctrl.train_ml_model("sqlite:all", "random_forest")

            summary = ctrl.get_ml_dataset_summary("sqlite:kuka_pr2:cube_small")
            self.assertFalse(summary["ready"])
            self.assertIn("Insufficient data", summary["message"])

            with self.assertRaisesRegex(ValidationError, "120 successful and 120 failed"):
                ctrl.train_ml_model("sqlite:kuka_pr2:cube_small", "random_forest")

            # Seed 110 unique per class plus 25 duplicate poses so raw >= 120 while unique < 120
            self._seed_balanced_sqlite_records(
                ctrl, u, n_per_class=110, gripper_type="kuka_leap", object_type="cube_small"
            )
            existing = ctrl.get_grasp_records(
                scope="mine", gripper_type="kuka_leap", object_type="cube_small"
            )
            dups = []
            for label in (0, 1):
                for src in [r for r in existing if r.success == label][:25]:
                    dups.append(
                        GraspRecord(
                            id=new_uuid(),
                            run_id=src.run_id,
                            user_id=src.user_id,
                            gripper_type=src.gripper_type,
                            object_type=src.object_type,
                            arm_base_index=src.arm_base_index,
                            arm_reachable=src.arm_reachable,
                            x=src.x,
                            y=src.y,
                            z=src.z,
                            roll=src.roll,
                            pitch=src.pitch,
                            yaw=src.yaw,
                            success=src.success,
                            failure_reason=src.failure_reason,
                        )
                    )
            ctrl.local_db.upsert_grasp_records(dups)
            dup_summary = ctrl.get_ml_dataset_summary("sqlite:kuka_leap:cube_small")
            self.assertFalse(dup_summary["ready"])
            self.assertEqual(dup_summary["raw_success_count"], 135)
            self.assertEqual(dup_summary["success_count"], 110)
            self.assertIn("Insufficient unique poses", dup_summary["message"])

    def test_train_all_families_and_test_pre_closure_and_worker_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = self._make_controller(tmp)
            u = UserProfile(id="u_ml", email="ml@ucl.ac.uk", display_name="MLUser", role="user")
            ctrl.session = AuthSession(user=u, offline=True)
            self._seed_balanced_sqlite_records(
                ctrl, u, n_per_class=120, gripper_type="kuka_pr2", object_type="cube_small"
            )

            summary_info = ctrl.get_ml_dataset_summary("sqlite:kuka_pr2:cube_small")
            self.assertTrue(summary_info["ready"])
            self.assertEqual(summary_info["total_rows"], 240)

            trained_models = []
            for alg_id, _ in ctrl.available_ml_algorithms():
                model, note = ctrl.train_ml_model("sqlite:kuka_pr2:cube_small", alg_id)
                self.assertIn("SQLite", note)
                self.assertTrue(ctrl.has_local_ml_checkpoint(model))
                self.assertIsNotNone(model.validation_accuracy)
                trained_models.append(model)
            self.assertEqual(len(ctrl.get_ml_models(scope="mine")), 4)

            # Direct unseen pre-closure test on RBF SVM model (verifies probability=True works)
            svm_model = next(m for m in trained_models if m.algorithm == "svm")
            result, test_note = ctrl.test_ml_model(svm_model.id, n_trials=10)
            self.assertIn("SQLite", test_note)
            self.assertEqual(len(result["trials"]), 10)
            self.assertTrue(0.0 <= result["accuracy"] <= 1.0)
            for t in result["trials"]:
                self.assertIn(t["prediction"], (0, 1))
                self.assertIn(t["actual_success"], (0, 1))
                self.assertEqual(t["correct"], t["prediction"] == t["actual_success"])

            # Subprocess --worker-ml-test CLI verification on Decision Tree model
            dt_model = trained_models[1]
            out_json = Path(tmp) / "worker_test_out.json"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = cli_main(
                    [
                        "--worker-ml-test",
                        "--model-id",
                        dt_model.id,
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
            ctrl.save_ml_test_summary(dt_model.id, payload["metrics_json"], payload["result"])
            updated = ctrl.local_db.get_ml_model_by_id(dt_model.id)
            assert updated is not None
            self.assertEqual(len(updated.metrics_json["test_history"]), 1)
            logs = ctrl.get_activity_logs(scope="mine", limit=20)
            self.assertTrue(any(log.action == "ml_model_tested" for log in logs))

    def test_run_subset_selection_and_model_renaming(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = self._make_controller(tmp)
            u = UserProfile(id="u_runs", email="runs@ucl.ac.uk", display_name="RunsUser", role="user")
            ctrl.local_db.upsert_user(u)
            ctrl.session = AuthSession(user=u, offline=True)

            runs_meta: list[tuple[str, int, int, str]] = [
                ("run_200", 120, 101, "2026-12-15T10:00:00+00:00"),
                ("run_300", 130, 202, "2026-12-15T11:00:00+00:00"),
            ]
            for rid, n_per_cls, rng_seed, ts in runs_meta:
                run = SimulationRun(
                    id=rid,
                    user_id=u.id,
                    gripper_type="kuka_pr2",
                    object_type="cube_small",
                    requested_samples=n_per_cls * 2,
                    collected_samples=n_per_cls * 2,
                    success_count=n_per_cls,
                    rejected_count=0,
                    seed=rng_seed,
                    headless=True,
                    created_at=ts,
                )
                rng = np.random.default_rng(rng_seed)
                recs = []
                for cls_label in (0, 1):
                    zc = 0.24 if cls_label == 0 else 0.04
                    for i in range(n_per_cls):
                        recs.append(
                            GraspRecord(
                                id=new_uuid(),
                                run_id=rid,
                                user_id=u.id,
                                gripper_type="kuka_pr2",
                                object_type="cube_small",
                                arm_base_index=i % 4,
                                arm_reachable=True,
                                x=float(rng.uniform(-0.18, 0.18)),
                                y=float(rng.uniform(-0.18, 0.18)),
                                z=float(zc + rng.normal(0.0, 0.01)),
                                roll=float(rng.uniform(-0.5, 0.5)),
                                pitch=float(rng.uniform(-0.5, 0.5)),
                                yaw=float(rng.uniform(-1.5, 1.5)),
                                success=cls_label,
                                created_at=ts,
                            )
                        )
                ctrl.local_db.upsert_run(run)
                ctrl.local_db.upsert_grasp_records(recs)

            listed_runs = ctrl.available_ml_runs("sqlite:kuka_pr2:cube_small")
            self.assertEqual([r.id for r in listed_runs], ["run_200", "run_300"])

            s1 = ctrl.get_ml_dataset_summary("sqlite:kuka_pr2:cube_small", run_ids=["run_200"])
            s2 = ctrl.get_ml_dataset_summary("sqlite:kuka_pr2:cube_small", run_ids=["run_300"])
            sboth = ctrl.get_ml_dataset_summary("sqlite:kuka_pr2:cube_small", run_ids=["run_200", "run_300"])
            snone = ctrl.get_ml_dataset_summary("sqlite:kuka_pr2:cube_small", run_ids=[])
            self.assertEqual(s1["total_rows"], 240)
            self.assertEqual(s2["total_rows"], 260)
            self.assertEqual(sboth["total_rows"], 500)
            self.assertEqual(snone["total_rows"], 0)
            self.assertFalse(snone["ready"])

            m1, _ = ctrl.train_ml_model(
                "sqlite:kuka_pr2:cube_small", "decision_tree", run_ids=["run_200"]
            )
            self.assertEqual(m1.metrics_json["selected_run_ids"], ["run_200"])

            renamed, _ = ctrl.rename_ml_model(m1.id, "PR2 Cube Custom v1")
            self.assertEqual(renamed.model_name, "PR2 Cube Custom v1")
            stored = ctrl.local_db.get_ml_model_by_id(m1.id)
            assert stored is not None
            self.assertEqual(stored.model_name, "PR2 Cube Custom v1")
            with self.assertRaises(ValidationError):
                ctrl.rename_ml_model(m1.id, "   ")


if __name__ == "__main__":
    unittest.main()
