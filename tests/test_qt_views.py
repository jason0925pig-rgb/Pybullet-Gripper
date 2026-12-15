"""Headless PyQt6 UI tests verifying Login, Simulation dropdown constraints, and RBAC."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication, QMessageBox, QTextBrowser

from src.controller.app_controller import AppController
from src.model.entities import AuthSession, GraspRecord, SimulationRun, UserProfile, new_uuid
from src.utils.config import AppConfig
from src.view.login_view import LoginWindow
from src.view.main_window import MainWindow


class QtViewsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _make_controller(self, tmp_dir: str) -> AppController:
        cfg = AppConfig(
            project_root=Path(tmp_dir),
            db_path=Path(tmp_dir) / "ui.db",
            supabase_url="",
            supabase_key="",
            admin_email="jason0925pig@gmail.com",
            recovery_user="",
            recovery_password="",
        )
        return AppController(config=cfg)

    def test_login_and_rbac_views(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = self._make_controller(tmp)
            login_win = LoginWindow(ctrl)
            self.assertEqual(login_win.tabs.count(), 2)

            # Standard user hides Admin Console and restricts grippers to KUKA arm combos
            ctrl.session = AuthSession(
                user=UserProfile(id="u1", email="user@ucl.ac.uk", display_name="User", role="user"),
                offline=True,
            )
            user_win = MainWindow(ctrl, login_window=login_win)
            self.assertNotIn("admin", user_win.pages)
            gripper_ids = [
                user_win.sim_gripper_combo.itemData(i)
                for i in range(user_win.sim_gripper_combo.count())
            ]
            self.assertEqual(set(gripper_ids), {"kuka_pr2", "kuka_leap"})
            object_ids = [
                user_win.sim_object_combo.itemData(i)
                for i in range(user_win.sim_object_combo.count())
            ]
            self.assertEqual(set(object_ids), {"cube_small", "grasp_cylinder"})
            self.assertEqual(user_win.ml_tabs.count(), 2)
            dataset_keys = {
                user_win.ml_dataset_combo.itemData(i)
                for i in range(user_win.ml_dataset_combo.count())
            }
            self.assertEqual(
                dataset_keys,
                {
                    "sqlite:kuka_pr2:cube_small",
                    "sqlite:kuka_pr2:grasp_cylinder",
                    "sqlite:kuka_leap:cube_small",
                    "sqlite:kuka_leap:grasp_cylinder",
                },
            )
            algo_ids = {
                user_win.ml_algo_combo.itemData(i)
                for i in range(user_win.ml_algo_combo.count())
            }
            self.assertEqual(algo_ids, {"logistic_regression", "decision_tree", "random_forest", "svm"})
            leap_idx = user_win.ml_dataset_combo.findData("sqlite:kuka_leap:grasp_cylinder")
            user_win.ml_dataset_combo.setCurrentIndex(leap_idx)
            self.assertEqual(user_win.ml_algo_combo.currentData(), "svm")

            # Verify removed Simulation widgets & labels
            self.assertFalse(hasattr(user_win, "sim_replay_demo_btn"))
            self.assertFalse(hasattr(user_win, "sim_summary_lbl"))

            # Clicking Train Model with < 120 samples per class prompts the user
            warnings: list[tuple[str, str]] = []
            orig_warn = QMessageBox.warning
            QMessageBox.warning = lambda _p, title, text: warnings.append((title, text)) or QMessageBox.StandardButton.Ok  # type: ignore[method-assign]
            try:
                user_win._start_ml_training()
            finally:
                QMessageBox.warning = orig_warn  # type: ignore[method-assign]
            self.assertEqual(len(warnings), 1)
            self.assertIn("Insufficient", warnings[0][0])
            self.assertIn("120", warnings[0][1])

            # Verify original teammate Q&A 10 questions text verbatim
            faq_browser = user_win.pages["faq"].findChild(QTextBrowser)
            assert faq_browser is not None
            faq_text = faq_browser.toPlainText()
            self.assertIn("1. What is GraspLab?", faq_text)
            self.assertIn("7. Which machine learning models are available?", faq_text)
            self.assertIn("Random Forest, SVM, and Logistic Regression", faq_text)
            self.assertIn("10. How do I generate a report?", faq_text)

            # Verify busy indicator & disabled primary button styling hook
            from src.view.login_view import APP_STYLESHEET
            self.assertIn('QPushButton[primary="true"]:disabled', APP_STYLESHEET)
            user_win._set_ml_training_busy(True)
            self.assertFalse(user_win.ml_train_btn.isEnabled())
            self.assertEqual(user_win.ml_train_btn.text(), "Training in progress...")
            self.assertEqual(user_win.ml_train_progress.maximum(), 0)
            user_win._set_ml_training_busy(False, succeeded=True)
            self.assertTrue(user_win.ml_train_btn.isEnabled())
            self.assertEqual(user_win.ml_train_btn.text(), "Train Model")
            self.assertEqual(user_win.ml_train_progress.value(), 1)

            # Verify _on_ml_train_failed shows warning popup and updates status (does not swallow active job token)
            fail_popups: list[tuple[str, str]] = []
            QMessageBox.warning = lambda _p, title, text: fail_popups.append((title, text)) or QMessageBox.StandardButton.Ok  # type: ignore[method-assign]
            try:
                user_win._on_ml_train_failed("Unique pose check failed", user_win._ml_job_seq)
            finally:
                QMessageBox.warning = orig_warn  # type: ignore[method-assign]
            self.assertEqual(len(fail_popups), 1)
            self.assertIn("Error", user_win.ml_status_lbl.text())
            self.assertIn("Unique pose check failed", fail_popups[0][1])

            # Verify Random Seed rotates automatically after a completed simulation run
            orig_info = QMessageBox.information
            QMessageBox.information = lambda *_a, **_kw: QMessageBox.StandardButton.Ok  # type: ignore[method-assign]
            try:
                user_win.sim_seed_spin.setValue(42)
                dummy_run = SimulationRun(
                    new_uuid(), ctrl.session.user.id, "kuka_pr2", "cube_small", 1, 1, 1, 0, 42, True
                )
                user_win._on_sim_finished(dummy_run, [], "Saved")
            finally:
                QMessageBox.information = orig_info  # type: ignore[method-assign]
            self.assertNotEqual(user_win.sim_seed_spin.value(), 42)

            self.assertFalse(user_win.ml_test_btn.isEnabled())
            user_win.show_page("ml")
            user_win.show_page("reports")
            user_win.show_page("faq")
            user_win.close()

            # Admin user sees Admin Console
            ctrl.session = AuthSession(
                user=UserProfile(
                    id="a1", email="jason0925pig@gmail.com", display_name="Jason", role="admin"
                ),
                offline=True,
            )
            admin_win = MainWindow(ctrl, login_window=login_win)
            self.assertIn("admin", admin_win.pages)
            admin_win.close()
            login_win.close()

    def test_dataset_tab_switch_is_fast_with_500_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = self._make_controller(tmp)
            u = UserProfile(id="u_fast", email="fast@ucl.ac.uk", display_name="Fast", role="user")
            ctrl.local_db.upsert_user(u)
            ctrl.session = AuthSession(user=u, offline=True)
            run = SimulationRun(new_uuid(), u.id, "kuka_pr2", "cube_small", 500, 500, 250, 10, 42, True)
            recs = [
                GraspRecord(
                    new_uuid(),
                    run.id,
                    u.id,
                    "kuka_pr2",
                    "cube_small",
                    i % 4,
                    0.01,
                    0.02,
                    0.31,
                    0.1,
                    0.2,
                    0.3,
                    i % 2,
                    failure_reason="" if i % 2 else "insufficient_lift",
                )
                for i in range(500)
            ]
            ctrl.local_db.upsert_run(run)
            ctrl.local_db.upsert_grasp_records(recs)

            win = MainWindow(ctrl)
            t0 = time.perf_counter()
            win.show_page("dataset")
            elapsed = time.perf_counter() - t0
            self.assertEqual(win.ds_table.rowCount(), 500)
            self.assertLess(elapsed, 0.5, msg=f"Dataset page switch took too long: {elapsed:.3f}s")
            win.close()


if __name__ == "__main__":
    unittest.main()
