"""PyQt6 MainWindow styled after teammate's GraspLab light UI with Dashboard, Simulation+Plot, Dataset+Replay, ML Tabs, Reports, Admin, and Q&A."""

from __future__ import annotations

import json
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
from typing import Any

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtCore import QThread, Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src.controller.app_controller import AppController
from src.model.entities import ActivityLog, GraspRecord, MLModelRecord, SimulationRun
from src.utils.exceptions import GraspLabError
from src.utils.plotting import plot_grasp_directions_3d, save_direction_plot_png
from src.view.login_view import APP_STYLESHEET


class SimulationWorker(QThread):
    """Runs headless collection in a child OS process (zero GIL lag) plus optional live 3D GUI preview."""

    progress = pyqtSignal(int, int, int, int, str)
    finished_ok = pyqtSignal(object, object, str)
    failed = pyqtSignal(str)

    def __init__(
        self,
        controller: AppController,
        gripper_type: str,
        object_type: str,
        n_samples: int,
        seed: int | None,
        live_preview: bool = True,
    ) -> None:
        super().__init__()
        self.controller = controller
        self.gripper_type = gripper_type
        self.object_type = object_type
        self.n_samples = n_samples
        self.seed = seed
        self.live_preview = live_preview
        self._cancelled = False
        self._collect_proc: subprocess.Popen[str] | None = None
        self._preview_proc: subprocess.Popen[Any] | None = None

    def cancel(self) -> None:
        self._cancelled = True
        self._stop_subprocesses()

    def _stop_subprocesses(self) -> None:
        for proc in (self._collect_proc, self._preview_proc):
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass

    def run(self) -> None:
        session = self.controller.session
        if session is None:
            self.failed.emit("You must be signed in to run a simulation.")
            return

        project_root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            result_path = tmp / "run_result.json"
            feed_path = tmp / "preview_feed.jsonl"
            feed_path.write_text("", encoding="utf-8")

            collect_cmd = [
                sys.executable,
                "-u",
                "-m",
                "src.main",
                "--worker-collect",
                "--user-id",
                session.user.id,
                "--gripper",
                self.gripper_type,
                "--object",
                self.object_type,
                "--samples",
                str(self.n_samples),
                "--seed",
                str(self.seed if self.seed is not None else 42),
                "--result-out",
                str(result_path),
                "--preview-feed",
                str(feed_path),
            ]
            preview_cmd = [
                sys.executable,
                "-u",
                "-m",
                "src.main",
                "--live-preview",
                "--gripper",
                self.gripper_type,
                "--object",
                self.object_type,
                "--preview-feed",
                str(feed_path),
            ]

            try:
                if self.live_preview:
                    self._preview_proc = subprocess.Popen(preview_cmd, cwd=str(project_root))

                self._collect_proc = subprocess.Popen(
                    collect_cmd,
                    cwd=str(project_root),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                assert self._collect_proc.stdout is not None
                for raw_line in self._collect_proc.stdout:
                    if self._cancelled:
                        break
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        evt = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if evt.get("event") == "progress":
                        self.progress.emit(
                            int(evt["collected"]),
                            int(evt["total"]),
                            int(evt["successes"]),
                            int(evt["rejected"]),
                            str(evt["message"]),
                        )

                rc = self._collect_proc.wait()
                # Signal live preview window to close cleanly as soon as collection finishes
                try:
                    with feed_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"done": True}) + "\n")
                except OSError:
                    pass
                if self._preview_proc is not None and self._preview_proc.poll() is None:
                    try:
                        self._preview_proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        self._preview_proc.terminate()

                if self._cancelled:
                    self.failed.emit("Simulation cancelled by user.")
                    return
                if rc != 0 or not result_path.is_file():
                    self.failed.emit(f"Simulation worker exited with status {rc}.")
                    return

                payload = json.loads(result_path.read_text(encoding="utf-8"))
                run = SimulationRun(**payload["run"])
                records = [GraspRecord(**item) for item in payload["records"]]
                persist_msg = self.controller.repository.save_simulation_results(session, run, records)
                self.finished_ok.emit(run, records, persist_msg)
            except Exception as exc:
                self.failed.emit(str(exc))
            finally:
                self._stop_subprocesses()


class SyncWorker(QThread):
    """Background worker for non-blocking SQLite <-> Supabase cloud sync."""

    finished_ok = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, controller: AppController) -> None:
        super().__init__()
        self.controller = controller

    def run(self) -> None:
        try:
            res = self.controller.sync_now()
            msg = (
                res.warning
                or f"Sync complete — Pushed {res.pushed_grasps} grasps / {res.pushed_models} models, "
                f"Pulled {res.pulled_grasps} grasps / {res.pulled_models} models."
            )
            self.finished_ok.emit(msg)
        except Exception as exc:
            self.failed.emit(str(exc))


class MLTrainWorker(QThread):
    """Background worker training an ML grasp classifier without blocking Qt UI."""

    finished_ok = pyqtSignal(object, str, int)
    failed = pyqtSignal(str, int)

    def __init__(
        self,
        controller: AppController,
        dataset_key: str,
        algorithm_id: str,
        job_token: int,
        run_ids: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.controller = controller
        self.dataset_key = dataset_key
        self.algorithm_id = algorithm_id
        self.job_token = job_token
        self.run_ids = run_ids

    def run(self) -> None:
        try:
            model, note = self.controller.train_ml_model(
                self.dataset_key,
                self.algorithm_id,
                run_ids=self.run_ids,
            )
            self.finished_ok.emit(model, note, self.job_token)
        except Exception as exc:
            self.failed.emit(str(exc), self.job_token)


class ModelTrainedDialog(QDialog):
    """Modal shown after ML training finishes allowing optional custom model naming or Skip."""

    def __init__(
        self,
        parent: QWidget,
        model: MLModelRecord,
        cv_txt: str,
        val_txt: str,
        sync_note: str,
    ) -> None:
        super().__init__(parent)
        self.custom_name: str | None = None
        self.setWindowTitle("ML Training Complete")
        self.setModal(True)
        self.resize(460, 260)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(10)

        meta = model.metrics_json or {}
        summary = QLabel(
            f"<b>Training Complete</b><br>"
            f"Dataset: {meta.get('pairing', '')}<br>"
            f"5-Fold CV Accuracy: {cv_txt}<br>"
            f"Validation Accuracy: {val_txt}<br>"
            f"Default Name: <code>{model.model_name}</code><br>"
            f"<span style='color:#4b5563;'>{sync_note}</span>"
        )
        summary.setWordWrap(True)
        summary.setStyleSheet("background: transparent;")
        layout.addWidget(summary)

        prompt_lbl = QLabel("Save Model As (optional — click Skip to keep default name):")
        prompt_lbl.setStyleSheet("font-weight: 600; background: transparent;")
        layout.addWidget(prompt_lbl)

        self.name_edit = QLineEdit()
        self.name_edit.setMaxLength(80)
        self.name_edit.setPlaceholderText(f"e.g. leap_model_v1 (default: {model.model_name})")
        layout.addWidget(self.name_edit)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.skip_btn = QPushButton("Skip (Use Default)")
        self.skip_btn.clicked.connect(self.reject)
        self.save_btn = QPushButton("Save Name")
        self.save_btn.setProperty("primary", "true")
        self.save_btn.setDefault(True)
        self.save_btn.clicked.connect(self._on_save)
        btn_row.addWidget(self.skip_btn)
        btn_row.addWidget(self.save_btn)
        layout.addLayout(btn_row)

    def _on_save(self) -> None:
        cleaned = " ".join(self.name_edit.text().split())[:80]
        self.custom_name = cleaned or None
        self.accept()


class MLTestWorker(QThread):
    """Runs unseen PyBullet classifier evaluation in a child OS process (zero GIL lag)."""

    finished_ok = pyqtSignal(object, str, int)
    failed = pyqtSignal(str, int)

    def __init__(self, controller: AppController, model_id: str, n_trials: int, job_token: int) -> None:
        super().__init__()
        self.controller = controller
        self.model_id = model_id
        self.n_trials = n_trials
        self.job_token = job_token
        self._cancelled = False
        self._proc: subprocess.Popen[str] | None = None
        self._controller_logged = False

    def cancel(self) -> None:
        self._cancelled = True
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except OSError:
                pass

    def run(self) -> None:
        project_root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "ml_test_result.json"
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "src.main",
                "--worker-ml-test",
                "--model-id",
                self.model_id,
                "--trials",
                str(self.n_trials),
                "--db-path",
                str(self.controller.config.db_path),
                "--result-out",
                str(out_path),
            ]
            try:
                self._proc = subprocess.Popen(
                    cmd,
                    cwd=str(project_root),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                stdout_txt, _ = self._proc.communicate()
                if self._cancelled:
                    self.failed.emit("ML test cancelled by user.", self.job_token)
                    return
                if self._proc.returncode != 0 or not out_path.is_file():
                    err_detail = (stdout_txt or "").strip().splitlines()[-1:] or [""]
                    msg = err_detail[0]
                    try:
                        msg = json.loads(msg).get("error", msg)
                    except Exception:
                        pass
                    self.failed.emit(msg or f"ML test worker exited with status {self._proc.returncode}.", self.job_token)
                    return

                payload = json.loads(out_path.read_text(encoding="utf-8"))
                try:
                    note = self.controller.save_ml_test_summary(
                        self.model_id, payload["metrics_json"], payload["result"]
                    )
                except Exception:
                    self._controller_logged = True
                    raise
                self.finished_ok.emit(payload["result"], note, self.job_token)
            except Exception as exc:
                self.failed.emit(str(exc), self.job_token)
            finally:
                if self._proc is not None and self._proc.poll() is None:
                    try:
                        self._proc.terminate()
                    except OSError:
                        pass


class PoseScatterCanvas(FigureCanvasQTAgg):
    """Embedded Matplotlib 3D quiver visualization of gripper approach directions."""

    def __init__(self) -> None:
        self.figure = Figure(figsize=(5.4, 4.6), dpi=100, facecolor="#ffffff")
        super().__init__(self.figure)
        self.ax = self.figure.add_subplot(111, projection="3d")
        self.plot_records([])

    def plot_records(
        self,
        records: list[GraspRecord],
        title: str = "3D Gripper Direction Visualization",
    ) -> None:
        plot_grasp_directions_3d(self.ax, records, title=title)
        self.figure.tight_layout()
        self.draw_idle()


class MainWindow(QMainWindow):
    """Primary GraspLab window combining teammate's light Qt aesthetic with MVC functionality."""

    def __init__(
        self,
        controller: AppController,
        login_window: QWidget | None = None,
        initial_note: str = "",
    ) -> None:
        super().__init__()
        self.controller = controller
        self.login_window = login_window
        self.worker: SimulationWorker | None = None
        self.sync_worker: SyncWorker | None = None
        self.ml_train_worker: MLTrainWorker | None = None
        self.ml_test_worker: MLTestWorker | None = None
        self._ml_job_seq: int = 0
        self._ml_runs_dataset_key: str = ""
        self.last_run_records: list[GraspRecord] = []
        self.dataset_records: list[GraspRecord] = []
        self.admin_records: list[GraspRecord] = []
        self.ml_models: list[MLModelRecord] = []
        self._current_page = "dashboard"

        session = self.controller.session
        assert session is not None
        self.setWindowTitle(
            f"GraspLab - Dashboard ({session.user.display_name} · {session.user.role.upper()})"
        )
        self.resize(1160, 740)
        self.setStyleSheet(APP_STYLESHEET)

        self._build_ui()
        if initial_note:
            self.statusBar().showMessage(initial_note)
        self.refresh_all()
        if session.recovery_mode and session.user.is_admin:
            self.show_page("admin")
        else:
            self.show_page("dashboard")

    # ------------------------------------------------------------------
    # Shared UI Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _make_page_title(text: str) -> QLabel:
        lbl = QLabel(text)
        font = QFont()
        font.setPointSize(20)
        font.setBold(True)
        lbl.setFont(font)
        lbl.setStyleSheet("color: #111827; background: transparent;")
        return lbl

    @staticmethod
    def _make_metric_tile(title: str, initial_val: str) -> tuple[QFrame, QLabel]:
        tile = QFrame()
        tile.setStyleSheet(
            "QFrame { background-color: #ffffff; border: 1px solid #d1d5db; border-radius: 4px; }"
        )
        row = QHBoxLayout(tile)
        row.setContentsMargins(14, 10, 14, 10)
        row.setSpacing(6)

        title_lbl = QLabel(f"{title}:")
        title_font = QFont()
        title_font.setPointSize(13)
        title_font.setBold(True)
        title_lbl.setFont(title_font)
        title_lbl.setStyleSheet("border: none; background: transparent; color: #1f2937;")

        val_lbl = QLabel(initial_val)
        val_lbl.setFont(title_font)
        val_lbl.setStyleSheet("border: none; background: transparent; color: #1f2937;")

        row.addWidget(title_lbl)
        row.addWidget(val_lbl)
        row.addStretch()
        return tile, val_lbl

    def _update_nav_styles(self, active_key: str) -> None:
        for key, btn in self.nav_buttons.items():
            btn.setProperty("active", "true" if key == active_key else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        session = self.controller.session
        assert session is not None

        central = QWidget()
        self.setCentralWidget(central)
        outer = QHBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Clean light sidebar echoing teammate's main_window.ui
        sidebar = QFrame()
        sidebar.setFixedWidth(172)
        sidebar.setStyleSheet(
            "QFrame#sidebarFrame { background-color: #f0f2f5; border-right: 1px solid #d1d5db; }"
        )
        sidebar.setObjectName("sidebarFrame")
        sb_layout = QVBoxLayout(sidebar)
        sb_layout.setContentsMargins(14, 20, 14, 16)
        sb_layout.setSpacing(10)

        brand = QLabel("GraspLab")
        brand_font = QFont()
        brand_font.setPointSize(13)
        brand_font.setBold(True)
        brand.setFont(brand_font)
        brand.setAlignment(Qt.AlignmentFlag.AlignCenter)
        brand.setStyleSheet("color: #111827; background: transparent;")
        sb_layout.addWidget(brand)
        sb_layout.addSpacing(8)

        self.nav_buttons: dict[str, QPushButton] = {}
        nav_items = [
            ("dashboard", "DashBoard"),
            ("simulation", "Simulation"),
            ("dataset", "Dataset"),
            ("ml", "ML Training"),
            ("reports", "Reports"),
        ]
        if session.user.is_admin:
            nav_items.append(("admin", "Admin Console"))
        nav_items.append(("faq", "Q&&A"))

        for key, label in nav_items:
            btn = QPushButton(label)
            btn.setProperty("nav", "true")
            btn.setProperty("active", "false")
            btn.clicked.connect(lambda _c=False, k=key: self.show_page(k))
            sb_layout.addWidget(btn)
            self.nav_buttons[key] = btn

        sb_layout.addStretch()

        role_tag = "ADMIN" if session.user.is_admin else "USER"
        mode_tag = "Offline SQLite" if session.offline else "Supabase Cloud"
        user_info = QLabel(f"{session.user.display_name}\n[{role_tag} · {mode_tag}]")
        user_info.setWordWrap(True)
        user_info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        user_info.setStyleSheet(
            "background-color: #ffffff; color: #374151; border: 1px solid #d1d5db; "
            "border-radius: 3px; padding: 6px 4px; font-size: 8.5pt;"
        )
        sb_layout.addWidget(user_info)

        sync_btn = QPushButton("Sync Cloud")
        sync_btn.setProperty("nav", "true")
        sync_btn.clicked.connect(self._handle_sync)
        sb_layout.addWidget(sync_btn)

        logout_btn = QPushButton("Logout")
        logout_btn.setProperty("nav", "true")
        logout_btn.clicked.connect(self._handle_logout)
        sb_layout.addWidget(logout_btn)

        outer.addWidget(sidebar)

        # Pages stack
        self.stack = QStackedWidget()
        self.pages: dict[str, QWidget] = {
            "dashboard": self._build_dashboard_page(),
            "simulation": self._build_simulation_page(),
            "dataset": self._build_dataset_page(),
            "ml": self._build_ml_page(),
            "reports": self._build_reports_page(),
            "faq": self._build_faq_page(),
        }
        if session.user.is_admin:
            self.pages["admin"] = self._build_admin_page()

        for page in self.pages.values():
            self.stack.addWidget(page)
        outer.addWidget(self.stack, stretch=1)

    def _build_dashboard_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 20, 24, 18)
        layout.setSpacing(14)

        session = self.controller.session
        assert session is not None

        layout.addWidget(self._make_page_title("Dashboard"))

        welcome_row = QHBoxLayout()
        welcome_lbl = QLabel(f"Welcome to GraspLab, {session.user.display_name}!")
        welcome_lbl.setStyleSheet("font-size: 11.5pt; color: #374151;")
        account_lbl = QLabel(f"Account: {session.user.email}")
        account_lbl.setStyleSheet("font-size: 9.5pt; color: #6b7280;")
        welcome_row.addWidget(welcome_lbl)
        welcome_row.addStretch()
        welcome_row.addWidget(account_lbl)
        layout.addLayout(welcome_row)

        grid = QGridLayout()
        grid.setSpacing(12)
        c1, self.dash_total_lbl = self._make_metric_tile("Total Grasps", "0")
        c2, self.dash_rate_lbl = self._make_metric_tile("Grasp Success Rate", "--")
        c3, self.dash_runs_lbl = self._make_metric_tile("Simulation Runs", "0")
        c4, self.dash_models_lbl = self._make_metric_tile("Trained Models", "0")
        grid.addWidget(c1, 0, 0)
        grid.addWidget(c2, 0, 1)
        grid.addWidget(c3, 1, 0)
        grid.addWidget(c4, 1, 1)
        layout.addLayout(grid)

        qa_hdr = QLabel("Quick Actions")
        qa_hdr.setStyleSheet("font-size: 11.5pt; font-weight: 600; color: #1f2937;")
        layout.addWidget(qa_hdr)

        actions = QHBoxLayout()
        actions.setSpacing(16)
        sim_btn = QPushButton("New Simulation")
        sim_btn.setProperty("quick", "true")
        sim_btn.clicked.connect(lambda: self.show_page("simulation"))

        ml_btn = QPushButton("Train Model")
        ml_btn.setProperty("quick", "true")
        ml_btn.clicked.connect(lambda: self.show_page("ml"))

        ds_btn = QPushButton("View Dataset")
        ds_btn.setProperty("quick", "true")
        ds_btn.clicked.connect(lambda: self.show_page("dataset"))

        actions.addWidget(sim_btn)
        actions.addWidget(ml_btn)
        actions.addWidget(ds_btn)
        actions.addStretch()
        layout.addLayout(actions)

        act_hdr_row = QHBoxLayout()
        act_hdr = QLabel("Recent Activity:")
        act_hdr.setStyleSheet("font-size: 12pt; font-weight: 700; color: #111827;")
        act_hdr_row.addWidget(act_hdr)
        act_hdr_row.addStretch()
        layout.addLayout(act_hdr_row)

        self.dash_activity_box = QTextEdit()
        self.dash_activity_box.setReadOnly(True)
        self.dash_activity_box.setAccessibleName("Recent activity log")
        layout.addWidget(self.dash_activity_box, stretch=1)
        return page

    def _build_simulation_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 20, 24, 18)
        layout.setSpacing(12)

        layout.addWidget(self._make_page_title("Simulation"))

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left control column matching teammate's stacked layout
        left = QWidget()
        l_layout = QVBoxLayout(left)
        l_layout.setContentsMargins(0, 4, 12, 0)
        l_layout.setSpacing(10)

        lbl_grip = QLabel("Gripper Type")
        lbl_grip.setStyleSheet("font-size: 11pt;")
        l_layout.addWidget(lbl_grip)
        self.sim_gripper_combo = QComboBox()
        for gid, gname in self.controller.available_grippers():
            self.sim_gripper_combo.addItem(gname, userData=gid)
        l_layout.addWidget(self.sim_gripper_combo)

        lbl_obj = QLabel("Object Type")
        lbl_obj.setStyleSheet("font-size: 11pt;")
        l_layout.addWidget(lbl_obj)
        self.sim_object_combo = QComboBox()
        for oid, oname in self.controller.available_objects():
            self.sim_object_combo.addItem(oname, userData=oid)
        l_layout.addWidget(self.sim_object_combo)

        row_nums = QHBoxLayout()
        col_samples = QVBoxLayout()
        lbl_num = QLabel("Number of grasps")
        lbl_num.setStyleSheet("font-size: 11pt;")
        self.sim_samples_spin = QSpinBox()
        self.sim_samples_spin.setRange(1, 2000)
        self.sim_samples_spin.setValue(20)
        col_samples.addWidget(lbl_num)
        col_samples.addWidget(self.sim_samples_spin)

        col_seed = QVBoxLayout()
        lbl_seed = QLabel("Random Seed")
        lbl_seed.setStyleSheet("font-size: 11pt;")
        self.sim_seed_spin = QSpinBox()
        self.sim_seed_spin.setRange(0, 999999)
        self.sim_seed_spin.setValue(self._next_random_seed())
        self.sim_seed_spin.setToolTip(
            "Automatically rotates after each completed run so repeated runs collect new poses."
        )
        col_seed.addWidget(lbl_seed)
        col_seed.addWidget(self.sim_seed_spin)

        row_nums.addLayout(col_samples)
        row_nums.addLayout(col_seed)
        l_layout.addLayout(row_nums)

        self.sim_live_preview_chk = QCheckBox("Show live 3D preview while running")
        self.sim_live_preview_chk.setChecked(True)
        l_layout.addWidget(self.sim_live_preview_chk)

        # Clean Simulation result card matching main_window.ui labels
        res_box = QFrame()
        res_box.setStyleSheet(
            "QFrame#simResBox { background-color: #ffffff; border: 1px solid #d1d5db; border-radius: 4px; }"
        )
        res_box.setObjectName("simResBox")
        res_layout = QVBoxLayout(res_box)
        res_layout.setContentsMargins(12, 10, 12, 10)
        res_layout.setSpacing(6)

        res_hdr = QLabel("Simulation result")
        res_hdr.setStyleSheet("font-size: 12pt; font-weight: 700; border: none; background: transparent;")
        res_layout.addWidget(res_hdr)

        self.sim_total_val_lbl = QLabel("Total Grasps : 0")
        self.sim_succ_val_lbl = QLabel("Successful : 0")
        self.sim_fail_val_lbl = QLabel("Failed : 0")
        for lbl in (self.sim_total_val_lbl, self.sim_succ_val_lbl, self.sim_fail_val_lbl):
            lbl.setStyleSheet("font-size: 10.5pt; border: none; background: transparent;")
            res_layout.addWidget(lbl)
        l_layout.addWidget(res_box)

        btn_row = QHBoxLayout()
        self.sim_start_btn = QPushButton("Start Simulation")
        self.sim_start_btn.setProperty("primary", "true")
        self.sim_start_btn.setMinimumHeight(38)
        self.sim_start_btn.clicked.connect(self._start_simulation)

        self.sim_cancel_btn = QPushButton("Cancel")
        self.sim_cancel_btn.setMinimumHeight(38)
        self.sim_cancel_btn.setEnabled(False)
        self.sim_cancel_btn.clicked.connect(self._cancel_simulation)
        btn_row.addWidget(self.sim_start_btn, stretch=2)
        btn_row.addWidget(self.sim_cancel_btn, stretch=1)
        l_layout.addLayout(btn_row)

        self.sim_progress = QProgressBar()
        self.sim_progress.setValue(0)
        l_layout.addWidget(self.sim_progress)

        self.sim_status_lbl = QLabel("Ready.")
        self.sim_status_lbl.setWordWrap(True)
        self.sim_status_lbl.setStyleSheet("color: #374151; font-size: 9.5pt;")
        l_layout.addWidget(self.sim_status_lbl)
        l_layout.addStretch()

        # Right 3D plot card
        right = QFrame()
        right.setStyleSheet(
            "QFrame#plotCard { background-color: #ffffff; border: 1px solid #d1d5db; border-radius: 4px; }"
        )
        right.setObjectName("plotCard")
        r_layout = QVBoxLayout(right)
        r_layout.setContentsMargins(10, 10, 10, 10)
        r_layout.setSpacing(8)
        self.pose_canvas = PoseScatterCanvas()
        r_layout.addWidget(self.pose_canvas, stretch=1)

        self.save_plot_btn = QPushButton("Save 3D Plot PNG...")
        self.save_plot_btn.setEnabled(False)
        self.save_plot_btn.clicked.connect(self._save_3d_plot)
        r_layout.addWidget(self.save_plot_btn, alignment=Qt.AlignmentFlag.AlignRight)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([410, 540])
        layout.addWidget(splitter, stretch=1)
        return page

    def _build_dataset_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 20, 24, 18)
        layout.setSpacing(10)

        layout.addWidget(self._make_page_title("DataSet"))

        controls = QHBoxLayout()
        controls.setSpacing(8)
        self.ds_result_filter = QComboBox()
        self.ds_result_filter.addItems(["All grasps", "Successful", "Failed"])

        self.ds_gripper_filter = QComboBox()
        self.ds_gripper_filter.addItem("All grippers", userData="all")
        for gid, gname in self.controller.available_grippers():
            self.ds_gripper_filter.addItem(gname, userData=gid)

        self.ds_object_filter = QComboBox()
        self.ds_object_filter.addItem("All objects", userData="all")
        for oid, oname in self.controller.available_objects():
            self.ds_object_filter.addItem(oname, userData=oid)

        for combo in (self.ds_result_filter, self.ds_gripper_filter, self.ds_object_filter):
            combo.currentIndexChanged.connect(self.refresh_dataset_table)

        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self.refresh_dataset_table)

        replay_btn = QPushButton("Replay Selected in 3D")
        replay_btn.setProperty("primary", "true")
        replay_btn.clicked.connect(self._replay_selected_dataset_row)

        export_btn = QPushButton("Export CSV...")
        export_btn.clicked.connect(lambda: self._export_csv(scope="mine"))

        controls.addWidget(QLabel("Filter by Result:"))
        controls.addWidget(self.ds_result_filter)
        controls.addWidget(self.ds_gripper_filter)
        controls.addWidget(self.ds_object_filter)
        controls.addWidget(refresh_btn)
        controls.addStretch()
        controls.addWidget(replay_btn)
        controls.addWidget(export_btn)
        layout.addLayout(controls)

        self.ds_table = QTableWidget(0, 12)
        self.ds_table.setHorizontalHeaderLabels(
            ["#", "Gripper", "Object", "Arm Reach", "x", "y", "z", "roll", "pitch", "yaw", "Success", "Reason"]
        )
        self.ds_table.setAlternatingRowColors(True)
        self.ds_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.ds_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        ds_header = self.ds_table.horizontalHeader()
        ds_header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        ds_header.setStretchLastSection(True)
        for col_idx, width in enumerate((45, 84, 114, 96, 70, 70, 70, 70, 70, 70, 74, 130)):
            self.ds_table.setColumnWidth(col_idx, width)
        layout.addWidget(self.ds_table, stretch=1)

        self.ds_count_lbl = QLabel("Total Records: 0")
        self.ds_count_lbl.setStyleSheet("font-weight: 600;")
        layout.addWidget(self.ds_count_lbl)
        return page

    def _build_ml_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 20, 24, 18)
        layout.setSpacing(12)

        layout.addWidget(self._make_page_title("ML Training"))

        banner = QLabel(
            "Select a robot/object dataset (requires >= 120 successful and >= 120 failed grasps) "
            "and a classifier model, then evaluate it on the Testing tab."
        )
        banner.setWordWrap(True)
        banner.setStyleSheet(
            "background-color: #ffffff; color: #374151; border: 1px solid #d1d5db; "
            "border-left: 3px solid #4a7ec7; border-radius: 3px; padding: 8px 12px; font-size: 9.5pt;"
        )
        layout.addWidget(banner)

        self.ml_tabs = QTabWidget()

        # Tab 1: Training (matches teammate's main_window.ui)
        train_tab = QWidget()
        train_tab.setStyleSheet("background-color: #f8f9fa;")
        t_layout = QVBoxLayout(train_tab)
        t_layout.setContentsMargins(20, 18, 20, 18)
        t_layout.setSpacing(12)

        t_form = QFormLayout()
        t_form.setSpacing(10)

        self.ml_dataset_combo = QComboBox()
        for ds_key, ds_label in self.controller.available_ml_datasets():
            self.ml_dataset_combo.addItem(ds_label, userData=ds_key)
        self.ml_dataset_combo.currentIndexChanged.connect(self._on_ml_dataset_changed)
        t_form.addRow("Select dataset:", self.ml_dataset_combo)

        runs_container = QWidget()
        runs_container.setStyleSheet("background: transparent;")
        rc_layout = QVBoxLayout(runs_container)
        rc_layout.setContentsMargins(0, 0, 0, 0)
        rc_layout.setSpacing(4)

        rc_top = QHBoxLayout()
        rc_top.setContentsMargins(0, 0, 0, 0)
        self.ml_runs_count_lbl = QLabel("0/0 runs checked")
        self.ml_runs_count_lbl.setStyleSheet("color: #4b5563; font-size: 9pt; background: transparent;")
        self.ml_runs_all_btn = QPushButton("Select All")
        self.ml_runs_all_btn.setMinimumHeight(22)
        self.ml_runs_all_btn.clicked.connect(lambda: self._set_all_ml_runs_checked(True))
        self.ml_runs_clear_btn = QPushButton("Clear")
        self.ml_runs_clear_btn.setMinimumHeight(22)
        self.ml_runs_clear_btn.clicked.connect(lambda: self._set_all_ml_runs_checked(False))
        rc_top.addWidget(self.ml_runs_count_lbl)
        rc_top.addStretch()
        rc_top.addWidget(self.ml_runs_all_btn)
        rc_top.addWidget(self.ml_runs_clear_btn)
        rc_layout.addLayout(rc_top)

        self.ml_runs_list = QListWidget()
        self.ml_runs_list.setFixedHeight(108)
        self.ml_runs_list.setAlternatingRowColors(True)
        self.ml_runs_list.setStyleSheet(
            "QListWidget { background-color: #ffffff; border: 1px solid #c5cad2; border-radius: 3px; }"
        )
        self.ml_runs_list.itemChanged.connect(self._on_ml_runs_changed)
        rc_layout.addWidget(self.ml_runs_list)
        t_form.addRow("Select runs:", runs_container)

        self.ml_algo_combo = QComboBox()
        for alg_id, alg_label in self.controller.available_ml_algorithms():
            self.ml_algo_combo.addItem(alg_label, userData=alg_id)
        # Default to Random Forest for PR2; auto-highlights RBF SVM when a LEAP dataset is chosen.
        rf_idx = self.ml_algo_combo.findData("random_forest")
        if rf_idx >= 0:
            self.ml_algo_combo.setCurrentIndex(rf_idx)
        self.ml_algo_combo.currentIndexChanged.connect(self._on_ml_selection_changed)
        t_form.addRow("Select Model:", self.ml_algo_combo)
        t_layout.addLayout(t_form)

        self.ml_algo_hint_lbl = QLabel("Tip: RBF SVM is recommended for LEAP Hand datasets.")
        self.ml_algo_hint_lbl.setWordWrap(True)
        self.ml_algo_hint_lbl.setStyleSheet("color: #4b5563; font-size: 9pt; background: transparent;")
        t_layout.addWidget(self.ml_algo_hint_lbl)

        self.ml_df_info_lbl = QLabel("Available samples: 0")
        self.ml_df_info_lbl.setWordWrap(True)
        self.ml_df_info_lbl.setStyleSheet("font-weight: 600; background: transparent;")
        t_layout.addWidget(self.ml_df_info_lbl)

        self.ml_train_btn = QPushButton("Train Model")
        self.ml_train_btn.setProperty("primary", "true")
        self.ml_train_btn.setMinimumHeight(38)
        self.ml_train_btn.setMinimumWidth(220)
        self.ml_train_btn.clicked.connect(self._start_ml_training)
        t_layout.addWidget(self.ml_train_btn, alignment=Qt.AlignmentFlag.AlignLeft)

        self.ml_train_progress = QProgressBar()
        self.ml_train_progress.setRange(0, 1)
        self.ml_train_progress.setValue(0)
        self.ml_train_progress.setTextVisible(False)
        self.ml_train_progress.setFixedHeight(10)
        t_layout.addWidget(self.ml_train_progress)

        res_panel = QFrame()
        res_panel.setStyleSheet(
            "QFrame { background-color: #ffffff; border: 1px solid #d1d5db; border-radius: 4px; }"
        )
        rp_layout = QVBoxLayout(res_panel)
        rp_layout.setContentsMargins(12, 10, 12, 10)
        rp_layout.setSpacing(6)
        self.ml_status_lbl = QLabel("Status: Ready to train")
        self.ml_val_acc_lbl = QLabel("Validation Accuracy: --")
        self.ml_samples_lbl = QLabel("Training Samples: 0")
        for lbl in (self.ml_status_lbl, self.ml_val_acc_lbl, self.ml_samples_lbl):
            lbl.setStyleSheet("border: none; background: transparent;")
            rp_layout.addWidget(lbl)
        t_layout.addWidget(res_panel)
        t_layout.addStretch()

        # Tab 2: Testing (matches teammate's main_window.ui)
        test_tab = QWidget()
        test_tab.setStyleSheet("background-color: #f8f9fa;")
        te_layout = QVBoxLayout(test_tab)
        te_layout.setContentsMargins(20, 18, 20, 18)
        te_layout.setSpacing(10)

        te_top = QHBoxLayout()
        self.ml_trained_model_combo = QComboBox()
        self.ml_trained_model_combo.currentIndexChanged.connect(self._on_trained_model_changed)
        self.ml_test_spin = QSpinBox()
        self.ml_test_spin.setRange(10, 100)
        self.ml_test_spin.setValue(10)
        self.ml_test_spin.setMinimumWidth(88)
        self.ml_test_btn = QPushButton("Test Model")
        self.ml_test_btn.setProperty("primary", "true")
        self.ml_test_btn.setEnabled(False)
        self.ml_test_btn.clicked.connect(self._start_ml_testing)

        te_top.addWidget(QLabel("Select Trained Model:"))
        te_top.addWidget(self.ml_trained_model_combo, stretch=1)
        te_top.addWidget(QLabel("Test Grasps:"))
        te_top.addWidget(self.ml_test_spin)
        te_top.addWidget(self.ml_test_btn)
        te_layout.addLayout(te_top)

        self.ml_test_table = QTableWidget(0, 4)
        self.ml_test_table.setHorizontalHeaderLabels(
            ["Test No.", "ML Prediction", "Actual Result", "Correct?"]
        )
        self.ml_test_table.setAlternatingRowColors(True)
        self.ml_test_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.ml_test_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        te_layout.addWidget(self.ml_test_table, stretch=1)

        self.ml_test_acc_lbl = QLabel("Prediction Accuracy: --")
        self.ml_test_acc_lbl.setStyleSheet("font-weight: 600; background: transparent;")
        te_layout.addWidget(self.ml_test_acc_lbl)

        self.ml_tabs.addTab(train_tab, "Training")
        self.ml_tabs.addTab(test_tab, "Testing")
        layout.addWidget(self.ml_tabs, stretch=1)
        self._refresh_ml_runs_list(reset_checks=True)
        self._refresh_ml_dataset_summary()
        return page

    def _build_reports_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 20, 24, 18)
        layout.setSpacing(12)

        layout.addWidget(self._make_page_title("Reports"))

        grid = QGridLayout()
        grid.setSpacing(12)
        c1, self.rep_total_lbl = self._make_metric_tile("Total Grasps", "0")
        c2, self.rep_rate_lbl = self._make_metric_tile("Grasp Success Rate", "--")
        c3, self.rep_runs_lbl = self._make_metric_tile("Simulation Runs", "0")
        c4, self.rep_models_lbl = self._make_metric_tile("Trained Models", "0")
        grid.addWidget(c1, 0, 0)
        grid.addWidget(c2, 0, 1)
        grid.addWidget(c3, 1, 0)
        grid.addWidget(c4, 1, 1)
        layout.addLayout(grid)

        hdr = QLabel("Dataset Statistics & Summary Report")
        hdr.setStyleSheet("font-size: 11.5pt; font-weight: 600;")
        layout.addWidget(hdr)

        self.rep_text = QTextEdit()
        self.rep_text.setReadOnly(True)
        layout.addWidget(self.rep_text, stretch=1)

        bottom = QHBoxLayout()
        self.rep_type_combo = QComboBox()
        self.rep_type_combo.addItems(
            [
                "Dataset Statistics",
                "Model Performance",
                "Pairwise Breakdown",
                "User Activity Logs",
                "System Logs",
                "Error Logs Only",
                "KUKA Reachability Summary",
            ]
        )
        gen_btn = QPushButton("Generate Report")
        gen_btn.setProperty("primary", "true")
        gen_btn.clicked.connect(self._generate_report)

        exp_btn = QPushButton("Export Report TXT...")
        exp_btn.clicked.connect(self._export_report_txt)

        bottom.addWidget(QLabel("Report Type:"))
        bottom.addWidget(self.rep_type_combo)
        bottom.addWidget(gen_btn)
        bottom.addStretch()
        bottom.addWidget(exp_btn)
        layout.addLayout(bottom)
        return page

    def _build_admin_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 20, 24, 18)
        layout.setSpacing(10)

        top = QHBoxLayout()
        top.addWidget(self._make_page_title("Admin Console"))
        top.addStretch()
        refresh_btn = QPushButton("Refresh All Users && Sync")
        refresh_btn.setProperty("primary", "true")
        refresh_btn.clicked.connect(self.refresh_admin_console)
        export_all_btn = QPushButton("Export All Users CSV...")
        export_all_btn.clicked.connect(lambda: self._export_csv(scope="all", include_metadata=True))
        top.addWidget(refresh_btn)
        top.addWidget(export_all_btn)
        layout.addLayout(top)

        tabs = QTabWidget()

        self.admin_users_table = QTableWidget(0, 4)
        self.admin_users_table.setHorizontalHeaderLabels(["Email", "Display Name", "Role", "Created At"])
        self.admin_users_table.setAlternatingRowColors(True)
        self.admin_users_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.admin_users_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        tabs.addTab(self.admin_users_table, "Registered Users")

        grasps_tab = QWidget()
        grasps_tab.setStyleSheet("background-color: #f8f9fa;")
        gt_layout = QVBoxLayout(grasps_tab)
        replay_admin_btn = QPushButton("Replay Selected Record in 3D PyBullet")
        replay_admin_btn.clicked.connect(self._replay_selected_admin_row)
        gt_layout.addWidget(replay_admin_btn, alignment=Qt.AlignmentFlag.AlignRight)

        self.admin_grasps_table = QTableWidget(0, 10)
        self.admin_grasps_table.setHorizontalHeaderLabels(
            ["Owner Email", "Gripper", "Object", "Base", "x", "y", "z", "Success", "Reason", "Synced"]
        )
        self.admin_grasps_table.setAlternatingRowColors(True)
        self.admin_grasps_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.admin_grasps_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        ag_header = self.admin_grasps_table.horizontalHeader()
        ag_header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        ag_header.setStretchLastSection(True)
        for col_idx, width in enumerate((165, 84, 112, 46, 70, 70, 70, 74, 130, 68)):
            self.admin_grasps_table.setColumnWidth(col_idx, width)
        gt_layout.addWidget(self.admin_grasps_table)
        tabs.addTab(grasps_tab, "All Users' Grasp Records")

        self.admin_logs_table = QTableWidget(0, 6)
        self.admin_logs_table.setHorizontalHeaderLabels(
            ["Time (UTC)", "Level", "Module", "User Email", "Action", "Details"]
        )
        self.admin_logs_table.setAlternatingRowColors(True)
        self.admin_logs_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        al_header = self.admin_logs_table.horizontalHeader()
        al_header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        al_header.setStretchLastSection(True)
        for col_idx, width in enumerate((145, 72, 92, 165, 145, 260)):
            self.admin_logs_table.setColumnWidth(col_idx, width)
        tabs.addTab(self.admin_logs_table, "System Activity Logs")

        layout.addWidget(tabs, stretch=1)
        return page

    def _build_faq_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 20, 24, 18)
        layout.setSpacing(10)
        layout.addWidget(self._make_page_title("Q&A"))

        browser = QTextBrowser()
        browser.setHtml(
            """
            <h3>GraspLab — Frequently Asked Questions</h3>
            <p><b>1. What is GraspLab?</b><br>
            GraspLab is a robotic grasp simulation and machine learning application. It allows users to generate grasp data, analyse grasp results, and train models to predict grasp success.</p>

            <p><b>2. How do I run a simulation?</b><br>
            Go to the Simulation page, select a gripper and an object, choose the number of grasp attempts, and click Start Simulation.</p>

            <p><b>3. What is a 6D grasp pose?</b><br>
            A 6D grasp pose describes the position (X, Y, Z) and orientation (Roll, Pitch, Yaw) of the gripper.</p>

            <p><b>4. How is grasp success determined?</b><br>
            A grasp is successful if the gripper lifts the object and holds it securely for more than 3 seconds. Successful grasps are labelled 1, and failed grasps are labelled 0.</p>

            <p><b>5. Where can I view simulation results?</b><br>
            Open the Dataset page to view grasp records, including pose parameters and success or failure labels. You can filter the results.</p>

            <p><b>6. How do I train a machine learning model?</b><br>
            Go to ML Training, select a dataset and an algorithm, then click Train Model.</p>

            <p><b>7. Which machine learning models are available?</b><br>
            The interface includes Random Forest, SVM, and Logistic Regression as model options.</p>

            <p><b>8. How do I test a trained model?</b><br>
            Open the Testing tab, select a trained model and the number of test grasps, then click Test Model.</p>

            <p><b>9. What does prediction accuracy mean?</b><br>
            Prediction accuracy is the percentage of tested grasps for which the model prediction matches the actual simulation result.</p>

            <p><b>10. How do I generate a report?</b><br>
            Open Reports, choose a report type, and click Generate Report.</p>
            """
        )
        layout.addWidget(browser, stretch=1)
        return page

    # ------------------------------------------------------------------
    # Actions & Refresh
    # ------------------------------------------------------------------
    def show_page(self, key: str) -> None:
        if key not in self.pages:
            return
        self._current_page = key
        self._update_nav_styles(key)
        self.stack.setCurrentWidget(self.pages[key])
        if key == "dashboard":
            self.refresh_dashboard()
        elif key == "dataset":
            self.refresh_dataset_table()
        elif key == "ml":
            self._refresh_ml_info()
        elif key == "reports":
            self._generate_report()
        elif key == "admin":
            self.refresh_admin_console()

    def refresh_all(self) -> None:
        self.refresh_dashboard()
        if self._current_page == "dataset":
            self.refresh_dataset_table()
        elif self._current_page == "ml":
            self._refresh_ml_info()
        elif self._current_page == "reports":
            self._generate_report()
        elif self._current_page == "admin" and "admin" in self.pages:
            self.refresh_admin_console()

    def _format_log_line(self, log: ActivityLog, *, include_user: bool = False) -> str:
        """Render an ActivityLog record with level, module, action, and readable details."""
        level, module, summary = self.controller.describe_log(log)
        user_part = f" ({log.user_email})" if include_user else ""
        return f"[{log.created_at[:19]}] [{level}] [{module}]{user_part} {log.action} — {summary}"

    def refresh_dashboard(self) -> None:
        try:
            summary = self.controller.get_dashboard_summary(scope="mine")
        except GraspLabError as exc:
            self.statusBar().showMessage(f"Dashboard error: {exc}")
            return
        rate = summary["success_rate"]
        rate_str = f"{rate:.1f}%" if rate is not None else "--"

        self.dash_total_lbl.setText(str(summary["total_grasps"]))
        self.dash_rate_lbl.setText(rate_str)
        self.dash_runs_lbl.setText(str(summary["total_runs"]))
        self.dash_models_lbl.setText(str(summary["trained_models"]))

        self.rep_total_lbl.setText(str(summary["total_grasps"]))
        self.rep_rate_lbl.setText(rate_str)
        self.rep_runs_lbl.setText(str(summary["total_runs"]))
        self.rep_models_lbl.setText(str(summary["trained_models"]))

        lines = [self._format_log_line(log) for log in summary["recent_logs"]]
        self.dash_activity_box.setPlainText("\n".join(lines) if lines else "No activity recorded yet.")

    def _start_simulation(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        gripper_type = str(self.sim_gripper_combo.currentData())
        object_type = str(self.sim_object_combo.currentData())
        n_samples = int(self.sim_samples_spin.value())
        seed = int(self.sim_seed_spin.value())

        self.sim_start_btn.setEnabled(False)
        self.sim_cancel_btn.setEnabled(True)
        self.sim_progress.setValue(0)
        self.sim_total_val_lbl.setText("Total Grasps : 0")
        self.sim_succ_val_lbl.setText("Successful : 0")
        self.sim_fail_val_lbl.setText("Failed : 0")
        live_preview = self.sim_live_preview_chk.isChecked()
        self.sim_status_lbl.setText(
            "Starting simulation with live 3D preview..."
            if live_preview
            else "Starting simulation..."
        )

        self.worker = SimulationWorker(
            self.controller,
            gripper_type,
            object_type,
            n_samples,
            seed,
            live_preview=live_preview,
        )
        self.worker.progress.connect(self._on_sim_progress)
        self.worker.finished_ok.connect(self._on_sim_finished)
        self.worker.failed.connect(self._on_sim_failed)
        self.worker.start()

    def _cancel_simulation(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.cancel()
            self.sim_status_lbl.setText("Stopping after current trial...")
            self.sim_cancel_btn.setEnabled(False)

    def _on_sim_progress(self, collected: int, target: int, successes: int, _rejected: int, msg: str) -> None:
        pct = int(round(collected * 100 / max(1, target)))
        self.sim_progress.setValue(pct)
        self.sim_status_lbl.setText(msg)
        self.sim_total_val_lbl.setText(f"Total Grasps : {collected} / {target}")
        self.sim_succ_val_lbl.setText(f"Successful : {successes}")
        self.sim_fail_val_lbl.setText(f"Failed : {collected - successes}")

    def _on_sim_finished(self, run: SimulationRun, records: list[GraspRecord], persist_msg: str) -> None:
        self.sim_start_btn.setEnabled(True)
        self.sim_cancel_btn.setEnabled(False)
        self.sim_progress.setValue(
            100 if run.collected_samples >= run.requested_samples else self.sim_progress.value()
        )
        self.last_run_records = records
        self.sim_total_val_lbl.setText(f"Total Grasps : {run.collected_samples}")
        self.sim_succ_val_lbl.setText(f"Successful : {run.success_count}")
        self.sim_fail_val_lbl.setText(f"Failed : {run.collected_samples - run.success_count}")
        # Rotate seed after each completed run so subsequent runs collect distinct poses.
        self.sim_seed_spin.setValue(self._next_random_seed(exclude=run.seed))

        self.save_plot_btn.setEnabled(bool(records))
        self.pose_canvas.plot_records(
            records,
            title=f"3D Gripper Direction Visualization ({run.gripper_type} + {run.object_type})",
        )
        self.sim_status_lbl.setText(f"Done. {persist_msg}")
        self.statusBar().showMessage(persist_msg)
        self.refresh_all()
        QMessageBox.information(
            self,
            "Simulation Complete",
            f"Collected {run.collected_samples} grasps "
            f"({run.success_count} succeeded, {run.collected_samples - run.success_count} failed).\n\n{persist_msg}",
        )

    def _save_3d_plot(self) -> None:
        if not self.last_run_records:
            return
        path_str, _ = QFileDialog.getSaveFileName(
            self, "Save 3D Direction Plot", "gripper_direction_3d.png", "PNG Images (*.png)"
        )
        if not path_str:
            return
        out = save_direction_plot_png(self.last_run_records, Path(path_str))
        QMessageBox.information(self, "Plot Saved", f"Saved 3D Gripper Direction Visualization to:\n{out}")

    def _on_sim_failed(self, err: str) -> None:
        self.sim_start_btn.setEnabled(True)
        self.sim_cancel_btn.setEnabled(False)
        self.sim_status_lbl.setText(f"Error: {err}")
        if err != "Simulation cancelled by user.":
            self.controller.record_system_error("Simulation", err, action="simulation_failed")
            self.refresh_dashboard()
        QMessageBox.critical(self, "Simulation Error", err)

    def _launch_replay_subprocess(self, record: GraspRecord) -> None:
        """Spawn a separate PyBullet GUI process so Qt stays responsive on Windows."""
        project_root = Path(__file__).resolve().parents[2]
        cmd = [sys.executable, "-m", "src.main", "--replay-id", record.id]
        try:
            subprocess.Popen(cmd, cwd=str(project_root))
            self.statusBar().showMessage(
                f"Opened 3D replay for {record.gripper_type} + {record.object_type}."
            )
        except OSError as exc:
            self.controller.record_system_error(
                "Replay",
                exc,
                action="replay_failed",
                extra={"record_id": record.id, "gripper_type": record.gripper_type},
            )
            self.refresh_dashboard()
            QMessageBox.warning(self, "Replay Error", f"Could not start 3D replay process: {exc}")

    def refresh_dataset_table(self) -> None:
        res_text = self.ds_result_filter.currentText()
        result_filter = None
        if res_text.startswith("Success"):
            result_filter = 1
        elif res_text.startswith("Failed"):
            result_filter = 0

        gripper = str(self.ds_gripper_filter.currentData())
        obj = str(self.ds_object_filter.currentData())

        try:
            records = self.controller.get_grasp_records(
                scope="mine",
                result_filter=result_filter,
                gripper_type=gripper,
                object_type=obj,
                limit=1000,
            )
        except GraspLabError as exc:
            self.statusBar().showMessage(str(exc))
            return

        self.dataset_records = records
        self.ds_table.setUpdatesEnabled(False)
        try:
            self.ds_table.setRowCount(len(records))
            for row_idx, r in enumerate(records):
                arm_label = f"KUKA Base {r.arm_base_index}" if r.arm_reachable else "Out of reach"
                vals = [
                    row_idx + 1,
                    r.gripper_type,
                    r.object_type,
                    arm_label,
                    f"{r.x:.4f}",
                    f"{r.y:.4f}",
                    f"{r.z:.4f}",
                    f"{r.roll:.4f}",
                    f"{r.pitch:.4f}",
                    f"{r.yaw:.4f}",
                    r.success,
                    r.failure_reason or "stable_hold",
                ]
                for col_idx, val in enumerate(vals):
                    self.ds_table.setItem(row_idx, col_idx, QTableWidgetItem(str(val)))
        finally:
            self.ds_table.setUpdatesEnabled(True)
        suffix = " (latest 1000)" if len(records) == 1000 else ""
        self.ds_count_lbl.setText(f"Total Records: {len(records)}{suffix}")

    def _replay_selected_dataset_row(self) -> None:
        row = self.ds_table.currentRow()
        if row < 0 or row >= len(self.dataset_records):
            QMessageBox.information(self, "Select a Row", "Please select a grasp record in the table first.")
            return
        self._launch_replay_subprocess(self.dataset_records[row])

    def _export_csv(self, scope: str = "mine", include_metadata: bool = False) -> None:
        path_str, _ = QFileDialog.getSaveFileName(
            self, "Export Grasp Dataset CSV", "grasps_export.csv", "CSV Files (*.csv)"
        )
        if not path_str:
            return
        try:
            out = self.controller.export_dataset_csv(
                Path(path_str), scope=scope, include_metadata=include_metadata
            )
            QMessageBox.information(self, "Export Successful", f"Exported dataset to:\n{out}")
        except GraspLabError as exc:
            QMessageBox.warning(self, "Export Error", str(exc))

    def _refresh_ml_info(self) -> None:
        self._refresh_ml_runs_list(reset_checks=False)
        self._refresh_ml_dataset_summary()
        self._refresh_ml_models_combo()

    @staticmethod
    def _next_random_seed(exclude: int | None = None) -> int:
        candidate = int(secrets.randbelow(900000) + 100)
        if exclude is not None and candidate == exclude:
            return (candidate + 137) % 900000 + 100
        return candidate

    def _selected_ml_run_ids(self) -> list[str]:
        selected: list[str] = []
        for idx in range(self.ml_runs_list.count()):
            item = self.ml_runs_list.item(idx)
            if item is None:
                continue
            rid = item.data(Qt.ItemDataRole.UserRole)
            if rid and item.checkState() == Qt.CheckState.Checked:
                selected.append(str(rid))
        return selected

    def _update_ml_runs_counter(self) -> None:
        total = 0
        checked = 0
        for idx in range(self.ml_runs_list.count()):
            item = self.ml_runs_list.item(idx)
            if item is not None and item.data(Qt.ItemDataRole.UserRole):
                total += 1
                if item.checkState() == Qt.CheckState.Checked:
                    checked += 1
        self.ml_runs_count_lbl.setText(f"{checked}/{total} runs checked" if total else "0 runs available")

    def _refresh_ml_runs_list(self, *, reset_checks: bool = False) -> None:
        ds_key = str(self.ml_dataset_combo.currentData() or "sqlite:kuka_pr2:cube_small")
        preserve = (not reset_checks) and (ds_key == self._ml_runs_dataset_key)
        prev_states: dict[str, bool] = {}
        if preserve:
            for idx in range(self.ml_runs_list.count()):
                item = self.ml_runs_list.item(idx)
                if item is not None and item.data(Qt.ItemDataRole.UserRole):
                    prev_states[str(item.data(Qt.ItemDataRole.UserRole))] = (
                        item.checkState() == Qt.CheckState.Checked
                    )
        self._ml_runs_dataset_key = ds_key

        try:
            runs = self.controller.available_ml_runs(ds_key)
        except GraspLabError:
            runs = []

        self.ml_runs_list.blockSignals(True)
        try:
            self.ml_runs_list.clear()
            if not runs:
                placeholder = QListWidgetItem("No simulation runs recorded for this pairing yet.")
                placeholder.setFlags(Qt.ItemFlag.NoItemFlags)
                self.ml_runs_list.addItem(placeholder)
                self.ml_runs_all_btn.setEnabled(False)
                self.ml_runs_clear_btn.setEnabled(False)
            else:
                for idx, run in enumerate(runs, 1):
                    ok_cnt = int(run.success_count)
                    fail_cnt = max(0, int(run.collected_samples) - ok_cnt)
                    ts = run.created_at[:16].replace("T", " ")
                    text = (
                        f"Run #{idx} · {ts} UTC · {run.collected_samples} grasps "
                        f"({ok_cnt} S / {fail_cnt} F) · Seed {run.seed}"
                    )
                    item = QListWidgetItem(text)
                    item.setData(Qt.ItemDataRole.UserRole, run.id)
                    item.setFlags(
                        item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled
                    )
                    is_checked = prev_states.get(run.id, True) if preserve else True
                    item.setCheckState(Qt.CheckState.Checked if is_checked else Qt.CheckState.Unchecked)
                    self.ml_runs_list.addItem(item)
                self.ml_runs_all_btn.setEnabled(True)
                self.ml_runs_clear_btn.setEnabled(True)
        finally:
            self.ml_runs_list.blockSignals(False)
        self._update_ml_runs_counter()

    def _set_all_ml_runs_checked(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        self.ml_runs_list.blockSignals(True)
        try:
            for idx in range(self.ml_runs_list.count()):
                item = self.ml_runs_list.item(idx)
                if item is not None and item.data(Qt.ItemDataRole.UserRole):
                    item.setCheckState(state)
        finally:
            self.ml_runs_list.blockSignals(False)
        self._on_ml_runs_changed()

    def _on_ml_runs_changed(self) -> None:
        self._ml_job_seq += 1
        self._update_ml_runs_counter()
        self._refresh_ml_dataset_summary()

    def _refresh_ml_dataset_summary(self) -> None:
        ds_key = str(self.ml_dataset_combo.currentData() or "sqlite:kuka_pr2:cube_small")
        selected_runs = self._selected_ml_run_ids()
        try:
            info = self.controller.get_ml_dataset_summary(ds_key, run_ids=selected_runs)
        except Exception as exc:
            self.ml_df_info_lbl.setStyleSheet("font-weight: 600; color: #b91c1c; background: transparent;")
            self.ml_df_info_lbl.setText(f"Dataset error: {exc}")
            return
        color = "#15803d" if info["ready"] else "#b91c1c"
        self.ml_df_info_lbl.setStyleSheet(f"font-weight: 600; color: {color}; background: transparent;")
        self.ml_df_info_lbl.setText(str(info["message"]))
        self.ml_samples_lbl.setText(
            f"Available Rows: {info['total_rows']} "
            f"(Unique Success={info['success_count']}, Unique Failed={info['failure_count']}, "
            f"Required>={info['required_per_class']} each)"
        )

    def _on_ml_dataset_changed(self) -> None:
        ds_key = str(self.ml_dataset_combo.currentData() or "")
        recommended = "svm" if "kuka_leap" in ds_key else "random_forest"
        rec_idx = self.ml_algo_combo.findData(recommended)
        if rec_idx >= 0:
            self.ml_algo_combo.blockSignals(True)
            try:
                self.ml_algo_combo.setCurrentIndex(rec_idx)
            finally:
                self.ml_algo_combo.blockSignals(False)
        self._refresh_ml_runs_list(reset_checks=True)
        self._on_ml_selection_changed()

    def _on_ml_selection_changed(self) -> None:
        self._ml_job_seq += 1
        self._refresh_ml_dataset_summary()

    def _refresh_ml_models_combo(self, select_model_id: str | None = None) -> None:
        try:
            models = self.controller.get_ml_models(scope="mine")
        except GraspLabError:
            return
        self.ml_models = models
        prev_id = select_model_id or self.ml_trained_model_combo.currentData()
        self.ml_trained_model_combo.blockSignals(True)
        try:
            self.ml_trained_model_combo.clear()
            if not models:
                self.ml_trained_model_combo.addItem("No trained checkpoint loaded", userData=None)
            else:
                for m in models:
                    val_str = f"{m.validation_accuracy:.1%}" if m.validation_accuracy is not None else "--"
                    has_ckpt = self.controller.has_local_ml_checkpoint(m)
                    suffix = "" if has_ckpt else " [checkpoint local to training PC]"
                    label = f"{m.model_name} | {m.gripper_type}/{m.object_type} (Val: {val_str}){suffix}"
                    self.ml_trained_model_combo.addItem(label, userData=m.id)
            if prev_id:
                idx = self.ml_trained_model_combo.findData(prev_id)
                if idx >= 0:
                    self.ml_trained_model_combo.setCurrentIndex(idx)
        finally:
            self.ml_trained_model_combo.blockSignals(False)
        self._on_trained_model_changed()

    def _sync_trained_model_ui(self) -> None:
        model_id = self.ml_trained_model_combo.currentData()
        if not model_id:
            self.ml_test_btn.setEnabled(False)
            self.ml_test_acc_lbl.setText("Prediction Accuracy: --")
            return
        model = next((m for m in self.ml_models if m.id == model_id), None)
        if model is None:
            self.ml_test_btn.setEnabled(False)
            return
        has_ckpt = self.controller.has_local_ml_checkpoint(model)
        running = self.ml_test_worker is not None and self.ml_test_worker.isRunning()
        self.ml_test_btn.setEnabled(has_ckpt and not running)
        hist = list((model.metrics_json or {}).get("test_history") or [])
        if hist:
            last = hist[-1]
            self.ml_test_acc_lbl.setText(
                f"Latest Prediction Accuracy: {last['accuracy']:.1%} "
                f"({last['n_trials']} trials · Physical Success: {last['physical_grasp_success_rate']:.1%})"
            )
        elif not has_ckpt:
            self.ml_test_acc_lbl.setText(
                "Prediction Accuracy: -- (train on this device to enable testing)"
            )
        else:
            self.ml_test_acc_lbl.setText("Prediction Accuracy: -- (ready to test)")

    def _on_trained_model_changed(self) -> None:
        self._ml_job_seq += 1
        self._sync_trained_model_ui()

    def _set_ml_training_busy(self, busy: bool, *, succeeded: bool = False) -> None:
        has_runs = self.ml_runs_list.count() > 0 and bool(
            self.ml_runs_list.item(0).data(Qt.ItemDataRole.UserRole)
        )
        self.ml_train_btn.setEnabled(not busy)
        self.ml_dataset_combo.setEnabled(not busy)
        self.ml_algo_combo.setEnabled(not busy)
        self.ml_runs_list.setEnabled(not busy)
        self.ml_runs_all_btn.setEnabled((not busy) and has_runs)
        self.ml_runs_clear_btn.setEnabled((not busy) and has_runs)
        if busy:
            self.ml_train_btn.setText("Training in progress...")
            self.ml_train_progress.setRange(0, 0)
            self.ml_test_btn.setEnabled(False)
        else:
            self.ml_train_btn.setText("Train Model")
            self.ml_train_progress.setRange(0, 1)
            self.ml_train_progress.setValue(1 if succeeded else 0)

    def _prompt_model_name_dialog(
        self,
        model: MLModelRecord,
        cv_txt: str,
        val_txt: str,
        sync_note: str,
    ) -> str | None:
        dialog = ModelTrainedDialog(self, model, cv_txt, val_txt, sync_note)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            return dialog.custom_name
        return None

    def _start_ml_training(self) -> None:
        if self.ml_train_worker is not None and self.ml_train_worker.isRunning():
            return
        ds_key = str(self.ml_dataset_combo.currentData() or "sqlite:kuka_pr2:cube_small")
        alg_id = str(self.ml_algo_combo.currentData() or "random_forest")
        selected_runs = self._selected_ml_run_ids()
        has_any_runs = self.ml_runs_list.count() > 0 and bool(
            self.ml_runs_list.item(0).data(Qt.ItemDataRole.UserRole)
        )
        if has_any_runs and not selected_runs:
            QMessageBox.warning(
                self,
                "No Runs Selected",
                "Please check at least one simulation run to include in training.",
            )
            return
        try:
            info = self.controller.get_ml_dataset_summary(ds_key, run_ids=selected_runs)
        except GraspLabError as exc:
            QMessageBox.warning(self, "Dataset Error", str(exc))
            return
        if not info["ready"]:
            req = int(info.get("required_per_class", 120))
            raw_pos = int(info.get("raw_success_count", info["success_count"]))
            raw_neg = int(info.get("raw_failure_count", info["failure_count"]))
            dedupe_note = (
                "\nNote: Duplicate poses (e.g. from repeated seeds) are removed before training. "
                "Collect more runs using a different Random Seed."
                if min(raw_pos, raw_neg) >= req
                else ""
            )
            msg = (
                f"Not enough unique valid data to train a model for {info['pairing']}.\n\n"
                f"Unique pose counts: Success = {info['success_count']}, Failed = {info['failure_count']}.\n"
                f"Requirement: at least {req} unique successful and {req} unique failed grasps.{dedupe_note}"
            )
            self.controller.record_system_error(
                "ML",
                info["message"],
                action="ml_training_failed",
                extra={"dataset_key": ds_key, "algorithm_id": alg_id},
            )
            self.ml_status_lbl.setText(
                f"Status: Insufficient data (Success={info['success_count']}/{req}, "
                f"Failed={info['failure_count']}/{req})"
            )
            self.refresh_dashboard()
            QMessageBox.warning(self, "Insufficient Training Data", msg)
            return
        self._ml_job_seq += 1
        token = self._ml_job_seq

        self._set_ml_training_busy(True)
        self.ml_status_lbl.setText("Status: Training and evaluating model...")
        self.statusBar().showMessage("Training model...")

        self.ml_train_worker = MLTrainWorker(
            self.controller,
            ds_key,
            alg_id,
            token,
            run_ids=selected_runs,
        )
        self.ml_train_worker.finished_ok.connect(self._on_ml_train_finished)
        self.ml_train_worker.failed.connect(self._on_ml_train_failed)
        self.ml_train_worker.start()

    def _on_ml_train_finished(self, model: MLModelRecord, sync_note: str, token: int) -> None:
        self._set_ml_training_busy(False, succeeded=True)
        if token != self._ml_job_seq or self.controller.session is None:
            return
        meta = model.metrics_json or {}
        cv_acc = meta.get("cv_accuracy")
        cv_txt = f"{float(cv_acc):.1%}" if cv_acc is not None else "--"
        val_txt = f"{model.validation_accuracy:.1%}" if model.validation_accuracy is not None else "--"
        self.ml_status_lbl.setText(f"Status: Trained {model.model_name} ({meta.get('pairing', '')}) — {sync_note}")
        self.ml_val_acc_lbl.setText(f"Validation Accuracy: {val_txt} (5-Fold CV: {cv_txt})")
        self.ml_samples_lbl.setText(
            f"Training Samples: {meta.get('training_rows', model.train_samples)} train / "
            f"{meta.get('validation_rows', 0)} val (Balanced classes)"
        )
        self.statusBar().showMessage(sync_note)
        self.refresh_dashboard()
        self._refresh_ml_models_combo(select_model_id=model.id)

        custom_name = self._prompt_model_name_dialog(model, cv_txt, val_txt, sync_note)
        if custom_name and custom_name != model.model_name:
            try:
                model, sync_note = self.controller.rename_ml_model(model.id, custom_name)
                self.ml_status_lbl.setText(
                    f"Status: Saved '{model.model_name}' ({meta.get('pairing', '')}) — {sync_note}"
                )
                self.statusBar().showMessage(sync_note)
                self.refresh_dashboard()
                self._refresh_ml_models_combo(select_model_id=model.id)
            except GraspLabError as exc:
                QMessageBox.warning(self, "Rename Model Failed", str(exc))

    def _on_ml_train_failed(self, err_msg: str, token: int) -> None:
        self._set_ml_training_busy(False, succeeded=False)
        self._sync_trained_model_ui()
        if token != self._ml_job_seq:
            return
        self.ml_status_lbl.setText(f"Status: Error — {err_msg.splitlines()[0]}")
        QMessageBox.warning(self, "ML Training Failed", err_msg)

    def _start_ml_testing(self) -> None:
        if self.ml_test_worker is not None and self.ml_test_worker.isRunning():
            return
        model_id = self.ml_trained_model_combo.currentData()
        if not model_id:
            QMessageBox.information(self, "No Model", "Please train a model first.")
            return
        n_trials = int(self.ml_test_spin.value())
        self._ml_job_seq += 1
        token = self._ml_job_seq

        self.ml_test_btn.setEnabled(False)
        self.ml_test_btn.setText("Testing...")
        self.ml_train_btn.setEnabled(False)
        self.ml_test_acc_lbl.setText(f"Running {n_trials} test trials...")
        self.statusBar().showMessage(f"Running {n_trials} ML test trials...")

        self.ml_test_worker = MLTestWorker(self.controller, str(model_id), n_trials, token)
        self.ml_test_worker.finished_ok.connect(self._on_ml_test_finished)
        self.ml_test_worker.failed.connect(self._on_ml_test_failed)
        self.ml_test_worker.start()

    def _on_ml_test_finished(self, result: dict[str, Any], sync_note: str, token: int) -> None:
        self.ml_test_btn.setText("Test Model")
        self.ml_train_btn.setEnabled(True)
        if token != self._ml_job_seq or self.controller.session is None:
            return
        trials = list(result.get("trials") or [])
        self.ml_test_table.setUpdatesEnabled(False)
        try:
            self.ml_test_table.setRowCount(len(trials))
            for idx, tr in enumerate(trials):
                pred = int(tr["prediction"])
                prob = tr.get("probability")
                pred_str = (
                    f"{'Success (1)' if pred == 1 else 'Fail (0)'}"
                    + (f" [{float(prob):.2f}]" if prob is not None else "")
                )
                actual_str = "Success (1)" if int(tr["actual_success"]) == 1 else "Fail (0)"
                corr_str = "Yes" if tr["correct"] else "No"
                vals = [tr["trial_no"], pred_str, actual_str, corr_str]
                for c, val in enumerate(vals):
                    self.ml_test_table.setItem(idx, c, QTableWidgetItem(str(val)))
        finally:
            self.ml_test_table.setUpdatesEnabled(True)

        correct_cnt = sum(1 for t in trials if t["correct"])
        acc = float(result["accuracy"])
        phys_rate = float(result["physical_grasp_success_rate"])
        self.ml_test_acc_lbl.setText(
            f"Prediction Accuracy: {acc:.1%} ({correct_cnt}/{len(trials)}) · "
            f"Physical Grasp Success Rate: {phys_rate:.1%}"
        )
        self.statusBar().showMessage(sync_note)
        self.refresh_dashboard()
        self._refresh_ml_models_combo(select_model_id=str(result["model_id"]))
        QMessageBox.information(
            self,
            "ML Testing Complete",
            f"Model: {result['model_name']}\n"
            f"Seed: {result['seed']}\n"
            f"Prediction Accuracy: {acc:.1%} ({correct_cnt}/{len(trials)})\n"
            f"Physical Grasp Success Rate: {phys_rate:.1%}\n\n{sync_note}",
        )

    def _on_ml_test_failed(self, err_msg: str, token: int) -> None:
        self.ml_test_btn.setText("Test Model")
        self.ml_train_btn.setEnabled(True)
        self._sync_trained_model_ui()
        if err_msg != "ML test cancelled by user." and not getattr(
            self.ml_test_worker, "_controller_logged", False
        ):
            self.controller.record_system_error("ML", err_msg, action="ml_testing_failed")
            self.refresh_dashboard()
        if token != self._ml_job_seq:
            return
        self.ml_test_acc_lbl.setText("Prediction Accuracy: --")
        QMessageBox.warning(self, "ML Testing Failed", err_msg)

    def _generate_report(self) -> None:
        try:
            summary = self.controller.get_dashboard_summary(scope="mine")
        except GraspLabError as exc:
            self.rep_text.setPlainText(f"Could not generate report: {exc}")
            return

        kind = self.rep_type_combo.currentText()
        lines = [f"=== GraspLab Report: {kind} ==="]
        rate = summary["success_rate"]
        lines.append(f"Total Grasps: {summary['total_grasps']}")
        lines.append(f"Successful Grasps: {summary['successful_grasps']}")
        lines.append(f"Failed Grasps: {summary['failed_grasps']}")
        lines.append(f"Overall Success Rate: {rate:.2f}%" if rate is not None else "Overall Success Rate: --")
        lines.append(f"Total Simulation Runs: {summary['total_runs']}")
        lines.append(f"Trained ML Models: {summary['trained_models']}")
        latest_val = summary.get("latest_validation_accuracy")
        lines.append(
            f"Latest ML Validation Accuracy: {latest_val:.1%}"
            if latest_val is not None
            else "Latest ML Validation Accuracy: --"
        )
        lines.append("")

        if kind == "Model Performance":
            models = self.controller.get_ml_models(scope="mine")
            lines.append("--- Trained ML Classifiers ---")
            if not models:
                lines.append("No trained ML models recorded yet.")
            for m in models:
                meta = m.metrics_json or {}
                cv_val = meta.get("cv_accuracy")
                cv_str = f"{float(cv_val):.1%}" if cv_val is not None else "--"
                val_str = f"{m.validation_accuracy:.1%}" if m.validation_accuracy is not None else "--"
                test_acc = meta.get("latest_test_accuracy")
                test_str = f"{float(test_acc):.1%}" if test_acc is not None else "Not tested yet"
                lines.append(
                    f"• {m.model_name} ({m.gripper_type}/{m.object_type}) | "
                    f"Train={m.train_samples} | CV={cv_str} | Val={val_str} | Test={test_str}"
                )
        elif kind == "Pairwise Breakdown":
            lines.append("--- Breakdown by Gripper + Object ---")
            for pair, stats in summary["breakdown_by_pair"].items():
                p_rate = (stats["success"] / stats["total"] * 100.0) if stats["total"] else 0.0
                lines.append(f"{pair}: {stats['success']}/{stats['total']} ({p_rate:.1f}%)")
        elif kind == "User Activity Logs":
            lines.append("--- Recent User Activity ---")
            logs = self.controller.get_system_logs(scope="mine", limit=50)
            if not logs:
                lines.append("No activity recorded yet.")
            for log in logs:
                lines.append(self._format_log_line(log))
        elif kind == "System Logs":
            is_admin = bool(self.controller.session and self.controller.session.user.is_admin)
            log_scope = "all" if is_admin else "mine"
            lines.append(
                f"--- System Logs ({'All Users & System' if is_admin else 'My Account'}) ---"
            )
            logs = self.controller.get_system_logs(scope=log_scope, limit=100)
            if not logs:
                lines.append("No system logs recorded yet.")
            for log in logs:
                lines.append(self._format_log_line(log, include_user=is_admin))
        elif kind == "Error Logs Only":
            is_admin = bool(self.controller.session and self.controller.session.user.is_admin)
            log_scope = "all" if is_admin else "mine"
            lines.append(
                f"--- Error Logs Only ({'All Users & System' if is_admin else 'My Account'}) ---"
            )
            logs = self.controller.get_system_logs(
                scope=log_scope, level_filter="ERROR", limit=100
            )
            if not logs:
                lines.append("No system errors recorded.")
            for log in logs:
                lines.append(self._format_log_line(log, include_user=is_admin))
        elif kind == "KUKA Reachability Summary":
            mine = self.controller.get_grasp_records(scope="mine", limit=2000)
            reachable = sum(1 for r in mine if r.arm_reachable)
            lines.append("--- KUKA iiwa 4-Base Workspace Coverage ---")
            lines.append(f"Reachable Grasps: {reachable}/{len(mine)}")
        else:
            lines.append("--- Pairwise Coverage ---")
            for pair, stats in summary["breakdown_by_pair"].items():
                lines.append(f"• {pair}: {stats['total']} samples ({stats['success']} success)")

        self.rep_text.setPlainText("\n".join(lines))

    def _export_report_txt(self) -> None:
        path_str, _ = QFileDialog.getSaveFileName(
            self, "Save Report", "grasplab_report.txt", "Text Files (*.txt)"
        )
        if not path_str:
            return
        Path(path_str).write_text(self.rep_text.toPlainText(), encoding="utf-8")
        QMessageBox.information(self, "Report Saved", f"Saved report to:\n{path_str}")

    def refresh_admin_console(self) -> None:
        if "admin" not in self.pages:
            return
        try:
            data: dict[str, Any] = self.controller.get_admin_overview()
        except GraspLabError as exc:
            self.statusBar().showMessage(str(exc))
            return

        users = data["users"]
        self.admin_users_table.setUpdatesEnabled(False)
        try:
            self.admin_users_table.setRowCount(len(users))
            for i, u in enumerate(users):
                for c, val in enumerate([u.email, u.display_name, u.role, u.created_at[:19]]):
                    self.admin_users_table.setItem(i, c, QTableWidgetItem(str(val)))
        finally:
            self.admin_users_table.setUpdatesEnabled(True)

        grasps = data["grasps"]
        self.admin_records = grasps
        self.admin_grasps_table.setUpdatesEnabled(False)
        try:
            self.admin_grasps_table.setRowCount(len(grasps))
            for i, r in enumerate(grasps):
                vals = [
                    r.owner_email or r.user_id,
                    r.gripper_type,
                    r.object_type,
                    f"Base {r.arm_base_index}" if r.arm_reachable else "No",
                    f"{r.x:.4f}",
                    f"{r.y:.4f}",
                    f"{r.z:.4f}",
                    r.success,
                    r.failure_reason or "stable_hold",
                    "Yes" if r.synced else "Pending",
                ]
                for c, val in enumerate(vals):
                    self.admin_grasps_table.setItem(i, c, QTableWidgetItem(str(val)))
        finally:
            self.admin_grasps_table.setUpdatesEnabled(True)

        logs = data["logs"]
        self.admin_logs_table.setUpdatesEnabled(False)
        try:
            self.admin_logs_table.setRowCount(len(logs))
            for i, log in enumerate(logs):
                level, module, summary = self.controller.describe_log(log)
                vals = [log.created_at[:19], level, module, log.user_email, log.action, summary]
                for c, val in enumerate(vals):
                    self.admin_logs_table.setItem(i, c, QTableWidgetItem(str(val)))
        finally:
            self.admin_logs_table.setUpdatesEnabled(True)

    def _replay_selected_admin_row(self) -> None:
        row = self.admin_grasps_table.currentRow()
        if row < 0 or row >= len(self.admin_records):
            QMessageBox.information(self, "Select a Row", "Please select a record in the admin table first.")
            return
        self._launch_replay_subprocess(self.admin_records[row])

    def _handle_sync(self) -> None:
        if self.sync_worker is not None and self.sync_worker.isRunning():
            return
        self.statusBar().showMessage("Syncing with Supabase...")
        self.sync_worker = SyncWorker(self.controller)
        self.sync_worker.finished_ok.connect(self._on_sync_finished)
        self.sync_worker.failed.connect(self._on_sync_failed)
        self.sync_worker.start()

    def _on_sync_finished(self, msg: str) -> None:
        self.statusBar().showMessage(msg)
        self.refresh_all()
        QMessageBox.information(self, "Supabase Sync", msg)

    def _on_sync_failed(self, err: str) -> None:
        self.statusBar().showMessage(f"Sync failed: {err}")
        QMessageBox.warning(self, "Sync Failed", err)

    def _stop_active_workers(self) -> None:
        self._ml_job_seq += 1
        if self.worker is not None and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait(2000)
        if self.ml_test_worker is not None and self.ml_test_worker.isRunning():
            self.ml_test_worker.cancel()
            self.ml_test_worker.wait(2000)
        if self.ml_train_worker is not None and self.ml_train_worker.isRunning():
            self.ml_train_worker.wait(2000)

    def _handle_logout(self) -> None:
        self._stop_active_workers()
        self.controller.logout()
        if self.login_window is not None:
            if hasattr(self.login_window, "clear_passwords"):
                self.login_window.clear_passwords()
            self.login_window.show()
        self.close()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._stop_active_workers()
        super().closeEvent(event)
