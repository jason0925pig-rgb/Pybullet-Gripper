"""PyQt6 MainWindow implementing Dashboard, Simulation+Plot, Dataset+Replay, ML Hook, Reports, and Admin."""

from __future__ import annotations

import json
from pathlib import Path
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
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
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
from src.model.entities import GraspRecord, SimulationRun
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
                or f"Sync complete — Pushed {res.pushed_grasps} grasps, Pulled {res.pulled_grasps} grasps."
            )
            self.finished_ok.emit(msg)
        except Exception as exc:
            self.failed.emit(str(exc))


class PoseScatterCanvas(FigureCanvasQTAgg):
    """Embedded Matplotlib 3D quiver visualization of gripper approach directions."""

    def __init__(self) -> None:
        self.figure = Figure(figsize=(5.4, 4.6), dpi=100)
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
    """Primary GraspLab dashboard and workflow window."""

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
        self.last_run_records: list[GraspRecord] = []
        self.dataset_records: list[GraspRecord] = []
        self.admin_records: list[GraspRecord] = []

        session = self.controller.session
        assert session is not None
        self.setWindowTitle(f"GraspLab Studio — {session.user.display_name} ({session.user.role.upper()})")
        self.resize(1220, 760)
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

        # Sidebar
        sidebar = QFrame()
        sidebar.setFixedWidth(230)
        sidebar.setStyleSheet("QFrame { background-color: #0f172a; color: #f8fafc; }")
        sb_layout = QVBoxLayout(sidebar)
        sb_layout.setContentsMargins(16, 18, 16, 16)
        sb_layout.setSpacing(8)

        brand = QLabel("GraspLab")
        brand_font = QFont()
        brand_font.setPointSize(16)
        brand_font.setBold(True)
        brand.setFont(brand_font)
        brand.setStyleSheet("color: #ffffff;")
        sb_layout.addWidget(brand)

        role_tag = "ADMIN" if session.user.is_admin else "USER"
        mode_tag = "Offline SQLite" if session.offline else "Supabase Cloud"
        user_info = QLabel(f"{session.user.display_name}\n{session.user.email}\n[{role_tag} · {mode_tag}]")
        user_info.setWordWrap(True)
        user_info.setStyleSheet(
            "background-color: #1e293b; color: #cbd5e1; padding: 8px; border-radius: 6px; font-size: 9pt;"
        )
        sb_layout.addWidget(user_info)
        sb_layout.addSpacing(8)

        self.nav_buttons: dict[str, QPushButton] = {}
        nav_items = [
            ("dashboard", "Dashboard"),
            ("simulation", "Simulation (KUKA)"),
            ("dataset", "Dataset & Replay"),
            ("ml", "ML Training (Hook)"),
            ("reports", "Reports"),
        ]
        if session.user.is_admin:
            nav_items.append(("admin", "Admin Console"))
        nav_items.append(("faq", "About & FAQ"))

        for key, label in nav_items:
            btn = QPushButton(label)
            btn.setStyleSheet(
                "QPushButton { background-color: #1e293b; color: #e2e8f0; text-align: left; padding: 9px 12px; }"
                "QPushButton:hover { background-color: #334155; }"
            )
            btn.clicked.connect(lambda _c=False, k=key: self.show_page(k))
            sb_layout.addWidget(btn)
            self.nav_buttons[key] = btn

        sb_layout.addStretch()

        sync_btn = QPushButton("Sync with Supabase")
        sync_btn.setStyleSheet("background-color: #0284c7; color: #ffffff;")
        sync_btn.clicked.connect(self._handle_sync)
        sb_layout.addWidget(sync_btn)

        logout_btn = QPushButton("Logout")
        logout_btn.setStyleSheet("background-color: #dc2626; color: #ffffff;")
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

    def _make_stat_card(self, title: str, initial_val: str) -> tuple[QGroupBox, QLabel]:
        box = QGroupBox(title)
        box.setStyleSheet(
            "QGroupBox { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 8px; "
            "margin-top: 8px; padding-top: 10px; font-weight: 600; }"
        )
        v = QVBoxLayout(box)
        lbl = QLabel(initial_val)
        lbl_font = QFont()
        lbl_font.setPointSize(16)
        lbl_font.setBold(True)
        lbl.setFont(lbl_font)
        v.addWidget(lbl)
        return box, lbl

    def _build_dashboard_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(16)

        session = self.controller.session
        assert session is not None
        header = QLabel(f"Welcome back, {session.user.display_name}")
        header.setStyleSheet("font-size: 16pt; font-weight: 700;")
        layout.addWidget(header)

        grid = QGridLayout()
        c1, self.dash_total_lbl = self._make_stat_card("Total Grasps (Mine)", "0")
        c2, self.dash_rate_lbl = self._make_stat_card("Grasp Success Rate", "--")
        c3, self.dash_runs_lbl = self._make_stat_card("Simulation Runs", "0")
        c4, self.dash_models_lbl = self._make_stat_card("Trained ML Models", "0")
        grid.addWidget(c1, 0, 0)
        grid.addWidget(c2, 0, 1)
        grid.addWidget(c3, 0, 2)
        grid.addWidget(c4, 0, 3)
        layout.addLayout(grid)

        actions = QHBoxLayout()
        sim_btn = QPushButton("New KUKA Simulation")
        sim_btn.clicked.connect(lambda: self.show_page("simulation"))
        ds_btn = QPushButton("View Dataset & Replay 3D")
        ds_btn.setProperty("secondary", True)
        ds_btn.clicked.connect(lambda: self.show_page("dataset"))
        actions.addWidget(sim_btn)
        actions.addWidget(ds_btn)
        actions.addStretch()
        layout.addLayout(actions)

        self.dash_activity_box = QTextEdit()
        self.dash_activity_box.setReadOnly(True)
        self.dash_activity_box.setAccessibleName("Recent activity log")
        layout.addWidget(QLabel("Recent Activity:"))
        layout.addWidget(self.dash_activity_box, stretch=1)
        return page

    def _build_simulation_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        title = QLabel("Robotic Grasp Simulation (Headless Collection + 3D Preview)")
        title.setStyleSheet("font-size: 14pt; font-weight: 700;")
        layout.addWidget(title)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left control panel
        left = QWidget()
        l_layout = QVBoxLayout(left)
        form = QFormLayout()
        form.setSpacing(10)

        self.sim_gripper_combo = QComboBox()
        for gid, gname in self.controller.available_grippers():
            self.sim_gripper_combo.addItem(gname, userData=gid)

        self.sim_object_combo = QComboBox()
        for oid, oname in self.controller.available_objects():
            self.sim_object_combo.addItem(oname, userData=oid)

        self.sim_samples_spin = QSpinBox()
        self.sim_samples_spin.setRange(1, 2000)
        self.sim_samples_spin.setValue(20)

        self.sim_seed_spin = QSpinBox()
        self.sim_seed_spin.setRange(0, 999999)
        self.sim_seed_spin.setValue(42)

        form.addRow("Arm + Gripper:", self.sim_gripper_combo)
        form.addRow("Target Object:", self.sim_object_combo)
        form.addRow("Valid Samples:", self.sim_samples_spin)
        form.addRow("Random Seed:", self.sim_seed_spin)
        l_layout.addLayout(form)

        self.sim_live_preview_chk = QCheckBox(
            "Show live 3D KUKA preview while running (auto-closes on completion)"
        )
        self.sim_live_preview_chk.setChecked(True)
        l_layout.addWidget(self.sim_live_preview_chk)

        note = QLabel(
            "Note: Batch data collection runs headless using the team demo_0 collector to preserve "
            "the calibrated success/failure ratio. Samples inside KUKA's 4-base workspace are "
            "tagged and showcased live on the KUKA arm while running."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #475569; font-size: 9pt; padding: 6px 0;")
        l_layout.addWidget(note)

        btn_row = QHBoxLayout()
        self.sim_start_btn = QPushButton("Start Headless Collection")
        self.sim_start_btn.clicked.connect(self._start_simulation)
        self.sim_cancel_btn = QPushButton("Cancel")
        self.sim_cancel_btn.setProperty("secondary", True)
        self.sim_cancel_btn.setEnabled(False)
        self.sim_cancel_btn.clicked.connect(self._cancel_simulation)
        btn_row.addWidget(self.sim_start_btn)
        btn_row.addWidget(self.sim_cancel_btn)
        l_layout.addLayout(btn_row)

        self.sim_progress = QProgressBar()
        self.sim_progress.setValue(0)
        l_layout.addWidget(self.sim_progress)

        self.sim_status_lbl = QLabel("Ready.")
        self.sim_status_lbl.setWordWrap(True)
        l_layout.addWidget(self.sim_status_lbl)

        self.sim_summary_lbl = QLabel("Collected: 0 | Success: 0 | Failed: 0 | Rejected: 0")
        self.sim_summary_lbl.setStyleSheet("font-weight: 600;")
        l_layout.addWidget(self.sim_summary_lbl)

        self.sim_replay_demo_btn = QPushButton("Show Representative Sample in 3D GUI")
        self.sim_replay_demo_btn.setProperty("secondary", True)
        self.sim_replay_demo_btn.setEnabled(False)
        self.sim_replay_demo_btn.clicked.connect(self._replay_representative)
        l_layout.addWidget(self.sim_replay_demo_btn)
        l_layout.addStretch()

        # Right 3D pose plot
        right = QWidget()
        r_layout = QVBoxLayout(right)
        self.pose_canvas = PoseScatterCanvas()
        r_layout.addWidget(self.pose_canvas, stretch=1)
        self.save_plot_btn = QPushButton("Save 3D Plot PNG...")
        self.save_plot_btn.setProperty("secondary", True)
        self.save_plot_btn.setEnabled(False)
        self.save_plot_btn.clicked.connect(self._save_3d_plot)
        r_layout.addWidget(self.save_plot_btn, alignment=Qt.AlignmentFlag.AlignRight)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([450, 520])
        layout.addWidget(splitter, stretch=1)
        return page

    def _build_dataset_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(10)

        title = QLabel("My Grasp Dataset (SQLite + Supabase)")
        title.setStyleSheet("font-size: 14pt; font-weight: 700;")
        layout.addWidget(title)

        controls = QHBoxLayout()
        self.ds_result_filter = QComboBox()
        self.ds_result_filter.addItems(["All grasps", "Successful (1)", "Failed (0)"])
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
        refresh_btn.setProperty("secondary", True)
        refresh_btn.clicked.connect(self.refresh_dataset_table)

        replay_btn = QPushButton("Replay Selected in 3D PyBullet")
        replay_btn.clicked.connect(self._replay_selected_dataset_row)

        export_btn = QPushButton("Export CSV...")
        export_btn.setProperty("secondary", True)
        export_btn.clicked.connect(lambda: self._export_csv(scope="mine"))

        controls.addWidget(QLabel("Filter:"))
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
        self.ds_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.ds_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        ds_header = self.ds_table.horizontalHeader()
        ds_header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        ds_header.setStretchLastSection(True)
        for col_idx, width in enumerate((45, 84, 114, 96, 70, 70, 70, 70, 70, 70, 62, 130)):
            self.ds_table.setColumnWidth(col_idx, width)
        layout.addWidget(self.ds_table, stretch=1)

        self.ds_count_lbl = QLabel("Total Records: 0")
        layout.addWidget(self.ds_count_lbl)
        return page

    def _build_ml_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(14)

        title = QLabel("ML Classifier Training & Testing (Integration Hook)")
        title.setStyleSheet("font-size: 14pt; font-weight: 700;")
        layout.addWidget(title)

        banner = QLabel(
            "This module is reserved for merging your teammate's scikit-learn classifier pipeline "
            "(BaseGraspClassifier in src/model/ml_interface.py). Collected SQLite data is already "
            "exposed cleanly as a 7-column pandas DataFrame via AppController.get_ml_training_dataframe()."
        )
        banner.setWordWrap(True)
        banner.setStyleSheet(
            "background-color: #fef3c7; color: #92400e; padding: 10px; border-radius: 6px;"
        )
        layout.addWidget(banner)

        self.ml_df_info_lbl = QLabel("Available samples in SQLite for training: 0")
        self.ml_df_info_lbl.setStyleSheet("font-weight: 600;")
        layout.addWidget(self.ml_df_info_lbl)

        form = QFormLayout()
        self.ml_algo_combo = QComboBox()
        self.ml_algo_combo.addItems(["Random Forest", "Logistic Regression", "SVM (RBF)"])
        form.addRow("Classifier Architecture:", self.ml_algo_combo)
        layout.addLayout(form)

        preview_btn = QPushButton("Check Training DataFrame Readiness")
        preview_btn.clicked.connect(self._check_ml_readiness)
        layout.addWidget(preview_btn, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addStretch()
        return page

    def _build_reports_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(12)

        title = QLabel("Analytics & Activity Reports")
        title.setStyleSheet("font-size: 14pt; font-weight: 700;")
        layout.addWidget(title)

        top = QHBoxLayout()
        self.rep_type_combo = QComboBox()
        self.rep_type_combo.addItems(["Dataset Statistics", "Pairwise Breakdown", "User Activity Logs"])
        gen_btn = QPushButton("Generate Report")
        gen_btn.clicked.connect(self._generate_report)
        top.addWidget(QLabel("Report Type:"))
        top.addWidget(self.rep_type_combo)
        top.addWidget(gen_btn)
        top.addStretch()
        layout.addLayout(top)

        self.rep_text = QTextEdit()
        self.rep_text.setReadOnly(True)
        layout.addWidget(self.rep_text, stretch=1)
        return page

    def _build_admin_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(10)

        top = QHBoxLayout()
        title = QLabel("Administrator Console — Cross-User Data & Audit Logs")
        title.setStyleSheet("font-size: 14pt; font-weight: 700;")
        refresh_btn = QPushButton("Refresh All Users & Sync")
        refresh_btn.clicked.connect(self.refresh_admin_console)
        export_all_btn = QPushButton("Export All Users CSV...")
        export_all_btn.setProperty("secondary", True)
        export_all_btn.clicked.connect(lambda: self._export_csv(scope="all", include_metadata=True))
        top.addWidget(title)
        top.addStretch()
        top.addWidget(refresh_btn)
        top.addWidget(export_all_btn)
        layout.addLayout(top)

        tabs = QTabWidget()

        # Users tab
        self.admin_users_table = QTableWidget(0, 4)
        self.admin_users_table.setHorizontalHeaderLabels(["Email", "Display Name", "Role", "Created At"])
        self.admin_users_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.admin_users_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        tabs.addTab(self.admin_users_table, "Registered Users")

        # All grasps tab
        grasps_tab = QWidget()
        gt_layout = QVBoxLayout(grasps_tab)
        replay_admin_btn = QPushButton("Replay Selected Record in 3D PyBullet")
        replay_admin_btn.clicked.connect(self._replay_selected_admin_row)
        gt_layout.addWidget(replay_admin_btn, alignment=Qt.AlignmentFlag.AlignRight)

        self.admin_grasps_table = QTableWidget(0, 10)
        self.admin_grasps_table.setHorizontalHeaderLabels(
            ["Owner Email", "Gripper", "Object", "Base", "x", "y", "z", "Success", "Reason", "Synced"]
        )
        self.admin_grasps_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.admin_grasps_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        ag_header = self.admin_grasps_table.horizontalHeader()
        ag_header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        ag_header.setStretchLastSection(True)
        for col_idx, width in enumerate((165, 84, 112, 46, 70, 70, 70, 62, 130, 68)):
            self.admin_grasps_table.setColumnWidth(col_idx, width)
        gt_layout.addWidget(self.admin_grasps_table)
        tabs.addTab(grasps_tab, "All Users' Grasp Records")

        # Logs tab
        self.admin_logs_table = QTableWidget(0, 4)
        self.admin_logs_table.setHorizontalHeaderLabels(["Time (UTC)", "User Email", "Action", "Details"])
        self.admin_logs_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        al_header = self.admin_logs_table.horizontalHeader()
        al_header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        al_header.setStretchLastSection(True)
        for col_idx, width in enumerate((155, 180, 165, 320)):
            self.admin_logs_table.setColumnWidth(col_idx, width)
        tabs.addTab(self.admin_logs_table, "System Activity Logs")

        layout.addWidget(tabs, stretch=1)
        return page

    def _build_faq_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 20, 24, 20)
        browser = QTextBrowser()
        browser.setHtml(
            """
            <h2>GraspLab — About & FAQ</h2>
            <p><b>Developers:</b> COMP0213 Group 10</p>
            <p><b>Architecture:</b> Model-View-Controller (MVC) separating PyBullet/SQLite/Supabase
            logic (<code>src/model</code>), PyQt6 interfaces (<code>src/view</code>), and request
            coordination (<code>src/controller</code>).</p>
            <hr>
            <h4>Frequently Asked Questions</h4>
            <p><b>1. Why are only KUKA + PR2 and KUKA + LEAP selectable?</b><br>
            Both grippers are rigidly mounted onto the 7-DoF KUKA iiwa arm flange and evaluated
            across 4 fixed candidate base positions so every saved pose is arm-reachable.</p>
            <p><b>2. How are grasp labels defined?</b><br>
            A grasp is labeled <b>1 (Success)</b> only if the object is lifted ≥8 cm above the table,
            never touches the floor, remains in contact, and stays within slip/rotation tolerances
            for more than 3.0 seconds.</p>
            <p><b>3. How does cloud + local storage work?</b><br>
            Every run writes immediately to local SQLite (<code>data/grasplab.db</code>) and syncs
            with Supabase Postgres under Row Level Security so users can sign in across devices
            while administrators inspect cross-user records.</p>
            """
        )
        layout.addWidget(browser)
        return page

    # ------------------------------------------------------------------
    # Actions & Refresh
    # ------------------------------------------------------------------
    def show_page(self, key: str) -> None:
        if key not in self.pages:
            return
        self._current_page = key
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
        current = getattr(self, "_current_page", "dashboard")
        if current == "dataset":
            self.refresh_dataset_table()
        elif current == "ml":
            self._refresh_ml_info()
        elif current == "reports":
            self._generate_report()
        elif current == "admin" and "admin" in self.pages:
            self.refresh_admin_console()

    def refresh_dashboard(self) -> None:
        try:
            summary = self.controller.get_dashboard_summary(scope="mine")
        except GraspLabError as exc:
            self.statusBar().showMessage(f"Dashboard error: {exc}")
            return
        self.dash_total_lbl.setText(str(summary["total_grasps"]))
        rate = summary["success_rate"]
        self.dash_rate_lbl.setText(f"{rate:.1f}%" if rate is not None else "--")
        self.dash_runs_lbl.setText(str(summary["total_runs"]))
        self.dash_models_lbl.setText(str(summary["trained_models"]))

        lines = [
            f"[{log.created_at[:19]}] {log.action} — {log.details}"
            for log in summary["recent_logs"]
        ]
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
        self.sim_replay_demo_btn.setEnabled(False)
        self.sim_progress.setValue(0)
        live_preview = self.sim_live_preview_chk.isChecked()
        self.sim_status_lbl.setText(
            "Starting headless collector + live 3D preview..."
            if live_preview
            else "Starting headless PyBullet KUKA simulation..."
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

    def _on_sim_progress(self, collected: int, target: int, successes: int, rejected: int, msg: str) -> None:
        pct = int(round(collected * 100 / max(1, target)))
        self.sim_progress.setValue(pct)
        self.sim_status_lbl.setText(msg)
        self.sim_summary_lbl.setText(
            f"Collected: {collected}/{target} | Success: {successes} | "
            f"Failed: {collected - successes} | Rejected: {rejected}"
        )

    def _on_sim_finished(self, run: SimulationRun, records: list[GraspRecord], persist_msg: str) -> None:
        self.sim_start_btn.setEnabled(True)
        self.sim_cancel_btn.setEnabled(False)
        self.sim_progress.setValue(100 if run.collected_samples >= run.requested_samples else self.sim_progress.value())
        self.last_run_records = records
        self.sim_replay_demo_btn.setEnabled(bool(records))
        self.save_plot_btn.setEnabled(bool(records))
        self.pose_canvas.plot_records(
            records,
            title=f"3D Gripper Direction Visualization ({run.gripper_type} + {run.object_type})",
        )
        self.sim_status_lbl.setText(f"Done. {persist_msg}")
        self.statusBar().showMessage(persist_msg)
        self.refresh_all()
        arm_reach_count = sum(1 for r in records if r.arm_reachable)
        QMessageBox.information(
            self,
            "Simulation Complete",
            f"Collected {run.collected_samples} valid grasps "
            f"({run.success_count} succeeded, {run.collected_samples - run.success_count} failed, "
            f"{run.rejected_count} initial collisions skipped).\n"
            f"KUKA Arm Reachable: {arm_reach_count}/{run.collected_samples} poses.\n\n{persist_msg}",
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
        QMessageBox.critical(self, "Simulation Error", err)

    def _launch_replay_subprocess(self, record: GraspRecord) -> None:
        """Spawn a separate PyBullet GUI process so Qt stays responsive on Windows."""
        project_root = Path(__file__).resolve().parents[2]
        cmd = [sys.executable, "-m", "src.main", "--replay-id", record.id]
        try:
            subprocess.Popen(cmd, cwd=str(project_root))
            self.statusBar().showMessage(
                f"Launched 3D PyBullet replay for {record.gripper_type} + {record.object_type} "
                f"(base {record.arm_base_index})."
            )
        except OSError as exc:
            QMessageBox.warning(self, "Replay Error", f"Could not start 3D replay process: {exc}")

    def _replay_representative(self) -> None:
        if not self.last_run_records:
            return
        pick = (
            next((r for r in self.last_run_records if r.arm_reachable and r.success == 1), None)
            or next((r for r in self.last_run_records if r.arm_reachable), None)
            or next((r for r in self.last_run_records if r.success == 1), None)
            or self.last_run_records[0]
        )
        self._launch_replay_subprocess(pick)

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
        self.ds_count_lbl.setText(f"Total Records Shown: {len(records)}{suffix}")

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
        try:
            df = self.controller.get_ml_training_dataframe()
        except GraspLabError:
            return
        pos = int((df["success"] == 1).sum()) if len(df) else 0
        neg = int((df["success"] == 0).sum()) if len(df) else 0
        self.ml_df_info_lbl.setText(
            f"Available samples in SQLite for training: {len(df)} (Success={pos}, Failed={neg})"
        )

    def _check_ml_readiness(self) -> None:
        df = self.controller.get_ml_training_dataframe()
        pos = int((df["success"] == 1).sum()) if len(df) else 0
        neg = int((df["success"] == 0).sum()) if len(df) else 0
        QMessageBox.information(
            self,
            "ML DataFrame Hook Ready",
            f"DataFrame shape: {df.shape}\nColumns: {list(df.columns)}\n"
            f"Success={pos}, Failed={neg}\n\n"
            "Your teammate's scikit-learn training pipeline can plug directly into "
            "AppController.get_ml_training_dataframe() and BaseGraspClassifier.",
        )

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
        lines.append("")

        if kind == "Pairwise Breakdown":
            lines.append("--- Breakdown by Gripper + Object ---")
            for pair, stats in summary["breakdown_by_pair"].items():
                p_rate = (stats["success"] / stats["total"] * 100.0) if stats["total"] else 0.0
                lines.append(f"{pair}: {stats['success']}/{stats['total']} ({p_rate:.1f}%)")
        elif kind == "User Activity Logs":
            lines.append("--- Recent User Activity ---")
            for log in self.controller.get_activity_logs(scope="mine", limit=30):
                lines.append(f"[{log.created_at}] {log.action} | {log.details}")
        else:
            lines.append("--- Pairwise Coverage ---")
            for pair, stats in summary["breakdown_by_pair"].items():
                lines.append(f"• {pair}: {stats['total']} samples ({stats['success']} success)")

        self.rep_text.setPlainText("\n".join(lines))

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
                vals = [log.created_at[:19], log.user_email, log.action, str(log.details)]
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

    def _handle_logout(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait(2000)
        self.controller.logout()
        if self.login_window is not None:
            if hasattr(self.login_window, "clear_passwords"):
                self.login_window.clear_passwords()
            self.login_window.show()
        self.close()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        if self.worker is not None and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait(2000)
        super().closeEvent(event)
