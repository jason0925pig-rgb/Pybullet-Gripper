"""PyQt6 MainWindow styled after teammate's GraspLab light UI with Dashboard, Simulation+Plot, Dataset+Replay, ML Tabs, Reports, Admin, and Q&A."""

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
        self.last_run_records: list[GraspRecord] = []
        self.dataset_records: list[GraspRecord] = []
        self.admin_records: list[GraspRecord] = []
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

        ds_btn = QPushButton("View Dataset && Replay 3D")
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

        lbl_grip = QLabel("Gripper Type (KUKA Mounted)")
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
        self.sim_seed_spin.setValue(42)
        col_seed.addWidget(lbl_seed)
        col_seed.addWidget(self.sim_seed_spin)

        row_nums.addLayout(col_samples)
        row_nums.addLayout(col_seed)
        l_layout.addLayout(row_nums)

        self.sim_live_preview_chk = QCheckBox(
            "Show live 3D KUKA preview while running (auto-closes on completion)"
        )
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
        self.sim_summary_lbl = QLabel("KUKA Reachable : 0 | Collisions Skipped : 0")
        for lbl in (self.sim_total_val_lbl, self.sim_succ_val_lbl, self.sim_fail_val_lbl):
            lbl.setStyleSheet("font-size: 10.5pt; border: none; background: transparent;")
            res_layout.addWidget(lbl)
        self.sim_summary_lbl.setStyleSheet(
            "font-size: 9.5pt; color: #4b5563; border: none; background: transparent;"
        )
        res_layout.addWidget(self.sim_summary_lbl)
        l_layout.addWidget(res_box)

        note = QLabel(
            "Headless collection uses the team demo_0 logic to preserve calibrated success/failure "
            "ratios while streaming KUKA-reachable grasps to the live 3D window."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #6b7280; font-size: 9pt;")
        l_layout.addWidget(note)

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

        self.sim_replay_demo_btn = QPushButton("Show Representative Sample in 3D GUI")
        self.sim_replay_demo_btn.setEnabled(False)
        self.sim_replay_demo_btn.clicked.connect(self._replay_representative)
        l_layout.addWidget(self.sim_replay_demo_btn)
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

        replay_btn = QPushButton("Replay Selected in 3D PyBullet")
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
            "ML model training & testing is reserved for merging your teammate's scikit-learn "
            "pipeline via BaseGraspClassifier (src/model/ml_interface.py) and "
            "AppController.get_ml_training_dataframe()."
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
        self.ml_dataset_combo.addItems(["My Collected Grasps (SQLite)", "All Synced User Grasps"])
        t_form.addRow("Select dataset:", self.ml_dataset_combo)

        self.ml_algo_combo = QComboBox()
        self.ml_algo_combo.addItems(["Random Forest", "SVM", "Logistic Regression"])
        t_form.addRow("Select Model:", self.ml_algo_combo)
        t_layout.addLayout(t_form)

        self.ml_df_info_lbl = QLabel("Available samples in SQLite for training: 0")
        self.ml_df_info_lbl.setStyleSheet("font-weight: 600; background: transparent;")
        t_layout.addWidget(self.ml_df_info_lbl)

        self.ml_train_btn = QPushButton("Train Model")
        self.ml_train_btn.setProperty("primary", "true")
        self.ml_train_btn.setMinimumHeight(38)
        self.ml_train_btn.setMinimumWidth(220)
        self.ml_train_btn.clicked.connect(self._check_ml_readiness)
        t_layout.addWidget(self.ml_train_btn, alignment=Qt.AlignmentFlag.AlignLeft)

        res_panel = QFrame()
        res_panel.setStyleSheet(
            "QFrame { background-color: #ffffff; border: 1px solid #d1d5db; border-radius: 4px; }"
        )
        rp_layout = QVBoxLayout(res_panel)
        rp_layout.setContentsMargins(12, 10, 12, 10)
        rp_layout.setSpacing(6)
        self.ml_status_lbl = QLabel("Status: Hook Ready (awaiting teammate classifier merge)")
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
        self.ml_trained_model_combo.addItems(["No trained checkpoint loaded"])
        self.ml_test_spin = QSpinBox()
        self.ml_test_spin.setRange(10, 100)
        self.ml_test_spin.setValue(10)
        self.ml_test_btn = QPushButton("Test Model")
        self.ml_test_btn.clicked.connect(self._on_ml_test_clicked)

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
            ["Dataset Statistics", "Pairwise Breakdown", "User Activity Logs", "KUKA Reachability Summary"]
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

        self.admin_logs_table = QTableWidget(0, 4)
        self.admin_logs_table.setHorizontalHeaderLabels(["Time (UTC)", "User Email", "Action", "Details"])
        self.admin_logs_table.setAlternatingRowColors(True)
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
        layout.setContentsMargins(24, 20, 24, 18)
        layout.setSpacing(10)
        layout.addWidget(self._make_page_title("Q&A"))

        browser = QTextBrowser()
        browser.setHtml(
            """
            <h3>GraspLab — Frequently Asked Questions</h3>
            <p><b>Developers:</b> COMP0213 Group 10 · Model-View-Controller (MVC) PyQt6 Application</p>
            <hr>
            <p><b>1. What is GraspLab?</b><br>
            GraspLab is a robotic grasping simulation and data collection platform built in PyBullet
            with PyQt6 and MVC architecture, supporting SQLite + Supabase cloud synchronization.</p>

            <p><b>2. Which robot arm and grippers are supported?</b><br>
            Both the <b>PR2 Parallel Gripper</b> and the <b>16-DoF LEAP Hand</b> are rigidly mounted onto
            the 7-DoF <b>KUKA iiwa</b> arm flange (selectable as <i>KUKA + PR2</i> or <i>KUKA + LEAP</i>).</p>

            <p><b>3. Which test objects are supported?</b><br>
            Two standardized tabletop objects: <b>Cube</b> (<code>cube_small</code>) and
            <b>Cylinder</b> (<code>grasp_cylinder</code>).</p>

            <p><b>4. How is a grasp classified as Success (1) or Fail (0)?</b><br>
            Following the rubric &gt;3s stability check, a grasp is labeled <b>1 (Success)</b> only if
            the object is lifted ≥ 8 cm above the table, maintains gripper contact, avoids table contact,
            and stays within slip (2 cm) and rotation (0.35 rad) tolerances for 3.1 seconds.</p>

            <p><b>5. How does headless collection + KUKA live 3D preview work?</b><br>
            Batch runs execute headless using the team <code>demo_0</code> collector so the calibrated
            success/failure balance is preserved. Each grasp pose is tested against 4 fixed KUKA base
            mounts, tagged with reachability, and streamed to the live 3D KUKA preview window while running.</p>

            <p><b>6. How does SQLite + Supabase cloud sync work?</b><br>
            Every simulation run writes immediately to local SQLite (<code>data/grasplab.db</code>) and
            synchronizes with Supabase Postgres under Row Level Security across devices.</p>

            <p><b>7. Why does the Admin Console show only for certain accounts?</b><br>
            Role-based access control restricts cross-user tables and audit logs to approved administrator
            accounts while keeping regular users isolated to their own runs.</p>

            <p><b>8. How do I inspect a saved grasp in 3D?</b><br>
            Open <b>DataSet</b>, select any row, and click <b>Replay Selected in 3D PyBullet</b> to spawn
            a dedicated KUKA + gripper 3D simulation window for that pose.</p>

            <p><b>9. How does the ML Training tab connect to my teammate's code?</b><br>
            Collected records are exported cleanly as a 7-column pandas DataFrame
            (<code>x, y, z, roll, pitch, yaw, success</code>) via
            <code>AppController.get_ml_training_dataframe()</code> and <code>BaseGraspClassifier</code>.</p>

            <p><b>10. Can I export plots and datasets?</b><br>
            Yes — export the 3D quiver direction chart as PNG from <b>Simulation</b>, CSV datasets from
            <b>DataSet</b>, and summary TXT reports from <b>Reports</b>.</p>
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
        self.sim_total_val_lbl.setText("Total Grasps : 0")
        self.sim_succ_val_lbl.setText("Successful : 0")
        self.sim_fail_val_lbl.setText("Failed : 0")
        self.sim_summary_lbl.setText("KUKA Reachable : 0 | Collisions Skipped : 0")
        live_preview = self.sim_live_preview_chk.isChecked()
        self.sim_status_lbl.setText(
            "Starting headless collector + live 3D KUKA preview..."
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
        self.sim_total_val_lbl.setText(f"Total Grasps : {collected} / {target}")
        self.sim_succ_val_lbl.setText(f"Successful : {successes}")
        self.sim_fail_val_lbl.setText(f"Failed : {collected - successes}")
        self.sim_summary_lbl.setText(f"Collisions Skipped : {rejected}")

    def _on_sim_finished(self, run: SimulationRun, records: list[GraspRecord], persist_msg: str) -> None:
        self.sim_start_btn.setEnabled(True)
        self.sim_cancel_btn.setEnabled(False)
        self.sim_progress.setValue(
            100 if run.collected_samples >= run.requested_samples else self.sim_progress.value()
        )
        self.last_run_records = records
        arm_reach_count = sum(1 for r in records if r.arm_reachable)
        self.sim_total_val_lbl.setText(f"Total Grasps : {run.collected_samples}")
        self.sim_succ_val_lbl.setText(f"Successful : {run.success_count}")
        self.sim_fail_val_lbl.setText(f"Failed : {run.collected_samples - run.success_count}")
        self.sim_summary_lbl.setText(
            f"KUKA Reachable : {arm_reach_count}/{run.collected_samples} | "
            f"Collisions Skipped : {run.rejected_count}"
        )

        self.sim_replay_demo_btn.setEnabled(bool(records))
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
        try:
            df = self.controller.get_ml_training_dataframe()
        except GraspLabError:
            return
        pos = int((df["success"] == 1).sum()) if len(df) else 0
        neg = int((df["success"] == 0).sum()) if len(df) else 0
        self.ml_df_info_lbl.setText(
            f"Available samples in SQLite for training: {len(df)} (Success={pos}, Failed={neg})"
        )
        self.ml_samples_lbl.setText(f"Training Samples: {len(df)}")

    def _check_ml_readiness(self) -> None:
        df = self.controller.get_ml_training_dataframe()
        pos = int((df["success"] == 1).sum()) if len(df) else 0
        neg = int((df["success"] == 0).sum()) if len(df) else 0
        model_choice = self.ml_algo_combo.currentText()
        self.ml_status_lbl.setText(f"Status: {model_choice} DataFrame verified ({len(df)} rows)")
        QMessageBox.information(
            self,
            "ML DataFrame Hook Ready",
            f"Selected Model: {model_choice}\n"
            f"DataFrame shape: {df.shape}\nColumns: {list(df.columns)}\n"
            f"Success={pos}, Failed={neg}\n\n"
            "Your teammate's scikit-learn training pipeline can plug directly into "
            "AppController.get_ml_training_dataframe() and BaseGraspClassifier.",
        )

    def _on_ml_test_clicked(self) -> None:
        QMessageBox.information(
            self,
            "ML Testing Hook",
            "Live classifier evaluation will execute once your teammate's BaseGraspClassifier "
            "implementation is merged into this repository.",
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
