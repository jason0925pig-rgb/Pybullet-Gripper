"""PyQt6 Login and Registration View with clean native-light theme and non-blocking AuthWorker."""

from __future__ import annotations

from PyQt6.QtCore import QThread, Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from src.controller.app_controller import AppController


APP_STYLESHEET = """
QWidget {
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 10.5pt;
    color: #1f2937;
    background-color: #f3f4f6;
}
QMainWindow, QDialog {
    background-color: #f3f4f6;
}
QLineEdit, QComboBox, QSpinBox, QTextEdit, QTextBrowser {
    background-color: #ffffff;
    color: #111827;
    border: 1px solid #c5cad2;
    border-radius: 3px;
    padding: 5px 9px;
}
QLineEdit, QComboBox, QSpinBox {
    min-height: 26px;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QTextEdit:focus {
    border: 1px solid #4a7ec7;
}
QPushButton {
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #ffffff, stop:1 #eceff3);
    color: #1f2937;
    border: 1px solid #bdbdbd;
    border-radius: 3px;
    padding: 6px 14px;
    min-height: 26px;
}
QPushButton:hover {
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #f7faff, stop:1 #e5ecf6);
    border-color: #82a7d9;
}
QPushButton:pressed {
    background-color: #dde6f2;
}
QPushButton:disabled {
    background-color: #e5e7eb;
    color: #9ca3af;
    border-color: #d1d5db;
}
QPushButton[primary="true"] {
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #eef4fc, stop:1 #dbe7f8);
    border: 1px solid #5c8cd6;
    color: #0f172a;
    font-weight: 600;
}
QPushButton[primary="true"]:hover {
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #e3eefc, stop:1 #cddff7);
    border-color: #3b72c4;
}
QPushButton[nav="true"] {
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #ffffff, stop:1 #eef0f3);
    border: 1px solid #c2c7cf;
    border-radius: 3px;
    text-align: center;
    padding: 8px 10px;
    min-height: 30px;
}
QPushButton[nav="true"]:hover {
    background-color: #e9eff7;
    border-color: #7ca3d6;
}
QPushButton[nav="true"][active="true"] {
    background-color: #dfeaf8;
    border: 1px solid #4a7ec7;
    color: #0f172a;
    font-weight: 700;
}
QPushButton[quick="true"] {
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #ffffff, stop:1 #edf0f4);
    border: 1px solid #bdbdbd;
    border-radius: 4px;
    font-size: 11pt;
    font-weight: 600;
    min-height: 62px;
    min-width: 180px;
}
QPushButton[quick="true"]:hover {
    background-color: #eaf1fb;
    border-color: #6b97d6;
}
QTabWidget::pane {
    border: 1px solid #c9ced6;
    background-color: #f8f9fa;
    border-radius: 3px;
    top: -1px;
}
QTabBar::tab {
    background-color: #e7eaef;
    color: #374151;
    border: 1px solid #c9ced6;
    border-bottom: none;
    padding: 6px 16px;
    margin-right: 2px;
    border-top-left-radius: 3px;
    border-top-right-radius: 3px;
}
QTabBar::tab:selected {
    background-color: #f8f9fa;
    color: #111827;
    font-weight: 600;
}
QTableWidget {
    background-color: #ffffff;
    alternate-background-color: #f8fafc;
    gridline-color: #e2e8f0;
    border: 1px solid #c5cad2;
    selection-background-color: #dbeafe;
    selection-color: #111827;
}
QHeaderView::section {
    background-color: #eef1f5;
    color: #1f2937;
    padding: 5px 8px;
    border: none;
    border-right: 1px solid #d5d9df;
    border-bottom: 1px solid #c5cad2;
    font-weight: 600;
}
QProgressBar {
    border: 1px solid #bdbdbd;
    border-radius: 3px;
    background-color: #ffffff;
    text-align: center;
    min-height: 22px;
}
QProgressBar::chunk {
    background-color: #5c8cd6;
}
QStatusBar {
    background-color: #eaedf1;
    border-top: 1px solid #d0d5dd;
    color: #374151;
}
"""


class AuthWorker(QThread):
    """Background worker handling Supabase Auth + initial sync without blocking Qt UI."""

    succeeded = pyqtSignal(str, bool, str)  # (sync_note, is_register, greeting_name)
    failed = pyqtSignal(str, bool)          # (error_msg, is_register)

    def __init__(
        self,
        controller: AppController,
        mode: str,
        email: str,
        password: str,
        display_name: str = "",
    ) -> None:
        super().__init__()
        self.controller = controller
        self.mode = mode
        self.email = email
        self.password = password
        self.display_name = display_name

    def run(self) -> None:
        is_reg = self.mode == "register"
        try:
            if is_reg:
                sess, sync_note = self.controller.register(
                    self.email, self.password, display_name=self.display_name
                )
            else:
                sess, sync_note = self.controller.login(self.email, self.password)
            self.succeeded.emit(sync_note, is_reg, sess.user.display_name)
        except Exception as exc:
            self.failed.emit(str(exc), is_reg)


class LoginWindow(QWidget):
    """Accessible email/password Login and Registration window matching GraspLab light UI."""

    def __init__(self, controller: AppController) -> None:
        super().__init__()
        self.controller = controller
        self.main_window: QWidget | None = None
        self.auth_worker: AuthWorker | None = None
        self.setWindowTitle("GraspLab - Login")
        self.setMinimumSize(520, 560)
        self.resize(540, 580)
        self.setStyleSheet(APP_STYLESHEET)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 22, 28, 20)
        root.setSpacing(12)

        title = QLabel("GraspLab")
        title_font = QFont()
        title_font.setPointSize(18)
        title_font.setBold(True)
        title.setFont(title_font)
        root.addWidget(title)

        subtitle = QLabel("Robotic Grasp Simulation & Analysis · KUKA iiwa + PR2 / LEAP")
        subtitle.setStyleSheet("color: #4b5563; font-size: 9.5pt;")
        root.addWidget(subtitle)

        cloud_text = (
            "Cloud Sync: Supabase Connected (Auth + Postgres)"
            if self.controller.config.supabase_enabled
            else "Storage Mode: Offline Local SQLite"
        )
        self.cloud_badge = QLabel(cloud_text)
        self.cloud_badge.setStyleSheet(
            "background-color: #ffffff; color: #374151; border: 1px solid #d1d5db; "
            "border-radius: 3px; padding: 5px 10px; font-size: 9.5pt;"
        )
        root.addWidget(self.cloud_badge)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_login_tab(), "Login")
        self.tabs.addTab(self._build_register_tab(), "Register")
        root.addWidget(self.tabs, stretch=1)

        self.status_lbl = QLabel("")
        self.status_lbl.setStyleSheet("color: #2563eb; font-size: 9.5pt;")
        root.addWidget(self.status_lbl)

        footer = QHBoxLayout()
        about_btn = QPushButton("About && FAQ")
        about_btn.setAccessibleName("Open About and FAQ dialog")
        about_btn.clicked.connect(self._show_about_dialog)
        footer.addWidget(about_btn)
        footer.addStretch()
        root.addLayout(footer)

    def _build_login_tab(self) -> QWidget:
        widget = QWidget()
        widget.setStyleSheet("background-color: #f8f9fa;")
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(8)

        lbl_email = QLabel("Email")
        lbl_email.setStyleSheet("font-size: 11pt; background: transparent;")
        layout.addWidget(lbl_email)

        self.login_email = QLineEdit()
        self.login_email.setMinimumHeight(34)
        self.login_email.setPlaceholderText("Enter your email")
        self.login_email.setAccessibleName("Login email address")
        layout.addWidget(self.login_email)

        layout.addSpacing(6)
        lbl_pw = QLabel("Password")
        lbl_pw.setStyleSheet("font-size: 11pt; background: transparent;")
        layout.addWidget(lbl_pw)

        self.login_password = QLineEdit()
        self.login_password.setMinimumHeight(34)
        self.login_password.setEchoMode(QLineEdit.EchoMode.Password)
        self.login_password.setPlaceholderText("Enter your password")
        self.login_password.setAccessibleName("Login password")
        self.login_password.returnPressed.connect(self._handle_login)
        layout.addWidget(self.login_password)

        self.login_show_pw = QCheckBox("Show password")
        self.login_show_pw.setMinimumHeight(24)
        self.login_show_pw.setStyleSheet("background: transparent; color: #374151;")
        self.login_show_pw.toggled.connect(
            lambda checked: self.login_password.setEchoMode(
                QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
            )
        )
        layout.addWidget(self.login_show_pw)

        layout.addSpacing(8)
        self.login_button = QPushButton("Login")
        self.login_button.setProperty("primary", True)
        self.login_button.setFixedHeight(40)
        self.login_button.setMinimumWidth(200)
        self.login_button.setAccessibleName("Login with email and password")
        self.login_button.clicked.connect(self._handle_login)
        layout.addWidget(self.login_button, alignment=Qt.AlignmentFlag.AlignCenter)

        layout.addSpacing(10)
        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        divider.setFixedHeight(2)
        divider.setStyleSheet("background-color: #d5d9df; border: none;")
        layout.addWidget(divider)
        layout.addSpacing(4)

        hint = QLabel(
            "Use the Register tab to create a cloud-synced account. "
            "Previously signed-in accounts can also sign in offline via local SQLite."
        )
        hint.setWordWrap(True)
        hint.setMinimumHeight(36)
        hint.setStyleSheet("color: #6b7280; font-size: 9pt; background: transparent;")
        layout.addWidget(hint)
        layout.addStretch()
        return widget

    def _build_register_tab(self) -> QWidget:
        widget = QWidget()
        widget.setStyleSheet("background-color: #f8f9fa;")
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(24, 16, 24, 16)
        layout.setSpacing(7)

        for label_text in ("Display Name",):
            lbl = QLabel(label_text)
            lbl.setStyleSheet("font-size: 10.5pt; background: transparent;")
            layout.addWidget(lbl)
        self.reg_name = QLineEdit()
        self.reg_name.setPlaceholderText("Enter your display name")
        self.reg_name.setAccessibleName("Display name")
        layout.addWidget(self.reg_name)

        lbl_remail = QLabel("Email")
        lbl_remail.setStyleSheet("font-size: 10.5pt; background: transparent;")
        layout.addWidget(lbl_remail)
        self.reg_email = QLineEdit()
        self.reg_email.setPlaceholderText("Enter a valid email address")
        self.reg_email.setAccessibleName("Registration email address")
        layout.addWidget(self.reg_email)

        lbl_rpw = QLabel("Password")
        lbl_rpw.setStyleSheet("font-size: 10.5pt; background: transparent;")
        layout.addWidget(lbl_rpw)
        self.reg_password = QLineEdit()
        self.reg_password.setEchoMode(QLineEdit.EchoMode.Password)
        self.reg_password.setPlaceholderText("Minimum 6 characters")
        self.reg_password.setAccessibleName("Registration password")
        layout.addWidget(self.reg_password)

        lbl_rcf = QLabel("Confirm Password")
        lbl_rcf.setStyleSheet("font-size: 10.5pt; background: transparent;")
        layout.addWidget(lbl_rcf)
        self.reg_confirm = QLineEdit()
        self.reg_confirm.setEchoMode(QLineEdit.EchoMode.Password)
        self.reg_confirm.setPlaceholderText("Re-enter password")
        self.reg_confirm.setAccessibleName("Confirm registration password")
        self.reg_confirm.returnPressed.connect(self._handle_register)
        layout.addWidget(self.reg_confirm)

        layout.addSpacing(8)
        self.register_button = QPushButton("Create Account && Login")
        self.register_button.setProperty("primary", True)
        self.register_button.setFixedHeight(40)
        self.register_button.setMinimumWidth(210)
        self.register_button.setAccessibleName("Create new user account")
        self.register_button.clicked.connect(self._handle_register)
        layout.addWidget(self.register_button, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addStretch()
        return widget

    def _set_busy(self, busy: bool, text: str = "") -> None:
        self.login_button.setEnabled(not busy)
        self.register_button.setEnabled(not busy)
        self.login_button.setText("Signing in..." if busy else "Login")
        self.register_button.setText("Creating account..." if busy else "Create Account && Login")
        self.status_lbl.setText(text)

    def _open_main_window(self, status_note: str) -> None:
        from src.view.main_window import MainWindow

        self.main_window = MainWindow(self.controller, login_window=self, initial_note=status_note)
        self.main_window.show()
        self.hide()

    def _handle_login(self) -> None:
        if self.auth_worker is not None and self.auth_worker.isRunning():
            return
        email = self.login_email.text().strip()
        password = self.login_password.text()
        self._set_busy(True, "Signing in and syncing cloud records...")
        self.auth_worker = AuthWorker(self.controller, "login", email, password)
        self.auth_worker.succeeded.connect(self._on_auth_succeeded)
        self.auth_worker.failed.connect(self._on_auth_failed)
        self.auth_worker.start()

    def _handle_register(self) -> None:
        if self.auth_worker is not None and self.auth_worker.isRunning():
            return
        name = self.reg_name.text().strip()
        email = self.reg_email.text().strip()
        pw = self.reg_password.text()
        confirm = self.reg_confirm.text()
        if pw != confirm:
            QMessageBox.warning(self, "Registration Error", "Passwords do not match.")
            return
        self._set_busy(True, "Creating account on Supabase...")
        self.auth_worker = AuthWorker(self.controller, "register", email, pw, display_name=name)
        self.auth_worker.succeeded.connect(self._on_auth_succeeded)
        self.auth_worker.failed.connect(self._on_auth_failed)
        self.auth_worker.start()

    def _on_auth_succeeded(self, sync_note: str, is_reg: bool, greeting_name: str) -> None:
        self._set_busy(False, "")
        if is_reg:
            QMessageBox.information(
                self,
                "Account Created",
                f"Welcome, {greeting_name}! Your account is active and synced.",
            )
        self._open_main_window(sync_note)

    def _on_auth_failed(self, err_msg: str, is_reg: bool) -> None:
        self._set_busy(False, "")
        title = "Registration Failed" if is_reg else "Login Failed"
        QMessageBox.warning(self, title, err_msg)

    def _show_about_dialog(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("About GraspLab & FAQ")
        dialog.resize(520, 380)
        layout = QVBoxLayout(dialog)
        browser = QTextBrowser()
        browser.setHtml(
            """
            <h3>GraspLab — COMP0213 Robotic Grasping Tool</h3>
            <p><b>Architecture:</b> Model-View-Controller (MVC) in PyQt6.</p>
            <p><b>Supported Robot Configurations:</b> KUKA iiwa 7-DoF Arm mounted with
            PR2 Parallel Gripper or 16-DoF LEAP Hand across 4 candidate base mounts.</p>
            <p><b>Cloud &amp; Local Storage:</b> Dual persistence using local SQLite
            (<code>data/grasplab.db</code>) and Supabase Auth + Postgres with Row Level Security.</p>
            <hr>
            <h4>FAQ</h4>
            <p><b>1. How do I switch grippers or objects?</b><br>
            Sign in, go to <i>Simulation</i>, and choose KUKA + PR2 or KUKA + LEAP along with Cube or Cylinder.</p>
            <p><b>2. How does the 3D live preview work?</b><br>
            Data collection runs headless at full speed using the team collector, while the live 3D
            PyBullet window showcases arm-reachable poses on the KUKA iiwa arm and auto-closes when done.</p>
            """
        )
        layout.addWidget(browser)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(dialog.accept)
        layout.addWidget(close_btn, alignment=Qt.AlignmentFlag.AlignRight)
        dialog.exec()

    def clear_passwords(self) -> None:
        """Clear sensitive password fields on logout."""
        self.login_password.clear()
        self.reg_password.clear()
        self.reg_confirm.clear()
        self.status_lbl.clear()
