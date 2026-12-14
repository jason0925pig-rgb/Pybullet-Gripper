"""PyQt6 Login and Registration View with non-blocking async AuthWorker."""

from __future__ import annotations

from PyQt6.QtCore import QThread, Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFormLayout,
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
    background-color: #f8fafc;
}
QLineEdit, QComboBox, QSpinBox {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 6px 10px;
    min-height: 24px;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus {
    border: 2px solid #2563eb;
}
QPushButton {
    background-color: #2563eb;
    color: #ffffff;
    border: none;
    border-radius: 6px;
    padding: 8px 14px;
    font-weight: 600;
    min-height: 28px;
}
QPushButton:hover {
    background-color: #1d4ed8;
}
QPushButton:disabled {
    background-color: #94a3b8;
}
QPushButton[secondary="true"] {
    background-color: #e2e8f0;
    color: #1e293b;
}
QPushButton[secondary="true"]:hover {
    background-color: #cbd5e1;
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
    """Accessible email/password Login and Registration window."""

    def __init__(self, controller: AppController) -> None:
        super().__init__()
        self.controller = controller
        self.main_window: QWidget | None = None
        self.auth_worker: AuthWorker | None = None
        self.setWindowTitle("GraspLab — Sign In & Registration")
        self.setMinimumSize(520, 490)
        self.setStyleSheet(APP_STYLESHEET)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(14)

        title = QLabel("GraspLab — Robotic Grasping Studio")
        title_font = QFont()
        title_font.setPointSize(16)
        title_font.setBold(True)
        title.setFont(title_font)
        root.addWidget(title)

        subtitle = QLabel("COMP0213 MVC Application · KUKA iiwa + PR2 / LEAP Hand")
        subtitle.setStyleSheet("color: #475569; font-size: 9.5pt;")
        root.addWidget(subtitle)

        cloud_text = (
            "Cloud Status: Supabase Connected (Auth + Postgres Sync)"
            if self.controller.config.supabase_enabled
            else "Cloud Status: Offline Local SQLite Mode"
        )
        self.cloud_badge = QLabel(cloud_text)
        self.cloud_badge.setStyleSheet(
            "background-color: #dbeafe; color: #1e40af; padding: 6px 10px; "
            "border-radius: 6px; font-weight: 600;"
        )
        root.addWidget(self.cloud_badge)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_login_tab(), "Sign In")
        self.tabs.addTab(self._build_register_tab(), "Register Account")
        root.addWidget(self.tabs, stretch=1)

        self.status_lbl = QLabel("")
        self.status_lbl.setStyleSheet("color: #2563eb; font-size: 9.5pt;")
        root.addWidget(self.status_lbl)

        footer = QHBoxLayout()
        about_btn = QPushButton("About & FAQ")
        about_btn.setProperty("secondary", True)
        about_btn.setAccessibleName("Open About and FAQ dialog")
        about_btn.clicked.connect(self._show_about_dialog)
        footer.addWidget(about_btn)
        footer.addStretch()
        root.addLayout(footer)

    def _build_login_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(16, 18, 16, 16)
        layout.setSpacing(12)

        form = QFormLayout()
        form.setSpacing(10)

        self.login_email = QLineEdit()
        self.login_email.setPlaceholderText("e.g. name@ucl.ac.uk")
        self.login_email.setAccessibleName("Login email address")

        self.login_password = QLineEdit()
        self.login_password.setEchoMode(QLineEdit.EchoMode.Password)
        self.login_password.setPlaceholderText("Enter password (min 6 chars)")
        self.login_password.setAccessibleName("Login password")
        self.login_password.returnPressed.connect(self._handle_login)

        self.login_show_pw = QCheckBox("Show password")
        self.login_show_pw.toggled.connect(
            lambda checked: self.login_password.setEchoMode(
                QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
            )
        )

        form.addRow("Email:", self.login_email)
        form.addRow("Password:", self.login_password)
        form.addRow("", self.login_show_pw)
        layout.addLayout(form)

        self.login_button = QPushButton("Sign In")
        self.login_button.setAccessibleName("Sign in with email and password")
        self.login_button.clicked.connect(self._handle_login)
        layout.addWidget(self.login_button)

        hint = QLabel(
            "New users can switch to the Register Account tab to create a Supabase-synced account. "
            "Previously signed-in accounts also support offline SQLite login."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #64748b; font-size: 9pt;")
        layout.addWidget(hint)
        layout.addStretch()
        return widget

    def _build_register_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(16, 18, 16, 16)
        layout.setSpacing(10)

        form = QFormLayout()
        form.setSpacing(10)

        self.reg_name = QLineEdit()
        self.reg_name.setPlaceholderText("Your display name")
        self.reg_name.setAccessibleName("Display name")

        self.reg_email = QLineEdit()
        self.reg_email.setPlaceholderText("Valid email address")
        self.reg_email.setAccessibleName("Registration email address")

        self.reg_password = QLineEdit()
        self.reg_password.setEchoMode(QLineEdit.EchoMode.Password)
        self.reg_password.setPlaceholderText("Minimum 6 characters")
        self.reg_password.setAccessibleName("Registration password")

        self.reg_confirm = QLineEdit()
        self.reg_confirm.setEchoMode(QLineEdit.EchoMode.Password)
        self.reg_confirm.setPlaceholderText("Re-enter password")
        self.reg_confirm.setAccessibleName("Confirm registration password")
        self.reg_confirm.returnPressed.connect(self._handle_register)

        form.addRow("Display Name:", self.reg_name)
        form.addRow("Email:", self.reg_email)
        form.addRow("Password:", self.reg_password)
        form.addRow("Confirm:", self.reg_confirm)
        layout.addLayout(form)

        self.register_button = QPushButton("Create Account & Sign In")
        self.register_button.setAccessibleName("Create new user account")
        self.register_button.clicked.connect(self._handle_register)
        layout.addWidget(self.register_button)
        layout.addStretch()
        return widget

    def _set_busy(self, busy: bool, text: str = "") -> None:
        self.login_button.setEnabled(not busy)
        self.register_button.setEnabled(not busy)
        self.login_button.setText("Signing in..." if busy else "Sign In")
        self.register_button.setText("Creating account..." if busy else "Create Account & Sign In")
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
        title = "Registration Failed" if is_reg else "Sign In Failed"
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
            <p><b>Cloud & Local Storage:</b> Dual persistence using local SQLite
            (<code>data/grasplab.db</code>) and Supabase Auth + Postgres with Row Level Security.</p>
            <hr>
            <h4>FAQ</h4>
            <p><b>1. How do I switch grippers or objects?</b><br>
            Sign in, go to <i>Simulation</i>, and choose KUKA+PR2 or KUKA+LEAP along with Cube or Cylinder.</p>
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
