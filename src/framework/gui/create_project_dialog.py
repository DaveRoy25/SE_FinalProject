"""Create Project Dialog for the Requirements Manager application."""

from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from framework.gui.styles import (
    DIALOG_RESULT_PATH_STYLE,
    PRIMARY_BUTTON_STYLE,
    SECONDARY_BUTTON_STYLE,
    TEXT_INPUT_FOCUSED_STYLE,
    TEXT_INPUT_READONLY_STYLE,
    TEXT_INPUT_STYLE,
)
from framework.models.project import Project


class CreateProjectDialog(QDialog):
    """Dialog for creating a new framework project."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Create New Project")
        self.setModal(True)
        self.resize(560, 360)
        self._project = None
        self._setup_ui()

    def _setup_ui(self) -> None:
        """Set up the dialog UI."""
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(24, 24, 24, 24)

        # Form layout for inputs
        form_layout = QFormLayout()
        form_layout.setSpacing(10)
        form_layout.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        form_layout.setFormAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)

        # Project name field
        self._project_name_edit = QLineEdit()
        self._project_name_edit.setPlaceholderText("Enter project name (e.g., Calculator)")
        self._project_name_edit.setStyleSheet(TEXT_INPUT_STYLE)
        form_layout.addRow("Project Name:", self._project_name_edit)

        # Framework project parent directory field
        parent_dir_layout = QHBoxLayout()
        parent_dir_layout.setSpacing(8)

        self._parent_dir_edit = QLineEdit()
        self._parent_dir_edit.setPlaceholderText("Select parent directory for the project")
        self._parent_dir_edit.setReadOnly(True)
        self._parent_dir_edit.setStyleSheet(TEXT_INPUT_READONLY_STYLE)
        parent_dir_layout.addWidget(self._parent_dir_edit, 1)

        self._parent_dir_btn = QPushButton("Browse...")
        self._parent_dir_btn.setFixedHeight(36)
        self._parent_dir_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._parent_dir_btn.setStyleSheet(SECONDARY_BUTTON_STYLE)
        self._parent_dir_btn.clicked.connect(self._on_browse_parent_dir)
        parent_dir_layout.addWidget(self._parent_dir_btn)

        form_layout.addRow("Project Parent Folder:", parent_dir_layout)

        # Resulting project path display
        self._result_path_label = QLabel()
        self._result_path_label.setStyleSheet(DIALOG_RESULT_PATH_STYLE)
        self._result_path_label.setWordWrap(True)
        self._result_path_label.setVisible(False)
        form_layout.addRow("", self._result_path_label)

        # Source code directory field with custom inline clear action
        self._source_dir_edit = QLineEdit()
        self._source_dir_edit.setPlaceholderText("Optional: Select source code directory")
        self._source_dir_edit.setReadOnly(True)
        self._source_dir_edit.setStyleSheet(TEXT_INPUT_READONLY_STYLE)
        self._source_dir_edit.textChanged.connect(self._on_source_dir_changed)

        # Custom clear action (trailing position)
        self._clear_source_action = QAction(self._source_dir_edit)
        self._clear_source_action.setIcon(
            self.style().standardIcon(self.style().StandardPixmap.SP_LineEditClearButton)
        )
        self._clear_source_action.setToolTip("Clear source directory")
        self._clear_source_action.setVisible(False)
        self._clear_source_action.triggered.connect(self._source_dir_edit.clear)
        self._source_dir_edit.addAction(
            self._clear_source_action, QLineEdit.ActionPosition.TrailingPosition
        )

        self._source_dir_btn = QPushButton("Browse...")
        self._source_dir_btn.setFixedHeight(36)
        self._source_dir_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._source_dir_btn.setStyleSheet(SECONDARY_BUTTON_STYLE)
        self._source_dir_btn.clicked.connect(self._on_browse_source_dir)

        source_layout = QHBoxLayout()
        source_layout.setSpacing(8)
        source_layout.addWidget(self._source_dir_edit, 1)
        source_layout.addWidget(self._source_dir_btn)

        form_layout.addRow("Source Code Dir:", source_layout)

        layout.addLayout(form_layout)

        # Buttons
        button_layout = QHBoxLayout()
        button_layout.addStretch()

        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setFixedHeight(36)
        self._cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._cancel_btn.setStyleSheet(SECONDARY_BUTTON_STYLE)
        self._cancel_btn.clicked.connect(self.reject)
        button_layout.addWidget(self._cancel_btn)

        self._create_btn = QPushButton("Create Project")
        self._create_btn.setFixedHeight(36)
        self._create_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._create_btn.setStyleSheet(PRIMARY_BUTTON_STYLE)
        self._create_btn.clicked.connect(self._on_create_clicked)
        button_layout.addWidget(self._create_btn)

        layout.addLayout(button_layout)

        # Connect text changes to update result path
        self._project_name_edit.textChanged.connect(self._update_result_path)
        self._parent_dir_edit.textChanged.connect(self._update_result_path)

    def _on_browse_parent_dir(self) -> None:
        """Handle browse button for parent directory."""
        dir_path = QFileDialog.getExistingDirectory(
            self,
            "Select Project Parent Directory",
            "",
            QFileDialog.Option.ShowDirsOnly | QFileDialog.Option.DontResolveSymlinks,
        )
        if dir_path:
            self._parent_dir_edit.setText(dir_path)
            self._parent_dir_edit.setStyleSheet(TEXT_INPUT_FOCUSED_STYLE)

    def _on_browse_source_dir(self) -> None:
        """Handle browse button for source code directory."""
        dir_path = QFileDialog.getExistingDirectory(
            self,
            "Select Source Code Directory",
            "",
            QFileDialog.Option.ShowDirsOnly | QFileDialog.Option.DontResolveSymlinks,
        )
        if dir_path:
            self._source_dir_edit.setText(dir_path)
            self._source_dir_edit.setStyleSheet(TEXT_INPUT_FOCUSED_STYLE)

    def _on_source_dir_changed(self, text: str) -> None:
        """Handle source directory text change - update clear action visibility."""
        if text:
            self._source_dir_edit.setStyleSheet(TEXT_INPUT_FOCUSED_STYLE)
            self._clear_source_action.setVisible(True)
        else:
            self._source_dir_edit.setStyleSheet(TEXT_INPUT_READONLY_STYLE)
            self._clear_source_action.setVisible(False)

    def _update_result_path(self) -> None:
        """Update the displayed result path."""
        name = self._project_name_edit.text().strip()
        parent = self._parent_dir_edit.text().strip()
        if name and parent:
            result_path = Path(parent) / name
            self._result_path_label.setText(f"Project will be created at: {result_path}")
            self._result_path_label.setVisible(True)
        else:
            self._result_path_label.setVisible(False)

    def _validate_inputs(self) -> tuple[bool, str]:
        """Validate all inputs. Returns (is_valid, error_message)."""
        project_name = self._project_name_edit.text().strip()
        parent_dir = self._parent_dir_edit.text().strip()
        source_dir_text = self._source_dir_edit.text().strip()

        # Project name validation
        if not project_name:
            return False, "Project name must not be blank."

        # Check for invalid Windows filename characters
        invalid_chars = r'[<>:"/\|?*\x00-\x1f]'
        if re.search(invalid_chars, project_name):
            return False, "Project name contains invalid characters."

        # Check for path traversal or separators
        if any(sep in project_name for sep in ("/", "\\", "..")):
            return False, "Project name must not contain path separators or traversal sequences."

        # Check for Windows reserved names
        reserved_names = {
            "CON",
            "PRN",
            "AUX",
            "NUL",
            "COM1",
            "COM2",
            "COM3",
            "COM4",
            "COM5",
            "COM6",
            "COM7",
            "COM8",
            "COM9",
            "LPT1",
            "LPT2",
            "LPT3",
            "LPT4",
            "LPT5",
            "LPT6",
            "LPT7",
            "LPT8",
            "LPT9",
        }
        if project_name.upper() in reserved_names:
            return False, f"'{project_name}' is a reserved name and cannot be used."

        # Parent directory validation
        if not parent_dir:
            return False, "Project parent folder must be selected."

        parent_path = Path(parent_dir)
        if not parent_path.exists() or not parent_path.is_dir():
            return False, "Project parent folder does not exist or is not a directory."

        # Check if project directory already exists with database
        project_dir = parent_path / project_name
        db_path = project_dir / "project.db"
        if db_path.exists():
            return False, (
                f"A framework project already exists at:\n{project_dir}\n\n"
                "Please choose a different name or location."
            )

        # Source code directory validation (optional)
        if source_dir_text:
            source_path = Path(source_dir_text)
            if not source_path.exists() or not source_path.is_dir():
                return False, "Source code directory does not exist or is not a directory."

        return True, ""

    def _on_create_clicked(self) -> None:
        """Handle Create Project button click."""
        is_valid, error_msg = self._validate_inputs()
        if not is_valid:
            QMessageBox.warning(
                self,
                "Invalid Input",
                error_msg,
                QMessageBox.StandardButton.Ok,
            )
            return

        project_name = self._project_name_edit.text().strip()
        parent_dir = Path(self._parent_dir_edit.text().strip())
        source_dir_text = self._source_dir_edit.text().strip()
        source_code_dir = Path(source_dir_text) if source_dir_text else None

        project_dir = parent_dir / project_name

        self._project = Project(
            name=project_name,
            project_dir=project_dir,
            source_code_dir=source_code_dir,
        )
        self.accept()

    def get_project(self) -> Project | None:
        """Get the created project from dialog inputs."""
        return self._project
