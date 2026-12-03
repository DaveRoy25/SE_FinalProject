"""Welcome screen for the Requirements Manager application.

This module provides the initial screen shown when the application launches,
allowing users to access recent projects.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from framework.gui.styles import (
    CONTENT_BACKGROUND,
    DANGER_BUTTON_STYLE,
    LIST_WIDGET_STYLE,
    WELCOME_EMPTY_STATE_STYLE,
    WELCOME_HEADING_STYLE,
    WELCOME_SECTION_LABEL_STYLE,
    WELCOME_SUBTITLE_STYLE,
)


class WelcomeScreen(QWidget):
    """Welcome screen with recent projects list."""

    recent_project_selected = Signal(Path)
    recent_project_removed = Signal(Path)

    def __init__(self, recent_projects: list[Path] | None = None) -> None:
        super().__init__()
        self._recent_projects = recent_projects or []
        self._setup_ui()
        self._populate_recent_projects()

    def _setup_ui(self) -> None:
        """Set up the welcome screen UI."""
        self.setStyleSheet(f"background-color: {CONTENT_BACKGROUND};")

        layout = QVBoxLayout(self)
        layout.setSpacing(16)
        layout.setContentsMargins(40, 40, 40, 40)

        # Welcome heading
        welcome_label = QLabel("Welcome")
        welcome_label.setStyleSheet(WELCOME_HEADING_STYLE)
        welcome_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(welcome_label)

        subtitle_label = QLabel("AI-Driven Framework for Requirement-Based Test Generation")
        subtitle_label.setStyleSheet(WELCOME_SUBTITLE_STYLE)
        subtitle_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(subtitle_label)

        # Recent projects section
        recent_label = QLabel("Recent Projects")
        recent_label.setStyleSheet(WELCOME_SECTION_LABEL_STYLE)
        layout.addWidget(recent_label)

        # Recent projects list (consistent panel for both states)
        self._recent_list = QListWidget()
        self._recent_list.setStyleSheet(LIST_WIDGET_STYLE)
        self._recent_list.setMinimumHeight(180)
        self._recent_list.itemDoubleClicked.connect(self._on_recent_double_clicked)
        layout.addWidget(self._recent_list, 1)

        # Empty state message (shown inside the list area when empty)
        self._empty_state_label = QLabel(
            "No recent projects yet.\nCreate a new project or open an existing one to get started."
        )
        self._empty_state_label.setStyleSheet(WELCOME_EMPTY_STATE_STYLE)
        self._empty_state_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_state_label.setWordWrap(True)
        self._empty_state_label.setVisible(False)
        # Add empty state as an overlay on the list
        self._recent_list.setLayout(QVBoxLayout())
        self._recent_list.layout().addWidget(self._empty_state_label)
        self._recent_list.layout().setAlignment(Qt.AlignmentFlag.AlignCenter)

        # Remove recent project button
        self._remove_recent_btn = QPushButton("Remove from List")
        self._remove_recent_btn.setFixedHeight(36)
        self._remove_recent_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._remove_recent_btn.setStyleSheet(DANGER_BUTTON_STYLE)
        self._remove_recent_btn.setEnabled(False)
        self._remove_recent_btn.clicked.connect(self._on_remove_recent)
        layout.addWidget(self._remove_recent_btn, alignment=Qt.AlignmentFlag.AlignRight)

        self._recent_list.itemSelectionChanged.connect(self._on_recent_selection_changed)

    def _populate_recent_projects(self) -> None:
        """Populate the recent projects list."""
        self._recent_list.clear()
        for project_path in self._recent_projects:
            if project_path.exists():
                item = QListWidgetItem(f"📁  {project_path.name}")
                item.setData(Qt.ItemDataRole.UserRole, project_path)
                item.setToolTip(str(project_path))
                self._recent_list.addItem(item)
            else:
                # Show missing projects with a different style
                item = QListWidgetItem(f"📁  {project_path.name}  (not found)")
                item.setData(Qt.ItemDataRole.UserRole, project_path)
                item.setToolTip(f"Missing: {project_path}")
                item.setForeground(Qt.GlobalColor.gray)
                self._recent_list.addItem(item)

        # Show/hide empty state
        has_projects = len(self._recent_projects) > 0
        self._empty_state_label.setVisible(not has_projects)
        self._remove_recent_btn.setVisible(has_projects)

    def _on_recent_double_clicked(self, item: QListWidgetItem) -> None:
        """Handle double-click on recent project."""
        project_path = item.data(Qt.ItemDataRole.UserRole)
        if project_path:
            if project_path.exists():
                self.recent_project_selected.emit(project_path)
            else:
                QMessageBox.warning(
                    self,
                    "Project Not Found",
                    f"The project directory no longer exists:\n{project_path}\n\n"
                    "It will be removed from the recent projects list.",
                    QMessageBox.StandardButton.Ok,
                )
                self.recent_project_removed.emit(project_path)

    def _on_recent_selection_changed(self) -> None:
        """Handle recent project selection change."""
        has_selection = bool(self._recent_list.selectedItems())
        self._remove_recent_btn.setEnabled(has_selection)

    def _on_remove_recent(self) -> None:
        """Handle remove recent project button click."""
        items = self._recent_list.selectedItems()
        if items:
            item = items[0]
            project_path = item.data(Qt.ItemDataRole.UserRole)
            self.recent_project_removed.emit(project_path)

    def update_recent_projects(self, recent_projects: list[Path]) -> None:
        """Update the recent projects list."""
        self._recent_projects = recent_projects
        self._populate_recent_projects()

    def get_recent_projects(self) -> list[Path]:
        """Get the current list of recent projects."""
        return self._recent_projects
