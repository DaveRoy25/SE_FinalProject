"""Sidebar widget for the Requirements Manager application.

This module provides a dedicated sidebar widget with navigation buttons,
project information display, and visual state management.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from framework import __version__
from framework.gui.styles import (
    SIDEBAR_ACTION_BUTTON_STYLE,
    SIDEBAR_BACKGROUND,
    SIDEBAR_BUTTON_STYLE,
    SIDEBAR_CLOSE_BUTTON_STYLE,
    SIDEBAR_PROJECT_NAME_STYLE,
    SIDEBAR_SEPARATOR_STYLE,
    SIDEBAR_SOURCE_DIR_STYLE,
    SIDEBAR_TITLE_STYLE,
    SIDEBAR_VERSION_STYLE,
)


class Sidebar(QWidget):
    """Sidebar widget with navigation and project information."""

    # Signals for user actions
    create_new_project = Signal()
    open_existing_project = Signal()
    requirements_navigation = Signal()
    change_source_directory = Signal()
    close_project = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._current_project_name: str | None = None
        self._current_source_dir: str | None = None
        self._setup_ui()

    def _setup_ui(self) -> None:
        """Set up the sidebar UI."""
        self.setFixedWidth(240)
        self.setObjectName("sidebar")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(f"""
            QWidget#sidebar {{
                background-color: {SIDEBAR_BACKGROUND};
            }}
        """)

        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.setContentsMargins(12, 24, 12, 24)

        # App title in sidebar
        self._sidebar_title = QLabel("Requirements Manager")
        self._sidebar_title.setStyleSheet(SIDEBAR_TITLE_STYLE)
        self._sidebar_title.setWordWrap(True)
        layout.addWidget(self._sidebar_title)

        # Welcome actions (shown when no project is open)
        self._welcome_actions_widget = QWidget()
        welcome_actions_layout = QVBoxLayout(self._welcome_actions_widget)
        welcome_actions_layout.setSpacing(8)
        welcome_actions_layout.setContentsMargins(0, 0, 0, 0)

        self._create_project_btn = QPushButton("Create New Project")
        self._create_project_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._create_project_btn.setStyleSheet(SIDEBAR_ACTION_BUTTON_STYLE)
        self._create_project_btn.clicked.connect(self.create_new_project.emit)
        welcome_actions_layout.addWidget(self._create_project_btn)

        self._open_project_btn = QPushButton("Open Existing Project")
        self._open_project_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._open_project_btn.setStyleSheet(SIDEBAR_ACTION_BUTTON_STYLE)
        self._open_project_btn.clicked.connect(self.open_existing_project.emit)
        welcome_actions_layout.addWidget(self._open_project_btn)

        layout.addWidget(self._welcome_actions_widget)

        # Project info (shown when project is open)
        self._project_info_widget = QWidget()
        self._project_info_widget.setVisible(False)
        project_info_layout = QVBoxLayout(self._project_info_widget)
        project_info_layout.setSpacing(4)
        project_info_layout.setContentsMargins(0, 0, 0, 0)

        self._project_name_label = QLabel()
        self._project_name_label.setStyleSheet(SIDEBAR_PROJECT_NAME_STYLE)
        self._project_name_label.setWordWrap(True)
        project_info_layout.addWidget(self._project_name_label)

        self._source_dir_label = QLabel()
        self._source_dir_label.setStyleSheet(SIDEBAR_SOURCE_DIR_STYLE)
        self._source_dir_label.setWordWrap(True)
        project_info_layout.addWidget(self._source_dir_label)

        layout.addWidget(self._project_info_widget)

        # Separator (shown when project is open)
        self._separator = QFrame()
        self._separator.setFrameShape(QFrame.Shape.HLine)
        self._separator.setStyleSheet(SIDEBAR_SEPARATOR_STYLE)
        self._separator.setVisible(False)
        layout.addWidget(self._separator)

        # Navigation items (shown when project is open)
        self._nav_requirements = self._create_nav_item("Requirements")
        self._nav_requirements.clicked.connect(self.requirements_navigation.emit)
        self._nav_requirements.setVisible(False)
        layout.addWidget(self._nav_requirements)

        layout.addStretch()

        # Project actions (shown when project is open)
        self._project_actions_widget = QWidget()
        self._project_actions_widget.setVisible(False)
        project_actions_layout = QVBoxLayout(self._project_actions_widget)
        project_actions_layout.setSpacing(8)
        project_actions_layout.setContentsMargins(0, 0, 0, 0)

        self._change_source_btn = QPushButton("Change Source Directory")
        self._change_source_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._change_source_btn.setStyleSheet(SIDEBAR_ACTION_BUTTON_STYLE)
        self._change_source_btn.clicked.connect(self.change_source_directory.emit)
        project_actions_layout.addWidget(self._change_source_btn)

        self._close_project_btn = QPushButton("Close Project")
        self._close_project_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._close_project_btn.setStyleSheet(SIDEBAR_CLOSE_BUTTON_STYLE)
        self._close_project_btn.clicked.connect(self.close_project.emit)
        project_actions_layout.addWidget(self._close_project_btn)

        layout.addWidget(self._project_actions_widget)

        # Version info at bottom
        version = QLabel(f"v{__version__}")
        version.setStyleSheet(SIDEBAR_VERSION_STYLE)
        version.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(version)

    def _create_nav_item(self, text: str) -> QPushButton:
        """Create a navigation button."""
        btn = QPushButton(text)
        btn.setCheckable(True)
        btn.setChecked(False)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setStyleSheet(SIDEBAR_BUTTON_STYLE)
        return btn

    def show_welcome_state(self) -> None:
        """Show the welcome state (no project open)."""
        self._welcome_actions_widget.setVisible(True)
        self._project_info_widget.setVisible(False)
        self._project_actions_widget.setVisible(False)
        self._separator.setVisible(False)
        self._nav_requirements.setVisible(False)
        self._nav_requirements.setChecked(False)
        self._sidebar_title.setText("Requirements Manager")
        self._current_project_name = None
        self._current_source_dir = None

    def show_project_state(
        self,
        project_name: str,
        source_dir_text: str,
    ) -> None:
        """Show the active project state."""
        self._welcome_actions_widget.setVisible(False)
        self._project_info_widget.setVisible(True)
        self._project_actions_widget.setVisible(True)
        self._separator.setVisible(True)
        self._nav_requirements.setVisible(True)
        self._nav_requirements.setChecked(True)

        # Keep the application title fixed, don't replace with project name
        self._sidebar_title.setText("Requirements Manager")

        # Display project name exactly once
        self._project_name_label.setText(project_name)
        self._source_dir_label.setText(f"Source: {source_dir_text}")

        self._current_project_name = project_name
        self._current_source_dir = source_dir_text

    def set_requirements_selected(self, selected: bool) -> None:
        """Set the requirements navigation button selection state."""
        self._nav_requirements.setChecked(selected)

    def get_requirements_button(self) -> QPushButton:
        """Get the requirements navigation button for external connection."""
        return self._nav_requirements
