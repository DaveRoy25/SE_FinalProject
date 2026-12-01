"""Main application window for the Requirements Manager GUI."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from framework import __version__
from framework.gui.requirements_page import RequirementsPage
from framework.requirements_manager import RequirementManager


class MainWindow(QMainWindow):
    """Main application window with sidebar navigation."""

    def __init__(self, manager: RequirementManager) -> None:
        super().__init__()
        self._manager = manager
        self._setup_ui()

    def _setup_ui(self) -> None:
        """Set up the user interface with sidebar navigation."""
        self.setWindowTitle("Requirements Manager")
        self.resize(1000, 700)

        # Central widget with horizontal layout for sidebar + content
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setSpacing(0)
        main_layout.setContentsMargins(0, 0, 0, 0)

        # Sidebar
        self._sidebar = self._create_sidebar()
        main_layout.addWidget(self._sidebar)

        # Main content area with stacked widget for pages
        self._content_stack = QStackedWidget()
        self._content_stack.setStyleSheet("background-color: #F5F7FB;")
        main_layout.addWidget(self._content_stack, 1)

        # Requirements page
        self._requirements_page = RequirementsPage(self._manager)
        self._content_stack.addWidget(self._requirements_page)

    def _create_sidebar(self) -> QWidget:
        """Create the dark navy navigation sidebar."""
        sidebar = QWidget()
        sidebar.setFixedWidth(240)
        sidebar.setStyleSheet("background-color: #192840;")
        layout = QVBoxLayout(sidebar)
        layout.setSpacing(8)
        layout.setContentsMargins(12, 24, 12, 24)

        # App title in sidebar
        title = QLabel("Requirements Manager")
        title.setStyleSheet("""
            QLabel {
                color: #FFFFFF;
                font-size: 16px;
                font-weight: 600;
                padding: 8px 12px;
            }
        """)
        title.setWordWrap(True)
        layout.addWidget(title)

        # Separator
        separator = QFrame()
        separator.setFrameShape(QFrame.Shape.HLine)
        separator.setStyleSheet("color: #2B5388; background-color: #2B5388; max-height: 1px;")
        layout.addWidget(separator)

        # Navigation items
        self._nav_requirements = self._create_nav_item("Requirements", True)
        self._nav_requirements.clicked.connect(
            lambda: self._content_stack.setCurrentWidget(self._requirements_page)
        )
        layout.addWidget(self._nav_requirements)

        layout.addStretch()

        # Version info at bottom
        version = QLabel(f"v{__version__}")
        version.setStyleSheet("color: #64748B; font-size: 11px; padding: 8px 12px;")
        version.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(version)

        return sidebar

    def _create_nav_item(self, text: str, selected: bool = False) -> QPushButton:
        """Create a navigation button."""
        btn = QPushButton(text)
        btn.setCheckable(True)
        btn.setChecked(selected)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setStyleSheet("""
            QPushButton {
                color: #E2E8F0;
                background-color: transparent;
                border: none;
                border-radius: 6px;
                padding: 12px 16px;
                font-size: 14px;
                font-weight: 500;
                text-align: left;
            }
            QPushButton:hover {
                background-color: #2B5388;
                color: #FFFFFF;
            }
            QPushButton:checked {
                background-color: #2B5388;
                color: #FFFFFF;
                font-weight: 600;
            }
            QPushButton:pressed {
                background-color: #1E3A5F;
            }
        """)
        return btn


def run_application(manager: RequirementManager) -> int:
    """Run the Qt application with the given manager.

    Args:
        manager: The RequirementManager instance to use.

    Returns:
        The application exit code.
    """
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")

    window = MainWindow(manager)
    window.show()

    return app.exec()
