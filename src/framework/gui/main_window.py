"""Main application window for the Requirements Manager GUI."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QMainWindow,
    QMessageBox,
    QStackedWidget,
    QWidget,
)

from framework.embedding_cache import EmbeddingCacheManager
from framework.embedding_index import EmbeddingIndex
from framework.gui.requirements_page import RequirementsPage
from framework.gui.sidebar import Sidebar
from framework.gui.styles import CONTENT_BACKGROUND
from framework.gui.welcome_screen import WelcomeScreen
from framework.models.project import Project
from framework.requirements_manager import RequirementManager
from framework.storage import ProjectExistsError, ProjectNotFoundError, ProjectStorage


class MainWindow(QMainWindow):
    """Main application window with sidebar navigation and project support."""

    def __init__(self) -> None:
        super().__init__()
        self._current_project: Project | None = None
        self._current_storage: ProjectStorage | None = None
        self._current_manager: RequirementManager | None = None
        self._embedding_cache_manager: EmbeddingCacheManager | None = None
        self._embedding_index: EmbeddingIndex | None = None
        self._requirements_page: RequirementsPage | None = None
        self._welcome_screen: WelcomeScreen | None = None
        self._sidebar: Sidebar | None = None
        self._settings = QSettings("Framework", "RequirementsManager")
        self._load_recent_projects()
        self._setup_ui()
        self.show_welcome_screen()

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

        # Sidebar (owned by MainWindow)
        self._sidebar = Sidebar()
        self._sidebar.create_new_project.connect(self._on_create_project)
        self._sidebar.open_existing_project.connect(self._on_open_project)
        self._sidebar.requirements_navigation.connect(self._show_requirements_page)
        self._sidebar.change_source_directory.connect(self._on_change_source_directory)
        self._sidebar.close_project.connect(self._on_close_project)
        main_layout.addWidget(self._sidebar)

        # Main content area with stacked widget for pages
        self._content_stack = QStackedWidget()
        self._content_stack.setObjectName("contentStack")
        self._content_stack.setStyleSheet(f"""
            QStackedWidget#contentStack {{
                background-color: {CONTENT_BACKGROUND};
            }}
        """)
        main_layout.addWidget(self._content_stack, 1)

        # Create welcome screen
        self._welcome_screen = WelcomeScreen(self._recent_projects)
        self._welcome_screen.recent_project_selected.connect(self._on_recent_project_selected)
        self._welcome_screen.recent_project_removed.connect(self._remove_recent_project)
        self._content_stack.addWidget(self._welcome_screen)

    def _load_recent_projects(self) -> None:
        """Load recent projects from QSettings."""
        recent = self._settings.value("recentProjects", [])
        if isinstance(recent, list):
            self._recent_projects = [Path(p) for p in recent if p]
        else:
            self._recent_projects = []

    def _save_recent_projects(self) -> None:
        """Save recent projects to QSettings."""
        self._settings.setValue("recentProjects", [str(p) for p in self._recent_projects])

    def _add_recent_project(self, project_path: Path) -> None:
        """Add a project to the recent projects list."""
        # Remove if already exists
        self._recent_projects = [p for p in self._recent_projects if p != project_path]
        # Add to front
        self._recent_projects.insert(0, project_path)
        # Keep only last 10
        self._recent_projects = self._recent_projects[:10]
        self._save_recent_projects()
        if self._welcome_screen:
            self._welcome_screen.update_recent_projects(self._recent_projects)

    def _remove_recent_project(self, project_path: Path) -> None:
        """Remove a project from the recent projects list."""
        self._recent_projects = [p for p in self._recent_projects if p != project_path]
        self._save_recent_projects()
        if self._welcome_screen:
            self._welcome_screen.update_recent_projects(self._recent_projects)

    def show_welcome_screen(self) -> None:
        """Show the welcome screen."""
        self._content_stack.setCurrentWidget(self._welcome_screen)
        if self._sidebar:
            self._sidebar.show_welcome_state()

    def _on_create_project(self) -> None:
        """Handle Create New Project button click."""
        from framework.gui.create_project_dialog import CreateProjectDialog

        dialog = CreateProjectDialog(self)
        if dialog.exec() == dialog.DialogCode.Accepted:
            project = dialog.get_project()
            if project:
                self._on_project_created(project)

    def _on_open_project(self) -> None:
        """Handle Open Existing Project button click."""
        project_dir = QFileDialog.getExistingDirectory(
            self,
            "Select Framework Project Folder",
            "",
            QFileDialog.Option.ShowDirsOnly | QFileDialog.Option.DontResolveSymlinks,
        )
        if project_dir:
            project_path = Path(project_dir)
            db_path = project_path / "project.db"
            if db_path.exists():
                self._on_recent_project_selected(project_path)
            else:
                QMessageBox.warning(
                    self,
                    "Not a Framework Project",
                    "The selected directory does not contain a framework "
                    "project database (project.db).",
                    QMessageBox.StandardButton.Ok,
                )

    def _on_project_created(self, project: Project) -> None:
        """Handle new project creation."""
        storage = None
        try:
            storage = ProjectStorage(project)
            storage.initialize()
            # Use the project from storage (authoritative)
            self._open_project(storage.project, storage)
        except ProjectExistsError as e:
            QMessageBox.warning(
                self,
                "Project Already Exists",
                str(e),
                QMessageBox.StandardButton.Ok,
            )
        except Exception as e:
            QMessageBox.critical(
                self,
                "Failed to Create Project",
                f"Could not create project:\n{e}",
                QMessageBox.StandardButton.Ok,
            )

    def _on_recent_project_selected(self, project_path: Path) -> None:
        """Handle recent project selection."""
        # Prevent switching during active analysis (including cleanup phase)
        if self._requirements_page and self._requirements_page.is_analysis_active():
            QMessageBox.warning(
                self,
                "Analysis in Progress",
                "Cannot switch projects while requirement analysis is in progress.\n"
                "Please wait for the analysis to complete.",
                QMessageBox.StandardButton.Ok,
            )
            return

        if not project_path.exists():
            QMessageBox.warning(
                self,
                "Project Not Found",
                (
                    f"The project directory no longer exists:\n{project_path}\n\n"
                    "It will be removed from the recent projects list."
                ),
                QMessageBox.StandardButton.Ok,
            )
            self._remove_recent_project(project_path)
            return

        storage = None
        try:
            project = Project(project_dir=project_path)
            storage = ProjectStorage(project)
            storage.open()
            # Use the project loaded from storage (authoritative)
            self._open_project(storage.project, storage)
        except ProjectNotFoundError as e:
            QMessageBox.critical(
                self,
                "Project Not Found",
                f"The project could not be opened:\n{e}",
                QMessageBox.StandardButton.Ok,
            )
            self._remove_recent_project(project_path)
        except Exception as e:
            QMessageBox.critical(
                self,
                "Failed to Open Project",
                f"Could not open project:\n{e}",
                QMessageBox.StandardButton.Ok,
            )

    def _open_project(self, project: Project, storage: ProjectStorage) -> None:
        """Open a project and show the workspace.

        This method is called only after storage.initialize() or storage.open()
        has succeeded. If any step below fails, the project is not activated.
        """
        # Create manager first - this can fail if storage is invalid
        manager = RequirementManager(storage)

        # Create embedding cache manager for semantic analysis
        embedding_cache_manager = EmbeddingCacheManager(storage)

        # Initialize the embedding cache (synchronizes and builds index)
        try:
            embedding_index = embedding_cache_manager.initialize()
        except Exception as e:
            QMessageBox.warning(
                self,
                "Embedding Index Warning",
                f"Could not build embedding index for semantic analysis:\n{e}\n\n"
                "Exact duplicate detection will still work, but semantic analysis is disabled.",
                QMessageBox.StandardButton.Ok,
            )
            embedding_cache_manager = None
            embedding_index = None

        # Create requirements page with embedding cache manager
        requirements_page = RequirementsPage(manager, storage, embedding_cache_manager)

        # All initialization succeeded - now activate the project
        self._current_project = project
        self._current_storage = storage
        self._current_manager = manager
        self._embedding_cache_manager = embedding_cache_manager
        self._embedding_index = embedding_index
        self._requirements_page = requirements_page
        self._content_stack.addWidget(self._requirements_page)

        # Update UI using the authoritative project from storage
        # Check if source code directory exists
        source_dir_text = "Not set"
        if project.source_code_dir:
            if project.source_code_dir.exists() and project.source_code_dir.is_dir():
                source_dir_text = str(project.source_code_dir)
            else:
                source_dir_text = f"{project.source_code_dir} (not found)"
                QMessageBox.warning(
                    self,
                    "Source Directory Unavailable",
                    (
                        f"The associated source code directory no longer exists:\n"
                        f"{project.source_code_dir}\n\n"
                        "The project will open normally. You can update the source directory "
                        "using 'Change Source Directory' in the sidebar."
                    ),
                    QMessageBox.StandardButton.Ok,
                )

        if self._sidebar:
            self._sidebar.show_project_state(project.name, source_dir_text)

        # Add to recent projects
        self._add_recent_project(project.project_dir)

        # Show requirements page
        self._content_stack.setCurrentWidget(self._requirements_page)
        if self._sidebar:
            self._sidebar.set_requirements_selected(True)

    def _on_change_source_directory(self) -> None:
        """Handle change source directory action."""
        if not self._current_project or not self._current_storage or not self._sidebar:
            return

        dir_path = QFileDialog.getExistingDirectory(
            self,
            "Select Source Code Directory",
            (
                str(self._current_project.source_code_dir)
                if self._current_project.source_code_dir
                else ""
            ),
            QFileDialog.Option.ShowDirsOnly | QFileDialog.Option.DontResolveSymlinks,
        )
        if dir_path:
            source_dir = Path(dir_path)
            if not source_dir.exists() or not source_dir.is_dir():
                QMessageBox.warning(
                    self,
                    "Directory Not Found",
                    f"The selected directory does not exist or is not a directory:\n{source_dir}",
                    QMessageBox.StandardButton.Ok,
                )
                return

            # Store previous values for rollback
            prev_source_dir = self._current_project.source_code_dir
            prev_timestamp = self._current_project.updated_at

            # Persist the change first
            self._current_project.source_code_dir = source_dir
            self._current_project.update_timestamp()
            try:
                self._current_storage.save_project()
            except Exception as e:
                # Rollback on failure
                self._current_project.source_code_dir = prev_source_dir
                self._current_project.updated_at = prev_timestamp
                QMessageBox.critical(
                    self,
                    "Failed to Save",
                    f"Could not persist source directory change:\n{e}",
                    QMessageBox.StandardButton.Ok,
                )
                return

            source_dir_text = str(source_dir)
            self._sidebar.show_project_state(self._current_project.name, source_dir_text)

    def _on_close_project(self) -> None:
        """Handle close project action."""
        # Prevent closing during active analysis (including cleanup phase)
        if self._requirements_page and self._requirements_page.is_analysis_active():
            QMessageBox.warning(
                self,
                "Analysis in Progress",
                "Cannot close project while requirement analysis is in progress.\n"
                "Please wait for the analysis to complete.",
                QMessageBox.StandardButton.Ok,
            )
            return

        reply = QMessageBox.question(
            self,
            "Close Project",
            (
                f"Close project '{self._current_project.name}'?\n\n"
                "You can reopen it from the welcome screen."
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._close_current_project()

    def _close_current_project(self) -> None:
        """Close the current project and return to welcome screen."""
        if self._requirements_page:
            self._content_stack.removeWidget(self._requirements_page)
            self._requirements_page.deleteLater()
            self._requirements_page = None

        self._current_project = None
        self._current_storage = None
        self._current_manager = None
        self._embedding_cache_manager = None
        self._embedding_index = None

        self.show_welcome_screen()

    def _show_requirements_page(self) -> None:
        """Show the requirements page."""
        if self._requirements_page:
            self._content_stack.setCurrentWidget(self._requirements_page)
            if self._sidebar:
                self._sidebar.set_requirements_selected(True)

    def closeEvent(self, event) -> None:
        """Handle application close - ensure safe shutdown during analysis."""
        if self._requirements_page and self._requirements_page.is_analysis_active():
            # Prevent closing during active analysis (including cleanup phase)
            QMessageBox.warning(
                self,
                "Analysis in Progress",
                "Cannot close application while requirement analysis is in progress.\n"
                "Please wait for the analysis to complete.",
                QMessageBox.StandardButton.Ok,
            )
            event.ignore()
            return
        super().closeEvent(event)


def run_application() -> int:
    """Run the Qt application.

    Returns:
        The application exit code.
    """
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")

    window = MainWindow()
    window.show()

    return app.exec()
