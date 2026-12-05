"""GUI integration tests for the Requirements Manager application."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QMessageBox

from framework.gui.main_window import MainWindow
from framework.models.project import Project
from framework.models.requirements import Requirement
from framework.storage import DatabaseError, ProjectStorage


@pytest.fixture(scope="session")
def qapp():
    """Create a QApplication instance for the test session."""
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def isolated_settings(tmp_path: Path):
    """Create isolated QSettings using a temporary INI file."""
    ini_path = tmp_path / "test_settings.ini"
    settings = QSettings(str(ini_path), QSettings.Format.IniFormat)
    settings.clear()
    yield settings
    settings.clear()


@pytest.fixture
def temp_project_dir(tmp_path: Path) -> Path:
    """Create a temporary project directory."""
    return tmp_path / "TestProject"


class TestMainWindow:
    """Tests for the MainWindow."""

    def test_startup_shows_welcome_screen(self, qapp, isolated_settings):
        """Application shows welcome screen on startup with Create/Open actions."""
        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()
        window.show()  # Need to show window for visibility checks

        # Should show welcome screen
        assert window._content_stack.currentWidget() == window._welcome_screen

        # Sidebar should show welcome state (Create/Open actions)
        assert window._sidebar is not None
        assert window._sidebar._create_project_btn.isVisible()
        assert window._sidebar._open_project_btn.isVisible()
        assert not window._sidebar._nav_requirements.isVisible()

        window.close()

    def test_create_project_rejects_invalid_input(self, qapp, isolated_settings, tmp_path):
        """Project creation rejects invalid input."""
        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()

        # Try to create project with empty name - should be rejected by dialog
        from framework.gui.create_project_dialog import CreateProjectDialog

        dialog = CreateProjectDialog(window)
        dialog._project_name_edit.setText("")
        dialog._parent_dir_edit.setText(str(tmp_path))

        # Dialog should not accept empty name
        is_valid, _ = dialog._validate_inputs()
        assert not is_valid

        window.close()

    def test_open_project_displays_project_name_and_enables_requirements(
        self, qapp, isolated_settings, tmp_path
    ):
        """Opening a project displays the project name and enables Requirements navigation."""
        # Create a project first
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="Test Project", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()
        window.show()

        # Open the project
        window._on_recent_project_selected(project_dir)

        # Should now show requirements page
        assert window._content_stack.currentWidget() == window._requirements_page

        # Sidebar should show project state with project name
        assert window._sidebar._project_name_label.text() == "Test Project"
        assert window._sidebar._nav_requirements.isVisible()
        assert window._sidebar._nav_requirements.isEnabled()
        assert window._sidebar._change_source_btn.isVisible()
        assert window._sidebar._close_project_btn.isVisible()
        assert not window._sidebar._create_project_btn.isVisible()
        assert not window._sidebar._open_project_btn.isVisible()

        window.close()

    def test_close_project_restores_welcome_state(self, qapp, isolated_settings, tmp_path):
        """Closing a project restores the welcome state."""
        # Create a project first
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="Test Project", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()
        window.show()

        # Open the project
        window._on_recent_project_selected(project_dir)

        # Verify we're on requirements page
        assert window._content_stack.currentWidget() == window._requirements_page

        # Close the project
        window._close_current_project()

        # Should be back to welcome screen
        assert window._content_stack.currentWidget() == window._welcome_screen
        assert window._sidebar._create_project_btn.isVisible()
        assert window._sidebar._open_project_btn.isVisible()
        assert not window._sidebar._nav_requirements.isVisible()

        window.close()

    def test_failed_requirement_saving_preserves_user_input(
        self, qapp, isolated_settings, tmp_path, monkeypatch
    ):
        """Failed requirement saving preserves user input."""
        # Create a project first
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="Test Project", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()
        window.show()  # Show window for visibility checks

        # Open the project
        window._on_recent_project_selected(project_dir)

        # Get the requirements page
        req_page = window._requirements_page
        assert req_page is not None

        # Enter some text
        test_text = "This is a test requirement"
        req_page._requirement_input.setPlainText(test_text)

        # Mock the manager's add_requirement to raise DatabaseError
        def mock_add_requirement(text):
            raise DatabaseError("Simulated database error")

        monkeypatch.setattr(window._current_manager, "add_requirement", mock_add_requirement)

        # Click the actual Add Requirement button
        req_page._add_button.click()

        # Wait for analysis to complete
        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify error was reported in result panel (inline feedback)
        assert req_page._result_panel.isVisible(), (
            "Result panel should be visible after persistence error"
        )
        assert (
            "Analysis Failed" in req_page._result_panel._header_label.text()
            or "Failed to save requirement" in req_page._result_panel._explanation_label.text()
        )

        # Input should remain unchanged
        assert req_page._requirement_input.toPlainText() == test_text

        window.close()

    def test_successful_requirement_save_failed_refresh_not_reported_as_failed_save(
        self, qapp, isolated_settings, tmp_path, monkeypatch
    ):
        """Successful requirement saving followed by failed display refresh
        is not reported as a failed save."""
        # Create a project first
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="Test Project", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()
        window.show()  # Show window for visibility checks

        # Open the project
        window._on_recent_project_selected(project_dir)

        # Get the requirements page
        req_page = window._requirements_page
        assert req_page is not None

        # Add a valid requirement
        test_text = "Valid requirement"
        req_page._requirement_input.setPlainText(test_text)

        # Mock _refresh_requirements_list to raise an exception
        def mock_refresh():
            raise RuntimeError("Display refresh failed")

        monkeypatch.setattr(req_page, "_refresh_requirements_list", mock_refresh)

        # Click add button - this should succeed in saving
        req_page._add_button.click()

        # Wait for analysis to complete
        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify warning was shown in result panel (inline feedback, not QMessageBox)
        assert req_page._result_panel.isVisible(), (
            "Result panel should be visible after refresh failure"
        )
        assert "Warning" in req_page._result_panel._header_label.text()
        assert "was saved successfully" in req_page._result_panel._explanation_label.text()
        assert "Display refresh failed" in req_page._result_panel._explanation_label.text()

        # Input should be cleared (save succeeded)
        assert req_page._requirement_input.toPlainText() == ""

        # Verify requirement was actually persisted in database
        storage2 = ProjectStorage(project)
        storage2.open()
        requirements = storage2.get_requirements()
        assert len(requirements) == 1
        assert requirements[0].text == test_text

        window.close()

    def test_failed_source_directory_persistence_preserves_previous_metadata(
        self, qapp, isolated_settings, tmp_path, monkeypatch
    ):
        """Failed source directory persistence preserves previous metadata."""
        # Create a project first
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="Test Project", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        # Set an initial source directory
        initial_source = tmp_path / "initial_source"
        initial_source.mkdir(parents=True)
        project.source_code_dir = initial_source
        storage.save_project()

        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()

        # Open the project
        window._on_recent_project_selected(project_dir)

        # Verify initial source directory is shown
        assert window._current_project.source_code_dir == initial_source
        prev_timestamp = window._current_project.updated_at

        # Create a new source directory for the change
        new_source = tmp_path / "new_source"
        new_source.mkdir(parents=True)

        # Mock QFileDialog to return the new directory
        with patch(
            "framework.gui.main_window.QFileDialog.getExistingDirectory",
            return_value=str(new_source),
        ):
            # Mock save_project to raise DatabaseError
            def mock_save_project():
                raise DatabaseError("Failed to save project metadata")

            monkeypatch.setattr(window._current_storage, "save_project", mock_save_project)

            # Mock QMessageBox.critical
            with patch.object(QMessageBox, "critical", return_value=QMessageBox.StandardButton.Ok):
                # Invoke the source directory change action
                window._on_change_source_directory()

        # Previous source directory should remain unchanged
        assert window._current_project.source_code_dir == initial_source
        # Timestamp should not have been updated
        assert window._current_project.updated_at == prev_timestamp

        window.close()

    def test_removing_recent_project_persists_across_restarts(self, qapp, tmp_path):
        """Removing a recent project persists across application restarts."""
        # Create a project first
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="Test Project", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        # Use isolated settings file
        ini_path = tmp_path / "test_settings.ini"
        settings1 = QSettings(str(ini_path), QSettings.Format.IniFormat)
        settings1.clear()

        window = MainWindow()
        window._settings = settings1
        window._load_recent_projects()

        # Add to recent projects
        window._add_recent_project(project_dir)

        # Verify it's in recent projects
        assert len(window._recent_projects) == 1

        # Remove it
        window._remove_recent_project(project_dir)

        # Verify it's removed
        assert len(window._recent_projects) == 0

        window.close()

        # Create new settings instance (simulating restart)
        settings2 = QSettings(str(ini_path), QSettings.Format.IniFormat)

        window2 = MainWindow()
        window2._settings = settings2
        window2._load_recent_projects()

        # Verify it's still removed
        assert len(window2._recent_projects) == 0

        window2.close()

    def test_create_existing_project_preserves_database(
        self, qapp, isolated_settings, tmp_path, monkeypatch
    ):
        """Attempting to create an existing project preserves the original
        database byte-for-byte."""
        # Create a project first (name without space to match directory name)
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="TestProject", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add some requirements
        storage.add_requirement(Requirement(id="REQ-0001", text="First requirement"))
        storage.add_requirement(Requirement(id="REQ-0002", text="Second requirement"))

        # Record original database size and content
        original_size = project_dir.joinpath("project.db").stat().st_size
        original_content = project_dir.joinpath("project.db").read_bytes()

        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()

        # Try to create project with same name and location
        from framework.gui.create_project_dialog import CreateProjectDialog

        dialog = CreateProjectDialog(window)
        dialog._project_name_edit.setText("TestProject")
        dialog._parent_dir_edit.setText(str(tmp_path))

        # Verify validation fails
        is_valid, error_msg = dialog._validate_inputs()
        assert not is_valid
        assert "already exists" in error_msg

        # Mock QMessageBox.warning at the PySide6.QtWidgets level
        from PySide6.QtWidgets import QMessageBox as QMB

        with patch.object(
            QMB, "warning", return_value=QMessageBox.StandardButton.Ok
        ) as mock_warning:
            dialog._on_create_clicked()

            # Verify warning was shown
            mock_warning.assert_called_once()
            args, kwargs = mock_warning.call_args
            # QMessageBox.warning(parent, title, message, buttons)
            assert "Invalid Input" in args[1]  # title
            assert "already exists" in args[2]  # message

        # Database should be unchanged byte-for-byte
        db_path = project_dir.joinpath("project.db")
        assert db_path.exists()
        assert db_path.stat().st_size == original_size
        assert db_path.read_bytes() == original_content

        # Requirements should still be intact
        storage2 = ProjectStorage(project)
        storage2.open()
        requirements = storage2.get_requirements()
        assert len(requirements) == 2
        assert requirements[0].id == "REQ-0001"
        assert requirements[0].text == "First requirement"
        assert requirements[1].id == "REQ-0002"
        assert requirements[1].text == "Second requirement"

        window.close()


class TestSidebar:
    """Tests for the Sidebar widget."""

    def test_sidebar_shows_welcome_state_on_startup(self, qapp):
        """Sidebar shows Create/Open actions on startup and hides project-specific navigation."""
        from framework.gui.sidebar import Sidebar

        sidebar = Sidebar()
        sidebar.show()

        # Should show welcome state
        assert sidebar._create_project_btn.isVisible()
        assert sidebar._open_project_btn.isVisible()
        # Requirements nav is hidden in welcome state
        assert not sidebar._nav_requirements.isVisible()
        assert not sidebar._change_source_btn.isVisible()
        assert not sidebar._close_project_btn.isVisible()

    def test_sidebar_shows_project_state_when_project_open(self, qapp):
        """Sidebar shows project name and enables Requirements navigation when project is open."""
        from framework.gui.sidebar import Sidebar

        sidebar = Sidebar()
        sidebar.show()
        sidebar.show_project_state("Test Project", "/some/source")

        # Should show project state
        assert not sidebar._create_project_btn.isVisible()
        assert not sidebar._open_project_btn.isVisible()
        assert sidebar._nav_requirements.isVisible()
        assert sidebar._nav_requirements.isEnabled()
        assert sidebar._change_source_btn.isVisible()
        assert sidebar._close_project_btn.isVisible()
        assert sidebar._project_name_label.text() == "Test Project"
        assert sidebar._source_dir_label.text() == "Source: /some/source"

    def test_sidebar_restores_welcome_state_on_close(self, qapp):
        """Sidebar restores welcome state when project is closed."""
        from framework.gui.sidebar import Sidebar

        sidebar = Sidebar()
        sidebar.show()
        sidebar.show_project_state("Test Project", "/some/source")
        sidebar.show_welcome_state()

        # Should show welcome state again
        assert sidebar._create_project_btn.isVisible()
        assert sidebar._open_project_btn.isVisible()
        assert not sidebar._nav_requirements.isVisible()
        assert not sidebar._change_source_btn.isVisible()
        assert not sidebar._close_project_btn.isVisible()


class TestCreateProjectDialog:
    """Tests for the CreateProjectDialog."""

    def test_dialog_rejects_empty_name(self, qapp, tmp_path):
        """Dialog rejects empty project name."""
        from framework.gui.create_project_dialog import CreateProjectDialog

        dialog = CreateProjectDialog(None)
        dialog._project_name_edit.setText("")
        dialog._parent_dir_edit.setText(str(tmp_path))

        is_valid, _ = dialog._validate_inputs()
        assert not is_valid

    def test_dialog_rejects_invalid_location(self, qapp, tmp_path):
        """Dialog rejects non-existent location."""
        from framework.gui.create_project_dialog import CreateProjectDialog

        dialog = CreateProjectDialog(None)
        dialog._project_name_edit.setText("Test Project")
        dialog._parent_dir_edit.setText(str(tmp_path / "nonexistent"))

        is_valid, _ = dialog._validate_inputs()
        assert not is_valid

    def test_dialog_accepts_valid_input(self, qapp, tmp_path):
        """Dialog accepts valid project name and location."""
        from framework.gui.create_project_dialog import CreateProjectDialog

        dialog = CreateProjectDialog(None)
        dialog._project_name_edit.setText("Test Project")
        dialog._parent_dir_edit.setText(str(tmp_path))

        is_valid, _ = dialog._validate_inputs()
        assert is_valid

    def test_dialog_source_directory_optional(self, qapp, tmp_path):
        """Dialog accepts empty source directory (optional)."""
        from framework.gui.create_project_dialog import CreateProjectDialog

        dialog = CreateProjectDialog(None)
        dialog._project_name_edit.setText("Test Project")
        dialog._parent_dir_edit.setText(str(tmp_path))
        dialog._source_dir_edit.setText("")  # Optional

        is_valid, _ = dialog._validate_inputs()
        assert is_valid

    def test_dialog_source_directory_clear_action(self, qapp, tmp_path):
        """Optional source directory clear action works while field remains read-only."""
        from framework.gui.create_project_dialog import CreateProjectDialog

        dialog = CreateProjectDialog(None)
        dialog._project_name_edit.setText("Test Project")
        dialog._parent_dir_edit.setText(str(tmp_path))

        # Set a source directory
        source_dir = tmp_path / "source"
        source_dir.mkdir(parents=True)
        dialog._source_dir_edit.setText(str(source_dir))

        # Clear the source directory using the clear action
        dialog._clear_source_action.trigger()

        # Field should be empty
        assert dialog._source_dir_edit.text() == ""

        # Field should still be read-only
        assert dialog._source_dir_edit.isReadOnly()


class TestRequirementsPageRegression:
    """Focused regression tests for RequirementsPage M2.3 functionality."""

    def test_duplicate_rejection_does_not_consume_id(self, qapp, isolated_settings, tmp_path):
        """Duplicate rejection does not consume a requirement ID."""
        # Create a project first
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="Test Project", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()
        window.show()

        # Open the project
        window._on_recent_project_selected(project_dir)

        req_page = window._requirements_page
        assert req_page is not None

        # Add first requirement
        req_page._requirement_input.setPlainText("First requirement")
        req_page._add_button.click()

        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify first requirement added
        storage2 = ProjectStorage(project)
        storage2.open()
        requirements = storage2.get_requirements()
        assert len(requirements) == 1
        assert requirements[0].id == "REQ-0001"

        # Try to add duplicate
        req_page._requirement_input.setPlainText("First requirement")
        req_page._add_button.click()

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify duplicate was rejected (result panel shows DUPLICATE)
        assert req_page._result_panel.isVisible()
        assert "DUPLICATE" in req_page._result_panel._header_label.text()

        # Verify no new requirement was added (ID not consumed)
        storage3 = ProjectStorage(project)
        storage3.open()
        requirements = storage3.get_requirements()
        assert len(requirements) == 1
        assert requirements[0].id == "REQ-0001"

        # Discard the duplicate result and add a different requirement
        req_page._result_panel.discard_requested.emit()
        qapp.processEvents()

        # Add a different requirement
        req_page._requirement_input.setPlainText("Second requirement")
        req_page._add_button.click()

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify second requirement added with REQ-0002
        storage4 = ProjectStorage(project)
        storage4.open()
        requirements = storage4.get_requirements()
        assert len(requirements) == 2
        assert requirements[1].id == "REQ-0002"
        assert requirements[1].text == "Second requirement"

        window.close()

    def test_active_analysis_prevents_repeated_submission_and_closure(
        self, qapp, isolated_settings, tmp_path, monkeypatch
    ):
        """Active analysis: repeated submission prevented, project/app closure prevented."""
        # Create a project first
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="Test Project", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()
        window.show()

        # Open the project
        window._on_recent_project_selected(project_dir)

        req_page = window._requirements_page
        assert req_page is not None

        # Test 1: Simulated active-state testing (no background worker)
        # This tests the UI prevention logic directly
        req_page._analysis_active = True
        req_page._pending_text = "Slow requirement"
        req_page._add_button.setEnabled(False)
        req_page._requirement_input.setEnabled(False)
        req_page._loading_indicator.start_animation()

        # Verify spinner timer is active
        assert req_page._loading_indicator._spinner._timer.isActive(), (
            "Spinner timer should be active"
        )

        # Try to submit again - should be prevented (button click does nothing)
        req_page._requirement_input.setPlainText("Another requirement")
        req_page._add_button.click()
        qapp.processEvents()

        # The text can be changed in the input, but the submission is prevented
        # (the analysis is still running with the original text)
        # Verify the pending text is still the original one (submission prevented)
        assert req_page._pending_text == "Slow requirement", (
            "Pending text should not change during active analysis"
        )

        # Try to close project - should be prevented
        window._on_close_project()
        qapp.processEvents()
        assert window._requirements_page is not None, "Project should still be open"

        # Try to switch project - should be prevented
        window._on_recent_project_selected(tmp_path / "TestProject")
        qapp.processEvents()
        assert window._requirements_page is not None, "Project should still be open"

        # Try to close application - should be prevented
        window.close()
        qapp.processEvents()
        assert window._requirements_page is not None, "Application should still be open"

        # Clean up simulated state
        req_page._analysis_active = False
        req_page._loading_indicator.stop_animation()

        window.close()

        # Test 2: Actual background-worker testing - verify spinner appears
        # Create a new window for the actual worker test
        window2 = MainWindow()
        window2._settings = isolated_settings
        window2._load_recent_projects()
        window2.show()

        # Open the project
        window2._on_recent_project_selected(project_dir)

        req_page2 = window2._requirements_page
        assert req_page2 is not None

        # Mock QMessageBox.warning to prevent blocking modal dialogs
        with patch.object(QMessageBox, "warning", return_value=QMessageBox.StandardButton.Ok):
            # Add requirement - this will start normal analysis
            req_page2._requirement_input.setPlainText("Normal requirement")
            req_page2._add_button.click()

            # Wait a bit for analysis to start
            import time as time_module

            time_module.sleep(0.5)
            qapp.processEvents()

            # Verify spinner is active (analysis started)
            assert req_page2._loading_indicator.isVisible(), "Loading indicator should be visible"
            assert req_page2.is_analysis_active(), "Analysis should be active"
            assert req_page2._loading_indicator._spinner._timer.isActive(), (
                "Spinner timer should be active"
            )

            # Wait for analysis to complete
            start = time_module.time()
            while req_page2.is_analysis_active() and (time_module.time() - start) < 5.0:
                qapp.processEvents()
                time_module.sleep(0.01)

            # Analysis should complete
            assert not req_page2.is_analysis_active()

        window2.close()

    def test_worker_cleanup_followed_by_successful_submission(
        self, qapp, isolated_settings, tmp_path
    ):
        """Worker completion and cleanup followed by another successful submission."""
        # Create a project first
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="Test Project", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()
        window.show()

        # Open the project
        window._on_recent_project_selected(project_dir)

        req_page = window._requirements_page
        assert req_page is not None

        # Add first requirement
        req_page._requirement_input.setPlainText("First requirement")
        req_page._add_button.click()

        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify first requirement added
        storage2 = ProjectStorage(project)
        storage2.open()
        requirements = storage2.get_requirements()
        assert len(requirements) == 1
        assert requirements[0].id == "REQ-0001"

        # Add second requirement after cleanup
        req_page._requirement_input.setPlainText("Second requirement")
        req_page._add_button.click()

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify second requirement added with REQ-0002
        storage3 = ProjectStorage(project)
        storage3.open()
        requirements = storage3.get_requirements()
        assert len(requirements) == 2
        assert requirements[1].id == "REQ-0002"

        window.close()

    def test_duplicate_result_invalidation_on_input_change(self, qapp, isolated_settings, tmp_path):
        """Duplicate result invalidation when the input changes."""
        # Create a project first
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="Test Project", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()
        window.show()

        # Open the project
        window._on_recent_project_selected(project_dir)

        req_page = window._requirements_page
        assert req_page is not None

        # Add first requirement
        req_page._requirement_input.setPlainText("First requirement")
        req_page._add_button.click()

        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Try to add duplicate
        req_page._requirement_input.setPlainText("First requirement")
        req_page._add_button.click()

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify duplicate result shown
        assert req_page._result_panel.isVisible()
        assert "DUPLICATE" in req_page._result_panel._header_label.text()

        # Now manually change the input text
        req_page._requirement_input.setPlainText("Modified requirement")
        qapp.processEvents()

        # Verify duplicate result is hidden
        assert not req_page._result_panel.isVisible()

        window.close()

    def test_literal_display_of_html_like_requirement_text(self, qapp, isolated_settings, tmp_path):
        """Literal display of HTML-like requirement text."""
        # Create a project first
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="Test Project", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()
        window.show()

        # Open the project
        window._on_recent_project_selected(project_dir)

        req_page = window._requirements_page
        assert req_page is not None

        # Add requirement with HTML-like characters
        html_text = 'The system shall validate <input> & "quotes"'
        req_page._requirement_input.setPlainText(html_text)
        req_page._add_button.click()

        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify requirement was added and displayed literally
        storage2 = ProjectStorage(project)
        storage2.open()
        requirements = storage2.get_requirements()
        assert len(requirements) == 1
        assert requirements[0].text == html_text

        # Verify list displays literal text (not interpreted as HTML)
        list_text = req_page._requirements_list.item(0).text()
        assert "<input>" in list_text
        assert "&" in list_text
        assert "quotes" in list_text

        # Now try to add the same HTML-like requirement again - should show
        # DUPLICATE with escaped text
        req_page._requirement_input.setPlainText(html_text)
        req_page._add_button.click()

        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify duplicate result shown with escaped text
        assert req_page._result_panel.isVisible()
        assert "DUPLICATE" in req_page._result_panel._header_label.text()

        # Verify the matching requirement text is HTML-escaped in the result panel
        matches_text = req_page._result_panel._matches_label.text()
        assert "&lt;input&gt;" in matches_text
        assert "&amp;" in matches_text
        assert "&quot;" in matches_text

        window.close()
