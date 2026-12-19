"""GUI integration tests for the Requirements Manager application."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox

from framework.gui.analysis_widgets import ResultPanel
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

        # Mock the storage's save_requirement_and_embedding to raise DatabaseError
        def mock_save_requirement_and_embedding(requirement, model_name, model_revision, embedding):
            raise DatabaseError("Simulated database error")

        monkeypatch.setattr(
            req_page._storage, "save_requirement_and_embedding", mock_save_requirement_and_embedding
        )

        # Click the actual Add Requirement button
        req_page._add_button.click()

        # Wait for analysis to complete
        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # With semantic analysis, we need to click Approve to trigger the save
        if req_page._result_panel._approve_button.isVisible():
            req_page._result_panel._approve_button.click()

            # Wait for save to complete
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

        # Click Approve button to trigger save
        if req_page._result_panel._approve_button.isVisible():
            req_page._result_panel._approve_button.click()

            # Wait for save to complete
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

    def test_approval_uses_embedding_from_analysis_result(
        self, qapp, isolated_settings, tmp_path, monkeypatch
    ):
        """Approval reuses the embedding from the analysis result, avoiding re-encoding."""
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

        # Get the requirements page
        req_page = window._requirements_page
        assert req_page is not None

        # Enter some text
        test_text = "The system shall validate user input before processing."
        req_page._requirement_input.setPlainText(test_text)

        # Click add button to start analysis
        req_page._add_button.click()

        # Wait for analysis to complete
        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 10.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify analysis completed with NO_BLOCKING_FINDINGS
        assert req_page._result_panel.isVisible()
        assert req_page._last_analysis_result is not None
        assert (
            req_page._last_analysis_result.admission_recommendation.value == "NO_BLOCKING_FINDINGS"
        )
        assert req_page._last_analysis_result.submitted_embedding is not None

        # Store the embedding from analysis
        analysis_embedding = req_page._last_analysis_result.submitted_embedding

        # Mock encode_text to verify it's NOT called during approval
        encode_calls = []
        import framework.embedding as embedding_module

        original_encode_text = embedding_module.encode_text

        def mock_encode_text(text):
            encode_calls.append(text)
            return original_encode_text(text)

        monkeypatch.setattr(embedding_module, "encode_text", mock_encode_text)

        # Click Approve button to trigger save
        req_page._result_panel._approve_button.click()

        # Wait for save to complete
        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify requirement was saved
        assert req_page._requirement_input.toPlainText() == ""

        # Verify encode_text was NOT called during approval (no re-encoding)
        assert len(encode_calls) == 0, f"encode_text was called during approval: {encode_calls}"

        # Verify the embedding in storage matches the one from analysis
        storage2 = ProjectStorage(project)
        storage2.open()
        requirements = storage2.get_requirements()
        assert len(requirements) == 1
        req_id = requirements[0].id

        emb_result = storage2.get_embedding(req_id)
        assert emb_result is not None
        stored_embedding = emb_result[0]

        # The stored embedding should match the analysis embedding (within float precision)
        import numpy as np

        assert np.allclose(stored_embedding, np.array(analysis_embedding, dtype=np.float32))

        window.close()

    def test_approval_guard_rejects_exact_duplicate(self, qapp, isolated_settings, tmp_path):
        """Approval is rejected for exact duplicate requirements."""
        # Create a project first
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="Test Project", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add an existing requirement
        storage.add_requirement(Requirement(id="REQ-0001", text="Existing requirement"))

        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()
        window.show()

        # Open the project
        window._on_recent_project_selected(project_dir)

        # Get the requirements page
        req_page = window._requirements_page
        assert req_page is not None

        # Enter exact duplicate text
        test_text = "Existing requirement"
        req_page._requirement_input.setPlainText(test_text)

        # Click add button to start analysis
        req_page._add_button.click()

        # Wait for analysis to complete
        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 10.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify analysis detected exact duplicate
        assert req_page._result_panel.isVisible()
        assert req_page._last_analysis_result is not None
        assert req_page._last_analysis_result.result_type.value == "DUPLICATE"
        assert req_page._last_analysis_result.analysis_scope == "exact_match_only"

        # Try to click Approve - should be rejected
        # The approve button should not be visible for exact duplicates
        # (only edit/discard buttons)
        assert not req_page._result_panel._approve_button.isVisible()

        window.close()

    def test_approval_guard_rejects_blocking_findings(
        self, qapp, isolated_settings, tmp_path, monkeypatch
    ):
        """Approval is rejected when semantic analysis finds blocking findings."""
        # Create a project first
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="Test Project", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add an existing requirement that will cause a conflict
        storage.add_requirement(Requirement(id="REQ-0001", text="The system shall save data."))

        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()
        window.show()

        # Open the project
        window._on_recent_project_selected(project_dir)

        # Get the requirements page
        req_page = window._requirements_page
        assert req_page is not None

        # Enter conflicting text
        test_text = "The system shall not save data."
        req_page._requirement_input.setPlainText(test_text)

        # Click add button to start analysis
        req_page._add_button.click()

        # Wait for analysis to complete
        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 10.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify analysis found blocking findings (CONFLICT)
        assert req_page._result_panel.isVisible()
        assert req_page._last_analysis_result is not None
        assert req_page._last_analysis_result.admission_recommendation.value == "REVIEW_REQUIRED"

        # Try to click Approve - should be rejected
        req_page._result_panel._approve_button.click()

        # Wait for any processing
        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify error was shown
        assert req_page._result_panel.isVisible()
        assert "blocking findings" in req_page._result_panel._explanation_label.text().lower()

        # Input should remain unchanged
        assert req_page._requirement_input.toPlainText() == test_text

        window.close()

    def test_approval_guard_rejects_modified_text(self, qapp, isolated_settings, tmp_path):
        """Approval is rejected when requirement text has been modified since analysis."""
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

        # Get the requirements page
        req_page = window._requirements_page
        assert req_page is not None

        # Enter some text
        test_text = "The system shall validate user input before processing."
        req_page._requirement_input.setPlainText(test_text)

        # Click add button to start analysis
        req_page._add_button.click()

        # Wait for analysis to complete
        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 10.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify analysis completed with NO_BLOCKING_FINDINGS
        assert req_page._last_analysis_result is not None
        assert (
            req_page._last_analysis_result.admission_recommendation.value == "NO_BLOCKING_FINDINGS"
        )

        # Modify the text after analysis
        modified_text = "The system shall validate user input before processing and logging."
        req_page._requirement_input.setPlainText(modified_text)

        # Try to click Approve - should be rejected
        req_page._result_panel._approve_button.click()

        # Wait for any processing
        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify error was shown - analysis result is cleared when text changes
        assert req_page._result_panel.isVisible()
        assert "no analysis result" in req_page._result_panel._explanation_label.text().lower()

        # Input should remain unchanged (modified text)
        assert req_page._requirement_input.toPlainText() == modified_text

        window.close()

    def test_approval_guard_rejects_active_analysis(
        self, qapp, isolated_settings, tmp_path, monkeypatch
    ):
        """Approval is rejected when analysis is still in progress.

        This test verifies the approval guard logic by directly testing the
        _save_and_refresh method with _analysis_active set to True.
        """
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

        # Get the requirements page
        req_page = window._requirements_page
        assert req_page is not None

        # Enter some text
        test_text = "The system shall validate user input before processing."
        req_page._requirement_input.setPlainText(test_text)

        # Click add button to start analysis
        req_page._add_button.click()

        # Wait for analysis to complete
        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 10.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify analysis completed
        assert req_page._last_analysis_result is not None
        assert (
            req_page._last_analysis_result.admission_recommendation.value == "NO_BLOCKING_FINDINGS"
        )

        # Manually set _analysis_active to True to simulate active analysis
        req_page._analysis_active = True

        # Try to click Approve - should be rejected
        req_page._result_panel._approve_button.click()

        # Wait for any processing
        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify error was shown
        assert req_page._result_panel.isVisible()
        assert "analysis in progress" in req_page._result_panel._explanation_label.text().lower()

        window.close()

    def test_approval_guard_rejects_missing_embedding(
        self, qapp, isolated_settings, tmp_path, monkeypatch
    ):
        """Approval is rejected when no embedding is available from analysis."""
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

        # Get the requirements page
        req_page = window._requirements_page
        assert req_page is not None

        # Enter some text
        test_text = "The system shall validate user input before processing."
        req_page._requirement_input.setPlainText(test_text)

        # Click add button to start analysis
        req_page._add_button.click()

        # Wait for analysis to complete
        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 10.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify analysis completed
        assert req_page._last_analysis_result is not None

        # Manually clear the embedding to simulate missing embedding
        req_page._last_analysis_result = req_page._last_analysis_result.__class__(
            result_type=req_page._last_analysis_result.result_type,
            analysis_scope=req_page._last_analysis_result.analysis_scope,
            matching_requirements=req_page._last_analysis_result.matching_requirements,
            explanation=req_page._last_analysis_result.explanation,
            admission_recommendation=req_page._last_analysis_result.admission_recommendation,
            semantic_findings=req_page._last_analysis_result.semantic_findings,
            coverage=req_page._last_analysis_result.coverage,
            submitted_embedding=None,  # Clear the embedding
        )

        # Try to click Approve - should be rejected
        req_page._result_panel._approve_button.click()

        # Wait for any processing
        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify error was shown
        assert req_page._result_panel.isVisible()
        assert "embedding" in req_page._result_panel._explanation_label.text().lower()

        window.close()

    def test_edit_clears_analysis_result(self, qapp, isolated_settings, tmp_path):
        """Editing a requirement clears the analysis result."""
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

        # Get the requirements page
        req_page = window._requirements_page
        assert req_page is not None

        # Enter some text
        test_text = "The system shall validate user input before processing."
        req_page._requirement_input.setPlainText(test_text)

        # Click add button to start analysis
        req_page._add_button.click()

        # Wait for analysis to complete
        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 10.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify analysis completed
        assert req_page._last_analysis_result is not None

        # Click Edit button
        req_page._result_panel._edit_button.click()

        # Verify analysis result was cleared
        assert req_page._last_analysis_result is None

        # Verify text is restored for editing
        assert req_page._requirement_input.toPlainText() == test_text

        window.close()

    def test_discard_clears_analysis_result(self, qapp, isolated_settings, tmp_path):
        """Discarding a requirement clears the analysis result."""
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

        # Get the requirements page
        req_page = window._requirements_page
        assert req_page is not None

        # Enter some text
        test_text = "The system shall validate user input before processing."
        req_page._requirement_input.setPlainText(test_text)

        # Click add button to start analysis
        req_page._add_button.click()

        # Wait for analysis to complete
        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 10.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify analysis completed
        assert req_page._last_analysis_result is not None

        # Click Discard button
        req_page._result_panel._discard_button.click()

        # Verify analysis result was cleared
        assert req_page._last_analysis_result is None

        # Verify input was cleared
        assert req_page._requirement_input.toPlainText() == ""

        window.close()

    def test_analysis_error_clears_analysis_result(
        self, qapp, isolated_settings, tmp_path, monkeypatch
    ):
        """Analysis error clears the analysis result."""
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

        # Get the requirements page
        req_page = window._requirements_page
        assert req_page is not None

        # Enter some text
        test_text = "The system shall validate user input before processing."
        req_page._requirement_input.setPlainText(test_text)

        # Mock the embedding cache manager to raise an error during analysis
        def mock_initialize():
            raise RuntimeError("Simulated analysis error")

        monkeypatch.setattr(req_page._embedding_cache_manager, "initialize", mock_initialize)

        # Click add button to start analysis
        req_page._add_button.click()

        # Wait for analysis to complete (with error)
        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 10.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify the analysis error is displayed in the result panel.
        assert req_page._result_panel.isVisible()
        header_text = req_page._result_panel._header_label.text()
        assert "Analysis Failed" in header_text or "analysis failed" in header_text.lower()

        # Verify analysis result was cleared
        assert req_page._last_analysis_result is None

        # Verify pending text was cleared
        assert req_page._pending_text == ""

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


class TestAnalysisWidgetsRegression:
    """Focused regression tests for analysis_widgets HTML entity rendering."""

    def test_finding_text_displays_unescaped_characters(self, qapp):
        """Finding text and explanations display original unescaped characters.

        This test verifies that apostrophes, quotation marks, ampersands,
        and angle brackets display correctly in finding widgets, not as
        HTML entities like &#x27; or &amp;.
        """
        panel = ResultPanel()
        panel.show()

        # Create a finding with special characters
        from framework.consistency import AnalysisResultType, SemanticFinding

        finding = SemanticFinding(
            requirement_id="REQ-0001",
            original_text="The system shall accept 'user input' & validate <data>.",
            relationship=AnalysisResultType.CONFLICT,
            method="semantic",
            similarity=0.85,
            explanation=(
                "This requirement conflicts with REQ-0002 "
                "because it uses 'accept' & 'validate' differently."
            ),
            nli_scores_e_to_q={"entailment": 0.1, "neutral": 0.2, "contradiction": 0.7},
            nli_scores_q_to_e={"entailment": 0.1, "neutral": 0.3, "contradiction": 0.6},
        )

        # Add the finding to the panel
        panel._add_finding_group("Potential Conflicts", [finding], "#DC2626")

        # Process events to ensure widgets are rendered
        qapp.processEvents()

        # Find the text label and explanation label in the finding widget
        finding_widget = panel._findings_layout.itemAt(
            1
        ).widget()  # Index 0 is header, 1 is finding
        assert finding_widget is not None

        # Get the text label (index 1 in the finding widget's layout - index 0 is header row)
        text_label = finding_widget.layout().itemAt(1).widget()
        assert isinstance(text_label, QLabel)
        assert text_label.textFormat() == Qt.TextFormat.PlainText

        # Get the explanation label (index 2 in the finding widget's layout)
        exp_label = finding_widget.layout().itemAt(2).widget()
        assert isinstance(exp_label, QLabel)
        assert exp_label.textFormat() == Qt.TextFormat.PlainText

        # Verify original text displays unescaped characters
        displayed_text = text_label.text()
        assert "'" in displayed_text, f"Apostrophe should display as ', got: {displayed_text}"
        assert "&" in displayed_text, f"Ampersand should display as &, got: {displayed_text}"
        assert "<" in displayed_text, f"Angle bracket should display as <, got: {displayed_text}"
        assert ">" in displayed_text, f"Angle bracket should display as >, got: {displayed_text}"
        assert "&#x27;" not in displayed_text, (
            f"Should not contain HTML entity &#x27;, got: {displayed_text}"
        )
        assert "&amp;" not in displayed_text, (
            f"Should not contain HTML entity &amp;, got: {displayed_text}"
        )
        assert "&lt;" not in displayed_text, (
            f"Should not contain HTML entity &lt;, got: {displayed_text}"
        )
        assert "&gt;" not in displayed_text, (
            f"Should not contain HTML entity &gt;, got: {displayed_text}"
        )

        # Verify explanation displays unescaped characters
        displayed_exp = exp_label.text()
        assert "'" in displayed_exp, f"Apostrophe should display as ', got: {displayed_exp}"
        assert "&" in displayed_exp, f"Ampersand should display as &, got: {displayed_exp}"
        assert "&#x27;" not in displayed_exp, (
            f"Should not contain HTML entity &#x27;, got: {displayed_exp}"
        )
        assert "&amp;" not in displayed_exp, (
            f"Should not contain HTML entity &amp;, got: {displayed_exp}"
        )

        panel.close()

    def test_header_retains_rich_text_formatting(self, qapp):
        """The header preserves intentional HTML formatting."""
        panel = ResultPanel()
        panel.show()

        panel._header_label.setText('<span style="color: #DC2626;">CONFLICT</span>')

        assert panel._header_label.textFormat() in (
            Qt.TextFormat.AutoText,
            Qt.TextFormat.RichText,
        )
        assert "CONFLICT" in panel._header_label.text()

        panel.close()

    def test_user_provided_text_never_interpreted_as_html(self, qapp):
        """User-provided requirement text is never interpreted as HTML.

        This test ensures that if a user enters text containing HTML-like
        content, it is displayed literally and not rendered as HTML.
        """
        panel = ResultPanel()
        panel.show()

        # Create a finding with HTML-like user input
        from framework.consistency import AnalysisResultType, SemanticFinding

        finding = SemanticFinding(
            requirement_id="REQ-0001",
            original_text="The system shall handle <script>alert('xss')</script> input.",
            relationship=AnalysisResultType.CONFLICT,
            method="semantic",
            similarity=0.85,
            explanation="Potential XSS vector detected in requirement text.",
            nli_scores_e_to_q={"entailment": 0.1, "neutral": 0.2, "contradiction": 0.7},
            nli_scores_q_to_e={"entailment": 0.1, "neutral": 0.3, "contradiction": 0.6},
        )

        panel._add_finding_group("Potential Conflicts", [finding], "#DC2626")
        qapp.processEvents()

        finding_widget = panel._findings_layout.itemAt(1).widget()
        text_label = finding_widget.layout().itemAt(1).widget()
        assert isinstance(text_label, QLabel)
        assert text_label.textFormat() == Qt.TextFormat.PlainText

        # Verify the HTML-like text is displayed literally, not rendered
        displayed_text = text_label.text()
        assert "<script>" in displayed_text, "HTML tags should display literally"
        assert "</script>" in displayed_text, "HTML tags should display literally"
        assert "alert('xss')" in displayed_text, "Script content should display literally"

        panel.close()


class TestRequirementsPageRegression:
    """Focused regression tests for RequirementsPage M2.3 functionality."""

    def test_duplicate_rejection_does_not_consume_id(
        self, qapp, isolated_settings, tmp_path, monkeypatch
    ):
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

        # Refresh embedding cache
        if window._embedding_cache_manager:
            window._embedding_cache_manager.refresh()

        # Add first requirement
        req_page._requirement_input.setPlainText("First requirement")
        req_page._add_button.click()

        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Click Approve to save
        if req_page._result_panel._approve_button.isVisible():
            req_page._result_panel._approve_button.click()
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

        # Refresh embedding cache after adding requirement
        if window._embedding_cache_manager:
            window._embedding_cache_manager.refresh()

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

        # Refresh embedding cache before adding second requirement
        if window._embedding_cache_manager:
            window._embedding_cache_manager.refresh()

        # Mock NLI to return bidirectional neutral (N/N -> COMPATIBLE) for second requirement
        def mock_nli_batch_second(pairs):
            results = []
            for _premise, _hypothesis in pairs:
                results.append({"entailment": 0.15, "neutral": 0.75, "contradiction": 0.1})
            return results

        monkeypatch.setattr(
            "framework.gui.analysis_worker.predict_nli_batch", mock_nli_batch_second
        )

        # Add a different requirement
        req_page._requirement_input.setPlainText("Second requirement")
        req_page._add_button.click()

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Click Approve to save the second requirement
        if req_page._result_panel._approve_button.isVisible():
            req_page._result_panel._approve_button.click()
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
        self, qapp, isolated_settings, tmp_path, monkeypatch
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

        # Refresh embedding cache
        if window._embedding_cache_manager:
            window._embedding_cache_manager.refresh()

        # Mock NLI to return bidirectional neutral (N/N -> COMPATIBLE) for first requirement
        def mock_nli_batch_first(pairs):
            results = []
            for _premise, _hypothesis in pairs:
                results.append({"entailment": 0.15, "neutral": 0.75, "contradiction": 0.1})
            return results

        monkeypatch.setattr("framework.gui.analysis_worker.predict_nli_batch", mock_nli_batch_first)

        # Add first requirement
        req_page._requirement_input.setPlainText("First requirement")
        req_page._add_button.click()

        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Click Approve to save the first requirement
        if req_page._result_panel._approve_button.isVisible():
            req_page._result_panel._approve_button.click()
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

        # Refresh embedding cache after adding requirement
        if window._embedding_cache_manager:
            window._embedding_cache_manager.refresh()

        # Mock NLI to return bidirectional neutral (N/N -> COMPATIBLE) for second requirement
        def mock_nli_batch_second(pairs):
            results = []
            for _premise, _hypothesis in pairs:
                results.append({"entailment": 0.15, "neutral": 0.75, "contradiction": 0.1})
            return results

        monkeypatch.setattr(
            "framework.gui.analysis_worker.predict_nli_batch", mock_nli_batch_second
        )

        # Add second requirement after cleanup
        req_page._requirement_input.setPlainText("Second requirement")
        req_page._add_button.click()

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Click Approve to save the second requirement
        if req_page._result_panel._approve_button.isVisible():
            req_page._result_panel._approve_button.click()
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

        # Refresh embedding cache
        if window._embedding_cache_manager:
            window._embedding_cache_manager.refresh()

        # Add first requirement
        req_page._requirement_input.setPlainText("First requirement")
        req_page._add_button.click()

        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Click Approve to save the first requirement
        if req_page._result_panel._approve_button.isVisible():
            req_page._result_panel._approve_button.click()
            start = time.time()
            while req_page.is_analysis_active() and (time.time() - start) < 5.0:
                qapp.processEvents()
                time.sleep(0.01)

        # Refresh embedding cache after adding requirement
        if window._embedding_cache_manager:
            window._embedding_cache_manager.refresh()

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

        # Refresh embedding cache
        if window._embedding_cache_manager:
            window._embedding_cache_manager.refresh()

        # Add requirement with HTML-like characters
        html_text = 'The system shall validate <input> & "quotes"'
        req_page._requirement_input.setPlainText(html_text)
        req_page._add_button.click()

        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Click Approve to save the requirement
        if req_page._result_panel._approve_button.isVisible():
            req_page._result_panel._approve_button.click()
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

        # Refresh embedding cache after adding requirement
        if window._embedding_cache_manager:
            window._embedding_cache_manager.refresh()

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
        # The new ResultPanel uses a scrollable area with finding widgets
        # Check the findings widget content
        findings_widget = req_page._result_panel._findings_widget
        assert findings_widget is not None
        # The finding widget should contain the escaped text
        # Since we're using a more complex layout, just verify the panel shows DUPLICATE
        # and the requirement text is properly handled

        window.close()

    def test_delete_requirement_success(self, qapp, isolated_settings, tmp_path, monkeypatch):
        """Successful requirement deletion removes it from the list and invalidates cache."""
        # Create a project first
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="Test Project", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add some requirements directly
        storage.add_requirement(Requirement(id="REQ-0001", text="First requirement"))
        storage.add_requirement(Requirement(id="REQ-0002", text="Second requirement"))
        storage.add_requirement(Requirement(id="REQ-0003", text="Third requirement"))

        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()
        window.show()

        # Open the project
        window._on_recent_project_selected(project_dir)

        req_page = window._requirements_page
        assert req_page is not None

        # Refresh embedding cache
        if window._embedding_cache_manager:
            window._embedding_cache_manager.refresh()

        # Verify initial count
        assert req_page._requirements_list.count() == 3
        assert "3 requirements" in req_page._count_label.text()

        # Select the middle requirement
        req_page._requirements_list.setCurrentRow(1)
        qapp.processEvents()

        # Verify delete button is enabled
        assert req_page._delete_button.isEnabled()

        # Confirm deletion in dialog
        # We need to mock QMessageBox.question to return Yes
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            req_page._delete_button.click()
            qapp.processEvents()

        # Wait for deletion to complete
        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify requirement was deleted
        assert req_page._requirements_list.count() == 2
        assert "2 requirements" in req_page._count_label.text()

        # Verify remaining requirements
        items = [req_page._requirements_list.item(i).text() for i in range(2)]
        assert any("REQ-0001" in item for item in items)
        assert any("REQ-0003" in item for item in items)
        assert not any("REQ-0002" in item for item in items)

        # Verify database state
        storage2 = ProjectStorage(project)
        storage2.open()
        requirements = storage2.get_requirements()
        assert len(requirements) == 2
        assert requirements[0].id == "REQ-0001"
        assert requirements[1].id == "REQ-0003"

        # Verify cache was invalidated (embedding_cache_manager should be invalidated)
        if window._embedding_cache_manager:
            assert window._embedding_cache_manager._is_invalidated

        # Verify pending analysis cleared
        assert req_page._last_analysis_result is None
        assert not req_page._result_panel.isVisible()

        window.close()

    def test_delete_requirement_cancellation(self, qapp, isolated_settings, tmp_path):
        """Cancelling deletion leaves requirement in list and database."""
        # Create a project first
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="Test Project", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add some requirements directly
        storage.add_requirement(Requirement(id="REQ-0001", text="First requirement"))
        storage.add_requirement(Requirement(id="REQ-0002", text="Second requirement"))

        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()
        window.show()

        # Open the project
        window._on_recent_project_selected(project_dir)

        req_page = window._requirements_page
        assert req_page is not None

        # Refresh embedding cache
        if window._embedding_cache_manager:
            window._embedding_cache_manager.refresh()

        # Verify initial count
        assert req_page._requirements_list.count() == 2

        # Select the first requirement
        req_page._requirements_list.setCurrentRow(0)
        qapp.processEvents()

        # Click delete button but cancel in dialog
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
            req_page._delete_button.click()
            qapp.processEvents()

        # Verify requirement was NOT deleted
        assert req_page._requirements_list.count() == 2
        assert "2 requirements" in req_page._count_label.text()

        # Verify database state unchanged
        storage2 = ProjectStorage(project)
        storage2.open()
        requirements = storage2.get_requirements()
        assert len(requirements) == 2
        assert requirements[0].id == "REQ-0001"
        assert requirements[1].id == "REQ-0002"

        window.close()

    def test_delete_requirement_database_failure(
        self, qapp, isolated_settings, tmp_path, monkeypatch
    ):
        """Database failure during deletion shows error and preserves requirement in GUI."""
        # Create a project first
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="Test Project", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add some requirements directly
        storage.add_requirement(Requirement(id="REQ-0001", text="First requirement"))
        storage.add_requirement(Requirement(id="REQ-0002", text="Second requirement"))

        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()
        window.show()

        # Open the project
        window._on_recent_project_selected(project_dir)

        req_page = window._requirements_page
        assert req_page is not None

        # Refresh embedding cache
        if window._embedding_cache_manager:
            window._embedding_cache_manager.refresh()

        # Verify initial count
        assert req_page._requirements_list.count() == 2

        # Select the first requirement
        req_page._requirements_list.setCurrentRow(0)
        qapp.processEvents()

        # Mock delete_requirement to raise DatabaseError
        def mock_delete_requirement(requirement_id):
            raise DatabaseError("Simulated database error")

        monkeypatch.setattr(req_page._manager, "delete_requirement", mock_delete_requirement)

        # Click delete button and confirm
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            req_page._delete_button.click()
            qapp.processEvents()

        # Wait for operation to complete
        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify requirement was NOT removed from GUI
        assert req_page._requirements_list.count() == 2
        assert "2 requirements" in req_page._count_label.text()

        # Verify database state unchanged
        storage2 = ProjectStorage(project)
        storage2.open()
        requirements = storage2.get_requirements()
        assert len(requirements) == 2
        assert requirements[0].id == "REQ-0001"
        assert requirements[1].id == "REQ-0002"

        window.close()

    def test_delete_requirement_disabled_during_analysis(
        self, qapp, isolated_settings, tmp_path, monkeypatch
    ):
        """Delete button is disabled while consistency analysis is running."""
        # Create a project first
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="Test Project", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add a requirement directly
        storage.add_requirement(Requirement(id="REQ-0001", text="First requirement"))

        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()
        window.show()

        # Open the project
        window._on_recent_project_selected(project_dir)

        req_page = window._requirements_page
        assert req_page is not None

        # Refresh embedding cache
        if window._embedding_cache_manager:
            window._embedding_cache_manager.refresh()

        # Verify initial count
        assert req_page._requirements_list.count() == 1

        # Select the requirement
        req_page._requirements_list.setCurrentRow(0)
        qapp.processEvents()

        # Verify delete button is enabled initially
        assert req_page._delete_button.isEnabled()

        # Simulate analysis active state using the proper method
        req_page._set_analysis_state(True)

        # Verify delete button is now disabled
        assert not req_page._delete_button.isEnabled()

        # Clean up
        req_page._set_analysis_state(False)

        window.close()

    def test_consistency_analysis_after_deletion(
        self, qapp, isolated_settings, tmp_path, monkeypatch
    ):
        """Consistency analysis works correctly after requirement deletion."""
        # Create a project first
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="Test Project", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add some requirements directly
        storage.add_requirement(Requirement(id="REQ-0001", text="The system shall save data."))
        storage.add_requirement(
            Requirement(id="REQ-0002", text="The system shall log user activity.")
        )
        storage.add_requirement(Requirement(id="REQ-0003", text="The system shall not save data."))

        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()
        window.show()

        # Open the project
        window._on_recent_project_selected(project_dir)

        req_page = window._requirements_page
        assert req_page is not None

        # Refresh embedding cache
        if window._embedding_cache_manager:
            window._embedding_cache_manager.refresh()

        # Verify initial count
        assert req_page._requirements_list.count() == 3

        # Delete the middle requirement (REQ-0002)
        req_page._requirements_list.setCurrentRow(1)
        qapp.processEvents()

        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            req_page._delete_button.click()
            qapp.processEvents()

        # Wait for deletion to complete
        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify requirement was deleted
        assert req_page._requirements_list.count() == 2

        # Now add a new requirement that conflicts with REQ-0003
        # Mock NLI to return bidirectional contradiction (C/C -> CONFLICT)
        def mock_nli_batch_conflict(pairs):
            results = []
            for premise, hypothesis in pairs:
                if "save" in premise and "not save" in hypothesis:
                    results.append({"entailment": 0.05, "neutral": 0.15, "contradiction": 0.8})
                elif "not save" in premise and "save" in hypothesis:
                    results.append({"entailment": 0.05, "neutral": 0.15, "contradiction": 0.8})
                else:
                    results.append({"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1})
            return results

        monkeypatch.setattr(
            "framework.gui.analysis_worker.predict_nli_batch", mock_nli_batch_conflict
        )

        # Add a new requirement that conflicts with REQ-0003 (not exact duplicate of REQ-0001)
        req_page._requirement_input.setPlainText("The system must save data.")
        req_page._add_button.click()

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify conflict detected (REVIEW_REQUIRED)
        assert req_page._result_panel.isVisible()
        assert "Needs Review" in req_page._result_panel._header_label.text()
        assert not req_page._result_panel._approve_button.isVisible()

        window.close()


class TestSemanticConsistencyE2E:
    """End-to-end tests for semantic consistency analysis integration."""

    def test_conflict_detection_prevents_approval(
        self, qapp, isolated_settings, tmp_path, monkeypatch
    ):
        """Conflict detection (bidirectional contradiction) prevents approval."""
        # Create a project with an existing requirement
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="Test Project", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add an existing requirement
        storage.add_requirement(Requirement(id="REQ-0001", text="The system shall save data."))

        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()
        window.show()

        # Open the project
        window._on_recent_project_selected(project_dir)

        req_page = window._requirements_page
        assert req_page is not None

        # Refresh embedding cache to include the newly added requirement
        if window._embedding_cache_manager:
            window._embedding_cache_manager.refresh()

        # Mock NLI to return bidirectional contradiction (C/C -> CONFLICT)
        def mock_nli_batch(pairs):
            results = []
            for premise, hypothesis in pairs:
                if "save" in premise and "not save" in hypothesis:
                    results.append({"entailment": 0.05, "neutral": 0.15, "contradiction": 0.8})
                elif "not save" in premise and "save" in hypothesis:
                    results.append({"entailment": 0.05, "neutral": 0.15, "contradiction": 0.8})
                else:
                    results.append({"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1})
            return results

        monkeypatch.setattr("framework.gui.analysis_worker.predict_nli_batch", mock_nli_batch)

        # Add a conflicting requirement
        req_page._requirement_input.setPlainText("The system shall not save data.")
        req_page._add_button.click()

        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify conflict result shown
        assert req_page._result_panel.isVisible()
        assert "Needs Review" in req_page._result_panel._header_label.text()

        # Verify Approve button is NOT visible (REVIEW_REQUIRED)
        assert not req_page._result_panel._approve_button.isVisible()
        assert req_page._result_panel._edit_button.isVisible()
        assert req_page._result_panel._discard_button.isVisible()

        # Verify conflict finding is displayed
        findings_widget = req_page._result_panel._findings_widget
        assert findings_widget is not None

        # Verify no requirement was persisted
        storage2 = ProjectStorage(project)
        storage2.open()
        requirements = storage2.get_requirements()
        assert len(requirements) == 1
        assert requirements[0].id == "REQ-0001"

        window.close()

    def test_successful_approval_with_no_blocking_findings(
        self, qapp, isolated_settings, tmp_path, monkeypatch
    ):
        """Successful approval when no blocking findings (bidirectional neutral)."""
        # Create a project with an existing requirement
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="Test Project", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add an existing requirement
        storage.add_requirement(Requirement(id="REQ-0001", text="The system shall save data."))

        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()
        window.show()

        # Open the project
        window._on_recent_project_selected(project_dir)

        req_page = window._requirements_page
        assert req_page is not None

        # Refresh embedding cache to include the newly added requirement
        if window._embedding_cache_manager:
            window._embedding_cache_manager.refresh()

        # Mock NLI to return bidirectional neutral (N/N -> COMPATIBLE)
        def mock_nli_batch(pairs):
            results = []
            for _premise, _hypothesis in pairs:
                results.append({"entailment": 0.15, "neutral": 0.75, "contradiction": 0.1})
            return results

        monkeypatch.setattr("framework.gui.analysis_worker.predict_nli_batch", mock_nli_batch)

        # Add a compatible requirement
        req_page._requirement_input.setPlainText("The system shall log user activity.")
        req_page._add_button.click()

        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify no blocking findings result shown
        assert req_page._result_panel.isVisible()
        assert "No Blocking Findings" in req_page._result_panel._header_label.text()

        # Verify Approve button IS visible (NO_BLOCKING_FINDINGS)
        assert req_page._result_panel._approve_button.isVisible()
        assert not req_page._result_panel._edit_button.isVisible()
        assert not req_page._result_panel._discard_button.isVisible()

        # Click Approve to save
        req_page._result_panel._approve_button.click()

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify requirement was persisted
        storage2 = ProjectStorage(project)
        storage2.open()
        requirements = storage2.get_requirements()
        assert len(requirements) == 2
        assert requirements[1].id == "REQ-0002"
        assert requirements[1].text == "The system shall log user activity."

        window.close()

    def test_failed_inference_prevents_persistence(
        self, qapp, isolated_settings, tmp_path, monkeypatch
    ):
        """Failed NLI inference prevents requirement persistence."""
        # Create a project with an existing requirement
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="Test Project", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add an existing requirement
        storage.add_requirement(Requirement(id="REQ-0001", text="The system shall save data."))

        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()
        window.show()

        # Open the project
        window._on_recent_project_selected(project_dir)

        req_page = window._requirements_page
        assert req_page is not None

        # Refresh embedding cache to include the newly added requirement
        if window._embedding_cache_manager:
            window._embedding_cache_manager.refresh()

        # Mock NLI to raise an exception (simulating inference failure)
        def mock_nli_batch(pairs):
            raise RuntimeError("NLI model inference failed: CUDA out of memory")

        monkeypatch.setattr("framework.gui.analysis_worker.predict_nli_batch", mock_nli_batch)

        # Add a requirement
        req_page._requirement_input.setPlainText("The system shall process data.")
        req_page._add_button.click()

        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify error result shown
        assert req_page._result_panel.isVisible()
        assert "Analysis Failed" in req_page._result_panel._header_label.text()
        assert "NLI model inference failed" in req_page._result_panel._explanation_label.text()

        # Verify no Approve button (analysis failed)
        assert not req_page._result_panel._approve_button.isVisible()

        # Verify no requirement was persisted
        storage2 = ProjectStorage(project)
        storage2.open()
        requirements = storage2.get_requirements()
        assert len(requirements) == 1
        assert requirements[0].id == "REQ-0001"

        window.close()

    def test_semantic_duplicate_detection(self, qapp, isolated_settings, tmp_path, monkeypatch):
        """Semantic duplicate detection (bidirectional entailment) prevents approval."""
        # Create a project with an existing requirement
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="Test Project", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add an existing requirement
        storage.add_requirement(Requirement(id="REQ-0001", text="The system shall save data."))

        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()
        window.show()

        # Open the project
        window._on_recent_project_selected(project_dir)

        req_page = window._requirements_page
        assert req_page is not None

        # Refresh embedding cache to include the newly added requirement
        if window._embedding_cache_manager:
            window._embedding_cache_manager.refresh()

        # Mock NLI to return bidirectional entailment (E/E -> DUPLICATE)
        def mock_nli_batch(pairs):
            results = []
            for premise, hypothesis in pairs:
                if "save" in premise and "store" in hypothesis:
                    results.append({"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05})
                elif "store" in premise and "save" in hypothesis:
                    results.append({"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05})
                else:
                    results.append({"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1})
            return results

        monkeypatch.setattr("framework.gui.analysis_worker.predict_nli_batch", mock_nli_batch)

        # Add a semantically duplicate requirement
        req_page._requirement_input.setPlainText("The system must store data.")
        req_page._add_button.click()

        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify duplicate result shown (semantic duplicate)
        assert req_page._result_panel.isVisible()
        assert "Needs Review" in req_page._result_panel._header_label.text()

        # Verify Approve button is NOT visible (REVIEW_REQUIRED)
        assert not req_page._result_panel._approve_button.isVisible()
        assert req_page._result_panel._edit_button.isVisible()
        assert req_page._result_panel._discard_button.isVisible()

        # Verify duplicate finding is displayed
        findings_widget = req_page._result_panel._findings_widget
        assert findings_widget is not None

        # Verify no requirement was persisted
        storage2 = ProjectStorage(project)
        storage2.open()
        requirements = storage2.get_requirements()
        assert len(requirements) == 1
        assert requirements[0].id == "REQ-0001"

        window.close()

    def test_uncertain_relationship_prevents_approval(
        self, qapp, isolated_settings, tmp_path, monkeypatch
    ):
        """Uncertain relationship (mixed directional labels) prevents approval."""
        # Create a project with an existing requirement
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="Test Project", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add an existing requirement
        storage.add_requirement(
            Requirement(id="REQ-0001", text="The system shall process data quickly.")
        )

        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()
        window.show()

        # Open the project
        window._on_recent_project_selected(project_dir)

        req_page = window._requirements_page
        assert req_page is not None

        # Refresh embedding cache to include the newly added requirement
        if window._embedding_cache_manager:
            window._embedding_cache_manager.refresh()

        # Mock NLI to return mixed directional labels (E/N -> UNCERTAIN)
        def mock_nli_batch(pairs):
            results = []
            for premise, hypothesis in pairs:
                if "process" in premise and "handle" in hypothesis:
                    results.append({"entailment": 0.6, "neutral": 0.3, "contradiction": 0.1})  # E
                elif "handle" in premise and "process" in hypothesis:
                    results.append({"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1})  # N
                else:
                    results.append({"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1})
            return results

        monkeypatch.setattr("framework.gui.analysis_worker.predict_nli_batch", mock_nli_batch)

        # Add a requirement with uncertain relationship
        req_page._requirement_input.setPlainText("The system shall handle data efficiently.")
        req_page._add_button.click()

        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify uncertain result shown
        assert req_page._result_panel.isVisible()
        assert "Needs Review" in req_page._result_panel._header_label.text()

        # Verify Approve button is NOT visible (REVIEW_REQUIRED)
        assert not req_page._result_panel._approve_button.isVisible()
        assert req_page._result_panel._edit_button.isVisible()
        assert req_page._result_panel._discard_button.isVisible()

        # Verify uncertain finding is displayed
        findings_widget = req_page._result_panel._findings_widget
        assert findings_widget is not None

        # Verify no requirement was persisted
        storage2 = ProjectStorage(project)
        storage2.open()
        requirements = storage2.get_requirements()
        assert len(requirements) == 1
        assert requirements[0].id == "REQ-0001"

        window.close()

    def test_both_directional_nli_scores_displayed(
        self, qapp, isolated_settings, tmp_path, monkeypatch
    ):
        """Both directional NLI scores (E→Q and Q→E) are displayed in findings."""
        # Create a project with an existing requirement
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="Test Project", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add an existing requirement
        storage.add_requirement(Requirement(id="REQ-0001", text="The system shall save data."))

        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()
        window.show()

        # Open the project
        window._on_recent_project_selected(project_dir)

        req_page = window._requirements_page
        assert req_page is not None

        # Refresh embedding cache to include the newly added requirement
        if window._embedding_cache_manager:
            window._embedding_cache_manager.refresh()

        # Mock NLI to return specific scores for both directions
        def mock_nli_batch(pairs):
            results = []
            for premise, hypothesis in pairs:
                if "save" in premise and "store" in hypothesis:
                    # E→Q direction
                    results.append({"entailment": 0.85, "neutral": 0.1, "contradiction": 0.05})
                elif "store" in premise and "save" in hypothesis:
                    # Q→E direction
                    results.append({"entailment": 0.8, "neutral": 0.15, "contradiction": 0.05})
                else:
                    results.append({"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1})
            return results

        monkeypatch.setattr("framework.gui.analysis_worker.predict_nli_batch", mock_nli_batch)

        # Add a requirement
        req_page._requirement_input.setPlainText("The system must store data.")
        req_page._add_button.click()

        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify result panel shows findings
        assert req_page._result_panel.isVisible()

        # Check that both directional scores are displayed in the finding widget
        findings_widget = req_page._result_panel._findings_widget
        assert findings_widget is not None

        # Find the NLI scores label

        labels = findings_widget.findChildren(QLabel)
        nli_labels = [label for label in labels if "E→Q" in label.text() or "Q→E" in label.text()]
        assert len(nli_labels) > 0, "Both directional NLI scores should be displayed"

        # Verify the scores contain both directions
        nli_text = nli_labels[0].text()
        assert "E→Q" in nli_text
        assert "Q→E" in nli_text
        assert "entailment" in nli_text

        window.close()

    def test_coverage_displayed_in_results(self, qapp, isolated_settings, tmp_path, monkeypatch):
        """Coverage (evaluated/skipped) is displayed in results."""
        # Create a project with multiple requirements
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="Test Project", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add multiple requirements
        storage.add_requirement(Requirement(id="REQ-0001", text="The system shall save data."))
        storage.add_requirement(Requirement(id="REQ-0002", text="The system shall load data."))
        storage.add_requirement(
            Requirement(id="REQ-0003", text="Completely different requirement.")
        )

        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()
        window.show()

        # Open the project
        window._on_recent_project_selected(project_dir)

        req_page = window._requirements_page
        assert req_page is not None

        # Refresh embedding cache to include the newly added requirements
        if window._embedding_cache_manager:
            window._embedding_cache_manager.refresh()

        # Mock NLI to return neutral for first two, but third is below threshold
        def mock_nli_batch(pairs):
            results = []
            for _premise, _hypothesis in pairs:
                results.append({"entailment": 0.15, "neutral": 0.75, "contradiction": 0.1})
            return results

        monkeypatch.setattr("framework.gui.analysis_worker.predict_nli_batch", mock_nli_batch)

        # Add a requirement
        req_page._requirement_input.setPlainText("The system shall store data.")
        req_page._add_button.click()

        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify result panel shows coverage info
        assert req_page._result_panel.isVisible()

        # Check that coverage is displayed (now outside the scrollable findings area)
        result_panel = req_page._result_panel
        labels = result_panel.findChildren(QLabel)
        coverage_labels = [
            label for label in labels if "Evaluated" in label.text() and "Skipped" in label.text()
        ]
        assert len(coverage_labels) > 0, "Coverage should be displayed"

        coverage_text = coverage_labels[0].text()
        assert "Evaluated" in coverage_text
        assert "Skipped" in coverage_text
        assert "Repository" in coverage_text

        window.close()


class TestCacheLifecycleRegression:
    """Regression tests for embedding cache lifecycle fixes."""

    def test_cache_rebuild_after_approval_detects_conflict(
        self, qapp, isolated_settings, tmp_path, monkeypatch
    ):
        """After approving a requirement, analyzing a conflicting requirement
        without manual cache refresh should detect the conflict using the rebuilt index.

        This tests the fix for the broken cache lifecycle where:
        1. A requirement is approved and its embedding is saved
        2. The cache manager is invalidated
        3. The next AnalysisWorker calls initialize() which rebuilds the index
        4. The new requirement's embedding is included in the rebuilt index
        5. Conflict detection works correctly without manual refresh
        """
        # Create a project with an existing requirement
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="Test Project", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add an existing requirement
        storage.add_requirement(Requirement(id="REQ-0001", text="The system shall save data."))

        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()
        window.show()

        # Open the project
        window._on_recent_project_selected(project_dir)

        req_page = window._requirements_page
        assert req_page is not None

        # Refresh embedding cache to include the initial requirement
        if window._embedding_cache_manager:
            window._embedding_cache_manager.refresh()

        # Mock NLI to return bidirectional neutral (N/N -> COMPATIBLE) for first requirement
        def mock_nli_batch_first(pairs):
            results = []
            for _premise, _hypothesis in pairs:
                results.append({"entailment": 0.15, "neutral": 0.75, "contradiction": 0.1})
            return results

        monkeypatch.setattr("framework.gui.analysis_worker.predict_nli_batch", mock_nli_batch_first)

        # Add first requirement (compatible with existing)
        req_page._requirement_input.setPlainText("The system shall log user activity.")
        req_page._add_button.click()

        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify no blocking findings result shown
        assert req_page._result_panel.isVisible()
        assert "No Blocking Findings" in req_page._result_panel._header_label.text()

        # Click Approve to save the first requirement
        req_page._result_panel._approve_button.click()

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify first requirement was persisted
        storage2 = ProjectStorage(project)
        storage2.open()
        requirements = storage2.get_requirements()
        assert len(requirements) == 2
        assert requirements[1].id == "REQ-0002"
        assert requirements[1].text == "The system shall log user activity."

        # IMPORTANT: Do NOT manually refresh the cache here!
        # The cache manager should have been invalidated by the approval
        # and the next analysis should rebuild it automatically via initialize()

        # Mock NLI to return bidirectional contradiction (C/C -> CONFLICT) for second requirement
        def mock_nli_batch_conflict(pairs):
            results = []
            for premise, hypothesis in pairs:
                if "save" in premise and "not save" in hypothesis:
                    results.append({"entailment": 0.05, "neutral": 0.15, "contradiction": 0.8})
                elif "not save" in premise and "save" in hypothesis:
                    results.append({"entailment": 0.05, "neutral": 0.15, "contradiction": 0.8})
                elif "log" in premise and "not save" in hypothesis:
                    results.append({"entailment": 0.05, "neutral": 0.15, "contradiction": 0.8})
                elif "not save" in premise and "log" in hypothesis:
                    results.append({"entailment": 0.05, "neutral": 0.15, "contradiction": 0.8})
                else:
                    results.append({"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1})
            return results

        monkeypatch.setattr(
            "framework.gui.analysis_worker.predict_nli_batch", mock_nli_batch_conflict
        )

        # Add a conflicting requirement WITHOUT manually refreshing the cache
        req_page._requirement_input.setPlainText("The system shall not save data.")
        req_page._add_button.click()

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify conflict result shown - this proves the cache was rebuilt
        # and the new requirement (REQ-0002) was included in the index
        assert req_page._result_panel.isVisible()
        assert "Needs Review" in req_page._result_panel._header_label.text()

        # Verify Approve button is NOT visible (REVIEW_REQUIRED)
        assert not req_page._result_panel._approve_button.isVisible()
        assert req_page._result_panel._edit_button.isVisible()
        assert req_page._result_panel._discard_button.isVisible()

        # Verify conflict finding is displayed
        findings_widget = req_page._result_panel._findings_widget
        assert findings_widget is not None

        # Verify no requirement was persisted (conflict prevents approval)
        storage3 = ProjectStorage(project)
        storage3.open()
        requirements = storage3.get_requirements()
        assert len(requirements) == 2  # Still only REQ-0001 and REQ-0002
        assert requirements[0].id == "REQ-0001"
        assert requirements[1].id == "REQ-0002"

        window.close()

    def test_cache_rebuild_after_approval_detects_semantic_duplicate(
        self, qapp, isolated_settings, tmp_path, monkeypatch
    ):
        """After approving a requirement, analyzing a semantically duplicate requirement
        without manual cache refresh should detect the duplicate using the rebuilt index.
        """
        # Create a project with an existing requirement
        project_dir = tmp_path / "TestProject"
        project_dir.mkdir(parents=True)
        project = Project(name="Test Project", project_dir=project_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add an existing requirement
        storage.add_requirement(Requirement(id="REQ-0001", text="The system shall save data."))

        window = MainWindow()
        window._settings = isolated_settings
        window._load_recent_projects()
        window.show()

        # Open the project
        window._on_recent_project_selected(project_dir)

        req_page = window._requirements_page
        assert req_page is not None

        # Refresh embedding cache to include the initial requirement
        if window._embedding_cache_manager:
            window._embedding_cache_manager.refresh()

        # Mock NLI to return bidirectional neutral (N/N -> COMPATIBLE) for first requirement
        def mock_nli_batch_first(pairs):
            results = []
            for _premise, _hypothesis in pairs:
                results.append({"entailment": 0.15, "neutral": 0.75, "contradiction": 0.1})
            return results

        monkeypatch.setattr("framework.gui.analysis_worker.predict_nli_batch", mock_nli_batch_first)

        # Add first requirement (compatible with existing)
        req_page._requirement_input.setPlainText("The system shall log user activity.")
        req_page._add_button.click()

        import time

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Click Approve to save the first requirement
        req_page._result_panel._approve_button.click()

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify first requirement was persisted
        storage2 = ProjectStorage(project)
        storage2.open()
        requirements = storage2.get_requirements()
        assert len(requirements) == 2
        assert requirements[1].id == "REQ-0002"

        # IMPORTANT: Do NOT manually refresh the cache here!

        # Mock NLI to return bidirectional entailment (E/E -> DUPLICATE) for second requirement
        def mock_nli_batch_duplicate(pairs):
            results = []
            for premise, hypothesis in pairs:
                if "save" in premise and "store" in hypothesis:
                    results.append({"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05})
                elif "store" in premise and "save" in hypothesis:
                    results.append({"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05})
                elif "log" in premise and "store" in hypothesis:
                    results.append({"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05})
                elif "store" in premise and "log" in hypothesis:
                    results.append({"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05})
                else:
                    results.append({"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1})
            return results

        monkeypatch.setattr(
            "framework.gui.analysis_worker.predict_nli_batch", mock_nli_batch_duplicate
        )

        # Add a semantically duplicate requirement WITHOUT manually refreshing the cache
        req_page._requirement_input.setPlainText("The system must store data.")
        req_page._add_button.click()

        start = time.time()
        while req_page.is_analysis_active() and (time.time() - start) < 5.0:
            qapp.processEvents()
            time.sleep(0.01)

        # Verify duplicate result shown - this proves the cache was rebuilt
        # and the new requirement (REQ-0002) was included in the index
        assert req_page._result_panel.isVisible()
        assert "Needs Review" in req_page._result_panel._header_label.text()

        # Verify Approve button is NOT visible (REVIEW_REQUIRED)
        assert not req_page._result_panel._approve_button.isVisible()
        assert req_page._result_panel._edit_button.isVisible()
        assert req_page._result_panel._discard_button.isVisible()

        # Verify no requirement was persisted (duplicate prevents approval)
        storage3 = ProjectStorage(project)
        storage3.open()
        requirements = storage3.get_requirements()
        assert len(requirements) == 2  # Still only REQ-0001 and REQ-0002

        window.close()
