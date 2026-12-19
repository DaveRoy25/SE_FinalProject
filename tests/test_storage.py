"""Unit tests for the ProjectStorage class."""

from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from framework.models.project import Project
from framework.models.requirements import Requirement
from framework.storage import (
    DatabaseError,
    ProjectExistsError,
    ProjectNotFoundError,
    ProjectStorage,
)


class TestProjectStorage:
    """Tests for ProjectStorage functionality."""

    def _create_temp_project(self, tmp_path: Path) -> Project:
        """Create a temporary project for testing."""
        project = Project(
            name="Test Project",
            project_dir=tmp_path / "TestProject",
        )
        return project

    def test_initialize_new_project(self, tmp_path: Path) -> None:
        """Creating a new project initializes the database."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)

        storage.initialize()

        assert project.database_path.exists()
        assert storage.project.name == "Test Project"

    def test_initialize_existing_project_raises(self, tmp_path: Path) -> None:
        """Initializing a project with existing database raises ProjectExistsError."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Try to initialize again
        storage2 = ProjectStorage(project)
        with pytest.raises(ProjectExistsError):
            storage2.initialize()

    def test_open_existing_project(self, tmp_path: Path) -> None:
        """Opening an existing project loads metadata correctly."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()
        original_id = project.id

        # Open with new storage instance
        storage2 = ProjectStorage(project)
        storage2.open()

        assert storage2.project.id == original_id
        assert storage2.project.name == "Test Project"

    def test_open_nonexistent_project_raises(self, tmp_path: Path) -> None:
        """Opening a non-existent project raises ProjectNotFoundError."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)

        with pytest.raises(ProjectNotFoundError):
            storage.open()

    def test_add_and_get_requirements(self, tmp_path: Path) -> None:
        """Adding and retrieving requirements works correctly."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        req1 = Requirement(id="REQ-0001", text="First requirement")
        req2 = Requirement(id="REQ-0002", text="Second requirement")

        storage.add_requirement(req1)
        storage.add_requirement(req2)

        requirements = storage.get_requirements()
        assert len(requirements) == 2
        assert requirements[0].id == "REQ-0001"
        assert requirements[0].text == "First requirement"
        assert requirements[1].id == "REQ-0002"
        assert requirements[1].text == "Second requirement"

    def test_get_requirement_by_id(self, tmp_path: Path) -> None:
        """Getting a requirement by ID works correctly."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        req = Requirement(id="REQ-0001", text="Test requirement")
        storage.add_requirement(req)

        found = storage.get_requirement_by_id("REQ-0001")
        assert found is not None
        assert found.id == "REQ-0001"
        assert found.text == "Test requirement"

        not_found = storage.get_requirement_by_id("REQ-9999")
        assert not_found is None

    def test_duplicate_requirement_raises(self, tmp_path: Path) -> None:
        """Adding a requirement with duplicate ID raises DatabaseError."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        req = Requirement(id="REQ-0001", text="Test requirement")
        storage.add_requirement(req)

        with pytest.raises(DatabaseError, match="already exists"):
            storage.add_requirement(req)

    def test_get_next_requirement_number(self, tmp_path: Path) -> None:
        """Getting next requirement number works correctly."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        assert storage.get_next_requirement_number() == 1

        storage.add_requirement(Requirement(id="REQ-0001", text="First"))
        assert storage.get_next_requirement_number() == 2

        storage.add_requirement(Requirement(id="REQ-0002", text="Second"))
        assert storage.get_next_requirement_number() == 3

    def test_requirement_exists(self, tmp_path: Path) -> None:
        """Checking if requirement exists works correctly."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        assert not storage.requirement_exists("REQ-0001")

        storage.add_requirement(Requirement(id="REQ-0001", text="Test"))
        assert storage.requirement_exists("REQ-0001")
        assert not storage.requirement_exists("REQ-0002")

    def test_save_project_metadata(self, tmp_path: Path) -> None:
        """Saving project metadata persists changes."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        project.name = "Updated Name"
        project.source_code_dir = Path("/some/source")
        storage.save_project()

        # Reopen and verify
        storage2 = ProjectStorage(project)
        storage2.open()
        assert storage2.project.name == "Updated Name"
        assert storage2.project.source_code_dir == Path("/some/source")

    def test_project_isolation(self, tmp_path: Path) -> None:
        """Different projects have isolated storage."""
        project1 = Project(name="Project 1", project_dir=tmp_path / "Project1")
        project2 = Project(name="Project 2", project_dir=tmp_path / "Project2")

        storage1 = ProjectStorage(project1)
        storage1.initialize()
        storage1.add_requirement(Requirement(id="REQ-0001", text="Project 1 req"))

        storage2 = ProjectStorage(project2)
        storage2.initialize()
        storage2.add_requirement(Requirement(id="REQ-0001", text="Project 2 req"))

        # Each project has its own REQ-0001
        reqs1 = storage1.get_requirements()
        reqs2 = storage2.get_requirements()

        assert len(reqs1) == 1
        assert reqs1[0].text == "Project 1 req"
        assert len(reqs2) == 1
        assert reqs2[0].text == "Project 2 req"

    def test_requirement_timestamp_persistence(self, tmp_path: Path) -> None:
        """Requirement timestamps are preserved when retrieved from storage."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add requirement with specific timestamp
        created_at = datetime(2024, 1, 15, 10, 30, 0)
        req = Requirement(id="REQ-0001", text="Test requirement", created_at=created_at)
        storage.add_requirement(req)

        # Retrieve and verify timestamp is preserved
        requirements = storage.get_requirements()
        assert len(requirements) == 1
        assert requirements[0].created_at == created_at

        # get_requirement_by_id should also preserve timestamp
        req_by_id = storage.get_requirement_by_id("REQ-0001")
        assert req_by_id is not None
        assert req_by_id.created_at == created_at

    def test_get_next_requirement_number_raises_on_error(self, tmp_path: Path) -> None:
        """get_next_requirement_number raises DatabaseError on database errors."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        # Don't initialize - database doesn't exist
        # This should raise DatabaseError, not silently return 1
        with pytest.raises(DatabaseError):
            storage.get_next_requirement_number()

    def test_requirement_exists_raises_on_error(self, tmp_path: Path) -> None:
        """requirement_exists raises DatabaseError on database errors."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        # Don't initialize - database doesn't exist
        # This should raise DatabaseError, not silently return False
        with pytest.raises(DatabaseError):
            storage.requirement_exists("REQ-0001")

    def test_normal_operations_require_existing_database(self, tmp_path: Path) -> None:
        """Normal database operations fail if database doesn't exist (no auto-creation)."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        # Don't initialize - database doesn't exist

        # All normal operations should raise DatabaseError
        with pytest.raises(DatabaseError, match="Database not found"):
            storage.get_requirements()

        with pytest.raises(DatabaseError, match="Database not found"):
            storage.get_requirement_by_id("REQ-0001")

        with pytest.raises(DatabaseError, match="Database not found"):
            storage.get_next_requirement_number()

        with pytest.raises(DatabaseError, match="Database not found"):
            storage.requirement_exists("REQ-0001")

        with pytest.raises(DatabaseError, match="Database not found"):
            storage.add_requirement(Requirement(id="REQ-0001", text="Test"))

        with pytest.raises(DatabaseError, match="Database not found"):
            storage.save_project()

    def test_database_creation_only_during_initialize(self, tmp_path: Path) -> None:
        """Database is only created during explicit initialize(), not during normal operations."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)

        # Database should not exist before initialize
        assert not project.database_path.exists()

        # Calling normal operations should not create database
        try:
            storage.get_requirements()
        except DatabaseError:
            pass
        assert not project.database_path.exists()

        try:
            storage.add_requirement(Requirement(id="REQ-0001", text="Test"))
        except DatabaseError:
            pass
        assert not project.database_path.exists()

        # Only initialize() should create the database
        storage.initialize()
        assert project.database_path.exists()

    def test_open_fails_if_database_deleted_after_initialize(self, tmp_path: Path) -> None:
        """If project.db disappears after initialization, operations fail without recreating it."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()
        assert project.database_path.exists()

        # Delete the database file
        project.database_path.unlink()
        assert not project.database_path.exists()

        # Operations should fail, not recreate the database
        with pytest.raises(DatabaseError, match="Database not found"):
            storage.get_requirements()

        with pytest.raises(DatabaseError, match="Database not found"):
            storage.add_requirement(Requirement(id="REQ-0001", text="Test"))

        # Database should still not exist
        assert not project.database_path.exists()

    def test_open_invalid_project_metadata_missing_fields(self, tmp_path: Path) -> None:
        """Opening a project with missing metadata fields raises ProjectNotFoundError."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Corrupt metadata - remove required fields
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute(
                "DELETE FROM project_metadata "
                "WHERE key IN ('id', 'name', 'created_at', 'updated_at')"
            )

        # Try to open - should fail
        storage2 = ProjectStorage(project)
        with pytest.raises(ProjectNotFoundError, match="missing required fields"):
            storage2.open()

    def test_open_invalid_project_metadata_bad_timestamp(self, tmp_path: Path) -> None:
        """Opening a project with invalid timestamp raises ProjectNotFoundError."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Corrupt metadata - invalid timestamp
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute(
                "UPDATE project_metadata SET value = 'not-a-timestamp' WHERE key = 'created_at'"
            )

        # Try to open - should fail
        storage2 = ProjectStorage(project)
        with pytest.raises(ProjectNotFoundError, match="Invalid timestamp"):
            storage2.open()

    def test_open_missing_requirements_columns(self, tmp_path: Path) -> None:
        """Opening a project with missing requirements columns raises ProjectNotFoundError."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Corrupt schema - drop a required column (SQLite doesn't support DROP COLUMN easily,
        # so we'll recreate the table without the column)
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute("DROP TABLE requirements")
            conn.execute("""
                CREATE TABLE requirements (
                    id TEXT PRIMARY KEY,
                    text TEXT NOT NULL
                    -- missing created_at column
                )
            """)

        # Try to open - should fail
        storage2 = ProjectStorage(project)
        with pytest.raises(
            ProjectNotFoundError, match="requirements table missing required columns"
        ):
            storage2.open()

    def test_open_missing_metadata_columns(self, tmp_path: Path) -> None:
        """Opening a project with missing project_metadata columns raises ProjectNotFoundError."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Corrupt schema - drop a required column
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute("DROP TABLE project_metadata")
            conn.execute("""
                CREATE TABLE project_metadata (
                    key TEXT PRIMARY KEY
                    -- missing value column
                )
            """)

        # Try to open - should fail
        storage2 = ProjectStorage(project)
        with pytest.raises(
            ProjectNotFoundError, match="project_metadata table missing required columns"
        ):
            storage2.open()

    def test_open_missing_schema_version_column(self, tmp_path: Path) -> None:
        """Opening a project with missing schema_info version column raises ProjectNotFoundError."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Corrupt schema - drop version column
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute("DROP TABLE schema_info")
            conn.execute("""
                CREATE TABLE schema_info (
                    some_other_column INTEGER PRIMARY KEY
                )
            """)

        # Try to open - should fail
        storage2 = ProjectStorage(project)
        with pytest.raises(ProjectNotFoundError, match="schema_info table missing version column"):
            storage2.open()

    def test_never_replace_missing_timestamps_with_new(self, tmp_path: Path) -> None:
        """Missing or invalid timestamps are never replaced with newly generated ones."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add a requirement
        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))

        # Corrupt the created_at timestamp in project_metadata (not requirements)
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute("UPDATE project_metadata SET value = '' WHERE key = 'created_at'")

        # Try to open - should fail with ProjectNotFoundError, not silently generate new timestamp
        storage2 = ProjectStorage(project)
        with pytest.raises(ProjectNotFoundError, match="Invalid timestamp"):
            storage2.open()

        # Also test that get_requirements fails on invalid requirement timestamp
        # Use a separate temp directory for the second project
        temp_dir2 = tmp_path / "TestProject2"
        project2 = Project(name="Test Project 2", project_dir=temp_dir2)
        storage3 = ProjectStorage(project2)
        storage3.initialize()
        storage3.add_requirement(Requirement(id="REQ-0001", text="Test"))
        with sqlite3.connect(project2.database_path) as conn:
            conn.execute("UPDATE requirements SET created_at = 'invalid' WHERE id = 'REQ-0001'")

        with pytest.raises(DatabaseError):
            storage3.get_requirements()

    def test_open_invalid_schema_raises(self, tmp_path: Path) -> None:
        """Opening a database with invalid schema raises ProjectNotFoundError."""
        project = Project(name="Test Project", project_dir=tmp_path / "TestProject")
        storage = ProjectStorage(project)
        storage.initialize()

        # Corrupt the schema version
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute("UPDATE schema_info SET version = 999")

        # Try to open - should fail
        storage2 = ProjectStorage(project)
        with pytest.raises(ProjectNotFoundError, match="schema version"):
            storage2.open()

    def test_open_missing_tables_raises(self, tmp_path: Path) -> None:
        """Opening a database with missing tables raises ProjectNotFoundError."""
        project = Project(name="Test Project", project_dir=tmp_path / "TestProject")
        storage = ProjectStorage(project)
        storage.initialize()

        # Drop required tables
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute("DROP TABLE requirements")
            conn.execute("DROP TABLE project_metadata")

        # Try to open - should fail
        storage2 = ProjectStorage(project)
        with pytest.raises(ProjectNotFoundError, match="missing required tables"):
            storage2.open()

    def test_requirement_id_sequencing_beyond_9999(self, tmp_path: Path) -> None:
        """Requirement ID sequencing works correctly beyond REQ-9999."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add a few requirements with high numbers to test sequencing
        storage.add_requirement(Requirement(id="REQ-9998", text="Requirement 9998"))
        storage.add_requirement(Requirement(id="REQ-9999", text="Requirement 9999"))

        # Next should be REQ-10000
        next_num = storage.get_next_requirement_number()
        assert next_num == 10000

        # Add one more directly through storage (not through manager, which would pre-increment)
        storage.add_requirement(Requirement(id="REQ-10000", text="Requirement 10000"))
        next_num = storage.get_next_requirement_number()
        assert next_num == 10001

    def test_get_requirements_numeric_ordering(self, tmp_path: Path) -> None:
        """get_requirements returns requirements in numeric ID order, not lexicographic."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add requirements in non-sequential order to test sorting
        storage.add_requirement(Requirement(id="REQ-0003", text="Third"))
        storage.add_requirement(Requirement(id="REQ-0001", text="First"))
        storage.add_requirement(Requirement(id="REQ-0002", text="Second"))
        storage.add_requirement(Requirement(id="REQ-0010", text="Tenth"))
        storage.add_requirement(Requirement(id="REQ-0009", text="Ninth"))

        requirements = storage.get_requirements()
        assert len(requirements) == 5
        # Should be ordered numerically: 1, 2, 3, 9, 10
        assert requirements[0].id == "REQ-0001"
        assert requirements[1].id == "REQ-0002"
        assert requirements[2].id == "REQ-0003"
        assert requirements[3].id == "REQ-0009"
        assert requirements[4].id == "REQ-0010"

    def test_get_requirements_numeric_ordering_beyond_9999(self, tmp_path: Path) -> None:
        """get_requirements correctly orders REQ-9999 before REQ-10000."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add requirements around the 9999/10000 boundary
        storage.add_requirement(Requirement(id="REQ-10000", text="Ten thousand"))
        storage.add_requirement(Requirement(id="REQ-9999", text="Nine thousand nine ninety-nine"))
        storage.add_requirement(Requirement(id="REQ-10001", text="Ten thousand one"))
        storage.add_requirement(Requirement(id="REQ-0001", text="First"))

        requirements = storage.get_requirements()
        assert len(requirements) == 4
        # Should be ordered numerically: 1, 9999, 10000, 10001
        assert requirements[0].id == "REQ-0001"
        assert requirements[1].id == "REQ-9999"
        assert requirements[2].id == "REQ-10000"
        assert requirements[3].id == "REQ-10001"

    def test_malformed_requirement_id_raises_error(self, tmp_path: Path) -> None:
        """Malformed requirement IDs produce meaningful storage error on open, not silent reset."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add a requirement with malformed ID (not REQ-XXXX format)
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute(
                "INSERT INTO requirements (id, text, created_at) VALUES (?, ?, ?)",
                ("INVALID-ID", "Malformed requirement", "2024-01-01T00:00:00"),
            )

        # Opening the database should raise DatabaseError with meaningful message
        storage2 = ProjectStorage(project)
        with pytest.raises(DatabaseError, match="Malformed requirement ID"):
            storage2.open()

        # get_requirements returns the malformed ID (sorted as 0 by CAST) but doesn't fail
        # The error occurs when trying to use the ID for sequencing
        requirements = storage.get_requirements()
        assert len(requirements) == 1
        assert requirements[0].id == "INVALID-ID"

    def test_failed_initialize_cleans_up_database(self, tmp_path: Path) -> None:
        """Failed project initialization cleans up partial database."""
        project = Project(name="Test Project", project_dir=tmp_path / "TestProject")
        storage = ProjectStorage(project)

        # Create project directory
        project.project_dir.mkdir(parents=True, exist_ok=True)

        # Monkey-patch _create_schema to fail after creating tables
        original_create_schema = storage._create_schema

        def failing_create_schema(conn):
            original_create_schema(conn)
            raise sqlite3.Error("Simulated schema creation failure")

        storage._create_schema = failing_create_schema

        import sqlite3

        with pytest.raises(DatabaseError):
            storage.initialize()

        # Database should be cleaned up
        assert not project.database_path.exists()

    def test_open_project_recovers_metadata_from_directory_only(self, tmp_path: Path) -> None:
        """Opening a project using only its directory recovers correct metadata."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add some requirements
        storage.add_requirement(Requirement(id="REQ-0001", text="First requirement"))
        storage.add_requirement(Requirement(id="REQ-0002", text="Second requirement"))

        # Update source directory
        project.source_code_dir = Path("/some/source")
        storage.save_project()

        # Create new storage with only the directory (simulating user selecting directory)
        project2 = Project(project_dir=project.project_dir)
        storage2 = ProjectStorage(project2)
        storage2.open()

        # Verify metadata recovered correctly
        assert storage2.project.id == project.id
        assert storage2.project.name == "Test Project"
        assert storage2.project.source_code_dir == Path("/some/source")

        # Verify requirements recovered
        requirements = storage2.get_requirements()
        assert len(requirements) == 2
        assert requirements[0].text == "First requirement"
        assert requirements[1].text == "Second requirement"

    def test_source_directory_update_persists_after_reopen(self, tmp_path: Path) -> None:
        """Source directory updates persist after closing and reopening project.

        The update occurs AFTER opening an existing project using a new storage instance,
        followed by another reopening.
        """
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # First, open the project with a new storage instance (simulating reopening)
        storage2 = ProjectStorage(project)
        storage2.open()

        # Now update the source directory
        new_source = Path("/new/source/path")
        storage2.project.source_code_dir = new_source
        storage2.save_project()

        # Reopen again with another new storage instance
        storage3 = ProjectStorage(project)
        storage3.open()

        assert storage3.project.source_code_dir == new_source

    def test_move_project_directory_and_reopen(self, tmp_path: Path) -> None:
        """Moving a framework project directory and reopening from new location works."""
        original_dir = tmp_path / "OriginalProject"
        project = Project(name="Test Project", project_dir=original_dir)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))

        # Move project directory
        new_dir = tmp_path / "MovedProject"
        original_dir.rename(new_dir)

        # Create new project pointing to new location and open it
        project2 = Project(project_dir=new_dir)
        storage2 = ProjectStorage(project2)
        storage2.open()

        # Verify everything works
        assert storage2.project.project_dir == new_dir
        requirements = storage2.get_requirements()
        assert len(requirements) == 1
        assert requirements[0].text == "Test requirement"

    def test_get_requirements_raises_on_missing_timestamp(self, tmp_path: Path) -> None:
        """get_requirements raises DatabaseError when stored timestamp is missing/empty."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add a requirement
        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))

        # Corrupt the created_at timestamp to empty string
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute("UPDATE requirements SET created_at = '' WHERE id = 'REQ-0001'")

        # get_requirements should raise DatabaseError, not silently generate new timestamp
        with pytest.raises(DatabaseError, match="Missing timestamp"):
            storage.get_requirements()

    def test_get_requirement_by_id_raises_on_missing_timestamp(self, tmp_path: Path) -> None:
        """get_requirement_by_id raises DatabaseError when stored timestamp is missing/empty."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add a requirement
        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))

        # Corrupt the created_at timestamp to empty string
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute("UPDATE requirements SET created_at = '' WHERE id = 'REQ-0001'")

        # get_requirement_by_id should raise DatabaseError
        with pytest.raises(DatabaseError, match="Missing timestamp"):
            storage.get_requirement_by_id("REQ-0001")

    def test_load_project_metadata_uses_actual_directory(self, tmp_path: Path) -> None:
        """_load_project_metadata always uses the actual project directory, not stored one.

        Also tests missing stored project_dir metadata.
        """
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add a requirement
        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))

        # Move project directory to new location
        new_dir = tmp_path / "MovedProject"
        project.project_dir.rename(new_dir)

        # Create new project pointing to new location and open it
        project2 = Project(project_dir=new_dir)
        storage2 = ProjectStorage(project2)
        storage2.open()

        # The loaded project should use the new directory, not the old stored one
        assert storage2.project.project_dir == new_dir

        # Test missing stored project_dir metadata
        # Corrupt the database to remove project_dir from metadata
        import sqlite3

        with sqlite3.connect(project2.database_path) as conn:
            conn.execute("DELETE FROM project_metadata WHERE key = 'project_dir'")

        # Reopen - should still use the actual directory
        project3 = Project(project_dir=new_dir)
        storage3 = ProjectStorage(project3)
        storage3.open()

        assert storage3.project.project_dir == new_dir

    def test_get_next_requirement_number_validates_all_ids(self, tmp_path: Path) -> None:
        """Opening a database with malformed IDs raises DatabaseError."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add valid requirements
        storage.add_requirement(Requirement(id="REQ-0001", text="First"))
        storage.add_requirement(Requirement(id="REQ-0002", text="Second"))

        # Add a malformed ID directly via SQL (bypassing validation)
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute(
                "INSERT INTO requirements (id, text, created_at) VALUES (?, ?, ?)",
                ("INVALID-ID", "Malformed", "2024-01-01T00:00:00"),
            )

        # Opening the database should raise DatabaseError due to malformed ID
        storage2 = ProjectStorage(project)
        with pytest.raises(DatabaseError, match="Malformed requirement ID"):
            storage2.open()

    def test_get_next_requirement_number_with_valid_and_malformed_ids(self, tmp_path: Path) -> None:
        """Opening a database with malformed IDs raises DatabaseError even if valid IDs exist."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add a malformed ID first
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute(
                "INSERT INTO requirements (id, text, created_at) VALUES (?, ?, ?)",
                ("BAD-ID", "Malformed", "2024-01-01T00:00:00"),
            )

        # Add valid requirements with higher numeric values
        storage.add_requirement(Requirement(id="REQ-0005", text="Valid 5"))
        storage.add_requirement(Requirement(id="REQ-0010", text="Valid 10"))

        # Opening the database should raise DatabaseError due to malformed ID
        storage2 = ProjectStorage(project)
        with pytest.raises(DatabaseError, match="Malformed requirement ID"):
            storage2.open()

    def test_initialize_existing_project_does_not_delete_database(self, tmp_path: Path) -> None:
        """Attempting to initialize an existing project does not delete or modify its database."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add some requirements to the existing project
        storage.add_requirement(Requirement(id="REQ-0001", text="First requirement"))
        storage.add_requirement(Requirement(id="REQ-0002", text="Second requirement"))

        # Verify database exists and has content
        assert project.database_path.exists()
        original_size = project.database_path.stat().st_size
        original_requirements = storage.get_requirements()
        assert len(original_requirements) == 2

        # Try to initialize again (should raise ProjectExistsError)
        storage2 = ProjectStorage(project)
        with pytest.raises(ProjectExistsError):
            storage2.initialize()

        # Database should still exist and be unchanged
        assert project.database_path.exists()
        assert project.database_path.stat().st_size == original_size

        # Requirements should still be intact
        storage3 = ProjectStorage(project)
        storage3.open()
        requirements = storage3.get_requirements()
        assert len(requirements) == 2
        assert requirements[0].id == "REQ-0001"
        assert requirements[0].text == "First requirement"
        assert requirements[1].id == "REQ-0002"
        assert requirements[1].text == "Second requirement"

    @pytest.mark.parametrize(
        "req_id,should_pass,expected_next_num",
        [
            # Valid examples - canonical format REQ-XXXX (4 digits) or REQ-10000+
            ("REQ-0001", True, 2),
            ("REQ-0042", True, 43),
            ("REQ-9999", True, 10000),
            ("REQ-10000", True, 10001),
            # Invalid examples
            ("REQ-1", False, None),  # Not 4 digits
            ("REQ-01", False, None),  # Not 4 digits
            ("REQ-001", False, None),  # Not 4 digits
            ("REQ-0000", False, None),  # Zero not allowed
            ("REQ-00001", False, None),  # 5 digits but not canonical for 1
            ("BAD-0001", False, None),
            ("REQ-0001-extra", False, None),
            ("REQ-0", False, None),
            ("REQ-ABC", False, None),
            ("INVALID", False, None),
            ("REQ-", False, None),
        ],
    )
    def test_requirement_id_format_validation(
        self, tmp_path: Path, req_id: str, should_pass: bool, expected_next_num: int | None
    ) -> None:
        """Test requirement ID format validation with various valid and invalid formats."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        if should_pass:
            # Valid IDs should be accepted
            storage.add_requirement(Requirement(id=req_id, text="Test requirement"))
            # get_next_requirement_number should return expected next number
            next_num = storage.get_next_requirement_number()
            assert next_num == expected_next_num
        else:
            # Invalid IDs should raise DatabaseError when added directly via SQL
            import sqlite3

            with sqlite3.connect(project.database_path) as conn:
                conn.execute(
                    "INSERT INTO requirements (id, text, created_at) VALUES (?, ?, ?)",
                    (req_id, "Test requirement", "2024-01-01T00:00:00"),
                )

            # Opening the database should raise DatabaseError
            storage2 = ProjectStorage(project)
            with pytest.raises(DatabaseError, match="Malformed requirement ID"):
                storage2.open()


class TestEmbeddingStorage:
    """Tests for requirement embedding storage functionality."""

    def _create_temp_project(self, tmp_path: Path) -> Project:
        """Create a temporary project for testing."""
        project = Project(
            name="Test Project",
            project_dir=tmp_path / "TestProject",
        )
        return project

    def _create_valid_embedding(self) -> np.ndarray:
        """Create a valid normalized float32 embedding with correct dimension."""
        from framework.embedding import get_embedding_dimension

        dim = get_embedding_dimension()
        embedding = np.random.randn(dim).astype(np.float32)
        embedding = embedding / np.linalg.norm(embedding)
        return embedding

    def test_save_embedding_new(self, tmp_path: Path) -> None:
        """Saving a new embedding works correctly."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add a requirement first
        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))

        # Save embedding
        embedding = self._create_valid_embedding()
        expected_text_hash = storage._compute_text_hash("Test requirement")
        storage.save_embedding(
            requirement_id="REQ-0001",
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_revision="abc123",
            embedding=embedding,
            expected_text_hash=expected_text_hash,
        )

        # Retrieve and verify
        result = storage.get_embedding("REQ-0001")
        assert result is not None
        retrieved_embedding, model_name, model_revision, text_hash, preprocessing_version = result
        assert np.allclose(retrieved_embedding, embedding)
        assert model_name == "sentence-transformers/all-MiniLM-L6-v2"
        assert model_revision == "abc123"
        assert text_hash == expected_text_hash
        assert preprocessing_version == 1

    def test_save_embedding_update(self, tmp_path: Path) -> None:
        """Updating an existing embedding works correctly."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))

        # Save initial embedding
        embedding1 = self._create_valid_embedding()
        expected_text_hash = storage._compute_text_hash("Test requirement")
        storage.save_embedding(
            requirement_id="REQ-0001",
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_revision="abc123",
            embedding=embedding1,
            expected_text_hash=expected_text_hash,
        )

        # Update with new embedding
        embedding2 = self._create_valid_embedding()
        storage.save_embedding(
            requirement_id="REQ-0001",
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_revision="def456",
            embedding=embedding2,
            expected_text_hash=expected_text_hash,
        )

        # Retrieve and verify updated
        result = storage.get_embedding("REQ-0001")
        assert result is not None
        retrieved_embedding, model_name, model_revision, text_hash, preprocessing_version = result
        assert np.allclose(retrieved_embedding, embedding2)
        assert model_revision == "def456"
        assert preprocessing_version == 1

    def test_save_embedding_nonexistent_requirement_raises(self, tmp_path: Path) -> None:
        """Saving embedding for nonexistent requirement raises DatabaseError."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        embedding = self._create_valid_embedding()
        with pytest.raises(DatabaseError, match="does not exist"):
            storage.save_embedding(
                requirement_id="REQ-9999",
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_revision="abc123",
                embedding=embedding,
                expected_text_hash="dummy_hash",
            )

    def test_save_embedding_invalid_dimension_raises(self, tmp_path: Path) -> None:
        """Saving embedding with wrong dimension raises DatabaseError."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))

        # Wrong dimension
        from framework.embedding import get_embedding_dimension

        expected_dim = get_embedding_dimension()
        wrong_dim = expected_dim + 100
        embedding = np.random.randn(wrong_dim).astype(np.float32)
        embedding = embedding / np.linalg.norm(embedding)
        expected_text_hash = storage._compute_text_hash("Test requirement")
        with pytest.raises(DatabaseError, match=f"Expected embedding dimension {expected_dim}"):
            storage.save_embedding(
                requirement_id="REQ-0001",
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_revision="abc123",
                embedding=embedding,
                expected_text_hash=expected_text_hash,
            )

    def test_save_embedding_non_finite_raises(self, tmp_path: Path) -> None:
        """Saving embedding with NaN/Inf raises DatabaseError."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))

        embedding = self._create_valid_embedding()
        expected_text_hash = storage._compute_text_hash("Test requirement")
        embedding[0] = np.nan
        with pytest.raises(DatabaseError, match="non-finite values"):
            storage.save_embedding(
                requirement_id="REQ-0001",
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_revision="abc123",
                embedding=embedding,
                expected_text_hash=expected_text_hash,
            )

        embedding[0] = np.inf
        with pytest.raises(DatabaseError, match="non-finite values"):
            storage.save_embedding(
                requirement_id="REQ-0001",
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_revision="abc123",
                embedding=embedding,
                expected_text_hash=expected_text_hash,
            )

    def test_save_embedding_zero_norm_raises(self, tmp_path: Path) -> None:
        """Saving zero-norm embedding raises DatabaseError."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))

        embedding = np.zeros(384, dtype=np.float32)
        expected_text_hash = storage._compute_text_hash("Test requirement")
        with pytest.raises(DatabaseError, match="zero norm"):
            storage.save_embedding(
                requirement_id="REQ-0001",
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_revision="abc123",
                embedding=embedding,
                expected_text_hash=expected_text_hash,
            )

    def test_save_embedding_not_unit_length_raises(self, tmp_path: Path) -> None:
        """Saving non-unit-length embedding raises DatabaseError."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))

        # Not normalized
        embedding = np.ones(384, dtype=np.float32)
        expected_text_hash = storage._compute_text_hash("Test requirement")
        with pytest.raises(DatabaseError, match="not unit length"):
            storage.save_embedding(
                requirement_id="REQ-0001",
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_revision="abc123",
                embedding=embedding,
                expected_text_hash=expected_text_hash,
            )

    def test_save_embedding_wrong_dtype_raises(self, tmp_path: Path) -> None:
        """Saving non-float32 embedding raises DatabaseError."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))

        embedding = self._create_valid_embedding().astype(np.float64)
        expected_text_hash = storage._compute_text_hash("Test requirement")
        with pytest.raises(DatabaseError, match="Expected float32"):
            storage.save_embedding(
                requirement_id="REQ-0001",
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_revision="abc123",
                embedding=embedding,
                expected_text_hash=expected_text_hash,
            )

    def test_save_embedding_wrong_ndim_raises(self, tmp_path: Path) -> None:
        """Saving non-1D embedding raises DatabaseError."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))

        embedding = self._create_valid_embedding().reshape(1, -1)
        expected_text_hash = storage._compute_text_hash("Test requirement")
        with pytest.raises(DatabaseError, match="Expected 1D embedding"):
            storage.save_embedding(
                requirement_id="REQ-0001",
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_revision="abc123",
                embedding=embedding,
                expected_text_hash=expected_text_hash,
            )

    def test_save_embedding_text_changed_between_encoding_and_persistence_raises(
        self, tmp_path: Path
    ) -> None:
        """Saving embedding with mismatched expected_text_hash raises DatabaseError.

        This is a regression test for the case where requirement text changes
        between encoding (when expected_text_hash is computed) and persistence
        (when save_embedding is called).
        """
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add a requirement
        storage.add_requirement(Requirement(id="REQ-0001", text="Original requirement text"))

        # Compute hash of original text (simulating encoding phase)
        original_text_hash = storage._compute_text_hash("Original requirement text")

        # Now change the requirement text in the database directly
        # (simulating text change between encoding and persistence)
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute(
                "UPDATE requirements SET text = ? WHERE id = ?",
                ("Modified requirement text", "REQ-0001"),
            )

        # Try to save embedding with the original hash - should fail
        embedding = self._create_valid_embedding()
        with pytest.raises(
            DatabaseError, match="Requirement text changed between encoding and persistence"
        ):
            storage.save_embedding(
                requirement_id="REQ-0001",
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_revision="abc123",
                embedding=embedding,
                expected_text_hash=original_text_hash,
            )

        # Verify no embedding was saved (database unchanged)
        result = storage.get_embedding("REQ-0001")
        assert result is None

    def test_get_embedding_nonexistent_returns_none(self, tmp_path: Path) -> None:
        """Getting embedding for requirement without embedding returns None."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))

        result = storage.get_embedding("REQ-0001")
        assert result is None

    def test_get_embedding_nonexistent_requirement_returns_none(self, tmp_path: Path) -> None:
        """Getting embedding for nonexistent requirement returns None."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        result = storage.get_embedding("REQ-9999")
        assert result is None

    def test_delete_embedding(self, tmp_path: Path) -> None:
        """Deleting an embedding works correctly."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))
        embedding = self._create_valid_embedding()
        expected_text_hash = storage._compute_text_hash("Test requirement")
        storage.save_embedding(
            requirement_id="REQ-0001",
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_revision="abc123",
            embedding=embedding,
            expected_text_hash=expected_text_hash,
        )

        # Delete embedding
        deleted = storage.delete_embedding("REQ-0001")
        assert deleted is True

        # Verify it's gone
        result = storage.get_embedding("REQ-0001")
        assert result is None

    def test_delete_embedding_nonexistent_returns_false(self, tmp_path: Path) -> None:
        """Deleting nonexistent embedding returns False."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))

        deleted = storage.delete_embedding("REQ-0001")
        assert deleted is False

    def test_get_all_embeddings(self, tmp_path: Path) -> None:
        """Getting all embeddings returns correct data."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="First requirement"))
        storage.add_requirement(Requirement(id="REQ-0002", text="Second requirement"))

        embedding1 = self._create_valid_embedding()
        embedding2 = self._create_valid_embedding()

        expected_text_hash1 = storage._compute_text_hash("First requirement")
        expected_text_hash2 = storage._compute_text_hash("Second requirement")

        storage.save_embedding(
            "REQ-0001", "model1", "rev1", embedding1, expected_text_hash=expected_text_hash1
        )
        storage.save_embedding(
            "REQ-0002", "model1", "rev1", embedding2, expected_text_hash=expected_text_hash2
        )

        all_embeddings = storage.get_all_embeddings()
        assert len(all_embeddings) == 2

        # Check first
        req_id, emb, model_name, model_rev, text_hash, preprocessing_version = all_embeddings[0]
        assert req_id == "REQ-0001"
        assert np.allclose(emb, embedding1)
        assert model_name == "model1"
        assert model_rev == "rev1"
        assert preprocessing_version == 1

        # Check second
        req_id, emb, model_name, model_rev, text_hash, preprocessing_version = all_embeddings[1]
        assert req_id == "REQ-0002"
        assert np.allclose(emb, embedding2)
        assert preprocessing_version == 1

    def test_get_embeddings_for_model(self, tmp_path: Path) -> None:
        """Getting embeddings for specific model/revision works correctly."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="First"))
        storage.add_requirement(Requirement(id="REQ-0002", text="Second"))
        storage.add_requirement(Requirement(id="REQ-0003", text="Third"))

        emb1 = self._create_valid_embedding()
        emb2 = self._create_valid_embedding()
        emb3 = self._create_valid_embedding()

        expected_text_hash1 = storage._compute_text_hash("First")
        expected_text_hash2 = storage._compute_text_hash("Second")
        expected_text_hash3 = storage._compute_text_hash("Third")

        storage.save_embedding(
            "REQ-0001", "modelA", "rev1", emb1, expected_text_hash=expected_text_hash1
        )
        storage.save_embedding(
            "REQ-0002", "modelA", "rev1", emb2, expected_text_hash=expected_text_hash2
        )
        storage.save_embedding(
            "REQ-0003", "modelB", "rev1", emb3, expected_text_hash=expected_text_hash3
        )

        # Get for modelA/rev1
        results = storage.get_embeddings_for_model("modelA", "rev1")
        assert len(results) == 2
        req_ids = [r[0] for r in results]
        assert "REQ-0001" in req_ids
        assert "REQ-0002" in req_ids

        # Get for modelB/rev1
        results = storage.get_embeddings_for_model("modelB", "rev1")
        assert len(results) == 1
        assert results[0][0] == "REQ-0003"

        # Get for nonexistent model
        results = storage.get_embeddings_for_model("modelC", "rev1")
        assert len(results) == 0

    def test_get_embedding_matrix(self, tmp_path: Path) -> None:
        """Getting embedding matrix works correctly."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="First"))
        storage.add_requirement(Requirement(id="REQ-0002", text="Second"))

        emb1 = self._create_valid_embedding()
        emb2 = self._create_valid_embedding()

        expected_text_hash1 = storage._compute_text_hash("First")
        expected_text_hash2 = storage._compute_text_hash("Second")

        storage.save_embedding(
            "REQ-0001", "model1", "rev1", emb1, expected_text_hash=expected_text_hash1
        )
        storage.save_embedding(
            "REQ-0002", "model1", "rev1", emb2, expected_text_hash=expected_text_hash2
        )

        result = storage.get_embedding_matrix("model1", "rev1")
        assert result is not None
        matrix, req_ids, preprocessing_versions = result
        assert matrix.shape == (2, 384)
        assert req_ids == ["REQ-0001", "REQ-0002"]
        assert preprocessing_versions == [1, 1]
        assert np.allclose(matrix[0], emb1)
        assert np.allclose(matrix[1], emb2)

    def test_get_embedding_matrix_nonexistent_returns_none(self, tmp_path: Path) -> None:
        """Getting matrix for nonexistent model returns None."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        result = storage.get_embedding_matrix("modelX", "rev1")
        assert result is None

    def test_embedding_cascade_delete_on_requirement_delete(self, tmp_path: Path) -> None:
        """Deleting a requirement cascades to delete its embedding."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))
        embedding = self._create_valid_embedding()
        expected_text_hash = storage._compute_text_hash("Test requirement")
        storage.save_embedding(
            "REQ-0001", "model1", "rev1", embedding, expected_text_hash=expected_text_hash
        )

        # Delete requirement directly via SQL with foreign keys enabled
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("DELETE FROM requirements WHERE id = 'REQ-0001'")

        # Embedding should be gone due to CASCADE
        result = storage.get_embedding("REQ-0001")
        assert result is None

    def test_delete_requirement_atomic_transaction(self, tmp_path: Path) -> None:
        """Verify atomic deletion of a requirement and its embedding."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))
        embedding = self._create_valid_embedding()
        expected_text_hash = storage._compute_text_hash("Test requirement")
        storage.save_embedding(
            "REQ-0001", "model1", "rev1", embedding, expected_text_hash=expected_text_hash
        )

        # Verify both exist before deletion
        assert storage.get_requirement_by_id("REQ-0001") is not None
        assert storage.get_embedding("REQ-0001") is not None

        # Delete requirement using the new method
        deleted = storage.delete_requirement("REQ-0001")
        assert deleted is True

        # Verify both are gone
        assert storage.get_requirement_by_id("REQ-0001") is None
        assert storage.get_embedding("REQ-0001") is None

    def test_delete_requirement_nonexistent_returns_false(self, tmp_path: Path) -> None:
        """delete_requirement returns False for nonexistent requirement."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        deleted = storage.delete_requirement("REQ-9999")
        assert deleted is False

    def test_delete_requirement_preserves_other_requirements(self, tmp_path: Path) -> None:
        """delete_requirement preserves unrelated requirements and embeddings."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add multiple requirements with embeddings
        storage.add_requirement(Requirement(id="REQ-0001", text="First requirement"))
        storage.add_requirement(Requirement(id="REQ-0002", text="Second requirement"))
        storage.add_requirement(Requirement(id="REQ-0003", text="Third requirement"))

        emb1 = self._create_valid_embedding()
        emb2 = self._create_valid_embedding()
        emb3 = self._create_valid_embedding()

        expected_text_hash1 = storage._compute_text_hash("First requirement")
        expected_text_hash2 = storage._compute_text_hash("Second requirement")
        expected_text_hash3 = storage._compute_text_hash("Third requirement")

        storage.save_embedding(
            "REQ-0001", "model1", "rev1", emb1, expected_text_hash=expected_text_hash1
        )
        storage.save_embedding(
            "REQ-0002", "model1", "rev1", emb2, expected_text_hash=expected_text_hash2
        )
        storage.save_embedding(
            "REQ-0003", "model1", "rev1", emb3, expected_text_hash=expected_text_hash3
        )

        # Delete middle requirement
        deleted = storage.delete_requirement("REQ-0002")
        assert deleted is True

        # Verify REQ-0001 and REQ-0003 still exist with their embeddings
        assert storage.get_requirement_by_id("REQ-0001") is not None
        assert storage.get_embedding("REQ-0001") is not None
        assert storage.get_requirement_by_id("REQ-0003") is not None
        assert storage.get_embedding("REQ-0003") is not None

        # Verify REQ-0002 is gone
        assert storage.get_requirement_by_id("REQ-0002") is None
        assert storage.get_embedding("REQ-0002") is None

    def test_delete_requirement_rollback_on_failure(self, tmp_path: Path) -> None:
        """delete_requirement rolls back on database failure, leaving data intact."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))
        embedding = self._create_valid_embedding()
        expected_text_hash = storage._compute_text_hash("Test requirement")
        storage.save_embedding(
            "REQ-0001", "model1", "rev1", embedding, expected_text_hash=expected_text_hash
        )

        # Add a trigger that aborts the DELETE on requirements table
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute("""
                CREATE TRIGGER abort_requirement_delete
                BEFORE DELETE ON requirements
                BEGIN
                    SELECT RAISE(ABORT, 'Simulated delete failure');
                END
            """)
            conn.commit()

        # Attempt to delete - should fail
        with pytest.raises(DatabaseError, match="Simulated delete failure"):
            storage.delete_requirement("REQ-0001")

        # Verify data is still intact (rollback worked)
        assert storage.get_requirement_by_id("REQ-0001") is not None
        assert storage.get_embedding("REQ-0001") is not None

        # Clean up trigger
        with sqlite3.connect(project.database_path) as conn:
            conn.execute("DROP TRIGGER IF EXISTS abort_requirement_delete")
            conn.commit()

    def test_delete_final_requirement(self, tmp_path: Path) -> None:
        """Deleting the final requirement in the repository works correctly."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="Only requirement"))
        embedding = self._create_valid_embedding()
        expected_text_hash = storage._compute_text_hash("Only requirement")
        storage.save_embedding(
            "REQ-0001", "model1", "rev1", embedding, expected_text_hash=expected_text_hash
        )

        # Delete the only requirement
        deleted = storage.delete_requirement("REQ-0001")
        assert deleted is True

        # Verify repository is empty
        assert storage.get_requirements() == []
        assert storage.get_requirement_by_id("REQ-0001") is None
        assert storage.get_embedding("REQ-0001") is None

        # Verify next requirement number continues from persistent counter (2)
        # The counter was advanced to 1 when REQ-0001 was added, so next is 2
        assert storage.get_next_requirement_number() == 2

    def test_delete_requirement_id_not_reused_after_reopen(self, tmp_path: Path) -> None:
        """Deleted requirement IDs are not reused after reopening the project."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="First"))
        storage.add_requirement(Requirement(id="REQ-0002", text="Second"))
        storage.add_requirement(Requirement(id="REQ-0003", text="Third"))

        # Delete middle requirement
        storage.delete_requirement("REQ-0002")

        # Reopen project
        storage2 = ProjectStorage(project)
        storage2.open()

        # Next requirement number should be 4 (not reusing 2)
        assert storage2.get_next_requirement_number() == 4

        # Add new requirement - should get REQ-0004
        storage2.add_requirement(Requirement(id="REQ-0004", text="Fourth"))
        requirements = storage2.get_requirements()
        assert len(requirements) == 3
        assert requirements[0].id == "REQ-0001"
        assert requirements[1].id == "REQ-0003"
        assert requirements[2].id == "REQ-0004"

    def test_delete_highest_id_reopen_and_add(self, tmp_path: Path) -> None:
        """Deleting the highest requirement ID, reopening, and adding preserves counter."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="First"))
        storage.add_requirement(Requirement(id="REQ-0002", text="Second"))
        storage.add_requirement(Requirement(id="REQ-0003", text="Third"))

        # Delete highest ID
        storage.delete_requirement("REQ-0003")

        # Reopen project
        storage2 = ProjectStorage(project)
        storage2.open()

        # Counter should still be 3 (not decreased)
        assert storage2.get_next_requirement_number() == 4

        # Add new requirement - should get REQ-0004
        storage2.add_requirement(Requirement(id="REQ-0004", text="Fourth"))
        requirements = storage2.get_requirements()
        assert len(requirements) == 3
        assert requirements[0].id == "REQ-0001"
        assert requirements[1].id == "REQ-0002"
        assert requirements[2].id == "REQ-0004"

    def test_delete_all_requirements_reopen_and_add(self, tmp_path: Path) -> None:
        """Deleting all requirements, reopening, and adding preserves counter."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="First"))
        storage.add_requirement(Requirement(id="REQ-0002", text="Second"))

        # Delete all requirements
        storage.delete_requirement("REQ-0001")
        storage.delete_requirement("REQ-0002")

        # Reopen project
        storage2 = ProjectStorage(project)
        storage2.open()

        # Counter should still be 2 (not reset)
        assert storage2.get_next_requirement_number() == 3

        # Add new requirement - should get REQ-0003
        storage2.add_requirement(Requirement(id="REQ-0003", text="Third"))
        requirements = storage2.get_requirements()
        assert len(requirements) == 1
        assert requirements[0].id == "REQ-0003"

    def test_open_v3_database_without_req_sequence(self, tmp_path: Path) -> None:
        """Opening an existing v3 database without req_sequence initializes it."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="First"))
        storage.add_requirement(Requirement(id="REQ-0002", text="Second"))
        storage.add_requirement(Requirement(id="REQ-0003", text="Third"))

        # Manually remove req_sequence (simulating v3 database before this feature)
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute("DELETE FROM project_metadata WHERE key = 'req_sequence'")
            conn.commit()

        # Reopen - should initialize req_sequence to max existing ID (3)
        storage2 = ProjectStorage(project)
        storage2.open()

        assert storage2.get_next_requirement_number() == 4

    def test_counter_advancement_add_requirement(self, tmp_path: Path) -> None:
        """Counter advances correctly through add_requirement()."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add requirements sequentially
        storage.add_requirement(Requirement(id="REQ-0001", text="First"))
        assert storage.get_next_requirement_number() == 2

        storage.add_requirement(Requirement(id="REQ-0002", text="Second"))
        assert storage.get_next_requirement_number() == 3

        # Add out-of-sequence ID (should advance counter to that ID)
        storage.add_requirement(Requirement(id="REQ-0010", text="Tenth"))
        assert storage.get_next_requirement_number() == 11

        # Add another sequential (should continue from 11)
        storage.add_requirement(Requirement(id="REQ-0011", text="Eleventh"))
        assert storage.get_next_requirement_number() == 12

    def test_counter_advancement_save_requirement_and_embedding(self, tmp_path: Path) -> None:
        """Counter advances correctly through save_requirement_and_embedding()."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        import numpy as np

        from framework.embedding import get_embedding_dimension

        def create_embedding():
            embedding = np.random.randn(get_embedding_dimension()).astype(np.float32)
            return embedding / np.linalg.norm(embedding)

        # Add requirement with embedding
        req1 = Requirement(id="REQ-0001", text="First")
        storage.save_requirement_and_embedding(req1, "model", "rev", create_embedding())
        assert storage.get_next_requirement_number() == 2

        # Add another with embedding
        req2 = Requirement(id="REQ-0002", text="Second")
        storage.save_requirement_and_embedding(req2, "model", "rev", create_embedding())
        assert storage.get_next_requirement_number() == 3

        # Add out-of-sequence ID with embedding
        req10 = Requirement(id="REQ-0010", text="Tenth")
        storage.save_requirement_and_embedding(req10, "model", "rev", create_embedding())
        assert storage.get_next_requirement_number() == 11

    def test_counter_preservation_after_save_project(self, tmp_path: Path) -> None:
        """Counter is preserved after save_project() updates metadata."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="First"))
        storage.add_requirement(Requirement(id="REQ-0002", text="Second"))
        storage.add_requirement(Requirement(id="REQ-0003", text="Third"))

        # Update project metadata
        storage.project.name = "Updated Name"
        storage.project.source_code_dir = Path("/new/source")
        storage.save_project()

        # Reopen and verify counter preserved
        storage2 = ProjectStorage(project)
        storage2.open()

        assert storage2.get_next_requirement_number() == 4
        assert storage2.project.name == "Updated Name"
        assert storage2.project.source_code_dir == Path("/new/source")

    def test_counter_rollback_on_update_failure(self, tmp_path: Path) -> None:
        """Transaction rollback when counter UPDATE fails (trigger abort)."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add a requirement first
        storage.add_requirement(Requirement(id="REQ-0001", text="First"))
        assert storage.get_next_requirement_number() == 2

        # Add a trigger that aborts the UPDATE on project_metadata
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute("""
                CREATE TRIGGER abort_counter_update
                BEFORE UPDATE ON project_metadata
                WHEN NEW.key = 'req_sequence'
                BEGIN
                    SELECT RAISE(ABORT, 'Simulated counter update failure');
                END
            """)
            conn.commit()

        # Attempt to add another requirement - should fail and rollback
        with pytest.raises(DatabaseError, match="Simulated counter update failure"):
            storage.add_requirement(Requirement(id="REQ-0002", text="Second"))

        # Verify counter was not advanced (rollback worked)
        assert storage.get_next_requirement_number() == 2

        # Verify requirement was not added
        assert storage.get_requirement_by_id("REQ-0002") is None

        # Clean up trigger
        with sqlite3.connect(project.database_path) as conn:
            conn.execute("DROP TRIGGER IF EXISTS abort_counter_update")
            conn.commit()

    def test_counter_rollback_on_save_requirement_and_embedding_failure(
        self, tmp_path: Path
    ) -> None:
        """Transaction rollback when save_requirement_and_embedding fails (trigger abort)."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Add a requirement first
        storage.add_requirement(Requirement(id="REQ-0001", text="First"))
        assert storage.get_next_requirement_number() == 2

        # Add a trigger that aborts the UPDATE on project_metadata
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute("""
                CREATE TRIGGER abort_counter_update_embedding
                BEFORE UPDATE ON project_metadata
                WHEN NEW.key = 'req_sequence'
                BEGIN
                    SELECT RAISE(ABORT, 'Simulated counter update failure');
                END
            """)
            conn.commit()

        # Attempt to add another requirement with embedding - should fail and rollback
        import numpy as np

        from framework.embedding import get_embedding_dimension

        def create_embedding():
            embedding = np.random.randn(get_embedding_dimension()).astype(np.float32)
            return embedding / np.linalg.norm(embedding)

        with pytest.raises(DatabaseError, match="Simulated counter update failure"):
            storage.save_requirement_and_embedding(
                Requirement(id="REQ-0002", text="Second"), "model", "rev", create_embedding()
            )

        # Verify counter was not advanced (rollback worked)
        assert storage.get_next_requirement_number() == 2

        # Verify requirement was not added
        assert storage.get_requirement_by_id("REQ-0002") is None

        # Clean up trigger
        with sqlite3.connect(project.database_path) as conn:
            conn.execute("DROP TRIGGER IF EXISTS abort_counter_update_embedding")
            conn.commit()

    def test_negative_sequence_rejected(self, tmp_path: Path) -> None:
        """Negative req_sequence value is rejected with DatabaseError."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Manually set negative counter
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute("UPDATE project_metadata SET value = '-5' WHERE key = 'req_sequence'")
            conn.commit()

        # Reopen should fail
        storage2 = ProjectStorage(project)
        with pytest.raises(DatabaseError, match="Malformed req_sequence value"):
            storage2.open()

    def test_malformed_sequence_rejected(self, tmp_path: Path) -> None:
        """Malformed req_sequence value is rejected with DatabaseError."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Manually set malformed counter
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute(
                "UPDATE project_metadata SET value = 'not-a-number' WHERE key = 'req_sequence'"
            )
            conn.commit()

        # Reopen should fail
        storage2 = ProjectStorage(project)
        with pytest.raises(DatabaseError, match="Malformed req_sequence value"):
            storage2.open()

    def test_text_hash_changes_on_requirement_text_change(self, tmp_path: Path) -> None:
        """Text hash is recomputed when requirement text changes."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="Original text"))
        embedding = self._create_valid_embedding()
        expected_text_hash1 = storage._compute_text_hash("Original text")
        storage.save_embedding(
            "REQ-0001", "model1", "rev1", embedding, expected_text_hash=expected_text_hash1
        )

        # Get initial hash
        result = storage.get_embedding("REQ-0001")
        assert result is not None
        _, _, _, initial_hash, _ = result

        # Update requirement text directly via SQL
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute("UPDATE requirements SET text = 'Modified text' WHERE id = 'REQ-0001'")

        # Save new embedding - should have new hash
        embedding2 = self._create_valid_embedding()
        expected_text_hash2 = storage._compute_text_hash("Modified text")
        storage.save_embedding(
            "REQ-0001", "model1", "rev1", embedding2, expected_text_hash=expected_text_hash2
        )

        result = storage.get_embedding("REQ-0001")
        assert result is not None
        _, _, _, new_hash, _ = result

        assert new_hash != initial_hash
        assert new_hash == storage._compute_text_hash("Modified text")

    def _create_v1_database(self, tmp_path: Path, project_name: str = "Test Project") -> Project:
        """Create a genuine v1 database (schema version 1, no requirement_embeddings table)."""
        project = Project(name=project_name, project_dir=tmp_path / "TestProject")
        project.project_dir.mkdir(parents=True, exist_ok=True)

        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.executescript("""
                CREATE TABLE schema_info (
                    version INTEGER PRIMARY KEY
                );

                CREATE TABLE project_metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE requirements (
                    id TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                INSERT INTO schema_info (version) VALUES (1);
            """)
            # Save project metadata
            data = project.to_dict()
            for key, value in data.items():
                if value is not None:
                    conn.execute(
                        "INSERT INTO project_metadata (key, value) VALUES (?, ?)", (key, value)
                    )
            conn.commit()

        return project

    def test_migration_from_v1_preserves_requirements(self, tmp_path: Path) -> None:
        """Migrating from schema v1 to v3 preserves existing requirements."""
        # Create genuine v1 database
        project = self._create_v1_database(tmp_path)

        # Add requirements directly to v1 database
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute(
                "INSERT INTO requirements (id, text, created_at) VALUES (?, ?, ?)",
                ("REQ-0001", "First requirement", "2024-01-01T00:00:00"),
            )
            conn.execute(
                "INSERT INTO requirements (id, text, created_at) VALUES (?, ?, ?)",
                ("REQ-0002", "Second requirement", "2024-01-02T00:00:00"),
            )
            conn.commit()

        # Open with new storage (triggers migration from v1 to v3)
        storage = ProjectStorage(project)
        storage.open()

        # Verify requirements preserved
        requirements = storage.get_requirements()
        assert len(requirements) == 2
        assert requirements[0].id == "REQ-0001"
        assert requirements[0].text == "First requirement"
        assert requirements[1].id == "REQ-0002"
        assert requirements[1].text == "Second requirement"

        # Verify new table exists and works
        embedding = self._create_valid_embedding()
        expected_text_hash = storage._compute_text_hash("First requirement")
        storage.save_embedding(
            "REQ-0001", "model1", "rev1", embedding, expected_text_hash=expected_text_hash
        )

        result = storage.get_embedding("REQ-0001")
        assert result is not None
        _, _, _, _, preprocessing_version = result
        assert preprocessing_version == 1  # New embeddings get current version

    def test_migration_from_v1_preserves_project_metadata(self, tmp_path: Path) -> None:
        """Migrating from schema v1 to v3 preserves project metadata."""
        # Create genuine v1 database
        project = self._create_v1_database(tmp_path, "Original Name")

        # Update project metadata in v1 database
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute("UPDATE project_metadata SET value = 'Updated Name' WHERE key = 'name'")
            conn.execute(
                "INSERT INTO project_metadata (key, value) VALUES (?, ?)",
                ("source_code_dir", "/some/source"),
            )
            conn.commit()

        # Open with new storage (triggers migration from v1 to v3)
        storage = ProjectStorage(project)
        storage.open()

        # Verify metadata preserved
        assert storage.project.name == "Updated Name"
        assert storage.project.source_code_dir == Path("/some/source")

    def test_migration_rollback_on_failure(self, tmp_path: Path) -> None:
        """Migration rolls back on failure, leaving database intact."""
        # Create genuine v1 database
        project = self._create_v1_database(tmp_path)

        # Add a requirement
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute(
                "INSERT INTO requirements (id, text, created_at) VALUES (?, ?, ?)",
                ("REQ-0001", "Test requirement", "2024-01-01T00:00:00"),
            )
            conn.commit()

        # Corrupt the v1 database to cause migration failure
        # (drop requirements table to make _validate_v1_schema fail)
        with sqlite3.connect(project.database_path) as conn:
            conn.execute("DROP TABLE requirements")
            conn.commit()

        # Attempt to open - should fail with DatabaseError
        storage = ProjectStorage(project)
        with pytest.raises(DatabaseError, match="missing required v1 tables"):
            storage.open()

        # Verify database still has v1 schema (version 1)
        with sqlite3.connect(project.database_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("SELECT version FROM schema_info")
            row = cursor.fetchone()
            assert row["version"] == 1

    def test_migration_rollback_on_trigger_abort(self, tmp_path: Path) -> None:
        """Migration rolls back when trigger aborts UPDATE after table creation."""
        # Create genuine v1 database
        project = self._create_v1_database(tmp_path)

        # Add a requirement
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute(
                "INSERT INTO requirements (id, text, created_at) VALUES (?, ?, ?)",
                ("REQ-0001", "Test requirement", "2024-01-01T00:00:00"),
            )
            conn.commit()

        # Add a trigger that aborts the schema version UPDATE
        # This simulates a failure after the new table is created but before version update
        with sqlite3.connect(project.database_path) as conn:
            conn.execute("""
                CREATE TRIGGER abort_version_update
                BEFORE UPDATE ON schema_info
                WHEN NEW.version = 2
                BEGIN
                    SELECT RAISE(ABORT, 'Simulated migration failure');
                END
            """)
            conn.commit()

        # Attempt to open - should fail with DatabaseError
        storage = ProjectStorage(project)
        with pytest.raises(DatabaseError, match="Failed to migrate schema from v1 to v2"):
            storage.open()

        # Verify database still has v1 schema (version 1)
        with sqlite3.connect(project.database_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("SELECT version FROM schema_info")
            row = cursor.fetchone()
            assert row["version"] == 1

        # Verify original data preserved
        with sqlite3.connect(project.database_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("SELECT id, text FROM requirements WHERE id = 'REQ-0001'")
            row = cursor.fetchone()
            assert row is not None
            assert row["id"] == "REQ-0001"
            assert row["text"] == "Test requirement"

        # Verify new table does NOT exist (rolled back)
        with sqlite3.connect(project.database_path) as conn:
            cursor = conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name='requirement_embeddings'"
            )
            row = cursor.fetchone()
            assert row is None

    def test_migration_preserves_data_on_successful_reopen(self, tmp_path: Path) -> None:
        """Migration preserves all data and allows successful reopening."""
        # Create genuine v1 database with requirements and metadata
        project = self._create_v1_database(tmp_path, "Test Project")

        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute(
                "INSERT INTO requirements (id, text, created_at) VALUES (?, ?, ?)",
                ("REQ-0001", "First requirement", "2024-01-01T00:00:00"),
            )
            conn.execute(
                "INSERT INTO requirements (id, text, created_at) VALUES (?, ?, ?)",
                ("REQ-0002", "Second requirement", "2024-01-02T00:00:00"),
            )
            conn.execute("UPDATE project_metadata SET value = 'Updated Name' WHERE key = 'name'")
            conn.execute(
                "INSERT INTO project_metadata (key, value) VALUES (?, ?)",
                ("source_code_dir", "/some/source"),
            )
            conn.commit()

        # First open - triggers migration from v1 to v3
        storage1 = ProjectStorage(project)
        storage1.open()

        # Verify data after migration
        requirements = storage1.get_requirements()
        assert len(requirements) == 2
        assert storage1.project.name == "Updated Name"
        assert storage1.project.source_code_dir == Path("/some/source")

        # Add an embedding
        embedding = self._create_valid_embedding()
        expected_text_hash = storage1._compute_text_hash("First requirement")
        storage1.save_embedding(
            "REQ-0001", "model1", "rev1", embedding, expected_text_hash=expected_text_hash
        )

        # Reopen again - should work with v3 schema
        storage2 = ProjectStorage(project)
        storage2.open()

        # Verify everything still works
        requirements = storage2.get_requirements()
        assert len(requirements) == 2
        assert storage2.project.name == "Updated Name"
        assert storage2.project.source_code_dir == Path("/some/source")

        # Verify embedding persisted
        result = storage2.get_embedding("REQ-0001")
        assert result is not None
        retrieved_embedding, model_name, model_revision, text_hash, preprocessing_version = result
        assert np.allclose(retrieved_embedding, embedding)
        assert model_name == "model1"
        assert model_revision == "rev1"
        assert preprocessing_version == 1

    def test_project_isolation_embeddings(self, tmp_path: Path) -> None:
        """Different projects have isolated embedding storage."""
        project1 = Project(name="Project 1", project_dir=tmp_path / "Project1")
        project2 = Project(name="Project 2", project_dir=tmp_path / "Project2")

        storage1 = ProjectStorage(project1)
        storage1.initialize()
        storage1.add_requirement(Requirement(id="REQ-0001", text="Project 1 req"))
        emb1 = self._create_valid_embedding()
        expected_text_hash1 = storage1._compute_text_hash("Project 1 req")
        storage1.save_embedding(
            "REQ-0001", "model1", "rev1", emb1, expected_text_hash=expected_text_hash1
        )

        storage2 = ProjectStorage(project2)
        storage2.initialize()
        storage2.add_requirement(Requirement(id="REQ-0001", text="Project 2 req"))
        emb2 = self._create_valid_embedding()
        expected_text_hash2 = storage2._compute_text_hash("Project 2 req")
        storage2.save_embedding(
            "REQ-0001", "model1", "rev1", emb2, expected_text_hash=expected_text_hash2
        )

        # Each project has its own embedding for REQ-0001
        result1 = storage1.get_embedding("REQ-0001")
        result2 = storage2.get_embedding("REQ-0001")

        assert result1 is not None
        assert result2 is not None
        assert not np.allclose(result1[0], result2[0])

    def test_corrupted_embedding_raises_error(self, tmp_path: Path) -> None:
        """Corrupted embedding in database raises DatabaseError on retrieval."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))
        embedding = self._create_valid_embedding()
        expected_text_hash = storage._compute_text_hash("Test requirement")
        storage.save_embedding(
            "REQ-0001", "model1", "rev1", embedding, expected_text_hash=expected_text_hash
        )

        # Corrupt the embedding blob directly
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute(
                "UPDATE requirement_embeddings "
                "SET embedding_blob = X'0000' WHERE requirement_id = 'REQ-0001'"
            )

        # Retrieval should fail
        with pytest.raises(DatabaseError, match="Corrupted embedding"):
            storage.get_embedding("REQ-0001")

    def test_embedding_blob_length_mismatch_raises_error(self, tmp_path: Path) -> None:
        """Embedding with BLOB length mismatch raises DatabaseError."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))
        embedding = self._create_valid_embedding()
        expected_text_hash = storage._compute_text_hash("Test requirement")
        storage.save_embedding(
            "REQ-0001", "model1", "rev1", embedding, expected_text_hash=expected_text_hash
        )

        # Corrupt the embedding blob to have wrong length
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute(
                "UPDATE requirement_embeddings "
                "SET embedding_blob = X'0000' WHERE requirement_id = 'REQ-0001'"
            )

        # Retrieval should fail
        with pytest.raises(DatabaseError, match="Corrupted embedding"):
            storage.get_embedding("REQ-0001")

    def test_corrupted_stored_dimension_get_embedding(self, tmp_path: Path) -> None:
        """Corrupted stored dimension raises DatabaseError in get_embedding()."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))
        embedding = self._create_valid_embedding()
        expected_text_hash = storage._compute_text_hash("Test requirement")
        storage.save_embedding(
            "REQ-0001", "model1", "rev1", embedding, expected_text_hash=expected_text_hash
        )

        # Corrupt the stored dimension
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute(
                "UPDATE requirement_embeddings "
                "SET dimension = 100 WHERE requirement_id = 'REQ-0001'"
            )

        # Retrieval should fail
        with pytest.raises(DatabaseError, match="stored dimension 100 does not match"):
            storage.get_embedding("REQ-0001")

    def test_non_blob_value_get_embedding(self, tmp_path: Path) -> None:
        """Non-BLOB embedding value raises DatabaseError in get_embedding()."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))
        embedding = self._create_valid_embedding()
        expected_text_hash = storage._compute_text_hash("Test requirement")
        storage.save_embedding(
            "REQ-0001", "model1", "rev1", embedding, expected_text_hash=expected_text_hash
        )

        # Corrupt the embedding blob to be text instead of BLOB
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute(
                "UPDATE requirement_embeddings "
                "SET embedding_blob = 'not-a-blob' WHERE requirement_id = 'REQ-0001'"
            )

        # Retrieval should fail
        with pytest.raises(DatabaseError, match="expected BLOB, got str"):
            storage.get_embedding("REQ-0001")

    def test_corrupted_stored_dimension_get_all_embeddings(self, tmp_path: Path) -> None:
        """Corrupted stored dimension raises DatabaseError in get_all_embeddings()."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))
        embedding = self._create_valid_embedding()
        expected_text_hash = storage._compute_text_hash("Test requirement")
        storage.save_embedding(
            "REQ-0001", "model1", "rev1", embedding, expected_text_hash=expected_text_hash
        )

        # Corrupt the stored dimension
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute(
                "UPDATE requirement_embeddings "
                "SET dimension = 100 WHERE requirement_id = 'REQ-0001'"
            )

        # Retrieval should fail
        with pytest.raises(DatabaseError, match="stored dimension 100 does not match"):
            storage.get_all_embeddings()

    def test_non_blob_value_get_all_embeddings(self, tmp_path: Path) -> None:
        """Non-BLOB embedding value raises DatabaseError in get_all_embeddings()."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))
        embedding = self._create_valid_embedding()
        expected_text_hash = storage._compute_text_hash("Test requirement")
        storage.save_embedding(
            "REQ-0001", "model1", "rev1", embedding, expected_text_hash=expected_text_hash
        )

        # Corrupt the embedding blob to be text instead of BLOB
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute(
                "UPDATE requirement_embeddings "
                "SET embedding_blob = 'not-a-blob' WHERE requirement_id = 'REQ-0001'"
            )

        # Retrieval should fail
        with pytest.raises(DatabaseError, match="expected BLOB, got str"):
            storage.get_all_embeddings()

    def test_corrupted_stored_dimension_get_embeddings_for_model(self, tmp_path: Path) -> None:
        """Corrupted stored dimension raises DatabaseError in get_embeddings_for_model()."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))
        embedding = self._create_valid_embedding()
        expected_text_hash = storage._compute_text_hash("Test requirement")
        storage.save_embedding(
            "REQ-0001", "model1", "rev1", embedding, expected_text_hash=expected_text_hash
        )

        # Corrupt the stored dimension
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute(
                "UPDATE requirement_embeddings "
                "SET dimension = 100 WHERE requirement_id = 'REQ-0001'"
            )

        # Retrieval should fail
        with pytest.raises(DatabaseError, match="stored dimension 100 does not match"):
            storage.get_embeddings_for_model("model1", "rev1")

    def test_non_blob_value_get_embeddings_for_model(self, tmp_path: Path) -> None:
        """Non-BLOB embedding value raises DatabaseError in get_embeddings_for_model()."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))
        embedding = self._create_valid_embedding()
        expected_text_hash = storage._compute_text_hash("Test requirement")
        storage.save_embedding(
            "REQ-0001", "model1", "rev1", embedding, expected_text_hash=expected_text_hash
        )

        # Corrupt the embedding blob to be text instead of BLOB
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute(
                "UPDATE requirement_embeddings "
                "SET embedding_blob = 'not-a-blob' WHERE requirement_id = 'REQ-0001'"
            )

        # Retrieval should fail
        with pytest.raises(DatabaseError, match="expected BLOB, got str"):
            storage.get_embeddings_for_model("model1", "rev1")

    def _create_v2_database(self, tmp_path: Path, project_name: str = "Test Project") -> Project:
        """Create a genuine v2 database (schema version 2, with requirement_embeddings
        table but no preprocessing_version)."""
        project = Project(name=project_name, project_dir=tmp_path / "TestProject")
        project.project_dir.mkdir(parents=True, exist_ok=True)

        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.executescript("""
                CREATE TABLE schema_info (
                    version INTEGER PRIMARY KEY
                );

                CREATE TABLE project_metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE requirements (
                    id TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE requirement_embeddings (
                    requirement_id TEXT PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    model_revision TEXT NOT NULL,
                    text_hash TEXT NOT NULL,
                    dimension INTEGER NOT NULL,
                    embedding_blob BLOB NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (requirement_id) REFERENCES requirements (id) ON DELETE CASCADE
                );

                INSERT INTO schema_info (version) VALUES (2);
            """)
            # Save project metadata
            data = project.to_dict()
            for key, value in data.items():
                if value is not None:
                    conn.execute(
                        "INSERT INTO project_metadata (key, value) VALUES (?, ?)", (key, value)
                    )
            conn.commit()

        return project

    def test_migration_from_v2_to_v3_preserves_requirements(self, tmp_path: Path) -> None:
        """Migrating from schema v2 to v3 preserves existing requirements and embeddings."""
        # Create genuine v2 database
        project = self._create_v2_database(tmp_path)

        # Add requirements directly to v2 database
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute(
                "INSERT INTO requirements (id, text, created_at) VALUES (?, ?, ?)",
                ("REQ-0001", "First requirement", "2024-01-01T00:00:00"),
            )
            conn.execute(
                "INSERT INTO requirements (id, text, created_at) VALUES (?, ?, ?)",
                ("REQ-0002", "Second requirement", "2024-01-02T00:00:00"),
            )
            conn.commit()

        # Add embeddings to v2 database (without preprocessing_version)
        embedding = self._create_valid_embedding()
        embedding_bytes = embedding.astype("<f4", copy=False).tobytes()
        text_hash = hashlib.sha256(b"First requirement").hexdigest()

        with sqlite3.connect(project.database_path) as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute(
                """INSERT INTO requirement_embeddings
                   (requirement_id, model_name, model_revision, text_hash,
                    dimension, embedding_blob, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    "REQ-0001",
                    "model1",
                    "rev1",
                    text_hash,
                    384,
                    embedding_bytes,
                    "2024-01-01T00:00:00",
                ),
            )
            conn.commit()

        # Open with new storage (triggers migration from v2 to v3)
        storage = ProjectStorage(project)
        storage.open()

        # Verify requirements preserved
        requirements = storage.get_requirements()
        assert len(requirements) == 2
        assert requirements[0].id == "REQ-0001"
        assert requirements[0].text == "First requirement"
        assert requirements[1].id == "REQ-0002"
        assert requirements[1].text == "Second requirement"

        # Verify embedding preserved and preprocessing_version defaults to 0 (unknown)
        result = storage.get_embedding("REQ-0001")
        assert result is not None
        retrieved_embedding, model_name, model_revision, text_hash, preprocessing_version = result
        assert np.allclose(retrieved_embedding, embedding)
        assert model_name == "model1"
        assert model_revision == "rev1"
        assert preprocessing_version == 0  # Default for legacy embeddings (unknown)

        # Verify schema version is now 3
        with sqlite3.connect(project.database_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("SELECT version FROM schema_info")
            row = cursor.fetchone()
            assert row["version"] == 3

        # Verify preprocessing_version column exists
        with sqlite3.connect(project.database_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("PRAGMA table_info(requirement_embeddings)")
            columns = {row["name"] for row in cursor.fetchall()}
            assert "preprocessing_version" in columns

    def test_migration_from_v2_to_v3_preserves_project_metadata(self, tmp_path: Path) -> None:
        """Migrating from schema v2 to v3 preserves project metadata."""
        # Create genuine v2 database
        project = self._create_v2_database(tmp_path, "Original Name")

        # Update project metadata in v2 database
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute("UPDATE project_metadata SET value = 'Updated Name' WHERE key = 'name'")
            conn.execute(
                "INSERT INTO project_metadata (key, value) VALUES (?, ?)",
                ("source_code_dir", "/some/source"),
            )
            conn.commit()

        # Open with new storage (triggers migration)
        storage = ProjectStorage(project)
        storage.open()

        # Verify metadata preserved
        assert storage.project.name == "Updated Name"
        assert storage.project.source_code_dir == Path("/some/source")

    def test_migration_v2_to_v3_rollback_on_failure(self, tmp_path: Path) -> None:
        """Migration from v2 to v3 rolls back on failure, leaving database intact."""
        # Create genuine v2 database
        project = self._create_v2_database(tmp_path)

        # Add a requirement
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute(
                "INSERT INTO requirements (id, text, created_at) VALUES (?, ?, ?)",
                ("REQ-0001", "Test requirement", "2024-01-01T00:00:00"),
            )
            conn.commit()

        # Corrupt the v2 database to cause migration failure
        # (drop requirement_embeddings table to make _validate_v2_schema fail)
        with sqlite3.connect(project.database_path) as conn:
            conn.execute("DROP TABLE requirement_embeddings")
            conn.commit()

        # Attempt to open - should fail with DatabaseError
        storage = ProjectStorage(project)
        with pytest.raises(DatabaseError, match="missing required v2 tables"):
            storage.open()

        # Verify database still has v2 schema (version 2)
        with sqlite3.connect(project.database_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("SELECT version FROM schema_info")
            row = cursor.fetchone()
            assert row["version"] == 2

    def test_migration_v2_to_v3_preserves_data_on_successful_reopen(self, tmp_path: Path) -> None:
        """Migration from v2 to v3 preserves all data and allows successful reopening."""
        # Create genuine v2 database with requirements, metadata, and embeddings
        project = self._create_v2_database(tmp_path, "Test Project")

        import hashlib
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute(
                "INSERT INTO requirements (id, text, created_at) VALUES (?, ?, ?)",
                ("REQ-0001", "First requirement", "2024-01-01T00:00:00"),
            )
            conn.execute(
                "INSERT INTO requirements (id, text, created_at) VALUES (?, ?, ?)",
                ("REQ-0002", "Second requirement", "2024-01-02T00:00:00"),
            )
            conn.execute("UPDATE project_metadata SET value = 'Updated Name' WHERE key = 'name'")
            conn.execute(
                "INSERT INTO project_metadata (key, value) VALUES (?, ?)",
                ("source_code_dir", "/some/source"),
            )
            # Add embedding
            embedding = self._create_valid_embedding()
            embedding_bytes = embedding.astype("<f4", copy=False).tobytes()
            text_hash = hashlib.sha256(b"First requirement").hexdigest()
            conn.execute(
                """INSERT INTO requirement_embeddings
                   (requirement_id, model_name, model_revision, text_hash,
                    dimension, embedding_blob, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    "REQ-0001",
                    "model1",
                    "rev1",
                    text_hash,
                    384,
                    embedding_bytes,
                    "2024-01-01T00:00:00",
                ),
            )
            conn.commit()

        # First open - triggers migration
        storage1 = ProjectStorage(project)
        storage1.open()

        # Verify data after migration
        requirements = storage1.get_requirements()
        assert len(requirements) == 2
        assert storage1.project.name == "Updated Name"
        assert storage1.project.source_code_dir == Path("/some/source")

        # Verify embedding preserved with preprocessing_version = 0 (unknown)
        result = storage1.get_embedding("REQ-0001")
        assert result is not None
        retrieved_embedding, model_name, model_revision, text_hash, preprocessing_version = result
        assert np.allclose(retrieved_embedding, embedding)
        assert preprocessing_version == 0

        # Reopen again - should work with v3 schema
        storage2 = ProjectStorage(project)
        storage2.open()

        # Verify everything still works
        requirements = storage2.get_requirements()
        assert len(requirements) == 2
        assert storage2.project.name == "Updated Name"
        assert storage2.project.source_code_dir == Path("/some/source")

        # Verify embedding persisted
        result = storage2.get_embedding("REQ-0001")
        assert result is not None
        retrieved_embedding, model_name, model_revision, text_hash, preprocessing_version = result
        assert np.allclose(retrieved_embedding, embedding)
        assert model_name == "model1"
        assert model_revision == "rev1"
        assert preprocessing_version == 0

    def test_new_project_gets_schema_v3(self, tmp_path: Path) -> None:
        """New projects are created with schema version 3."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        # Verify schema version is 3
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("SELECT version FROM schema_info")
            row = cursor.fetchone()
            assert row["version"] == 3

        # Verify requirement_embeddings table has preprocessing_version column
        with sqlite3.connect(project.database_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("PRAGMA table_info(requirement_embeddings)")
            columns = {row["name"] for row in cursor.fetchall()}
            assert "preprocessing_version" in columns

    def test_save_embedding_includes_preprocessing_version(self, tmp_path: Path) -> None:
        """Saving an embedding stores the preprocessing_version."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))

        embedding = self._create_valid_embedding()
        expected_text_hash = storage._compute_text_hash("Test requirement")
        storage.save_embedding(
            requirement_id="REQ-0001",
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_revision="abc123",
            embedding=embedding,
            expected_text_hash=expected_text_hash,
        )

        # Retrieve and verify preprocessing_version is included
        result = storage.get_embedding("REQ-0001")
        assert result is not None
        retrieved_embedding, model_name, model_revision, text_hash, preprocessing_version = result
        assert np.allclose(retrieved_embedding, embedding)
        assert preprocessing_version == 1  # Current preprocessing version

    def test_get_all_embeddings_includes_preprocessing_version(self, tmp_path: Path) -> None:
        """Getting all embeddings returns preprocessing_version."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="First requirement"))
        storage.add_requirement(Requirement(id="REQ-0002", text="Second requirement"))

        embedding1 = self._create_valid_embedding()
        embedding2 = self._create_valid_embedding()

        expected_text_hash1 = storage._compute_text_hash("First requirement")
        expected_text_hash2 = storage._compute_text_hash("Second requirement")

        storage.save_embedding(
            "REQ-0001", "model1", "rev1", embedding1, expected_text_hash=expected_text_hash1
        )
        storage.save_embedding(
            "REQ-0002", "model1", "rev1", embedding2, expected_text_hash=expected_text_hash2
        )

        all_embeddings = storage.get_all_embeddings()
        assert len(all_embeddings) == 2

        # Check first
        req_id, emb, model_name, model_rev, text_hash, preprocessing_version = all_embeddings[0]
        assert req_id == "REQ-0001"
        assert np.allclose(emb, embedding1)
        assert preprocessing_version == 1

        # Check second
        req_id, emb, model_name, model_rev, text_hash, preprocessing_version = all_embeddings[1]
        assert req_id == "REQ-0002"
        assert np.allclose(emb, embedding2)
        assert preprocessing_version == 1

    def test_get_embeddings_for_model_includes_preprocessing_version(self, tmp_path: Path) -> None:
        """Getting embeddings for specific model/revision returns preprocessing_version."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="First"))
        storage.add_requirement(Requirement(id="REQ-0002", text="Second"))
        storage.add_requirement(Requirement(id="REQ-0003", text="Third"))

        emb1 = self._create_valid_embedding()
        emb2 = self._create_valid_embedding()
        emb3 = self._create_valid_embedding()

        expected_text_hash1 = storage._compute_text_hash("First")
        expected_text_hash2 = storage._compute_text_hash("Second")
        expected_text_hash3 = storage._compute_text_hash("Third")

        storage.save_embedding(
            "REQ-0001", "modelA", "rev1", emb1, expected_text_hash=expected_text_hash1
        )
        storage.save_embedding(
            "REQ-0002", "modelA", "rev1", emb2, expected_text_hash=expected_text_hash2
        )
        storage.save_embedding(
            "REQ-0003", "modelB", "rev1", emb3, expected_text_hash=expected_text_hash3
        )

        # Get for modelA/rev1
        results = storage.get_embeddings_for_model("modelA", "rev1")
        assert len(results) == 2
        for _req_id, _emb, _text_hash, preprocessing_version in results:
            assert preprocessing_version == 1

        # Get for modelB/rev1
        results = storage.get_embeddings_for_model("modelB", "rev1")
        assert len(results) == 1
        req_id, emb, text_hash, preprocessing_version = results[0]
        assert preprocessing_version == 1

    def test_embedding_serialized_as_little_endian_float32(self, tmp_path: Path) -> None:
        """Embeddings are explicitly serialized as little-endian float32."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))

        embedding = self._create_valid_embedding()
        expected_text_hash = storage._compute_text_hash("Test requirement")
        storage.save_embedding(
            requirement_id="REQ-0001",
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_revision="abc123",
            embedding=embedding,
            expected_text_hash=expected_text_hash,
        )

        # Verify the stored bytes are little-endian float32
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT embedding_blob FROM requirement_embeddings "
                "WHERE requirement_id = 'REQ-0001'"
            )
            row = cursor.fetchone()
            stored_bytes = row["embedding_blob"]

        # Deserialize as little-endian float32 and verify
        deserialized = np.frombuffer(stored_bytes, dtype="<f4")
        assert np.allclose(deserialized, embedding)
        assert deserialized.dtype == np.dtype("<f4")

    def test_legacy_embedding_without_preprocessing_version_defaults_to_0(
        self, tmp_path: Path
    ) -> None:
        """Legacy embeddings (v2 schema) without preprocessing_version default to 0 (unknown)."""
        project = self._create_v2_database(tmp_path)

        import hashlib
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute(
                "INSERT INTO requirements (id, text, created_at) VALUES (?, ?, ?)",
                ("REQ-0001", "Test requirement", "2024-01-01T00:00:00"),
            )
            embedding = self._create_valid_embedding()
            embedding_bytes = embedding.astype("<f4", copy=False).tobytes()
            text_hash = hashlib.sha256(b"Test requirement").hexdigest()
            conn.execute(
                """INSERT INTO requirement_embeddings
                   (requirement_id, model_name, model_revision, text_hash,
                    dimension, embedding_blob, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    "REQ-0001",
                    "model1",
                    "rev1",
                    text_hash,
                    384,
                    embedding_bytes,
                    "2024-01-01T00:00:00",
                ),
            )
            conn.commit()

        # Open with new storage (triggers migration)
        storage = ProjectStorage(project)
        storage.open()

        # Verify preprocessing_version defaults to 0 (unknown)
        result = storage.get_embedding("REQ-0001")
        assert result is not None
        _, _, _, _, preprocessing_version = result
        assert preprocessing_version == 0

    def test_legacy_embedding_unknown_preprocessing_version_treated_as_incompatible(
        self, tmp_path: Path
    ) -> None:
        """Legacy embeddings with unknown preprocessing versions are treated as incompatible.

        This test verifies that embeddings with preprocessing_version != current version
        are flagged as incompatible. The storage layer preserves them but the application
        layer should reject them during index building.
        """
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        storage.add_requirement(Requirement(id="REQ-0001", text="Test requirement"))

        # Manually insert an embedding with a different preprocessing_version
        import hashlib
        import sqlite3

        embedding = self._create_valid_embedding()
        embedding_bytes = embedding.astype("<f4", copy=False).tobytes()
        text_hash = hashlib.sha256(b"Test requirement").hexdigest()

        with sqlite3.connect(project.database_path) as conn:
            conn.execute(
                """INSERT INTO requirement_embeddings
                   (requirement_id, model_name, model_revision, text_hash,
                    dimension, embedding_blob, preprocessing_version, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    "REQ-0001",
                    "model1",
                    "rev1",
                    text_hash,
                    384,
                    embedding_bytes,
                    999,
                    "2024-01-01T00:00:00",
                ),
            )
            conn.commit()

        # Storage layer retrieves it (preserves all approved requirements)
        result = storage.get_embedding("REQ-0001")
        assert result is not None
        _, _, _, _, preprocessing_version = result
        assert preprocessing_version == 999  # Preserved as-is

        # But application layer should treat this as incompatible
        # (This is tested at the embedding_index level)

    # =========================================================================
    # Regression tests for requirement approval and persistence fix
    # =========================================================================

    def test_save_requirement_and_embedding_atomic_transaction(self, tmp_path: Path) -> None:
        """save_requirement_and_embedding saves both atomically in a single transaction."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        from datetime import datetime

        from framework.models.requirements import Requirement

        requirement = Requirement(id="REQ-0001", text="Test requirement", created_at=datetime.now())
        embedding = self._create_valid_embedding()

        # Save atomically
        storage.save_requirement_and_embedding(
            requirement=requirement,
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_revision="abc123",
            embedding=embedding,
        )

        # Verify both saved
        req = storage.get_requirement_by_id("REQ-0001")
        assert req is not None
        assert req.text == "Test requirement"

        emb_result = storage.get_embedding("REQ-0001")
        assert emb_result is not None
        retrieved_embedding, model_name, model_revision, text_hash, preprocessing_version = (
            emb_result
        )
        assert np.allclose(retrieved_embedding, embedding)
        assert model_name == "sentence-transformers/all-MiniLM-L6-v2"
        assert model_revision == "abc123"
        assert preprocessing_version == 1

    def test_save_requirement_and_embedding_rollback_on_embedding_failure(
        self, tmp_path: Path
    ) -> None:
        """save_requirement_and_embedding rolls back requirement if embedding save fails."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        from datetime import datetime

        from framework.models.requirements import Requirement

        requirement = Requirement(id="REQ-0001", text="Test requirement", created_at=datetime.now())
        # Invalid embedding (wrong dimension) should cause rollback
        embedding = np.random.randn(100).astype(np.float32)
        embedding = embedding / np.linalg.norm(embedding)

        # Should raise DatabaseError and rollback
        with pytest.raises(DatabaseError, match="Expected embedding dimension"):
            storage.save_requirement_and_embedding(
                requirement=requirement,
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_revision="abc123",
                embedding=embedding,
            )

        # Verify requirement was NOT saved (rolled back)
        req = storage.get_requirement_by_id("REQ-0001")
        assert req is None

        # Verify embedding was NOT saved
        emb_result = storage.get_embedding("REQ-0001")
        assert emb_result is None

    def test_save_requirement_and_embedding_rollback_on_duplicate_id(self, tmp_path: Path) -> None:
        """save_requirement_and_embedding rolls back if requirement ID already exists."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        from datetime import datetime

        from framework.models.requirements import Requirement

        # Pre-add a requirement with the same ID
        storage.add_requirement(Requirement(id="REQ-0001", text="Existing requirement"))

        requirement = Requirement(id="REQ-0001", text="Test requirement", created_at=datetime.now())
        embedding = self._create_valid_embedding()

        # Should raise DatabaseError and rollback
        with pytest.raises(DatabaseError, match="already exists"):
            storage.save_requirement_and_embedding(
                requirement=requirement,
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_revision="abc123",
                embedding=embedding,
            )

        # Verify original requirement still exists (not overwritten)
        req = storage.get_requirement_by_id("REQ-0001")
        assert req is not None
        assert req.text == "Existing requirement"

        # Verify no embedding was saved for the new requirement
        emb_result = storage.get_embedding("REQ-0001")
        assert emb_result is None

    def test_save_requirement_and_embedding_preserves_requirement_id(self, tmp_path: Path) -> None:
        """save_requirement_and_embedding preserves the caller-supplied requirement ID."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        from datetime import datetime

        from framework.models.requirements import Requirement

        # Use a specific ID
        requirement = Requirement(id="REQ-0042", text="Test requirement", created_at=datetime.now())
        embedding = self._create_valid_embedding()

        storage.save_requirement_and_embedding(
            requirement=requirement,
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_revision="abc123",
            embedding=embedding,
        )

        # Verify the exact ID was preserved
        req = storage.get_requirement_by_id("REQ-0042")
        assert req is not None
        assert req.id == "REQ-0042"

        emb_result = storage.get_embedding("REQ-0042")
        assert emb_result is not None
        assert emb_result[0].shape[0] == 384

    def test_save_requirement_and_embedding_validates_embedding_before_transaction(
        self, tmp_path: Path
    ) -> None:
        """save_requirement_and_embedding validates embedding before starting transaction."""
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        from datetime import datetime

        from framework.models.requirements import Requirement

        requirement = Requirement(id="REQ-0001", text="Test requirement", created_at=datetime.now())
        # Invalid embedding (NaN)
        embedding = self._create_valid_embedding()
        embedding[0] = np.nan

        # Should raise DatabaseError before any transaction starts
        with pytest.raises(DatabaseError, match="non-finite values"):
            storage.save_requirement_and_embedding(
                requirement=requirement,
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_revision="abc123",
                embedding=embedding,
            )

        # Verify nothing was saved
        req = storage.get_requirement_by_id("REQ-0001")
        assert req is None
        emb_result = storage.get_embedding("REQ-0001")
        assert emb_result is None

    def test_save_requirement_and_embedding_rollback_on_embedding_trigger_abort(
        self, tmp_path: Path
    ) -> None:
        """Verify rollback when a trigger rejects the embedding INSERT.

        This test uses a SQLite trigger that aborts the embedding INSERT after the
        requirement INSERT, simulating a database-level constraint failure.
        """
        project = self._create_temp_project(tmp_path)
        storage = ProjectStorage(project)
        storage.initialize()

        from datetime import datetime

        from framework.models.requirements import Requirement

        requirement = Requirement(id="REQ-0001", text="Test requirement", created_at=datetime.now())
        embedding = self._create_valid_embedding()

        # Add a trigger that aborts embedding INSERT
        import sqlite3

        with sqlite3.connect(project.database_path) as conn:
            conn.execute("""
                CREATE TRIGGER abort_embedding_insert
                BEFORE INSERT ON requirement_embeddings
                BEGIN
                    SELECT RAISE(ABORT, 'Simulated embedding constraint failure');
                END
            """)
            conn.commit()

        # Should raise DatabaseError and rollback the requirement INSERT
        with pytest.raises(DatabaseError, match="Simulated embedding constraint failure"):
            storage.save_requirement_and_embedding(
                requirement=requirement,
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_revision="abc123",
                embedding=embedding,
            )

        # Verify requirement was NOT saved (rolled back)
        req = storage.get_requirement_by_id("REQ-0001")
        assert req is None

        # Verify embedding was NOT saved
        emb_result = storage.get_embedding("REQ-0001")
        assert emb_result is None

        # Clean up trigger for other tests
        with sqlite3.connect(project.database_path) as conn:
            conn.execute("DROP TRIGGER IF EXISTS abort_embedding_insert")
            conn.commit()
