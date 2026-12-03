"""Unit tests for the ProjectStorage class."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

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
        """Malformed requirement IDs produce meaningful storage error, not silent reset."""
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

        # get_next_requirement_number should raise DatabaseError with meaningful message
        with pytest.raises(DatabaseError, match="Malformed requirement ID"):
            storage.get_next_requirement_number()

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
        """get_next_requirement_number validates all stored IDs, not just the max."""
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

        # get_next_requirement_number should raise DatabaseError due to malformed ID
        with pytest.raises(DatabaseError, match="Malformed requirement ID"):
            storage.get_next_requirement_number()

    def test_get_next_requirement_number_with_valid_and_malformed_ids(self, tmp_path: Path) -> None:
        """get_next_requirement_number fails when any ID is malformed, even if valid IDs exist."""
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

        # get_next_requirement_number should still raise DatabaseError due to malformed ID
        with pytest.raises(DatabaseError, match="Malformed requirement ID"):
            storage.get_next_requirement_number()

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

            # get_next_requirement_number should raise DatabaseError
            with pytest.raises(DatabaseError, match="Malformed requirement ID"):
                storage.get_next_requirement_number()
