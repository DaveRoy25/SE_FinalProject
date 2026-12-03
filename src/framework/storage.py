"""SQLite-based persistent storage for framework projects.

This module provides the ProjectStorage class for managing project databases
and requirement persistence using Python's built-in sqlite3 module.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager

from framework.models.project import Project
from framework.models.requirements import Requirement


class ProjectStorageError(Exception):
    """Base exception for project storage errors."""

    pass


class ProjectNotFoundError(ProjectStorageError):
    """Raised when a project is not found or invalid."""

    pass


class ProjectExistsError(ProjectStorageError):
    """Raised when attempting to create a project that already exists."""

    pass


class DatabaseError(ProjectStorageError):
    """Raised when a database operation fails."""

    pass


class ProjectStorage:
    """Manages SQLite database for a single framework project.

    Each project has its own directory and SQLite database file.
    This class handles all database operations for requirements and project metadata.
    """

    SCHEMA_VERSION = 1

    def __init__(self, project: Project) -> None:
        """Initialize storage for a project.

        Args:
            project: The Project instance to manage storage for.
        """
        self._project = project
        self._db_path = project.database_path

    def initialize(self) -> None:
        """Create the database schema for a new project.

        Raises:
            ProjectExistsError: If a database already exists at the project location.
            DatabaseError: If database creation fails.
        """
        if self._db_path.exists():
            raise ProjectExistsError(f"Project database already exists at {self._db_path}")

        self._project.project_dir.mkdir(parents=True, exist_ok=True)

        try:
            with self._get_connection(create=True) as conn:
                self._create_schema(conn)
                self._save_project_metadata(conn)
        except sqlite3.Error as e:
            # Clean up on failure
            if self._db_path.exists():
                self._db_path.unlink(missing_ok=True)
            raise DatabaseError(f"Failed to initialize project database: {e}") from e

    def open(self) -> None:
        """Open an existing project database.

        Raises:
            ProjectNotFoundError: If the database doesn't exist or is invalid.
            DatabaseError: If opening the database fails.
        """
        if not self._db_path.exists():
            raise ProjectNotFoundError(f"Project database not found at {self._db_path}")

        try:
            with self._get_connection() as conn:
                self._validate_schema(conn)
                self._load_project_metadata(conn)
        except sqlite3.Error as e:
            raise DatabaseError(f"Failed to open project database: {e}") from e

    @contextmanager
    def _get_connection(self, *, create: bool = False) -> Iterator[sqlite3.Connection]:
        """Get a database connection with proper configuration.

        Args:
            create: If True, allow database creation (used during initialization).
                    If False (default), require existing database for normal operations.

        Raises:
            DatabaseError: If database doesn't exist and create=False.
        """
        if not create and not self._db_path.exists():
            raise DatabaseError(
                f"Database not found at {self._db_path}. Use initialize() to create a new project."
            )

        # Use URI mode to control database creation behavior
        # mode=rw requires existing database, mode=rwc creates if needed
        uri = f"file:{self._db_path}?mode={'rwc' if create else 'rw'}"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _create_schema(self, conn: sqlite3.Connection) -> None:
        """Create the database schema."""
        conn.executescript(f"""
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

            INSERT INTO schema_info (version) VALUES ({self.SCHEMA_VERSION});
        """)

    def _validate_schema(self, conn: sqlite3.Connection) -> None:
        """Validate that the database has the expected schema."""
        # Validate schema_info table columns first (before querying)
        cursor = conn.execute("PRAGMA table_info(schema_info)")
        schema_columns = {row["name"] for row in cursor.fetchall()}
        if "version" not in schema_columns:
            raise ProjectNotFoundError("schema_info table missing version column")

        cursor = conn.execute("SELECT version FROM schema_info")
        row = cursor.fetchone()
        if not row or row["version"] != self.SCHEMA_VERSION:
            raise ProjectNotFoundError("Invalid or unsupported database schema version")

        # Verify required tables exist
        cursor = conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name IN ('project_metadata', 'requirements')"
        )
        tables = {row["name"] for row in cursor.fetchall()}
        required_tables = {"project_metadata", "requirements"}
        if not required_tables.issubset(tables):
            raise ProjectNotFoundError("Database missing required tables")

        # Validate project_metadata table columns
        cursor = conn.execute("PRAGMA table_info(project_metadata)")
        metadata_columns = {row["name"] for row in cursor.fetchall()}
        required_metadata_columns = {"key", "value"}
        if not required_metadata_columns.issubset(metadata_columns):
            raise ProjectNotFoundError("project_metadata table missing required columns")

        # Validate requirements table columns
        cursor = conn.execute("PRAGMA table_info(requirements)")
        req_columns = {row["name"] for row in cursor.fetchall()}
        required_req_columns = {"id", "text", "created_at"}
        if not required_req_columns.issubset(req_columns):
            raise ProjectNotFoundError("requirements table missing required columns")

    def _save_project_metadata(self, conn: sqlite3.Connection) -> None:
        """Save project metadata to the database."""
        data = self._project.to_dict()
        for key, value in data.items():
            if value is not None:
                conn.execute(
                    "INSERT INTO project_metadata (key, value) VALUES (?, ?)", (key, value)
                )

    def _load_project_metadata(self, conn: sqlite3.Connection) -> None:
        """Load project metadata from the database."""
        cursor = conn.execute("SELECT key, value FROM project_metadata")
        data = {row["key"]: row["value"] for row in cursor.fetchall()}

        # Validate required metadata fields
        required_fields = {"id", "name", "created_at", "updated_at"}
        missing_fields = required_fields - set(data.keys())
        if missing_fields:
            raise ProjectNotFoundError(
                f"Project metadata missing required fields: {missing_fields}"
            )

        # Validate timestamps are valid ISO format
        for field in ("created_at", "updated_at"):
            if field in data:
                try:
                    from datetime import datetime

                    datetime.fromisoformat(data[field])
                except ValueError as e:
                    raise ProjectNotFoundError(
                        f"Invalid timestamp in project metadata ({field}): {e}"
                    ) from e

        # Always use the actual project directory (from constructor) instead of stored one
        # This handles cases where the project directory was moved
        data["project_dir"] = str(self._project.project_dir)
        self._project = Project.from_dict(data)

    def save_project(self) -> None:
        """Save current project metadata to the database."""
        try:
            with self._get_connection() as conn:
                conn.execute("DELETE FROM project_metadata")
                self._save_project_metadata(conn)
        except sqlite3.Error as e:
            raise DatabaseError(f"Failed to save project metadata: {e}") from e

    def add_requirement(self, requirement: Requirement) -> None:
        """Add a requirement to the project database.

        Args:
            requirement: The Requirement to persist.

        Raises:
            DatabaseError: If the requirement cannot be saved.
        """
        try:
            with self._get_connection() as conn:
                conn.execute(
                    "INSERT INTO requirements (id, text, created_at) VALUES (?, ?, ?)",
                    (requirement.id, requirement.text, requirement.created_at.isoformat()),
                )
        except sqlite3.IntegrityError as e:
            raise DatabaseError(f"Requirement with ID {requirement.id} already exists") from e
        except sqlite3.Error as e:
            raise DatabaseError(f"Failed to add requirement: {e}") from e

    def get_requirements(self) -> list[Requirement]:
        """Get all requirements from the project database.

        Returns:
            List of requirements in order of creation (numeric ID ordering).

        Raises:
            DatabaseError: If reading requirements fails or timestamps are invalid/missing.
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.execute(
                    "SELECT id, text, created_at FROM requirements "
                    "ORDER BY CAST(SUBSTR(id, 5) AS INTEGER)"
                )
                requirements = []
                for row in cursor.fetchall():
                    created_at = row["created_at"]
                    if not created_at:
                        raise DatabaseError(f"Missing timestamp in requirement {row['id']}")
                    from datetime import datetime

                    try:
                        req = Requirement(
                            id=row["id"],
                            text=row["text"],
                            created_at=datetime.fromisoformat(created_at),
                        )
                    except ValueError as e:
                        raise DatabaseError(
                            f"Invalid timestamp in requirement {row['id']}: {e}"
                        ) from e
                    requirements.append(req)
                return requirements
        except sqlite3.Error as e:
            raise DatabaseError(f"Failed to get requirements: {e}") from e

    def get_requirement_by_id(self, req_id: str) -> Requirement | None:
        """Get a specific requirement by ID.

        Args:
            req_id: The requirement identifier.

        Returns:
            The Requirement if found, None otherwise.

        Raises:
            DatabaseError: If the query fails or timestamp is invalid/missing.
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.execute(
                    "SELECT id, text, created_at FROM requirements WHERE id = ?", (req_id,)
                )
                row = cursor.fetchone()
                if row:
                    created_at = row["created_at"]
                    if not created_at:
                        raise DatabaseError(f"Missing timestamp in requirement {req_id}")
                    from datetime import datetime

                    try:
                        return Requirement(
                            id=row["id"],
                            text=row["text"],
                            created_at=datetime.fromisoformat(created_at),
                        )
                    except ValueError as e:
                        raise DatabaseError(
                            f"Invalid timestamp in requirement {req_id}: {e}"
                        ) from e
                return None
        except sqlite3.Error as e:
            raise DatabaseError(f"Failed to get requirement: {e}") from e

    def _validate_requirement_id_format(self, req_id: str) -> int:
        """Validate requirement ID format and extract numeric part.

        Args:
            req_id: The requirement identifier.

        Returns:
            The numeric part of the ID.

        Raises:
            DatabaseError: If the ID format is invalid.
        """
        # Full-string validation: must match REQ-XXXX where XXXX is exactly 4 digits
        # representing a positive integer (REQ-0001 through REQ-9999, REQ-10000, etc.)
        match = re.fullmatch(r"REQ-(\d+)", req_id)
        if not match:
            raise DatabaseError(f"Malformed requirement ID '{req_id}'")
        num = int(match.group(1))
        if num <= 0 or req_id != f"REQ-{num:04d}":
            raise DatabaseError(f"Malformed requirement ID '{req_id}'")
        return num

    def get_next_requirement_number(self) -> int:
        """Get the next requirement sequence number.

        Returns:
            The next number to use for REQ-XXXX format.

        Raises:
            DatabaseError: If the query fails or any requirement ID is malformed.
        """
        try:
            with self._get_connection() as conn:
                # Get all requirement IDs to validate format
                cursor = conn.execute("SELECT id FROM requirements")
                max_num = 0
                for row in cursor.fetchall():
                    num = self._validate_requirement_id_format(row["id"])
                    if num > max_num:
                        max_num = num
                return max_num + 1
        except sqlite3.Error as e:
            raise DatabaseError(f"Failed to get next requirement number: {e}") from e

    def requirement_exists(self, req_id: str) -> bool:
        """Check if a requirement with the given ID exists.

        Args:
            req_id: The requirement identifier.

        Returns:
            True if the requirement exists, False otherwise.

        Raises:
            DatabaseError: If the query fails.
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.execute("SELECT 1 FROM requirements WHERE id = ?", (req_id,))
                return cursor.fetchone() is not None
        except sqlite3.Error as e:
            raise DatabaseError(f"Failed to check requirement existence: {e}") from e

    @property
    def project(self) -> Project:
        """Get the managed project."""
        return self._project
