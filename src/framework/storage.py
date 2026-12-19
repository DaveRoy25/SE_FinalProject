"""SQLite-based persistent storage for framework projects.

This module provides the ProjectStorage class for managing project databases
and requirement persistence using Python's built-in sqlite3 module.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime

import numpy as np

from framework.embedding import get_embedding_dimension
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


class CorruptedEmbeddingError(DatabaseError):
    """Raised when a stored embedding fails validation.

    This indicates the embedding data in the database is corrupted or invalid
    (e.g., non-finite values, wrong dimension, zero norm, not unit length,
    wrong dtype, corrupted blob, etc.).
    """

    pass


class ProjectStorage:
    """Manages SQLite database for a single framework project.

    Each project has its own directory and SQLite database file.
    This class handles all database operations for requirements and project metadata.
    """

    SCHEMA_VERSION = 3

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

            CREATE TABLE requirement_embeddings (
                requirement_id TEXT PRIMARY KEY,
                model_name TEXT NOT NULL,
                model_revision TEXT NOT NULL,
                text_hash TEXT NOT NULL,
                dimension INTEGER NOT NULL,
                embedding_blob BLOB NOT NULL,
                preprocessing_version INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (requirement_id) REFERENCES requirements (id) ON DELETE CASCADE
            );

            INSERT INTO schema_info (version) VALUES ({self.SCHEMA_VERSION});
            INSERT INTO project_metadata (key, value) VALUES ('req_sequence', '0');
        """)

    def _validate_schema(self, conn: sqlite3.Connection) -> None:
        """Validate that the database has the expected schema, migrating if needed."""
        # Validate schema_info table columns first (before querying)
        cursor = conn.execute("PRAGMA table_info(schema_info)")
        schema_columns = {row["name"] for row in cursor.fetchall()}
        if "version" not in schema_columns:
            raise ProjectNotFoundError("schema_info table missing version column")

        cursor = conn.execute("SELECT version FROM schema_info")
        row = cursor.fetchone()
        if not row:
            raise ProjectNotFoundError("schema_info table is empty")

        current_version = row["version"]
        if current_version > self.SCHEMA_VERSION:
            raise ProjectNotFoundError(
                f"Database schema version {current_version} is newer than "
                f"supported version {self.SCHEMA_VERSION}"
            )

        # Migrate if needed
        if current_version < self.SCHEMA_VERSION:
            self._migrate_schema(conn, current_version)

        # Verify required tables exist
        cursor = conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name IN "
            "('project_metadata', 'requirements', 'requirement_embeddings')"
        )
        tables = {row["name"] for row in cursor.fetchall()}
        required_tables = {"project_metadata", "requirements", "requirement_embeddings"}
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

        # Validate requirement_embeddings table columns
        cursor = conn.execute("PRAGMA table_info(requirement_embeddings)")
        emb_columns = {row["name"] for row in cursor.fetchall()}
        required_emb_columns = {
            "requirement_id",
            "model_name",
            "model_revision",
            "text_hash",
            "dimension",
            "embedding_blob",
            "preprocessing_version",
            "created_at",
        }
        if not required_emb_columns.issubset(emb_columns):
            raise ProjectNotFoundError("requirement_embeddings table missing required columns")

    def _validate_v1_schema(self, conn: sqlite3.Connection) -> None:
        """Validate that the database has a valid v1 schema before migration.

        Args:
            conn: Database connection.

        Raises:
            DatabaseError: If schema is not valid v1.
        """
        # Verify required v1 tables exist
        cursor = conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name IN ('project_metadata', 'requirements')"
        )
        tables = {row["name"] for row in cursor.fetchall()}
        required_tables = {"project_metadata", "requirements"}
        if not required_tables.issubset(tables):
            raise DatabaseError("Database missing required v1 tables")

        # Validate project_metadata table columns
        cursor = conn.execute("PRAGMA table_info(project_metadata)")
        metadata_columns = {row["name"] for row in cursor.fetchall()}
        required_metadata_columns = {"key", "value"}
        if not required_metadata_columns.issubset(metadata_columns):
            raise DatabaseError("project_metadata table missing required columns")

        # Validate requirements table columns
        cursor = conn.execute("PRAGMA table_info(requirements)")
        req_columns = {row["name"] for row in cursor.fetchall()}
        required_req_columns = {"id", "text", "created_at"}
        if not required_req_columns.issubset(req_columns):
            raise DatabaseError("requirements table missing required columns")

        # Verify schema_info has version 1
        cursor = conn.execute("SELECT version FROM schema_info")
        row = cursor.fetchone()
        if not row or row["version"] != 1:
            raise DatabaseError("schema_info does not have version 1")

    def _validate_v2_schema(self, conn: sqlite3.Connection) -> None:
        """Validate that the database has a valid v2 schema before migration to v3.

        Args:
            conn: Database connection.

        Raises:
            DatabaseError: If schema is not valid v2.
        """
        # Verify required v2 tables exist
        cursor = conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name IN "
            "('project_metadata', 'requirements', 'requirement_embeddings')"
        )
        tables = {row["name"] for row in cursor.fetchall()}
        required_tables = {"project_metadata", "requirements", "requirement_embeddings"}
        if not required_tables.issubset(tables):
            raise DatabaseError("Database missing required v2 tables")

        # Validate requirement_embeddings table columns (v2 schema without preprocessing_version)
        cursor = conn.execute("PRAGMA table_info(requirement_embeddings)")
        emb_columns = {row["name"] for row in cursor.fetchall()}
        required_emb_columns = {
            "requirement_id",
            "model_name",
            "model_revision",
            "text_hash",
            "dimension",
            "embedding_blob",
            "created_at",
        }
        if not required_emb_columns.issubset(emb_columns):
            raise DatabaseError("requirement_embeddings table missing required v2 columns")

        # Verify schema_info has version 2
        cursor = conn.execute("SELECT version FROM schema_info")
        row = cursor.fetchone()
        if not row or row["version"] != 2:
            raise DatabaseError("schema_info does not have version 2")

    def _migrate_schema(self, conn: sqlite3.Connection, from_version: int) -> None:
        """Migrate database schema from an older version.

        Uses explicit transaction to ensure atomicity (no implicit commit from executescript).

        Args:
            conn: Database connection.
            from_version: The current schema version to migrate from.

        Raises:
            DatabaseError: If migration fails.
        """
        if from_version == 1 and self.SCHEMA_VERSION >= 2:
            # Migration from v1 to v2: add requirement_embeddings table
            # Validate v1 schema first
            self._validate_v1_schema(conn)

            # Use explicit transaction for atomicity
            try:
                conn.execute("BEGIN IMMEDIATE TRANSACTION")
                conn.execute("""
                    CREATE TABLE requirement_embeddings (
                        requirement_id TEXT PRIMARY KEY,
                        model_name TEXT NOT NULL,
                        model_revision TEXT NOT NULL,
                        text_hash TEXT NOT NULL,
                        dimension INTEGER NOT NULL,
                        embedding_blob BLOB NOT NULL,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (requirement_id) REFERENCES requirements (id) ON DELETE CASCADE
                    )
                """)
                conn.execute("UPDATE schema_info SET version = 2")
                # Initialize req_sequence to max existing requirement ID
                cursor = conn.execute("SELECT id FROM requirements")
                max_num = 0
                for row in cursor.fetchall():
                    num = self._validate_requirement_id_format(row["id"])
                    if num > max_num:
                        max_num = num
                conn.execute(
                    "INSERT INTO project_metadata (key, value) VALUES ('req_sequence', ?)",
                    (str(max_num),),
                )
                conn.execute("COMMIT")
            except sqlite3.Error as e:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise DatabaseError(f"Failed to migrate schema from v1 to v2: {e}") from e

            # If target is v3, continue with v2 to v3 migration
            if self.SCHEMA_VERSION == 3:
                from_version = 2
            else:
                return

        if from_version == 2 and self.SCHEMA_VERSION == 3:
            # Migration from v2 to v3: add preprocessing_version column
            # Validate v2 schema first
            self._validate_v2_schema(conn)

            # Use explicit transaction for atomicity
            try:
                conn.execute("BEGIN IMMEDIATE TRANSACTION")
                # Add preprocessing_version column with default value 0 for legacy embeddings
                # (0 represents unknown preprocessing version)
                conn.execute("""
                    ALTER TABLE requirement_embeddings
                    ADD COLUMN preprocessing_version INTEGER NOT NULL DEFAULT 0
                """)
                conn.execute("UPDATE schema_info SET version = 3")
                # Initialize req_sequence if not present (for databases created before this feature)
                cursor = conn.execute(
                    "SELECT value FROM project_metadata WHERE key = 'req_sequence'"
                )
                if cursor.fetchone() is None:
                    # Compute max existing requirement ID
                    cursor = conn.execute("SELECT id FROM requirements")
                    max_num = 0
                    for row in cursor.fetchall():
                        num = self._validate_requirement_id_format(row["id"])
                        if num > max_num:
                            max_num = num
                    conn.execute(
                        "INSERT INTO project_metadata (key, value) VALUES ('req_sequence', ?)",
                        (str(max_num),),
                    )
                conn.execute("COMMIT")
            except sqlite3.Error as e:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise DatabaseError(f"Failed to migrate schema from v2 to v3: {e}") from e
        else:
            raise DatabaseError(
                f"Unsupported schema migration from version {from_version} to {self.SCHEMA_VERSION}"
            )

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

        # Initialize req_sequence if not present (for v3 databases created before this feature)
        cursor = conn.execute("SELECT value FROM project_metadata WHERE key = 'req_sequence'")
        row = cursor.fetchone()
        if row is None:
            # Compute max existing requirement ID
            cursor = conn.execute("SELECT id FROM requirements")
            max_num = 0
            for req_row in cursor.fetchall():
                num = self._validate_requirement_id_format(req_row["id"])
                if num > max_num:
                    max_num = num
            conn.execute(
                "INSERT INTO project_metadata (key, value) VALUES ('req_sequence', ?)",
                (str(max_num),),
            )
        else:
            # Validate counter value - must be non-negative integer
            try:
                counter_value = int(row["value"])
                if counter_value < 0:
                    raise DatabaseError(f"Malformed req_sequence value: {row['value']}")
            except ValueError as e:
                raise DatabaseError(f"Malformed req_sequence value: {row['value']}") from e

        # Validate all existing requirement IDs for data integrity
        cursor = conn.execute("SELECT id FROM requirements")
        for req_row in cursor.fetchall():
            self._validate_requirement_id_format(req_row["id"])

        # Always use the actual project directory (from constructor) instead of stored one
        # This handles cases where the project directory was moved
        data["project_dir"] = str(self._project.project_dir)
        self._project = Project.from_dict(data)

    def save_project(self) -> None:
        """Save current project metadata to the database."""
        try:
            with self._get_connection() as conn:
                # Read current counter from database to preserve it
                cursor = conn.execute(
                    "SELECT value FROM project_metadata WHERE key = 'req_sequence'"
                )
                row = cursor.fetchone()
                if row is None:
                    raise DatabaseError("req_sequence counter missing from project_metadata")
                try:
                    req_sequence = int(row["value"])
                except ValueError as e:
                    raise DatabaseError(f"Malformed req_sequence value: {row['value']}") from e

                # Update counter in place (preserves it)
                conn.execute(
                    "UPDATE project_metadata SET value = ? WHERE key = 'req_sequence'",
                    (str(req_sequence),),
                )
                # Update other metadata
                conn.execute("DELETE FROM project_metadata WHERE key != 'req_sequence'")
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
        # Extract numeric part from requirement ID to potentially update counter
        req_num = self._validate_requirement_id_format(requirement.id)

        try:
            with self._get_connection() as conn:
                conn.execute("BEGIN IMMEDIATE TRANSACTION")
                try:
                    conn.execute(
                        "INSERT INTO requirements (id, text, created_at) VALUES (?, ?, ?)",
                        (requirement.id, requirement.text, requirement.created_at.isoformat()),
                    )
                    # Read current counter and advance atomically
                    cursor = conn.execute(
                        "SELECT value FROM project_metadata WHERE key = 'req_sequence'"
                    )
                    row = cursor.fetchone()
                    if row is None:
                        raise DatabaseError("req_sequence counter missing from project_metadata")
                    try:
                        current_counter = int(row["value"])
                    except ValueError as e:
                        raise DatabaseError(f"Malformed req_sequence value: {row['value']}") from e

                    new_counter = max(current_counter, req_num)
                    conn.execute(
                        "UPDATE project_metadata SET value = ? WHERE key = 'req_sequence'",
                        (str(new_counter),),
                    )
                    conn.execute("COMMIT")
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
        except sqlite3.IntegrityError as e:
            # Distinguish between duplicate requirement ID and trigger abort on counter UPDATE
            error_msg = str(e).lower()
            if "already exists" in error_msg or "unique constraint failed" in error_msg:
                if "requirements" in error_msg or "requirement_id" in error_msg:
                    raise DatabaseError(
                        f"Requirement with ID {requirement.id} already exists"
                    ) from e
            # Re-raise other integrity errors (e.g., trigger aborts) with original message
            raise DatabaseError(f"Database integrity error: {e}") from e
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
            DatabaseError: If the database is not open/initialized or counter is missing/malformed.
        """
        if not self._db_path.exists():
            raise DatabaseError(
                f"Database not found at {self._db_path}. Use initialize() to create a new project."
            )
        try:
            with self._get_connection() as conn:
                cursor = conn.execute(
                    "SELECT value FROM project_metadata WHERE key = 'req_sequence'"
                )
                row = cursor.fetchone()
                if row is None:
                    raise DatabaseError("req_sequence counter missing from project_metadata")
                try:
                    return int(row["value"]) + 1
                except ValueError as e:
                    raise DatabaseError(f"Malformed req_sequence value: {row['value']}") from e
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

    def _compute_text_hash(self, text: str) -> str:
        """Compute SHA-256 hash of requirement text for change detection.

        Args:
            text: The requirement text.

        Returns:
            Hex-encoded SHA-256 hash.
        """
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _validate_embedding(self, embedding: np.ndarray) -> None:
        """Validate an embedding array against the configured model dimension.

        Args:
            embedding: The embedding to validate.

        Raises:
            CorruptedEmbeddingError: If embedding is invalid.
        """
        expected_dim = get_embedding_dimension()

        if not isinstance(embedding, np.ndarray):
            raise CorruptedEmbeddingError(f"Expected numpy array, got {type(embedding).__name__}")

        if embedding.ndim != 1:
            raise CorruptedEmbeddingError(f"Expected 1D embedding, got {embedding.ndim}D array")

        if embedding.shape[0] != expected_dim:
            raise CorruptedEmbeddingError(
                f"Expected embedding dimension {expected_dim}, got {embedding.shape[0]}"
            )

        if embedding.dtype != np.float32:
            raise CorruptedEmbeddingError(f"Expected float32 embedding, got {embedding.dtype}")

        if not np.isfinite(embedding).all():
            raise CorruptedEmbeddingError("Embedding contains non-finite values (NaN or Inf)")

        norm = np.linalg.norm(embedding)
        if norm == 0:
            raise CorruptedEmbeddingError("Embedding has zero norm")

        if not np.isclose(norm, 1.0, rtol=1e-5):
            raise CorruptedEmbeddingError("Embedding is not unit length")

    def _deserialize_embedding(
        self, embedding_bytes: bytes, stored_dimension: int, requirement_id: str
    ) -> np.ndarray:
        """Deserialize and validate an embedding from BLOB.

        Args:
            embedding_bytes: The serialized embedding bytes.
            stored_dimension: The dimension stored in the database.
            requirement_id: The requirement ID (for error messages).

        Returns:
            Validated embedding array.

        Raises:
            CorruptedEmbeddingError: If BLOB is corrupted, dimension mismatch,
            or embedding is invalid.
        """
        expected_dim = get_embedding_dimension()
        expected_byte_length = expected_dim * 4  # float32 = 4 bytes

        # Reject non-BLOB values (None, text, etc.)
        if not isinstance(embedding_bytes, (bytes, bytearray, memoryview)):
            raise CorruptedEmbeddingError(
                f"Corrupted embedding for {requirement_id}: "
                f"expected BLOB, got {type(embedding_bytes).__name__}"
            )

        # Validate stored dimension matches configured model dimension
        if stored_dimension != expected_dim:
            raise CorruptedEmbeddingError(
                f"Corrupted embedding for {requirement_id}: "
                f"stored dimension {stored_dimension} does not match "
                f"configured model dimension {expected_dim}"
            )

        if len(embedding_bytes) != expected_byte_length:
            raise CorruptedEmbeddingError(
                f"Corrupted embedding for {requirement_id}: "
                f"expected {expected_byte_length} bytes, got {len(embedding_bytes)}"
            )

        # Deserialize as little-endian float32 (explicit byte order)
        embedding = np.frombuffer(embedding_bytes, dtype="<f4")
        self._validate_embedding(embedding)
        return embedding

    def save_embedding(
        self,
        requirement_id: str,
        model_name: str,
        model_revision: str,
        embedding: np.ndarray,
        *,
        expected_text_hash: str,
    ) -> None:
        """Save or update an embedding for a requirement.

        Args:
            requirement_id: The requirement identifier.
            model_name: Name of the embedding model
            (e.g., "sentence-transformers/all-MiniLM-L6-v2").
            model_revision: Exact model revision/commit hash.
            embedding: Normalized float32 embedding vector.
            expected_text_hash: SHA-256 hash of the requirement text used for encoding.
                Must match the current requirement text in the database.

        Raises:
            DatabaseError: If requirement doesn't exist, embedding is invalid,
                expected_text_hash doesn't match current requirement text, or save fails.
        """
        # Validate embedding first (can be done outside transaction)
        self._validate_embedding(embedding)

        # Serialize embedding to bytes as little-endian float32 (explicit byte order)
        embedding_bytes = embedding.astype("<f4", copy=False).tobytes()

        # Get preprocessing version from embedding module
        from framework.embedding import get_preprocessing_version

        preprocessing_version = get_preprocessing_version()

        try:
            with self._get_connection() as conn:
                # Use BEGIN IMMEDIATE to lock the database for this transaction
                # This prevents other writers from modifying the requirement text
                # between our read and write
                conn.execute("BEGIN IMMEDIATE TRANSACTION")

                try:
                    # Retrieve requirement text within the same transaction
                    cursor = conn.execute(
                        "SELECT text FROM requirements WHERE id = ?", (requirement_id,)
                    )
                    row = cursor.fetchone()
                    if row is None:
                        raise DatabaseError(f"Requirement {requirement_id} does not exist")

                    # Compute current text hash and verify against expected_text_hash
                    current_text_hash = self._compute_text_hash(row["text"])
                    if current_text_hash != expected_text_hash:
                        raise DatabaseError(
                            "Requirement text changed between encoding and persistence "
                            f"for {requirement_id}. Expected hash: {expected_text_hash}, "
                            f"current hash: {current_text_hash}"
                        )

                    # Perform the embedding upsert
                    conn.execute(
                        """
                        INSERT INTO requirement_embeddings
                        (requirement_id, model_name, model_revision, text_hash,
                         dimension, embedding_blob, preprocessing_version, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(requirement_id) DO UPDATE SET
                            model_name = excluded.model_name,
                            model_revision = excluded.model_revision,
                            text_hash = excluded.text_hash,
                            dimension = excluded.dimension,
                            embedding_blob = excluded.embedding_blob,
                            preprocessing_version = excluded.preprocessing_version,
                            created_at = excluded.created_at
                        """,
                        (
                            requirement_id,
                            model_name,
                            model_revision,
                            current_text_hash,
                            get_embedding_dimension(),
                            embedding_bytes,
                            preprocessing_version,
                            datetime.now().isoformat(),
                        ),
                    )

                    conn.execute("COMMIT")
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
        except sqlite3.Error as e:
            raise DatabaseError(f"Failed to save embedding: {e}") from e

    def save_requirement_and_embedding(
        self,
        requirement: Requirement,
        model_name: str,
        model_revision: str,
        embedding: np.ndarray,
    ) -> None:
        """Save a requirement and its embedding atomically in a single transaction.

        This method ensures that both the requirement and its embedding are persisted
        together, with rollback on any failure. The embedding is validated before
        the transaction begins.

        Args:
            requirement: The Requirement to persist.
            model_name: Name of the embedding model.
            model_revision: Exact model revision/commit hash.
            embedding: Normalized float32 embedding vector.

        Raises:
            DatabaseError: If requirement already exists, embedding is invalid,
                or save fails.
        """
        # Validate embedding first (can be done outside transaction)
        self._validate_embedding(embedding)

        # Extract numeric part from requirement ID to potentially update counter
        req_num = self._validate_requirement_id_format(requirement.id)

        # Serialize embedding to bytes as little-endian float32 (explicit byte order)
        embedding_bytes = embedding.astype("<f4", copy=False).tobytes()

        # Get preprocessing version from embedding module
        from framework.embedding import get_preprocessing_version

        preprocessing_version = get_preprocessing_version()

        # Compute text hash for the requirement
        text_hash = self._compute_text_hash(requirement.text)

        try:
            with self._get_connection() as conn:
                # Use BEGIN IMMEDIATE to lock the database for this transaction
                conn.execute("BEGIN IMMEDIATE TRANSACTION")

                try:
                    # Insert the requirement
                    conn.execute(
                        "INSERT INTO requirements (id, text, created_at) VALUES (?, ?, ?)",
                        (requirement.id, requirement.text, requirement.created_at.isoformat()),
                    )

                    # Insert the embedding
                    conn.execute(
                        """
                        INSERT INTO requirement_embeddings
                        (requirement_id, model_name, model_revision, text_hash,
                         dimension, embedding_blob, preprocessing_version, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            requirement.id,
                            model_name,
                            model_revision,
                            text_hash,
                            get_embedding_dimension(),
                            embedding_bytes,
                            preprocessing_version,
                            datetime.now().isoformat(),
                        ),
                    )

                    # Read current counter and advance atomically
                    cursor = conn.execute(
                        "SELECT value FROM project_metadata WHERE key = 'req_sequence'"
                    )
                    row = cursor.fetchone()
                    if row is None:
                        raise DatabaseError("req_sequence counter missing from project_metadata")
                    try:
                        current_counter = int(row["value"])
                    except ValueError as e:
                        raise DatabaseError(f"Malformed req_sequence value: {row['value']}") from e

                    new_counter = max(current_counter, req_num)
                    conn.execute(
                        "UPDATE project_metadata SET value = ? WHERE key = 'req_sequence'",
                        (str(new_counter),),
                    )

                    conn.execute("COMMIT")
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
        except sqlite3.IntegrityError as e:
            # Check if this is a duplicate requirement ID error vs a trigger abort
            error_msg = str(e).lower()
            if "already exists" in error_msg or "unique constraint failed" in error_msg:
                if "requirements" in error_msg or "requirement_id" in error_msg:
                    raise DatabaseError(
                        f"Requirement with ID {requirement.id} already exists"
                    ) from e
            # Re-raise other integrity errors (e.g., trigger aborts) with original message
            raise DatabaseError(f"Database integrity error: {e}") from e
        except sqlite3.Error as e:
            raise DatabaseError(f"Failed to save requirement and embedding: {e}") from e

    def get_embedding(self, requirement_id: str) -> tuple[np.ndarray, str, str, str, int] | None:
        """Get the embedding for a requirement.

        Args:
            requirement_id: The requirement identifier.

        Returns:
            Tuple of (embedding, model_name, model_revision, text_hash,
            preprocessing_version) if found, None otherwise.

        Raises:
            DatabaseError: If query fails or embedding is corrupted.
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.execute(
                    """
                    SELECT embedding_blob, model_name, model_revision,
                           text_hash, dimension, preprocessing_version
                    FROM requirement_embeddings
                    WHERE requirement_id = ?
                    """,
                    (requirement_id,),
                )
                row = cursor.fetchone()
                if row is None:
                    return None

                embedding_bytes = row["embedding_blob"]
                model_name = row["model_name"]
                model_revision = row["model_revision"]
                text_hash = row["text_hash"]
                stored_dimension = row["dimension"]
                preprocessing_version = row["preprocessing_version"]

                # Deserialize and validate embedding
                embedding = self._deserialize_embedding(
                    embedding_bytes, stored_dimension, requirement_id
                )

                return embedding, model_name, model_revision, text_hash, preprocessing_version
        except sqlite3.Error as e:
            raise DatabaseError(f"Failed to get embedding: {e}") from e

    def delete_requirement(self, requirement_id: str) -> bool:
        """Delete a requirement and its associated embedding atomically.

        Uses a single database transaction to ensure atomicity. The foreign key
        cascade (ON DELETE CASCADE) on requirement_embeddings.requirement_id
        automatically deletes the associated embedding.

        Args:
            requirement_id: The requirement identifier.

        Returns:
            True if the requirement was deleted, False if it did not exist.

        Raises:
            DatabaseError: If deletion fails.
        """
        try:
            with self._get_connection() as conn:
                # Use BEGIN IMMEDIATE to lock the database for this transaction
                conn.execute("BEGIN IMMEDIATE TRANSACTION")

                try:
                    # Delete the requirement - cascade will delete embedding
                    cursor = conn.execute(
                        "DELETE FROM requirements WHERE id = ?",
                        (requirement_id,),
                    )
                    deleted = cursor.rowcount > 0

                    conn.execute("COMMIT")
                    return deleted
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
        except sqlite3.Error as e:
            raise DatabaseError(f"Failed to delete requirement: {e}") from e

    def delete_embedding(self, requirement_id: str) -> bool:
        """Delete the embedding for a requirement.

        Args:
            requirement_id: The requirement identifier.

        Returns:
            True if an embedding was deleted, False if none existed.

        Raises:
            DatabaseError: If deletion fails.
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.execute(
                    "DELETE FROM requirement_embeddings WHERE requirement_id = ?",
                    (requirement_id,),
                )
                return cursor.rowcount > 0
        except sqlite3.Error as e:
            raise DatabaseError(f"Failed to delete embedding: {e}") from e

    def get_all_embeddings(self) -> list[tuple[str, np.ndarray, str, str, str, int]]:
        """Get all embeddings in the project.

        Returns:
            List of tuples (requirement_id, embedding, model_name,
            model_revision, text_hash, preprocessing_version).

        Raises:
            DatabaseError: If query fails or any embedding is corrupted.
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.execute(
                    """
                    SELECT requirement_id, embedding_blob, model_name,
                           model_revision, text_hash, dimension,
                           preprocessing_version
                    FROM requirement_embeddings
                    ORDER BY requirement_id
                    """
                )
                results = []
                for row in cursor.fetchall():
                    requirement_id = row["requirement_id"]
                    embedding_bytes = row["embedding_blob"]
                    model_name = row["model_name"]
                    model_revision = row["model_revision"]
                    text_hash = row["text_hash"]
                    stored_dimension = row["dimension"]
                    preprocessing_version = row["preprocessing_version"]

                    embedding = self._deserialize_embedding(
                        embedding_bytes, stored_dimension, requirement_id
                    )

                    results.append(
                        (
                            requirement_id,
                            embedding,
                            model_name,
                            model_revision,
                            text_hash,
                            preprocessing_version,
                        )
                    )
                return results
        except sqlite3.Error as e:
            raise DatabaseError(f"Failed to get all embeddings: {e}") from e

    def get_embeddings_for_model(
        self, model_name: str, model_revision: str
    ) -> list[tuple[str, np.ndarray, str, int]]:
        """Get all embeddings for a specific model and revision.

        Args:
            model_name: The model name.
            model_revision: The model revision.

        Returns:
            List of tuples (requirement_id, embedding, text_hash,
            preprocessing_version).

        Raises:
            DatabaseError: If query fails or any embedding is corrupted.
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.execute(
                    """
                    SELECT requirement_id, embedding_blob, text_hash,
                           dimension, preprocessing_version
                    FROM requirement_embeddings
                    WHERE model_name = ? AND model_revision = ?
                    ORDER BY requirement_id
                    """,
                    (model_name, model_revision),
                )
                results = []
                for row in cursor.fetchall():
                    requirement_id = row["requirement_id"]
                    embedding_bytes = row["embedding_blob"]
                    text_hash = row["text_hash"]
                    stored_dimension = row["dimension"]
                    preprocessing_version = row["preprocessing_version"]

                    embedding = self._deserialize_embedding(
                        embedding_bytes, stored_dimension, requirement_id
                    )

                    results.append((requirement_id, embedding, text_hash, preprocessing_version))
                return results
        except sqlite3.Error as e:
            raise DatabaseError(f"Failed to get embeddings for model: {e}") from e

    def get_embedding_matrix(
        self, model_name: str, model_revision: str
    ) -> tuple[np.ndarray, list[str], list[int]] | None:
        """Get embeddings as a matrix for similarity computation.

        Args:
            model_name: The model name.
            model_revision: The model revision.

        Returns:
            Tuple of (matrix, requirement_ids, preprocessing_versions)
            where matrix has shape (N, d), or None if no embeddings exist
            for this model/revision.

        Raises:
            DatabaseError: If query fails or embeddings are corrupted.
        """
        embeddings_data = self.get_embeddings_for_model(model_name, model_revision)
        if not embeddings_data:
            return None

        requirement_ids = [item[0] for item in embeddings_data]
        embeddings = [item[1] for item in embeddings_data]
        preprocessing_versions = [item[3] for item in embeddings_data]
        matrix = np.stack(embeddings, axis=0)  # Shape: (N, d)
        return matrix, requirement_ids, preprocessing_versions

    @property
    def project(self) -> Project:
        """Get the managed project."""
        return self._project
