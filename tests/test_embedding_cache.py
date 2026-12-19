"""Tests for the Embedding Cache Validity Detection module."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from framework.embedding import get_embedding_dimension, get_preprocessing_version
from framework.embedding_cache import (
    EmbeddingCacheEntry,
    EmbeddingCacheInspector,
    EmbeddingCacheManager,
    EmbeddingCacheStatus,
    EmbeddingCacheSynchronizer,
    EmbeddingCacheSynchronizerError,
)
from framework.embedding_index import EmbeddingIndex, EmbeddingIndexError
from framework.models.project import Project
from framework.models.requirements import Requirement
from framework.storage import CorruptedEmbeddingError, DatabaseError, ProjectStorage


class TestEmbeddingCacheInspector:
    """Tests for EmbeddingCacheInspector."""

    def _create_valid_embedding(self) -> np.ndarray:
        """Create a valid normalized float32 embedding with correct dimension."""
        dim = get_embedding_dimension()
        embedding = np.random.randn(dim).astype(np.float32)
        embedding = embedding / np.linalg.norm(embedding)
        return embedding

    def _create_project_with_requirements(
        self, tmp_path: Path, req_texts: list[str]
    ) -> ProjectStorage:
        """Create a project with requirements and return its storage."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        for i, text in enumerate(req_texts, 1):
            req = Requirement(id=f"REQ-{i:04d}", text=text)
            storage.add_requirement(req)

        return storage

    def _save_embedding_direct(
        self,
        storage: ProjectStorage,
        requirement_id: str,
        model_name: str,
        model_revision: str,
        text_hash: str,
        embedding: np.ndarray,
        preprocessing_version: int,
    ) -> None:
        """Save an embedding directly to the database (bypassing validation)."""
        import datetime

        embedding_bytes = embedding.astype("<f4", copy=False).tobytes()
        with storage._get_connection() as conn:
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
                    text_hash,
                    get_embedding_dimension(),
                    embedding_bytes,
                    preprocessing_version,
                    datetime.datetime.now().isoformat(),
                ),
            )

    def _compute_text_hash(self, text: str) -> str:
        """Compute SHA-256 hash of text."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def test_inspect_all_empty_repository(self, tmp_path: Path) -> None:
        """Inspecting an empty repository returns empty list."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        inspector = EmbeddingCacheInspector(storage)
        entries = inspector.inspect_all()

        assert entries == []

    def test_inspect_all_requirements_without_embeddings(self, tmp_path: Path) -> None:
        """Requirements without embeddings are classified as MISSING."""
        storage = self._create_project_with_requirements(
            tmp_path, ["The system shall save data.", "The system shall load data."]
        )

        inspector = EmbeddingCacheInspector(storage)
        entries = inspector.inspect_all()

        assert len(entries) == 2
        for entry in entries:
            assert entry.status == EmbeddingCacheStatus.MISSING
            assert entry.current_text_hash is not None
            assert entry.stored_text_hash is None

    def test_inspect_all_valid_embeddings(self, tmp_path: Path) -> None:
        """Requirements with matching embeddings are classified as VALID."""
        storage = self._create_project_with_requirements(
            tmp_path, ["The system shall save data.", "The system shall load data."]
        )

        # Save valid embeddings for both requirements
        from framework.embedding import get_model_name, get_model_revision

        for i in range(1, 3):
            req_id = f"REQ-{i:04d}"
            req = storage.get_requirement_by_id(req_id)
            text_hash = self._compute_text_hash(req.text)
            embedding = self._create_valid_embedding()

            self._save_embedding_direct(
                storage,
                req_id,
                get_model_name(),
                get_model_revision(),
                text_hash,
                embedding,
                get_preprocessing_version(),
            )

        inspector = EmbeddingCacheInspector(storage)
        entries = inspector.inspect_all()

        assert len(entries) == 2
        for entry in entries:
            assert entry.status == EmbeddingCacheStatus.VALID
            assert entry.stored_model_name == get_model_name()
            assert entry.stored_model_revision == get_model_revision()
            assert entry.stored_preprocessing_version == get_preprocessing_version()
            assert entry.stored_text_hash == entry.current_text_hash

    def test_inspect_all_stale_embeddings(self, tmp_path: Path) -> None:
        """Requirements with changed text are classified as STALE."""
        storage = self._create_project_with_requirements(
            tmp_path, ["The system shall save data.", "The system shall load data."]
        )

        # Save embeddings with original text hashes
        from framework.embedding import get_model_name, get_model_revision

        for i in range(1, 3):
            req_id = f"REQ-{i:04d}"
            req = storage.get_requirement_by_id(req_id)
            text_hash = self._compute_text_hash(req.text)
            embedding = self._create_valid_embedding()

            self._save_embedding_direct(
                storage,
                req_id,
                get_model_name(),
                get_model_revision(),
                text_hash,
                embedding,
                get_preprocessing_version(),
            )

        # Now modify requirement text directly in database
        with storage._get_connection() as conn:
            conn.execute(
                "UPDATE requirements SET text = ? WHERE id = ?",
                ("The system shall save data quickly.", "REQ-0001"),
            )

        inspector = EmbeddingCacheInspector(storage)
        entries = inspector.inspect_all()

        assert len(entries) == 2
        # REQ-0001 should be STALE (text changed)
        req1_entry = next(e for e in entries if e.requirement_id == "REQ-0001")
        assert req1_entry.status == EmbeddingCacheStatus.STALE
        assert req1_entry.stored_text_hash != req1_entry.current_text_hash

        # REQ-0002 should still be VALID
        req2_entry = next(e for e in entries if e.requirement_id == "REQ-0002")
        assert req2_entry.status == EmbeddingCacheStatus.VALID

    def test_inspect_all_incompatible_model_name(self, tmp_path: Path) -> None:
        """Embeddings with different model name are classified as INCOMPATIBLE."""
        storage = self._create_project_with_requirements(tmp_path, ["The system shall save data."])

        req = storage.get_requirement_by_id("REQ-0001")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_valid_embedding()

        self._save_embedding_direct(
            storage,
            "REQ-0001",
            "different-model/name",
            "some-revision",
            text_hash,
            embedding,
            get_preprocessing_version(),
        )

        inspector = EmbeddingCacheInspector(storage)
        entries = inspector.inspect_all()

        assert len(entries) == 1
        assert entries[0].status == EmbeddingCacheStatus.INCOMPATIBLE
        assert entries[0].stored_model_name == "different-model/name"

    def test_inspect_all_incompatible_model_revision(self, tmp_path: Path) -> None:
        """Embeddings with different model revision are classified as INCOMPATIBLE."""
        storage = self._create_project_with_requirements(tmp_path, ["The system shall save data."])

        req = storage.get_requirement_by_id("REQ-0001")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_valid_embedding()

        from framework.embedding import get_model_name

        self._save_embedding_direct(
            storage,
            "REQ-0001",
            get_model_name(),
            "different-revision-hash",
            text_hash,
            embedding,
            get_preprocessing_version(),
        )

        inspector = EmbeddingCacheInspector(storage)
        entries = inspector.inspect_all()

        assert len(entries) == 1
        assert entries[0].status == EmbeddingCacheStatus.INCOMPATIBLE
        assert entries[0].stored_model_revision == "different-revision-hash"

    def test_inspect_all_incompatible_preprocessing_version(self, tmp_path: Path) -> None:
        """Embeddings with different preprocessing version are classified as INCOMPATIBLE."""
        storage = self._create_project_with_requirements(tmp_path, ["The system shall save data."])

        req = storage.get_requirement_by_id("REQ-0001")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_valid_embedding()

        from framework.embedding import get_model_name, get_model_revision

        self._save_embedding_direct(
            storage,
            "REQ-0001",
            get_model_name(),
            get_model_revision(),
            text_hash,
            embedding,
            999,  # Different preprocessing version
        )

        inspector = EmbeddingCacheInspector(storage)
        entries = inspector.inspect_all()

        assert len(entries) == 1
        assert entries[0].status == EmbeddingCacheStatus.INCOMPATIBLE
        assert entries[0].stored_preprocessing_version == 999

    def test_inspect_all_corrupted_embedding_non_finite(self, tmp_path: Path) -> None:
        """Embeddings with NaN values are classified as CORRUPTED."""
        storage = self._create_project_with_requirements(tmp_path, ["The system shall save data."])

        req = storage.get_requirement_by_id("REQ-0001")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_valid_embedding()
        embedding[0] = np.nan  # Corrupt with NaN

        from framework.embedding import get_model_name, get_model_revision

        self._save_embedding_direct(
            storage,
            "REQ-0001",
            get_model_name(),
            get_model_revision(),
            text_hash,
            embedding,
            get_preprocessing_version(),
        )

        inspector = EmbeddingCacheInspector(storage)
        entries = inspector.inspect_all()

        assert len(entries) == 1
        assert entries[0].status == EmbeddingCacheStatus.CORRUPTED
        assert entries[0].error_message is not None

    def test_inspect_all_corrupted_embedding_wrong_dimension(self, tmp_path: Path) -> None:
        """Embeddings with wrong dimension are classified as CORRUPTED."""
        storage = self._create_project_with_requirements(tmp_path, ["The system shall save data."])

        req = storage.get_requirement_by_id("REQ-0001")
        text_hash = self._compute_text_hash(req.text)
        # Create embedding with wrong dimension
        embedding = np.random.randn(100).astype(np.float32)
        embedding = embedding / np.linalg.norm(embedding)

        from framework.embedding import get_model_name, get_model_revision

        self._save_embedding_direct(
            storage,
            "REQ-0001",
            get_model_name(),
            get_model_revision(),
            text_hash,
            embedding,
            get_preprocessing_version(),
        )

        inspector = EmbeddingCacheInspector(storage)
        entries = inspector.inspect_all()

        assert len(entries) == 1
        assert entries[0].status == EmbeddingCacheStatus.CORRUPTED

    def test_inspect_all_corrupted_embedding_zero_norm(self, tmp_path: Path) -> None:
        """Embeddings with zero norm are classified as CORRUPTED."""
        storage = self._create_project_with_requirements(tmp_path, ["The system shall save data."])

        req = storage.get_requirement_by_id("REQ-0001")
        text_hash = self._compute_text_hash(req.text)
        embedding = np.zeros(get_embedding_dimension(), dtype=np.float32)

        from framework.embedding import get_model_name, get_model_revision

        self._save_embedding_direct(
            storage,
            "REQ-0001",
            get_model_name(),
            get_model_revision(),
            text_hash,
            embedding,
            get_preprocessing_version(),
        )

        inspector = EmbeddingCacheInspector(storage)
        entries = inspector.inspect_all()

        assert len(entries) == 1
        assert entries[0].status == EmbeddingCacheStatus.CORRUPTED

    def test_inspect_all_corrupted_embedding_not_unit_length(self, tmp_path: Path) -> None:
        """Embeddings not unit length are classified as CORRUPTED."""
        storage = self._create_project_with_requirements(tmp_path, ["The system shall save data."])

        req = storage.get_requirement_by_id("REQ-0001")
        text_hash = self._compute_text_hash(req.text)
        embedding = np.ones(get_embedding_dimension(), dtype=np.float32)  # Not normalized

        from framework.embedding import get_model_name, get_model_revision

        self._save_embedding_direct(
            storage,
            "REQ-0001",
            get_model_name(),
            get_model_revision(),
            text_hash,
            embedding,
            get_preprocessing_version(),
        )

        inspector = EmbeddingCacheInspector(storage)
        entries = inspector.inspect_all()

        assert len(entries) == 1
        assert entries[0].status == EmbeddingCacheStatus.CORRUPTED

    def test_inspect_all_corrupted_embedding_wrong_dtype(self, tmp_path: Path) -> None:
        """Embeddings with wrong dtype stored in DB are classified as CORRUPTED."""
        storage = self._create_project_with_requirements(tmp_path, ["The system shall save data."])

        req = storage.get_requirement_by_id("REQ-0001")
        text_hash = self._compute_text_hash(req.text)
        # Create a valid embedding but manually corrupt the stored bytes to be float64
        embedding = self._create_valid_embedding()

        from framework.embedding import get_model_name, get_model_revision

        # Save valid embedding first
        self._save_embedding_direct(
            storage,
            "REQ-0001",
            get_model_name(),
            get_model_revision(),
            text_hash,
            embedding,
            get_preprocessing_version(),
        )

        # Now corrupt the stored blob to be float64 bytes (8 bytes per value instead of 4)
        embedding_float64 = embedding.astype(np.float64)
        corrupted_bytes = embedding_float64.tobytes()  # This will be 384 * 8 = 3072 bytes
        with storage._get_connection() as conn:
            conn.execute(
                "UPDATE requirement_embeddings SET embedding_blob = ? WHERE requirement_id = ?",
                (corrupted_bytes, "REQ-0001"),
            )

        inspector = EmbeddingCacheInspector(storage)
        entries = inspector.inspect_all()

        assert len(entries) == 1
        assert entries[0].status == EmbeddingCacheStatus.CORRUPTED

    def test_inspect_all_mixed_statuses(self, tmp_path: Path) -> None:
        """Repository with mixed embedding statuses classifies each correctly."""
        storage = self._create_project_with_requirements(
            tmp_path,
            [
                "The system shall save data.",  # REQ-0001 - VALID
                "The system shall load data.",  # REQ-0002 - MISSING
                "The system shall delete data.",  # REQ-0003 - STALE
                "The system shall update data.",  # REQ-0004 - INCOMPATIBLE (model)
                "The system shall query data.",  # REQ-0005 - INCOMPATIBLE (preprocessing)
                "The system shall backup data.",  # REQ-0006 - CORRUPTED
            ],
        )

        from framework.embedding import get_model_name, get_model_revision

        # REQ-0001: VALID
        req = storage.get_requirement_by_id("REQ-0001")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_valid_embedding()
        self._save_embedding_direct(
            storage,
            "REQ-0001",
            get_model_name(),
            get_model_revision(),
            text_hash,
            embedding,
            get_preprocessing_version(),
        )

        # REQ-0002: MISSING (no embedding saved)

        # REQ-0003: STALE (text changed)
        req = storage.get_requirement_by_id("REQ-0003")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_valid_embedding()
        self._save_embedding_direct(
            storage,
            "REQ-0003",
            get_model_name(),
            get_model_revision(),
            text_hash,
            embedding,
            get_preprocessing_version(),
        )
        with storage._get_connection() as conn:
            conn.execute(
                "UPDATE requirements SET text = ? WHERE id = ?",
                ("The system shall delete data permanently.", "REQ-0003"),
            )

        # REQ-0004: INCOMPATIBLE (different model)
        req = storage.get_requirement_by_id("REQ-0004")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_valid_embedding()
        self._save_embedding_direct(
            storage,
            "REQ-0004",
            "other-model/name",
            "rev1",
            text_hash,
            embedding,
            get_preprocessing_version(),
        )

        # REQ-0005: INCOMPATIBLE (different preprocessing version)
        req = storage.get_requirement_by_id("REQ-0005")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_valid_embedding()
        self._save_embedding_direct(
            storage, "REQ-0005", get_model_name(), get_model_revision(), text_hash, embedding, 999
        )

        # REQ-0006: CORRUPTED (NaN)
        req = storage.get_requirement_by_id("REQ-0006")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_valid_embedding()
        embedding[0] = np.nan
        self._save_embedding_direct(
            storage,
            "REQ-0006",
            get_model_name(),
            get_model_revision(),
            text_hash,
            embedding,
            get_preprocessing_version(),
        )

        inspector = EmbeddingCacheInspector(storage)
        entries = inspector.inspect_all()

        assert len(entries) == 6
        statuses = {e.requirement_id: e.status for e in entries}

        assert statuses["REQ-0001"] == EmbeddingCacheStatus.VALID
        assert statuses["REQ-0002"] == EmbeddingCacheStatus.MISSING
        assert statuses["REQ-0003"] == EmbeddingCacheStatus.STALE
        assert statuses["REQ-0004"] == EmbeddingCacheStatus.INCOMPATIBLE
        assert statuses["REQ-0005"] == EmbeddingCacheStatus.INCOMPATIBLE
        assert statuses["REQ-0006"] == EmbeddingCacheStatus.CORRUPTED

    def test_inspect_requirement_single(self, tmp_path: Path) -> None:
        """Inspecting a single requirement works correctly."""
        storage = self._create_project_with_requirements(tmp_path, ["The system shall save data."])

        from framework.embedding import get_model_name, get_model_revision

        req = storage.get_requirement_by_id("REQ-0001")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_valid_embedding()
        self._save_embedding_direct(
            storage,
            "REQ-0001",
            get_model_name(),
            get_model_revision(),
            text_hash,
            embedding,
            get_preprocessing_version(),
        )

        inspector = EmbeddingCacheInspector(storage)
        entry = inspector.inspect_requirement("REQ-0001")

        assert entry.requirement_id == "REQ-0001"
        assert entry.status == EmbeddingCacheStatus.VALID

    def test_inspect_requirement_nonexistent(self, tmp_path: Path) -> None:
        """Inspecting a nonexistent requirement returns MISSING."""
        storage = self._create_project_with_requirements(tmp_path, ["The system shall save data."])

        inspector = EmbeddingCacheInspector(storage)
        entry = inspector.inspect_requirement("REQ-9999")

        assert entry.requirement_id == "REQ-9999"
        assert entry.status == EmbeddingCacheStatus.MISSING

    def test_get_valid_requirement_ids(self, tmp_path: Path) -> None:
        """Getting valid requirement IDs returns only VALID ones."""
        storage = self._create_project_with_requirements(
            tmp_path,
            [
                "The system shall save data.",  # REQ-0001 - VALID
                "The system shall load data.",  # REQ-0002 - MISSING
            ],
        )

        from framework.embedding import get_model_name, get_model_revision

        req = storage.get_requirement_by_id("REQ-0001")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_valid_embedding()
        self._save_embedding_direct(
            storage,
            "REQ-0001",
            get_model_name(),
            get_model_revision(),
            text_hash,
            embedding,
            get_preprocessing_version(),
        )

        inspector = EmbeddingCacheInspector(storage)
        valid_ids = inspector.get_valid_requirement_ids()

        assert valid_ids == ["REQ-0001"]

    def test_get_invalid_requirement_ids(self, tmp_path: Path) -> None:
        """Getting invalid requirement IDs returns non-VALID ones."""
        storage = self._create_project_with_requirements(
            tmp_path,
            [
                "The system shall save data.",  # REQ-0001 - VALID
                "The system shall load data.",  # REQ-0002 - MISSING
            ],
        )

        from framework.embedding import get_model_name, get_model_revision

        req = storage.get_requirement_by_id("REQ-0001")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_valid_embedding()
        self._save_embedding_direct(
            storage,
            "REQ-0001",
            get_model_name(),
            get_model_revision(),
            text_hash,
            embedding,
            get_preprocessing_version(),
        )

        inspector = EmbeddingCacheInspector(storage)
        invalid_ids = inspector.get_invalid_requirement_ids()

        assert invalid_ids == ["REQ-0002"]

    def test_get_status_summary(self, tmp_path: Path) -> None:
        """Status summary returns correct counts."""
        storage = self._create_project_with_requirements(
            tmp_path,
            [
                "The system shall save data.",  # REQ-0001 - VALID
                "The system shall load data.",  # REQ-0002 - MISSING
            ],
        )

        from framework.embedding import get_model_name, get_model_revision

        req = storage.get_requirement_by_id("REQ-0001")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_valid_embedding()
        self._save_embedding_direct(
            storage,
            "REQ-0001",
            get_model_name(),
            get_model_revision(),
            text_hash,
            embedding,
            get_preprocessing_version(),
        )

        inspector = EmbeddingCacheInspector(storage)
        summary = inspector.get_status_summary()

        assert summary[EmbeddingCacheStatus.VALID] == 1
        assert summary[EmbeddingCacheStatus.MISSING] == 1
        assert summary[EmbeddingCacheStatus.STALE] == 0
        assert summary[EmbeddingCacheStatus.INCOMPATIBLE] == 0
        assert summary[EmbeddingCacheStatus.CORRUPTED] == 0

    def test_database_error_propagates(self, tmp_path: Path) -> None:
        """Database access failures propagate as DatabaseError."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        # Corrupt the database by deleting the requirements table
        with storage._get_connection() as conn:
            conn.execute("DROP TABLE requirements")

        inspector = EmbeddingCacheInspector(storage)

        with pytest.raises(DatabaseError):
            inspector.inspect_all()

    def test_database_error_propagates_not_classified_as_corrupted(self, tmp_path: Path) -> None:
        """DatabaseError from get_embedding() propagates, not classified as CORRUPTED.

        This is a regression test ensuring that true database access failures
        (e.g., connection issues, schema corruption) are not mistakenly caught
        and classified as CORRUPTED embeddings.
        """
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        # Add a requirement
        req = Requirement(id="REQ-0001", text="The system shall save data.")
        storage.add_requirement(req)

        # Corrupt the database by dropping the requirement_embeddings table
        # This will cause a DatabaseError (sqlite3.OperationalError) when
        # get_embedding() tries to query it, not a CorruptedEmbeddingError
        with storage._get_connection() as conn:
            conn.execute("DROP TABLE requirement_embeddings")

        inspector = EmbeddingCacheInspector(storage)

        # Should raise DatabaseError, not classify as CORRUPTED
        with pytest.raises(DatabaseError) as exc_info:
            inspector.inspect_all()

        # Verify it's a true DatabaseError, not a CorruptedEmbeddingError
        assert not isinstance(exc_info.value, CorruptedEmbeddingError)

    def test_corrupted_embedding_does_not_block_others(self, tmp_path: Path) -> None:
        """A corrupted embedding does not prevent inspection of other requirements."""
        storage = self._create_project_with_requirements(
            tmp_path,
            [
                "The system shall save data.",  # REQ-0001 - CORRUPTED
                "The system shall load data.",  # REQ-0002 - VALID
            ],
        )

        from framework.embedding import get_model_name, get_model_revision

        # REQ-0001: CORRUPTED
        req = storage.get_requirement_by_id("REQ-0001")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_valid_embedding()
        embedding[0] = np.nan
        self._save_embedding_direct(
            storage,
            "REQ-0001",
            get_model_name(),
            get_model_revision(),
            text_hash,
            embedding,
            get_preprocessing_version(),
        )

        # REQ-0002: VALID
        req = storage.get_requirement_by_id("REQ-0002")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_valid_embedding()
        self._save_embedding_direct(
            storage,
            "REQ-0002",
            get_model_name(),
            get_model_revision(),
            text_hash,
            embedding,
            get_preprocessing_version(),
        )

        inspector = EmbeddingCacheInspector(storage)
        entries = inspector.inspect_all()

        assert len(entries) == 2
        statuses = {e.requirement_id: e.status for e in entries}

        assert statuses["REQ-0001"] == EmbeddingCacheStatus.CORRUPTED
        assert statuses["REQ-0002"] == EmbeddingCacheStatus.VALID

    def test_legacy_embedding_preprocessing_version_zero(self, tmp_path: Path) -> None:
        """Legacy embeddings with preprocessing_version=0 are INCOMPATIBLE."""
        storage = self._create_project_with_requirements(tmp_path, ["The system shall save data."])

        req = storage.get_requirement_by_id("REQ-0001")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_valid_embedding()

        from framework.embedding import get_model_name, get_model_revision

        # Save with preprocessing_version=0 (legacy/unknown)
        self._save_embedding_direct(
            storage, "REQ-0001", get_model_name(), get_model_revision(), text_hash, embedding, 0
        )

        inspector = EmbeddingCacheInspector(storage)
        entries = inspector.inspect_all()

        assert len(entries) == 1
        assert entries[0].status == EmbeddingCacheStatus.INCOMPATIBLE
        assert entries[0].stored_preprocessing_version == 0

    def test_entries_sorted_by_requirement_id(self, tmp_path: Path) -> None:
        """Entries are returned sorted by requirement ID."""
        storage = self._create_project_with_requirements(
            tmp_path,
            [
                "The system shall save data.",  # REQ-0001
                "The system shall load data.",  # REQ-0002
                "The system shall delete data.",  # REQ-0003
            ],
        )

        inspector = EmbeddingCacheInspector(storage)
        entries = inspector.inspect_all()

        ids = [e.requirement_id for e in entries]
        assert ids == ["REQ-0001", "REQ-0002", "REQ-0003"]


class TestEmbeddingCacheEntry:
    """Tests for EmbeddingCacheEntry dataclass."""

    def test_entry_creation(self) -> None:
        """Creating an EmbeddingCacheEntry works correctly."""
        entry = EmbeddingCacheEntry(
            requirement_id="REQ-0001",
            status=EmbeddingCacheStatus.VALID,
            stored_model_name="test-model",
            stored_model_revision="rev1",
            stored_text_hash="abc123",
            stored_preprocessing_version=1,
            stored_dimension=384,
            current_text_hash="abc123",
        )

        assert entry.requirement_id == "REQ-0001"
        assert entry.status == EmbeddingCacheStatus.VALID
        assert entry.stored_model_name == "test-model"
        assert entry.stored_model_revision == "rev1"
        assert entry.stored_text_hash == "abc123"
        assert entry.stored_preprocessing_version == 1
        assert entry.stored_dimension == 384
        assert entry.current_text_hash == "abc123"
        assert entry.error_message is None

    def test_entry_with_error_message(self) -> None:
        """Creating an EmbeddingCacheEntry with error message works."""
        entry = EmbeddingCacheEntry(
            requirement_id="REQ-0001",
            status=EmbeddingCacheStatus.CORRUPTED,
            error_message="Embedding validation failed",
        )

        assert entry.status == EmbeddingCacheStatus.CORRUPTED
        assert entry.error_message == "Embedding validation failed"

    def test_entry_immutable(self) -> None:
        """EmbeddingCacheEntry is immutable (frozen dataclass)."""
        entry = EmbeddingCacheEntry(
            requirement_id="REQ-0001",
            status=EmbeddingCacheStatus.VALID,
        )

        with pytest.raises(AttributeError):
            entry.requirement_id = "REQ-0002"

    def test_entry_equality(self) -> None:
        """EmbeddingCacheEntry equality works correctly."""
        entry1 = EmbeddingCacheEntry(
            requirement_id="REQ-0001",
            status=EmbeddingCacheStatus.VALID,
        )
        entry2 = EmbeddingCacheEntry(
            requirement_id="REQ-0001",
            status=EmbeddingCacheStatus.VALID,
        )
        entry3 = EmbeddingCacheEntry(
            requirement_id="REQ-0002",
            status=EmbeddingCacheStatus.VALID,
        )

        assert entry1 == entry2
        assert entry1 != entry3


class TestEmbeddingCacheStatus:
    """Tests for EmbeddingCacheStatus enum."""

    def test_status_values(self) -> None:
        """All status values are correct."""
        assert EmbeddingCacheStatus.VALID.value == "VALID"
        assert EmbeddingCacheStatus.MISSING.value == "MISSING"
        assert EmbeddingCacheStatus.STALE.value == "STALE"
        assert EmbeddingCacheStatus.INCOMPATIBLE.value == "INCOMPATIBLE"
        assert EmbeddingCacheStatus.CORRUPTED.value == "CORRUPTED"

    def test_status_iteration(self) -> None:
        """Iterating over statuses works."""
        statuses = list(EmbeddingCacheStatus)
        assert len(statuses) == 5
        assert EmbeddingCacheStatus.VALID in statuses
        assert EmbeddingCacheStatus.MISSING in statuses
        assert EmbeddingCacheStatus.STALE in statuses
        assert EmbeddingCacheStatus.INCOMPATIBLE in statuses
        assert EmbeddingCacheStatus.CORRUPTED in statuses


class TestEmbeddingCacheSynchronizer:
    """Tests for EmbeddingCacheSynchronizer."""

    def _create_deterministic_embedding(self, seed: int) -> np.ndarray:
        """Create a deterministic normalized float32 embedding with correct dimension."""
        dim = get_embedding_dimension()
        rng = np.random.default_rng(seed)
        embedding = rng.standard_normal(dim, dtype=np.float32)
        embedding = embedding / np.linalg.norm(embedding)
        return embedding

    def _create_project_with_requirements(
        self, tmp_path: Path, req_texts: list[str]
    ) -> ProjectStorage:
        """Create a project with requirements and return its storage."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        for i, text in enumerate(req_texts, 1):
            req = Requirement(id=f"REQ-{i:04d}", text=text)
            storage.add_requirement(req)

        return storage

    def _save_embedding_direct(
        self,
        storage: ProjectStorage,
        requirement_id: str,
        model_name: str,
        model_revision: str,
        text_hash: str,
        embedding: np.ndarray,
        preprocessing_version: int,
    ) -> None:
        """Save an embedding directly to the database (bypassing validation)."""
        import datetime

        embedding_bytes = embedding.astype("<f4", copy=False).tobytes()
        with storage._get_connection() as conn:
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
                    text_hash,
                    get_embedding_dimension(),
                    embedding_bytes,
                    preprocessing_version,
                    datetime.datetime.now().isoformat(),
                ),
            )

    def _compute_text_hash(self, text: str) -> str:
        """Compute SHA-256 hash of text."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _mock_encode_batch(self, expected_texts: list[str], seed_base: int = 42):
        """Create a mock encode_batch that returns deterministic embeddings for expected texts."""

        def mock_encode_batch(texts):
            assert texts == expected_texts, f"Expected texts {expected_texts}, got {texts}"
            embeddings = []
            for i, _ in enumerate(texts):
                embeddings.append(self._create_deterministic_embedding(seed_base + i))
            return np.stack(embeddings, axis=0)

        return mock_encode_batch

    def test_synchronize_empty_repository(self, tmp_path: Path, monkeypatch) -> None:
        """Synchronizing an empty repository returns an empty EmbeddingIndex with zero inference."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        # Mock encode_batch to verify it's never called
        encode_called = {"count": 0}

        def mock_encode_batch(texts):
            encode_called["count"] += 1
            raise AssertionError("encode_batch should not be called for empty repository")

        monkeypatch.setattr("framework.embedding_cache.encode_batch", mock_encode_batch)

        synchronizer = EmbeddingCacheSynchronizer(storage)
        index = synchronizer.synchronize()

        assert index.is_built
        assert index.size == 0
        assert index.dimension == get_embedding_dimension()
        assert encode_called["count"] == 0, "encode_batch should not be called for empty repository"

    def test_synchronize_all_valid_skips_inference(self, tmp_path: Path, monkeypatch) -> None:
        """Synchronizing when all embeddings are VALID skips inference."""
        storage = self._create_project_with_requirements(
            tmp_path, ["The system shall save data.", "The system shall load data."]
        )

        from framework.embedding import get_model_name, get_model_revision

        # Save valid embeddings for both requirements
        for i in range(1, 3):
            req_id = f"REQ-{i:04d}"
            req = storage.get_requirement_by_id(req_id)
            text_hash = self._compute_text_hash(req.text)
            embedding = self._create_deterministic_embedding(i)

            self._save_embedding_direct(
                storage,
                req_id,
                get_model_name(),
                get_model_revision(),
                text_hash,
                embedding,
                get_preprocessing_version(),
            )

        # Mock encode_batch to verify it's never called
        encode_called = {"count": 0}

        def mock_encode_batch(texts):
            encode_called["count"] += 1
            raise AssertionError("encode_batch should not be called when all embeddings are VALID")

        monkeypatch.setattr("framework.embedding_cache.encode_batch", mock_encode_batch)

        synchronizer = EmbeddingCacheSynchronizer(storage)
        index = synchronizer.synchronize()

        assert index.is_built
        assert index.size == 2
        assert set(index.get_requirement_ids()) == {"REQ-0001", "REQ-0002"}
        assert encode_called["count"] == 0, (
            "encode_batch should not be called when all embeddings are VALID"
        )

    def test_synchronize_missing_embeddings(self, tmp_path: Path, monkeypatch) -> None:
        """Synchronizing with MISSING embeddings encodes and saves them."""
        storage = self._create_project_with_requirements(
            tmp_path, ["The system shall save data.", "The system shall load data."]
        )

        # Mock encode_batch with deterministic embeddings
        expected_texts = ["The system shall save data.", "The system shall load data."]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts)
        )

        synchronizer = EmbeddingCacheSynchronizer(storage)
        index = synchronizer.synchronize()

        assert index.is_built
        assert index.size == 2
        assert set(index.get_requirement_ids()) == {"REQ-0001", "REQ-0002"}

        # Verify embeddings are now VALID
        inspector = EmbeddingCacheInspector(storage)
        entries = inspector.inspect_all()
        for entry in entries:
            assert entry.status == EmbeddingCacheStatus.VALID

    def test_synchronize_stale_embeddings(self, tmp_path: Path, monkeypatch) -> None:
        """Synchronizing with STALE embeddings re-encodes only the stale ones."""
        storage = self._create_project_with_requirements(
            tmp_path, ["The system shall save data.", "The system shall load data."]
        )

        from framework.embedding import get_model_name, get_model_revision

        # Save embeddings with original text hashes
        for i in range(1, 3):
            req_id = f"REQ-{i:04d}"
            req = storage.get_requirement_by_id(req_id)
            text_hash = self._compute_text_hash(req.text)
            embedding = self._create_deterministic_embedding(i)

            self._save_embedding_direct(
                storage,
                req_id,
                get_model_name(),
                get_model_revision(),
                text_hash,
                embedding,
                get_preprocessing_version(),
            )

        # Modify requirement text for REQ-0001 only
        with storage._get_connection() as conn:
            conn.execute(
                "UPDATE requirements SET text = ? WHERE id = ?",
                ("The system shall save data quickly.", "REQ-0001"),
            )

        # Mock encode_batch - should only be called for REQ-0001
        expected_texts = ["The system shall save data quickly."]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts)
        )

        synchronizer = EmbeddingCacheSynchronizer(storage)
        index = synchronizer.synchronize()

        assert index.is_built
        assert index.size == 2

        # Verify embeddings are now VALID
        inspector = EmbeddingCacheInspector(storage)
        entries = inspector.inspect_all()
        for entry in entries:
            assert entry.status == EmbeddingCacheStatus.VALID

    def test_synchronize_incompatible_model_embeddings(self, tmp_path: Path, monkeypatch) -> None:
        """Synchronizing with INCOMPATIBLE model embeddings re-encodes them."""
        storage = self._create_project_with_requirements(tmp_path, ["The system shall save data."])

        req = storage.get_requirement_by_id("REQ-0001")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_deterministic_embedding(1)

        self._save_embedding_direct(
            storage,
            "REQ-0001",
            "different-model/name",
            "some-revision",
            text_hash,
            embedding,
            get_preprocessing_version(),
        )

        # Mock encode_batch - should be called for REQ-0001
        expected_texts = ["The system shall save data."]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts)
        )

        synchronizer = EmbeddingCacheSynchronizer(storage)
        index = synchronizer.synchronize()

        assert index.is_built
        assert index.size == 1

        # Verify embedding is now VALID
        inspector = EmbeddingCacheInspector(storage)
        entries = inspector.inspect_all()
        assert entries[0].status == EmbeddingCacheStatus.VALID

    def test_synchronize_incompatible_preprocessing_embeddings(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """Synchronizing with INCOMPATIBLE preprocessing embeddings re-encodes them."""
        storage = self._create_project_with_requirements(tmp_path, ["The system shall save data."])

        from framework.embedding import get_model_name, get_model_revision

        req = storage.get_requirement_by_id("REQ-0001")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_deterministic_embedding(1)

        self._save_embedding_direct(
            storage,
            "REQ-0001",
            get_model_name(),
            get_model_revision(),
            text_hash,
            embedding,
            999,  # Different preprocessing version
        )

        # Mock encode_batch - should be called for REQ-0001
        expected_texts = ["The system shall save data."]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts)
        )

        synchronizer = EmbeddingCacheSynchronizer(storage)
        index = synchronizer.synchronize()

        assert index.is_built
        assert index.size == 1

        # Verify embedding is now VALID
        inspector = EmbeddingCacheInspector(storage)
        entries = inspector.inspect_all()
        assert entries[0].status == EmbeddingCacheStatus.VALID

    def test_synchronize_corrupted_embeddings(self, tmp_path: Path, monkeypatch) -> None:
        """Synchronizing with CORRUPTED embeddings re-encodes them."""
        storage = self._create_project_with_requirements(tmp_path, ["The system shall save data."])

        from framework.embedding import get_model_name, get_model_revision

        req = storage.get_requirement_by_id("REQ-0001")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_deterministic_embedding(1)
        embedding[0] = np.nan  # Corrupt with NaN

        self._save_embedding_direct(
            storage,
            "REQ-0001",
            get_model_name(),
            get_model_revision(),
            text_hash,
            embedding,
            get_preprocessing_version(),
        )

        # Mock encode_batch - should be called for REQ-0001
        expected_texts = ["The system shall save data."]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts)
        )

        synchronizer = EmbeddingCacheSynchronizer(storage)
        index = synchronizer.synchronize()

        assert index.is_built
        assert index.size == 1

        # Verify embedding is now VALID
        inspector = EmbeddingCacheInspector(storage)
        entries = inspector.inspect_all()
        assert entries[0].status == EmbeddingCacheStatus.VALID

    def test_synchronize_mixed_statuses(self, tmp_path: Path, monkeypatch) -> None:
        """Synchronizing with mixed embedding statuses fixes all invalid ones."""
        storage = self._create_project_with_requirements(
            tmp_path,
            [
                "The system shall save data.",  # REQ-0001 - VALID
                "The system shall load data.",  # REQ-0002 - MISSING
                "The system shall delete data.",  # REQ-0003 - STALE
                "The system shall update data.",  # REQ-0004 - INCOMPATIBLE (model)
                "The system shall query data.",  # REQ-0005 - INCOMPATIBLE (preprocessing)
                "The system shall backup data.",  # REQ-0006 - CORRUPTED
            ],
        )

        from framework.embedding import get_model_name, get_model_revision

        # REQ-0001: VALID
        req = storage.get_requirement_by_id("REQ-0001")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_deterministic_embedding(1)
        self._save_embedding_direct(
            storage,
            "REQ-0001",
            get_model_name(),
            get_model_revision(),
            text_hash,
            embedding,
            get_preprocessing_version(),
        )

        # REQ-0002: MISSING (no embedding saved)

        # REQ-0003: STALE (text changed)
        req = storage.get_requirement_by_id("REQ-0003")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_deterministic_embedding(3)
        self._save_embedding_direct(
            storage,
            "REQ-0003",
            get_model_name(),
            get_model_revision(),
            text_hash,
            embedding,
            get_preprocessing_version(),
        )
        with storage._get_connection() as conn:
            conn.execute(
                "UPDATE requirements SET text = ? WHERE id = ?",
                ("The system shall delete data permanently.", "REQ-0003"),
            )

        # REQ-0004: INCOMPATIBLE (different model)
        req = storage.get_requirement_by_id("REQ-0004")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_deterministic_embedding(4)
        self._save_embedding_direct(
            storage,
            "REQ-0004",
            "other-model/name",
            "rev1",
            text_hash,
            embedding,
            get_preprocessing_version(),
        )

        # REQ-0005: INCOMPATIBLE (different preprocessing version)
        req = storage.get_requirement_by_id("REQ-0005")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_deterministic_embedding(5)
        self._save_embedding_direct(
            storage, "REQ-0005", get_model_name(), get_model_revision(), text_hash, embedding, 999
        )

        # REQ-0006: CORRUPTED (NaN)
        req = storage.get_requirement_by_id("REQ-0006")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_deterministic_embedding(6)
        embedding[0] = np.nan
        self._save_embedding_direct(
            storage,
            "REQ-0006",
            get_model_name(),
            get_model_revision(),
            text_hash,
            embedding,
            get_preprocessing_version(),
        )

        # Mock encode_batch - should be called for REQ-0002, REQ-0003, REQ-0004, REQ-0005, REQ-0006
        # (5 requirements with non-VALID status)
        expected_texts = [
            "The system shall load data.",  # REQ-0002 MISSING
            "The system shall delete data permanently.",  # REQ-0003 STALE (current text)
            "The system shall update data.",  # REQ-0004 INCOMPATIBLE
            "The system shall query data.",  # REQ-0005 INCOMPATIBLE
            "The system shall backup data.",  # REQ-0006 CORRUPTED
        ]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts)
        )

        synchronizer = EmbeddingCacheSynchronizer(storage)
        index = synchronizer.synchronize()

        assert index.is_built
        assert index.size == 6
        assert set(index.get_requirement_ids()) == {
            "REQ-0001",
            "REQ-0002",
            "REQ-0003",
            "REQ-0004",
            "REQ-0005",
            "REQ-0006",
        }

        # Verify all embeddings are now VALID
        inspector = EmbeddingCacheInspector(storage)
        entries = inspector.inspect_all()
        for entry in entries:
            assert entry.status == EmbeddingCacheStatus.VALID

    def test_synchronize_repeated_calls_idempotent(self, tmp_path: Path, monkeypatch) -> None:
        """Repeated synchronization calls are idempotent with zero inference after first."""
        storage = self._create_project_with_requirements(
            tmp_path, ["The system shall save data.", "The system shall load data."]
        )

        # First synchronization - mock encode_batch
        expected_texts_1 = ["The system shall save data.", "The system shall load data."]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts_1)
        )

        synchronizer = EmbeddingCacheSynchronizer(storage)
        index1 = synchronizer.synchronize()
        assert index1.size == 2

        # Second synchronization - should skip inference (encode_batch not called)
        encode_called = {"count": 0}

        def mock_encode_batch_2(texts):
            encode_called["count"] += 1
            raise AssertionError("encode_batch should not be called on second synchronization")

        monkeypatch.setattr("framework.embedding_cache.encode_batch", mock_encode_batch_2)

        index2 = synchronizer.synchronize()
        assert index2.size == 2
        assert encode_called["count"] == 0

        # Third synchronization - should also skip inference
        encode_called["count"] = 0
        monkeypatch.setattr("framework.embedding_cache.encode_batch", mock_encode_batch_2)

        index3 = synchronizer.synchronize()
        assert index3.size == 2
        assert encode_called["count"] == 0

        # All should have same requirement IDs
        assert (
            set(index1.get_requirement_ids())
            == set(index2.get_requirement_ids())
            == set(index3.get_requirement_ids())
        )

    def test_synchronize_failure_recovery(self, tmp_path: Path, monkeypatch) -> None:
        """Synchronization can recover from a previous failure."""
        storage = self._create_project_with_requirements(
            tmp_path, ["The system shall save data.", "The system shall load data."]
        )

        # First synchronization
        expected_texts_1 = ["The system shall save data.", "The system shall load data."]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts_1)
        )

        synchronizer = EmbeddingCacheSynchronizer(storage)
        index1 = synchronizer.synchronize()
        assert index1.size == 2

        # Corrupt one embedding
        from framework.embedding import get_model_name, get_model_revision

        req = storage.get_requirement_by_id("REQ-0001")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_deterministic_embedding(1)
        embedding[0] = np.nan
        self._save_embedding_direct(
            storage,
            "REQ-0001",
            get_model_name(),
            get_model_revision(),
            text_hash,
            embedding,
            get_preprocessing_version(),
        )

        # Second synchronization should fix the corrupted embedding
        expected_texts_2 = ["The system shall save data."]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts_2)
        )

        index2 = synchronizer.synchronize()
        assert index2.size == 2

        # Verify all embeddings are VALID
        inspector = EmbeddingCacheInspector(storage)
        entries = inspector.inspect_all()
        for entry in entries:
            assert entry.status == EmbeddingCacheStatus.VALID

    def test_synchronize_deleted_requirement_skipped(self, tmp_path: Path, monkeypatch) -> None:
        """Synchronization skips requirements deleted since inspection."""
        storage = self._create_project_with_requirements(
            tmp_path, ["The system shall save data.", "The system shall load data."]
        )

        # First synchronization
        expected_texts_1 = ["The system shall save data.", "The system shall load data."]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts_1)
        )

        synchronizer = EmbeddingCacheSynchronizer(storage)
        index1 = synchronizer.synchronize()
        assert index1.size == 2

        # Delete one requirement
        with storage._get_connection() as conn:
            conn.execute("DELETE FROM requirements WHERE id = ?", ("REQ-0001",))

        # Second synchronization - should skip deleted requirement, no inference needed
        encode_called = {"count": 0}

        def mock_encode_batch_2(texts):
            encode_called["count"] += 1
            raise AssertionError(
                "encode_batch should not be called when only deleted requirement was invalid"
            )

        monkeypatch.setattr("framework.embedding_cache.encode_batch", mock_encode_batch_2)

        index2 = synchronizer.synchronize()
        assert index2.size == 1
        assert index2.get_requirement_ids() == ["REQ-0002"]
        assert encode_called["count"] == 0

    def test_synchronize_encoding_failure_propagates(self, tmp_path: Path, monkeypatch) -> None:
        """Encoding failures propagate as EmbeddingCacheSynchronizerError."""
        storage = self._create_project_with_requirements(tmp_path, ["The system shall save data."])

        # Mock encode_batch to raise an exception
        def mock_encode_batch(texts):
            raise RuntimeError("Model loading failed")

        monkeypatch.setattr("framework.embedding_cache.encode_batch", mock_encode_batch)

        synchronizer = EmbeddingCacheSynchronizer(storage)

        with pytest.raises(EmbeddingCacheSynchronizerError) as exc_info:
            synchronizer.synchronize()

        assert "Failed to encode requirement texts" in str(exc_info.value)

    def test_synchronize_save_failure_propagates(self, tmp_path: Path, monkeypatch) -> None:
        """Save embedding failures propagate as EmbeddingCacheSynchronizerError."""
        storage = self._create_project_with_requirements(tmp_path, ["The system shall save data."])

        # Mock encode_batch to succeed
        expected_texts = ["The system shall save data."]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts)
        )

        # Mock save_embedding to raise an exception
        def mock_save_embedding(*args, **kwargs):
            raise DatabaseError("Disk full")

        monkeypatch.setattr(storage, "save_embedding", mock_save_embedding)

        synchronizer = EmbeddingCacheSynchronizer(storage)

        with pytest.raises(EmbeddingCacheSynchronizerError) as exc_info:
            synchronizer.synchronize()

        assert "Failed to save embedding" in str(exc_info.value)

    def test_synchronize_index_build_failure_propagates(self, tmp_path: Path, monkeypatch) -> None:
        """Index build failures propagate as EmbeddingCacheSynchronizerError."""
        storage = self._create_project_with_requirements(tmp_path, ["The system shall save data."])

        # Mock encode_batch to succeed
        expected_texts = ["The system shall save data."]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts)
        )

        # Mock EmbeddingIndex.build to raise an exception
        def mock_build(self):
            raise EmbeddingIndexError("Invalid embeddings in storage")

        monkeypatch.setattr(EmbeddingIndex, "build", mock_build)

        synchronizer = EmbeddingCacheSynchronizer(storage)

        with pytest.raises(EmbeddingCacheSynchronizerError) as exc_info:
            synchronizer.synchronize()

        assert "Failed to build EmbeddingIndex" in str(exc_info.value)

    def test_synchronize_index_completeness_verification(self, tmp_path: Path, monkeypatch) -> None:
        """Index completeness verification catches missing requirements."""
        storage = self._create_project_with_requirements(
            tmp_path, ["The system shall save data.", "The system shall load data."]
        )

        # Mock encode_batch to succeed
        expected_texts = ["The system shall save data.", "The system shall load data."]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts)
        )

        # Mock EmbeddingIndex.get_requirement_ids to return incomplete list
        def mock_get_requirement_ids(self):
            return ["REQ-0001"]  # Missing REQ-0002

        monkeypatch.setattr(EmbeddingIndex, "get_requirement_ids", mock_get_requirement_ids)

        synchronizer = EmbeddingCacheSynchronizer(storage)

        with pytest.raises(EmbeddingCacheSynchronizerError) as exc_info:
            synchronizer.synchronize()

        assert "Index is missing embeddings" in str(exc_info.value)

    def test_synchronize_uses_same_text_hash_for_encoding_and_saving(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """Synchronization uses the same text hash for encoding and saving."""
        storage = self._create_project_with_requirements(tmp_path, ["The system shall save data."])

        expected_texts = ["The system shall save data."]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts)
        )

        synchronizer = EmbeddingCacheSynchronizer(storage)
        synchronizer.synchronize()

        # Verify the saved embedding has the correct text hash
        embedding_data = storage.get_embedding("REQ-0001")
        assert embedding_data is not None

        embedding, model_name, model_revision, text_hash, preprocessing_version = embedding_data

        # Compute expected hash from current requirement text
        req = storage.get_requirement_by_id("REQ-0001")
        expected_hash = self._compute_text_hash(req.text)

        assert text_hash == expected_hash

    def test_synchronize_database_error_propagates(self, tmp_path: Path) -> None:
        """Database errors during inspection propagate."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        # Corrupt the database
        with storage._get_connection() as conn:
            conn.execute("DROP TABLE requirements")

        synchronizer = EmbeddingCacheSynchronizer(storage)

        with pytest.raises(DatabaseError):
            synchronizer.synchronize()

    # Regression tests for the new behavior

    def test_synchronize_reinspects_after_encoding(self, tmp_path: Path, monkeypatch) -> None:
        """Synchronization reinspects all requirements after encoding and requires VALID for all."""
        storage = self._create_project_with_requirements(
            tmp_path, ["The system shall save data.", "The system shall load data."]
        )

        # Save one valid, one stale
        from framework.embedding import get_model_name, get_model_revision

        req = storage.get_requirement_by_id("REQ-0001")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_deterministic_embedding(1)
        self._save_embedding_direct(
            storage,
            "REQ-0001",
            get_model_name(),
            get_model_revision(),
            text_hash,
            embedding,
            get_preprocessing_version(),
        )

        # REQ-0002: MISSING

        # Mock encode_batch for REQ-0002 only
        expected_texts = ["The system shall load data."]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts)
        )

        synchronizer = EmbeddingCacheSynchronizer(storage)
        index = synchronizer.synchronize()

        # After synchronization, both should be VALID (reinspection happened)
        inspector = EmbeddingCacheInspector(storage)
        entries = inspector.inspect_all()
        for entry in entries:
            assert entry.status == EmbeddingCacheStatus.VALID

        assert index.size == 2

    def test_synchronize_exact_requirement_id_coverage(self, tmp_path: Path, monkeypatch) -> None:
        """Synchronization verifies exact requirement ID coverage in the index."""
        storage = self._create_project_with_requirements(
            tmp_path, ["The system shall save data.", "The system shall load data."]
        )

        expected_texts = ["The system shall save data.", "The system shall load data."]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts)
        )

        synchronizer = EmbeddingCacheSynchronizer(storage)
        index = synchronizer.synchronize()

        # Verify exact coverage
        assert set(index.get_requirement_ids()) == {"REQ-0001", "REQ-0002"}
        assert index.size == 2

    def test_synchronize_no_partial_index_on_failure(self, tmp_path: Path, monkeypatch) -> None:
        """Synchronization does not return a partial index on failure."""
        storage = self._create_project_with_requirements(
            tmp_path, ["The system shall save data.", "The system shall load data."]
        )

        # Mock encode_batch to succeed for first call, then fail on save
        expected_texts = ["The system shall save data.", "The system shall load data."]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts)
        )

        # Fail on second save
        save_count = {"count": 0}

        def mock_save_embedding(*args, **kwargs):
            save_count["count"] += 1
            if save_count["count"] == 2:
                raise DatabaseError("Disk full on second save")

        monkeypatch.setattr(storage, "save_embedding", mock_save_embedding)

        synchronizer = EmbeddingCacheSynchronizer(storage)

        with pytest.raises(EmbeddingCacheSynchronizerError):
            synchronizer.synchronize()

        # The index should not be returned (exception propagated)
        # Verify no partial state was committed by checking the database
        # (the first save might have succeeded, but the exception should propagate)
        # This is a behavioral test - the exception propagates without returning an index


class TestEmbeddingCacheManager:
    """Tests for EmbeddingCacheManager."""

    def _create_deterministic_embedding(self, seed: int) -> np.ndarray:
        """Create a deterministic normalized float32 embedding with correct dimension."""
        dim = get_embedding_dimension()
        rng = np.random.default_rng(seed)
        embedding = rng.standard_normal(dim, dtype=np.float32)
        embedding = embedding / np.linalg.norm(embedding)
        return embedding

    def _create_project_with_requirements(
        self, tmp_path: Path, req_texts: list[str]
    ) -> ProjectStorage:
        """Create a project with requirements and return its storage."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        for i, text in enumerate(req_texts, 1):
            req = Requirement(id=f"REQ-{i:04d}", text=text)
            storage.add_requirement(req)

        return storage

    def _save_embedding_direct(
        self,
        storage: ProjectStorage,
        requirement_id: str,
        model_name: str,
        model_revision: str,
        text_hash: str,
        embedding: np.ndarray,
        preprocessing_version: int,
    ) -> None:
        """Save an embedding directly to the database (bypassing validation)."""
        import datetime

        embedding_bytes = embedding.astype("<f4", copy=False).tobytes()
        with storage._get_connection() as conn:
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
                    text_hash,
                    get_embedding_dimension(),
                    embedding_bytes,
                    preprocessing_version,
                    datetime.datetime.now().isoformat(),
                ),
            )

    def _compute_text_hash(self, text: str) -> str:
        """Compute SHA-256 hash of text."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _mock_encode_batch(self, expected_texts: list[str], seed_base: int = 42):
        """Create a mock encode_batch that returns deterministic embeddings
        for expected texts.
        """

        def mock_encode_batch(texts):
            assert texts == expected_texts, f"Expected texts {expected_texts}, got {texts}"
            embeddings = []
            for i, _ in enumerate(texts):
                embeddings.append(self._create_deterministic_embedding(seed_base + i))
            return np.stack(embeddings, axis=0)

        return mock_encode_batch

    def test_initialize_empty_repository(self, tmp_path: Path, monkeypatch) -> None:
        """Initializing an empty repository returns an empty index with zero inference."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        # Mock encode_batch to verify it's never called
        encode_called = {"count": 0}

        def mock_encode_batch(texts):
            encode_called["count"] += 1
            raise AssertionError("encode_batch should not be called for empty repository")

        monkeypatch.setattr("framework.embedding_cache.encode_batch", mock_encode_batch)

        manager = EmbeddingCacheManager(storage)
        index = manager.initialize()

        assert manager.is_initialized
        assert not manager.is_invalidated
        assert index.is_built
        assert index.size == 0
        assert encode_called["count"] == 0

    def test_initialize_all_valid_skips_inference(self, tmp_path: Path, monkeypatch) -> None:
        """Initializing when all embeddings are VALID skips inference."""
        storage = self._create_project_with_requirements(
            tmp_path, ["The system shall save data.", "The system shall load data."]
        )

        from framework.embedding import get_model_name, get_model_revision

        # Save valid embeddings for both requirements
        for i in range(1, 3):
            req_id = f"REQ-{i:04d}"
            req = storage.get_requirement_by_id(req_id)
            text_hash = self._compute_text_hash(req.text)
            embedding = self._create_deterministic_embedding(i)

            self._save_embedding_direct(
                storage,
                req_id,
                get_model_name(),
                get_model_revision(),
                text_hash,
                embedding,
                get_preprocessing_version(),
            )

        # Mock encode_batch to verify it's never called
        encode_called = {"count": 0}

        def mock_encode_batch(texts):
            encode_called["count"] += 1
            raise AssertionError("encode_batch should not be called when all embeddings are VALID")

        monkeypatch.setattr("framework.embedding_cache.encode_batch", mock_encode_batch)

        manager = EmbeddingCacheManager(storage)
        index = manager.initialize()

        assert manager.is_initialized
        assert index.is_built
        assert index.size == 2
        assert set(index.get_requirement_ids()) == {"REQ-0001", "REQ-0002"}
        assert encode_called["count"] == 0

    def test_initialize_missing_embeddings_encodes(self, tmp_path: Path, monkeypatch) -> None:
        """Initializing with MISSING embeddings encodes and saves them."""
        storage = self._create_project_with_requirements(
            tmp_path, ["The system shall save data.", "The system shall load data."]
        )

        expected_texts = ["The system shall save data.", "The system shall load data."]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts)
        )

        manager = EmbeddingCacheManager(storage)
        index = manager.initialize()

        assert manager.is_initialized
        assert index.is_built
        assert index.size == 2
        assert set(index.get_requirement_ids()) == {"REQ-0001", "REQ-0002"}

        # Verify embeddings are now VALID
        inspector = EmbeddingCacheInspector(storage)
        entries = inspector.inspect_all()
        for entry in entries:
            assert entry.status == EmbeddingCacheStatus.VALID

    def test_get_index_returns_cached_index(self, tmp_path: Path, monkeypatch) -> None:
        """get_index() returns the cached index after initialization."""
        storage = self._create_project_with_requirements(tmp_path, ["The system shall save data."])

        expected_texts = ["The system shall save data."]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts)
        )

        manager = EmbeddingCacheManager(storage)
        index1 = manager.initialize()
        index2 = manager.get_index()

        assert index1 is index2  # Same object reference
        assert manager.is_initialized

    def test_get_index_raises_before_initialize(self, tmp_path: Path) -> None:
        """get_index() raises RuntimeError before initialize() is called."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        manager = EmbeddingCacheManager(storage)

        with pytest.raises(RuntimeError) as exc_info:
            manager.get_index()

        assert "not initialized" in str(exc_info.value)
        assert not manager.is_initialized

    def test_get_index_raises_after_invalidate(self, tmp_path: Path, monkeypatch) -> None:
        """get_index() raises RuntimeError after invalidate() is called."""
        storage = self._create_project_with_requirements(tmp_path, ["The system shall save data."])

        expected_texts = ["The system shall save data."]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts)
        )

        manager = EmbeddingCacheManager(storage)
        manager.initialize()
        assert manager.is_initialized

        manager.invalidate()
        assert manager.is_invalidated
        assert not manager.is_initialized

        with pytest.raises(RuntimeError) as exc_info:
            manager.get_index()

        assert "invalidated" in str(exc_info.value)

    def test_invalidate_clears_cache(self, tmp_path: Path, monkeypatch) -> None:
        """invalidate() clears the cached index and marks as invalidated."""
        storage = self._create_project_with_requirements(tmp_path, ["The system shall save data."])

        expected_texts = ["The system shall save data."]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts)
        )

        manager = EmbeddingCacheManager(storage)
        manager.initialize()
        assert manager.is_initialized

        manager.invalidate()

        assert manager.is_invalidated
        assert not manager.is_initialized

        # get_index should now raise
        with pytest.raises(RuntimeError):
            manager.get_index()

    def test_refresh_rebuilds_index(self, tmp_path: Path, monkeypatch) -> None:
        """refresh() rebuilds the index from scratch."""
        storage = self._create_project_with_requirements(tmp_path, ["The system shall save data."])

        expected_texts_1 = ["The system shall save data."]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts_1)
        )

        manager = EmbeddingCacheManager(storage)
        index1 = manager.initialize()
        assert index1.size == 1

        # Add a new requirement
        req = Requirement(id="REQ-0002", text="The system shall load data.")
        storage.add_requirement(req)

        # Refresh should pick up the new requirement
        expected_texts_2 = ["The system shall load data."]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts_2)
        )

        index2 = manager.refresh()

        assert index2 is not index1  # New index object
        assert index2.size == 2
        assert set(index2.get_requirement_ids()) == {"REQ-0001", "REQ-0002"}
        assert manager.is_initialized
        assert not manager.is_invalidated

    def test_refresh_equivalent_to_invalidate_then_initialize(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """refresh() is equivalent to invalidate() followed by initialize()."""
        storage = self._create_project_with_requirements(tmp_path, ["The system shall save data."])

        expected_texts = ["The system shall save data."]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts)
        )

        manager = EmbeddingCacheManager(storage)
        manager.initialize()

        # Invalidate then initialize manually
        manager.invalidate()
        assert manager.is_invalidated

        index1 = manager.initialize()
        assert index1.size == 1

        # Now test refresh does the same
        manager.invalidate()
        index2 = manager.refresh()

        assert index2.size == 1
        assert manager.is_initialized
        assert not manager.is_invalidated

    def test_multiple_initialize_calls_return_same_index(self, tmp_path: Path, monkeypatch) -> None:
        """Multiple initialize() calls return the same cached index."""
        storage = self._create_project_with_requirements(tmp_path, ["The system shall save data."])

        expected_texts = ["The system shall save data."]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts)
        )

        manager = EmbeddingCacheManager(storage)
        index1 = manager.initialize()
        index2 = manager.initialize()
        index3 = manager.initialize()

        assert index1 is index2 is index3  # Same object reference
        assert manager.is_initialized

    def test_project_isolation(self, tmp_path: Path, monkeypatch) -> None:
        """Each EmbeddingCacheManager instance manages its own project independently."""
        # Create two separate projects
        project1 = Project(name="Project 1", project_dir=tmp_path / "project1")
        storage1 = ProjectStorage(project1)
        storage1.initialize()

        project2 = Project(name="Project 2", project_dir=tmp_path / "project2")
        storage2 = ProjectStorage(project2)
        storage2.initialize()

        # Add different requirements to each
        storage1.add_requirement(Requirement(id="REQ-0001", text="Project 1 requirement."))
        storage2.add_requirement(Requirement(id="REQ-0001", text="Project 2 requirement."))

        expected_texts_1 = ["Project 1 requirement."]
        expected_texts_2 = ["Project 2 requirement."]

        call_count = {"count": 0}

        def mock_encode_batch(texts):
            call_count["count"] += 1
            if call_count["count"] == 1:
                assert texts == expected_texts_1
            elif call_count["count"] == 2:
                assert texts == expected_texts_2
            else:
                raise AssertionError("encode_batch called too many times")
            embeddings = []
            for i, _ in enumerate(texts):
                embeddings.append(self._create_deterministic_embedding(100 + i))
            return np.stack(embeddings, axis=0)

        monkeypatch.setattr("framework.embedding_cache.encode_batch", mock_encode_batch)

        manager1 = EmbeddingCacheManager(storage1)
        manager2 = EmbeddingCacheManager(storage2)

        index1 = manager1.initialize()
        index2 = manager2.initialize()

        assert index1.size == 1
        assert index2.size == 1
        assert index1.get_requirement_ids() == ["REQ-0001"]
        assert index2.get_requirement_ids() == ["REQ-0001"]
        assert call_count["count"] == 2  # Both projects encoded independently

    def test_get_status_summary_without_initialize(self, tmp_path: Path) -> None:
        """get_status_summary() works without initializing the cache."""
        storage = self._create_project_with_requirements(
            tmp_path, ["The system shall save data.", "The system shall load data."]
        )

        from framework.embedding import get_model_name, get_model_revision

        # Save one valid embedding
        req = storage.get_requirement_by_id("REQ-0001")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_deterministic_embedding(1)
        self._save_embedding_direct(
            storage,
            "REQ-0001",
            get_model_name(),
            get_model_revision(),
            text_hash,
            embedding,
            get_preprocessing_version(),
        )

        manager = EmbeddingCacheManager(storage)
        summary = manager.get_status_summary()

        assert summary[EmbeddingCacheStatus.VALID] == 1
        assert summary[EmbeddingCacheStatus.MISSING] == 1
        assert not manager.is_initialized  # Cache not initialized

    def test_get_valid_requirement_ids_without_initialize(self, tmp_path: Path) -> None:
        """get_valid_requirement_ids() works without initializing the cache."""
        storage = self._create_project_with_requirements(
            tmp_path, ["The system shall save data.", "The system shall load data."]
        )

        from framework.embedding import get_model_name, get_model_revision

        req = storage.get_requirement_by_id("REQ-0001")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_deterministic_embedding(1)
        self._save_embedding_direct(
            storage,
            "REQ-0001",
            get_model_name(),
            get_model_revision(),
            text_hash,
            embedding,
            get_preprocessing_version(),
        )

        manager = EmbeddingCacheManager(storage)
        valid_ids = manager.get_valid_requirement_ids()

        assert valid_ids == ["REQ-0001"]
        assert not manager.is_initialized

    def test_get_invalid_requirement_ids_without_initialize(self, tmp_path: Path) -> None:
        """get_invalid_requirement_ids() works without initializing the cache."""
        storage = self._create_project_with_requirements(
            tmp_path, ["The system shall save data.", "The system shall load data."]
        )

        from framework.embedding import get_model_name, get_model_revision

        req = storage.get_requirement_by_id("REQ-0001")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_deterministic_embedding(1)
        self._save_embedding_direct(
            storage,
            "REQ-0001",
            get_model_name(),
            get_model_revision(),
            text_hash,
            embedding,
            get_preprocessing_version(),
        )

        manager = EmbeddingCacheManager(storage)
        invalid_ids = manager.get_invalid_requirement_ids()

        assert invalid_ids == ["REQ-0002"]
        assert not manager.is_initialized

    def test_initialize_failure_does_not_mark_initialized(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """Failed initialization does not mark the cache as initialized."""
        storage = self._create_project_with_requirements(tmp_path, ["The system shall save data."])

        # Mock encode_batch to fail
        def mock_encode_batch(texts):
            raise RuntimeError("Model loading failed")

        monkeypatch.setattr("framework.embedding_cache.encode_batch", mock_encode_batch)

        manager = EmbeddingCacheManager(storage)

        with pytest.raises(EmbeddingCacheSynchronizerError):
            manager.initialize()

        assert not manager.is_initialized
        assert not manager.is_invalidated

    def test_refresh_failure_does_not_mark_initialized(self, tmp_path: Path, monkeypatch) -> None:
        """Failed refresh does not mark the cache as initialized."""
        storage = self._create_project_with_requirements(tmp_path, ["The system shall save data."])

        # First initialize successfully
        expected_texts = ["The system shall save data."]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts)
        )

        manager = EmbeddingCacheManager(storage)
        manager.initialize()
        assert manager.is_initialized

        # Force refresh to require inference.
        storage.delete_embedding("REQ-0001")

        # Now make refresh fail
        def mock_encode_batch_fail(texts):
            raise RuntimeError("Model loading failed on refresh")

        monkeypatch.setattr("framework.embedding_cache.encode_batch", mock_encode_batch_fail)

        with pytest.raises(EmbeddingCacheSynchronizerError):
            manager.refresh()

        assert not manager.is_initialized
        assert manager.is_invalidated  # Invalidate was called before failed initialize

    def test_database_error_propagates(self, tmp_path: Path) -> None:
        """Database errors during initialization propagate."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        # Corrupt the database
        with storage._get_connection() as conn:
            conn.execute("DROP TABLE requirements")

        manager = EmbeddingCacheManager(storage)

        with pytest.raises(DatabaseError):
            manager.initialize()

        assert not manager.is_initialized

    # Tests for requirement deletion and cache synchronization

    def test_synchronize_after_requirement_deletion_rebuilds_index(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """Synchronization after requirement deletion rebuilds index with remaining requirements."""
        storage = self._create_project_with_requirements(
            tmp_path,
            [
                "The system shall save data.",  # REQ-0001
                "The system shall load data.",  # REQ-0002
                "The system shall delete data.",  # REQ-0003
            ],
        )

        from framework.embedding import get_model_name, get_model_revision

        # Save valid embeddings for all three
        for i in range(1, 4):
            req_id = f"REQ-{i:04d}"
            req = storage.get_requirement_by_id(req_id)
            text_hash = self._compute_text_hash(req.text)
            embedding = self._create_deterministic_embedding(i)
            self._save_embedding_direct(
                storage,
                req_id,
                get_model_name(),
                get_model_revision(),
                text_hash,
                embedding,
                get_preprocessing_version(),
            )

        # First synchronization - all valid
        encode_called = {"count": 0}

        def mock_encode_batch(texts):
            encode_called["count"] += 1
            raise AssertionError("encode_batch should not be called when all embeddings are VALID")

        monkeypatch.setattr("framework.embedding_cache.encode_batch", mock_encode_batch)

        synchronizer = EmbeddingCacheSynchronizer(storage)
        index1 = synchronizer.synchronize()
        assert index1.size == 3
        assert set(index1.get_requirement_ids()) == {"REQ-0001", "REQ-0002", "REQ-0003"}
        assert encode_called["count"] == 0

        # Delete middle requirement
        storage.delete_requirement("REQ-0002")

        # Second synchronization - should rebuild index without REQ-0002
        # No inference needed since remaining embeddings are VALID
        encode_called["count"] = 0
        monkeypatch.setattr("framework.embedding_cache.encode_batch", mock_encode_batch)

        index2 = synchronizer.synchronize()
        assert index2.size == 2
        assert set(index2.get_requirement_ids()) == {"REQ-0001", "REQ-0003"}
        assert encode_called["count"] == 0

    def test_synchronize_zero_inference_after_deletion_when_remaining_valid(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """Zero inference during cache reconstruction when all remaining embeddings are valid."""
        storage = self._create_project_with_requirements(
            tmp_path,
            [
                "The system shall save data.",  # REQ-0001
                "The system shall load data.",  # REQ-0002
                "The system shall delete data.",  # REQ-0003
            ],
        )

        from framework.embedding import get_model_name, get_model_revision

        # Save valid embeddings for all three
        for i in range(1, 4):
            req_id = f"REQ-{i:04d}"
            req = storage.get_requirement_by_id(req_id)
            text_hash = self._compute_text_hash(req.text)
            embedding = self._create_deterministic_embedding(i)
            self._save_embedding_direct(
                storage,
                req_id,
                get_model_name(),
                get_model_revision(),
                text_hash,
                embedding,
                get_preprocessing_version(),
            )

        # First synchronization
        expected_texts_1 = [
            "The system shall save data.",
            "The system shall load data.",
            "The system shall delete data.",
        ]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts_1)
        )

        synchronizer = EmbeddingCacheSynchronizer(storage)
        index1 = synchronizer.synchronize()
        assert index1.size == 3

        # Delete one requirement
        storage.delete_requirement("REQ-0002")

        # Second synchronization - should skip inference entirely
        encode_called = {"count": 0}

        def mock_encode_batch_2(texts):
            encode_called["count"] += 1
            raise AssertionError(
                "encode_batch should not be called when all remaining embeddings are VALID"
            )

        monkeypatch.setattr("framework.embedding_cache.encode_batch", mock_encode_batch_2)

        index2 = synchronizer.synchronize()
        assert index2.size == 2
        assert set(index2.get_requirement_ids()) == {"REQ-0001", "REQ-0003"}
        assert encode_called["count"] == 0

    def test_synchronize_after_final_requirement_deletion(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """Synchronization after deleting the final requirement returns empty index."""
        storage = self._create_project_with_requirements(tmp_path, ["The system shall save data."])

        from framework.embedding import get_model_name, get_model_revision

        # Save valid embedding
        req = storage.get_requirement_by_id("REQ-0001")
        text_hash = self._compute_text_hash(req.text)
        embedding = self._create_deterministic_embedding(1)
        self._save_embedding_direct(
            storage,
            "REQ-0001",
            get_model_name(),
            get_model_revision(),
            text_hash,
            embedding,
            get_preprocessing_version(),
        )

        # First synchronization
        expected_texts = ["The system shall save data."]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts)
        )

        synchronizer = EmbeddingCacheSynchronizer(storage)
        index1 = synchronizer.synchronize()
        assert index1.size == 1

        # Delete the only requirement
        storage.delete_requirement("REQ-0001")

        # Second synchronization - should return empty index
        encode_called = {"count": 0}

        def mock_encode_batch_2(texts):
            encode_called["count"] += 1
            raise AssertionError("encode_batch should not be called for empty repository")

        monkeypatch.setattr("framework.embedding_cache.encode_batch", mock_encode_batch_2)

        index2 = synchronizer.synchronize()
        assert index2.size == 0
        assert index2.get_requirement_ids() == []
        assert encode_called["count"] == 0

    def test_manager_refresh_after_deletion_rebuilds_index(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """EmbeddingCacheManager.refresh() rebuilds index after requirement deletion."""
        storage = self._create_project_with_requirements(
            tmp_path,
            [
                "The system shall save data.",  # REQ-0001
                "The system shall load data.",  # REQ-0002
            ],
        )

        from framework.embedding import get_model_name, get_model_revision

        # Save valid embeddings
        for i in range(1, 3):
            req_id = f"REQ-{i:04d}"
            req = storage.get_requirement_by_id(req_id)
            text_hash = self._compute_text_hash(req.text)
            embedding = self._create_deterministic_embedding(i)
            self._save_embedding_direct(
                storage,
                req_id,
                get_model_name(),
                get_model_revision(),
                text_hash,
                embedding,
                get_preprocessing_version(),
            )

        # Initialize manager
        expected_texts = [
            "The system shall save data.",
            "The system shall load data.",
        ]
        monkeypatch.setattr(
            "framework.embedding_cache.encode_batch", self._mock_encode_batch(expected_texts)
        )

        manager = EmbeddingCacheManager(storage)
        index1 = manager.initialize()
        assert index1.size == 2

        # Delete one requirement
        storage.delete_requirement("REQ-0002")

        # Refresh - should rebuild index without REQ-0002
        # No inference needed since remaining embedding is VALID
        encode_called = {"count": 0}

        def mock_encode_batch_2(texts):
            encode_called["count"] += 1
            raise AssertionError(
                "encode_batch should not be called when all remaining embeddings are VALID"
            )

        monkeypatch.setattr("framework.embedding_cache.encode_batch", mock_encode_batch_2)

        index2 = manager.refresh()
        assert index2.size == 1
        assert index2.get_requirement_ids() == ["REQ-0001"]
        assert encode_called["count"] == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
