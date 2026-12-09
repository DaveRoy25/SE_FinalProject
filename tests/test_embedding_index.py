"""Tests for the EmbeddingIndex class."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from framework.embedding import get_embedding_dimension
from framework.embedding_index import EmbeddingIndex, EmbeddingIndexError
from framework.models.project import Project
from framework.models.requirements import Requirement
from framework.storage import ProjectStorage


class TestEmbeddingIndex:
    """Tests for EmbeddingIndex functionality."""

    @staticmethod
    def _create_basis_vector(dim: int, index: int) -> np.ndarray:
        """Create a unit basis vector (one-hot) at the given index."""
        vec = np.zeros(dim, dtype=np.float32)
        vec[index] = 1.0
        return vec

    @staticmethod
    def _create_orthogonal_vectors(dim: int, n: int) -> list[np.ndarray]:
        """Create n mutually orthogonal unit vectors using basis vectors."""
        return [TestEmbeddingIndex._create_basis_vector(dim, i) for i in range(n)]

    @staticmethod
    def _create_vector_with_similarity(dim: int, base: np.ndarray, target_sim: float) -> np.ndarray:
        """Create a unit vector with a specific cosine similarity to base vector."""
        # Find an orthogonal direction
        orth = np.ones(dim, dtype=np.float32)
        orth = orth - np.dot(orth, base) * base
        orth_norm = np.linalg.norm(orth)
        if orth_norm < 1e-10:
            orth = np.zeros(dim, dtype=np.float32)
            orth[0] = 1.0
            orth = orth - np.dot(orth, base) * base
            orth_norm = np.linalg.norm(orth)
        orth = orth / orth_norm

        # Combine base and orthogonal component to achieve target similarity
        # v = cos(theta) * base + sin(theta) * orth
        cos_theta = target_sim
        sin_theta = np.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
        result = (cos_theta * base + sin_theta * orth).astype(np.float32)
        return result / np.linalg.norm(result)

    def test_init(self, tmp_path):
        """Test EmbeddingIndex initialization."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        index = EmbeddingIndex(storage, "test-model", "rev1")
        assert index.model_name == "test-model"
        assert index.model_revision == "rev1"
        assert index.is_built is False
        assert index.size == 0
        assert index.dimension == get_embedding_dimension()

    def test_build_empty_repository(self, tmp_path):
        """Test building index with no embeddings."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        index = EmbeddingIndex(storage, "test-model", "rev1")
        index.build()

        assert index.is_built is True
        assert index.size == 0
        assert index.get_matrix().shape == (0, get_embedding_dimension())
        assert index.get_requirement_ids() == []

    def test_build_with_embeddings(self, tmp_path):
        """Test building index with embeddings."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        dim = get_embedding_dimension()
        # Add some requirements
        storage.add_requirement(Requirement(id="REQ-0001", text="The system shall save data."))
        storage.add_requirement(Requirement(id="REQ-0002", text="The system shall load data."))
        storage.add_requirement(Requirement(id="REQ-0003", text="The system shall delete data."))

        # Add embeddings using basis vectors
        emb1 = self._create_basis_vector(dim, 0)
        emb2 = self._create_basis_vector(dim, 1)
        emb3 = self._create_basis_vector(dim, 2)
        storage.save_embedding("REQ-0001", "test-model", "rev1", emb1)
        storage.save_embedding("REQ-0002", "test-model", "rev1", emb2)
        storage.save_embedding("REQ-0003", "test-model", "rev1", emb3)

        index = EmbeddingIndex(storage, "test-model", "rev1")
        index.build()

        assert index.is_built is True
        assert index.size == 3
        assert index.get_matrix().shape == (3, dim)
        assert set(index.get_requirement_ids()) == {"REQ-0001", "REQ-0002", "REQ-0003"}

    def test_build_wrong_model_returns_empty(self, tmp_path):
        """Test building index for model with no embeddings returns empty."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        dim = get_embedding_dimension()
        storage.add_requirement(Requirement(id="REQ-0001", text="The system shall save data."))
        emb = self._create_basis_vector(dim, 0)
        storage.save_embedding("REQ-0001", "other-model", "rev1", emb)

        index = EmbeddingIndex(storage, "test-model", "rev1")
        index.build()

        assert index.is_built is True
        assert index.size == 0

    def test_rank_similarities_empty_index(self, tmp_path):
        """Test ranking with empty index returns empty list."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        index = EmbeddingIndex(storage, "test-model", "rev1")
        index.build()

        dim = get_embedding_dimension()
        query = self._create_basis_vector(dim, 0)
        results = index.rank_similarities(query)

        assert results == []

    def test_rank_similarities_basic(self, tmp_path):
        """Test basic similarity ranking with deterministic vectors."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        dim = get_embedding_dimension()
        storage.add_requirement(Requirement(id="REQ-0001", text="First."))
        storage.add_requirement(Requirement(id="REQ-0002", text="Second."))
        storage.add_requirement(Requirement(id="REQ-0003", text="Third."))

        # Use basis vectors for known similarities
        emb1 = self._create_basis_vector(dim, 0)  # [1, 0, 0, ...]
        emb2 = self._create_basis_vector(dim, 1)  # [0, 1, 0, ...]
        emb3 = self._create_basis_vector(dim, 2)  # [0, 0, 1, ...]
        storage.save_embedding("REQ-0001", "test-model", "rev1", emb1)
        storage.save_embedding("REQ-0002", "test-model", "rev1", emb2)
        storage.save_embedding("REQ-0003", "test-model", "rev1", emb3)

        index = EmbeddingIndex(storage, "test-model", "rev1")
        index.build()

        # Query identical to REQ-0001 embedding should rank it first with similarity 1.0
        results = index.rank_similarities(emb1)

        assert len(results) == 3
        assert results[0][0] == "REQ-0001"
        assert np.isclose(results[0][1], 1.0)  # Perfect match
        # Others are orthogonal, similarity 0.0
        assert np.isclose(results[1][1], 0.0)
        assert np.isclose(results[2][1], 0.0)
        # Tie-breaking by ID for equal scores
        assert results[1][0] == "REQ-0002"
        assert results[2][0] == "REQ-0003"

    def test_rank_similarities_deterministic_tie_breaking(self, tmp_path):
        """Test deterministic tie-breaking by requirement ID."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        dim = get_embedding_dimension()
        storage.add_requirement(Requirement(id="REQ-0001", text="First requirement."))
        storage.add_requirement(Requirement(id="REQ-0002", text="Second requirement."))
        storage.add_requirement(Requirement(id="REQ-0003", text="Third requirement."))

        # Create identical embeddings for all three using basis vector
        emb = self._create_basis_vector(dim, 0)
        storage.save_embedding("REQ-0001", "test-model", "rev1", emb)
        storage.save_embedding("REQ-0002", "test-model", "rev1", emb)
        storage.save_embedding("REQ-0003", "test-model", "rev1", emb)

        index = EmbeddingIndex(storage, "test-model", "rev1")
        index.build()

        # Query identical to all embeddings
        results = index.rank_similarities(emb)

        assert len(results) == 3
        # All should have similarity 1.0
        assert all(np.isclose(score, 1.0) for _, score in results)
        # Should be sorted by requirement ID ascending for ties
        assert results[0][0] == "REQ-0001"
        assert results[1][0] == "REQ-0002"
        assert results[2][0] == "REQ-0003"

    def test_rank_similarities_sorted_descending(self, tmp_path):
        """Test results are sorted by descending similarity with known values."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        dim = get_embedding_dimension()
        storage.add_requirement(Requirement(id="REQ-0001", text="First."))
        storage.add_requirement(Requirement(id="REQ-0002", text="Second."))
        storage.add_requirement(Requirement(id="REQ-0003", text="Third."))

        # Create embeddings with mathematically known similarities to query
        # Use basis vector as query
        query = self._create_basis_vector(dim, 0)  # [1, 0, 0, ...]

        # emb1 = query (similarity 1.0)
        emb1 = query.copy()
        # emb2 = 0.5 similarity to query
        emb2 = self._create_vector_with_similarity(dim, query, 0.5)
        # emb3 = -0.5 similarity to query
        emb3 = self._create_vector_with_similarity(dim, query, -0.5)

        storage.save_embedding("REQ-0001", "test-model", "rev1", emb1)
        storage.save_embedding("REQ-0002", "test-model", "rev1", emb2)
        storage.save_embedding("REQ-0003", "test-model", "rev1", emb3)

        index = EmbeddingIndex(storage, "test-model", "rev1")
        index.build()

        results = index.rank_similarities(query)

        assert len(results) == 3
        assert results[0][0] == "REQ-0001"
        assert results[1][0] == "REQ-0002"
        assert results[2][0] == "REQ-0003"
        assert np.isclose(results[0][1], 1.0)
        assert np.isclose(results[1][1], 0.5)
        assert np.isclose(results[2][1], -0.5)
        assert results[0][1] > results[1][1] > results[2][1]

    def test_rank_similarities_not_built_raises(self, tmp_path):
        """Test ranking without building raises error."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        dim = get_embedding_dimension()
        index = EmbeddingIndex(storage, "test-model", "rev1")
        query = self._create_basis_vector(dim, 0)

        with pytest.raises(EmbeddingIndexError, match="Index not built"):
            index.rank_similarities(query)

    def test_rank_similarities_invalid_query_dimension(self, tmp_path):
        """Test ranking with wrong query dimension raises error."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        dim = get_embedding_dimension()
        storage.add_requirement(Requirement(id="REQ-0001", text="Test."))
        emb = self._create_basis_vector(dim, 0)
        storage.save_embedding("REQ-0001", "test-model", "rev1", emb)

        index = EmbeddingIndex(storage, "test-model", "rev1")
        index.build()

        # Wrong dimension
        bad_query = np.random.randn(100).astype(np.float32)
        bad_query = bad_query / np.linalg.norm(bad_query)

        with pytest.raises(EmbeddingIndexError, match="Expected query dimension"):
            index.rank_similarities(bad_query)

    def test_rank_similarities_invalid_query_not_normalized(self, tmp_path):
        """Test ranking with non-normalized query raises error."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        dim = get_embedding_dimension()
        storage.add_requirement(Requirement(id="REQ-0001", text="Test."))
        emb = self._create_basis_vector(dim, 0)
        storage.save_embedding("REQ-0001", "test-model", "rev1", emb)

        index = EmbeddingIndex(storage, "test-model", "rev1")
        index.build()

        # Not normalized
        bad_query = np.ones(dim, dtype=np.float32)

        with pytest.raises(EmbeddingIndexError, match="not unit length"):
            index.rank_similarities(bad_query)

    def test_rank_similarities_invalid_query_non_finite(self, tmp_path):
        """Test ranking with NaN/Inf query raises error."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        dim = get_embedding_dimension()
        storage.add_requirement(Requirement(id="REQ-0001", text="Test."))
        emb = self._create_basis_vector(dim, 0)
        storage.save_embedding("REQ-0001", "test-model", "rev1", emb)

        index = EmbeddingIndex(storage, "test-model", "rev1")
        index.build()

        bad_query = self._create_basis_vector(dim, 0)
        bad_query[0] = np.nan

        with pytest.raises(EmbeddingIndexError, match="non-finite values"):
            index.rank_similarities(bad_query)

    def test_rank_similarities_invalid_query_wrong_dtype(self, tmp_path):
        """Test ranking with wrong dtype raises error."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        dim = get_embedding_dimension()
        storage.add_requirement(Requirement(id="REQ-0001", text="Test."))
        emb = self._create_basis_vector(dim, 0)
        storage.save_embedding("REQ-0001", "test-model", "rev1", emb)

        index = EmbeddingIndex(storage, "test-model", "rev1")
        index.build()

        bad_query = self._create_basis_vector(dim, 0).astype(np.float64)

        with pytest.raises(EmbeddingIndexError, match="Expected float32 query"):
            index.rank_similarities(bad_query)

    def test_rank_similarities_invalid_query_wrong_ndim(self, tmp_path):
        """Test ranking with 2D query raises error."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        dim = get_embedding_dimension()
        storage.add_requirement(Requirement(id="REQ-0001", text="Test."))
        emb = self._create_basis_vector(dim, 0)
        storage.save_embedding("REQ-0001", "test-model", "rev1", emb)

        index = EmbeddingIndex(storage, "test-model", "rev1")
        index.build()

        bad_query = self._create_basis_vector(dim, 0).reshape(1, -1)

        with pytest.raises(EmbeddingIndexError, match="Expected 1D query"):
            index.rank_similarities(bad_query)

    def test_get_requirement_ids_not_built_raises(self, tmp_path):
        """Test getting requirement IDs without building raises error."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        index = EmbeddingIndex(storage, "test-model", "rev1")

        with pytest.raises(EmbeddingIndexError, match="Index not built"):
            index.get_requirement_ids()

    def test_get_matrix_not_built_raises(self, tmp_path):
        """Test getting matrix without building raises error."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        index = EmbeddingIndex(storage, "test-model", "rev1")

        with pytest.raises(EmbeddingIndexError, match="Index not built"):
            index.get_matrix()

    def test_rebuild(self, tmp_path):
        """Test rebuilding index after storage changes."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        dim = get_embedding_dimension()
        storage.add_requirement(Requirement(id="REQ-0001", text="First."))
        emb1 = self._create_basis_vector(dim, 0)
        storage.save_embedding("REQ-0001", "test-model", "rev1", emb1)

        index = EmbeddingIndex(storage, "test-model", "rev1")
        index.build()

        assert index.size == 1

        # Add another requirement and embedding
        storage.add_requirement(Requirement(id="REQ-0002", text="Second."))
        emb2 = self._create_basis_vector(dim, 1)
        storage.save_embedding("REQ-0002", "test-model", "rev1", emb2)

        # Rebuild
        index.rebuild()

        assert index.size == 2
        assert set(index.get_requirement_ids()) == {"REQ-0001", "REQ-0002"}

    def test_matrix_is_copy(self, tmp_path):
        """Test that get_matrix returns a copy, not the internal array."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        dim = get_embedding_dimension()
        storage.add_requirement(Requirement(id="REQ-0001", text="Test."))
        emb = self._create_basis_vector(dim, 0)
        storage.save_embedding("REQ-0001", "test-model", "rev1", emb)

        index = EmbeddingIndex(storage, "test-model", "rev1")
        index.build()

        matrix = index.get_matrix()
        matrix[0, 0] = 999.0  # Modify the copy

        # Internal matrix should be unchanged
        assert index.get_matrix()[0, 0] != 999.0

    def test_requirement_ids_is_copy(self, tmp_path):
        """Test that get_requirement_ids returns a copy."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        dim = get_embedding_dimension()
        storage.add_requirement(Requirement(id="REQ-0001", text="Test."))
        emb = self._create_basis_vector(dim, 0)
        storage.save_embedding("REQ-0001", "test-model", "rev1", emb)

        index = EmbeddingIndex(storage, "test-model", "rev1")
        index.build()

        ids = index.get_requirement_ids()
        ids.append("REQ-9999")  # Modify the copy

        # Internal list should be unchanged
        assert "REQ-9999" not in index.get_requirement_ids()

    def test_cosine_similarity_range(self, tmp_path):
        """Test that cosine similarities are in [-1, 1] range."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        dim = get_embedding_dimension()
        storage.add_requirement(Requirement(id="REQ-0001", text="Test."))
        emb = self._create_basis_vector(dim, 0)
        storage.save_embedding("REQ-0001", "test-model", "rev1", emb)

        index = EmbeddingIndex(storage, "test-model", "rev1")
        index.build()

        # Query with opposite direction (similarity -1)
        opposite_query = -emb
        results = index.rank_similarities(opposite_query)

        assert len(results) == 1
        assert np.isclose(results[0][1], -1.0)

        # Query with orthogonal direction (similarity 0)
        orth = self._create_basis_vector(dim, 1)
        results = index.rank_similarities(orth)

        assert len(results) == 1
        assert np.isclose(results[0][1], 0.0, atol=1e-5)

    def test_repeated_ranking_does_not_access_storage(self, tmp_path):
        """Test that repeated ranking calls do not access storage again."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        dim = get_embedding_dimension()
        storage.add_requirement(Requirement(id="REQ-0001", text="First."))
        storage.add_requirement(Requirement(id="REQ-0002", text="Second."))
        emb1 = self._create_basis_vector(dim, 0)
        emb2 = self._create_basis_vector(dim, 1)
        storage.save_embedding("REQ-0001", "test-model", "rev1", emb1)
        storage.save_embedding("REQ-0002", "test-model", "rev1", emb2)

        index = EmbeddingIndex(storage, "test-model", "rev1")
        index.build()

        # Mock the storage's get_embedding_matrix method to track calls
        # After build(), it should not be called again during ranking
        with patch.object(
            storage, "get_embedding_matrix", wraps=storage.get_embedding_matrix
        ) as mock_get_matrix:
            # First ranking call
            query = self._create_basis_vector(dim, 0)
            results1 = index.rank_similarities(query)

            # Second ranking call with different query
            query2 = self._create_basis_vector(dim, 1)
            results2 = index.rank_similarities(query2)

            # Third ranking call with same query as first
            results3 = index.rank_similarities(query)

            # Verify get_embedding_matrix was NOT called during ranking
            mock_get_matrix.assert_not_called()

        # All should succeed and return correct results
        assert len(results1) == 2
        assert len(results2) == 2
        assert len(results3) == 2
        assert results1 == results3  # Same query should give same results
        assert results1[0][0] == "REQ-0001"
        assert results2[0][0] == "REQ-0002"


class TestEmbeddingIndexValidation:
    """Tests for EmbeddingIndex validation logic."""

    def test_build_validates_matrix_dimension(self, tmp_path):
        """Test build validates matrix dimension."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        index = EmbeddingIndex(storage, "test-model", "rev1")

        # Create matrix with wrong dimension (100 instead of 384)
        matrix = np.ones((3, 100), dtype=np.float32)
        matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        ids = ["REQ-0001", "REQ-0002", "REQ-0003"]

        with pytest.raises(EmbeddingIndexError, match="Expected embedding dimension"):
            index._validate_matrix(matrix, ids)

    def test_build_validates_matrix_dtype(self, tmp_path):
        """Test build validates matrix dtype."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        dim = get_embedding_dimension()
        index = EmbeddingIndex(storage, "test-model", "rev1")

        # Create matrix with float64 dtype
        matrix = np.ones((3, dim), dtype=np.float64)
        matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        ids = ["REQ-0001", "REQ-0002", "REQ-0003"]

        with pytest.raises(EmbeddingIndexError, match="Expected float32 matrix"):
            index._validate_matrix(matrix, ids)

    def test_build_validates_matrix_normalized(self, tmp_path):
        """Test build validates matrix rows are normalized."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        dim = get_embedding_dimension()
        index = EmbeddingIndex(storage, "test-model", "rev1")

        # Create matrix with non-normalized rows
        matrix = np.ones((3, dim), dtype=np.float32)
        ids = ["REQ-0001", "REQ-0002", "REQ-0003"]

        with pytest.raises(EmbeddingIndexError, match="not unit length"):
            index._validate_matrix(matrix, ids)

    def test_build_validates_matrix_finite(self, tmp_path):
        """Test build validates matrix has finite values."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        dim = get_embedding_dimension()
        index = EmbeddingIndex(storage, "test-model", "rev1")

        # Create matrix with NaN values
        matrix = np.ones((3, dim), dtype=np.float32)
        matrix[0, 0] = np.nan
        matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        ids = ["REQ-0001", "REQ-0002", "REQ-0003"]

        with pytest.raises(EmbeddingIndexError, match="non-finite values"):
            index._validate_matrix(matrix, ids)

    def test_build_validates_requirement_ids_count(self, tmp_path):
        """Test build validates requirement ID count matches matrix rows."""
        # This is hard to test directly since storage.get_embedding_matrix
        # returns consistent data. But we can test the validation logic
        # by checking the internal _validate_matrix method.
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        dim = get_embedding_dimension()
        index = EmbeddingIndex(storage, "test-model", "rev1")

        # Create matrix with 3 rows but only 2 IDs
        matrix = np.ones((3, dim), dtype=np.float32)
        matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        ids = ["REQ-0001", "REQ-0002"]

        with pytest.raises(EmbeddingIndexError, match="does not match matrix rows"):
            index._validate_matrix(matrix, ids)

    def test_build_validates_duplicate_requirement_ids(self, tmp_path):
        """Test build validates no duplicate requirement IDs."""
        project = Project(name="Test Project", project_dir=tmp_path / "test_project")
        storage = ProjectStorage(project)
        storage.initialize()

        dim = get_embedding_dimension()
        index = EmbeddingIndex(storage, "test-model", "rev1")

        matrix = np.ones((3, dim), dtype=np.float32)
        matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        ids = ["REQ-0001", "REQ-0001", "REQ-0002"]  # Duplicate

        with pytest.raises(EmbeddingIndexError, match="Duplicate requirement IDs"):
            index._validate_matrix(matrix, ids)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
