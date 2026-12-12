"""In-memory embedding matrix and similarity ranking for requirement consistency analysis.

This module provides the EmbeddingIndex class for building and querying
an in-memory float32 embedding matrix with explicit row-to-requirement ID mapping.
"""

from __future__ import annotations

import logging

import numpy as np

from framework.embedding import get_embedding_dimension, get_preprocessing_version
from framework.storage import ProjectStorage

logger = logging.getLogger(__name__)


class EmbeddingIndexError(Exception):
    """Base exception for embedding index errors."""

    pass


class EmbeddingIndex:
    """In-memory embedding matrix for fast similarity search.

    Builds a float32 matrix from stored embeddings for a specific model
    and revision, maintaining an explicit row-to-requirement ID mapping.
    Supports cosine similarity ranking via matrix-vector multiplication.
    """

    def __init__(
        self,
        storage: ProjectStorage,
        model_name: str,
        model_revision: str,
    ) -> None:
        """Initialize the embedding index.

        Args:
            storage: ProjectStorage instance for retrieving embeddings.
            model_name: Name of the embedding model.
            model_revision: Revision of the embedding model.
        """
        self._storage = storage
        self._model_name = model_name
        self._model_revision = model_revision
        self._matrix: np.ndarray | None = None
        self._requirement_ids: list[str] = []
        self._is_built = False

    @property
    def model_name(self) -> str:
        """Get the model name."""
        return self._model_name

    @property
    def model_revision(self) -> str:
        """Get the model revision."""
        return self._model_revision

    @property
    def is_built(self) -> bool:
        """Check if the index has been built."""
        return self._is_built

    @property
    def size(self) -> int:
        """Get the number of embeddings in the index."""
        return len(self._requirement_ids)

    @property
    def dimension(self) -> int:
        """Get the embedding dimension."""
        return get_embedding_dimension()

    def build(self) -> None:
        """Build the in-memory embedding matrix from storage.

        Retrieves all embeddings for the configured model and revision,
        validates them, and constructs the matrix with explicit row-to-ID mapping.

        Raises:
            EmbeddingIndexError: If embeddings are invalid or matrix construction fails.
        """
        logger.info(
            "Building embedding index for model=%s revision=%s",
            self._model_name,
            self._model_revision,
        )

        # Get embeddings from storage
        result = self._storage.get_embedding_matrix(self._model_name, self._model_revision)

        if result is None:
            # Empty repository - valid state
            dim = get_embedding_dimension()
            self._matrix = np.empty((0, dim), dtype=np.float32)
            self._requirement_ids = []
            self._is_built = True
            logger.info("Embedding index built with 0 embeddings (empty repository)")
            return

        matrix, requirement_ids, preprocessing_versions = result

        # Validate preprocessing versions count matches matrix rows
        if len(preprocessing_versions) != matrix.shape[0]:
            raise EmbeddingIndexError(
                f"Preprocessing version count ({len(preprocessing_versions)}) "
                f"does not match matrix rows ({matrix.shape[0]})"
            )

        # Validate preprocessing versions - accept only exact match with current version
        current_version = get_preprocessing_version()
        for i, version in enumerate(preprocessing_versions):
            if version != current_version:
                req_id = requirement_ids[i]
                raise EmbeddingIndexError(
                    f"Incompatible preprocessing version {version} for requirement {req_id}. "
                    f"Expected {current_version} (current). "
                    f"Legacy embeddings with unknown preprocessing versions are incompatible."
                )

        # Validate matrix
        self._validate_matrix(matrix, requirement_ids)

        # Store the matrix and mapping
        self._matrix = matrix
        self._requirement_ids = requirement_ids
        self._is_built = True

        logger.info(
            "Embedding index built with %d embeddings of dimension %d",
            self.size,
            self.dimension,
        )

    def _validate_matrix(self, matrix: np.ndarray, requirement_ids: list[str]) -> None:
        """Validate the embedding matrix and requirement IDs.

        Args:
            matrix: The embedding matrix to validate.
            requirement_ids: List of requirement IDs corresponding to matrix rows.

        Raises:
            EmbeddingIndexError: If validation fails.
        """
        if not isinstance(matrix, np.ndarray):
            raise EmbeddingIndexError(
                f"Expected numpy array for matrix, got {type(matrix).__name__}"
            )

        if matrix.ndim != 2:
            raise EmbeddingIndexError(f"Expected 2D matrix, got {matrix.ndim}D array")

        expected_dim = get_embedding_dimension()
        if matrix.shape[1] != expected_dim:
            raise EmbeddingIndexError(
                f"Expected embedding dimension {expected_dim}, got {matrix.shape[1]}"
            )

        if matrix.dtype != np.float32:
            raise EmbeddingIndexError(f"Expected float32 matrix, got {matrix.dtype}")

        if not np.isfinite(matrix).all():
            raise EmbeddingIndexError("Matrix contains non-finite values (NaN or Inf)")

        # Validate all vectors are unit length (normalized)
        norms = np.linalg.norm(matrix, axis=1)
        if not np.allclose(norms, 1.0, rtol=1e-5):
            raise EmbeddingIndexError("Matrix rows are not unit length (not normalized)")

        # Validate requirement IDs
        if len(requirement_ids) != matrix.shape[0]:
            raise EmbeddingIndexError(
                f"Requirement ID count ({len(requirement_ids)}) "
                f"does not match matrix rows ({matrix.shape[0]})"
            )

        if len(set(requirement_ids)) != len(requirement_ids):
            raise EmbeddingIndexError("Duplicate requirement IDs in mapping")

    def _validate_query(self, query: np.ndarray) -> None:
        """Validate a query embedding.

        Args:
            query: The query embedding to validate.

        Raises:
            EmbeddingIndexError: If validation fails.
        """
        if not isinstance(query, np.ndarray):
            raise EmbeddingIndexError(f"Expected numpy array for query, got {type(query).__name__}")

        if query.ndim != 1:
            raise EmbeddingIndexError(f"Expected 1D query embedding, got {query.ndim}D array")

        expected_dim = get_embedding_dimension()
        if query.shape[0] != expected_dim:
            raise EmbeddingIndexError(
                f"Expected query dimension {expected_dim}, got {query.shape[0]}"
            )

        if query.dtype != np.float32:
            raise EmbeddingIndexError(f"Expected float32 query, got {query.dtype}")

        if not np.isfinite(query).all():
            raise EmbeddingIndexError("Query contains non-finite values (NaN or Inf)")

        norm = np.linalg.norm(query)
        if not np.isclose(norm, 1.0, rtol=1e-5):
            raise EmbeddingIndexError(f"Query is not unit length (norm={norm:.6f}, expected 1.0)")

    def rank_similarities(self, query: np.ndarray) -> list[tuple[str, float]]:
        """Compute cosine similarities and return ranked results.

        Uses matrix-vector multiplication for efficient computation.
        Returns requirement IDs and scores sorted by descending similarity
        with deterministic tie-breaking by requirement ID.

        Args:
            query: Normalized float32 query embedding of shape (384,).

        Returns:
            List of (requirement_id, similarity_score) tuples sorted by
            descending similarity, then ascending requirement ID for ties.

        Raises:
            EmbeddingIndexError: If index not built, query invalid, or computation fails.
        """
        if not self._is_built:
            raise EmbeddingIndexError("Index not built. Call build() first.")

        self._validate_query(query)

        if self.size == 0:
            # Empty repository - return empty list
            return []

        # Compute cosine similarities via matrix-vector multiplication
        # Since both matrix rows and query are normalized, dot product = cosine similarity
        try:
            similarities = self._matrix @ query  # Shape: (N,)
        except ValueError as e:
            raise EmbeddingIndexError(f"Matrix-vector multiplication failed: {e}") from e

        # Validate output
        if similarities.shape != (self.size,):
            raise EmbeddingIndexError(
                f"Unexpected similarity shape: {similarities.shape}, expected ({self.size},)"
            )

        if not np.isfinite(similarities).all():
            raise EmbeddingIndexError("Computed similarities contain non-finite values")

        # Clip to [-1, 1] to handle numerical precision issues
        similarities = np.clip(similarities, -1.0, 1.0)

        # Create list of (requirement_id, similarity) pairs
        results = list(zip(self._requirement_ids, similarities.tolist(), strict=True))

        # Sort by descending similarity, then ascending requirement ID
        # for deterministic tie-breaking
        results.sort(key=lambda x: (-x[1], x[0]))

        return results

    def get_requirement_ids(self) -> list[str]:
        """Get the list of requirement IDs in matrix row order.

        Returns:
            List of requirement IDs corresponding to matrix rows.

        Raises:
            EmbeddingIndexError: If index not built.
        """
        if not self._is_built:
            raise EmbeddingIndexError("Index not built. Call build() first.")
        return self._requirement_ids.copy()

    def get_matrix(self) -> np.ndarray:
        """Get the embedding matrix.

        Returns:
            The float32 embedding matrix of shape (N, 384).

        Raises:
            EmbeddingIndexError: If index not built.
        """
        if not self._is_built:
            raise EmbeddingIndexError("Index not built. Call build() first.")
        return self._matrix.copy()

    def rebuild(self) -> None:
        """Rebuild the index from storage.

        Useful after embeddings have been added/updated/deleted in storage.
        """
        self._is_built = False
        self._matrix = None
        self._requirement_ids = []
        self.build()

    def get_all_embeddings(self) -> list[tuple[str, str, list[float]]]:
        """Get all embeddings with requirement IDs and texts for semantic analysis.

        Returns:
            List of (requirement_id, original_text, embedding_vector) tuples.

        Raises:
            EmbeddingIndexError: If index not built.
        """
        if not self._is_built:
            raise EmbeddingIndexError("Index not built. Call build() first.")

        if self.size == 0:
            return []

        # Get texts from storage
        # We need to fetch the original texts for each requirement ID
        requirements = self._storage.get_requirements()
        req_text_map = {req.id: req.text for req in requirements}

        results = []
        matrix = self.get_matrix()
        for i, req_id in enumerate(self._requirement_ids):
            text = req_text_map.get(req_id, "")
            embedding = matrix[i].tolist()
            results.append((req_id, text, embedding))

        return results

    def verify_ids_match_repository(self) -> None:
        """Verify that the index requirement IDs match the current repository.

        Compares the requirement IDs in the index against the current
        requirements in storage. Raises an error if there's a mismatch.

        Raises:
            EmbeddingIndexError: If index not built or IDs don't match.
        """
        if not self._is_built:
            raise EmbeddingIndexError("Index not built. Call build() first.")

        # Get current requirement IDs from storage
        current_requirements = self._storage.get_requirements()
        current_ids = {req.id for req in current_requirements}
        index_ids = set(self._requirement_ids)

        if current_ids != index_ids:
            missing_in_index = current_ids - index_ids
            extra_in_index = index_ids - current_ids
            details = []
            if missing_in_index:
                details.append(f"missing in index: {sorted(missing_in_index)}")
            if extra_in_index:
                details.append(f"extra in index: {sorted(extra_in_index)}")
            raise EmbeddingIndexError(
                f"Ranked index IDs do not match repository IDs. "
                f"Repository has {len(current_ids)} requirements, index has {len(index_ids)}. "
                f"{'; '.join(details)}"
            )
