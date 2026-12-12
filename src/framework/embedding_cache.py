"""Embedding cache validity detection and synchronization for requirement consistency analysis.

This module provides the EmbeddingCacheInspector class for inspecting
and classifying the validity status of stored requirement embeddings,
and the EmbeddingCacheSynchronizer class for synchronizing the cache
by encoding missing or invalid embeddings.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Final

import numpy as np

from framework.embedding import (
    encode_batch,
    get_embedding_dimension,
    get_model_name,
    get_model_revision,
    get_preprocessing_version,
)
from framework.embedding_index import EmbeddingIndex
from framework.storage import CorruptedEmbeddingError, DatabaseError, ProjectStorage

logger = logging.getLogger(__name__)


class EmbeddingCacheStatus(Enum):
    """Validity status of a requirement's cached embedding."""

    VALID = "VALID"
    MISSING = "MISSING"
    STALE = "STALE"
    INCOMPATIBLE = "INCOMPATIBLE"
    CORRUPTED = "CORRUPTED"


# Current model identity constants
_CURRENT_MODEL_NAME: Final = get_model_name()
_CURRENT_MODEL_REVISION: Final = get_model_revision()
_CURRENT_PREPROCESSING_VERSION: Final = get_preprocessing_version()
_CURRENT_DIMENSION: Final = get_embedding_dimension()


@dataclass(frozen=True, slots=True)
class EmbeddingCacheEntry:
    """Represents a single requirement's embedding cache status.

    Attributes:
        requirement_id: The requirement identifier.
        status: The cache validity status.
        stored_model_name: The model name stored with the embedding (if any).
        stored_model_revision: The model revision stored with the embedding (if any).
        stored_text_hash: The text hash stored with the embedding (if any).
        stored_preprocessing_version: The preprocessing version stored with the embedding (if any).
        stored_dimension: The dimension stored with the embedding (if any).
        current_text_hash: The current text hash of the requirement (if requirement exists).
        error_message: Optional error message for CORRUPTED status.
    """

    requirement_id: str
    status: EmbeddingCacheStatus
    stored_model_name: str | None = None
    stored_model_revision: str | None = None
    stored_text_hash: str | None = None
    stored_preprocessing_version: int | None = None
    stored_dimension: int | None = None
    current_text_hash: str | None = None
    error_message: str | None = None


class EmbeddingCacheInspector:
    """Inspects and classifies embedding cache validity for all requirements in a project.

    This class reads embeddings from storage and classifies each requirement's
    embedding as VALID, MISSING, STALE, INCOMPATIBLE, or CORRUPTED based on:
    - Text hash comparison (detects requirement text changes)
    - Model identity comparison (detects model/revision changes)
    - Preprocessing version comparison (detects pipeline changes)
    - Vector validation (detects corrupted embeddings)

    A corrupted embedding does not prevent inspection of other requirements.
    Database access failures propagate as errors.
    """

    def __init__(self, storage: ProjectStorage) -> None:
        """Initialize the cache inspector.

        Args:
            storage: ProjectStorage instance for accessing requirements and embeddings.
        """
        self._storage = storage

    def inspect_all(self) -> list[EmbeddingCacheEntry]:
        """Inspect all requirements and classify their embedding cache status.

        Returns:
            List of EmbeddingCacheEntry objects, one per requirement,
            sorted by requirement ID.

        Raises:
            DatabaseError: If database access fails.
        """
        requirements = self._storage.get_requirements()
        entries = []

        for req in requirements:
            entry = self._inspect_requirement(req)
            entries.append(entry)

        # Sort by requirement ID for deterministic output
        entries.sort(key=lambda e: e.requirement_id)
        return entries

    def inspect_requirement(self, requirement_id: str) -> EmbeddingCacheEntry:
        """Inspect a single requirement's embedding cache status.

        Args:
            requirement_id: The requirement identifier.

        Returns:
            EmbeddingCacheEntry for the specified requirement.

        Raises:
            DatabaseError: If database access fails.
        """
        req = self._storage.get_requirement_by_id(requirement_id)
        if req is None:
            # Requirement doesn't exist - treat as MISSING embedding
            return EmbeddingCacheEntry(
                requirement_id=requirement_id,
                status=EmbeddingCacheStatus.MISSING,
            )
        return self._inspect_requirement(req)

    def _inspect_requirement(self, req) -> EmbeddingCacheEntry:
        """Inspect a single requirement's embedding cache status.

        Args:
            req: The Requirement object.

        Returns:
            EmbeddingCacheEntry for the requirement.
        """
        requirement_id = req.id
        current_text_hash = self._compute_text_hash(req.text)

        try:
            embedding_data = self._storage.get_embedding(requirement_id)
        except CorruptedEmbeddingError as e:
            # Storage validation failed - embedding is corrupted
            return EmbeddingCacheEntry(
                requirement_id=requirement_id,
                status=EmbeddingCacheStatus.CORRUPTED,
                current_text_hash=current_text_hash,
                error_message=str(e),
            )
        except DatabaseError:
            # True database access failure - propagate
            raise

        if embedding_data is None:
            # No embedding stored for this requirement
            return EmbeddingCacheEntry(
                requirement_id=requirement_id,
                status=EmbeddingCacheStatus.MISSING,
                current_text_hash=current_text_hash,
            )

        # Unpack embedding data (already validated by storage)
        (
            embedding,
            stored_model_name,
            stored_model_revision,
            stored_text_hash,
            stored_preprocessing_version,
        ) = embedding_data

        stored_dimension = embedding.shape[0] if embedding is not None else None

        # Check for INCOMPATIBLE model identity
        model_mismatch = (
            stored_model_name != _CURRENT_MODEL_NAME
            or stored_model_revision != _CURRENT_MODEL_REVISION
        )
        if model_mismatch:
            return EmbeddingCacheEntry(
                requirement_id=requirement_id,
                status=EmbeddingCacheStatus.INCOMPATIBLE,
                stored_model_name=stored_model_name,
                stored_model_revision=stored_model_revision,
                stored_text_hash=stored_text_hash,
                stored_preprocessing_version=stored_preprocessing_version,
                stored_dimension=stored_dimension,
                current_text_hash=current_text_hash,
            )

        # Check for INCOMPATIBLE preprocessing version
        if stored_preprocessing_version != _CURRENT_PREPROCESSING_VERSION:
            return EmbeddingCacheEntry(
                requirement_id=requirement_id,
                status=EmbeddingCacheStatus.INCOMPATIBLE,
                stored_model_name=stored_model_name,
                stored_model_revision=stored_model_revision,
                stored_text_hash=stored_text_hash,
                stored_preprocessing_version=stored_preprocessing_version,
                stored_dimension=stored_dimension,
                current_text_hash=current_text_hash,
            )

        # Check for STALE text hash (requirement text changed)
        if stored_text_hash != current_text_hash:
            return EmbeddingCacheEntry(
                requirement_id=requirement_id,
                status=EmbeddingCacheStatus.STALE,
                stored_model_name=stored_model_name,
                stored_model_revision=stored_model_revision,
                stored_text_hash=stored_text_hash,
                stored_preprocessing_version=stored_preprocessing_version,
                stored_dimension=stored_dimension,
                current_text_hash=current_text_hash,
            )

        # All checks passed - embedding is VALID
        return EmbeddingCacheEntry(
            requirement_id=requirement_id,
            status=EmbeddingCacheStatus.VALID,
            stored_model_name=stored_model_name,
            stored_model_revision=stored_model_revision,
            stored_text_hash=stored_text_hash,
            stored_preprocessing_version=stored_preprocessing_version,
            stored_dimension=stored_dimension,
            current_text_hash=current_text_hash,
        )

    def _compute_text_hash(self, text: str) -> str:
        """Compute SHA-256 hash of requirement text.

        Args:
            text: The requirement text.

        Returns:
            Hex-encoded SHA-256 hash.
        """
        import hashlib

        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get_valid_requirement_ids(self) -> list[str]:
        """Get requirement IDs with VALID embeddings.

        Returns:
            List of requirement IDs that have VALID embeddings.

        Raises:
            DatabaseError: If database access fails.
        """
        entries = self.inspect_all()
        return [
            entry.requirement_id for entry in entries if entry.status == EmbeddingCacheStatus.VALID
        ]

    def get_invalid_requirement_ids(self) -> list[str]:
        """Get requirement IDs with non-VALID embeddings.

        Returns:
            List of requirement IDs that have MISSING, STALE, INCOMPATIBLE,
            or CORRUPTED embeddings.

        Raises:
            DatabaseError: If database access fails.
        """
        entries = self.inspect_all()
        return [
            entry.requirement_id for entry in entries if entry.status != EmbeddingCacheStatus.VALID
        ]

    def get_status_summary(self) -> dict[EmbeddingCacheStatus, int]:
        """Get a summary count of each cache status.

        Returns:
            Dictionary mapping EmbeddingCacheStatus to count.

        Raises:
            DatabaseError: If database access fails.
        """
        entries = self.inspect_all()
        summary: dict[EmbeddingCacheStatus, int] = dict.fromkeys(EmbeddingCacheStatus, 0)
        for entry in entries:
            summary[entry.status] += 1
        return summary


class EmbeddingCacheSynchronizerError(Exception):
    """Base exception for embedding cache synchronization errors."""

    pass


class EmbeddingCacheSynchronizer:
    """Synchronizes the embedding cache by encoding missing or invalid embeddings.

    Uses EmbeddingCacheInspector to identify invalid or missing embeddings,
    batch-encodes only affected requirement texts, saves embeddings using
    hashes of the same text snapshots used for encoding, and verifies that
    all approved requirements have valid embeddings before returning a
    complete EmbeddingIndex.

    Skips inference when all embeddings are valid or the repository is empty.
    Propagates failures without returning a partial or stale index.
    """

    def __init__(self, storage: ProjectStorage) -> None:
        """Initialize the cache synchronizer.

        Args:
            storage: ProjectStorage instance for accessing requirements and embeddings.
        """
        self._storage = storage
        self._inspector = EmbeddingCacheInspector(storage)

    def synchronize(self) -> EmbeddingIndex:
        """Synchronize the embedding cache and return a complete EmbeddingIndex.

        Inspects all requirements, encodes embeddings for those with
        non-VALID status, saves them to storage, then reinspects all
        current requirements, requires VALID embeddings for all, builds
        the index and verifies exact requirement ID coverage before returning.

        Returns:
            A built EmbeddingIndex containing embeddings for all requirements.

        Raises:
            EmbeddingCacheSynchronizerError: If synchronization fails at any step.
            DatabaseError: If database access fails.
        """
        logger.info("Starting embedding cache synchronization")

        # Initial inspection to identify invalid/missing embeddings
        initial_entries = self._inspector.inspect_all()

        if not initial_entries:
            # Empty repository - skip inference, build empty index
            logger.info("Repository is empty, skipping inference")
            return self._build_and_verify_index(set())

        # Check if all embeddings are already VALID
        invalid_entries = [e for e in initial_entries if e.status != EmbeddingCacheStatus.VALID]

        if not invalid_entries:
            # All embeddings are valid - skip inference
            logger.info("All embeddings are VALID, skipping inference")
            current_ids = {e.requirement_id for e in initial_entries}
            return self._build_and_verify_index(current_ids)

        # Collect requirement IDs and texts that need encoding
        requirement_ids_to_encode = []
        texts_to_encode = []
        text_hashes = []

        for entry in invalid_entries:
            req = self._storage.get_requirement_by_id(entry.requirement_id)
            if req is None:
                # Requirement was deleted since inspection - skip
                logger.warning(
                    "Requirement %s not found during synchronization, skipping",
                    entry.requirement_id,
                )
                continue

            requirement_ids_to_encode.append(entry.requirement_id)
            texts_to_encode.append(req.text)
            text_hashes.append(self._compute_text_hash(req.text))

        if not requirement_ids_to_encode:
            # All invalid entries were for deleted requirements
            logger.info("No valid requirements to encode after filtering")
            current_ids = {
                e.requirement_id
                for e in initial_entries
                if self._storage.get_requirement_by_id(e.requirement_id) is not None
            }
            return self._build_and_verify_index(current_ids)

        # Batch encode only the affected requirement texts
        logger.info("Encoding %d requirement(s)", len(texts_to_encode))
        try:
            embeddings = encode_batch(texts_to_encode)
        except Exception as e:
            raise EmbeddingCacheSynchronizerError(f"Failed to encode requirement texts: {e}") from e

        # Validate embedding count matches
        if embeddings.shape[0] != len(texts_to_encode):
            raise EmbeddingCacheSynchronizerError(
                f"Encoder returned {embeddings.shape[0]} embeddings "
                f"for {len(texts_to_encode)} input texts"
            )

        # Save embeddings using the same text hashes used for encoding
        get_preprocessing_version()  # Ensure preprocessing version is current
        model_name = get_model_name()
        model_revision = get_model_revision()

        for req_id, embedding, text_hash in zip(
            requirement_ids_to_encode, embeddings, text_hashes, strict=True
        ):
            try:
                self._storage.save_embedding(
                    requirement_id=req_id,
                    model_name=model_name,
                    model_revision=model_revision,
                    embedding=embedding,
                    expected_text_hash=text_hash,
                )
            except Exception as e:
                raise EmbeddingCacheSynchronizerError(
                    f"Failed to save embedding for requirement {req_id}: {e}"
                ) from e

        logger.info("Saved %d embedding(s) to storage", len(requirement_ids_to_encode))

        # Reinspect ALL current requirements after encoding/saving
        # This ensures we have a fresh view of the cache state
        final_entries = self._inspector.inspect_all()

        # Verify all current requirements have VALID embeddings
        for entry in final_entries:
            if entry.status != EmbeddingCacheStatus.VALID:
                raise EmbeddingCacheSynchronizerError(
                    f"Requirement {entry.requirement_id} has non-VALID embedding "
                    f"after synchronization: {entry.status.value}"
                )

        # Build and verify index with exact requirement ID coverage
        current_ids = {e.requirement_id for e in final_entries}
        return self._build_and_verify_index(current_ids)

    def _build_and_verify_index(self, expected_ids: set[str]) -> EmbeddingIndex:
        """Build EmbeddingIndex and verify exact requirement ID coverage.

        Args:
            expected_ids: Set of requirement IDs that should be in the index.

        Returns:
            A built EmbeddingIndex with verified coverage.

        Raises:
            EmbeddingCacheSynchronizerError: If index build fails or coverage mismatch.
        """
        model_name = get_model_name()
        model_revision = get_model_revision()

        index = EmbeddingIndex(
            self._storage,
            model_name,
            model_revision,
        )

        try:
            index.build()
        except Exception as e:
            raise EmbeddingCacheSynchronizerError(f"Failed to build EmbeddingIndex: {e}") from e

        # Verify exact requirement ID coverage
        actual_ids = set(index.get_requirement_ids())

        missing_ids = expected_ids - actual_ids
        if missing_ids:
            raise EmbeddingCacheSynchronizerError(
                f"Index is missing embeddings for requirement(s): {sorted(missing_ids)}"
            )

        extra_ids = actual_ids - expected_ids
        if extra_ids:
            raise EmbeddingCacheSynchronizerError(
                f"Index contains unexpected requirement(s): {sorted(extra_ids)}"
            )

        # Verify index size matches expected count
        if index.size != len(expected_ids):
            raise EmbeddingCacheSynchronizerError(
                f"Index size ({index.size}) does not match expected count ({len(expected_ids)})"
            )

        logger.info(
            "Embedding cache synchronization complete. Index contains %d embeddings.",
            index.size,
        )
        return index

    def _compute_text_hash(self, text: str) -> str:
        """Compute SHA-256 hash of requirement text.

        Args:
            text: The requirement text.

        Returns:
            Hex-encoded SHA-256 hash.
        """
        import hashlib

        return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EmbeddingCacheManager:
    """Manages the embedding cache lifecycle for a single project.

    This class provides a high-level interface for initializing, accessing,
    invalidating, and refreshing the embedding cache. It wraps the
    EmbeddingCacheSynchronizer and EmbeddingIndex to provide a simple
    project-isolated cache management API.

    The manager ensures:
    - Index is initialized once using the synchronizer
    - Initialized index is reused without repeated synchronization
    - Explicit invalidation and refresh are supported
    - No outdated index is exposed after invalidation or failed refresh
    - Project instances are isolated (each manager manages one project)
    """

    def __init__(self, storage: ProjectStorage) -> None:
        """Initialize the cache manager for a project.

        Args:
            storage: ProjectStorage instance for the project.
        """
        self._storage = storage
        self._synchronizer = EmbeddingCacheSynchronizer(storage)
        self._index: EmbeddingIndex | None = None
        self._is_initialized = False
        self._is_invalidated = False

    @property
    def is_initialized(self) -> bool:
        """Check if the cache has been initialized with a valid index."""
        return self._is_initialized and self._index is not None and self._index.is_built

    @property
    def is_invalidated(self) -> bool:
        """Check if the cache has been explicitly invalidated."""
        return self._is_invalidated

    def initialize(self) -> EmbeddingIndex:
        """Initialize the embedding cache by synchronizing and building the index.
        This method runs the full synchronization process (inspection, encoding,
        saving, reinspection, index build, and verification) exactly once.
        Subsequent calls return the cached index without re-synchronizing.
        Returns:
            The built EmbeddingIndex containing embeddings for all requirements.
        Raises:
            EmbeddingCacheSynchronizerError: If synchronization fails.
            DatabaseError: If database access fails.
        """
        if self._is_initialized and self._index is not None and self._index.is_built:
            # Already initialized - return cached index
            return self._index
        # Run full synchronization
        self._index = self._synchronizer.synchronize()
        self._is_initialized = True
        self._is_invalidated = False
        return self._index

    def get_index(self) -> EmbeddingIndex:
        """Get the current embedding index.
        Returns the initialized index if available. If the cache has been
        invalidated or not yet initialized, raises an error to prevent
        exposure of outdated or uninitialized state.
        Returns:
            The current EmbeddingIndex.
        Raises:
            RuntimeError: If cache is not initialized or has been invalidated.
        """
        if self._is_invalidated:
            raise RuntimeError("Embedding cache has been invalidated. Call refresh() to rebuild.")
        if not self._is_initialized or self._index is None or not self._index.is_built:
            raise RuntimeError("Embedding cache not initialized. Call initialize() first.")
        return self._index

    def invalidate(self) -> None:
        """Explicitly invalidate the current cache.
        After invalidation, get_index() will raise an error until refresh()
        is called. The underlying storage is not modified - only the
        in-memory index is marked as invalid.
        """
        self._is_invalidated = True
        self._index = None
        self._is_initialized = False

    def refresh(self) -> EmbeddingIndex:
        """Refresh the embedding cache by running full synchronization.
        This method runs the complete synchronization process regardless of
        the current cache state. It is equivalent to calling invalidate()
        followed by initialize().
        Returns:
            The newly built EmbeddingIndex.
        Raises:
            EmbeddingCacheSynchronizerError: If synchronization fails.
            DatabaseError: If database access fails.
        """
        self.invalidate()
        return self.initialize()

    def get_status_summary(self) -> dict[EmbeddingCacheStatus, int]:
        """Get a summary of embedding cache statuses without building the index.
        This method uses the inspector directly and does not require
        the cache to be initialized.
        Returns:
            Dictionary mapping EmbeddingCacheStatus to count.
        Raises:
            DatabaseError: If database access fails.
        """
        inspector = EmbeddingCacheInspector(self._storage)
        return inspector.get_status_summary()

    def get_valid_requirement_ids(self) -> list[str]:
        """Get requirement IDs with VALID embeddings without building the index.
        Returns:
            List of requirement IDs that have VALID embeddings.
        Raises:
            DatabaseError: If database access fails.
        """
        inspector = EmbeddingCacheInspector(self._storage)
        return inspector.get_valid_requirement_ids()

    def get_invalid_requirement_ids(self) -> list[str]:
        """Get requirement IDs with non-VALID embeddings without building the index.
        Returns:
            List of requirement IDs that have MISSING, STALE, INCOMPATIBLE,
            or CORRUPTED embeddings.
        Raises:
            DatabaseError: If database access fails.
        """
        inspector = EmbeddingCacheInspector(self._storage)
        return inspector.get_invalid_requirement_ids()

    def save_requirement_embedding(
        self,
        requirement_id: str,
        requirement_text: str,
        embedding: np.ndarray,
    ) -> None:
        """Save embedding for a newly added requirement atomically.

        This method encodes and saves the embedding for a requirement that was
        just added to the database. It uses the same text hash for encoding
        and persistence to ensure atomicity.

        Args:
            requirement_id: The requirement identifier.
            requirement_text: The requirement text (used for hash verification).
            embedding: The pre-computed embedding vector.

        Raises:
            EmbeddingCacheSynchronizerError: If saving fails.
            DatabaseError: If database access fails.
        """
        import hashlib

        from framework.embedding import (
            get_model_name,
            get_model_revision,
        )

        # Validate embedding
        if embedding.shape[0] != get_embedding_dimension():
            raise EmbeddingCacheSynchronizerError(
                f"Embedding dimension {embedding.shape[0]} does not match expected "
                f"{get_embedding_dimension()}"
            )
        if embedding.dtype != np.float32:
            raise EmbeddingCacheSynchronizerError(
                f"Expected float32 embedding, got {embedding.dtype}"
            )
        if not np.isfinite(embedding).all():
            raise EmbeddingCacheSynchronizerError("Embedding contains non-finite values")
        norm = np.linalg.norm(embedding)
        if not np.isclose(norm, 1.0, rtol=1e-5):
            raise EmbeddingCacheSynchronizerError(f"Embedding is not unit length (norm={norm:.6f})")

        # Compute text hash
        text_hash = hashlib.sha256(requirement_text.encode("utf-8")).hexdigest()

        # Save to storage
        try:
            self._storage.save_embedding(
                requirement_id=requirement_id,
                model_name=get_model_name(),
                model_revision=get_model_revision(),
                embedding=embedding,
                expected_text_hash=text_hash,
            )
        except Exception as e:
            raise EmbeddingCacheSynchronizerError(
                f"Failed to save embedding for requirement {requirement_id}: {e}"
            ) from e

        # Invalidate cache so it will be refreshed on next access
        self.invalidate()
