"""Requirement management logic separate from GUI widgets.

This module provides the core logic for managing requirements with persistent storage,
independent of any GUI framework. It can be independently tested and extended.
"""

from __future__ import annotations

import numpy as np

from framework.embedding import get_model_name, get_model_revision
from framework.models.requirements import Requirement
from framework.storage import ProjectStorage


class RequirementManager:
    """Manages a collection of requirements with persistent storage.

    This class handles requirement storage, validation, and retrieval
    without any dependency on GUI components.
    """

    def __init__(self, storage: ProjectStorage) -> None:
        """Initialize the manager with a storage backend.

        Args:
            storage: The ProjectStorage instance to use for persistence.
        """
        self._storage = storage
        self._id_counter = storage.get_next_requirement_number()

    def add_requirement(self, text: str) -> Requirement:
        """Add a new requirement with a generated identifier.

        Args:
            text: The natural-language requirement text.

        Returns:
            The created Requirement object.

        Raises:
            TypeError: If text is not a string.
            ValueError: If the text is empty or whitespace-only.
            ProjectStorageError: If the requirement cannot be persisted.
        """
        if not isinstance(text, str):
            raise TypeError(f"Requirement text must be a string, got {type(text).__name__}")

        stripped = text.strip()
        if not stripped:
            raise ValueError("Requirement text must not be empty or whitespace-only")

        req_id = f"REQ-{self._id_counter:04d}"
        requirement = Requirement(id=req_id, text=stripped)
        self._storage.add_requirement(requirement)
        self._id_counter += 1
        return requirement

    def add_requirement_with_embedding(self, text: str, embedding: np.ndarray) -> Requirement:
        """Add a new requirement with its embedding atomically.

        This method generates the requirement ID, creates the Requirement object,
        and saves both the requirement and its embedding in a single atomic transaction.
        The internal ID counter is updated only on successful persistence.

        Args:
            text: The natural-language requirement text.
            embedding: Normalized float32 embedding vector for the requirement.

        Returns:
            The created Requirement object with generated ID.

        Raises:
            TypeError: If text is not a string or embedding is not a numpy array.
            ValueError: If the text is empty or whitespace-only.
            ProjectStorageError: If the requirement or embedding cannot be persisted.
        """
        if not isinstance(text, str):
            raise TypeError(f"Requirement text must be a string, got {type(text).__name__}")

        if not isinstance(embedding, np.ndarray):
            raise TypeError(f"Embedding must be a numpy array, got {type(embedding).__name__}")

        stripped = text.strip()
        if not stripped:
            raise ValueError("Requirement text must not be empty or whitespace-only")

        req_id = f"REQ-{self._id_counter:04d}"
        requirement = Requirement(id=req_id, text=stripped)

        # Save requirement and embedding atomically
        self._storage.save_requirement_and_embedding(
            requirement=requirement,
            model_name=get_model_name(),
            model_revision=get_model_revision(),
            embedding=embedding,
        )

        # Only increment counter on successful save
        self._id_counter += 1
        return requirement

    def get_requirements(self) -> list[Requirement]:
        """Get all requirements in the order they were added.

        Returns:
            A list of all requirements (copy to prevent external modification).
        """
        return self._storage.get_requirements()

    def get_requirement_by_id(self, req_id: str) -> Requirement | None:
        """Find a requirement by its identifier.

        Args:
            req_id: The requirement identifier to search for.

        Returns:
            The Requirement if found, None otherwise.
        """
        return self._storage.get_requirement_by_id(req_id)

    def clear(self) -> None:
        """Clear is not supported for persistent storage.

        Raises:
            NotImplementedError: Always raised as clearing persistent data is not allowed.
        """
        raise NotImplementedError(
            "Clearing persistent requirements is not supported. Use project-level operations."
        )

    def __len__(self) -> int:
        """Return the number of requirements."""
        return len(self._storage.get_requirements())

    def delete_requirement(self, requirement_id: str) -> bool:
        """Delete a requirement by its identifier.

        Delegates to ProjectStorage for atomic deletion of the requirement
        and its associated embedding. The requirement ID is not reused.

        Args:
            requirement_id: The requirement identifier to delete.

        Returns:
            True if the requirement was deleted, False if it did not exist.

        Raises:
            ProjectStorageError: If the deletion fails.
        """
        return self._storage.delete_requirement(requirement_id)

    def __bool__(self) -> bool:
        """Return True if there are any requirements."""
        return bool(self._storage.get_requirements())
