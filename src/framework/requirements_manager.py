"""Requirement management logic separate from GUI widgets.

This module provides the core logic for managing requirements in memory,
independent of any GUI framework. It can be independently tested and extended.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from framework.models.requirements import Requirement


@dataclass
class RequirementManager:
    """Manages a collection of requirements in memory.

    This class handles requirement storage, validation, and retrieval
    without any dependency on GUI components.
    """

    _requirements: list[Requirement] = field(default_factory=list)
    _id_counter: int = field(default=0, init=False)

    def add_requirement(self, text: str) -> Requirement:
        """Add a new requirement with a generated identifier.

        Args:
            text: The natural-language requirement text.

        Returns:
            The created Requirement object.

        Raises:
            TypeError: If text is not a string.
            ValueError: If the text is empty or whitespace-only.
        """
        if not isinstance(text, str):
            raise TypeError(f"Requirement text must be a string, got {type(text).__name__}")

        stripped = text.strip()
        if not stripped:
            raise ValueError("Requirement text must not be empty or whitespace-only")

        req_id = f"REQ-{self._id_counter + 1:04d}"
        requirement = Requirement(id=req_id, text=stripped)
        self._requirements.append(requirement)
        self._id_counter += 1
        return requirement

    def get_requirements(self) -> list[Requirement]:
        """Get all requirements in the order they were added.

        Returns:
            A list of all requirements (copy to prevent external modification).
        """
        return list(self._requirements)

    def get_requirement_by_id(self, req_id: str) -> Requirement | None:
        """Find a requirement by its identifier.

        Args:
            req_id: The requirement identifier to search for.

        Returns:
            The Requirement if found, None otherwise.
        """
        for req in self._requirements:
            if req.id == req_id:
                return req
        return None

    def clear(self) -> None:
        """Remove all requirements and reset the ID counter."""
        self._requirements.clear()
        self._id_counter = 0

    def __len__(self) -> int:
        """Return the number of requirements."""
        return len(self._requirements)

    def __bool__(self) -> bool:
        """Return True if there are any requirements."""
        return bool(self._requirements)
