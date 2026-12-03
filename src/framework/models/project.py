"""Project data model for the framework.

This module defines the Project dataclass which represents a framework project
with persistent storage for requirements.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


@dataclass
class Project:
    """Represents a framework project with persistent requirement storage.

    Attributes:
        id: Stable unique identifier for the project.
        name: Human-readable project name.
        project_dir: Directory where the project database is stored.
        source_code_dir: Optional directory of the software being tested.
        created_at: Timestamp when the project was created.
        updated_at: Timestamp when the project was last modified.
    """

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = ""
    project_dir: Path = field(default_factory=Path)
    source_code_dir: Path | None = None
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)

    def __post_init__(self) -> None:
        """Validate and normalize fields after initialization."""
        if isinstance(self.project_dir, str):
            self.project_dir = Path(self.project_dir)
        if isinstance(self.source_code_dir, str) and self.source_code_dir:
            self.source_code_dir = Path(self.source_code_dir)

    @property
    def database_path(self) -> Path:
        """Get the path to the project's SQLite database."""
        return self.project_dir / "project.db"

    @property
    def is_valid(self) -> bool:
        """Check if the project has valid required fields."""
        return bool(self.name.strip()) and self.project_dir.exists()

    def update_timestamp(self) -> None:
        """Update the updated_at timestamp to now."""
        self.updated_at = datetime.now()

    def to_dict(self) -> dict:
        """Convert project to a dictionary for database storage."""
        return {
            "id": self.id,
            "name": self.name,
            "project_dir": str(self.project_dir),
            "source_code_dir": str(self.source_code_dir) if self.source_code_dir else None,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> Project:
        """Create a Project instance from a dictionary."""
        project = cls(
            id=data["id"],
            name=data["name"],
            project_dir=Path(data["project_dir"]),
            source_code_dir=Path(data["source_code_dir"]) if data.get("source_code_dir") else None,
            created_at=datetime.fromisoformat(data["created_at"]),
            updated_at=datetime.fromisoformat(data["updated_at"]),
        )
        return project
