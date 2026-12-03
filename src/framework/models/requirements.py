"""Core data models for requirements, behavioral units, and validation targets.

These models establish the initial common data language used by the framework's
components. They are designed to be minimal, validated, and serializable.
"""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Requirement(BaseModel):
    """A natural-language software requirement with a caller-supplied identifier.

    Attributes:
        id: Unique identifier supplied by the caller.
        text: Original natural-language requirement text.
        created_at: Timestamp when the requirement was created.
    """

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        validate_assignment=True,
    )

    id: str = Field(..., description="Unique identifier supplied by the caller")
    text: str = Field(..., description="Original natural-language requirement")
    created_at: datetime = Field(default_factory=datetime.now, description="Creation timestamp")

    @field_validator("id", "text", mode="before")
    @classmethod
    def _reject_empty_strings(cls, v: str) -> str:
        if isinstance(v, str) and not v.strip():
            raise ValueError("Field must not be empty or whitespace-only")
        return v


class BehavioralUnit(BaseModel):
    """A discrete unit of expected behavior derived from a requirement.

    Attributes:
        id: Unique identifier supplied by the caller.
        requirement_id: Reference to the original requirement.
        description: Description of the expected behavior.
        condition: Optional triggering condition for this behavior.
    """

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        validate_assignment=True,
    )

    id: str = Field(..., description="Unique identifier supplied by the caller")
    requirement_id: str = Field(..., description="Reference to the original requirement")
    description: str = Field(..., description="Description of the expected behavior")
    condition: str | None = Field(default=None, description="Optional triggering condition")

    @field_validator("id", "requirement_id", "description", mode="before")
    @classmethod
    def _reject_empty_strings(cls, v: str) -> str:
        if isinstance(v, str) and not v.strip():
            raise ValueError("Field must not be empty or whitespace-only")
        return v

    @field_validator("condition", mode="before")
    @classmethod
    def _validate_condition(cls, v: str | None) -> str | None:
        if v is not None and isinstance(v, str) and not v.strip():
            raise ValueError("Condition must not be empty or whitespace-only if provided")
        return v


class ValidationTarget(BaseModel):
    """A specific observable target that must be verified during execution.

    Attributes:
        id: Unique identifier supplied by the caller.
        behavioral_unit_id: Reference to the associated behavioral unit.
        description: Description of what must be observed or verified.
    """

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        validate_assignment=True,
    )

    id: str = Field(..., description="Unique identifier supplied by the caller")
    behavioral_unit_id: str = Field(..., description="Reference to the associated behavioral unit")
    description: str = Field(..., description="Description of what must be observed or verified")

    @field_validator("id", "behavioral_unit_id", "description", mode="before")
    @classmethod
    def _reject_empty_strings(cls, v: str) -> str:
        if isinstance(v, str) and not v.strip():
            raise ValueError("Field must not be empty or whitespace-only")
        return v
