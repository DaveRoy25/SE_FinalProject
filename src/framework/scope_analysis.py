import re
from dataclasses import dataclass
from enum import Enum

from framework.constraint_extraction import (
    ExtractedConstraint,
    extract_constraints,
)


class ScopeRelationship(Enum):
    SAME_CONTEXT = "same_context"
    DIFFERENT_DIMENSION = "different_dimension"
    DIFFERENT_IDENTIFIER = "different_identifier"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ScopeResult:
    relationship: ScopeRelationship
    explanation: str


IDENTIFIER_PATTERN = re.compile(
    r"\b(?P<kind>port|channel|interface|message\s+id)"
    r"\s+(?P<identifier>\d+)\b",
    re.IGNORECASE,
)


def _normalize_kind(kind: str) -> str:
    """Normalize technical identifier kind by joining lowercase words with underscore."""
    return "_".join(kind.lower().split())


def extract_identifiers(text: str) -> dict[str, set[str]]:
    identifiers = {}

    for match in IDENTIFIER_PATTERN.finditer(text):
        kind = _normalize_kind(match.group("kind"))
        identifier = match.group("identifier")

        identifiers.setdefault(kind, set()).add(identifier)

    return identifiers


def mask_constraints(text: str, constraints: list[ExtractedConstraint] | None = None) -> str:
    """Mask constraints in text. If constraints not provided, extract them (less efficient)."""
    if constraints is None:
        constraints = extract_constraints(text)

    for constraint in reversed(constraints):
        text = text[: constraint.start] + "[CONSTRAINT]" + text[constraint.end :]

    return text


def compare_scope(
    existing: str,
    new: str,
    existing_constraints: list[ExtractedConstraint] | None = None,
    new_constraints: list[ExtractedConstraint] | None = None,
) -> ScopeResult:
    # Extract constraints if not provided.
    if existing_constraints is None:
        existing_constraints = extract_constraints(existing)
    if new_constraints is None:
        new_constraints = extract_constraints(new)

    # Initially support only single-constraint requirements.
    if len(existing_constraints) != 1 or len(new_constraints) != 1:
        return ScopeResult(
            ScopeRelationship.UNKNOWN,
            "Expected one supported constraint per requirement.",
        )

    a = existing_constraints[0]
    b = new_constraints[0]

    # Canonical units represent measurement dimensions
    # in our current normalization module.
    if a.unit is not None and b.unit is not None:
        if a.unit != b.unit:
            return ScopeResult(
                ScopeRelationship.DIFFERENT_DIMENSION,
                f"Different canonical units: {a.unit} and {b.unit}.",
            )

    existing_ids = extract_identifiers(existing)
    new_ids = extract_identifiers(new)

    for kind in existing_ids.keys() & new_ids.keys():
        first = existing_ids[kind]
        second = new_ids[kind]

        if len(first) == 1 and len(second) == 1 and first != second:
            return ScopeResult(
                ScopeRelationship.DIFFERENT_IDENTIFIER,
                f"Different {kind} identifiers: {next(iter(first))} and {next(iter(second))}.",
            )

    # Use pre-extracted constraints to avoid repeated extraction.
    existing_context = mask_constraints(existing, existing_constraints).strip()
    new_context = mask_constraints(new, new_constraints).strip()

    if a.unit == b.unit and existing_context == new_context:
        return ScopeResult(
            ScopeRelationship.SAME_CONTEXT,
            "Identical surrounding text and canonical units.",
        )

    return ScopeResult(
        ScopeRelationship.UNKNOWN,
        "Insufficient deterministic evidence of matching scope.",
    )
