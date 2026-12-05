"""Requirement Consistency Agent — deterministic analysis module.

This module provides conservative requirement normalization and exact duplicate detection.
It is independent of GUI and storage implementations.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Final


class AnalysisResultType(Enum):
    """Classification of requirement consistency analysis results."""

    DUPLICATE = "DUPLICATE"
    NO_EXACT_DUPLICATE = "NO_EXACT_DUPLICATE"


@dataclass(frozen=True)
class MatchingRequirement:
    """An existing requirement that matches the submitted requirement."""

    requirement_id: str
    original_text: str


@dataclass(frozen=True)
class AnalysisResult:
    """Structured result of requirement consistency analysis."""

    result_type: AnalysisResultType
    analysis_scope: str
    matching_requirements: tuple[MatchingRequirement, ...]
    explanation: str

    @property
    def is_duplicate(self) -> bool:
        """Return True if the result indicates an exact duplicate."""
        return self.result_type == AnalysisResultType.DUPLICATE

    @property
    def has_matches(self) -> bool:
        """Return True if there are matching requirements."""
        return len(self.matching_requirements) > 0


# Normalization rules
_CRLF: Final = "\r\n"
_CR: Final = "\r"
_LF: Final = "\n"


def normalize_for_comparison(text: str) -> str:
    """Normalize requirement text for exact duplicate comparison.

    Conservative normalization:
    - Normalize CRLF and CR line endings to LF
    - Trim leading and trailing whitespace
    - Preserve capitalization, punctuation, numerical values, operators,
      negation, and internal whitespace

    Args:
        text: The requirement text to normalize.

    Returns:
        Normalized text suitable for exact comparison.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected string, got {type(text).__name__}")

    # Normalize line endings: CRLF -> LF, CR -> LF
    normalized = text.replace(_CRLF, _LF).replace(_CR, _LF)
    # Trim leading and trailing whitespace
    normalized = normalized.strip()
    return normalized


def find_exact_duplicates(
    submitted_text: str,
    existing_requirements: list[tuple[str, str]],
) -> list[MatchingRequirement]:
    """Find exact duplicates of the submitted requirement.

    Args:
        submitted_text: The newly submitted requirement text.
        existing_requirements: List of (requirement_id, original_text) tuples
            from the active project.

    Returns:
        List of MatchingRequirement objects for all exact duplicates found.
    """
    normalized_submitted = normalize_for_comparison(submitted_text)

    matches = []
    for req_id, original_text in existing_requirements:
        normalized_existing = normalize_for_comparison(original_text)
        if normalized_submitted == normalized_existing:
            matches.append(MatchingRequirement(requirement_id=req_id, original_text=original_text))

    return matches


def analyze_requirement(
    submitted_text: str,
    existing_requirements: list[tuple[str, str]],
) -> AnalysisResult:
    """Analyze a submitted requirement against existing requirements.

    Performs conservative normalization and exact duplicate detection only.
    This is the M2.3 implementation — semantic analysis is not yet enabled.

    Args:
        submitted_text: The newly submitted requirement text.
        existing_requirements: List of (requirement_id, original_text) tuples
            from the active project.

    Returns:
        AnalysisResult with classification, scope, matches, and explanation.
    """
    if not isinstance(submitted_text, str):
        raise TypeError(f"Submitted text must be a string, got {type(submitted_text).__name__}")

    matches = find_exact_duplicates(submitted_text, existing_requirements)

    if matches:
        match_details = ", ".join(f"{m.requirement_id}" for m in matches)
        return AnalysisResult(
            result_type=AnalysisResultType.DUPLICATE,
            analysis_scope="exact_match_only",
            matching_requirements=tuple(matches),
            explanation=(
                f"The submitted requirement is an exact duplicate of existing "
                f"requirement(s): {match_details}."
            ),
        )

    return AnalysisResult(
        result_type=AnalysisResultType.NO_EXACT_DUPLICATE,
        analysis_scope="exact_match_only",
        matching_requirements=(),
        explanation=("No exact duplicate found. Semantic consistency analysis is not yet enabled."),
    )
