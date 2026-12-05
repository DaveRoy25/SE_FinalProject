"""Tests for the Requirement Consistency Agent analysis module."""

from __future__ import annotations

import pytest

from framework.consistency import (
    AnalysisResultType,
    analyze_requirement,
    find_exact_duplicates,
    normalize_for_comparison,
)


class TestNormalization:
    """Tests for conservative requirement normalization."""

    def test_normalize_crlf_to_lf(self) -> None:
        """CRLF line endings are normalized to LF."""
        text = "Line 1\r\nLine 2\r\nLine 3"
        normalized = normalize_for_comparison(text)
        assert normalized == "Line 1\nLine 2\nLine 3"

    def test_normalize_cr_to_lf(self) -> None:
        """CR line endings are normalized to LF."""
        text = "Line 1\rLine 2\rLine 3"
        normalized = normalize_for_comparison(text)
        assert normalized == "Line 1\nLine 2\nLine 3"

    def test_trim_leading_trailing_whitespace(self) -> None:
        """Leading and trailing whitespace is trimmed."""
        text = "  \n  The system shall save data.  \n  "
        normalized = normalize_for_comparison(text)
        assert normalized == "The system shall save data."

    def test_preserve_internal_whitespace(self) -> None:
        """Internal whitespace is preserved."""
        text = "The  system   shall\t\tsave  data."
        normalized = normalize_for_comparison(text)
        assert normalized == "The  system   shall\t\tsave  data."

    def test_preserve_case(self) -> None:
        """Capitalization is preserved."""
        text = "The System Shall Save Data."
        normalized = normalize_for_comparison(text)
        assert normalized == "The System Shall Save Data."

    def test_preserve_punctuation(self) -> None:
        """Punctuation is preserved."""
        text = "The system shall save data! (mandatory)"
        normalized = normalize_for_comparison(text)
        assert normalized == "The system shall save data! (mandatory)"

    def test_preserve_numbers(self) -> None:
        """Numerical values are preserved."""
        text = "The system shall respond within 100 ms."
        normalized = normalize_for_comparison(text)
        assert normalized == "The system shall respond within 100 ms."

    def test_preserve_negation(self) -> None:
        """Negation is preserved."""
        text = "The system shall not save data."
        normalized = normalize_for_comparison(text)
        assert normalized == "The system shall not save data."

    def test_preserve_operators(self) -> None:
        """Operators are preserved."""
        text = "The system shall validate input >= 0 and <= 100."
        normalized = normalize_for_comparison(text)
        assert normalized == "The system shall validate input >= 0 and <= 100."

    def test_reject_non_string(self) -> None:
        """Non-string input raises TypeError."""
        with pytest.raises(TypeError):
            normalize_for_comparison(123)
        with pytest.raises(TypeError):
            normalize_for_comparison(None)


class TestExactDuplicateDetection:
    """Tests for exact duplicate detection."""

    def test_identical_text_is_duplicate(self) -> None:
        """Identical text is detected as duplicate."""
        existing = [("REQ-0001", "The system shall save data.")]
        matches = find_exact_duplicates("The system shall save data.", existing)
        assert len(matches) == 1
        assert matches[0].requirement_id == "REQ-0001"
        assert matches[0].original_text == "The system shall save data."

    def test_leading_trailing_whitespace_difference_is_duplicate(self) -> None:
        """Leading/trailing whitespace difference is a duplicate."""
        existing = [("REQ-0001", "The system shall save data.")]
        matches = find_exact_duplicates("  The system shall save data.  ", existing)
        assert len(matches) == 1

    def test_crlf_difference_is_duplicate(self) -> None:
        """CRLF vs LF difference is a duplicate."""
        existing = [("REQ-0001", "Line 1\nLine 2")]
        matches = find_exact_duplicates("Line 1\r\nLine 2", existing)
        assert len(matches) == 1

    def test_cr_difference_is_duplicate(self) -> None:
        """CR vs LF difference is a duplicate."""
        existing = [("REQ-0001", "Line 1\nLine 2")]
        matches = find_exact_duplicates("Line 1\rLine 2", existing)
        assert len(matches) == 1

    def test_case_difference_is_not_duplicate(self) -> None:
        """Case difference is not an exact duplicate."""
        existing = [("REQ-0001", "Write to FileA")]
        matches = find_exact_duplicates("Write to filea", existing)
        assert len(matches) == 0

    def test_negation_difference_is_not_duplicate(self) -> None:
        """Negation difference is not an exact duplicate."""
        existing = [("REQ-0001", "The system shall save data.")]
        matches = find_exact_duplicates("The system shall not save data.", existing)
        assert len(matches) == 0

    def test_different_wording_is_not_duplicate(self) -> None:
        """Semantically equivalent but differently worded is not an exact duplicate."""
        existing = [("REQ-0001", "The system shall save data.")]
        matches = find_exact_duplicates("The system must store data.", existing)
        assert len(matches) == 0

    def test_multiple_matches_returned(self) -> None:
        """All matching requirements are returned."""
        existing = [
            ("REQ-0001", "The system shall save data."),
            ("REQ-0002", "The system shall save data."),
            ("REQ-0003", "Different requirement."),
        ]
        matches = find_exact_duplicates("The system shall save data.", existing)
        assert len(matches) == 2
        assert {m.requirement_id for m in matches} == {"REQ-0001", "REQ-0002"}

    def test_empty_repository_no_matches(self) -> None:
        """Empty repository returns no matches."""
        matches = find_exact_duplicates("Any requirement", [])
        assert len(matches) == 0

    def test_no_exact_match(self) -> None:
        """No exact match returns empty list."""
        existing = [("REQ-0001", "The system shall save data.")]
        matches = find_exact_duplicates("The system shall load data.", existing)
        assert len(matches) == 0


class TestAnalysisResult:
    """Tests for the analysis result structure."""

    def test_duplicate_result_structure(self) -> None:
        """DUPLICATE result has correct structure."""
        existing = [("REQ-0001", "The system shall save data.")]
        result = analyze_requirement("The system shall save data.", existing)

        assert result.result_type == AnalysisResultType.DUPLICATE
        assert result.analysis_scope == "exact_match_only"
        assert result.is_duplicate is True
        assert result.has_matches is True
        assert len(result.matching_requirements) == 1
        assert result.matching_requirements[0].requirement_id == "REQ-0001"
        assert "exact duplicate" in result.explanation.lower()

    def test_no_exact_duplicate_result_structure(self) -> None:
        """NO_EXACT_DUPLICATE result has correct structure."""
        existing = [("REQ-0001", "The system shall save data.")]
        result = analyze_requirement("The system shall load data.", existing)

        assert result.result_type == AnalysisResultType.NO_EXACT_DUPLICATE
        assert result.analysis_scope == "exact_match_only"
        assert result.is_duplicate is False
        assert result.has_matches is False
        assert len(result.matching_requirements) == 0
        assert "semantic consistency analysis is not yet enabled" in result.explanation.lower()

    def test_empty_repository_no_exact_duplicate(self) -> None:
        """Empty repository returns NO_EXACT_DUPLICATE."""
        result = analyze_requirement("Any requirement", [])

        assert result.result_type == AnalysisResultType.NO_EXACT_DUPLICATE
        assert result.is_duplicate is False
        assert result.has_matches is False

    def test_reject_non_string_submitted_text(self) -> None:
        """Non-string submitted text raises TypeError."""
        with pytest.raises(TypeError):
            analyze_requirement(123, [])


class TestProjectIsolation:
    """Tests for project isolation in duplicate detection."""

    def test_duplicate_only_within_active_project(self) -> None:
        """Duplicates are only detected within the active project."""
        # Simulate two projects with same requirement text
        project_a = [("REQ-0001", "The system shall save data.")]
        project_b = [("REQ-0001", "The system shall save data.")]

        # Submitting to project A should find duplicate in A
        matches_a = find_exact_duplicates("The system shall save data.", project_a)
        assert len(matches_a) == 1

        # Submitting to project B should find duplicate in B
        matches_b = find_exact_duplicates("The system shall save data.", project_b)
        assert len(matches_b) == 1

        # Cross-project: submitting project A's requirement to project B's repo
        # (This is just testing the function logic - actual project isolation
        # is enforced by the caller passing only the active project's requirements)
        matches_cross = find_exact_duplicates("The system shall save data.", project_b)
        assert len(matches_cross) == 1


class TestSuccessfulPersistence:
    """Tests for successful persistence after no-match result."""

    def test_no_match_allows_persistence(self) -> None:
        """NO_EXACT_DUPLICATE result allows requirement to be persisted."""
        existing = [("REQ-0001", "The system shall save data.")]
        result = analyze_requirement("The system shall load data.", existing)

        assert result.result_type == AnalysisResultType.NO_EXACT_DUPLICATE
        assert result.is_duplicate is False
        # The caller (RequirementsPage) will proceed with persistence


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
