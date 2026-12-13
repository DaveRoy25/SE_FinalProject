"""Tests for the Scope Analysis module."""

from __future__ import annotations

import pytest

from framework.scope_analysis import (
    ScopeRelationship,
    ScopeResult,
    compare_scope,
    extract_identifiers,
    mask_constraints,
)


class TestExtractIdentifiers:
    """Tests for identifier extraction."""

    def test_port_identifier(self) -> None:
        """Test port identifier extraction."""
        text = "The system shall listen on port 8080."
        identifiers = extract_identifiers(text)
        assert "port" in identifiers
        assert identifiers["port"] == {"8080"}

    def test_channel_identifier(self) -> None:
        """Test channel identifier extraction."""
        text = "The system shall use channel 5."
        identifiers = extract_identifiers(text)
        assert "channel" in identifiers
        assert identifiers["channel"] == {"5"}

    def test_interface_identifier(self) -> None:
        """Test interface identifier extraction."""
        text = "The system shall bind to interface 0."
        identifiers = extract_identifiers(text)
        assert "interface" in identifiers
        assert identifiers["interface"] == {"0"}

    def test_message_id_identifier(self) -> None:
        """Test message id identifier extraction."""
        text = "The system shall send message id 100."
        identifiers = extract_identifiers(text)
        assert "message_id" in identifiers
        assert identifiers["message_id"] == {"100"}

    def test_multiple_identifiers_same_kind(self) -> None:
        """Test multiple identifiers of the same kind."""
        text = "The system shall use port 8080 and port 9090."
        identifiers = extract_identifiers(text)
        assert "port" in identifiers
        assert identifiers["port"] == {"8080", "9090"}

    def test_multiple_identifiers_different_kinds(self) -> None:
        """Test multiple identifiers of different kinds."""
        text = "The system shall use port 8080 and channel 5."
        identifiers = extract_identifiers(text)
        assert "port" in identifiers
        assert "channel" in identifiers
        assert identifiers["port"] == {"8080"}
        assert identifiers["channel"] == {"5"}

    def test_no_identifiers(self) -> None:
        """Test text with no identifiers."""
        text = "The system shall respond within 100 ms."
        identifiers = extract_identifiers(text)
        assert identifiers == {}

    def test_case_insensitive_kind(self) -> None:
        """Test case insensitive identifier kind."""
        text = "The system shall use PORT 8080 and Channel 5."
        identifiers = extract_identifiers(text)
        assert "port" in identifiers
        assert "channel" in identifiers

    def test_whitespace_normalization_in_kind(self) -> None:
        """Test that whitespace in kind is normalized to underscore."""
        text = "The system shall send message id 100."
        identifiers = extract_identifiers(text)
        # "message id" should become "message_id"
        assert "message_id" in identifiers
        assert identifiers["message_id"] == {"100"}

    def test_multiple_whitespace_normalization_in_kind(self) -> None:
        """Test that multiple whitespace in kind is normalized to single underscore."""
        # This tests the _normalize_kind function directly
        from framework.scope_analysis import _normalize_kind

        assert _normalize_kind("message  id") == "message_id"
        assert _normalize_kind("  port  ") == "port"
        assert _normalize_kind("CHANNEL") == "channel"
        assert _normalize_kind("Message   ID") == "message_id"


class TestMaskConstraints:
    """Tests for constraint masking."""

    def test_mask_single_constraint(self) -> None:
        """Test masking a single constraint."""

        from framework.constraint_extraction import extract_constraints

        text = "The system shall respond within 100 ms."
        constraints = extract_constraints(text)
        masked = mask_constraints(text, constraints)
        assert "[CONSTRAINT]" in masked
        assert "within 100 ms" not in masked

    def test_mask_multiple_constraints(self) -> None:
        """Test masking multiple constraints."""
        from framework.constraint_extraction import extract_constraints

        text = "The system shall respond within 100 ms and support at least 50 connections."
        constraints = extract_constraints(text)
        masked = mask_constraints(text, constraints)
        assert masked.count("[CONSTRAINT]") == 2

    def test_mask_preserves_surrounding_text(self) -> None:
        """Test that masking preserves surrounding text."""
        from framework.constraint_extraction import extract_constraints

        text = "The system shall respond within 100 ms on port 8080."
        constraints = extract_constraints(text)
        masked = mask_constraints(text, constraints)
        assert "The system shall respond" in masked
        assert "on port 8080" in masked
        assert "[CONSTRAINT]" in masked

    def test_mask_constraints_optional_argument(self) -> None:
        """Test that mask_constraints works without pre-extracted constraints."""
        text = "The system shall respond within 100 ms."
        masked = mask_constraints(text)  # No constraints argument
        assert "[CONSTRAINT]" in masked
        assert "within 100 ms" not in masked

    def test_mask_constraints_with_none(self) -> None:
        """Test that mask_constraints works with explicit None."""
        text = "The system shall respond within 100 ms."
        masked = mask_constraints(text, None)
        assert "[CONSTRAINT]" in masked
        assert "within 100 ms" not in masked


class TestCompareScope:
    """Tests for scope comparison."""

    def test_identical_requirements_same_context(self) -> None:
        """Test that identical requirements have SAME_CONTEXT."""
        existing = "The system shall respond within 100 ms."
        new = "The system shall respond within 100 ms."
        result = compare_scope(existing, new)
        assert result.relationship == ScopeRelationship.SAME_CONTEXT
        assert "Identical surrounding text" in result.explanation

    def test_different_values_same_context(self) -> None:
        """Test that different values with same context have SAME_CONTEXT."""
        existing = "The system shall respond within 100 ms."
        new = "The system shall respond within 200 ms."
        result = compare_scope(existing, new)
        assert result.relationship == ScopeRelationship.SAME_CONTEXT
        assert "Identical surrounding text" in result.explanation

    def test_different_units_same_context(self) -> None:
        """Test that different units with same context have SAME_CONTEXT (units normalized)."""
        existing = "The system shall respond within 100 ms."
        new = "The system shall respond within 0.1 s."
        result = compare_scope(existing, new)
        assert result.relationship == ScopeRelationship.SAME_CONTEXT
        assert "Identical surrounding text" in result.explanation

    def test_different_canonical_units_different_dimension(self) -> None:
        """Test that different canonical units give DIFFERENT_DIMENSION."""
        existing = "The system shall respond within 100 ms."
        new = "The system shall transfer at least 100 MB."
        result = compare_scope(existing, new)
        assert result.relationship == ScopeRelationship.DIFFERENT_DIMENSION
        assert "Different canonical units" in result.explanation

    def test_same_port_same_context(self) -> None:
        """Test that same port identifier gives SAME_CONTEXT."""
        existing = "The system shall respond within 100 ms on port 8080."
        new = "The system shall respond within 100 ms on port 8080."
        result = compare_scope(existing, new)
        assert result.relationship == ScopeRelationship.SAME_CONTEXT

    def test_different_port_different_identifier(self) -> None:
        """Test that different port identifier gives DIFFERENT_IDENTIFIER."""
        existing = "The system shall respond within 100 ms on port 8080."
        new = "The system shall respond within 100 ms on port 9090."
        result = compare_scope(existing, new)
        assert result.relationship == ScopeRelationship.DIFFERENT_IDENTIFIER
        assert "Different port identifiers" in result.explanation

    def test_same_channel_same_context(self) -> None:
        """Test that same channel identifier gives SAME_CONTEXT."""
        existing = "The system shall send data on channel 5 within 100 ms."
        new = "The system shall send data on channel 5 within 100 ms."
        result = compare_scope(existing, new)
        assert result.relationship == ScopeRelationship.SAME_CONTEXT

    def test_different_channel_different_identifier(self) -> None:
        """Test that different channel identifier gives DIFFERENT_IDENTIFIER."""
        existing = "The system shall send data on channel 5 within 100 ms."
        new = "The system shall send data on channel 6 within 100 ms."
        result = compare_scope(existing, new)
        assert result.relationship == ScopeRelationship.DIFFERENT_IDENTIFIER
        assert "Different channel identifiers" in result.explanation

    def test_same_interface_same_context(self) -> None:
        """Test that same interface identifier gives SAME_CONTEXT."""
        existing = "The system shall bind to interface 0 with a timeout of at most 100 ms."
        new = "The system shall bind to interface 0 with a timeout of at most 100 ms."
        result = compare_scope(existing, new)
        assert result.relationship == ScopeRelationship.SAME_CONTEXT

    def test_different_interface_different_identifier(self) -> None:
        """Test that different interface identifier gives DIFFERENT_IDENTIFIER."""
        existing = "The system shall bind to interface 0 with a timeout of at most 100 ms."
        new = "The system shall bind to interface 1 with a timeout of at most 100 ms."
        result = compare_scope(existing, new)
        assert result.relationship == ScopeRelationship.DIFFERENT_IDENTIFIER
        assert "Different interface identifiers" in result.explanation

    def test_same_message_id_same_context(self) -> None:
        """Test that same message id gives SAME_CONTEXT."""
        existing = "The system shall send message id 100 within 100 ms."
        new = "The system shall send message id 100 within 100 ms."
        result = compare_scope(existing, new)
        assert result.relationship == ScopeRelationship.SAME_CONTEXT

    def test_different_message_id_different_identifier(self) -> None:
        """Test that different message id gives DIFFERENT_IDENTIFIER."""
        existing = "The system shall send message id 100 within 100 ms."
        new = "The system shall send message id 200 within 100 ms."
        result = compare_scope(existing, new)
        assert result.relationship == ScopeRelationship.DIFFERENT_IDENTIFIER
        assert "Different message_id identifiers" in result.explanation

    def test_multiple_constraints_unknown(self) -> None:
        """Test that multiple constraints per requirement gives UNKNOWN."""
        existing = "The system shall respond within 100 ms and support at least 50 connections."
        new = "The system shall respond within 100 ms and support at least 50 connections."
        result = compare_scope(existing, new)
        assert result.relationship == ScopeRelationship.UNKNOWN
        assert "Expected one supported constraint" in result.explanation

    def test_no_constraints_unknown(self) -> None:
        """Test that no constraints gives UNKNOWN."""
        existing = "The system shall save data."
        new = "The system shall save data."
        result = compare_scope(existing, new)
        assert result.relationship == ScopeRelationship.UNKNOWN
        assert "Expected one supported constraint" in result.explanation

    def test_different_surrounding_text_unknown(self) -> None:
        """Test that different surrounding text gives UNKNOWN."""
        existing = "The system shall respond within 100 ms."
        new = "The system must respond within 100 ms."
        result = compare_scope(existing, new)
        assert result.relationship == ScopeRelationship.UNKNOWN
        assert "Insufficient deterministic evidence" in result.explanation

    def test_different_count_property_unknown(self) -> None:
        """Test that different count properties give UNKNOWN."""
        existing = "The system shall support at least 100 simultaneous connections."
        new = "The system shall support at least 100 active sessions."
        result = compare_scope(existing, new)
        assert result.relationship == ScopeRelationship.UNKNOWN
        assert "Insufficient deterministic evidence" in result.explanation

    def test_same_count_property_same_context(self) -> None:
        """Test that same count property gives SAME_CONTEXT."""
        existing = "The system shall support at least 100 simultaneous connections."
        new = "The system shall support at least 100 simultaneous connections."
        result = compare_scope(existing, new)
        assert result.relationship == ScopeRelationship.SAME_CONTEXT

    def test_different_count_value_same_context(self) -> None:
        """Test that different count values with same property give SAME_CONTEXT."""
        existing = "The system shall support at least 100 simultaneous connections."
        new = "The system shall support at least 200 simultaneous connections."
        result = compare_scope(existing, new)
        assert result.relationship == ScopeRelationship.SAME_CONTEXT


class TestScopeResult:
    """Tests for ScopeResult dataclass."""

    def test_scope_result_fields(self) -> None:
        """Test that ScopeResult has required fields."""
        result = ScopeResult(
            relationship=ScopeRelationship.SAME_CONTEXT, explanation="Test explanation"
        )
        assert result.relationship == ScopeRelationship.SAME_CONTEXT
        assert result.explanation == "Test explanation"

    def test_scope_relationship_enum_values(self) -> None:
        """Test ScopeRelationship enum values."""
        assert ScopeRelationship.SAME_CONTEXT.value == "same_context"
        assert ScopeRelationship.DIFFERENT_DIMENSION.value == "different_dimension"
        assert ScopeRelationship.DIFFERENT_IDENTIFIER.value == "different_identifier"
        assert ScopeRelationship.UNKNOWN.value == "unknown"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
