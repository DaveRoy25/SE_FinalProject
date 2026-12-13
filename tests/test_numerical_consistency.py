"""Tests for the Numerical Consistency module."""

from __future__ import annotations

import pytest

from framework.numerical_analysis import Relationship
from framework.numerical_consistency import (
    NumericalFinding,
    analyze_numerical,
)
from framework.scope_analysis import ScopeRelationship


class TestEquivalentFindings:
    """Tests for EQUIVALENT findings."""

    def test_identical_response_time_ms(self) -> None:
        """Test identical response time in milliseconds."""
        existing = "The system shall respond within 100 ms."
        new = "The system shall respond within 100 ms."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.EQUIVALENT
        assert result.relationship == Relationship.EQUAL

    def test_identical_response_time_normalized(self) -> None:
        """Test identical response time with different but equivalent units."""
        existing = "The system shall respond within 100 ms."
        new = "The system shall respond within 0.1 s."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.EQUIVALENT
        assert result.relationship == Relationship.EQUAL

    def test_identical_count_constraint(self) -> None:
        """Test identical count constraint."""
        existing = "The system shall support at most 100 simultaneous connections."
        new = "The system shall support at most 100 simultaneous connections."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.EQUIVALENT
        assert result.relationship == Relationship.EQUAL

    def test_identical_range_constraint(self) -> None:
        """Test identical range constraint."""
        existing = "The value shall be between 10 and 20 seconds."
        new = "The value shall be between 10 and 20 seconds."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.EQUIVALENT
        assert result.relationship == Relationship.EQUAL

    def test_identical_range_with_different_unit_format(self) -> None:
        """Test identical range with different unit format."""
        existing = "The value shall be between 10 and 20 ms."
        new = "The value shall be between 0.01 and 0.02 s."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.EQUIVALENT
        assert result.relationship == Relationship.EQUAL


class TestLogicalConflictFindings:
    """Tests for LOGICAL_CONFLICT findings."""

    def test_disjoint_upper_bounds(self) -> None:
        """Test disjoint upper bounds (both <=) with count property."""
        existing = "The system shall support at most 10 simultaneous connections."
        new = "The system shall support at least 20 simultaneous connections."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.LOGICAL_CONFLICT
        assert result.relationship == Relationship.DISJOINT

    def test_disjoint_lower_bounds(self) -> None:
        """Test disjoint lower bounds (both >=) with count property."""
        existing = "The system shall support at least 20 simultaneous connections."
        new = "The system shall support at most 10 simultaneous connections."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.LOGICAL_CONFLICT
        assert result.relationship == Relationship.DISJOINT

    def test_disjoint_range_and_upper_bound(self) -> None:
        """Test disjoint range and upper bound with count property."""
        existing = "The system shall support between 20 and 30 simultaneous connections."
        new = "The system shall support at most 10 simultaneous connections."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.LOGICAL_CONFLICT
        assert result.relationship == Relationship.DISJOINT

    def test_disjoint_range_and_lower_bound(self) -> None:
        """Test disjoint range and lower bound with count property."""
        existing = "The system shall support between 10 and 20 simultaneous connections."
        new = "The system shall support at least 30 simultaneous connections."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.LOGICAL_CONFLICT
        assert result.relationship == Relationship.DISJOINT

    def test_disjoint_ranges(self) -> None:
        """Test two disjoint ranges with count property."""
        existing = "The value shall be between 10 and 20 simultaneous connections."
        new = "The value shall be between 30 and 40 simultaneous connections."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.LOGICAL_CONFLICT
        assert result.relationship == Relationship.DISJOINT


class TestComplementaryFindings:
    """Tests for COMPLEMENTARY findings."""

    def test_upper_and_lower_bound_form_range(self) -> None:
        """Test upper bound and lower bound forming a range with count property."""
        existing = "The system shall support at most 200 simultaneous connections."
        new = "The system shall support at least 50 simultaneous connections."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.COMPLEMENTARY
        assert result.relationship == Relationship.OVERLAPPING

    def test_lower_and_upper_bound_form_range(self) -> None:
        """Test lower bound and upper bound forming a range (reversed order) with count property."""
        existing = "The system shall support at least 50 simultaneous connections."
        new = "The system shall support at most 200 simultaneous connections."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.COMPLEMENTARY
        assert result.relationship == Relationship.OVERLAPPING

    def test_count_upper_and_lower_bound(self) -> None:
        """Test count constraints with upper and lower bounds."""
        existing = "The system shall support at most 100 simultaneous connections."
        new = "The system shall support at least 10 simultaneous connections."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.COMPLEMENTARY
        assert result.relationship == Relationship.OVERLAPPING

    def test_range_and_upper_bound_not_complementary(self) -> None:
        """Test range and upper bound that overlap is NOT complementary (specification conflict)."""
        existing = "The system shall support between 10 and 30 simultaneous connections."
        new = "The system shall support at most 20 simultaneous connections."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.SPECIFICATION_CONFLICT
        assert result.relationship in (Relationship.OVERLAPPING, Relationship.SUBSET)

    def test_range_and_lower_bound_not_complementary(self) -> None:
        """Test range and lower bound that overlap is NOT complementary (specification conflict)."""
        existing = "The system shall support between 10 and 30 simultaneous connections."
        new = "The system shall support at least 20 simultaneous connections."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.SPECIFICATION_CONFLICT
        assert result.relationship in (Relationship.OVERLAPPING, Relationship.SUBSET)

    def test_equal_operator_not_complementary(self) -> None:
        """Test 'exactly' constraint with upper/lower bound is NOT complementary."""
        existing = "The system shall support exactly 100 simultaneous connections."
        new = "The system shall support at most 100 simultaneous connections."
        result = analyze_numerical(existing, new)
        # "exactly 100" and "at most 100" - the "exactly" is not a pure bound
        assert result.finding == NumericalFinding.SPECIFICATION_CONFLICT

    def test_touching_endpoints_complementary(self) -> None:
        """Test complementary bounds that touch at endpoints with count property."""
        existing = "The system shall support at most 100 simultaneous connections."
        new = "The system shall support at least 100 simultaneous connections."
        result = analyze_numerical(existing, new)
        # They touch at 100 - intersection is nonempty (includes 100)
        assert result.finding == NumericalFinding.COMPLEMENTARY
        assert result.relationship == Relationship.OVERLAPPING

    def test_exclusive_touching_not_complementary(self) -> None:
        """Test exclusive bounds touching at endpoints is NOT complementary (logical conflict)."""
        # Note: exclusive bounds on count are rejected during extraction, so test with time
        existing = "The response time must be less than 100 ms."
        new = "The response time must be greater than 100 ms."
        result = analyze_numerical(existing, new)
        # Exclusive bounds don't include the touching point, so they are disjoint
        assert result.finding == NumericalFinding.LOGICAL_CONFLICT
        assert result.relationship == Relationship.DISJOINT


class TestSpecificationConflictFindings:
    """Tests for SPECIFICATION_CONFLICT findings."""

    def test_overlapping_upper_bounds(self) -> None:
        """Test overlapping upper bounds (one stricter) with count property."""
        existing = "The system shall support at most 200 simultaneous connections."
        new = "The system shall support at most 100 simultaneous connections."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.SPECIFICATION_CONFLICT
        # existing (at most 200) is a superset of new (at most 100)
        assert result.relationship == Relationship.SUPERSET

    def test_overlapping_lower_bounds(self) -> None:
        """Test overlapping lower bounds (one stricter) with count property."""
        existing = "The system shall support at least 50 simultaneous connections."
        new = "The system shall support at least 100 simultaneous connections."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.SPECIFICATION_CONFLICT
        # existing (at least 50) is a superset of new (at least 100)
        assert result.relationship == Relationship.SUPERSET

    def test_overlapping_ranges(self) -> None:
        """Test overlapping ranges with count property."""
        existing = "The value shall be between 10 and 30 simultaneous connections."
        new = "The value shall be between 20 and 40 simultaneous connections."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.SPECIFICATION_CONFLICT
        assert result.relationship == Relationship.OVERLAPPING

    def test_range_subset_of_range(self) -> None:
        """Test range that is subset of another range with count property."""
        existing = "The system shall support between 20 and 30 simultaneous connections."
        new = "The system shall support between 10 and 40 simultaneous connections."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.SPECIFICATION_CONFLICT
        # existing (20-30) is a subset of new (10-40)
        assert result.relationship == Relationship.SUBSET

    def test_range_superset_of_range(self) -> None:
        """Test range that is superset of another range with count property."""
        existing = "The system shall support between 10 and 40 simultaneous connections."
        new = "The system shall support between 20 and 30 simultaneous connections."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.SPECIFICATION_CONFLICT
        # existing (10-40) is a superset of new (20-30)
        assert result.relationship == Relationship.SUPERSET


class TestNotComparableFindings:
    """Tests for NOT_COMPARABLE findings."""

    def test_different_dimensions(self) -> None:
        """Test different measurement dimensions."""
        existing = "The system shall respond within 100 ms."
        new = "The system shall transfer at least 100 MB."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.NOT_COMPARABLE

    def test_different_port_identifiers(self) -> None:
        """Test different port identifiers."""
        existing = "The system shall respond within 100 ms on port 8080."
        new = "The system shall respond within 100 ms on port 9090."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.NOT_COMPARABLE

    def test_different_channel_identifiers(self) -> None:
        """Test different channel identifiers."""
        existing = "The system shall send data on channel 5 within 100 ms."
        new = "The system shall send data on channel 6 within 100 ms."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.NOT_COMPARABLE


class TestUncertainFindings:
    """Tests for UNCERTAIN findings."""

    def test_unsupported_expression(self) -> None:
        """Test unsupported numerical expression."""
        existing = "The system shall respond within 100 ms."
        new = "The temperature shall increase by 10 degrees celsius."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.UNCERTAIN
        assert "Unsupported numerical expression" in result.explanation

    def test_multiple_constraints(self) -> None:
        """Test multiple constraints per requirement."""
        existing = "The system shall respond within 100 ms and support at least 50 connections."
        new = "The system shall respond within 100 ms."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.UNCERTAIN
        assert "Expected one supported constraint" in result.explanation

    def test_no_constraints(self) -> None:
        """Test requirements with no supported constraints."""
        existing = "The system shall save data."
        new = "The system shall load data."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.NOT_APPLICABLE

    def test_different_surrounding_text(self) -> None:
        """Test different surrounding text (unknown scope)."""
        existing = "The system shall respond within 100 ms."
        new = "The system must respond within 100 ms."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.UNCERTAIN
        assert "Insufficient deterministic evidence" in result.explanation

    def test_different_count_properties(self) -> None:
        """Test different count properties."""
        existing = "The system shall support at least 100 simultaneous connections."
        new = "The system shall support at least 100 active sessions."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.UNCERTAIN

    def test_exclusive_bounds_on_count_rejected(self) -> None:
        """Test that exclusive bounds on count are rejected during extraction."""
        existing = "The system shall support less than 100 simultaneous connections."
        new = "The system shall support at least 10 simultaneous connections."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.UNCERTAIN


class TestNotApplicableFindings:
    """Tests for NOT_APPLICABLE findings."""

    def test_no_numerical_constraints(self) -> None:
        """Test requirements with no numerical constraints."""
        existing = "The system shall save data to disk."
        new = "The system shall load data from disk."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.NOT_APPLICABLE
        assert "No supported numerical constraints detected" in result.explanation


class TestResultStructure:
    """Tests for NumericalResult structure."""

    def test_result_contains_constraints(self) -> None:
        """Test that result contains the extracted constraints."""
        existing = "The system shall respond within 100 ms."
        new = "The system shall respond within 200 ms."
        result = analyze_numerical(existing, new)
        assert result.existing_constraint is not None
        assert result.new_constraint is not None
        assert result.existing_constraint.operator == "<="
        assert result.new_constraint.operator == "<="

    def test_result_contains_relationship(self) -> None:
        """Test that result contains the interval relationship."""
        existing = "The system shall respond within 100 ms."
        new = "The system shall respond within 200 ms."
        result = analyze_numerical(existing, new)
        assert result.relationship is not None
        assert result.relationship in Relationship

    def test_result_explanation_not_empty(self) -> None:
        """Test that result explanation is not empty."""
        existing = "The system shall respond within 100 ms."
        new = "The system shall respond within 200 ms."
        result = analyze_numerical(existing, new)
        assert result.explanation
        assert len(result.explanation) > 0


class TestCountConstraintDomain:
    """Tests for nonnegative domain handling in count constraints."""

    def test_negative_lower_bound_rejected(self) -> None:
        """Test that negative count lower bound is rejected during extraction."""
        existing = "The system shall support at least -5 simultaneous connections."
        new = "The system shall support at most 100 simultaneous connections."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.UNCERTAIN

    def test_complementary_with_nonnegative_intersection(self) -> None:
        """Test complementary bounds with nonnegative intersection."""
        existing = "The system shall support at most 100 simultaneous connections."
        new = "The system shall support at least 10 simultaneous connections."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.COMPLEMENTARY

    def test_complementary_touching_at_zero(self) -> None:
        """Test complementary bounds touching at zero."""
        existing = "The system shall support at most 100 simultaneous connections."
        new = "The system shall support at least 0 simultaneous connections."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.COMPLEMENTARY

    def test_at_most_zero_and_exactly_zero_equivalent(self) -> None:
        """Test 'at most 0' and 'exactly 0' count constraints are equivalent."""
        existing = "The system shall support at most 0 simultaneous connections."
        new = "The system shall support exactly 0 simultaneous connections."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.EQUIVALENT
        assert result.relationship == Relationship.EQUAL

    def test_at_most_zero_and_at_least_zero_complementary(self) -> None:
        """Test 'at most 0' and 'at least 0' are complementary (touch at 0)."""
        existing = "The system shall support at most 0 simultaneous connections."
        new = "The system shall support at least 0 simultaneous connections."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.COMPLEMENTARY
        # "at most 0" -> [0, 0], "at least 0" -> [0, inf]
        # The first is a subset of the second
        assert result.relationship == Relationship.SUBSET

    def test_negative_value_rejected(self) -> None:
        """Invalid negative count constraints must not be silently modified."""
        from fractions import Fraction

        from framework.constraint_extraction import ExtractedConstraint
        from framework.numerical_consistency import to_interval

        constraint = ExtractedConstraint(
            operator="<=",
            value=Fraction(-5),
            unit=None,
            source_text="at most -5",
            start=0,
            end=10,
        )

        with pytest.raises(ValueError, match="Negative count constraint"):
            to_interval(constraint)


class TestEquivalentUnits:
    """Tests for equivalent unit handling."""

    def test_ms_and_s_equivalent(self) -> None:
        """Test milliseconds and seconds are normalized equivalently."""
        existing = "The system shall respond within 1000 ms."
        new = "The system shall respond within 1 s."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.EQUIVALENT

    def test_kb_and_b_equivalent(self) -> None:
        """Test kilobytes and bytes are normalized equivalently."""
        existing = "The file size shall be at most 1 KB."
        new = "The file size shall be at most 1000 B."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.EQUIVALENT

    def test_mb_and_b_equivalent(self) -> None:
        """Test megabytes and bytes are normalized equivalently."""
        existing = "The transfer shall be at least 1 MB."
        new = "The transfer shall be at least 1000000 B."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.EQUIVALENT


class TestTouchingEndpoints:
    """Tests for touching endpoint handling."""

    def test_inclusive_touching_is_overlapping(self) -> None:
        """Test that inclusive touching endpoints are considered overlapping with count property."""
        existing = "The system shall support at most 100 simultaneous connections."
        new = "The system shall support at least 100 simultaneous connections."
        result = analyze_numerical(existing, new)
        # Both bounds are inclusive (<= and >=), so they touch at 100
        assert result.finding == NumericalFinding.COMPLEMENTARY
        assert result.relationship == Relationship.OVERLAPPING

    def test_range_and_point_touching(self) -> None:
        """Test range and point constraint touching at endpoint with count property."""
        existing = "The system shall support between 0 and 100 simultaneous connections."
        new = "The system shall support exactly 100 simultaneous connections."
        result = analyze_numerical(existing, new)
        # Range [0, 100] and point 100 - they touch at 100
        assert result.finding == NumericalFinding.SPECIFICATION_CONFLICT
        # existing (0-100) is a superset of new (100)
        assert result.relationship == Relationship.SUPERSET


class TestUnsupportedExpressions:
    """Tests for unsupported expression handling."""

    def test_temperature_difference(self) -> None:
        """Test temperature difference expression."""
        existing = "The system shall respond within 100 ms."
        new = "The temperature shall increase by 10 degrees celsius."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.UNCERTAIN

    def test_relative_change(self) -> None:
        """Test relative change expression."""
        existing = "The system shall respond within 100 ms."
        new = "The value shall decrease by 5 units."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.UNCERTAIN

    def test_compound_unit(self) -> None:
        """Test compound unit expression."""
        existing = "The system shall respond within 100 ms."
        new = "The throughput must be greater than 100 MB/s."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.UNCERTAIN

    def test_fractional_count(self) -> None:
        """Test fractional count constraint."""
        existing = "The system shall support at least 10.5 simultaneous connections."
        new = "The system shall support at most 100 simultaneous connections."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.UNCERTAIN

    def test_explicit_range_boundary_qualifiers(self) -> None:
        """Test explicit range boundary qualifiers."""
        existing = "The system shall respond within 100 ms."
        new = "The value shall be between 10 and 20 seconds inclusive."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.UNCERTAIN


class TestUncertainScope:
    """Tests for uncertain scope handling."""

    def test_different_surrounding_text(self) -> None:
        """Test different surrounding text gives uncertain."""
        existing = "The system shall respond within 100 ms."
        new = "The system must respond within 100 ms."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.UNCERTAIN

    def test_different_count_property_names(self) -> None:
        """Test different count property names gives uncertain."""
        existing = "The system shall support at least 100 simultaneous connections."
        new = "The system shall support at least 100 active sessions."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.UNCERTAIN

    def test_multiple_constraints_per_requirement(self) -> None:
        """Test multiple constraints per requirement gives uncertain."""
        existing = "The system shall respond within 100 ms and support at least 50 connections."
        new = "The system shall respond within 100 ms."
        result = analyze_numerical(existing, new)
        assert result.finding == NumericalFinding.UNCERTAIN


class TestExtractionReuse:
    """Tests for constraint extraction reuse in compare_scope."""

    def test_compare_scope_with_pre_extracted_constraints(self) -> None:
        """Test compare_scope accepts pre-extracted constraints."""
        from framework.constraint_extraction import extract_constraints
        from framework.scope_analysis import compare_scope

        existing = "The system shall respond within 100 ms."
        new = "The system shall respond within 200 ms."

        existing_constraints = extract_constraints(existing)
        new_constraints = extract_constraints(new)

        result = compare_scope(
            existing,
            new,
            existing_constraints=existing_constraints,
            new_constraints=new_constraints,
        )
        assert result.relationship == ScopeRelationship.SAME_CONTEXT

    def test_compare_scope_without_pre_extracted_constraints(self) -> None:
        """Test compare_scope works without pre-extracted constraints (backward compatibility)."""
        from framework.scope_analysis import compare_scope

        existing = "The system shall respond within 100 ms."
        new = "The system shall respond within 200 ms."

        result = compare_scope(existing, new)
        assert result.relationship == ScopeRelationship.SAME_CONTEXT

    def test_analyze_numerical_reuses_extractions(self, monkeypatch) -> None:
        """Scope analysis must reuse previously extracted constraints."""

        def unexpected_extraction(*args, **kwargs):
            pytest.fail("Scope analysis repeated constraint extraction")

        monkeypatch.setattr(
            "framework.scope_analysis.extract_constraints",
            unexpected_extraction,
        )

        existing = "The system shall support at most 100 simultaneous connections."
        new = "The system shall support at least 50 simultaneous connections."

        result = analyze_numerical(existing, new)

        assert result.finding == NumericalFinding.COMPLEMENTARY


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
