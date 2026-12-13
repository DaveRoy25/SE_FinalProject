"""Tests for the Constraint Extraction module."""

from __future__ import annotations

from fractions import Fraction

import pytest

from framework.constraint_extraction import (
    UnsupportedConstraintError,
    extract_constraints,
)


class TestBasicConstraintExtraction:
    """Tests for basic constraint extraction."""

    def test_within_operator(self) -> None:
        """Test 'within' operator extraction."""
        text = "The system shall respond within 100 ms."
        constraints = extract_constraints(text)
        assert len(constraints) == 1
        c = constraints[0]
        assert c.operator == "<="
        assert c.value == Fraction(1, 10)  # 100 ms = 0.1 s
        assert c.unit == "s"

    def test_at_least_operator(self) -> None:
        """Test 'at least' operator extraction."""
        text = "The value must be at least 50 ms."
        constraints = extract_constraints(text)
        assert len(constraints) == 1
        c = constraints[0]
        assert c.operator == ">="
        assert c.value == Fraction(1, 20)  # 50 ms = 0.05 s
        assert c.unit == "s"

    def test_not_exceed_operator(self) -> None:
        """Test 'not exceed' operator extraction."""
        text = "The temperature shall not exceed 85 degrees celsius."
        constraints = extract_constraints(text)
        assert len(constraints) == 1
        c = constraints[0]
        assert c.operator == "<="
        # 85°C = 358.15 K
        assert c.unit == "K"

    def test_less_than_operator(self) -> None:
        """Test 'less than' operator extraction."""
        text = "The latency must be less than 50 ms."
        constraints = extract_constraints(text)
        assert len(constraints) == 1
        c = constraints[0]
        assert c.operator == "<"
        assert c.value == Fraction(1, 20)  # 50 ms = 0.05 s
        assert c.unit == "s"

    def test_greater_than_operator(self) -> None:
        """Test 'greater than' operator extraction."""
        text = "The throughput must be greater than 100 MB."
        constraints = extract_constraints(text)
        assert len(constraints) == 1
        c = constraints[0]
        assert c.operator == ">"
        assert c.value == 100 * 1000 * 1000  # 100 MB = 100,000,000 B
        assert c.unit == "B"

    def test_exactly_operator(self) -> None:
        """Test 'exactly' operator extraction with count property."""
        text = "The count must be exactly 10 simultaneous connections."
        constraints = extract_constraints(text)
        assert len(constraints) == 1
        c = constraints[0]
        assert c.operator == "="
        assert c.value == 10
        assert c.unit is None

    def test_at_most_operator(self) -> None:
        """Test 'at most' operator extraction."""
        text = "The system shall allow at most 100 simultaneous connections."
        constraints = extract_constraints(text)
        assert len(constraints) == 1
        c = constraints[0]
        assert c.operator == "<="
        assert c.value == 100
        assert c.unit is None

    def test_no_more_than_operator(self) -> None:
        """Test 'no more than' operator extraction."""
        text = "The system shall support no more than 100 simultaneous connections."
        constraints = extract_constraints(text)
        assert len(constraints) == 1
        c = constraints[0]
        assert c.operator == "<="
        assert c.value == 100
        assert c.unit is None


class TestRangeConstraintExtraction:
    """Tests for range constraint extraction."""

    def test_between_with_unit(self) -> None:
        """Test 'between X and Y' with unit."""
        text = "The value shall be between 10 and 20 seconds."
        constraints = extract_constraints(text)
        assert len(constraints) == 1
        c = constraints[0]
        assert c.operator == "range"
        assert c.value == 10
        assert c.second_value == 20
        assert c.unit == "s"

    def test_between_with_unit_after_second(self) -> None:
        """Test 'between X and Y unit' where unit applies to both."""
        text = "The value shall be between 10 and 20 ms."
        constraints = extract_constraints(text)
        assert len(constraints) == 1
        c = constraints[0]
        assert c.operator == "range"
        assert c.value == Fraction(1, 100)  # 10 ms
        assert c.second_value == Fraction(1, 50)  # 20 ms
        assert c.unit == "s"

    def test_between_with_different_units_same_dimension(self) -> None:
        """Test 'between X unit1 and Y unit2' with compatible units."""
        text = "The value shall be between 1 s and 1000 ms."
        constraints = extract_constraints(text)
        assert len(constraints) == 1
        c = constraints[0]
        assert c.operator == "range"
        assert c.value == 1  # 1 s
        assert c.second_value == 1  # 1000 ms = 1 s
        assert c.unit == "s"

    def test_reversed_range_rejected(self) -> None:
        """Test that reversed range (lower > upper) is rejected."""
        text = "The value shall be between 20 and 10 seconds."
        with pytest.raises(UnsupportedConstraintError, match="Reversed range"):
            extract_constraints(text)

    def test_range_with_incompatible_dimensions_rejected(self) -> None:
        """Test that range with incompatible dimensions is rejected."""
        # Use units that exist but have different dimensions
        text = "The value shall be between 10 seconds and 20 bytes."
        with pytest.raises(UnsupportedConstraintError, match="incompatible dimensions"):
            extract_constraints(text)


class TestCountPropertyConstraints:
    """Tests for count property constraints (unitless quantities)."""

    def test_simultaneous_connections(self) -> None:
        """Test simultaneous connections count."""
        text = "The system shall support at least 100 simultaneous connections."
        constraints = extract_constraints(text)
        assert len(constraints) == 1
        c = constraints[0]
        assert c.operator == ">="
        assert c.value == 100
        assert c.unit is None

    def test_active_sessions(self) -> None:
        """Test active sessions count."""
        text = "The system shall support no more than 50 active sessions."
        constraints = extract_constraints(text)
        assert len(constraints) == 1
        c = constraints[0]
        assert c.operator == "<="
        assert c.value == 50
        assert c.unit is None

    def test_users(self) -> None:
        """Test users count."""
        text = "The system shall support up to 1000 users."
        constraints = extract_constraints(text)
        assert len(constraints) == 1
        c = constraints[0]
        assert c.operator == "<="
        assert c.value == 1000
        assert c.unit is None

    def test_requests(self) -> None:
        """Test requests count."""
        text = "The system shall handle at most 10000 requests."
        constraints = extract_constraints(text)
        assert len(constraints) == 1
        c = constraints[0]
        assert c.operator == "<="
        assert c.value == 10000
        assert c.unit is None

    def test_threads(self) -> None:
        """Test threads count."""
        text = "The system shall use at least 4 threads."
        constraints = extract_constraints(text)
        assert len(constraints) == 1
        c = constraints[0]
        assert c.operator == ">="
        assert c.value == 4
        assert c.unit is None

    def test_processes(self) -> None:
        """Test processes count."""
        text = "The system shall spawn no more than 8 processes."
        constraints = extract_constraints(text)
        assert len(constraints) == 1
        c = constraints[0]
        assert c.operator == "<="
        assert c.value == 8
        assert c.unit is None

    def test_messages(self) -> None:
        """Test messages count."""
        text = "The queue shall hold at least 100 messages."
        constraints = extract_constraints(text)
        assert len(constraints) == 1
        c = constraints[0]
        assert c.operator == ">="
        assert c.value == 100
        assert c.unit is None

    def test_records(self) -> None:
        """Test records count."""
        text = "The database shall store at most 1000000 records."
        constraints = extract_constraints(text)
        assert len(constraints) == 1
        c = constraints[0]
        assert c.operator == "<="
        assert c.value == 1000000
        assert c.unit is None

    def test_files(self) -> None:
        """Test files count."""
        text = "The system shall manage up to 500 files."
        constraints = extract_constraints(text)
        assert len(constraints) == 1
        c = constraints[0]
        assert c.operator == "<="
        assert c.value == 500
        assert c.unit is None

    def test_items(self) -> None:
        """Test items count."""
        text = "The cart shall contain at least 1 items."
        constraints = extract_constraints(text)
        assert len(constraints) == 1
        c = constraints[0]
        assert c.operator == ">="
        assert c.value == 1
        assert c.unit is None


class TestUnsupportedConstraints:
    """Tests for unsupported constraint rejection."""

    def test_unitless_quantity_not_count_property_rejected(self) -> None:
        """Test that unitless quantity without count property is rejected."""
        text = "The value must be exactly 10."
        with pytest.raises(
            UnsupportedConstraintError, match="Unrecognized unit or unitless quantity"
        ):
            extract_constraints(text)

    def test_fractional_count_rejected(self) -> None:
        """Test that fractional count is rejected."""
        text = "The system shall support at least 10.5 simultaneous connections."
        with pytest.raises(UnsupportedConstraintError, match="Fractional count constraint"):
            extract_constraints(text)

    def test_negative_count_rejected(self) -> None:
        """Test that negative count is rejected."""
        text = "The system shall support at least -5 simultaneous connections."
        with pytest.raises(UnsupportedConstraintError, match="Negative count constraint"):
            extract_constraints(text)

    def test_exclusive_integer_bounds_rejected(self) -> None:
        """Test that exclusive bounds on integers are rejected."""
        text = "The system shall support less than 100 simultaneous connections."
        with pytest.raises(
            UnsupportedConstraintError, match="Exclusive integer bounds are not yet supported"
        ):
            extract_constraints(text)

        text = "The system shall support greater than 100 simultaneous connections."
        with pytest.raises(
            UnsupportedConstraintError, match="Exclusive integer bounds are not yet supported"
        ):
            extract_constraints(text)

    def test_temperature_difference_rejected(self) -> None:
        """Test that temperature difference is rejected."""
        text = "The temperature shall increase by 10 degrees celsius."
        with pytest.raises(
            UnsupportedConstraintError, match="Temperature differences are not yet supported"
        ):
            extract_constraints(text)

    def test_explicit_range_boundary_qualifiers_rejected(self) -> None:
        """Test that explicit range boundary qualifiers are rejected."""
        text = "The value shall be between 10 and 20 seconds inclusive."
        with pytest.raises(UnsupportedConstraintError, match="Explicit range boundary qualifiers"):
            extract_constraints(text)

        text = "The value shall be between 10 and 20 seconds exclusive."
        with pytest.raises(UnsupportedConstraintError, match="Explicit range boundary qualifiers"):
            extract_constraints(text)

    def test_negative_response_duration_rejected(self) -> None:
        """Test that negative response duration is rejected."""
        text = "The system shall respond within -100 ms."
        with pytest.raises(UnsupportedConstraintError, match="Negative response duration"):
            extract_constraints(text)

    def test_compound_unit_rejected(self) -> None:
        """Test that compound units are rejected."""
        text = "The throughput must be greater than 100 MB/s."
        with pytest.raises(
            UnsupportedConstraintError, match="Unsupported unit or incomplete numerical expression"
        ):
            extract_constraints(text)

    def test_textual_compound_unit_rejected(self) -> None:
        """Test that textual compound units (e.g., 'per second') are rejected."""
        text = "The throughput must be greater than 100 MB per second."
        with pytest.raises(
            UnsupportedConstraintError, match="Textual compound units are not supported"
        ):
            extract_constraints(text)

        text = "The data rate must be at least 100 KB per second."
        with pytest.raises(
            UnsupportedConstraintError, match="Textual compound units are not supported"
        ):
            extract_constraints(text)

    def test_relative_change_operators_rejected(self) -> None:
        """Test that relative-change operators (+/-) are rejected."""
        text = "The temperature shall increase by 10 degrees celsius."
        with pytest.raises(
            UnsupportedConstraintError, match="Temperature differences are not yet supported"
        ):
            extract_constraints(text)

        text = "The value shall decrease by 5 units."
        with pytest.raises(
            UnsupportedConstraintError, match="Temperature differences are not yet supported"
        ):
            extract_constraints(text)

        text = "The pressure shall change by 2 bar."
        with pytest.raises(
            UnsupportedConstraintError, match="Temperature differences are not yet supported"
        ):
            extract_constraints(text)

    def test_explicit_count_unit_validation(self) -> None:
        """Test that explicit 'count' unit gets count validation."""
        # Valid count with explicit count unit
        text = "The system shall support at least 100 count."
        constraints = extract_constraints(text)
        assert len(constraints) == 1
        c = constraints[0]
        assert c.operator == ">="
        assert c.value == 100
        assert c.unit == "count"

        # Fractional count with explicit count unit should be rejected
        text = "The system shall support at least 10.5 count."
        with pytest.raises(UnsupportedConstraintError, match="Fractional count constraint"):
            extract_constraints(text)

        # Negative count with explicit count unit should be rejected
        text = "The system shall support at least -5 count."
        with pytest.raises(UnsupportedConstraintError, match="Negative count constraint"):
            extract_constraints(text)

        # Exclusive bounds with explicit count unit should be rejected
        text = "The system shall support less than 100 count."
        with pytest.raises(
            UnsupportedConstraintError, match="Exclusive integer bounds are not yet supported"
        ):
            extract_constraints(text)

        text = "The system shall support greater than 100 count."
        with pytest.raises(
            UnsupportedConstraintError, match="Exclusive integer bounds are not yet supported"
        ):
            extract_constraints(text)

    def test_alternative_numerical_values_rejected(self) -> None:
        """Test that alternative numerical values are rejected."""
        text = "The value must be at least 10 or 20."
        with pytest.raises(
            UnsupportedConstraintError, match="Alternative or compound numerical values"
        ):
            extract_constraints(text)

    def test_negated_comparison_rejected(self) -> None:
        """Test that negated comparison directly preceding constraint is rejected."""
        # The validation only catches "not" at the end of preceding text
        text = "The system shall not within 100 ms."
        with pytest.raises(UnsupportedConstraintError, match="Unsupported negated comparison"):
            extract_constraints(text)


class TestConstraintExtractionEdgeCases:
    """Tests for edge cases in constraint extraction."""

    def test_scientific_notation(self) -> None:
        """Test scientific notation numbers."""
        text = "The value must be at least 1e3 ms."
        constraints = extract_constraints(text)
        assert len(constraints) == 1
        c = constraints[0]
        assert c.value == 1  # 1e3 ms = 1 s

    def test_comma_separated_numbers(self) -> None:
        """Test comma-separated numbers."""
        text = "The system shall support at least 1,000 simultaneous connections."
        constraints = extract_constraints(text)
        assert len(constraints) == 1
        c = constraints[0]
        assert c.value == 1000

    def test_decimal_numbers(self) -> None:
        """Test decimal numbers."""
        text = "The timeout must be at least 1.5 seconds."
        constraints = extract_constraints(text)
        assert len(constraints) == 1
        c = constraints[0]
        assert c.value == 1.5

    def test_negative_numbers(self) -> None:
        """Test negative numbers (for non-count properties)."""
        # -10°C = 263.15 K (positive in Kelvin)
        text = "The temperature shall not exceed -10 degrees celsius."
        constraints = extract_constraints(text)
        assert len(constraints) == 1
        c = constraints[0]
        assert c.value > 0  # Temperature in Kelvin is always positive
        assert c.unit == "K"

    def test_multiple_constraints_in_text(self) -> None:
        """Test extraction of multiple constraints in one text."""
        text = (
            "The system shall respond within 100 ms "
            "and support at least 50 simultaneous connections."
        )
        constraints = extract_constraints(text)
        assert len(constraints) == 2

    def test_overlapping_constraints_avoided(self) -> None:
        """Test that overlapping constraints are not double-extracted."""
        text = "The value must be at least 10 ms and at most 20 ms."
        constraints = extract_constraints(text)
        # Should extract both constraints
        assert len(constraints) == 2


class TestExtractedConstraintDataclass:
    """Tests for ExtractedConstraint dataclass."""

    def test_constraint_fields(self) -> None:
        """Test that ExtractedConstraint has all required fields."""
        text = "The system shall respond within 100 ms."
        constraints = extract_constraints(text)
        c = constraints[0]

        assert hasattr(c, "operator")
        assert hasattr(c, "value")
        assert hasattr(c, "unit")
        assert hasattr(c, "source_text")
        assert hasattr(c, "start")
        assert hasattr(c, "end")
        assert hasattr(c, "second_value")

    def test_range_constraint_has_second_value(self) -> None:
        """Test that range constraint has second_value."""
        text = "The value shall be between 10 and 20 seconds."
        constraints = extract_constraints(text)
        c = constraints[0]

        assert c.operator == "range"
        assert c.second_value is not None
        assert c.second_value == 20

    def test_single_constraint_no_second_value(self) -> None:
        """Test that single-bound constraint has no second_value."""
        text = "The system shall respond within 100 ms."
        constraints = extract_constraints(text)
        c = constraints[0]

        assert c.operator != "range"
        assert c.second_value is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
