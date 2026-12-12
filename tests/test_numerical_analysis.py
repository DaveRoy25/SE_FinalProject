"""Tests for the Numerical Analysis module."""

from __future__ import annotations

import pytest

from framework.numerical_analysis import (
    Interval,
    Relationship,
    compare_intervals,
    intersects,
    is_subset,
)


class TestIntervalCreation:
    """Tests for Interval creation and validation."""

    def test_default_interval_is_unbounded(self) -> None:
        """Default interval is (-inf, +inf)."""
        interval = Interval()
        assert interval.lower == float("-inf")
        assert interval.upper == float("inf")
        assert interval.lower_inclusive is False
        assert interval.upper_inclusive is False

    def test_bounded_interval_with_inclusive_bounds(self) -> None:
        """Create bounded interval with inclusive bounds."""
        interval = Interval(lower=0, upper=10, lower_inclusive=True, upper_inclusive=True)
        assert interval.lower == 0
        assert interval.upper == 10
        assert interval.lower_inclusive is True
        assert interval.upper_inclusive is True

    def test_bounded_interval_with_exclusive_bounds(self) -> None:
        """Create bounded interval with exclusive bounds."""
        interval = Interval(lower=0, upper=10, lower_inclusive=False, upper_inclusive=False)
        assert interval.lower == 0
        assert interval.upper == 10
        assert interval.lower_inclusive is False
        assert interval.upper_inclusive is False

    def test_mixed_inclusive_exclusive_bounds(self) -> None:
        """Create interval with mixed inclusive/exclusive bounds."""
        interval = Interval(lower=0, upper=10, lower_inclusive=True, upper_inclusive=False)
        assert interval.lower_inclusive is True
        assert interval.upper_inclusive is False

    def test_fraction_bounds(self) -> None:
        """Interval accepts Fraction bounds."""
        from fractions import Fraction

        interval = Interval(lower=Fraction(1, 2), upper=Fraction(3, 4))
        assert interval.lower == Fraction(1, 2)
        assert interval.upper == Fraction(3, 4)

    def test_int_bounds(self) -> None:
        """Interval accepts int bounds."""
        interval = Interval(lower=1, upper=5)
        assert interval.lower == 1
        assert interval.upper == 5

    def test_float_bounds(self) -> None:
        """Interval accepts float bounds."""
        interval = Interval(lower=1.5, upper=5.5)
        assert interval.lower == 1.5
        assert interval.upper == 5.5

    def test_negative_infinity_lower_bound_forces_exclusive(self) -> None:
        """Negative infinity lower bound forces lower_inclusive=False."""
        interval = Interval(lower=float("-inf"), upper=10, lower_inclusive=True)
        assert interval.lower_inclusive is False

    def test_positive_infinity_upper_bound_forces_exclusive(self) -> None:
        """Positive infinity upper bound forces upper_inclusive=False."""
        interval = Interval(lower=0, upper=float("inf"), upper_inclusive=True)
        assert interval.upper_inclusive is False

    def test_nan_lower_bound_raises(self) -> None:
        """NaN lower bound raises ValueError."""
        with pytest.raises(ValueError, match="Invalid numerical bound"):
            Interval(lower=float("nan"), upper=10)

    def test_nan_upper_bound_raises(self) -> None:
        """NaN upper bound raises ValueError."""
        with pytest.raises(ValueError, match="Invalid numerical bound"):
            Interval(lower=0, upper=float("nan"))

    def test_positive_infinity_lower_bound_raises(self) -> None:
        """Positive infinity lower bound raises ValueError."""
        with pytest.raises(ValueError, match="Invalid infinite bound"):
            Interval(lower=float("inf"), upper=10)

    def test_negative_infinity_upper_bound_raises(self) -> None:
        """Negative infinity upper bound raises ValueError."""
        with pytest.raises(ValueError, match="Invalid infinite bound"):
            Interval(lower=0, upper=float("-inf"))

    def test_lower_exceeds_upper_raises(self) -> None:
        """Lower bound exceeding upper bound raises ValueError."""
        with pytest.raises(ValueError, match="Lower bound exceeds upper bound"):
            Interval(lower=10, upper=0)

    def test_equal_bounds_exclusive_raises(self) -> None:
        """Equal bounds with exclusive endpoints raises ValueError (empty interval)."""
        with pytest.raises(ValueError, match="Empty interval"):
            Interval(lower=5, upper=5, lower_inclusive=False, upper_inclusive=True)

        with pytest.raises(ValueError, match="Empty interval"):
            Interval(lower=5, upper=5, lower_inclusive=True, upper_inclusive=False)

        with pytest.raises(ValueError, match="Empty interval"):
            Interval(lower=5, upper=5, lower_inclusive=False, upper_inclusive=False)

    def test_equal_bounds_inclusive_allowed(self) -> None:
        """Equal bounds with both inclusive is allowed (singleton interval)."""
        interval = Interval(lower=5, upper=5, lower_inclusive=True, upper_inclusive=True)
        assert interval.lower == 5
        assert interval.upper == 5
        assert interval.lower_inclusive is True
        assert interval.upper_inclusive is True


class TestIsSubset:
    """Tests for is_subset function."""

    def test_identical_intervals_are_subsets(self) -> None:
        """Identical intervals are subsets of each other."""
        a = Interval(lower=0, upper=10)
        b = Interval(lower=0, upper=10)
        assert is_subset(a, b) is True
        assert is_subset(b, a) is True

    def test_proper_subset(self) -> None:
        """Proper subset returns True."""
        a = Interval(lower=2, upper=8)
        b = Interval(lower=0, upper=10)
        assert is_subset(a, b) is True
        assert is_subset(b, a) is False

    def test_subset_with_inclusive_bounds(self) -> None:
        """Subset with inclusive bounds."""
        a = Interval(lower=0, upper=10, lower_inclusive=True, upper_inclusive=True)
        b = Interval(lower=0, upper=10, lower_inclusive=True, upper_inclusive=True)
        assert is_subset(a, b) is True

    def test_subset_lower_bound_equal_inclusive(self) -> None:
        """Subset with equal lower bound, both inclusive."""
        a = Interval(lower=0, upper=5, lower_inclusive=True)
        b = Interval(lower=0, upper=10, lower_inclusive=True)
        assert is_subset(a, b) is True

    def test_subset_lower_bound_equal_exclusive_superset_inclusive(self) -> None:
        """Subset with equal lower bound, subset exclusive, superset inclusive."""
        a = Interval(lower=0, upper=5, lower_inclusive=False)
        b = Interval(lower=0, upper=10, lower_inclusive=True)
        assert is_subset(a, b) is True

    def test_subset_lower_bound_equal_inclusive_superset_exclusive_false(self) -> None:
        """Subset with equal lower bound, subset inclusive, superset exclusive is False."""
        a = Interval(lower=0, upper=5, lower_inclusive=True)
        b = Interval(lower=0, upper=10, lower_inclusive=False)
        assert is_subset(a, b) is False

    def test_subset_upper_bound_equal_inclusive(self) -> None:
        """Subset with equal upper bound, both inclusive."""
        a = Interval(lower=5, upper=10, upper_inclusive=True)
        b = Interval(lower=0, upper=10, upper_inclusive=True)
        assert is_subset(a, b) is True

    def test_subset_upper_bound_equal_exclusive_superset_inclusive(self) -> None:
        """Subset with equal upper bound, subset exclusive, superset inclusive."""
        a = Interval(lower=5, upper=10, upper_inclusive=False)
        b = Interval(lower=0, upper=10, upper_inclusive=True)
        assert is_subset(a, b) is True

    def test_subset_upper_bound_equal_inclusive_superset_exclusive_false(self) -> None:
        """Subset with equal upper bound, subset inclusive, superset exclusive is False."""
        a = Interval(lower=5, upper=10, upper_inclusive=True)
        b = Interval(lower=0, upper=10, upper_inclusive=False)
        assert is_subset(a, b) is False

    def test_unbounded_intervals(self) -> None:
        """Unbounded interval subset relationships."""
        a = Interval(lower=0, upper=float("inf"))
        b = Interval(lower=float("-inf"), upper=float("inf"))
        assert is_subset(a, b) is True
        assert is_subset(b, a) is False

    def test_negative_unbounded_subset(self) -> None:
        """Negative unbounded interval subset."""
        a = Interval(lower=float("-inf"), upper=0)
        b = Interval(lower=float("-inf"), upper=float("inf"))
        assert is_subset(a, b) is True


class TestIntersects:
    """Tests for intersects function."""

    def test_identical_intervals_intersect(self) -> None:
        """Identical intervals intersect."""
        a = Interval(lower=0, upper=10)
        b = Interval(lower=0, upper=10)
        assert intersects(a, b) is True

    def test_overlapping_intervals_intersect(self) -> None:
        """Overlapping intervals intersect."""
        a = Interval(lower=0, upper=10)
        b = Interval(lower=5, upper=15)
        assert intersects(a, b) is True

    def test_subset_intervals_intersect(self) -> None:
        """Subset intervals intersect."""
        a = Interval(lower=2, upper=8)
        b = Interval(lower=0, upper=10)
        assert intersects(a, b) is True

    def test_disjoint_intervals_do_not_intersect(self) -> None:
        """Disjoint intervals do not intersect."""
        a = Interval(lower=0, upper=5)
        b = Interval(lower=10, upper=15)
        assert intersects(a, b) is False

    def test_adjacent_inclusive_bounds_intersect(self) -> None:
        """Adjacent intervals with inclusive bounds intersect at boundary."""
        a = Interval(lower=0, upper=5, upper_inclusive=True)
        b = Interval(lower=5, upper=10, lower_inclusive=True)
        assert intersects(a, b) is True

    def test_adjacent_exclusive_bounds_do_not_intersect(self) -> None:
        """Adjacent intervals with exclusive bounds do not intersect."""
        a = Interval(lower=0, upper=5, upper_inclusive=False)
        b = Interval(lower=5, upper=10, lower_inclusive=False)
        assert intersects(a, b) is False

    def test_adjacent_mixed_bounds_intersect(self) -> None:
        """Adjacent intervals with one inclusive bound do NOT intersect at the boundary.

        If one interval includes the boundary point and the other excludes it,
        they do not share that point, so they don't intersect.
        """
        a = Interval(lower=0, upper=5, upper_inclusive=True)
        b = Interval(lower=5, upper=10, lower_inclusive=False)
        assert intersects(a, b) is False

        a = Interval(lower=0, upper=5, upper_inclusive=False)
        b = Interval(lower=5, upper=10, lower_inclusive=True)
        assert intersects(a, b) is False

    def test_singleton_interval_intersects_with_containing_interval(self) -> None:
        """Singleton interval intersects with containing interval."""
        a = Interval(lower=5, upper=5, lower_inclusive=True, upper_inclusive=True)
        b = Interval(lower=0, upper=10)
        assert intersects(a, b) is True

    def test_singleton_interval_at_boundary(self) -> None:
        """Singleton interval at boundary of another interval."""
        a = Interval(lower=5, upper=5, lower_inclusive=True, upper_inclusive=True)
        b = Interval(lower=0, upper=5, upper_inclusive=True)
        assert intersects(a, b) is True

        b = Interval(lower=0, upper=5, upper_inclusive=False)
        assert intersects(a, b) is False

    def test_unbounded_intervals_intersect(self) -> None:
        """Unbounded intervals intersect with bounded intervals."""
        a = Interval(lower=0, upper=float("inf"))
        b = Interval(lower=5, upper=10)
        assert intersects(a, b) is True

    def test_negative_unbounded_intersects(self) -> None:
        """Negative unbounded interval intersects."""
        a = Interval(lower=float("-inf"), upper=0)
        b = Interval(lower=-5, upper=5)
        assert intersects(a, b) is True

    def test_fully_unbounded_intersects_everything(self) -> None:
        """Fully unbounded interval intersects everything."""
        a = Interval(lower=float("-inf"), upper=float("inf"))
        b = Interval(lower=0, upper=10)
        assert intersects(a, b) is True


class TestCompareIntervals:
    """Tests for compare_intervals function."""

    def test_equal_intervals(self) -> None:
        """Equal intervals return EQUAL."""
        a = Interval(lower=0, upper=10)
        b = Interval(lower=0, upper=10)
        assert compare_intervals(a, b) == Relationship.EQUAL

    def test_equal_intervals_with_different_inclusive_bounds_false(self) -> None:
        """Intervals with same bounds but different inclusivity are not EQUAL.

        The interval with more inclusive bounds is a SUPERSET of the one with
        less inclusive bounds, because it contains all points of the other
        plus the boundary point(s).
        """
        a = Interval(lower=0, upper=10, lower_inclusive=True, upper_inclusive=True)
        b = Interval(lower=0, upper=10, lower_inclusive=False, upper_inclusive=True)
        # a includes 0, b excludes 0, so a is a superset of b
        assert compare_intervals(a, b) == Relationship.SUPERSET
        assert compare_intervals(b, a) == Relationship.SUBSET

    def test_subset_relationship(self) -> None:
        """Proper subset returns SUBSET."""
        a = Interval(lower=2, upper=8)
        b = Interval(lower=0, upper=10)
        assert compare_intervals(a, b) == Relationship.SUBSET

    def test_superset_relationship(self) -> None:
        """Proper superset returns SUPERSET."""
        a = Interval(lower=0, upper=10)
        b = Interval(lower=2, upper=8)
        assert compare_intervals(a, b) == Relationship.SUPERSET

    def test_overlapping_relationship(self) -> None:
        """Overlapping intervals return OVERLAPPING."""
        a = Interval(lower=0, upper=10)
        b = Interval(lower=5, upper=15)
        assert compare_intervals(a, b) == Relationship.OVERLAPPING

    def test_disjoint_relationship(self) -> None:
        """Disjoint intervals return DISJOINT."""
        a = Interval(lower=0, upper=5)
        b = Interval(lower=10, upper=15)
        assert compare_intervals(a, b) == Relationship.DISJOINT

    def test_adjacent_inclusive_is_overlapping(self) -> None:
        """Adjacent intervals with inclusive bounds are OVERLAPPING (touch at point)."""
        a = Interval(lower=0, upper=5, upper_inclusive=True)
        b = Interval(lower=5, upper=10, lower_inclusive=True)
        assert compare_intervals(a, b) == Relationship.OVERLAPPING

    def test_adjacent_exclusive_is_disjoint(self) -> None:
        """Adjacent intervals with exclusive bounds are DISJOINT."""
        a = Interval(lower=0, upper=5, upper_inclusive=False)
        b = Interval(lower=5, upper=10, lower_inclusive=False)
        assert compare_intervals(a, b) == Relationship.DISJOINT

    def test_unbounded_intervals(self) -> None:
        """Unbounded interval relationships."""
        a = Interval(lower=0, upper=float("inf"))
        b = Interval(lower=float("-inf"), upper=float("inf"))
        assert compare_intervals(a, b) == Relationship.SUBSET
        assert compare_intervals(b, a) == Relationship.SUPERSET

    def test_singleton_interval_subset(self) -> None:
        """Singleton interval is subset of containing interval."""
        a = Interval(lower=5, upper=5, lower_inclusive=True, upper_inclusive=True)
        b = Interval(lower=0, upper=10)
        assert compare_intervals(a, b) == Relationship.SUBSET

    def test_singleton_interval_equal(self) -> None:
        """Two identical singleton intervals are EQUAL."""
        a = Interval(lower=5, upper=5, lower_inclusive=True, upper_inclusive=True)
        b = Interval(lower=5, upper=5, lower_inclusive=True, upper_inclusive=True)
        assert compare_intervals(a, b) == Relationship.EQUAL


class TestIntervalEdgeCases:
    """Tests for edge cases and special scenarios."""

    def test_fraction_arithmetic_precision(self) -> None:
        """Fraction arithmetic maintains precision."""
        from fractions import Fraction

        a = Interval(lower=Fraction(1, 3), upper=Fraction(2, 3))
        b = Interval(lower=Fraction(1, 6), upper=Fraction(5, 6))
        assert is_subset(a, b) is True
        assert compare_intervals(a, b) == Relationship.SUBSET

    def test_very_large_numbers(self) -> None:
        """Very large finite numbers work correctly."""
        a = Interval(lower=10**100, upper=10**100 + 1000)
        b = Interval(lower=10**100 - 1000, upper=10**100 + 2000)
        assert is_subset(a, b) is True

    def test_negative_numbers(self) -> None:
        """Negative numbers work correctly."""
        a = Interval(lower=-10, upper=-5)
        b = Interval(lower=-15, upper=0)
        assert is_subset(a, b) is True
        assert compare_intervals(a, b) == Relationship.SUBSET

    def test_mixed_positive_negative(self) -> None:
        """Intervals spanning zero work correctly."""
        a = Interval(lower=-5, upper=5)
        b = Interval(lower=-10, upper=10)
        assert is_subset(a, b) is True

    def test_zero_width_interval_at_boundary(self) -> None:
        """Zero-width interval at boundary of another interval."""
        a = Interval(lower=5, upper=5, lower_inclusive=True, upper_inclusive=True)
        b = Interval(lower=5, upper=10, lower_inclusive=True)
        assert intersects(a, b) is True
        assert is_subset(a, b) is True

    def test_zero_width_interval_outside(self) -> None:
        """Zero-width interval outside another interval."""
        a = Interval(lower=5, upper=5, lower_inclusive=True, upper_inclusive=True)
        b = Interval(lower=0, upper=5, upper_inclusive=False)
        assert intersects(a, b) is False
        assert is_subset(a, b) is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
