"""Numerical interval relationship analysis for requirement consistency.

Supports bounded and unbounded continuous intervals, including inclusive
and exclusive endpoints. Fraction bounds preserve exact rational precision.

Limitations:
- Discrete integer domains are not modeled separately.
- Floating-point bounds may introduce representation errors.
- Physical-domain constraints are handled by higher-level analysis.
"""

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from math import inf, isnan


class Relationship(Enum):
    EQUAL = "equal"
    SUBSET = "subset"
    SUPERSET = "superset"
    OVERLAPPING = "overlapping"
    DISJOINT = "disjoint"


@dataclass(frozen=True)
class Interval:
    lower: Fraction | int | float = -inf
    upper: Fraction | int | float = inf
    lower_inclusive: bool = True
    upper_inclusive: bool = True

    def __post_init__(self):
        if isnan(self.lower) or isnan(self.upper):
            raise ValueError("Invalid numerical bound")

        if self.lower == inf or self.upper == -inf:
            raise ValueError("Invalid infinite bound")

        if self.lower > self.upper:
            raise ValueError("Lower bound exceeds upper bound")

        if self.lower == self.upper:
            if not (self.lower_inclusive and self.upper_inclusive):
                raise ValueError("Empty interval")

        # Infinity is not an actual interval endpoint.
        if self.lower == -inf:
            object.__setattr__(self, "lower_inclusive", False)

        if self.upper == inf:
            object.__setattr__(self, "upper_inclusive", False)


def is_subset(a: Interval, b: Interval) -> bool:
    lower_valid = a.lower > b.lower or (
        a.lower == b.lower and (b.lower_inclusive or not a.lower_inclusive)
    )

    upper_valid = a.upper < b.upper or (
        a.upper == b.upper and (b.upper_inclusive or not a.upper_inclusive)
    )

    return lower_valid and upper_valid


def intersects(a: Interval, b: Interval) -> bool:
    lower = max(a.lower, b.lower)
    upper = min(a.upper, b.upper)

    if lower < upper:
        return True

    if lower > upper:
        return False

    # The intervals touch at exactly one point.
    lower_included = (a.lower != lower or a.lower_inclusive) and (
        b.lower != lower or b.lower_inclusive
    )

    upper_included = (a.upper != upper or a.upper_inclusive) and (
        b.upper != upper or b.upper_inclusive
    )

    return lower_included and upper_included


def compare_intervals(a: Interval, b: Interval) -> Relationship:
    if not intersects(a, b):
        return Relationship.DISJOINT

    a_in_b = is_subset(a, b)
    b_in_a = is_subset(b, a)

    if a_in_b and b_in_a:
        return Relationship.EQUAL

    if a_in_b:
        return Relationship.SUBSET

    if b_in_a:
        return Relationship.SUPERSET

    return Relationship.OVERLAPPING
