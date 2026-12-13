from dataclasses import dataclass
from enum import Enum

from framework.constraint_extraction import (
    ExtractedConstraint,
    UnsupportedConstraintError,
    extract_constraints,
)
from framework.numerical_analysis import (
    Interval,
    Relationship,
    compare_intervals,
)
from framework.scope_analysis import (
    ScopeRelationship,
    compare_scope,
)


class NumericalFinding(Enum):
    EQUIVALENT = "equivalent"
    LOGICAL_CONFLICT = "logical_conflict"
    SPECIFICATION_CONFLICT = "specification_conflict"
    COMPLEMENTARY = "complementary"
    NOT_COMPARABLE = "not_comparable"
    UNCERTAIN = "uncertain"
    NOT_APPLICABLE = "not_applicable"


@dataclass(frozen=True)
class NumericalResult:
    finding: NumericalFinding
    explanation: str
    relationship: Relationship | None = None
    existing_constraint: ExtractedConstraint | None = None
    new_constraint: ExtractedConstraint | None = None


def to_interval(constraint: ExtractedConstraint) -> Interval:
    value = constraint.value

    # For count constraints (unit is None or "count"), enforce nonnegative domain.
    # This ensures "at most 0" and "exactly 0" produce equivalent intervals.
    is_count = constraint.unit is None or constraint.unit == "count"
    if is_count and value < 0:
        raise ValueError("Negative count constraint.")

    match constraint.operator:
        case "<=":
            if is_count:
                # For count constraints, "at most N" means [0, N]
                return Interval(lower=0, upper=value)
            return Interval(upper=value)

        case "<":
            if is_count:
                # For count constraints, "less than N" means [0, N) but exclusive bounds
                # are rejected during extraction for counts
                return Interval(lower=0, upper=value, upper_inclusive=False)
            return Interval(
                upper=value,
                upper_inclusive=False,
            )

        case ">=":
            return Interval(lower=value)

        case ">":
            return Interval(
                lower=value,
                lower_inclusive=False,
            )

        case "=":
            return Interval(value, value)

        case "range":
            if constraint.second_value is None:
                raise ValueError("Missing range endpoint")

            second_value = constraint.second_value
            if is_count and second_value < 0:
                raise ValueError("Negative count constraint.")

            return Interval(
                value,
                second_value,
            )

        case _:
            raise ValueError(f"Unsupported operator: {constraint.operator}")


def analyze_numerical(
    existing: str,
    new: str,
) -> NumericalResult:
    try:
        existing_constraints = extract_constraints(existing)
        new_constraints = extract_constraints(new)
    except UnsupportedConstraintError as error:
        return NumericalResult(
            NumericalFinding.UNCERTAIN,
            f"Unsupported numerical expression: {error}",
        )

    if not existing_constraints and not new_constraints:
        return NumericalResult(
            NumericalFinding.NOT_APPLICABLE,
            "No supported numerical constraints detected.",
        )

    if len(existing_constraints) != 1 or len(new_constraints) != 1:
        return NumericalResult(
            NumericalFinding.UNCERTAIN,
            "Expected one supported constraint per requirement.",
        )

    a = existing_constraints[0]
    b = new_constraints[0]

    scope = compare_scope(
        existing,
        new,
        existing_constraints=existing_constraints,
        new_constraints=new_constraints,
    )

    if scope.relationship in (
        ScopeRelationship.DIFFERENT_DIMENSION,
        ScopeRelationship.DIFFERENT_IDENTIFIER,
    ):
        return NumericalResult(
            NumericalFinding.NOT_COMPARABLE,
            scope.explanation,
            existing_constraint=a,
            new_constraint=b,
        )

    if scope.relationship != ScopeRelationship.SAME_CONTEXT:
        return NumericalResult(
            NumericalFinding.UNCERTAIN,
            scope.explanation,
            existing_constraint=a,
            new_constraint=b,
        )

    # Range inclusivity and discrete domains are not
    # fully supported by the experimental parser yet.
    try:
        interval_a = to_interval(a)
        interval_b = to_interval(b)
    except ValueError as error:
        return NumericalResult(
            NumericalFinding.UNCERTAIN,
            f"Invalid numerical constraint: {error}",
            existing_constraint=a,
            new_constraint=b,
        )

    relationship = compare_intervals(
        interval_a,
        interval_b,
    )

    if relationship == Relationship.EQUAL:
        finding = NumericalFinding.EQUIVALENT
        explanation = "Matching context and equivalent normalized numerical constraints."

    elif relationship == Relationship.DISJOINT:
        finding = NumericalFinding.LOGICAL_CONFLICT
        explanation = "The numerical constraints have no common satisfying value."

    elif _is_complementary(interval_a, interval_b, a, b):
        finding = NumericalFinding.COMPLEMENTARY
        explanation = (
            "The numerical constraints specify opposite-direction "
            "bounds with a nonempty intersection and matching scope. "
            "Together they form a bounded range."
        )

    else:
        finding = NumericalFinding.SPECIFICATION_CONFLICT
        explanation = (
            "The numerical constraints differ despite "
            "having a nonempty intersection. "
            "The new requirement may represent an "
            "intended specification update."
        )

    return NumericalResult(
        finding=finding,
        explanation=explanation,
        relationship=relationship,
        existing_constraint=a,
        new_constraint=b,
    )


def _is_complementary(
    interval_a: Interval,
    interval_b: Interval,
    constraint_a: ExtractedConstraint,
    constraint_b: ExtractedConstraint,
) -> bool:
    """Check if two intervals form complementary bounds.

    Complementary bounds are one pure upper bound (<= or <) and one pure
    lower bound (>= or >) with a nonempty intersection and matching scope.
    The "range" and "=" operators are excluded from complementary analysis.

    For count constraints, the domain is nonnegative integers.
    """

    # Check if one is a pure upper bound and the other is a pure lower bound
    def is_pure_upper(op: str) -> bool:
        return op in ("<=", "<")

    def is_pure_lower(op: str) -> bool:
        return op in (">=", ">")

    a_is_upper = is_pure_upper(constraint_a.operator)
    a_is_lower = is_pure_lower(constraint_a.operator)
    b_is_upper = is_pure_upper(constraint_b.operator)
    b_is_lower = is_pure_lower(constraint_b.operator)

    # One must be pure upper bound, the other pure lower bound
    if not ((a_is_upper and b_is_lower) or (a_is_lower and b_is_upper)):
        return False

    # Check if they have a nonempty intersection
    from framework.numerical_analysis import intersects

    if not intersects(interval_a, interval_b):
        return False

    # For count constraints (unit is None or "count"), ensure nonnegative domain
    if constraint_a.unit is None or constraint_a.unit == "count":
        # Check if the intersection includes negative values
        # The intersection lower bound should be >= 0
        lower = max(interval_a.lower, interval_b.lower)
        if lower < 0:
            return False

    return True
